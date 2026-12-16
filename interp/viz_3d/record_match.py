"""Record a compact full-regulation CPU RocketSim match timeline for live server-streamed 3D viz.

Usage:
    python interp/viz_3d/record_match.py
    python -m interp.viz_3d.record_match --mode 1v1 --seconds 300 --out interp/viz_3d/match_replay.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.eval.bots import (  # noqa: E402
    ACTION_TABLE_90,
    ATBAGoalShooterBot,
    ChronosBot,
    EntityTxPolicy,
    EvalPolicy,
    GalactusBot,
    policy_act_controls,
)
from rl.models.entity_tx import NUM_DYNAMIC_TOKENS, PAD_FEATURE_DIM  # noqa: E402
from sim_core import ENTITY_COUNT, ENTITY_DIM, MatchSim, NUM_ACTIONS  # noqa: E402

TICKS_PER_SECOND = 120
TICK_SKIP = 8
ACTION_DELAY = 7
DECISION_FPS = TICKS_PER_SECOND // TICK_SKIP  # 15 Hz
FEAT_QUANT_SCALE = 1000.0
SLOT_NAMES: tuple[str, ...] = ("Ego", "Ball", "Tm0", "Tm1", "Opp0", "Opp1", "Opp2", "Context")


def _resolve_bot(spec: str, *, seed: int) -> tuple[EvalPolicy, str]:
    """Instantiate a CPU EvalPolicy from a checkpoint path or built-in bot alias."""
    key = spec.strip()
    low = key.lower()
    if low in ("galactus", "external_galactus"):
        bot = GalactusBot(
            rlbot_dir=REPO_ROOT / "third_party_bots" / "galactus",
            device="cpu",
            temperature=0.0,
            collision_meshes_dir=REPO_ROOT / "assets",
            seed=seed,
        )
        return bot, "GalactusV2"
    if low in ("chronos", "external_chronos"):
        bot = ChronosBot(
            rlbot_dir=REPO_ROOT / "third_party_bots" / "chronos",
            device="cpu",
            temperature=0.0,
            seed=seed,
        )
        return bot, "Chronos"
    if low == "atba":
        return ATBAGoalShooterBot(), "ATBA"

    bundle_path = Path(key)
    if not bundle_path.is_absolute():
        bundle_path = (REPO_ROOT / bundle_path).resolve()
    if not (bundle_path / "weights.pt").is_file():
        raise FileNotFoundError(f"Checkpoint bundle not found for bot spec {spec!r}: {bundle_path}")
    pol = EntityTxPolicy(bundle_path, device="cpu", deterministic=True, use_bf16=False)
    return pol, bundle_path.name


def _quant_i16(arr: np.ndarray, scale: float = FEAT_QUANT_SCALE) -> np.ndarray:
    scaled = np.rint(np.clip(arr, -32.0, 32.0) * float(scale))
    return scaled.astype(np.int16)


def _match_controls_to_action90(ctrl: np.ndarray) -> int:
    diffs = np.abs(ACTION_TABLE_90 - ctrl[None, :]).sum(axis=1)
    return int(np.argmin(diffs))


@torch.inference_mode()
def record_regulation_match(
    *,
    mode: str = "1v1",
    blue_spec: str = "interp/outputs/candidates/soup_19b_20b_50",
    orange_spec: str = "galactus",
    seconds: float = 300.0,
    seed: int = 42,
    out_path: str | Path = Path("interp/viz_3d/match_replay.npz"),
) -> Path:
    """Simulate a regulation RocketSim match and save compact per-tick state to `.npz`."""
    mode_map = {"1v1": 1, "2v2": 2, "3v3": 3}
    if mode not in mode_map:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {tuple(mode_map.keys())}")
    team_size = mode_map[mode]
    num_players = 2 * team_size

    blue_policies: list[EvalPolicy] = []
    orange_policies: list[EvalPolicy] = []
    blue_name = ""
    orange_name = ""
    for i in range(team_size):
        bp, bname = _resolve_bot(blue_spec, seed=seed + i)
        blue_policies.append(bp)
        blue_name = bname
    for i in range(team_size):
        op, oname = _resolve_bot(orange_spec, seed=seed + 100 + i)
        orange_policies.append(op)
        orange_name = oname

    policies: list[EvalPolicy] = blue_policies + orange_policies
    for p in policies:
        p.reset()

    sim = MatchSim(team_size, team_size, int(seed), str(REPO_ROOT / "assets"))
    sim.reset_kickoff(0)

    obs_entities = torch.zeros((num_players, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    obs_entity_mask = torch.zeros((num_players, ENTITY_COUNT), dtype=torch.uint8)
    obs_action_mask = torch.zeros((num_players, NUM_ACTIONS), dtype=torch.uint8)

    # Extract canonical pad positions and is_big from initial Blue P0 observation
    sim.fill_all_obs(obs_entities.data_ptr(), obs_entity_mask.data_ptr(), obs_action_mask.data_ptr())
    init_pads = obs_entities[0, 8:42, :].numpy()
    pad_positions = np.stack(
        [
            init_pads[:, 0] * 4096.0,
            init_pads[:, 1] * 5120.0,
            init_pads[:, 2] * 2044.0,
        ],
        axis=1,
    ).astype(np.float32)
    pad_is_big = (init_pads[:, 6] > 0.5).astype(bool)

    reg_ticks_total = max(TICK_SKIP, int(round(float(seconds) * TICKS_PER_SECOND)))
    max_steps = int(round(float(seconds) * DECISION_FPS * 1.6)) + 600  # headroom for kickoff pauses
    reg_ticks_left = reg_ticks_total

    dyn_list: list[np.ndarray] = []
    vmask_list: list[np.ndarray] = []
    pads_list: list[np.ndarray] = []
    pad_feat_list: list[np.ndarray] = []
    amask_list: list[np.ndarray] = []
    cars_list: list[np.ndarray] = []
    ball_list: list[np.ndarray] = []
    score_list: list[list[int]] = []
    time_list: list[float] = []
    kickoff_list: list[int] = []
    action_list: list[int] = []
    goal_frames: list[dict[str, Any]] = []

    score_blue = 0
    score_orange = 0
    kickoff_ball_live = False
    active_ctrl = [np.zeros(8, dtype=np.float32) for _ in range(num_players)]
    zero_all = [[0.0] * 8 for _ in range(num_players)]
    sim.set_controls(zero_all)

    need_arena_state = any(not isinstance(p, EntityTxPolicy) for p in policies)

    for step_idx in range(max_steps):
        sim.fill_all_obs(obs_entities.data_ptr(), obs_entity_mask.data_ptr(), obs_action_mask.data_ptr())
        arena_state = sim.get_state() if need_arena_state else None

        # Decide actions for all players at 15 Hz cadence
        next_ctrls: list[np.ndarray] = []
        blue_p0_action = 0
        for p_idx in range(num_players):
            pol = policies[p_idx]
            if isinstance(pol, EntityTxPolicy):
                act_idx = pol.act(
                    arena_state or {},
                    p_idx,
                    obs_entities[p_idx],
                    obs_entity_mask[p_idx],
                    obs_action_mask[p_idx],
                )
                ctrl = ACTION_TABLE_90[act_idx].copy()
            else:
                assert arena_state is not None
                ctrl = policy_act_controls(
                    pol,
                    arena_state,
                    p_idx,
                    obs_entities[p_idx],
                    obs_entity_mask[p_idx],
                    obs_action_mask[p_idx],
                )
                act_idx = _match_controls_to_action90(ctrl)
            if p_idx == 0:
                blue_p0_action = int(act_idx)
            next_ctrls.append(ctrl)

        # Record compact state for Blue P0 (perspective for EntityTx visualization)
        ent0 = obs_entities[0].numpy()
        em0 = obs_entity_mask[0].numpy()
        am0 = obs_action_mask[0].numpy()

        dyn0 = ent0[:NUM_DYNAMIC_TOKENS, :ENTITY_DIM]
        pad0 = ent0[NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM]
        pad_active0 = (pad0[:, 7] > 0.5).astype(np.uint8)

        cars_arr = np.zeros((NUM_DYNAMIC_TOKENS, 7), dtype=np.float16)
        for slot in (0, 2, 3, 4, 5, 6):
            if em0[slot] > 0:
                row = dyn0[slot]
                cars_arr[slot, 0] = row[0] * 4096.0
                cars_arr[slot, 1] = row[1] * 5120.0
                cars_arr[slot, 2] = row[2] * 2044.0
                cars_arr[slot, 3] = row[9]
                cars_arr[slot, 4] = row[10]
                cars_arr[slot, 5] = row[18] * 100.0
                cars_arr[slot, 6] = 1.0 if row[19] > 0.5 else 0.0

        b_row = dyn0[1]
        ball_arr = np.array(
            [
                b_row[0] * 4096.0,
                b_row[1] * 5120.0,
                b_row[2] * 2044.0,
                b_row[6] * 2300.0,
                b_row[7] * 2300.0,
                b_row[8] * 2300.0,
            ],
            dtype=np.float16,
        )

        dyn_list.append(_quant_i16(dyn0))
        vmask_list.append(em0[:NUM_DYNAMIC_TOKENS].astype(np.uint8))
        pads_list.append(pad_active0)
        pad_feat_list.append(_quant_i16(pad0))
        amask_list.append(am0.astype(np.uint8))
        cars_list.append(cars_arr)
        ball_list.append(ball_arr)
        score_list.append([score_blue, score_orange])
        time_list.append(float(reg_ticks_left) / float(TICKS_PER_SECOND))
        kickoff_list.append(0 if kickoff_ball_live else 1)
        action_list.append(blue_p0_action)

        # Advance 8 physics ticks with realistic 7-tick action delay
        goal_scored = -1
        for sub_tick in range(TICK_SKIP):
            if sub_tick == ACTION_DELAY:
                for p_idx in range(num_players):
                    active_ctrl[p_idx] = next_ctrls[p_idx]
                    sim.set_car_controls(p_idx, active_ctrl[p_idx].tolist())
            sim.step_ticks(1)

            if not kickoff_ball_live:
                st_now = sim.get_state()
                bx, by, _ = st_now["ball"]["pos"]
                bvx, bvy, _ = st_now["ball"]["vel"]
                if abs(bx) > 5.0 or abs(by) > 5.0 or (bvx * bvx + bvy * bvy) > 25.0:
                    kickoff_ball_live = True

            if kickoff_ball_live and reg_ticks_left > 0:
                reg_ticks_left -= 1

            scored = sim.ball_scored_team()
            if scored >= 0:
                goal_scored = int(scored)
                break

        if goal_scored >= 0:
            if goal_scored == 0:
                score_blue += 1
            else:
                score_orange += 1
            goal_frames.append(
                {
                    "frame": step_idx,
                    "team": goal_scored,
                    "blue_score": score_blue,
                    "orange_score": score_orange,
                    "time_remaining": round(float(reg_ticks_left) / float(TICKS_PER_SECOND), 2),
                }
            )
            if reg_ticks_left == 0:
                break
            sim.reset_kickoff()
            for p in policies:
                p.reset()
            for p_idx in range(num_players):
                active_ctrl[p_idx].fill(0.0)
            sim.set_controls(zero_all)
            kickoff_ball_live = False
            continue

        if reg_ticks_left == 0:
            st_end = sim.get_state()
            if float(st_end["ball"]["pos"][2]) <= 108.0:
                break

    num_frames = len(dyn_list)
    meta = {
        "schema_version": 1,
        "mode": mode,
        "team_size": team_size,
        "blue_name": blue_name,
        "orange_name": orange_name,
        "fps": DECISION_FPS,
        "tick_skip": TICK_SKIP,
        "action_delay": ACTION_DELAY,
        "duration_s": round(float(num_frames) / float(DECISION_FPS), 2),
        "regulation_seconds": float(seconds),
        "num_frames": num_frames,
        "final_score": [score_blue, score_orange],
        "goal_frames": goal_frames,
        "slot_names": list(SLOT_NAMES),
        "quant_scale": FEAT_QUANT_SCALE,
        "pad_positions": np.round(pad_positions, 1).tolist(),
        "pad_is_big": pad_is_big.tolist(),
    }

    out = Path(out_path)
    if not out.is_absolute():
        out = (REPO_ROOT / out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out,
        dyn_features_q=np.stack(dyn_list, axis=0),
        valid_mask=np.stack(vmask_list, axis=0),
        pads=np.stack(pads_list, axis=0),
        pad_features_q=np.stack(pad_feat_list, axis=0),
        action_mask=np.stack(amask_list, axis=0),
        cars=np.stack(cars_list, axis=0),
        ball=np.stack(ball_list, axis=0),
        score=np.asarray(score_list, dtype=np.int16),
        time_remaining=np.asarray(time_list, dtype=np.float32),
        is_kickoff=np.asarray(kickoff_list, dtype=np.uint8),
        action_taken=np.asarray(action_list, dtype=np.int16),
        meta_json=np.array(json.dumps(meta, separators=(",", ":"))),
    )
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Record a regulation RocketSim match timeline (.npz) for 3D streaming.")
    ap.add_argument("--mode", choices=("1v1", "2v2", "3v3"), default="1v1")
    ap.add_argument("--blue", type=str, default="interp/outputs/candidates/soup_19b_20b_50")
    ap.add_argument("--orange", type=str, default="galactus")
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="interp/viz_3d/match_replay.npz")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    out_path = record_regulation_match(
        mode=args.mode,
        blue_spec=args.blue,
        orange_spec=args.orange,
        seconds=args.seconds,
        seed=args.seed,
        out_path=args.out,
    )
    dt = time.perf_counter() - t0
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    with np.load(out_path, allow_pickle=False) as npz:
        meta = json.loads(str(npz["meta_json"].item()))
    print(
        f"Recorded {meta['mode']} {meta['blue_name']} vs {meta['orange_name']}: "
        f"{meta['num_frames']} frames ({meta['duration_s']}s @ {meta['fps']} Hz), "
        f"score {meta['final_score'][0]}-{meta['final_score'][1]}, "
        f"size {size_mb:.2f} MB in {dt:.1f}s -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
