#!/usr/bin/env python3
"""Run 8-anchor 1v1 Gauntlet + 30g direct H2H vs 6.34B for 9.27B checkpoint on Vast RTX 5080.

Uses multi-core CPU for the 7 fast anchors + 6.34B H2H, and GPU-batched inference for Chronos
(16s instead of 4+ min, bit-equivalent 180s regulation matches on exact paired seeds!).
Records all games into ledger.sqlite, prints joint Bradley-Terry Elo, writes JSON report,
and pushes all 9 matchups live to the telemetry dashboard.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO_ROOT = Path("/workspace/agudo2")
if not (REPO_ROOT / "rl").is_dir():
    REPO_ROOT = Path.cwd().resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from rl.eval.behavioral_metrics import (
    BehavioralTracker,
    aggregate_behavioral_records,
    format_behavioral_line,
)
from rl.distill.fast_obs import (
    BatchedGalactusBallPredictor,
    build_chronos_obs_batch,
    build_galactus_obs_batch,
)
from rl.eval.bots import (
    ACTION90_MIRROR_X_T,
    ACTION_TABLE_90,
    ATBAGoalShooterBot,
    ChronosBot,
    ElementBot,
    EntityTxPolicy,
    EvalPolicy,
    GalactusBot,
    LondonBot,
    NectoBot,
    NextoBot,
    TensorBot,
)
from rl.eval.domain import (
    RLGYM_ANCHOR_NAME,
    RLGYM_RIPPLE_ANCHOR_NAME,
    Candidate,
    anchor_elo_for_mode,
    anchor_policy_hash,
    fit_bradley_terry,
    paired_games,
    ripple_anchor_elo_for_mode,
    tournament_id,
)
from rl.eval.ledger import GauntletLedger
from rl.eval.ripple import RippleActionMode, RippleBot
from rl.eval.runner import run_match_1v1
from rl.telemetry import push_eval_matches, resolve_telemetry_config
from sim_core import TERMINAL_NORMAL, make_sim_group

POOL_ID = "gen4-8anchor-full-1v1"
REGULATION_SECONDS = 180.0
TOURNAMENT_SEED = 20260905

LEGACY_SATURATED_ANCHORS = [
    ("cheese_atba_shooter", "cheese"),
    ("external_tensorbot", "external"),
    ("external_element", "external"),
    ("external_necto", "external"),
    ("external_nexto", "external"),
    ("external_london", "external"),
]
ACTIVE_CPU_ANCHORS = [
    ("external_ripple", "external"),
    ("external_galactus", "external"),
]
ACTIVE_FRONTIER_ANCHORS = [*ACTIVE_CPU_ANCHORS, ("external_chronos", "external")]

# Full legacy + frontier anchor roster (used when --include-legacy-anchors is set)
CPU_7_ANCHORS = [*LEGACY_SATURATED_ANCHORS, ("external_ripple", "external")]
CPU_8_ANCHORS = [*LEGACY_SATURATED_ANCHORS, *ACTIVE_CPU_ANCHORS]
ALL_8_ANCHORS = [*CPU_7_ANCHORS, ("external_chronos", "external")]
ALL_9_ANCHORS = [*CPU_8_ANCHORS, ("external_chronos", "external")]

_WORKER_BOTS: dict[str, EvalPolicy] = {}
_WORKER_REPO_ROOT: Path = REPO_ROOT
_WORKER_BUNDLE_PATHS: dict[str, str] = {}


def _worker_init(repo_root_str: str, bundle_paths: dict[str, str]) -> None:
    warnings.filterwarnings("ignore")
    global _WORKER_REPO_ROOT, _WORKER_BUNDLE_PATHS
    _WORKER_REPO_ROOT = Path(repo_root_str)
    _WORKER_BUNDLE_PATHS = dict(bundle_paths)
    torch.set_num_threads(1)


def _get_worker_bot(spec: str) -> EvalPolicy:
    bot = _WORKER_BOTS.get(spec)
    if bot is not None:
        return bot
    tp = _WORKER_REPO_ROOT / "third_party_bots"
    assets = _WORKER_REPO_ROOT / "assets"
    if spec == "cheese_atba_shooter":
        bot = ATBAGoalShooterBot()
    elif spec == "external_tensorbot":
        bot = TensorBot(tp / "tensorbot", device="cpu")
    elif spec == "external_element":
        bot = ElementBot(tp / "element" / "model.p", device="cpu")
    elif spec == "external_necto":
        bot = NectoBot(tp / "necto" / "necto-model.pt", device="cpu")
    elif spec == "external_nexto":
        bot = NextoBot(tp / "nexto" / "nexto-model.pt", device="cpu")
    elif spec == "external_london":
        bot = LondonBot(tp / "redd", device="cpu")
    elif spec == "external_ripple":
        bot = RippleBot(
            tp / "ripple" / "ripple-v1.1.onnx",
            mode=RippleActionMode.DETERMINISTIC,
            stochastic_kickoffs=False,
            seed=0,
            collision_meshes_dir=assets,
            name="external_ripple",
        )
    elif spec == "external_galactus":
        bot = GalactusBot(
            tp / "galactus",
            device="cpu",
            collision_meshes_dir=assets,
            seed=0,
        )
    elif spec in _WORKER_BUNDLE_PATHS:
        bot = EntityTxPolicy(_WORKER_BUNDLE_PATHS[spec], device="cpu", deterministic=True)
    else:
        raise ValueError(f"Unknown bot spec: {spec}")
    _WORKER_BOTS[spec] = bot
    return bot


def _run_one_fixture(task: dict[str, Any]) -> dict[str, Any]:
    fx = task["fx"]
    blue_bot = _get_worker_bot(task["blue_spec"])
    orange_bot = _get_worker_bot(task["orange_spec"])
    res = run_match_1v1(
        blue_bot,
        orange_bot,
        seed=int(fx["seed"]),
        regulation_seconds=float(task["regulation_seconds"]),
        tick_skip=8,
        action_delay=7,
        collision_meshes_dir=_WORKER_REPO_ROOT / "assets",
    )
    if int(fx["side"]) == 0:
        left_goals, right_goals = res["blue_goals"], res["orange_goals"]
        left_ko, right_ko = res["blue_kickoff_goals"], res["orange_kickoff_goals"]
        left_op, right_op = res["blue_open_play_goals"], res["orange_open_play_goals"]
    else:
        left_goals, right_goals = res["orange_goals"], res["blue_goals"]
        left_ko, right_ko = res["orange_kickoff_goals"], res["blue_kickoff_goals"]
        left_op, right_op = res["orange_open_play_goals"], res["blue_open_play_goals"]
    left_score = 0.5 if left_goals == right_goals else float(left_goals > right_goals)
    return {
        **fx,
        "left_goals": int(left_goals),
        "right_goals": int(right_goals),
        "left_kickoff_goals": int(left_ko),
        "right_kickoff_goals": int(right_ko),
        "left_open_play_goals": int(left_op),
        "right_open_play_goals": int(right_op),
        "left_score": float(left_score),
        "draw": left_goals == right_goals,
        "duration_seconds": float(res["duration_seconds"]),
        "termination": str(res["termination"]),
        "behavioral_raw": res.get("behavioral_raw"),
    }


def _resolve_device(device: str) -> torch.device:
    d = str(device or "auto").strip().lower()
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(d)


@torch.inference_mode()
def _run_1v1_batched_fixtures(
    bundle_path: Path,
    fxs: list[dict[str, Any]],
    cand_hash: str,
    regulation_seconds: float,
    *,
    opp_kind: str,
    opp_bundle_path: Path | None = None,
    device: torch.device | None = None,
) -> list[dict[str, Any]]:
    """Run 1v1 fixtures (`external_chronos`, `external_galactus`, or `h2h`) in lockstep with exact fixture seeds."""
    if not fxs:
        return []
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nb = dev.type == "cuda"

    pol_cand = EntityTxPolicy(bundle_path, device=dev, deterministic=True)
    if opp_kind == "h2h":
        if opp_bundle_path is None:
            raise ValueError("opp_bundle_path required for h2h batched runner")
        opp_pol: Any = EntityTxPolicy(opp_bundle_path, device=dev, deterministic=True)
        opp_model: Any = None
    elif opp_kind == "chronos":
        opp_pol = None
        opp_model = ChronosBot(REPO_ROOT / "third_party_bots" / "chronos", device=dev)
    elif opp_kind == "galactus":
        opp_pol = None
        opp_model = GalactusBot(REPO_ROOT / "third_party_bots" / "galactus", device=dev, collision_meshes_dir=REPO_ROOT / "assets")
    else:
        raise ValueError(f"Unsupported opp_kind for batched 1v1 runner: {opp_kind!r}")

    mirror_t = ACTION90_MIRROR_X_T.to(dev)
    n = len(fxs)
    grps = []
    bufs = []
    stu_sides = []
    for fx in fxs:
        g, b = make_sim_group(
            num_arenas=1, team_size=1, base_seed=int(fx["seed"]), num_threads=1,
            tick_skip=8, action_delay=7, no_touch_seconds=0.0, max_episode_seconds=0.0,
            collision_meshes_dir=REPO_ROOT / "assets", pin_memory=nb, use_direct_controls=True,
        )
        g.reset_all()
        grps.append(g)
        bufs.append(b)
        stu_sides.append(0 if fx["blue_policy_hash"] == cand_hash else 1)

    has_raw = hasattr(grps[0], "fill_raw_states")
    if has_raw:
        from rl.eval.bots import _build_pad_index_map
        st0 = grps[0].get_arena_state(0)
        cmn_to_canon = torch.tensor(_build_pad_index_map(st0["boost_pads"]), dtype=torch.long)
        cmn_to_canon_dev = cmn_to_canon.to(dev)
        ball_cpu = torch.zeros((n, 9), dtype=torch.float32, pin_memory=nb)
        cars_cpu = torch.zeros((n, 2, 32), dtype=torch.float32, pin_memory=nb)
        pads_can_cpu = torch.zeros((n, 34, 2), dtype=torch.float32, pin_memory=nb)
        ball_ptrs = [ball_cpu[i].data_ptr() for i in range(n)]
        cars_ptrs = [cars_cpu[i].data_ptr() for i in range(n)]
        pads_ptrs = [pads_can_cpu[i].data_ptr() for i in range(n)]
        ball_np = ball_cpu.numpy()
        cars_np = cars_cpu.numpy()
        arena_idxs_dev = torch.arange(n, dtype=torch.long, device=dev)
        opp_lps_dev = torch.tensor([1 - s for s in stu_sides], dtype=torch.long, device=dev)
        gal_pred = BatchedGalactusBallPredictor(REPO_ROOT / "assets") if opp_kind == "galactus" else None
    else:
        gal_pred = None

    bg = np.zeros(n, dtype=int); og = np.zeros(n, dtype=int)
    bko = np.zeros(n, dtype=int); oko = np.zeros(n, dtype=int)
    bop = np.zeros(n, dtype=int); oop = np.zeros(n, dtype=int)
    steps_since = np.zeros(n, dtype=int)
    opp_prev = np.zeros((n, 8), dtype=np.float32)
    trackers = [BehavioralTracker(team_size=1) for _ in range(n)]

    total_steps = max(1, int(round(regulation_seconds * 120.0 / 8.0)))
    step_dt = 8.0 / 120.0
    pad_dim = pol_cand._pad_dim
    try:
        for _ in range(total_steps):
            if has_raw:
                for i in range(n):
                    grps[i].fill_raw_states(ball_ptrs[i], cars_ptrs[i], pads_ptrs[i])
                    trackers[i].observe_raw(ball_np[i], cars_np[i], step_dt)
            else:
                states = [grps[i].get_arena_state(0) for i in range(n)]
                for i in range(n):
                    trackers[i].observe(states[i], step_dt)

            s_dyn = torch.stack([bufs[i].entities[stu_sides[i], :8, :] for i in range(n)], 0)
            s_pad = torch.stack([bufs[i].entities[stu_sides[i], 8:42, :pad_dim] for i in range(n)], 0)
            s_em = torch.stack([bufs[i].entity_mask[stu_sides[i], :8] for i in range(n)], 0)
            s_am = torch.stack([bufs[i].action_mask[stu_sides[i]] for i in range(n)], 0)
            s_ctrls = pol_cand.act_batch_controls_split(s_dyn, s_pad, s_em, s_am)

            if opp_kind == "h2h":
                o_dyn = torch.stack([bufs[i].entities[1 - stu_sides[i], :8, :] for i in range(n)], 0)
                o_pad = torch.stack([bufs[i].entities[1 - stu_sides[i], 8:42, :opp_pol._pad_dim] for i in range(n)], 0)
                o_em = torch.stack([bufs[i].entity_mask[1 - stu_sides[i], :8] for i in range(n)], 0)
                o_am = torch.stack([bufs[i].action_mask[1 - stu_sides[i]] for i in range(n)], 0)
                o_ctrls = opp_pol.act_batch_controls_split(o_dyn, o_pad, o_em, o_am)
            elif has_raw:
                b_d = ball_cpu.to(dev, non_blocking=nb)
                c_d = cars_cpu.to(dev, non_blocking=nb)
                p_cmn_d = pads_can_cpu.to(dev, non_blocking=nb).index_select(1, cmn_to_canon_dev)
                o_am_d = torch.stack([bufs[i].action_mask[1 - stu_sides[i]] for i in range(n)], 0).to(dev, non_blocking=nb).bool()
                if opp_kind == "chronos":
                    x_o, mx_o = build_chronos_obs_batch(b_d, c_d, p_cmn_d, arena_idxs_dev, opp_lps_dev)
                    o_logits = opp_model.policy(opp_model.shared_head(x_o)).float()
                    o_logits = torch.where(mx_o.unsqueeze(-1), o_logits.index_select(1, mirror_t), o_logits)
                else:
                    assert gal_pred is not None
                    bp = gal_pred.update(ball_cpu, step_ticks=8).to(dev, non_blocking=nb)
                    x_o = build_galactus_obs_batch(b_d, c_d, p_cmn_d, bp, arena_idxs_dev, opp_lps_dev)
                    o_logits = opp_model.policy(opp_model.shared_head(x_o)).float()
                o_logits = o_logits.masked_fill(~o_am_d, -1e9)
                o_ctrls = ACTION_TABLE_90[o_logits.argmax(-1).cpu().numpy()]
            else:
                obs_list, mirrors, o_ams = [], [], []
                for i in range(n):
                    ol = 1 - stu_sides[i]
                    if opp_kind == "chronos":
                        obs_np, mx = opp_model.build_obs_225(states[i], ol, prev_action=opp_prev[i])
                    else:
                        obs_np = opp_model.build_obs_258(states[i], ol, prev_action=opp_prev[i], shuffle_slots=False)
                        mx = False
                    obs_list.append(obs_np); mirrors.append(mx); o_ams.append(bufs[i].action_mask[ol])
                x = torch.from_numpy(np.stack(obs_list, 0)).to(dev)
                o_logits = opp_model.policy(opp_model.shared_head(x)).float()
                for i, mx in enumerate(mirrors):
                    if mx:
                        o_logits[i] = o_logits[i, mirror_t]
                o_am_t = torch.stack(o_ams, 0).to(dev).bool()
                o_logits = o_logits.masked_fill(~o_am_t, -1e9)
                o_ctrls = ACTION_TABLE_90[o_logits.argmax(-1).cpu().numpy()]
                opp_prev[:] = o_ctrls

            s_ctrls_t = torch.from_numpy(s_ctrls)
            o_ctrls_t = torch.from_numpy(o_ctrls)
            for i in range(n):
                if stu_sides[i] == 0:
                    bufs[i].controls[0].copy_(s_ctrls_t[i])
                    bufs[i].controls[1].copy_(o_ctrls_t[i])
                else:
                    bufs[i].controls[0].copy_(o_ctrls_t[i])
                    bufs[i].controls[1].copy_(s_ctrls_t[i])
                grps[i].step_first_half_async()
            for i in range(n):
                grps[i].sync()
                grps[i].step_second_half_async()
            for i in range(n):
                grps[i].sync()
                steps_since[i] += 1
                if int(bufs[i].terminals[0].item()) == TERMINAL_NORMAL:
                    rb = float(bufs[i].rewards[0, 0].item())
                    is_ko = (steps_since[i] * step_dt) <= 10.0
                    if rb > 0.0:
                        bg[i] += 1; (bko if is_ko else bop)[i] += 1
                        trackers[i].on_goal(0)
                    elif rb < 0.0:
                        og[i] += 1; (oko if is_ko else oop)[i] += 1
                        trackers[i].on_goal(1)
                    else:
                        trackers[i].reset_kickoff()
                    steps_since[i] = 0
                    opp_prev[i] = 0.0
                    if gal_pred is not None and gal_pred._age_ticks is not None:
                        gal_pred._age_ticks[i] = 10_000
    finally:
        del grps, bufs
        del pol_cand, opp_pol, opp_model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    recs = []
    for i, fx in enumerate(fxs):
        if int(fx["side"]) == 0:
            lg, rg, lko, rko, lop, rop = int(bg[i]), int(og[i]), int(bko[i]), int(oko[i]), int(bop[i]), int(oop[i])
        else:
            lg, rg, lko, rko, lop, rop = int(og[i]), int(bg[i]), int(oko[i]), int(bko[i]), int(oop[i]), int(bop[i])
        ls = 0.5 if lg == rg else float(lg > rg)
        recs.append({
            **fx,
            "left_goals": lg, "right_goals": rg,
            "left_kickoff_goals": lko, "right_kickoff_goals": rko,
            "left_open_play_goals": lop, "right_open_play_goals": rop,
            "left_score": float(ls), "draw": lg == rg,
            "duration_seconds": float(regulation_seconds), "termination": "regulation",
            "behavioral_raw": trackers[i].export_raw(),
        })
    return recs


def _run_chronos_gpu_fixtures(
    bundle_path: Path,
    fxs: list[dict[str, Any]],
    cand_hash: str,
    regulation_seconds: float,
) -> list[dict[str, Any]]:
    """Backward-compatible wrapper for lockstep Chronos 1v1 fixtures."""
    return _run_1v1_batched_fixtures(
        bundle_path,
        fxs,
        cand_hash,
        regulation_seconds,
        opp_kind="chronos",
    )


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    wins = sum(1 for r in records if r["left_score"] == 1.0)
    draws = sum(1 for r in records if r["left_score"] == 0.5)
    losses = sum(1 for r in records if r["left_score"] == 0.0)
    pts = sum(float(r["left_score"]) for r in records)
    wr = pts / max(n, 1)
    se = math.sqrt(sum((float(r["left_score"]) - wr) ** 2 for r in records) / max(n - 1, 1) / max(n, 1)) if n > 1 else 0.0
    return {
        "games": n, "wins": wins, "draws": draws, "losses": losses,
        "points": pts, "winrate": wr, "se": se,
        "ci95_low": max(0.0, wr - 1.96 * se), "ci95_high": min(1.0, wr + 1.96 * se),
        "goals_for": sum(int(r["left_goals"]) for r in records),
        "goals_against": sum(int(r["right_goals"]) for r in records),
        "kickoff_goals_for": sum(int(r.get("left_kickoff_goals", 0)) for r in records),
        "kickoff_goals_against": sum(int(r.get("right_kickoff_goals", 0)) for r in records),
        "open_play_goals_for": sum(int(r.get("left_open_play_goals", 0)) for r in records),
        "open_play_goals_against": sum(int(r.get("right_open_play_goals", 0)) for r in records),
        "behavioral": aggregate_behavioral_records(records, side_key="side", raw_key="behavioral_raw"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--h2h-bundle", default=None, help="Optional reference bundle for 30g H2H")
    ap.add_argument("--ledger-dir", required=True)
    ap.add_argument("--report-out", required=True)
    ap.add_argument("--display-step", type=int, default=None, help="Cumulative step for reporting (defaults to meta.step)")
    ap.add_argument("--seed-pairs", type=int, default=8)
    ap.add_argument("--h2h-pairs", type=int, default=15)
    ap.add_argument("--regulation-seconds", type=float, default=REGULATION_SECONDS)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--snapshot-out", default=None, help="Optional snapshot dir for crash-safe R2 ledger backup")
    ap.add_argument("--train-sps", type=float, default=151000.0, help="Reference training SPS for step-cost logging")
    ap.add_argument(
        "--include-legacy-anchors",
        action="store_true",
        help="Also run the 6 saturated 100%%-beaten legacy anchors (atba/tensorbot/element/necto/nexto/london).",
    )
    ap.add_argument(
        "--anchors",
        nargs="+",
        default=None,
        help="Optional explicit subset of anchor names to run (e.g. --anchors external_galactus).",
    )
    ap.add_argument("--push-telemetry", action="store_true")
    args = ap.parse_args()
    device = _resolve_device(args.device)
    reg_seconds = float(args.regulation_seconds)

    # Load telemetry env if present
    for cand_env in (Path("/workspace/.telemetry.env"), Path("/workspace/.env.vast"), REPO_ROOT / "dashboard" / ".env.local"):
        if cand_env.is_file():
            for line in cand_env.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s and not s.startswith("#") and "=" in s:
                    k, v = s.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

    t0 = time.perf_counter()
    bundle_new = Path(args.bundle).resolve()
    bundle_ref = Path(args.h2h_bundle).resolve() if args.h2h_bundle else None

    pol_new = EntityTxPolicy(bundle_new, device="cpu", deterministic=True)
    meta_new = pol_new.meta
    display_step = int(args.display_step) if args.display_step is not None else int(meta_new.step)
    cand_new = Candidate(
        policy_hash=meta_new.policy_hash,
        name=pol_new.name,
        step=meta_new.step,
        source_run_id=meta_new.run_name,
        kind="checkpoint",
        anchor=False,
    )
    del pol_new

    cand_ref = None
    if bundle_ref is not None:
        pol_ref = EntityTxPolicy(bundle_ref, device="cpu", deterministic=True)
        meta_ref = pol_ref.meta
        cand_ref = Candidate(
            policy_hash=meta_ref.policy_hash,
            name=pol_ref.name,
            step=meta_ref.step,
            source_run_id=meta_ref.run_name,
            kind="checkpoint",
            anchor=False,
        )
        del pol_ref

    if args.anchors:
        anchor_lookup = dict(ALL_9_ANCHORS)
        unknown = [a for a in args.anchors if a not in anchor_lookup]
        if unknown:
            raise ValueError(f"Unknown anchor(s): {unknown}; valid: {sorted(anchor_lookup)}")
        active_all_anchors = [(a, anchor_lookup[a]) for a in args.anchors]
    else:
        active_all_anchors = ALL_9_ANCHORS if args.include_legacy_anchors else ACTIVE_FRONTIER_ANCHORS

    gpu_capable_anchors = {"external_chronos", "external_galactus"}
    if device.type == "cuda":
        active_batched_anchors = [(a, k) for a, k in active_all_anchors if a in gpu_capable_anchors]
        active_cpu_anchors = [(a, k) for a, k in active_all_anchors if a not in gpu_capable_anchors]
        run_h2h_batched = cand_ref is not None
    else:
        active_batched_anchors = [(a, k) for a, k in active_all_anchors if a == "external_chronos"]
        active_cpu_anchors = [(a, k) for a, k in active_all_anchors if a != "external_chronos"]
        run_h2h_batched = False

    if int(args.seed_pairs) < 8:
        print(f"  [WARN] --seed-pairs={args.seed_pairs} (<16g) is below AGENTS.md >=16g Gauntlet floor.", flush=True)
    if cand_ref is not None and int(args.h2h_pairs) < 15:
        print(f"  [WARN] --h2h-pairs={args.h2h_pairs} (<30g) is below AGENTS.md >=30g H2H floor.", flush=True)
    if not any(a == "external_ripple" for a, _ in active_all_anchors):
        print("  [WARN] Held-out OOD anchor external_ripple omitted from 1v1 Gauntlet.", flush=True)

    anchor_cands: dict[str, Candidate] = {}
    spec_by_hash: dict[str, str] = {cand_new.policy_hash: "candidate_new"}
    if cand_ref is not None:
        spec_by_hash[cand_ref.policy_hash] = "candidate_ref"
    for name, kind in active_all_anchors:
        h = anchor_policy_hash(name)
        anchor_cands[name] = Candidate(
            policy_hash=h, name=name, step=0,
            source_run_id="gauntlet-anchor", kind=kind, anchor=True,
        )
        spec_by_hash[h] = name

    h2h_hdr = f" + {args.h2h_pairs*2}g H2H vs {cand_ref.name}" if cand_ref is not None else ""
    tier_label = (
        f"Custom ({','.join(a for a, _ in active_all_anchors)})"
        if args.anchors
        else ("Full 9-Anchor" if args.include_legacy_anchors else "Active Frontier (Ripple/Galactus/Chronos)")
    )
    print(f"=== {tier_label} 1v1 Gauntlet{h2h_hdr} ===", flush=True)
    print(f"Candidate: {cand_new.name} (cumul_step={display_step:,}, hash={cand_new.policy_hash[:12]})", flush=True)

    cpu_matchups = [(cand_new, anchor_cands[name], args.seed_pairs) for name, _ in active_cpu_anchors]
    if cand_ref is not None and not run_h2h_batched:
        cpu_matchups.append((cand_new, cand_ref, args.h2h_pairs))
    batched_matchups: list[tuple[Candidate, Candidate, int, str, Path | None]] = [
        (cand_new, anchor_cands[name], args.seed_pairs, name.replace("external_", ""), None)
        for name, _ in active_batched_anchors
    ]
    if cand_ref is not None and run_h2h_batched:
        batched_matchups.append((cand_new, cand_ref, args.h2h_pairs, "h2h", bundle_ref))
    total_matchups = len(cpu_matchups) + len(batched_matchups)

    all_records: list[dict[str, Any]] = []
    matchup_summaries: dict[str, dict[str, Any]] = {}
    bundle_paths = {"candidate_new": str(bundle_new)}
    if bundle_ref is not None:
        bundle_paths["candidate_ref"] = str(bundle_ref)

    if cpu_matchups:
        ctx = multiprocessing.get_context("spawn")
        all_cpu_tasks: list[dict[str, Any]] = []
        matchup_slices: list[tuple[Candidate, Candidate, int, int]] = []
        for left, right, sp in cpu_matchups:
            fxs = paired_games(left, right, tournament_seed=TOURNAMENT_SEED, seed_pairs=sp)
            start_i = len(all_cpu_tasks)
            for fx in fxs:
                all_cpu_tasks.append(
                    {
                        "fx": fx,
                        "blue_spec": spec_by_hash[fx["blue_policy_hash"]],
                        "orange_spec": spec_by_hash[fx["orange_policy_hash"]],
                        "regulation_seconds": reg_seconds,
                    }
                )
            matchup_slices.append((left, right, start_i, len(all_cpu_tasks)))

        pm_cpu_t0 = time.perf_counter()
        if int(args.workers) <= 1:
            _worker_init(str(REPO_ROOT), bundle_paths)
            cpu_recs = [_run_one_fixture(t) for t in all_cpu_tasks]
        else:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=max(1, min(len(all_cpu_tasks), int(args.workers))),
                mp_context=ctx,
                initializer=_worker_init,
                initargs=(str(REPO_ROOT), bundle_paths),
            ) as pool:
                cpu_recs = list(pool.map(_run_one_fixture, all_cpu_tasks))
        cpu_wall = time.perf_counter() - pm_cpu_t0
        for idx, (left, right, s_i, e_i) in enumerate(matchup_slices, 1):
            recs = cpu_recs[s_i:e_i]
            all_records.extend(recs)
            summ = _summarize(recs)
            matchup_summaries[f"{left.name} vs {right.name}"] = summ
            print(
                f"  [{idx:2d}/{total_matchups}] {left.name} vs {right.name:36s}: "
                f"{summ['winrate']*100:5.1f}% +- {summ['se']*100:4.1f}% "
                f"({summ['wins']}-{summ['draws']}-{summ['losses']}) "
                f"g {summ['goals_for']:3d}-{summ['goals_against']:3d} "
                f"(KO {summ['kickoff_goals_for']}-{summ['kickoff_goals_against']}, "
                f"OP {summ['open_play_goals_for']}-{summ['open_play_goals_against']}) "
                f"[{cpu_wall/len(matchup_slices):5.1f}s CPU]",
                flush=True,
            )
            beh_line = format_behavioral_line(summ.get("behavioral") or {})
            if beh_line:
                print(f"      beh(Ag/Opp): {beh_line}", flush=True)

    # Lockstep GPU-batched matchups (Chronos, Galactus, H2H) preserving exact per-fixture seeds
    for b_idx, (left, right, sp, opp_kind, opp_bpath) in enumerate(batched_matchups, len(cpu_matchups) + 1):
        pm_t0 = time.perf_counter()
        fxs_b = paired_games(left, right, tournament_seed=TOURNAMENT_SEED, seed_pairs=sp)
        recs_b = _run_1v1_batched_fixtures(
            bundle_new,
            fxs_b,
            cand_new.policy_hash,
            reg_seconds,
            opp_kind=opp_kind,
            opp_bundle_path=opp_bpath,
            device=device,
        )
        all_records.extend(recs_b)
        summ_b = _summarize(recs_b)
        matchup_summaries[f"{left.name} vs {right.name}"] = summ_b
        print(
            f"  [{b_idx:2d}/{total_matchups}] {left.name} vs {right.name:36s}: "
            f"{summ_b['winrate']*100:5.1f}% +- {summ_b['se']*100:4.1f}% "
            f"({summ_b['wins']}-{summ_b['draws']}-{summ_b['losses']}) "
            f"g {summ_b['goals_for']:3d}-{summ_b['goals_against']:3d} "
            f"(KO {summ_b['kickoff_goals_for']}-{summ_b['kickoff_goals_against']}, "
            f"OP {summ_b['open_play_goals_for']}-{summ_b['open_play_goals_against']}) "
            f"[{time.perf_counter()-pm_t0:5.1f}s {device.type.upper()}]",
            flush=True,
        )
        beh_line_b = format_behavioral_line(summ_b.get("behavioral") or {})
        if beh_line_b:
            print(f"      beh(Ag/Opp): {beh_line_b}", flush=True)

    wall_s = time.perf_counter() - t0
    nexto_hash = anchor_policy_hash(RLGYM_ANCHOR_NAME)
    nexto_elo = anchor_elo_for_mode("1v1")

    with GauntletLedger(Path(args.ledger_dir), pool_id=POOL_ID) as ledger:
        ord_next = ledger.next_tournament_ordinal()
        prior_games = ledger.all_games()
        prior_cands = ledger.all_candidates()
        cand_map = {c.policy_hash: c for c in prior_cands}
        cand_map[cand_new.policy_hash] = cand_new
        if cand_ref is not None:
            cand_map[cand_ref.policy_hash] = cand_ref
        for c in anchor_cands.values():
            cand_map.setdefault(c.policy_hash, c)
        all_cands = list(cand_map.values())

        # Pin external_nexto=1102.0 whenever present in ledger history; fall back to calibrated external_ripple on fresh ledgers
        if nexto_hash in cand_map:
            bt_anchor_hash = nexto_hash
            bt_anchor_elo = nexto_elo
            bt_anchor_label = f"RLGym 1v1 Nexto = {bt_anchor_elo:.1f}"
        else:
            bt_anchor_hash = anchor_policy_hash(RLGYM_RIPPLE_ANCHOR_NAME)
            bt_anchor_elo = ripple_anchor_elo_for_mode("1v1")
            bt_anchor_label = f"Calibrated 1v1 Ripple = {bt_anchor_elo:.1f}"

        t_cands = [cand_new, *anchor_cands.values()] + ([cand_ref] if cand_ref is not None else [])
        t_id = tournament_id(POOL_ID, ord_next, t_cands)
        ratings = fit_bradley_terry(
            all_cands, [*prior_games, *all_records],
            anchor_hash=bt_anchor_hash, anchor_elo=bt_anchor_elo,
        )
        ledger.record_tournament(
            tournament_id=t_id, ordinal=ord_next, candidates=all_cands,
            spec={
                "pool_id": POOL_ID, "tournament_id": t_id,
                "kind": (
                    ("candidate_9anchor_plus_h2h" if cand_ref is not None else "candidate_9anchor")
                    if args.include_legacy_anchors
                    else ("candidate_frontier_plus_h2h" if cand_ref is not None else "candidate_frontier")
                ),
                "candidate": cand_new.name, "step": cand_new.step,
                "cumulative_step": display_step,
                "regulation_seconds": reg_seconds,
                "seed_pairs": args.seed_pairs, "h2h_pairs": args.h2h_pairs if cand_ref is not None else 0,
                "tournament_seed": TOURNAMENT_SEED, "anchor_elo": bt_anchor_elo,
                "include_legacy_anchors": bool(args.include_legacy_anchors),
            },
            games=[{k: v for k, v in r.items() if k != "behavioral_raw"} for r in all_records], ratings=ratings, anchor_hash=bt_anchor_hash, wall_seconds=wall_s,
        )
        ledger.checkpoint_wal()
        if args.snapshot_out:
            snap_manifest = ledger.export_snapshot(Path(args.snapshot_out))
            print(f"Saved crash-safe ledger snapshot -> {args.snapshot_out} (sha256={snap_manifest['sha256'][:12]})", flush=True)

    name_by_hash = {c.policy_hash: c.name for c in all_cands}
    step_cost_m = wall_s * float(args.train_sps) / 1e6
    print(
        f"\n=== Joint Bradley-Terry Elo ({bt_anchor_label}) | wall={wall_s:.1f}s "
        f"(~{step_cost_m:.1f}M train steps @ {args.train_sps/1e3:.0f}k SPS) ===",
        flush=True,
    )
    elo_table = []
    for h, info in sorted(ratings.items(), key=lambda kv: -kv[1]["elo"]):
        row = {
            "name": name_by_hash[h], "policy_hash": h,
            "elo": round(float(info["elo"]), 2), "se": round(float(info["standard_error"]), 2),
            "ci95_low": round(float(info["lower_95"]), 2), "ci95_high": round(float(info["upper_95"]), 2),
        }
        elo_table.append(row)
        print(f"  {row['name']:44s}  Elo = {row['elo']:7.1f} +- {row['se']:5.1f}  [{row['ci95_low']:7.1f}, {row['ci95_high']:7.1f}]", flush=True)

    report = {
        "candidate": {
            "name": cand_new.name, "policy_hash": cand_new.policy_hash,
            "step": cand_new.step, "cumulative_step": display_step,
            "source_run_id": cand_new.source_run_id, "bundle_path": str(bundle_new),
        },
        "wall_seconds": round(wall_s, 1),
        "games_played": len(all_records),
        "matchups": matchup_summaries,
        "joint_elo": elo_table,
    }
    out_p = Path(args.report_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {out_p}", flush=True)

    if args.push_telemetry:
        url, token = resolve_telemetry_config()
        if url and token:
            cp_payloads = [
                {
                    "policy_hash": cand_new.policy_hash,
                    "run_id": cand_new.source_run_id,
                    "step": int(cand_new.step),
                    "name": cand_new.name,
                    "kind": "checkpoint",
                    "parent_policy_hash": meta_new.parent_policy_hash or (cand_ref.policy_hash if cand_ref is not None else None),
                    "obs_schema": meta_new.obs_schema,
                    "action_schema": meta_new.action_schema,
                    "bundle_uri": str(bundle_new),
                }
            ]
            matches_payload = []
            for pair_key, stats in sorted(matchup_summaries.items()):
                _, opp_name = pair_key.split(" vs ", 1)
                if cand_ref is not None and opp_name == cand_ref.name:
                    opp_hash = cand_ref.policy_hash
                    cp_payloads.append({
                        "policy_hash": opp_hash, "run_id": cand_ref.source_run_id,
                        "step": int(cand_ref.step), "name": opp_name, "kind": "checkpoint",
                    })
                    eval_kind = "h2h"
                else:
                    opp_hash = anchor_policy_hash(opp_name)
                    cp_payloads.append({
                        "policy_hash": opp_hash, "run_id": None, "step": 0,
                        "name": opp_name, "kind": "cheese" if opp_name.startswith("cheese_") else "external",
                    })
                    eval_kind = "gauntlet"
                games = int(stats["games"])
                a_pts = float(stats["points"])
                matches_payload.append({
                    "dedup_key": f"{POOL_ID}:{cand_new.policy_hash[:12]}:{opp_hash[:12]}",
                    "policy_a_hash": cand_new.policy_hash,
                    "policy_b_hash": opp_hash,
                    "mode": "1v1", "ruleset": "regulation_180s", "suite_id": POOL_ID,
                    "eval_kind": eval_kind, "games": games,
                    "a_points": a_pts, "b_points": float(games) - a_pts,
                    "a_goals": int(stats["goals_for"]), "b_goals": int(stats["goals_against"]),
                    "a_ko_goals": int(stats["kickoff_goals_for"]), "a_open_goals": int(stats["open_play_goals_for"]),
                    "b_ko_goals": int(stats["kickoff_goals_against"]), "b_open_goals": int(stats["open_play_goals_against"]),
                    "wall_seconds": round(wall_s / float(total_matchups), 1),
                })
            ok = push_eval_matches(matches_payload, checkpoints=cp_payloads)
            print(f"Telemetry push_eval_matches ({len(matches_payload)} matchups): ok={ok}", flush=True)
        else:
            print("Telemetry URL/token not configured; skipping push.", flush=True)
    print("=== GAUNTLET_8ANCHOR_COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
