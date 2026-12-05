"""Differential parity suite: RocketSim C++ EntityObs vs pure RLBot v5 GamePacket adapter.

Exercises every car mechanics edge case at 120 Hz and runs closed-loop rollouts through
the trained Gen-2 EntityTx checkpoint (`runs/checkpoints/gen2_750m`) to quantify:
  - Per-feature max abs error across all [42, 26] EntityObs dims & all 5 Slot-7 ego fields
  - Factored policy forward KL(p_rocketsim || p_rlbotv5) & greedy action agreement
  - Irreducible simulator/schema gaps (Takeoff wheel-suspension window, worldContact floor
    scrape action_mask[32], and mid-play packet-join cold start)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from rl.eval.actor_state import (
    BOOST_PAD_COOLDOWN_BIG,
    BOOST_PAD_COOLDOWN_SMALL,
    ENTITY_COUNT,
    ENTITY_DIM,
    NUM_BOOST_PADS,
    RLBOT_TO_CANON_PAD_ORDER,
    SOCCAR_BOOST_PADS_IS_BIG,
    SOCCAR_BOOST_PADS_POS,
    ActorControlsState,
    RLBotAirState,
    RLBotGamePacket,
    RLBotMatchInfo,
    RLBotMatchPhase,
    RLBotV5StateAdapter,
    RocketSimStateAdapter,
    build_action_mask_from_actor_state,
    build_entity_obs_from_actor_state,
    build_rlbot_pad_index_map,
    default_rlbot_field_info,
    rotator_to_rotmat,
    rotmat_to_euler,
)
from rl.models.heads import (
    FACTORED_OFFSETS,
    factored_active_axis_mask,
    greedy_factored_controls,
)
from rl.zoo.bundle import load_checkpoint_bundle
from sim_core import build_snapshot_from_state, make_sim_group

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
GEN2_CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "runs" / "checkpoints" / "gen2_750m"

SLOT7_MECH_COLS: dict[str, int] = {
    "isAutoFlipping": 13,
    "jumpTime_norm": 14,
    "flipTime_norm": 15,
    "airTimeSinceJump_norm": 16,
    "handbrakeVal": 17,
}


@pytest.fixture(scope="module")
def gen2_model() -> torch.nn.Module:
    if not (GEN2_CHECKPOINT_DIR / "meta.json").is_file():
        pytest.skip(f"Gen-2 checkpoint bundle not found at {GEN2_CHECKPOINT_DIR}")
    model, _meta, _ = load_checkpoint_bundle(GEN2_CHECKPOINT_DIR, device="cpu")
    model.eval()
    return model


@dataclass
class ParityReport:
    num_samples: int
    num_takeoff_ticks: int
    num_amask32_diff_ticks: int
    overall_max_err_all: float
    overall_max_err_clean: float
    per_col_max_clean: tuple[float, ...]
    slot7_max_err_all: dict[str, float]
    slot7_max_err_clean: dict[str, float]
    mean_kl_active_clean: float
    max_kl_active_clean: float
    mean_kl_all8_clean: float
    max_kl_all8_clean: float
    mean_kl_active_all: float
    max_kl_active_all: float
    exec_agree_clean: float
    exec_agree_all: float
    full8_agree_clean: float


def _step_direct(grp: Any, buf: Any, controls_mat: np.ndarray) -> None:
    buf.controls.copy_(torch.from_numpy(controls_mat.astype(np.float32, copy=False)))
    grp.step_first_half_async()
    grp.sync()
    grp.step_second_half_async()
    grp.sync()


def _make_scripted_group(
    *,
    team_size: int,
    ball_pos: tuple[float, float, float],
    ball_vel: tuple[float, float, float],
    ball_ang: tuple[float, float, float],
    cars: list[dict[str, Any]],
    boost_pads: list[tuple[bool, float]] | None = None,
    seed: int = 101,
    no_touch_seconds: float = 0.0,
    max_episode_seconds: float = 0.0,
) -> tuple[Any, Any]:
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=team_size,
        base_seed=seed,
        num_threads=1,
        tick_skip=1,
        action_delay=0,
        no_touch_seconds=no_touch_seconds,
        max_episode_seconds=max_episode_seconds,
        collision_meshes_dir=ASSETS_DIR,
        pin_memory=False,
        use_direct_controls=True,
    )
    pads = boost_pads if boost_pads is not None else []
    snap = build_snapshot_from_state(
        team_size, team_size, 0, ball_pos, ball_vel, ball_ang, cars, pads
    )
    grp.set_setter_weights([0.0, 0.0, 1.0])
    grp.push_snapshots([snap])
    c0_pos = cars[0]["pos"]
    c0_team = cars[0]["team"]
    # SetterPool still samples mirror/swap symmetries randomly: wait until exact identity reset.
    for _ in range(64):
        grp.reset_all()
        st = grp.get_arena_state(0)
        b_ok = all(abs(st["ball"]["pos"][k] - ball_pos[k]) < 1.0 for k in range(3))
        c_ok = (
            st["cars"][0]["team"] == c0_team
            and all(abs(st["cars"][0]["pos"][k] - c0_pos[k]) < 1.0 for k in range(3))
        )
        if b_ok and c_ok:
            return grp, buf
    raise RuntimeError("Failed to obtain identity SetterPool reset")


def _evaluate_batches(
    model: torch.nn.Module,
    ent_cpp_list: list[np.ndarray],
    mask_cpp_list: list[np.ndarray],
    amask_cpp_list: list[np.ndarray],
    ent_rl_list: list[np.ndarray],
    mask_rl_list: list[np.ndarray],
    amask_rl_list: list[np.ndarray],
    takeoff_flags: list[bool],
) -> ParityReport:
    ent_cpp = np.stack(ent_cpp_list, axis=0)
    mask_cpp = np.stack(mask_cpp_list, axis=0)
    amask_cpp = np.stack(amask_cpp_list, axis=0)
    ent_rl = np.stack(ent_rl_list, axis=0)
    mask_rl = np.stack(mask_rl_list, axis=0)
    amask_rl = np.stack(amask_rl_list, axis=0)

    assert np.array_equal(mask_cpp, mask_rl), "Entity mask mismatch between C++ and RLBot v5"

    takeoff_arr = np.asarray(takeoff_flags, dtype=bool)
    amask32_diff = amask_cpp[:, 32] != amask_rl[:, 32]
    clean_mask = (~takeoff_arr) & (~amask32_diff)

    diff = np.abs(ent_cpp - ent_rl)
    overall_all = float(diff.max())
    overall_clean = float(diff[clean_mask].max()) if clean_mask.any() else 0.0
    per_col_clean = (
        tuple(float(v) for v in diff[clean_mask].max(axis=(0, 1)))
        if clean_mask.any()
        else tuple(0.0 for _ in range(ENTITY_DIM))
    )

    slot7_all: dict[str, float] = {}
    slot7_clean: dict[str, float] = {}
    for name, col in SLOT7_MECH_COLS.items():
        slot7_all[name] = float(diff[:, 7, col].max())
        slot7_clean[name] = float(diff[clean_mask, 7, col].max()) if clean_mask.any() else 0.0

    with torch.no_grad():
        tc_ent = torch.from_numpy(ent_cpp)
        tc_mask = torch.from_numpy(mask_cpp)
        tc_amask = torch.from_numpy(amask_cpp)
        tr_ent = torch.from_numpy(ent_rl)
        tr_mask = torch.from_numpy(mask_rl)
        tr_amask = torch.from_numpy(amask_rl)

        logits_cpp = model.actor_logits(tc_ent, tc_mask, tc_amask)
        logits_rl = model.actor_logits(tr_ent, tr_mask, tr_amask)

        act_cpp = factored_active_axis_mask(tc_ent, tc_amask)
        kl_active = torch.zeros((len(ent_cpp),), dtype=torch.float32)
        kl_all8 = torch.zeros((len(ent_cpp),), dtype=torch.float32)
        for k in range(8):
            s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
            lp_p = F.log_softmax(logits_cpp[:, s:e], dim=-1)
            lp_q = F.log_softmax(logits_rl[:, s:e], dim=-1)
            p_p = lp_p.exp()
            diff_lp = (lp_p - lp_q).clamp(-100.0, 100.0)
            kl_k = (p_p * diff_lp).sum(dim=-1).clamp_min(0.0)
            kl_all8 = kl_all8 + kl_k
            kl_active = kl_active + act_cpp[:, k] * kl_k

        bins_cpp, _ = greedy_factored_controls(logits_cpp)
        bins_rl, _ = greedy_factored_controls(logits_rl)
        eq_axes = (bins_cpp == bins_rl) | (act_cpp < 0.5)
        exec_match = eq_axes.all(dim=-1).numpy()
        full8_match = (bins_cpp == bins_rl).all(dim=-1).numpy()

    kl_act_np = kl_active.numpy()
    kl_all_np = kl_all8.numpy()
    c_t = torch.from_numpy(clean_mask)
    kl_act_clean = kl_act_np[clean_mask] if c_t.any() else np.zeros(1, dtype=np.float32)
    kl_all_clean = kl_all_np[clean_mask] if c_t.any() else np.zeros(1, dtype=np.float32)

    return ParityReport(
        num_samples=int(len(ent_cpp)),
        num_takeoff_ticks=int(takeoff_arr.sum()),
        num_amask32_diff_ticks=int(amask32_diff.sum()),
        overall_max_err_all=overall_all,
        overall_max_err_clean=overall_clean,
        per_col_max_clean=per_col_clean,
        slot7_max_err_all=slot7_all,
        slot7_max_err_clean=slot7_clean,
        mean_kl_active_clean=float(kl_act_clean.mean()),
        max_kl_active_clean=float(kl_act_clean.max()),
        mean_kl_all8_clean=float(kl_all_clean.mean()),
        max_kl_all8_clean=float(kl_all_clean.max()),
        mean_kl_active_all=float(kl_act_np.mean()),
        max_kl_active_all=float(kl_act_np.max()),
        exec_agree_clean=float(exec_match[clean_mask].mean()) if clean_mask.any() else 1.0,
        exec_agree_all=float(exec_match.mean()),
        full8_agree_clean=float(full8_match[clean_mask].mean()) if clean_mask.any() else 1.0,
    )


def _print_report(label: str, rep: ParityReport) -> None:
    print(
        f"\n[Parity {label}] n={rep.num_samples} "
        f"takeoff_ticks={rep.num_takeoff_ticks} amask32_diff={rep.num_amask32_diff_ticks} "
        f"max_err_clean={rep.overall_max_err_clean:.3e} max_err_all={rep.overall_max_err_all:.3e} "
        f"per_col_max={[round(v, 7) for v in rep.per_col_max_clean]} "
        f"slot7_clean={rep.slot7_max_err_clean} "
        f"mean_KL_act={rep.mean_kl_active_clean:.3e} max_KL_act={rep.max_kl_active_clean:.3e} "
        f"mean_KL_all8={rep.mean_kl_all8_clean:.3e} max_KL_all8={rep.max_kl_all8_clean:.3e} "
        f"mean_KL_act_all={rep.mean_kl_active_all:.3e} "
        f"agree_exec={rep.exec_agree_clean:.4f} agree_exec_all={rep.exec_agree_all:.4f}"
    )


def _run_scripted_120hz(
    model: torch.nn.Module,
    *,
    grp: Any,
    buf: Any,
    controls_seq: list[np.ndarray],
    ego_idx: int = 0,
    team_size: int = 1,
    quantize_boost_uint: bool = False,
    use_optional_player_flags: bool = False,
) -> ParityReport:
    adapter = RLBotV5StateAdapter(
        default_rlbot_field_info(),
        ego_player_index=ego_idx,
        pad_order="rlbot",
        use_optional_player_flags=use_optional_player_flags,
    )
    ent_cpp_l: list[np.ndarray] = []
    mask_cpp_l: list[np.ndarray] = []
    amask_cpp_l: list[np.ndarray] = []
    ent_rl_l: list[np.ndarray] = []
    mask_rl_l: list[np.ndarray] = []
    amask_rl_l: list[np.ndarray] = []
    takeoffs: list[bool] = []

    def _record(step_ctrl: ActorControlsState | None) -> None:
        gt_state = RocketSimStateAdapter.from_sim_group(grp, 0)
        pkt = RocketSimStateAdapter.project_to_rlbot_v5(
            gt_state, pad_order="rlbot", quantize_boost_uint=quantize_boost_uint
        )
        rl_state = adapter.update(pkt, ego_idx=ego_idx, ego_controls=step_ctrl, elapsed_ticks=1)
        rl_ent, rl_mask = build_entity_obs_from_actor_state(rl_state, ego_idx=ego_idx)
        rl_amask = build_action_mask_from_actor_state(rl_state.cars[ego_idx])
        is_takeoff = any(c.is_jumping and c.is_on_ground for c in gt_state.cars)
        ent_cpp_l.append(buf.entities[ego_idx].numpy().copy())
        mask_cpp_l.append(buf.entity_mask[ego_idx].numpy().copy())
        amask_cpp_l.append(buf.action_mask[ego_idx].numpy().copy())
        ent_rl_l.append(rl_ent)
        mask_rl_l.append(rl_mask)
        amask_rl_l.append(rl_amask)
        takeoffs.append(is_takeoff)

    _record(None)
    n_cars = team_size * 2
    for step_idx, mat in enumerate(controls_seq):
        assert mat.shape == (n_cars, 8)
        _step_direct(grp, buf, mat)
        c_row = mat[ego_idx]
        ego_c = ActorControlsState(
            throttle=float(c_row[0]),
            steer=float(c_row[1]),
            pitch=float(c_row[2]),
            yaw=float(c_row[3]),
            roll=float(c_row[4]),
            jump=float(c_row[5]) > 0.5,
            boost=float(c_row[6]) > 0.5,
            handbrake=float(c_row[7]) > 0.5,
        )
        _record(ego_c)
        assert len(ent_cpp_l) == step_idx + 2

    return _evaluate_batches(
        model, ent_cpp_l, mask_cpp_l, amask_cpp_l, ent_rl_l, mask_rl_l, amask_rl_l, takeoffs
    )


def _ctrl_row(
    throttle: float = 0.0,
    steer: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    roll: float = 0.0,
    jump: float = 0.0,
    boost: float = 0.0,
    handbrake: float = 0.0,
) -> np.ndarray:
    return np.array(
        [throttle, steer, pitch, yaw, roll, jump, boost, handbrake], dtype=np.float32
    )


def _pair_seq(blue: np.ndarray, orange: np.ndarray | None = None) -> np.ndarray:
    o = np.zeros(8, dtype=np.float32) if orange is None else orange
    return np.stack([blue, o], axis=0)


# ---------------------------------------------------------------------------
# 1. Geometry, Boost-Pad Ordering, and Lossless RocketSim Adapter Parity
# ---------------------------------------------------------------------------
def test_rotator_rotmat_roundtrip_and_rocketsim_parity() -> None:
    angles = [
        (0.0, 0.0, 0.0),
        (0.37, -1.25, 0.88),
        (-0.79, 2.61, -2.44),
        (math.pi * 0.4999, 1.23, -0.95),
        (-math.pi * 0.4999, -0.77, 1.42),
    ]
    for p, y, r in angles:
        snap = build_snapshot_from_state(
            1,
            1,
            0,
            (0.0, 0.0, 93.15),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            [
                {
                    "team": 0,
                    "pos": (0.0, -1000.0, 400.0),
                    "vel": (0.0, 0.0, 0.0),
                    "ang_vel": (0.0, 0.0, 0.0),
                    "pitch": p,
                    "yaw": y,
                    "roll": r,
                    "boost": 50.0,
                    "is_on_ground": False,
                },
                {
                    "team": 1,
                    "pos": (0.0, 1000.0, 17.0),
                    "vel": (0.0, 0.0, 0.0),
                    "ang_vel": (0.0, 0.0, 0.0),
                    "pitch": 0.0,
                    "yaw": 0.0,
                    "roll": 0.0,
                    "boost": 50.0,
                    "is_on_ground": True,
                },
            ],
        )
        gt = RocketSimStateAdapter.from_snapshot(snap)
        fwd, right, up = rotator_to_rotmat(p, y, r)
        np.testing.assert_allclose(fwd, gt.cars[0].forward, atol=1e-6)
        np.testing.assert_allclose(right, gt.cars[0].right, atol=1e-6)
        np.testing.assert_allclose(up, gt.cars[0].up, atol=1e-6)

        rp, ry, rr = rotmat_to_euler(gt.cars[0].forward, gt.cars[0].right, gt.cars[0].up)
        fwd2, right2, up2 = rotator_to_rotmat(rp, ry, rr)
        # Near +-90 deg pitch, float32 forward.z saturation (1 ULP ~ 6e-8) amplifies in cos(pitch).
        roundtrip_tol = 5e-5 if abs(p) > 1.56 else 1e-6
        np.testing.assert_allclose(fwd2, gt.cars[0].forward, atol=roundtrip_tol)
        np.testing.assert_allclose(right2, gt.cars[0].right, atol=roundtrip_tol)
        np.testing.assert_allclose(up2, gt.cars[0].up, atol=roundtrip_tol)


def test_boost_pad_rlbot_order_and_timer_blue_and_orange() -> None:
    fi = default_rlbot_field_info()
    assert len(fi.boost_pads) == NUM_BOOST_PADS
    pad_map = build_rlbot_pad_index_map(fi.boost_pads)
    assert pad_map == tuple(
        idx for idx, _ in sorted(enumerate(RLBOT_TO_CANON_PAD_ORDER), key=lambda p: p[1])
    )

    # Set deterministic asymmetrical cooldowns across all 34 canonical pads
    pads_in: list[tuple[bool, float]] = []
    for k in range(NUM_BOOST_PADS):
        if k % 3 == 0:
            total = (
                BOOST_PAD_COOLDOWN_BIG
                if SOCCAR_BOOST_PADS_IS_BIG[k]
                else BOOST_PAD_COOLDOWN_SMALL
            )
            pads_in.append((False, max(0.25, total - 0.3 * (k % 9 + 1))))
        else:
            pads_in.append((True, 0.0))

    cars = [
        {
            "team": 0,
            "pos": (-500.0, -1500.0, 17.0),
            "vel": (100.0, 200.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": 0.4,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 45.0,
            "is_on_ground": True,
        },
        {
            "team": 1,
            "pos": (700.0, 1900.0, 17.0),
            "vel": (-100.0, -300.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": -2.1,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 62.0,
            "is_on_ground": True,
        },
    ]
    grp, buf = _make_scripted_group(
        team_size=1,
        ball_pos=(100.0, -200.0, 93.15),
        ball_vel=(50.0, -40.0, 0.0),
        ball_ang=(0.0, 0.0, 0.0),
        cars=cars,
        boost_pads=pads_in,
    )
    gt = RocketSimStateAdapter.from_sim_group(grp, 0)
    pkt = RocketSimStateAdapter.project_to_rlbot_v5(gt, pad_order="rlbot")
    # Verify timer counts UP in RLBot packet
    for c_idx in range(NUM_BOOST_PADS):
        p_rlbot = pkt.boost_pads[pad_map[c_idx]]
        total = (
            BOOST_PAD_COOLDOWN_BIG if SOCCAR_BOOST_PADS_IS_BIG[c_idx] else BOOST_PAD_COOLDOWN_SMALL
        )
        if pads_in[c_idx][0]:
            assert p_rlbot.is_active and p_rlbot.timer == 0.0
        else:
            expected_t = total - pads_in[c_idx][1]
            assert (not p_rlbot.is_active) and abs(p_rlbot.timer - expected_t) < 1e-4

    for ego_idx in (0, 1):
        adapter = RLBotV5StateAdapter(fi, ego_player_index=ego_idx, pad_order="rlbot")
        rl_state = adapter.update(pkt, ego_idx=ego_idx)
        rl_ent, rl_mask = build_entity_obs_from_actor_state(rl_state, ego_idx=ego_idx)
        cpp_ent = buf.entities[ego_idx].numpy()
        cpp_mask = buf.entity_mask[ego_idx].numpy()
        assert np.array_equal(rl_mask, cpp_mask)
        np.testing.assert_allclose(rl_ent[8:], cpp_ent[8:], atol=1e-6)
        assert float(np.abs(rl_ent - cpp_ent).max()) < 1e-6


@pytest.mark.parametrize("team_size", [1, 2, 3])
def test_rocketsim_state_adapter_lossless_parity(team_size: int) -> None:
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=team_size,
        base_seed=404 + team_size,
        num_threads=1,
        tick_skip=4,
        action_delay=0,
        collision_meshes_dir=ASSETS_DIR,
        pin_memory=False,
    )
    grp.reset_all()
    rng = np.random.default_rng(77 + team_size)
    n_players = team_size * 2

    max_obs_diff = 0.0
    for _ in range(15):
        buf.actions.copy_(torch.from_numpy(rng.integers(0, 90, size=(n_players,), dtype=np.int32)))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()

        gt_state = RocketSimStateAdapter.from_sim_group(grp, 0)
        for ego_idx in range(n_players):
            ent_py, mask_py = build_entity_obs_from_actor_state(gt_state, ego_idx=ego_idx)
            amask_py = build_action_mask_from_actor_state(gt_state.cars[ego_idx])
            ent_cpp = buf.entities[ego_idx].numpy()
            mask_cpp = buf.entity_mask[ego_idx].numpy()
            amask_cpp = buf.action_mask[ego_idx].numpy()

            max_obs_diff = max(max_obs_diff, float(np.abs(ent_py - ent_cpp).max()))
            assert np.array_equal(mask_py, mask_cpp)
            assert np.array_equal(amask_py, amask_cpp)
    assert max_obs_diff <= 1e-6


# ---------------------------------------------------------------------------
# 2. Scripted 120 Hz Edge-Case Differential Parity Tests (Strictly RLBot v5)
# ---------------------------------------------------------------------------
def test_120hz_jumps_holds_double_jumps_and_flips(gen2_model: torch.nn.Module) -> None:
    cars = [
        {
            "team": 0,
            "pos": (-100.0, -2500.0, 17.0),
            "vel": (0.0, 700.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": math.pi / 2.0,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 50.0,
            "is_on_ground": True,
        },
        {
            "team": 1,
            "pos": (1200.0, 2500.0, 17.0),
            "vel": (0.0, 0.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": -math.pi / 2.0,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 50.0,
            "is_on_ground": True,
        },
    ]
    grp, buf = _make_scripted_group(
        team_size=1,
        ball_pos=(2000.0, 0.0, 93.15),
        ball_vel=(0.0, 0.0, 0.0),
        ball_ang=(0.0, 0.0, 0.0),
        cars=cars,
    )
    seq: list[np.ndarray] = []
    # Phase A: short 2-tick jump tap + air drift + fast double jump + immediate bounce jump
    seq += [_pair_seq(_ctrl_row(throttle=1.0, jump=1.0)) for _ in range(2)]
    seq += [_pair_seq(_ctrl_row(throttle=1.0, jump=0.0)) for _ in range(18)]
    seq += [_pair_seq(_ctrl_row(throttle=1.0, jump=1.0)) for _ in range(3)]
    seq += [_pair_seq(_ctrl_row(throttle=1.0, jump=0.0)) for _ in range(145)]
    # Bounce-edge jump near landing + settle
    seq += [_pair_seq(_ctrl_row(throttle=1.0, jump=1.0)) for _ in range(3)]
    seq += [_pair_seq(_ctrl_row(throttle=1.0, jump=0.0)) for _ in range(230)]
    # Phase B: grounded full 26-tick jump hold + directional flip (diagonal forward-left) + land
    seq += [_pair_seq(_ctrl_row(throttle=1.0, jump=1.0)) for _ in range(26)]
    seq += [_pair_seq(_ctrl_row(throttle=1.0, jump=0.0)) for _ in range(20)]
    seq += [_pair_seq(_ctrl_row(throttle=1.0, pitch=-1.0, yaw=-0.5, jump=1.0)) for _ in range(3)]
    seq += [_pair_seq(_ctrl_row(throttle=1.0, jump=0.0)) for _ in range(140)]

    rep = _run_scripted_120hz(gen2_model, grp=grp, buf=buf, controls_seq=seq, ego_idx=0)
    _print_report("scripted_jumps_flips", rep)
    assert rep.overall_max_err_clean < 2.5e-4
    for k, v in rep.slot7_max_err_clean.items():
        assert v < 1e-5, f"Slot7 {k} error too high: {v}"
    assert rep.mean_kl_active_clean < 1e-6
    assert rep.max_kl_active_clean < 1e-4
    assert rep.exec_agree_clean >= 0.999


def test_120hz_handbrake_and_wavedash(gen2_model: torch.nn.Module) -> None:
    cars = [
        {
            "team": 0,
            "pos": (0.0, -3200.0, 17.0),
            "vel": (0.0, 1100.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": math.pi / 2.0,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 40.0,
            "is_on_ground": True,
        },
        {
            "team": 1,
            "pos": (-1500.0, 3200.0, 17.0),
            "vel": (0.0, 0.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": -math.pi / 2.0,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 40.0,
            "is_on_ground": True,
        },
    ]
    grp, buf = _make_scripted_group(
        team_size=1,
        ball_pos=(-2500.0, 0.0, 93.15),
        ball_vel=(0.0, 0.0, 0.0),
        ball_ang=(0.0, 0.0, 0.0),
        cars=cars,
    )
    seq: list[np.ndarray] = []
    # Handbrake ramp up + partial decay + wavedash + handbrake slide
    seq += [_pair_seq(_ctrl_row(throttle=1.0, steer=1.0, handbrake=1.0)) for _ in range(30)]
    seq += [_pair_seq(_ctrl_row(throttle=1.0, steer=0.0, handbrake=0.0)) for _ in range(25)]
    seq += [_pair_seq(_ctrl_row(throttle=1.0, jump=1.0)) for _ in range(2)]
    seq += [_pair_seq(_ctrl_row(pitch=1.0, jump=0.0)) for _ in range(12)]
    seq += [_pair_seq(_ctrl_row(pitch=-1.0, jump=0.0)) for _ in range(22)]
    wd_ctrl = _ctrl_row(throttle=1.0, pitch=-1.0, jump=1.0, handbrake=1.0)
    seq += [_pair_seq(wd_ctrl) for _ in range(3)]
    seq += [_pair_seq(_ctrl_row(throttle=1.0, handbrake=1.0)) for _ in range(45)]
    seq += [_pair_seq(_ctrl_row(throttle=1.0, handbrake=0.0)) for _ in range(70)]

    rep = _run_scripted_120hz(gen2_model, grp=grp, buf=buf, controls_seq=seq, ego_idx=0)
    _print_report("scripted_handbrake_wavedash", rep)
    assert rep.overall_max_err_clean < 2.5e-4
    for k, v in rep.slot7_max_err_clean.items():
        assert v < 1e-5, f"Slot7 {k} error too high: {v}"
    assert rep.mean_kl_active_clean < 1e-6
    assert rep.exec_agree_clean >= 0.995


def test_120hz_ceiling_drop_without_jump_and_turtle_autoflip(
    gen2_model: torch.nn.Module,
) -> None:
    # Part 1: Ceiling drop without jumping (>1.25s in air preserving flip, then late flip)
    cars_drop = [
        {
            "team": 0,
            "pos": (0.0, -500.0, 1950.0),
            "vel": (0.0, 350.0, -40.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": math.pi / 2.0,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 50.0,
            "is_on_ground": False,
            "has_jumped": False,
        },
        {
            "team": 1,
            "pos": (-1500.0, 3000.0, 17.0),
            "vel": (0.0, 0.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": -math.pi / 2.0,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 50.0,
            "is_on_ground": True,
        },
    ]
    grp, buf = _make_scripted_group(
        team_size=1,
        ball_pos=(2500.0, 0.0, 93.15),
        ball_vel=(0.0, 0.0, 0.0),
        ball_ang=(0.0, 0.0, 0.0),
        cars=cars_drop,
    )
    seq_drop: list[np.ndarray] = [_pair_seq(_ctrl_row(throttle=1.0)) for _ in range(175)]
    # Late flip after > 1.45s fall (would be illegal if hasJumped were wrongly True!)
    seq_drop += [_pair_seq(_ctrl_row(pitch=-1.0, jump=1.0)) for _ in range(3)]
    seq_drop += [_pair_seq(_ctrl_row(throttle=1.0)) for _ in range(60)]
    rep_drop = _run_scripted_120hz(gen2_model, grp=grp, buf=buf, controls_seq=seq_drop, ego_idx=0)
    _print_report("scripted_ceiling_drop", rep_drop)
    assert rep_drop.overall_max_err_clean < 2.5e-4
    for k, v in rep_drop.slot7_max_err_clean.items():
        assert v < 1e-5, f"Ceiling drop Slot7 {k}: {v}"
    assert rep_drop.mean_kl_active_clean < 1e-6

    # Part 2: Turtle upside-down auto-flip on Orange car (ego_idx=1) after landing flipped
    cars_turtle = [
        {
            "team": 0,
            "pos": (-1800.0, -3000.0, 17.0),
            "vel": (0.0, 0.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": math.pi / 2.0,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 50.0,
            "is_on_ground": True,
        },
        {
            "team": 1,
            "pos": (0.0, 1000.0, 38.0),
            "vel": (0.0, 0.0, -40.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": -math.pi / 2.0,
            "pitch": 0.0,
            "roll": math.pi - 0.12,
            "boost": 30.0,
            "is_on_ground": False,
            "has_jumped": False,
        },
    ]
    grp_t, buf_t = _make_scripted_group(
        team_size=1,
        ball_pos=(2500.0, 0.0, 93.15),
        ball_vel=(0.0, 0.0, 0.0),
        ball_ang=(0.0, 0.0, 0.0),
        cars=cars_turtle,
    )
    seq_turtle: list[np.ndarray] = [_pair_seq(_ctrl_row(), _ctrl_row()) for _ in range(30)]
    seq_turtle += [_pair_seq(_ctrl_row(), _ctrl_row(jump=1.0)) for _ in range(3)]
    seq_turtle += [_pair_seq(_ctrl_row(), _ctrl_row(jump=0.0)) for _ in range(80)]
    rep_turtle = _run_scripted_120hz(
        gen2_model, grp=grp_t, buf=buf_t, controls_seq=seq_turtle, ego_idx=1
    )
    _print_report("scripted_turtle_autoflip", rep_turtle)
    assert rep_turtle.slot7_max_err_clean["isAutoFlipping"] < 1e-6
    assert rep_turtle.overall_max_err_clean < 2e-5
    assert rep_turtle.mean_kl_active_clean < 1e-6


def test_120hz_supersonic_pad_pickups_and_demo_respawn(gen2_model: torch.nn.Module) -> None:
    # Part 1: Supersonic entry/exit + big/small pad pickups (Orange car ego=1, Blue car=0)
    cars_ss = [
        {
            "team": 0,
            "pos": (0.0, -3700.0, 17.0),
            "vel": (0.0, -900.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": -math.pi / 2.0,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 30.0,
            "is_on_ground": True,
        },
        {
            "team": 1,
            "pos": (3072.0, 2900.0, 17.0),
            "vel": (0.0, 1950.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": math.pi / 2.0,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 95.0,
            "is_on_ground": True,
        },
    ]
    grp, buf = _make_scripted_group(
        team_size=1,
        ball_pos=(-2500.0, 0.0, 93.15),
        ball_vel=(0.0, 0.0, 0.0),
        ball_ang=(0.0, 0.0, 0.0),
        cars=cars_ss,
    )
    seq_ss: list[np.ndarray] = []
    # Accelerate past 2200 uu/s over big pad (3072, 4096) while Blue hits small pad (0, -4240)
    ss_ctrl = _pair_seq(_ctrl_row(throttle=1.0), _ctrl_row(throttle=1.0, boost=1.0))
    seq_ss += [ss_ctrl for _ in range(70)]
    # Brake & drop out of supersonic for > 1.0s
    seq_ss += [_pair_seq(_ctrl_row(throttle=-1.0), _ctrl_row(throttle=-1.0)) for _ in range(140)]
    rep_ss = _run_scripted_120hz(gen2_model, grp=grp, buf=buf, controls_seq=seq_ss, ego_idx=1)
    _print_report("scripted_supersonic_pads", rep_ss)
    assert rep_ss.overall_max_err_clean < 2e-5
    assert rep_ss.mean_kl_active_clean < 1e-6

    # Part 2: Real supersonic demo on Blue (ego_idx=0) while holding handbrake + full 3s respawn
    cars_demo = [
        {
            "team": 0,
            "pos": (0.0, 0.0, 17.0),
            "vel": (0.0, 0.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": math.pi / 2.0,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 20.0,
            "is_on_ground": True,
        },
        {
            "team": 1,
            "pos": (0.0, -320.0, 17.0),
            "vel": (0.0, 2300.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": math.pi / 2.0,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 100.0,
            "is_on_ground": True,
            "is_supersonic": True,
        },
    ]
    grp_d, buf_d = _make_scripted_group(
        team_size=1,
        ball_pos=(2500.0, 2500.0, 93.15),
        ball_vel=(0.0, 0.0, 0.0),
        ball_ang=(0.0, 0.0, 0.0),
        cars=cars_demo,
    )
    seq_demo: list[np.ndarray] = []
    # Hold handbrake for 40 ticks (ramps up + crosses collision/demo), toggle during 3s respawn,
    # then release/re-press post-respawn (420 ticks total = 3.5s)
    for t in range(420):
        hb = 1.0 if t < 200 else 0.0
        seq_demo.append(_pair_seq(_ctrl_row(handbrake=hb), _ctrl_row(throttle=1.0, boost=1.0)))
    rep_demo = _run_scripted_120hz(
        gen2_model, grp=grp_d, buf=buf_d, controls_seq=seq_demo, ego_idx=0
    )
    _print_report("scripted_demo_respawn", rep_demo)
    assert rep_demo.slot7_max_err_clean["handbrakeVal"] < 1e-5
    assert rep_demo.overall_max_err_clean < 2e-5
    assert rep_demo.mean_kl_active_clean < 1e-6


# ---------------------------------------------------------------------------
# 3. Packet Drops, Kickoff/Goal Resets, and Mid-Play Cold Start Recovery
# ---------------------------------------------------------------------------
def test_packet_drops_resets_and_midplay_cold_start(gen2_model: torch.nn.Module) -> None:
    # Packet drop (30 Hz packets = elapsed_ticks=4 with 4-tick 120 Hz ego control history) +
    # Countdown/GoalScored reset
    cars = [
        {
            "team": 0,
            "pos": (-100.0, -2500.0, 17.0),
            "vel": (0.0, 650.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": math.pi / 2.0,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 80.0,
            "is_on_ground": True,
        },
        {
            "team": 1,
            "pos": (1200.0, 2500.0, 17.0),
            "vel": (0.0, 0.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": -math.pi / 2.0,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 80.0,
            "is_on_ground": True,
        },
    ]
    grp, buf = _make_scripted_group(
        team_size=1,
        ball_pos=(2500.0, 0.0, 93.15),
        ball_vel=(0.0, 0.0, 0.0),
        ball_ang=(0.0, 0.0, 0.0),
        cars=cars,
    )
    seq: list[np.ndarray] = []
    seq += [_pair_seq(_ctrl_row(throttle=1.0, handbrake=1.0)) for _ in range(12)]
    seq += [_pair_seq(_ctrl_row(throttle=1.0, jump=1.0, handbrake=1.0)) for _ in range(10)]
    seq += [_pair_seq(_ctrl_row(throttle=1.0, jump=0.0, handbrake=0.0)) for _ in range(14)]
    seq += [_pair_seq(_ctrl_row(throttle=1.0, pitch=-1.0, jump=1.0)) for _ in range(4)]
    seq += [_pair_seq(_ctrl_row(throttle=1.0, boost=1.0)) for _ in range(100)]

    adapter = RLBotV5StateAdapter(
        default_rlbot_field_info(),
        ego_player_index=0,
        use_optional_player_flags=False,
    )
    gt0 = RocketSimStateAdapter.from_sim_group(grp, 0)
    pkt0 = RocketSimStateAdapter.project_to_rlbot_v5(gt0, pad_order="rlbot")
    adapter.update(pkt0, ego_idx=0, elapsed_ticks=0)

    ent_cpp_l: list[np.ndarray] = []
    mask_cpp_l: list[np.ndarray] = []
    amask_cpp_l: list[np.ndarray] = []
    ent_rl_l: list[np.ndarray] = []
    mask_rl_l: list[np.ndarray] = []
    amask_rl_l: list[np.ndarray] = []
    takeoffs: list[bool] = []

    for base in range(0, len(seq), 4):
        chunk = seq[base : base + 4]
        hist: list[ActorControlsState] = []
        for mat in chunk:
            _step_direct(grp, buf, mat)
            r = mat[0]
            hist.append(
                ActorControlsState(
                    throttle=float(r[0]),
                    steer=float(r[1]),
                    pitch=float(r[2]),
                    yaw=float(r[3]),
                    roll=float(r[4]),
                    jump=float(r[5]) > 0.5,
                    boost=float(r[6]) > 0.5,
                    handbrake=float(r[7]) > 0.5,
                )
            )
        gt = RocketSimStateAdapter.from_sim_group(grp, 0)
        pkt = RocketSimStateAdapter.project_to_rlbot_v5(gt, pad_order="rlbot")
        rl_state = adapter.update(pkt, ego_idx=0, ego_controls=hist, elapsed_ticks=len(chunk))
        rl_ent, rl_mask = build_entity_obs_from_actor_state(rl_state, ego_idx=0)
        rl_amask = build_action_mask_from_actor_state(rl_state.cars[0])
        ent_cpp_l.append(buf.entities[0].numpy().copy())
        mask_cpp_l.append(buf.entity_mask[0].numpy().copy())
        amask_cpp_l.append(buf.action_mask[0].numpy().copy())
        ent_rl_l.append(rl_ent)
        mask_rl_l.append(rl_mask)
        amask_rl_l.append(rl_amask)
        takeoffs.append(bool(gt.cars[0].is_jumping and gt.cars[0].is_on_ground))

    rep_drop = _evaluate_batches(
        gen2_model, ent_cpp_l, mask_cpp_l, amask_cpp_l, ent_rl_l, mask_rl_l, amask_rl_l, takeoffs
    )
    _print_report("packet_drop_30hz", rep_drop)
    assert rep_drop.overall_max_err_clean < 2e-5
    for k, v in rep_drop.slot7_max_err_clean.items():
        assert v < 1e-5, f"Packet-drop Slot7 {k}: {v}"
    assert rep_drop.mean_kl_active_clean < 1e-6

    # Verify GoalScored / Countdown match-phase reset clears all ego mechanics timers cleanly
    grp.reset_all()
    gt_reset = RocketSimStateAdapter.from_sim_group(grp, 0)
    pkt_goal = RocketSimStateAdapter.project_to_rlbot_v5(
        gt_reset, match_phase=RLBotMatchPhase.GoalScored, seconds_elapsed=99.0
    )
    st_goal = adapter.update(pkt_goal, ego_idx=0, elapsed_ticks=1)
    assert st_goal.cars[0].jump_time == 0.0
    assert st_goal.cars[0].flip_time == 0.0
    assert st_goal.cars[0].air_time_since_jump == 0.0
    assert st_goal.cars[0].handbrake_val == 0.0
    assert not st_goal.cars[0].is_auto_flipping

    # Verify duplicate frame_num with elapsed_ticks=None returns cached state safely
    st_dup = adapter.update(pkt_goal, ego_idx=0)
    assert st_dup is st_goal

    # Mid-play packet-join cold start: attach adapter mid-flight after 35 ticks of jump+flip+hb
    grp_cold, buf_cold = _make_scripted_group(
        team_size=1,
        ball_pos=(2500.0, 0.0, 93.15),
        ball_vel=(0.0, 0.0, 0.0),
        ball_ang=(0.0, 0.0, 0.0),
        cars=cars,
    )
    warm_flip = _pair_seq(_ctrl_row(throttle=1.0, handbrake=1.0, pitch=-1.0, jump=1.0))
    warm_seq = (
        [_pair_seq(_ctrl_row(throttle=1.0, handbrake=1.0, jump=1.0)) for _ in range(18)]
        + [_pair_seq(_ctrl_row(throttle=1.0, handbrake=1.0, jump=0.0)) for _ in range(8)]
        + [warm_flip for _ in range(9)]
    )
    for mat in warm_seq:
        _step_direct(grp_cold, buf_cold, mat)

    cold_adapter = RLBotV5StateAdapter(
        default_rlbot_field_info(), ego_player_index=0, use_optional_player_flags=False
    )
    gt_mid = RocketSimStateAdapter.from_sim_group(grp_cold, 0)
    pkt_mid = RocketSimStateAdapter.project_to_rlbot_v5(gt_mid)
    st_mid = cold_adapter.update(pkt_mid, ego_idx=0)
    ent_mid, mask_mid = build_entity_obs_from_actor_state(st_mid, ego_idx=0)
    amask_mid = build_action_mask_from_actor_state(st_mid.cars[0])
    cold_rep = _evaluate_batches(
        gen2_model,
        [buf_cold.entities[0].numpy().copy()],
        [buf_cold.entity_mask[0].numpy().copy()],
        [buf_cold.action_mask[0].numpy().copy()],
        [ent_mid],
        [mask_mid],
        [amask_mid],
        [False],
    )
    print(
        f"\n[ColdStart mid-flip+hb] max_err={cold_rep.overall_max_err_all:.4f} "
        f"slot7={cold_rep.slot7_max_err_all} "
        f"KL_act={cold_rep.mean_kl_active_all:.4e} agree={cold_rep.exec_agree_all:.4f}"
    )
    # Bounded transient cold-start mismatch on unknown prior jumpTime/flipTime/handbrakeVal
    assert cold_rep.overall_max_err_all > 0.05

    # Step 120 ticks to landing + 0.5s ground settle (handbrake released): must converge to < 1e-5
    for _ in range(150):
        _step_direct(grp_cold, buf_cold, _pair_seq(_ctrl_row(throttle=1.0, handbrake=0.0)))
        gt_c = RocketSimStateAdapter.from_sim_group(grp_cold, 0)
        pkt_c = RocketSimStateAdapter.project_to_rlbot_v5(gt_c)
        st_c = cold_adapter.update(
            pkt_c, ego_idx=0, ego_controls=ActorControlsState(throttle=1.0), elapsed_ticks=1
        )
    ent_settled, _ = build_entity_obs_from_actor_state(st_c, ego_idx=0)
    settled_err = float(np.abs(ent_settled - buf_cold.entities[0].numpy()).max())
    assert settled_err < 1e-5, f"Cold start failed to converge after landing: {settled_err}"


# ---------------------------------------------------------------------------
# 4. Closed-Loop Gen-2 EntityTx Rollout Parity Across 1v1, 2v2, and 3v3
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("team_size", "ego_idx", "num_ticks"),
    [
        (1, 0, 360),
        (1, 1, 360),
        (2, 2, 240),
        (3, 4, 240),
    ],
)
def test_120hz_closed_loop_gen2_parity_modes(
    gen2_model: torch.nn.Module,
    team_size: int,
    ego_idx: int,
    num_ticks: int,
) -> None:
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=team_size,
        base_seed=900 + team_size * 17 + ego_idx,
        num_threads=1,
        tick_skip=1,
        action_delay=0,
        no_touch_seconds=0.0,
        max_episode_seconds=3.0,
        collision_meshes_dir=ASSETS_DIR,
        pin_memory=False,
        use_direct_controls=True,
    )
    grp.reset_all()
    n_players = team_size * 2
    adapter = RLBotV5StateAdapter(
        default_rlbot_field_info(),
        ego_player_index=ego_idx,
        pad_order="rlbot",
        use_optional_player_flags=False,
    )

    ent_cpp_l: list[np.ndarray] = []
    mask_cpp_l: list[np.ndarray] = []
    amask_cpp_l: list[np.ndarray] = []
    ent_rl_l: list[np.ndarray] = []
    mask_rl_l: list[np.ndarray] = []
    amask_rl_l: list[np.ndarray] = []
    takeoffs: list[bool] = []

    held_controls = np.zeros((n_players, 8), dtype=np.float32)

    def _capture_step(ego_ctrl: ActorControlsState | None) -> None:
        gt_state = RocketSimStateAdapter.from_sim_group(grp, 0)
        pkt = RocketSimStateAdapter.project_to_rlbot_v5(gt_state, pad_order="rlbot")
        rl_state = adapter.update(pkt, ego_idx=ego_idx, ego_controls=ego_ctrl, elapsed_ticks=1)
        rl_ent, rl_mask = build_entity_obs_from_actor_state(rl_state, ego_idx=ego_idx)
        rl_amask = build_action_mask_from_actor_state(rl_state.cars[ego_idx])
        is_takeoff = any(c.is_jumping and c.is_on_ground for c in gt_state.cars)
        ent_cpp_l.append(buf.entities[ego_idx].numpy().copy())
        mask_cpp_l.append(buf.entity_mask[ego_idx].numpy().copy())
        amask_cpp_l.append(buf.action_mask[ego_idx].numpy().copy())
        ent_rl_l.append(rl_ent)
        mask_rl_l.append(rl_mask)
        amask_rl_l.append(rl_amask)
        takeoffs.append(is_takeoff)

    _capture_step(None)
    for t in range(num_ticks):
        # Update policy every 8 ticks (15 Hz Gen-2 training cadence) while stepping sim at 120 Hz
        if t % 8 == 0:
            with torch.no_grad():
                logits = gen2_model.actor_logits(buf.entities, buf.entity_mask, buf.action_mask)
                _, ctrls = greedy_factored_controls(logits)
            held_controls = ctrls.numpy().copy()
        _step_direct(grp, buf, held_controls)
        r = held_controls[ego_idx]
        ego_ctrl = ActorControlsState(
            throttle=float(r[0]),
            steer=float(r[1]),
            pitch=float(r[2]),
            yaw=float(r[3]),
            roll=float(r[4]),
            jump=float(r[5]) > 0.5,
            boost=float(r[6]) > 0.5,
            handbrake=float(r[7]) > 0.5,
        )
        _capture_step(ego_ctrl)

    rep = _evaluate_batches(
        gen2_model, ent_cpp_l, mask_cpp_l, amask_cpp_l, ent_rl_l, mask_rl_l, amask_rl_l, takeoffs
    )
    _print_report(f"{team_size}v{team_size} ego={ego_idx}", rep)

    assert rep.overall_max_err_clean < 2.5e-4
    for k, v in rep.slot7_max_err_clean.items():
        assert v < 1e-5, f"{team_size}v{team_size} ego={ego_idx} Slot7 {k}: {v}"
    assert rep.mean_kl_active_clean < 1e-5
    assert rep.mean_kl_all8_clean < 1e-4
    assert rep.exec_agree_clean >= 0.999
    assert rep.exec_agree_all >= 0.985
