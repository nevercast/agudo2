"""Tests for the 2v2/3v3 Cross-Pitch Passing Reverse-Curriculum Miner."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.config import ModelConfig
from rl.curriculum.dataset import StateTrajectory, load_snapshot_bank, save_snapshot_bank
from rl.curriculum.passing_miner import (
    PassFrame,
    PassingMinerConfig,
    benchmark_passing_spacings,
    collect_passing_events_live,
    detect_ball_touches_from_frames,
    mine_passing_events_from_frames,
    mine_passing_events_from_trajectories,
    select_and_expand_passing_rungs,
)
from rl.eval.fast_batch import BatchedEvalContext
from rl.models import ActorCriticEntityTx
from rl.zoo.bundle import save_checkpoint_bundle
from sim_core import ArenaSnapshot, build_snapshot_from_state


def _make_2v2_snap(
    *,
    tick_count: int,
    ball_pos: tuple[float, float, float],
    ball_vel: tuple[float, float, float],
    blue_pos: list[tuple[float, float, float]],
    orange_pos: list[tuple[float, float, float]],
) -> ArenaSnapshot:
    cars = []
    for p in blue_pos:
        cars.append(
            {
                "team": 0,
                "pos": p,
                "vel": (0.0, 400.0, 0.0),
                "ang_vel": (0.0, 0.0, 0.0),
                "yaw": 1.57,
                "pitch": 0.0,
                "roll": 0.0,
                "boost": 50.0,
                "is_on_ground": p[2] <= 25.0,
                "has_jumped": False,
                "has_double_jumped": False,
                "has_flipped": False,
                "is_demoed": False,
                "demo_respawn_timer": 0.0,
                "is_supersonic": False,
            }
        )
    for p in orange_pos:
        cars.append(
            {
                "team": 1,
                "pos": p,
                "vel": (0.0, -400.0, 0.0),
                "ang_vel": (0.0, 0.0, 0.0),
                "yaw": -1.57,
                "pitch": 0.0,
                "roll": 0.0,
                "boost": 50.0,
                "is_on_ground": p[2] <= 25.0,
                "has_jumped": False,
                "has_double_jumped": False,
                "has_flipped": False,
                "is_demoed": False,
                "demo_respawn_timer": 0.0,
                "is_supersonic": False,
            }
        )
    return build_snapshot_from_state(
        num_blue=len(blue_pos),
        num_orange=len(orange_pos),
        tick_count=tick_count,
        ball_pos=ball_pos,
        ball_vel=ball_vel,
        ball_ang_vel=(0.0, 0.0, 0.0),
        cars=cars,
    )


def _synth_2v2_pass_frames(
    *,
    n_steps: int = 110,
    pass_step: int = 45,
    recv_step: int = 63,  # +1.2s at 15Hz
    x_a: float = -1600.0,
    x_b: float = 1000.0,  # lateral span = 2600 >= 1800
    peak_z: float = 120.0,
    shot_after_recv: bool = True,
    intercept_step: int | None = None,
    v_curve: list[float] | None = None,
) -> list[PassFrame]:
    """Synthesize a clean 2v2 trajectory with Teammate 0 -> Teammate 1 cross-pitch pass."""
    frames: list[PassFrame] = []
    for t in range(n_steps):
        if t < pass_step:
            bx = x_a
            by = 1500.0
            bz = 93.0
            bvx, bvy, bvz = 0.0, 200.0, 0.0
            b0_pos = (x_a - 120.0 if t < pass_step - 1 else x_a - 80.0, by - 120.0, 17.5)
            b1_pos = (x_b + 100.0, 2700.0, 17.5)
        elif t < recv_step:
            alpha = (t - pass_step) / float(max(1, recv_step - pass_step))
            bx = x_a + alpha * (x_b - x_a)
            by = 1500.0 + alpha * 1200.0
            bz = 93.0 + math_sin_arc(alpha) * (peak_z - 93.0)
            bvx = (x_b - x_a) / ((recv_step - pass_step) / 15.0)
            bvy = 1000.0
            bvz = 0.0
            b0_pos = (x_a, 1600.0, 17.5)
            b1_pos = (x_b + 80.0, 2700.0, max(17.5, peak_z - 40.0) if t >= recv_step - 2 else 17.5)
        else:
            dt_after = (t - recv_step) / 15.0
            if shot_after_recv:
                bvx, bvy, bvz = -600.0, 2200.0, 0.0
            else:
                # Sideways/non-shot tap unless goal or +Delta V confirms it
                bvx, bvy, bvz = 400.0, 150.0, 0.0
            bx = x_b + bvx * dt_after
            by = 2700.0 + bvy * dt_after
            bz = 93.0 if peak_z < 250.0 else max(93.0, peak_z - 200.0 * dt_after)
            b0_pos = (x_a, 2200.0, 17.5)
            b1_pos = (x_b + 80.0, 2650.0, max(17.5, peak_z - 30.0) if t <= recv_step + 1 else 17.5)

        o0_pos = (0.0, 4200.0, 17.5)
        o1_pos = (-600.0, 3800.0, 17.5)
        if intercept_step is not None and abs(t - intercept_step) <= 1:
            o1_pos = (bx, by, bz)
            if t >= intercept_step:
                bvx, bvy, bvz = 0.0, -900.0, 0.0

        snap = _make_2v2_snap(
            tick_count=t * 8,
            ball_pos=(bx, by, bz),
            ball_vel=(bvx, bvy, bvz),
            blue_pos=[b0_pos, b1_pos],
            orange_pos=[o0_pos, o1_pos],
        )
        frames.append(
            PassFrame(
                snapshot=snap,
                ball_pos=(bx, by, bz),
                ball_vel=(bvx, bvy, bvz),
                car_pos=[b0_pos, b1_pos, o0_pos, o1_pos],
                num_blue=2,
                num_orange=2,
                v_blue=v_curve[t] if v_curve is not None else None,
            )
        )
    return frames


def math_sin_arc(alpha: float) -> float:
    import math

    return math.sin(math.pi * alpha)


def test_detect_ground_and_air_cross_pitch_passes_and_rungs(tmp_path: Path) -> None:
    cfg = PassingMinerConfig(
        team_size=2,
        rewind_offsets_s=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
        pair_mirror=True,
        pair_team_swap=True,
    )

    # 1) Ground pass (max_z < 250) confirmed by shot toward Orange net
    g_frames = _synth_2v2_pass_frames(peak_z=120.0, shot_after_recv=True)
    touches = detect_ball_touches_from_frames(g_frames, dt=cfg.sample_dt, cfg=cfg)
    assert len(touches) >= 2
    g_evs, _ = mine_passing_events_from_frames(g_frames, dt=cfg.sample_dt, cfg=cfg, source="g")
    assert len(g_evs) == 1
    assert g_evs[0].category == "ground_pass"
    assert g_evs[0].team == 0
    assert g_evs[0].lateral_span_x >= 1800.0
    assert g_evs[0].shot_step is not None
    assert sorted(g_evs[0].rungs.keys()) == [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

    # 2) Air pass (max_z >= 250) confirmed via StateTrajectory +Delta V (>= 0.18) without shot
    v_curve = [0.05] * 110
    for k in range(65, 95):
        v_curve[k] = 0.32  # +0.27 >= 0.18 within 2.5s of recv_step=63
    air_frames = _synth_2v2_pass_frames(peak_z=460.0, shot_after_recv=False, v_curve=v_curve)
    air_traj = StateTrajectory(
        snapshots=[f.snapshot for f in air_frames],
        goal_outcome=0,
        sample_dt=cfg.sample_dt,
        source_id="air_traj",
    )
    # Also feed via mine_passing_events_from_frames (with v_blue) and StateTrajectory (goal-confirmed)
    air_evs, _ = mine_passing_events_from_frames(air_frames, dt=cfg.sample_dt, cfg=cfg, source="a")
    assert len(air_evs) == 1
    assert air_evs[0].category == "air_pass"
    assert air_evs[0].delta_v == pytest.approx(0.27, abs=1e-5)

    goal_traj = StateTrajectory(
        snapshots=[f.snapshot for f in _synth_2v2_pass_frames(n_steps=80, peak_z=380.0, shot_after_recv=False)],
        goal_outcome=1,
        sample_dt=cfg.sample_dt,
        source_id="goal_traj",
    )
    traj_evs, total_fr, _ = mine_passing_events_from_trajectories([air_traj, goal_traj], cfg)
    assert total_fr == 110 + 80
    assert any(e.category == "air_pass" and e.goal_confirmed for e in traj_evs)

    # 3) Rejection cases: narrow span (<1800) and opponent interception
    narrow_frames = _synth_2v2_pass_frames(x_a=-400.0, x_b=400.0, shot_after_recv=True)
    narrow_evs, _ = mine_passing_events_from_frames(narrow_frames, dt=cfg.sample_dt, cfg=cfg, source="n")
    assert narrow_evs == []

    broken_frames = _synth_2v2_pass_frames(intercept_step=54, shot_after_recv=True)
    broken_evs, _ = mine_passing_events_from_frames(broken_frames, dt=cfg.sample_dt, cfg=cfg, source="b")
    assert broken_evs == []

    # 4) Expand 6 rungs x 4-way Klein symmetry and verify metadata + AG2BANK1 round-trip
    bank, stats, meta = select_and_expand_passing_rungs(
        g_evs + air_evs, cfg, frames_scanned=220, touches_detected=4
    )
    assert stats.selected_events == 2
    assert stats.category_counts_selected == {"ground_pass": 1, "air_pass": 1}
    assert stats.final_bank_size == 2 * 6 * 4  # 48
    assert len(meta["snapshot_rung_offsets_s"]) == 48
    assert meta["rung_counts"] == {"0.5": 8, "1": 8, "1.5": 8, "2": 8, "2.5": 8, "3": 8}
    for snap in bank:
        assert snap.num_blue == 2 and snap.num_orange == 2

    out_path = tmp_path / "passing_test.bin"
    save_snapshot_bank(out_path, bank, metadata=meta)
    loaded, loaded_meta = load_snapshot_bank(out_path)
    assert len(loaded) == 48
    assert loaded_meta["rewind_offsets_s"] == [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]


def test_passing_miner_asymmetric_2v3_preserves_team_sizes() -> None:
    cfg = PassingMinerConfig(
        team_size=2,
        orange_team_size=3,
        rewind_offsets_s=(0.5, 1.0, 1.5),
        pair_mirror=True,
        pair_team_swap=True,  # Must auto-suppress so num_blue==2, num_orange==3
    )
    # Synthesize 2v3 frames (2 blue, 3 orange)
    base_frames = _synth_2v2_pass_frames(peak_z=110.0, shot_after_recv=True)
    asym_frames: list[PassFrame] = []
    for f in base_frames:
        o3 = (1200.0, 4100.0, 17.5)
        b_cars = f.car_pos[:2]
        o_cars = f.car_pos[2:] + [o3]
        snap = _make_2v2_snap(
            tick_count=0,
            ball_pos=f.ball_pos,
            ball_vel=f.ball_vel,
            blue_pos=b_cars,
            orange_pos=o_cars,
        )
        asym_frames.append(
            PassFrame(
                snapshot=snap,
                ball_pos=f.ball_pos,
                ball_vel=f.ball_vel,
                car_pos=b_cars + o_cars,
                num_blue=2,
                num_orange=3,
            )
        )
    evs, _ = mine_passing_events_from_frames(asym_frames, dt=cfg.sample_dt, cfg=cfg, source="2v3")
    assert len(evs) == 1
    bank, _, _ = select_and_expand_passing_rungs(evs, cfg)
    assert len(bank) == 3 * 2  # 3 rungs * (base + mirror), no team swap!
    for snap in bank:
        assert snap.num_blue == 2 and snap.num_orange == 3


def test_live_rocketsim_2v2_passing_and_spacing_benchmark_smoke(tmp_path: Path) -> None:
    mcfg = ModelConfig(d_model=64, n_heads=2, n_layers=1, ffn_dim=128, critic_type="hl_gauss", use_bf16=False)
    model = ActorCriticEntityTx(mcfg)
    bundle = tmp_path / "agent"
    save_checkpoint_bundle(bundle, model=model, step=100, iteration=1, run_name="test_pass")

    ctx = BatchedEvalContext(repo_root=REPO_ROOT, device="cpu", sim_threads=2, use_bf16=False)
    cfg = PassingMinerConfig(team_size=2, rewind_offsets_s=(0.5, 1.0, 1.5))

    # Run short live 2v2 smoke to verify collector executes cleanly end-to-end
    _, frames, _ = collect_passing_events_live(
        ctx,
        actor_bundle=bundle,
        critic_bundle=bundle,
        opp_spec=str(bundle),
        cfg=cfg,
        num_arenas=2,
        regulation_seconds=3.0,
    )
    assert frames == 2 * int(round(3.0 * 15.0))

    # Also verify benchmark_passing_spacings runs end-to-end on mined passing events
    synth_frames = _synth_2v2_pass_frames(n_steps=110, peak_z=120.0, shot_after_recv=True)
    evs, _ = mine_passing_events_from_frames(
        synth_frames,
        dt=cfg.sample_dt,
        cfg=cfg,
        source="bench_smoke",
        extra_offsets_s=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
    )
    bench = benchmark_passing_spacings(
        ctx,
        evs,
        actor_bundle=bundle,
        opp_spec=str(bundle),
        cfg=cfg,
        schedules={"3x1000ms": (1.0, 2.0, 3.0), "6x500ms": (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)},
        rollouts_per_candidate=2,
        eval_max_seconds=2.5,
    )
    assert bench["num_events"] == 1
    assert set(bench["by_schedule"].keys()) == {"3x1000ms", "6x500ms"}
    assert "0.5" in bench["by_offset"] and "3" in bench["by_offset"]
