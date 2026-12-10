"""Unit and integration tests for SFL Learnability Curriculum (Rutherford et al., ICLR 2025)
and the 12 physics-validated gameplay-audit drill banks.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from rl.config import CurriculumConfig, ModelConfig, PPOConfig, SimConfig, TrainConfig
from rl.curriculum.dataset import load_snapshot_bank
from rl.curriculum.sfl import (
    SFLCurriculumManager,
    build_klein_fingerprint_table,
    compute_zero_sum_learnability,
    match_states_to_candidates,
    state_klein_vector,
)
from rl.ppo.runner import AsyncPPORunner
from sim_core import ArenaSnapshot, build_snapshot_from_state, make_sim_group, snapshot_summary


REPO_ROOT = Path(__file__).resolve().parents[1]
DRILL_DIR = REPO_ROOT / "data" / "kaggle_replays_v2"


def _make_asymmetric_snapshot(
    *,
    team_size: int,
    ball_pos: tuple[float, float, float],
    ball_vel: tuple[float, float, float],
    blue_positions: list[tuple[float, float, float]],
    orange_positions: list[tuple[float, float, float]],
) -> ArenaSnapshot:
    cars: list[dict] = []
    for p in blue_positions:
        cars.append(
            {
                "team": 0,
                "pos": tuple(p),
                "vel": (0.0, 0.0, 0.0),
                "ang_vel": (0.0, 0.0, 0.0),
                "yaw": 1.5707963,
                "pitch": 0.0,
                "roll": 0.0,
                "boost": 50.0,
                "is_on_ground": True,
                "has_jumped": False,
                "has_double_jumped": False,
                "has_flipped": False,
                "is_demoed": False,
                "demo_respawn_timer": 0.0,
            }
        )
    for p in orange_positions:
        cars.append(
            {
                "team": 1,
                "pos": tuple(p),
                "vel": (0.0, 0.0, 0.0),
                "ang_vel": (0.0, 0.0, 0.0),
                "yaw": -1.5707963,
                "pitch": 0.0,
                "roll": 0.0,
                "boost": 50.0,
                "is_on_ground": True,
                "has_jumped": False,
                "has_double_jumped": False,
                "has_flipped": False,
                "is_demoed": False,
                "demo_respawn_timer": 0.0,
            }
        )
    return build_snapshot_from_state(
        team_size, team_size, 0, ball_pos, ball_vel, (0.0, 0.0, 0.0), cars
    )


def test_zero_sum_learnability_math() -> None:
    """Verify exact unbiased variance properties on zero-sum outcomes r_canon in {-1, 0, +1}."""
    assert compute_zero_sum_learnability([]) == 0.0
    assert compute_zero_sum_learnability([1.0]) == 0.0
    # Dead timeouts -> 0.0
    assert compute_zero_sum_learnability([0.0, 0.0, 0.0, 0.0]) == pytest.approx(0.0, abs=1e-9)
    # Inevitable free goal or loss -> 0.0
    assert compute_zero_sum_learnability([1.0, 1.0, 1.0, 1.0]) == pytest.approx(0.0, abs=1e-9)
    assert compute_zero_sum_learnability([-1.0, -1.0, -1.0, -1.0]) == pytest.approx(0.0, abs=1e-9)
    # Unilateral skill drill (2 goals, 2 timeouts -> reduces identically to unbiased p(1-p))
    assert compute_zero_sum_learnability([1.0, 1.0, 0.0, 0.0]) == pytest.approx(1.0 / 3.0, abs=1e-6)
    # Knife-edge contested 50/50 (+1, +1, -1, -1) -> maximum learnability (4/3)
    assert compute_zero_sum_learnability([1.0, 1.0, -1.0, -1.0]) == pytest.approx(4.0 / 3.0, abs=1e-6)
    assert compute_zero_sum_learnability([1.0, 1.0, -1.0, -1.0]) > compute_zero_sum_learnability(
        [1.0, 1.0, 0.0, 0.0]
    )


@pytest.mark.parametrize("team_size", [1, 2, 3])
def test_klein_4way_fingerprint_matching_exact(team_size: int) -> None:
    """Verify 100% exact `(cand_idx, team_swapped)` recovery under SimGroup's live 4-way Klein resets."""
    snaps: list[ArenaSnapshot] = []
    for k in range(6):
        b_pos = [(300.0 * (i + 1) + 120.0 * k, -1800.0 - 250.0 * i, 17.0) for i in range(team_size)]
        o_pos = [(-450.0 * (i + 1) - 90.0 * k, 2400.0 + 200.0 * i, 17.0) for i in range(team_size)]
        snaps.append(
            _make_asymmetric_snapshot(
                team_size=team_size,
                ball_pos=(250.0 + 300.0 * k, 800.0 + 200.0 * k, 150.0 + 50.0 * k),
                ball_vel=(150.0 * k, 400.0 + 50.0 * k, 0.0),
                blue_positions=b_pos,
                orange_positions=o_pos,
            )
        )

    table, swapped_tbl = build_klein_fingerprint_table(snaps)
    grp, _ = make_sim_group(
        num_arenas=32,
        team_size=team_size,
        base_seed=999 + team_size,
        num_threads=2,
        collision_meshes_dir=str(REPO_ROOT / "assets"),
    )
    grp.push_snapshots(snaps)
    grp.set_setter_weights([0.0, 0.0, 1.0])
    grp.reset_all()

    vecs = np.stack([state_klein_vector(grp.get_arena_state(a)) for a in range(32)], axis=0)
    cand_idxs, is_swapped = match_states_to_candidates(vecs, table, swapped_tbl)

    # Every arena must match with near-zero L2 residual and consistent team_swapped sign on ball.y
    assert is_swapped.any(), "Expected ~50% team-swapped Klein resets across 32 arenas"
    assert (~is_swapped).any(), "Expected ~50% unswapped Klein resets across 32 arenas"
    for a in range(32):
        st = grp.get_arena_state(a)
        by = float(st["ball"]["pos"][1])
        # Original snapshots all have ball.y >= +800; swapped resets MUST have ball.y <= -800!
        if bool(is_swapped[a]):
            assert by < -500.0
        else:
            assert by > 500.0
        # Verify exact match to the chosen candidate's Klein transform
        orig_by = float(snapshot_summary(snaps[int(cand_idxs[a])])["ball_pos"][1])
        assert abs(abs(by) - orig_by) < 5.0


def test_inevitable_empty_net_scores_zero_after_canonicalization() -> None:
    """An unstoppable ball already rolling into Orange's open net MUST score L=0.0 even under 50% team-swap."""
    # Ball 300 uu from Orange goal moving +1500 uu/s straight into Orange net; cars far away
    free_goal_snap = _make_asymmetric_snapshot(
        team_size=1,
        ball_pos=(0.0, 4800.0, 93.15),
        ball_vel=(0.0, 1500.0, 0.0),
        blue_positions=[(-1500.0, -3000.0, 17.0)],
        orange_positions=[(1500.0, -3000.0, 17.0)],
    )
    table, swapped_tbl = build_klein_fingerprint_table([free_goal_snap])
    grp, buf = make_sim_group(
        num_arenas=16,
        team_size=1,
        base_seed=777,
        num_threads=2,
        tick_skip=8,
        action_delay=7,
        max_episode_seconds=5.0,
        subgame_max_episode_seconds=5.0,
        collision_meshes_dir=str(REPO_ROOT / "assets"),
        use_direct_controls=True,
    )
    grp.push_snapshots([free_goal_snap])
    grp.set_setter_weights([0.0, 0.0, 1.0])
    grp.reset_all()

    init_vecs = np.stack([state_klein_vector(grp.get_arena_state(a)) for a in range(16)], axis=0)
    _, arena_swapped = match_states_to_candidates(init_vecs, table, swapped_tbl)
    raw_outcomes: list[float] = []
    canon_outcomes: list[float] = []

    buf.controls.zero_()
    for _ in range(30):
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()
        terms = buf.terminals.numpy().reshape(16, 2)[:, 0]
        done = np.flatnonzero(terms != 0)
        if len(done) > 0:
            rews = buf.rewards.numpy().reshape(16, 2, 2)[:, 0, 0]
            for a in done:
                ai = int(a)
                r_raw = 1.0 if rews[ai] > 0.0 else (-1.0 if rews[ai] < 0.0 else 0.0)
                raw_outcomes.append(r_raw)
                canon_outcomes.append(-r_raw if bool(arena_swapped[ai]) else r_raw)
            new_vecs = np.stack([state_klein_vector(grp.get_arena_state(int(a))) for a in done], axis=0)
            _, new_sw = match_states_to_candidates(new_vecs, table, swapped_tbl)
            for pos, a in enumerate(done):
                arena_swapped[int(a)] = bool(new_sw[pos])
        if len(canon_outcomes) >= 16:
            break

    assert len(canon_outcomes) >= 16
    # Raw (un-canonicalized) outcomes would have ~1.0 variance due to 50% team-swap!
    assert compute_zero_sum_learnability(raw_outcomes) > 0.25
    # Canonicalized outcomes MUST all be +1.0 -> exact L = 0.0!
    assert all(r == 1.0 for r in canon_outcomes)
    assert compute_zero_sum_learnability(canon_outcomes) == pytest.approx(0.0, abs=1e-9)


def test_all_12_drill_banks_physics_valid() -> None:
    """All 12 generated gameplay-audit drill banks must load cleanly with exact team_size and finite obs."""
    drills = ["goal_line_slow_roller", "diagonal_kickoff", "demo_pressure", "dribble_bump_defense"]
    for ts in (1, 2, 3):
        grp, buf = make_sim_group(
            num_arenas=8,
            team_size=ts,
            base_seed=42 + ts,
            num_threads=1,
            collision_meshes_dir=str(REPO_ROOT / "assets"),
            use_direct_controls=True,
        )
        for d in drills:
            p = DRILL_DIR / f"drill_{d}_{ts}v{ts}.bin"
            assert p.is_file(), f"Missing drill bank: {p}"
            snaps, meta = load_snapshot_bank(p)
            assert len(snaps) >= 1600
            assert meta.get("team_size") == ts
            for s in snaps[:32]:
                assert int(s.num_blue) == ts and int(s.num_orange) == ts
            grp.push_snapshots(snaps[:32])
            grp.set_setter_weights([0.0, 0.0, 1.0])
            grp.reset_all()
            assert torch.isfinite(buf.entities).all(), f"Non-finite step-0 obs in {p.name}"
            for a in range(8):
                st = grp.get_arena_state(a)
                for c in st["cars"]:
                    assert np.linalg.norm(c["ang_vel"]) <= 5.55


def test_runner_multimode_sfl_smoke_cpu(tmp_path: Path) -> None:
    """End-to-end multi-mode (1v1/2v2/3v3) CPU PPO smoke train with SFL refresh firing mid-run."""
    buckets = [
        [
            str(DRILL_DIR / "drill_goal_line_slow_roller_1v1.bin"),
            str(DRILL_DIR / "drill_diagonal_kickoff_1v1.bin"),
        ],
        [
            str(DRILL_DIR / "drill_goal_line_slow_roller_2v2.bin"),
            str(DRILL_DIR / "drill_demo_pressure_2v2.bin"),
        ],
        [
            str(DRILL_DIR / "drill_dribble_bump_defense_3v3.bin"),
            str(DRILL_DIR / "drill_diagonal_kickoff_3v3.bin"),
        ],
    ]
    cfg = TrainConfig(
        run_name="test-sfl-smoke",
        output_dir=str(tmp_path / "sfl_smoke"),
        seed=1234,
        total_timesteps=50_000,
        log_interval_iters=1,
        checkpoint_interval_iters=0,
        resume=False,
        sim=SimConfig(
            group_team_sizes=[1, 2, 3],
            group_num_arenas=[4, 2, 2],
            group_num_threads=[1, 1, 1],
            collision_meshes_dir=str(REPO_ROOT / "assets"),
        ),
        model=ModelConfig(
            action_space="factored8",
            d_model=64,
            n_heads=2,
            n_layers=1,
            ffn_dim=128,
            use_bf16=False,
        ),
        ppo=PPOConfig(
            steps_per_rollout=8,
            minibatch_size=64,
            microbatch_size=0,
            epochs=1,
            use_bf16=False,
            compile_learner=False,
            use_learner_cuda_graph=False,
            use_cuda_graph=False,
            async_learner=False,
        ),
        curriculum=CurriculumConfig(
            group_snapshot_buckets=buckets,
            group_kickoff_weights=[0.20, 0.25, 0.25],
            min_kickoff_floor=0.20,
            subgame_max_episode_seconds=20.0,
            sfl_enabled=True,
            sfl_interval_iters=2,
            sfl_candidates_per_mode=8,
            sfl_rollouts_per_candidate=2,
            sfl_top_k_per_mode=4,
            sfl_explore_floor=0.25,
            sfl_active_pool_size=64,
            sfl_eval_max_seconds=3.0,
            sfl_eval_temperature=1.0,
        ),
    )
    runner = AsyncPPORunner(cfg, device_override="cpu")
    assert runner.sfl_manager is not None
    assert runner.sfl_manager.refresh_count == 0
    hist = runner.run(max_iterations=3)
    assert len(hist) == 3
    assert runner.sfl_manager.refresh_count == 1
    assert (tmp_path / "sfl_smoke" / "sfl_history.jsonl").is_file()
    last = runner.sfl_manager.last_stats
    assert set(last["per_mode"].keys()) == {"1v1", "2v2", "3v3"}
    for m_st in last["per_mode"].values():
        assert m_st["episodes"] >= 16
        assert abs(sum(m_st["bucket_shares"].values()) - 1.0) < 0.02
