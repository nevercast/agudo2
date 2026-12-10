"""Unit and integration tests for SFL v2 Learnability Curriculum (Rutherford et al., ICLR 2025)
and the 9 1-tick settled gameplay-audit drill banks.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl.config import CurriculumConfig, LeagueConfig, ModelConfig, PPOConfig, SimConfig, TrainConfig
from rl.curriculum.dataset import load_snapshot_bank
from rl.curriculum.sfl import (
    SFLCurriculumManager,
    compute_orientation_conditioned_learnability,
    compute_zero_sum_learnability,
)
from rl.models import ActorCriticEntityTx
from rl.ppo.runner import AsyncPPORunner
from rl.zoo.bundle import save_checkpoint_bundle
from sim_core import ArenaSnapshot, build_snapshot_from_state, make_sim_group


REPO_ROOT = Path(__file__).resolve().parents[1]
DRILL_DIR = REPO_ROOT / "data" / "kaggle_replays_v2"
SSL_2V2 = REPO_ROOT / "data" / "kaggle_replays" / "subgames_2v2.bin"
SSL_1V1 = DRILL_DIR / "subgames_tactical_1v1.bin"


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


def _make_tiny_model(action_space: str = "discrete90", seed: int = 0) -> ActorCriticEntityTx:
    torch.manual_seed(seed)
    mcfg = ModelConfig(
        action_space=action_space,
        num_actions=90,
        d_model=32,
        n_heads=2,
        n_layers=1,
        ffn_dim=64,
        use_bf16=False,
    )
    return ActorCriticEntityTx(mcfg)


def test_zero_sum_and_orientation_conditioned_learnability_math() -> None:
    """Verify exact unbiased variance properties on fixed-orientation zero-sum outcomes r_main in {-1, 0, +1}."""
    assert compute_zero_sum_learnability([]) == 0.0
    assert compute_zero_sum_learnability([1.0]) == 0.0
    # Dead timeouts -> 0.0
    assert compute_zero_sum_learnability([0.0, 0.0, 0.0, 0.0]) == pytest.approx(0.0, abs=1e-9)
    # Inevitable free goal -> 0.0
    assert compute_zero_sum_learnability([1.0, 1.0, 1.0, 1.0]) == pytest.approx(0.0, abs=1e-9)
    # Impossible 0%-WR Zoo opponent -> 0.0 (NEVER inflated by mirror sign-flip!)
    assert compute_zero_sum_learnability([-1.0, -1.0, -1.0, -1.0]) == pytest.approx(0.0, abs=1e-9)
    assert compute_orientation_conditioned_learnability([-1.0, -1.0], [-1.0, -1.0]) == pytest.approx(0.0, abs=1e-9)
    # Unilateral skill drill (2 goals, 2 timeouts -> exact unbiased p(1-p))
    assert compute_zero_sum_learnability([1.0, 1.0, 0.0, 0.0]) == pytest.approx(1.0 / 3.0, abs=1e-6)
    # Knife-edge contested 50/50 (+1, +1, -1, -1) -> maximum learnability (4/3)
    assert compute_zero_sum_learnability([1.0, 1.0, -1.0, -1.0]) == pytest.approx(4.0 / 3.0, abs=1e-6)
    assert compute_orientation_conditioned_learnability([1.0, -1.0], [1.0, -1.0]) == pytest.approx(2.0, abs=1e-6)


def test_inevitable_empty_net_scores_zero_under_fixed_orientation_probe() -> None:
    """An unstoppable ball already rolling into Orange's open net MUST score exact L=0.0 under SFL v2 probing."""
    free_goal_snap = _make_asymmetric_snapshot(
        team_size=1,
        ball_pos=(0.0, 4800.0, 93.15),
        ball_vel=(0.0, 1500.0, 0.0),
        blue_positions=[(-1500.0, -3000.0, 17.0)],
        orange_positions=[(1500.0, -3000.0, 17.0)],
    )
    grp, buf = make_sim_group(
        num_arenas=4,
        team_size=1,
        base_seed=777,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        max_episode_seconds=5.0,
        subgame_max_episode_seconds=5.0,
        collision_meshes_dir=str(REPO_ROOT / "assets"),
        use_direct_controls=True,
    )
    grp.restore_snapshots([free_goal_snap] * 4)
    outcomes = [0.0] * 4
    finished = [False] * 4
    buf.controls.zero_()
    for _ in range(30):
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()
        terms = buf.terminals.numpy().reshape(4, 2)[:, 0]
        rews = buf.rewards.numpy().reshape(4, 2, 2)[:, 0, 0]
        for a in range(4):
            if not finished[a] and terms[a] != 0:
                finished[a] = True
                outcomes[a] = 1.0 if rews[a] > 0.0 else (-1.0 if rews[a] < 0.0 else 0.0)
        if all(finished):
            break

    assert all(finished)
    assert outcomes == [1.0, 1.0, 1.0, 1.0]
    assert compute_zero_sum_learnability(outcomes) == pytest.approx(0.0, abs=1e-9)


def test_sfl_v2_max_drill_fraction_cap_enforced() -> None:
    """When SSL + synthetic drills are mixed, total synthetic drill share MUST be capped at <= max_drill_fraction."""
    if not SSL_1V1.is_file() or not SSL_2V2.is_file():
        pytest.skip("SSL replay banks not available locally")

    mgr = SFLCurriculumManager(
        group_team_sizes=[1, 2],
        group_bucket_paths=[
            [
                str(SSL_1V1),
                str(DRILL_DIR / "drill_goal_line_slow_roller_1v1.bin"),
                str(DRILL_DIR / "drill_demo_pressure_1v1.bin"),
                str(DRILL_DIR / "drill_dribble_bump_defense_1v1.bin"),
            ],
            [
                str(SSL_2V2),
                str(DRILL_DIR / "drill_goal_line_slow_roller_2v2.bin"),
                str(DRILL_DIR / "drill_demo_pressure_2v2.bin"),
                str(DRILL_DIR / "drill_dribble_bump_defense_2v2.bin"),
            ],
        ],
        collision_meshes_dir=str(REPO_ROOT / "assets"),
        max_drill_fraction=0.18,
        active_pool_size=200,
        candidates_per_mode=100,
        top_k_per_mode=50,
        seed=42,
    )

    for g in (0, 1):
        buckets = mgr.group_buckets[g]
        weights = mgr.group_weights[g]
        drill_w = sum(float(weights[i]) for i, b in enumerate(buckets) if b.is_drill)
        ssl_w = sum(float(weights[i]) for i, b in enumerate(buckets) if not b.is_drill)
        assert drill_w == pytest.approx(0.18, abs=1e-6)
        assert ssl_w == pytest.approx(0.82, abs=1e-6)

        # Static uniform pool must respect 82% SSL / 18% drills via deterministic largest-remainder counts
        static_pool = mgr.build_uniform_static_pool(g)
        assert len(static_pool) == 200
        alloc = mgr._allocate_counts(g, 200)
        drill_alloc = sum(alloc[i] for i, b in enumerate(buckets) if b.is_drill)
        assert drill_alloc / 200.0 <= 0.18 + 1e-6

        # Candidate sampling must respect 82% SSL / 18% drills
        cands, bnames = mgr._sample_stratified_candidates(g)
        assert len(cands) == 100
        cand_drill_share = sum(1 for n in bnames if n.startswith("drill_")) / len(bnames)
        assert cand_drill_share <= 0.19, f"Expected candidate drill share <= 0.19, got {cand_drill_share}"


def test_sfl_v2_exact_fixed_n_and_zoo_opponent_probing() -> None:
    """Verify exact fixed N=4 rollouts per candidate via restore_snapshots with Zoo opponents vs mirror."""
    mgr = SFLCurriculumManager(
        group_team_sizes=[1],
        group_bucket_paths=[
            [
                str(DRILL_DIR / "drill_goal_line_slow_roller_1v1.bin"),
                str(DRILL_DIR / "drill_demo_pressure_1v1.bin"),
            ]
        ],
        collision_meshes_dir=str(REPO_ROOT / "assets"),
        candidates_per_mode=8,
        rollouts_per_candidate=4,
        top_k_per_mode=4,
        explore_floor=0.25,
        active_pool_size=32,
        eval_max_seconds=1.5,
        eval_temperature=0.8,
        opponent_temperature=0.15,
        seed=7,
    )
    main_model = _make_tiny_model("discrete90", seed=1)
    opp_a = _make_tiny_model("discrete90", seed=2)
    opp_b = _make_tiny_model("discrete90", seed=3)

    class _DummyGroup:
        def __init__(self) -> None:
            self.pushed: list[ArenaSnapshot] = []

        def push_snapshots(self, snaps: list[ArenaSnapshot]) -> None:
            self.pushed = list(snaps)

    # 1. With Zoo opponents supplied
    grp_zoo = _DummyGroup()
    st_zoo = mgr.refresh(
        [grp_zoo],
        main_model,
        torch.device("cpu"),
        group_opponent_models=[[opp_a, opp_b]],
        use_bf16=False,
        probe_threads=1,
    )
    m_zoo = st_zoo["per_mode"]["1v1"]
    assert m_zoo["zoo_probed"] is True
    assert m_zoo["num_probe_opponents"] == 2
    assert m_zoo["min_rollouts_per_cand"] == 4
    assert m_zoo["max_rollouts_per_cand"] == 4
    assert m_zoo["episodes"] == 8 * 4
    assert len(grp_zoo.pushed) == 32

    # 2. Mirror fallback when no Zoo opponents supplied
    grp_mir = _DummyGroup()
    st_mir = mgr.refresh(
        [grp_mir],
        main_model,
        torch.device("cpu"),
        group_opponent_models=[[]],
        use_bf16=False,
        probe_threads=1,
    )
    m_mir = st_mir["per_mode"]["1v1"]
    assert m_mir["zoo_probed"] is False
    assert m_mir["num_probe_opponents"] == 0
    assert m_mir["min_rollouts_per_cand"] == 4
    assert m_mir["max_rollouts_per_cand"] == 4
    assert m_mir["episodes"] == 8 * 4
    assert len(grp_mir.pushed) == 32


def test_all_9_settled_drill_banks_physics_valid() -> None:
    """All 9 active settled gameplay-audit drill banks must load cleanly with settled_ticks==1, is_drill==True, finite obs."""
    drills = ["goal_line_slow_roller", "demo_pressure", "dribble_bump_defense"]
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
            assert meta.get("is_drill") is True
            assert meta.get("settled_ticks") == 1
            for s in snaps[:32]:
                assert int(s.num_blue) == ts and int(s.num_orange) == ts
            grp.restore_snapshots(snaps[:8])
            assert torch.isfinite(buf.entities).all(), f"Non-finite step-0 obs in {p.name}"
            for a in range(8):
                st = grp.get_arena_state(a)
                for c in st["cars"]:
                    assert np.linalg.norm(c["ang_vel"]) <= 5.55


def test_runner_multimode_sfl_v2_historical_and_no_dup_iter_cpu(tmp_path: Path) -> None:
    """End-to-end multi-mode (1v1/2v2/3v3) CPU PPO smoke train verifying:
      - SFL v2 refresh fires mid-run with Zoo opponent probing
      - `historical_bundles` registers as `kind == 'historical'` (not `'seed'`)
      - `metrics.jsonl` contains ZERO duplicate `iteration` rows and attaches `curriculum/sfl_*` cleanly.
    """
    hist_bundle = tmp_path / "hist_prev_gen"
    save_checkpoint_bundle(
        hist_bundle,
        _make_tiny_model("discrete90", seed=77),
        step=5000,
        iteration=1,
        run_name="prev-gen-hist",
    )
    seed_bundle = tmp_path / "seed_ext"
    save_checkpoint_bundle(
        seed_bundle,
        _make_tiny_model("discrete90", seed=88),
        step=1,
        iteration=1,
        run_name="ext-seed",
    )

    buckets = [
        [
            str(DRILL_DIR / "drill_goal_line_slow_roller_1v1.bin"),
            str(DRILL_DIR / "drill_demo_pressure_1v1.bin"),
        ],
        [
            str(DRILL_DIR / "drill_goal_line_slow_roller_2v2.bin"),
            str(DRILL_DIR / "drill_demo_pressure_2v2.bin"),
        ],
        [
            str(DRILL_DIR / "drill_dribble_bump_defense_3v3.bin"),
            str(DRILL_DIR / "drill_demo_pressure_3v3.bin"),
        ],
    ]
    out_dir = tmp_path / "sfl_smoke"
    cfg = TrainConfig(
        run_name="test-sfl-v2-smoke",
        output_dir=str(out_dir),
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
            action_space="discrete90",
            num_actions=90,
            d_model=32,
            n_heads=2,
            n_layers=1,
            ffn_dim=64,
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
        league=LeagueConfig(
            enabled=True,
            mirror_fraction=0.5,
            max_active_opponents=2,
            seed_bundles=[f"{seed_bundle}@1,2,3"],
            historical_bundles=[f"{hist_bundle}@1,2,3"],
            opponent_refresh_iters=10,
            snapshot_add_interval_iters=0,
        ),
        curriculum=CurriculumConfig(
            group_snapshot_buckets=buckets,
            group_kickoff_weights=[0.20, 0.25, 0.25],
            min_kickoff_floor=0.20,
            subgame_max_episode_seconds=20.0,
            sfl_enabled=True,
            sfl_interval_iters=2,
            sfl_candidates_per_mode=4,
            sfl_rollouts_per_candidate=2,
            sfl_top_k_per_mode=2,
            sfl_explore_floor=0.25,
            sfl_active_pool_size=32,
            sfl_eval_max_seconds=2.0,
            sfl_eval_temperature=0.8,
            sfl_opponent_temperature=0.15,
            sfl_max_drill_fraction=0.18,
        ),
    )
    runner = AsyncPPORunner(cfg, device_override="cpu")
    assert runner.sfl_manager is not None
    assert runner.sfl_manager.refresh_count == 0

    # Verify seed vs historical kind separation in Zoo
    assert runner.zoo is not None
    seed_entries = [e for e in runner.zoo.entries.values() if e.kind == "seed"]
    hist_entries = [e for e in runner.zoo.entries.values() if e.kind == "historical"]
    assert any("ext-seed" in e.entry_id for e in seed_entries)
    assert any("prev-gen-hist" in e.entry_id for e in hist_entries)

    hist = runner.run(max_iterations=3)
    assert len(hist) == 3
    assert runner.sfl_manager.refresh_count == 1
    assert (out_dir / "sfl_history.jsonl").is_file()
    last = runner.sfl_manager.last_stats
    assert set(last["per_mode"].keys()) == {"1v1", "2v2", "3v3"}
    for m_st in last["per_mode"].values():
        assert m_st["min_rollouts_per_cand"] == 2
        assert m_st["max_rollouts_per_cand"] == 2
        assert m_st["zoo_probed"] is True
        assert abs(sum(m_st["bucket_shares"].values()) - 1.0) < 0.02

    # Verify metrics.jsonl has strictly unique iteration numbers and includes deferred SFL metrics on iter 3
    metrics_rows = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    iters = [int(r["iteration"]) for r in metrics_rows]
    assert iters == [1, 2, 3], f"Expected strictly unique iterations [1, 2, 3], got {iters}"
    iter3 = metrics_rows[-1]
    assert "curriculum/sfl_mean_learnability" in iter3
    assert "curriculum/sfl_refresh_count" in iter3
