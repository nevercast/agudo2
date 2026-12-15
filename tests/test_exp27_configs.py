"""Config integrity, zero-Ripple, single-variable parity, and 1-iter CPU smoke tests for Exp 2.7."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest

from rl.config import TrainConfig, load_train_config

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP27_CONFIGS = [
    REPO_ROOT / "configs" / "gen5_t2_27_exploiter_delayed_ko_dunk_m123_16b.yaml",
    REPO_ROOT / "configs" / "gen5_t2_27_exploiter_highair_boost_m123_16b.yaml",
    REPO_ROOT / "configs" / "gen5_t2_27_ctrl_16b_to_17b.yaml",
    REPO_ROOT / "configs" / "gen5_t2_27_inoc_16b_to_17b.yaml",
]


@pytest.mark.parametrize("cfg_path", EXP27_CONFIGS, ids=lambda p: p.name)
def test_exp27_config_guardrails_and_zero_ripple(cfg_path: Path) -> None:
    cfg = load_train_config(cfg_path)
    raw_text = cfg_path.read_text(encoding="utf-8").lower()
    assert "ripple" not in raw_text.replace("strictly zero held-out ripple contact", ""), (
        f"Ripple reference leaked into {cfg_path.name}"
    )
    # Architecture preserved: EntityTx v2 (256/4/3/768)
    assert (cfg.model.d_model, cfg.model.n_heads, cfg.model.n_layers, cfg.model.ffn_dim) == (
        256,
        4,
        3,
        768,
    )
    # 1152 total players (192*2 + 96*4 + 64*6) and low-SPS watchdog enabled
    total_players = sum(
        n * (2 * ts) for n, ts in zip(cfg.sim.group_num_arenas, cfg.sim.group_team_sizes)
    )
    assert total_players == 1152
    assert cfg.ppo.min_steady_sps >= 120000.0
    # Branches from ratified 16.0B canonical trunk t2_26_inoc
    assert cfg.ppo.init_from_bundle == "runs/tier2_ablations/checkpoints/t2_26_inoc"
    assert cfg.ppo.init_load_train_state is True


def test_exp27_delayed_ko_exploiter_does_not_reward_premature_first_touch() -> None:
    cfg = load_train_config(REPO_ROOT / "configs" / "gen5_t2_27_exploiter_delayed_ko_dunk_m123_16b.yaml")
    assert cfg.sim.reward.first_touch_weight == 0.0
    assert cfg.sim.reward.vel_ball_to_goal_weight > 0.0
    assert cfg.sim.reward.demo_weight > 0.0
    assert cfg.league.seed_bundles == ["runs/tier2_ablations/checkpoints/t2_26_inoc@1,2,3"]
    assert cfg.curriculum.group_kickoff_weights == [0.65, 0.55, 0.55]


def test_exp27_stage2_single_variable_parity_and_historical_seeding() -> None:
    ctrl = load_train_config(REPO_ROOT / "configs" / "gen5_t2_27_ctrl_16b_to_17b.yaml")
    inoc = load_train_config(REPO_ROOT / "configs" / "gen5_t2_27_inoc_16b_to_17b.yaml")

    # Both seed t2_26_ctrl@1,2,3 (100% 2v2 Chronos sweeper) and t2_26_inoc@1,2,3
    for arm in (ctrl, inoc):
        assert "runs/tier2_ablations/checkpoints/t2_26_inoc@1,2,3" in arm.league.historical_bundles
        assert "runs/tier2_ablations/checkpoints/t2_26_ctrl@1,2,3" in arm.league.historical_bundles

    # Exact single-variable parity: only run metadata + exploiter inoculation fields differ
    d_ctrl = asdict(ctrl)
    d_inoc = asdict(inoc)
    for key in ("run_name", "output_dir", "tags", "seed"):
        d_ctrl.pop(key)
        d_inoc.pop(key)

    assert d_ctrl["league"]["min_exploiter_fraction"] == 0.0
    assert d_ctrl["league"]["exploiter_bundles"] == []
    assert d_ctrl["league"]["exploiter_temperature"] is None

    assert d_inoc["league"]["min_exploiter_fraction"] == 0.08
    assert d_inoc["league"]["exploiter_temperature"] == 0.15
    assert d_inoc["league"]["exploiter_bundles"] == [
        "runs/tier2_ablations/checkpoints/t2_27_exp_delayed_ko_dunk_m123@1,2,3",
        "runs/tier2_ablations/checkpoints/t2_27_exp_highair_boost_m123@1,2,3",
    ]

    for key in ("min_exploiter_fraction", "exploiter_bundles", "exploiter_temperature"):
        d_ctrl["league"].pop(key)
        d_inoc["league"].pop(key)

    assert d_ctrl == d_inoc


@pytest.mark.skipif(
    not (REPO_ROOT / "runs" / "tier2_ablations" / "checkpoints" / "t2_26_inoc").exists(),
    reason="Canonical 16B checkpoint not present locally",
)
def test_exp27_delayed_ko_exploiter_cpu_1iter_smoke(tmp_path: Path) -> None:
    from rl.ppo import AsyncPPORunner

    cfg: TrainConfig = load_train_config(
        REPO_ROOT / "configs" / "gen5_t2_27_exploiter_delayed_ko_dunk_m123_16b.yaml"
    )
    cfg.output_dir = str(tmp_path / "exp27_smoke")
    cfg.sim.group_num_arenas = [2, 1, 1]
    cfg.sim.num_arenas_per_group = 2
    cfg.sim.num_threads_per_group = 1
    cfg.ppo.steps_per_rollout = 4
    cfg.ppo.minibatch_size = 24
    cfg.ppo.microbatch_size = 24
    cfg.ppo.use_bf16 = False
    cfg.model.use_bf16 = False
    cfg.ppo.compile_learner = False
    cfg.ppo.use_learner_cuda_graph = False
    cfg.ppo.use_cuda_graph = False
    cfg.ppo.async_learner = False
    cfg.ppo.min_steady_sps = 0.0
    cfg.total_timesteps = 64
    cfg.checkpoint_interval_iters = 99999
    cfg.log_interval_iters = 1
    cfg.league.cache_device = "cpu"
    cfg.curriculum.group_snapshot_buckets = None
    cfg.curriculum.group_kickoff_weights = [1.0, 1.0, 1.0]
    cfg.curriculum.kickoff_weight = 1.0
    cfg.curriculum.snapshot_weight = 0.0

    runner = AsyncPPORunner(cfg, device_override="cpu")
    runner.run(max_iterations=1)
    assert runner.timesteps > 0
