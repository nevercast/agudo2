"""Local CPU verification tests for Exp 2.6 (15.0B -> 16.0B) Speedflip + High-Air/Boost Exploiter Inoculation Sprint."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from rl.config import load_train_config

REPO_ROOT = Path(__file__).resolve().parents[1]

EXP26_CONFIGS = [
    "configs/gen5_t2_26_exploiter_speedflip_m123_15b.yaml",
    "configs/gen5_t2_26_exploiter_highair_boost_m123_15b.yaml",
    "configs/gen5_t2_26_ctrl_15b_to_16b.yaml",
    "configs/gen5_t2_26_inoc_15b_to_16b.yaml",
]


def _diff_dicts(a: dict, b: dict, prefix: str = "") -> list[tuple[str, object, object]]:
    diffs: list[tuple[str, object, object]] = []
    for k in sorted(set(a) | set(b)):
        p = f"{prefix}.{k}" if prefix else k
        va, vb = a.get(k), b.get(k)
        if isinstance(va, dict) and isinstance(vb, dict):
            diffs.extend(_diff_dicts(va, vb, p))
        elif va != vb:
            diffs.append((p, va, vb))
    return diffs


def _all_strings(obj: object) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_all_strings(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(_all_strings(v))
    return out


@pytest.mark.parametrize("rel_path", EXP26_CONFIGS)
def test_exp26_config_loads_guardrails_and_zero_ripple(rel_path: str) -> None:
    """Every Exp 2.6 config must load cleanly, preserve EntityTx v2 + 1152-player shape + SPS watchdog, and NEVER reference Ripple."""
    cfg_path = REPO_ROOT / rel_path
    assert cfg_path.is_file(), f"Missing config: {cfg_path}"
    cfg = load_train_config(str(cfg_path))
    as_dict = dataclasses.asdict(cfg)

    for s in _all_strings(as_dict):
        assert "ripple" not in s.lower(), f"Held-out Ripple referenced in {rel_path}: {s!r}"

    assert cfg.model.d_model == 256
    assert cfg.model.n_heads == 4
    assert cfg.model.n_layers == 3
    assert cfg.model.ffn_dim == 768
    assert cfg.model.action_space == "discrete90"
    assert cfg.model.aux_critic_enabled is True
    assert cfg.model.ppg_aux_enabled is False
    assert cfg.exit.enabled is False

    assert cfg.ppo.min_steady_sps >= 120000.0
    total_players = sum(
        int(na) * (2 * int(ts))
        for ts, na in zip(cfg.sim.group_team_sizes, cfg.sim.group_num_arenas)
    )
    assert total_players == 1152

    assert cfg.ppo.init_from_bundle == "runs/tier2_ablations/checkpoints/t2_25_inoc"
    assert cfg.ppo.init_load_train_state is True


def test_exp26_stage1_exploiter_targets() -> None:
    """Stage-1 exploiters must target speedflip KO (m123) and high-air+boost speed (m123) vs frozen 15B t2_25_inoc."""
    sf_cfg = load_train_config(str(REPO_ROOT / "configs/gen5_t2_26_exploiter_speedflip_m123_15b.yaml"))
    assert sf_cfg.sim.group_team_sizes == [1, 2, 3]
    assert sf_cfg.sim.reward.first_touch_weight >= 0.6
    assert sf_cfg.sim.reward.vel_ball_to_goal_weight >= 0.3
    assert sf_cfg.curriculum.group_kickoff_weights == [0.75, 0.7, 0.7]
    assert sf_cfg.league.mirror_fraction == 0.0
    assert sf_cfg.league.seed_bundles == ["runs/tier2_ablations/checkpoints/t2_25_inoc@1,2,3"]

    ha_cfg = load_train_config(str(REPO_ROOT / "configs/gen5_t2_26_exploiter_highair_boost_m123_15b.yaml"))
    assert ha_cfg.sim.group_team_sizes == [1, 2, 3]
    assert ha_cfg.sim.reward.aerial_touch_weight >= 0.6
    assert ha_cfg.sim.reward.boost_pickup_weight >= 0.1
    assert ha_cfg.sim.reward.touch_accel_weight >= 0.1
    assert ha_cfg.league.mirror_fraction == 0.0
    assert ha_cfg.league.seed_bundles == ["runs/tier2_ablations/checkpoints/t2_25_inoc@1,2,3"]


def test_exp26_stage2_single_variable_ablation_parity() -> None:
    """Stage-2 ctrl vs inoc must be a strict single-variable ablation with <=10% floor and t2_25_ctrl seeded in BOTH arms."""
    ctrl = load_train_config(str(REPO_ROOT / "configs/gen5_t2_26_ctrl_15b_to_16b.yaml"))
    inoc = load_train_config(str(REPO_ROOT / "configs/gen5_t2_26_inoc_15b_to_16b.yaml"))

    diffs = _diff_dicts(dataclasses.asdict(ctrl), dataclasses.asdict(inoc))
    diff_keys = {k for k, _, _ in diffs}
    allowed_keys = {
        "run_name",
        "output_dir",
        "tags",
        "league.exploiter_bundles",
        "league.min_exploiter_fraction",
        "league.exploiter_temperature",
    }
    assert diff_keys == allowed_keys, f"Unexpected config diff between ctrl and inoc: {diffs}"

    assert ctrl.league.min_exploiter_fraction == 0.0
    assert ctrl.league.exploiter_bundles == []
    assert 0.0 < inoc.league.min_exploiter_fraction <= 0.10
    assert inoc.league.exploiter_bundles == [
        "runs/tier2_ablations/checkpoints/t2_26_exp_speedflip_m123@1,2,3",
        "runs/tier2_ablations/checkpoints/t2_26_exp_highair_boost_m123@1,2,3",
    ]
    for arm in (ctrl, inoc):
        assert arm.ppo.kl_prior_coef_start == 0.03
        assert arm.ppo.kl_prior_coef_end == 0.03
        assert arm.curriculum.group_subgame_max_episode_seconds == [25.0, 40.0, 45.0]
        assert "runs/tier2_ablations/checkpoints/t2_25_inoc@1,2,3" in arm.league.historical_bundles
        assert "runs/tier2_ablations/checkpoints/t2_25_ctrl@1,2,3" in arm.league.historical_bundles


def test_exp26_speedflip_m123_runner_1iter_cpu_smoke(tmp_path: Path) -> None:
    """1-iter CPU AsyncPPORunner smoke on gen5_t2_26_exploiter_speedflip_m123_15b.yaml against real 15B t2_25_inoc."""
    from rl.ppo.runner import AsyncPPORunner

    bundle_dir = REPO_ROOT / "runs/tier2_ablations/checkpoints/t2_25_inoc"
    if not (bundle_dir / "weights.pt").is_file():
        pytest.skip("t2_25_inoc bundle not present locally")

    cfg = load_train_config(str(REPO_ROOT / "configs/gen5_t2_26_exploiter_speedflip_m123_15b.yaml"))
    cfg.output_dir = str(tmp_path / "sf_m123_smoke")
    cfg.run_name = "test-sf-m123-smoke"
    cfg.sim.group_num_arenas = [2, 1, 1]  # 2*2 + 1*4 + 1*6 = 14 players
    cfg.sim.num_threads_per_group = 1
    cfg.model.use_bf16 = False
    cfg.ppo.steps_per_rollout = 4
    cfg.ppo.minibatch_size = 28
    cfg.ppo.microbatch_size = 28
    cfg.ppo.use_bf16 = False
    cfg.ppo.compile_learner = False
    cfg.ppo.use_learner_cuda_graph = False
    cfg.ppo.use_cuda_graph = False
    cfg.ppo.async_learner = False
    cfg.ppo.min_steady_sps = 0.0
    cfg.ppo.init_load_train_state = False
    cfg.checkpoint_interval_iters = 9999
    cfg.log_interval_iters = 1

    runner = AsyncPPORunner(cfg, device_override="cpu")
    history = runner.run(max_iterations=1)
    assert len(history) == 1
    assert history[0]["timesteps"] == 4 * 14
