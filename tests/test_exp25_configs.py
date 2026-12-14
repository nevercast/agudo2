"""Local CPU verification tests for Exp 2.5 (14.0B -> 15.0B) Multi-Mode Behavioral Exploiter + Inoculation Sprint."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from rl.config import load_train_config

REPO_ROOT = Path(__file__).resolve().parents[1]

EXP25_CONFIGS = [
    "configs/gen5_t2_25_exploiter_demo_23v_14b.yaml",
    "configs/gen5_t2_25_exploiter_aerial_m123_14b.yaml",
    "configs/gen5_t2_25_ctrl_14b_to_15b.yaml",
    "configs/gen5_t2_25_inoc_14b_to_15b.yaml",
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


@pytest.mark.parametrize("rel_path", EXP25_CONFIGS)
def test_exp25_config_loads_guardrails_and_zero_ripple(rel_path: str) -> None:
    """Every Exp 2.5 config must load cleanly, preserve EntityTx v2 + 1152-player shape + SPS watchdog, and NEVER reference Ripple."""
    cfg_path = REPO_ROOT / rel_path
    assert cfg_path.is_file(), f"Missing config: {cfg_path}"
    cfg = load_train_config(str(cfg_path))
    as_dict = dataclasses.asdict(cfg)

    # Zero held-out Ripple contact anywhere
    for s in _all_strings(as_dict):
        assert "ripple" not in s.lower(), f"Held-out Ripple referenced in {rel_path}: {s!r}"

    # EntityTx v2 architecture preserved
    assert cfg.model.d_model == 256
    assert cfg.model.n_heads == 4
    assert cfg.model.n_layers == 3
    assert cfg.model.ffn_dim == 768
    assert cfg.model.action_space == "discrete90"
    assert cfg.model.aux_critic_enabled is True
    assert cfg.model.ppg_aux_enabled is False
    assert cfg.exit.enabled is False

    # Watchdog & exact 1152-player rollout shape for CUDA-graph compatibility
    assert cfg.ppo.min_steady_sps >= 120000.0
    total_players = sum(
        int(na) * (2 * int(ts))
        for ts, na in zip(cfg.sim.group_team_sizes, cfg.sim.group_num_arenas)
    )
    assert total_players == 1152, f"{rel_path}: expected 1152 total players, got {total_players}"

    # Branch from promoted 14.0B trunk t2_24b_ctrl
    assert cfg.ppo.init_from_bundle == "runs/tier2_ablations/checkpoints/t2_24b_ctrl"
    assert cfg.ppo.init_load_train_state is True


def test_exp25_stage1_exploiter_targets() -> None:
    """Stage-1 exploiters must target the two verified 14B gaps against frozen t2_24b_ctrl only."""
    demo_cfg = load_train_config(str(REPO_ROOT / "configs/gen5_t2_25_exploiter_demo_23v_14b.yaml"))
    assert demo_cfg.sim.group_team_sizes == [2, 3]
    assert demo_cfg.sim.group_num_arenas == [144, 96]
    assert demo_cfg.sim.reward.demo_weight >= 0.5
    assert demo_cfg.ppo.shape_lambda_start > 0.0
    assert demo_cfg.league.mirror_fraction == 0.0
    assert demo_cfg.league.seed_bundles == ["runs/tier2_ablations/checkpoints/t2_24b_ctrl@2,3"]
    assert demo_cfg.curriculum.group_subgame_max_episode_seconds == [40.0, 45.0]

    aer_cfg = load_train_config(str(REPO_ROOT / "configs/gen5_t2_25_exploiter_aerial_m123_14b.yaml"))
    assert aer_cfg.sim.group_team_sizes == [1, 2, 3]
    assert aer_cfg.sim.group_num_arenas == [192, 96, 64]
    assert aer_cfg.sim.reward.aerial_touch_weight >= 0.4
    assert aer_cfg.sim.reward.first_touch_weight >= 0.3
    assert aer_cfg.ppo.shape_lambda_start > 0.0
    assert aer_cfg.league.mirror_fraction == 0.0
    assert aer_cfg.league.seed_bundles == ["runs/tier2_ablations/checkpoints/t2_24b_ctrl@1,2,3"]
    assert aer_cfg.curriculum.group_subgame_max_episode_seconds == [25.0, 40.0, 45.0]


def test_exp25_stage2_single_variable_ablation_parity() -> None:
    """Stage-2 ctrl vs inoc must be a strict single-variable ablation (only exploiter injection differs) with <=10% floor."""
    ctrl = load_train_config(str(REPO_ROOT / "configs/gen5_t2_25_ctrl_14b_to_15b.yaml"))
    inoc = load_train_config(str(REPO_ROOT / "configs/gen5_t2_25_inoc_14b_to_15b.yaml"))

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

    # Verify Director guardrails: <=10% balanced multi-mode floor & t2_24b_exit seeded in BOTH arms
    assert ctrl.league.min_exploiter_fraction == 0.0
    assert ctrl.league.exploiter_bundles == []
    assert 0.0 < inoc.league.min_exploiter_fraction <= 0.10
    assert inoc.league.exploiter_bundles == [
        "runs/tier2_ablations/checkpoints/t2_25_exp_demo_23v@2,3",
        "runs/tier2_ablations/checkpoints/t2_25_exp_aerial_m123@1,2,3",
    ]
    for arm in (ctrl, inoc):
        assert arm.ppo.kl_prior_coef_start == 0.03
        assert arm.ppo.kl_prior_coef_end == 0.03
        assert arm.curriculum.group_subgame_max_episode_seconds == [25.0, 40.0, 45.0]
        assert "runs/tier2_ablations/checkpoints/t2_24b_ctrl@1,2,3" in arm.league.historical_bundles
        assert "runs/tier2_ablations/checkpoints/t2_24b_exit@1,2,3" in arm.league.historical_bundles


def test_exp25_demo_23v_runner_1iter_cpu_smoke(tmp_path: Path) -> None:
    """1-iter CPU AsyncPPORunner smoke on gen5_t2_25_exploiter_demo_23v_14b.yaml (num_groups=2, [2, 3]).

    Catches any hidden num_groups==3 or team_size==1 assumptions in runner.py, router.py, or curriculum.
    """
    import torch
    from rl.ppo.runner import AsyncPPORunner

    cfg = load_train_config(str(REPO_ROOT / "configs/gen5_t2_25_exploiter_demo_23v_14b.yaml"))
    cfg.output_dir = str(tmp_path / "demo_23v_smoke")
    cfg.run_name = "test-demo-23v-smoke"
    cfg.sim.group_num_arenas = [2, 2]
    cfg.sim.num_threads_per_group = 1
    cfg.model.use_bf16 = False
    cfg.ppo.steps_per_rollout = 4
    cfg.ppo.minibatch_size = 40
    cfg.ppo.microbatch_size = 40
    cfg.ppo.use_bf16 = False
    cfg.ppo.compile_learner = False
    cfg.ppo.use_learner_cuda_graph = False
    cfg.ppo.use_cuda_graph = False
    cfg.ppo.async_learner = False
    cfg.ppo.min_steady_sps = 0.0
    cfg.ppo.init_load_train_state = False  # CPU smoke: avoid loading CUDA Adam state
    cfg.checkpoint_interval_iters = 9999
    cfg.log_interval_iters = 1

    # Skip if local 14B bundle not mirrored in this environment
    bundle_dir = REPO_ROOT / "runs/tier2_ablations/checkpoints/t2_24b_ctrl"
    if not (bundle_dir / "weights.pt").is_file():
        pytest.skip("t2_24b_ctrl bundle not present locally")

    runner = AsyncPPORunner(cfg, device_override="cpu")
    history = runner.run(max_iterations=1)
    assert len(history) == 1
    assert history[0]["timesteps"] == 4 * (2 * 4 + 2 * 6)

