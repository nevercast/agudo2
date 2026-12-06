from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from rl.config import ModelConfig, PPOConfig, SimConfig, TrainConfig
from rl.models import ActorCriticEntityTx
from rl.ppo import AsyncPPORunner, PPOLearner, RolloutSlot
from rl.zoo import load_checkpoint_bundle, save_checkpoint_bundle

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"


def _tiny_model_cfg() -> ModelConfig:
    return ModelConfig(
        d_model=32,
        n_heads=2,
        n_layers=1,
        ffn_dim=64,
        use_bf16=False,
    )


def test_checkpoint_bundle_atomic_and_tamper_detection(tmp_path: Path) -> None:
    model = ActorCriticEntityTx(_tiny_model_cfg())
    bundle_dir = tmp_path / "step_000010"
    meta = save_checkpoint_bundle(
        bundle_dir, model, step=10, iteration=2, run_name="unit-test"
    )
    loaded, loaded_meta, _ = load_checkpoint_bundle(bundle_dir)
    assert loaded_meta == meta
    for k, v in model.state_dict().items():
        assert torch.allclose(v.float(), loaded.state_dict()[k].float())

    # Tampering with weights.pt must fail checksum verification
    with (bundle_dir / "weights.pt").open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_checkpoint_bundle(bundle_dir)


def test_lambda_drop_zero_critic_shock() -> None:
    """Phase 1 Exit Gate: dropping lambda(t): 1.0 -> 0.0 causes ZERO discontinuity in V_sparse."""
    torch.manual_seed(123)
    device = torch.device("cpu")
    model_cfg = _tiny_model_cfg()
    base_model = ActorCriticEntityTx(model_cfg)

    ppo_cfg = PPOConfig(
        steps_per_rollout=8,
        minibatch_size=16,
        epochs=2,
        use_bf16=False,
        compile_learner=False,
        target_kl=0.0,
    )

    slot = RolloutSlot(steps=8, num_players=4, device=device, use_bf16_obs=False)
    slot.entities.normal_()
    slot.entity_mask.fill_(1)
    slot.action_mask.fill_(1)
    slot.actions.random_(0, 90)
    slot.log_probs.fill_(-4.5)
    slot.rewards[..., 0].uniform_(-1.0, 1.0)
    slot.rewards[..., 1].uniform_(-0.2, 0.2)
    slot.terminals.zero_()
    slot.horizon_entities.normal_()
    slot.horizon_entity_mask.fill_(1)

    learner_lam1 = PPOLearner(copy.deepcopy(base_model), ppo_cfg, device)
    learner_lam0 = PPOLearner(copy.deepcopy(base_model), ppo_cfg, device)

    torch.manual_seed(999)
    m1 = learner_lam1.update(slot, shape_lambda_override=1.0, compute_plasticity=True)
    torch.manual_seed(999)
    m0 = learner_lam0.update(slot, shape_lambda_override=0.0, compute_plasticity=True)

    # V_sparse explained variance, loss, and post-update critic weights must be IDENTICAL!
    assert abs(m1["ppo/ev_sparse"] - m0["ppo/ev_sparse"]) < 1e-7
    assert abs(m1["ppo/v_sparse_loss"] - m0["ppo/v_sparse_loss"]) < 1e-7
    for p1, p0 in zip(learner_lam1.critic_params, learner_lam0.critic_params, strict=True):
        assert torch.allclose(p1, p0, atol=1e-7)

    # Plasticity diagnostics populated and valid
    assert m1["plasticity/actor_effective_rank"] > 1.0
    assert 0.0 <= m1["plasticity/actor_dormant_frac"] <= 1.0
    assert m1["plasticity/critic_effective_rank"] > 1.0


def test_kl_early_stop_guard() -> None:
    torch.manual_seed(7)
    device = torch.device("cpu")
    model = ActorCriticEntityTx(_tiny_model_cfg())
    ppo_cfg = PPOConfig(
        steps_per_rollout=4,
        minibatch_size=8,
        epochs=4,
        actor_lr=1e-2,
        target_kl=1e-6,  # Force KL early stop after epoch 0
        use_bf16=False,
        compile_learner=False,
    )
    slot = RolloutSlot(steps=4, num_players=4, device=device, use_bf16_obs=False)
    slot.entities.normal_()
    slot.entity_mask.fill_(1)
    slot.action_mask.fill_(1)
    slot.actions.random_(0, 90)
    slot.log_probs.fill_(-4.5)
    slot.rewards.normal_()
    slot.terminals.zero_()
    slot.horizon_entities.normal_()
    slot.horizon_entity_mask.fill_(1)

    learner = PPOLearner(model, ppo_cfg, device)
    metrics = learner.update(slot)
    assert metrics["ppo/kl_early_stopped"] == 1.0


@pytest.mark.parametrize("team_size", [1, 2, 3])
def test_async_ppo_runner_multimode_and_resume(tmp_path: Path, team_size: int) -> None:
    out_dir = tmp_path / f"run_{team_size}v{team_size}"
    cfg = TrainConfig(
        run_name=f"smoke-{team_size}v{team_size}",
        output_dir=str(out_dir),
        seed=42,
        total_timesteps=10_000,
        log_interval_iters=0,
        checkpoint_interval_iters=2,
        keep_last_checkpoints=2,
        resume=True,
        sim=SimConfig(
            num_arenas_per_group=2,
            num_groups=2,
            team_size=team_size,
            num_threads_per_group=1,
            no_touch_seconds=0.4,  # Forces truncation bootstraps during smoke run
            collision_meshes_dir=str(ASSETS_DIR),
        ),
        model=_tiny_model_cfg(),
        ppo=PPOConfig(
            steps_per_rollout=6,
            minibatch_size=16,
            epochs=1,
            use_bf16=False,
            compile_learner=False,
            use_cuda_graph=False,
            async_learner=True,
            plasticity_log_interval=2,
        ),
    )

    runner = AsyncPPORunner(cfg, device_override="cpu")
    hist = runner.run(max_iterations=3)
    assert len(hist) == 3
    assert hist[-1]["ppo/boot_count"] >= 0
    assert "plasticity/actor_effective_rank" in hist[1]
    assert (out_dir / "metrics.jsonl").is_file()

    # Verify atomic resume continues cleanly from saved step & iteration
    resumed = AsyncPPORunner(cfg, device_override="cpu")
    assert resumed.iteration == 3
    assert resumed.timesteps == runner.timesteps
    hist2 = resumed.run(max_iterations=1)
    assert len(hist2) == 1
    assert resumed.iteration == 4


def test_init_load_train_state_preserves_adam_moments_and_applies_new_lr(tmp_path: Path) -> None:
    parent_dir = tmp_path / "parent"
    parent_cfg = TrainConfig(
        run_name="test-parent-opt",
        output_dir=str(parent_dir),
        total_timesteps=500,
        log_interval_iters=0,
        checkpoint_interval_iters=2,
        keep_last_checkpoints=2,
        resume=False,
        sim=SimConfig(
            num_arenas_per_group=2,
            num_groups=1,
            team_size=1,
            num_threads_per_group=1,
            collision_meshes_dir=str(ASSETS_DIR),
        ),
        model=_tiny_model_cfg(),
        ppo=PPOConfig(
            steps_per_rollout=4,
            minibatch_size=8,
            epochs=1,
            actor_lr=1e-4,
            critic_lr=2e-4,
            use_bf16=False,
            compile_learner=False,
            use_cuda_graph=False,
            async_learner=False,
            plasticity_log_interval=0,
        ),
    )
    parent = AsyncPPORunner(parent_cfg, device_override="cpu")
    parent.run(max_iterations=2)
    ckpts = sorted((parent_dir / "checkpoints").glob("step_*"))
    assert ckpts
    src_bundle = ckpts[-1]

    child_dir = tmp_path / "child"
    child_cfg = TrainConfig(
        run_name="test-child-warm-opt",
        output_dir=str(child_dir),
        total_timesteps=500,
        log_interval_iters=0,
        resume=False,
        sim=parent_cfg.sim,
        model=_tiny_model_cfg(),
        ppo=PPOConfig(
            steps_per_rollout=4,
            minibatch_size=8,
            epochs=1,
            actor_lr=3e-5,
            critic_lr=1e-4,
            use_bf16=False,
            compile_learner=False,
            use_cuda_graph=False,
            async_learner=False,
            plasticity_log_interval=0,
            init_from_bundle=str(src_bundle),
            init_load_train_state=True,
        ),
    )
    child = AsyncPPORunner(child_cfg, device_override="cpu")
    assert child.timesteps == 0 and child.iteration == 0
    assert len(child.learner.actor_optimizer.state) > 0
    assert len(child.learner.critic_optimizer.state) > 0
    assert child.learner.actor_optimizer.param_groups[0]["lr"] == pytest.approx(3e-5)
    assert child.learner.critic_optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)


def test_runner_init_zoo_from_preserves_pfsp_and_rebases_iters(tmp_path: Path):
    """league.init_zoo_from copies parent PFSP winrates and shifts historical added_iter < 0."""
    from rl.config import LeagueConfig
    from rl.zoo.pool import PolicyZoo

    parent_dir = tmp_path / "parent"
    parent_cfg = TrainConfig(
        run_name="parent-zoo",
        output_dir=str(parent_dir),
        total_timesteps=32,
        log_interval_iters=1,
        checkpoint_interval_iters=1,
        resume=False,
        sim=SimConfig(num_arenas_per_group=2, num_groups=1, num_threads_per_group=1, tick_skip=8, max_episode_seconds=5.0),
        model=ModelConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False),
        ppo=PPOConfig(steps_per_rollout=4, minibatch_size=16, microbatch_size=16, epochs=1, use_bf16=False, compile_learner=False, use_cuda_graph=False, async_learner=False),
        league=LeagueConfig(enabled=True, max_zoo_size=4, snapshot_add_interval_iters=100, opponent_refresh_iters=100),
    )
    parent = AsyncPPORunner(parent_cfg, device_override="cpu")
    parent.run()
    parent_ckpt = parent_dir / "checkpoints" / "step_000000000032"
    assert parent.zoo is not None
    hist = parent.zoo.register_bundle(parent_ckpt, kind="historical", added_iter=500)
    hist.wins = 12
    hist.losses = 8
    hist.ema_winrate = 0.61
    parent.zoo.save()

    child_dir = tmp_path / "child"
    child_cfg = TrainConfig(
        run_name="child-zoo",
        output_dir=str(child_dir),
        total_timesteps=16,
        resume=False,
        sim=parent_cfg.sim,
        model=parent_cfg.model,
        ppo=PPOConfig(
            steps_per_rollout=4, minibatch_size=16, microbatch_size=16, epochs=1,
            use_bf16=False, compile_learner=False, use_cuda_graph=False, async_learner=False,
            init_from_bundle=str(parent_ckpt), init_load_train_state=True,
        ),
        league=LeagueConfig(
            enabled=True,
            init_zoo_from=str(parent_dir / "zoo"),
            max_zoo_size=4,
            snapshot_add_interval_iters=100,
            opponent_refresh_iters=100,
        ),
    )
    child = AsyncPPORunner(child_cfg, device_override="cpu")
    assert child.zoo is not None
    assert hist.entry_id in child.zoo.entries
    copied = child.zoo.entries[hist.entry_id]
    assert copied.ema_winrate == pytest.approx(0.61)
    assert copied.wins == 12 and copied.losses == 8
    assert copied.added_iter < 0
    # Parent zoo index remains completely untouched
    parent_reloaded = PolicyZoo(parent_dir / "zoo", max_size=4)
    assert parent_reloaded.entries[hist.entry_id].added_iter == 500
