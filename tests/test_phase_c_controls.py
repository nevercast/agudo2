"""Unit tests for Phase C controls: critic_epochs, max_wall_seconds, milestone_steps, init_from_bundle."""
from __future__ import annotations

from pathlib import Path

import torch

from rl.config import ModelConfig, PPOConfig, load_train_config
from rl.models import ActorCriticEntityTx
from rl.ppo.buffer import RolloutSlot
from rl.ppo.learner import PPOLearner

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_dummy_slot(steps: int = 8, players: int = 16, *, compact: bool = True) -> RolloutSlot:
    slot = RolloutSlot(steps=steps, num_players=players, device=torch.device("cpu"), compact_obs=compact, action_dim=8)
    slot.reset(active_players=players)
    if compact:
        assert slot.dyn_entities is not None and slot.pad_entities is not None
        assert slot.horizon_dyn is not None and slot.horizon_pad is not None
        slot.dyn_entities.normal_()
        slot.pad_entities.normal_()
        slot.horizon_dyn.normal_()
        slot.horizon_pad.normal_()
    else:
        assert slot.entities is not None and slot.horizon_entities is not None
        slot.entities.normal_()
        slot.horizon_entities.normal_()
    slot.entity_mask.fill_(1)
    slot.horizon_entity_mask.fill_(1)
    slot.action_mask.fill_(1)
    slot.actions.zero_()
    slot.log_probs.fill_(-1.0)
    slot.rewards.normal_(std=0.1)
    slot.terminals.zero_()
    return slot


def test_critic_epochs_updates_critic_fewer_times_than_actor_with_equivariant_model() -> None:
    """PPOConfig(epochs=2, critic_epochs=1) must update critic for 1 epoch and actor for 2 epochs."""
    torch.manual_seed(17)
    mcfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=1,
        ffn_dim=128,
        action_space="factored8",
        equivariant_x_mirror=True,
    )
    model_a = ActorCriticEntityTx(mcfg)
    model_b = ActorCriticEntityTx(mcfg)
    model_b.load_state_dict(model_a.state_dict())

    slot = _make_dummy_slot(steps=8, players=16, compact=True)

    # Control: epochs=2, critic_epochs=2
    cfg_22 = PPOConfig(
        epochs=2,
        critic_epochs=2,
        minibatch_size=64,
        microbatch_size=32,
        target_kl=0.0,
        compile_learner=False,
        use_cuda_graph=False,
        async_learner=False,
        use_bf16=False,
    )
    lrn_22 = PPOLearner(model_a, cfg_22, torch.device("cpu"))
    m22 = lrn_22.update(slot, timesteps=1000)

    # Treatment: epochs=2, critic_epochs=1
    cfg_21 = PPOConfig(
        epochs=2,
        critic_epochs=1,
        minibatch_size=64,
        microbatch_size=32,
        target_kl=0.0,
        compile_learner=False,
        use_cuda_graph=False,
        async_learner=False,
        use_bf16=False,
    )
    lrn_21 = PPOLearner(model_b, cfg_21, torch.device("cpu"))
    m21 = lrn_21.update(slot, timesteps=1000)

    # Verify exact optimizer step counts (128 samples / 64 mb = 2 minibatches/epoch)
    c_steps_22 = next(iter(lrn_22.critic_optimizer.state.values()))["step"].item()
    a_steps_22 = next(iter(lrn_22.actor_optimizer.state.values()))["step"].item()
    c_steps_21 = next(iter(lrn_21.critic_optimizer.state.values()))["step"].item()
    a_steps_21 = next(iter(lrn_21.actor_optimizer.state.values()))["step"].item()

    assert c_steps_22 == 4 and a_steps_22 == 4
    assert c_steps_21 == 2 and a_steps_21 == 4
    assert all(torch.isfinite(torch.tensor(v)) for v in m22.values())
    assert all(torch.isfinite(torch.tensor(v)) for v in m21.values())


def test_phase_c_configs_load_cleanly() -> None:
    """Verify Gen-4 critic warmup and Phase C Arm A configs parse cleanly with expected single-variable settings."""
    warm = load_train_config(REPO_ROOT / "configs" / "gen4_critic_warmup_6m.yaml")
    assert warm.model.equivariant_x_mirror is True
    assert warm.ppo.critic_warmup_steps == 6_000_000
    assert warm.ppo.min_steady_sps >= 80_000.0
    assert warm.ppo.microbatch_size == 4320

    arm_a = load_train_config(REPO_ROOT / "configs" / "archive" / "gen4_phase_c_arm_a.yaml")
    assert arm_a.model.equivariant_x_mirror is True
    assert arm_a.ppo.epochs == 2
    assert arm_a.ppo.critic_epochs == 2
    assert arm_a.max_wall_seconds == 1800.0
    assert arm_a.milestone_steps == [300_000_000]
    assert arm_a.league.snapshot_add_interval_iters == 0
    assert arm_a.league.opponent_refresh_iters == 0

    prod = load_train_config(REPO_ROOT / "configs" / "gen4_multimode_2b.yaml")
    assert prod.model.equivariant_x_mirror is True
    assert prod.ppo.epochs == 1
    assert prod.ppo.critic_epochs == 1
    assert prod.ppo.v_shape_coef == 0.0
    assert prod.ppo.weight_decay == 0.0
    assert prod.ppo.critic_weight_decay == 0.0


def test_critic_weight_decay_and_zero_v_shape_coef() -> None:
    """Decoupled critic_weight_decay applies only to critic_optimizer and v_shape_coef=0 zeroes shape head grads."""
    torch.manual_seed(23)
    mcfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=1,
        ffn_dim=128,
        action_space="factored8",
        equivariant_x_mirror=True,
    )
    model = ActorCriticEntityTx(mcfg)
    cfg = PPOConfig(
        epochs=1,
        critic_epochs=1,
        minibatch_size=64,
        microbatch_size=32,
        v_sparse_coef=1.0,
        v_shape_coef=0.0,
        weight_decay=0.0,
        critic_weight_decay=2.5e-4,
        target_kl=0.0,
        compile_learner=False,
        use_cuda_graph=False,
        async_learner=False,
        use_bf16=False,
    )
    learner = PPOLearner(model, cfg, torch.device("cpu"))
    assert learner.actor_optimizer.param_groups[0]["weight_decay"] == 0.0
    assert learner.critic_optimizer.param_groups[0]["weight_decay"] == 2.5e-4

    # Verify v_shape head gets zero gradient when v_shape_coef == 0.0
    slot = _make_dummy_slot(steps=8, players=16, compact=True)
    v_shape_before = model.critic_head.v_shape.weight.detach().clone()
    learner.update(slot, timesteps=1000)
    # With critic_weight_decay > 0, weight decays slightly even at 0 grad; verify grad itself is zero
    assert model.critic_head.v_shape.weight.grad is None or float(
        model.critic_head.v_shape.weight.grad.abs().max().item()
    ) == 0.0
    assert not torch.equal(v_shape_before, model.critic_head.v_shape.weight.detach())
