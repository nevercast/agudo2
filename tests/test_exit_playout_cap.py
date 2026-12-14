"""Unit & integration tests for Exp 2.4b: Wu (2019) Playout-Capped discrete90 Gumbel ExIt."""
from __future__ import annotations

from pathlib import Path
import pytest
import torch

from rl.config import ExItConfig, ModelConfig, PPOConfig, SimConfig, TrainConfig
from rl.models import ActorCriticEntityTx
from rl.ppo import PPOLearner, RolloutSlot
from rl.ppo.exit_phase import (
    ExItPhaseOrchestrator,
    _restore_actor_state,
    _restore_critic_state,
    _snapshot_actor_state,
    _snapshot_critic_state,
)


def _tiny_cfg(tmp_path: Path, **exit_overrides) -> TrainConfig:
    defaults = dict(
        enabled=True,
        interval_steps=100,
        num_states=8,
        action_mode="action90",
        num_candidates=4,
        num_simulations=4,
        playout_cap_full_prob=0.25,
        fast_num_simulations=2,
        fast_num_candidates=2,
        opp_perturb_frac=0.35,
        opp_perturb_temp=1.0,
        collect_zoo_mix_frac=0.35,
        edge_steps=2,
        anchor_num_states=8,
        refine_epochs=1,
        refine_batch_size=8,
        refine_critic_enabled=True,
        refine_critic_epochs=1,
        refine_critic_lr=1e-4,
        eval_enabled=False,
        save_pre_post_checkpoints=False,
    )
    defaults.update(exit_overrides)
    ecfg = ExItConfig(**defaults)
    return TrainConfig(
        run_name="test-exp24b-exit",
        output_dir=str(tmp_path / "out"),
        sim=SimConfig(num_groups=1, group_team_sizes=[1], group_num_arenas=[2], num_threads_per_group=1),
        model=ModelConfig(
            d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False,
            equivariant_x_mirror=True, critic_type="hl_gauss", aux_critic_enabled=True,
        ),
        ppo=PPOConfig(
            steps_per_rollout=4, minibatch_size=8, microbatch_size=8,
            use_bf16=False, compile_learner=False, use_learner_cuda_graph=False, async_learner=False,
        ),
        exit=ecfg,
    )


def test_exit_forbids_held_out_ripple_in_gate(tmp_path: Path) -> None:
    """Held-out Ripple MUST NEVER be allowed inside ExIt acceptance gating."""
    cfg = _tiny_cfg(tmp_path, eval_external_anchors=["nexto", "ripple"])
    with pytest.raises(ValueError, match="Ripple"):
        ExItPhaseOrchestrator(cfg, torch.device("cpu"), tmp_path / "out")

    cfg_ok = _tiny_cfg(tmp_path, eval_external_anchors=["nexto", "london"])
    orch = ExItPhaseOrchestrator(cfg_ok, torch.device("cpu"), tmp_path / "out")
    model = ActorCriticEntityTx(cfg_ok.model)
    with pytest.raises(ValueError, match="Ripple"):
        orch._grade_external_open_play(
            post_model=model,
            pre_actor_state=_snapshot_actor_state(model),
            anchors=["external_ripple"],
        )


def test_critic_refine_preserves_pointers_and_actor_frozen(tmp_path: Path) -> None:
    """_refine_critic_hl_gauss must keep actor frozen, preserve p.data_ptr() & p.grad.data_ptr(), and restore cleanly."""
    cfg = _tiny_cfg(tmp_path)
    model = ActorCriticEntityTx(cfg.model)
    learner = PPOLearner(model, cfg.ppo, device=torch.device("cpu"))
    orch = ExItPhaseOrchestrator(cfg, torch.device("cpu"), tmp_path / "out")

    # Populate .grad buffers via 1 PPO update (mimics Policy-Phase CUDA graph state)
    slot = RolloutSlot(steps=4, num_players=4, device=torch.device("cpu"), compact_obs=False)
    slot.reset()
    assert slot.entities is not None and slot.horizon_entities is not None
    slot.entities.normal_(0.0, 0.2)
    slot.horizon_entities.normal_(0.0, 0.2)
    slot.entity_mask.fill_(1)
    slot.horizon_entity_mask.fill_(1)
    slot.action_mask.fill_(1)
    slot.actions.zero_()
    slot.log_probs.fill_(-4.5)
    slot.rewards.zero_()
    slot.terminals.zero_()
    slot.rewards[-1, :, 0] = 1.0
    slot.terminals[-1, :] = 1
    slot.active_players = 4
    learner.update(slot, timesteps=16)

    pre_actor = _snapshot_actor_state(model)
    pre_critic = _snapshot_critic_state(model)
    critic_data_ptrs = [p.data_ptr() for p in learner.critic_params]
    critic_grad_ptrs = [p.grad.data_ptr() for p in learner.critic_params if p.grad is not None]
    assert len(critic_grad_ptrs) > 0

    ent = torch.randn(16, 42, 26) * 0.2
    emask = torch.ones(16, 42, dtype=torch.uint8)
    vmix = torch.linspace(-0.8, 0.8, 16)
    stats = orch._refine_critic_hl_gauss(
        learner=learner,
        val_entities=ent,
        val_entity_mask=emask,
        val_v_mix=vmix,
        anchor_entities=ent[:8],
        anchor_entity_mask=emask[:8],
    )
    assert stats["critic_targets"] == 16.0
    assert stats["critic_loss"] > 0.0 and torch.isfinite(torch.tensor(stats["critic_loss"]))

    # Actor weights MUST be 100% untouched
    for k, v0 in pre_actor["actor_trunk"].items():
        assert torch.equal(model.actor_trunk.state_dict()[k], v0)
    for k, v0 in pre_actor["actor_head"].items():
        assert torch.equal(model.actor_head.state_dict()[k], v0)

    # Critic data pointers AND .grad pointers MUST be identical (CUDA-graph safety, Lesson 57b7c46!)
    assert [p.data_ptr() for p in learner.critic_params] == critic_data_ptrs
    assert [p.grad.data_ptr() for p in learner.critic_params if p.grad is not None] == critic_grad_ptrs

    # In-place rollback must restore critic bit-for-bit
    _restore_critic_state(model, pre_critic)
    for k, v0 in pre_critic["critic_trunk"].items():
        assert torch.equal(model.critic_trunk.state_dict()[k], v0)
    for k, v0 in pre_critic["critic_head"].items():
        assert torch.equal(model.critic_head.state_dict()[k], v0)


def test_playout_cap_end_to_end_discrete90_and_rollback(tmp_path: Path) -> None:
    """End-to-end discrete90 Playout Cap ExIt must split full/fast roots and roll back BOTH actor & critic on rejection."""
    cfg = _tiny_cfg(
        tmp_path,
        num_states=8,
        playout_cap_full_prob=0.25,
        fast_num_simulations=2,
        fast_num_candidates=2,
        opp_perturb_frac=0.35,
        eval_enabled=True,
        eval_seed_pairs=1,
        eval_regulation_seconds=2.0,
        eval_temp=0.15,
        min_q_gain=-1.0,  # Keep all full roots on untrained tiny model so actor+critic both refine
        min_accept_winrate=1.01,  # Force rejection to test dual actor+critic rollback!
        rollback_on_regression=True,
    )
    model = ActorCriticEntityTx(cfg.model)
    learner = PPOLearner(model, cfg.ppo, device=torch.device("cpu"))
    orch = ExItPhaseOrchestrator(cfg, torch.device("cpu"), tmp_path / "out")

    pre_actor = _snapshot_actor_state(model)
    pre_critic = _snapshot_critic_state(model)

    metrics = orch.run_phase(
        learner=learner,
        current_step=100,
        current_iter=1,
        exit_buffer=None,
    )
    # Playout Cap Randomization must have searched BOTH full roots (policy+val) and fast roots (val-only)
    assert metrics["exit/roots_collected"] >= 1.0
    assert metrics["exit/fast_roots_value_only"] >= 1.0
    assert metrics["exit/critic_refine_targets"] == (
        metrics["exit/roots_collected"] + metrics["exit/fast_roots_value_only"]
    )
    assert metrics["exit/rolled_back"] == 1.0

    # Both actor AND critic MUST be restored bit-for-bit on rollback
    for k, v0 in pre_actor["actor_trunk"].items():
        assert torch.equal(model.actor_trunk.state_dict()[k], v0)
    for k, v0 in pre_critic["critic_trunk"].items():
        assert torch.equal(model.critic_trunk.state_dict()[k], v0)
