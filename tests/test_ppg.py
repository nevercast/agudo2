"""Unit & integration tests for Exp 2.4a: True Dual-Network Cobbe PPG (ICML 2021)."""
from __future__ import annotations

from pathlib import Path
import pytest
import torch

from rl.config import ModelConfig, PPOConfig, SimConfig, TrainConfig
from rl.models import ActorCriticEntityTx
from rl.ppo import AsyncPPORunner, PPOLearner, RolloutSlot
from rl.zoo.bundle import save_checkpoint_bundle


def _make_tiny_slot(
    steps: int = 8,
    players: int = 4,
    *,
    all_demoed: bool = False,
    seed: int = 42,
) -> RolloutSlot:
    gen = torch.Generator().manual_seed(seed)
    slot = RolloutSlot(
        steps=steps,
        num_players=players,
        device=torch.device("cpu"),
        compact_obs=False,
    )
    assert slot.entities is not None and slot.horizon_entities is not None
    slot.entities.copy_(torch.randn((steps, players, 42, 26), generator=gen) * 0.2)
    slot.horizon_entities.copy_(torch.randn((players, 42, 26), generator=gen) * 0.2)
    # Set demo flags explicitly
    slot.entities[..., 0, 21] = 1.0 if all_demoed else 0.0
    slot.entities[..., 0, 22] = 0.5 if all_demoed else 0.0
    slot.horizon_entities[..., 0, 21] = 0.0
    slot.horizon_entities[..., 0, 22] = 0.0

    slot.entity_mask.fill_(1)
    slot.horizon_entity_mask.fill_(1)
    # Restrict some actions to verify action_mask safety (zero NaN on illegal actions)
    slot.action_mask.fill_(0)
    slot.action_mask[..., :30] = 1
    slot.actions.copy_(torch.randint(0, 30, (steps, players), generator=gen))
    slot.log_probs.fill_(-3.4)
    slot.rewards.zero_()
    slot.rewards[-1, :, 0] = torch.tensor([1.0, -1.0, 0.5, -0.5][:players])
    slot.terminals.zero_()
    slot.terminals[-1, :] = 1
    slot.active_players = players
    slot.boot_count = 0
    return slot


def test_ppg_disabled_is_completely_inert() -> None:
    mcfg = ModelConfig(
        d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False,
        critic_type="hl_gauss", aux_critic_enabled=True, ppg_aux_enabled=False,
    )
    pcfg = PPOConfig(
        steps_per_rollout=8, minibatch_size=16, microbatch_size=16,
        epochs=1, critic_epochs=1, use_bf16=False, compile_learner=False,
        use_learner_cuda_graph=False, async_learner=False, ppg_aux_enabled=False,
    )
    model = ActorCriticEntityTx(mcfg)
    assert model.actor_aux_value_head is None
    learner = PPOLearner(model, pcfg, device=torch.device("cpu"))
    assert learner.ppg_aux_optimizer is None

    slot = _make_tiny_slot()
    metrics = learner.update(slot, timesteps=32)
    assert not any(k.startswith("ppg/") for k in metrics)


def test_ppg_equivariant_x_mirror_and_zero_inference_overhead() -> None:
    mcfg = ModelConfig(
        d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False,
        equivariant_x_mirror=True, critic_type="hl_gauss", ppg_aux_enabled=True,
    )
    model = ActorCriticEntityTx(mcfg)
    model.eval()
    assert model.actor_aux_value_head is not None

    ent = torch.randn(6, 42, 26) * 0.2
    emask = torch.ones(6, 42, dtype=torch.uint8)
    amask = torch.ones(6, 90, dtype=torch.uint8)
    amask[:, 45:] = 0

    # actor_logits MUST match actor_logits_and_aux_value bit-for-bit and never call actor_aux_value_head
    called = {"aux": False}
    orig_fwd = model.actor_aux_value_head.forward_logits_and_value

    def _spy(f):
        called["aux"] = True
        return orig_fwd(f)

    model.actor_aux_value_head.forward_logits_and_value = _spy  # type: ignore[method-assign]
    with torch.no_grad():
        logits_only = model.actor_logits(ent, emask, amask)
        assert not called["aux"], "actor_logits must never invoke actor_aux_value_head!"
        logits_both, aux_v_logits, aux_v = model.actor_logits_and_aux_value(ent, emask, amask)
        assert called["aux"]
    assert torch.allclose(logits_only, logits_both, atol=1e-6)
    assert aux_v_logits.shape == (6, 51)
    assert aux_v.shape == (6,)
    assert torch.isfinite(aux_v_logits).all() and torch.isfinite(aux_v).all()


def test_ppg_aux_phase_updates_actor_only_critic_untouched_and_in_place_pointers() -> None:
    mcfg = ModelConfig(
        d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False,
        equivariant_x_mirror=True, critic_type="hl_gauss", aux_critic_enabled=True, ppg_aux_enabled=True,
    )
    pcfg = PPOConfig(
        steps_per_rollout=8, minibatch_size=16, microbatch_size=16,
        epochs=1, critic_epochs=1, actor_lr=3e-5, critic_lr=3e-4,
        use_bf16=False, compile_learner=False, use_learner_cuda_graph=False,
        async_learner=False, ppg_aux_enabled=True, ppg_n_pi=2, ppg_e_aux=3,
        ppg_beta_clone=1.0, ppg_samples_per_iter=32, ppg_aux_minibatch_size=16,
        ppg_aux_head_lr=3e-4,
    )
    model = ActorCriticEntityTx(mcfg)
    learner = PPOLearner(model, pcfg, device=torch.device("cpu"))
    assert learner.ppg_aux_optimizer is not None
    assert learner.ppg_aux_optimizer.param_groups[0]["lr"] == pytest.approx(3e-5)
    assert learner.ppg_aux_optimizer.param_groups[1]["lr"] == pytest.approx(3e-4)

    # Record tensor data pointers AND grad data pointers (must stay identical for CUDA-graph safety!)
    actor_ptrs_before = [p.data_ptr() for p in learner.actor_params]

    # Iter 1: buffers states, populates p.grad, does NOT run Aux Phase yet (N_pi=2)
    m1 = learner.update(_make_tiny_slot(seed=1), timesteps=32)
    assert "ppg/phases_completed" not in m1
    assert len(learner._ppg_buffer) == 1
    grad_ptrs_before = [p.grad.data_ptr() for p in learner.actor_params if p.grad is not None]
    assert len(grad_ptrs_before) == len(learner.actor_params)

    # Snapshot critic weights right before Aux Phase triggers inside iter 2
    # Also test _run_ppg_aux_phase directly to prove critic is 100% untouched during Aux Phase
    critic_before = {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
        if k.startswith("critic_")
    }
    learner._ppg_record_rollout_sample(
        train_entities=torch.randn(16, 42, 26) * 0.2,
        train_pads=None,
        train_emask=torch.ones(16, 42, dtype=torch.uint8),
        train_amask=torch.ones(16, 90, dtype=torch.uint8),
        flat_tgt_sparse=torch.linspace(-0.8, 0.8, 16),
    )
    aux_m = learner._run_ppg_aux_phase(cur_actor_lr=3e-5)
    for k in ("ppg/aux_v_loss", "ppg/clone_kl", "ppg/aux_ev", "ppg/phase_ms", "ppg/phases_completed"):
        assert k in aux_m and torch.isfinite(torch.tensor(aux_m[k]))
    assert aux_m["ppg/phases_completed"] == 1.0
    assert len(learner._ppg_buffer) == 0

    # Critic weights MUST be bit-for-bit identical after Aux Phase (E_V=1 preserved)
    for k, v0 in critic_before.items():
        assert torch.equal(model.state_dict()[k], v0), f"Critic param {k} mutated during PPG Aux Phase!"

    # Actor tensor data pointers AND grad tensor data pointers MUST be identical (CUDA-graph safety)
    actor_ptrs_after = [p.data_ptr() for p in learner.actor_params]
    assert actor_ptrs_after == actor_ptrs_before
    grad_ptrs_after = [p.grad.data_ptr() for p in learner.actor_params if p.grad is not None]
    assert grad_ptrs_after == grad_ptrs_before


def test_ppg_demoed_alive_mask_and_action_mask_zero_distortion() -> None:
    mcfg = ModelConfig(
        d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False,
        critic_type="hl_gauss", ppg_aux_enabled=True,
    )
    pcfg = PPOConfig(
        steps_per_rollout=8, minibatch_size=16, microbatch_size=16,
        epochs=1, critic_epochs=1, use_bf16=False, compile_learner=False,
        use_learner_cuda_graph=False, async_learner=False,
        ppg_aux_enabled=True, ppg_n_pi=1, ppg_e_aux=2, ppg_beta_clone=1.0,
        ppg_samples_per_iter=32, ppg_aux_minibatch_size=16,
    )
    model = ActorCriticEntityTx(mcfg)
    learner = PPOLearner(model, pcfg, device=torch.device("cpu"))

    # All-demoed batch with extreme returns & sparse action_mask -> 0.0 loss, 0 param change, zero NaN
    slot = _make_tiny_slot(all_demoed=True)
    assert slot.entities is not None
    actor_before = [p.detach().clone() for p in learner._ppg_all_params]
    learner._ppg_record_rollout_sample(
        train_entities=slot.entities.reshape(-1, 42, 26),
        train_pads=None,
        train_emask=slot.entity_mask.reshape(-1, 42),
        train_amask=slot.action_mask.reshape(-1, 90),
        flat_tgt_sparse=torch.ones(32),
    )
    aux_m = learner._run_ppg_aux_phase(cur_actor_lr=3e-5)
    assert aux_m["ppg/aux_v_loss"] == pytest.approx(0.0, abs=1e-7)
    assert aux_m["ppg/clone_kl"] == pytest.approx(0.0, abs=1e-7)
    for p0, p1 in zip(actor_before, learner._ppg_all_params, strict=True):
        assert torch.allclose(p0, p1, atol=1e-7)


def test_ppg_beta_clone_bounds_policy_drift() -> None:
    torch.manual_seed(123)
    mcfg = ModelConfig(
        d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False,
        critic_type="hl_gauss", ppg_aux_enabled=True,
    )
    base_model = ActorCriticEntityTx(mcfg)
    assert base_model.actor_aux_value_head is not None
    # Give actor_head & v_aux trained-like scale so policy is non-uniform & value gradients push actor_trunk
    torch.nn.init.normal_(base_model.actor_head.logits.weight, std=1.0)
    torch.nn.init.normal_(base_model.actor_aux_value_head.v_aux.weight, std=0.5)
    base_sd = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    ent = torch.randn(32, 42, 26) * 0.2
    ent[:, 0, 21] = 0.0
    ent[:, 0, 22] = 0.0
    emask = torch.ones(32, 42, dtype=torch.uint8)
    amask = torch.ones(32, 90, dtype=torch.uint8)
    ret_s = torch.linspace(-0.9, 0.9, 32)

    with torch.no_grad():
        log_p_old = torch.nn.functional.log_softmax(
            base_model.actor_logits(ent, emask, amask).float(), dim=-1
        )
        p_old = log_p_old.exp()

    final_kls = {}
    for beta in (0.0, 10.0):
        torch.manual_seed(999)
        m = ActorCriticEntityTx(mcfg)
        m.load_state_dict(base_sd)
        pcfg = PPOConfig(
            steps_per_rollout=8, minibatch_size=16, microbatch_size=16,
            actor_lr=1e-3, use_bf16=False, compile_learner=False,
            use_learner_cuda_graph=False, async_learner=False,
            ppg_aux_enabled=True, ppg_n_pi=1, ppg_e_aux=8, ppg_beta_clone=beta,
            ppg_samples_per_iter=32, ppg_aux_minibatch_size=16, ppg_aux_head_lr=1e-3,
        )
        learner = PPOLearner(m, pcfg, device=torch.device("cpu"))
        learner._ppg_record_rollout_sample(
            train_entities=ent, train_pads=None, train_emask=emask, train_amask=amask, flat_tgt_sparse=ret_s
        )
        learner._run_ppg_aux_phase(cur_actor_lr=1e-3)
        with torch.no_grad():
            log_p_new = torch.nn.functional.log_softmax(
                m.actor_logits(ent, emask, amask).float(), dim=-1
            )
            final_kls[beta] = float((p_old * (log_p_old - log_p_new)).sum(dim=-1).mean().item())
    assert final_kls[10.0] < final_kls[0.0], f"Expected beta_clone=10.0 to reduce final KL drift: {final_kls}"


def test_ppg_partial_load_from_non_ppg_bundle_and_warm_opt(tmp_path: Path) -> None:
    """Loading a non-PPG 12.0B bundle into ppg_aux_enabled=True must preserve weights + warm Adam states."""
    src_mcfg = ModelConfig(
        d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False,
        equivariant_x_mirror=True, critic_type="hl_gauss", aux_critic_enabled=True, ppg_aux_enabled=False,
    )
    src_pcfg = PPOConfig(
        steps_per_rollout=4, minibatch_size=8, microbatch_size=8,
        use_bf16=False, compile_learner=False, use_learner_cuda_graph=False,
        use_cuda_graph=False, async_learner=False,
        kl_prior_init_from_self=True, kl_prior_coef_start=0.03, kl_prior_coef_end=0.03,
        kl_prior_ema_tau=0.001,
    )
    src_model = ActorCriticEntityTx(src_mcfg)
    import copy
    src_learner = PPOLearner(
        src_model, src_pcfg, device=torch.device("cpu"), kl_prior_model=copy.deepcopy(src_model)
    )
    # Run 1 update so Adam state dict is populated
    src_learner.update(_make_tiny_slot(steps=4, players=4), timesteps=16)

    bundle_dir = tmp_path / "src_12b_bundle"
    save_checkpoint_bundle(
        bundle_dir,
        src_model,
        step=12_000_000_000,
        iteration=8681,
        run_name="gen5-t2-23d-ctrl",
        actor_optimizer=src_learner.actor_optimizer,
        critic_optimizer=src_learner.critic_optimizer,
        extra_state={"kl_prior_actor": src_learner.kl_prior_actor_state_dict()},
    )

    dst_cfg = TrainConfig(
        run_name="test-exp24a-ppg",
        output_dir=str(tmp_path / "out_ppg"),
        total_timesteps=64,
        sim=SimConfig(num_groups=1, group_team_sizes=[1], group_num_arenas=[2], num_threads_per_group=1),
        model=ModelConfig(
            d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False,
            equivariant_x_mirror=True, critic_type="hl_gauss", aux_critic_enabled=True, ppg_aux_enabled=True,
        ),
        ppo=PPOConfig(
            steps_per_rollout=4, minibatch_size=8, microbatch_size=8,
            use_bf16=False, compile_learner=False, use_learner_cuda_graph=False,
            use_cuda_graph=False, async_learner=False,
            init_from_bundle=str(bundle_dir), init_load_train_state=True,
            kl_prior_init_from_self=True, kl_prior_coef_start=0.03, kl_prior_coef_end=0.03,
            kl_prior_ema_tau=0.001,
            ppg_aux_enabled=True, ppg_n_pi=2, ppg_e_aux=2, ppg_samples_per_iter=16, ppg_aux_minibatch_size=8,
        ),
    )
    runner = AsyncPPORunner(dst_cfg, device_override="cpu")
    dst_model = runner.learner.model
    assert dst_model.actor_aux_value_head is not None
    assert runner.learner.ppg_aux_optimizer is not None
    # Verify exact weight transfer for actor_trunk, actor_head, critic_trunk, critic_head
    for k, v in src_model.state_dict().items():
        assert torch.equal(dst_model.state_dict()[k], v), f"Mismatch on {k}"
    # Verify warm Adam state preserved on actor_optimizer & critic_optimizer
    assert len(runner.learner.actor_optimizer.state) > 0
    assert len(runner.learner.critic_optimizer.state) > 0
