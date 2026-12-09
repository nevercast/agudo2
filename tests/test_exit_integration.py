"""End-to-end integration tests for PPG-style MuZero + ExIt (inertness, critic freeze, rollback, Aux KL, save & resume)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl.config import ExItConfig, ModelConfig, PPOConfig, SimConfig, TrainConfig
from rl.distill.losses import factored8_forward_kl_per_sample
from rl.models import ActorCriticEntityTx, FACTORED_OFFSETS, factored_active_axis_mask
from rl.ppo import AsyncPPORunner, ExItPhaseOrchestrator, ExItReplayBuffer, PPOLearner, RolloutSlot
from rl.zoo.bundle import find_latest_bundle, load_checkpoint_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets"


def _tiny_factored_model_cfg() -> ModelConfig:
    return ModelConfig(
        d_model=32,
        n_heads=2,
        n_layers=1,
        ffn_dim=64,
        action_space="factored8",
        use_bf16=False,
    )


def _make_dummy_slot(steps: int, num_players: int, device: torch.device, *, seed: int = 101) -> RolloutSlot:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    slot = RolloutSlot(
        steps=steps,
        num_players=num_players,
        device=device,
        use_bf16_obs=False,
        action_dim=8,
    )
    slot.entities.copy_(torch.randn(slot.entities.shape, generator=gen))
    slot.entities[..., 0, 18].fill_(0.5)  # has boost
    slot.entities[..., 0, 19].fill_(1.0)  # on ground
    slot.entity_mask.fill_(1)
    slot.action_mask.fill_(1)
    # Factored actions: [T, P, 8] int32 within valid bin ranges
    dims = (3, 5, 5, 5, 5, 2, 2, 2)
    for k, d in enumerate(dims):
        slot.actions[..., k].copy_(torch.randint(0, d, slot.actions.shape[:-1], generator=gen, dtype=torch.int32))
    slot.log_probs.fill_(-3.5)
    slot.rewards[..., 0].copy_(torch.randn(slot.rewards.shape[:-1], generator=gen) * 0.2)
    slot.rewards[..., 1].copy_(torch.randn(slot.rewards.shape[:-1], generator=gen) * 0.1)
    slot.terminals.zero_()
    slot.horizon_entities.copy_(torch.randn(slot.horizon_entities.shape, generator=gen))
    slot.horizon_entity_mask.fill_(1)
    return slot


def _make_tiny_runner_cfg(
    output_dir: Path,
    *,
    total_timesteps: int = 16,
    exit_cfg: ExItConfig | None = None,
    resume: bool = False,
    async_learner: bool = False,
) -> TrainConfig:
    cfg = TrainConfig(
        run_name="exit-integ-test",
        output_dir=str(output_dir),
        seed=1234,
        total_timesteps=total_timesteps,
        resume=resume,
        log_interval_iters=0,
        checkpoint_interval_iters=0,
        sim=SimConfig(
            num_arenas_per_group=2,
            num_groups=1,
            team_size=1,
            num_threads_per_group=1,
            tick_skip=8,
            action_delay=7,
            no_touch_seconds=10.0,
            max_episode_seconds=30.0,
            collision_meshes_dir=str(ASSETS_DIR),
        ),
        model=_tiny_factored_model_cfg(),
        ppo=PPOConfig(
            steps_per_rollout=4,  # 2 arenas * 2 players * 4 steps = 16 steps/iter
            minibatch_size=8,
            microbatch_size=0,
            epochs=1,
            use_bf16=False,
            compile_learner=False,
            use_learner_cuda_graph=False,
            compile_actor_infer=False,
            use_cuda_graph=False,
            async_learner=async_learner,
            min_steady_sps=0.0,
            target_kl=0.0,
        ),
        exit=exit_cfg if exit_cfg is not None else ExItConfig(),
    )
    return cfg


def _make_fast_exit_cfg(
    *,
    first_trigger_step: int = 16,
    interval_steps: int = 16,
    eval_enabled: bool = True,
    rollback_on_regression: bool = True,
    min_accept_winrate: float = 0.0,
    save_pre_post_checkpoints: bool = True,
    ppo_aux_kl_lambda: float = 0.0,
) -> ExItConfig:
    return ExItConfig(
        enabled=True,
        first_trigger_step=first_trigger_step,
        interval_steps=interval_steps,
        num_states=4,
        collect_arenas=2,
        collect_max_steps_per_arena=8,
        collect_kickoff_skip_steps=0,
        collect_capture_stride=1,
        action_mode="sampled_factored8",
        num_candidates=3,
        num_simulations=4,
        edge_steps=2,
        search_batch_roots=4,
        search_max_sim_arenas=8,
        search_sim_threads=1,
        search_use_bf16=False,
        min_q_gain=0.0,
        refine_epochs=2,
        refine_batch_size=4,
        refine_lr=5e-3,
        beta_clone=0.5,
        max_kl_from_pre=0.5,
        reset_ppo_actor_momentum_on_accept=True,
        eval_enabled=eval_enabled,
        eval_seed_pairs=1,
        eval_regulation_seconds=1.5,
        eval_temp=0.0,
        rollback_on_regression=rollback_on_regression,
        min_accept_winrate=min_accept_winrate,
        save_pre_post_checkpoints=save_pre_post_checkpoints,
        ppo_aux_kl_lambda=ppo_aux_kl_lambda,
        ppo_aux_batch_size=4,
        ppo_aux_buffer_capacity=32,
        ppo_aux_ttl_steps=1000,
        ppo_aux_decay_with_age=True,
        ppo_aux_min_q_gain=0.0,
        persist_buffer_in_checkpoint=True,
    )


def _assert_optimizers_equal(opt_a: torch.optim.Optimizer, opt_b: torch.optim.Optimizer) -> None:
    sd_a = opt_a.state_dict()
    sd_b = opt_b.state_dict()
    assert sd_a["state"].keys() == sd_b["state"].keys()
    for pid in sd_a["state"]:
        sa, sb = sd_a["state"][pid], sd_b["state"][pid]
        assert sa.keys() == sb.keys()
        for k in sa:
            va, vb = sa[k], sb[k]
            if isinstance(va, torch.Tensor):
                assert torch.equal(va, vb), f"Optimizer state mismatch at param {pid} key {k}"
            else:
                assert va == vb


def test_ppo_learner_bit_for_bit_inertness() -> None:
    """PPOLearner with exit_aux_kl_lambda=0.0 is bit-for-bit identical to baseline (weights, opt state, metrics, RNG)."""
    device = torch.device("cpu")
    torch.manual_seed(42)
    base_model = ActorCriticEntityTx(_tiny_factored_model_cfg())
    ppo_cfg = PPOConfig(
        steps_per_rollout=4,
        minibatch_size=8,
        microbatch_size=0,
        epochs=2,
        use_bf16=False,
        compile_learner=False,
        use_learner_cuda_graph=False,
        target_kl=0.0,
    )
    slot = _make_dummy_slot(4, 4, device, seed=55)

    # Populated buffer, yet lambda == 0.0 -> must be 100% inert!
    buf = ExItReplayBuffer(capacity=16, device=device, target_dim=29, min_q_gain=0.0, ttl_steps=1000)
    probs = torch.full((8, 29), 1.0 / 29.0, dtype=torch.float32)
    buf.add_batch(
        slot.entities[:2].reshape(8, 42, 26),
        slot.entity_mask[:2].reshape(8, 42),
        slot.action_mask[:2].reshape(8, 90),
        probs,
        torch.ones(8),
        current_step=10,
    )

    learner_base = PPOLearner(copy.deepcopy(base_model), ppo_cfg, device)
    learner_inert = PPOLearner(
        copy.deepcopy(base_model),
        ppo_cfg,
        device,
        exit_buffer=buf,
        exit_aux_kl_lambda=0.0,
    )
    assert learner_inert._exit_aux_active is False
    assert learner_inert._lambda_exit_buf is None
    assert learner_inert._exit_aux_kl_fn is None

    torch.manual_seed(777)
    m_base = learner_base.update(slot, timesteps=16)
    rng_base = torch.get_rng_state().clone()

    torch.manual_seed(777)
    m_inert = learner_inert.update(slot, timesteps=16)
    rng_inert = torch.get_rng_state().clone()

    assert torch.equal(rng_base, rng_inert)
    assert not any(k.startswith("exit/") for k in m_base)
    assert not any(k.startswith("exit/") for k in m_inert)
    assert m_base.keys() == m_inert.keys()
    for k in m_base:
        if k == "ppo/update_ms":
            continue
        assert m_base[k] == m_inert[k], f"Metric mismatch for {k}: {m_base[k]} vs {m_inert[k]}"

    for (na, pa), (nb, pb) in zip(
        learner_base.model.named_parameters(), learner_inert.model.named_parameters(), strict=True
    ):
        assert na == nb
        assert torch.equal(pa, pb), f"Parameter mismatch: {na}"
    _assert_optimizers_equal(learner_base.actor_optimizer, learner_inert.actor_optimizer)
    _assert_optimizers_equal(learner_base.critic_optimizer, learner_inert.critic_optimizer)


def test_runner_bit_for_bit_inertness_disabled(tmp_path: Path) -> None:
    """AsyncPPORunner with exit.enabled=False is bit-for-bit identical even if ppo_aux_kl_lambda > 0, with zero exit/* metrics or extra_state."""
    out_a = tmp_path / "run_baseline"
    out_b = tmp_path / "run_inert_cfg"

    cfg_a = _make_tiny_runner_cfg(out_a, total_timesteps=16, exit_cfg=ExItConfig(enabled=False, ppo_aux_kl_lambda=0.0))
    cfg_b = _make_tiny_runner_cfg(out_b, total_timesteps=16, exit_cfg=ExItConfig(enabled=False, ppo_aux_kl_lambda=0.5))

    runner_a = AsyncPPORunner(cfg_a, device_override="cpu")
    runner_a.run()

    runner_b = AsyncPPORunner(cfg_b, device_override="cpu")
    assert runner_b.exit_phase is None
    assert runner_b.exit_buffer is None
    runner_b.run()

    for (na, pa), (nb, pb) in zip(
        runner_a.learner.model.named_parameters(), runner_b.learner.model.named_parameters(), strict=True
    ):
        assert na == nb
        assert torch.equal(pa, pb), f"Runner param mismatch: {na}"

    # Verify zero exit/* keys in metrics.jsonl and zero exit_* keys in checkpoint extra_state
    for out_dir in (out_a, out_b):
        rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) >= 1
        for r in rows:
            assert r.get("event") != "exit_phase"
            assert not any(k.startswith("exit/") for k in r)
        latest = find_latest_bundle(out_dir / "checkpoints")
        assert latest is not None
        _, _, ts = load_checkpoint_bundle(latest, load_train_state=True)
        assert ts is not None
        extra = ts.get("extra") or {}
        assert "exit_phase" not in extra
        assert "exit_buffer" not in extra


def test_exit_phase_critic_freeze_and_bit_for_bit_rollback(tmp_path: Path) -> None:
    """Rejected ExIt phase rolls back actor bit-for-bit (preserving data_ptr), freezes critic, isolates RNG, and hides pre/post from find_latest_bundle."""
    device = torch.device("cpu")
    torch.manual_seed(11)
    ecfg = _make_fast_exit_cfg(rollback_on_regression=True, min_accept_winrate=1.1, save_pre_post_checkpoints=True)
    cfg = _make_tiny_runner_cfg(tmp_path, exit_cfg=ecfg)
    model = ActorCriticEntityTx(cfg.model)
    learner = PPOLearner(model, cfg.ppo, device)

    # Pre-allocate actor .grad tensors (simulating post-PPO captured CUDA graph state)
    for p in learner.actor_params:
        p.grad = torch.ones_like(p)
    grad_ptrs_before = [p.grad.data_ptr() for p in learner.actor_params]

    actor_before = [p.detach().clone() for p in learner.actor_params]
    actor_ptrs_before = [p.data_ptr() for p in learner.actor_params]
    critic_before = [p.detach().clone() for p in learner.critic_params]

    orch = ExItPhaseOrchestrator(cfg, device, tmp_path)

    torch.manual_seed(333)
    np.random.seed(333)
    torch_rng_before = torch.get_rng_state().clone()
    np_rng_before = np.random.get_state()

    metrics = orch.run_phase(learner=learner, current_step=100, current_iter=5)

    # 1) Global RNG strictly untouched
    assert torch.equal(torch.get_rng_state(), torch_rng_before)
    np_rng_after = np.random.get_state()
    assert np.array_equal(np_rng_after[1], np_rng_before[1])
    assert np_rng_after[2:] == np_rng_before[2:]

    # 2) Bit-for-bit critic freeze
    for cb, ca in zip(critic_before, learner.critic_params, strict=True):
        assert torch.equal(cb, ca)

    # 3) Bit-for-bit actor rollback preserving parameter & grad data_ptr
    assert metrics["exit/accepted"] == 0.0
    assert metrics["exit/rolled_back"] == 1.0
    for ab, aa, ptr_b in zip(actor_before, learner.actor_params, actor_ptrs_before, strict=True):
        assert torch.equal(ab, aa)
        assert aa.data_ptr() == ptr_b
    for p, gptr in zip(learner.actor_params, grad_ptrs_before, strict=True):
        assert p.grad is not None
        assert p.grad.data_ptr() == gptr

    # 4) Diagnostic pre/post bundles live under checkpoints/exit/ so find_latest_bundle(checkpoints) ignores them!
    assert find_latest_bundle(tmp_path / "checkpoints") is None
    assert (tmp_path / "checkpoints" / "exit" / "exit_r0001_step_000000000100_pre" / "meta.json").is_file()
    assert (tmp_path / "checkpoints" / "exit" / "exit_r0001_step_000000000100_post" / "meta.json").is_file()

    # 5) exit_grading.jsonl recorded rollback
    grading_lines = (tmp_path / "exit_grading.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(grading_lines) == 1
    rec = json.loads(grading_lines[0])
    assert rec["accepted"] is False
    assert rec["rolled_back"] is True


def test_exit_phase_accepted_momentum_reset_and_telemetry(tmp_path: Path) -> None:
    """Accepted ExIt phase updates actor, freezes critic bit-for-bit, resets PPO exp_avg in-place preserving exp_avg_sq & data_ptr."""
    device = torch.device("cpu")
    torch.manual_seed(22)
    ecfg = _make_fast_exit_cfg(
        rollback_on_regression=True,
        min_accept_winrate=0.0,  # Guaranteed accept
        save_pre_post_checkpoints=True,
    )
    cfg = _make_tiny_runner_cfg(tmp_path, exit_cfg=ecfg)
    model = ActorCriticEntityTx(cfg.model)
    learner = PPOLearner(model, cfg.ppo, device)

    # Run one PPO update so actor_optimizer populates exp_avg & exp_avg_sq
    slot = _make_dummy_slot(4, 4, device, seed=88)
    learner.update(slot, timesteps=16)

    exp_avg_ptrs: dict[int, int] = {}
    exp_avg_sq_ptrs: dict[int, int] = {}
    exp_avg_sq_before: dict[int, torch.Tensor] = {}
    any_nonzero_m = False
    for idx, p in enumerate(learner.actor_params):
        st = learner.actor_optimizer.state[p]
        exp_avg_ptrs[idx] = st["exp_avg"].data_ptr()
        exp_avg_sq_ptrs[idx] = st["exp_avg_sq"].data_ptr()
        exp_avg_sq_before[idx] = st["exp_avg_sq"].detach().clone()
        if float(st["exp_avg"].abs().max().item()) > 0.0:
            any_nonzero_m = True
    assert any_nonzero_m

    actor_before = [p.detach().clone() for p in learner.actor_params]
    critic_before = [p.detach().clone() for p in learner.critic_params]

    orch = ExItPhaseOrchestrator(cfg, device, tmp_path)
    metrics = orch.run_phase(learner=learner, current_step=200, current_iter=10)

    assert metrics["exit/accepted"] == 1.0
    assert metrics["exit/rolled_back"] == 0.0
    assert metrics["exit/roots_kept"] >= 1.0
    assert metrics["exit/refine_epochs_run"] >= 1.0

    # Actor weights changed; critic weights bit-for-bit frozen
    actor_changed = any(not torch.equal(a, b) for a, b in zip(actor_before, learner.actor_params, strict=True))
    assert actor_changed
    for cb, ca in zip(critic_before, learner.critic_params, strict=True):
        assert torch.equal(cb, ca)

    # In-place exp_avg reset preserving exp_avg_sq & tensor data_ptr
    for idx, p in enumerate(learner.actor_params):
        st = learner.actor_optimizer.state[p]
        assert st["exp_avg"].data_ptr() == exp_avg_ptrs[idx]
        assert float(st["exp_avg"].abs().max().item()) == 0.0
        assert st["exp_avg_sq"].data_ptr() == exp_avg_sq_ptrs[idx]
        assert torch.equal(st["exp_avg_sq"], exp_avg_sq_before[idx])

    # Pre/post bundles & grading log & finite telemetry
    assert (tmp_path / "checkpoints" / "exit" / "exit_r0001_step_000000000200_pre" / "meta.json").is_file()
    assert (tmp_path / "checkpoints" / "exit" / "exit_r0001_step_000000000200_post" / "meta.json").is_file()
    assert (tmp_path / "exit_grading.jsonl").is_file()
    for required_key in (
        "exit/round",
        "exit/accepted",
        "exit/roots_collected",
        "exit/roots_kept",
        "exit/search_mean_q_gain",
        "exit/refine_kl_target_start",
        "exit/refine_kl_target_end",
        "exit/refine_kl_anchor_end",
        "exit/h2h_win_rate",
        "exit/time_total_s",
    ):
        assert required_key in metrics
        assert np.isfinite(metrics[required_key])


def test_ppo_aux_kl_active_skip_decay_and_factored_to_action90() -> None:
    """Verify PPO Aux KL skips cleanly when empty/expired, moves actor toward target when fresh, freezes critic vs baseline, decays with age, and handles factored8->action90."""
    device = torch.device("cpu")
    torch.manual_seed(77)
    base_model = ActorCriticEntityTx(_tiny_factored_model_cfg())
    ppo_cfg = PPOConfig(
        steps_per_rollout=4,
        minibatch_size=8,
        microbatch_size=0,
        epochs=2,
        actor_lr=5e-3,
        use_bf16=False,
        compile_learner=False,
        use_learner_cuda_graph=False,
        target_kl=0.0,
    )
    slot = _make_dummy_slot(4, 4, device, seed=99)

    # 1) Empty buffer -> exact torch.equal with baseline (lambda=0)
    buf_empty = ExItReplayBuffer(capacity=16, device=device, target_dim=29, min_q_gain=0.0, ttl_steps=100)
    lrn_base = PPOLearner(copy.deepcopy(base_model), ppo_cfg, device)
    lrn_empty = PPOLearner(
        copy.deepcopy(base_model),
        ppo_cfg,
        device,
        exit_buffer=buf_empty,
        exit_aux_kl_lambda=0.5,
        exit_aux_batch_size=4,
    )
    torch.manual_seed(100)
    lrn_base.update(slot, timesteps=50)
    torch.manual_seed(100)
    m_empty = lrn_empty.update(slot, timesteps=50)
    assert m_empty["exit/ppo_aux_kl_lambda"] == 0.0
    assert m_empty["exit/buffer_size"] == 0.0
    for pa, pb in zip(lrn_base.model.parameters(), lrn_empty.model.parameters(), strict=True):
        assert torch.equal(pa, pb)

    # 2) Populate buffer with sharp target probs (bin 0 on every axis) at step 100
    buf = ExItReplayBuffer(capacity=16, device=device, target_dim=29, min_q_gain=0.0, ttl_steps=100)
    sharp_probs = torch.zeros((8, 29), dtype=torch.float32)
    for d in range(8):
        sharp_probs[:, FACTORED_OFFSETS[d]] = 1.0
    ent_b = slot.entities[:2].reshape(8, 42, 26)
    em_b = slot.entity_mask[:2].reshape(8, 42)
    am_b = slot.action_mask[:2].reshape(8, 90)
    buf.add_batch(ent_b, em_b, am_b, sharp_probs, torch.ones(8), current_step=100)

    # 2a) Expired buffer (step 200 >= 100 + 100) -> exact torch.equal with baseline
    lrn_exp_base = PPOLearner(copy.deepcopy(base_model), ppo_cfg, device)
    lrn_exp = PPOLearner(
        copy.deepcopy(base_model),
        ppo_cfg,
        device,
        exit_buffer=buf,
        exit_aux_kl_lambda=0.5,
        exit_aux_batch_size=4,
    )
    torch.manual_seed(200)
    lrn_exp_base.update(slot, timesteps=200)
    torch.manual_seed(200)
    m_exp = lrn_exp.update(slot, timesteps=200)
    assert m_exp["exit/ppo_aux_kl_lambda"] == 0.0
    for pa, pb in zip(lrn_exp_base.model.parameters(), lrn_exp.model.parameters(), strict=True):
        assert torch.equal(pa, pb)

    # 2b) Fresh buffer at step 100 (age=0, lam=0.5) and step 150 (age=50, lam=0.25)
    lrn_b0 = PPOLearner(copy.deepcopy(base_model), ppo_cfg, device)
    lrn_fresh = PPOLearner(
        copy.deepcopy(base_model),
        ppo_cfg,
        device,
        exit_buffer=buf,
        exit_aux_kl_lambda=0.5,
        exit_aux_batch_size=8,
        exit_aux_decay_with_age=True,
    )
    torch.manual_seed(300)
    lrn_b0.update(slot, timesteps=100)
    torch.manual_seed(300)
    m_fresh = lrn_fresh.update(slot, timesteps=100)
    assert m_fresh["exit/ppo_aux_kl_lambda"] == pytest.approx(0.5)
    assert m_fresh["exit/ppo_aux_kl_loss"] > 0.0
    assert m_fresh["exit/buffer_size"] == 8.0
    assert m_fresh["exit/buffer_mean_age_steps"] == pytest.approx(0.0)

    # Critic bit-for-bit identical to baseline; actor moved strictly closer to search target
    for cb, cf in zip(lrn_b0.critic_params, lrn_fresh.critic_params, strict=True):
        assert torch.equal(cb, cf)
    with torch.no_grad():
        act_m = factored_active_axis_mask(ent_b, am_b)
        kl_base = factored8_forward_kl_per_sample(lrn_b0.model.actor_logits(ent_b, em_b, am_b), sharp_probs, act_m).mean().item()
        kl_fresh = factored8_forward_kl_per_sample(lrn_fresh.model.actor_logits(ent_b, em_b, am_b), sharp_probs, act_m).mean().item()
    assert kl_fresh < kl_base

    # Linear age decay at step 150
    m_aged = lrn_fresh.update(slot, timesteps=150)
    assert m_aged["exit/ppo_aux_kl_lambda"] == pytest.approx(0.25)
    assert m_aged["exit/buffer_mean_age_steps"] == pytest.approx(50.0)

    # 3) Factored8 model with action90 buffer targets (regression test for factored29 -> action90 projection)
    buf90 = ExItReplayBuffer(capacity=16, device=device, target_dim=90, min_q_gain=0.0, ttl_steps=100)
    probs90 = torch.full((8, 90), 1.0 / 90.0, dtype=torch.float32)
    buf90.add_batch(ent_b, em_b, am_b, probs90, torch.ones(8), current_step=100)
    lrn_f90 = PPOLearner(
        copy.deepcopy(base_model),
        ppo_cfg,
        device,
        exit_buffer=buf90,
        exit_aux_kl_lambda=0.2,
        exit_aux_batch_size=4,
    )
    m90 = lrn_f90.update(slot, timesteps=100)
    assert np.isfinite(m90["exit/ppo_aux_kl_loss"])
    assert m90["exit/ppo_aux_kl_loss"] >= 0.0


def test_full_save_and_resume_end_to_end_cpu_smoke(tmp_path: Path) -> None:
    """End-to-end AsyncPPORunner (async_learner=True) with ExIt + Aux KL across trigger -> save -> resume -> next trigger."""
    out_dir = tmp_path / "resume_smoke"
    ecfg1 = _make_fast_exit_cfg(
        first_trigger_step=16,
        interval_steps=16,
        eval_enabled=True,
        rollback_on_regression=False,
        min_accept_winrate=0.0,
        save_pre_post_checkpoints=True,
        ppo_aux_kl_lambda=0.1,
    )
    cfg1 = _make_tiny_runner_cfg(out_dir, total_timesteps=16, exit_cfg=ecfg1, resume=False, async_learner=True)
    runner1 = AsyncPPORunner(cfg1, device_override="cpu")
    runner1.run()

    assert runner1.timesteps == 16
    assert runner1.exit_phase is not None
    assert runner1.exit_buffer is not None
    assert runner1.exit_phase.round_idx == 1
    assert runner1.exit_phase.total_phases_run == 1
    assert runner1.exit_phase.next_trigger_step == 32
    assert runner1.exit_buffer.size > 0

    # Verify find_latest_bundle resolves the resumable PPO bundle, NOT checkpoints/exit/exit_r0001_*
    latest = find_latest_bundle(out_dir / "checkpoints")
    assert latest is not None
    assert latest.name == "step_000000000016"

    # Snapshot exact pre-resume buffer tensors for bit-for-bit equality check
    saved_size = runner1.exit_buffer.size
    saved_dyn = runner1.exit_buffer.dyn[:saved_size].clone()
    saved_pad = runner1.exit_buffer.pad[:saved_size].clone()
    saved_probs = runner1.exit_buffer.target_probs[:saved_size].clone()
    saved_qg = runner1.exit_buffer.q_gain[:saved_size].clone()
    saved_steps = runner1.exit_buffer.created_step[:saved_size].clone()

    # Resume into a brand new AsyncPPORunner for step 16 -> 32
    ecfg2 = _make_fast_exit_cfg(
        first_trigger_step=16,
        interval_steps=16,
        eval_enabled=True,
        rollback_on_regression=False,
        min_accept_winrate=0.0,
        save_pre_post_checkpoints=True,
        ppo_aux_kl_lambda=0.1,
    )
    cfg2 = _make_tiny_runner_cfg(out_dir, total_timesteps=32, exit_cfg=ecfg2, resume=True, async_learner=True)
    runner2 = AsyncPPORunner(cfg2, device_override="cpu")

    assert runner2.timesteps == 16
    assert runner2.exit_phase is not None
    assert runner2.exit_buffer is not None
    assert runner2.exit_phase.round_idx == 1
    assert runner2.exit_phase.total_phases_run == 1
    assert runner2.exit_phase.next_trigger_step == 32
    assert runner2.exit_buffer.size == saved_size
    assert torch.equal(runner2.exit_buffer.dyn[:saved_size], saved_dyn)
    assert torch.equal(runner2.exit_buffer.pad[:saved_size], saved_pad)
    assert torch.equal(runner2.exit_buffer.target_probs[:saved_size], saved_probs)
    assert torch.equal(runner2.exit_buffer.q_gain[:saved_size], saved_qg)
    assert torch.equal(runner2.exit_buffer.created_step[:saved_size], saved_steps)

    # Continue running to step 32: PPO uses restored buffer for Aux KL, then ExIt Round 2 triggers on schedule!
    runner2.run()
    assert runner2.timesteps == 32
    assert runner2.exit_phase.round_idx == 2
    assert runner2.exit_phase.total_phases_run == 2
    assert runner2.exit_phase.next_trigger_step == 48

    rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    exit_rows = [r for r in rows if r.get("event") == "exit_phase"]
    ppo_rows = [r for r in rows if r.get("event") != "exit_phase"]
    assert len(exit_rows) == 2
    assert [int(r["step"]) for r in exit_rows] == [16, 32]
    assert any(r.get("exit/ppo_aux_kl_lambda", 0.0) > 0.0 for r in ppo_rows)


def test_exit_dv_rewind_broad_anchor_and_eval_mix(tmp_path: Path) -> None:
    """Verify pre-inflection |ΔV| rewind telemetry, broad on-policy PPG anchor, and defaults."""
    defaults = ExItConfig()
    assert defaults.collect_temp == pytest.approx(0.3)
    assert defaults.collect_dv_rewind_steps == 8
    assert defaults.collect_dv_rewind_prob == pytest.approx(0.65)
    assert defaults.refine_lr == pytest.approx(3.0e-5)
    assert defaults.anchor_num_states == 8192
    assert defaults.eval_kickoff_weight == pytest.approx(0.25)

    out_dir = tmp_path / "dv_anchor_test"
    ecfg = _make_fast_exit_cfg(
        eval_enabled=False,
        save_pre_post_checkpoints=False,
    )
    ecfg.num_states = 8
    ecfg.collect_arenas = 2
    ecfg.collect_max_steps_per_arena = 24
    ecfg.collect_kickoff_skip_steps = 0
    ecfg.collect_dv_window = 2
    ecfg.collect_dv_threshold = 0.0  # Trigger on every eligible frame to verify rewind & physics stats
    ecfg.collect_dv_rewind_steps = 4
    ecfg.anchor_num_states = 16
    ecfg.refine_epochs = 2
    ecfg.refine_lr = 1e-3
    ecfg.beta_clone = 1.0
    cfg = _make_tiny_runner_cfg(out_dir, total_timesteps=8, exit_cfg=ecfg)
    device = torch.device("cpu")
    torch.manual_seed(777)
    model = ActorCriticEntityTx(cfg.model).to(device)
    learner = PPOLearner(model, cfg.ppo, device=device)

    critic_before = {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
        if k.startswith("critic_")
    }

    orch = ExItPhaseOrchestrator(cfg, device, out_dir)
    metrics = orch.run_phase(
        learner=learner,
        current_step=100,
        current_iter=1,
        exit_buffer=None,
    )

    # Pre-inflection |ΔV| rewind + physics diagnostics
    assert metrics["exit/dv_triggers"] > 0.0
    assert metrics["exit/dv_mean_rewind_steps"] > 0.0
    assert 0.0 < metrics["exit/dv_rewound_frac"] <= 1.0
    assert metrics["exit/dv_neg_frac"] + metrics["exit/dv_pos_frac"] == pytest.approx(1.0, abs=1e-6)
    assert 0.0 <= metrics["exit/dv_near_goal_frac"] <= 1.0
    assert metrics["exit/dv_mean_abs"] >= 0.0

    # Broad on-policy PPG anchor (including kickoffs)
    import math

    assert metrics["exit/refine_anchor_states"] > 0.0
    assert "exit/refine_kl_anchor_searched_end" in metrics
    assert math.isfinite(metrics["exit/refine_kl_anchor_end"])
    assert math.isfinite(metrics["exit/refine_kl_anchor_searched_end"])

    # Critic strictly frozen bit-for-bit
    for k, v_before in critic_before.items():
        assert torch.equal(model.state_dict()[k], v_before), f"Critic param {k} mutated!"


def test_exit_invalidates_infer_and_router_cuda_graphs(tmp_path: Path) -> None:
    """Verify ExIt invalidates learner, UnifiedInferSlot, and ArenaPolicyRouter CUDA graphs
    both before and after run_phase() so torch.cuda.empty_cache() never leaves dangling pool refs."""
    from types import SimpleNamespace

    from rl.zoo.router import ArenaPolicyRouter

    out_dir = tmp_path / "graph_inval_test"
    ecfg = _make_fast_exit_cfg(
        first_trigger_step=16,
        interval_steps=16,
        eval_enabled=False,
        save_pre_post_checkpoints=False,
        rollback_on_regression=False,
    )
    ecfg.max_phases = 1
    cfg = _make_tiny_runner_cfg(out_dir, total_timesteps=24, exit_cfg=ecfg, async_learner=False)
    runner = AsyncPPORunner(cfg, device_override="cpu")

    # Seed dummy captured graph objects on UnifiedInferSlot + a mock ArenaPolicyRouter
    runner.unified_slot._graphs[4] = object()  # type: ignore[assignment]
    runner.unified_slot.graph = object()  # type: ignore[assignment]

    router = ArenaPolicyRouter(
        num_groups=1,
        arenas_per_group=2,
        team_size=1,
        mirror_fraction=0.5,
        max_active_opponents=1,
        device=torch.device("cpu"),
        use_bf16=False,
        use_cuda_graph=False,
    )
    fake_bmm = SimpleNamespace(graph=object(), invalidate_calls=0)

    def _inval_bmm() -> None:
        fake_bmm.graph = None
        fake_bmm.invalidate_calls += 1

    fake_bmm.invalidate_graph = _inval_bmm
    fake_slot = SimpleNamespace(graph=object())
    router._stacked_bmm_groups[("fake",)] = fake_bmm  # type: ignore[assignment]
    router._persistent_slots[(("fake",), 0)] = fake_slot  # type: ignore[assignment]
    runner.router = router

    events: list[str] = []
    orig_u_inval = runner.unified_slot.invalidate_graphs
    orig_r_inval = router.invalidate_graphs
    assert runner.exit_phase is not None
    orig_run_phase = runner.exit_phase.run_phase

    def _wrap_u_inval() -> None:
        events.append("unified_inval")
        orig_u_inval()

    def _wrap_r_inval() -> None:
        events.append("router_inval")
        orig_r_inval()

    def _wrap_run_phase(*args, **kwargs):
        events.append("run_phase")
        assert runner.unified_slot._graphs == {}
        assert runner.unified_slot.graph is None
        assert fake_bmm.graph is None
        assert fake_slot.graph is None
        return orig_run_phase(*args, **kwargs)

    runner.unified_slot.invalidate_graphs = _wrap_u_inval  # type: ignore[method-assign]
    router.invalidate_graphs = _wrap_r_inval  # type: ignore[method-assign]
    runner.exit_phase.run_phase = _wrap_run_phase  # type: ignore[method-assign]

    runner.run()

    assert events == ["unified_inval", "router_inval", "run_phase", "unified_inval", "router_inval"]
    assert fake_bmm.invalidate_calls == 2
    assert fake_bmm.graph is None
    assert fake_slot.graph is None
    assert runner.unified_slot._graphs == {}
    assert runner.unified_slot.graph is None


def test_exit_rejected_no_buffer_poison_and_rejects_50_tie(tmp_path: Path) -> None:
    """Rejected ExIt phase (including exact 50.0% tie when min_accept_winrate=0.50) must NOT
    add samples to exit_buffer, rolls back actor bit-for-bit, and only populates buffer on accept."""
    device = torch.device("cpu")
    torch.manual_seed(404)
    ecfg = _make_fast_exit_cfg(
        eval_enabled=True,
        rollback_on_regression=True,
        min_accept_winrate=0.50,
        save_pre_post_checkpoints=False,
        ppo_aux_kl_lambda=0.05,
    )
    cfg = _make_tiny_runner_cfg(tmp_path, exit_cfg=ecfg)
    model = ActorCriticEntityTx(cfg.model)
    learner = PPOLearner(model, cfg.ppo, device)
    buf = ExItReplayBuffer(capacity=32, device=device, target_dim=29, min_q_gain=0.0, ttl_steps=1000)

    orch = ExItPhaseOrchestrator(cfg, device, tmp_path)
    actor_before = [p.detach().clone() for p in learner.actor_params]

    tie_summary = {
        "games": 30.0,
        "wins": 15.0,
        "draws": 0.0,
        "losses": 15.0,
        "win_rate": 0.50,
        "se": 0.0913,
        "ci95_lo": 0.321,
        "ci95_hi": 0.679,
        "p_value_one_sided": 0.5,
        "goals_post": 20.0,
        "goals_pre": 20.0,
        "ko_goals_post": 5.0,
        "ko_goals_pre": 5.0,
        "open_goals_post": 15.0,
        "open_goals_pre": 15.0,
    }
    orch._grade_post_vs_pre = lambda **kwargs: (dict(tie_summary), [])  # type: ignore[method-assign]

    m_tie = orch.run_phase(learner=learner, current_step=100, current_iter=5, exit_buffer=buf)
    assert m_tie["exit/accepted"] == 0.0
    assert m_tie["exit/rolled_back"] == 1.0
    assert m_tie["exit/buffer_added"] == 0.0
    assert len(buf) == 0, "Rejected ExIt phase poisoned exit_buffer!"
    for ab, aa in zip(actor_before, learner.actor_params, strict=True):
        assert torch.equal(ab, aa)

    # Strictly winning (> 0.50) accepts and populates exit_buffer
    win_summary = dict(tie_summary, wins=18.0, losses=12.0, win_rate=0.60)
    orch._grade_post_vs_pre = lambda **kwargs: (dict(win_summary), [])  # type: ignore[method-assign]
    m_win = orch.run_phase(learner=learner, current_step=200, current_iter=10, exit_buffer=buf)
    assert m_win["exit/accepted"] == 1.0
    assert m_win["exit/rolled_back"] == 0.0
    assert m_win["exit/buffer_added"] > 0.0
    assert len(buf) > 0


def test_exit_empty_harvest_t_dim_action90_on_factored_model(tmp_path: Path) -> None:
    """Empty harvest on a factored8 model with action_mode='action90' uses t_dim=90 cleanly."""
    device = torch.device("cpu")
    ecfg = _make_fast_exit_cfg(eval_enabled=False, save_pre_post_checkpoints=False)
    ecfg.action_mode = "action90"
    cfg = _make_tiny_runner_cfg(tmp_path, exit_cfg=ecfg)
    model = ActorCriticEntityTx(cfg.model)
    assert model.is_factored is True
    learner = PPOLearner(model, cfg.ppo, device)
    orch = ExItPhaseOrchestrator(cfg, device, tmp_path)

    empty_counts = {
        "goal_rewind": 0,
        "high_dv": 0,
        "uniform": 0,
        "fallback": 0,
        "dv_triggers": 0,
        "dv_neg_count": 0,
        "dv_pos_count": 0,
        "dv_abs_sum": 0.0,
        "dv_ball_speed_sum": 0.0,
        "dv_ball_z_sum": 0.0,
        "dv_near_goal_count": 0,
        "dv_rewind_steps_sum": 0.0,
        "dv_rewound_count": 0,
    }
    orch._collect_mode_states = lambda *args, **kwargs: ([], [], dict(empty_counts), [], [])  # type: ignore[method-assign]
    seen_target_dims: list[int] = []
    orig_refine = orch._refine_actor_ppg

    def _spy_refine(*args, **kwargs):
        seen_target_dims.append(int(kwargs["target_probs"].shape[-1]))
        return orig_refine(*args, **kwargs)

    orch._refine_actor_ppg = _spy_refine  # type: ignore[method-assign]
    m = orch.run_phase(learner=learner, current_step=50, current_iter=2)
    assert seen_target_dims == [90]
    assert m["exit/roots_collected"] == 0.0
    assert m["exit/roots_kept"] == 0.0
    assert m["exit/accepted"] == 0.0
