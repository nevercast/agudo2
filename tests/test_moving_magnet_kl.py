"""Mathematical & systems verification tests for Exp 2.1a (R-NaD / MMD Moving Magnet KL)."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from rl.config import (
    CurriculumConfig,
    LeagueConfig,
    ModelConfig,
    PPOConfig,
    SimConfig,
    TrainConfig,
)
from rl.models import ActorCriticEntityTx
from rl.models.heads import evaluate_factored_actions
from rl.ppo.learner import PPOLearner
from rl.ppo.runner import AsyncPPORunner


def _make_small_model(action_space: str = "discrete90", equivariant: bool = True) -> ActorCriticEntityTx:
    cfg = ModelConfig(
        entity_count=42,
        entity_dim=26,
        num_actions=90,
        action_space=action_space,
        d_model=32,
        n_heads=2,
        n_layers=1,
        ffn_dim=64,
        use_bf16=False,
        equivariant_x_mirror=equivariant,
        critic_type="hl_gauss",
    )
    return ActorCriticEntityTx(cfg)


def _make_synthetic_batch(bsz: int = 16, seed: int = 7) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    entities = torch.randn((bsz, 8, 26), generator=g)
    pads = torch.randn((bsz, 34, 11), generator=g)
    emask = torch.ones((bsz, 8), dtype=torch.uint8)
    emask[:, 4:] = 0
    # Partial action mask: ~50% illegal actions to test exact mask exclusion (zero NaNs!)
    amask = (torch.rand((bsz, 90), generator=g) > 0.45).to(torch.uint8)
    amask[:, 0] = 1  # guarantee at least 1 legal action
    actions = torch.zeros((bsz,), dtype=torch.int32)
    old_lp = torch.full((bsz,), -3.0, dtype=torch.float32)
    adv = torch.randn((bsz,), generator=g)
    return {
        "entities": entities,
        "pads": pads,
        "emask": emask,
        "amask": amask,
        "actions": actions,
        "old_lp": old_lp,
        "adv": adv,
    }


def test_reverse_vs_forward_kl_exact_math_and_masking() -> None:
    torch.manual_seed(123)
    model = _make_small_model("discrete90", equivariant=True)
    magnet = copy.deepcopy(model)
    batch = _make_synthetic_batch(bsz=12)

    # Zero-padded tail weights (last 4 samples must be strictly ignored!)
    w = torch.zeros((12,), dtype=torch.float32)
    w[:8] = 1.0 / 8.0

    ppo_rev = PPOConfig(
        kl_prior_direction="reverse",
        kl_prior_coef_start=0.05,
        kl_prior_coef_end=0.05,
        compile_learner=False,
        use_learner_cuda_graph=False,
        use_bf16=False,
    )
    learner_rev = PPOLearner(model, ppo_rev, torch.device("cpu"), kl_prior_model=magnet)

    # 1. Identical weights => Reverse KL == 0 and gradient of KL term == 0
    _, _, _, _, _, kl_zero = learner_rev._raw_actor_loss_with_magnet(
        batch["entities"],
        batch["emask"],
        batch["amask"],
        batch["actions"],
        batch["old_lp"],
        torch.zeros_like(batch["adv"]),
        torch.tensor(0.0),
        torch.tensor(0.05),
        w,
        batch["pads"],
    )
    assert torch.isfinite(kl_zero)
    assert abs(float(kl_zero.item())) < 1e-6

    # Perturb actor head logits so pi != rho (asymmetric distribution -> reverse KL != forward KL!)
    with torch.no_grad():
        model.actor_head.logits.weight.add_(0.4 * torch.randn_like(model.actor_head.logits.weight))
        model.actor_head.logits.bias.add_(0.6 * torch.randn_like(model.actor_head.logits.bias))

    # Ground-truth analytical FP32 reverse & forward KL on active (w > 0) legal actions
    with torch.no_grad():
        z_cur = model.actor_logits(batch["entities"], batch["emask"], batch["amask"], pads=batch["pads"]).float()
        z_mag = magnet.actor_logits(batch["entities"], batch["emask"], batch["amask"], pads=batch["pads"]).float()
        lp_cur = F.log_softmax(z_cur, dim=-1)
        lp_mag = F.log_softmax(z_mag, dim=-1)
        p_cur = lp_cur.exp()
        p_mag = lp_mag.exp()
        legal = batch["amask"].bool()
        expected_rev = (
            torch.where(legal, p_cur * (lp_cur - lp_mag), torch.zeros_like(p_cur)).sum(dim=-1) * w
        ).sum()
        expected_fwd = (
            torch.where(legal, p_mag * (lp_mag - lp_cur), torch.zeros_like(p_mag)).sum(dim=-1) * w
        ).sum()

    loss_rev, _, _, _, _, kl_rev = learner_rev._raw_actor_loss_with_magnet(
        batch["entities"],
        batch["emask"],
        batch["amask"],
        batch["actions"],
        batch["old_lp"],
        torch.zeros_like(batch["adv"]),
        torch.tensor(0.0),
        torch.tensor(1.0),
        w,
        batch["pads"],
    )
    assert float(kl_rev.item()) > 0.01
    assert torch.allclose(kl_rev, expected_rev, atol=1e-5, rtol=1e-4)
    assert abs(float(expected_rev.item()) - float(expected_fwd.item())) > 1e-3

    # Backward pass: gradient flows into model actor, ZERO gradient flows into magnet!
    model.zero_grad()
    loss_rev.backward()
    actor_grad_norm = sum(p.grad.abs().sum().item() for p in learner_rev.actor_params if p.grad is not None)
    assert actor_grad_norm > 0.0
    assert all(p.grad is None for p in magnet.parameters())

    # 2. Forward KL backward-compatibility check
    ppo_fwd = PPOConfig(
        kl_prior_direction="forward",
        kl_prior_coef_start=0.05,
        kl_prior_coef_end=0.05,
        compile_learner=False,
        use_learner_cuda_graph=False,
        use_bf16=False,
    )
    learner_fwd = PPOLearner(model, ppo_fwd, torch.device("cpu"), kl_prior_model=magnet)
    _, _, _, _, _, kl_fwd = learner_fwd._raw_actor_loss_with_magnet(
        batch["entities"],
        batch["emask"],
        batch["amask"],
        batch["actions"],
        batch["old_lp"],
        torch.zeros_like(batch["adv"]),
        torch.tensor(0.0),
        torch.tensor(1.0),
        w,
        batch["pads"],
    )
    assert torch.allclose(kl_fwd, expected_fwd, atol=1e-5, rtol=1e-4)


def test_reverse_kl_gradient_pulls_policy_toward_magnet() -> None:
    """One GD step on pure reverse KL(pi_theta || rho) must strictly decrease KL(pi_theta || rho)."""
    torch.manual_seed(99)
    model = _make_small_model("discrete90", equivariant=True)
    magnet = copy.deepcopy(model)
    with torch.no_grad():
        model.actor_head.logits.weight.add_(0.35 * torch.randn_like(model.actor_head.logits.weight))
    batch = _make_synthetic_batch(bsz=16, seed=11)
    w = torch.full((16,), 1.0 / 16.0, dtype=torch.float32)

    ppo_cfg = PPOConfig(
        kl_prior_direction="reverse",
        kl_prior_coef_start=1.0,
        kl_prior_coef_end=1.0,
        compile_learner=False,
        use_learner_cuda_graph=False,
        use_bf16=False,
    )
    learner = PPOLearner(model, ppo_cfg, torch.device("cpu"), kl_prior_model=magnet)
    opt = torch.optim.SGD(learner.actor_params, lr=0.1)

    kl_vals = []
    for _ in range(3):
        opt.zero_grad()
        loss_i, _, _, _, _, kl_i = learner._raw_actor_loss_with_magnet(
            batch["entities"],
            batch["emask"],
            batch["amask"],
            batch["actions"],
            batch["old_lp"],
            torch.zeros_like(batch["adv"]),
            torch.tensor(0.0),
            torch.tensor(1.0),
            w,
            batch["pads"],
        )
        kl_vals.append(float(kl_i.item()))
        loss_i.backward()
        opt.step()

    with torch.no_grad():
        _, _, _, _, _, kl_final = learner._raw_actor_loss_with_magnet(
            batch["entities"],
            batch["emask"],
            batch["amask"],
            batch["actions"],
            batch["old_lp"],
            torch.zeros_like(batch["adv"]),
            torch.tensor(0.0),
            torch.tensor(1.0),
            w,
            batch["pads"],
        )
    kl_vals.append(float(kl_final.item()))
    assert all(kl_vals[i + 1] < kl_vals[i] for i in range(len(kl_vals) - 1)), f"KL not strictly decreasing: {kl_vals}"
    assert kl_vals[-1] < kl_vals[0] * 0.80


def test_factored8_reverse_kl_support() -> None:
    torch.manual_seed(42)
    z = torch.randn((8, 29))
    z_prior = torch.randn((8, 29))
    bins = torch.zeros((8, 8), dtype=torch.int32)
    active = torch.ones((8, 8), dtype=torch.float32)
    _, _, kl_zero = evaluate_factored_actions(z, bins, active, prior_logits29=z, kl_direction="reverse")
    _, _, kl_rev = evaluate_factored_actions(z, bins, active, prior_logits29=z_prior, kl_direction="reverse")
    _, _, kl_fwd = evaluate_factored_actions(z, bins, active, prior_logits29=z_prior, kl_direction="forward")
    assert torch.allclose(kl_zero, torch.zeros_like(kl_zero), atol=1e-6)
    assert (kl_rev > 0.0).all()
    assert not torch.allclose(kl_rev, kl_fwd, atol=1e-3)


def test_ema_update_strictly_inplace_and_exact_polyak() -> None:
    """In-place Polyak EMA must preserve every `.data_ptr()` for CUDA-graph safety."""
    torch.manual_seed(7)
    model = _make_small_model("discrete90", equivariant=True)
    magnet = copy.deepcopy(model)
    with torch.no_grad():
        for p in model.actor_trunk.parameters():
            p.add_(1.0)
        for p in model.actor_head.parameters():
            p.add_(2.0)

    ppo_cfg = PPOConfig(
        kl_prior_direction="reverse",
        kl_prior_coef_start=0.01,
        kl_prior_coef_end=0.01,
        kl_prior_ema_tau=0.25,
        compile_learner=False,
        use_learner_cuda_graph=False,
        use_bf16=False,
    )
    learner = PPOLearner(model, ppo_cfg, torch.device("cpu"), kl_prior_model=magnet)

    before_ptrs = [p.data_ptr() for p in magnet.parameters()]
    before_head_w = magnet.actor_head.logits.weight.detach().clone()
    target_head_w = model.actor_head.logits.weight.detach().clone()
    before_critic_w = magnet.critic_head.v_sparse.weight.detach().clone()

    learner.update_kl_prior_ema_inplace(0.25)

    after_ptrs = [p.data_ptr() for p in magnet.parameters()]
    assert before_ptrs == after_ptrs, "EMA update must be strictly in-place (CUDA graph safety)!"
    expected = before_head_w * 0.75 + target_head_w * 0.25
    assert torch.allclose(magnet.actor_head.logits.weight, expected, atol=1e-6)
    # Critic weights on magnet are untouched (actor-only EMA)
    assert torch.equal(magnet.critic_head.v_sparse.weight, before_critic_w)


def test_config_validation_rejects_invalid_magnet_args() -> None:
    model = _make_small_model("discrete90")
    with pytest.raises(ValueError, match="kl_prior_direction"):
        PPOLearner(model, PPOConfig(kl_prior_direction="sym", compile_learner=False), torch.device("cpu"))
    with pytest.raises(ValueError, match="kl_prior_ema_tau"):
        PPOLearner(model, PPOConfig(kl_prior_ema_tau=1.5, compile_learner=False), torch.device("cpu"))
    with pytest.raises(ValueError, match="kl_prior_ema_interval_iters"):
        PPOLearner(model, PPOConfig(kl_prior_ema_interval_iters=0, compile_learner=False), torch.device("cpu"))


def test_runner_moving_magnet_cpu_smoke_and_resume(tmp_path: Path) -> None:
    """End-to-end CPU AsyncPPORunner smoke test: init_from_self + reverse KL + EMA + save/resume."""
    out_dir = tmp_path / "magnet_smoke"
    cfg = TrainConfig(
        run_name="test-magnet-smoke",
        output_dir=str(out_dir),
        seed=1234,
        total_timesteps=256,
        log_interval_iters=1,
        checkpoint_interval_iters=0,
        resume=False,
        sim=SimConfig(
            num_arenas_per_group=4,
            num_groups=1,
            team_size=1,
            num_threads_per_group=1,
            tick_skip=8,
            action_delay=7,
            no_touch_seconds=10.0,
            max_episode_seconds=20.0,
            collision_meshes_dir="assets",
            pin_threads=False,
        ),
        model=ModelConfig(
            action_space="discrete90",
            d_model=32,
            n_heads=2,
            n_layers=1,
            ffn_dim=64,
            use_bf16=False,
            equivariant_x_mirror=True,
            critic_type="hl_gauss",
        ),
        ppo=PPOConfig(
            steps_per_rollout=16,
            minibatch_size=64,
            microbatch_size=32,
            epochs=1,
            critic_epochs=1,
            actor_lr=1e-3,
            critic_lr=1e-3,
            critic_max_grad_norm=5.0,
            kl_prior_direction="reverse",
            kl_prior_init_from_self=True,
            kl_prior_coef_start=0.03,
            kl_prior_coef_end=0.03,
            kl_prior_ema_tau=0.1,
            kl_prior_ema_interval_iters=1,
            use_bf16=False,
            compile_learner=False,
            use_learner_cuda_graph=False,
            use_cuda_graph=False,
            async_learner=False,
            plasticity_log_interval=0,
        ),
        curriculum=CurriculumConfig(kickoff_weight=1.0),
        league=LeagueConfig(enabled=False),
    )

    runner1 = AsyncPPORunner(cfg, device_override="cpu")
    assert runner1.learner.kl_prior_model is not None
    init_mag_w = runner1.learner.kl_prior_model.actor_head.logits.weight.detach().clone()
    hist1 = runner1.run()
    assert len(hist1) >= 2
    # After training, magnet moved smoothly via EMA and stays distinct from init & finite KL logged
    after_mag_w = runner1.learner.kl_prior_model.actor_head.logits.weight.detach().clone()
    assert not torch.equal(init_mag_w, after_mag_w), "Moving magnet EMA should advance over iterations"
    assert all(r["ppo/kl_prior_coef"] == pytest.approx(0.03) for r in hist1)
    assert all(r["ppo/kl_prior"] >= 0.0 for r in hist1)

    # Resume from saved checkpoint and confirm exact moving-magnet actor state restoration!
    cfg_res = copy.deepcopy(cfg)
    cfg_res.resume = True
    cfg_res.total_timesteps = 384
    runner2 = AsyncPPORunner(cfg_res, device_override="cpu")
    assert runner2.learner.kl_prior_model is not None
    resumed_mag_w = runner2.learner.kl_prior_model.actor_head.logits.weight.detach().clone()
    assert torch.allclose(after_mag_w, resumed_mag_w, atol=1e-6), "Saved moving-magnet state must restore exactly on resume!"
    hist2 = runner2.run()
    assert len(hist2) >= 1
    assert all(r["ppo/kl_prior"] >= 0.0 for r in hist2)
