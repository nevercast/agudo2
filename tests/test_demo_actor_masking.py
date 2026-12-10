"""Unit tests for Demolition Actor-Masking (CUDA-Graph-safe, critic/GAE untouched)."""
from __future__ import annotations

import copy

import pytest
import torch

from rl.config import ModelConfig, PPOConfig
from rl.models import ActorCriticEntityTx
from rl.ppo.gae import combine_advantages
from rl.ppo.learner import (
    PPOLearner,
    _demo_masked_actor_weights,
    actor_alive_mask,
)
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS


def _make_entities(batch_size: int, is_demoed: list[float], timers: list[float]) -> torch.Tensor:
    ent = torch.zeros((batch_size, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    for i, (d, t) in enumerate(zip(is_demoed, timers)):
        ent[i, 0, 21] = float(d)
        ent[i, 0, 22] = float(t)
    return ent


def test_actor_alive_mask_boundary() -> None:
    """Verify exact `(is_demoed > 0.5) & (respawn_timer_norm > 0.042)` boundary."""
    ent = _make_entities(
        5,
        is_demoed=[0.0, 1.0, 1.0, 1.0, 0.0],
        timers=[0.0, 0.80, 0.042, 0.043, 0.90],
    )
    mask = actor_alive_mask(ent)
    # idx 0: alive (1.0); idx 1: demoed (0.80 > 0.042 -> 0.0); idx 2: pre-respawn (<= 0.042 -> 1.0);
    # idx 3: demoed (0.043 > 0.042 -> 0.0); idx 4: not demoed (1.0)
    assert mask.tolist() == [1.0, 0.0, 1.0, 0.0, 1.0]


def test_combine_advantages_valid_mask_excludes_dead_frames() -> None:
    """Dead frames must be excluded from mean/std normalization and zeroed in combined advantages."""
    adv_sparse = torch.tensor([[1.0, 2.0, 3.0, 1000.0], [2.0, 3.0, 4.0, -1000.0]], dtype=torch.float32)
    adv_shape = torch.zeros_like(adv_sparse)
    adv_2ch = torch.stack([adv_sparse, adv_shape], dim=-1)  # [T=2, P=4, 2]
    valid = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0]], dtype=torch.float32)

    normed = combine_advantages(adv_2ch, shape_weight=0.0, normalize=True, valid_mask=valid)
    assert normed[0, 3].item() == 0.0
    assert normed[1, 3].item() == 0.0
    # Valid subset [1, 2, 3, 2, 3, 4] has mean 2.5 and std ~ 0.957 -> unaffected by +/-1000 outliers!
    valid_vals = normed[valid > 0.5]
    assert valid_vals.mean().item() == pytest.approx(0.0, abs=1e-5)
    assert valid_vals.std(unbiased=False).item() == pytest.approx(1.0, abs=1e-4)


def test_demo_masked_actor_weights_preserves_accum_sum_and_all_dead_safe() -> None:
    """Microbatch weight sum (e.g. 0.5 for accum=2) is preserved; 100%-demoed yields exact zeros (no NaN)."""
    mb_w = torch.full((4,), 0.125, dtype=torch.float32)  # sums to 0.5
    ent = _make_entities(4, [0.0, 1.0, 0.0, 1.0], [0.0, 0.5, 0.0, 0.2])
    w = _demo_masked_actor_weights(mb_w, ent)
    assert w.tolist() == pytest.approx([0.25, 0.0, 0.25, 0.0], abs=1e-6)
    assert w.sum().item() == pytest.approx(0.5, abs=1e-6)

    # 100% demoed microbatch -> exact zeros, finite, no NaN
    ent_dead = _make_entities(4, [1.0, 1.0, 1.0, 1.0], [0.5, 0.4, 0.3, 0.2])
    w_dead = _demo_masked_actor_weights(mb_w, ent_dead)
    assert torch.isfinite(w_dead).all()
    assert w_dead.sum().item() == 0.0


@pytest.mark.parametrize("action_space", ["discrete90", "factored8"])
@pytest.mark.parametrize("use_prior", [False, True])
def test_demo_actor_masking_zero_actor_grad_and_active_critic_grad(action_space: str, use_prior: bool) -> None:
    """Verify:
      1. Dead demoed frames (`timer > 0.042`) contribute EXACT ZERO gradient to actor parameters.
      2. Pre-respawn demoed frames (`timer <= 0.042`) contribute NON-ZERO gradient to actor parameters.
      3. Critic loss & gradients remain 100% active on dead demoed frames.
      4. 100%-demoed batch yields finite zero actor gradient (no NaNs).
    """
    torch.manual_seed(123)
    mcfg = ModelConfig(
        action_space=action_space,
        num_actions=NUM_ACTIONS,
        d_model=32,
        n_heads=2,
        n_layers=1,
        ffn_dim=64,
        use_bf16=False,
        critic_type="hl_gauss",
    )
    pcfg = PPOConfig(
        use_bf16=False,
        compile_learner=False,
        use_learner_cuda_graph=False,
        kl_prior_init_from_self=use_prior,
        kl_prior_coef_start=0.05 if use_prior else 0.0,
        kl_prior_coef_end=0.05 if use_prior else 0.0,
    )
    model = ActorCriticEntityTx(mcfg)
    prior_model = copy.deepcopy(model) if use_prior else None
    if prior_model is not None:
        # Perturb prior weights slightly so reverse-KL term is non-zero on alive frames
        with torch.no_grad():
            for p in prior_model.actor_head.parameters():
                p.add_(0.25)
    learner = PPOLearner(model, pcfg, torch.device("cpu"), kl_prior_model=prior_model)

    bsz = 8
    ent_base = torch.randn((bsz, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32) * 0.1
    # Frames 0..3 alive, 4..5 demoed (dead: timer=0.5), 6..7 pre-respawn (alive: timer=0.02)
    ent_base[:, 0, 21] = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    ent_base[:, 0, 22] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.5, 0.3, 0.02, 0.01])

    em = torch.ones((bsz, ENTITY_COUNT), dtype=torch.uint8)
    am = torch.ones((bsz, NUM_ACTIONS), dtype=torch.uint8)
    if action_space == "factored8":
        actions = torch.zeros((bsz, 8), dtype=torch.int64)
    else:
        actions = torch.arange(bsz, dtype=torch.int64) % NUM_ACTIONS
    old_lp = torch.full((bsz,), -2.0, dtype=torch.float32)
    adv_a = torch.tensor([1.0, -0.5, 0.8, -0.3, 0.5, -0.5, 1.2, -0.9], dtype=torch.float32)
    adv_b = adv_a.clone()
    # Wildly perturb ONLY the dead demoed frames (4, 5): actor gradients must be BIT-IDENTICAL!
    adv_b[4] = 9999.0
    adv_b[5] = -9999.0
    mb_w = torch.full((bsz,), 1.0 / bsz, dtype=torch.float32)
    ent_coef_t = torch.tensor(0.001, dtype=torch.float32)
    kl_coef_t = torch.tensor(0.05, dtype=torch.float32)

    def _actor_grads(ent_in: torch.Tensor, adv_in: torch.Tensor) -> list[torch.Tensor]:
        model.zero_grad(set_to_none=True)
        if use_prior:
            assert learner.kl_prior_model is not None
            loss, *_ = learner._raw_actor_loss_with_magnet(
                ent_in, em, am, actions, old_lp, adv_in, ent_coef_t, kl_coef_t, mb_w
            )
        else:
            loss, *_ = learner._raw_actor_loss(
                ent_in, em, am, actions, old_lp, adv_in, ent_coef_t, mb_w
            )
        assert torch.isfinite(loss)
        loss.backward()
        return [
            p.grad.detach().clone()
            for p in list(model.actor_trunk.parameters()) + list(model.actor_head.parameters())
            if p.grad is not None
        ]

    g_a = _actor_grads(ent_base, adv_a)
    g_b = _actor_grads(ent_base, adv_b)
    assert len(g_a) > 0 and len(g_a) == len(g_b)
    for ga, gb in zip(g_a, g_b):
        assert torch.allclose(ga, gb, atol=1e-6, rtol=1e-6), "Dead demoed frames leaked into actor gradients!"

    # Perturbing pre-respawn frames (6, 7) MUST change actor gradients!
    adv_pre = adv_a.clone()
    adv_pre[6] = 50.0
    adv_pre[7] = -50.0
    g_pre = _actor_grads(ent_base, adv_pre)
    max_diff_pre = max(float((ga - gp).abs().max().item()) for ga, gp in zip(g_a, g_pre))
    assert max_diff_pre > 1e-4, "Pre-respawn frames (timer <= 0.042) were unexpectedly masked!"

    # 100%-demoed batch -> exact zero actor gradient, finite, zero NaNs; critic gradient STILL active!
    ent_all_dead = ent_base.clone()
    ent_all_dead[:, 0, 21] = 1.0
    ent_all_dead[:, 0, 22] = 0.6
    g_dead = _actor_grads(ent_all_dead, adv_a)
    for gd in g_dead:
        assert torch.isfinite(gd).all()
        assert float(gd.abs().max().item()) == 0.0

    # Critic MUST still get active non-zero gradients on 100%-demoed frames!
    model.zero_grad(set_to_none=True)
    ret_d = torch.randn((bsz,), dtype=torch.float32)
    ret_s = torch.randn((bsz,), dtype=torch.float32)
    c_loss, *_ = learner._raw_critic_loss(ent_all_dead, em, ret_d, ret_s, mb_w)
    assert torch.isfinite(c_loss)
    c_loss.backward()
    c_grad_norm = max(
        float(p.grad.abs().max().item())
        for p in list(model.critic_trunk.parameters()) + list(model.critic_head.parameters())
        if p.grad is not None
    )
    assert c_grad_norm > 1e-5, "Critic gradients should remain 100% active on demoed frames!"
