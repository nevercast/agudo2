"""Unit tests for the Counterfactual ExIt Wayfinder + Block-Soup Steering."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from interp.merge_search.blocks import BLOCK_GROUPS_10
from interp.wayfinder import (
    actor_key_slices_from_model,
    compute_block_wayfinder_grad,
    flatten_actor_vector,
    score_candidate_alignment,
    steer_block_soup,
)
from rl.config import ModelConfig
from rl.models import ActorCriticEntityTx


def _make_tiny_entity_tx(*, seed: int = 123, equivariant_x_mirror: bool = True) -> ActorCriticEntityTx:
    torch.manual_seed(seed)
    cfg = ModelConfig(
        entity_count=42,
        entity_dim=26,
        num_actions=90,
        action_space="discrete90",
        d_model=32,
        n_heads=2,
        n_layers=3,
        ffn_dim=64,
        activation="silu",
        use_bf16=False,
        equivariant_x_mirror=equivariant_x_mirror,
        critic_type="scalar",
    )
    model = ActorCriticEntityTx(cfg)
    model.eval()
    return model


def _make_synthetic_batch(
    n_states: int = 16,
    *,
    seed: int = 99,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    entities = torch.randn((n_states, 42, 26), generator=g, dtype=torch.float32) * 0.25
    # Keep ego/ball/context valid and toggle teammate/opponent slots cleanly
    entity_mask = torch.ones((n_states, 42), dtype=torch.uint8)
    entity_mask[:, 2:4] = 0
    entity_mask[:, 5:7] = 0

    action_mask = (torch.rand((n_states, 90), generator=g) > 0.35).to(torch.uint8)
    # Guarantee at least 4 legal actions per row
    action_mask[:, :4] = 1

    raw_tgt = torch.rand((n_states, 90), generator=g, dtype=torch.float32) + 0.05
    raw_tgt = raw_tgt * action_mask.float()
    pi_exit = raw_tgt / raw_tgt.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return entities, entity_mask, action_mask, pi_exit


def test_wayfinder_grad_exact_positive_alignment() -> None:
    model = _make_tiny_entity_tx(seed=7, equivariant_x_mirror=True)
    entities, entity_mask, action_mask, pi_exit = _make_synthetic_batch(16, seed=11)

    ks, part = actor_key_slices_from_model(model, preset="10block")
    assert part.block_names == tuple(name for name, _ in BLOCK_GROUPS_10)
    theta_0 = flatten_actor_vector(model, ks)

    wf = compute_block_wayfinder_grad(
        model,
        entities,
        entity_mask,
        action_mask,
        pi_exit,
        key_slices=ks,
        partition=part,
        batch_size=8,
    )
    assert wf.total_grad_norm > 0.0
    assert np.all(np.isfinite(wf.grad_flat))
    assert np.all(np.isfinite(wf.kl_base_per_state))

    eta = 1e-3
    theta_pos = theta_0 + eta * wf.grad_flat
    theta_neg = theta_0 - eta * wf.grad_flat

    scores = score_candidate_alignment(
        model,
        theta_0,
        {"aligned_pos": theta_pos, "anti_neg": theta_neg, "zero_base": theta_0.copy()},
        wf,
        entities,
        entity_mask,
        action_mask,
        pi_exit,
        batch_size=8,
    )
    by_name = {s.name: s for s in scores}

    pos = by_name["aligned_pos"]
    assert pos.total_cosine == pytest.approx(1.0, abs=1e-6)
    assert pos.total_dot > 0.0
    assert pos.delta_kl > 0.0
    for blk_name in part.block_names:
        if wf.block_grad_norms[blk_name] > 1e-10:
            assert pos.block_cosine[blk_name] == pytest.approx(1.0, abs=1e-6)
            assert pos.block_dot[blk_name] > 0.0

    neg = by_name["anti_neg"]
    assert neg.total_cosine == pytest.approx(-1.0, abs=1e-6)
    assert neg.total_dot < 0.0
    assert neg.delta_kl < 0.0

    zero = by_name["zero_base"]
    assert zero.delta_l2 == pytest.approx(0.0, abs=1e-12)
    assert zero.total_cosine == pytest.approx(0.0, abs=1e-12)
    assert zero.delta_kl == pytest.approx(0.0, abs=1e-7)

    # Caller's model weights must remain untouched at theta_0
    np.testing.assert_allclose(flatten_actor_vector(model, ks), theta_0, atol=1e-7)


def test_action_mask_illegal_actions_never_nan_and_invariant() -> None:
    model = _make_tiny_entity_tx(seed=21, equivariant_x_mirror=False)
    entities, entity_mask, action_mask, pi_exit = _make_synthetic_batch(12, seed=29)

    # Force heavy masking + a degenerate all-false row + nonzero probability on illegal slots
    action_mask[:4, 2:] = 0
    action_mask[:4, :2] = 1
    action_mask[4, :] = 0  # completely empty mask fallback edge case

    pi_corrupt = pi_exit.clone()
    pi_corrupt[:4, 50:] = 999.0  # massive illegal mass that MUST be masked out

    ks, part = actor_key_slices_from_model(model, preset="10block")
    theta_0 = flatten_actor_vector(model, ks)

    wf_clean = compute_block_wayfinder_grad(
        model, entities, entity_mask, action_mask, pi_exit, key_slices=ks, partition=part
    )
    wf_corrupt = compute_block_wayfinder_grad(
        model, entities, entity_mask, action_mask, pi_corrupt, key_slices=ks, partition=part
    )

    assert np.all(np.isfinite(wf_clean.grad_flat))
    assert np.all(np.isfinite(wf_clean.kl_base_per_state))
    assert np.all(np.isfinite(wf_corrupt.grad_flat))
    assert np.all(np.isfinite(wf_corrupt.kl_base_per_state))

    # On rows 0..3, illegal actions (>=2) were masked out so corrupting slots 50..89
    # changes only the unmasked renormalization? Wait: slots 0..1 keep same ratio, so
    # normalized legal distribution on rows 0..3 is identical, and rows 5..11 were unchanged;
    # row 4 had all-zero mask fallback so ignore row 4 if fallback activates; check clean subset!
    entities_sub = entities[:4]
    em_sub = entity_mask[:4]
    am_sub = action_mask[:4]
    pi_sub_clean = pi_exit[:4]
    pi_sub_corrupt = pi_exit[:4].clone()
    pi_sub_corrupt[:, 50:] = 123.0  # strictly illegal indices on rows 0..3

    wf_a = compute_block_wayfinder_grad(
        model, entities_sub, em_sub, am_sub, pi_sub_clean, key_slices=ks, partition=part
    )
    wf_b = compute_block_wayfinder_grad(
        model, entities_sub, em_sub, am_sub, pi_sub_corrupt, key_slices=ks, partition=part
    )
    np.testing.assert_allclose(wf_a.grad_flat, wf_b.grad_flat, atol=1e-6, rtol=1e-5)
    assert wf_a.kl_base_mean == pytest.approx(wf_b.kl_base_mean, abs=1e-6)

    # Also verify steer_block_soup remains finite under heavy masking + empty row
    cand = {"pos": theta_0 + 1e-2 * wf_corrupt.grad_flat}
    soup = steer_block_soup(
        model,
        theta_0,
        cand,
        wf_corrupt,
        entities,
        entity_mask,
        action_mask,
        pi_corrupt,
        steps=10,
        top_k_swaps=2,
    )
    assert np.isfinite(soup.kl_exit_after)
    assert np.all(np.isfinite(soup.soup_vector))


def test_steer_block_soup_strictly_decreases_kl() -> None:
    model = _make_tiny_entity_tx(seed=42, equivariant_x_mirror=True)
    entities, entity_mask, action_mask, pi_exit = _make_synthetic_batch(20, seed=55)
    base_ent, base_em, base_am, _ = _make_synthetic_batch(16, seed=77)

    ks, part = actor_key_slices_from_model(model, preset="10block")
    theta_0 = flatten_actor_vector(model, ks)

    wf = compute_block_wayfinder_grad(
        model, entities, entity_mask, action_mask, pi_exit, key_slices=ks, partition=part
    )

    # Build two complementary block-specialist candidates + one adversarial distractor
    g = wf.grad_flat
    cand_early = theta_0.copy()
    cand_late = theta_0.copy()
    for blk in part.blocks[:5]:
        cand_early[blk.indices] += 0.05 * g[blk.indices]
    for blk in part.blocks[5:]:
        cand_late[blk.indices] += 0.05 * g[blk.indices]
    cand_bad = theta_0 - 0.05 * g

    soup = steer_block_soup(
        model,
        theta_0,
        {"early_blocks": cand_early, "late_blocks": cand_late, "bad": cand_bad},
        wf,
        entities,
        entity_mask,
        action_mask,
        pi_exit,
        base_name="tiny_base",
        baseline_entities=base_ent,
        baseline_entity_mask=base_em,
        baseline_action_mask=base_am,
        kl_anchor_weight=0.10,
        l2_weight=1e-4,
        weight_bounds=(-0.5, 1.5),
        steps=35,
        lr=0.10,
        top_k_swaps=4,
    )

    assert soup.kl_exit_after < soup.kl_exit_before
    assert soup.delta_kl_exit > 0.0
    assert np.isfinite(soup.kl_baseline_after)
    assert np.all(soup.block_weights >= -0.5 - 1e-6)
    assert np.all(soup.block_weights <= 1.5 + 1e-6)
    assert len(soup.top_block_swaps) == 4
    # Caller's model weights remain unmodified
    np.testing.assert_allclose(flatten_actor_vector(model, ks), theta_0, atol=1e-7)
