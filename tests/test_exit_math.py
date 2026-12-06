"""Unit tests for PPG-ExIt math, prior-completed marginal projection, forward KL kernels, and MuZeroSearchFrontend.solve_batch."""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from rl.config import ModelConfig
from rl.distill.losses import (
    compute_denoised_kl_discrete90,
    compute_denoised_kl_factored8,
    discrete90_forward_kl_per_sample,
    factored8_forward_kl_per_sample,
)
from rl.distill.search_frontend import MuZeroFrontendConfig, MuZeroSearchFrontend
from rl.models import (
    ActorCriticEntityTx,
    FACTORED_DIMS,
    FACTORED_OFFSETS,
    FACTORED_TOTAL_LOGITS,
    _padded8x5_to_probs29,
    _probs29_to_padded8x5,
    project_sampled_factored8_to_marginals29,
)
from rl.models.heads import NEG_INF_MASK_VALUE, _logits29_to_padded8x5
from sim_core import make_sim_group

REPO_ROOT = Path(__file__).resolve().parents[1]


def _prior_probs29_f64(prior_logits29: torch.Tensor) -> torch.Tensor:
    """Compute exact float64 prior marginals [B, 29] respecting illegal masks (< -1e8)."""
    squeeze = prior_logits29.ndim == 1
    z = prior_logits29.unsqueeze(0) if squeeze else prior_logits29
    bsz = z.shape[0]
    out = torch.zeros((bsz, FACTORED_TOTAL_LOGITS), dtype=torch.float64)
    for d in range(8):
        s, e = FACTORED_OFFSETS[d], FACTORED_OFFSETS[d + 1]
        zd = z[:, s:e].to(torch.float64)
        leg = zd > -1e8
        any_leg = leg.any(dim=-1, keepdim=True)
        leg = torch.where(any_leg, leg, torch.ones_like(leg))
        zm = zd.masked_fill(~leg, -float("inf"))
        p = F.softmax(zm, dim=-1)
        p = torch.where(leg, p, torch.zeros_like(p))
        out[:, s:e] = p
    return out.squeeze(0) if squeeze else out


def _brute_force_full_space_projection(
    prior_logits29_1d: torch.Tensor,
    active_mask8_1d: torch.Tensor,
    cand_bins8: torch.Tensor,
    cand_valid: torch.Tensor,
    visit_counts: torch.Tensor,
    q_values: torch.Tensor,
    root_v: float,
    *,
    c_visit: float = 50.0,
    c_scale: float = 1.0,
    rescale_values: bool = False,
) -> tuple[torch.Tensor, float, float, torch.Tensor, list[tuple[int, ...]]]:
    """Enumerate EVERY legal joint action in A(s) and compute Danihelka's exact full-space policy + marginals."""
    prior29 = _prior_probs29_f64(prior_logits29_1d)
    act_axes = [d for d in range(8) if float(active_mask8_1d[d].item()) > 0.5]
    per_axis_p: list[torch.Tensor] = []
    per_axis_legal: list[list[int]] = []
    for d in range(8):
        s, e = FACTORED_OFFSETS[d], FACTORED_OFFSETS[d + 1]
        zd = prior_logits29_1d[s:e].to(torch.float64)
        pd = prior29[s:e]
        per_axis_p.append(pd)
        if d in act_axes:
            leg = [b for b in range(FACTORED_DIMS[d]) if float(zd[b].item()) > -1e8]
            if not leg:
                leg = list(range(FACTORED_DIMS[d]))
            per_axis_legal.append(leg)
        else:
            per_axis_legal.append([0])

    # Merge candidate slots by active-axis tuple
    merged_n: dict[tuple[int, ...], float] = {}
    merged_w: dict[tuple[int, ...], float] = {}
    for k in range(cand_bins8.shape[0]):
        if not bool(cand_valid[k].item()):
            continue
        key = tuple(int(cand_bins8[k, d].item()) if d in act_axes else 0 for d in range(8))
        n_k = max(0.0, float(visit_counts[k].item()))
        merged_n[key] = merged_n.get(key, 0.0) + n_k
        if n_k > 0.0:
            merged_w[key] = merged_w.get(key, 0.0) + n_k * float(q_values[k].item())

    # Enumerate all joint actions in A(s)
    all_actions: list[tuple[int, ...]] = list(itertools.product(*per_axis_legal))
    n_all = len(all_actions)
    p_full = torch.empty((n_all,), dtype=torch.float64)
    n_full = torch.zeros((n_all,), dtype=torch.float64)
    q_full = torch.zeros((n_all,), dtype=torch.float64)
    vis_full = torch.zeros((n_all,), dtype=torch.bool)

    for idx, act in enumerate(all_actions):
        prob = 1.0
        for d in act_axes:
            prob *= float(per_axis_p[d][act[d]].item())
        p_full[idx] = prob
        nk = merged_n.get(act, 0.0)
        if nk > 0.0:
            n_full[idx] = nk
            q_full[idx] = merged_w[act] / nk
            vis_full[idx] = True

    p_full = p_full / p_full.sum()

    # Exact Danihelka Eq. 33 v_mix
    sum_n = float(n_full.sum().item())
    if bool(vis_full.any()):
        p_vis = p_full[vis_full]
        p_tilde = p_vis / p_vis.sum()
        v_mix = (float(root_v) + sum_n * float((p_tilde * q_full[vis_full]).sum().item())) / (1.0 + sum_n)
    else:
        v_mix = float(root_v)

    q_hat = torch.where(vis_full, q_full, torch.full_like(q_full, v_mix))
    max_visit = float(n_full.max().item()) if n_all > 0 else 0.0
    scale = (c_visit + max_visit) * c_scale
    if rescale_values and bool(vis_full.any()):
        lo = float(q_hat.min().item())
        hi = float(q_hat.max().item())
        span = hi - lo
        sigma = scale * ((q_hat - lo) / span) if span >= 1e-8 else torch.zeros_like(q_hat)
    else:
        sigma = scale * q_hat

    log_p_full = torch.log(p_full.clamp_min(1e-300))
    pi_imp_full = F.softmax(log_p_full + sigma, dim=0)
    q_gain = float(((pi_imp_full - p_full) * q_hat).sum().item())

    # Marginalize pi_imp_full onto each axis
    marginals = prior29.clone()
    for d in act_axes:
        s, e = FACTORED_OFFSETS[d], FACTORED_OFFSETS[d + 1]
        marg_d = torch.zeros((FACTORED_DIMS[d],), dtype=torch.float64)
        for idx, act in enumerate(all_actions):
            marg_d[act[d]] += pi_imp_full[idx]
        marginals[s:e] = marg_d

    return marginals, q_gain, v_mix, pi_imp_full, all_actions


def test_pack_unpack_probs29_roundtrip() -> None:
    torch.manual_seed(0)
    x = torch.rand(5, FACTORED_TOTAL_LOGITS)
    packed = _probs29_to_padded8x5(x)
    assert packed.shape == (5, 8, 5)
    # Unused bins are exact 0.0
    assert torch.equal(packed[:, 0, 3:], torch.zeros(5, 2))
    assert torch.equal(packed[:, 5, 2:], torch.zeros(5, 3))
    assert torch.equal(packed[:, 6, 2:], torch.zeros(5, 3))
    assert torch.equal(packed[:, 7, 2:], torch.zeros(5, 3))
    unpacked = _padded8x5_to_probs29(packed)
    assert torch.equal(unpacked, x)


def test_zero_entropy_collapse_identity() -> None:
    """When all visited q_j == v_mix (e.g. equal to root_v), target_probs29 == prior_probs29 to <1e-6."""
    torch.manual_seed(42)
    bsz, k = 8, 6
    prior_logits = torch.randn(bsz, FACTORED_TOTAL_LOGITS)
    # Ground active mask: throttle(0), steer(1), jump(5), boost(6), handbrake(7)
    active_mask = torch.tensor([[1, 1, 0, 0, 0, 1, 1, 1]], dtype=torch.float32).expand(bsz, 8)
    cand_bins = torch.stack(
        [torch.randint(0, d, (bsz, k)) for d in FACTORED_DIMS], dim=-1
    )
    cand_valid = torch.ones(bsz, k, dtype=torch.bool)
    visit_counts = torch.randint(1, 12, (bsz, k)).float()
    root_v = torch.randn(bsz) * 0.5
    q_values = root_v.unsqueeze(-1).expand(bsz, k).clone()

    target_probs, q_gain, v_mix, stats = project_sampled_factored8_to_marginals29(
        prior_logits,
        active_mask,
        cand_bins,
        None,
        cand_valid,
        visit_counts,
        q_values,
        root_v,
        c_visit=50.0,
        c_scale=1.0,
    )
    prior_probs = _prior_probs29_f64(prior_logits).float()
    assert (target_probs - prior_probs).abs().max().item() < 1e-6
    assert q_gain.abs().max().item() < 1e-6
    assert (v_mix - root_v).abs().max().item() < 1e-6
    assert stats["mean_kl_to_prior"] < 1e-6
    assert stats["override_rate"] == 0.0


@pytest.mark.parametrize("mode", ["ground_120", "air_1500"])
@pytest.mark.parametrize("rescale_values", [False, True])
def test_brute_force_full_space_marginal_exactness(mode: str, rescale_values: bool) -> None:
    """Compare O(m*8) projection against enumerating ALL 120 (ground) and 1500 (air) joint actions."""
    torch.manual_seed(100 if mode == "ground_120" else 200)
    prior_logits = torch.randn(FACTORED_TOTAL_LOGITS) * 1.2
    if mode == "ground_120":
        # throttle(3) * steer(5) * jump(2) * boost(2) * handbrake(2) = 120
        active_mask = torch.tensor([1, 1, 0, 0, 0, 1, 1, 1], dtype=torch.float32)
    else:
        # throttle(3) * pitch(5) * yaw(5) * roll(5) * jump(2) * boost(2) = 1500
        active_mask = torch.tensor([1, 0, 1, 1, 1, 1, 1, 0], dtype=torch.float32)

    k = 10
    cand_bins = torch.stack([torch.randint(0, d, (k,)) for d in FACTORED_DIMS], dim=-1)
    cand_valid = torch.tensor([True, True, True, True, True, True, True, True, False, False])
    visit_counts = torch.tensor([11.0, 5.0, 3.0, 2.0, 1.0, 0.0, 0.0, 4.0, 99.0, 0.0])
    q_values = torch.tensor([0.35, -0.20, 0.72, 0.10, -0.55, float("nan"), 123.0, 0.48, float("nan"), 0.0])
    root_v = torch.tensor(0.15)

    ref_marg, ref_gain, ref_vmix, _, _ = _brute_force_full_space_projection(
        prior_logits,
        active_mask,
        cand_bins,
        cand_valid,
        visit_counts,
        q_values,
        float(root_v.item()),
        c_visit=50.0,
        c_scale=1.0,
        rescale_values=rescale_values,
    )

    got_marg, got_gain, got_vmix, _ = project_sampled_factored8_to_marginals29(
        prior_logits,
        active_mask,
        cand_bins,
        None,
        cand_valid,
        visit_counts,
        q_values,
        root_v,
        c_visit=50.0,
        c_scale=1.0,
        rescale_values=rescale_values,
    )

    assert (got_marg - ref_marg.float()).abs().max().item() < 1e-5
    assert abs(float(got_gain.item()) - ref_gain) < 1e-5
    assert abs(float(got_vmix.item()) - ref_vmix) < 1e-5


def test_theorem1_nonnegative_q_gain() -> None:
    """Theorem 1: full-space Completed-Q gain is always >= 0 and > 0 when visited Qs vary."""
    torch.manual_seed(77)
    bsz, k = 64, 8
    prior_logits = torch.randn(bsz, FACTORED_TOTAL_LOGITS) * 1.5
    active_mask = torch.randint(0, 2, (bsz, 8)).float()
    active_mask[:, 0] = 1.0  # Ensure at least one active axis
    cand_bins = torch.stack([torch.randint(0, d, (bsz, k)) for d in FACTORED_DIMS], dim=-1)
    cand_valid = torch.ones(bsz, k, dtype=torch.bool)
    visit_counts = torch.randint(0, 15, (bsz, k)).float()
    visit_counts[:, :3] = visit_counts[:, :3].clamp_min(1.0)
    q_values = torch.randn(bsz, k) * 0.4
    root_v = torch.randn(bsz) * 0.3

    _, q_gain, _, stats = project_sampled_factored8_to_marginals29(
        prior_logits, active_mask, cand_bins, None, cand_valid, visit_counts, q_values, root_v
    )
    assert torch.isfinite(q_gain).all()
    assert bool((q_gain >= -1e-7).all())
    assert float(q_gain.mean().item()) > 1e-3
    assert abs(stats["mean_q_gain"] - stats["expected_q_gain"]) < 1e-7


def test_gradient_equivalence_with_full_space_forward_kl() -> None:
    """autograd.grad of factored8_forward_kl_per_sample == autograd.grad of full-space KL(pi_imp^full || pi_theta)."""
    torch.manual_seed(314)
    prior_logits = torch.randn(FACTORED_TOTAL_LOGITS)
    active_mask = torch.tensor([1, 1, 0, 0, 0, 1, 1, 1], dtype=torch.float32)
    k = 8
    cand_bins = torch.stack([torch.randint(0, d, (k,)) for d in FACTORED_DIMS], dim=-1)
    cand_valid = torch.ones(k, dtype=torch.bool)
    visit_counts = torch.tensor([10.0, 6.0, 4.0, 2.0, 1.0, 1.0, 0.0, 0.0])
    q_values = torch.tensor([0.5, -0.3, 0.8, 0.1, -0.7, 0.2, 0.0, 0.0])
    root_v = torch.tensor(0.05)

    _, _, _, pi_imp_full, all_actions = _brute_force_full_space_projection(
        prior_logits, active_mask, cand_bins, cand_valid, visit_counts, q_values, float(root_v.item())
    )
    target_probs29, _, _, _ = project_sampled_factored8_to_marginals29(
        prior_logits, active_mask, cand_bins, None, cand_valid, visit_counts, q_values, root_v
    )

    # Evaluate gradient at a DIFFERENT student logit point theta != prior
    theta_init = torch.randn(FACTORED_TOTAL_LOGITS)

    # 1) Factored marginal KL gradient
    theta_a = theta_init.clone().requires_grad_(True)
    loss_a = factored8_forward_kl_per_sample(
        theta_a.unsqueeze(0), target_probs29.unsqueeze(0), active_mask.unsqueeze(0)
    ).sum()
    (grad_a,) = torch.autograd.grad(loss_a, theta_a)

    # 2) Brute-force full-space KL(pi_imp_full || pi_theta_full) gradient
    theta_b = theta_init.clone().to(torch.float64).requires_grad_(True)
    act_axes = [d for d in range(8) if active_mask[d] > 0.5]
    log_q_heads = [
        F.log_softmax(theta_b[FACTORED_OFFSETS[d] : FACTORED_OFFSETS[d + 1]], dim=0)
        for d in range(8)
    ]
    log_q_full = torch.stack(
        [sum(log_q_heads[d][act[d]] for d in act_axes) for act in all_actions]
    )
    pos = pi_imp_full > 0.0
    loss_b = (pi_imp_full[pos] * (torch.log(pi_imp_full[pos]) - log_q_full[pos])).sum()
    (grad_b,) = torch.autograd.grad(loss_b, theta_b)

    assert (grad_a - grad_b.float()).abs().max().item() < 1e-5
    # Inactive axes must have exact zero gradient
    for d in range(8):
        if active_mask[d] < 0.5:
            s, e = FACTORED_OFFSETS[d], FACTORED_OFFSETS[d + 1]
            assert grad_a[s:e].abs().max().item() == 0.0


def test_extreme_numerical_stress_and_edge_cases() -> None:
    """Stress fp32-overflowing Delta, log_p=-80, Z_S=1.0, empty V, duplicates, illegal/inactive masks, NaN Qs."""
    # Case 1: c_visit=500, |Delta| > 1000, log_p = -80, NaN in unvisited Q slots, illegal bin masked
    prior_logits = torch.zeros(1, FACTORED_TOTAL_LOGITS)
    prior_logits[0, 0] = -80.0
    prior_logits[0, 2] = 0.0
    prior_logits[0, 24] = -1e9  # jump=1 illegal
    active_mask = torch.tensor([[1, 1, 0, 0, 0, 1, 1, 1]], dtype=torch.float32)
    cand_bins = torch.tensor(
        [[[0, 0, 0, 0, 0, 0, 0, 0], [2, 2, 0, 0, 0, 0, 1, 0], [1, 1, 0, 0, 0, 0, 0, 0]]],
        dtype=torch.long,
    )
    cand_valid = torch.tensor([[True, True, True]])
    visits = torch.tensor([[500.0, 10.0, 0.0]])
    qs = torch.tensor([[2.5, -2.5, float("nan")]])
    rv = torch.tensor([0.0])

    tgt, qg, vm, _ = project_sampled_factored8_to_marginals29(
        prior_logits, active_mask, cand_bins, None, cand_valid, visits, qs, rv, c_visit=500.0, c_scale=1.0
    )
    assert torch.isfinite(tgt).all() and torch.isfinite(qg).all() and torch.isfinite(vm).all()
    assert float(tgt[0, 24].item()) == 0.0  # illegal jump=1 bin stays 0.0
    for d in range(8):
        s, e = FACTORED_OFFSETS[d], FACTORED_OFFSETS[d + 1]
        assert abs(float(tgt[0, s:e].sum().item()) - 1.0) < 1e-5

    # Case 2: Z_S = 1.0 (exhaustive enumeration of all 6 legal joint actions when only throttle(3) x boost(2) active)
    act_small = torch.tensor([[1, 0, 0, 0, 0, 0, 1, 0]], dtype=torch.float32)
    z_small = torch.randn(1, FACTORED_TOTAL_LOGITS)
    all_6 = [[t, 0, 0, 0, 0, 0, b, 0] for t in range(3) for b in range(2)]
    bins_6 = torch.tensor([all_6], dtype=torch.long)
    val_6 = torch.ones(1, 6, dtype=torch.bool)
    vis_6 = torch.tensor([[5.0, 3.0, 2.0, 1.0, 0.0, 4.0]])
    q_6 = torch.tensor([[0.6, -0.2, 0.4, 0.1, float("inf"), 0.8]])
    tgt_6, qg_6, vm_6, st_6 = project_sampled_factored8_to_marginals29(
        z_small, act_small, bins_6, None, val_6, vis_6, q_6, torch.tensor([0.2])
    )
    ref_6, ref_qg6, ref_vm6, _, _ = _brute_force_full_space_projection(
        z_small[0], act_small[0], bins_6[0], val_6[0], vis_6[0], q_6[0], 0.2
    )
    assert abs(st_6["mean_z_m"] - 1.0) < 1e-6
    assert (tgt_6[0] - ref_6.float()).abs().max().item() < 1e-5
    assert abs(float(qg_6[0].item()) - ref_qg6) < 1e-5
    assert abs(float(vm_6[0].item()) - ref_vm6) < 1e-5

    # Case 3: All-unvisited (V = empty) -> exact prior + q_gain = 0 + v_mix = root_v
    tgt_u, qg_u, vm_u, _ = project_sampled_factored8_to_marginals29(
        z_small, act_small, bins_6, None, val_6, torch.zeros_like(vis_6), torch.full_like(q_6, float("nan")), torch.tensor([-0.37])
    )
    assert (tgt_u[0] - _prior_probs29_f64(z_small[0]).float()).abs().max().item() < 1e-6
    assert float(qg_u[0].item()) == 0.0
    assert abs(float(vm_u[0].item()) - (-0.37)) < 1e-6

    # Case 4: Duplicate active-axis candidate slots merge identically (sum visits & visit-weighted Q)
    # Slots 0 and 1 have identical active bins (throttle=1, boost=1) but differ on inactive steer axis (0 vs 4).
    bins_dup = torch.tensor([[[1, 0, 0, 0, 0, 0, 1, 0], [1, 4, 0, 0, 0, 0, 1, 0], [2, 0, 0, 0, 0, 0, 0, 0]]], dtype=torch.long)
    val_dup = torch.tensor([[True, True, True]])
    vis_dup = torch.tensor([[3.0, 5.0, 2.0]])
    q_dup = torch.tensor([[0.2, 0.6, -0.1]])  # merged Q = (3*0.2 + 5*0.6)/8 = 0.45, N = 8

    bins_m = torch.tensor([[[1, 0, 0, 0, 0, 0, 1, 0], [2, 0, 0, 0, 0, 0, 0, 0]]], dtype=torch.long)
    val_m = torch.tensor([[True, True]])
    vis_m = torch.tensor([[8.0, 2.0]])
    q_m = torch.tensor([[0.45, -0.1]])

    tgt_d, qg_d, vm_d, _ = project_sampled_factored8_to_marginals29(
        z_small, act_small, bins_dup, None, val_dup, vis_dup, q_dup, torch.tensor([0.1])
    )
    tgt_m, qg_m, vm_m, _ = project_sampled_factored8_to_marginals29(
        z_small, act_small, bins_m, None, val_m, vis_m, q_m, torch.tensor([0.1])
    )
    assert (tgt_d - tgt_m).abs().max().item() < 1e-6
    assert (qg_d - qg_m).abs().max().item() < 1e-6
    assert (vm_d - vm_m).abs().max().item() < 1e-6


def test_forward_kl_kernels_parity_and_nan_free_grads() -> None:
    """factored8_forward_kl_per_sample & discrete90_forward_kl_per_sample match compute_denoised_kl_* with NaN-free grads."""
    torch.manual_seed(55)
    bsz = 12
    # --- Factored8 ---
    z29 = torch.randn(bsz, FACTORED_TOTAL_LOGITS, requires_grad=True)
    with torch.no_grad():
        z29_masked = z29.clone()
        z29_masked[:, 24] = NEG_INF_MASK_VALUE  # jump=1 illegal
    z29_a = z29_masked.clone().detach().requires_grad_(True)
    z29_b = z29_masked.clone().detach().requires_grad_(True)

    # Target with explicit 0.0 bins AND nonzero mass on illegal bin (must be masked cleanly)
    t29 = torch.rand(bsz, FACTORED_TOTAL_LOGITS)
    t29[:, 0] = 0.0
    t29[:, 24] = 0.5  # illegal bin
    for d in range(8):
        s, e = FACTORED_OFFSETS[d], FACTORED_OFFSETS[d + 1]
        t29[:, s:e] = t29[:, s:e] / t29[:, s:e].sum(dim=-1, keepdim=True).clamp_min(1e-8)
    act8 = torch.tensor([[1, 1, 0, 0, 0, 1, 1, 1]], dtype=torch.float32).expand(bsz, 8)

    per_s = factored8_forward_kl_per_sample(z29_a, t29, act8)
    assert per_s.shape == (bsz,)
    loss_fast = per_s.mean()
    loss_ref, _ = compute_denoised_kl_factored8(z29_b, t29, act8, reverse_weight=0.0)
    assert abs(float(loss_fast.item()) - float(loss_ref.item())) < 1e-6

    loss_fast.backward()
    loss_ref.backward()
    assert torch.isfinite(z29_a.grad).all()
    assert (z29_a.grad - z29_b.grad).abs().max().item() < 1e-6

    # --- Discrete90 ---
    z90_base = torch.randn(bsz, 90)
    am90 = torch.ones(bsz, 90, dtype=torch.uint8)
    am90[:, 32:] = 0
    z90_base[:, 32:] = NEG_INF_MASK_VALUE
    z90_a = z90_base.clone().requires_grad_(True)
    z90_b = z90_base.clone().requires_grad_(True)

    t90 = torch.zeros(bsz, 90)
    t90[:, :10] = F.softmax(torch.randn(bsz, 10), dim=-1)  # 80 exact-zero bins!

    per_90 = discrete90_forward_kl_per_sample(z90_a, t90, am90)
    assert per_90.shape == (bsz,)
    loss90_fast = per_90.mean()
    loss90_ref, _ = compute_denoised_kl_discrete90(z90_b, t90, am90, reverse_weight=0.0)
    assert abs(float(loss90_fast.item()) - float(loss90_ref.item())) < 1e-6

    loss90_fast.backward()
    loss90_ref.backward()
    assert torch.isfinite(z90_a.grad).all()
    assert (z90_a.grad - z90_b.grad).abs().max().item() < 1e-6


@pytest.mark.parametrize("action_mode", ["sampled_factored8", "action90"])
def test_muzero_search_frontend_solve_batch_and_rng_invariance(action_mode: str) -> None:
    """CPU smoke for solve_batch in both modes (in-memory model, bundle_path=''), global RNG invariance, and close()."""
    torch.manual_seed(17)
    mcfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, action_space="factored8", use_bf16=False)
    model = ActorCriticEntityTx(mcfg)

    grp, buf = make_sim_group(
        num_arenas=2,
        team_size=1,
        base_seed=202,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        collision_meshes_dir=REPO_ROOT / "assets",
        use_direct_controls=True,
    )
    try:
        grp.reset_all()
        snaps = [grp.capture_snapshot(0), grp.capture_snapshot(1)]
        blue_idx = torch.tensor([0, 2], dtype=torch.long)
        ent = buf.entities[blue_idx].clone()
        em = buf.entity_mask[blue_idx].clone()
        am = buf.action_mask[blue_idx].clone()
    finally:
        del grp, buf

    # Record global RNG state BEFORE constructing & running MuZeroSearchFrontend
    torch.manual_seed(12345)
    np.random.seed(12345)
    torch_state_before = torch.get_rng_state().clone()
    np_state_before = np.random.get_state()

    fcfg = MuZeroFrontendConfig(
        bundle_path="",
        action_mode=action_mode,
        num_candidates=4,
        num_simulations=8,
        edge_steps=2,
        max_batch_roots=2,
        max_sim_arenas=16,
        sim_threads=1,
        device="cpu",
        seed=99,
    )
    with MuZeroSearchFrontend(fcfg, model=model) as fe:
        target_probs, q_gain, root_v, v_mix, stats = fe.solve_batch(snaps, [0, 0], ent, em, am)

    # Idempotent close()
    fe.close()
    assert fe.sim_grp is None and fe.sim_buf is None

    # Verify global RNG untouched
    assert torch.equal(torch.get_rng_state(), torch_state_before)
    np_state_after = np.random.get_state()
    assert np.array_equal(np_state_after[1], np_state_before[1])
    assert np_state_after[2:] == np_state_before[2:]

    expected_dim = FACTORED_TOTAL_LOGITS if action_mode == "sampled_factored8" else 90
    assert target_probs.shape == (2, expected_dim)
    assert q_gain.shape == (2,)
    assert root_v.shape == (2,)
    assert v_mix.shape == (2,)
    assert torch.isfinite(target_probs).all()
    assert torch.isfinite(q_gain).all()
    assert bool((q_gain >= -1e-6).all())
    assert stats["roots"] == 2.0
    if action_mode == "sampled_factored8":
        for d in range(8):
            s, e = FACTORED_OFFSETS[d], FACTORED_OFFSETS[d + 1]
            assert torch.allclose(target_probs[:, s:e].sum(dim=-1), torch.ones(2), atol=1e-5)
    else:
        assert torch.allclose(target_probs.sum(dim=-1), torch.ones(2), atol=1e-5)
