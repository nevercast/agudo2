"""Loss functions, entropy-capped temperature solver, HL-Gauss critic, and Completed-Q targets
for agudo2's 3-Stage Offline Search-Augmented Distillation pipeline.
"""
from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rl.config import ModelConfig
from rl.models.entity_tx import EntityTxTrunk
from rl.models.heads import (
    FACTORED_OFFSETS,
    FACTORED_TOTAL_LOGITS,
    NEG_INF_MASK_VALUE,
    _logits29_to_padded8x5,
    factored_active_axis_mask,
)

# ---------------------------------------------------------------------------
# 1. Per-State Entropy-Capped Temperature Solver (Vectorized Log-Space Bisection)
# ---------------------------------------------------------------------------

def _categorical_entropy(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Compute per-row Shannon entropy H(softmax(logits)) over legal actions [B]."""
    masked = logits.masked_fill(~legal_mask, NEG_INF_MASK_VALUE)
    log_p = F.log_softmax(masked, dim=-1)
    p = torch.where(legal_mask, log_p.exp(), torch.zeros_like(log_p))
    ent = -(p * log_p.clamp_min(-100.0)).sum(dim=-1)
    return ent.clamp_min(0.0)


@torch.no_grad()
def fixed_temperature_target(
    logits: torch.Tensor,
    legal_mask: torch.Tensor | None = None,
    *,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute confidence-preserving fixed-temperature target distribution `softmax(z / T_0)`.

    Unlike per-state entropy capping (`solve_entropy_capped_temperature`), a constant
    temperature `T_0 > 0` preserves strict monotonicity between teacher logit margin
    and target confidence (zero confidence inversion; bounded `1/T_0` Lipschitz constant).

    Returns:
        probs:      [B, A] float32 sharpened target probabilities.
        temps:      [B]    float32 constant temperature tensor filled with `T_0`.
        ent_before: [B]    float32 teacher entropy at T=1.0.
        ent_after:  [B]    float32 resulting target entropy at T=T_0.
    """
    z = logits.float()
    if legal_mask is None:
        legal = z > -1e8
    else:
        legal = legal_mask.bool()
    any_legal = legal.any(dim=-1, keepdim=True)
    legal = torch.where(any_legal, legal, torch.ones_like(legal))

    t_val = max(1e-4, float(temperature))
    neg_add = torch.where(legal, torch.zeros_like(z), torch.full_like(z, NEG_INF_MASK_VALUE))
    z_masked = z + neg_add
    z_max = z_masked.max(dim=-1, keepdim=True).values
    z_shift = torch.where(legal, z - z_max, torch.zeros_like(z))

    lp0 = F.log_softmax(z_shift + neg_add, dim=-1)
    p0 = lp0.exp()
    ent_before = (-(p0 * lp0.clamp_min(-100.0)).sum(dim=-1)).clamp_min(0.0)

    if abs(t_val - 1.0) < 1e-6:
        probs = torch.where(legal, p0, torch.zeros_like(p0))
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        ent_after = ent_before
    else:
        lp_t = F.log_softmax((z_shift / t_val) + neg_add, dim=-1)
        p_t = torch.where(legal, lp_t.exp(), torch.zeros_like(lp_t))
        probs = p_t / p_t.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        ent_after = (-(probs * lp_t.clamp_min(-100.0)).sum(dim=-1)).clamp_min(0.0)

    temps = torch.full((z.shape[0],), t_val, dtype=torch.float32, device=z.device)
    return probs, temps, ent_before, ent_after


@torch.no_grad()
def fixed_temperature_target_factored(
    logits29: torch.Tensor,
    active_mask8: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute confidence-preserving fixed-temperature factored8 [B, 29] marginals."""
    padded = _logits29_to_padded8x5(logits29.float())  # [B, 8, 5]
    legal = padded > -1e8
    any_legal = legal.any(dim=-1, keepdim=True)
    legal = torch.where(any_legal, legal, torch.ones_like(legal))
    act_m = active_mask8.float()

    t_val = max(1e-4, float(temperature))
    z_masked = padded.masked_fill(~legal, NEG_INF_MASK_VALUE)
    z_max = z_masked.max(dim=-1, keepdim=True).values
    z_shift = torch.where(legal, z_masked - z_max, torch.zeros_like(z_masked))

    ent_before = _factored_entropy_padded(z_shift, legal, act_m)
    scaled = (z_shift / t_val).masked_fill(~legal, NEG_INF_MASK_VALUE)
    log_p = F.log_softmax(scaled, dim=-1)
    p8x5 = torch.where(legal, log_p.exp(), torch.zeros_like(log_p))
    p8x5 = p8x5 / p8x5.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    ent_after = ((-(p8x5 * log_p.clamp_min(-100.0)).sum(dim=-1)).clamp_min(0.0) * act_m).sum(dim=-1)

    probs29 = torch.cat(
        [
            p8x5[:, 0, :3],
            p8x5[:, 1, :5],
            p8x5[:, 2, :5],
            p8x5[:, 3, :5],
            p8x5[:, 4, :5],
            p8x5[:, 5, :2],
            p8x5[:, 6, :2],
            p8x5[:, 7, :2],
        ],
        dim=-1,
    )
    temps = torch.full((logits29.shape[0],), t_val, dtype=torch.float32, device=logits29.device)
    return probs29, temps, ent_before, ent_after


@torch.no_grad()
def solve_entropy_capped_temperature(
    logits: torch.Tensor,
    legal_mask: torch.Tensor | None = None,
    *,
    h_max: float = 0.75,
    t_min: float = 0.02,
    n_iters: int = 7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve per-state teacher temperature T(s) in [t_min, 1.0] via vectorized bisection.

    Guarantees:
        H(softmax(z_teacher / T(s))) = min(H(softmax(z_teacher)), h_max)
    (up to t_min clamp if the teacher distribution is flat/tied).

    Only bisects rows where H(T=1) > h_max and uses fused additive masking for fast GPU/CPU execution.
    """
    z = logits.float()
    if legal_mask is None:
        legal = z > -1e8
    else:
        legal = legal_mask.bool()

    # Guard degenerate rows with zero legal actions
    any_legal = legal.any(dim=-1, keepdim=True)
    legal = torch.where(any_legal, legal, torch.ones_like(legal))

    # Shift legal logits per row for numerical stability before dividing by T
    neg_add = torch.where(legal, torch.zeros_like(z), torch.full_like(z, NEG_INF_MASK_VALUE))
    z_masked = z + neg_add
    z_max = z_masked.max(dim=-1, keepdim=True).values
    z_shift = torch.where(legal, z - z_max, torch.zeros_like(z))

    lp0 = F.log_softmax(z_shift + neg_add, dim=-1)
    p0 = lp0.exp()
    ent_before = (-(p0 * lp0.clamp_min(-100.0)).sum(dim=-1)).clamp_min(0.0)
    need_sharpen = ent_before > float(h_max)

    temps = torch.ones((z.shape[0],), dtype=torch.float32, device=z.device)
    if bool(need_sharpen.any()):
        z_sub = z_shift[need_sharpen]
        neg_sub = neg_add[need_sharpen]
        log_t_min = math.log(max(1e-4, float(t_min)))
        lo = torch.full((z_sub.shape[0],), log_t_min, dtype=torch.float32, device=z.device)
        hi = torch.zeros((z_sub.shape[0],), dtype=torch.float32, device=z.device)
        for _ in range(int(n_iters)):
            mid = 0.5 * (lo + hi)
            inv_t = torch.exp(-mid).unsqueeze(-1)
            lp_m = F.log_softmax(z_sub * inv_t + neg_sub, dim=-1)
            ent_mid = (-(lp_m.exp() * lp_m.clamp_min(-100.0)).sum(dim=-1)).clamp_min(0.0)
            too_high = ent_mid > float(h_max)
            hi = torch.where(too_high, mid, hi)
            lo = torch.where(too_high, lo, mid)
        t_sub = torch.exp(0.5 * (lo + hi)).clamp(min=float(t_min), max=1.0)
        temps[need_sharpen] = t_sub

        scaled_sub = z_sub / t_sub.unsqueeze(-1) + neg_sub
        lp_sub = F.log_softmax(scaled_sub, dim=-1)
        p_sub = lp_sub.exp()
        p_sub = p_sub / p_sub.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        ent_sub = (-(p_sub * lp_sub.clamp_min(-100.0)).sum(dim=-1)).clamp_min(0.0)

        probs = p0 / p0.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        probs = probs.clone()
        probs[need_sharpen] = p_sub
        ent_after = ent_before.clone()
        ent_after[need_sharpen] = ent_sub
    else:
        probs = p0 / p0.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        ent_after = ent_before

    return probs, temps, ent_before, ent_after


def _factored_entropy_padded(
    padded8x5: torch.Tensor,
    legal8x5: torch.Tensor,
    active_mask8: torch.Tensor,
) -> torch.Tensor:
    """Compute total active-axis entropy [B] for packed [B, 8, 5] factored8 logits."""
    masked = padded8x5.masked_fill(~legal8x5, NEG_INF_MASK_VALUE)
    log_p = F.log_softmax(masked, dim=-1)
    p = torch.where(legal8x5, log_p.exp(), torch.zeros_like(log_p))
    ent_head = (-(p * log_p.clamp_min(-100.0)).sum(dim=-1)).clamp_min(0.0)  # [B, 8]
    return (ent_head * active_mask8).sum(dim=-1)


@torch.no_grad()
def solve_entropy_capped_temperature_factored(
    logits29: torch.Tensor,
    active_mask8: torch.Tensor,
    *,
    h_max: float = 0.75,
    t_min: float = 0.02,
    n_iters: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve per-state shared temperature T(s) in [t_min, 1.0] for factored8 [B, 29] logits.

    Caps the sum of active-head entropies to min(H(p_teacher), h_max).
    Returns:
        probs29:    [B, 29] float32 sharpened factored8 marginals.
        temps:      [B]     float32 solved per-state temperature T(s).
        ent_before: [B]     float32 active-axis entropy at T=1.0.
        ent_after:  [B]     float32 active-axis entropy at T(s).
    """
    padded = _logits29_to_padded8x5(logits29.float())  # [B, 8, 5]
    legal = padded > -1e8
    any_legal = legal.any(dim=-1, keepdim=True)
    legal = torch.where(any_legal, legal, torch.ones_like(legal))
    act_m = active_mask8.float()

    z_masked = padded.masked_fill(~legal, NEG_INF_MASK_VALUE)
    z_max = z_masked.max(dim=-1, keepdim=True).values
    z_shift = torch.where(legal, z_masked - z_max, torch.zeros_like(z_masked))

    ent_before = _factored_entropy_padded(z_shift, legal, act_m)
    need_sharpen = ent_before > float(h_max)

    log_t_min = math.log(max(1e-4, float(t_min)))
    lo = torch.full((logits29.shape[0],), log_t_min, dtype=torch.float32, device=logits29.device)
    hi = torch.zeros((logits29.shape[0],), dtype=torch.float32, device=logits29.device)

    if bool(need_sharpen.any()):
        for _ in range(int(n_iters)):
            mid = 0.5 * (lo + hi)
            inv_t = torch.exp(-mid).view(-1, 1, 1)
            ent_mid = _factored_entropy_padded(z_shift * inv_t, legal, act_m)
            too_high = ent_mid > float(h_max)
            hi = torch.where(too_high, mid, hi)
            lo = torch.where(too_high, lo, mid)

    temps = torch.where(need_sharpen, torch.exp(0.5 * (lo + hi)), torch.ones_like(lo))
    temps = temps.clamp(min=float(t_min), max=1.0)

    scaled = (z_shift / temps.view(-1, 1, 1)).masked_fill(~legal, NEG_INF_MASK_VALUE)
    log_p = F.log_softmax(scaled, dim=-1)
    p8x5 = torch.where(legal, log_p.exp(), torch.zeros_like(log_p))
    p8x5 = p8x5 / p8x5.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    ent_after = ((-(p8x5 * log_p.clamp_min(-100.0)).sum(dim=-1)).clamp_min(0.0) * act_m).sum(dim=-1)

    probs29 = torch.cat(
        [
            p8x5[:, 0, :3],
            p8x5[:, 1, :5],
            p8x5[:, 2, :5],
            p8x5[:, 3, :5],
            p8x5[:, 4, :5],
            p8x5[:, 5, :2],
            p8x5[:, 6, :2],
            p8x5[:, 7, :2],
        ],
        dim=-1,
    )
    return probs29, temps, ent_before, ent_after


# ---------------------------------------------------------------------------
# 2. Asymmetric Mode-Seeking KL Blend (Reverse KL + Forward KL)
# ---------------------------------------------------------------------------

def compute_denoised_kl_factored8(
    student_logits29: torch.Tensor,
    target_probs29: torch.Tensor,
    active_mask8: torch.Tensor,
    *,
    reverse_weight: float = 0.7,
    eps: float = 1e-4,
    sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Asymmetric Reverse/Forward KL blend for factored8 student (student always at T=1.0).

    L = reverse_weight * D_KL(q_S || p_target) + (1 - reverse_weight) * D_KL(p_target || q_S)

    Uses safe legal-bin smoothing (`eps`) for log(p_target) in Reverse KL so zero-mass
    legal bins (e.g. half-bins -0.5/+0.5 from 3-bin teachers) push student probability
    smoothly to zero without NaN or infinite gradients.
    """
    rev_w = float(max(0.0, min(1.0, reverse_weight)))
    fwd_w = 1.0 - rev_w

    logits = student_logits29.float()
    p29 = target_probs29.float()
    active = active_mask8.float()
    bsz = logits.shape[0]

    fwd_sum = torch.zeros(bsz, device=logits.device, dtype=torch.float32)
    rev_sum = torch.zeros(bsz, device=logits.device, dtype=torch.float32)
    stu_ent_sum = torch.zeros(bsz, device=logits.device, dtype=torch.float32)
    tgt_ent_sum = torch.zeros(bsz, device=logits.device, dtype=torch.float32)
    agree_all = torch.ones(bsz, device=logits.device, dtype=torch.bool)
    head_accs: list[float] = []

    for k in range(8):
        s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        z_k = logits[:, s:e]
        legal_k = z_k > -1e8
        any_leg = legal_k.any(dim=-1, keepdim=True)
        legal_k = torch.where(any_leg, legal_k, torch.ones_like(legal_k))

        log_q = F.log_softmax(z_k.masked_fill(~legal_k, NEG_INF_MASK_VALUE), dim=-1)
        q = torch.where(legal_k, log_q.exp(), torch.zeros_like(log_q))

        t_raw = torch.where(legal_k, p29[:, s:e].clamp_min(0.0), torch.zeros_like(z_k))
        t_sum = t_raw.sum(dim=-1, keepdim=True)
        # Fallback to uniform over legal bins only if target was degenerate all-zero
        n_leg = legal_k.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        t_p = torch.where(t_sum > 1e-8, t_raw / t_sum.clamp_min(1e-8), legal_k.float() / n_leg)

        # Forward KL: sum p * (log p - log q)
        log_p_fwd = torch.log(t_p.clamp_min(1e-8))
        pos = legal_k & (t_p > 1e-8)
        fwd_h = torch.where(pos, t_p * (log_p_fwd - log_q.clamp_min(-100.0)), torch.zeros_like(t_p)).sum(dim=-1)
        fwd_h = fwd_h.clamp_min(0.0)

        # Reverse KL: sum q * (log q - log p_smooth)
        p_smooth = torch.where(legal_k, t_p.clamp_min(eps), torch.zeros_like(t_p))
        p_smooth = p_smooth / p_smooth.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        log_p_rev = torch.log(p_smooth.clamp_min(eps))
        rev_h = torch.where(
            legal_k,
            q * (log_q.clamp_min(-100.0) - log_p_rev),
            torch.zeros_like(q),
        ).sum(dim=-1)
        rev_h = rev_h.clamp_min(0.0)

        m = active[:, k]
        fwd_sum = fwd_sum + fwd_h * m
        rev_sum = rev_sum + rev_h * m

        with torch.no_grad():
            stu_ent_h = -torch.where(legal_k, q * log_q.clamp_min(-100.0), torch.zeros_like(q)).sum(dim=-1)
            tgt_ent_h = -torch.where(pos, t_p * log_p_fwd, torch.zeros_like(t_p)).sum(dim=-1)
            stu_ent_sum = stu_ent_sum + stu_ent_h * m
            tgt_ent_sum = tgt_ent_sum + tgt_ent_h * m

            pred = z_k.argmax(dim=-1)
            t_arg = t_p.argmax(dim=-1)
            agree_all = agree_all & ((pred == t_arg) | (m < 0.5))
            head_accs.append(float(((pred == t_arg).float() * m).sum().item() / m.sum().clamp_min(1.0).item()))

    per_sample = rev_w * rev_sum + fwd_w * fwd_sum
    if sample_weights is not None:
        w = sample_weights.float()
        w_norm = w / w.sum().clamp_min(1e-8)
        loss = (per_sample * w_norm).sum()
        fwd_mean = float((fwd_sum.detach() * w_norm).sum().item())
        rev_mean = float((rev_sum.detach() * w_norm).sum().item())
    else:
        loss = per_sample.mean()
        fwd_mean = float(fwd_sum.detach().mean().item())
        rev_mean = float(rev_sum.detach().mean().item())

    return loss, {
        "loss": float(loss.item()),
        "kl": fwd_mean,
        "fwd_kl": fwd_mean,
        "rev_kl": rev_mean,
        "student_entropy": float(stu_ent_sum.mean().item()),
        "target_entropy": float(tgt_ent_sum.mean().item()),
        "mean_head_acc": float(sum(head_accs) / len(head_accs)),
        "exact8_acc": float(agree_all.float().mean().item()),
        "jump_acc": float(head_accs[5]),
        "boost_acc": float(head_accs[6]),
    }


def compute_denoised_kl_discrete90(
    student_logits90: torch.Tensor,
    target_probs90: torch.Tensor,
    action_mask90: torch.Tensor,
    *,
    reverse_weight: float = 0.7,
    eps: float = 1e-4,
    sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Asymmetric Reverse/Forward KL blend for discrete90 student (student always at T=1.0)."""
    rev_w = float(max(0.0, min(1.0, reverse_weight)))
    fwd_w = 1.0 - rev_w

    logits = student_logits90.float()
    legal = action_mask90.bool() & (logits > -1e8)
    any_leg = legal.any(dim=-1, keepdim=True)
    legal = torch.where(any_leg, legal, torch.ones_like(legal))

    logits_masked = logits.masked_fill(~legal, NEG_INF_MASK_VALUE)
    log_q = F.log_softmax(logits_masked, dim=-1)
    q = torch.where(legal, log_q.exp(), torch.zeros_like(log_q))

    t_raw = torch.where(legal, target_probs90.float().clamp_min(0.0), torch.zeros_like(logits))
    t_sum = t_raw.sum(dim=-1, keepdim=True)
    n_leg = legal.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    t_p = torch.where(t_sum > 1e-8, t_raw / t_sum.clamp_min(1e-8), legal.float() / n_leg)

    log_p_fwd = torch.log(t_p.clamp_min(1e-8))
    pos = legal & (t_p > 1e-8)
    fwd = torch.where(pos, t_p * (log_p_fwd - log_q.clamp_min(-100.0)), torch.zeros_like(t_p)).sum(dim=-1).clamp_min(0.0)

    p_smooth = torch.where(legal, t_p.clamp_min(eps), torch.zeros_like(t_p))
    p_smooth = p_smooth / p_smooth.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    log_p_rev = torch.log(p_smooth.clamp_min(eps))
    rev = torch.where(legal, q * (log_q.clamp_min(-100.0) - log_p_rev), torch.zeros_like(q)).sum(dim=-1).clamp_min(0.0)

    per_sample = rev_w * rev + fwd_w * fwd
    if sample_weights is not None:
        w = sample_weights.float()
        w_norm = w / w.sum().clamp_min(1e-8)
        loss = (per_sample * w_norm).sum()
        fwd_mean = float((fwd.detach() * w_norm).sum().item())
        rev_mean = float((rev.detach() * w_norm).sum().item())
    else:
        loss = per_sample.mean()
        fwd_mean = float(fwd.detach().mean().item())
        rev_mean = float(rev.detach().mean().item())

    with torch.no_grad():
        stu_ent = (-torch.where(legal, q * log_q.clamp_min(-100.0), torch.zeros_like(q)).sum(dim=-1)).mean()
        tgt_ent = (-torch.where(pos, t_p * log_p_fwd, torch.zeros_like(t_p)).sum(dim=-1)).mean()
        acc = (logits_masked.argmax(dim=-1) == t_p.argmax(dim=-1)).float().mean()

    return loss, {
        "loss": float(loss.item()),
        "kl": fwd_mean,
        "fwd_kl": fwd_mean,
        "rev_kl": rev_mean,
        "student_entropy": float(stu_ent.item()),
        "target_entropy": float(tgt_ent.item()),
        "exact_acc": float(acc.item()),
        "exact8_acc": float(acc.item()),
    }


def compute_cross_entropy_target(
    student_logits: torch.Tensor,
    target_probs: torch.Tensor,
    *,
    is_factored: bool,
    active_mask8: torch.Tensor | None = None,
    action_mask90: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute cross-entropy H(target_probs, student) = -sum p_target * log q_student (scalar mean)."""
    logits = student_logits.float()
    probs = target_probs.float()
    if is_factored:
        assert active_mask8 is not None
        active = active_mask8.float()
        ce_sum = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32)
        for k in range(8):
            s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
            z_k = logits[:, s:e]
            legal_k = z_k > -1e8
            any_leg = legal_k.any(dim=-1, keepdim=True)
            legal_k = torch.where(any_leg, legal_k, torch.ones_like(legal_k))
            log_q = F.log_softmax(z_k.masked_fill(~legal_k, NEG_INF_MASK_VALUE), dim=-1)
            t_raw = torch.where(legal_k, probs[:, s:e].clamp_min(0.0), torch.zeros_like(z_k))
            t_p = t_raw / t_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            ce_h = -torch.where(legal_k & (t_p > 1e-8), t_p * log_q.clamp_min(-100.0), torch.zeros_like(t_p)).sum(dim=-1)
            ce_sum = ce_sum + ce_h * active[:, k]
        return ce_sum.mean()

    assert action_mask90 is not None
    legal = action_mask90.bool() & (logits > -1e8)
    any_leg = legal.any(dim=-1, keepdim=True)
    legal = torch.where(any_leg, legal, torch.ones_like(legal))
    log_q = F.log_softmax(logits.masked_fill(~legal, NEG_INF_MASK_VALUE), dim=-1)
    t_raw = torch.where(legal, probs.clamp_min(0.0), torch.zeros_like(logits))
    t_p = t_raw / t_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    ce = -torch.where(legal & (t_p > 1e-8), t_p * log_q.clamp_min(-100.0), torch.zeros_like(t_p)).sum(dim=-1)
    return ce.mean()


def compute_anchor_kl_per_sample(
    student_logits: torch.Tensor,
    anchor_logits: torch.Tensor,
    *,
    is_factored: bool,
    active_mask8: torch.Tensor | None = None,
    action_mask90: torch.Tensor | None = None,
    direction: str = "reverse",
    reverse_weight: float = 0.7,
) -> torch.Tensor:
    """Per-sample KL penalty between live student and frozen anchor logits [B].

    Supports:
      - direction="reverse": D_KL(pi_student || pi_anchor)  (Stage 3 Kickstarting default)
      - direction="forward": D_KL(pi_anchor  || pi_student)
      - direction="blend":   reverse_weight * rev + (1 - reverse_weight) * fwd
    """
    z_s = student_logits.float()
    z_a = anchor_logits.detach().float()

    if is_factored:
        assert active_mask8 is not None
        act_m = active_mask8.float()
        pad_s = _logits29_to_padded8x5(z_s)
        pad_a = _logits29_to_padded8x5(z_a)
        legal = (pad_s > -1e8) & (pad_a > -1e8)
        any_leg = legal.any(dim=-1, keepdim=True)
        legal = torch.where(any_leg, legal, torch.ones_like(legal))

        lp_s = F.log_softmax(pad_s.masked_fill(~legal, NEG_INF_MASK_VALUE), dim=-1)
        lp_a = F.log_softmax(pad_a.masked_fill(~legal, NEG_INF_MASK_VALUE), dim=-1)
        p_s = torch.where(legal, lp_s.exp(), torch.zeros_like(lp_s))
        p_a = torch.where(legal, lp_a.exp(), torch.zeros_like(lp_a))

        rev = torch.where(legal, p_s * (lp_s - lp_a).clamp(-100.0, 100.0), torch.zeros_like(p_s)).sum(dim=-1).clamp_min(0.0)
        fwd = torch.where(legal, p_a * (lp_a - lp_s).clamp(-100.0, 100.0), torch.zeros_like(p_a)).sum(dim=-1).clamp_min(0.0)
        rev_tot = (rev * act_m).sum(dim=-1)
        fwd_tot = (fwd * act_m).sum(dim=-1)
    else:
        assert action_mask90 is not None
        legal = action_mask90.bool() & (z_s > -1e8) & (z_a > -1e8)
        any_leg = legal.any(dim=-1, keepdim=True)
        legal = torch.where(any_leg, legal, torch.ones_like(legal))

        lp_s = F.log_softmax(z_s.masked_fill(~legal, NEG_INF_MASK_VALUE), dim=-1)
        lp_a = F.log_softmax(z_a.masked_fill(~legal, NEG_INF_MASK_VALUE), dim=-1)
        p_s = torch.where(legal, lp_s.exp(), torch.zeros_like(lp_s))
        p_a = torch.where(legal, lp_a.exp(), torch.zeros_like(lp_a))

        rev_tot = torch.where(legal, p_s * (lp_s - lp_a).clamp(-100.0, 100.0), torch.zeros_like(p_s)).sum(dim=-1).clamp_min(0.0)
        fwd_tot = torch.where(legal, p_a * (lp_a - lp_s).clamp(-100.0, 100.0), torch.zeros_like(p_a)).sum(dim=-1).clamp_min(0.0)

    d = direction.strip().lower()
    if d == "reverse":
        return rev_tot
    if d == "forward":
        return fwd_tot
    if d == "blend":
        rw = float(max(0.0, min(1.0, reverse_weight)))
        return rw * rev_tot + (1.0 - rw) * fwd_tot
    raise ValueError(f"Unknown KL direction: {direction!r}")


# ---------------------------------------------------------------------------
# 3. Margin-Gated Completed-Q Soft Target (Stage 2 Search Distillation)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_completed_q_target(
    teacher_logits: torch.Tensor,
    legal_mask: torch.Tensor,
    searched_actions: torch.Tensor,
    searched_q: torch.Tensor,
    root_v: torch.Tensor,
    *,
    ref_q: torch.Tensor | None = None,
    teacher_temp: float | None = None,
    h_max: float = 0.75,
    t_min: float = 0.02,
    delta_margin: float = 0.02,
    tau_floor: float = 0.02,
    beta: float = 2.0,
    v_mix_root_weight: float = 0.5,
    sigma_clip: float = 12.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Build Margin-Gated Completed-Q soft target distribution over all actions [B, A].

    Implements Section 3 (Stage 2.C):
      1. Completed-Q: fill unsearched actions a not in S with V_mix(s).
      2. Deadband value boost around teacher's argmax search value V_ref(s):
           sigma(dQ) = beta * sign(dQ) * max(0, |dQ| - delta_margin) / max(std(Q_S), tau_floor)
      3. Final target:
           pi_target(a | s) = softmax(z_teacher(s, a) / T(s) + sigma(completedQ(s, a) - V_ref(s)))

    Args:
        teacher_logits:   [B, A] raw/masked teacher logits.
        legal_mask:       [B, A] bool mask of legal actions.
        searched_actions: [B, M] int64 indices of searched candidates (-1 for padded slots).
        searched_q:       [B, M] float32 search Q-values for each candidate.
        root_v:           [B]    float32 calibrated root value V(s).
        ref_q:            Optional [B] float32 search Q-value of teacher argmax action.
    """
    device = teacher_logits.device
    z = teacher_logits.float()
    legal = legal_mask.bool() & (z > -1e8)
    any_leg = legal.any(dim=-1, keepdim=True)
    legal = torch.where(any_leg, legal, torch.ones_like(legal))

    bsz, n_act = z.shape
    s_act = searched_actions.long().to(device)
    s_q = searched_q.float().to(device)
    v_root = root_v.float().to(device)
    valid_s = (s_act >= 0) & (s_act < n_act)

    # 1) Determine teacher prior temperature T(s) (prefer constant teacher_temp over entropy-capping)
    if teacher_temp is not None and float(teacher_temp) > 0.0:
        temps = torch.full((bsz,), max(1e-4, float(teacher_temp)), dtype=torch.float32, device=device)
    else:
        _, temps, _, _ = solve_entropy_capped_temperature(z, legal, h_max=h_max, t_min=t_min)
    z_masked = z.masked_fill(~legal, NEG_INF_MASK_VALUE)
    z_max = z_masked.max(dim=-1, keepdim=True).values
    z_prior = torch.where(legal, (z_masked - z_max) / temps.unsqueeze(-1), torch.full_like(z, NEG_INF_MASK_VALUE))

    # 2) Compute V_mix(s) and Completed-Q [B, A]
    s_cnt = valid_s.float().sum(dim=-1).clamp_min(1.0)
    mean_sq = (torch.where(valid_s, s_q, torch.zeros_like(s_q)).sum(dim=-1)) / s_cnt
    w_r = float(max(0.0, min(1.0, v_mix_root_weight)))
    v_mix = w_r * v_root + (1.0 - w_r) * mean_sq

    completed_q = v_mix.unsqueeze(-1).expand(bsz, n_act).clone()
    safe_idx = s_act.clamp(0, n_act - 1)
    # Only scatter valid searched actions
    for b in range(bsz):
        vm = valid_s[b]
        if bool(vm.any()):
            completed_q[b].scatter_(0, safe_idx[b, vm], s_q[b, vm])

    # 3) Reference value V_ref(s) = Q_search(s, argmax(z_teacher))
    teacher_argmax = z_masked.argmax(dim=-1)
    if ref_q is not None:
        v_ref = ref_q.float().to(device)
    else:
        v_ref = completed_q.gather(1, teacher_argmax.unsqueeze(-1)).squeeze(-1)

    # 4) Deadband value boost sigma(Delta Q)
    sq_centered = torch.where(valid_s, s_q - mean_sq.unsqueeze(-1), torch.zeros_like(s_q))
    var_sq = (sq_centered.pow(2).sum(dim=-1)) / s_cnt
    denom = torch.sqrt(var_sq.clamp_min(0.0)).clamp_min(float(tau_floor))

    dq = completed_q - v_ref.unsqueeze(-1)
    mag = (dq.abs() - float(delta_margin)).clamp_min(0.0)
    sigma = float(beta) * torch.sign(dq) * (mag / denom.unsqueeze(-1))
    sigma = sigma.clamp(-float(sigma_clip), float(sigma_clip))
    sigma = torch.where(legal, sigma, torch.zeros_like(sigma))

    # 5) Final target distribution
    target_logits = (z_prior + sigma).masked_fill(~legal, NEG_INF_MASK_VALUE)
    pi_target = F.softmax(target_logits, dim=-1)
    pi_target = torch.where(legal, pi_target, torch.zeros_like(pi_target))
    pi_target = pi_target / pi_target.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    target_argmax = pi_target.argmax(dim=-1)
    override_rate = float((target_argmax != teacher_argmax).float().mean().item())
    q_new = completed_q.gather(1, target_argmax.unsqueeze(-1)).squeeze(-1)
    mean_q_gain = float((q_new - v_ref).mean().item())
    mean_abs_sigma = float(sigma.abs()[legal].mean().item()) if bool(legal.any()) else 0.0
    active_deadband_frac = float((mag[legal] > 0.0).float().mean().item()) if bool(legal.any()) else 0.0

    return pi_target, {
        "override_rate": override_rate,
        "mean_q_gain": mean_q_gain,
        "mean_abs_sigma": mean_abs_sigma,
        "active_deadband_frac": active_deadband_frac,
        "mean_temp": float(temps.mean().item()),
    }


# ---------------------------------------------------------------------------
# 4. HL-Gauss Binned Sparse-Goal EntityTx Critic (Farebrother et al. 2024)
# ---------------------------------------------------------------------------

def hl_gauss_targets(
    y: torch.Tensor,
    *,
    num_bins: int = 51,
    v_min: float = -1.0,
    v_max: float = 1.0,
    sigma_ratio: float = 0.75,
) -> torch.Tensor:
    """Convert scalar targets y in [v_min, v_max] into smooth HL-Gauss bin probabilities [B, K]."""
    y_f = y.float().clamp(v_min, v_max)
    bin_width = (v_max - v_min) / float(num_bins)
    sigma = max(1e-4, float(sigma_ratio) * bin_width)
    edges = torch.linspace(v_min, v_max, num_bins + 1, device=y.device, dtype=torch.float32)
    # Gaussian CDF at each bin edge: 0.5 * (1 + erf((edge - y) / (sqrt(2) * sigma)))
    z = (edges.unsqueeze(0) - y_f.unsqueeze(-1)) / (math.sqrt(2.0) * sigma)
    cdf = 0.5 * (1.0 + torch.erf(z))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def hl_gauss_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    *,
    v_min: float = -1.0,
    v_max: float = 1.0,
    sigma_ratio: float = 0.75,
) -> torch.Tensor:
    """Cross-entropy loss between categorical value logits [B, K] and HL-Gauss targets."""
    num_bins = logits.shape[-1]
    target_probs = hl_gauss_targets(
        y, num_bins=num_bins, v_min=v_min, v_max=v_max, sigma_ratio=sigma_ratio
    )
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -(target_probs * log_probs).sum(dim=-1).mean()


class HLGaussCritic(nn.Module):
    """Standalone sparse-goal EntityTx critic trained via HL-Gauss classification over [-1, 1]."""

    def __init__(
        self,
        cfg: ModelConfig,
        *,
        num_bins: int = 51,
        v_min: float = -1.0,
        v_max: float = 1.0,
        sigma_ratio: float = 0.75,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_bins = int(num_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.sigma_ratio = float(sigma_ratio)

        self.trunk = EntityTxTrunk(cfg)
        self.head = nn.Linear(cfg.d_model, self.num_bins)
        nn.init.orthogonal_(self.head.weight, gain=0.01)
        nn.init.zeros_(self.head.bias)

        bin_width = (self.v_max - self.v_min) / float(self.num_bins)
        centers = torch.linspace(
            self.v_min + 0.5 * bin_width,
            self.v_max - 0.5 * bin_width,
            self.num_bins,
            dtype=torch.float32,
        )
        self.register_buffer("bin_centers", centers, persistent=False)

    def forward_logits(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feat = self.trunk(entities, entity_mask, pads=pads)
        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            return self.head(feat.float())

    def predict_value(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.forward_logits(entities, entity_mask, pads=pads)
        probs = F.softmax(logits, dim=-1)
        return (probs * self.bin_centers.to(device=probs.device, dtype=probs.dtype)).sum(dim=-1)

    def forward(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.predict_value(entities, entity_mask, pads=pads)

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> None:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_config": asdict(self.cfg),
                "num_bins": self.num_bins,
                "v_min": self.v_min,
                "v_max": self.v_max,
                "sigma_ratio": self.sigma_ratio,
                "state_dict": {k: v.detach().cpu().float() for k, v in self.state_dict().items()},
                "metadata": metadata or {},
            },
            dst,
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cpu",
    ) -> tuple["HLGaussCritic", dict[str, Any]]:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        valid_fields = set(ModelConfig.__dataclass_fields__.keys())
        cfg = ModelConfig(**{k: v for k, v in payload["model_config"].items() if k in valid_fields})
        model = cls(
            cfg,
            num_bins=int(payload.get("num_bins", 51)),
            v_min=float(payload.get("v_min", -1.0)),
            v_max=float(payload.get("v_max", 1.0)),
            sigma_ratio=float(payload.get("sigma_ratio", 0.75)),
        )
        model.load_state_dict(payload["state_dict"])
        model.to(device).eval()
        return model, dict(payload.get("metadata", {}))


def sync_hl_gauss_to_student_critic(
    hl_critic: HLGaussCritic,
    student_model: nn.Module,
) -> None:
    """Initialize student's `critic_trunk` from calibrated `HLGaussCritic` trunk.

    Copies trunk weights cleanly (preserving exact ActorCriticEntityTx architecture)
    and initializes `v_sparse` head with a least-squares linear projection of `hl_critic.head`
    weighted by bin centers so V_sparse starts warm without requiring extra data.
    """
    with torch.no_grad():
        student_model.critic_trunk.load_state_dict(hl_critic.trunk.state_dict())
        # Soft-expected linear warm init: approximate sum_i softmax(W_i x + b_i) * c_i around 0
        # At logits=0, softmax(z)_i ≈ (1/K) + (1/K)*(z_i - mean(z)), so dE[V]/dz_i = c_i / K.
        centers = hl_critic.bin_centers.to(
            device=hl_critic.head.weight.device, dtype=torch.float32
        )  # [K]
        k = float(hl_critic.num_bins)
        w_approx = (centers.unsqueeze(0) @ hl_critic.head.weight.float()) / k  # [1, D]
        b_approx = (centers @ hl_critic.head.bias.float()) / k  # []
        student_model.critic_head.v_sparse.weight.copy_(
            w_approx.to(
                device=student_model.critic_head.v_sparse.weight.device,
                dtype=student_model.critic_head.v_sparse.weight.dtype,
            )
        )
        student_model.critic_head.v_sparse.bias.fill_(float(b_approx.item()))
        student_model.critic_head.v_shape.weight.zero_()
        student_model.critic_head.v_shape.bias.zero_()
