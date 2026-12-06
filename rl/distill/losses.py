"""Textbook peer-reviewed loss functions and mathematical primitives for agudo2's
3-Stage Offline Search-Augmented Distillation pipeline:

  1. Fixed-temperature policy distillation targets (Rusu et al., 2016) +
     Forward/Reverse KL distillation and anchor regularization losses
     (Schmitt et al., 2018 Kickstarting; Vinyals et al., 2019 AlphaStar).
  2. Exact Gumbel MuZero Completed-Q policy improvement operator (`gumbel_sigma`,
     `build_completed_q_target`; Danihelka et al., ICLR 2022).
  3. HL-Gauss categorical value critic (`HLGaussCritic`, `hl_gauss_targets`,
     `hl_gauss_loss`; Farebrother et al., ICML 2024).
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
    _probs29_to_padded8x5,
    factored_active_axis_mask,
)

# ---------------------------------------------------------------------------
# 1. Fixed-Temperature Policy Distillation Targets (Rusu et al., 2016)
#    (plus deprecated legacy per-state entropy-capped helpers)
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
    """[DEPRECATED LEGACY HELPER] Solve per-state teacher temperature T(s) in [t_min, 1.0].

    Kept only for backward compatibility. Per-state entropy capping is NOT the pipeline
    default because adaptive per-state temperatures can invert confidence across states;
    prefer `fixed_temperature_target` (Rusu et al., 2016).

    Guarantees:
        H(softmax(z_teacher / T(s))) = min(H(softmax(z_teacher)), h_max)
    (up to t_min clamp if the teacher distribution is flat/tied).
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
    """[DEPRECATED LEGACY HELPER] Solve per-state shared temperature T(s) in [t_min, 1.0] for factored8 [B, 29] logits.

    Kept only for backward compatibility. Prefer `fixed_temperature_target_factored` (Rusu et al., 2016).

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
# 2. Policy Distillation & Anchor KL Losses (Rusu et al., 2016; Schmitt et al., 2018)
# ---------------------------------------------------------------------------


def factored8_forward_kl_per_sample(
    student_logits29: torch.Tensor,
    target_probs29: torch.Tensor,
    active_mask8: torch.Tensor,
) -> torch.Tensor:
    """Vectorized per-sample Forward KL [B] for factored8 (CUDA-Graph & torch.compile safe).

    Computes sum_{d in active} KL(target_probs^(d) || softmax(student_logits^(d)))
    with zero Python loops, zero `.item()` host syncs, and clean masking of illegal
    or zero-mass target bins (zero `0 * -inf = NaN` in forward or backward).
    """
    z = student_logits29.float()
    pad_z = _logits29_to_padded8x5(z)                                  # [B, 8, 5]
    pad_p = _probs29_to_padded8x5(target_probs29.float())              # [B, 8, 5]
    act_m = active_mask8.float()                                       # [B, 8]

    # On-device valid bin slot mask (1 for real bins of each head, 0 for padded slots)
    valid_slot = _probs29_to_padded8x5(torch.ones_like(z)) > 0.5       # [B, 8, 5]
    legal = (pad_z > -1e8) & valid_slot
    any_leg = legal.any(dim=-1, keepdim=True)
    legal = torch.where(any_leg, legal, valid_slot)

    log_q = F.log_softmax(pad_z.masked_fill(~legal, NEG_INF_MASK_VALUE), dim=-1)

    t_raw = torch.where(legal, pad_p.clamp_min(0.0), torch.zeros_like(pad_p))
    t_sum = t_raw.sum(dim=-1, keepdim=True)
    n_leg = legal.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    t_p = torch.where(t_sum > 1e-8, t_raw / t_sum.clamp_min(1e-8), legal.float() / n_leg)

    log_p = torch.log(t_p.clamp_min(1e-8))
    pos = legal & (t_p > 1e-8)
    fwd_h = torch.where(
        pos,
        t_p * (log_p - log_q.clamp_min(-100.0)),
        torch.zeros_like(t_p),
    ).sum(dim=-1).clamp_min(0.0)                                       # [B, 8]
    return (fwd_h * act_m).sum(dim=-1)                                 # [B]


def discrete90_forward_kl_per_sample(
    student_logits90: torch.Tensor,
    target_probs90: torch.Tensor,
    action_mask90: torch.Tensor,
) -> torch.Tensor:
    """Per-sample Forward KL [B] for discrete90 (CUDA-Graph & torch.compile safe, zero .item())."""
    logits = student_logits90.float()
    legal = action_mask90.bool() & (logits > -1e8)
    any_leg = legal.any(dim=-1, keepdim=True)
    legal = torch.where(any_leg, legal, torch.ones_like(legal))

    log_q = F.log_softmax(logits.masked_fill(~legal, NEG_INF_MASK_VALUE), dim=-1)

    t_raw = torch.where(legal, target_probs90.float().clamp_min(0.0), torch.zeros_like(logits))
    t_sum = t_raw.sum(dim=-1, keepdim=True)
    n_leg = legal.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    t_p = torch.where(t_sum > 1e-8, t_raw / t_sum.clamp_min(1e-8), legal.float() / n_leg)

    log_p = torch.log(t_p.clamp_min(1e-8))
    pos = legal & (t_p > 1e-8)
    return (
        torch.where(pos, t_p * (log_p - log_q.clamp_min(-100.0)), torch.zeros_like(t_p))
        .sum(dim=-1)
        .clamp_min(0.0)
    )


def compute_denoised_kl_factored8(
    student_logits29: torch.Tensor,
    target_probs29: torch.Tensor,
    active_mask8: torch.Tensor,
    *,
    reverse_weight: float = 0.0,
    eps: float = 1e-4,
    sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Forward/Reverse KL distillation loss for factored8 student (student always at T=1.0).

    L = (1 - reverse_weight) * D_KL(p_target || q_S) + reverse_weight * D_KL(q_S || p_target)

    Defaults to pure Forward KL (`reverse_weight=0.0`, Rusu et al., 2016 Policy Distillation).
    When `reverse_weight > 0`, uses safe legal-bin smoothing (`eps`) for log(p_target) in
    Reverse KL so zero-mass legal bins (e.g., half-bins -0.5/+0.5 from 3-bin teachers) push
    student probability smoothly to zero without NaN or infinite gradients.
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
    reverse_weight: float = 0.0,
    eps: float = 1e-4,
    sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Forward/Reverse KL distillation loss for discrete90 student (student always at T=1.0).

    Defaults to pure Forward KL (`reverse_weight=0.0`, Rusu et al., 2016 Policy Distillation).
    """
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
    direction: str = "forward",
    reverse_weight: float = 0.7,
) -> torch.Tensor:
    """Per-sample KL penalty between live student and frozen anchor logits [B].

    Supports:
      - direction="forward" (default): D_KL(pi_anchor || pi_student), mass-covering
        (Schmitt et al., 2018 Kickstarting; Vinyals et al., 2019 AlphaStar; `rl/models/heads.py`).
      - direction="reverse": D_KL(pi_student || pi_anchor), mode-seeking
        (Ouyang et al., 2022 InstructGPT / RLHF; Baker et al., 2022 VPT).
      - direction="blend": reverse_weight * rev + (1 - reverse_weight) * fwd.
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
# 3. Gumbel MuZero Completed-Q Policy Improvement (Danihelka et al., ICLR 2022)
# ---------------------------------------------------------------------------


def gumbel_sigma(
    q: torch.Tensor,
    max_visit: torch.Tensor | float,
    *,
    c_visit: float = 50.0,
    c_scale: float = 1.0,
) -> torch.Tensor:
    """Linear monotonic Q-value transformation sigma(q) from Danihelka et al. (ICLR 2022, Eq. 8):

        sigma(q) = (c_visit + max_b N(b)) * c_scale * q

    Args:
        q:         Action value tensor of shape `[..., A]` (or any shape broadcastable with `max_visit`).
        max_visit: Maximum visit count `max_b N(b)` as a Python float or tensor (`[]`, `[B]`, or `[B, 1]`).
        c_visit:   Visit-count offset (default `50.0`, per Danihelka et al., 2022).
        c_scale:   Value scaling factor (default `1.0`, per Danihelka et al., 2022).
    """
    q_f = q.float()
    if isinstance(max_visit, torch.Tensor):
        mv = max_visit.to(device=q_f.device, dtype=torch.float32).clamp_min(0.0)
        if mv.ndim == q_f.ndim - 1 and mv.shape == q_f.shape[:-1]:
            mv = mv.unsqueeze(-1)
        scale = (float(c_visit) + mv) * float(c_scale)
    else:
        scale = (float(c_visit) + max(0.0, float(max_visit))) * float(c_scale)
    return scale * q_f


@torch.no_grad()
def build_completed_q_target(
    prior_logits: torch.Tensor,
    legal_mask: torch.Tensor,
    visit_counts: torch.Tensor,
    q_values: torch.Tensor,
    root_v: torch.Tensor,
    *,
    c_visit: float = 50.0,
    c_scale: float = 1.0,
    rescale_values: bool = False,
    value_scale_eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Build exact Gumbel MuZero Completed-Q improved policy target (Danihelka et al., ICLR 2022).

    Implements Section 3, Eq. 8, Eq. 33, and Theorem 1:
      1. Prior probabilities:
             pi(a) = softmax(masked_prior_logits)(a)  over legal actions.
      2. Prior-weighted mixed value (Eq. 33):
             v_mix = (root_v + sum_b N(b) * [sum_{b: N(b)>0} pi(b) q(b) / sum_{b: N(b)>0} pi(b)])
                     / (1 + sum_b N(b))
      3. Completed Q-values:
             completedQ(a) = q(a)  if N(a) > 0 and legal(a),  else v_mix.
      4. Optional min-max rescaling over legal actions (`rescale_values=True`),
         default `False` since RocketSim sparse-goal values are bounded in `[-1, 1]`.
      5. Monotonic transformation (Eq. 8):
             sigma(a) = gumbel_sigma(completedQ(a), max_b N(b), c_visit=c_visit, c_scale=c_scale)
      6. Improved policy target (guaranteed E_{pi'}[completedQ] >= E_{pi}[completedQ] by Theorem 1):
             pi'(a) = softmax(masked_prior_logits(a) + sigma(a))  over legal actions.

    Args:
        prior_logits:    `[B, A]` (or `[A]`) prior action logits.
        legal_mask:      `[B, A]` (or `[A]`) bool mask of legal actions.
        visit_counts:    `[B, A]` (or `[A]`) non-negative search visit counts `N(a)`.
        q_values:        `[B, A]` (or `[A]`) mean search action values `q(a)` for visited actions.
        root_v:          `[B]` (or scalar) root value estimate `v_pi(s)`.
        c_visit:         Eq. 8 visit offset (default `50.0`).
        c_scale:         Eq. 8 scale factor (default `1.0`).
        rescale_values:  If True, min-max rescale `completed_q` over legal actions to `[0, 1]`.
        value_scale_eps: Minimum span threshold when `rescale_values=True`.

    Returns:
        pi_target: Improved policy probabilities `[B, A]` (or `[A]` if 1D input).
        stats:     Dict with `override_rate`, `expected_q_gain`, `mean_q_gain`,
                   `v_mix_mean`, `mean_max_visit`, `mean_abs_sigma`.
    """
    squeeze_out = prior_logits.ndim == 1
    if squeeze_out:
        z_in = prior_logits.unsqueeze(0)
        legal_in = legal_mask.unsqueeze(0)
        n_in = visit_counts.unsqueeze(0)
        q_in = q_values.unsqueeze(0)
        v_in = root_v.reshape(1) if isinstance(root_v, torch.Tensor) else torch.tensor([float(root_v)])
    else:
        z_in = prior_logits
        legal_in = legal_mask
        n_in = visit_counts
        q_in = q_values
        v_in = root_v

    device = z_in.device
    z = z_in.float()
    legal = legal_in.to(device=device).bool() & (z > -1e8)
    any_legal = legal.any(dim=-1, keepdim=True)
    legal = torch.where(any_legal, legal, torch.ones_like(legal))

    n_vis = n_in.to(device=device, dtype=torch.float32).clamp_min(0.0)
    n_vis = torch.where(legal, n_vis, torch.zeros_like(n_vis))
    q_raw = q_in.to(device=device, dtype=torch.float32)
    v_root = v_in.to(device=device, dtype=torch.float32).reshape(z.shape[0])

    # a) Prior probabilities over legal actions (row-max shifted for numerical stability)
    masked_prior_logits = z.masked_fill(~legal, NEG_INF_MASK_VALUE)
    z_max = masked_prior_logits.max(dim=-1, keepdim=True).values
    z_shift = torch.where(legal, masked_prior_logits - z_max, torch.full_like(z, NEG_INF_MASK_VALUE))
    prior_probs = F.softmax(z_shift, dim=-1)
    prior_probs = torch.where(legal, prior_probs, torch.zeros_like(prior_probs))
    prior_probs = prior_probs / prior_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    # b) Prior-weighted v_mix (Danihelka et al., 2022, Eq. 33)
    sum_n = n_vis.sum(dim=-1)  # [B]
    visited = (n_vis > 0.0) & legal  # [B, A]
    has_visited = visited.any(dim=-1)  # [B]
    # Sanitize unvisited/illegal entries so NaN/Inf in unused slots never leaks
    q_clean = torch.where(visited, q_raw, torch.zeros_like(q_raw))

    pi_visited = torch.where(visited, prior_probs, torch.zeros_like(prior_probs)).sum(dim=-1)  # [B]
    weighted_q_prior = (prior_probs * q_clean).sum(dim=-1) / pi_visited.clamp_min(1e-8)
    vis_act_cnt = visited.float().sum(dim=-1).clamp_min(1.0)
    unweighted_q = q_clean.sum(dim=-1) / vis_act_cnt
    fallback_q = torch.where(has_visited & (sum_n > 0.0), unweighted_q, v_root)
    weighted_q = torch.where(pi_visited > 1e-8, weighted_q_prior, fallback_q)
    v_mix = (v_root + sum_n * weighted_q) / (1.0 + sum_n)

    # c) Completed Q-values
    completed_q = torch.where(visited, q_clean, v_mix.unsqueeze(-1))

    # d) Optional min-max value rescaling over legal actions
    if rescale_values:
        q_for_min = completed_q.masked_fill(~legal, float("inf"))
        q_for_max = completed_q.masked_fill(~legal, float("-inf"))
        min_q = q_for_min.min(dim=-1, keepdim=True).values
        max_q = q_for_max.max(dim=-1, keepdim=True).values
        span = max_q - min_q
        eps = float(value_scale_eps)
        q_for_sigma = torch.where(
            span >= eps,
            (completed_q - min_q) / span.clamp_min(eps),
            torch.zeros_like(completed_q),
        )
        q_for_sigma = torch.where(legal, q_for_sigma, torch.zeros_like(q_for_sigma))
    else:
        q_for_sigma = torch.where(legal, completed_q, torch.zeros_like(completed_q))

    # e) Linear monotonic transformation sigma(completedQ) (Eq. 8)
    max_visit = n_vis.max(dim=-1, keepdim=True).values  # [B, 1]
    sigma = gumbel_sigma(q_for_sigma, max_visit, c_visit=c_visit, c_scale=c_scale)
    sigma = torch.where(legal, sigma, torch.zeros_like(sigma))

    # f) Improved policy target pi_target = softmax(masked_prior_logits + sigma) over legal actions
    raw_target = z_shift + sigma
    legal_max = raw_target.masked_fill(~legal, float("-inf")).max(dim=-1, keepdim=True).values
    target_logits = torch.where(legal, raw_target - legal_max, torch.full_like(z, NEG_INF_MASK_VALUE))
    pi_target = F.softmax(target_logits, dim=-1)
    pi_target = torch.where(legal, pi_target, torch.zeros_like(pi_target))
    pi_target = pi_target / pi_target.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    # g) Diagnostics (Theorem 1 guarantees expected_q_gain >= 0)
    prior_argmax = z_shift.argmax(dim=-1)
    target_argmax = target_logits.argmax(dim=-1)
    override_rate = float((target_argmax != prior_argmax).float().mean().item())
    q_gain_per_row = torch.where(
        legal,
        (pi_target - prior_probs) * completed_q,
        torch.zeros_like(completed_q),
    ).sum(dim=-1)
    expected_q_gain = float(q_gain_per_row.mean().item())
    v_mix_mean = float(v_mix.mean().item())
    mean_max_visit = float(max_visit.mean().item())
    mean_abs_sigma = float(sigma.abs()[legal].mean().item()) if bool(legal.any()) else 0.0

    if squeeze_out:
        pi_target = pi_target.squeeze(0)

    return pi_target, {
        "override_rate": override_rate,
        "expected_q_gain": expected_q_gain,
        "mean_q_gain": expected_q_gain,
        "v_mix_mean": v_mix_mean,
        "mean_max_visit": mean_max_visit,
        "mean_abs_sigma": mean_abs_sigma,
    }


# ---------------------------------------------------------------------------
# 4. HL-Gauss Binned Sparse-Goal EntityTx Critic (Farebrother et al., ICML 2024)
# ---------------------------------------------------------------------------

def hl_gauss_targets(
    y: torch.Tensor,
    *,
    num_bins: int = 51,
    v_min: float = -1.0,
    v_max: float = 1.0,
    sigma_ratio: float = 0.75,
) -> torch.Tensor:
    """Convert scalar targets y in [v_min, v_max] into HL-Gauss bin probabilities [..., K].

    Exact Farebrother et al. (ICML 2024, Algorithm 1 / Appendix A) histogram-loss Gaussian
    projection with default `sigma_ratio = sigma / bin_width = 0.75` and truncated-support
    renormalization over `[v_min, v_max]`.
    """
    y_f = y.float().clamp(v_min, v_max)
    bin_width = (v_max - v_min) / float(num_bins)
    sigma = max(1e-4, float(sigma_ratio) * bin_width)
    edges = torch.linspace(v_min, v_max, num_bins + 1, device=y.device, dtype=torch.float32)
    # Gaussian CDF at each bin edge: 0.5 * (1 + erf((edge - y) / (sqrt(2) * sigma)))
    z = (edges - y_f.unsqueeze(-1)) / (math.sqrt(2.0) * sigma)
    cdf = 0.5 * (1.0 + torch.erf(z))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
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
