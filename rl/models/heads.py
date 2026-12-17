from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF_MASK_VALUE = -1e9

# Factored Multi-Discrete Action Space (8 heads: throttle(3), steer/pitch/yaw/roll(5), jump/boost/hb(2))
FACTORED_DIMS: tuple[int, ...] = (3, 5, 5, 5, 5, 2, 2, 2)
FACTORED_OFFSETS: tuple[int, ...] = (0, 3, 8, 13, 18, 23, 25, 27, 29)
FACTORED_TOTAL_LOGITS: int = 29
# Index of a jump=1, boost=0 action in Action90V2 (pitch=-1, yaw=0, roll=-1, jump=1, boost=0 -> idx 32).
# Used to read exact C++ `allow_jump = HasFlipOrJump() || auto_flip_eligible` from action_mask90.
ACTION90_JUMP_PROBE_IDX: int = 32

_BINS_3 = (-1.0, 0.0, 1.0)
_BINS_5 = (-1.0, -0.5, 0.0, 0.5, 1.0)
_BINS_2 = (0.0, 1.0)
FACTORED_BIN_VALUES: tuple[tuple[float, ...], ...] = (
    _BINS_3,
    _BINS_5,
    _BINS_5,
    _BINS_5,
    _BINS_5,
    _BINS_2,
    _BINS_2,
    _BINS_2,
)


class MaskedCategoricalHead(nn.Module):
    def __init__(self, d_model: int, num_actions: int = 90) -> None:
        super().__init__()
        self.logits = nn.Linear(d_model, num_actions)
        nn.init.orthogonal_(self.logits.weight, gain=0.01)
        nn.init.zeros_(self.logits.bias)

    def forward(self, features: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        # Compute masked logits in fp32 for numerical stability in log_softmax / Gumbel-max.
        with torch.amp.autocast(device_type=features.device.type, enabled=False):
            raw = self.logits(features.to(self.logits.weight.dtype)).float()
            legal = action_mask.bool()
            return raw.masked_fill(~legal, NEG_INF_MASK_VALUE)


class FactoredActionHead(nn.Module):
    """Factored multi-discrete policy head for Rocket League's 8 controls.

    Heads (29 logits total):
      0: throttle  (3: -1, 0, +1)
      1: steer     (5: -1, -0.5, 0, +0.5, +1)
      2: pitch     (5: -1, -0.5, 0, +0.5, +1)
      3: yaw       (5: -1, -0.5, 0, +0.5, +1)
      4: roll      (5: -1, -0.5, 0, +0.5, +1)
      5: jump      (2: 0, 1)
      6: boost     (2: 0, 1)
      7: handbrake (2: 0, 1)
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.logits = nn.Linear(d_model, FACTORED_TOTAL_LOGITS)
        nn.init.orthogonal_(self.logits.weight, gain=0.01)
        nn.init.zeros_(self.logits.bias)

    def forward(
        self,
        features: torch.Tensor,
        entities: torch.Tensor,
        action_mask90: torch.Tensor,
    ) -> torch.Tensor:
        """Compute physics-masked [B, 29] float32 logits (CUDA-Graph-safe)."""
        with torch.amp.autocast(device_type=features.device.type, enabled=False):
            raw = self.logits(features.to(self.logits.weight.dtype)).float()
            has_boost = entities[:, 0, 18] > 0.0
            allow_jump = action_mask90[:, ACTION90_JUMP_PROBE_IDX] > 0

            # Build additive mask without in-place mutation of autograd graph
            mask_jump = torch.where(
                allow_jump,
                torch.zeros_like(raw[:, 24]),
                torch.full_like(raw[:, 24], NEG_INF_MASK_VALUE),
            )
            mask_boost = torch.where(
                has_boost,
                torch.zeros_like(raw[:, 26]),
                torch.full_like(raw[:, 26], NEG_INF_MASK_VALUE),
            )
            # Replace indices 24 (jump=1) and 26 (boost=1) cleanly via scatter/cat
            return torch.cat(
                [
                    raw[:, :24],
                    torch.where(allow_jump, raw[:, 24], mask_jump).unsqueeze(-1),
                    raw[:, 25:26],
                    torch.where(has_boost, raw[:, 26], mask_boost).unsqueeze(-1),
                    raw[:, 27:],
                ],
                dim=-1,
            )


def factored_active_axis_mask(
    entities: torch.Tensor,
    action_mask90: torch.Tensor,
) -> torch.Tensor:
    """Return [B, 8] float32 mask of physically active control axes per state."""
    is_gnd = (entities[:, 0, 19] > 0.5).float()
    is_air = 1.0 - is_gnd
    has_boost = (entities[:, 0, 18] > 0.0).float()
    allow_jump = (action_mask90[:, ACTION90_JUMP_PROBE_IDX] > 0).float()
    ones = torch.ones_like(is_gnd)
    # [throttle, steer, pitch, yaw, roll, jump, boost, handbrake]
    return torch.stack(
        [ones, is_gnd, is_air, is_air, is_air, allow_jump, has_boost, is_gnd],
        dim=-1,
    )


_BIN_SCALE_OFFSET_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _bin_scale_offset(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    cached = _BIN_SCALE_OFFSET_CACHE.get(device)
    if cached is None:
        scale = torch.tensor(
            [1.0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=torch.float32, device=device
        )
        offset = torch.tensor(
            [-1.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device
        )
        cached = (scale, offset)
        _BIN_SCALE_OFFSET_CACHE[device] = cached
    return cached


def _logits29_to_padded8x5(logits29: torch.Tensor) -> torch.Tensor:
    """Pack [B, 29] factored logits into [B, 8, 5] with -1e9 padding for unused bins.

    Uses pure slice + cat (zero index tensors, zero H2D copies, CUDA-Graph & torch.compile safe).
    """
    bsz = logits29.shape[0]
    neg = torch.full((bsz, 3), NEG_INF_MASK_VALUE, dtype=logits29.dtype, device=logits29.device)
    padded40 = torch.cat(
        [
            logits29[:, 0:3],
            neg[:, :2],
            logits29[:, 3:23],
            logits29[:, 23:25],
            neg,
            logits29[:, 25:27],
            neg,
            logits29[:, 27:29],
            neg,
        ],
        dim=-1,
    )
    return padded40.view(bsz, 8, 5)


def _probs29_to_padded8x5(probs29: torch.Tensor) -> torch.Tensor:
    """Pack [..., 29] factored probabilities into [..., 8, 5] with 0.0 padding for unused bins.

    Uses pure slice + cat (zero index tensors, zero H2D copies, CUDA-Graph & torch.compile safe).
    """
    prefix = probs29.shape[:-1]
    zeros = torch.zeros((*prefix, 3), dtype=probs29.dtype, device=probs29.device)
    padded40 = torch.cat(
        [
            probs29[..., 0:3],
            zeros[..., :2],
            probs29[..., 3:23],
            probs29[..., 23:25],
            zeros,
            probs29[..., 25:27],
            zeros,
            probs29[..., 27:29],
            zeros,
        ],
        dim=-1,
    )
    return padded40.view(*prefix, 8, 5)


def _padded8x5_to_probs29(p8x5: torch.Tensor) -> torch.Tensor:
    """Unpack [..., 8, 5] factored probabilities into [..., 29] (pure slice + cat, CUDA-Graph safe)."""
    return torch.cat(
        [
            p8x5[..., 0, :3],
            p8x5[..., 1, :5],
            p8x5[..., 2, :5],
            p8x5[..., 3, :5],
            p8x5[..., 4, :5],
            p8x5[..., 5, :2],
            p8x5[..., 6, :2],
            p8x5[..., 7, :2],
        ],
        dim=-1,
    )


@torch.no_grad()
def project_sampled_factored8_to_marginals29(
    prior_logits29: torch.Tensor,
    active_mask8: torch.Tensor,
    cand_bins8: torch.Tensor,
    cand_log_priors: torch.Tensor | None,
    cand_valid: torch.Tensor,
    visit_counts: torch.Tensor,
    q_values: torch.Tensor,
    root_v: torch.Tensor,
    *,
    c_visit: float = 50.0,
    c_scale: float = 1.0,
    rescale_values: bool = False,
    value_scale_eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Exact prior-completed full-space Danihelka marginal projection (sampled_factored8 -> 29).

    Given a factored prior pi_theta(a) = prod_{d in D_act} pi_theta^(d)(a_d) over the full
    joint space A(s) (up to 15,000 actions) and m sampled candidates S with search visits N_j
    and empirical Q-values q_j, computes the exact M-projection (minimum forward-KL projection)
    of the full-space Danihelka et al. (ICLR 2022) Completed-Q improved policy onto the
    factored8 policy family.

    All internal probability and log-space normalization math runs in `float64` with row-max
    log-space shifting to eliminate `fp32 exp` overflow (even at |Delta_j| > 1000) and `0/0`
    degenerate normalization when Z_S = 1.

    Returns:
        target_probs29: [B, 29] float32 exact improved factored marginals (or [29] if 1D input).
        q_gain:         [B]     float32 exact Theorem 1 full-space Completed-Q gain >= 0.
        v_mix:          [B]     float32 exact Danihelka Eq. 33 mixed value.
        stats:          dict with mean_q_gain, expected_q_gain, v_mix_mean, mean_z_m,
                        mean_max_visit, mean_kl_to_prior, override_rate.
    """
    _ = cand_log_priors  # Exact float64 candidate log-priors are recomputed from prior_logits29.

    squeeze_out = prior_logits29.ndim == 1
    if squeeze_out:
        z_in = prior_logits29.unsqueeze(0)
        act_in = active_mask8.unsqueeze(0)
        bins_in = cand_bins8.unsqueeze(0)
        val_in = cand_valid.unsqueeze(0)
        vis_in = visit_counts.unsqueeze(0)
        q_in = q_values.unsqueeze(0)
        rv_in = (
            root_v.reshape(1)
            if isinstance(root_v, torch.Tensor)
            else torch.tensor([float(root_v)], device=prior_logits29.device)
        )
    else:
        z_in = prior_logits29
        act_in = active_mask8
        bins_in = cand_bins8
        val_in = cand_valid
        vis_in = visit_counts
        q_in = q_values
        rv_in = root_v

    bsz = z_in.shape[0]
    device = z_in.device
    if bsz == 0:
        empty_p = torch.empty((0, FACTORED_TOTAL_LOGITS), dtype=torch.float32, device=device)
        empty_1d = torch.empty((0,), dtype=torch.float32, device=device)
        return empty_p, empty_1d, empty_1d.clone(), {
            "mean_q_gain": 0.0,
            "expected_q_gain": 0.0,
            "v_mix_mean": 0.0,
            "mean_z_m": 0.0,
            "mean_max_visit": 0.0,
            "mean_kl_to_prior": 0.0,
            "override_rate": 0.0,
        }

    k_slots = bins_in.shape[1]

    # 1) Exact float64 prior marginals pi_theta^(d)(b) and log pi_theta^(d)(b)
    padded_z = _logits29_to_padded8x5(z_in.to(torch.float64))  # [B, 8, 5]
    bin_in_range = torch.tensor(
        [[b < d for b in range(5)] for d in FACTORED_DIMS],
        dtype=torch.bool,
        device=device,
    ).unsqueeze(0)  # [1, 8, 5]
    legal_pad = (padded_z > -1e8) & bin_in_range
    any_legal = legal_pad.any(dim=-1, keepdim=True)
    legal_pad = torch.where(any_legal, legal_pad, bin_in_range)

    z_masked = padded_z.masked_fill(~legal_pad, -float("inf"))
    z_max = z_masked.max(dim=-1, keepdim=True).values
    z_shift = torch.where(legal_pad, padded_z - z_max, torch.full_like(padded_z, -float("inf")))
    log_pi_d = F.log_softmax(z_shift, dim=-1)
    log_pi_d = torch.where(legal_pad, log_pi_d, torch.full_like(log_pi_d, -float("inf")))
    pi_d = torch.where(legal_pad, log_pi_d.exp(), torch.zeros_like(log_pi_d))
    pi_d = pi_d / pi_d.sum(dim=-1, keepdim=True).clamp_min(1e-300)

    act_bool = act_in.to(device=device) > 0.5  # [B, 8]
    act_f64 = act_bool.to(torch.float64)

    # 2) Validate & canonicalize cand_bins8 (inactive axes -> 0) and merge duplicate active-axis slots
    bins_raw = bins_in.to(device=device, dtype=torch.long)  # [B, K, 8]
    dims_t = torch.tensor(FACTORED_DIMS, dtype=torch.long, device=device).view(1, 1, 8)
    in_bounds = (bins_raw >= 0) & (bins_raw < dims_t)
    bins_clamped = bins_raw.clamp(min=0, max=4)
    legal_exp = legal_pad.unsqueeze(1).expand(bsz, k_slots, 8, 5)
    cand_bin_legal = legal_exp.gather(3, bins_clamped.unsqueeze(-1)).squeeze(-1)  # [B, K, 8]
    cand_active_legal = ((~act_bool.unsqueeze(1)) | (in_bounds & cand_bin_legal)).all(dim=-1)  # [B, K]

    valid = val_in.to(device=device, dtype=torch.bool) & cand_active_legal  # [B, K]
    canon_bins = torch.where(
        act_bool.unsqueeze(1) & valid.unsqueeze(-1),
        bins_clamped,
        torch.zeros_like(bins_clamped),
    )  # [B, K, 8]

    n_vis_raw = vis_in.to(device=device, dtype=torch.float64).clamp_min(0.0)
    n_vis_raw = torch.where(valid, n_vis_raw, torch.zeros_like(n_vis_raw))
    q_raw = q_in.to(device=device, dtype=torch.float64)
    vis_raw_mask = valid & (n_vis_raw > 0.0)
    q_sanitized = torch.where(vis_raw_mask, q_raw, torch.zeros_like(q_raw))
    w_raw = n_vis_raw * q_sanitized

    if k_slots > 0:
        shifts = torch.tensor([0, 3, 6, 9, 12, 15, 18, 21], dtype=torch.long, device=device).view(1, 1, 8)
        keys = (canon_bins << shifts).sum(dim=-1)  # [B, K]
        same = valid.unsqueeze(2) & valid.unsqueeze(1) & (keys.unsqueeze(2) == keys.unsqueeze(1))  # [B, K, K]
        slot_idx = torch.arange(k_slots, device=device)
        earlier = slot_idx.view(1, k_slots, 1) < slot_idx.view(1, 1, k_slots)
        has_earlier_dup = (same & earlier).any(dim=1)  # [B, K]
        is_canon = valid & (~has_earlier_dup)

        same_f64 = same.to(torch.float64)
        merged_n = (same_f64 * n_vis_raw.unsqueeze(1)).sum(dim=2)
        merged_w = (same_f64 * w_raw.unsqueeze(1)).sum(dim=2)

        valid = is_canon
        n_vis = torch.where(valid, merged_n, torch.zeros_like(merged_n))
        visited = valid & (n_vis > 0.0)
        merged_q = torch.where(visited, merged_w / n_vis.clamp_min(1e-300), torch.zeros_like(merged_w))
    else:
        n_vis = n_vis_raw
        visited = valid & (n_vis > 0.0)
        merged_q = q_sanitized

    # 3) Exact float64 full-space candidate prior log p_j and p_j
    log_pi_exp = log_pi_d.unsqueeze(1).expand(bsz, k_slots, 8, 5)
    sel_log_pi = log_pi_exp.gather(3, canon_bins.unsqueeze(-1)).squeeze(-1)  # [B, K, 8]
    sel_log_pi_act = torch.where(
        act_bool.unsqueeze(1) & valid.unsqueeze(-1),
        sel_log_pi,
        torch.zeros_like(sel_log_pi),
    )
    log_p_cand = torch.where(valid, sel_log_pi_act.sum(dim=-1), torch.full((bsz, k_slots), -float("inf"), dtype=torch.float64, device=device))
    p_cand = torch.where(valid, log_p_cand.exp(), torch.zeros_like(log_p_cand))

    # Exact combinatorial check for full-space coverage (S == A(s) <=> n_valid == |A(s)|)
    n_leg_d = legal_pad.sum(dim=-1)  # [B, 8] int64
    full_card = torch.where(act_bool, n_leg_d, torch.ones_like(n_leg_d)).prod(dim=-1)  # [B] int64
    n_valid = valid.sum(dim=-1)  # [B] int64
    full_covered = n_valid >= full_card

    z_s = p_cand.sum(dim=-1).clamp(0.0, 1.0)  # [B]
    comp_mass = torch.where(full_covered, torch.zeros_like(z_s), (1.0 - z_s).clamp_min(0.0))  # [B]

    # 4) Exact Danihelka Eq. 33 v_mix in float64 via log-space softmax over visited candidates
    has_visited = visited.any(dim=-1)  # [B]
    sum_n = n_vis.sum(dim=-1)  # [B]
    v_root = rv_in.to(device=device, dtype=torch.float64).reshape(bsz)

    if k_slots > 0:
        vis_lp = torch.where(visited, log_p_cand, torch.full_like(log_p_cand, -float("inf")))
        vis_lp_max = vis_lp.max(dim=-1, keepdim=True).values
        vis_lp_shift = torch.where(visited, vis_lp - vis_lp_max, torch.full_like(vis_lp, -float("inf")))
        vis_w = torch.where(visited, vis_lp_shift.exp(), torch.zeros_like(vis_lp))
        vis_w_sum = vis_w.sum(dim=-1, keepdim=True)
        p_tilde = torch.where(
            has_visited.unsqueeze(-1),
            vis_w / vis_w_sum.clamp_min(1e-300),
            torch.zeros_like(vis_w),
        )
        weighted_q = (p_tilde * merged_q).sum(dim=-1)
        v_mix = torch.where(has_visited, (v_root + sum_n * weighted_q) / (1.0 + sum_n), v_root)
        max_visit = n_vis.max(dim=-1, keepdim=True).values  # [B, 1]
    else:
        v_mix = v_root
        max_visit = torch.zeros((bsz, 1), dtype=torch.float64, device=device)

    # 5) Full-space Completed Q and Delta_j = sigma(q_hat_j) - sigma(v_mix)
    q_hat = torch.where(visited, merged_q, v_mix.unsqueeze(-1))  # [B, K]
    scale = (float(c_visit) + max_visit) * float(c_scale)  # [B, 1]

    if rescale_values and k_slots > 0:
        q_vis_min = torch.where(visited, merged_q, torch.full_like(merged_q, float("inf"))).min(dim=-1, keepdim=True).values
        q_vis_max = torch.where(visited, merged_q, torch.full_like(merged_q, -float("inf"))).max(dim=-1, keepdim=True).values
        has_unvisited_full = (~full_covered) | (valid & (~visited)).any(dim=-1)
        vmix_col = v_mix.unsqueeze(-1)
        min_q = torch.where(has_unvisited_full.unsqueeze(-1), torch.minimum(q_vis_min, vmix_col), q_vis_min)
        max_q = torch.where(has_unvisited_full.unsqueeze(-1), torch.maximum(q_vis_max, vmix_col), q_vis_max)
        min_q = torch.where(has_visited.unsqueeze(-1), min_q, vmix_col)
        max_q = torch.where(has_visited.unsqueeze(-1), max_q, vmix_col)
        span = max_q - min_q
        eps = float(value_scale_eps)
        diff_q = torch.where(
            span >= eps,
            (q_hat - vmix_col) / span.clamp_min(eps),
            torch.zeros_like(q_hat),
        )
        delta = torch.where(visited, scale * diff_q, torch.zeros_like(q_hat))
    else:
        delta = torch.where(visited, scale * (q_hat - v_mix.unsqueeze(-1)), torch.zeros_like(q_hat))

    # 6) Row-max log-space full-space Gibbs normalization (zero exp overflow, zero 0/0 at Z_S = 1)
    log_comp_mass = torch.where(
        comp_mass > 0.0,
        torch.log(comp_mass.clamp_min(1e-300)),
        torch.full_like(comp_mass, -float("inf")),
    )  # [B]
    if k_slots > 0:
        cand_log_u = torch.where(valid, log_p_cand + delta, torch.full_like(log_p_cand, -float("inf")))  # [B, K]
        cand_max = cand_log_u.max(dim=-1).values
        l_max = torch.maximum(log_comp_mass, cand_max)  # [B]
        u_cand = torch.where(valid, (cand_log_u - l_max.unsqueeze(-1)).exp(), torch.zeros_like(cand_log_u))
        u_comp = torch.where(comp_mass > 0.0, (log_comp_mass - l_max).exp(), torch.zeros_like(comp_mass))
        w_tilde = (u_comp + u_cand.sum(dim=-1)).clamp_min(1e-300)  # [B]
        w_full = u_cand / w_tilde.unsqueeze(-1)  # [B, K]
    else:
        l_max = log_comp_mass
        w_tilde = torch.ones((bsz,), dtype=torch.float64, device=device)
        w_full = torch.zeros((bsz, 0), dtype=torch.float64, device=device)

    # 7) Exact per-axis marginal projection via complement mass + candidate scatter
    idx_bdK = canon_bins.transpose(1, 2)  # [B, 8, K]
    s_cand = torch.zeros((bsz, 8, 5), dtype=torch.float64, device=device)
    cand_contrib = torch.zeros((bsz, 8, 5), dtype=torch.float64, device=device)
    if k_slots > 0:
        s_cand.scatter_add_(dim=2, index=idx_bdK, src=p_cand.unsqueeze(1).expand(bsz, 8, k_slots))
        cand_contrib.scatter_add_(dim=2, index=idx_bdK, src=w_full.unsqueeze(1).expand(bsz, 8, k_slots))

    m_comp = (pi_d - s_cand).clamp_min(0.0)
    m_comp = torch.where(legal_pad & (comp_mass.view(bsz, 1, 1) > 0.0), m_comp, torch.zeros_like(m_comp))
    comp_contrib = torch.where(
        m_comp > 0.0,
        (torch.log(m_comp.clamp_min(1e-300)) - l_max.view(bsz, 1, 1)).exp() / w_tilde.view(bsz, 1, 1),
        torch.zeros_like(m_comp),
    )

    pi_imp_d = comp_contrib + cand_contrib
    pi_imp_d = torch.where(legal_pad, pi_imp_d.clamp_min(0.0), torch.zeros_like(pi_imp_d))
    row_sum = pi_imp_d.sum(dim=-1, keepdim=True)
    pi_imp_d = torch.where(row_sum > 0.0, pi_imp_d / row_sum.clamp_min(1e-300), pi_d)

    # Exact identity shortcut when no candidate has nonzero Delta_j (guarantees 0 drift even on ties)
    no_change = (~has_visited) if k_slots == 0 else ((~has_visited) | (delta == 0.0).all(dim=-1))
    pi_imp_d = torch.where(no_change.view(bsz, 1, 1), pi_d, pi_imp_d)
    # Inactive axes identically equal pi_theta^(d) (sum=1.0, 0 KL gradient)
    pi_imp_d = torch.where(act_bool.unsqueeze(-1), pi_imp_d, pi_d)

    # 8) Exact Theorem 1 full-space Completed-Q gain & diagnostics
    if k_slots > 0:
        q_gain_f64 = torch.where(
            valid,
            (w_full - p_cand) * (q_hat - v_mix.unsqueeze(-1)),
            torch.zeros_like(w_full),
        ).sum(dim=-1)
        q_gain_f64 = torch.where(no_change, torch.zeros_like(q_gain_f64), q_gain_f64.clamp_min(0.0))
    else:
        q_gain_f64 = torch.zeros((bsz,), dtype=torch.float64, device=device)

    pos_imp = legal_pad & (pi_imp_d > 0.0)
    log_imp_d = torch.where(pos_imp, torch.log(pi_imp_d.clamp_min(1e-300)), torch.zeros_like(pi_imp_d))
    kl_d = torch.where(pos_imp, pi_imp_d * (log_imp_d - log_pi_d), torch.zeros_like(pi_imp_d)).sum(dim=-1).clamp_min(0.0)
    kl_per_row = (kl_d * act_f64).sum(dim=-1)

    prior_argmax = pi_d.masked_fill(~legal_pad, -1.0).argmax(dim=-1)
    imp_argmax = pi_imp_d.masked_fill(~legal_pad, -1.0).argmax(dim=-1)
    overridden = ((imp_argmax != prior_argmax) & act_bool).any(dim=-1)

    mean_q_gain = float(q_gain_f64.mean().item())
    stats: dict[str, float] = {
        "mean_q_gain": mean_q_gain,
        "expected_q_gain": mean_q_gain,
        "v_mix_mean": float(v_mix.mean().item()),
        "mean_z_m": float(z_s.mean().item()),
        "mean_max_visit": float(max_visit.mean().item()),
        "mean_kl_to_prior": float(kl_per_row.mean().item()),
        "override_rate": float(overridden.to(torch.float64).mean().item()),
    }

    target_probs29 = _padded8x5_to_probs29(pi_imp_d).to(torch.float32)
    q_gain_f32 = q_gain_f64.to(torch.float32)
    v_mix_f32 = v_mix.to(torch.float32)

    if squeeze_out:
        target_probs29 = target_probs29.squeeze(0)
        q_gain_f32 = q_gain_f32.squeeze(0)
        v_mix_f32 = v_mix_f32.squeeze(0)

    return target_probs29, q_gain_f32, v_mix_f32, stats


def factored_bins_to_controls(bins: torch.Tensor) -> torch.Tensor:
    """Convert [..., 8] integer bin indices into exact [..., 8] float32 RocketSim controls."""
    scale, offset = _bin_scale_offset(bins.device)
    return bins.float() * scale + offset


def controls_to_factored_bins(controls: torch.Tensor) -> torch.Tensor:
    """Quantize [..., 8] float32 RocketSim controls to exact [..., 8] int64 factored bin indices."""
    c = controls.float()
    b0 = torch.round(c[..., 0].clamp(-1.0, 1.0) + 1.0).long().clamp(0, 2)
    b1 = torch.round((c[..., 1].clamp(-1.0, 1.0) + 1.0) * 2.0).long().clamp(0, 4)
    b2 = torch.round((c[..., 2].clamp(-1.0, 1.0) + 1.0) * 2.0).long().clamp(0, 4)
    b3 = torch.round((c[..., 3].clamp(-1.0, 1.0) + 1.0) * 2.0).long().clamp(0, 4)
    b4 = torch.round((c[..., 4].clamp(-1.0, 1.0) + 1.0) * 2.0).long().clamp(0, 4)
    b5 = (c[..., 5] > 0.5).long()
    b6 = (c[..., 6] > 0.5).long()
    b7 = (c[..., 7] > 0.5).long()
    return torch.stack([b0, b1, b2, b3, b4, b5, b6, b7], dim=-1)


def sample_factored_gumbel_max(
    masked_logits29: torch.Tensor,
    active_mask8: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized CUDA-Graph-safe factored Gumbel-max sampling (single [B, 8, 5] pass).

    Returns:
      bins:      [B, 8] int32 sampled bin indices
      controls:  [B, 8] float32 RocketSim controls
      log_probs: [B]    float32 sum of active-axis log probabilities
    """
    padded = _logits29_to_padded8x5(masked_logits29)
    lp = F.log_softmax(padded, dim=-1)
    u = torch.empty_like(lp).uniform_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    bins_i64 = (lp + gumbel).argmax(dim=-1)
    sel_lp = lp.gather(2, bins_i64.unsqueeze(-1)).squeeze(-1)
    lp_total = (active_mask8 * sel_lp).sum(dim=-1)
    bins = bins_i64.to(torch.int32)
    controls = factored_bins_to_controls(bins)
    return bins, controls, lp_total


def greedy_factored_controls(masked_logits29: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic argmax per factored head -> (bins [B,8] int32, controls [B,8] float32)."""
    bins = _logits29_to_padded8x5(masked_logits29).argmax(dim=-1).to(torch.int32)
    return bins, factored_bins_to_controls(bins)


def evaluate_factored_actions(
    masked_logits29: torch.Tensor,
    actions_bins8: torch.Tensor,
    active_mask8: torch.Tensor,
    prior_logits29: torch.Tensor | None = None,
    kl_direction: str = "forward",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized FP32 evaluation of factored log_probs [B], entropy [B], and optional KL [B].

    Args:
        kl_direction: "forward" computes KL(pi_prior || pi) (mass-covering SL crossover);
            "reverse" computes KL(pi || pi_prior) (Magnetic Mirror Descent / R-NaD).
    """
    padded = _logits29_to_padded8x5(masked_logits29.float())
    lp = F.log_softmax(padded, dim=-1)
    p = lp.exp()
    sel_lp = lp.gather(2, actions_bins8.long().unsqueeze(-1)).squeeze(-1)
    # Guard masked -1e9 entries cleanly (0 * -inf -> 0 via clamp_min)
    ent = -(p * lp.clamp_min(-100.0)).sum(dim=-1)
    lp_total = (active_mask8 * sel_lp).sum(dim=-1)
    ent_total = (active_mask8 * ent).sum(dim=-1)
    if prior_logits29 is not None:
        prior_padded = _logits29_to_padded8x5(prior_logits29.float())
        prior_lp = F.log_softmax(prior_padded, dim=-1)
        if kl_direction == "reverse":
            # Reverse KL(pi || rho) = sum_a pi(a) * (log pi(a) - log rho(a)) (MMD / R-NaD).
            kl = (p * (lp - prior_lp).clamp(-100.0, 100.0)).sum(dim=-1)
        else:
            prior_p = prior_lp.exp()
            # Forward KL(pi_prior || pi) = sum_a p_prior(a) * (log p_prior(a) - log pi(a)).
            # Mass-covering (AlphaStar style): keeps a non-vanishing restoring force on rare
            # mechanics (jump/flip/handbrake) instead of letting mode-seeking reverse KL drop them.
            kl = (prior_p * (prior_lp - lp).clamp(-100.0, 100.0)).sum(dim=-1)
        kl_total = (active_mask8 * kl).sum(dim=-1)
    else:
        kl_total = torch.zeros_like(lp_total)
    return lp_total, ent_total, kl_total


def sample_masked_gumbel_max(
    masked_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA-Graph-safe categorical sampling via Gumbel-max trick.

    Args:
        masked_logits: [B, A] float32 logits with illegal actions filled with -1e9.

    Returns:
        actions:   [B] int32 sampled action indices
        log_probs: [B] float32 log probabilities of sampled actions (stays in VRAM)
    """
    log_probs_all = F.log_softmax(masked_logits, dim=-1)
    # Standard Gumbel(0, 1) noise: -log(-log(U)), U ~ Uniform(eps, 1 - eps)
    u = torch.empty_like(log_probs_all).uniform_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    actions_i64 = (log_probs_all + gumbel).argmax(dim=-1)
    selected_log_probs = log_probs_all.gather(1, actions_i64.unsqueeze(-1)).squeeze(-1)
    return actions_i64.to(torch.int32), selected_log_probs


class TwoHeadCritic(nn.Module):
    """2-Head Value Decomposition: V_sparse (goals only) and V_shape (boundary-aware PBRS)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.v_sparse = nn.Linear(d_model, 1)
        self.v_shape = nn.Linear(d_model, 1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=features.device.type, enabled=False):
            f32 = features.float()
            return self.v_sparse(f32).squeeze(-1), self.v_shape(f32).squeeze(-1)


class HLGaussTwoHeadCritic(nn.Module):
    """2-Head Value Decomposition with FP32 HL-Gauss categorical V_sparse and scalar V_shape.

    Implements Farebrother et al. (ICML 2024) Histogram-Loss Gaussian classification on V_sparse
    strictly in FP32 outside autocast, while preserving scalar V_shape and the standard
    `forward(features) -> (v_sparse, v_shape)` contract.
    """

    def __init__(
        self,
        d_model: int,
        num_bins: int = 51,
        v_min: float = -1.0,
        v_max: float = 1.0,
        sigma_ratio: float = 0.75,
        aux_critic_enabled: bool = False,
    ) -> None:
        super().__init__()
        if int(num_bins) < 2:
            raise ValueError(f"HLGaussTwoHeadCritic requires num_bins >= 2, got {num_bins}")
        if float(v_max) <= float(v_min):
            raise ValueError(f"HLGaussTwoHeadCritic requires v_max ({v_max}) > v_min ({v_min})")
        self.num_bins = int(num_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.sigma_ratio = float(sigma_ratio)
        self.aux_critic_enabled = bool(aux_critic_enabled)
        self.bin_width = (self.v_max - self.v_min) / float(self.num_bins)
        self.sigma = max(1e-4, self.sigma_ratio * self.bin_width)
        self._inv_sqrt2_sigma = 1.0 / (math.sqrt(2.0) * self.sigma)

        # Primary heads MUST be registered first so parameter indices 0..3 stay identical
        # when loading an existing non-aux 8.0B checkpoint + partial critic optimizer state.
        self.v_sparse = nn.Linear(d_model, self.num_bins)
        self.v_shape = nn.Linear(d_model, 1)
        nn.init.orthogonal_(self.v_sparse.weight, gain=0.01)
        nn.init.zeros_(self.v_sparse.bias)

        if self.aux_critic_enabled:
            self.v_sparse_short = nn.Linear(d_model, self.num_bins)
            self.v_sparse_long = nn.Linear(d_model, self.num_bins)
            self.aux_ball = nn.Linear(d_model, 6)
            self.aux_boost = nn.Linear(d_model, 1)
            for head in (self.v_sparse_short, self.v_sparse_long, self.aux_ball, self.aux_boost):
                nn.init.orthogonal_(head.weight, gain=0.01)
                nn.init.zeros_(head.bias)

        edges = torch.linspace(self.v_min, self.v_max, self.num_bins + 1, dtype=torch.float32)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("bin_edges", edges, persistent=False)
        self.register_buffer("bin_centers", centers, persistent=False)

    def forward_logits_and_values(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(logits_sparse [B, K], v_sparse [B], v_shape [B])` strictly in FP32."""
        with torch.amp.autocast(device_type=features.device.type, enabled=False):
            f32 = features.float()
            logits_s = self.v_sparse(f32).float()
            probs_s = F.softmax(logits_s, dim=-1)
            centers = self.bin_centers.to(device=probs_s.device, dtype=torch.float32)
            v_s = (probs_s * centers).sum(dim=-1)
            v_h = self.v_shape(f32).float().squeeze(-1)
            return logits_s, v_s, v_h

    def forward_all_values(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(v_sparse, v_shape, v_short, v_long)` strictly in FP32 for multi-gamma GAE."""
        if not self.aux_critic_enabled:
            raise RuntimeError("forward_all_values requires aux_critic_enabled=True")
        with torch.amp.autocast(device_type=features.device.type, enabled=False):
            f32 = features.float()
            centers = self.bin_centers.to(device=f32.device, dtype=torch.float32)
            v_s = (F.softmax(self.v_sparse(f32).float(), dim=-1) * centers).sum(dim=-1)
            v_h = self.v_shape(f32).float().squeeze(-1)
            v_short = (F.softmax(self.v_sparse_short(f32).float(), dim=-1) * centers).sum(dim=-1)
            v_long = (F.softmax(self.v_sparse_long(f32).float(), dim=-1) * centers).sum(dim=-1)
            return v_s, v_h, v_short, v_long

    def forward_with_aux(
        self, features: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Compute `(logits_s, v_s, v_h, logits_short, logits_long, pred_ball6, pred_boost1)` strictly in FP32."""
        if not self.aux_critic_enabled:
            raise RuntimeError("forward_with_aux requires aux_critic_enabled=True")
        with torch.amp.autocast(device_type=features.device.type, enabled=False):
            f32 = features.float()
            centers = self.bin_centers.to(device=f32.device, dtype=torch.float32)
            logits_s = self.v_sparse(f32).float()
            v_s = (F.softmax(logits_s, dim=-1) * centers).sum(dim=-1)
            v_h = self.v_shape(f32).float().squeeze(-1)
            logits_short = self.v_sparse_short(f32).float()
            logits_long = self.v_sparse_long(f32).float()
            pred_ball6 = self.aux_ball(f32).float()
            pred_boost1 = self.aux_boost(f32).float().squeeze(-1)
            return logits_s, v_s, v_h, logits_short, logits_long, pred_ball6, pred_boost1

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, v_s, v_h = self.forward_logits_and_values(features)
        return v_s, v_h

    def target_probs(self, y: torch.Tensor) -> torch.Tensor:
        """Project scalar targets `y` into FP32 HL-Gauss bin probabilities `[..., num_bins]`."""
        with torch.amp.autocast(device_type=y.device.type, enabled=False):
            y_f = y.float().clamp(self.v_min, self.v_max)
            edges = self.bin_edges.to(device=y_f.device, dtype=torch.float32)
            z = (edges - y_f.unsqueeze(-1)) * self._inv_sqrt2_sigma
            cdf = 0.5 * (1.0 + torch.erf(z))
            probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
            return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)


class HLGaussAuxValueHead(nn.Module):
    """FP32 HL-Gauss auxiliary value head attached to `actor_trunk` for Dual-Network PPG (Cobbe et al., ICML 2021).

    Strictly unused during rollout/eval/RLBot inference (zero test-time cost).
    """

    def __init__(
        self,
        d_model: int,
        num_bins: int = 51,
        v_min: float = -1.0,
        v_max: float = 1.0,
        sigma_ratio: float = 0.75,
    ) -> None:
        super().__init__()
        if int(num_bins) < 2:
            raise ValueError(f"HLGaussAuxValueHead requires num_bins >= 2, got {num_bins}")
        if float(v_max) <= float(v_min):
            raise ValueError(f"HLGaussAuxValueHead requires v_max ({v_max}) > v_min ({v_min})")
        self.num_bins = int(num_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.sigma_ratio = float(sigma_ratio)
        self.bin_width = (self.v_max - self.v_min) / float(self.num_bins)
        self.sigma = max(1e-4, self.sigma_ratio * self.bin_width)
        self._inv_sqrt2_sigma = 1.0 / (math.sqrt(2.0) * self.sigma)

        self.v_aux = nn.Linear(d_model, self.num_bins)
        nn.init.orthogonal_(self.v_aux.weight, gain=0.01)
        nn.init.zeros_(self.v_aux.bias)

        edges = torch.linspace(self.v_min, self.v_max, self.num_bins + 1, dtype=torch.float32)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("bin_edges", edges, persistent=False)
        self.register_buffer("bin_centers", centers, persistent=False)

    def forward_logits_and_value(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(logits [B, K], expected_value [B])` strictly in FP32 outside autocast."""
        with torch.amp.autocast(device_type=features.device.type, enabled=False):
            f32 = features.float()
            logits = self.v_aux(f32).float()
            probs = F.softmax(logits, dim=-1)
            centers = self.bin_centers.to(device=probs.device, dtype=torch.float32)
            value = (probs * centers).sum(dim=-1)
            return logits, value

    def target_probs(self, y: torch.Tensor) -> torch.Tensor:
        """Project scalar targets `y` into FP32 HL-Gauss bin probabilities `[..., num_bins]`."""
        with torch.amp.autocast(device_type=y.device.type, enabled=False):
            y_f = y.float().clamp(self.v_min, self.v_max)
            edges = self.bin_edges.to(device=y_f.device, dtype=torch.float32)
            z = (edges - y_f.unsqueeze(-1)) * self._inv_sqrt2_sigma
            cdf = 0.5 * (1.0 + torch.erf(z))
            probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
            return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)


SPATIAL_PHYS_DIM: int = 6
_INV_DIAG_10240: float = 1.0 / 10240.0
_INV_BALL_VY_SCALE: float = 1.0 / 2.6087  # 6000 / 2300


def extract_spatial_physics_targets(entities: torch.Tensor) -> torch.Tensor:
    """Compute canonical `[B, 6]` FP32 spatial physics targets directly from `obs_v2` entities.

    Feature mapping (`sim_core/src/obs_entity.cpp`, Ego canonical frame):
      0: `ball_height_z`         = ball_pos.z / 2044
      1: `ball_dist_to_own_goal` = ||ball_pos - (0, -5120, 0)|| / 10240
      2: `opp_dist_to_ball`      = min alive opp dist to ball / 10240 (fallback 0.5)
      3: `ego_dist_to_ball`      = entities[:, 1, 22]
      4: `ball_vel_toward_own_y` = clamp(-ball_vel.y / 6000, -1, 1)
      5: `ball_speed`            = entities[:, 1, 21]
    """
    with torch.amp.autocast(device_type=entities.device.type, enabled=False):
        ent = entities.float()
        ball = ent[:, 1, :]
        bx_uu = ball[:, 0] * 4096.0
        by_uu = ball[:, 1] * 5120.0
        bz_uu = ball[:, 2] * 2044.0

        ball_h = ball[:, 2]
        ball_d_own = torch.sqrt(
            bx_uu.square() + (by_uu + 5120.0).square() + bz_uu.square() + 1e-6
        ) * _INV_DIAG_10240

        # Slots 4..6 are opponents (exact zero when absent; dim 21 == isDemoed).
        opps = ent[:, 4:7, :]
        opp_present = opps.abs().sum(dim=-1) > 1e-6
        opp_alive = opp_present & (opps[:, :, 21] < 0.5)
        ox_uu = opps[:, :, 0] * 4096.0
        oy_uu = opps[:, :, 1] * 5120.0
        oz_uu = opps[:, :, 2] * 2044.0
        opp_d = torch.sqrt(
            (ox_uu - bx_uu.unsqueeze(1)).square()
            + (oy_uu - by_uu.unsqueeze(1)).square()
            + (oz_uu - bz_uu.unsqueeze(1)).square()
            + 1e-6
        ) * _INV_DIAG_10240
        opp_d_masked = torch.where(opp_alive, opp_d, torch.full_like(opp_d, 10.0))
        min_opp_d, _ = opp_d_masked.min(dim=1)
        has_alive_opp = opp_alive.any(dim=1)
        opp_d_ball = torch.where(has_alive_opp, min_opp_d, torch.full_like(min_opp_d, 0.5))

        ego_d_ball = ball[:, 22]
        vel_to_own = (-ball[:, 7] * _INV_BALL_VY_SCALE).clamp(-1.0, 1.0)
        ball_spd = ball[:, 21]
        return torch.stack(
            (ball_h, ball_d_own, opp_d_ball, ego_d_ball, vel_to_own, ball_spd),
            dim=-1,
        )


class SpatialPhysicsAuxHead(nn.Module):
    """Lightweight FP32 auxiliary spatial physics head on `actor_trunk` pool features.

    Used strictly during training (with two-stage detach warmup + linear easing) so
    `actor_trunk.pool_norm` preserves macro spatial geometry without policy shock.
    Never called at inference time.
    """

    def __init__(self, d_model: int, hidden_dim: int = 128) -> None:
        super().__init__()
        h = max(32, int(hidden_dim))
        self.net = nn.Sequential(
            nn.Linear(d_model, h),
            nn.SiLU(),
            nn.Linear(h, SPATIAL_PHYS_DIM),
        )
        nn.init.orthogonal_(self.net[0].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.net[0].bias)
        nn.init.orthogonal_(self.net[2].weight, gain=0.01)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=features.device.type, enabled=False):
            return self.net(features.float()).float()
