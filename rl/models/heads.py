from __future__ import annotations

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


def factored_bins_to_controls(bins: torch.Tensor) -> torch.Tensor:
    """Convert [..., 8] integer bin indices into exact [..., 8] float32 RocketSim controls."""
    b = bins.float()
    throttle = b[..., 0] - 1.0                 # {0,1,2} -> {-1, 0, +1}
    steer = b[..., 1] * 0.5 - 1.0              # {0..4}  -> {-1, -0.5, 0, 0.5, 1}
    pitch = b[..., 2] * 0.5 - 1.0
    yaw = b[..., 3] * 0.5 - 1.0
    roll = b[..., 4] * 0.5 - 1.0
    jump = b[..., 5]                           # {0,1} -> {0, 1}
    boost = b[..., 6]
    handbrake = b[..., 7]
    return torch.stack([throttle, steer, pitch, yaw, roll, jump, boost, handbrake], dim=-1)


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
    """CUDA-Graph-safe factored Gumbel-max sampling.

    Returns:
      bins:      [B, 8] int32 sampled bin indices
      controls:  [B, 8] float32 RocketSim controls
      log_probs: [B]    float32 sum of active-axis log probabilities
    """
    bins_list: list[torch.Tensor] = []
    lp_total = torch.zeros((masked_logits29.shape[0],), dtype=torch.float32, device=masked_logits29.device)
    for k in range(8):
        s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        lp_k = F.log_softmax(masked_logits29[:, s:e], dim=-1)
        u = torch.empty_like(lp_k).uniform_(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u))
        a_k = (lp_k + gumbel).argmax(dim=-1)
        sel_lp = lp_k.gather(1, a_k.unsqueeze(-1)).squeeze(-1)
        lp_total = lp_total + active_mask8[:, k] * sel_lp
        bins_list.append(a_k.to(torch.int32))
    bins = torch.stack(bins_list, dim=-1)
    controls = factored_bins_to_controls(bins)
    return bins, controls, lp_total


def greedy_factored_controls(masked_logits29: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic argmax per factored head -> (bins [B,8] int32, controls [B,8] float32)."""
    bins_list: list[torch.Tensor] = []
    for k in range(8):
        s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        bins_list.append(masked_logits29[:, s:e].argmax(dim=-1).to(torch.int32))
    bins = torch.stack(bins_list, dim=-1)
    return bins, factored_bins_to_controls(bins)


def evaluate_factored_actions(
    masked_logits29: torch.Tensor,
    actions_bins8: torch.Tensor,
    active_mask8: torch.Tensor,
    prior_logits29: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate factored log_probs [B], entropy [B], and optional KL(pi || pi_prior) [B]."""
    bsz = masked_logits29.shape[0]
    dev = masked_logits29.device
    lp_total = torch.zeros((bsz,), dtype=torch.float32, device=dev)
    ent_total = torch.zeros((bsz,), dtype=torch.float32, device=dev)
    kl_total = torch.zeros((bsz,), dtype=torch.float32, device=dev)
    for k in range(8):
        s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        sub = masked_logits29[:, s:e]
        lp_k = F.log_softmax(sub, dim=-1)
        p_k = lp_k.exp()
        a_k = actions_bins8[:, k].long().unsqueeze(-1)
        sel_lp = lp_k.gather(1, a_k).squeeze(-1)
        # Guard masked -1e9 entries cleanly (0 * -inf -> 0 via clamp_min)
        ent_k = -(p_k * lp_k.clamp_min(-100.0)).sum(dim=-1)
        act_k = active_mask8[:, k]
        lp_total = lp_total + act_k * sel_lp
        ent_total = ent_total + act_k * ent_k
        if prior_logits29 is not None:
            prior_lp_k = F.log_softmax(prior_logits29[:, s:e], dim=-1)
            prior_p_k = prior_lp_k.exp()
            # Forward KL(pi_prior || pi) = sum_a p_prior(a) * (log p_prior(a) - log pi(a)).
            # Mass-covering (AlphaStar style): keeps a non-vanishing restoring force on rare
            # mechanics (jump/flip/handbrake) instead of letting mode-seeking reverse KL drop them.
            kl_k = (prior_p_k * (prior_lp_k - lp_k).clamp(-100.0, 100.0)).sum(dim=-1)
            kl_total = kl_total + act_k * kl_k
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
