from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF_MASK_VALUE = -1e9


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
