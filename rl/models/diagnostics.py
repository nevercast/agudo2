from __future__ import annotations

import math

import torch


@torch.no_grad()
def effective_feature_rank(activations: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute effective feature rank via SVD Shannon entropy (Roy & Vetterli 2007).

    Args:
        activations: [N, D] tensor of trunk feature vectors.

    Returns:
        Effective rank in [1, min(N, D)] (or 0.0 if degenerate).
    """
    x = activations.detach().float()
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        return 0.0
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    s_sum = s.sum()
    if s_sum <= eps:
        return 0.0
    p = (s / s_sum).clamp_min(eps)
    entropy = -(p * torch.log(p)).sum().item()
    return float(math.exp(entropy))


@torch.no_grad()
def dormant_neuron_fraction(activations: torch.Tensor, tau: float = 0.025, eps: float = 1e-12) -> float:
    """Compute dormant neuron fraction (Sokar et al. 2023): fraction of units with
    mean absolute activation < tau * layer_mean.
    """
    x = activations.detach().float()
    if x.ndim < 2 or x.numel() == 0:
        return 0.0
    mean_abs = x.abs().reshape(-1, x.shape[-1]).mean(dim=0)
    layer_mean = mean_abs.mean()
    if layer_mean <= eps:
        return 1.0
    score = mean_abs / layer_mean
    return float((score < tau).float().mean().item())
