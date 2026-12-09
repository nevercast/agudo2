from __future__ import annotations

import math

import torch
import torch.nn as nn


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
def dormant_neuron_mask(
    activations: torch.Tensor, tau: float = 0.025, eps: float = 1e-12
) -> torch.Tensor:
    """Return 1-D bool mask `[D]` marking dormant units with mean(|act|) < tau * layer_mean."""
    x = activations.detach().float()
    if x.ndim < 2 or x.numel() == 0:
        d = x.shape[-1] if x.ndim >= 1 else 0
        return torch.zeros((d,), dtype=torch.bool, device=activations.device)
    mean_abs = x.abs().reshape(-1, x.shape[-1]).mean(dim=0)
    layer_mean = mean_abs.mean()
    if float(layer_mean.item()) <= eps:
        return torch.ones((mean_abs.shape[0],), dtype=torch.bool, device=activations.device)
    score = mean_abs / layer_mean
    return score < float(tau)


@torch.no_grad()
def dormant_neuron_fraction(activations: torch.Tensor, tau: float = 0.025, eps: float = 1e-12) -> float:
    """Compute dormant neuron fraction (Sokar et al. 2023): fraction of units with
    mean absolute activation < tau * layer_mean.
    """
    x = activations.detach().float()
    if x.ndim < 2 or x.numel() == 0:
        return 0.0
    mask = dormant_neuron_mask(x, tau=tau, eps=eps)
    return float(mask.float().mean().item())


@torch.no_grad()
def ffn_dormant_neuron_fraction(
    ffn_acts: list[torch.Tensor], tau: float = 0.025, eps: float = 1e-12
) -> float:
    """Compute fraction of dormant interior FFN `fc1 -> act` neurons across all transformer blocks."""
    total_dormant = 0
    total_neurons = 0
    for act in ffn_acts:
        if act.ndim < 2 or act.numel() == 0:
            continue
        mask = dormant_neuron_mask(act, tau=tau, eps=eps)
        total_dormant += int(mask.sum().item())
        total_neurons += int(mask.numel())
    if total_neurons == 0:
        return 0.0
    return float(total_dormant) / float(total_neurons)


@torch.no_grad()
def recycle_dormant_ffn_neurons(
    trunk: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    ffn_acts: list[torch.Tensor],
    tau: float = 0.025,
    eps: float = 1e-12,
) -> dict[str, float]:
    """In-place ReDo (Sokar et al., ICML 2023) on `EntityTxTrunk` FFN `fc1 -> SiLU -> fc2` units.

    Strictly mutates parameter tensors and AdamW moment buffers (`exp_avg`, `exp_avg_sq`)
    **in-place** so `.data_ptr()` never changes (100% CUDA-graph safe!).
    """
    blocks = getattr(trunk, "blocks", None)
    if blocks is None or len(blocks) != len(ffn_acts):
        raise ValueError(
            f"recycle_dormant_ffn_neurons: expected len(trunk.blocks) == len(ffn_acts), "
            f"got {len(blocks) if blocks is not None else None} vs {len(ffn_acts)}"
        )

    total_recycled = 0
    total_neurons = 0
    for blk, act in zip(blocks, ffn_acts, strict=True):
        if act.ndim < 2 or act.numel() == 0:
            continue
        mask = dormant_neuron_mask(act, tau=tau, eps=eps).to(device=blk.fc1.weight.device)
        n_units = int(mask.numel())
        n_dormant = int(mask.sum().item())
        total_neurons += n_units
        if n_dormant <= 0:
            continue
        total_recycled += n_dormant
        idx = mask.nonzero(as_tuple=False).squeeze(-1)

        # Re-initialize incoming fc1 rows in-place (Kaiming uniform matching nn.Linear default)
        fresh_w = torch.empty(
            (n_dormant, blk.fc1.weight.shape[1]),
            dtype=blk.fc1.weight.dtype,
            device=blk.fc1.weight.device,
        )
        nn.init.kaiming_uniform_(fresh_w, a=math.sqrt(5.0))
        blk.fc1.weight.index_copy_(0, idx, fresh_w)
        if blk.fc1.bias is not None:
            blk.fc1.bias.index_fill_(0, idx, 0.0)

        # Zero outgoing fc2 columns in-place so recycled units cause zero immediate output shock
        blk.fc2.weight.index_fill_(1, idx, 0.0)

        # Zero AdamW first & second moments strictly in-place on recycled rows/cols only
        if optimizer is not None:
            st1 = optimizer.state.get(blk.fc1.weight)
            if isinstance(st1, dict):
                for key in ("exp_avg", "exp_avg_sq"):
                    buf = st1.get(key)
                    if isinstance(buf, torch.Tensor):
                        buf.index_fill_(0, idx, 0.0)
            if blk.fc1.bias is not None:
                st1b = optimizer.state.get(blk.fc1.bias)
                if isinstance(st1b, dict):
                    for key in ("exp_avg", "exp_avg_sq"):
                        buf = st1b.get(key)
                        if isinstance(buf, torch.Tensor):
                            buf.index_fill_(0, idx, 0.0)
            st2 = optimizer.state.get(blk.fc2.weight)
            if isinstance(st2, dict):
                for key in ("exp_avg", "exp_avg_sq"):
                    buf = st2.get(key)
                    if isinstance(buf, torch.Tensor):
                        buf.index_fill_(1, idx, 0.0)

    return {
        "recycled_neurons": float(total_recycled),
        "total_neurons": float(total_neurons),
        "recycled_frac": float(total_recycled) / float(max(total_neurons, 1)),
    }
