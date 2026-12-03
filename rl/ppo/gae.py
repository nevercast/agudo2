from __future__ import annotations

import torch

TERMINAL_NOT_TERMINAL = 0
TERMINAL_NORMAL = 1
TERMINAL_TRUNCATED = 2


def compute_two_head_gae(
    rewards: torch.Tensor,
    terminals: torch.Tensor,
    values: torch.Tensor,
    bootstrap_values: torch.Tensor,
    *,
    gamma_sparse: float = 0.995,
    gamma_shape: float = 0.99,
    gae_lambda: float = 0.95,
    has_bootstrap: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact NORMAL vs. TRUNCATED + horizon-bootstrap 2-head GAE over [T, P] rollouts.

    Ported from GigaLearnCPP's RolloutGAECore.h semantics and generalized to decoupled
    [r_sparse, r_shape] channels with independent discount factors (gamma_sparse, gamma_shape).

    Args:
        rewards:          [T, P, 2] float32 ([..., 0]=r_sparse, [..., 1]=r_shape)
        terminals:        [T, P] int8 (0=NOT_TERMINAL, 1=NORMAL, 2=TRUNCATED)
        values:           [T, P, 2] float32 ([..., 0]=V_sparse, [..., 1]=V_shape)
        bootstrap_values: [T, P, 2] float32 V(s') at TRUNCATED rows and non-NORMAL horizon rows
        gamma_sparse:     Discount factor for sparse goal head
        gamma_shape:      Discount factor for PBRS shaping head (must match potential_gamma)
        gae_lambda:       GAE lambda parameter
        has_bootstrap:    Optional [T, P] bool mask; validates every required bootstrap is populated

    Returns:
        advantages: [T, P, 2] float32 (A_sparse, A_shape)
        targets:    [T, P, 2] float32 (V_sparse_target, V_shape_target = A + V)
    """
    if rewards.ndim != 3 or rewards.shape[-1] != 2:
        raise ValueError(f"Expected rewards shape [T, P, 2], got {tuple(rewards.shape)}")
    t_len, p_len, _ = rewards.shape
    if terminals.shape != (t_len, p_len):
        raise ValueError(f"Expected terminals shape {(t_len, p_len)}, got {tuple(terminals.shape)}")
    if values.shape != (t_len, p_len, 2) or bootstrap_values.shape != (t_len, p_len, 2):
        raise ValueError("values and bootstrap_values must match rewards shape [T, P, 2]")

    is_normal = terminals == TERMINAL_NORMAL
    is_truncated = terminals == TERMINAL_TRUNCATED

    if has_bootstrap is not None:
        required = is_truncated.clone()
        required[-1] |= ~is_normal[-1]
        missing = required & (~has_bootstrap.bool())
        if missing.any():
            idx = missing.nonzero(as_tuple=False)[0]
            raise ValueError(
                f"compute_two_head_gae: missing required bootstrap at t={int(idx[0])}, p={int(idx[1])}"
            )

    gammas = torch.tensor(
        [gamma_sparse, gamma_shape], dtype=torch.float32, device=rewards.device
    ).view(1, 2)

    rew_f = rewards.float()
    val_f = values.float()
    boot_f = bootstrap_values.float()

    advantages = torch.empty((t_len, p_len, 2), dtype=torch.float32, device=rewards.device)
    prev_gae = torch.zeros((p_len, 2), dtype=torch.float32, device=rewards.device)

    for t in range(t_len - 1, -1, -1):
        norm_t = is_normal[t].unsqueeze(-1)       # [P, 1]
        trunc_t = is_truncated[t].unsqueeze(-1)   # [P, 1]

        if t == t_len - 1:
            next_v = torch.where(norm_t, torch.zeros_like(boot_f[t]), boot_f[t])
            cont = torch.zeros((p_len, 1), dtype=torch.float32, device=rewards.device)
        else:
            use_boot = trunc_t
            next_v = torch.where(
                norm_t,
                torch.zeros_like(boot_f[t]),
                torch.where(use_boot, boot_f[t], val_f[t + 1]),
            )
            cont = (~(norm_t | trunc_t)).float()

        delta = rew_f[t] + gammas * next_v - val_f[t]
        prev_gae = delta + gammas * gae_lambda * cont * prev_gae
        advantages[t] = prev_gae

    targets = advantages + val_f
    return advantages, targets


def combine_advantages(
    advantages_2ch: torch.Tensor,
    shape_weight: float,
    normalize: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Combine decoupled [A_sparse, A_shape] strictly in the policy objective.

    When `normalize=True` and `shape_weight > 0`, normalizes A_sparse and A_shape
    independently before mixing so reward-scale differences never drown out A_shape:
        A_total = norm(norm(A_sparse) + shape_weight * norm(A_shape))
    When `shape_weight == 0`, returns pure `norm(A_sparse)`.
    """
    a_s = advantages_2ch[..., 0]
    a_h = advantages_2ch[..., 1]
    w = float(shape_weight)
    if not normalize:
        return a_s + w * a_h

    def _safe_norm(x: torch.Tensor) -> torch.Tensor:
        xm = x - x.mean()
        sd = xm.std(unbiased=False)
        return torch.where(sd > 1e-6, xm / (sd + eps), torch.zeros_like(xm))

    if w == 0.0:
        return _safe_norm(a_s)

    combined = _safe_norm(a_s) + w * _safe_norm(a_h)
    return _safe_norm(combined)
