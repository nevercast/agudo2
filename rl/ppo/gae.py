from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

TERMINAL_NOT_TERMINAL = 0
TERMINAL_NORMAL = 1
TERMINAL_TRUNCATED = 2


if _HAS_TRITON:

    @triton.jit
    def _gae_two_head_kernel(
        rew_ptr,
        term_ptr,
        val_ptr,
        boot_ptr,
        adv_ptr,
        tgt_ptr,
        t_len,
        p_len,
        gamma_sparse,
        gamma_shape,
        gae_lambda,
        BLOCK_P: tl.constexpr,
    ):
        pid = tl.program_id(0)
        p_offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < p_len

        gae0 = tl.zeros([BLOCK_P], dtype=tl.float32)
        gae1 = tl.zeros([BLOCK_P], dtype=tl.float32)
        next_v0 = tl.zeros([BLOCK_P], dtype=tl.float32)
        next_v1 = tl.zeros([BLOCK_P], dtype=tl.float32)
        gl0 = gamma_sparse * gae_lambda
        gl1 = gamma_shape * gae_lambda

        for step in range(0, t_len):
            t = t_len - 1 - step
            base2 = (t * p_len + p_offs) * 2
            r0 = tl.load(rew_ptr + base2, mask=p_mask, other=0.0)
            r1 = tl.load(rew_ptr + base2 + 1, mask=p_mask, other=0.0)
            v0 = tl.load(val_ptr + base2, mask=p_mask, other=0.0)
            v1 = tl.load(val_ptr + base2 + 1, mask=p_mask, other=0.0)
            b0 = tl.load(boot_ptr + base2, mask=p_mask, other=0.0)
            b1 = tl.load(boot_ptr + base2 + 1, mask=p_mask, other=0.0)
            term = tl.load(term_ptr + t * p_len + p_offs, mask=p_mask, other=0)

            is_norm = term == 1
            is_trunc = term == 2
            nv0 = tl.where(is_norm, 0.0, tl.where(is_trunc, b0, tl.where(step == 0, b0, next_v0)))
            nv1 = tl.where(is_norm, 0.0, tl.where(is_trunc, b1, tl.where(step == 0, b1, next_v1)))
            cont = tl.where(step == 0, 0.0, tl.where(is_norm | is_trunc, 0.0, 1.0))

            d0 = r0 + gamma_sparse * nv0 - v0
            d1 = r1 + gamma_shape * nv1 - v1
            gae0 = d0 + gl0 * cont * gae0
            gae1 = d1 + gl1 * cont * gae1

            tl.store(adv_ptr + base2, gae0, mask=p_mask)
            tl.store(adv_ptr + base2 + 1, gae1, mask=p_mask)
            tl.store(tgt_ptr + base2, gae0 + v0, mask=p_mask)
            tl.store(tgt_ptr + base2 + 1, gae1 + v1, mask=p_mask)

            next_v0 = v0
            next_v1 = v1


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

    Uses a single-launch fused Triton backward-scan kernel on CUDA (zero recompilation on
    annealing gamma_sparse) and falls back to exact PyTorch on CPU or when `has_bootstrap`
    validation is requested.
    """
    if rewards.ndim != 3 or rewards.shape[-1] != 2:
        raise ValueError(f"Expected rewards shape [T, P, 2], got {tuple(rewards.shape)}")
    t_len, p_len, _ = rewards.shape
    if terminals.shape != (t_len, p_len):
        raise ValueError(f"Expected terminals shape {(t_len, p_len)}, got {tuple(terminals.shape)}")
    if values.shape != (t_len, p_len, 2) or bootstrap_values.shape != (t_len, p_len, 2):
        raise ValueError("values and bootstrap_values must match rewards shape [T, P, 2]")

    # Fast 1-kernel Triton path on CUDA (runtime float args -> never recompiles on gamma anneal)
    if _HAS_TRITON and rewards.is_cuda and has_bootstrap is None and t_len > 0 and p_len > 0:
        rew_c = rewards.float().contiguous()
        term_c = terminals.to(dtype=torch.int8).contiguous()
        val_c = values.float().contiguous()
        boot_c = bootstrap_values.float().contiguous()
        advantages = torch.empty((t_len, p_len, 2), dtype=torch.float32, device=rewards.device)
        targets = torch.empty((t_len, p_len, 2), dtype=torch.float32, device=rewards.device)
        block_p = 128
        grid = (triton.cdiv(p_len, block_p),)
        _gae_two_head_kernel[grid](
            rew_c,
            term_c,
            val_c,
            boot_c,
            advantages,
            targets,
            int(t_len),
            int(p_len),
            float(gamma_sparse),
            float(gamma_shape),
            float(gae_lambda),
            BLOCK_P=block_p,
        )
        return advantages, targets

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
    mode_slices: list[tuple[int, int]] | None = None,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combine decoupled [A_sparse, A_shape] strictly in the policy objective.

    When `normalize=True` and `shape_weight > 0`, normalizes A_sparse and A_shape
    independently before mixing so reward-scale differences never drown out A_shape:
        A_total = norm(norm(A_sparse) + shape_weight * norm(A_shape))
    When `shape_weight == 0`, returns pure `norm(A_sparse)`.
    When `mode_slices` is provided (e.g. `[(0, p1), (p1, p2), (p2, p3)]` for 1v1/2v2/3v3)
    and `normalize=True`, normalizes each player-axis mode slice independently so one mode's
    return variance cannot compress another mode's policy gradient.
    When `valid_mask` is provided (e.g. non-demoed actor-alive mask), computes normalization
    mean/std strictly over valid frames and zeroes invalid frames (CUDA-Graph safe).
    """
    a_s = advantages_2ch[..., 0]
    a_h = advantages_2ch[..., 1]
    w = float(shape_weight)
    vm = valid_mask.to(device=a_s.device, dtype=torch.bool) if valid_mask is not None else None
    if not normalize:
        out = a_s + w * a_h
        return torch.where(vm, out, torch.zeros_like(out)) if vm is not None else out

    def _safe_norm(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            xm = x - x.mean()
            sd = xm.std(unbiased=False)
            return torch.where(sd > 1e-6, xm / (sd + eps), torch.zeros_like(xm))
        mf = mask.to(dtype=x.dtype)
        cnt = mf.sum()
        mean = (x * mf).sum() / cnt.clamp_min(1.0)
        xm = (x - mean) * mf
        sd = (xm.pow(2).sum() / cnt.clamp_min(1.0)).sqrt()
        normed = torch.where((cnt > 0.5) & (sd > 1e-6), xm / (sd + eps), torch.zeros_like(xm))
        return torch.where(mask, normed, torch.zeros_like(normed))

    def _mix_norm(xs: torch.Tensor, xh: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if w == 0.0:
            return _safe_norm(xs, mask)
        combined = _safe_norm(xs, mask) + w * _safe_norm(xh, mask)
        return _safe_norm(combined, mask)

    if mode_slices:
        out = torch.empty_like(a_s)
        if a_s.ndim == 2:
            # [T, P] -> slice player axis (dim=1)
            for p_start, p_end in mode_slices:
                if p_end > p_start:
                    m_sl = vm[:, p_start:p_end] if vm is not None else None
                    out[:, p_start:p_end] = _mix_norm(a_s[:, p_start:p_end], a_h[:, p_start:p_end], m_sl)
        elif a_s.ndim == 1:
            # [N] -> slice sample axis (dim=0)
            for s_start, s_end in mode_slices:
                if s_end > s_start:
                    m_sl = vm[s_start:s_end] if vm is not None else None
                    out[s_start:s_end] = _mix_norm(a_s[s_start:s_end], a_h[s_start:s_end], m_sl)
        else:
            return _mix_norm(a_s, a_h, vm)
        return out

    return _mix_norm(a_s, a_h, vm)
