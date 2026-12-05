"""Register-resident Triton micro-attention kernels for EntityTx v2 (Q=8, K=8 and Q=8, K=34).

Standard FlashAttention-2 and CUTLASS memory-efficient attention tile Q and K into 64x64 or
128x64 blocks, wasting >85-98% of tile compute on EntityTx's 8 dynamic tokens and launching
3 separate backward kernels (dot_do_o, dq_dk_dv, convert_dq).

These kernels specialize for Q <= 16, K <= 64, D <= 128 (fitting Q, K, V, O, dO, and scores
entirely in registers/SRAM):
  - Accepts arbitrary (B, H, M, D) strides with stride(-1) == 1 -> zero QKV transpose copies.
  - Accepts `key_valid` [B, K] uint8/bool directly -> zero float `attn_bias` tensor allocation.
  - Computes dQ, dK, and dV in ONE fused backward kernel with zero atomics and zero HBM score traffic.
  - Registered via `torch.library.custom_op` so `torch.compile(mode="max-autotune-no-cudagraphs")`
    and `torch.cuda.CUDAGraph` trace/capture cleanly with zero graph breaks.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:  # pragma: no cover
    SDPBackend = None  # type: ignore[assignment]
    sdpa_kernel = None  # type: ignore[assignment]

# Runtime feature switch (allows clean A/B benchmarking on the same GPU binary)
USE_TRITON_MICRO_ATTN: bool = True


if _HAS_TRITON:

    @triton.jit
    def _micro_attn_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Valid_ptr,
        Out_ptr,
        Lse_ptr,
        sq_b,
        sq_h,
        sq_m,
        sk_b,
        sk_h,
        sk_n,
        sv_b,
        sv_h,
        sv_n,
        sval_b,
        sval_n,
        so_b,
        so_h,
        so_m,
        slse_b,
        slse_h,
        H,
        Q_LEN,
        K_LEN,
        scale,
        HAS_MASK: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H
        h = pid % H

        q_offs = tl.arange(0, BLOCK_Q)
        k_offs = tl.arange(0, BLOCK_K)
        d_offs = tl.arange(0, BLOCK_D)

        q_mask = q_offs < Q_LEN
        k_mask = k_offs < K_LEN

        q_ptrs = Q_ptr + b * sq_b + h * sq_h + q_offs[:, None] * sq_m + d_offs[None, :]
        k_ptrs = K_ptr + b * sk_b + h * sk_h + k_offs[:, None] * sk_n + d_offs[None, :]
        v_ptrs = V_ptr + b * sv_b + h * sv_h + k_offs[:, None] * sv_n + d_offs[None, :]

        q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)
        k = tl.load(k_ptrs, mask=k_mask[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)

        if HAS_MASK:
            kv_valid = tl.load(Valid_ptr + b * sval_b + k_offs * sval_n, mask=k_mask, other=0) != 0
            kv_mask = k_mask & kv_valid
        else:
            kv_mask = k_mask

        # Q @ K^T in FP32
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale
        s = tl.where(kv_mask[None, :], s, -1.0e9)

        m = tl.max(s, axis=1)
        p = tl.where(kv_mask[None, :], tl.exp(s - m[:, None]), 0.0)
        l = tl.sum(p, axis=1)
        l_safe = tl.where(l > 0.0, l, 1.0)
        p_norm = p / l_safe[:, None]
        lse = m + tl.log(l_safe)

        # P @ V in Tensor Cores (BF16/FP16) with FP32 accumulation
        o = tl.dot(p_norm.to(q.dtype), v, out_dtype=tl.float32)

        o_ptrs = Out_ptr + b * so_b + h * so_h + q_offs[:, None] * so_m + d_offs[None, :]
        tl.store(o_ptrs, o.to(q.dtype), mask=q_mask[:, None])
        tl.store(Lse_ptr + b * slse_b + h * slse_h + q_offs, lse, mask=q_mask)

    @triton.jit
    def _micro_attn_bwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Out_ptr,
        Lse_ptr,
        dO_ptr,
        Valid_ptr,
        dQ_ptr,
        dK_ptr,
        dV_ptr,
        sq_b,
        sq_h,
        sq_m,
        sk_b,
        sk_h,
        sk_n,
        sv_b,
        sv_h,
        sv_n,
        so_b,
        so_h,
        so_m,
        slse_b,
        slse_h,
        sdo_b,
        sdo_h,
        sdo_m,
        sval_b,
        sval_n,
        sdq_b,
        sdq_h,
        sdq_m,
        sdk_b,
        sdk_h,
        sdk_n,
        sdv_b,
        sdv_h,
        sdv_n,
        H,
        Q_LEN,
        K_LEN,
        scale,
        HAS_MASK: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H
        h = pid % H

        q_offs = tl.arange(0, BLOCK_Q)
        k_offs = tl.arange(0, BLOCK_K)
        d_offs = tl.arange(0, BLOCK_D)

        q_mask = q_offs < Q_LEN
        k_mask = k_offs < K_LEN

        q = tl.load(Q_ptr + b * sq_b + h * sq_h + q_offs[:, None] * sq_m + d_offs[None, :], mask=q_mask[:, None], other=0.0)
        k = tl.load(K_ptr + b * sk_b + h * sk_h + k_offs[:, None] * sk_n + d_offs[None, :], mask=k_mask[:, None], other=0.0)
        v = tl.load(V_ptr + b * sv_b + h * sv_h + k_offs[:, None] * sv_n + d_offs[None, :], mask=k_mask[:, None], other=0.0)
        o = tl.load(Out_ptr + b * so_b + h * so_h + q_offs[:, None] * so_m + d_offs[None, :], mask=q_mask[:, None], other=0.0)
        do = tl.load(dO_ptr + b * sdo_b + h * sdo_h + q_offs[:, None] * sdo_m + d_offs[None, :], mask=q_mask[:, None], other=0.0)
        lse = tl.load(Lse_ptr + b * slse_b + h * slse_h + q_offs, mask=q_mask, other=0.0)

        if HAS_MASK:
            kv_valid = tl.load(Valid_ptr + b * sval_b + k_offs * sval_n, mask=k_mask, other=0) != 0
            kv_mask = k_mask & kv_valid
        else:
            kv_mask = k_mask

        # Recompute P in registers (zero HBM score matrix traffic; mask before exp to prevent inf*0 NaN)
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale
        valid_2d = q_mask[:, None] & kv_mask[None, :]
        s_masked = tl.where(valid_2d, s - lse[:, None], -1.0e9)
        p = tl.where(valid_2d, tl.exp(s_masked), 0.0)

        # D_i = sum_d(dO_id * O_id) in registers (eliminates separate dot_do_o kernel)
        delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), axis=1)

        # dV = P^T @ dO
        dv = tl.dot(tl.trans(p.to(do.dtype)), do, out_dtype=tl.float32)

        # dP = dO @ V^T, dS = P * (dP - D) * scale
        dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
        ds = tl.where(valid_2d, p * (dp - delta[:, None]) * scale, 0.0)

        # dQ = dS @ K, dK = dS^T @ Q
        dq = tl.dot(ds.to(k.dtype), k, out_dtype=tl.float32)
        dk = tl.dot(tl.trans(ds.to(q.dtype)), q, out_dtype=tl.float32)

        tl.store(dQ_ptr + b * sdq_b + h * sdq_h + q_offs[:, None] * sdq_m + d_offs[None, :], dq.to(q.dtype), mask=q_mask[:, None])
        tl.store(dK_ptr + b * sdk_b + h * sdk_h + k_offs[:, None] * sdk_n + d_offs[None, :], dk.to(k.dtype), mask=k_mask[:, None])
        tl.store(dV_ptr + b * sdv_b + h * sdv_h + k_offs[:, None] * sdv_n + d_offs[None, :], dv.to(v.dtype), mask=k_mask[:, None])


def _triton_block_cfg(q_len: int, k_len: int) -> tuple[int, int, int]:
    block_q = 16
    if k_len <= 16:
        block_k = 16
        num_warps = 2
    elif k_len <= 32:
        block_k = 32
        num_warps = 4
    else:
        block_k = 64
        num_warps = 4
    return block_q, block_k, num_warps


@torch.library.custom_op("agudo2::micro_attn_fwd", mutates_args=())
def _micro_attn_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_valid: Optional[torch.Tensor],
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()

    bsz, n_heads, q_len, head_dim = q.shape
    k_len = k.shape[2]
    # Allocate out in [B, Q, H, D] memory layout (returned as view [B, H, Q, D]) so
    # `.transpose(1, 2).view(B, Q, H*D)` in EntityTx is a ZERO-COPY view!
    out_bhqd = torch.empty((bsz, q_len, n_heads, head_dim), dtype=q.dtype, device=q.device).transpose(1, 2)
    lse = torch.empty((bsz, n_heads, q_len), dtype=torch.float32, device=q.device)

    has_mask = key_valid is not None
    if has_mask:
        assert key_valid is not None
        kv = key_valid.to(dtype=torch.uint8)
        sval_b, sval_n = kv.stride(0), kv.stride(1)
    else:
        kv = q  # dummy pointer, never loaded when HAS_MASK=False
        sval_b, sval_n = 0, 0

    block_q, block_k, num_warps = _triton_block_cfg(q_len, k_len)
    grid = (bsz * n_heads,)
    _micro_attn_fwd_kernel[grid](
        q,
        k,
        v,
        kv,
        out_bhqd,
        lse,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        sval_b,
        sval_n,
        out_bhqd.stride(0),
        out_bhqd.stride(1),
        out_bhqd.stride(2),
        lse.stride(0),
        lse.stride(1),
        n_heads,
        q_len,
        k_len,
        float(scale),
        HAS_MASK=has_mask,
        BLOCK_Q=block_q,
        BLOCK_K=block_k,
        BLOCK_D=head_dim,
        num_warps=num_warps,
        num_stages=2,
    )
    return out_bhqd, lse


@_micro_attn_fwd_op.register_fake
def _micro_attn_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_valid: Optional[torch.Tensor],
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, n_heads, q_len, head_dim = q.shape
    out_bhqd = torch.empty((bsz, q_len, n_heads, head_dim), dtype=q.dtype, device=q.device).transpose(1, 2)
    lse = torch.empty((bsz, n_heads, q_len), dtype=torch.float32, device=q.device)
    return out_bhqd, lse


@torch.library.custom_op("agudo2::micro_attn_bwd", mutates_args=())
def _micro_attn_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    key_valid: Optional[torch.Tensor],
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    if out.stride(-1) != 1:
        out = out.contiguous()
    if grad_out.stride(-1) != 1:
        grad_out = grad_out.contiguous()

    bsz, n_heads, q_len, head_dim = q.shape
    k_len = k.shape[2]

    # Allocate dQ, dK, dV in [B, M, H, D] layout (transposed view [B, H, M, D]) matching
    # the transposed QKV/KV linear backward layout to minimize downstream transpose copies.
    dq = torch.empty((bsz, q_len, n_heads, head_dim), dtype=q.dtype, device=q.device).transpose(1, 2)
    dk = torch.empty((bsz, k_len, n_heads, head_dim), dtype=k.dtype, device=k.device).transpose(1, 2)
    dv = torch.empty((bsz, k_len, n_heads, head_dim), dtype=v.dtype, device=v.device).transpose(1, 2)

    has_mask = key_valid is not None
    if has_mask:
        assert key_valid is not None
        kv = key_valid.to(dtype=torch.uint8)
        sval_b, sval_n = kv.stride(0), kv.stride(1)
    else:
        kv = q
        sval_b, sval_n = 0, 0

    block_q, block_k, num_warps = _triton_block_cfg(q_len, k_len)
    grid = (bsz * n_heads,)
    _micro_attn_bwd_kernel[grid](
        q,
        k,
        v,
        out,
        lse,
        grad_out,
        kv,
        dq,
        dk,
        dv,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        grad_out.stride(0),
        grad_out.stride(1),
        grad_out.stride(2),
        sval_b,
        sval_n,
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        dv.stride(0),
        dv.stride(1),
        dv.stride(2),
        n_heads,
        q_len,
        k_len,
        float(scale),
        HAS_MASK=has_mask,
        BLOCK_Q=block_q,
        BLOCK_K=block_k,
        BLOCK_D=head_dim,
        num_warps=num_warps,
        num_stages=2,
    )
    return dq, dk, dv


@_micro_attn_bwd_op.register_fake
def _micro_attn_bwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    key_valid: Optional[torch.Tensor],
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, n_heads, q_len, head_dim = q.shape
    k_len = k.shape[2]
    dq = torch.empty((bsz, q_len, n_heads, head_dim), dtype=q.dtype, device=q.device).transpose(1, 2)
    dk = torch.empty((bsz, k_len, n_heads, head_dim), dtype=k.dtype, device=k.device).transpose(1, 2)
    dv = torch.empty((bsz, k_len, n_heads, head_dim), dtype=v.dtype, device=v.device).transpose(1, 2)
    return dq, dk, dv


def _micro_attn_setup_context(ctx, inputs, output) -> None:
    q, k, v, key_valid, scale = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse, key_valid)
    ctx.scale = scale


def _micro_attn_backward(ctx, grad_out, grad_lse):
    q, k, v, out, lse, key_valid = ctx.saved_tensors
    dq, dk, dv = _micro_attn_bwd_op(q, k, v, out, lse, grad_out, key_valid, ctx.scale)
    return dq, dk, dv, None, None


_micro_attn_fwd_op.register_autograd(_micro_attn_backward, setup_context=_micro_attn_setup_context)


def micro_scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_valid: Optional[torch.Tensor] = None,
    *,
    prefer_efficient_fallback: bool = False,
) -> torch.Tensor:
    """Fast attention for micro sequence lengths (Q<=16, K<=64, D in {32,64,128}).

    Uses register-resident Triton kernels on CUDA (bf16/fp16) when `USE_TRITON_MICRO_ATTN` is
    enabled, and falls back to exact PyTorch SDPA on CPU or unsupported shapes/dtypes.
    """
    q_len = q.shape[2]
    k_len = k.shape[2]
    head_dim = q.shape[3]

    if (
        USE_TRITON_MICRO_ATTN
        and _HAS_TRITON
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and q_len <= 16
        and k_len <= 64
        and head_dim in (32, 64, 128)
    ):
        scale = 1.0 / math.sqrt(float(head_dim))
        out, _ = _micro_attn_fwd_op(q, k, v, key_valid, scale)
        return out

    attn_mask: Optional[torch.Tensor] = None
    if key_valid is not None:
        attn_mask = torch.where(
            key_valid.bool(),
            torch.zeros((), dtype=q.dtype, device=q.device),
            torch.full((), -1e4, dtype=q.dtype, device=q.device),
        )[:, None, None, :]

    if prefer_efficient_fallback and q.is_cuda and sdpa_kernel is not None and SDPBackend is not None:
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
