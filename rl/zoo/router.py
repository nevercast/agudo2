"""Phase 3 / Gen-2 / Gen-3 Per-Arena Batched GPU Policy Router for Mirror + Matchmaking PFSP Zoo.

Supports:
  - Heterogeneous multi-mode SimGroups (e.g. 1v1 + 2v2 + 3v3 simultaneously) with mode-filtered
    PFSP sampling so 1v1-only seeds never enter 2v2/3v3 arenas.
  - Tiered actor-only weight cache (VRAM by default on CUDA, ~4.8 MB per EntityTx v2 model,
    evicted automatically when Zoo entries are pruned) — zero MooseFS disk I/O on refresh.
  - Persistent zero-recapture CUDA-Graph opponent slots with in-place parameter copy + in-graph
    temperature scaling (`seed_temperature`, e.g. 0.3 for true-parity Soft-KL clones vs 1.0 for
    historical self-play snapshots).
  - Capped arena slice for live real external RLBot anchors (Element, Necto, Nexto, London).
"""
from __future__ import annotations

import random
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:  # pragma: no cover
    SDPBackend = None  # type: ignore[assignment]
    sdpa_kernel = None  # type: ignore[assignment]

from rl.config import ModelConfig
from rl.models import (
    ActorCriticEntityTx,
    factored_active_axis_mask,
    sample_factored_gumbel_max,
    sample_masked_gumbel_max,
)
from rl.models.entity_tx import (
    DYNAMIC_TYPE_IDS,
    FACTORED8_X_MIRROR_PERM,
    NUM_DYNAMIC_TOKENS,
    PAD_FEATURE_DIM,
    X_MIRROR_CENTERLINE_NORM,
    build_action90_x_mirror_perm,
    build_dyn_x_mirror_sign,
    build_pad_x_mirror_sign,
)
from rl.models.heads import ACTION90_JUMP_PROBE_IDX, FACTORED_TOTAL_LOGITS, NEG_INF_MASK_VALUE
from rl.models.micro_attn import micro_scaled_dot_product_attention
from rl.zoo.bundle import load_checkpoint_bundle
from rl.zoo.external_runner import FastExternalRunner
from rl.zoo.pool import PolicyZoo, ZooEntry, parse_external_spec
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, NUM_BOOST_PADS, TERMINAL_NORMAL


def _model_arch_sig(cfg: ModelConfig) -> tuple[Any, ...]:
    return (
        int(cfg.entity_count),
        int(cfg.entity_dim),
        int(cfg.num_actions),
        str(cfg.action_space),
        int(cfg.d_model),
        int(cfg.n_heads),
        int(cfg.n_layers),
        int(cfg.ffn_dim),
        str(cfg.activation),
        bool(getattr(cfg, "equivariant_x_mirror", False)),
    )


@dataclass
class _CachedActorWeights:
    model_cfg: ModelConfig
    arch_sig: tuple[Any, ...]
    trunk_params: list[torch.Tensor]
    trunk_buffers: list[torch.Tensor]
    head_params: list[torch.Tensor]
    head_buffers: list[torch.Tensor]


@dataclass
class _GroupGraphSlot:
    model: ActorCriticEntityTx
    arch_sig: tuple[Any, ...]
    n_players: int
    n_cap: int
    opp_indices: torch.Tensor
    dyn_buf: torch.Tensor           # [n_cap, 8, 26] obs_dtype
    pad_buf: torch.Tensor           # [n_cap, 34, 11] obs_dtype
    emask_buf: torch.Tensor         # [n_cap, 8] uint8
    amask_buf: torch.Tensor         # [n_cap, 90] uint8
    inv_temp_buf: torch.Tensor      # [1] float32 scalar (1.0 / temperature) inside CUDA graph
    act_buf: torch.Tensor           # [n_cap] int32 (when use_direct_controls=False)
    ctrl_buf: torch.Tensor          # [n_cap, 8] float32 (when use_direct_controls=True)
    graph: torch.cuda.CUDAGraph | None = None


@dataclass
class _GroupActiveOpponent:
    entry: ZooEntry
    slot: _GroupGraphSlot
    main_probe_indices: torch.Tensor  # [n_arenas_for_opp] CPU int64
    temperature: float = 1.0
    local_opp_indices: torch.Tensor | None = None  # optional per-group local player indices


@dataclass
class _UnifiedActiveOpponent:
    entry: ZooEntry
    slot: _GroupGraphSlot
    temperature: float = 1.0


def _stacked_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-policy RMSNorm over last dim `D` where `weight` broadcasts `[K, ..., D]`."""
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (x.shape[-1],), None, eps) * weight
    x_f = x.float()
    normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * weight.float()).to(x.dtype)


class _StackedBmmOpponents:
    """Executes up to `k_cap` homogeneous EntityTx v2 opponents (`factored8` or `discrete90`) in ONE `torch.bmm` CUDA Graph.

    Eliminates sequential small-batch opponent CUDA-graph launches and per-opponent gather/scatter
    calls: all K active opponents run simultaneously via batched GEMMs (`torch.bmm`) + batched SDPA,
    with 4 flat gathers -> 1 graph replay -> 1 flat scatter per rollout step.
    """

    def __init__(
        self,
        model_cfg: ModelConfig,
        arch_sig: tuple[Any, ...],
        k_cap: int,
        n_cap: int,
        device: torch.device,
        *,
        obs_dtype: torch.dtype,
        use_cuda_graph: bool,
        infer_stream: torch.cuda.Stream | None,
        use_direct_controls: bool = True,
        action_table_90_gpu: torch.Tensor | None = None,
    ) -> None:
        self.model_cfg = model_cfg
        self.arch_sig = arch_sig
        self.k_cap = max(1, int(k_cap))
        self.n_cap = max(1, int(n_cap))
        self.device = device
        self.obs_dtype = obs_dtype
        self.infer_stream = infer_stream

        self.action_space = str(model_cfg.action_space)
        self.is_factored = self.action_space == "factored8"
        self.use_direct_controls = bool(use_direct_controls)
        if not self.use_direct_controls and self.is_factored:
            raise ValueError(
                "Cannot instantiate _StackedBmmOpponents for factored8 when use_direct_controls=False "
                "(discrete90 SimGroup)."
            )
        if self.is_factored:
            self.head_out_dim = FACTORED_TOTAL_LOGITS
        else:
            if self.action_space != "discrete90" or int(model_cfg.num_actions) != NUM_ACTIONS:
                raise ValueError(
                    f"Unsupported _StackedBmmOpponents action space: "
                    f"action_space={self.action_space!r}, num_actions={model_cfg.num_actions}"
                )
            self.head_out_dim = int(model_cfg.num_actions)

        self.entity_dim = int(model_cfg.entity_dim)
        self.pad_dim = min(PAD_FEATURE_DIM, self.entity_dim)
        self.d_model = int(model_cfg.d_model)
        self.n_heads = int(model_cfg.n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_layers = int(model_cfg.n_layers)
        self.ffn_dim = int(model_cfg.ffn_dim)
        self.activation = str(model_cfg.activation)
        self.equivariant_x_mirror = bool(getattr(model_cfg, "equivariant_x_mirror", False))

        k, n, d, ffn = self.k_cap, self.n_cap, self.d_model, self.ffn_dim
        dt = self.obs_dtype
        if self.equivariant_x_mirror:
            self._dyn_mirror_sign: torch.Tensor | None = (
                build_dyn_x_mirror_sign(self.entity_dim)
                .view(1, 1, NUM_DYNAMIC_TOKENS, self.entity_dim)
                .to(device=device, dtype=dt)
            )
            self._pad_mirror_sign: torch.Tensor | None = (
                build_pad_x_mirror_sign(self.pad_dim)
                .view(1, 1, 1, self.pad_dim)
                .to(device=device, dtype=dt)
            )
            if self.is_factored:
                self._action_mirror_perm: torch.Tensor | None = torch.tensor(
                    FACTORED8_X_MIRROR_PERM, dtype=torch.long, device=device
                )
            else:
                self._action_mirror_perm = build_action90_x_mirror_perm().to(device=device)
            self._f8_mirror_perm: torch.Tensor | None = (
                self._action_mirror_perm if self.is_factored else None
            )
        else:
            self._dyn_mirror_sign = None
            self._pad_mirror_sign = None
            self._action_mirror_perm = None
            self._f8_mirror_perm = None

        if (not self.is_factored) and self.use_direct_controls:
            if action_table_90_gpu is not None:
                self._action_table_90_gpu: torch.Tensor | None = action_table_90_gpu
            else:
                from rl.eval.bots import ACTION_TABLE_90

                self._action_table_90_gpu = torch.from_numpy(ACTION_TABLE_90).to(
                    device=device, dtype=torch.float32
                )
        else:
            self._action_table_90_gpu = action_table_90_gpu

        # Stacked trunk weights (transposed [K, in, out] for torch.bmm)
        self.in_proj_wT = torch.zeros((k, self.entity_dim, d), dtype=dt, device=device)
        self.in_proj_b = torch.zeros((k, 1, 1, d), dtype=dt, device=device)
        self.dyn_type_emb = torch.zeros((k, 1, NUM_DYNAMIC_TOKENS, d), dtype=dt, device=device)

        self.pad_norm_q_w = torch.ones((k, 1, 1, d), dtype=dt, device=device)
        self.pad_q_wT = torch.zeros((k, d, d), dtype=dt, device=device)
        self.pad_kv_wT = torch.zeros((k, self.pad_dim, 2 * d), dtype=dt, device=device)
        self.pad_out_wT = torch.zeros((k, d, d), dtype=dt, device=device)

        self.blk_norm1_w: list[torch.Tensor] = [torch.ones((k, 1, 1, d), dtype=dt, device=device) for _ in range(self.n_layers)]
        self.blk_qkv_wT: list[torch.Tensor] = [torch.zeros((k, d, 3 * d), dtype=dt, device=device) for _ in range(self.n_layers)]
        self.blk_proj_wT: list[torch.Tensor] = [torch.zeros((k, d, d), dtype=dt, device=device) for _ in range(self.n_layers)]
        self.blk_norm2_w: list[torch.Tensor] = [torch.ones((k, 1, 1, d), dtype=dt, device=device) for _ in range(self.n_layers)]
        self.blk_fc1_wT: list[torch.Tensor] = [torch.zeros((k, d, ffn), dtype=dt, device=device) for _ in range(self.n_layers)]
        self.blk_fc2_wT: list[torch.Tensor] = [torch.zeros((k, ffn, d), dtype=dt, device=device) for _ in range(self.n_layers)]

        self.final_norm_w = torch.ones((k, 1, 1, d), dtype=dt, device=device)
        self.pool_proj_wT = torch.zeros((k, 4 * d, d), dtype=dt, device=device)
        self.pool_proj_b = torch.zeros((k, 1, d), dtype=dt, device=device)
        self.pool_norm_w = torch.ones((k, 1, d), dtype=dt, device=device)

        # Actor head weights kept in fp32 (matches FactoredActionHead / MaskedCategoricalHead)
        self.head_wT = torch.zeros((k, d, self.head_out_dim), dtype=torch.float32, device=device)
        self.head_b = torch.zeros((k, 1, self.head_out_dim), dtype=torch.float32, device=device)
        self.inv_temp_buf = torch.ones((k, 1, 1), dtype=torch.float32, device=device)

        self._type_ids = torch.tensor(DYNAMIC_TYPE_IDS, dtype=torch.long, device=device)

        # Static I/O buffers for 1-shot gather -> graph.replay() -> 1-shot scatter
        self.dyn_buf = torch.zeros((k, n, NUM_DYNAMIC_TOKENS, ENTITY_DIM), dtype=dt, device=device)
        self.pad_buf = torch.zeros((k, n, NUM_BOOST_PADS, PAD_FEATURE_DIM), dtype=dt, device=device)
        self.emask_buf = torch.ones((k, n, NUM_DYNAMIC_TOKENS), dtype=torch.uint8, device=device)
        self.amask_buf = torch.ones((k, n, NUM_ACTIONS), dtype=torch.uint8, device=device)
        self.act_buf = torch.zeros((k * n,), dtype=torch.int32, device=device)
        self.ctrl_buf = torch.zeros((k * n, 8), dtype=torch.float32, device=device)

        self.flat_src_idx = torch.zeros((k * n,), dtype=torch.long, device=device)
        self.packed_valid_pos = torch.empty((0,), dtype=torch.long, device=device)
        self.flat_dst_idx = torch.empty((0,), dtype=torch.long, device=device)
        self.n_active_opps = 0
        self.use_cuda_graph = bool(use_cuda_graph and device.type == "cuda" and infer_stream is not None)
        self.graph: torch.cuda.CUDAGraph | None = None

        if self.use_cuda_graph:
            self._capture_graph()

    @torch.no_grad()
    def forward_logits(
        self,
        dyn_kn: torch.Tensor,
        pad_kn: torch.Tensor,
        emask_kn: torch.Tensor,
        amask_kn: torch.Tensor,
    ) -> torch.Tensor:
        """Exact stacked forward matching EntityTxTrunk + FactoredActionHead * inv_temp ([K, N, 29] fp32)."""
        k, n = dyn_kn.shape[0], dyn_kn.shape[1]
        d = self.d_model
        h = self.n_heads
        dh = self.head_dim
        dt = self.obs_dtype
        kn = k * n

        dyn_in = dyn_kn[..., : self.entity_dim] if dyn_kn.shape[-1] > self.entity_dim else dyn_kn
        pad_in = pad_kn[..., : self.pad_dim] if pad_kn.shape[-1] > self.pad_dim else pad_kn
        mirror_mask: torch.Tensor | None = None
        if self.equivariant_x_mirror:
            assert self._dyn_mirror_sign is not None and self._pad_mirror_sign is not None
            ego_x = dyn_in[:, :, 0, 0]
            ball_x = dyn_in[:, :, 1, 0]
            near_center = ego_x.abs() < X_MIRROR_CENTERLINE_NORM
            mirror_mask = torch.where(near_center, ball_x < 0.0, ego_x < 0.0)
            m_f = mirror_mask.unsqueeze(-1).unsqueeze(-1)
            dyn_in = torch.where(m_f, dyn_in * self._dyn_mirror_sign, dyn_in)
            pad_in = torch.where(m_f, pad_in * self._pad_mirror_sign, pad_in)

        dyn_valid = emask_kn.bool()  # [K, N, 8]
        valid_f = dyn_valid.unsqueeze(-1).to(dt)

        x = torch.bmm(dyn_in.reshape(k, n * NUM_DYNAMIC_TOKENS, self.entity_dim), self.in_proj_wT).view(
            k, n, NUM_DYNAMIC_TOKENS, d
        )
        x = (x + self.in_proj_b + self.dyn_type_emb) * valid_f

        # 1) PadCrossAttention (8x34) using CUTLASS EFFICIENT_ATTENTION on CUDA
        q_in = _stacked_rms_norm(x, self.pad_norm_q_w)
        q = torch.bmm(q_in.reshape(k, n * NUM_DYNAMIC_TOKENS, d), self.pad_q_wT).view(kn, NUM_DYNAMIC_TOKENS, h, dh).transpose(1, 2)
        kv = torch.bmm(pad_in.reshape(k, n * NUM_BOOST_PADS, self.pad_dim), self.pad_kv_wT).view(kn, NUM_BOOST_PADS, 2, h, dh)
        kp, vp = kv.unbind(dim=2)
        kp = kp.transpose(1, 2)
        vp = vp.transpose(1, 2)
        p_attn = micro_scaled_dot_product_attention(q, kp, vp, None, prefer_efficient_fallback=True)
        p_attn = p_attn.transpose(1, 2).contiguous().view(k, n * NUM_DYNAMIC_TOKENS, d)
        x = (x + torch.bmm(p_attn, self.pad_out_wT).view(k, n, NUM_DYNAMIC_TOKENS, d)) * valid_f

        # 2) Self-attention + FFN blocks over 8 dynamic tokens
        key_valid_flat = dyn_valid.reshape(kn, NUM_DYNAMIC_TOKENS)
        act_fn = F.gelu if self.activation == "gelu" else F.silu

        for li in range(self.n_layers):
            h1 = _stacked_rms_norm(x, self.blk_norm1_w[li])
            qkv = torch.bmm(h1.reshape(k, n * NUM_DYNAMIC_TOKENS, d), self.blk_qkv_wT[li]).view(
                kn, NUM_DYNAMIC_TOKENS, 3, h, dh
            )
            qb, kb, vb = qkv.unbind(dim=2)
            qb = qb.transpose(1, 2)
            kb = kb.transpose(1, 2)
            vb = vb.transpose(1, 2)
            a_out = micro_scaled_dot_product_attention(qb, kb, vb, key_valid_flat)
            a_out = a_out.transpose(1, 2).contiguous().view(k, n * NUM_DYNAMIC_TOKENS, d)
            x = x + torch.bmm(a_out, self.blk_proj_wT[li]).view(k, n, NUM_DYNAMIC_TOKENS, d)

            h2 = _stacked_rms_norm(x, self.blk_norm2_w[li])
            ff = act_fn(torch.bmm(h2.reshape(k, n * NUM_DYNAMIC_TOKENS, d), self.blk_fc1_wT[li]))
            x = x + torch.bmm(ff, self.blk_fc2_wT[li]).view(k, n, NUM_DYNAMIC_TOKENS, d)

        # 3) Final norm + pooling + ActorHead (fp32) + per-policy temperature
        x = _stacked_rms_norm(x, self.final_norm_w)
        denom = valid_f.sum(dim=2).clamp_min(1.0)
        mean_pool = (x * valid_f).sum(dim=2) / denom
        pooled = torch.cat([x[:, :, 0], x[:, :, 1], x[:, :, 7], mean_pool], dim=-1)  # [K, N, 4D]
        feat = _stacked_rms_norm(act_fn(torch.bmm(pooled, self.pool_proj_wT) + self.pool_proj_b), self.pool_norm_w)

        raw = torch.bmm(feat.float(), self.head_wT) + self.head_b  # [K, N, head_out_dim] fp32
        if self.is_factored:
            has_boost = dyn_kn[:, :, 0, 18] > 0.0
            allow_jump = amask_kn[:, :, ACTION90_JUMP_PROBE_IDX] > 0
            neg_inf = torch.full((), NEG_INF_MASK_VALUE, dtype=torch.float32, device=raw.device)
            logits = torch.cat(
                [
                    raw[:, :, :24],
                    torch.where(allow_jump, raw[:, :, 24], neg_inf).unsqueeze(-1),
                    raw[:, :, 25:26],
                    torch.where(has_boost, raw[:, :, 26], neg_inf).unsqueeze(-1),
                    raw[:, :, 27:],
                ],
                dim=-1,
            )
        else:
            logits = raw.masked_fill(~(amask_kn > 0), NEG_INF_MASK_VALUE)
        if mirror_mask is not None:
            assert self._action_mirror_perm is not None
            mirrored_logits = logits.index_select(-1, self._action_mirror_perm)
            logits = torch.where(mirror_mask.unsqueeze(-1), mirrored_logits, logits)
        return logits * self.inv_temp_buf

    @torch.no_grad()
    def _body(self) -> None:
        logits = self.forward_logits(self.dyn_buf, self.pad_buf, self.emask_buf, self.amask_buf)
        kn = self.k_cap * self.n_cap
        if self.is_factored:
            act_m = factored_active_axis_mask(
                self.dyn_buf.view(kn, NUM_DYNAMIC_TOKENS, ENTITY_DIM),
                self.amask_buf.view(kn, NUM_ACTIONS),
            )
            _, ctrls, _ = sample_factored_gumbel_max(logits.view(kn, FACTORED_TOTAL_LOGITS), act_m)
            self.ctrl_buf.copy_(ctrls)
        else:
            acts, _ = sample_masked_gumbel_max(logits.view(kn, self.head_out_dim))
            if self.use_direct_controls:
                assert self._action_table_90_gpu is not None
                self.ctrl_buf.copy_(self._action_table_90_gpu.index_select(0, acts.long()))
            else:
                self.act_buf.copy_(acts)

    def _capture_graph(self) -> None:
        assert self.infer_stream is not None
        self.dyn_buf.zero_()
        self.pad_buf.zero_()
        self.emask_buf.fill_(1)
        self.amask_buf.fill_(1)
        with torch.cuda.stream(self.infer_stream):
            for _ in range(2):
                self._body()
        self.infer_stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.infer_stream):
            self._body()
        self.infer_stream.synchronize()

    @torch.no_grad()
    def load_opponents(self, ops: list[_UnifiedActiveOpponent]) -> None:
        """Copy active opponent weights & gather/scatter index tables into static buffers."""
        dt = self.obs_dtype
        k_act = len(ops)
        assert k_act <= self.k_cap
        self.n_active_opps = k_act

        src_list = [0] * (self.k_cap * self.n_cap)
        valid_pos: list[int] = []
        dst_list: list[int] = []

        for k_idx, opp in enumerate(ops):
            m = opp.slot.model
            if not self.use_direct_controls and getattr(m, "is_factored", False):
                raise ValueError(
                    f"Cannot bind factored8 opponent '{opp.entry.entry_id}' into discrete90 BMM cohort "
                    "(use_direct_controls=False)."
                )
            if bool(getattr(m, "is_factored", False)) != self.is_factored:
                raise ValueError(
                    f"Action space mismatch binding '{opp.entry.entry_id}' into BMM cohort "
                    f"(cohort is_factored={self.is_factored}, model is_factored={getattr(m, 'is_factored', False)})."
                )
            trunk = m.actor_trunk
            head = m.actor_head
            self.in_proj_wT[k_idx].copy_(trunk.in_proj.weight.to(device=self.device, dtype=dt).t())
            self.in_proj_b[k_idx, 0, 0].copy_(trunk.in_proj.bias.to(device=self.device, dtype=dt))
            self.dyn_type_emb[k_idx, 0].copy_(trunk.type_emb.weight.to(device=self.device, dtype=dt).index_select(0, self._type_ids))

            pca = trunk.pad_cross_attn
            self.pad_norm_q_w[k_idx, 0, 0].copy_(pca.norm_q.weight.to(device=self.device, dtype=dt))
            self.pad_q_wT[k_idx].copy_(pca.q_proj.weight.to(device=self.device, dtype=dt).t())
            self.pad_kv_wT[k_idx].copy_(pca.pad_kv.weight.to(device=self.device, dtype=dt).t())
            self.pad_out_wT[k_idx].copy_(pca.out_proj.weight.to(device=self.device, dtype=dt).t())

            for li, blk in enumerate(trunk.blocks):
                self.blk_norm1_w[li][k_idx, 0, 0].copy_(blk.norm1.weight.to(device=self.device, dtype=dt))
                self.blk_qkv_wT[li][k_idx].copy_(blk.qkv.weight.to(device=self.device, dtype=dt).t())
                self.blk_proj_wT[li][k_idx].copy_(blk.proj.weight.to(device=self.device, dtype=dt).t())
                self.blk_norm2_w[li][k_idx, 0, 0].copy_(blk.norm2.weight.to(device=self.device, dtype=dt))
                self.blk_fc1_wT[li][k_idx].copy_(blk.fc1.weight.to(device=self.device, dtype=dt).t())
                self.blk_fc2_wT[li][k_idx].copy_(blk.fc2.weight.to(device=self.device, dtype=dt).t())

            self.final_norm_w[k_idx, 0, 0].copy_(trunk.final_norm.weight.to(device=self.device, dtype=dt))
            self.pool_proj_wT[k_idx].copy_(trunk.pool_proj.weight.to(device=self.device, dtype=dt).t())
            self.pool_proj_b[k_idx, 0].copy_(trunk.pool_proj.bias.to(device=self.device, dtype=dt))
            self.pool_norm_w[k_idx, 0].copy_(trunk.pool_norm.weight.to(device=self.device, dtype=dt))

            self.head_wT[k_idx].copy_(head.logits.weight.to(device=self.device, dtype=torch.float32).t())
            self.head_b[k_idx, 0].copy_(head.logits.bias.to(device=self.device, dtype=torch.float32))
            self.inv_temp_buf[k_idx, 0, 0].fill_(1.0 / max(1e-3, float(opp.temperature)))

            idxs = opp.slot.opp_indices.tolist()
            base = k_idx * self.n_cap
            for j, global_p in enumerate(idxs):
                src_list[base + j] = global_p
                valid_pos.append(base + j)
                dst_list.append(global_p)

        self.flat_src_idx.copy_(torch.tensor(src_list, dtype=torch.long, device=self.device))
        self.packed_valid_pos = torch.tensor(valid_pos, dtype=torch.long, device=self.device)
        self.flat_dst_idx = torch.tensor(dst_list, dtype=torch.long, device=self.device)

    def invalidate_graph(self) -> None:
        """Drop captured BMM CUDA graph so subsequent empty_cache() cannot leave dangling pool refs."""
        self.graph = None

    @torch.no_grad()
    def execute(
        self,
        gpu_dyn: torch.Tensor,
        gpu_pad: torch.Tensor,
        gpu_emask8: torch.Tensor,
        gpu_amask: torch.Tensor,
        gpu_out: torch.Tensor,
    ) -> None:
        if self.n_active_opps <= 0 or self.flat_dst_idx.numel() == 0:
            return
        if self.graph is None and self.use_cuda_graph:
            self._capture_graph()
        kn = self.k_cap * self.n_cap
        self.dyn_buf.view(kn, NUM_DYNAMIC_TOKENS, ENTITY_DIM).copy_(gpu_dyn.index_select(0, self.flat_src_idx))
        self.pad_buf.view(kn, NUM_BOOST_PADS, PAD_FEATURE_DIM).copy_(gpu_pad.index_select(0, self.flat_src_idx))
        self.emask_buf.view(kn, NUM_DYNAMIC_TOKENS).copy_(gpu_emask8.index_select(0, self.flat_src_idx))
        self.amask_buf.view(kn, NUM_ACTIONS).copy_(gpu_amask.index_select(0, self.flat_src_idx))
        if self.graph is not None:
            self.graph.replay()
        else:
            self._body()
        if self.use_direct_controls:
            gpu_out.index_copy_(0, self.flat_dst_idx, self.ctrl_buf.index_select(0, self.packed_valid_pos))
        else:
            gpu_out.index_copy_(0, self.flat_dst_idx, self.act_buf.index_select(0, self.packed_valid_pos))


@dataclass
class _GroupActiveExternal:
    entry: ZooEntry
    bot_key: str
    bot: Any
    bot_name: str = ""
    temperature: float = 0.0
    # list of (arena_idx, local_player_idx_in_arena, flat_player_idx_in_group)
    assignments: list[tuple[int, int, int]] = field(default_factory=list)
    main_probe_indices: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))
    arena_idxs_dev: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))
    local_p_idxs_dev: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))
    flat_p_idxs_cpu: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))


class ArenaPolicyRouter:
    """Routes each SimGroup arena cleanly between Mirror Self-Play, Neural Zoo, and External Bots.

    Supports both uniform (`num_groups`, `arenas_per_group`, `team_size`) and heterogeneous
    multi-mode (`group_team_sizes=[1, 2, 3]`, `group_arenas=[256, 128, 96]`) SimGroup layouts.
    """

    def __init__(
        self,
        *,
        num_groups: int,
        arenas_per_group: int,
        team_size: int,
        mirror_fraction: float,
        max_active_opponents: int,
        device: torch.device,
        use_bf16: bool,
        use_cuda_graph: bool = True,
        use_direct_controls: bool = False,
        external_arena_fraction: float = 0.0,
        max_active_external: int = 2,
        seed_temperature: float = 1.0,
        historical_temperature: float = 1.0,
        exploiter_temperature: float | None = None,
        vram_cache_max_entries: int = 48,
        cache_device: str = "auto",
        group_team_sizes: list[int] | None = None,
        group_orange_team_sizes: list[int] | None = None,
        group_arenas: list[int] | None = None,
        repo_root: str | Path = ".",
        infer_stream: torch.cuda.Stream | None = None,
        seed: int = 20260905,
    ) -> None:
        self.group_team_sizes = (
            [int(ts) for ts in group_team_sizes]
            if group_team_sizes is not None
            else [int(team_size)] * int(num_groups)
        )
        self.num_groups = len(self.group_team_sizes)
        self.group_orange_team_sizes = (
            [int(ts) for ts in group_orange_team_sizes]
            if group_orange_team_sizes is not None
            else list(self.group_team_sizes)
        )
        if len(self.group_orange_team_sizes) != self.num_groups:
            raise ValueError(
                f"group_orange_team_sizes length ({len(self.group_orange_team_sizes)}) "
                f"!= group_team_sizes length ({self.num_groups})"
            )
        self.group_is_asymmetric = [
            nb != no for nb, no in zip(self.group_team_sizes, self.group_orange_team_sizes)
        ]
        self.group_arenas = (
            [int(a) for a in group_arenas]
            if group_arenas is not None
            else [int(arenas_per_group)] * self.num_groups
        )
        if len(self.group_arenas) != self.num_groups:
            raise ValueError(
                f"group_arenas length ({len(self.group_arenas)}) != group_team_sizes length ({self.num_groups})"
            )

        # Preserve backward-compatible scalar attributes (for uniform configs/tests)
        self.arenas_per_group = self.group_arenas[0]
        self.team_size = self.group_team_sizes[0]
        self.group_players_per_arena = [
            nb + no for nb, no in zip(self.group_team_sizes, self.group_orange_team_sizes)
        ]
        self.group_players = [a * ppa for a, ppa in zip(self.group_arenas, self.group_players_per_arena)]
        self.group_offsets: list[int] = []
        off = 0
        for pg in self.group_players:
            self.group_offsets.append(off)
            off += pg
        self.players_per_arena = self.group_players_per_arena[0]
        self.players_per_group = self.group_players[0]
        self.total_players = off

        self.mirror_fraction = max(0.0, min(1.0, float(mirror_fraction)))
        self.max_active_opponents = max(1, int(max_active_opponents))
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.use_bf16 = bool(use_bf16 and self.is_cuda)
        self.obs_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        self.use_cuda_graph = bool(use_cuda_graph and self.is_cuda and infer_stream is not None)
        self.use_direct_controls = bool(use_direct_controls)
        self.external_arena_fraction = max(0.0, min(1.0 - self.mirror_fraction, float(external_arena_fraction)))
        self.max_active_external = max(1, int(max_active_external))
        self.seed_temperature = max(1e-3, float(seed_temperature))
        self.historical_temperature = max(1e-3, float(historical_temperature))
        self.exploiter_temperature = (
            self.historical_temperature
            if exploiter_temperature is None
            else max(1e-3, float(exploiter_temperature))
        )
        self.vram_cache_max_entries = max(0, int(vram_cache_max_entries))

        cdev = str(cache_device).strip().lower()
        if cdev == "auto":
            self.cache_device = self.device
        elif cdev == "cuda" and self.is_cuda:
            self.cache_device = self.device
        else:
            self.cache_device = torch.device("cpu")

        self.repo_root = Path(repo_root).resolve()
        self.infer_stream = infer_stream
        self.rng = random.Random(seed)

        self.group_n_mirror = [
            0 if asym else max(0, min(a, int(round(a * self.mirror_fraction))))
            for a, asym in zip(self.group_arenas, self.group_is_asymmetric)
        ]
        self.group_n_zoo = [a - m for a, m in zip(self.group_arenas, self.group_n_mirror)]
        self.n_mirror_arenas = self.group_n_mirror[0]
        self.n_zoo_arenas = self.group_n_zoo[0]
        # Default per-slot capacity sized for full multi-mode selection so unified CUDA graphs
        # never reallocate or recapture as PFSP draws vary across modes.
        self._default_unified_slot_cap = sum(
            ((z + max(1, min(self.max_active_opponents, z)) - 1) // max(1, min(self.max_active_opponents, z)))
            * max(nb, no)
            for z, nb, no in zip(self.group_n_zoo, self.group_team_sizes, self.group_orange_team_sizes)
            if z > 0
        )

        from rl.eval.bots import ACTION_TABLE_90

        self._action_table_90_gpu = torch.from_numpy(ACTION_TABLE_90).to(
            device=self.device, dtype=torch.float32
        )
        self._external_runner = FastExternalRunner(
            device=self.device,
            repo_root=self.repo_root,
            infer_stream=self.infer_stream,
            use_bf16=self.use_bf16,
        )
        self._external_bot_cache: dict[str, Any] = self._external_runner._bot_cache
        self._weight_cache: OrderedDict[str, _CachedActorWeights] = OrderedDict()
        self._persistent_slots: dict[tuple[tuple[Any, ...], int], _GroupGraphSlot] = {}
        self._stacked_bmm_groups: dict[tuple[Any, ...], _StackedBmmOpponents] = {}
        self._active_bmm_groups: list[_StackedBmmOpponents] = []
        self._fallback_unified_opponents: list[_UnifiedActiveOpponent] = []

        # Observability counters (useful for benchmarks & tests)
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.graph_reuses: int = 0
        self.graph_captures: int = 0

        self.group_active_opponents: list[list[_GroupActiveOpponent]] = [[] for _ in range(self.num_groups)]
        self.unified_active_opponents: list[_UnifiedActiveOpponent] = []
        self.group_active_external: list[list[_GroupActiveExternal]] = [[] for _ in range(self.num_groups)]
        self.train_player_mask = torch.ones((self.total_players,), dtype=torch.bool, device=device)

    @property
    def active_opponents(self) -> list[_GroupActiveOpponent]:
        """Unique active neural opponent bindings (deduplicated by entry_id across groups)."""
        seen: set[str] = set()
        out: list[_GroupActiveOpponent] = []
        for g_ops in self.group_active_opponents:
            for op in g_ops:
                if op.entry.entry_id not in seen:
                    seen.add(op.entry.entry_id)
                    out.append(op)
        return out

    @property
    def active_external(self) -> list[_GroupActiveExternal]:
        """Unique active external opponent bindings (deduplicated by entry_id across groups)."""
        seen: set[str] = set()
        out: list[_GroupActiveExternal] = []
        for g_ops in self.group_active_external:
            for op in g_ops:
                if op.entry.entry_id not in seen:
                    seen.add(op.entry.entry_id)
                    out.append(op)
        return out

    @property
    def has_active_opponents(self) -> bool:
        return any(len(g_ops) > 0 for g_ops in self.group_active_opponents)

    @property
    def has_active_external(self) -> bool:
        return any(len(g_ops) > 0 for g_ops in self.group_active_external)

    @property
    def active_entry_ids(self) -> set[str]:
        ids = {op.entry.entry_id for g_ops in self.group_active_opponents for op in g_ops}
        ids.update(op.entry.entry_id for g_ops in self.group_active_external for op in g_ops)
        return ids

    def _entry_temperature(self, entry: ZooEntry) -> float:
        if entry.kind == "seed":
            return self.seed_temperature
        if entry.kind == "exploiter":
            return self.exploiter_temperature
        return self.historical_temperature

    def _get_external_bot(self, bot_key: str) -> Any:
        return self._external_runner.get_bot(bot_key)

    @torch.no_grad()
    def _get_cached_actor_weights(self, entry: ZooEntry) -> _CachedActorWeights:
        """Fetch actor-only tensors from VRAM/RAM cache, loading from disk only on cache miss."""
        eid = entry.entry_id
        if self.vram_cache_max_entries > 0 and eid in self._weight_cache:
            cached = self._weight_cache[eid]
            if not self.use_direct_controls and str(cached.model_cfg.action_space) == "factored8":
                raise ValueError(
                    f"Cannot load factored8 opponent '{eid}' when use_direct_controls=False "
                    "(discrete90 SimGroup). Enable use_direct_controls=True or use discrete90 Zoo opponents."
                )
            self._weight_cache.move_to_end(eid)
            self.cache_hits += 1
            return cached

        self.cache_misses += 1
        model, _, _ = load_checkpoint_bundle(
            entry.bundle_path, device=self.cache_device, load_train_state=False
        )
        if not self.use_direct_controls and getattr(model, "is_factored", False):
            del model
            raise ValueError(
                f"Cannot load factored8 opponent '{eid}' when use_direct_controls=False "
                "(discrete90 SimGroup). Enable use_direct_controls=True or use discrete90 Zoo opponents."
            )
        if self.use_bf16:
            model.actor_trunk = model.actor_trunk.to(dtype=torch.bfloat16)
        cached = _CachedActorWeights(
            model_cfg=model.cfg,
            arch_sig=_model_arch_sig(model.cfg),
            trunk_params=[p.detach().clone() for p in model.actor_trunk.parameters()],
            trunk_buffers=[b.detach().clone() for b in model.actor_trunk.buffers()],
            head_params=[p.detach().clone() for p in model.actor_head.parameters()],
            head_buffers=[b.detach().clone() for b in model.actor_head.buffers()],
        )
        del model

        if self.vram_cache_max_entries > 0:
            self._weight_cache[eid] = cached
            while len(self._weight_cache) > self.vram_cache_max_entries:
                self._weight_cache.popitem(last=False)
        return cached

    def _evict_pruned_cache_entries(self, zoo: PolicyZoo) -> None:
        live = zoo.entries
        stale = [eid for eid in self._weight_cache if eid not in live]
        for eid in stale:
            self._weight_cache.pop(eid, None)

    @staticmethod
    @torch.no_grad()
    def _copy_cached_into_model(cached: _CachedActorWeights, dst: ActorCriticEntityTx) -> None:
        for src_p, dst_p in zip(cached.trunk_params, dst.actor_trunk.parameters(), strict=True):
            dst_p.copy_(src_p.to(device=dst_p.device, dtype=dst_p.dtype, non_blocking=True))
        for src_b, dst_b in zip(cached.trunk_buffers, dst.actor_trunk.buffers(), strict=True):
            dst_b.copy_(src_b.to(device=dst_b.device, dtype=dst_b.dtype, non_blocking=True))
        for src_p, dst_p in zip(cached.head_params, dst.actor_head.parameters(), strict=True):
            dst_p.copy_(src_p.to(device=dst_p.device, dtype=dst_p.dtype, non_blocking=True))
        for src_b, dst_b in zip(cached.head_buffers, dst.actor_head.buffers(), strict=True):
            dst_b.copy_(src_b.to(device=dst_b.device, dtype=dst_b.dtype, non_blocking=True))

    def _build_train_mask_from_occupied(self, occupied_per_group: list[set[int]]) -> torch.Tensor:
        mask = torch.ones((self.total_players,), dtype=torch.bool, device=self.device)
        for g in range(self.num_groups):
            occ = occupied_per_group[g]
            if not occ:
                continue
            g_off = self.group_offsets[g]
            nb = self.group_team_sizes[g]
            asym = self.group_is_asymmetric[g]
            ppa = self.group_players_per_arena[g]
            for a in occ:
                a_off = g_off + a * ppa
                opp_is_orange = True if asym else (a % 2 == 0)
                if opp_is_orange:
                    mask[a_off + nb : a_off + ppa] = False
                else:
                    mask[a_off : a_off + nb] = False
        return mask

    def _is_bmm_eligible(self, cfg: ModelConfig) -> bool:
        act_space = str(cfg.action_space)
        if act_space == "factored8":
            return bool(self.use_direct_controls)
        if act_space == "discrete90":
            return int(cfg.num_actions) == NUM_ACTIONS
        return False

    @torch.no_grad()
    def _acquire_unified_slot(
        self,
        arch_slot_k: int,
        cached: _CachedActorWeights,
        global_idxs: list[int],
        temperature: float,
        *,
        capture_graph: bool = True,
    ) -> _GroupGraphSlot | None:
        """Reuse persistent captured CUDA-Graph slot in-place if arch & capacity match, else capture once."""
        if not global_idxs:
            return None
        if not self.use_direct_controls and str(cached.model_cfg.action_space) == "factored8":
            raise ValueError(
                "Cannot bind factored8 opponent into a unified slot when use_direct_controls=False "
                "(discrete90 SimGroup)."
            )
        n = len(global_idxs)
        inv_temp = 1.0 / max(1e-3, float(temperature))
        key = (cached.arch_sig, arch_slot_k)
        existing = self._persistent_slots.get(key)

        if existing is not None and existing.arch_sig == cached.arch_sig and existing.n_cap >= n:
            if not self.use_direct_controls and getattr(existing.model, "is_factored", False):
                raise ValueError(
                    "Cannot reuse factored8 opponent slot when use_direct_controls=False (discrete90 SimGroup)."
                )
            if self.is_cuda and self.infer_stream is not None:
                with torch.cuda.stream(self.infer_stream):
                    self._copy_cached_into_model(cached, existing.model)
                    existing.inv_temp_buf.fill_(inv_temp)
            else:
                self._copy_cached_into_model(cached, existing.model)
                existing.inv_temp_buf.fill_(inv_temp)
            existing.n_players = n
            existing.opp_indices = torch.tensor(global_idxs, dtype=torch.long, device=self.device)
            self.graph_reuses += 1
            return existing

        # Cold path: allocate slot model (actor-only inference) and capture compact CUDA graph once
        n_cap = max(n, self._default_unified_slot_cap, existing.n_cap if existing is not None else 0)
        model = ActorCriticEntityTx(cached.model_cfg).to(self.device)
        if not self.use_direct_controls and getattr(model, "is_factored", False):
            raise ValueError(
                "Cannot bind factored8 opponent model when use_direct_controls=False (discrete90 SimGroup)."
            )
        if self.use_bf16:
            model.actor_trunk = model.actor_trunk.to(dtype=torch.bfloat16)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self._copy_cached_into_model(cached, model)

        opp_idx_t = torch.tensor(global_idxs, dtype=torch.long, device=self.device)
        dyn_buf = torch.zeros((n_cap, NUM_DYNAMIC_TOKENS, ENTITY_DIM), dtype=self.obs_dtype, device=self.device)
        pad_buf = torch.zeros((n_cap, NUM_BOOST_PADS, PAD_FEATURE_DIM), dtype=self.obs_dtype, device=self.device)
        emask_buf = torch.ones((n_cap, NUM_DYNAMIC_TOKENS), dtype=torch.uint8, device=self.device)
        amask_buf = torch.ones((n_cap, NUM_ACTIONS), dtype=torch.uint8, device=self.device)
        inv_temp_buf = torch.tensor([inv_temp], dtype=torch.float32, device=self.device)
        act_buf = torch.zeros((n_cap,), dtype=torch.int32, device=self.device)
        ctrl_buf = torch.zeros((n_cap, 8), dtype=torch.float32, device=self.device)
        graph: torch.cuda.CUDAGraph | None = None
        is_fact = bool(getattr(model, "is_factored", False))
        table90 = self._action_table_90_gpu

        if capture_graph and self.use_cuda_graph and self.infer_stream is not None:
            def _body() -> None:
                logits = model.actor_logits(dyn_buf, emask_buf, amask_buf, pads=pad_buf) * inv_temp_buf
                if self.use_direct_controls:
                    if is_fact:
                        act_m = factored_active_axis_mask(dyn_buf, amask_buf)
                        _, ctrls, _ = sample_factored_gumbel_max(logits, act_m)
                        ctrl_buf.copy_(ctrls)
                    else:
                        acts, _ = sample_masked_gumbel_max(logits)
                        ctrl_buf.copy_(table90.index_select(0, acts.long()))
                else:
                    acts, _ = sample_masked_gumbel_max(logits)
                    act_buf.copy_(acts)

            with torch.cuda.stream(self.infer_stream):
                for _ in range(2):
                    _body()
            self.infer_stream.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.infer_stream):
                _body()
            self.infer_stream.synchronize()
            self.graph_captures += 1

        slot = _GroupGraphSlot(
            model=model,
            arch_sig=cached.arch_sig,
            n_players=n,
            n_cap=n_cap,
            opp_indices=opp_idx_t,
            dyn_buf=dyn_buf,
            pad_buf=pad_buf,
            emask_buf=emask_buf,
            amask_buf=amask_buf,
            inv_temp_buf=inv_temp_buf,
            act_buf=act_buf,
            ctrl_buf=ctrl_buf,
            graph=graph,
        )
        self._persistent_slots[key] = slot
        return slot

    def refresh_opponents(
        self,
        zoo: PolicyZoo,
        *,
        pfsp_mode: str = "hard",
        pfsp_power: float = 2.0,
        pfsp_target_winrate: float = 0.40,
        pfsp_sigma: float = 0.22,
        pfsp_floor: float = 0.03,
        min_seed_fraction: float = 0.0,
        min_exploiter_fraction: float = 0.0,
    ) -> int:
        """PFSP-sample mode-compatible active Zoo policies + optional capped real external bots.

        Deduplicates unique active neural policies across all SimGroups into a single unified
        CUDA-Graph slot per policy (e.g. 6 unified graphs instead of 12-18 per-group graphs!).
        """
        self._evict_pruned_cache_entries(zoo)
        if len(zoo) == 0 or all(z == 0 for z in self.group_n_zoo):
            self.group_active_opponents = [[] for _ in range(self.num_groups)]
            self.unified_active_opponents = []
            self._active_bmm_groups = []
            self._fallback_unified_opponents = []
            self.group_active_external = [[] for _ in range(self.num_groups)]
            self.train_player_mask = self._build_train_mask_from_occupied(
                [set() for _ in range(self.num_groups)]
            )
            return 0

        neural_kinds = {"historical", "seed", "exploiter", "milestone"}

        # Sample once per distinct opponent team_size (orange team size) so homogeneous groups share the same PFSP draw
        sampled_neural_by_ts: dict[int, list[ZooEntry]] = {}
        sampled_ext_by_ts: dict[int, list[ZooEntry]] = {}
        for ts in sorted(set(self.group_orange_team_sizes)):
            sampled_neural_by_ts[ts] = zoo.sample_pfsp(
                self.max_active_opponents,
                mode=pfsp_mode,
                power=pfsp_power,
                target_winrate=pfsp_target_winrate,
                sigma=pfsp_sigma,
                floor=pfsp_floor,
                kind_filter=neural_kinds,
                team_size=ts,
                min_seed_fraction=min_seed_fraction,
                min_exploiter_fraction=min_exploiter_fraction,
                rng=self.rng,
            )
            if self.external_arena_fraction > 0.0:
                sampled_ext_by_ts[ts] = zoo.sample_pfsp(
                    self.max_active_external,
                    mode=pfsp_mode,
                    power=pfsp_power,
                    target_winrate=pfsp_target_winrate,
                    sigma=pfsp_sigma,
                    floor=pfsp_floor,
                    kind_filter={"external"},
                    team_size=ts,
                    rng=self.rng,
                )
            else:
                sampled_ext_by_ts[ts] = []

        # Pre-fetch cached weights once per unique sampled entry across all groups
        cached_by_eid: dict[str, _CachedActorWeights] = {}
        entry_by_eid: dict[str, ZooEntry] = {}
        for entries in sampled_neural_by_ts.values():
            for e in entries:
                if e.entry_id not in cached_by_eid:
                    cached_by_eid[e.entry_id] = self._get_cached_actor_weights(e)
                    entry_by_eid[e.entry_id] = e

        new_group_ops: list[list[_GroupActiveOpponent]] = [[] for _ in range(self.num_groups)]
        new_group_ext: list[list[_GroupActiveExternal]] = [[] for _ in range(self.num_groups)]
        occupied_per_group: list[set[int]] = [set() for _ in range(self.num_groups)]
        unique_active_ids: set[str] = set()

        # Pass 1: assign arenas per group & accumulate global player indices per unique entry_id
        global_idxs_by_eid: dict[str, list[int]] = {}
        per_group_neural_records: list[list[tuple[ZooEntry, list[int], list[int]]]] = [
            [] for _ in range(self.num_groups)
        ]

        for g in range(self.num_groups):
            n_zoo = self.group_n_zoo[g]
            if n_zoo <= 0:
                continue
            nb = self.group_team_sizes[g]
            no = self.group_orange_team_sizes[g]
            asym = self.group_is_asymmetric[g]
            ppa = self.group_players_per_arena[g]
            g_off = self.group_offsets[g]
            n_mirror = self.group_n_mirror[g]
            neural_entries = sampled_neural_by_ts[no]
            ext_entries = [] if asym else sampled_ext_by_ts[no]

            n_ext_arenas = 0
            if ext_entries and self.external_arena_fraction > 0.0:
                n_ext_arenas = max(
                    len(ext_entries),
                    int(round(self.group_arenas[g] * self.external_arena_fraction)),
                )
                n_ext_arenas = min(n_ext_arenas, n_zoo)
            n_neural_arenas = (n_zoo - n_ext_arenas) if neural_entries else 0

            if neural_entries and n_neural_arenas > 0:
                k_act = len(neural_entries)
                per_slot_idxs: list[list[int]] = [[] for _ in range(k_act)]
                per_slot_probes: list[list[int]] = [[] for _ in range(k_act)]
                neural_start = n_mirror
                neural_end = neural_start + n_neural_arenas
                for idx_z, a in enumerate(range(neural_start, neural_end)):
                    occupied_per_group[g].add(a)
                    slot_k = idx_z % k_act
                    a_off = a * ppa
                    opp_is_orange = True if asym else (a % 2 == 0)
                    if opp_is_orange:
                        per_slot_idxs[slot_k].extend(range(a_off + nb, a_off + ppa))
                        per_slot_probes[slot_k].append(a_off)
                    else:
                        per_slot_idxs[slot_k].extend(range(a_off, a_off + nb))
                        per_slot_probes[slot_k].append(a_off + nb)

                for slot_k, entry in enumerate(neural_entries):
                    if not per_slot_idxs[slot_k]:
                        continue
                    local_idxs = per_slot_idxs[slot_k]
                    per_group_neural_records[g].append((entry, local_idxs, per_slot_probes[slot_k]))
                    global_idxs_by_eid.setdefault(entry.entry_id, []).extend(
                        g_off + li for li in local_idxs
                    )

            if ext_entries and n_ext_arenas > 0:
                k_ext = len(ext_entries)
                per_ext_assign: list[list[tuple[int, int, int]]] = [[] for _ in range(k_ext)]
                per_ext_probes: list[list[int]] = [[] for _ in range(k_ext)]
                ext_start = n_mirror + n_neural_arenas
                ext_end = ext_start + n_ext_arenas
                for idx_e, a in enumerate(range(ext_start, ext_end)):
                    occupied_per_group[g].add(a)
                    slot_k = idx_e % k_ext
                    a_off = a * ppa
                    opp_is_orange = True if asym else (a % 2 == 0)
                    if opp_is_orange:
                        for lp in range(nb, ppa):
                            per_ext_assign[slot_k].append((a, lp, a_off + lp))
                        per_ext_probes[slot_k].append(a_off)
                    else:
                        for lp in range(0, nb):
                            per_ext_assign[slot_k].append((a, lp, a_off + lp))
                        per_ext_probes[slot_k].append(a_off + nb)

                for slot_k, entry in enumerate(ext_entries):
                    if not per_ext_assign[slot_k]:
                        continue
                    bot_key = entry.bundle_path.replace("external://", "").strip().lower()
                    bot_name, bot_temp, _, _ = parse_external_spec(entry.bundle_path)
                    bot = self._get_external_bot(bot_name)
                    assigns = per_ext_assign[slot_k]
                    new_group_ext[g].append(
                        _GroupActiveExternal(
                            entry=entry,
                            bot_key=bot_key,
                            bot=bot,
                            bot_name=bot_name,
                            temperature=bot_temp,
                            assignments=assigns,
                            main_probe_indices=torch.tensor(
                                per_ext_probes[slot_k], dtype=torch.long, device="cpu"
                            ),
                            arena_idxs_dev=torch.tensor(
                                [a for (a, _, _) in assigns], dtype=torch.long, device=self.device
                            ),
                            local_p_idxs_dev=torch.tensor(
                                [lp for (_, lp, _) in assigns], dtype=torch.long, device=self.device
                            ),
                            flat_p_idxs_cpu=torch.tensor(
                                [fp for (_, _, fp) in assigns], dtype=torch.long, device="cpu"
                            ),
                        )
                    )
                    unique_active_ids.add(entry.entry_id)

        # Pass 2: acquire ONE persistent unified slot per unique neural policy.
        # Homogeneous factored8 policies are stacked into a single `torch.bmm` CUDA Graph
        # (`_StackedBmmOpponents`) so all K<=6 opponents run in 1 graph replay instead of K!
        eids_sorted = sorted(
            global_idxs_by_eid.keys(),
            key=lambda eid: (-len(global_idxs_by_eid[eid]), eid),
        )
        arch_counters: dict[tuple[Any, ...], int] = {}
        slot_by_eid: dict[str, _GroupGraphSlot] = {}
        new_unified_ops: list[_UnifiedActiveOpponent] = []
        bmm_ops_by_arch: dict[tuple[Any, ...], list[tuple[ModelConfig, _UnifiedActiveOpponent]]] = {}
        fallback_ops: list[_UnifiedActiveOpponent] = []
        for eid in eids_sorted:
            cached = cached_by_eid[eid]
            entry = entry_by_eid[eid]
            temp = self._entry_temperature(entry)
            arch_k = arch_counters.get(cached.arch_sig, 0)
            arch_counters[cached.arch_sig] = arch_k + 1
            bmm_elig = self._is_bmm_eligible(cached.model_cfg)
            slot = self._acquire_unified_slot(
                arch_k,
                cached,
                global_idxs_by_eid[eid],
                temp,
                capture_graph=not bmm_elig,
            )
            if slot is not None:
                slot_by_eid[eid] = slot
                u_opp = _UnifiedActiveOpponent(entry=entry, slot=slot, temperature=temp)
                new_unified_ops.append(u_opp)
                unique_active_ids.add(eid)
                if bmm_elig:
                    bmm_ops_by_arch.setdefault(cached.arch_sig, []).append((cached.model_cfg, u_opp))
                else:
                    fallback_ops.append(u_opp)

        active_bmm_groups: list[_StackedBmmOpponents] = []
        for arch_sig, cfg_ops in bmm_ops_by_arch.items():
            model_cfg = cfg_ops[0][0]
            ops_list = [o for _, o in cfg_ops]
            req_k = max(len(ops_list), self.max_active_opponents)
            req_n = max(max(o.slot.n_players for o in ops_list), self._default_unified_slot_cap)
            bmm_grp = self._stacked_bmm_groups.get(arch_sig)
            if bmm_grp is None or bmm_grp.k_cap < req_k or bmm_grp.n_cap < req_n:
                bmm_grp = _StackedBmmOpponents(
                    model_cfg=model_cfg,
                    arch_sig=arch_sig,
                    k_cap=req_k,
                    n_cap=req_n,
                    device=self.device,
                    obs_dtype=self.obs_dtype,
                    use_cuda_graph=self.use_cuda_graph,
                    infer_stream=self.infer_stream,
                    use_direct_controls=self.use_direct_controls,
                    action_table_90_gpu=self._action_table_90_gpu,
                )
                self._stacked_bmm_groups[arch_sig] = bmm_grp
                if bmm_grp.graph is not None:
                    self.graph_captures += 1
            else:
                if bmm_grp.graph is not None:
                    self.graph_reuses += 1
            if self.is_cuda and self.infer_stream is not None:
                with torch.cuda.stream(self.infer_stream):
                    bmm_grp.load_opponents(ops_list)
            else:
                bmm_grp.load_opponents(ops_list)
            active_bmm_groups.append(bmm_grp)

        for g in range(self.num_groups):
            for entry, local_idxs, probes in per_group_neural_records[g]:
                slot = slot_by_eid.get(entry.entry_id)
                if slot is None:
                    continue
                temp = self._entry_temperature(entry)
                new_group_ops[g].append(
                    _GroupActiveOpponent(
                        entry=entry,
                        slot=slot,
                        main_probe_indices=torch.tensor(probes, dtype=torch.long, device="cpu"),
                        temperature=temp,
                        local_opp_indices=torch.tensor(local_idxs, dtype=torch.long, device=self.device),
                    )
                )

        self.group_active_opponents = new_group_ops
        self.unified_active_opponents = new_unified_ops
        self._active_bmm_groups = active_bmm_groups
        self._fallback_unified_opponents = fallback_ops
        self.group_active_external = new_group_ext
        self.train_player_mask = self._build_train_mask_from_occupied(occupied_per_group)
        return len(unique_active_ids)

    def invalidate_graphs(self) -> None:
        """Release all captured Zoo CUDA graphs (BMM groups + fallback slots).

        Must be called before/after phases that call torch.cuda.empty_cache() (e.g. ExIt)
        so no captured graph replays against freed allocator memory (CUDA_ERROR_ILLEGAL_ADDRESS).
        Stacked BMM groups lazily recapture on their next execute() call.
        """
        if self.is_cuda and self.infer_stream is not None:
            self.infer_stream.synchronize()
        for bmm_grp in self._stacked_bmm_groups.values():
            bmm_grp.invalidate_graph()
        for slot in self._persistent_slots.values():
            slot.graph = None
        self._external_runner.reset_buffers()

    @torch.no_grad()
    def override_all_actions(
        self,
        gpu_dyn: torch.Tensor,
        gpu_pad: torch.Tensor,
        gpu_emask8: torch.Tensor,
        gpu_amask: torch.Tensor,
        gpu_actions: torch.Tensor,
    ) -> None:
        """Overwrite unified `gpu_actions` [P_total] in-place across all groups.

        Homogeneous discrete90 cohorts (partitioned by arch_sig including equivariant_x_mirror)
        execute via `_StackedBmmOpponents`; any non-BMM discrete fallback slots run per-slot.
        """
        if self.use_direct_controls:
            raise ValueError("override_all_actions() requires use_direct_controls=False")
        for bmm_grp in self._active_bmm_groups:
            bmm_grp.execute(gpu_dyn, gpu_pad, gpu_emask8, gpu_amask, gpu_actions)

        for opp in self._fallback_unified_opponents:
            gslot = opp.slot
            if getattr(gslot.model, "is_factored", False):
                raise ValueError(
                    f"Cannot execute factored8 opponent '{opp.entry.entry_id}' in discrete90 action mode "
                    "(use_direct_controls=False)."
                )
            idx = gslot.opp_indices
            n = gslot.n_players
            if gslot.graph is not None:
                gslot.dyn_buf[:n].copy_(gpu_dyn.index_select(0, idx))
                gslot.pad_buf[:n].copy_(gpu_pad.index_select(0, idx))
                gslot.emask_buf[:n].copy_(gpu_emask8.index_select(0, idx))
                gslot.amask_buf[:n].copy_(gpu_amask.index_select(0, idx))
                gslot.graph.replay()
                gpu_actions.index_copy_(0, idx, gslot.act_buf[:n])
            else:
                logits = (
                    gslot.model.actor_logits(
                        gpu_dyn.index_select(0, idx),
                        gpu_emask8.index_select(0, idx),
                        gpu_amask.index_select(0, idx),
                        pads=gpu_pad.index_select(0, idx),
                    )
                    * gslot.inv_temp_buf
                )
                acts, _ = sample_masked_gumbel_max(logits)
                gpu_actions.index_copy_(0, idx, acts)

    @torch.no_grad()
    def override_all_controls(
        self,
        gpu_dyn: torch.Tensor,
        gpu_pad: torch.Tensor,
        gpu_emask8: torch.Tensor,
        gpu_amask: torch.Tensor,
        gpu_controls: torch.Tensor,
    ) -> None:
        """Overwrite unified `gpu_controls` [P_total, 8] in-place across all groups.

        Homogeneous factored8 & discrete90 cohorts execute in batched `torch.bmm` CUDA Graphs;
        any remaining non-BMM slots run via per-slot fallback graphs.
        """
        if not self.use_direct_controls:
            raise ValueError("override_all_controls() requires use_direct_controls=True")
        for bmm_grp in self._active_bmm_groups:
            bmm_grp.execute(gpu_dyn, gpu_pad, gpu_emask8, gpu_amask, gpu_controls)

        for opp in self._fallback_unified_opponents:
            gslot = opp.slot
            idx = gslot.opp_indices
            n = gslot.n_players
            if gslot.graph is not None:
                gslot.dyn_buf[:n].copy_(gpu_dyn.index_select(0, idx))
                gslot.pad_buf[:n].copy_(gpu_pad.index_select(0, idx))
                gslot.emask_buf[:n].copy_(gpu_emask8.index_select(0, idx))
                gslot.amask_buf[:n].copy_(gpu_amask.index_select(0, idx))
                gslot.graph.replay()
                gpu_controls.index_copy_(0, idx, gslot.ctrl_buf[:n])
            else:
                sub_d = gpu_dyn.index_select(0, idx)
                sub_p = gpu_pad.index_select(0, idx)
                sub_em = gpu_emask8.index_select(0, idx)
                sub_am = gpu_amask.index_select(0, idx)
                logits = gslot.model.actor_logits(sub_d, sub_em, sub_am, pads=sub_p) * gslot.inv_temp_buf
                if getattr(gslot.model, "is_factored", False):
                    act_m = factored_active_axis_mask(sub_d, sub_am)
                    _, ctrls, _ = sample_factored_gumbel_max(logits, act_m)
                else:
                    acts, _ = sample_masked_gumbel_max(logits)
                    ctrls = self._action_table_90_gpu.index_select(0, acts.long())
                gpu_controls.index_copy_(0, idx, ctrls)

    @torch.no_grad()
    def override_group_actions(
        self,
        group_idx: int,
        gpu_entities: torch.Tensor,
        gpu_entity_mask: torch.Tensor,
        gpu_action_mask: torch.Tensor,
        gpu_actions: torch.Tensor,
    ) -> None:
        """Per-group fallback: overwrite `gpu_actions` [P_g] in-place (discrete90 mode)."""
        for opp in self.group_active_opponents[group_idx]:
            gslot = opp.slot
            if getattr(gslot.model, "is_factored", False):
                raise ValueError(
                    f"Cannot execute factored8 opponent '{opp.entry.entry_id}' in discrete90 action mode "
                    "(use_direct_controls=False)."
                )
            idx = opp.local_opp_indices if opp.local_opp_indices is not None else gslot.opp_indices
            sub_e = gpu_entities.index_select(0, idx)
            sub_em = gpu_entity_mask.index_select(0, idx)
            sub_am = gpu_action_mask.index_select(0, idx)
            logits = gslot.model.actor_logits(sub_e, sub_em, sub_am) * gslot.inv_temp_buf
            acts, _ = sample_masked_gumbel_max(logits)
            gpu_actions.index_copy_(0, idx, acts)

    @torch.no_grad()
    def override_group_controls(
        self,
        group_idx: int,
        gpu_entities: torch.Tensor,
        gpu_entity_mask: torch.Tensor,
        gpu_action_mask: torch.Tensor,
        gpu_controls: torch.Tensor,
    ) -> None:
        """Per-group fallback: overwrite `gpu_controls` [P_g, 8] in-place (direct controls)."""
        for opp in self.group_active_opponents[group_idx]:
            gslot = opp.slot
            idx = opp.local_opp_indices if opp.local_opp_indices is not None else gslot.opp_indices
            sub_e = gpu_entities.index_select(0, idx)
            sub_em = gpu_entity_mask.index_select(0, idx)
            sub_am = gpu_action_mask.index_select(0, idx)
            logits = gslot.model.actor_logits(sub_e, sub_em, sub_am) * gslot.inv_temp_buf
            if getattr(gslot.model, "is_factored", False):
                act_m = factored_active_axis_mask(sub_e, sub_am)
                _, ctrls, _ = sample_factored_gumbel_max(logits, act_m)
            else:
                acts, _ = sample_masked_gumbel_max(logits)
                ctrls = self._action_table_90_gpu.index_select(0, acts.long())
            gpu_controls.index_copy_(0, idx, ctrls)

    def capture_external_states(
        self,
        group_idx: int,
        sim_group: Any,
        cpu_action_mask: torch.Tensor,
    ) -> Any:
        """Zero-dict (~0.03ms) raw state snapshot for external-bot arenas while sim_group is synced."""
        return self._external_runner.capture_group(
            group_idx, sim_group, self.group_active_external[group_idx], cpu_action_mask
        )

    @torch.no_grad()
    def launch_all_external_overrides(
        self,
        captures: list[Any],
        *,
        use_direct_controls: bool,
    ) -> Any:
        """Launch ONE fused non-blocking BF16 GPU pass across all groups on a dedicated stream."""
        return self._external_runner.launch_all_groups(
            captures, use_direct_controls=use_direct_controls
        )

    def sync_and_apply_all_external_overrides(
        self,
        pending: Any,
        cpu_buffers: list[Any],
    ) -> None:
        """Sync ONE event (after `unified_slot.sync_actions`) and scatter into all group CPU buffers."""
        self._external_runner.sync_and_apply_all(pending, cpu_buffers)

    @torch.no_grad()
    def infer_external_overrides(
        self,
        captured: Any,
        *,
        use_direct_controls: bool,
    ) -> list[tuple[list[int] | torch.Tensor, np.ndarray, np.ndarray]]:
        """Run GPU-batched external bot forward passes (all tiers of each bot in 1 batch)."""
        return self._external_runner.infer_group(
            captured, use_direct_controls=use_direct_controls
        )

    @staticmethod
    def apply_external_overrides(
        overrides: list[tuple[list[int] | torch.Tensor, np.ndarray, np.ndarray]],
        cpu_buf: Any,
        *,
        use_direct_controls: bool,
    ) -> None:
        """Overwrite external bot player slots in CPU buffer right before step_second_half_async."""
        if not overrides:
            return
        for flat_ps, idxs, ctrls in overrides:
            if use_direct_controls:
                cpu_buf.controls[flat_ps] = torch.from_numpy(ctrls)
            else:
                cpu_buf.actions[flat_ps] = torch.from_numpy(idxs)

    def record_step_goals(
        self,
        group_idx: int,
        cpu_rewards: torch.Tensor,
        cpu_terminals: torch.Tensor,
        zoo: PolicyZoo,
        group_setter_modes: list[torch.Tensor] | None = None,
    ) -> tuple[int, int]:
        """Track Main Agent goals for/against each active Zoo & External opponent.

        Passes `team_size=self.group_team_sizes[group_idx]` for mode-isolated PFSP tracking.
        When `group_setter_modes` is provided (uint8 [num_arenas] per group where
        0 = SETTER_KICKOFF, 1 = SETTER_PROCEDURAL, 2 = SETTER_SNAPSHOT), attributes each
        goal to kickoff vs open-play (`is_kickoff=(int(sm[a]) == 0)`).
        """
        # Fast early-out: >97% of steps have zero goals scored -> skip all per-opponent slices!
        if not bool((cpu_terminals.numpy() == TERMINAL_NORMAL).any()):
            return 0, 0
        ts = self.group_team_sizes[group_idx]
        ppa = self.group_players_per_arena[group_idx]
        sm: torch.Tensor | None = None
        if group_setter_modes is not None:
            if isinstance(group_setter_modes, torch.Tensor):
                sm = group_setter_modes
            elif group_idx < len(group_setter_modes):
                sm = group_setter_modes[group_idx]

        goals_for = 0
        goals_against = 0
        for opp in (*self.group_active_opponents[group_idx], *self.group_active_external[group_idx]):
            probes = opp.main_probe_indices
            if probes.numel() == 0:
                continue
            terms = cpu_terminals.index_select(0, probes)
            scored_mask = terms == TERMINAL_NORMAL
            if not bool(scored_mask.any().item()):
                continue
            scored_probes = probes[scored_mask]
            r_sparse = cpu_rewards.index_select(0, scored_probes)[:, 0]
            for probe_idx, val in zip(scored_probes.tolist(), r_sparse.tolist()):
                is_ko: bool | None = None
                if sm is not None:
                    arena_idx = int(probe_idx) // ppa
                    if arena_idx < int(sm.numel()):
                        is_ko = int(sm[arena_idx].item()) == 0
                if val > 0.0:
                    zoo.record_goal_event(
                        opp.entry.entry_id,
                        main_scored=True,
                        team_size=ts,
                        is_kickoff=is_ko,
                    )
                    goals_for += 1
                elif val < 0.0:
                    zoo.record_goal_event(
                        opp.entry.entry_id,
                        main_scored=False,
                        team_size=ts,
                        is_kickoff=is_ko,
                    )
                    goals_against += 1
        return goals_for, goals_against
