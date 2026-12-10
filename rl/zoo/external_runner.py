"""GPU-vectorized runner for live external RLBot opponents in `ArenaPolicyRouter`.

Replaces the legacy per-arena `sim_group.get_arena_state(a)` Python dict loop with:
  1. Single GIL-released Rust call `SimGroup.fill_raw_states(...)` into persistent pinned
     `RawStateBuffers` (captures live RocketSim physics + exact `cs.prev_controls()`),
     copying ONLY the unique external arenas to GPU (`~8x` less H2D bandwidth).
  2. Pure-functional MLP execution (`F.linear` / `F.layer_norm` / `F.leaky_relu`, ZERO
     `nn.Module.__call__`) so `FastExternalRunner` is 100% immune to `torch.fx._symbolic_trace`
     monkey-patching when `async_learner=True` runs `torch.compile` on a background thread.
  3. ONE cached GPU weight set per base bot (`chronos`, `london`, `element`) shared across ALL
     active temperature tiers (`chronos@t1.75`, `t1.35`, `t0.70`, `t0.58`, `t0.45`, `t0.15`) AND
     ALL SimGroups (`1v1 + 2v2 + 3v3`), executed in **ONE SINGLE BF16 batched forward pass** on
     a dedicated CUDA stream (`ext_stream`) overlapped with `unified_slot.launch_infer()` +
     `step_first_half_async()`, with ONE non-blocking D2H copy synced after `sync_actions()`.

Note: `Ripple` (1468 Elo) is permanently held-out per AGENTS.md and strictly rejected here.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl.zoo.pool import parse_external_spec


@dataclass
class _FastExternalCapture:
    """Lightweight handle captured while `sim_group` is synced (before `step_first_half_async`)."""

    group_idx: int
    raw_buf: Any
    active_externals: list[Any]
    # Fallback legacy dict capture only when a mock SimGroup lacks `fill_raw_states`
    legacy_captured: list[tuple[Any, float, list[int], list[dict[str, Any]], list[int], torch.Tensor]] | None = None


@dataclass
class _FunctionalMLPLayer:
    """Thread-safe weight tuple extracted from `nn.Linear` + optional `nn.LayerNorm` + activation."""

    weight: torch.Tensor
    bias: torch.Tensor | None
    ln_weight: torch.Tensor | None = None
    ln_bias: torch.Tensor | None = None
    ln_eps: float = 1e-5
    act_kind: str | None = None
    negative_slope: float = 0.01


def _extract_sequential_mlp(
    *modules: nn.Sequential,
    dtype: torch.dtype,
    device: torch.device,
) -> list[_FunctionalMLPLayer]:
    """Extract Linear(+LayerNorm+Activation) weights into plain tensors (zero `nn.Module.__call__`)."""
    flat: list[nn.Module] = []
    for seq in modules:
        flat.extend(list(seq.children()))
    layers: list[_FunctionalMLPLayer] = []
    i = 0
    while i < len(flat):
        m = flat[i]
        if not isinstance(m, nn.Linear):
            raise TypeError(f"Expected nn.Linear at index {i}, got {type(m).__name__}")
        w = m.weight.detach().to(device=device, dtype=dtype).contiguous()
        b = m.bias.detach().to(device=device, dtype=dtype).contiguous() if m.bias is not None else None
        ln_w = ln_b = None
        ln_eps = 1e-5
        act_kind: str | None = None
        neg_slope = 0.01
        i += 1
        if i < len(flat) and isinstance(flat[i], nn.LayerNorm):
            ln = flat[i]
            ln_w = ln.weight.detach().to(device=device, dtype=dtype).contiguous() if ln.weight is not None else None
            ln_b = ln.bias.detach().to(device=device, dtype=dtype).contiguous() if ln.bias is not None else None
            ln_eps = float(ln.eps)
            i += 1
        if i < len(flat):
            act_m = flat[i]
            if isinstance(act_m, nn.ReLU):
                act_kind = "relu"
                i += 1
            elif isinstance(act_m, nn.LeakyReLU):
                act_kind = "leaky_relu"
                neg_slope = float(act_m.negative_slope)
                i += 1
            elif isinstance(act_m, nn.SiLU):
                act_kind = "silu"
                i += 1
            elif isinstance(act_m, nn.GELU):
                act_kind = "gelu"
                i += 1
            elif isinstance(act_m, nn.Tanh):
                act_kind = "tanh"
                i += 1
        layers.append(_FunctionalMLPLayer(w, b, ln_w, ln_b, ln_eps, act_kind, neg_slope))
    return layers


def _run_functional_mlp(x: torch.Tensor, layers: list[_FunctionalMLPLayer]) -> torch.Tensor:
    """Pure functional MLP forward pass (100% thread-safe against `torch.fx` global patches)."""
    h = x.to(dtype=layers[0].weight.dtype)
    for lyr in layers:
        h = F.linear(h, lyr.weight, lyr.bias)
        if lyr.ln_weight is not None or lyr.ln_bias is not None:
            h = F.layer_norm(h, (h.shape[-1],), lyr.ln_weight, lyr.ln_bias, lyr.ln_eps)
        if lyr.act_kind == "relu":
            h = F.relu(h)
        elif lyr.act_kind == "leaky_relu":
            h = F.leaky_relu(h, negative_slope=lyr.negative_slope)
        elif lyr.act_kind == "silu":
            h = F.silu(h)
        elif lyr.act_kind == "gelu":
            h = F.gelu(h)
        elif lyr.act_kind == "tanh":
            h = torch.tanh(h)
    return h.float()


def _sample_unmasked_logits90_per_temp(
    logits: torch.Tensor,
    temps: torch.Tensor,
) -> torch.Tensor:
    """Sample native `DefaultAction(90)` indices `[B]` with heterogeneous per-sample temperatures.

    - Samples with `temp <= 0.0` take exact deterministic `argmax(dim=-1)`.
    - Samples with `temp > 0.0` draw from `softmax(logits / temp)` via Gumbel-max (branchless,
      100% non-blocking on CUDA with zero GPU->CPU sync).
    """
    greedy_idx = logits.argmax(dim=-1)
    is_stoch = temps > 0.0
    safe_t = torch.where(is_stoch, temps.clamp_min(1e-4), torch.ones_like(temps)).unsqueeze(-1)
    scaled = logits.float() / safe_t
    u = torch.empty_like(scaled).uniform_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    stoch_idx = (scaled + gumbel).argmax(dim=-1)
    return torch.where(is_stoch, stoch_idx, greedy_idx)


@dataclass
class _ChronosGroupPlan:
    """Precomputed CPU slice indices for one SimGroup inside a fused multi-group Chronos batch."""

    group_idx: int
    raw_buf: Any
    u_cpu: torch.Tensor              # [A_g] unique external arena indices in this group
    cars_flat_idx_cpu: torch.Tensor  # [B_g * 6] flat indices into `rb.cars.reshape(-1, 32)`
    a_start: int
    a_end: int
    b_start: int
    b_end: int
    fp_cpu: torch.Tensor             # [B_g] flat player indices in cpu_buffers[group_idx]


@dataclass
class _ChronosBatchPlan:
    """Per-iteration static staging plan reused across all 100 ticks of an iteration (zero allocs!)."""

    key: tuple[Any, ...]
    groups: list[_ChronosGroupPlan]
    total_arenas: int
    total_players: int
    pin_ball: torch.Tensor           # [A_tot, 9] pinned float32
    pin_cars_flat: torch.Tensor      # [B_tot * 6, 32] pinned float32
    pin_pads: torch.Tensor           # [A_tot, 34, 2] pinned float32
    a_idx_all_dev: torch.Tensor      # [B_tot] long on device
    slot_valid_all_dev: torch.Tensor # [B_tot, 6] float32 on device
    t_all_dev: torch.Tensor          # [B_tot] float32 on device
    cmn_to_canon_dev: torch.Tensor   # [34] long on device
    group_slices: list[tuple[int, torch.Tensor, int, int]]


@dataclass
class _PendingExtBatch:
    """Deferred non-blocking D2H handle synced once after `unified_slot.sync_actions()`."""

    group_slices: list[tuple[int, torch.Tensor, int, int]]  # (group_idx, flat_ps_cpu, start, end)
    pinned_idxs: torch.Tensor
    done_event: torch.cuda.Event | None
    use_direct_controls: bool
    extra_per_group: list[list[tuple[list[int] | torch.Tensor, np.ndarray, np.ndarray]]]


class FastExternalRunner:
    """Zero-dict, thread-safe, single-pass GPU-batched executor for external League opponents."""

    def __init__(
        self,
        *,
        device: torch.device,
        repo_root: str | Path = ".",
        infer_stream: torch.cuda.Stream | None = None,
        use_bf16: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.use_bf16 = bool(use_bf16 and self.is_cuda)
        self.mlp_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        self.repo_root = Path(repo_root).resolve()
        # Dedicated CUDA stream lets Chronos GPU MLP overlap in parallel with unified_slot.launch_infer!
        self.ext_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=self.device) if self.is_cuda else None
        )
        self.infer_stream = infer_stream if self.is_cuda else None

        self._bot_cache: dict[str, Any] = {}
        self._mlp_cache: dict[str, list[_FunctionalMLPLayer]] = {}
        self._raw_bufs: dict[tuple[int, int], Any] = {}
        self._action90_mirror_x: torch.Tensor | None = None
        self._action_table_90_np: np.ndarray | None = None
        self._pinned_out_buf: torch.Tensor | None = None
        self._chronos_plan: _ChronosBatchPlan | None = None

    def _ensure_tables(self) -> tuple[torch.Tensor, np.ndarray]:
        if self._action90_mirror_x is None or self._action_table_90_np is None:
            from rl.eval.bots import ACTION90_MIRROR_X_T, ACTION_TABLE_90

            self._action90_mirror_x = ACTION90_MIRROR_X_T.to(self.device)
            self._action_table_90_np = np.asarray(ACTION_TABLE_90, dtype=np.float32)
        return self._action90_mirror_x, self._action_table_90_np

    def reset_buffers(self) -> None:
        """Clear cached per-group `RawStateBuffers` (e.g. if SimGroups are recreated)."""
        if self.ext_stream is not None:
            self.ext_stream.synchronize()
        self._raw_bufs.clear()
        self._chronos_plan = None

    def get_bot(self, spec_or_name: str) -> Any:
        """Load & cache ONE shared model instance + functional weight tuple per base external bot."""
        from rl.eval.bots import ChronosBot, ElementBot, LondonBot, NectoBot, NextoBot

        base_name, _, _, _ = parse_external_spec(spec_or_name)
        cached = self._bot_cache.get(base_name)
        if cached is not None:
            return cached
        tp = self.repo_root / "third_party_bots"
        if base_name == "chronos":
            bot: Any = ChronosBot(tp / "chronos", device=self.device)
            self._mlp_cache["chronos"] = _extract_sequential_mlp(
                bot.shared_head, bot.policy, dtype=self.mlp_dtype, device=self.device
            )
        elif base_name == "london":
            bot = LondonBot(tp / "redd", device=self.device)
            self._mlp_cache["london"] = _extract_sequential_mlp(
                bot.shared_head, bot.policy, dtype=self.mlp_dtype, device=self.device
            )
        elif base_name == "element":
            bot = ElementBot(tp / "element" / "model.p", device=self.device)
        elif base_name == "nexto":
            bot = NextoBot(tp / "nexto" / "nexto-model.pt", device="cpu")
        elif base_name == "necto":
            bot = NectoBot(tp / "necto" / "necto-model.pt", device="cpu")
        else:
            raise ValueError(f"Unsupported external bot {base_name!r}")
        self._bot_cache[base_name] = bot
        return bot

    def _get_raw_buf(self, group_idx: int, sim_group: Any) -> Any:
        if not hasattr(sim_group, "fill_raw_states"):
            return None
        from rl.distill.fast_obs import RawStateBuffers

        key = (int(group_idx), id(sim_group))
        rb = self._raw_bufs.get(key)
        if (
            rb is None
            or rb.num_arenas != int(sim_group.num_arenas)
            or rb.p_per_arena != int(sim_group.players_per_arena)
        ):
            rb = RawStateBuffers(sim_group, pin_memory=self.is_cuda)
            self._raw_bufs[key] = rb
        return rb

    def _slice_raw_to_device(
        self, rb: Any, active_externals: list[Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
        """Transfer ONLY the unique external arenas to GPU (`~8x` less PCIe traffic than full SimGroup)."""
        uniq_arenas = sorted({a for ext in active_externals for (a, _, _) in ext.assignments})
        a_map = {a: idx for idx, a in enumerate(uniq_arenas)}
        u_cpu = torch.tensor(uniq_arenas, dtype=torch.long)

        b = rb.ball.index_select(0, u_cpu).to(device=self.device, non_blocking=True)
        c = rb.cars.index_select(0, u_cpu).to(device=self.device, non_blocking=True)
        p_can = rb.pads_canon.index_select(0, u_cpu).to(device=self.device, non_blocking=True)
        pm = rb._cmn_to_canon_dev.get(self.device)
        if pm is None:
            pm = rb.cmn_to_canon.to(device=self.device)
            rb._cmn_to_canon_dev[self.device] = pm
        p_cmn = p_can.index_select(1, pm)

        remapped: dict[int, torch.Tensor] = {}
        for ext in active_externals:
            remapped[id(ext)] = torch.tensor(
                [a_map[a] for (a, _, _) in ext.assignments], dtype=torch.long, device=self.device
            )
        return b, c, p_cmn, remapped

    def capture_group(
        self,
        group_idx: int,
        sim_group: Any,
        active_externals: list[Any],
        cpu_action_mask: torch.Tensor,
    ) -> _FastExternalCapture | None:
        """Capture all active external-arena states in ONE GIL-released Rust call while synced."""
        if not active_externals:
            return None
        non_empty = [ext for ext in active_externals if ext.assignments]
        if not non_empty:
            return None

        rb = self._get_raw_buf(group_idx, sim_group)
        if rb is not None and rb.supported:
            rb.capture(sim_group)
            return _FastExternalCapture(
                group_idx=group_idx,
                raw_buf=rb,
                active_externals=non_empty,
            )

        legacy = []
        for ext in non_empty:
            states = [sim_group.get_arena_state(a) for (a, _, _) in ext.assignments]
            local_ps = [lp for (_, lp, _) in ext.assignments]
            flat_ps = [fp for (_, _, fp) in ext.assignments]
            amasks = cpu_action_mask[flat_ps].clone()
            legacy.append((ext.bot, float(ext.temperature), flat_ps, states, local_ps, amasks))
        return _FastExternalCapture(
            group_idx=group_idx,
            raw_buf=None,
            active_externals=non_empty,
            legacy_captured=legacy,
        )

    @torch.no_grad()
    def _forward_logits90(
        self,
        bot_name: str,
        bot: Any,
        ball: torch.Tensor,
        cars: torch.Tensor,
        pads_cmn: torch.Tensor,
        a_idx: torch.Tensor,
        p_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Compute unmasked world-frame `[B, 90]` fp32 logits (functional MLP, zero `nn.Module.__call__`)."""
        from rl.distill.fast_obs import (
            build_chronos_obs_batch,
            build_london_obs_batch,
            build_nexto_obs_batch,
        )

        mirror_x_t, _ = self._ensure_tables()
        if bot_name == "chronos":
            x, mirror_x = build_chronos_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
            logits = _run_functional_mlp(x, self._mlp_cache["chronos"])
            return torch.where(
                mirror_x.unsqueeze(-1),
                logits.index_select(1, mirror_x_t),
                logits,
            )
        if bot_name == "london":
            x = build_london_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
            return _run_functional_mlp(x, self._mlp_cache["london"])
        if bot_name == "nexto":
            q, kv, m = build_nexto_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
            bdev = bot.device
            out, _ = bot.actor((q.to(bdev), kv.to(bdev), m.to(bdev)))
            return out.reshape(a_idx.shape[0], 90).float().to(self.device)
        raise ValueError(f"_forward_logits90 called on factored external bot {bot_name!r}")

    @torch.no_grad()
    def infer_logits_for_assignments(
        self,
        sim_group: Any,
        bot_name: str,
        assignments: list[tuple[int, int, int]],
        *,
        group_idx: int = 0,
    ) -> torch.Tensor:
        """Diagnostic/test helper: return exact unmasked `[B, 90]` fp32 logits from live `sim_group`."""
        base_name, _, _, _ = parse_external_spec(bot_name)
        bot = self.get_bot(base_name)
        rb = self._get_raw_buf(group_idx, sim_group)
        if rb is None or not rb.supported:
            raise RuntimeError("SimGroup does not support fill_raw_states")
        rb.capture(sim_group)
        ball, cars, pads_cmn = rb.to_device(self.device)
        a_idx = torch.tensor([a for (a, _, _) in assignments], dtype=torch.long, device=self.device)
        p_idx = torch.tensor([lp for (_, lp, _) in assignments], dtype=torch.long, device=self.device)
        return self._forward_logits90(base_name, bot, ball, cars, pads_cmn, a_idx, p_idx)

    def _get_or_build_chronos_plan(
        self,
        chr_items: list[tuple[int, Any, list[Any]]],
    ) -> _ChronosBatchPlan:
        """Build static CPU/GPU staging plan ONCE per iteration (hits cache 99/100 ticks)."""
        from rl.distill.fast_obs import _build_chronos_slot_table

        key = tuple(
            (
                g_idx,
                id(rb),
                tuple(
                    (id(e), tuple(e.assignments), float(e.temperature))
                    for e in exts
                ),
            )
            for g_idx, rb, exts in chr_items
        )
        if self._chronos_plan is not None and self._chronos_plan.key == key:
            return self._chronos_plan

        cpu_dev = torch.device("cpu")
        groups: list[_ChronosGroupPlan] = []
        a_idx_parts: list[torch.Tensor] = []
        sv_parts: list[torch.Tensor] = []
        t_parts: list[torch.Tensor] = []
        group_slices: list[tuple[int, torch.Tensor, int, int]] = []
        a_cursor = 0
        b_cursor = 0
        cmn_ref = chr_items[0][1].cmn_to_canon

        for g_idx, rb, exts in chr_items:
            uniq_arenas = sorted({a for e in exts for (a, _, _) in e.assignments})
            a_map = {a: idx for idx, a in enumerate(uniq_arenas)}
            u_cpu = torch.tensor(uniq_arenas, dtype=torch.long)
            slot_idx_tbl, slot_valid_tbl = _build_chronos_slot_table(rb.team_size, cpu_dev)
            p_per = int(rb.p_per_arena)

            flat_a_list: list[int] = []
            local_p_list: list[int] = []
            flat_p_list: list[int] = []
            remapped_a_list: list[int] = []
            temp_list: list[float] = []
            for e in exts:
                t_val = float(e.temperature)
                for a, lp, fp in e.assignments:
                    flat_a_list.append(int(a))
                    local_p_list.append(int(lp))
                    flat_p_list.append(int(fp))
                    remapped_a_list.append(a_cursor + a_map[a])
                    temp_list.append(t_val)

            a_t = torch.tensor(flat_a_list, dtype=torch.long)
            lp_t = torch.tensor(local_p_list, dtype=torch.long)
            fp_cpu = torch.tensor(flat_p_list, dtype=torch.long)
            slot_lps = slot_idx_tbl[lp_t]               # [B_g, 6]
            slot_valid = slot_valid_tbl[lp_t].float()   # [B_g, 6]
            cars_flat_idx_cpu = (a_t.unsqueeze(-1) * p_per + slot_lps).reshape(-1).contiguous()

            na = len(uniq_arenas)
            nb = len(flat_a_list)
            groups.append(
                _ChronosGroupPlan(
                    group_idx=g_idx,
                    raw_buf=rb,
                    u_cpu=u_cpu,
                    cars_flat_idx_cpu=cars_flat_idx_cpu,
                    a_start=a_cursor,
                    a_end=a_cursor + na,
                    b_start=b_cursor,
                    b_end=b_cursor + nb,
                    fp_cpu=fp_cpu,
                )
            )
            a_idx_parts.append(torch.tensor(remapped_a_list, dtype=torch.long))
            sv_parts.append(slot_valid)
            t_parts.append(torch.tensor(temp_list, dtype=torch.float32))
            group_slices.append((g_idx, fp_cpu, b_cursor, b_cursor + nb))
            a_cursor += na
            b_cursor += nb

        pin = self.is_cuda
        plan = _ChronosBatchPlan(
            key=key,
            groups=groups,
            total_arenas=a_cursor,
            total_players=b_cursor,
            pin_ball=torch.empty((a_cursor, 9), dtype=torch.float32, pin_memory=pin),
            pin_cars_flat=torch.empty((b_cursor * 6, 32), dtype=torch.float32, pin_memory=pin),
            pin_pads=torch.empty((a_cursor, 34, 2), dtype=torch.float32, pin_memory=pin),
            a_idx_all_dev=torch.cat(a_idx_parts, dim=0).to(self.device),
            slot_valid_all_dev=torch.cat(sv_parts, dim=0).to(self.device),
            t_all_dev=torch.cat(t_parts, dim=0).to(self.device),
            cmn_to_canon_dev=cmn_ref.to(self.device),
            group_slices=group_slices,
        )
        self._chronos_plan = plan
        return plan

    @torch.no_grad()
    def launch_all_groups(
        self,
        captures: list[_FastExternalCapture | None],
        *,
        use_direct_controls: bool,
    ) -> _PendingExtBatch | None:
        """Launch ONE fused TorchScript-obs + BF16 GPU pass across ALL groups on `ext_stream` (zero sync!)."""
        from rl.distill.fast_obs import _consts, build_london_obs_batch, get_chronos_obs_fused_fn

        if not any(c is not None for c in captures):
            return None
        mirror_x_t, _ = self._ensure_tables()
        n_groups = len(captures)
        extra_per_group: list[list[tuple[list[int] | torch.Tensor, np.ndarray, np.ndarray]]] = [
            [] for _ in range(n_groups)
        ]

        chr_items: list[tuple[int, Any, list[Any]]] = []
        lon_items: list[tuple[int, Any, list[Any]]] = []
        for g_idx, cap in enumerate(captures):
            if cap is None:
                continue
            if cap.raw_buf is None:
                extra_per_group[g_idx] = self.infer_group(cap, use_direct_controls=use_direct_controls)
                continue
            chr_exts = [e for e in cap.active_externals if e.bot_name == "chronos" and e.assignments]
            lon_exts = [e for e in cap.active_externals if e.bot_name == "london" and e.assignments]
            other_exts = [
                e for e in cap.active_externals if e.bot_name not in ("chronos", "london") and e.assignments
            ]
            if chr_exts:
                chr_items.append((g_idx, cap.raw_buf, chr_exts))
            if lon_exts:
                lon_items.append((g_idx, cap.raw_buf, lon_exts))
            if other_exts:
                sub_cap = _FastExternalCapture(
                    group_idx=cap.group_idx,
                    raw_buf=cap.raw_buf,
                    active_externals=other_exts,
                )
                extra_per_group[g_idx] = self.infer_group(sub_cap, use_direct_controls=use_direct_controls)

        done_event: torch.cuda.Event | None = None
        pinned_idxs = torch.empty((0,), dtype=torch.int32)
        group_slices: list[tuple[int, torch.Tensor, int, int]] = []

        if chr_items or lon_items:
            stream_ctx = (
                torch.cuda.stream(self.ext_stream)
                if (self.is_cuda and self.ext_stream is not None)
                else contextlib.nullcontext()
            )
            idxs_parts: list[torch.Tensor] = []
            cursor = 0

            if chr_items:
                plan = self._get_or_build_chronos_plan(chr_items)
                for g_idx, fp_cpu, s, e in plan.group_slices:
                    group_slices.append((g_idx, fp_cpu, cursor + s, cursor + e))
                cursor += plan.total_players
                # Stage ONLY the unique external arenas into contiguous pinned buffers (zero allocs!)
                for gp in plan.groups:
                    rb = gp.raw_buf
                    torch.index_select(rb.ball, 0, gp.u_cpu, out=plan.pin_ball[gp.a_start : gp.a_end])
                    torch.index_select(rb.pads_canon, 0, gp.u_cpu, out=plan.pin_pads[gp.a_start : gp.a_end])
                    torch.index_select(
                        rb.cars.reshape(-1, 32),
                        0,
                        gp.cars_flat_idx_cpu,
                        out=plan.pin_cars_flat[gp.b_start * 6 : gp.b_end * 6],
                    )

                cs = _consts(self.device)
                obs_fn = get_chronos_obs_fused_fn()
                with stream_ctx:
                    ball_dev = plan.pin_ball.to(self.device, non_blocking=True)
                    cars_sel_dev = plan.pin_cars_flat.to(self.device, non_blocking=True).view(
                        plan.total_players, 6, 32
                    )
                    pads_dev = plan.pin_pads.to(self.device, non_blocking=True)

                    x_all, mx_all = obs_fn(
                        ball_dev,
                        cars_sel_dev,
                        pads_dev,
                        plan.a_idx_all_dev,
                        plan.slot_valid_all_dev,
                        plan.cmn_to_canon_dev,
                        cs["pad_perm_4"],
                        cs["pa_mx_sign"],
                    )
                    logits_all = _run_functional_mlp(x_all, self._mlp_cache["chronos"])
                    logits_all = torch.where(
                        mx_all.unsqueeze(-1),
                        logits_all.index_select(1, mirror_x_t),
                        logits_all,
                    )
                    idxs_parts.append(
                        _sample_unmasked_logits90_per_temp(logits_all, plan.t_all_dev).to(dtype=torch.int32)
                    )

            if lon_items:
                with stream_ctx:
                    for g_idx, rb, lexts in lon_items:
                        ball, cars, pads_cmn, remapped = self._slice_raw_to_device(rb, lexts)
                        a_idx = (
                            remapped[id(lexts[0])]
                            if len(lexts) == 1
                            else torch.cat([remapped[id(e)] for e in lexts], dim=0)
                        )
                        p_idx = (
                            lexts[0].local_p_idxs_dev
                            if len(lexts) == 1
                            else torch.cat([e.local_p_idxs_dev for e in lexts], dim=0)
                        )
                        fp_cpu = (
                            lexts[0].flat_p_idxs_cpu
                            if len(lexts) == 1
                            else torch.cat([e.flat_p_idxs_cpu for e in lexts], dim=0)
                        )
                        t_vec = (
                            torch.full(
                                (len(lexts[0].assignments),),
                                float(lexts[0].temperature),
                                dtype=torch.float32,
                                device=self.device,
                            )
                            if len(lexts) == 1
                            else torch.cat(
                                [
                                    torch.full(
                                        (len(e.assignments),),
                                        float(e.temperature),
                                        dtype=torch.float32,
                                        device=self.device,
                                    )
                                    for e in lexts
                                ],
                                dim=0,
                            )
                        )
                        x_lon = build_london_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
                        logits_lon = _run_functional_mlp(x_lon, self._mlp_cache["london"])
                        idxs_lon = _sample_unmasked_logits90_per_temp(logits_lon, t_vec).to(dtype=torch.int32)
                        n_lon = int(idxs_lon.shape[0])
                        idxs_parts.append(idxs_lon)
                        group_slices.append((g_idx, fp_cpu, cursor, cursor + n_lon))
                        cursor += n_lon

            with stream_ctx:
                idxs_all = idxs_parts[0] if len(idxs_parts) == 1 else torch.cat(idxs_parts, dim=0)
                if self.is_cuda:
                    if self._pinned_out_buf is None or self._pinned_out_buf.shape[0] < cursor:
                        self._pinned_out_buf = torch.empty(
                            (max(cursor, 256),), dtype=torch.int32, pin_memory=True
                        )
                    pinned_idxs = self._pinned_out_buf[:cursor]
                    pinned_idxs.copy_(idxs_all, non_blocking=True)
                    done_event = torch.cuda.Event()
                    done_event.record(self.ext_stream)
                else:
                    pinned_idxs = idxs_all.cpu()

        return _PendingExtBatch(
            group_slices=group_slices,
            pinned_idxs=pinned_idxs,
            done_event=done_event,
            use_direct_controls=use_direct_controls,
            extra_per_group=extra_per_group,
        )

    def sync_and_apply_all(
        self,
        pending: _PendingExtBatch | None,
        cpu_buffers: list[Any],
    ) -> None:
        """Wait on ONE CUDA event (after `unified_slot.sync_actions`) and scatter into all group CPU buffers."""
        if pending is None:
            return
        if pending.done_event is not None:
            pending.done_event.synchronize()
        _, action_table_90_np = self._ensure_tables()
        use_dc = pending.use_direct_controls

        for g_idx, fp_cpu, s, e in pending.group_slices:
            sub_idxs = pending.pinned_idxs[s:e]
            if use_dc:
                ctrls_np = action_table_90_np[sub_idxs.numpy()]
                cpu_buffers[g_idx].controls[fp_cpu] = torch.from_numpy(ctrls_np)
            else:
                cpu_buffers[g_idx].actions[fp_cpu] = sub_idxs

        for g_idx, ovs in enumerate(pending.extra_per_group):
            for flat_ps, idxs, ctrls in ovs:
                if use_dc:
                    cpu_buffers[g_idx].controls[flat_ps] = torch.from_numpy(ctrls)
                else:
                    cpu_buffers[g_idx].actions[flat_ps] = torch.from_numpy(idxs)

    @torch.no_grad()
    def infer_group(
        self,
        capture: _FastExternalCapture | None,
        *,
        use_direct_controls: bool,
    ) -> list[tuple[list[int] | torch.Tensor, np.ndarray, np.ndarray]]:
        """Synchronous per-group inference (used for non-Chronos external bots & single-group callers)."""
        if capture is None:
            return []
        _, action_table_90_np = self._ensure_tables()

        if capture.raw_buf is None:
            assert capture.legacy_captured is not None
            overrides: list[tuple[list[int] | torch.Tensor, np.ndarray, np.ndarray]] = []
            for bot, temp, flat_ps, states, local_ps, amasks in capture.legacy_captured:
                if hasattr(bot, "act_batch_world_logits") and temp > 0.0:
                    all_ones = torch.ones_like(amasks)
                    logits = bot.act_batch_world_logits(states, local_ps, all_ones, use_last_controls=True)
                    temps_t = torch.full((logits.shape[0],), temp, dtype=torch.float32, device=logits.device)
                    idxs = _sample_unmasked_logits90_per_temp(logits, temps_t).cpu().numpy().astype(np.int32)
                    ctrls = action_table_90_np[idxs].copy()
                else:
                    idxs, ctrls = bot.act_batch_controls(
                        states, local_ps, amasks, need_action90=not use_direct_controls
                    )
                overrides.append((flat_ps, idxs, ctrls))
            return overrides

        stream_ctx = (
            torch.cuda.stream(self.ext_stream)
            if (self.is_cuda and self.ext_stream is not None)
            else contextlib.nullcontext()
        )
        by_bot: dict[str, list[Any]] = {}
        for ext in capture.active_externals:
            by_bot.setdefault(ext.bot_name, []).append(ext)

        overrides_out: list[tuple[list[int] | torch.Tensor, np.ndarray, np.ndarray]] = []
        with stream_ctx:
            ball, cars, pads_cmn, remapped = self._slice_raw_to_device(
                capture.raw_buf, capture.active_externals
            )

            for bot_name, exts in by_bot.items():
                bot = exts[0].bot
                a_parts = []
                p_parts = []
                fp_parts = []
                t_parts = []
                for ext in exts:
                    n_e = len(ext.assignments)
                    if n_e == 0:
                        continue
                    a_parts.append(remapped[id(ext)])
                    p_parts.append(ext.local_p_idxs_dev)
                    fp_parts.append(ext.flat_p_idxs_cpu)
                    t_parts.append(
                        torch.full((n_e,), float(ext.temperature), dtype=torch.float32, device=self.device)
                    )
                if not a_parts:
                    continue
                a_idx = a_parts[0] if len(a_parts) == 1 else torch.cat(a_parts, dim=0)
                p_idx = p_parts[0] if len(p_parts) == 1 else torch.cat(p_parts, dim=0)
                flat_ps_t = fp_parts[0] if len(fp_parts) == 1 else torch.cat(fp_parts, dim=0)
                temps_t = t_parts[0] if len(t_parts) == 1 else torch.cat(t_parts, dim=0)

                if bot_name in ("chronos", "london", "nexto"):
                    logits = self._forward_logits90(bot_name, bot, ball, cars, pads_cmn, a_idx, p_idx)
                    idxs_dev = _sample_unmasked_logits90_per_temp(logits, temps_t)
                    idxs_np = idxs_dev.to(dtype=torch.int32).cpu().numpy()
                    ctrls_np = (
                        action_table_90_np[idxs_np].copy()
                        if use_direct_controls
                        else np.empty((0, 8), dtype=np.float32)
                    )
                    overrides_out.append((flat_ps_t, idxs_np, ctrls_np))
                elif bot_name == "element":
                    from rl.distill.fast_obs import build_element_obs_batch

                    x = build_element_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
                    cat_logits, ber_logits = bot.actor(x)
                    a_cat = cat_logits.argmax(dim=2).cpu().numpy().astype(np.float32)
                    a_ber = ber_logits.argmax(dim=2).cpu().numpy().astype(np.float32)
                    ctrls_np = (np.concatenate([a_cat, a_ber], axis=1) + bot._ACTION_TRANS[None, :]).astype(
                        np.float32
                    )
                    ctrls_np[ctrls_np[:, 5] > 0.0, 3] = 0.0
                    idxs_np = (
                        np.empty((0,), dtype=np.int32)
                        if use_direct_controls
                        else np.argmin(
                            np.abs(action_table_90_np[None, :, :] - ctrls_np[:, None, :]).sum(axis=-1),
                            axis=1,
                        ).astype(np.int32)
                    )
                    overrides_out.append((flat_ps_t, idxs_np, ctrls_np))
                elif bot_name == "necto":
                    from rl.distill.fast_obs import build_necto_obs_batch

                    q, kv, m = build_necto_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
                    bdev = bot.device
                    out, _ = bot.actor((q.to(bdev), kv.to(bdev), m.to(bdev)))
                    bsz = int(a_idx.shape[0])
                    a0 = out[0].reshape(bsz, 3).argmax(dim=-1).cpu().numpy()
                    a1 = out[1].reshape(bsz, 3).argmax(dim=-1).cpu().numpy()
                    a2 = out[2].reshape(bsz, 2).argmax(dim=-1).cpu().numpy()
                    a3 = out[3].reshape(bsz, 2).argmax(dim=-1).cpu().numpy()
                    a4 = out[4].reshape(bsz, 2).argmax(dim=-1).cpu().numpy()
                    th = (a0 - 1).astype(np.float32)
                    st_v = (a1 - 1).astype(np.float32)
                    hb = a4.astype(np.float32)
                    ctrls_np = np.stack(
                        [
                            th,
                            st_v,
                            th,
                            st_v * (1.0 - hb),
                            st_v * hb,
                            a2.astype(np.float32),
                            a3.astype(np.float32),
                            hb,
                        ],
                        axis=-1,
                    )
                    idxs_np = (
                        np.empty((0,), dtype=np.int32)
                        if use_direct_controls
                        else np.argmin(
                            np.abs(action_table_90_np[None, :, :] - ctrls_np[:, None, :]).sum(axis=-1),
                            axis=1,
                        ).astype(np.int32)
                    )
                    overrides_out.append((flat_ps_t, idxs_np, ctrls_np))
                else:
                    raise ValueError(f"Unsupported external bot {bot_name!r}")

        return overrides_out
