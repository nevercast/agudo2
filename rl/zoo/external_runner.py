"""GPU-vectorized runner for live external RLBot opponents in `ArenaPolicyRouter`.

Replaces the legacy per-arena `sim_group.get_arena_state(a)` Python dict loop with:
  1. Single GIL-released Rust call `SimGroup.fill_raw_states(...)` into persistent pinned
     `RawStateBuffers` (captures live RocketSim physics + exact `cs.prev_controls()`).
  2. Vectorized GPU observation builders from `rl/distill/fast_obs.py` (`build_chronos_obs_batch`,
     `build_london_obs_batch`, `build_element_obs_batch`, `build_nexto_obs_batch`, `build_necto_obs_batch`).
  3. ONE cached GPU model per base bot (`chronos`, `london`, `element`) shared across all active
     temperature tiers (e.g. `chronos@t0.8`, `chronos@t0.5`, `chronos@t0.25`, `chronos@t0.15`),
     executing all tiers of the same bot in a single batched forward pass with per-sample
     temperature sampling and unmasked native `DefaultAction(90)` execution (zero `Action90V2` remasking).

Note: `Ripple` (1468 Elo) is permanently held-out per AGENTS.md and strictly rejected here.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rl.zoo.pool import parse_external_spec


@dataclass
class _FastExternalCapture:
    """Lightweight handle captured while `sim_group` is synced (before `step_first_half_async`)."""

    group_idx: int
    raw_buf: Any
    active_externals: list[Any]
    # Fallback legacy dict capture only when a mock SimGroup lacks `fill_raw_states`
    legacy_captured: list[tuple[Any, float, list[int], list[dict[str, Any]], list[int], torch.Tensor]] | None = None


def _sample_unmasked_logits90_per_temp(
    logits: torch.Tensor,
    temps: torch.Tensor,
) -> torch.Tensor:
    """Sample native `DefaultAction(90)` indices `[B]` with heterogeneous per-sample temperatures.

    - Samples with `temp <= 0.0` take exact deterministic `argmax(dim=-1)`.
    - Samples with `temp > 0.0` draw from `softmax(logits / temp)` via Gumbel-max (CUDA-safe,
      no multinomial CPU sync, vectorized across heterogeneous temperatures in one op).
    """
    greedy_idx = logits.argmax(dim=-1)
    is_stoch = temps > 0.0
    if not bool(is_stoch.any()):
        return greedy_idx
    safe_t = torch.where(is_stoch, temps.clamp_min(1e-4), torch.ones_like(temps)).unsqueeze(-1)
    scaled = logits.float() / safe_t
    # Vectorized Gumbel-max sampling: argmax(log_softmax(z/T) - log(-log(U)))
    u = torch.empty_like(scaled).uniform_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    stoch_idx = (scaled + gumbel).argmax(dim=-1)
    return torch.where(is_stoch, stoch_idx, greedy_idx)


class FastExternalRunner:
    """Zero-dict, GPU-batched executor for external League opponents with shared-weight temperature tiers."""

    def __init__(
        self,
        *,
        device: torch.device,
        repo_root: str | Path = ".",
        infer_stream: torch.cuda.Stream | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.repo_root = Path(repo_root).resolve()
        self.infer_stream = infer_stream if self.is_cuda else None

        self._bot_cache: dict[str, Any] = {}
        self._raw_bufs: dict[tuple[int, int], Any] = {}
        self._action90_mirror_x: torch.Tensor | None = None
        self._action_table_90_np: np.ndarray | None = None

    def _ensure_tables(self) -> tuple[torch.Tensor, np.ndarray]:
        if self._action90_mirror_x is None or self._action_table_90_np is None:
            from rl.eval.bots import ACTION90_MIRROR_X_T, ACTION_TABLE_90

            self._action90_mirror_x = ACTION90_MIRROR_X_T.to(self.device)
            self._action_table_90_np = np.asarray(ACTION_TABLE_90, dtype=np.float32)
        return self._action90_mirror_x, self._action_table_90_np

    def reset_buffers(self) -> None:
        """Clear cached per-group `RawStateBuffers` (e.g. if SimGroups are recreated)."""
        self._raw_bufs.clear()

    def get_bot(self, spec_or_name: str) -> Any:
        """Load & cache ONE shared model instance per base external bot name."""
        from rl.eval.bots import ChronosBot, ElementBot, LondonBot, NectoBot, NextoBot

        base_name, _, _, _ = parse_external_spec(spec_or_name)
        cached = self._bot_cache.get(base_name)
        if cached is not None:
            return cached
        tp = self.repo_root / "third_party_bots"
        if base_name == "chronos":
            bot: Any = ChronosBot(tp / "chronos", device=self.device)
        elif base_name == "london":
            bot = LondonBot(tp / "redd", device=self.device)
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

        # Fallback for mock SimGroups without `fill_raw_states`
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
        """Compute unmasked world-frame `[B, 90]` fp32 logits for Chronos, London, or Nexto."""
        from rl.distill.fast_obs import (
            build_chronos_obs_batch,
            build_london_obs_batch,
            build_nexto_obs_batch,
        )

        mirror_x_t, _ = self._ensure_tables()
        if bot_name == "chronos":
            x, mirror_x = build_chronos_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
            logits = bot.policy(bot.shared_head(x)).float()
            return torch.where(
                mirror_x.unsqueeze(-1),
                logits.index_select(1, mirror_x_t),
                logits,
            )
        if bot_name == "london":
            x = build_london_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
            return bot.policy(bot.shared_head(x)).float()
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

    @torch.no_grad()
    def infer_group(
        self,
        capture: _FastExternalCapture | None,
        *,
        use_direct_controls: bool,
    ) -> list[tuple[list[int] | torch.Tensor, np.ndarray, np.ndarray]]:
        """Run single-batch-per-bot GPU inference across all active external temperature tiers."""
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

        # Fast GPU-vectorized path: group all active tiers sharing the same base bot into 1 batch!
        stream_ctx = (
            torch.cuda.stream(self.infer_stream)
            if (self.is_cuda and self.infer_stream is not None)
            else contextlib.nullcontext()
        )
        by_bot: dict[str, list[Any]] = {}
        for ext in capture.active_externals:
            by_bot.setdefault(ext.bot_name, []).append(ext)

        overrides_out: list[tuple[list[int] | torch.Tensor, np.ndarray, np.ndarray]] = []
        with stream_ctx:
            ball, cars, pads_cmn = capture.raw_buf.to_device(self.device)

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
                    a_parts.append(ext.arena_idxs_dev)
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
