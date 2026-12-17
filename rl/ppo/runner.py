from __future__ import annotations

import concurrent.futures
import copy
from dataclasses import asdict
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from rl.config import PPOConfig, TrainConfig, save_config
from rl.config_audit import format_config_audit_banner, summarize_config_audit
from rl.curriculum.dataset import load_snapshot_bank
from rl.curriculum.sfl import SFLCurriculumManager
from rl.curriculum.value_model import load_replay_value_model
from rl.models import (
    ActorCriticEntityTx,
    factored_active_axis_mask,
    sample_factored_gumbel_max,
    sample_masked_gumbel_max,
)
from rl.eval.periodic_hook import (
    PeriodicEvalEarlyStopTracker,
    build_periodic_eval_command,
    resolve_periodic_eval_device,
    run_periodic_eval_subprocess,
)
from rl.models.entity_tx import NUM_DYNAMIC_TOKENS, PAD_FEATURE_DIM
from rl.ppo.buffer import RolloutSlot
from rl.ppo.learner import PPOLearner
from rl.telemetry import TelemetryClient, checkpoint_dict_from_bundle
from rl.zoo.bundle import (
    BundleMeta,
    find_latest_bundle,
    load_checkpoint_bundle,
    save_checkpoint_bundle,
    snapshot_checkpoint_payload,
    write_checkpoint_payload,
)
from rl.zoo.exploiter import apply_demo_shaping_to_slot
from rl.zoo.pool import PolicyZoo
from rl.zoo.router import ArenaPolicyRouter
from sim_core import (
    ENTITY_COUNT,
    ENTITY_DIM,
    NUM_ACTIONS,
    NUM_BOOST_PADS,
    ArenaSnapshot,
    GroupBuffers,
    make_sim_group,
    snapshot_summary,
)


def load_kickstart_teachers(
    cfg: PPOConfig,
    device: torch.device,
) -> tuple[dict[str, ActorCriticEntityTx], dict[str, list[tuple[str, float]]]]:
    """Load unique frozen teacher actors and normalized mode-matched mixture weights."""
    raw_map = getattr(cfg, "kickstart_teachers", None)
    ks_start = float(getattr(cfg, "kickstart_coef_start", 0.0) or 0.0)
    ks_end = float(getattr(cfg, "kickstart_coef_end", 0.0) or 0.0)
    if not raw_map or max(ks_start, ks_end) <= 0.0:
        return {}, {}

    models: dict[str, ActorCriticEntityTx] = {}
    mode_weights: dict[str, list[tuple[str, float]]] = {}
    for raw_mode, entries in raw_map.items():
        mode_key = str(raw_mode).strip().lower()
        if not mode_key or not entries:
            continue
        parsed: list[tuple[str, float]] = []
        total_w = 0.0
        for item in entries:
            if isinstance(item, str):
                bpath, w = item.strip(), 1.0
            elif isinstance(item, dict):
                bpath = str(item.get("bundle", "")).strip()
                w = float(item.get("weight", 1.0))
            else:
                raise ValueError(f"Invalid kickstart teacher entry for {mode_key!r}: {item!r}")
            if not bpath:
                raise ValueError(f"Empty bundle path in kickstart_teachers[{mode_key!r}]")
            if w <= 0.0:
                raise ValueError(f"kickstart teacher weight must be > 0, got {w} for {bpath!r}")
            p = Path(bpath)
            canon = str(p.resolve()) if p.exists() else bpath
            if canon not in models:
                t_model, _, _ = load_checkpoint_bundle(bpath, device=device, load_train_state=False)
                t_model.eval()
                for param in t_model.parameters():
                    param.requires_grad_(False)
                models[canon] = t_model
            parsed.append((canon, w))
            total_w += w
        if parsed and total_w > 0.0:
            mode_weights[mode_key] = [(k, w / total_w) for k, w in parsed]

    if models:
        print(
            f"[KICKSTART] Loaded {len(models)} unique frozen teacher actor(s) "
            f"across {len(mode_weights)} mode rule(s): {sorted(mode_weights.keys())}",
            flush=True,
        )
    return models, mode_weights


def _resolve_curriculum_for_group(
    cfg: TrainConfig,
    *,
    team_size: int,
    orange_team_size: int | None = None,
    bank_path: str | None,
    kickoff_weight_override: float | None = None,
    procedural_weight_override: float | None = None,
    preloaded_snapshots: list[ArenaSnapshot] | None = None,
) -> tuple[list[float], list[ArenaSnapshot], dict[str, Any]]:
    """Validate and resolve per-group setter weights + optional mined snapshot bank."""
    orange_ts = int(team_size if orange_team_size is None else orange_team_size)
    cc = cfg.curriculum
    has_snaps = bool(preloaded_snapshots) or bool(bank_path)
    if kickoff_weight_override is not None or procedural_weight_override is not None:
        wk = float(kickoff_weight_override) if kickoff_weight_override is not None else float(cc.kickoff_weight)
        wp = float(procedural_weight_override) if procedural_weight_override is not None else float(cc.procedural_weight)
        ws = max(0.0, 1.0 - wk - wp) if has_snaps else 0.0
        raw_weights = [wk, wp, ws]
    else:
        raw_weights = [
            float(cc.kickoff_weight),
            float(cc.procedural_weight),
            float(cc.snapshot_weight),
        ]
    if any(w < 0.0 for w in raw_weights):
        raise ValueError(f"curriculum setter weights must be >= 0, got {raw_weights}")
    total_w = sum(raw_weights)
    if total_w <= 0.0:
        raise ValueError(f"curriculum setter weights must sum to > 0, got {raw_weights}")
    norm_w = [w / total_w for w in raw_weights]
    w_kick, w_proc, w_snap = norm_w

    mixed_active = (w_proc > 0.0) or (w_snap > 0.0)
    if mixed_active:
        min_floor = max(0.0, float(cc.min_kickoff_floor))
        if w_kick < min_floor - 1e-6:
            raise ValueError(
                f"Mixed curriculum violates kickoff floor: normalized kickoff_weight={w_kick:.3f} "
                f"< required min_kickoff_floor={min_floor:.2f}."
            )

    snapshots: list[ArenaSnapshot] = []
    bank_meta: dict[str, Any] = {}
    if preloaded_snapshots is not None:
        snapshots = list(preloaded_snapshots)
        bank_meta = {"source": "group_snapshot_buckets", "count": len(snapshots)}
    elif bank_path:
        snapshots, bank_meta = load_snapshot_bank(bank_path)
        if not snapshots:
            raise ValueError(f"Loaded snapshot bank is empty: {bank_path}")
        matching = [
            s for s in snapshots if s.num_blue == team_size and s.num_orange == orange_ts
        ]
        if not matching:
            raise ValueError(
                f"Snapshot bank {bank_path} has 0 snapshots matching {team_size}v{orange_ts}"
            )
        if cc.max_ball_z is not None:
            z_cap = float(cc.max_ball_z)
            filtered = [s for s in matching if snapshot_summary(s)["ball_pos"][2] <= z_cap]
            if not filtered:
                raise ValueError(
                    f"Snapshot bank {bank_path} has 0 snapshots with ball_z <= {z_cap}"
                )
            matching = filtered
        snapshots = matching
    elif w_snap > 0.0:
        raise ValueError(
            "curriculum.snapshot_weight > 0 requires curriculum.snapshot_bank_path or curriculum.group_snapshot_buckets"
        )

    return norm_w, snapshots, bank_meta


def _resolve_curriculum(cfg: TrainConfig) -> tuple[list[float], list[ArenaSnapshot], dict[str, Any]]:
    return _resolve_curriculum_for_group(
        cfg,
        team_size=cfg.sim.team_size,
        bank_path=cfg.curriculum.snapshot_bank_path,
    )


def _action90v2_jump_indices() -> list[int]:
    """Exact indices in Action90V2 where jump == 1 (18 actions)."""
    jump_indices: list[int] = []
    idx = 0
    for t in (-1, 0, 1):
        for _s in (-1, 0, 1):
            for b in (0, 1):
                for _hb in (0, 1):
                    if b == 1 and t != 1:
                        continue
                    idx += 1
    for p in (-1, 0, 1):
        for y in (-1, 0, 1):
            for r in (-1, 0, 1):
                for j in (0, 1):
                    for _b in (0, 1):
                        if j == 1 and y != 0:
                            continue
                        if p == 0 and r == 0 and j == 0:
                            continue
                        if j == 1:
                            jump_indices.append(idx)
                        idx += 1
    return jump_indices


def _detect_cgroup_cpus() -> int:
    cpu_cnt = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        cpu_cnt = min(cpu_cnt, len(os.sched_getaffinity(0)))
    # cgroup v2
    cgroup_max = Path("/sys/fs/cgroup/cpu.max")
    if cgroup_max.exists():
        try:
            parts = cgroup_max.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota_cpus = max(1, int(int(parts[0]) // int(parts[1])))
                cpu_cnt = min(cpu_cnt, quota_cpus)
        except OSError:
            pass
    # cgroup v1 (used on many RunPod / Docker GPU hosts)
    cfs_quota = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    cfs_period = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if cfs_quota.exists() and cfs_period.exists():
        try:
            q = int(cfs_quota.read_text(encoding="utf-8").strip())
            p = int(cfs_period.read_text(encoding="utf-8").strip())
            if q > 0 and p > 0:
                quota_cpus = max(1, int(q // p))
                cpu_cnt = min(cpu_cnt, quota_cpus)
        except (OSError, ValueError):
            pass
    return max(1, cpu_cnt)


def _resolve_group_threads(
    cfg: TrainConfig,
    group_team_sizes: list[int],
    group_num_arenas: list[int],
    group_orange_team_sizes: list[int] | None = None,
) -> list[int]:
    """Allocate CPU worker threads across SimGroups so `all_par` saturates all vCPUs evenly.

    For heterogeneous multi-mode layouts (e.g. [192x1v1, 96x2v2, 64x3v3]), 1v1 has 3x as
    many arenas (ball/pad/reset overhead) as 3v3 for the same player count; weighting by
    `players + 2 * arenas` gives e.g. [6, 5, 5] on 16 vCPU instead of [5, 5, 5].
    """
    n_groups = len(group_num_arenas)
    if cfg.sim.group_num_threads is not None:
        if len(cfg.sim.group_num_threads) != n_groups:
            raise ValueError(
                f"sim.group_num_threads length ({len(cfg.sim.group_num_threads)}) != num_groups ({n_groups})"
            )
        return [max(1, min(group_num_arenas[g], int(cfg.sim.group_num_threads[g]))) for g in range(n_groups)]
    if cfg.sim.num_threads_per_group > 0:
        tpg = int(cfg.sim.num_threads_per_group)
        return [max(1, min(group_num_arenas[g], tpg)) for g in range(n_groups)]

    cpu_cnt = _detect_cgroup_cpus()
    if cpu_cnt <= n_groups:
        return [1] * n_groups

    orange_sizes = (
        group_orange_team_sizes if group_orange_team_sizes is not None else group_team_sizes
    )
    weights = [
        float(group_num_arenas[g] * (group_team_sizes[g] + orange_sizes[g]) + 2 * group_num_arenas[g])
        for g in range(n_groups)
    ]
    total_w = sum(weights)
    raw = [max(1.0, (w / total_w) * cpu_cnt) for w in weights]
    alloc = [max(1, min(group_num_arenas[g], int(r))) for g, r in enumerate(raw)]
    # Distribute remaining cores by largest fractional remainder (respecting arena cap)
    rem = min(cpu_cnt, sum(group_num_arenas)) - sum(alloc)
    if rem > 0:
        order = sorted(range(n_groups), key=lambda g: (raw[g] - int(raw[g]), weights[g]), reverse=True)
        for g in order:
            if rem <= 0:
                break
            if alloc[g] < group_num_arenas[g]:
                alloc[g] += 1
                rem -= 1
    while sum(alloc) > cpu_cnt:
        # Trim largest group above 1 if floor rounding overshot cpu_cnt
        idx = max(range(n_groups), key=lambda g: alloc[g])
        if alloc[idx] <= 1:
            break
        alloc[idx] -= 1
    return alloc


class _UnifiedCollectorSlot:
    """Unified static VRAM inference buffers + single CUDA Graph spanning ALL SimGroups.

    Eliminates per-group graph fragmentation (1 main graph + <=6 unified opponent graphs
    instead of 3 main + 12-18 opponent graphs per step) and writes compact `(dyn, pad)`
    trained-only observations directly into `RolloutSlot`.
    """

    def __init__(
        self,
        cpu_buffers: list[GroupBuffers],
        group_slices: list[tuple[int, int]],
        infer_actor: ActorCriticEntityTx,
        device: torch.device,
        *,
        use_bf16: bool,
        use_cuda_graph: bool,
        infer_stream: torch.cuda.Stream | None,
    ) -> None:
        self.cpu_buffers = cpu_buffers
        self.group_slices = group_slices
        self.infer_actor = infer_actor
        self.is_factored = bool(getattr(infer_actor, "is_factored", False))
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.obs_dtype = torch.bfloat16 if (use_bf16 and self.is_cuda) else torch.float32
        self.use_cuda_graph = bool(use_cuda_graph and self.is_cuda and infer_stream is not None)
        self.infer_stream = infer_stream
        self.graph: torch.cuda.CUDAGraph | None = None
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}

        total_p = sum(b.entities.shape[0] for b in cpu_buffers)
        self.total_players = total_p

        self.gpu_entities_f32 = torch.empty((total_p, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32, device=device)
        self.gpu_dyn = torch.empty((total_p, NUM_DYNAMIC_TOKENS, ENTITY_DIM), dtype=self.obs_dtype, device=device)
        self.gpu_pad = torch.empty((total_p, NUM_BOOST_PADS, PAD_FEATURE_DIM), dtype=self.obs_dtype, device=device)
        self.gpu_entity_mask = torch.empty((total_p, ENTITY_COUNT), dtype=torch.uint8, device=device)
        self.gpu_emask8 = torch.empty((total_p, NUM_DYNAMIC_TOKENS), dtype=torch.uint8, device=device)
        self.gpu_action_mask = torch.empty((total_p, NUM_ACTIONS), dtype=torch.uint8, device=device)
        if self.is_factored:
            self.gpu_actions = torch.empty((total_p, 8), dtype=torch.int32, device=device)
            self.gpu_controls = torch.empty((total_p, 8), dtype=torch.float32, device=device)
            self.main_actions = torch.empty((total_p, 8), dtype=torch.int32, device=device)
        else:
            self.gpu_actions = torch.empty((total_p,), dtype=torch.int32, device=device)
            self.gpu_controls = None
            self.main_actions = torch.empty((total_p,), dtype=torch.int32, device=device)
        self.gpu_log_probs = torch.empty((total_p,), dtype=torch.float32, device=device)

        # Static trained-only packed buffers so main infer_actor skips frozen opponent slots (-25% FLOPs!)
        self.gpu_main_idx = torch.arange(total_p, dtype=torch.long, device=device)
        self.main_dyn = torch.empty((total_p, NUM_DYNAMIC_TOKENS, ENTITY_DIM), dtype=self.obs_dtype, device=device)
        self.main_pad = torch.empty((total_p, NUM_BOOST_PADS, PAD_FEATURE_DIM), dtype=self.obs_dtype, device=device)
        self.main_emask8 = torch.empty((total_p, NUM_DYNAMIC_TOKENS), dtype=torch.uint8, device=device)
        self.main_amask = torch.empty((total_p, NUM_ACTIONS), dtype=torch.uint8, device=device)
        self.main_log_probs = torch.empty((total_p,), dtype=torch.float32, device=device)

        self.infer_done_event = torch.cuda.Event() if self.is_cuda else None

    @torch.no_grad()
    def _infer_body_for(self, n_main: int) -> None:
        self.gpu_dyn.copy_(self.gpu_entities_f32[:, :NUM_DYNAMIC_TOKENS, :].to(self.obs_dtype))
        self.gpu_pad.copy_(self.gpu_entities_f32[:, NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM].to(self.obs_dtype))
        self.gpu_emask8.copy_(self.gpu_entity_mask[:, :NUM_DYNAMIC_TOKENS])

        if n_main < self.total_players:
            idx = self.gpu_main_idx[:n_main]
            m_dyn = self.main_dyn[:n_main]
            m_pad = self.main_pad[:n_main]
            m_em = self.main_emask8[:n_main]
            m_am = self.main_amask[:n_main]
            m_dyn.copy_(self.gpu_dyn.index_select(0, idx))
            m_pad.copy_(self.gpu_pad.index_select(0, idx))
            m_em.copy_(self.gpu_emask8.index_select(0, idx))
            m_am.copy_(self.gpu_action_mask.index_select(0, idx))

            logits = self.infer_actor.actor_logits(m_dyn, m_em, m_am, pads=m_pad)
            if self.is_factored:
                act_m = factored_active_axis_mask(m_dyn, m_am)
                bins, ctrls, log_probs = sample_factored_gumbel_max(logits, act_m)
                self.main_actions[:n_main].copy_(bins)
                self.main_log_probs[:n_main].copy_(log_probs)
                assert self.gpu_controls is not None
                self.gpu_controls.index_copy_(0, idx, ctrls)
            else:
                actions, log_probs = sample_masked_gumbel_max(logits)
                self.main_actions[:n_main].copy_(actions)
                self.main_log_probs[:n_main].copy_(log_probs)
                self.gpu_actions.index_copy_(0, idx, actions)
            return

        logits = self.infer_actor.actor_logits(
            self.gpu_dyn, self.gpu_emask8, self.gpu_action_mask, pads=self.gpu_pad
        )
        if self.is_factored:
            act_m = factored_active_axis_mask(self.gpu_dyn, self.gpu_action_mask)
            bins, ctrls, log_probs = sample_factored_gumbel_max(logits, act_m)
            self.gpu_actions.copy_(bins)
            assert self.gpu_controls is not None
            self.gpu_controls.copy_(ctrls)
            self.gpu_log_probs.copy_(log_probs)
        else:
            actions, log_probs = sample_masked_gumbel_max(logits)
            self.gpu_actions.copy_(actions)
            self.gpu_log_probs.copy_(log_probs)

    def invalidate_graphs(self) -> None:
        """Release captured inference CUDA graphs so empty_cache() never leaves dangling pool refs."""
        if self.is_cuda and self.infer_stream is not None:
            self.infer_stream.synchronize()
        self._graphs.clear()
        self.graph = None

    def _get_or_capture_graph(self, n_main: int) -> torch.cuda.CUDAGraph:
        g = self._graphs.get(n_main)
        if g is not None:
            return g
        assert self.infer_stream is not None
        # Warmup and capture cleanly on infer_stream (preserves live gpu_entities_f32? No —
        # caller copies H2D right before; we capture BEFORE or save/restore? Save/restore not
        # needed because we copy H2D AFTER ensuring graph is captured!)
        self.gpu_entities_f32.zero_()
        self.gpu_entity_mask.fill_(1)
        self.gpu_action_mask.fill_(1)
        with torch.cuda.stream(self.infer_stream):
            for _ in range(3):
                self._infer_body_for(n_main)
        self.infer_stream.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=self.infer_stream):
            self._infer_body_for(n_main)
        self.infer_stream.synchronize()
        self._graphs[n_main] = g
        self.graph = g
        return g

    @torch.no_grad()
    def launch_infer(
        self,
        rollout_slot: RolloutSlot,
        t: int,
        *,
        router: ArenaPolicyRouter | None = None,
        train_indices_gpu: torch.Tensor | None = None,
    ) -> None:
        """Unified async H2D -> trained-only main CUDA graph -> stacked Zoo BMM graph -> D2H -> compact write."""
        n_main = (
            int(train_indices_gpu.shape[0])
            if (train_indices_gpu is not None and 0 < int(train_indices_gpu.shape[0]) < self.total_players)
            else self.total_players
        )
        if self.is_cuda:
            assert self.infer_stream is not None
            graph = self._get_or_capture_graph(n_main) if self.use_cuda_graph else None
            with torch.cuda.stream(self.infer_stream):
                if n_main < self.total_players:
                    assert train_indices_gpu is not None
                    self.gpu_main_idx[:n_main].copy_(train_indices_gpu, non_blocking=True)
                for buf, (p_start, p_end) in zip(self.cpu_buffers, self.group_slices, strict=True):
                    self.gpu_entities_f32[p_start:p_end].copy_(buf.entities, non_blocking=True)
                    self.gpu_entity_mask[p_start:p_end].copy_(buf.entity_mask, non_blocking=True)
                    self.gpu_action_mask[p_start:p_end].copy_(buf.action_mask, non_blocking=True)

                if graph is not None:
                    graph.replay()
                else:
                    self._infer_body_for(n_main)

                if router is not None and router.has_active_opponents:
                    if self.is_factored:
                        assert self.gpu_controls is not None
                        router.override_all_controls(
                            self.gpu_dyn,
                            self.gpu_pad,
                            self.gpu_emask8,
                            self.gpu_action_mask,
                            self.gpu_controls,
                        )
                    else:
                        router.override_all_actions(
                            self.gpu_dyn,
                            self.gpu_pad,
                            self.gpu_emask8,
                            self.gpu_action_mask,
                            self.gpu_actions,
                        )

                # Copy ONLY actions/controls D2H per group (log_probs stay in VRAM!)
                for buf, (p_start, p_end) in zip(self.cpu_buffers, self.group_slices, strict=True):
                    if self.is_factored:
                        assert self.gpu_controls is not None
                        buf.controls.copy_(self.gpu_controls[p_start:p_end], non_blocking=True)
                    else:
                        buf.actions.copy_(self.gpu_actions[p_start:p_end], non_blocking=True)

                # Write contiguous trained-only obs + actions + log_probs directly into RolloutSlot
                if n_main < self.total_players:
                    rollout_slot.write_obs_and_action_compact(
                        t,
                        self.main_dyn[:n_main],
                        self.main_pad[:n_main],
                        self.main_emask8[:n_main],
                        self.main_amask[:n_main],
                        self.main_actions[:n_main],
                        self.main_log_probs[:n_main],
                        train_indices_gpu=None,
                    )
                else:
                    rollout_slot.write_obs_and_action_compact(
                        t,
                        self.gpu_dyn,
                        self.gpu_pad,
                        self.gpu_emask8,
                        self.gpu_action_mask,
                        self.gpu_actions,
                        self.gpu_log_probs,
                        train_indices_gpu=None,
                    )
                assert self.infer_done_event is not None
                self.infer_done_event.record(self.infer_stream)
            return

        # CPU fallback
        if n_main < self.total_players:
            assert train_indices_gpu is not None
            self.gpu_main_idx[:n_main].copy_(train_indices_gpu)
        for buf, (p_start, p_end) in zip(self.cpu_buffers, self.group_slices, strict=True):
            self.gpu_entities_f32[p_start:p_end].copy_(buf.entities)
            self.gpu_entity_mask[p_start:p_end].copy_(buf.entity_mask)
            self.gpu_action_mask[p_start:p_end].copy_(buf.action_mask)
        self._infer_body_for(n_main)
        if router is not None and router.has_active_opponents:
            if self.is_factored:
                assert self.gpu_controls is not None
                router.override_all_controls(
                    self.gpu_dyn,
                    self.gpu_pad,
                    self.gpu_emask8,
                    self.gpu_action_mask,
                    self.gpu_controls,
                )
            else:
                router.override_all_actions(
                    self.gpu_dyn,
                    self.gpu_pad,
                    self.gpu_emask8,
                    self.gpu_action_mask,
                    self.gpu_actions,
                )
        for buf, (p_start, p_end) in zip(self.cpu_buffers, self.group_slices, strict=True):
            if self.is_factored:
                assert self.gpu_controls is not None
                buf.controls.copy_(self.gpu_controls[p_start:p_end])
            else:
                buf.actions.copy_(self.gpu_actions[p_start:p_end])
        if n_main < self.total_players:
            rollout_slot.write_obs_and_action_compact(
                t,
                self.main_dyn[:n_main],
                self.main_pad[:n_main],
                self.main_emask8[:n_main],
                self.main_amask[:n_main],
                self.main_actions[:n_main],
                self.main_log_probs[:n_main],
                train_indices_gpu=None,
            )
        else:
            rollout_slot.write_obs_and_action_compact(
                t,
                self.gpu_dyn,
                self.gpu_pad,
                self.gpu_emask8,
                self.gpu_action_mask,
                self.gpu_actions,
                self.gpu_log_probs,
                train_indices_gpu=None,
            )

    def sync_actions(self) -> None:
        """Event-only sync — NEVER calls torch.cuda.synchronize()."""
        if self.is_cuda and self.infer_done_event is not None:
            self.infer_done_event.synchronize()


class AsyncPPORunner:
    """Two-level overlapped trainer:
    1) Ring-overlapped double-buffered SimGroups + CUDA-graphed high-priority infer_stream.
    2) 1-iteration-lag async PPOLearner on background thread + lower-priority learn_stream
       over ping-pong VRAM RolloutSlot[0] / RolloutSlot[1] with frozen GPU-to-GPU actor snapshot.
    """

    def __init__(self, cfg: TrainConfig, device_override: str | None = None) -> None:
        self.cfg = cfg
        if device_override:
            self.device = torch.device(device_override)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_cuda = self.device.type == "cuda"
        if self.is_cuda:
            torch.set_float32_matmul_precision("high")
            # Keep PyTorch CPU threadpool small so CPU external bots (Nexto/Necto)
            # never contend with SimGroup's C++ worker threads.
            torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))

        torch.manual_seed(cfg.seed)
        if self.is_cuda:
            torch.cuda.manual_seed_all(cfg.seed)

        self.output_dir = Path(cfg.output_dir).resolve()
        self.checkpoints_dir = self.output_dir / "checkpoints"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        save_config(cfg, self.output_dir / "config.yaml")

        # Validate PBRS gamma contract
        if abs(cfg.ppo.gamma_shape - cfg.sim.reward.potential_gamma) > 1e-6:
            raise ValueError(
                f"ppo.gamma_shape ({cfg.ppo.gamma_shape}) must match "
                f"sim.reward.potential_gamma ({cfg.sim.reward.potential_gamma})"
            )

        # Resolve per-group team sizes & arena counts (supports multi-mode e.g. [1, 2, 3])
        self.is_factored = cfg.model.action_space == "factored8"
        if cfg.sim.group_team_sizes is not None:
            self.group_team_sizes = [int(ts) for ts in cfg.sim.group_team_sizes]
            self.num_groups = len(self.group_team_sizes)
        else:
            self.num_groups = int(cfg.sim.num_groups)
            self.group_team_sizes = [int(cfg.sim.team_size)] * self.num_groups
        assert self.num_groups >= 1

        if cfg.sim.group_orange_team_sizes is not None:
            self.group_orange_team_sizes = [int(ts) for ts in cfg.sim.group_orange_team_sizes]
            if len(self.group_orange_team_sizes) != self.num_groups:
                raise ValueError(
                    f"sim.group_orange_team_sizes length ({len(self.group_orange_team_sizes)}) != num_groups ({self.num_groups})"
                )
        else:
            self.group_orange_team_sizes = list(self.group_team_sizes)

        if cfg.sim.group_num_arenas is not None:
            self.group_num_arenas = [int(a) for a in cfg.sim.group_num_arenas]
            if len(self.group_num_arenas) != self.num_groups:
                raise ValueError(
                    f"sim.group_num_arenas length ({len(self.group_num_arenas)}) != num_groups ({self.num_groups})"
                )
        else:
            self.group_num_arenas = [int(cfg.sim.num_arenas_per_group)] * self.num_groups

        # Resolve per-group mixed curriculum state-setter & snapshot banks (or multi-bucket SFL archive)
        group_banks = (
            list(cfg.curriculum.group_snapshot_banks)
            if cfg.curriculum.group_snapshot_banks is not None
            else [cfg.curriculum.snapshot_bank_path] * self.num_groups
        )
        if len(group_banks) != self.num_groups:
            raise ValueError(
                f"curriculum.group_snapshot_banks length ({len(group_banks)}) != num_groups ({self.num_groups})"
            )
        group_ko = (
            list(cfg.curriculum.group_kickoff_weights)
            if cfg.curriculum.group_kickoff_weights is not None
            else [None] * self.num_groups
        )
        if len(group_ko) != self.num_groups:
            raise ValueError(
                f"curriculum.group_kickoff_weights length ({len(group_ko)}) != num_groups ({self.num_groups})"
            )
        group_proc = (
            list(cfg.curriculum.group_procedural_weights)
            if cfg.curriculum.group_procedural_weights is not None
            else [None] * self.num_groups
        )
        if len(group_proc) != self.num_groups:
            raise ValueError(
                f"curriculum.group_procedural_weights length ({len(group_proc)}) != num_groups ({self.num_groups})"
            )

        self.sfl_manager: SFLCurriculumManager | None = None
        bucket_lists: list[list[str]] | None = None
        if cfg.curriculum.group_snapshot_buckets is not None:
            if len(cfg.curriculum.group_snapshot_buckets) != self.num_groups:
                raise ValueError(
                    f"curriculum.group_snapshot_buckets length ({len(cfg.curriculum.group_snapshot_buckets)}) "
                    f"!= num_groups ({self.num_groups})"
                )
            bucket_lists = [list(bs) for bs in cfg.curriculum.group_snapshot_buckets]
        elif bool(cfg.curriculum.sfl_enabled):
            if any(b is None for b in group_banks):
                raise ValueError(
                    "curriculum.sfl_enabled=True requires group_snapshot_buckets or non-null group_snapshot_banks"
                )
            bucket_lists = [[str(b)] for b in group_banks]

        preloaded_per_group: list[list[ArenaSnapshot] | None] = [None] * self.num_groups
        if bucket_lists is not None:
            self.sfl_manager = SFLCurriculumManager(
                group_team_sizes=self.group_team_sizes,
                group_orange_team_sizes=self.group_orange_team_sizes,
                group_bucket_paths=bucket_lists,
                group_bucket_weights=cfg.curriculum.sfl_bucket_weights,
                max_drill_fraction=cfg.curriculum.sfl_max_drill_fraction,
                candidates_per_mode=cfg.curriculum.sfl_candidates_per_mode,
                rollouts_per_candidate=cfg.curriculum.sfl_rollouts_per_candidate,
                top_k_per_mode=cfg.curriculum.sfl_top_k_per_mode,
                explore_floor=cfg.curriculum.sfl_explore_floor,
                active_pool_size=cfg.curriculum.sfl_active_pool_size,
                eval_max_seconds=cfg.curriculum.sfl_eval_max_seconds,
                eval_temperature=cfg.curriculum.sfl_eval_temperature,
                opponent_temperature=cfg.curriculum.sfl_opponent_temperature,
                tick_skip=cfg.sim.tick_skip,
                action_delay=cfg.sim.action_delay,
                no_touch_seconds=cfg.sim.no_touch_seconds,
                collision_meshes_dir=cfg.sim.collision_meshes_dir,
                seed=cfg.seed + 31337,
                max_ball_z=cfg.curriculum.max_ball_z,
            )
            # Identical balanced iter-0 pool for both Control (sfl_enabled=False) and SFL (sfl_enabled=True)
            preloaded_per_group = [
                self.sfl_manager.build_uniform_static_pool(g) for g in range(self.num_groups)
            ]
            mode_desc = ", ".join(
                f"{self.group_team_sizes[g]}v{self.group_orange_team_sizes[g]}:{len(self.sfl_manager.group_buckets[g])}b/{len(preloaded_per_group[g] or [])}s"
                for g in range(self.num_groups)
            )
            print(
                f"[CURRICULUM] Multi-bucket snapshot pool loaded ({mode_desc}) | "
                f"SFL={'ENABLED' if cfg.curriculum.sfl_enabled else 'STATIC_CONTROL'} "
                f"(interval={cfg.curriculum.sfl_interval_iters} iters, M={cfg.curriculum.sfl_candidates_per_mode}, "
                f"R={cfg.curriculum.sfl_rollouts_per_candidate}, topK={cfg.curriculum.sfl_top_k_per_mode}, "
                f"floor={cfg.curriculum.sfl_explore_floor:.2f})",
                flush=True,
            )

        group_curricula = [
            _resolve_curriculum_for_group(
                cfg,
                team_size=self.group_team_sizes[g],
                orange_team_size=self.group_orange_team_sizes[g],
                bank_path=None if preloaded_per_group[g] is not None else group_banks[g],
                kickoff_weight_override=group_ko[g],
                procedural_weight_override=group_proc[g],
                preloaded_snapshots=preloaded_per_group[g],
            )
            for g in range(self.num_groups)
        ]
        self.curriculum_weights = group_curricula[0][0]
        if preloaded_per_group[0] is not None:
            self.curriculum_snapshot_count = sum(len(group_curricula[g][1]) for g in range(self.num_groups))
        elif cfg.curriculum.group_snapshot_banks is None:
            self.curriculum_snapshot_count = len(group_curricula[0][1])
        else:
            seen_banks: set[tuple[str | None, int]] = set()
            snap_cnt = 0
            for g in range(self.num_groups):
                key = (group_banks[g], self.group_team_sizes[g])
                if key not in seen_banks:
                    seen_banks.add(key)
                    snap_cnt += len(group_curricula[g][1])
            self.curriculum_snapshot_count = snap_cnt
        self.curriculum_bank_meta = group_curricula[0][2]

        self.group_num_threads = _resolve_group_threads(
            cfg,
            self.group_team_sizes,
            self.group_num_arenas,
            self.group_orange_team_sizes,
        )

        group_subgame_caps: list[float] | None = None
        if cfg.curriculum.group_subgame_max_episode_seconds is not None:
            if len(cfg.curriculum.group_subgame_max_episode_seconds) != self.num_groups:
                raise ValueError(
                    f"curriculum.group_subgame_max_episode_seconds has {len(cfg.curriculum.group_subgame_max_episode_seconds)} "
                    f"entries, expected num_groups={self.num_groups}"
                )
            group_subgame_caps = [float(x) for x in cfg.curriculum.group_subgame_max_episode_seconds]
            for g_i, cap_s in enumerate(group_subgame_caps):
                if cap_s < 0.0:
                    raise ValueError(
                        f"curriculum.group_subgame_max_episode_seconds[{g_i}] must be >= 0.0, got {cap_s}"
                    )

        self.groups = []
        self.cpu_buffers: list[GroupBuffers] = []
        self.group_slices: list[tuple[int, int]] = []
        self.group_subgame_max_episode_seconds: list[float] = []
        p_cursor = 0
        t_cursor = 0
        for g in range(self.num_groups):
            g_weights, g_snaps, _ = group_curricula[g]
            w_kick, w_proc, w_snap = g_weights
            mixed_active = (w_proc > 0.0) or (w_snap > 0.0)
            if mixed_active and group_subgame_caps is not None:
                subgame_max_ep_s = group_subgame_caps[g]
            elif mixed_active and cfg.curriculum.subgame_max_episode_seconds is not None:
                subgame_max_ep_s = float(cfg.curriculum.subgame_max_episode_seconds)
            else:
                subgame_max_ep_s = 0.0
            self.group_subgame_max_episode_seconds.append(subgame_max_ep_s)
            g_threads = self.group_num_threads[g]
            grp, buf = make_sim_group(
                num_arenas=self.group_num_arenas[g],
                team_size=self.group_team_sizes[g],
                blue_team_size=self.group_team_sizes[g],
                orange_team_size=self.group_orange_team_sizes[g],
                base_seed=cfg.seed + g * 1_000_003,
                num_threads=g_threads,
                tick_skip=cfg.sim.tick_skip,
                action_delay=cfg.sim.action_delay,
                no_touch_seconds=cfg.sim.no_touch_seconds,
                max_episode_seconds=float(cfg.sim.max_episode_seconds),
                subgame_max_episode_seconds=subgame_max_ep_s,
                collision_meshes_dir=cfg.sim.collision_meshes_dir,
                pin_threads=cfg.sim.pin_threads,
                thread_affinity_offset=t_cursor,
                light_mem_weight=cfg.sim.light_mem_weight,
                pin_memory=self.is_cuda,
                reward_cfg=cfg.sim.reward,
                use_direct_controls=self.is_factored,
            )
            t_cursor += g_threads
            if g_snaps:
                grp.push_snapshots(g_snaps)
            if mixed_active:
                grp.set_setter_weights(g_weights)
            grp.reset_all()
            self.groups.append(grp)
            self.cpu_buffers.append(buf)
            self.group_slices.append((p_cursor, p_cursor + grp.num_players))
            p_cursor += grp.num_players

        self.total_players = p_cursor
        self.steps_per_rollout = cfg.ppo.steps_per_rollout
        self.timesteps_per_iter = self.steps_per_rollout * self.total_players

        # Optional frozen Phi_replay(s) for GPU-side learned PBRS shaping
        phi_replay_model = None
        phi_replay_weight = float(cfg.curriculum.phi_replay_pbrs_weight)
        if cfg.curriculum.phi_replay_pbrs_path and phi_replay_weight > 0.0:
            phi_replay_model, _ = load_replay_value_model(
                cfg.curriculum.phi_replay_pbrs_path, device=self.device
            )
        elif phi_replay_weight > 0.0:
            raise ValueError(
                "curriculum.phi_replay_pbrs_weight > 0 requires curriculum.phi_replay_pbrs_path"
            )
        step_dt = float(cfg.sim.tick_skip) / 120.0

        # Optional frozen SL prior checkpoint for decaying KL-to-prior RL crossover
        kl_prior_model: ActorCriticEntityTx | None = None
        if cfg.ppo.kl_prior_bundle and cfg.ppo.kl_prior_coef_start > 0.0:
            kl_prior_model, _, _ = load_checkpoint_bundle(
                cfg.ppo.kl_prior_bundle, device=self.device, load_train_state=False
            )
        kickstart_models, kickstart_mode_weights = load_kickstart_teachers(cfg.ppo, self.device)

        # Optional PPG-style periodic MuZero ExIt orchestrator & aux KL replay buffer (100% inert when disabled)
        exit_cfg = getattr(cfg, "exit", None)
        exit_enabled = bool(exit_cfg is not None and exit_cfg.enabled)
        self.exit_phase: Any | None = None
        self.exit_buffer: Any | None = None
        learner_exit_kwargs: dict[str, Any] = {}
        if exit_enabled:
            from rl.ppo.exit_buffer import ExItReplayBuffer
            from rl.ppo.exit_phase import ExItPhaseOrchestrator

            self.exit_phase = ExItPhaseOrchestrator(cfg, self.device, self.output_dir)
            if (
                float(exit_cfg.ppo_aux_kl_lambda) > 0.0
                and int(exit_cfg.ppo_aux_buffer_capacity) > 0
            ):
                exit_action_mode = str(
                    getattr(exit_cfg, "action_mode", "sampled_factored8")
                ).strip().lower()
                target_dim = (
                    29
                    if (self.is_factored and exit_action_mode == "sampled_factored8")
                    else int(cfg.model.num_actions)
                )
                self.exit_buffer = ExItReplayBuffer(
                    capacity=int(exit_cfg.ppo_aux_buffer_capacity),
                    device=self.device,
                    target_dim=target_dim,
                    use_bf16=bool(cfg.ppo.use_bf16 and self.is_cuda),
                    ttl_steps=int(exit_cfg.ppo_aux_ttl_steps),
                    min_q_gain=float(exit_cfg.ppo_aux_min_q_gain),
                    seed=int(cfg.seed) + 909,
                )
                learner_exit_kwargs = {
                    "exit_buffer": self.exit_buffer,
                    "exit_aux_kl_lambda": float(exit_cfg.ppo_aux_kl_lambda),
                    "exit_aux_batch_size": int(exit_cfg.ppo_aux_batch_size),
                    "exit_aux_decay_with_age": bool(exit_cfg.ppo_aux_decay_with_age),
                }

        # Build or resume live learner model + optimizers
        self.timesteps = 0
        self.iteration = 0
        self._parent_policy_hash: str | None = None
        self._parent_run_id: str | None = None
        self._parent_relation: str = ""
        self._parent_checkpoint_payload: dict[str, Any] | None = None
        latest = find_latest_bundle(self.checkpoints_dir) if cfg.resume else None
        if latest is not None:
            model, meta, train_state = load_checkpoint_bundle(
                latest, device=self.device, load_train_state=True
            )
            self.timesteps = meta.step
            self.iteration = meta.iteration
            if meta.parent_policy_hash:
                self._parent_policy_hash = meta.parent_policy_hash
            reset_critic = bool(cfg.ppo.reset_critic_on_resume)
            if reset_critic:
                fresh = ActorCriticEntityTx(model.cfg).to(self.device)
                model.critic_trunk.load_state_dict(fresh.critic_trunk.state_dict())
                model.critic_head.load_state_dict(fresh.critic_head.state_dict())
                del fresh
                print(
                    f"[INIT] Reset critic_trunk & critic_head on resume at step={self.timesteps:,} "
                    f"(actor preserved, warmup_origin_step={self.timesteps:,})",
                    flush=True,
                )
            if kl_prior_model is None and cfg.ppo.kl_prior_init_from_self and cfg.ppo.kl_prior_coef_start > 0.0:
                kl_prior_model = copy.deepcopy(model)
            self.learner = PPOLearner(
                model,
                cfg.ppo,
                self.device,
                phi_replay_model=phi_replay_model,
                phi_replay_weight=phi_replay_weight,
                kl_prior_model=kl_prior_model,
                kickstart_models=kickstart_models,
                kickstart_mode_weights=kickstart_mode_weights,
                step_dt=step_dt,
                warmup_origin_step=self.timesteps if reset_critic else 0,
                **learner_exit_kwargs,
            )
            if train_state:
                if train_state.get("actor_optimizer"):
                    self.learner.actor_optimizer.load_state_dict(train_state["actor_optimizer"])
                if not reset_critic and train_state.get("critic_optimizer"):
                    self.learner.critic_optimizer.load_state_dict(train_state["critic_optimizer"])
                self.learner.invalidate_step_graphs()
                extra_state = train_state.get("extra")
                if isinstance(extra_state, dict):
                    if self.exit_phase is not None and "exit_phase" in extra_state:
                        self.exit_phase.load_state_dict(extra_state["exit_phase"])
                    if self.exit_buffer is not None and "exit_buffer" in extra_state:
                        self.exit_buffer.load_state_dict(extra_state["exit_buffer"])
                    if self.learner.kl_prior_model is not None and "kl_prior_actor" in extra_state:
                        self.learner.load_kl_prior_actor_state_dict(extra_state["kl_prior_actor"])
            soften_temp = float(cfg.ppo.soften_action_logits)
            jump_boost = float(cfg.ppo.jump_logit_bias_boost)
            if soften_temp > 1.0 or jump_boost != 0.0:
                with torch.no_grad():
                    if soften_temp > 1.0:
                        self.learner.model.actor_head.logits.weight.div_(soften_temp)
                        self.learner.model.actor_head.logits.bias.div_(soften_temp)
                    if jump_boost != 0.0 and not self.is_factored:
                        j_idx = _action90v2_jump_indices()
                        self.learner.model.actor_head.logits.bias[j_idx] += jump_boost
                for p in self.learner.model.actor_head.logits.parameters():
                    st = self.learner.actor_optimizer.state.get(p)
                    if st and "exp_avg" in st:
                        st["exp_avg"].zero_()
                print(
                    f"[INIT] Resumed actor_head.logits adjusted: "
                    f"temp={soften_temp:.2f}, jump_bias_boost={jump_boost:+.2f} (cleared head exp_avg)",
                    flush=True,
                )
        else:
            if bool(getattr(cfg.ppo, "ppg_aux_enabled", False)):
                cfg.model.ppg_aux_enabled = True
            if bool(getattr(cfg.ppo, "spatial_aux_enabled", False)):
                cfg.model.actor_spatial_aux_enabled = True
            model = ActorCriticEntityTx(cfg.model)
            init_train_state: dict[str, Any] | None = None
            if cfg.ppo.init_from_bundle:
                want_opt = bool(cfg.ppo.init_load_train_state)
                src_model, src_meta, init_train_state = load_checkpoint_bundle(
                    cfg.ppo.init_from_bundle, device="cpu", load_train_state=want_opt
                )
                src_sd = src_model.state_dict()
                dst_sd = model.state_dict()
                critic_head_mismatch = any(
                    k.startswith("critic_head.")
                    and (k not in src_sd or src_sd[k].shape != dst_sd[k].shape)
                    for k in dst_sd
                )
                ppg_head_mismatch = any(
                    k.startswith("actor_aux_value_head.")
                    and (k not in src_sd or src_sd[k].shape != dst_sd[k].shape)
                    for k in dst_sd
                )
                spatial_head_mismatch = any(
                    k.startswith("actor_aux_spatial_head.")
                    and (k not in src_sd or src_sd[k].shape != dst_sd[k].shape)
                    for k in dst_sd
                )
                if critic_head_mismatch or ppg_head_mismatch or spatial_head_mismatch:
                    model.actor_trunk.load_state_dict(src_model.actor_trunk.state_dict())
                    model.actor_head.load_state_dict(src_model.actor_head.state_dict())
                    model.critic_trunk.load_state_dict(src_model.critic_trunk.state_dict())
                    src_ch = src_model.critic_head.state_dict()
                    dst_ch = model.critic_head.state_dict()
                    matched_ch = {
                        k: v for k, v in src_ch.items() if k in dst_ch and v.shape == dst_ch[k].shape
                    }
                    if matched_ch:
                        model.critic_head.load_state_dict(matched_ch, strict=False)
                    if model.actor_aux_value_head is not None and src_model.actor_aux_value_head is not None:
                        model.actor_aux_value_head.load_state_dict(
                            src_model.actor_aux_value_head.state_dict()
                        )
                    if (
                        model.actor_aux_spatial_head is not None
                        and src_model.actor_aux_spatial_head is not None
                    ):
                        model.actor_aux_spatial_head.load_state_dict(
                            src_model.actor_aux_spatial_head.state_dict()
                        )
                    # Check if mismatch is strictly additive (e.g. new Exp 2.2 aux critic heads or Exp 2.4a PPG head)
                    # so we can preserve warm critic_trunk + primary head Adam moments!
                    additive_critic_aux = all(
                        (k in dst_sd and src_sd[k].shape == dst_sd[k].shape)
                        for k in src_sd
                        if k.startswith("critic_head.")
                    )
                    if (
                        critic_head_mismatch
                        and init_train_state
                        and "critic_optimizer" in init_train_state
                        and not additive_critic_aux
                    ):
                        init_train_state = dict(init_train_state)
                        init_train_state["critic_optimizer"] = None
                else:
                    additive_critic_aux = False
                    model.load_state_dict(src_sd)
                del src_model
                self._parent_policy_hash = src_meta.policy_hash
                self._parent_run_id = src_meta.run_name if src_meta.run_name != cfg.run_name else None
                self._parent_relation = "init_from_bundle"
                self._parent_checkpoint_payload = checkpoint_dict_from_bundle(
                    cfg.ppo.init_from_bundle,
                    kind="sl_warmstart" if src_meta.step == 0 else ("warmup" if "warmup" in src_meta.run_name.lower() else "checkpoint"),
                )
                if critic_head_mismatch:
                    opt_note = "critic_head freshly initialized (critic_type/shape mismatch)"
                else:
                    opt_note = (
                        "warm critic + Adam optimizer state preserved!"
                        if (want_opt and init_train_state)
                        else "warm critic preserved!"
                    )
                print(
                    f"[INIT] Branched actor+critic weights from {src_meta.run_name}@step{src_meta.step:,} "
                    f"into fresh step=0 run ({opt_note})",
                    flush=True,
                )
            elif cfg.ppo.init_actor_from_bundle:
                src_model, src_meta, _ = load_checkpoint_bundle(
                    cfg.ppo.init_actor_from_bundle, device="cpu", load_train_state=False
                )
                model.actor_trunk.load_state_dict(src_model.actor_trunk.state_dict())
                model.actor_head.load_state_dict(src_model.actor_head.state_dict())
                del src_model
                self._parent_policy_hash = src_meta.policy_hash
                self._parent_run_id = src_meta.run_name if src_meta.run_name != cfg.run_name else None
                self._parent_relation = "init_actor_from_bundle"
                self._parent_checkpoint_payload = checkpoint_dict_from_bundle(
                    cfg.ppo.init_actor_from_bundle,
                    kind="sl_warmstart" if src_meta.step == 0 else "checkpoint",
                )
                print(
                    f"[INIT] Branched actor weights from {src_meta.run_name}@step{src_meta.step:,} "
                    f"into fresh step=0 run (critic freshly initialized!)",
                    flush=True,
                )
            if getattr(cfg.ppo, "init_hl_critic_path", None):
                hl_path = Path(str(cfg.ppo.init_hl_critic_path))
                if hl_path.is_dir():
                    hl_src, _, _ = load_checkpoint_bundle(
                        hl_path, device="cpu", load_train_state=False
                    )
                    model.critic_trunk.load_state_dict(hl_src.critic_trunk.state_dict())
                    model.critic_head.load_state_dict(hl_src.critic_head.state_dict())
                    del hl_src
                else:
                    payload = torch.load(hl_path, map_location="cpu", weights_only=False)
                    sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
                    if any(k.startswith("trunk.") for k in sd):
                        trunk_sd = {k[len("trunk."):]: v for k, v in sd.items() if k.startswith("trunk.")}
                        model.critic_trunk.load_state_dict(trunk_sd)
                    elif any(k.startswith("critic_trunk.") for k in sd):
                        trunk_sd = {k[len("critic_trunk."):]: v for k, v in sd.items() if k.startswith("critic_trunk.")}
                        model.critic_trunk.load_state_dict(trunk_sd)
                    if "head.weight" in sd and "head.bias" in sd:
                        with torch.no_grad():
                            model.critic_head.v_sparse.weight.copy_(sd["head.weight"])
                            model.critic_head.v_sparse.bias.copy_(sd["head.bias"])
                    elif any(k.startswith("critic_head.") for k in sd):
                        head_sd = {k[len("critic_head."):]: v for k, v in sd.items() if k.startswith("critic_head.")}
                        model.critic_head.load_state_dict(head_sd, strict=False)
                    else:
                        model.critic_head.load_state_dict(sd, strict=False)
                if init_train_state and "critic_optimizer" in init_train_state:
                    init_train_state = dict(init_train_state)
                    init_train_state["critic_optimizer"] = None
                print(f"[INIT] Loaded HL-Gauss critic weights from {hl_path}", flush=True)
            if kl_prior_model is None and cfg.ppo.kl_prior_init_from_self and cfg.ppo.kl_prior_coef_start > 0.0:
                kl_prior_model = copy.deepcopy(model)
            self.learner = PPOLearner(
                model,
                cfg.ppo,
                self.device,
                phi_replay_model=phi_replay_model,
                phi_replay_weight=phi_replay_weight,
                kl_prior_model=kl_prior_model,
                kickstart_models=kickstart_models,
                kickstart_mode_weights=kickstart_mode_weights,
                step_dt=step_dt,
                **learner_exit_kwargs,
            )
            if init_train_state:
                if init_train_state.get("actor_optimizer"):
                    self.learner.actor_optimizer.load_state_dict(init_train_state["actor_optimizer"])
                    for pg in self.learner.actor_optimizer.param_groups:
                        pg["lr"] = float(cfg.ppo.actor_lr)
                        pg["weight_decay"] = float(cfg.ppo.weight_decay)
                if init_train_state.get("critic_optimizer"):
                    src_copt = init_train_state["critic_optimizer"]
                    dst_cparams = self.learner.critic_params
                    src_groups = src_copt.get("param_groups", [])
                    src_n = len(src_groups[0]["params"]) if len(src_groups) == 1 else -1
                    if src_n == len(dst_cparams):
                        self.learner.critic_optimizer.load_state_dict(src_copt)
                    elif 0 < src_n < len(dst_cparams):
                        # Partial warm restore: copy Adam state for existing critic_trunk + primary head
                        # params [0..src_n-1] and freshly zero-init only newly added aux head slots.
                        src_state = src_copt.get("state", {})
                        shapes_ok = all(
                            (i not in src_state)
                            or (
                                "exp_avg" in src_state[i]
                                and tuple(src_state[i]["exp_avg"].shape) == tuple(dst_cparams[i].shape)
                            )
                            for i in range(src_n)
                        )
                        if shapes_ok:
                            merged_groups = [dict(src_groups[0], params=list(range(len(dst_cparams))))]
                            merged_state: dict[int, Any] = {}
                            for i in range(src_n):
                                if i in src_state:
                                    merged_state[i] = src_state[i]
                            for i in range(src_n, len(dst_cparams)):
                                p = dst_cparams[i]
                                merged_state[i] = {
                                    "step": torch.zeros((), dtype=torch.float32),
                                    "exp_avg": torch.zeros_like(p, device="cpu"),
                                    "exp_avg_sq": torch.zeros_like(p, device="cpu"),
                                }
                            self.learner.critic_optimizer.load_state_dict(
                                {"state": merged_state, "param_groups": merged_groups}
                            )
                            print(
                                f"[INIT] Partially restored critic_optimizer ({src_n}/{len(dst_cparams)} warm slots; "
                                f"{len(dst_cparams) - src_n} new aux head slots freshly initialized)",
                                flush=True,
                            )
                    c_wd = (
                        float(cfg.ppo.weight_decay)
                        if cfg.ppo.critic_weight_decay is None
                        else float(cfg.ppo.critic_weight_decay)
                    )
                    for pg in self.learner.critic_optimizer.param_groups:
                        pg["lr"] = float(cfg.ppo.critic_lr)
                        pg["weight_decay"] = c_wd
                extra_state = init_train_state.get("extra")
                if (
                    isinstance(extra_state, dict)
                    and self.learner.kl_prior_model is not None
                    and "kl_prior_actor" in extra_state
                ):
                    self.learner.load_kl_prior_actor_state_dict(extra_state["kl_prior_actor"])
                    print(
                        "[INIT] Restored moving magnet kl_prior_actor weights from init_from_bundle train_state.pt",
                        flush=True,
                    )
                self.learner.invalidate_step_graphs()

        # Frozen inference actor copy (fixed GPU addresses for CUDA-Graph reuse across weight syncs)
        self.use_bf16_infer = bool(cfg.model.use_bf16 and self.is_cuda)
        self.infer_actor = copy.deepcopy(self.learner.model).to(self.device)
        if self.use_bf16_infer:
            self.infer_actor.actor_trunk = self.infer_actor.actor_trunk.to(dtype=torch.bfloat16)
        self.infer_actor.eval()
        for p in self.infer_actor.parameters():
            p.requires_grad_(False)

        # Explicit CUDA stream priorities: default infer (-1 high) vs learn (0 normal),
        # or swapped if cfg.ppo.prioritize_learn_stream is True.
        if self.is_cuda:
            if cfg.ppo.prioritize_learn_stream:
                self.infer_stream = torch.cuda.Stream(device=self.device, priority=0)
                self.learn_stream = torch.cuda.Stream(device=self.device, priority=-1)
            else:
                self.infer_stream = torch.cuda.Stream(device=self.device, priority=-1)
                self.learn_stream = torch.cuda.Stream(device=self.device, priority=0)
        else:
            self.infer_stream = None
            self.learn_stream = None

        # Ping-pong VRAM RolloutSlots (compact dyn+pad layout + zero-copy active_players views)
        self.rollout_slots = [
            RolloutSlot(
                steps=self.steps_per_rollout,
                num_players=self.total_players,
                device=self.device,
                use_bf16_obs=cfg.ppo.use_bf16,
                action_dim=8 if self.is_factored else 1,
                compact_obs=True,
            )
            for _ in range(2)
        ]
        self.collect_done_events = [
            torch.cuda.Event() if self.is_cuda else None for _ in range(2)
        ]
        self.learn_done_event = torch.cuda.Event() if self.is_cuda else None

        self.unified_slot = _UnifiedCollectorSlot(
            cpu_buffers=self.cpu_buffers,
            group_slices=self.group_slices,
            infer_actor=self.infer_actor,
            device=self.device,
            use_bf16=self.use_bf16_infer,
            use_cuda_graph=cfg.ppo.use_cuda_graph,
            infer_stream=self.infer_stream,
        )

        # Track in-flight second_half across iterations for all_par stepping
        self._second_half_in_flight = [False] * self.num_groups
        self._metrics_path = self.output_dir / "metrics.jsonl"
        self._slot_train_masks: list[torch.Tensor | None] = [None, None]
        self._slot_mode_train_slices: list[list[tuple[int, int]] | None] = [None, None]
        self._slot_mode_keys: list[list[tuple[str, int, int]] | None] = [None, None]
        self._router_goal_kwarg: str | None = None
        self._ckpt_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._pending_ckpt_future: concurrent.futures.Future[BundleMeta] | None = None
        self.telemetry = TelemetryClient(cfg.run_name)
        self.config_audit: dict[str, Any] = summarize_config_audit(cfg)
        self._audit_logged = False
        (self.output_dir / "config_audit.json").write_text(
            json.dumps(self.config_audit, indent=2, default=str),
            encoding="utf-8",
        )

        # Phase 3 / Gen-2: Policy Zoo + Matchmaking PFSP Per-Arena Opponent Router (+ optional external bots)
        self.zoo: PolicyZoo | None = None
        self.router: ArenaPolicyRouter | None = None
        if cfg.league.enabled:
            zoo_dir = Path(cfg.league.zoo_dir) if cfg.league.zoo_dir else (self.output_dir / "zoo")
            if cfg.league.init_zoo_from and not (zoo_dir / "zoo_index.json").is_file():
                src_zoo = Path(cfg.league.init_zoo_from)
                src_idx = src_zoo if src_zoo.is_file() else (src_zoo / "zoo_index.json")
                if not src_idx.is_file():
                    raise FileNotFoundError(
                        f"league.init_zoo_from missing zoo_index.json: {src_idx}"
                    )
                raw_zoo = json.loads(src_idx.read_text(encoding="utf-8"))
                src_entries = list(raw_zoo.get("entries", []))
                valid_entries = [
                    dict(item)
                    for item in src_entries
                    if item.get("kind") == "external"
                    or (item.get("bundle_path") and Path(str(item["bundle_path"])).is_dir())
                ]
                if self.iteration == 0 and valid_entries:
                    max_imp_iter = max(int(item.get("added_iter", 0)) for item in valid_entries)
                    if max_imp_iter >= 0:
                        shift = max_imp_iter + 1
                        for item in valid_entries:
                            if item.get("kind") == "historical":
                                item["added_iter"] = int(item.get("added_iter", 0)) - shift
                zoo_dir.mkdir(parents=True, exist_ok=True)
                (zoo_dir / "zoo_index.json").write_text(
                    json.dumps({"entries": valid_entries}, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                print(
                    f"[ZOO] Seeded {len(valid_entries)} entries (with PFSP history) from {src_idx}",
                    flush=True,
                )
            self.zoo = PolicyZoo(zoo_dir, max_size=cfg.league.max_zoo_size)
            for bpath in cfg.league.seed_bundles:
                self.zoo.register_bundle(bpath, kind="seed", added_iter=self.iteration)
            for hpath in getattr(cfg.league, "historical_bundles", []) or []:
                self.zoo.register_bundle(hpath, kind="historical", added_iter=self.iteration)
            for epath in cfg.league.exploiter_bundles:
                self.zoo.register_bundle(epath, kind="exploiter", added_iter=self.iteration)
            for ext_name in cfg.league.external_opponents:
                self.zoo.register_external(ext_name)
            self.router = ArenaPolicyRouter(
                num_groups=self.num_groups,
                arenas_per_group=self.group_num_arenas[0],
                team_size=self.group_team_sizes[0],
                group_team_sizes=self.group_team_sizes,
                group_orange_team_sizes=self.group_orange_team_sizes,
                group_arenas=self.group_num_arenas,
                mirror_fraction=cfg.league.mirror_fraction,
                max_active_opponents=cfg.league.max_active_opponents,
                device=self.device,
                use_bf16=self.use_bf16_infer,
                use_cuda_graph=cfg.ppo.use_cuda_graph,
                use_direct_controls=self.is_factored,
                external_arena_fraction=cfg.league.external_arena_fraction,
                max_active_external=cfg.league.max_active_external,
                seed_temperature=cfg.league.seed_temperature,
                historical_temperature=cfg.league.historical_temperature,
                exploiter_temperature=cfg.league.exploiter_temperature,
                vram_cache_max_entries=cfg.league.vram_cache_max_entries,
                cache_device=cfg.league.cache_device,
                repo_root=Path(__file__).resolve().parents[2],
                infer_stream=self.infer_stream,
                seed=cfg.seed + 777,
            )
            if len(self.zoo) > 0:
                self.router.refresh_opponents(
                    self.zoo,
                    pfsp_mode=cfg.league.pfsp_mode,
                    pfsp_power=cfg.league.pfsp_power,
                    pfsp_target_winrate=cfg.league.pfsp_target_winrate,
                    pfsp_sigma=cfg.league.pfsp_sigma,
                    pfsp_floor=cfg.league.pfsp_floor,
                    min_seed_fraction=cfg.league.min_seed_fraction,
                    min_exploiter_fraction=cfg.league.min_exploiter_fraction,
                )
            rg_params = inspect.signature(self.router.record_step_goals).parameters
            if "group_setter_modes" in rg_params:
                self._router_goal_kwarg = "group_setter_modes"
            elif "setter_modes" in rg_params:
                self._router_goal_kwarg = "setter_modes"

    @torch.no_grad()
    def _sync_actor_weights_to_infer(self) -> None:
        """In-place GPU-to-GPU copy from learner.model -> frozen infer_actor.
        Preserves parameter tensor addresses so captured CUDA Graphs stay valid!
        """
        def _copy_module(src: torch.nn.Module, dst: torch.nn.Module) -> None:
            for s_p, d_p in zip(src.parameters(), dst.parameters(), strict=True):
                d_p.copy_(s_p.data.to(d_p.dtype))
            for s_b, d_b in zip(src.buffers(), dst.buffers(), strict=True):
                d_b.copy_(s_b.data.to(d_b.dtype))

        if self.is_cuda:
            assert self.infer_stream is not None
            with torch.cuda.stream(self.infer_stream):
                if self.learn_done_event is not None:
                    self.infer_stream.wait_event(self.learn_done_event)
                _copy_module(self.learner.model.actor_trunk, self.infer_actor.actor_trunk)
                _copy_module(self.learner.model.actor_head, self.infer_actor.actor_head)
        else:
            _copy_module(self.learner.model.actor_trunk, self.infer_actor.actor_trunk)
            _copy_module(self.learner.model.actor_head, self.infer_actor.actor_head)

    def _collect_rollout(self, slot_idx: int) -> dict[str, float]:
        t0 = time.perf_counter()
        slot = self.rollout_slots[slot_idx]
        has_any_opp = (
            self.router is not None
            and (self.router.has_active_opponents or self.router.has_active_external)
        )

        # Precompute trained-player compact mapping ONCE per rollout so RolloutSlot stores
        # strictly trained players (eliminates 25% wasted critic eval, GAE, and 190 MB mask copy!)
        train_indices_gpu: torch.Tensor | None = None
        player_to_train_slot_cpu: torch.Tensor | None = None
        group_train_local_cpu: list[torch.Tensor | None] = [None] * self.num_groups
        group_train_dst: list[tuple[int, int] | None] = [None] * self.num_groups

        if has_any_opp and self.router is not None:
            mask_cpu = self.router.train_player_mask.detach().to(device="cpu", dtype=torch.bool)
            train_global_cpu = mask_cpu.nonzero(as_tuple=False).squeeze(-1)
            p_train = int(train_global_cpu.numel())
            if p_train < self.total_players and p_train > 0:
                train_indices_gpu = train_global_cpu.to(device=self.device, non_blocking=self.is_cuda)
                player_to_train_slot_cpu = torch.full((self.total_players,), -1, dtype=torch.long)
                player_to_train_slot_cpu[train_global_cpu] = torch.arange(p_train, dtype=torch.long)
                dst_cursor = 0
                for g, (p_start, p_end) in enumerate(self.group_slices):
                    local_mask = mask_cpu[p_start:p_end]
                    local_idx = local_mask.nonzero(as_tuple=False).squeeze(-1)
                    n_loc = int(local_idx.numel())
                    group_train_local_cpu[g] = local_idx
                    group_train_dst[g] = (dst_cursor, dst_cursor + n_loc)
                    dst_cursor += n_loc
                slot.reset(active_players=p_train)
            else:
                slot.reset(active_players=self.total_players)
        else:
            slot.reset(active_players=self.total_players)

        # RolloutSlot is already pre-filtered to active trained players -> learner needs zero mask copy!
        self._slot_train_masks[slot_idx] = None
        # Compute contiguous per-mode player slices for optional per-mode advantage normalization
        raw_mode_ranges: list[tuple[tuple[int, int], int, int]] = []
        for g in range(self.num_groups):
            sl = group_train_dst[g] if group_train_dst[g] is not None else self.group_slices[g]
            if sl[1] > sl[0]:
                mode_key = (self.group_team_sizes[g], self.group_orange_team_sizes[g])
                if raw_mode_ranges and raw_mode_ranges[-1][0] == mode_key and raw_mode_ranges[-1][2] == sl[0]:
                    prev_key, prev_s, _ = raw_mode_ranges[-1]
                    raw_mode_ranges[-1] = (prev_key, prev_s, sl[1])
                else:
                    raw_mode_ranges.append((mode_key, sl[0], sl[1]))
        self._slot_mode_train_slices[slot_idx] = (
            [(s, e) for _, s, e in raw_mode_ranges] if len(raw_mode_ranges) > 1 else None
        )
        self._slot_mode_keys[slot_idx] = [
            (f"{mk[0]}v{mk[1]}", s, e) for mk, s, e in raw_mode_ranges
        ]
        zoo_goals_for = 0
        zoo_goals_against = 0

        # Drain any prior second_half before starting rollout t = 0
        for g in range(self.num_groups):
            if self._second_half_in_flight[g]:
                self.groups[g].sync()
                self._second_half_in_flight[g] = False

        # All-group parallel stepping (`all_par`) + unified cross-group GPU inference:
        #   1) Launch `step_first_half_async()` on ALL groups (saturating all vCPUs).
        #   2) Overlap ONE unified GPU inference pass (1 main graph + <=6 unified opp graphs).
        #   3) Sync GPU + all groups, then launch `step_second_half_async()` on ALL groups.
        pending_step_t = -1

        def _finish_all_second_halves() -> None:
            nonlocal zoo_goals_for, zoo_goals_against, pending_step_t
            if pending_step_t < 0:
                return
            prev_t = pending_step_t
            pending_step_t = -1
            slot.begin_step_boot_staging()
            boot_counts = [0] * self.num_groups
            for g in range(self.num_groups):
                if self._second_half_in_flight[g]:
                    boot_counts[g] = self.groups[g].sync()
                    self._second_half_in_flight[g] = False
            has_setter_modes = bool(self.cpu_buffers and hasattr(self.cpu_buffers[0], "setter_modes"))
            group_sm = [b.setter_modes for b in self.cpu_buffers] if has_setter_modes else None
            for g in range(self.num_groups):
                p_start, p_end = self.group_slices[g]
                buf = self.cpu_buffers[g]
                if has_any_opp and self.router is not None and self.zoo is not None:
                    if self._router_goal_kwarg == "group_setter_modes" and group_sm is not None:
                        gf, ga = self.router.record_step_goals(
                            g, buf.rewards, buf.terminals, self.zoo, group_setter_modes=group_sm
                        )
                    elif self._router_goal_kwarg == "setter_modes" and has_setter_modes:
                        gf, ga = self.router.record_step_goals(
                            g, buf.rewards, buf.terminals, self.zoo, setter_modes=buf.setter_modes
                        )
                    else:
                        gf, ga = self.router.record_step_goals(g, buf.rewards, buf.terminals, self.zoo)
                    zoo_goals_for += gf
                    zoo_goals_against += ga
                dst_slice = group_train_dst[g]
                d_s = dst_slice[0] if dst_slice is not None else None
                d_e = dst_slice[1] if dst_slice is not None else None
                if self.is_cuda:
                    assert self.infer_stream is not None
                    with torch.cuda.stream(self.infer_stream):
                        slot.write_step_result(
                            prev_t,
                            p_start,
                            p_end,
                            buf.rewards,
                            buf.terminals,
                            boot_counts[g],
                            buf.boot_indices,
                            buf.boot_entities,
                            buf.boot_entity_mask,
                            train_dst_start=d_s,
                            train_dst_end=d_e,
                            train_local_indices_cpu=group_train_local_cpu[g],
                            player_to_train_slot_cpu=player_to_train_slot_cpu,
                        )
                else:
                    slot.write_step_result(
                        prev_t,
                        p_start,
                        p_end,
                        buf.rewards,
                        buf.terminals,
                        boot_counts[g],
                        buf.boot_indices,
                        buf.boot_entities,
                        buf.boot_entity_mask,
                        train_dst_start=d_s,
                        train_dst_end=d_e,
                        train_local_indices_cpu=group_train_local_cpu[g],
                        player_to_train_slot_cpu=player_to_train_slot_cpu,
                    )

        has_ext = bool(self.router is not None and self.router.has_active_external)

        for t in range(self.steps_per_rollout):
            _finish_all_second_halves()

            ext_caps = (
                [
                    self.router.capture_external_states(
                        g, self.groups[g], self.cpu_buffers[g].action_mask
                    )
                    for g in range(self.num_groups)
                ]
                if (has_ext and self.router is not None)
                else None
            )

            # 1) Launch first-half physics (action_delay ticks) on ALL SimGroups simultaneously
            for g in range(self.num_groups):
                self.groups[g].step_first_half_async()

            # 2) Overlap ONE unified GPU inference pass across all groups with first-half physics
            self.unified_slot.launch_infer(
                slot, t, router=self.router, train_indices_gpu=train_indices_gpu
            )

            # 3) Overlap ONE fused non-blocking external-bot GPU pass (dedicated stream) with physics & main infer
            ext_pending = (
                self.router.launch_all_external_overrides(
                    ext_caps, use_direct_controls=self.is_factored
                )
                if (ext_caps is not None and self.router is not None)
                else None
            )

            # 4) Sync main GPU actions + external event + scatter overrides + sync all SimGroups
            self.unified_slot.sync_actions()
            if ext_pending is not None and self.router is not None:
                self.router.sync_and_apply_all_external_overrides(
                    ext_pending, self.cpu_buffers
                )
            for g in range(self.num_groups):
                self.groups[g].sync()

            # 5) Launch second-half physics + obs/reward build on ALL SimGroups simultaneously
            for g in range(self.num_groups):
                self.groups[g].step_second_half_async()
                self._second_half_in_flight[g] = True
            pending_step_t = t

        # Finish final step's second_half for all groups and write filtered horizon bootstrap obs
        _finish_all_second_halves()
        for g in range(self.num_groups):
            p_start, p_end = self.group_slices[g]
            buf = self.cpu_buffers[g]
            dst_slice = group_train_dst[g]
            d_s = dst_slice[0] if dst_slice is not None else None
            d_e = dst_slice[1] if dst_slice is not None else None
            if self.is_cuda:
                assert self.infer_stream is not None
                with torch.cuda.stream(self.infer_stream):
                    slot.write_horizon(
                        p_start,
                        p_end,
                        buf.entities,
                        buf.entity_mask,
                        train_dst_start=d_s,
                        train_dst_end=d_e,
                        train_local_indices_cpu=group_train_local_cpu[g],
                    )
            else:
                slot.write_horizon(
                    p_start,
                    p_end,
                    buf.entities,
                    buf.entity_mask,
                    train_dst_start=d_s,
                    train_dst_end=d_e,
                    train_local_indices_cpu=group_train_local_cpu[g],
                )

        demo_w = float(getattr(self.cfg.sim.reward, "demo_weight", 0.0) or 0.0)
        if self.is_cuda:
            assert self.infer_stream is not None
            if demo_w > 0.0:
                with torch.cuda.stream(self.infer_stream):
                    apply_demo_shaping_to_slot(slot, demo_w)
            assert self.collect_done_events[slot_idx] is not None
            self.collect_done_events[slot_idx].record(self.infer_stream)
        elif demo_w > 0.0:
            apply_demo_shaping_to_slot(slot, demo_w)

        dt = time.perf_counter() - t0
        out: dict[str, float] = {
            "perf/collect_ms": dt * 1000.0,
            "perf/collect_sps": self.timesteps_per_iter / max(dt, 1e-9),
        }
        if self.zoo is not None and self.router is not None:
            z_sum = self.zoo.summary()
            out["league/zoo_size"] = float(z_sum["zoo_size"])
            out["league/active_opponents"] = float(len(self.router.active_opponents))
            out["league/main_winrate_vs_zoo"] = float(z_sum["mean_winrate"])
            out["league/zoo_goals_for"] = float(zoo_goals_for)
            out["league/zoo_goals_against"] = float(zoo_goals_against)
        return out

    def _run_learner_on_slot(
        self,
        slot_idx: int,
        timesteps: int,
        compute_plasticity: bool,
        shape_lambda_override: float | None = None,
        run_redo: bool = False,
    ) -> dict[str, float]:
        slot = self.rollout_slots[slot_idx]
        train_mask = self._slot_train_masks[slot_idx]
        mode_slices = self._slot_mode_train_slices[slot_idx]
        mode_keys = self._slot_mode_keys[slot_idx]
        if self.is_cuda:
            assert self.learn_stream is not None
            with torch.cuda.stream(self.learn_stream):
                if self.collect_done_events[slot_idx] is not None:
                    self.learn_stream.wait_event(self.collect_done_events[slot_idx])
                metrics = self.learner.update(
                    slot,
                    timesteps=timesteps,
                    shape_lambda_override=shape_lambda_override,
                    train_player_mask=train_mask,
                    mode_train_slices=mode_slices,
                    mode_player_ranges=mode_keys,
                    compute_plasticity=compute_plasticity,
                    run_redo=run_redo,
                )
                if self.learn_done_event is not None:
                    self.learn_done_event.record(self.learn_stream)
            # Event-only sync on learner thread so metrics & update_ms reflect true GPU completion
            if self.learn_done_event is not None:
                self.learn_done_event.synchronize()
            return metrics

        return self.learner.update(
            slot,
            timesteps=timesteps,
            shape_lambda_override=shape_lambda_override,
            train_player_mask=train_mask,
            mode_train_slices=mode_slices,
            mode_player_ranges=mode_keys,
            compute_plasticity=compute_plasticity,
            run_redo=run_redo,
        )

    def _push_zoo_snapshot(self, iteration: int, wall_s: float) -> None:
        if self.zoo is None or not self.telemetry.enabled or len(self.zoo) == 0:
            return
        entries: list[dict[str, Any]] = []
        for e in self.zoo.entries.values():
            games = int(e.wins) + int(e.losses) + int(e.draws)
            entries.append(
                {
                    "entry_id": e.entry_id,
                    "step": int(e.step),
                    "kind": e.kind,
                    "games": games,
                    "wins": int(e.wins),
                    "losses": int(e.losses),
                    "draws": int(e.draws),
                    "goals_for": int(e.goals_for),
                    "goals_against": int(e.goals_against),
                    "ema_winrate": float(e.ema_winrate),
                }
            )
        self.telemetry.push_zoo(iteration=iteration, wall_s=wall_s, entries=entries)

    def _maybe_update_league(
        self, completed_iter: int, completed_steps: int, wall_s: float = 0.0
    ) -> None:
        if self.zoo is None or self.router is None:
            return
        lc = self.cfg.league
        promoted = False
        if lc.snapshot_add_interval_iters > 0 and (
            completed_iter % lc.snapshot_add_interval_iters == 0
        ):
            snap_dir = self.zoo.zoo_dir / f"snap_step_{completed_steps:012d}"
            save_checkpoint_bundle(
                snap_dir,
                self.learner.model,
                step=completed_steps,
                iteration=completed_iter,
                run_name=self.cfg.run_name,
                parent_policy_hash=self._parent_policy_hash,
            )
            active_ids = self.router.active_entry_ids
            self.zoo.register_bundle(
                snap_dir,
                kind="historical",
                added_iter=completed_iter,
                protected_ids=active_ids,
                supported_modes=sorted(set(self.group_team_sizes) | set(self.group_orange_team_sizes)),
            )
            promoted = True
        refreshed = False
        if len(self.zoo) > 0 and (
            promoted
            or (lc.opponent_refresh_iters > 0 and completed_iter % lc.opponent_refresh_iters == 0)
        ):
            self.zoo.save()
            self.router.refresh_opponents(
                self.zoo,
                pfsp_mode=lc.pfsp_mode,
                pfsp_power=lc.pfsp_power,
                pfsp_target_winrate=lc.pfsp_target_winrate,
                pfsp_sigma=lc.pfsp_sigma,
                pfsp_floor=lc.pfsp_floor,
                min_seed_fraction=lc.min_seed_fraction,
                min_exploiter_fraction=lc.min_exploiter_fraction,
            )
            refreshed = True
        zoo_push_iv = int(self.cfg.telemetry_zoo_interval_iters)
        if refreshed or (zoo_push_iv > 0 and completed_iter % zoo_push_iv == 0):
            self._push_zoo_snapshot(completed_iter, wall_s)

    def _prune_old_checkpoints(self) -> None:
        keep = self.cfg.keep_last_checkpoints
        if keep > 0:
            dirs = sorted(
                [
                    d
                    for d in self.checkpoints_dir.iterdir()
                    if d.is_dir() and d.name.startswith("step_")
                ],
                key=lambda d: d.name,
            )
            for old in dirs[:-keep]:
                shutil.rmtree(old, ignore_errors=True)

    def _drain_checkpoint_io(self, *, announce: bool = False) -> BundleMeta | None:
        if self._pending_ckpt_future is None:
            return None
        meta = self._pending_ckpt_future.result()
        self._pending_ckpt_future = None
        if announce:
            print(f"  -> saved checkpoint step={meta.step:,} hash={meta.policy_hash[:12]}")
        return meta

    def save_checkpoint(
        self,
        *,
        async_io: bool = False,
        target_dir: Path | None = None,
        prune: bool = True,
        step_override: int | None = None,
        iter_override: int | None = None,
        launch_probe: bool = False,
    ) -> BundleMeta | None:
        """Snapshot CPU checkpoint payload and serialize + prune (optionally on background I/O thread)."""
        self._drain_checkpoint_io(announce=False)
        save_step = self.timesteps if step_override is None else int(step_override)
        save_iter = self.iteration if iter_override is None else int(iter_override)
        bundle_dir = target_dir if target_dir is not None else (self.checkpoints_dir / f"step_{save_step:012d}")
        extra_state: dict[str, Any] = {}
        if self.exit_phase is not None:
            extra_state["exit_phase"] = self.exit_phase.state_dict()
            if self.exit_buffer is not None and bool(
                getattr(self.cfg.exit, "persist_buffer_in_checkpoint", True)
            ):
                extra_state["exit_buffer"] = self.exit_buffer.state_dict()
        if (
            self.learner.kl_prior_model is not None
            and float(getattr(self.cfg.ppo, "kl_prior_ema_tau", 0.0) or 0.0) > 0.0
        ):
            mag_sd = self.learner.kl_prior_actor_state_dict()
            if mag_sd is not None:
                extra_state["kl_prior_actor"] = mag_sd
        extra_state_out: dict[str, Any] | None = extra_state if extra_state else None
        payload = snapshot_checkpoint_payload(
            self.learner.model,
            step=save_step,
            iteration=save_iter,
            run_name=self.cfg.run_name,
            actor_optimizer=self.learner.actor_optimizer,
            critic_optimizer=self.learner.critic_optimizer,
            extra_state=extra_state_out,
            parent_policy_hash=self._parent_policy_hash,
        )

        def _finish_write() -> BundleMeta:
            meta = write_checkpoint_payload(bundle_dir, payload)
            if prune:
                self._prune_old_checkpoints()
            step_m = meta.step / 1_000_000.0
            step_lbl = f"{step_m:.1f}M" if step_m >= 1.0 else f"{meta.step // 1000}K"
            self.telemetry.register_checkpoint(
                {
                    "policy_hash": meta.policy_hash,
                    "run_id": self.cfg.run_name,
                    "step": meta.step,
                    "iteration": meta.iteration,
                    "name": f"{self.cfg.run_name}@{step_lbl}",
                    "kind": "warmup" if "warmup" in self.cfg.run_name.lower() else "checkpoint",
                    "parent_policy_hash": meta.parent_policy_hash,
                    "obs_schema": meta.obs_schema,
                    "action_schema": meta.action_schema,
                    "bundle_uri": str(bundle_dir),
                }
            )
            if launch_probe:
                self._spawn_diag_probe(bundle_dir, meta.step)
            return meta

        if async_io:
            if self._ckpt_executor is None:
                self._ckpt_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="ckpt-io"
                )
            self._pending_ckpt_future = self._ckpt_executor.submit(_finish_write)
            return None

        return _finish_write()

    def _spawn_diag_probe(self, bundle_dir: Path, step: int) -> None:
        """Launch a low-priority single-threaded CPU diag_probe.py subprocess (zero GPU/SPS impact)."""
        if not hasattr(self, "_probe_procs"):
            self._probe_procs: list[tuple[subprocess.Popen[Any], Any]] = []
        # Reap already finished background probe processes
        alive: list[tuple[subprocess.Popen[Any], Any]] = []
        for proc, log_fh in self._probe_procs:
            if proc.poll() is not None:
                try:
                    log_fh.close()
                except Exception:
                    pass
            else:
                alive.append((proc, log_fh))
        self._probe_procs = alive

        repo_root = Path(__file__).resolve().parents[2]
        probe_script = repo_root / "scripts" / "diag_probe.py"
        if not probe_script.is_file():
            return
        probes_dir = self.output_dir / "probes"
        probes_dir.mkdir(parents=True, exist_ok=True)
        out_json = probes_dir / f"probe_step_{step:012d}.json"
        out_log = probes_dir / f"probe_step_{step:012d}.log"
        cmd = [
            sys.executable,
            "-u",
            str(probe_script),
            "--bundle",
            str(bundle_dir),
            "--seconds",
            str(float(self.cfg.probe_seconds)),
            "--device",
            "cpu",
            "--json-out",
            str(out_json),
        ]
        if self.cfg.probe_include_strong:
            cmd.append("--include-strong")
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["TORCH_NUM_THREADS"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
        try:
            log_fh = out_log.open("w", encoding="utf-8")
            kwargs: dict[str, Any] = {
                "cwd": str(repo_root),
                "env": env,
                "stdout": log_fh,
                "stderr": subprocess.STDOUT,
            }
            if os.name == "posix":
                kwargs["preexec_fn"] = lambda: os.nice(10)
            proc = subprocess.Popen(cmd, **kwargs)
            self._probe_procs.append((proc, log_fh))
            print(
                f"  -> spawned background CPU diag_probe (pid={proc.pid}, step={step:,}, log={out_log.name})",
                flush=True,
            )
        except Exception as exc:
            print(f"  [warn] failed to spawn background diag_probe at step={step:,}: {exc}", flush=True)

    def _wait_diag_probes(self, timeout_s: float = 120.0) -> None:
        procs = getattr(self, "_probe_procs", [])
        if not procs:
            return
        deadline = time.perf_counter() + max(0.0, float(timeout_s))
        for proc, log_fh in procs:
            rem = max(0.0, deadline - time.perf_counter())
            try:
                proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                pass
            except Exception:
                pass
            try:
                log_fh.close()
            except Exception:
                pass
        self._probe_procs = []

    def _record_metrics(self, row: dict[str, Any]) -> None:
        with self._metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        self.telemetry.log_metrics(row)

    def _load_prior_wall_s(self) -> float:
        """Recover the last recorded `wall_s` from metrics.jsonl so resumed runs stay monotonic."""
        if self.iteration <= 0 or not self._metrics_path.is_file():
            return 0.0
        try:
            with self._metrics_path.open("rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                read_bytes = min(size, 65536)
                f.seek(size - read_bytes)
                tail = f.read(read_bytes).decode("utf-8", errors="ignore")
            for line in reversed(tail.splitlines()):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                val = float(row.get("wall_s", 0.0))
                if val > 0.0 and val == val:
                    return val
                break
        except Exception:
            pass
        return 0.0

    def run(
        self,
        *,
        max_iterations: int | None = None,
        shape_lambda_fn=None,
    ) -> list[dict[str, float]]:
        """Run the main overlapped collection <-> 1-lag async learner loop."""
        history: list[dict[str, float]] = []
        use_async = bool(self.cfg.ppo.async_learner)
        executor = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ppo-learner")
            if use_async
            else None
        )

        pending_future: concurrent.futures.Future[dict[str, float]] | None = None
        pending_iter_info: tuple[int, int, dict[str, float]] | None = None
        pending_sfl_metrics: dict[str, float] = {}
        pending_audit_metrics: dict[str, float] = (
            dict(self.config_audit.get("audit_metrics", {}))
            if not self._audit_logged
            else {}
        )
        print(format_config_audit_banner(self.config_audit), flush=True)
        prior_wall_s = self._load_prior_wall_s()
        start_wall = time.perf_counter()
        last_finalize_wall = start_wall
        iters_done = 0
        finalized_in_session = 0
        low_sps_streak = 0
        run_status = "completed"
        finish_reason = ""
        pending_milestones = sorted(
            int(m) for m in (self.cfg.milestone_steps or []) if int(m) > self.timesteps
        )
        probe_iv = max(0, int(self.cfg.probe_interval_steps))
        next_probe_step = ((self.timesteps // probe_iv) + 1) * probe_iv if probe_iv > 0 else 0
        periodic_eval_iv = max(0, int(getattr(self.cfg, "periodic_eval_interval_steps", 0) or 0))
        next_periodic_eval_step = (
            ((self.timesteps // periodic_eval_iv) + 1) * periodic_eval_iv
            if periodic_eval_iv > 0
            else 0
        )
        early_stop_tracker = PeriodicEvalEarlyStopTracker(
            min_h2h_wr=float(getattr(self.cfg, "periodic_eval_min_h2h_wr", 0.0) or 0.0),
            min_bt_elo=float(getattr(self.cfg, "periodic_eval_min_bt_elo", 0.0) or 0.0),
            patience=int(getattr(self.cfg, "periodic_eval_early_stop_patience", 0) or 0),
        )
        early_stop_requested = False

        if self._parent_checkpoint_payload is not None:
            self.telemetry.register_checkpoint(self._parent_checkpoint_payload)
        self.telemetry.start_run(
            display_name=self.cfg.run_name,
            experiment_group=self.cfg.experiment_group or None,
            tags=list(self.cfg.tags),
            is_scratch=self.cfg.is_scratch,
            total_timesteps=self.cfg.total_timesteps,
            max_wall_seconds=self.cfg.max_wall_seconds if self.cfg.max_wall_seconds > 0 else None,
            parent_policy_hash=self._parent_policy_hash,
            parent_run_id=self._parent_run_id,
            parent_relation=self._parent_relation,
            config=asdict(self.cfg),
        )
        if self.zoo is not None and len(self.zoo) > 0:
            self._push_zoo_snapshot(self.iteration, prior_wall_s)

        def _maybe_save_milestones(step_now: int, iter_now: int) -> None:
            nonlocal next_probe_step
            probe_due = probe_iv > 0 and step_now >= next_probe_step
            probe_target = next_probe_step if probe_due else 0
            while probe_iv > 0 and step_now >= next_probe_step:
                probe_target = next_probe_step
                next_probe_step += probe_iv

            saved_probe_ckpt = False
            while pending_milestones and step_now >= pending_milestones[0]:
                ms = pending_milestones.pop(0)
                ms_dir = self.checkpoints_dir / f"milestone_{ms:012d}"
                trigger_probe = probe_due and (not saved_probe_ckpt) and (not pending_milestones or step_now < pending_milestones[0])
                self.save_checkpoint(
                    async_io=True,
                    target_dir=ms_dir,
                    prune=False,
                    step_override=step_now,
                    iter_override=iter_now,
                    launch_probe=trigger_probe,
                )
                if trigger_probe:
                    saved_probe_ckpt = True
                print(f"  -> queued milestone checkpoint target={ms:,} (step={step_now:,})")

            if probe_due and not saved_probe_ckpt:
                probe_dir = self.checkpoints_dir / f"probe_{probe_target:012d}"
                self.save_checkpoint(
                    async_io=True,
                    target_dir=probe_dir,
                    prune=False,
                    step_override=step_now,
                    iter_override=iter_now,
                    launch_probe=True,
                )
                print(f"  -> queued periodic probe checkpoint target={probe_target:,} (step={step_now:,})")

        def _maybe_run_periodic_eval(step_now: int, iter_now: int) -> None:
            nonlocal next_periodic_eval_step, last_finalize_wall, low_sps_streak
            nonlocal early_stop_requested, run_status, finish_reason
            if periodic_eval_iv <= 0 or step_now < next_periodic_eval_step:
                return
            eval_target = next_periodic_eval_step
            while step_now >= next_periodic_eval_step:
                eval_target = next_periodic_eval_step
                next_periodic_eval_step += periodic_eval_iv

            eval_dev = resolve_periodic_eval_device(
                self.cfg.periodic_eval_device, runner_is_cuda=self.is_cuda
            )
            # Drain in-flight physics & GPU streams so periodic eval runs on an idle GPU
            for g in range(self.num_groups):
                if self._second_half_in_flight[g]:
                    self.groups[g].sync()
                    self._second_half_in_flight[g] = False
            if self.is_cuda:
                if self.infer_stream is not None:
                    self.infer_stream.synchronize()
                if self.learn_stream is not None:
                    self.learn_stream.synchronize()
                if eval_dev == "cuda":
                    torch.cuda.empty_cache()

            eval_ckpt_dir = self.checkpoints_dir / f"periodic_eval_{eval_target:012d}"
            self.save_checkpoint(
                async_io=False,
                target_dir=eval_ckpt_dir,
                prune=False,
                step_override=step_now,
                iter_override=iter_now,
            )

            repo_root = Path(__file__).resolve().parents[2]
            eval_dir = self.output_dir / "periodic_evals"
            report_path = eval_dir / f"eval_step_{eval_target:012d}.json"
            log_path = eval_dir / f"eval_step_{eval_target:012d}.log"
            display_step = int(self.cfg.periodic_eval_display_step_offset) + int(step_now)
            h2h_ref = self.cfg.periodic_eval_h2h_bundle or self.cfg.ppo.init_from_bundle
            if h2h_ref and not Path(h2h_ref).exists():
                h2h_ref = None
            push_tel = bool(self.cfg.periodic_eval_push_telemetry and self.telemetry.enabled)
            cmd = build_periodic_eval_command(
                repo_root=repo_root,
                bundle_dir=eval_ckpt_dir,
                report_out=report_path,
                ledger_dir=self.cfg.periodic_eval_ledger_dir,
                display_step=display_step,
                h2h_bundle=h2h_ref,
                seed_pairs=self.cfg.periodic_eval_seed_pairs,
                h2h_pairs=self.cfg.periodic_eval_h2h_pairs,
                regulation_seconds=self.cfg.periodic_eval_regulation_seconds,
                workers=self.cfg.periodic_eval_workers,
                device=eval_dev,
                snapshot_out=self.cfg.periodic_eval_snapshot_out,
                push_telemetry=push_tel,
            )
            print(
                f"  -> [PERIODIC EVAL] step={step_now:,} (display_step={display_step:,}) "
                f"device={eval_dev} h2h={'yes' if h2h_ref else 'no'} ...",
                flush=True,
            )
            ok, eval_metrics, err = run_periodic_eval_subprocess(
                cmd,
                cwd=repo_root,
                log_path=log_path,
                report_path=report_path,
                timeout_s=float(self.cfg.periodic_eval_timeout_seconds),
            )
            if ok:
                eval_row: dict[str, float] = {
                    "iteration": float(iter_now),
                    "timesteps": float(step_now),
                    "wall_s": prior_wall_s + (time.perf_counter() - start_wall),
                    **eval_metrics,
                }
                self._record_metrics(eval_row)
                elo_s = (
                    f"1v1_elo={eval_metrics['eval/1v1_bt_elo']:.1f}"
                    if "eval/1v1_bt_elo" in eval_metrics
                    else "1v1_elo=n/a"
                )
                h2h_s = (
                    f"h2h={eval_metrics['eval/1v1_h2h_wr'] * 100.0:.1f}%"
                    if "eval/1v1_h2h_wr" in eval_metrics
                    else "h2h=n/a"
                )
                rip_s = (
                    f"ripple={eval_metrics['eval/1v1_ripple_wr'] * 100.0:.1f}%"
                    if "eval/1v1_ripple_wr" in eval_metrics
                    else ""
                )
                print(
                    f"  <- [PERIODIC EVAL DONE] step={step_now:,} | {elo_s} {h2h_s} {rip_s} "
                    f"({eval_metrics.get('eval/wall_s', 0.0):.1f}s)",
                    flush=True,
                )
                dec = early_stop_tracker.update(eval_metrics)
                if dec.alert:
                    print(f"  !! [PERIODIC EVAL ALERT] {dec.reason}", flush=True)
                if dec.should_stop:
                    early_stop_requested = True
                    run_status = "early_stopped"
                    finish_reason = f"periodic_eval_early_stop: {dec.reason}"
                    print(f"  !! [PERIODIC EVAL EARLY STOP] {finish_reason}", flush=True)
            else:
                print(f"  [warn] periodic eval failed at step={step_now:,}: {err}", flush=True)

            # Reset SPS timer so the synchronous eval pause never trips the low-SPS watchdog
            last_finalize_wall = time.perf_counter()
            low_sps_streak = 0

        def _check_sps_watchdog(iter_num: int, overall_sps: float) -> None:
            nonlocal finalized_in_session, low_sps_streak
            finalized_in_session += 1
            min_sps = float(self.cfg.ppo.min_steady_sps)
            if min_sps <= 0.0 or finalized_in_session <= 5:
                return
            if overall_sps < min_sps:
                low_sps_streak += 1
                if low_sps_streak >= 3:
                    raise RuntimeError(
                        f"Low-SPS watchdog tripped at iter {iter_num}: "
                        f"overall_sps={overall_sps:,.0f} < min_steady_sps={min_sps:,.0f} "
                        "for 3 consecutive iterations (check for torch.compile recompilation or CPU starvation)."
                    )
            else:
                low_sps_streak = 0

        def _finalize_pending() -> None:
            nonlocal pending_future, pending_iter_info, last_finalize_wall, pending_sfl_metrics, pending_audit_metrics
            if pending_future is None or pending_iter_info is None:
                return
            learn_metrics = pending_future.result()
            p_iter, p_ts, col_metrics = pending_iter_info
            now = time.perf_counter()
            iter_wall = now - last_finalize_wall
            last_finalize_wall = now
            self._sync_actor_weights_to_infer()

            row: dict[str, float] = {
                "iteration": float(p_iter),
                "timesteps": float(p_ts),
                "wall_s": prior_wall_s + (time.perf_counter() - start_wall),
                "perf/overall_sps": self.timesteps_per_iter / max(iter_wall, 1e-9),
                "perf/consume_sps": self.timesteps_per_iter
                / max(learn_metrics["ppo/update_ms"] / 1000.0, 1e-9),
                **col_metrics,
                **learn_metrics,
                **pending_sfl_metrics,
                **pending_audit_metrics,
            }
            if pending_sfl_metrics:
                pending_sfl_metrics = {}
            if pending_audit_metrics:
                pending_audit_metrics = {}
                self._audit_logged = True
            history.append(row)
            self._record_metrics(row)

            if self.cfg.log_interval_iters > 0 and (p_iter % self.cfg.log_interval_iters == 0):
                plast_str = ""
                if "plasticity/actor_effective_rank" in row:
                    plast_str = (
                        f" | plast a_rk={row['plasticity/actor_effective_rank']:.1f} "
                        f"a_drm={row['plasticity/actor_dormant_frac']:.2f} "
                        f"a_drm_ffn={row.get('plasticity/actor_dormant_ffn', 0.0):.2f} "
                        f"c_rk={row['plasticity/critic_effective_rank']:.1f} "
                        f"c_drm={row['plasticity/critic_dormant_frac']:.2f} "
                        f"c_drm_ffn={row.get('plasticity/critic_dormant_ffn', 0.0):.2f}"
                    )
                if "plasticity/critic_redo_recycled" in row:
                    plast_str += f" redo={int(row['plasticity/critic_redo_recycled'])}"
                extra_str = ""
                if "ppo/critic_grad_norm" in row:
                    extra_str += (
                        f" c_gn={row['ppo/critic_grad_norm']:.2f}"
                        f"({row.get('ppo/critic_clip_frac', 0.0):.2f})"
                    )
                if row.get("ppo/kl_prior_coef", 0.0) > 0.0:
                    extra_str += f" klp={row.get('ppo/kl_prior', 0.0):.4f}"
                if row.get("ppo/actor_frozen", 0.0) > 0.5:
                    extra_str += " | CRITIC_WARMUP"
                elif row.get("ppo/kl_prior_coef", 0.0) > 0.0:
                    extra_str += (
                        f" | kl_p={row['ppo/kl_prior']:.3f}({row['ppo/kl_prior_coef']:.3f})"
                    )
                if row.get("ppo/kl_kickstart_coef", 0.0) > 0.0:
                    extra_str += (
                        f" | ks={row['ppo/kl_kickstart']:.3f}({row['ppo/kl_kickstart_coef']:.3f})"
                    )
                print(
                    f"[iter {p_iter:5d} | steps {p_ts:10,d}] "
                    f"sps={row['perf/overall_sps']:8,.0f} "
                    f"(col={row['perf/collect_sps']:8,.0f}, lrn={row['perf/consume_sps']:8,.0f}) | "
                    f"ev_s={row['ppo/ev_sparse']:+.3f} ev_h={row['ppo/ev_shape']:+.3f} | "
                    f"gpm={row['ppo/goals_per_min']:.2f} kl={row['ppo/approx_kl']:.4f} "
                    f"ent={row['ppo/entropy']:.2f} ec={row['ppo/ent_coef']:.4f} "
                    f"lam={row['ppo/shape_lambda']:.2f} g_s={row['ppo/gamma_sparse']:.4f}"
                    f"{extra_str}{plast_str}"
                )

            _maybe_save_milestones(p_ts, p_iter)
            if self.cfg.checkpoint_interval_iters > 0 and (
                p_iter % self.cfg.checkpoint_interval_iters == 0
            ):
                self.save_checkpoint(async_io=True)
                print(f"  -> queued async checkpoint step={self.timesteps:,}")

            self._maybe_update_league(p_iter, p_ts, wall_s=row["wall_s"])
            _check_sps_watchdog(p_iter, row["perf/overall_sps"])
            _maybe_run_periodic_eval(p_ts, p_iter)

            pending_future = None
            pending_iter_info = None

        _force_sync_next_learn = bool(
            self.exit_phase is not None
            and self.exit_buffer is not None
            and self.exit_buffer.size > 0
            and self.is_cuda
            and self.learner._use_step_graphs
        )

        try:
            while self.timesteps < self.cfg.total_timesteps:
                if max_iterations is not None and iters_done >= max_iterations:
                    break
                if (
                    self.cfg.max_wall_seconds > 0.0
                    and (time.perf_counter() - start_wall) >= self.cfg.max_wall_seconds
                ):
                    break

                iter_t0 = time.perf_counter()
                slot_idx = self.iteration % 2
                col_metrics = self._collect_rollout(slot_idx)

                self.iteration += 1
                self.timesteps += self.timesteps_per_iter
                iters_done += 1

                # Wait for previous 1-lag learner update before launching next & syncing weights
                _finalize_pending()
                if early_stop_requested:
                    break

                do_plast = (
                    self.cfg.ppo.plasticity_log_interval > 0
                    and (self.iteration % self.cfg.ppo.plasticity_log_interval == 0)
                )
                do_redo = (
                    bool(getattr(self.cfg.ppo, "redo_enabled", False))
                    and int(getattr(self.cfg.ppo, "redo_interval_iters", 0)) > 0
                    and (self.iteration % int(self.cfg.ppo.redo_interval_iters) == 0)
                )
                lam_override = (
                    float(shape_lambda_fn(self.iteration, self.timesteps))
                    if shape_lambda_fn is not None
                    else None
                )

                sync_for_graph_capture = bool(
                    self.exit_phase is not None
                    and (
                        _force_sync_next_learn
                        or self.learner.needs_graph_capture(self.timesteps)
                    )
                )

                if executor is not None and not sync_for_graph_capture:
                    pending_future = executor.submit(
                        self._run_learner_on_slot,
                        slot_idx,
                        self.timesteps,
                        do_plast,
                        lam_override,
                        do_redo,
                    )
                    pending_iter_info = (self.iteration, self.timesteps, col_metrics)
                else:
                    was_sync_recapture = sync_for_graph_capture
                    _force_sync_next_learn = False
                    learn_metrics = self._run_learner_on_slot(
                        slot_idx, self.timesteps, do_plast, lam_override, do_redo
                    )
                    self._sync_actor_weights_to_infer()
                    iter_wall = time.perf_counter() - iter_t0
                    row = {
                        "iteration": float(self.iteration),
                        "timesteps": float(self.timesteps),
                        "wall_s": prior_wall_s + (time.perf_counter() - start_wall),
                        "perf/overall_sps": self.timesteps_per_iter / max(iter_wall, 1e-9),
                        "perf/consume_sps": self.timesteps_per_iter
                        / max(learn_metrics["ppo/update_ms"] / 1000.0, 1e-9),
                        **col_metrics,
                        **learn_metrics,
                        **pending_sfl_metrics,
                        **pending_audit_metrics,
                    }
                    if pending_sfl_metrics:
                        pending_sfl_metrics = {}
                    if pending_audit_metrics:
                        pending_audit_metrics = {}
                        self._audit_logged = True
                    history.append(row)
                    self._record_metrics(row)
                    if self.cfg.log_interval_iters > 0 and (
                        self.iteration % self.cfg.log_interval_iters == 0
                    ):
                        plast_str = ""
                        if "plasticity/actor_effective_rank" in row:
                            plast_str = (
                                f" | plast a_rk={row['plasticity/actor_effective_rank']:.1f} "
                                f"a_drm={row['plasticity/actor_dormant_frac']:.2f} "
                                f"a_drm_ffn={row.get('plasticity/actor_dormant_ffn', 0.0):.2f} "
                                f"c_rk={row['plasticity/critic_effective_rank']:.1f} "
                                f"c_drm={row['plasticity/critic_dormant_frac']:.2f} "
                                f"c_drm_ffn={row.get('plasticity/critic_dormant_ffn', 0.0):.2f}"
                            )
                        if "plasticity/critic_redo_recycled" in row:
                            plast_str += f" redo={int(row['plasticity/critic_redo_recycled'])}"
                        c_gn_str = (
                            f" c_gn={row['ppo/critic_grad_norm']:.2f}"
                            f"({row.get('ppo/critic_clip_frac', 0.0):.2f})"
                            if "ppo/critic_grad_norm" in row
                            else ""
                        )
                        print(
                            f"[iter {self.iteration:5d} | steps {self.timesteps:10,d}] "
                            f"sps={row['perf/overall_sps']:8,.0f} "
                            f"ev_s={row['ppo/ev_sparse']:+.3f} ev_h={row['ppo/ev_shape']:+.3f} "
                            f"kl={row['ppo/approx_kl']:.4f} ent={row['ppo/entropy']:.2f} "
                            f"lam={row['ppo/shape_lambda']:.2f}{c_gn_str}{plast_str}"
                        )
                    _maybe_save_milestones(self.timesteps, self.iteration)
                    if self.cfg.checkpoint_interval_iters > 0 and (
                        self.iteration % self.cfg.checkpoint_interval_iters == 0
                    ):
                        self.save_checkpoint(async_io=True)
                    self._maybe_update_league(self.iteration, self.timesteps, wall_s=row["wall_s"])
                    if was_sync_recapture:
                        last_finalize_wall = time.perf_counter()
                        low_sps_streak = 0
                    else:
                        _check_sps_watchdog(self.iteration, row["perf/overall_sps"])
                    _maybe_run_periodic_eval(self.timesteps, self.iteration)
                    if early_stop_requested:
                        break

                if (
                    self.sfl_manager is not None
                    and bool(self.cfg.curriculum.sfl_enabled)
                    and int(self.cfg.curriculum.sfl_interval_iters) > 0
                    and self.iteration > 0
                    and (self.iteration % int(self.cfg.curriculum.sfl_interval_iters) == 0)
                ):
                    # Drain pending learner & SimGroup steps cleanly; zero CUDA-graph disruption!
                    _finalize_pending()
                    for g in range(self.num_groups):
                        if self._second_half_in_flight[g]:
                            self.groups[g].sync()
                            self._second_half_in_flight[g] = False
                    if self.is_cuda:
                        if self.infer_stream is not None:
                            self.infer_stream.synchronize()
                        if self.learn_stream is not None:
                            self.learn_stream.synchronize()
                    probe_threads = min(16, max(4, _detect_cgroup_cpus()))
                    # Load up to 3 hardest active GPU Zoo opponents per mode (prefers seed/exploiter)
                    group_probe_opps: list[list[ActorCriticEntityTx]] | None = None
                    if self.zoo is not None and len(self.zoo) > 0:
                        loaded_cache: dict[str, ActorCriticEntityTx] = {}
                        group_probe_opps = []
                        for ts_g in self.group_team_sizes:
                            elig = [
                                e for e in self.zoo.entries.values()
                                if e.kind in ("seed", "exploiter", "historical")
                                and e.bundle_path
                                and Path(str(e.bundle_path)).is_dir()
                                and (not e.supported_modes or ts_g in e.supported_modes)
                            ]
                            # Prefer strong external seeds & exploiters, ranked hardest-first (lowest Main WR)
                            elig.sort(
                                key=lambda e: (
                                    0 if e.kind in ("seed", "exploiter") else 1,
                                    float((e.mode_stats.get(ts_g) or {}).get("ema_winrate", e.ema_winrate)),
                                )
                            )
                            m_opps: list[ActorCriticEntityTx] = []
                            for e in elig[:3]:
                                bp = str(e.bundle_path)
                                if bp not in loaded_cache:
                                    om, _, _ = load_checkpoint_bundle(
                                        bp, device=self.device, load_train_state=False
                                    )
                                    if self.use_bf16_infer:
                                        om.actor_trunk = om.actor_trunk.to(dtype=torch.bfloat16)
                                    om.eval()
                                    for p_o in om.parameters():
                                        p_o.requires_grad_(False)
                                    loaded_cache[bp] = om
                                m_opps.append(loaded_cache[bp])
                            group_probe_opps.append(m_opps)
                    sfl_summary = self.sfl_manager.refresh(
                        self.groups,
                        self.infer_actor,
                        self.device,
                        group_opponent_models=group_probe_opps,
                        use_bf16=self.cfg.ppo.use_bf16,
                        probe_threads=probe_threads,
                    )
                    if group_probe_opps is not None:
                        del group_probe_opps
                    if self.is_cuda:
                        torch.cuda.synchronize(self.device)
                    # Reset SPS watchdog timer so periodic SFL scoring pause never false-triggers
                    last_finalize_wall = time.perf_counter()
                    low_sps_streak = 0

                    # Attach SFL scalars onto the next finalized iteration's telemetry row (no duplicate-iter PK collision!)
                    pending_sfl_metrics = {
                        "curriculum/sfl_mean_learnability": float(sfl_summary["mean_learnability"]),
                        "curriculum/sfl_decisive_frac": float(sfl_summary["mean_decisive_frac"]),
                        "curriculum/sfl_wall_s": float(sfl_summary["wall_s"]),
                        "curriculum/sfl_refresh_count": float(self.sfl_manager.refresh_count),
                    }
                    mode_parts: list[str] = []
                    for m_key, m_st in sfl_summary["per_mode"].items():
                        pending_sfl_metrics[f"curriculum/sfl_{m_key}_learnability"] = float(m_st["mean_learnability"])
                        pending_sfl_metrics[f"curriculum/sfl_{m_key}_decisive_frac"] = float(m_st["decisive_frac"])
                        top_b = sorted(
                            m_st["bucket_shares"].items(), key=lambda kv: kv[1], reverse=True
                        )[:3]
                        top_b_str = ",".join(f"{k}:{v*100:.0f}%" for k, v in top_b)
                        mode_parts.append(
                            f"{m_key}(L={m_st['mean_learnability']:.3f},dec={m_st['decisive_frac']*100:.0f}%,zoo={m_st.get('num_probe_opponents',0)},top=[{top_b_str}])"
                        )
                    with (self.output_dir / "sfl_history.jsonl").open("a", encoding="utf-8") as sfh:
                        sfh.write(
                            json.dumps(
                                {
                                    "iteration": int(self.iteration),
                                    "timesteps": int(self.timesteps),
                                    **sfl_summary,
                                },
                                sort_keys=True,
                            )
                            + "\n"
                        )
                    print(
                        f"[SFL #{sfl_summary['refresh_count']} step={self.timesteps:,} iter={self.iteration}] "
                        f"L={sfl_summary['mean_learnability']:.3f} dec={sfl_summary['mean_decisive_frac']*100:.1f}% "
                        f"wall={sfl_summary['wall_s']:.2f}s | {' | '.join(mode_parts)}",
                        flush=True,
                    )

                if self.exit_phase is not None and self.exit_phase.should_trigger(self.timesteps):
                    # 1) Drain all async learner, checkpoint I/O, and SimGroup work before ExIt phase
                    _finalize_pending()
                    self._drain_checkpoint_io(announce=False)
                    for g in range(self.num_groups):
                        if self._second_half_in_flight[g]:
                            self.groups[g].sync()
                            self._second_half_in_flight[g] = False
                    if self.is_cuda:
                        if self.infer_stream is not None:
                            self.infer_stream.synchronize()
                        if self.learn_stream is not None:
                            self.learn_stream.synchronize()

                    # Release ALL captured CUDA graphs (learner + main infer + Zoo BMM/slots) BEFORE ExIt
                    # allocates search/eval buffers and calls torch.cuda.empty_cache(), preventing
                    # CUDA_ERROR_ILLEGAL_ADDRESS on post-ExIt infer_stream graph replays.
                    self.learner.invalidate_step_graphs()
                    self.unified_slot.invalidate_graphs()
                    if self.router is not None:
                        self.router.invalidate_graphs()
                    if self.is_cuda:
                        torch.cuda.synchronize(self.device)

                    # 2) Run periodic PPG-ExIt phase (collect -> search -> actor KL refine -> H2H gate)
                    exit_metrics = self.exit_phase.run_phase(
                        learner=self.learner,
                        current_step=self.timesteps,
                        current_iter=self.iteration,
                        exit_buffer=self.exit_buffer,
                        parent_policy_hash=self._parent_policy_hash,
                    )

                    # 3) Invalidate all captured CUDA graphs (defense-in-depth after ExIt) & sync actor weights
                    # Run the single next learner step synchronously so CUDA graph recapture on learn_stream
                    # never overlaps with infer_stream graph replays (which share CUDAGenerator capture state).
                    self.learner.invalidate_step_graphs()
                    self.unified_slot.invalidate_graphs()
                    if self.router is not None:
                        self.router.invalidate_graphs()
                    if self.is_cuda and self.learner._use_step_graphs:
                        _force_sync_next_learn = True
                    if self.is_cuda:
                        torch.cuda.synchronize(self.device)
                    self._sync_actor_weights_to_infer()
                    if self.is_cuda and self.infer_stream is not None:
                        self.infer_stream.synchronize()

                    # 4) Reset SPS watchdog timers/streak so ExIt wall time never false-triggers
                    last_finalize_wall = time.perf_counter()
                    low_sps_streak = 0

                    # 5) Record exit_metrics to metrics.jsonl & print crisp summary
                    exit_row: dict[str, Any] = {
                        "event": "exit_phase",
                        "step": int(self.timesteps),
                        "iter": int(self.iteration),
                        "timesteps": float(self.timesteps),
                        "iteration": float(self.iteration),
                        "wall_s": prior_wall_s + (time.perf_counter() - start_wall),
                        **exit_metrics,
                    }
                    self._record_metrics(exit_row)
                    acc_val = float(exit_metrics.get("exit/accepted", 1.0))
                    status_lbl = "ACCEPTED" if acc_val >= 0.5 else "ROLLED_BACK"
                    n_states = int(
                        exit_metrics.get(
                            "exit/roots_collected",
                            exit_metrics.get(
                                "exit/num_states", exit_metrics.get("exit/collected_states", 0)
                            ),
                        )
                    )
                    n_kept = int(exit_metrics.get("exit/roots_kept", n_states))
                    q_gain = float(
                        exit_metrics.get(
                            "exit/search_mean_q_gain", exit_metrics.get("exit/mean_q_gain", 0.0)
                        )
                    )
                    kl_pre = float(
                        exit_metrics.get(
                            "exit/refine_kl_anchor_end",
                            exit_metrics.get(
                                "exit/refine_kl_from_pre", exit_metrics.get("exit/kl_from_pre", 0.0)
                            ),
                        )
                    )
                    eval_on = float(exit_metrics.get("exit/eval_enabled", 1.0)) >= 0.5
                    wr = exit_metrics.get(
                        "exit/h2h_win_rate",
                        exit_metrics.get(
                            "exit/h2h_winrate", exit_metrics.get("exit/eval_winrate", float("nan"))
                        ),
                    )
                    h2h_n = int(exit_metrics.get("exit/h2h_games", 0))
                    wall_exit = float(
                        exit_metrics.get(
                            "exit/time_total_s",
                            exit_metrics.get(
                                "exit/phase_wall_s", exit_metrics.get("exit/total_wall_s", 0.0)
                            ),
                        )
                    )
                    wr_str = (
                        f" h2h_wr={float(wr):.3f}({h2h_n}g)"
                        if (eval_on and h2h_n > 0 and wr == wr)
                        else (f" h2h_wr={float(wr):.3f}" if (eval_on and wr == wr) else "")
                    )
                    print(
                        f"[EXIT step={self.timesteps:,} iter={self.iteration}] {status_lbl} | "
                        f"roots={n_kept}/{n_states} q_gain={q_gain:+.4f} kl_pre={kl_pre:.4f}"
                        f"{wr_str} wall={wall_exit:.1f}s",
                        flush=True,
                    )

            # Drain final 1-lag async update & any background checkpoint, then save final bundle synchronously
            _finalize_pending()
            self._drain_checkpoint_io(announce=False)
            self.save_checkpoint(async_io=False)
            if self.zoo is not None and len(self.zoo) > 0:
                self.zoo.save()
                self._push_zoo_snapshot(self.iteration, prior_wall_s + (time.perf_counter() - start_wall))
        except KeyboardInterrupt:
            run_status = "stopped"
            finish_reason = "KeyboardInterrupt"
            raise
        except Exception as exc:
            run_status = "failed"
            finish_reason = f"{type(exc).__name__}: {exc}"[:500]
            raise
        finally:
            if executor is not None:
                executor.shutdown(wait=True)
            self._drain_checkpoint_io(announce=False)
            if self._ckpt_executor is not None:
                self._ckpt_executor.shutdown(wait=True)
                self._ckpt_executor = None
            self._wait_diag_probes(timeout_s=120.0)
            self.telemetry.finish_run(status=run_status, reason=finish_reason)

        return history
