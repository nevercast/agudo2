from __future__ import annotations

import concurrent.futures
import copy
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch

from rl.config import TrainConfig, save_config
from rl.curriculum.dataset import load_snapshot_bank
from rl.curriculum.value_model import load_replay_value_model
from rl.models import (
    ActorCriticEntityTx,
    factored_active_axis_mask,
    sample_factored_gumbel_max,
    sample_masked_gumbel_max,
)
from rl.ppo.buffer import RolloutSlot
from rl.ppo.learner import PPOLearner
from rl.zoo.bundle import (
    BundleMeta,
    find_latest_bundle,
    load_checkpoint_bundle,
    save_checkpoint_bundle,
)
from rl.zoo.pool import PolicyZoo
from rl.zoo.router import ArenaPolicyRouter
from sim_core import ArenaSnapshot, GroupBuffers, make_sim_group, snapshot_summary


def _resolve_curriculum_for_group(
    cfg: TrainConfig,
    *,
    team_size: int,
    bank_path: str | None,
    kickoff_weight_override: float | None = None,
) -> tuple[list[float], list[ArenaSnapshot], dict[str, Any]]:
    """Validate and resolve per-group setter weights + optional mined snapshot bank."""
    cc = cfg.curriculum
    if kickoff_weight_override is not None:
        wk = float(kickoff_weight_override)
        wp = float(cc.procedural_weight)
        ws = max(0.0, 1.0 - wk - wp) if bank_path else 0.0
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
        min_floor = max(0.20, float(cc.min_kickoff_floor))
        if w_kick < min_floor - 1e-6:
            raise ValueError(
                f"Mixed curriculum violates permanent kickoff floor: normalized kickoff_weight={w_kick:.3f} "
                f"< required min_kickoff_floor={min_floor:.2f}. Keep kickoff >= 20% to preserve "
                "the full-game Nash equilibrium."
            )

    snapshots: list[ArenaSnapshot] = []
    bank_meta: dict[str, Any] = {}
    if bank_path:
        snapshots, bank_meta = load_snapshot_bank(bank_path)
        if not snapshots:
            raise ValueError(f"Loaded snapshot bank is empty: {bank_path}")
        matching = [
            s for s in snapshots if s.num_blue == team_size and s.num_orange == team_size
        ]
        if not matching:
            raise ValueError(
                f"Snapshot bank {bank_path} has 0 snapshots matching team_size={team_size}"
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
            "curriculum.snapshot_weight > 0 requires curriculum.snapshot_bank_path to be set"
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
    cgroup_max = Path("/sys/fs/cgroup/cpu.max")
    if cgroup_max.exists():
        try:
            parts = cgroup_max.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota_cpus = max(1, int(int(parts[0]) // int(parts[1])))
                cpu_cnt = min(cpu_cnt, quota_cpus)
        except OSError:
            pass
    return max(1, cpu_cnt)


class _CollectorGroupSlot:
    """Static VRAM inference buffers + optional CUDA Graph for one SimGroup."""

    def __init__(
        self,
        cpu_buf: GroupBuffers,
        infer_actor: ActorCriticEntityTx,
        device: torch.device,
        *,
        use_bf16: bool,
        use_cuda_graph: bool,
        infer_stream: torch.cuda.Stream | None,
    ) -> None:
        self.cpu_buf = cpu_buf
        self.infer_actor = infer_actor
        self.is_factored = bool(getattr(infer_actor, "is_factored", False))
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.obs_dtype = torch.bfloat16 if (use_bf16 and self.is_cuda) else torch.float32
        self.infer_stream = infer_stream
        self.graph: torch.cuda.CUDAGraph | None = None

        p_g, e_cnt, e_dim = cpu_buf.entities.shape
        n_act = cpu_buf.action_mask.shape[1]

        self.gpu_entities_f32 = torch.empty((p_g, e_cnt, e_dim), dtype=torch.float32, device=device)
        self.gpu_entities = torch.empty((p_g, e_cnt, e_dim), dtype=self.obs_dtype, device=device)
        self.gpu_entity_mask = torch.empty((p_g, e_cnt), dtype=torch.uint8, device=device)
        self.gpu_action_mask = torch.empty((p_g, n_act), dtype=torch.uint8, device=device)
        if self.is_factored:
            self.gpu_actions = torch.empty((p_g, 8), dtype=torch.int32, device=device)
            self.gpu_controls = torch.empty((p_g, 8), dtype=torch.float32, device=device)
        else:
            self.gpu_actions = torch.empty((p_g,), dtype=torch.int32, device=device)
            self.gpu_controls = None
        self.gpu_log_probs = torch.empty((p_g,), dtype=torch.float32, device=device)

        self.infer_done_event = torch.cuda.Event() if self.is_cuda else None

        if self.is_cuda and use_cuda_graph:
            self._capture_graph()

    @torch.no_grad()
    def _infer_body(self) -> None:
        self.gpu_entities.copy_(self.gpu_entities_f32.to(self.obs_dtype))
        logits = self.infer_actor.actor_logits(
            self.gpu_entities, self.gpu_entity_mask, self.gpu_action_mask
        )
        if self.is_factored:
            act_m = factored_active_axis_mask(self.gpu_entities, self.gpu_action_mask)
            bins, ctrls, log_probs = sample_factored_gumbel_max(logits, act_m)
            self.gpu_actions.copy_(bins)
            assert self.gpu_controls is not None
            self.gpu_controls.copy_(ctrls)
            self.gpu_log_probs.copy_(log_probs)
        else:
            actions, log_probs = sample_masked_gumbel_max(logits)
            self.gpu_actions.copy_(actions)
            self.gpu_log_probs.copy_(log_probs)

    def _capture_graph(self) -> None:
        assert self.infer_stream is not None
        self.gpu_entities_f32.zero_()
        self.gpu_entity_mask.fill_(1)
        self.gpu_action_mask.fill_(1)
        with torch.cuda.stream(self.infer_stream):
            for _ in range(3):
                self._infer_body()
        self.infer_stream.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.infer_stream):
            self._infer_body()
        self.infer_stream.synchronize()

    @torch.no_grad()
    def launch_infer(
        self,
        rollout_slot: RolloutSlot,
        t: int,
        p_start: int,
        p_end: int,
        *,
        group_idx: int = 0,
        router: ArenaPolicyRouter | None = None,
    ) -> None:
        """Async H2D -> CUDA-graphed inference -> optional Zoo override -> D2H actions -> rollout write."""
        if self.is_cuda:
            assert self.infer_stream is not None
            with torch.cuda.stream(self.infer_stream):
                self.gpu_entities_f32.copy_(self.cpu_buf.entities, non_blocking=True)
                self.gpu_entity_mask.copy_(self.cpu_buf.entity_mask, non_blocking=True)
                self.gpu_action_mask.copy_(self.cpu_buf.action_mask, non_blocking=True)
                if self.graph is not None:
                    self.graph.replay()
                else:
                    self._infer_body()
                if router is not None and router.has_active_opponents:
                    if self.is_factored:
                        assert self.gpu_controls is not None
                        router.override_group_controls(
                            group_idx,
                            self.gpu_entities,
                            self.gpu_entity_mask,
                            self.gpu_action_mask,
                            self.gpu_controls,
                        )
                    else:
                        router.override_group_actions(
                            group_idx,
                            self.gpu_entities,
                            self.gpu_entity_mask,
                            self.gpu_action_mask,
                            self.gpu_actions,
                        )
                # Copy ONLY actions/controls D2H (log_probs stay in VRAM!)
                if self.is_factored:
                    assert self.gpu_controls is not None
                    self.cpu_buf.controls.copy_(self.gpu_controls, non_blocking=True)
                else:
                    self.cpu_buf.actions.copy_(self.gpu_actions, non_blocking=True)
                # Write obs + actions + log_probs into active VRAM RolloutSlot
                rollout_slot.write_obs_and_action(
                    t,
                    p_start,
                    p_end,
                    self.gpu_entities,
                    self.gpu_entity_mask,
                    self.gpu_action_mask,
                    self.gpu_actions,
                    self.gpu_log_probs,
                )
                self.infer_done_event.record(self.infer_stream)
            return

        # CPU fallback
        self.gpu_entities_f32.copy_(self.cpu_buf.entities)
        self.gpu_entity_mask.copy_(self.cpu_buf.entity_mask)
        self.gpu_action_mask.copy_(self.cpu_buf.action_mask)
        self._infer_body()
        if router is not None and router.has_active_opponents:
            if self.is_factored:
                assert self.gpu_controls is not None
                router.override_group_controls(
                    group_idx,
                    self.gpu_entities,
                    self.gpu_entity_mask,
                    self.gpu_action_mask,
                    self.gpu_controls,
                )
            else:
                router.override_group_actions(
                    group_idx,
                    self.gpu_entities,
                    self.gpu_entity_mask,
                    self.gpu_action_mask,
                    self.gpu_actions,
                )
        if self.is_factored:
            assert self.gpu_controls is not None
            self.cpu_buf.controls.copy_(self.gpu_controls)
        else:
            self.cpu_buf.actions.copy_(self.gpu_actions)
        rollout_slot.write_obs_and_action(
            t,
            p_start,
            p_end,
            self.gpu_entities,
            self.gpu_entity_mask,
            self.gpu_action_mask,
            self.gpu_actions,
            self.gpu_log_probs,
        )

    def sync_actions(self) -> None:
        """Event-only sync — NEVER calls torch.cuda.synchronize()."""
        if self.is_cuda:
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

        if cfg.sim.group_num_arenas is not None:
            self.group_num_arenas = [int(a) for a in cfg.sim.group_num_arenas]
            if len(self.group_num_arenas) != self.num_groups:
                raise ValueError(
                    f"sim.group_num_arenas length ({len(self.group_num_arenas)}) != num_groups ({self.num_groups})"
                )
        else:
            self.group_num_arenas = [int(cfg.sim.num_arenas_per_group)] * self.num_groups

        # Resolve per-group mixed curriculum state-setter & snapshot banks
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

        group_curricula = [
            _resolve_curriculum_for_group(
                cfg,
                team_size=self.group_team_sizes[g],
                bank_path=group_banks[g],
                kickoff_weight_override=group_ko[g],
            )
            for g in range(self.num_groups)
        ]
        self.curriculum_weights = group_curricula[0][0]
        if cfg.curriculum.group_snapshot_banks is None:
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

        threads_per_group = cfg.sim.num_threads_per_group
        if threads_per_group <= 0:
            cpu_cnt = _detect_cgroup_cpus()
            threads_per_group = max(1, min(min(self.group_num_arenas), cpu_cnt // self.num_groups))

        self.groups = []
        self.cpu_buffers: list[GroupBuffers] = []
        self.group_slices: list[tuple[int, int]] = []
        p_cursor = 0
        for g in range(self.num_groups):
            g_weights, g_snaps, _ = group_curricula[g]
            w_kick, w_proc, w_snap = g_weights
            mixed_active = (w_proc > 0.0) or (w_snap > 0.0)
            eff_max_ep_s = (
                float(cfg.curriculum.subgame_max_episode_seconds)
                if (mixed_active and cfg.curriculum.subgame_max_episode_seconds is not None)
                else float(cfg.sim.max_episode_seconds)
            )
            grp, buf = make_sim_group(
                num_arenas=self.group_num_arenas[g],
                team_size=self.group_team_sizes[g],
                base_seed=cfg.seed + g * 1_000_003,
                num_threads=threads_per_group,
                tick_skip=cfg.sim.tick_skip,
                action_delay=cfg.sim.action_delay,
                no_touch_seconds=cfg.sim.no_touch_seconds,
                max_episode_seconds=eff_max_ep_s,
                collision_meshes_dir=cfg.sim.collision_meshes_dir,
                pin_threads=cfg.sim.pin_threads,
                thread_affinity_offset=g * threads_per_group,
                light_mem_weight=cfg.sim.light_mem_weight,
                pin_memory=self.is_cuda,
                reward_cfg=cfg.sim.reward,
                use_direct_controls=self.is_factored,
            )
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

        # Build or resume live learner model + optimizers
        self.timesteps = 0
        self.iteration = 0
        latest = find_latest_bundle(self.checkpoints_dir) if cfg.resume else None
        if latest is not None:
            model, meta, train_state = load_checkpoint_bundle(
                latest, device=self.device, load_train_state=True
            )
            self.timesteps = meta.step
            self.iteration = meta.iteration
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
            self.learner = PPOLearner(
                model,
                cfg.ppo,
                self.device,
                phi_replay_model=phi_replay_model,
                phi_replay_weight=phi_replay_weight,
                kl_prior_model=kl_prior_model,
                step_dt=step_dt,
                warmup_origin_step=self.timesteps if reset_critic else 0,
            )
            if train_state:
                if train_state.get("actor_optimizer"):
                    self.learner.actor_optimizer.load_state_dict(train_state["actor_optimizer"])
                if not reset_critic and train_state.get("critic_optimizer"):
                    self.learner.critic_optimizer.load_state_dict(train_state["critic_optimizer"])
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
            model = ActorCriticEntityTx(cfg.model)
            if cfg.ppo.init_actor_from_bundle:
                src_model, src_meta, _ = load_checkpoint_bundle(
                    cfg.ppo.init_actor_from_bundle, device="cpu", load_train_state=False
                )
                model.actor_trunk.load_state_dict(src_model.actor_trunk.state_dict())
                model.actor_head.load_state_dict(src_model.actor_head.state_dict())
                del src_model
                print(
                    f"[INIT] Branched actor weights from {src_meta.run_name}@step{src_meta.step:,} "
                    f"into fresh step=0 run (critic freshly initialized!)",
                    flush=True,
                )
            self.learner = PPOLearner(
                model,
                cfg.ppo,
                self.device,
                phi_replay_model=phi_replay_model,
                phi_replay_weight=phi_replay_weight,
                kl_prior_model=kl_prior_model,
                step_dt=step_dt,
            )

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

        # Ping-pong VRAM RolloutSlots
        self.rollout_slots = [
            RolloutSlot(
                steps=self.steps_per_rollout,
                num_players=self.total_players,
                device=self.device,
                use_bf16_obs=cfg.ppo.use_bf16,
                action_dim=8 if self.is_factored else 1,
            )
            for _ in range(2)
        ]
        self.collect_done_events = [
            torch.cuda.Event() if self.is_cuda else None for _ in range(2)
        ]
        self.learn_done_event = torch.cuda.Event() if self.is_cuda else None

        self.group_slots = [
            _CollectorGroupSlot(
                cpu_buf=self.cpu_buffers[g],
                infer_actor=self.infer_actor,
                device=self.device,
                use_bf16=self.use_bf16_infer,
                use_cuda_graph=cfg.ppo.use_cuda_graph,
                infer_stream=self.infer_stream,
            )
            for g in range(self.num_groups)
        ]

        # Track in-flight second_half across iterations for zero-bubble ring overlap
        self._second_half_in_flight = [False] * self.num_groups
        self._metrics_path = self.output_dir / "metrics.jsonl"
        self._slot_train_masks: list[torch.Tensor | None] = [None, None]

        # Phase 3 / Gen-2: Policy Zoo + Matchmaking PFSP Per-Arena Opponent Router (+ optional external bots)
        self.zoo: PolicyZoo | None = None
        self.router: ArenaPolicyRouter | None = None
        if cfg.league.enabled:
            zoo_dir = Path(cfg.league.zoo_dir) if cfg.league.zoo_dir else (self.output_dir / "zoo")
            self.zoo = PolicyZoo(zoo_dir, max_size=cfg.league.max_zoo_size)
            for bpath in cfg.league.seed_bundles:
                self.zoo.register_bundle(bpath, kind="seed", added_iter=self.iteration)
            for ext_name in cfg.league.external_opponents:
                self.zoo.register_external(ext_name)
            self.router = ArenaPolicyRouter(
                num_groups=self.num_groups,
                arenas_per_group=self.group_num_arenas[0],
                team_size=self.group_team_sizes[0],
                group_team_sizes=self.group_team_sizes,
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
                )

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
        slot.reset()
        has_any_opp = (
            self.router is not None
            and (self.router.has_active_opponents or self.router.has_active_external)
        )
        self._slot_train_masks[slot_idx] = (
            self.router.train_player_mask.clone() if has_any_opp else None
        )
        zoo_goals_for = 0
        zoo_goals_against = 0

        # Drain any prior second_half before starting rollout t = 0
        for g in range(self.num_groups):
            if self._second_half_in_flight[g]:
                self.groups[g].sync()
                self._second_half_in_flight[g] = False

        # Ring-overlapped collection over T steps
        # Note: step_result for step t is written when group g's second_half completes.
        pending_step_t = [-1] * self.num_groups

        def _finish_second_half(g: int) -> None:
            nonlocal zoo_goals_for, zoo_goals_against
            if not self._second_half_in_flight[g]:
                return
            boot_count = self.groups[g].sync()
            self._second_half_in_flight[g] = False
            prev_t = pending_step_t[g]
            p_start, p_end = self.group_slices[g]
            buf = self.cpu_buffers[g]
            if has_any_opp and self.router is not None and self.zoo is not None:
                gf, ga = self.router.record_step_goals(g, buf.rewards, buf.terminals, self.zoo)
                zoo_goals_for += gf
                zoo_goals_against += ga
            if self.is_cuda:
                assert self.infer_stream is not None
                with torch.cuda.stream(self.infer_stream):
                    slot.write_step_result(
                        prev_t,
                        p_start,
                        p_end,
                        buf.rewards,
                        buf.terminals,
                        boot_count,
                        buf.boot_indices,
                        buf.boot_entities,
                        buf.boot_entity_mask,
                    )
            else:
                slot.write_step_result(
                    prev_t,
                    p_start,
                    p_end,
                    buf.rewards,
                    buf.terminals,
                    boot_count,
                    buf.boot_indices,
                    buf.boot_entities,
                    buf.boot_entity_mask,
                )

        for t in range(self.steps_per_rollout):
            for g in range(self.num_groups):
                _finish_second_half(g)

                p_start, p_end = self.group_slices[g]
                ext_cap = (
                    self.router.capture_external_states(
                        g, self.groups[g], self.cpu_buffers[g].action_mask
                    )
                    if (self.router is not None and self.router.has_active_external)
                    else []
                )
                self.groups[g].step_first_half_async()
                self.group_slots[g].launch_infer(
                    slot, t, p_start, p_end, group_idx=g, router=self.router
                )
                # Overlap batched external-bot inference with RocketSim first-half & GPU infer!
                ext_ov = (
                    self.router.infer_external_overrides(
                        ext_cap, use_direct_controls=self.is_factored
                    )
                    if (ext_cap and self.router is not None)
                    else []
                )
                self.group_slots[g].sync_actions()
                if ext_ov and self.router is not None:
                    self.router.apply_external_overrides(
                        ext_ov, self.cpu_buffers[g], use_direct_controls=self.is_factored
                    )
                self.groups[g].sync()
                self.groups[g].step_second_half_async()
                self._second_half_in_flight[g] = True
                pending_step_t[g] = t

        # Finish final step's second_half for all groups and write horizon bootstrap obs
        for g in range(self.num_groups):
            _finish_second_half(g)
            p_start, p_end = self.group_slices[g]
            buf = self.cpu_buffers[g]
            if self.is_cuda:
                assert self.infer_stream is not None
                with torch.cuda.stream(self.infer_stream):
                    slot.write_horizon(p_start, p_end, buf.entities, buf.entity_mask)
            else:
                slot.write_horizon(p_start, p_end, buf.entities, buf.entity_mask)

        if self.is_cuda:
            assert self.infer_stream is not None
            self.collect_done_events[slot_idx].record(self.infer_stream)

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
    ) -> dict[str, float]:
        slot = self.rollout_slots[slot_idx]
        train_mask = self._slot_train_masks[slot_idx]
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
                    compute_plasticity=compute_plasticity,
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
            compute_plasticity=compute_plasticity,
        )

    def _maybe_update_league(self, completed_iter: int, completed_steps: int) -> None:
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
            )
            active_ids = self.router.active_entry_ids
            self.zoo.register_bundle(
                snap_dir,
                kind="historical",
                added_iter=completed_iter,
                protected_ids=active_ids,
                supported_modes=sorted(set(self.group_team_sizes)),
            )
            promoted = True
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
            )

    def save_checkpoint(self) -> BundleMeta:
        bundle_dir = self.checkpoints_dir / f"step_{self.timesteps:012d}"
        meta = save_checkpoint_bundle(
            bundle_dir,
            self.learner.model,
            step=self.timesteps,
            iteration=self.iteration,
            run_name=self.cfg.run_name,
            actor_optimizer=self.learner.actor_optimizer,
            critic_optimizer=self.learner.critic_optimizer,
        )
        # Prune old checkpoints beyond keep_last_checkpoints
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
        return meta

    def _record_metrics(self, row: dict[str, Any]) -> None:
        with self._metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")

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
        start_wall = time.perf_counter()
        last_finalize_wall = start_wall
        iters_done = 0
        finalized_in_session = 0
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
            nonlocal pending_future, pending_iter_info, last_finalize_wall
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
                "wall_s": time.perf_counter() - start_wall,
                "perf/overall_sps": self.timesteps_per_iter / max(iter_wall, 1e-9),
                "perf/consume_sps": self.timesteps_per_iter
                / max(learn_metrics["ppo/update_ms"] / 1000.0, 1e-9),
                **col_metrics,
                **learn_metrics,
            }
            history.append(row)
            self._record_metrics(row)

            if self.cfg.log_interval_iters > 0 and (p_iter % self.cfg.log_interval_iters == 0):
                plast_str = ""
                if "plasticity/actor_effective_rank" in row:
                    plast_str = (
                        f" | plast a_rk={row['plasticity/actor_effective_rank']:.1f} "
                        f"a_drm={row['plasticity/actor_dormant_frac']:.2f} "
                        f"c_rk={row['plasticity/critic_effective_rank']:.1f} "
                        f"c_drm={row['plasticity/critic_dormant_frac']:.2f}"
                    )
                extra_str = ""
                if row.get("ppo/actor_frozen", 0.0) > 0.5:
                    extra_str += " | CRITIC_WARMUP"
                elif row.get("ppo/kl_prior_coef", 0.0) > 0.0:
                    extra_str += (
                        f" | kl_p={row['ppo/kl_prior']:.3f}({row['ppo/kl_prior_coef']:.3f})"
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

            if self.cfg.checkpoint_interval_iters > 0 and (
                p_iter % self.cfg.checkpoint_interval_iters == 0
            ):
                meta = self.save_checkpoint()
                print(f"  -> saved checkpoint step={meta.step:,} hash={meta.policy_hash[:12]}")

            self._maybe_update_league(p_iter, p_ts)
            _check_sps_watchdog(p_iter, row["perf/overall_sps"])

            pending_future = None
            pending_iter_info = None

        try:
            while self.timesteps < self.cfg.total_timesteps:
                if max_iterations is not None and iters_done >= max_iterations:
                    break

                iter_t0 = time.perf_counter()
                slot_idx = self.iteration % 2
                col_metrics = self._collect_rollout(slot_idx)

                self.iteration += 1
                self.timesteps += self.timesteps_per_iter
                iters_done += 1

                # Wait for previous 1-lag learner update before launching next & syncing weights
                _finalize_pending()

                do_plast = (
                    self.cfg.ppo.plasticity_log_interval > 0
                    and (self.iteration % self.cfg.ppo.plasticity_log_interval == 0)
                )
                lam_override = (
                    float(shape_lambda_fn(self.iteration, self.timesteps))
                    if shape_lambda_fn is not None
                    else None
                )

                if executor is not None:
                    pending_future = executor.submit(
                        self._run_learner_on_slot,
                        slot_idx,
                        self.timesteps,
                        do_plast,
                        lam_override,
                    )
                    pending_iter_info = (self.iteration, self.timesteps, col_metrics)
                else:
                    learn_metrics = self._run_learner_on_slot(
                        slot_idx, self.timesteps, do_plast, lam_override
                    )
                    self._sync_actor_weights_to_infer()
                    iter_wall = time.perf_counter() - iter_t0
                    row = {
                        "iteration": float(self.iteration),
                        "timesteps": float(self.timesteps),
                        "wall_s": time.perf_counter() - start_wall,
                        "perf/overall_sps": self.timesteps_per_iter / max(iter_wall, 1e-9),
                        "perf/consume_sps": self.timesteps_per_iter
                        / max(learn_metrics["ppo/update_ms"] / 1000.0, 1e-9),
                        **col_metrics,
                        **learn_metrics,
                    }
                    history.append(row)
                    self._record_metrics(row)
                    if self.cfg.log_interval_iters > 0 and (
                        self.iteration % self.cfg.log_interval_iters == 0
                    ):
                        print(
                            f"[iter {self.iteration:5d} | steps {self.timesteps:10,d}] "
                            f"sps={row['perf/overall_sps']:8,.0f} "
                            f"ev_s={row['ppo/ev_sparse']:+.3f} ev_h={row['ppo/ev_shape']:+.3f} "
                            f"kl={row['ppo/approx_kl']:.4f} ent={row['ppo/entropy']:.2f} "
                            f"lam={row['ppo/shape_lambda']:.2f}"
                        )
                    if self.cfg.checkpoint_interval_iters > 0 and (
                        self.iteration % self.cfg.checkpoint_interval_iters == 0
                    ):
                        self.save_checkpoint()
                    self._maybe_update_league(self.iteration, self.timesteps)
                    _check_sps_watchdog(self.iteration, row["perf/overall_sps"])

            # Drain final 1-lag async update
            _finalize_pending()
            self.save_checkpoint()
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        return history
