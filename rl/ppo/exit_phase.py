"""Periodic PPG-Style Expert Iteration (ExIt) Phase Orchestrator.

Alternates with PPO policy phases (Cobbe et al., ICML 2021) by periodically:
  1. Snapshotting actor weights (leaving critic untouched) and optional `_pre` bundle.
  2. Harvesting tactical multi-mode states (goal-rewind + high-|ΔV| + uniform open-play)
     using temporary on-demand RocketSim v3 `SimGroup`s (zero overhead during PPO).
  3. Solving harvested states via batched Sampled Gumbel MuZero (`MuZeroSearchFrontend.solve_batch`)
     with exact prior-completed marginal projection (`project_sampled_factored8_to_marginals29`).
  4. Refining ONLY the actor via PPG KL distillation (`KL(pi_imp || pi) + beta_clone * KL(pi_pre || pi)`)
     with a fresh local `AdamW`, strict critic freeze, and KL early stopping (`max_kl_from_pre`).
  5. Grading `post` vs `pre` raw policies via paired side-swapped H2H (`BatchedEvalContext`),
     appending to `exit_grading.jsonl`, and rolling back actor weights bit-for-bit on regression.
"""
from __future__ import annotations

from collections import deque
import copy
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from rl.config import TrainConfig
from rl.curriculum.dataset import load_snapshot_bank
from rl.distill.losses import (
    discrete90_forward_kl_per_sample,
    factored8_forward_kl_per_sample,
)
from rl.distill.search_frontend import MuZeroFrontendConfig, MuZeroSearchFrontend
from rl.distill.search_labeler import _make_pure_sparse_reward_cfg
from rl.distill.teachers import factored29_logits_to_action90_logits
from rl.eval.bots import ACTION_TABLE_90
from rl.eval.fast_batch import BatchedEvalContext, _normal_one_sided_p
from rl.models import (
    ActorCriticEntityTx,
    FACTORED_OFFSETS,
    factored_active_axis_mask,
    factored_bins_to_controls,
    greedy_factored_controls,
)
from rl.models.heads import NEG_INF_MASK_VALUE, _logits29_to_padded8x5
from rl.zoo.bundle import save_checkpoint_bundle
from sim_core import (
    ArenaSnapshot,
    ENTITY_COUNT,
    ENTITY_DIM,
    NUM_ACTIONS,
    TERMINAL_NORMAL,
    make_sim_group,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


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


def _snapshot_actor_state(model: ActorCriticEntityTx) -> dict[str, dict[str, torch.Tensor]]:
    """Detach and clone ONLY actor parameters/buffers to CPU (critic untouched)."""
    if hasattr(model, "actor_state_dict") and callable(model.actor_state_dict):
        return {
            "actor": {k: v.detach().cpu().clone() for k, v in model.actor_state_dict().items()}
        }
    return {
        "actor_trunk": {
            k: v.detach().cpu().clone() for k, v in model.actor_trunk.state_dict().items()
        },
        "actor_head": {
            k: v.detach().cpu().clone() for k, v in model.actor_head.state_dict().items()
        },
    }


def _restore_actor_state(
    model: ActorCriticEntityTx,
    state: dict[str, dict[str, torch.Tensor]],
) -> None:
    """Bit-for-bit in-place restore of actor weights/buffers (preserves CUDA-graph addresses)."""
    with torch.no_grad():
        if "actor" in state and hasattr(model, "load_actor_state_dict"):
            model.load_actor_state_dict(state["actor"])
            return
        trunk_sd = model.actor_trunk.state_dict()
        for k, v_cpu in state["actor_trunk"].items():
            trunk_sd[k].copy_(v_cpu.to(device=trunk_sd[k].device, dtype=trunk_sd[k].dtype))
        head_sd = model.actor_head.state_dict()
        for k, v_cpu in state["actor_head"].items():
            head_sd[k].copy_(v_cpu.to(device=head_sd[k].device, dtype=head_sd[k].dtype))


def _snapshot_critic_state(model: ActorCriticEntityTx) -> dict[str, dict[str, torch.Tensor]]:
    """Detach and clone ONLY critic parameters/buffers to CPU."""
    return {
        "critic_trunk": {
            k: v.detach().cpu().clone() for k, v in model.critic_trunk.state_dict().items()
        },
        "critic_head": {
            k: v.detach().cpu().clone() for k, v in model.critic_head.state_dict().items()
        },
    }


def _restore_critic_state(
    model: ActorCriticEntityTx,
    state: dict[str, dict[str, torch.Tensor]],
) -> None:
    """Bit-for-bit in-place restore of critic weights/buffers (preserves CUDA-graph addresses)."""
    with torch.no_grad():
        trunk_sd = model.critic_trunk.state_dict()
        for k, v_cpu in state["critic_trunk"].items():
            trunk_sd[k].copy_(v_cpu.to(device=trunk_sd[k].device, dtype=trunk_sd[k].dtype))
        head_sd = model.critic_head.state_dict()
        for k, v_cpu in state["critic_head"].items():
            head_sd[k].copy_(v_cpu.to(device=head_sd[k].device, dtype=head_sd[k].dtype))


def _logits29_to_probs29_and_entropy(
    logits29: torch.Tensor,
    active_mask8: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact masked factored8 [B, 29] probabilities and [B] active-axis entropy."""
    padded = _logits29_to_padded8x5(logits29.float())
    legal = padded > -1e8
    any_legal = legal.any(dim=-1, keepdim=True)
    legal = torch.where(any_legal, legal, torch.ones_like(legal))
    z_masked = padded.masked_fill(~legal, NEG_INF_MASK_VALUE)
    lp = F.log_softmax(z_masked, dim=-1)
    p8x5 = torch.where(legal, lp.exp(), torch.zeros_like(lp))
    p8x5 = p8x5 / p8x5.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    ent_head = (-(p8x5 * lp.clamp_min(-100.0)).sum(dim=-1)).clamp_min(0.0)
    ent = (ent_head * active_mask8.float()).sum(dim=-1)
    probs29 = torch.cat(
        [
            p8x5[:, 0, :3],
            p8x5[:, 1, :5],
            p8x5[:, 2, :5],
            p8x5[:, 3, :5],
            p8x5[:, 4, :5],
            p8x5[:, 5, :2],
            p8x5[:, 6, :2],
            p8x5[:, 7, :2],
        ],
        dim=-1,
    )
    return probs29, ent


def _logits90_to_probs90_and_entropy(
    logits90: torch.Tensor,
    action_mask90: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact masked discrete90 [B, 90] probabilities and [B] Shannon entropy."""
    legal = action_mask90.bool() & (logits90 > -1e8)
    any_legal = legal.any(dim=-1, keepdim=True)
    legal = torch.where(any_legal, legal, torch.ones_like(legal))
    z_masked = logits90.float().masked_fill(~legal, NEG_INF_MASK_VALUE)
    lp = F.log_softmax(z_masked, dim=-1)
    probs = torch.where(legal, lp.exp(), torch.zeros_like(lp))
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    ent = (-(probs * lp.clamp_min(-100.0)).sum(dim=-1)).clamp_min(0.0)
    return probs, ent


def _extract_obs_from_snapshots(
    sim_grp: Any,
    sim_buf: Any,
    n_sim_arenas: int,
    p_per_arena: int,
    snapshots: list[ArenaSnapshot],
    ego_lps: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract bit-exact (entities, entity_mask, action_mask) via batched SimGroup.restore_snapshots."""
    n = len(snapshots)
    entities = torch.empty((n, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    entity_mask = torch.empty((n, ENTITY_COUNT), dtype=torch.uint8)
    action_mask = torch.empty((n, NUM_ACTIONS), dtype=torch.uint8)
    if n == 0:
        return entities, entity_mask, action_mask

    cap = max(1, int(n_sim_arenas))
    for start in range(0, n, cap):
        batch_snaps = snapshots[start : start + cap]
        batch_lps = ego_lps[start : start + cap]
        n_real = len(batch_snaps)
        if n_real == cap:
            padded = batch_snaps
        else:
            padded = batch_snaps + [batch_snaps[0]] * (cap - n_real)
        sim_grp.restore_snapshots(padded)
        flat_idx = torch.tensor(
            [i * p_per_arena + int(batch_lps[i]) for i in range(n_real)],
            dtype=torch.long,
        )
        entities[start : start + n_real].copy_(sim_buf.entities[flat_idx])
        entity_mask[start : start + n_real].copy_(sim_buf.entity_mask[flat_idx])
        action_mask[start : start + n_real].copy_(sim_buf.action_mask[flat_idx])
    return entities, entity_mask, action_mask


def _is_kickoff_obs_batch(entities_arena0: torch.Tensor) -> np.ndarray:
    """Detect kickoff reset frames from ball position/velocity in slot 1 (||ball_xy||<50 && ||ball_v||<50)."""
    # EntityObs normalization: ball.pos.x / 4096, ball.pos.y / 5120, ball.vel.{x,y} / 6000
    ball = entities_arena0[:, 1, :].numpy()
    bx = ball[:, 0] * 4096.0
    by = ball[:, 1] * 5120.0
    bvx = ball[:, 6] * 6000.0
    bvy = ball[:, 7] * 6000.0
    pos_r2 = bx * bx + by * by
    vel_r2 = bvx * bvx + bvy * bvy
    return (pos_r2 < 50.0 * 50.0) & (vel_r2 < 50.0 * 50.0)


def _reservoir_append(
    bucket: list[tuple[ArenaSnapshot, int]],
    item: tuple[ArenaSnapshot, int],
    *,
    cap: int,
    seen_count: int,
    rng: np.random.Generator,
) -> int:
    seen_count += 1
    if len(bucket) < cap:
        bucket.append(item)
    else:
        j = int(rng.integers(0, seen_count))
        if j < cap:
            bucket[j] = item
    return seen_count


class ExItPhaseOrchestrator:
    """Manages periodic Expert Iteration phases (Collect -> Search -> PPG Refine -> H2H Gate)."""

    def __init__(
        self,
        cfg: TrainConfig,
        device: torch.device,
        output_dir: Path,
    ) -> None:
        self.cfg = cfg
        self.exit_cfg = cfg.exit
        self.device = torch.device(device)
        self.output_dir = Path(output_dir)
        self.repo_root = REPO_ROOT

        # Hard guardrail: held-out Ripple MUST NEVER enter ExIt training or acceptance gating!
        ext_anchors = list(getattr(self.exit_cfg, "eval_external_anchors", []) or [])
        for anc in ext_anchors:
            if "ripple" in str(anc).strip().lower():
                raise ValueError(
                    f"Held-out Ripple ({anc!r}) MUST NEVER be used inside ExIt acceptance gating!"
                )

        first_step = self.exit_cfg.first_trigger_step
        self.next_trigger_step: int = (
            int(first_step) if first_step is not None else int(self.exit_cfg.interval_steps)
        )
        self.round_idx: int = 0
        self.total_phases_run: int = 0
        self.total_phases_accepted: int = 0
        self.total_phases_rolled_back: int = 0
        self.total_roots_searched: int = 0
        self.total_roots_kept: int = 0
        self.last_exit_step: int = -1
        self.rng_seed: int = int(cfg.seed) + 424242

        # Isolated RNG streams so ExIt never perturbs PPO's global numpy/torch RNG
        self._np_rng = np.random.default_rng(self.rng_seed)
        self._torch_gen = torch.Generator(device="cpu")
        self._torch_gen.manual_seed(self.rng_seed + 17)

    def should_trigger(self, current_step: int) -> bool:
        if not bool(self.exit_cfg.enabled):
            return False
        max_phases = int(self.exit_cfg.max_phases)
        if max_phases > 0 and self.total_phases_run >= max_phases:
            return False
        return int(current_step) >= int(self.next_trigger_step)

    def state_dict(self) -> dict[str, Any]:
        """Return detached CPU-only resumable state (thread-safe for async checkpoint I/O)."""
        return {
            "version": 1,
            "next_trigger_step": int(self.next_trigger_step),
            "round_idx": int(self.round_idx),
            "total_phases_run": int(self.total_phases_run),
            "total_phases_accepted": int(self.total_phases_accepted),
            "total_phases_rolled_back": int(self.total_phases_rolled_back),
            "total_roots_searched": int(self.total_roots_searched),
            "total_roots_kept": int(self.total_roots_kept),
            "last_exit_step": int(self.last_exit_step),
            "rng_seed": int(self.rng_seed),
            "np_rng_state": copy.deepcopy(self._np_rng.bit_generator.state),
            "torch_gen_state": self._torch_gen.get_state().detach().cpu().clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not state:
            return
        self.next_trigger_step = int(state.get("next_trigger_step", self.next_trigger_step))
        self.round_idx = int(state.get("round_idx", self.round_idx))
        self.total_phases_run = int(state.get("total_phases_run", self.total_phases_run))
        self.total_phases_accepted = int(
            state.get("total_phases_accepted", self.total_phases_accepted)
        )
        self.total_phases_rolled_back = int(
            state.get("total_phases_rolled_back", self.total_phases_rolled_back)
        )
        self.total_roots_searched = int(
            state.get("total_roots_searched", self.total_roots_searched)
        )
        self.total_roots_kept = int(state.get("total_roots_kept", self.total_roots_kept))
        self.last_exit_step = int(state.get("last_exit_step", self.last_exit_step))
        self.rng_seed = int(state.get("rng_seed", self.rng_seed))

        np_state = state.get("np_rng_state")
        if isinstance(np_state, dict):
            self._np_rng.bit_generator.state = copy.deepcopy(np_state)
        tg_state = state.get("torch_gen_state")
        if isinstance(tg_state, torch.Tensor):
            self._torch_gen.set_state(tg_state.detach().cpu().to(torch.uint8).clone())

    def _resolve_collision_meshes_dir(self) -> Path:
        raw = Path(self.cfg.sim.collision_meshes_dir)
        if raw.is_dir():
            return raw
        rel = self.repo_root / raw
        if rel.is_dir():
            return rel
        return self.repo_root / "assets"

    def _resolve_bank_path(self, bank_path: str | None) -> Path | None:
        if not bank_path:
            return None
        p = Path(bank_path)
        if p.is_file():
            return p
        rel = self.repo_root / p
        if rel.is_file():
            return rel
        return None

    def _resolve_mode_allocations(
        self,
        total_states: int,
    ) -> list[tuple[int, int, str | None, float | None]]:
        """Resolve active team sizes, proportional root quotas, and matching curriculum banks."""
        sim_cfg = self.cfg.sim
        curr_cfg = self.cfg.curriculum

        if sim_cfg.group_team_sizes:
            g_ts = [int(t) for t in sim_cfg.group_team_sizes]
        else:
            g_ts = [int(sim_cfg.team_size)] * max(1, int(sim_cfg.num_groups))

        if sim_cfg.group_num_arenas and len(sim_cfg.group_num_arenas) == len(g_ts):
            g_arenas = [int(a) for a in sim_cfg.group_num_arenas]
        else:
            g_arenas = [int(sim_cfg.num_arenas_per_group)] * len(g_ts)

        g_banks = curr_cfg.group_snapshot_banks
        g_kws = curr_cfg.group_kickoff_weights

        mode_players: dict[int, int] = {}
        mode_bank: dict[int, str | None] = {}
        mode_kw: dict[int, float | None] = {}

        for gi, (ts, na) in enumerate(zip(g_ts, g_arenas)):
            mode_players[ts] = mode_players.get(ts, 0) + max(1, na) * (2 * ts)
            if ts not in mode_bank:
                bank = (
                    g_banks[gi]
                    if (g_banks is not None and gi < len(g_banks))
                    else curr_cfg.snapshot_bank_path
                )
                kw = (
                    float(g_kws[gi])
                    if (g_kws is not None and gi < len(g_kws))
                    else (float(curr_cfg.kickoff_weight) if bank else None)
                )
                mode_bank[ts] = bank
                mode_kw[ts] = kw

        if self.exit_cfg.collect_team_sizes:
            active_ts = list(dict.fromkeys(int(t) for t in self.exit_cfg.collect_team_sizes))
        else:
            active_ts = list(dict.fromkeys(g_ts))

        if not active_ts:
            active_ts = [int(sim_cfg.team_size)]

        weights = [float(mode_players.get(ts, 1)) for ts in active_ts]
        total_w = sum(weights)
        n_total = max(1, int(total_states))
        raw_alloc = [(w / max(total_w, 1e-8)) * n_total for w in weights]
        alloc = [int(math.floor(x)) for x in raw_alloc]
        if n_total >= len(active_ts):
            for i in range(len(alloc)):
                if alloc[i] == 0:
                    alloc[i] = 1
        rem = n_total - sum(alloc)
        if rem > 0:
            order = sorted(
                range(len(active_ts)),
                key=lambda i: (raw_alloc[i] - alloc[i], weights[i]),
                reverse=True,
            )
            for idx in order[:rem]:
                alloc[idx] += 1
        elif rem < 0:
            order = sorted(range(len(active_ts)), key=lambda i: alloc[i], reverse=True)
            for idx in order:
                if rem >= 0:
                    break
                if alloc[idx] > 1:
                    alloc[idx] -= 1
                    rem += 1

        result: list[tuple[int, int, str | None, float | None]] = []
        for ts, count in zip(active_ts, alloc):
            if count > 0:
                result.append((ts, count, mode_bank.get(ts), mode_kw.get(ts)))
        return result

    @torch.no_grad()
    def _rollout_act_and_value(
        self,
        model: ActorCriticEntityTx,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        temperature: float,
        use_bf16: bool,
        per_player_temps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Single batched actor + critic forward pass for state collection (isolated RNG)."""
        e_dev = entities.to(device=self.device, dtype=torch.float32, non_blocking=True)
        m_dev = entity_mask.to(device=self.device, non_blocking=True)
        a_dev = action_mask.to(device=self.device, non_blocking=True)

        with torch.amp.autocast(
            "cuda", dtype=torch.bfloat16, enabled=(use_bf16 and self.device.type == "cuda")
        ):
            logits = model.actor_logits(e_dev, m_dev, a_dev)
        v_sparse, _ = model.critic_values(e_dev, m_dev)
        v_np = v_sparse.float().clamp(-1.0, 1.0).cpu().numpy()

        lf = logits.float()
        temps_dev = (
            per_player_temps.to(device=lf.device, dtype=lf.dtype).clamp_min(1e-3)
            if per_player_temps is not None
            else None
        )
        if getattr(model, "is_factored", True):
            if temperature <= 0.0:
                _, ctrls = greedy_factored_controls(lf)
                return ctrls.cpu(), v_np
            bins_list = []
            for k in range(8):
                s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
                scaled = lf[:, s:e] / (temps_dev if temps_dev is not None else float(temperature))
                probs_cpu = F.softmax(scaled, dim=-1).cpu()
                bins_list.append(
                    torch.multinomial(
                        probs_cpu, num_samples=1, generator=self._torch_gen
                    ).squeeze(-1)
                )
            ctrls = factored_bins_to_controls(torch.stack(bins_list, dim=-1)).float()
            return ctrls, v_np

        if temperature <= 0.0:
            idxs = lf.argmax(dim=-1).cpu().numpy()
        else:
            scaled = lf / (temps_dev if temps_dev is not None else float(temperature))
            probs_cpu = F.softmax(scaled, dim=-1).cpu()
            idxs = (
                torch.multinomial(probs_cpu, num_samples=1, generator=self._torch_gen)
                .squeeze(-1)
                .numpy()
            )
        return torch.from_numpy(ACTION_TABLE_90[idxs].copy()), v_np

    @torch.no_grad()
    def _collect_mode_states(
        self,
        model: ActorCriticEntityTx,
        *,
        team_size: int,
        target_states: int,
        bank_path: str | None,
        kickoff_weight: float | None,
        anchor_target: int = 0,
    ) -> tuple[
        list[ArenaSnapshot],
        list[int],
        dict[str, float],
        list[ArenaSnapshot],
        list[int],
    ]:
        """Collect tactical (snapshot, ego_lp) roots + broad on-policy anchor states for one mode."""
        ts = int(team_size)
        p_per = 2 * ts
        base_arenas = max(1, int(self.exit_cfg.collect_arenas))
        if ts == 1 or base_arenas < 4:
            n_arenas = base_arenas
        elif ts == 2:
            n_arenas = max(1, (base_arenas * 3) // 4)
        else:
            n_arenas = max(1, base_arenas // 2)

        sim_threads = (
            int(self.exit_cfg.search_sim_threads)
            if int(self.exit_cfg.search_sim_threads) > 0
            else _detect_cgroup_cpus()
        )
        t_skip = int(self.cfg.sim.tick_skip)
        a_delay = min(t_skip - 1, max(0, int(self.cfg.sim.action_delay)))
        sim_seed = int(self._np_rng.integers(1, 2**31 - 1))

        sim_grp, sim_buf = make_sim_group(
            num_arenas=n_arenas,
            team_size=ts,
            base_seed=sim_seed,
            num_threads=min(n_arenas, max(1, sim_threads)),
            tick_skip=t_skip,
            action_delay=a_delay,
            no_touch_seconds=float(self.cfg.sim.no_touch_seconds),
            max_episode_seconds=float(self.cfg.sim.max_episode_seconds),
            collision_meshes_dir=self._resolve_collision_meshes_dir(),
            pin_memory=(self.device.type == "cuda"),
            reward_cfg=_make_pure_sparse_reward_cfg(),
            use_direct_controls=True,
        )

        goal_bucket: list[tuple[ArenaSnapshot, int]] = []
        dv_bucket: list[tuple[ArenaSnapshot, int]] = []
        unif_bucket: list[tuple[ArenaSnapshot, int]] = []
        fallback_bucket: list[tuple[ArenaSnapshot, int]] = []
        anchor_bucket: list[tuple[ArenaSnapshot, int]] = []

        dv_triggers = 0
        dv_neg_count = 0
        dv_pos_count = 0
        dv_near_goal_count = 0
        dv_abs_sum = 0.0
        dv_rewind_steps_sum = 0.0
        dv_rewound_count = 0

        try:
            resolved_bank = self._resolve_bank_path(bank_path)
            if resolved_bank is not None:
                snaps_loaded, _ = load_snapshot_bank(str(resolved_bank))
                matching = [
                    s for s in snaps_loaded if s.num_blue == ts and s.num_orange == ts
                ]
                if matching:
                    wk = (
                        0.35
                        if kickoff_weight is None
                        else max(0.0, min(1.0, float(kickoff_weight)))
                    )
                    sim_grp.push_snapshots(matching)
                    sim_grp.set_setter_weights([wk, 0.0, 1.0 - wk])

            sim_grp.reset_all()

            max_steps = max(1, int(self.exit_cfg.collect_max_steps_per_arena))
            capture_stride = max(1, int(getattr(self.exit_cfg, "collect_capture_stride", 2)))
            if max_steps <= 30:
                capture_stride = 1
            rewind_steps = max(8, int(self.exit_cfg.collect_goal_rewind_steps))
            kickoff_skip = max(0, int(self.exit_cfg.collect_kickoff_skip_steps))
            dv_window = max(1, int(getattr(self.exit_cfg, "collect_dv_window", 4)))
            dv_threshold = float(getattr(self.exit_cfg, "collect_dv_threshold", 0.12))
            dv_rewind_steps = max(0, int(getattr(self.exit_cfg, "collect_dv_rewind_steps", 8)))
            dv_rewind_prob = max(
                0.0, min(1.0, float(getattr(self.exit_cfg, "collect_dv_rewind_prob", 0.65)))
            )
            collect_temp = float(self.exit_cfg.collect_temp)
            use_bf16 = bool(self.exit_cfg.search_use_bf16 and self.device.type == "cuda")
            zoo_mix_frac = max(
                0.0, min(1.0, float(getattr(self.exit_cfg, "collect_zoo_mix_frac", 0.0)))
            )
            opp_perturb_temp = max(
                1e-3, float(getattr(self.exit_cfg, "opp_perturb_temp", 1.0))
            )
            per_player_temps: torch.Tensor | None = None
            if zoo_mix_frac > 0.0 and collect_temp > 0.0:
                n_diverse = max(1, int(round(n_arenas * zoo_mix_frac)))
                t_arr = torch.full((n_arenas, p_per), collect_temp, dtype=torch.float32)
                t_arr[:n_diverse, ts:] = opp_perturb_temp
                per_player_temps = t_arr.reshape(-1, 1)

            n_goal_target = int(round(target_states * float(self.exit_cfg.collect_goal_rewind_frac)))
            n_dv_target = int(round(target_states * float(self.exit_cfg.collect_high_dv_frac)))
            n_unif_target = max(0, target_states - n_goal_target - n_dv_target)
            anchor_cap = max(0, int(anchor_target))

            goal_cap = max(n_goal_target * 2, target_states)
            dv_cap = max(n_dv_target * 2, target_states)
            unif_cap = max(n_unif_target * 2, target_states)
            fallback_cap = max(target_states * 2, n_arenas)

            goal_seen = 0
            dv_seen = 0
            unif_seen = 0
            fallback_seen = 0
            anchor_seen = 0

            ring_span = max(rewind_steps, dv_rewind_steps + dv_window)
            ring_len = max(8, (ring_span // capture_stride) + 6)
            rings: list[deque[tuple[int, ArenaSnapshot]]] = [
                deque(maxlen=ring_len) for _ in range(n_arenas)
            ]
            v_hists: list[deque[np.ndarray]] = [
                deque(maxlen=dv_window + 1) for _ in range(n_arenas)
            ]
            steps_since_reset = np.zeros(n_arenas, dtype=np.int64)
            last_dv_step = np.full(n_arenas, -1000, dtype=np.int64)
            is_kickoff_ep = _is_kickoff_obs_batch(sim_buf.entities[0::p_per])

            was_training = model.training
            model.eval()
            try:
                for step_i in range(max_steps):
                    # 1) Batched actor+critic eval BEFORE stepping (job_in_flight == False)
                    ctrls, v_flat = self._rollout_act_and_value(
                        model,
                        sim_buf.entities,
                        sim_buf.entity_mask,
                        sim_buf.action_mask,
                        temperature=collect_temp,
                        use_bf16=use_bf16,
                        per_player_temps=per_player_temps,
                    )
                    v_arenas = v_flat.reshape(n_arenas, p_per)
                    do_capture = (step_i % capture_stride) == 0

                    for a in range(n_arenas):
                        st_a = int(steps_since_reset[a])
                        v_hists[a].append(v_arenas[a].copy())
                        snap_now: ArenaSnapshot | None = None

                        if do_capture:
                            snap_now = sim_grp.capture_snapshot(a)
                            rings[a].append((st_a, snap_now))
                            rand_lp = int(self._np_rng.integers(0, p_per))
                            fallback_seen = _reservoir_append(
                                fallback_bucket,
                                (snap_now, rand_lp),
                                cap=fallback_cap,
                                seen_count=fallback_seen,
                                rng=self._np_rng,
                            )
                            # Broad on-policy PPG anchor includes kickoffs AND all open-play frames
                            if anchor_cap > 0:
                                anchor_seen = _reservoir_append(
                                    anchor_bucket,
                                    (snap_now, rand_lp),
                                    cap=anchor_cap,
                                    seen_count=anchor_seen,
                                    rng=self._np_rng,
                                )
                            if (not bool(is_kickoff_ep[a])) or (st_a >= kickoff_skip):
                                unif_seen = _reservoir_append(
                                    unif_bucket,
                                    (snap_now, rand_lp),
                                    cap=unif_cap,
                                    seen_count=unif_seen,
                                    rng=self._np_rng,
                                )

                        # High-|ΔV| inflection trigger (with pre-inflection rewind from rings[a])
                        if (
                            len(v_hists[a]) > dv_window
                            and (st_a - int(last_dv_step[a])) >= 6
                            and ((not bool(is_kickoff_ep[a])) or (st_a >= kickoff_skip))
                        ):
                            dv_vec = v_hists[a][-1] - v_hists[a][0]
                            dv_abs = np.abs(dv_vec)
                            max_lp = int(np.argmax(dv_abs))
                            dv_mag = float(dv_abs[max_lp])
                            if dv_mag >= dv_threshold:
                                dv_signed = float(dv_vec[max_lp])
                                dv_triggers += 1
                                dv_abs_sum += dv_mag
                                if dv_signed < 0.0:
                                    dv_neg_count += 1
                                else:
                                    dv_pos_count += 1
                                ball_y_uu = abs(
                                    float(sim_buf.entities[a * p_per + max_lp, 1, 1].item()) * 5120.0
                                )
                                if ball_y_uu >= 3200.0:
                                    dv_near_goal_count += 1

                                # Sample pre-inflection rewind with prob dv_rewind_prob, else keep AT-swing s_t
                                chosen_snap: ArenaSnapshot | None = None
                                rewind_used = 0
                                do_rewind = (
                                    dv_rewind_steps > 0
                                    and dv_rewind_prob > 0.0
                                    and bool(rings[a])
                                    and (
                                        dv_rewind_prob >= 1.0
                                        or float(self._np_rng.random()) < dv_rewind_prob
                                    )
                                )
                                if do_rewind:
                                    target_step_r = st_a - dv_rewind_steps
                                    earlier = [
                                        (step_r, s_r)
                                        for (step_r, s_r) in rings[a]
                                        if step_r < st_a
                                    ]
                                    if earlier:
                                        best_step_r, chosen_snap = min(
                                            earlier,
                                            key=lambda pair: abs(pair[0] - target_step_r),
                                        )
                                        rewind_used = max(0, st_a - int(best_step_r))

                                if chosen_snap is None:
                                    if snap_now is None:
                                        snap_now = sim_grp.capture_snapshot(a)
                                    chosen_snap = snap_now
                                    rewind_used = 0
                                elif rewind_used > 0:
                                    dv_rewound_count += 1

                                dv_rewind_steps_sum += float(rewind_used)
                                dv_seen = _reservoir_append(
                                    dv_bucket,
                                    (chosen_snap, max_lp),
                                    cap=dv_cap,
                                    seen_count=dv_seen,
                                    rng=self._np_rng,
                                )
                                last_dv_step[a] = st_a

                    # 2) Step collection SimGroup
                    sim_grp.step_first_half_async()
                    sim_grp.sync()
                    sim_buf.controls.copy_(ctrls)
                    sim_grp.step_second_half_async()
                    sim_grp.sync()

                    # 3) Handle terminals & goal-rewind harvesting
                    terms = sim_buf.terminals[0::p_per].numpy()
                    rews = sim_buf.rewards[0::p_per, 0].numpy()
                    any_reset = False
                    for a in range(n_arenas):
                        t_val = int(terms[a])
                        if t_val != 0:
                            st_a = int(steps_since_reset[a])
                            if t_val == TERMINAL_NORMAL:
                                # Skip kickoff goals (<= max(kickoff_skip, 60) steps)
                                ko_goal_cut = max(kickoff_skip, 60)
                                if not (bool(is_kickoff_ep[a]) and st_a <= ko_goal_cut):
                                    eligible = [
                                        snap_r
                                        for (step_r, snap_r) in rings[a]
                                        if 8 <= (st_a - step_r) <= rewind_steps
                                    ]
                                    if eligible:
                                        n_pick = min(2, len(eligible))
                                        picks = self._np_rng.choice(
                                            len(eligible), size=n_pick, replace=False
                                        )
                                        blue_scored = float(rews[a]) > 0.0
                                        for pi in picks:
                                            # Sample ego 50% scorer team / 50% defender team
                                            pick_scorer = bool(self._np_rng.random() < 0.5)
                                            pick_blue = (
                                                blue_scored if pick_scorer else (not blue_scored)
                                            )
                                            if pick_blue:
                                                ego_lp = int(self._np_rng.integers(0, ts))
                                            else:
                                                ego_lp = int(self._np_rng.integers(ts, p_per))
                                            goal_seen = _reservoir_append(
                                                goal_bucket,
                                                (eligible[int(pi)], ego_lp),
                                                cap=goal_cap,
                                                seen_count=goal_seen,
                                                rng=self._np_rng,
                                            )
                            rings[a].clear()
                            v_hists[a].clear()
                            steps_since_reset[a] = 0
                            last_dv_step[a] = -1000
                            any_reset = True
                        else:
                            steps_since_reset[a] += 1

                    if any_reset:
                        post_ko = _is_kickoff_obs_batch(sim_buf.entities[0::p_per])
                        for a in range(n_arenas):
                            if int(terms[a]) != 0:
                                is_kickoff_ep[a] = post_ko[a]

                    # Early exit once all three target quotas are filled
                    if (
                        len(goal_bucket) >= n_goal_target
                        and len(dv_bucket) >= n_dv_target
                        and len(unif_bucket) >= n_unif_target
                    ):
                        break
            finally:
                model.train(was_training)
        finally:
            del sim_grp, sim_buf
            gc.collect()

        # Assemble final target_states mix with graceful backfill for tiny/short runs
        selected: list[tuple[ArenaSnapshot, int]] = []

        def _take(
            src: list[tuple[ArenaSnapshot, int]],
            want: int,
        ) -> tuple[list[tuple[ArenaSnapshot, int]], list[tuple[ArenaSnapshot, int]]]:
            if want <= 0 or not src:
                return [], src
            if len(src) <= want:
                return list(src), []
            idx = self._np_rng.choice(len(src), size=want, replace=False)
            idx_set = set(int(i) for i in idx)
            chosen = [src[int(i)] for i in idx]
            leftover = [src[i] for i in range(len(src)) if i not in idx_set]
            return chosen, leftover

        chosen_goal, rem_goal = _take(goal_bucket, n_goal_target)
        chosen_dv, rem_dv = _take(dv_bucket, n_dv_target)
        selected.extend(chosen_goal)
        selected.extend(chosen_dv)

        rem_need = max(0, target_states - len(selected))
        chosen_unif, _ = _take(unif_bucket, rem_need)
        selected.extend(chosen_unif)

        # Backfill from leftover goal/dv buckets, then fallback_bucket if still short
        n_fallback = 0
        for extra_pool in (rem_dv, rem_goal, fallback_bucket):
            rem_need = max(0, target_states - len(selected))
            if rem_need == 0:
                break
            extra, _ = _take(extra_pool, rem_need)
            selected.extend(extra)
            if extra_pool is fallback_bucket:
                n_fallback += len(extra)

        # Final guard if max_steps was ultra-tiny and unique frames < target_states
        if len(selected) < target_states and fallback_bucket:
            rem_need = target_states - len(selected)
            idx = self._np_rng.integers(0, len(fallback_bucket), size=rem_need)
            for i in idx:
                selected.append(fallback_bucket[int(i)])
            n_fallback += rem_need

        snaps_out = [s for (s, _) in selected]
        lps_out = [lp for (_, lp) in selected]
        anchor_snaps = [s for (s, _) in anchor_bucket]
        anchor_lps = [lp for (_, lp) in anchor_bucket]
        counts = {
            "goal_rewind": float(len(chosen_goal)),
            "high_dv": float(len(chosen_dv)),
            "uniform": float(len(chosen_unif)),
            "fallback": float(n_fallback),
            "dv_triggers": float(dv_triggers),
            "dv_neg_count": float(dv_neg_count),
            "dv_pos_count": float(dv_pos_count),
            "dv_near_goal_count": float(dv_near_goal_count),
            "dv_abs_sum": float(dv_abs_sum),
            "dv_rewind_steps_sum": float(dv_rewind_steps_sum),
            "dv_rewound_count": float(dv_rewound_count),
        }
        return snaps_out, lps_out, counts, anchor_snaps, anchor_lps

    def _refine_actor_ppg(
        self,
        *,
        learner: Any,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        target_probs: torch.Tensor,
        q_gain: torch.Tensor,
        anchor_entities: torch.Tensor | None = None,
        anchor_entity_mask: torch.Tensor | None = None,
        anchor_action_mask: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Actor-only PPG KL refinement with strictly frozen critic and KL early stopping.

        When broad on-policy `anchor_*` tensors (including kickoffs and full rollout states)
        are provided, applies textbook PPG `beta_clone * KL(pi_pre || pi_theta)` on the broad
        on-policy distribution instead of only the non-kickoff searched subset.
        """
        model: ActorCriticEntityTx = learner.model
        n_kept = int(entities.shape[0])
        n_anchor = (
            int(anchor_entities.shape[0])
            if (
                anchor_entities is not None
                and anchor_entity_mask is not None
                and anchor_action_mask is not None
            )
            else 0
        )
        if n_kept == 0 or int(self.exit_cfg.refine_epochs) <= 0:
            return {
                "epochs_run": 0.0,
                "early_stopped_kl": 0.0,
                "kl_target_start": 0.0,
                "kl_target_end": 0.0,
                "kl_anchor_end": 0.0,
                "kl_anchor_searched_end": 0.0,
                "anchor_states_used": float(n_anchor),
                "entropy_pre": 0.0,
                "entropy_post": 0.0,
                "grad_norm": 0.0,
            }

        target_dim = int(target_probs.shape[-1])
        model_is_factored = bool(getattr(model, "is_factored", True))
        use_factored_kl = model_is_factored and (target_dim == 29)
        project_factored_to_90 = model_is_factored and (target_dim == 90)
        use_broad_anchor = n_anchor > 0

        bs = max(1, int(self.exit_cfg.refine_batch_size))
        beta_clone = float(self.exit_cfg.beta_clone)
        max_kl_from_pre = float(self.exit_cfg.max_kl_from_pre)
        use_bf16 = bool(self.cfg.ppo.use_bf16 and self.device.type == "cuda")

        # Precompute detached pi_pre probabilities, active_mask8, initial KL_target, and entropy_pre
        pre_probs_chunks: list[torch.Tensor] = []
        act_mask_chunks: list[torch.Tensor] = []
        kl_tgt_start_sum = 0.0
        ent_pre_sum = 0.0

        anc_pre_probs_chunks: list[torch.Tensor] = []
        anc_act_mask_chunks: list[torch.Tensor] = []

        was_training = model.training
        model.eval()
        with torch.no_grad():
            for start in range(0, n_kept, bs):
                end = min(start + bs, n_kept)
                e_b = entities[start:end].to(device=self.device, dtype=torch.float32)
                em_b = entity_mask[start:end].to(device=self.device)
                am_b = action_mask[start:end].to(device=self.device)
                tgt_b = target_probs[start:end].to(device=self.device, dtype=torch.float32)

                logits_pre = model.actor_logits(e_b, em_b, am_b).float()
                if use_factored_kl:
                    act_b = factored_active_axis_mask(e_b, am_b)
                    pre_p, ent_b = _logits29_to_probs29_and_entropy(logits_pre, act_b)
                    kl_s = factored8_forward_kl_per_sample(logits_pre, tgt_b, act_b)
                    act_mask_chunks.append(act_b.cpu())
                elif project_factored_to_90:
                    act_b = factored_active_axis_mask(e_b, am_b)
                    z90 = factored29_logits_to_action90_logits(logits_pre, am_b, active_mask8=act_b)
                    pre_p, ent_b = _logits90_to_probs90_and_entropy(z90, am_b)
                    kl_s = discrete90_forward_kl_per_sample(z90, tgt_b, am_b)
                    act_mask_chunks.append(act_b.cpu())
                else:
                    pre_p, ent_b = _logits90_to_probs90_and_entropy(logits_pre, am_b)
                    kl_s = discrete90_forward_kl_per_sample(logits_pre, tgt_b, am_b)

                pre_probs_chunks.append(pre_p.cpu())
                kl_tgt_start_sum += float(kl_s.sum().item())
                ent_pre_sum += float(ent_b.sum().item())

            if use_broad_anchor:
                assert (
                    anchor_entities is not None
                    and anchor_entity_mask is not None
                    and anchor_action_mask is not None
                )
                for start in range(0, n_anchor, bs):
                    end = min(start + bs, n_anchor)
                    e_a = anchor_entities[start:end].to(device=self.device, dtype=torch.float32)
                    em_a = anchor_entity_mask[start:end].to(device=self.device)
                    am_a = anchor_action_mask[start:end].to(device=self.device)
                    logits_a = model.actor_logits(e_a, em_a, am_a).float()
                    if model_is_factored:
                        act_a = factored_active_axis_mask(e_a, am_a)
                        anc_p, _ = _logits29_to_probs29_and_entropy(logits_a, act_a)
                        anc_act_mask_chunks.append(act_a.cpu())
                    else:
                        anc_p, _ = _logits90_to_probs90_and_entropy(logits_a, am_a)
                    anc_pre_probs_chunks.append(anc_p.cpu())

        pre_probs_all = torch.cat(pre_probs_chunks, dim=0)
        act_mask_all = torch.cat(act_mask_chunks, dim=0) if act_mask_chunks else None
        anc_pre_probs_all = torch.cat(anc_pre_probs_chunks, dim=0) if anc_pre_probs_chunks else None
        anc_act_mask_all = torch.cat(anc_act_mask_chunks, dim=0) if anc_act_mask_chunks else None
        kl_target_start = kl_tgt_start_sum / float(n_kept)
        entropy_pre = ent_pre_sum / float(n_kept)

        if bool(self.exit_cfg.q_gain_weighting):
            raw_w = q_gain.float().clamp_min(0.0)
            w_sum = float(raw_w.sum().item())
            if w_sum > 1e-8:
                sample_weights: torch.Tensor | None = raw_w * (float(n_kept) / w_sum)
            else:
                sample_weights = torch.ones((n_kept,), dtype=torch.float32)
        else:
            sample_weights = None

        # Strictly freeze critic parameters; optimize ONLY actor parameters with a fresh local AdamW
        critic_params = list(model.critic_trunk.parameters()) + list(
            model.critic_head.parameters()
        )
        actor_params_attr = getattr(learner, "actor_params", None)
        if actor_params_attr:
            actor_params = list(actor_params_attr)
        else:
            actor_params = list(model.actor_trunk.parameters()) + list(
                model.actor_head.parameters()
            )

        critic_req_grad = [p.requires_grad for p in critic_params]
        actor_req_grad = [p.requires_grad for p in actor_params]
        for p in critic_params:
            p.requires_grad_(False)
        for p in actor_params:
            p.requires_grad_(True)

        exit_opt = torch.optim.AdamW(
            actor_params,
            lr=float(self.exit_cfg.refine_lr),
            weight_decay=float(self.exit_cfg.refine_weight_decay),
        )

        epochs_run = 0
        early_stopped_kl = 0.0
        kl_target_end = kl_target_start
        kl_anchor_end = 0.0
        kl_anchor_searched_end = 0.0
        entropy_post = entropy_pre
        last_grad_norm = 0.0
        grad_norm_sum = 0.0
        grad_steps = 0

        try:
            model.train()
            anc_perm = (
                torch.randperm(n_anchor, generator=self._torch_gen)
                if use_broad_anchor
                else None
            )
            anc_cursor = 0
            for _epoch in range(int(self.exit_cfg.refine_epochs)):
                perm = torch.randperm(n_kept, generator=self._torch_gen)
                for start in range(0, n_kept, bs):
                    idx = perm[start : start + bs]
                    e_b = entities[idx].to(device=self.device, dtype=torch.float32)
                    em_b = entity_mask[idx].to(device=self.device)
                    am_b = action_mask[idx].to(device=self.device)
                    tgt_b = target_probs[idx].to(device=self.device, dtype=torch.float32)
                    pre_b = pre_probs_all[idx].to(device=self.device, dtype=torch.float32)
                    act_b = (
                        act_mask_all[idx].to(device=self.device, dtype=torch.float32)
                        if act_mask_all is not None
                        else None
                    )
                    w_b = (
                        sample_weights[idx].to(device=self.device, dtype=torch.float32)
                        if sample_weights is not None
                        else None
                    )

                    exit_opt.zero_grad(set_to_none=False)
                    with torch.amp.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=use_bf16
                    ):
                        logits = model.actor_logits(e_b, em_b, am_b)

                    lf = logits.float()
                    if use_factored_kl:
                        assert act_b is not None
                        kl_tgt = factored8_forward_kl_per_sample(lf, tgt_b, act_b)
                        kl_anc_s = factored8_forward_kl_per_sample(lf, pre_b, act_b)
                    elif project_factored_to_90:
                        assert act_b is not None
                        z90 = factored29_logits_to_action90_logits(lf, am_b, active_mask8=act_b)
                        kl_tgt = discrete90_forward_kl_per_sample(z90, tgt_b, am_b)
                        kl_anc_s = discrete90_forward_kl_per_sample(z90, pre_b, am_b)
                    else:
                        kl_tgt = discrete90_forward_kl_per_sample(lf, tgt_b, am_b)
                        kl_anc_s = discrete90_forward_kl_per_sample(lf, pre_b, am_b)

                    if use_broad_anchor and beta_clone > 0.0:
                        assert (
                            anchor_entities is not None
                            and anchor_entity_mask is not None
                            and anchor_action_mask is not None
                            and anc_pre_probs_all is not None
                            and anc_perm is not None
                        )
                        a_bs = min(bs, n_anchor)
                        if anc_cursor + a_bs > n_anchor:
                            anc_perm = torch.randperm(n_anchor, generator=self._torch_gen)
                            anc_cursor = 0
                        a_idx = anc_perm[anc_cursor : anc_cursor + a_bs]
                        anc_cursor += a_bs
                        ea_b = anchor_entities[a_idx].to(device=self.device, dtype=torch.float32)
                        ema_b = anchor_entity_mask[a_idx].to(device=self.device)
                        ama_b = anchor_action_mask[a_idx].to(device=self.device)
                        prea_b = anc_pre_probs_all[a_idx].to(
                            device=self.device, dtype=torch.float32
                        )
                        with torch.amp.autocast(
                            "cuda", dtype=torch.bfloat16, enabled=use_bf16
                        ):
                            logits_a = model.actor_logits(ea_b, ema_b, ama_b)
                        lfa = logits_a.float()
                        if model_is_factored:
                            assert anc_act_mask_all is not None
                            acta_b = anc_act_mask_all[a_idx].to(
                                device=self.device, dtype=torch.float32
                            )
                            kl_anc_broad = factored8_forward_kl_per_sample(lfa, prea_b, acta_b)
                        else:
                            kl_anc_broad = discrete90_forward_kl_per_sample(lfa, prea_b, ama_b)
                        loss_tgt = (
                            (w_b * kl_tgt).mean() if w_b is not None else kl_tgt.mean()
                        )
                        loss = loss_tgt + beta_clone * kl_anc_broad.mean()
                    else:
                        per_sample = kl_tgt + beta_clone * kl_anc_s
                        loss = (
                            (w_b * per_sample).mean()
                            if w_b is not None
                            else per_sample.mean()
                        )
                    loss.backward()
                    gn = float(
                        torch.nn.utils.clip_grad_norm_(
                            actor_params, float(self.exit_cfg.refine_max_grad_norm)
                        ).item()
                    )
                    exit_opt.step()
                    last_grad_norm = gn
                    grad_norm_sum += gn
                    grad_steps += 1

                epochs_run += 1

                # Post-epoch KL trust-region evaluation
                model.eval()
                kl_t_sum = 0.0
                kl_a_s_sum = 0.0
                ent_sum = 0.0
                with torch.no_grad():
                    for start in range(0, n_kept, bs):
                        end = min(start + bs, n_kept)
                        e_b = entities[start:end].to(device=self.device, dtype=torch.float32)
                        em_b = entity_mask[start:end].to(device=self.device)
                        am_b = action_mask[start:end].to(device=self.device)
                        tgt_b = target_probs[start:end].to(device=self.device, dtype=torch.float32)
                        pre_b = pre_probs_all[start:end].to(device=self.device, dtype=torch.float32)

                        lf = model.actor_logits(e_b, em_b, am_b).float()
                        if use_factored_kl:
                            assert act_mask_all is not None
                            act_b = act_mask_all[start:end].to(
                                device=self.device, dtype=torch.float32
                            )
                            kl_t = factored8_forward_kl_per_sample(lf, tgt_b, act_b)
                            kl_a = factored8_forward_kl_per_sample(lf, pre_b, act_b)
                            _, ent_b = _logits29_to_probs29_and_entropy(lf, act_b)
                        elif project_factored_to_90:
                            assert act_mask_all is not None
                            act_b = act_mask_all[start:end].to(
                                device=self.device, dtype=torch.float32
                            )
                            z90 = factored29_logits_to_action90_logits(lf, am_b, active_mask8=act_b)
                            kl_t = discrete90_forward_kl_per_sample(z90, tgt_b, am_b)
                            kl_a = discrete90_forward_kl_per_sample(z90, pre_b, am_b)
                            _, ent_b = _logits90_to_probs90_and_entropy(z90, am_b)
                        else:
                            kl_t = discrete90_forward_kl_per_sample(lf, tgt_b, am_b)
                            kl_a = discrete90_forward_kl_per_sample(lf, pre_b, am_b)
                            _, ent_b = _logits90_to_probs90_and_entropy(lf, am_b)
                        kl_t_sum += float(kl_t.sum().item())
                        kl_a_s_sum += float(kl_a.sum().item())
                        ent_sum += float(ent_b.sum().item())

                    kl_a_broad_sum = 0.0
                    if use_broad_anchor:
                        assert (
                            anchor_entities is not None
                            and anchor_entity_mask is not None
                            and anchor_action_mask is not None
                            and anc_pre_probs_all is not None
                        )
                        for start in range(0, n_anchor, bs):
                            end = min(start + bs, n_anchor)
                            ea_b = anchor_entities[start:end].to(
                                device=self.device, dtype=torch.float32
                            )
                            ema_b = anchor_entity_mask[start:end].to(device=self.device)
                            ama_b = anchor_action_mask[start:end].to(device=self.device)
                            prea_b = anc_pre_probs_all[start:end].to(
                                device=self.device, dtype=torch.float32
                            )
                            lfa = model.actor_logits(ea_b, ema_b, ama_b).float()
                            if model_is_factored:
                                assert anc_act_mask_all is not None
                                acta_b = anc_act_mask_all[start:end].to(
                                    device=self.device, dtype=torch.float32
                                )
                                kl_ab = factored8_forward_kl_per_sample(lfa, prea_b, acta_b)
                            else:
                                kl_ab = discrete90_forward_kl_per_sample(lfa, prea_b, ama_b)
                            kl_a_broad_sum += float(kl_ab.sum().item())

                kl_target_end = kl_t_sum / float(n_kept)
                kl_anchor_searched_end = kl_a_s_sum / float(n_kept)
                kl_anchor_end = (
                    (kl_a_broad_sum / float(n_anchor))
                    if use_broad_anchor
                    else kl_anchor_searched_end
                )
                entropy_post = ent_sum / float(n_kept)
                model.train()

                if max_kl_from_pre > 0.0 and kl_anchor_end > max_kl_from_pre:
                    early_stopped_kl = 1.0
                    break
        finally:
            exit_opt.zero_grad(set_to_none=False)
            for p, req in zip(critic_params, critic_req_grad):
                p.requires_grad_(req)
            for p, req in zip(actor_params, actor_req_grad):
                p.requires_grad_(req)
            model.train(was_training)

        return {
            "epochs_run": float(epochs_run),
            "early_stopped_kl": float(early_stopped_kl),
            "kl_target_start": float(kl_target_start),
            "kl_target_end": float(kl_target_end),
            "kl_anchor_end": float(kl_anchor_end),
            "kl_anchor_searched_end": float(kl_anchor_searched_end),
            "anchor_states_used": float(n_anchor),
            "entropy_pre": float(entropy_pre),
            "entropy_post": float(entropy_post),
            "grad_norm": float(grad_norm_sum / max(grad_steps, 1))
            if grad_steps > 0
            else float(last_grad_norm),
        }

    def _refine_critic_hl_gauss(
        self,
        *,
        learner: Any,
        val_entities: torch.Tensor,
        val_entity_mask: torch.Tensor,
        val_v_mix: torch.Tensor,
        anchor_entities: torch.Tensor | None = None,
        anchor_entity_mask: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Unfreeze & refine HL-Gauss critic on mixed on-policy anchor states + ALL MCTS (full+fast) v_mix.

        Strictly preserves Policy-Phase CUDA-graph tensor & `.grad` pointers (`set_to_none=False`)
        and keeps actor parameters completely frozen during critic refinement.
        """
        from rl.models.heads import HLGaussTwoHeadCritic

        model: ActorCriticEntityTx = learner.model
        n_val = int(val_entities.shape[0])
        if n_val == 0 or not isinstance(model.critic_head, HLGaussTwoHeadCritic):
            return {"critic_loss": 0.0, "critic_epochs": 0.0, "critic_targets": float(n_val)}

        bs = max(1, int(self.exit_cfg.refine_batch_size))
        use_bf16 = bool(self.cfg.model.use_bf16 and self.device.type == "cuda")
        anchor_w = float(getattr(self.exit_cfg, "refine_critic_anchor_weight", 0.5))
        use_anchor = (
            anchor_w > 0.0
            and anchor_entities is not None
            and anchor_entity_mask is not None
            and int(anchor_entities.shape[0]) > 0
        )
        n_anc = int(anchor_entities.shape[0]) if use_anchor and anchor_entities is not None else 0

        was_training = model.training
        model.eval()
        # Cache pre-ExIt anchor v_sparse targets so critic stays calibrated on broad on-policy states
        anc_v_pre: torch.Tensor | None = None
        if use_anchor and anchor_entities is not None and anchor_entity_mask is not None:
            chunks: list[torch.Tensor] = []
            with torch.no_grad():
                for start in range(0, n_anc, bs):
                    end = min(start + bs, n_anc)
                    e_a = anchor_entities[start:end].to(device=self.device, dtype=torch.float32)
                    em_a = anchor_entity_mask[start:end].to(device=self.device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        v_s, _ = model.critic_values(e_a, em_a)
                    chunks.append(v_s.float().cpu())
            anc_v_pre = torch.cat(chunks, dim=0)

        critic_params_attr = getattr(learner, "critic_params", None)
        critic_params = (
            list(critic_params_attr)
            if critic_params_attr
            else list(model.critic_trunk.parameters()) + list(model.critic_head.parameters())
        )
        actor_params = list(model.actor_trunk.parameters()) + list(model.actor_head.parameters())
        critic_req = [p.requires_grad for p in critic_params]
        actor_req = [p.requires_grad for p in actor_params]
        for p in actor_params:
            p.requires_grad_(False)
        for p in critic_params:
            p.requires_grad_(True)

        critic_opt = torch.optim.AdamW(
            critic_params,
            lr=float(getattr(self.exit_cfg, "refine_critic_lr", 1.0e-4)),
            weight_decay=float(self.exit_cfg.refine_weight_decay),
        )
        max_gn = float(getattr(self.exit_cfg, "refine_critic_max_grad_norm", 5.0))
        epochs = max(1, int(getattr(self.exit_cfg, "refine_critic_epochs", 2)))
        loss_sum = 0.0
        steps = 0

        try:
            model.train()
            anc_perm = torch.randperm(n_anc, generator=self._torch_gen) if use_anchor else None
            anc_cursor = 0
            for _ in range(epochs):
                perm = torch.randperm(n_val, generator=self._torch_gen)
                for start in range(0, n_val, bs):
                    idx = perm[start : start + bs]
                    e_b = val_entities[idx].to(device=self.device, dtype=torch.float32)
                    em_b = val_entity_mask[idx].to(device=self.device)
                    vm_b = val_v_mix[idx].to(device=self.device, dtype=torch.float32)

                    critic_opt.zero_grad(set_to_none=False)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        logits_s, _, _ = model.critic_logits_and_values(e_b, em_b)
                    assert logits_s is not None
                    with torch.amp.autocast(device_type=self.device.type, enabled=False):
                        tgt_p = model.critic_head.target_probs(vm_b)
                        log_q = F.log_softmax(logits_s.float(), dim=-1)
                        loss = (-(tgt_p * log_q).sum(dim=-1)).mean()

                    if use_anchor and anchor_entities is not None and anchor_entity_mask is not None and anc_v_pre is not None and anc_perm is not None:
                        a_bs = min(bs, n_anc)
                        if anc_cursor + a_bs > n_anc:
                            anc_perm = torch.randperm(n_anc, generator=self._torch_gen)
                            anc_cursor = 0
                        a_idx = anc_perm[anc_cursor : anc_cursor + a_bs]
                        anc_cursor += a_bs
                        ea_b = anchor_entities[a_idx].to(device=self.device, dtype=torch.float32)
                        ema_b = anchor_entity_mask[a_idx].to(device=self.device)
                        va_b = anc_v_pre[a_idx].to(device=self.device, dtype=torch.float32)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            logits_a, _, _ = model.critic_logits_and_values(ea_b, ema_b)
                        assert logits_a is not None
                        with torch.amp.autocast(device_type=self.device.type, enabled=False):
                            tgt_a = model.critic_head.target_probs(va_b)
                            log_qa = F.log_softmax(logits_a.float(), dim=-1)
                            loss_a = (-(tgt_a * log_qa).sum(dim=-1)).mean()
                            loss = loss + anchor_w * loss_a

                    loss.backward()
                    if max_gn > 0.0:
                        torch.nn.utils.clip_grad_norm_(critic_params, max_gn)
                    critic_opt.step()
                    loss_sum += float(loss.detach().item())
                    steps += 1
        finally:
            critic_opt.zero_grad(set_to_none=False)
            for p, req in zip(critic_params, critic_req):
                p.requires_grad_(req)
            for p, req in zip(actor_params, actor_req):
                p.requires_grad_(req)
            model.train(was_training)

        return {
            "critic_loss": loss_sum / max(steps, 1),
            "critic_epochs": float(epochs),
            "critic_targets": float(n_val),
        }

    def _grade_external_open_play(
        self,
        *,
        post_model: ActorCriticEntityTx,
        pre_actor_state: dict[str, dict[str, torch.Tensor]],
        anchors: list[str],
    ) -> dict[str, float]:
        """Run 1v1 side-swapped open-play mini-Gauntlet against allowed external anchors (NEVER Ripple!)."""
        for anc in anchors:
            if "ripple" in str(anc).strip().lower():
                raise ValueError(f"Held-out Ripple ({anc!r}) is strictly forbidden in ExIt gating!")
        from rl.eval.bots import ChronosBot, EntityTxPolicy, LondonBot, NextoBot
        from rl.eval.runner import run_match_1v1_native_cadence

        def _wrap_in_memory(model: ActorCriticEntityTx, name: str, temp: float) -> EntityTxPolicy:
            pol = EntityTxPolicy.__new__(EntityTxPolicy)
            pol.device = self.device
            pol.model = model
            pol.is_factored = bool(getattr(model, "is_factored", False))
            pol.temperature = max(0.0, float(temp))
            pol.deterministic = bool(pol.temperature <= 0.0)
            pol.name = name
            return pol

        pre_model = ActorCriticEntityTx(post_model.cfg).to(self.device)
        pre_model.load_state_dict(post_model.state_dict())
        _restore_actor_state(pre_model, pre_actor_state)
        pre_model.eval()
        post_model.eval()

        eval_temp = max(0.0, float(getattr(self.exit_cfg, "eval_temp", 0.0)))
        post_pol = _wrap_in_memory(post_model, "exit_post", eval_temp)
        pre_pol = _wrap_in_memory(pre_model, "exit_pre", eval_temp)

        tp = self.repo_root / "third_party_bots"
        meshes_dir = self._resolve_collision_meshes_dir()
        seed_pairs = max(1, int(getattr(self.exit_cfg, "eval_external_seed_pairs", 4)))
        reg_s = float(self.exit_cfg.eval_regulation_seconds)
        base_seed = int(self._np_rng.integers(1, 2**30))
        post_op_gd = 0.0
        pre_op_gd = 0.0
        n_anc = 0

        for anc_name in anchors:
            key = str(anc_name).strip().lower()
            if key == "nexto":
                bot = NextoBot(tp / "nexto" / "nexto-model.pt", device="cpu")
            elif key == "london":
                bot = LondonBot(tp / "redd", device="cpu")
            elif key == "chronos":
                bot = ChronosBot(tp / "chronos", device="cpu")
            else:
                raise ValueError(f"Unsupported external ExIt gate anchor: {anc_name!r} (allowed: nexto, london, chronos)")

            p_diff = 0
            q_diff = 0
            n_games = 2 * seed_pairs
            for sp in range(seed_pairs):
                sd = base_seed + sp * 997
                # Side 1: Agudo blue vs External orange
                m_post_b = run_match_1v1_native_cadence(
                    post_pol, bot, seed=sd, regulation_seconds=reg_s, collision_meshes_dir=meshes_dir
                )
                m_pre_b = run_match_1v1_native_cadence(
                    pre_pol, bot, seed=sd, regulation_seconds=reg_s, collision_meshes_dir=meshes_dir
                )
                p_diff += int(m_post_b["blue_open_play_goals"]) - int(m_post_b["orange_open_play_goals"])
                q_diff += int(m_pre_b["blue_open_play_goals"]) - int(m_pre_b["orange_open_play_goals"])
                # Side 2: External blue vs Agudo orange
                m_post_o = run_match_1v1_native_cadence(
                    bot, post_pol, seed=sd, regulation_seconds=reg_s, collision_meshes_dir=meshes_dir
                )
                m_pre_o = run_match_1v1_native_cadence(
                    bot, pre_pol, seed=sd, regulation_seconds=reg_s, collision_meshes_dir=meshes_dir
                )
                p_diff += int(m_post_o["orange_open_play_goals"]) - int(m_post_o["blue_open_play_goals"])
                q_diff += int(m_pre_o["orange_open_play_goals"]) - int(m_pre_o["blue_open_play_goals"])

            post_op_gd += float(p_diff) / float(max(n_games, 1))
            pre_op_gd += float(q_diff) / float(max(n_games, 1))
            n_anc += 1

        del pre_model
        if n_anc == 0:
            return {"ext_post_op_gd": 0.0, "ext_pre_op_gd": 0.0, "ext_op_delta": 0.0}
        post_mean = post_op_gd / float(n_anc)
        pre_mean = pre_op_gd / float(n_anc)
        return {
            "ext_post_op_gd": post_mean,
            "ext_pre_op_gd": pre_mean,
            "ext_op_delta": post_mean - pre_mean,
        }

    def _grade_post_vs_pre(
        self,
        *,
        post_model: ActorCriticEntityTx,
        pre_actor_state: dict[str, dict[str, torch.Tensor]],
        eval_team_sizes: list[int],
        mode_banks: dict[int, str | None] | None = None,
    ) -> tuple[dict[str, float], list[dict[str, Any]]]:
        """Run paired side-swapped raw-policy H2H of post vs pre across active modes."""
        pre_model = ActorCriticEntityTx(post_model.cfg).to(self.device)
        pre_model.load_state_dict(post_model.state_dict())
        _restore_actor_state(pre_model, pre_actor_state)
        pre_model.eval()
        for p in pre_model.parameters():
            p.requires_grad_(False)

        sim_threads = (
            int(self.exit_cfg.search_sim_threads)
            if int(self.exit_cfg.search_sim_threads) > 0
            else _detect_cgroup_cpus()
        )
        eval_ctx = BatchedEvalContext(
            device=str(self.device),
            sim_threads=sim_threads,
            use_bf16=bool(self.exit_cfg.search_use_bf16 and self.device.type == "cuda"),
            repo_root=self.repo_root,
        )

        per_mode_reports: list[dict[str, Any]] = []
        tot_wins = 0
        tot_draws = 0
        tot_losses = 0
        tot_games = 0
        tot_ga = 0
        tot_gb = 0
        tot_koa = 0
        tot_kob = 0
        tot_opena = 0
        tot_openb = 0

        eval_kw_cfg = max(
            0.0, min(1.0, float(getattr(self.exit_cfg, "eval_kickoff_weight", 0.25)))
        )

        try:
            for ts in eval_team_sizes:
                ts_i = int(ts)
                eval_snaps: list[ArenaSnapshot] | None = None
                eval_kw: float | None = None
                if eval_kw_cfg < 1.0 and mode_banks is not None:
                    raw_bank = mode_banks.get(ts_i)
                    resolved_bank = self._resolve_bank_path(raw_bank)
                    if resolved_bank is not None:
                        snaps_loaded, _ = load_snapshot_bank(str(resolved_bank))
                        matching = [
                            s
                            for s in snaps_loaded
                            if s.num_blue == ts_i and s.num_orange == ts_i
                        ]
                        if matching:
                            eval_snaps = matching
                            eval_kw = eval_kw_cfg

                rep = eval_ctx.eval_models_h2h(
                    model_a=post_model,
                    model_b=pre_model,
                    team_size=ts_i,
                    seed_pairs=int(self.exit_cfg.eval_seed_pairs),
                    regulation_seconds=float(self.exit_cfg.eval_regulation_seconds),
                    base_seed=int(self._np_rng.integers(100000, 9000000)),
                    action_temp=float(self.exit_cfg.eval_temp),
                    snapshot_bank=eval_snaps,
                    kickoff_weight=eval_kw,
                    tick_skip=int(self.cfg.sim.tick_skip),
                    action_delay=int(self.cfg.sim.action_delay),
                    label_b=f"exit_r{self.round_idx:04d}_pre",
                    rng_gen=self._torch_gen,
                )
                per_mode_reports.append(rep)
                tot_wins += int(rep["wins"])
                tot_draws += int(rep["draws"])
                tot_losses += int(rep["losses"])
                tot_games += int(rep["games"])
                tot_ga += int(rep["goals_a"])
                tot_gb += int(rep["goals_b"])
                tot_koa += int(rep["ko_goals_a"])
                tot_kob += int(rep["ko_goals_b"])
                tot_opena += int(rep["open_goals_a"])
                tot_openb += int(rep["open_goals_b"])
        finally:
            del pre_model, eval_ctx
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        pts = float(tot_wins) + 0.5 * float(tot_draws)
        wr = pts / float(max(tot_games, 1))
        se = math.sqrt(max(wr * (1.0 - wr), 1e-4) / float(max(tot_games, 1)))
        ci95_lo = max(0.0, wr - 1.96 * se)
        ci95_hi = min(1.0, wr + 1.96 * se)
        p_val = _normal_one_sided_p(pts, tot_games, p0=0.5)

        summary = {
            "games": float(tot_games),
            "wins": float(tot_wins),
            "draws": float(tot_draws),
            "losses": float(tot_losses),
            "win_rate": float(wr),
            "se": float(se),
            "ci95_lo": float(ci95_lo),
            "ci95_hi": float(ci95_hi),
            "p_value_one_sided": float(p_val),
            "goals_post": float(tot_ga),
            "goals_pre": float(tot_gb),
            "ko_goals_post": float(tot_koa),
            "ko_goals_pre": float(tot_kob),
            "open_goals_post": float(tot_opena),
            "open_goals_pre": float(tot_openb),
        }
        return summary, per_mode_reports

    def run_phase(
        self,
        *,
        learner: Any,
        current_step: int,
        current_iter: int,
        exit_buffer: Any | None = None,
        parent_policy_hash: str | None = None,
    ) -> dict[str, float]:
        """Execute one full periodic ExIt phase and return `exit/*` telemetry dict.

        Note: Only fork the CPU default RNG (never CUDA default RNG, and never
        call `torch.manual_seed` which resets CUDA default generator state),
        because live inference CUDA graphs (`unified_slot.launch_infer`) hold
        Philox offset state on the default CUDA generator. All ExIt CUDA/CPU
        randomness uses isolated `self._torch_gen`, `self._np_rng`, and
        `MuZeroSearchFrontend`'s private generators.
        """
        with torch.random.fork_rng(devices=[]):
            return self._run_phase_impl(
                learner=learner,
                current_step=current_step,
                current_iter=current_iter,
                exit_buffer=exit_buffer,
                parent_policy_hash=parent_policy_hash,
            )

    def _run_phase_impl(
        self,
        *,
        learner: Any,
        current_step: int,
        current_iter: int,
        exit_buffer: Any | None = None,
        parent_policy_hash: str | None = None,
    ) -> dict[str, float]:
        t_phase_start = time.perf_counter()
        step_i = int(current_step)
        iter_i = int(current_iter)
        model: ActorCriticEntityTx = learner.model

        # 1) Advance trigger schedule and counters
        self.round_idx += 1
        self.total_phases_run += 1
        self.last_exit_step = step_i
        self.next_trigger_step = step_i + max(1, int(self.exit_cfg.interval_steps))

        # 2) Snapshot pre-ExIt actor (and optional critic) state (CPU detached) and optionally save `_pre` bundle
        pre_actor_state = _snapshot_actor_state(model)
        refine_critic_enabled = bool(getattr(self.exit_cfg, "refine_critic_enabled", False))
        pre_critic_state = _snapshot_critic_state(model) if refine_critic_enabled else None
        pre_meta_hash = parent_policy_hash
        if bool(self.exit_cfg.save_pre_post_checkpoints):
            pre_dir = (
                self.output_dir
                / "checkpoints"
                / "exit"
                / f"exit_r{self.round_idx:04d}_step_{step_i:012d}_pre"
            )
            pre_meta = save_checkpoint_bundle(
                pre_dir,
                model,
                step=step_i,
                iteration=iter_i,
                run_name=self.cfg.run_name,
                parent_policy_hash=parent_policy_hash,
            )
            pre_meta_hash = pre_meta.policy_hash

        # 3 & 4) Per-mode state collection + batched Sampled Gumbel MuZero search
        mode_allocs = self._resolve_mode_allocations(int(self.exit_cfg.num_states))
        active_modes = [ts for (ts, _, _, _) in mode_allocs]
        mode_banks: dict[int, str | None] = {ts: bp for (ts, _, bp, _) in mode_allocs}

        anchor_total_cfg = max(0, int(getattr(self.exit_cfg, "anchor_num_states", 8192)))
        anchor_alloc_map: dict[int, int] = {}
        if anchor_total_cfg > 0:
            for a_ts, a_n, _, _ in self._resolve_mode_allocations(anchor_total_cfg):
                anchor_alloc_map[int(a_ts)] = int(a_n)

        all_entities: list[torch.Tensor] = []
        all_emask: list[torch.Tensor] = []
        all_amask: list[torch.Tensor] = []
        all_target_probs: list[torch.Tensor] = []
        all_q_gain: list[torch.Tensor] = []
        all_root_v: list[torch.Tensor] = []
        all_v_mix: list[torch.Tensor] = []
        # Value-only targets from BOTH full (policy+value) and fast (value-only) Wu (2019) playouts
        all_val_entities: list[torch.Tensor] = []
        all_val_emask: list[torch.Tensor] = []
        all_val_v_mix: list[torch.Tensor] = []
        total_fast_roots = 0

        all_anc_entities: list[torch.Tensor] = []
        all_anc_emask: list[torch.Tensor] = []
        all_anc_amask: list[torch.Tensor] = []

        t_collect_s = 0.0
        t_search_s = 0.0
        cnt_goal_rewind = 0
        cnt_high_dv = 0
        cnt_uniform = 0
        cnt_fallback = 0
        dv_triggers_tot = 0
        dv_neg_tot = 0
        dv_pos_tot = 0
        dv_near_goal_tot = 0
        dv_abs_sum_tot = 0.0
        dv_rewind_sum_tot = 0.0
        dv_rewound_tot = 0

        w_roots_total = 0
        w_override_sum = 0.0
        w_depth_sum = 0.0
        w_lookahead_sum = 0.0
        w_z_m_sum = 0.0
        total_term_hits = 0.0

        search_gamma = (
            float(self.exit_cfg.search_gamma)
            if self.exit_cfg.search_gamma is not None
            else float(self.cfg.ppo.gamma_sparse)
        )
        max_sim_arenas = max(2, int(self.exit_cfg.search_max_sim_arenas))
        max_batch_roots = min(
            max(1, int(self.exit_cfg.search_batch_roots)),
            max(1, max_sim_arenas // 2),
        )
        use_bf16_search = bool(self.exit_cfg.search_use_bf16 and self.device.type == "cuda")
        compile_cuda = bool(
            getattr(self.exit_cfg, "search_compile_cuda", False)
            and self.device.type == "cuda"
        )

        for ts, mode_n_states, bank_path, kw in mode_allocs:
            t_c0 = time.perf_counter()
            snaps, ego_lps, c_counts, anc_snaps, anc_lps = self._collect_mode_states(
                model,
                team_size=ts,
                target_states=mode_n_states,
                bank_path=bank_path,
                kickoff_weight=kw,
                anchor_target=anchor_alloc_map.get(int(ts), 0),
            )
            t_collect_s += time.perf_counter() - t_c0
            cnt_goal_rewind += int(c_counts["goal_rewind"])
            cnt_high_dv += int(c_counts["high_dv"])
            cnt_uniform += int(c_counts["uniform"])
            cnt_fallback += int(c_counts["fallback"])
            dv_triggers_tot += int(c_counts["dv_triggers"])
            dv_neg_tot += int(c_counts["dv_neg_count"])
            dv_pos_tot += int(c_counts["dv_pos_count"])
            dv_near_goal_tot += int(c_counts["dv_near_goal_count"])
            dv_abs_sum_tot += float(c_counts["dv_abs_sum"])
            dv_rewind_sum_tot += float(c_counts["dv_rewind_steps_sum"])
            dv_rewound_tot += int(c_counts.get("dv_rewound_count", 0.0))

            if not snaps:
                continue

            t_s0 = time.perf_counter()
            full_prob = float(getattr(self.exit_cfg, "playout_cap_full_prob", 1.0))
            opp_p_frac = float(getattr(self.exit_cfg, "opp_perturb_frac", 0.0))
            opp_p_temp = float(getattr(self.exit_cfg, "opp_perturb_temp", 1.0))
            n_snaps_m = len(snaps)
            if full_prob < 0.999 and n_snaps_m > 1:
                full_mask_np = self._np_rng.random(n_snaps_m) < full_prob
                if not full_mask_np.any():
                    full_mask_np[0] = True
                full_idx = [i for i, flag in enumerate(full_mask_np) if flag]
                fast_idx = [i for i, flag in enumerate(full_mask_np) if not flag]
            else:
                full_idx = list(range(n_snaps_m))
                fast_idx = []

            frontend_cfg = MuZeroFrontendConfig(
                bundle_path="",
                critic_path=self.exit_cfg.critic_path,
                repo_root=str(self.repo_root),
                team_size=ts,
                action_mode=str(self.exit_cfg.action_mode),
                num_candidates=int(self.exit_cfg.num_candidates),
                num_simulations=int(self.exit_cfg.num_simulations),
                edge_steps=int(self.exit_cfg.edge_steps),
                action_hold_steps=int(self.exit_cfg.action_hold_steps),
                tick_skip=int(self.cfg.sim.tick_skip),
                search_gamma=search_gamma,
                proposal_temp=float(self.exit_cfg.proposal_temp),
                opp_perturb_frac=opp_p_frac,
                opp_perturb_temp=opp_p_temp,
                c_visit=float(self.exit_cfg.c_visit),
                c_scale=float(self.exit_cfg.c_scale),
                rescale_values=bool(self.exit_cfg.rescale_values),
                max_batch_roots=max_batch_roots,
                max_sim_arenas=max_sim_arenas,
                sim_threads=int(self.exit_cfg.search_sim_threads),
                device=str(self.device),
                seed=int(self._np_rng.integers(1, 2**31 - 1)),
                use_bf16=use_bf16_search,
                compile_cuda=compile_cuda,
            )
            was_training = model.training
            frontend = MuZeroSearchFrontend(frontend_cfg, model=model)
            try:
                ent_all, em_all, am_all = _extract_obs_from_snapshots(
                    frontend.sim_grp,
                    frontend.sim_buf,
                    frontend.n_sim_arenas,
                    2 * ts,
                    snaps,
                    ego_lps,
                )
                if anc_snaps:
                    a_ent_m, a_em_m, a_am_m = _extract_obs_from_snapshots(
                        frontend.sim_grp,
                        frontend.sim_buf,
                        frontend.n_sim_arenas,
                        2 * ts,
                        anc_snaps,
                        anc_lps,
                    )
                    all_anc_entities.append(a_ent_m)
                    all_anc_emask.append(a_em_m)
                    all_anc_amask.append(a_am_m)

                # Full playouts (policy + value targets)
                full_snaps = [snaps[i] for i in full_idx]
                full_lps = [ego_lps[i] for i in full_idx]
                full_idx_t = torch.tensor(full_idx, dtype=torch.long)
                ent_m = ent_all.index_select(0, full_idx_t)
                em_m = em_all.index_select(0, full_idx_t)
                am_m = am_all.index_select(0, full_idx_t)
                tgt_m, qg_m, rv_m, vm_m, s_stats = frontend.solve_batch(
                    full_snaps, full_lps, ent_m, em_m, am_m
                )
                all_val_entities.append(ent_m)
                all_val_emask.append(em_m)
                all_val_v_mix.append(vm_m.cpu().float())

                # Fast playouts (Wu 2019: value-only, policy_mask=0 — NEVER enters actor distillation or exit_buffer!)
                if fast_idx:
                    fast_snaps = [snaps[i] for i in fast_idx]
                    fast_lps = [ego_lps[i] for i in fast_idx]
                    fast_idx_t = torch.tensor(fast_idx, dtype=torch.long)
                    ent_f = ent_all.index_select(0, fast_idx_t)
                    em_f = em_all.index_select(0, fast_idx_t)
                    am_f = am_all.index_select(0, fast_idx_t)
                    fast_sims = max(2, int(getattr(self.exit_cfg, "fast_num_simulations", 8)))
                    fast_cands = min(fast_sims, max(2, int(getattr(self.exit_cfg, "fast_num_candidates", 8))))
                    orig_sims = frontend.num_simulations
                    orig_cands = frontend.m_cands
                    try:
                        frontend.num_simulations = fast_sims
                        frontend.m_cands = fast_cands
                        _, _, _, vm_f, _ = frontend.solve_batch(
                            fast_snaps, fast_lps, ent_f, em_f, am_f
                        )
                    finally:
                        frontend.num_simulations = orig_sims
                        frontend.m_cands = orig_cands
                    all_val_entities.append(ent_f)
                    all_val_emask.append(em_f)
                    all_val_v_mix.append(vm_f.cpu().float())
                    total_fast_roots += len(fast_idx)
            finally:
                if hasattr(frontend, "close"):
                    frontend.close()
                del frontend
                model.train(was_training)
                gc.collect()
            t_search_s += time.perf_counter() - t_s0

            n_m = int(tgt_m.shape[0])
            w_roots_total += n_m
            w_override_sum += float(s_stats.get("override_rate", 0.0)) * float(n_m)
            w_depth_sum += float(s_stats.get("mean_tree_depth", 0.0)) * float(n_m)
            w_lookahead_sum += float(s_stats.get("mean_lookahead_s", 0.0)) * float(n_m)
            w_z_m_sum += float(s_stats.get("mean_z_m", 0.0)) * float(n_m)
            total_term_hits += float(s_stats.get("terminal_hits", 0.0))

            all_entities.append(ent_m)
            all_emask.append(em_m)
            all_amask.append(am_m)
            all_target_probs.append(tgt_m.cpu().float())
            all_q_gain.append(qg_m.cpu().float())
            all_root_v.append(rv_m.cpu().float())
            all_v_mix.append(vm_m.cpu().float())

        if all_entities:
            cat_ent = torch.cat(all_entities, dim=0)
            cat_em = torch.cat(all_emask, dim=0)
            cat_am = torch.cat(all_amask, dim=0)
            cat_tgt = torch.cat(all_target_probs, dim=0)
            cat_qg = torch.cat(all_q_gain, dim=0)
            cat_rv = torch.cat(all_root_v, dim=0)
            cat_vm = torch.cat(all_v_mix, dim=0)
        else:
            exit_action_mode = str(
                getattr(self.exit_cfg, "action_mode", "sampled_factored8")
            ).strip().lower()
            t_dim = (
                29
                if (getattr(model, "is_factored", True) and exit_action_mode == "sampled_factored8")
                else NUM_ACTIONS
            )
            cat_ent = torch.empty((0, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
            cat_em = torch.empty((0, ENTITY_COUNT), dtype=torch.uint8)
            cat_am = torch.empty((0, NUM_ACTIONS), dtype=torch.uint8)
            cat_tgt = torch.empty((0, t_dim), dtype=torch.float32)
            cat_qg = torch.empty((0,), dtype=torch.float32)
            cat_rv = torch.empty((0,), dtype=torch.float32)
            cat_vm = torch.empty((0,), dtype=torch.float32)

        roots_collected = int(cat_qg.shape[0])
        min_qg = float(self.exit_cfg.min_q_gain)
        if roots_collected > 0:
            keep_mask = (
                torch.isfinite(cat_qg)
                & torch.isfinite(cat_tgt).all(dim=-1)
                & (cat_qg >= min_qg)
            )
            kept_ent = cat_ent[keep_mask]
            kept_em = cat_em[keep_mask]
            kept_am = cat_am[keep_mask]
            kept_tgt = cat_tgt[keep_mask]
            kept_qg = cat_qg[keep_mask]
        else:
            kept_ent, kept_em, kept_am, kept_tgt, kept_qg = (
                cat_ent,
                cat_em,
                cat_am,
                cat_tgt,
                cat_qg,
            )

        roots_kept = int(kept_qg.shape[0])
        self.total_roots_searched += roots_collected
        self.total_roots_kept += roots_kept
        keep_rate = float(roots_kept) / float(max(roots_collected, 1))
        buffer_added = 0

        # 5) PPG KL Refinement (actor-only, critic strictly frozen)
        cat_anc_ent = torch.cat(all_anc_entities, dim=0) if all_anc_entities else None
        cat_anc_em = torch.cat(all_anc_emask, dim=0) if all_anc_emask else None
        cat_anc_am = torch.cat(all_anc_amask, dim=0) if all_anc_amask else None

        t_r0 = time.perf_counter()
        refine_stats = self._refine_actor_ppg(
            learner=learner,
            entities=kept_ent,
            entity_mask=kept_em,
            action_mask=kept_am,
            target_probs=kept_tgt,
            q_gain=kept_qg,
            anchor_entities=cat_anc_ent,
            anchor_entity_mask=cat_anc_em,
            anchor_action_mask=cat_anc_am,
        )
        critic_refine_stats = {"critic_loss": 0.0, "critic_epochs": 0.0, "critic_targets": 0.0}
        if refine_critic_enabled and all_val_entities:
            cat_val_ent = torch.cat(all_val_entities, dim=0)
            cat_val_em = torch.cat(all_val_emask, dim=0)
            cat_val_vm = torch.cat(all_val_v_mix, dim=0)
            critic_refine_stats = self._refine_critic_hl_gauss(
                learner=learner,
                val_entities=cat_val_ent,
                val_entity_mask=cat_val_em,
                val_v_mix=cat_val_vm,
                anchor_entities=cat_anc_ent,
                anchor_entity_mask=cat_anc_em,
            )
        t_refine_s = time.perf_counter() - t_r0
        if hasattr(learner, "invalidate_step_graphs") and callable(learner.invalidate_step_graphs):
            learner.invalidate_step_graphs()

        # 6) Save optional `_post` checkpoint & run paired side-swapped raw-policy H2H grading
        if bool(self.exit_cfg.save_pre_post_checkpoints):
            post_dir = (
                self.output_dir
                / "checkpoints"
                / "exit"
                / f"exit_r{self.round_idx:04d}_step_{step_i:012d}_post"
            )
            save_checkpoint_bundle(
                post_dir,
                model,
                step=step_i,
                iteration=iter_i,
                run_name=self.cfg.run_name,
                parent_policy_hash=pre_meta_hash,
            )

        t_e0 = time.perf_counter()
        eval_enabled = bool(self.exit_cfg.eval_enabled) and (roots_kept > 0)
        h2h_summary: dict[str, float] = {
            "games": 0.0,
            "wins": 0.0,
            "draws": 0.0,
            "losses": 0.0,
            "win_rate": 0.5,
            "se": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 1.0,
            "p_value_one_sided": 1.0,
            "goals_post": 0.0,
            "goals_pre": 0.0,
            "ko_goals_post": 0.0,
            "ko_goals_pre": 0.0,
            "open_goals_post": 0.0,
            "open_goals_pre": 0.0,
        }
        per_mode_reports: list[dict[str, Any]] = []

        ext_gate_stats = {"ext_post_op_gd": 0.0, "ext_pre_op_gd": 0.0, "ext_op_delta": 0.0}
        ext_anchors = list(getattr(self.exit_cfg, "eval_external_anchors", []) or [])
        if eval_enabled:
            eval_modes = (
                list(dict.fromkeys(int(t) for t in self.exit_cfg.eval_team_sizes))
                if self.exit_cfg.eval_team_sizes
                else active_modes
            )
            h2h_summary, per_mode_reports = self._grade_post_vs_pre(
                post_model=model,
                pre_actor_state=pre_actor_state,
                eval_team_sizes=eval_modes,
                mode_banks=mode_banks,
            )
            if ext_anchors:
                ext_gate_stats = self._grade_external_open_play(
                    post_model=model,
                    pre_actor_state=pre_actor_state,
                    anchors=ext_anchors,
                )
        t_eval_s = time.perf_counter() - t_e0

        # Rollback gate
        if roots_kept == 0:
            accepted = 0.0
            rolled_back = 0.0
        else:
            min_wr = float(self.exit_cfg.min_accept_winrate)
            h2h_wr = float(h2h_summary["win_rate"])
            # Reject exact 50.0% ties when min_accept_winrate >= 0.50 (while preserving min_accept_winrate=0.0 guaranteed-accept semantics)
            below_gate = (h2h_wr <= min_wr) if min_wr >= 0.50 else (h2h_wr < min_wr)
            max_ext_drop = float(getattr(self.exit_cfg, "eval_external_max_op_drop", 0.5))
            ext_regressed = bool(ext_anchors) and (float(ext_gate_stats["ext_op_delta"]) < -max_ext_drop)
            rejected = (
                eval_enabled
                and bool(self.exit_cfg.rollback_on_regression)
                and (below_gate or ext_regressed)
            )
            if rejected:
                _restore_actor_state(model, pre_actor_state)
                if pre_critic_state is not None:
                    _restore_critic_state(model, pre_critic_state)
                accepted = 0.0
                rolled_back = 1.0
                self.total_phases_rolled_back += 1
            else:
                accepted = 1.0
                rolled_back = 0.0
                self.total_phases_accepted += 1
                if exit_buffer is not None and roots_kept > 0:
                    buffer_added = int(
                        exit_buffer.add_batch(
                            kept_ent,
                            kept_em,
                            kept_am,
                            kept_tgt,
                            kept_qg,
                            current_step=step_i,
                        )
                    )
                if bool(self.exit_cfg.reset_ppo_actor_momentum_on_accept):
                    if hasattr(learner, "reset_actor_momentum_inplace") and callable(
                        learner.reset_actor_momentum_inplace
                    ):
                        learner.reset_actor_momentum_inplace()
                    else:
                        opt = getattr(learner, "actor_optimizer", None)
                        if opt is not None:
                            for st in opt.state.values():
                                if (
                                    isinstance(st, dict)
                                    and "exp_avg" in st
                                    and isinstance(st["exp_avg"], torch.Tensor)
                                ):
                                    st["exp_avg"].zero_()

        # Append grading record to exit_grading.jsonl
        if eval_enabled:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            grading_record = {
                "round": int(self.round_idx),
                "step": step_i,
                "iter": iter_i,
                "timestamp": time.time(),
                "accepted": bool(accepted > 0.5),
                "rolled_back": bool(rolled_back > 0.5),
                "min_accept_winrate": float(self.exit_cfg.min_accept_winrate),
                "games": int(h2h_summary["games"]),
                "wins": int(h2h_summary["wins"]),
                "draws": int(h2h_summary["draws"]),
                "losses": int(h2h_summary["losses"]),
                "win_rate": round(h2h_summary["win_rate"], 4),
                "se": round(h2h_summary["se"], 4),
                "ci95_lo": round(h2h_summary["ci95_lo"], 4),
                "ci95_hi": round(h2h_summary["ci95_hi"], 4),
                "ci95": [round(h2h_summary["ci95_lo"], 4), round(h2h_summary["ci95_hi"], 4)],
                "p_value_one_sided": round(h2h_summary["p_value_one_sided"], 6),
                "goals_post": int(h2h_summary["goals_post"]),
                "goals_pre": int(h2h_summary["goals_pre"]),
                "ko_goals_post": int(h2h_summary["ko_goals_post"]),
                "ko_goals_pre": int(h2h_summary["ko_goals_pre"]),
                "open_goals_post": int(h2h_summary["open_goals_post"]),
                "open_goals_pre": int(h2h_summary["open_goals_pre"]),
                "per_mode": per_mode_reports,
                "refine": refine_stats,
            }
            with (self.output_dir / "exit_grading.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(grading_record, sort_keys=True) + "\n")

        # Invalidate captured learner CUDA graphs before empty_cache() so graphs recapture cleanly
        if hasattr(learner, "invalidate_step_graphs") and callable(learner.invalidate_step_graphs):
            learner.invalidate_step_graphs()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        t_total_s = time.perf_counter() - t_phase_start
        search_roots_per_sec = float(roots_collected) / max(t_search_s, 1e-6)
        mean_q_gain = float(cat_qg.mean().item()) if roots_collected > 0 else 0.0
        kept_mean_q_gain = float(kept_qg.mean().item()) if roots_kept > 0 else 0.0
        v_mix_mean = float(cat_vm.mean().item()) if roots_collected > 0 else 0.0
        root_v_mean = float(cat_rv.mean().item()) if roots_collected > 0 else 0.0
        denom_r = float(max(w_roots_total, 1))
        dv_denom = float(max(dv_triggers_tot, 1))
        has_dv = dv_triggers_tot > 0

        return {
            "exit/round": float(self.round_idx),
            "exit/step": float(step_i),
            "exit/iter": float(iter_i),
            "exit/next_trigger_step": float(self.next_trigger_step),
            "exit/total_phases_run": float(self.total_phases_run),
            "exit/total_phases_accepted": float(self.total_phases_accepted),
            "exit/total_phases_rolled_back": float(self.total_phases_rolled_back),
            "exit/accepted": float(accepted),
            "exit/rolled_back": float(rolled_back),
            "exit/time_collect_s": float(t_collect_s),
            "exit/time_search_s": float(t_search_s),
            "exit/time_refine_s": float(t_refine_s),
            "exit/time_eval_s": float(t_eval_s),
            "exit/time_total_s": float(t_total_s),
            "exit/roots_collected": float(roots_collected),
            "exit/roots_kept": float(roots_kept),
            "exit/keep_rate": float(keep_rate),
            "exit/roots_goal_rewind": float(cnt_goal_rewind),
            "exit/roots_high_dv": float(cnt_high_dv),
            "exit/roots_uniform": float(cnt_uniform),
            "exit/roots_fallback": float(cnt_fallback),
            "exit/dv_triggers": float(dv_triggers_tot),
            "exit/dv_neg_frac": float(dv_neg_tot / dv_denom) if has_dv else 0.0,
            "exit/dv_pos_frac": float(dv_pos_tot / dv_denom) if has_dv else 0.0,
            "exit/dv_near_goal_frac": float(dv_near_goal_tot / dv_denom) if has_dv else 0.0,
            "exit/dv_mean_abs": float(dv_abs_sum_tot / dv_denom) if has_dv else 0.0,
            "exit/dv_mean_rewind_steps": float(dv_rewind_sum_tot / dv_denom) if has_dv else 0.0,
            "exit/dv_rewound_frac": float(dv_rewound_tot / dv_denom) if has_dv else 0.0,
            "exit/search_roots_per_sec": float(search_roots_per_sec),
            "exit/search_mean_q_gain": float(mean_q_gain),
            "exit/search_kept_mean_q_gain": float(kept_mean_q_gain),
            "exit/search_v_mix_mean": float(v_mix_mean),
            "exit/search_root_v_mean": float(root_v_mean),
            "exit/search_mean_z_m": float(w_z_m_sum / denom_r),
            "exit/search_override_rate": float(w_override_sum / denom_r),
            "exit/search_mean_tree_depth": float(w_depth_sum / denom_r),
            "exit/search_mean_lookahead_s": float(w_lookahead_sum / denom_r),
            "exit/search_terminal_hits": float(total_term_hits),
            "exit/buffer_added": float(buffer_added),
            "exit/refine_epochs_run": float(refine_stats["epochs_run"]),
            "exit/refine_early_stopped_kl": float(refine_stats["early_stopped_kl"]),
            "exit/refine_kl_target_start": float(refine_stats["kl_target_start"]),
            "exit/refine_kl_target_end": float(refine_stats["kl_target_end"]),
            "exit/refine_kl_anchor_end": float(refine_stats["kl_anchor_end"]),
            "exit/refine_kl_anchor_searched_end": float(
                refine_stats.get("kl_anchor_searched_end", refine_stats["kl_anchor_end"])
            ),
            "exit/refine_anchor_states": float(refine_stats.get("anchor_states_used", 0.0)),
            "exit/refine_entropy_pre": float(refine_stats["entropy_pre"]),
            "exit/refine_entropy_post": float(refine_stats["entropy_post"]),
            "exit/refine_grad_norm": float(refine_stats["grad_norm"]),
            "exit/eval_enabled": float(1.0 if eval_enabled else 0.0),
            "exit/h2h_games": float(h2h_summary["games"]),
            "exit/h2h_wins": float(h2h_summary["wins"]),
            "exit/h2h_draws": float(h2h_summary["draws"]),
            "exit/h2h_losses": float(h2h_summary["losses"]),
            "exit/h2h_win_rate": float(h2h_summary["win_rate"]),
            "exit/h2h_se": float(h2h_summary["se"]),
            "exit/h2h_ci95_lo": float(h2h_summary["ci95_lo"]),
            "exit/h2h_ci95_hi": float(h2h_summary["ci95_hi"]),
            "exit/h2h_p_value_one_sided": float(h2h_summary["p_value_one_sided"]),
            "exit/h2h_goals_post": float(h2h_summary["goals_post"]),
            "exit/h2h_goals_pre": float(h2h_summary["goals_pre"]),
            "exit/h2h_ko_goals_post": float(h2h_summary["ko_goals_post"]),
            "exit/h2h_ko_goals_pre": float(h2h_summary["ko_goals_pre"]),
            "exit/h2h_open_goals_post": float(h2h_summary["open_goals_post"]),
            "exit/h2h_open_goals_pre": float(h2h_summary["open_goals_pre"]),
            "exit/fast_roots_value_only": float(total_fast_roots),
            "exit/critic_refine_loss": float(critic_refine_stats["critic_loss"]),
            "exit/critic_refine_targets": float(critic_refine_stats["critic_targets"]),
            "exit/ext_op_delta": float(ext_gate_stats["ext_op_delta"]),
        }
