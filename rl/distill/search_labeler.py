"""Stage 2: Selective Gumbel Sequential-Halving Search Distillation.

Uses sim_core's lossless `ArenaSnapshot` + deterministic `restore_snapshots` to run
GPU-batched, closed-loop physics lookahead on the top 10-15% most critical frames:
  1. Frame Gating: triggers on |Delta V|, high teacher entropy, close ball proximity,
     50/50 challenges, and imminent shots/saves (targeting 10-15% of rollout frames).
  2. Two-Stage Sequential Halving:
       - Propose m = 64 candidates via Gumbel-Top-k (always including teacher argmax).
       - Coarse Prune: hold candidate 1 tick_skip (8 ticks) + 40 ticks rollout -> keep top 16.
       - Deep Verify: continue top 16 survivors for 128 ticks (~1.07s) -> score with V(s') or +-1.
       - Anti-Bias Guard: perturb opponent actions on 25-50% of branches.
  3. Margin-Gated Completed-Q Soft Targets: converts searched Q values into full legal-masked
     soft targets without chasing critic noise (deadband delta_margin = 0.02, tau_floor = 0.02).
  4. Mixed-Minibatch Distillation:
       L = 0.5 * CE(student, pi_target_search) + 0.5 * DenoisedKL(student, teacher).
"""
from __future__ import annotations

import gc
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from rl.curriculum.dataset import load_snapshot_bank
from rl.distill.fast_obs import RawStateBuffers
from rl.distill.losses import (
    HLGaussCritic,
    build_completed_q_target,
    compute_anchor_kl_per_sample,
    compute_cross_entropy_target,
    compute_denoised_kl_discrete90,
    compute_denoised_kl_factored8,
    solve_entropy_capped_temperature,
)
from rl.distill.teachers import DistillTeacher, M_90_TO_29
from rl.eval.bots import ACTION_TABLE_90
from rl.models import (
    ActorCriticEntityTx,
    FACTORED_OFFSETS,
    FACTORED_TOTAL_LOGITS,
    factored_active_axis_mask,
    factored_bins_to_controls,
    greedy_factored_controls,
)
from rl.models.heads import NEG_INF_MASK_VALUE
from rl.zoo.bundle import load_checkpoint_bundle, save_checkpoint_bundle
from sim_core import (
    ArenaSnapshot,
    ENTITY_COUNT,
    ENTITY_DIM,
    NUM_ACTIONS,
    TERMINAL_NORMAL,
    make_sim_group,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class SearchConfig:
    teacher: str
    init_bundle: str                        # Stage 1 student bundle
    out_dir: str
    critic_path: str | None = None          # Optional standalone HLGaussCritic from Stage 1
    repo_root: str = str(REPO_ROOT)
    modes: list[int] | None = None

    # Rollout & Frame Gating (targets 10-25% raw trigger -> top-k budget)
    rollout_frames_per_mode: int = 100_000
    target_gate_fraction: float = 0.125
    max_search_roots_per_mode: int = 8_000
    gate_dv_thresh: float = 0.15
    gate_entropy_thresh: float = 2.80       # Above Chronos/Nexto routine H~2.3-2.6 so gate focuses on true tactical spikes
    gate_ball_prox_uu: float = 500.0
    gate_5050_ego_uu: float = 850.0
    gate_5050_opp_uu: float = 850.0
    gate_shot_y_uu: float = 3400.0
    gate_shot_vy_uu: float = 600.0

    # Two-Stage Sequential Halving (64 @ 48 ticks -> 16 @ 128 ticks)
    num_candidates: int = 64
    num_survivors: int = 16
    coarse_ticks: int = 48
    deep_ticks: int = 128
    tick_skip: int = 8
    search_gamma: float = 0.995
    search_batch_roots: int = 4             # Roots searched simultaneously (4 * 64 = 256 arenas)
    opp_perturb_frac: float = 0.35          # 25-50% anti-bias opponent perturbation
    opp_perturb_temp: float = 1.0
    ego_rollout_policy: str = "student"     # student (fast GPU) | teacher
    opp_rollout_policy: str = "student"     # student | teacher | zoo_mix (CRN-locked per root)
    ego_rollout_temp: float = 0.0           # Continuation temperature for ego/teammate rollouts
    rollout_policy: str | None = None       # Deprecated alias; overrides ego & opp if explicitly set
    zoo_opp_bundles: list[str] = field(default_factory=list)

    # Margin-Gated Completed-Q parameters
    teacher_temp: float | None = None       # None -> teacher.default_teacher_temp (<=0 uses legacy h_max cap)
    h_max: float = 0.75
    t_min: float = 0.02
    delta_margin: float = 0.02
    tau_floor: float = 0.02
    beta: float = 2.0
    v_mix_root_weight: float = 0.5
    reverse_kl_weight: float = 0.0

    # Mixed-minibatch distillation optimization (calibrated to refine without overwriting Stage 1)
    epochs: int = 2
    batch_size: int = 2048
    lr: float = 1e-4
    weight_decay: float = 1e-4
    search_loss_weight: float = 0.15        # 0.15 CE(search) + 0.85 DenoisedKL(standard) + anchor_kl_weight * KL(init || stu)
    anchor_kl_weight: float = 0.25          # Frozen init_bundle anchor KL on standard frames (prevents catastrophic forgetting)
    anchor_kl_direction: str = "forward"    # forward (mass-covering) | reverse | blend

    # Curriculum / runtime
    collect_arenas: int = 16
    sim_threads: int = 0
    snapshot_banks: dict[int, str] = field(default_factory=dict)
    kickoff_weight: float = 0.50
    subgame_seconds: float = 20.0
    use_bf16: bool = False                  # Opt-in training autocast; search rollouts & critic eval always run in fp32
    device: str = "auto"
    seed: int = 20260905


def _resolve_device(device: str) -> torch.device:
    d = str(device or "auto").strip().lower()
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(d)


@torch.no_grad()
def eval_value_batch(
    critic: HLGaussCritic | ActorCriticEntityTx,
    ent: torch.Tensor,
    em: torch.Tensor,
    *,
    device: torch.device,
    use_bf16: bool,
    batch_size: int = 4096,
) -> torch.Tensor:
    """Evaluate calibrated sparse-goal value V(s) in [-1, 1] -> CPU float32 [N]."""
    n = ent.shape[0]
    out = torch.empty((n,), dtype=torch.float32)
    is_hl = isinstance(critic, HLGaussCritic)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        eb = ent[s:e].to(device=device, dtype=torch.float32, non_blocking=True)
        mb = em[s:e].to(device=device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
            if is_hl:
                v = critic.predict_value(eb, mb)
            else:
                v, _ = critic.critic_values(eb, mb)
        out[s:e] = v.float().clamp(-1.0, 1.0).cpu()
    return out


@torch.no_grad()
def _entity_act_controls(
    model: ActorCriticEntityTx,
    ent: torch.Tensor,
    em: torch.Tensor,
    am: torch.Tensor,
    *,
    device: torch.device,
    use_bf16: bool,
    temperature: float = 0.0,
    shared_gumbel: torch.Tensor | None = None,
) -> np.ndarray:
    e_dev = ent.to(device=device, dtype=torch.float32, non_blocking=True)
    m_dev = em.to(device=device, non_blocking=True)
    a_dev = am.to(device=device, non_blocking=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
        logits = model.actor_logits(e_dev, m_dev, a_dev)
    lf = logits.float()
    if getattr(model, "is_factored", True):
        if temperature <= 0.0:
            _, ctrls = greedy_factored_controls(lf)
            return ctrls.cpu().numpy().astype(np.float32)
        if shared_gumbel is not None:
            g = shared_gumbel.to(device=device, dtype=torch.float32)
            bins_list = []
            for k in range(8):
                s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
                lp = F.log_softmax(lf[:, s:e] / float(temperature), dim=-1)
                bins_list.append((lp + g[:, s:e]).argmax(dim=-1))
            return factored_bins_to_controls(torch.stack(bins_list, dim=-1)).cpu().numpy().astype(np.float32)
        bins = []
        for k in range(8):
            s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
            probs = F.softmax(lf[:, s:e] / float(temperature), dim=-1)
            bins.append(torch.multinomial(probs, num_samples=1).squeeze(-1))
        return factored_bins_to_controls(torch.stack(bins, dim=-1)).cpu().numpy().astype(np.float32)

    if temperature <= 0.0:
        idxs = lf.argmax(dim=-1).cpu().numpy().astype(np.int32)
    elif shared_gumbel is not None:
        g = shared_gumbel.to(device=device, dtype=torch.float32)
        lp = F.log_softmax(lf / float(temperature), dim=-1)
        idxs = (lp + g).argmax(dim=-1).cpu().numpy().astype(np.int32)
    else:
        probs = F.softmax(lf / float(temperature), dim=-1)
        idxs = torch.multinomial(probs, num_samples=1).squeeze(-1).cpu().numpy().astype(np.int32)
    return ACTION_TABLE_90[idxs].copy()


def compute_frame_gate_mask_and_scores(
    entities: torch.Tensor,
    entity_mask: torch.Tensor,
    delta_v: torch.Tensor,
    entropy: torch.Tensor,
    cfg: SearchConfig,
    *,
    return_components: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Vectorized critical-frame gate using EntityObs geometry, |Delta V|, and teacher entropy.

    Returns:
        triggered: [B] bool mask of frames satisfying at least one criticality trigger.
        score:     [B] float32 priority score for top-k budget selection.
    """
    e = entities.float()
    em = entity_mask.bool()
    scale_pos = torch.tensor([4096.0, 5120.0, 2044.0], dtype=torch.float32, device=e.device)

    ego_pos = e[:, 0, 0:3] * scale_pos
    ball_pos = e[:, 1, 0:3] * scale_pos
    ball_vy = e[:, 1, 7] * 6000.0
    ego_ball_dist = torch.linalg.norm(ball_pos - ego_pos, dim=-1)

    # Opponents occupy slots 4..7 in EntityObs
    opp_pos = e[:, 4:7, 0:3] * scale_pos.view(1, 1, 3)
    opp_valid = em[:, 4:7]
    opp_ball_dist = torch.linalg.norm(ball_pos.unsqueeze(1) - opp_pos, dim=-1)
    opp_ball_dist = torch.where(opp_valid, opp_ball_dist, torch.full_like(opp_ball_dist, 1e6))
    min_opp_ball_dist = opp_ball_dist.min(dim=-1).values

    trig_dv = delta_v.abs() > float(cfg.gate_dv_thresh)
    trig_ent = entropy > float(cfg.gate_entropy_thresh)
    trig_prox = ego_ball_dist < float(cfg.gate_ball_prox_uu)
    trig_5050 = (ego_ball_dist < float(cfg.gate_5050_ego_uu)) & (min_opp_ball_dist < float(cfg.gate_5050_opp_uu))
    trig_shot = (
        (ball_pos[:, 1].abs() > float(cfg.gate_shot_y_uu))
        & ((ball_pos[:, 1] * ball_vy) > 0.0)
        & (ball_vy.abs() > float(cfg.gate_shot_vy_uu))
    )

    triggered = trig_dv | trig_ent | trig_prox | trig_5050 | trig_shot
    # Priority score combines normalized value swing, entropy, capped proximity, 50/50, and shot/save
    prox_score = (float(cfg.gate_ball_prox_uu) / ego_ball_dist.clamp_min(250.0)).clamp_max(2.0)
    score = (
        (delta_v.abs() / max(1e-3, float(cfg.gate_dv_thresh)))
        + 0.5 * (entropy / max(1e-3, float(cfg.gate_entropy_thresh)))
        + prox_score
        + trig_5050.float() * 1.5
        + trig_shot.float() * 1.5
    )
    if return_components:
        return triggered, score, {
            "dv": trig_dv,
            "ent": trig_ent,
            "prox": trig_prox,
            "5050": trig_5050,
            "shot": trig_shot,
        }
    return triggered, score


@torch.no_grad()
def propose_gumbel_candidates(
    teacher_logits90: torch.Tensor,
    legal_mask90: torch.Tensor,
    *,
    num_candidates: int = 64,
    teacher_temp: float | None = None,
    h_max: float = 0.75,
    t_min: float = 0.02,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Propose up to `num_candidates` distinct legal actions via Gumbel-Top-k.

    Always places the teacher's exact `argmax` action at slot 0 so V_ref = Q_search(s, argmax)
    is guaranteed to be deep-verified on every searched root.
    Returns [B, num_candidates] int64 with -1 for padded slots when #legal < num_candidates.
    """
    z = teacher_logits90.float()
    legal = legal_mask90.bool() & (z > -1e8)
    any_leg = legal.any(dim=-1, keepdim=True)
    legal = torch.where(any_leg, legal, torch.ones_like(legal))

    bsz, n_act = z.shape
    m = min(int(num_candidates), n_act)
    if teacher_temp is not None and float(teacher_temp) > 0.0:
        temps = torch.full((bsz,), float(teacher_temp), dtype=torch.float32, device=z.device)
    else:
        _, temps, _, _ = solve_entropy_capped_temperature(z, legal, h_max=h_max, t_min=t_min)
    z_masked = z.masked_fill(~legal, NEG_INF_MASK_VALUE)
    z_max = z_masked.max(dim=-1, keepdim=True).values
    log_p = F.log_softmax(
        torch.where(legal, (z_masked - z_max) / temps.unsqueeze(-1), torch.full_like(z, NEG_INF_MASK_VALUE)),
        dim=-1,
    )

    argmax_a = z_masked.argmax(dim=-1)  # [B]

    u = torch.empty_like(log_p).uniform_(1e-6, 1.0 - 1e-6, generator=generator)
    gumbel = -torch.log(-torch.log(u))
    gumbel_keys = log_p + gumbel

    # Exclude argmax and illegal actions from the remaining m-1 draws
    rem_mask = legal.clone()
    rem_mask.scatter_(1, argmax_a.unsqueeze(-1), False)
    gumbel_keys = gumbel_keys.masked_fill(~rem_mask, -1e9)

    cands = torch.full((bsz, m), -1, dtype=torch.long, device=z.device)
    cands[:, 0] = argmax_a

    if m > 1:
        top_vals, top_idx = torch.topk(gumbel_keys, k=m - 1, dim=-1)
        valid_rem = top_vals > -1e8
        cands[:, 1:] = torch.where(valid_rem, top_idx, torch.full_like(top_idx, -1))
    return cands


class SequentialHalvingSearcher:
    """Reusable batched sim_core 2-stage Sequential Halving (64 -> 16) physics searcher."""

    def __init__(
        self,
        *,
        team_size: int,
        student: ActorCriticEntityTx,
        critic: HLGaussCritic | ActorCriticEntityTx,
        teacher: DistillTeacher,
        cfg: SearchConfig,
        device: torch.device,
        zoo_opps: list[ActorCriticEntityTx] | None = None,
    ) -> None:
        self.team_size = int(team_size)
        self.p_per_arena = 2 * self.team_size
        self.student = student
        self.critic = critic
        self.teacher = teacher
        self.cfg = cfg
        self.device = device
        raw_temp = cfg.teacher_temp if cfg.teacher_temp is not None else teacher.default_teacher_temp
        self.eff_teacher_temp: float | None = float(raw_temp) if float(raw_temp) > 0.0 else None
        # Search rollout actions and leaf critic evals always run in fp32 to match fp32 evaluation bit-for-bit.
        self.use_bf16 = False
        self.zoo_opps = zoo_opps or []

        self.m_cands = max(2, min(int(cfg.num_candidates), NUM_ACTIONS))
        self.k_surv = max(1, min(int(cfg.num_survivors), self.m_cands))
        self.batch_roots = max(1, int(cfg.search_batch_roots))
        self.coarse_steps = max(1, int(round(cfg.coarse_ticks / max(1, cfg.tick_skip))))
        self.deep_steps = max(0, int(round(cfg.deep_ticks / max(1, cfg.tick_skip))))

        n_coarse_arenas = self.batch_roots * self.m_cands
        n_deep_arenas = self.batch_roots * self.k_surv
        threads = int(cfg.sim_threads) if cfg.sim_threads > 0 else max(1, os.cpu_count() or 4)

        self.coarse_grp, self.coarse_buf = make_sim_group(
            num_arenas=n_coarse_arenas,
            team_size=self.team_size,
            base_seed=cfg.seed + 50000 + self.team_size,
            num_threads=min(n_coarse_arenas, threads),
            tick_skip=cfg.tick_skip,
            action_delay=min(cfg.tick_skip - 1, 7),
            no_touch_seconds=0.0,
            max_episode_seconds=0.0,
            collision_meshes_dir=Path(cfg.repo_root) / "assets",
            pin_memory=(device.type == "cuda"),
            use_direct_controls=True,
        )
        if not hasattr(self.coarse_grp, "restore_snapshots"):
            raise RuntimeError(
                "Stage 2 SequentialHalvingSearcher requires sim_core v3 with `SimGroup.restore_snapshots`. "
                "Rebuild sim_core v3 via `python scripts/build_sim_core.py --backend v3`."
            )
        self.coarse_grp.reset_all()
        self.coarse_raw: RawStateBuffers | None = (
            RawStateBuffers(self.coarse_grp, pin_memory=(device.type == "cuda"))
            if (self.teacher.needs_arena_state and hasattr(self.coarse_grp, "fill_raw_states"))
            else None
        )

        self.deep_grp = None
        self.deep_buf = None
        self.deep_raw: RawStateBuffers | None = None
        if self.deep_steps > 0:
            self.deep_grp, self.deep_buf = make_sim_group(
                num_arenas=n_deep_arenas,
                team_size=self.team_size,
                base_seed=cfg.seed + 60000 + self.team_size,
                num_threads=min(n_deep_arenas, threads),
                tick_skip=cfg.tick_skip,
                action_delay=min(cfg.tick_skip - 1, 7),
                no_touch_seconds=0.0,
                max_episode_seconds=0.0,
                collision_meshes_dir=Path(cfg.repo_root) / "assets",
                pin_memory=(device.type == "cuda"),
                use_direct_controls=True,
            )
            self.deep_grp.reset_all()
            if self.teacher.needs_arena_state and hasattr(self.deep_grp, "fill_raw_states"):
                self.deep_raw = RawStateBuffers(self.deep_grp, pin_memory=(device.type == "cuda"))

        self._rng = np.random.default_rng(cfg.seed + 7000 + self.team_size)

        # Resolve decoupled ego/opp rollout policies (honoring deprecated rollout_policy if set)
        self.ego_policy_name = str(cfg.rollout_policy or cfg.ego_rollout_policy).strip().lower()
        self.opp_policy_name = str(cfg.rollout_policy or cfg.opp_rollout_policy).strip().lower()
        if self.ego_policy_name not in {"student", "teacher"}:
            raise ValueError(f"Unsupported ego_rollout_policy={self.ego_policy_name!r}; expected 'student' or 'teacher'")
        if self.opp_policy_name not in {"student", "teacher", "zoo_mix"}:
            raise ValueError(
                f"Unsupported opp_rollout_policy={self.opp_policy_name!r}; expected 'student', 'teacher', or 'zoo_mix'"
            )

        # Build unified opponent actor table referenced by per-root CRN index `root_opp_source_idx`:
        # Each entry is ("teacher", None) or ("entity", ActorCriticEntityTx).
        self._opp_pool: list[tuple[str, ActorCriticEntityTx | None]] = []
        if self.opp_policy_name == "teacher":
            self._opp_pool.append(("teacher", None))
            for zm in self.zoo_opps:
                self._opp_pool.append(("entity", zm))
        elif self.opp_policy_name == "zoo_mix":
            self._opp_pool.append(("teacher", None))
            if self.zoo_opps:
                for zm in self.zoo_opps:
                    self._opp_pool.append(("entity", zm))
            else:
                self._opp_pool.append(("entity", self.student))
        else:  # "student"
            self._opp_pool.append(("entity", self.student))
            for zm in self.zoo_opps:
                self._opp_pool.append(("entity", zm))

    def _draw_root_opp_schedule(self) -> tuple[np.ndarray, np.ndarray]:
        """Draw per-root (opp_pert, opp_pool_idx) ONCE per root for strict Common Random Numbers."""
        root_opp_pert = self._rng.random(self.batch_roots) < float(self.cfg.opp_perturb_frac)
        root_opp_idx = np.zeros(self.batch_roots, dtype=np.int64)
        n_pool = len(self._opp_pool)
        if self.opp_policy_name == "zoo_mix" and n_pool > 1:
            # Uniformly mix teacher + zoo/student across roots (CRN-locked across all candidates of each root!)
            root_opp_idx = self._rng.integers(0, n_pool, size=self.batch_roots)
        elif n_pool > 1:
            # Unperturbed roots use primary opponent (index 0: student or teacher);
            # perturbed roots optionally draw from zoo_opps (indices 1..n_pool-1)
            for r in range(self.batch_roots):
                if root_opp_pert[r]:
                    root_opp_idx[r] = int(self._rng.integers(1, n_pool))
        return root_opp_pert, root_opp_idx

    def _draw_crn_gumbel(self, n_slots_per_team: int, logit_dim: int) -> np.ndarray:
        u = self._rng.uniform(1e-6, 1.0 - 1e-6, size=(self.batch_roots, n_slots_per_team, logit_dim)).astype(
            np.float32
        )
        return -np.log(-np.log(u))

    @torch.no_grad()
    def _rollout_step_controls(
        self,
        grp: Any,
        buf: Any,
        n_arenas: int,
        ego_lps: np.ndarray,
        opp_perturb: np.ndarray,
        arena_root_ids: np.ndarray,
        root_opp_model_idx: np.ndarray,
        *,
        override_ego_ctrls: np.ndarray | None = None,
        raw_buf: RawStateBuffers | None = None,
        raw_dev: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        ent_snap: torch.Tensor | None = None,
        em_snap: torch.Tensor | None = None,
        am_snap: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Compute [n_arenas * p_per_arena, 8] controls with decoupled ego/opp policies and per-root CRN.

        All candidate branches sharing the same `root_id` receive:
          - the exact same ego/teammate continuation policy & CRN Gumbel noise (if ego_rollout_temp > 0),
          - the exact same opponent policy (`_opp_pool[root_opp_model_idx[root_id]]`),
          - the exact same perturbation flag (`opp_perturb[a]`), and
          - the exact same per-step Gumbel noise draw per opponent car slot.
        """
        p_per = self.p_per_arena
        total_p = n_arenas * p_per
        ent_src = buf.entities if ent_snap is None else ent_snap
        em_src = buf.entity_mask if em_snap is None else em_snap
        am_src = buf.action_mask if am_snap is None else am_snap

        # Separate ego-team slots from opponent-team slots (grouped by (pool_idx, temp_is_pert))
        ego_entries: list[tuple[int, int, int]] = []  # (flat_p, root_id, team_car_i)
        opp_groups: dict[tuple[int, bool], list[tuple[int, int, int]]] = {}
        need_teacher = (self.ego_policy_name == "teacher")
        for a in range(n_arenas):
            ego_is_blue = int(ego_lps[a]) < self.team_size
            is_pert = bool(opp_perturb[a])
            r_id = int(arena_root_ids[a])
            m_idx = int(root_opp_model_idx[r_id])
            if 0 <= m_idx < len(self._opp_pool) and self._opp_pool[m_idx][0] == "teacher":
                need_teacher = True
            base = a * p_per
            ego_car_i = 0
            opp_car_i = 0
            for lp in range(p_per):
                is_opp = (lp >= self.team_size) if ego_is_blue else (lp < self.team_size)
                if is_opp:
                    opp_groups.setdefault((m_idx, is_pert), []).append((base + lp, r_id, opp_car_i))
                    opp_car_i += 1
                else:
                    ego_entries.append((base + lp, r_id, ego_car_i))
                    ego_car_i += 1

        if raw_dev is None and need_teacher and raw_buf is not None:
            raw_buf.capture(grp)
            raw_dev = raw_buf.to_device(self.device)

        ctrls = np.zeros((total_p, 8), dtype=np.float32)

        # 1) Ego-team continuation controls (student or teacher, at ego_rollout_temp with CRN if > 0)
        if ego_entries:
            ego_slots = [fp for (fp, _, _) in ego_entries]
            idx_e = torch.tensor(ego_slots, dtype=torch.long)
            ego_temp = float(self.cfg.ego_rollout_temp)
            g_ego: torch.Tensor | None = None
            if self.ego_policy_name == "teacher":
                if ego_temp > 0.0:
                    g_root = self._draw_crn_gumbel(self.team_size, self.teacher.sample_logit_dim)
                    g_ego = torch.from_numpy(np.stack([g_root[r_id, ci] for (_, r_id, ci) in ego_entries], axis=0))
                if raw_dev is not None:
                    a_idx_e = torch.tensor([fp // p_per for fp in ego_slots], dtype=torch.long, device=self.device)
                    p_idx_e = torch.tensor([fp % p_per for fp in ego_slots], dtype=torch.long, device=self.device)
                    ctrls[ego_slots] = self.teacher.act_batch_controls(
                        entities=ent_src[idx_e],
                        entity_mask=em_src[idx_e],
                        action_mask=am_src[idx_e],
                        raw_states=raw_dev,
                        arena_indices=a_idx_e,
                        player_indices=p_idx_e,
                        temperature=ego_temp,
                        shared_gumbel=g_ego,
                    )
                else:
                    states = [grp.get_arena_state(fp // p_per) for fp in ego_slots] if self.teacher.needs_arena_state else None
                    lps = [fp % p_per for fp in ego_slots] if states is not None else None
                    ctrls[ego_slots] = self.teacher.act_batch_controls(
                        entities=ent_src[idx_e],
                        entity_mask=em_src[idx_e],
                        action_mask=am_src[idx_e],
                        arena_states=states,
                        player_indices=lps,
                        temperature=ego_temp,
                        shared_gumbel=g_ego,
                    )
            else:
                if ego_temp > 0.0:
                    logit_dim = FACTORED_TOTAL_LOGITS if getattr(self.student, "is_factored", True) else NUM_ACTIONS
                    g_root = self._draw_crn_gumbel(self.team_size, logit_dim)
                    g_ego = torch.from_numpy(np.stack([g_root[r_id, ci] for (_, r_id, ci) in ego_entries], axis=0))
                ctrls[ego_slots] = _entity_act_controls(
                    self.student,
                    ent_src[idx_e],
                    em_src[idx_e],
                    am_src[idx_e],
                    device=self.device,
                    use_bf16=self.use_bf16,
                    temperature=ego_temp,
                    shared_gumbel=g_ego,
                )

        # 2) Opponent-team controls (teacher / student / zoo_mix, CRN-locked per root)
        for (m_idx, is_pert), entries in opp_groups.items():
            kind, ent_model = self._opp_pool[m_idx] if 0 <= m_idx < len(self._opp_pool) else ("entity", self.student)
            opp_temp = float(self.cfg.opp_perturb_temp) if is_pert else 0.0
            slots = [fp for (fp, _, _) in entries]
            idx_o = torch.tensor(slots, dtype=torch.long)

            if kind == "teacher":
                g_opp: torch.Tensor | None = None
                if opp_temp > 0.0:
                    g_root = self._draw_crn_gumbel(self.team_size, self.teacher.sample_logit_dim)
                    g_opp = torch.from_numpy(np.stack([g_root[r_id, ci] for (_, r_id, ci) in entries], axis=0))
                if raw_dev is not None:
                    a_idx_o = torch.tensor([fp // p_per for fp in slots], dtype=torch.long, device=self.device)
                    p_idx_o = torch.tensor([fp % p_per for fp in slots], dtype=torch.long, device=self.device)
                    ctrls[slots] = self.teacher.act_batch_controls(
                        entities=ent_src[idx_o],
                        entity_mask=em_src[idx_o],
                        action_mask=am_src[idx_o],
                        raw_states=raw_dev,
                        arena_indices=a_idx_o,
                        player_indices=p_idx_o,
                        temperature=opp_temp,
                        shared_gumbel=g_opp,
                    )
                else:
                    states = [grp.get_arena_state(fp // p_per) for fp in slots] if self.teacher.needs_arena_state else None
                    lps = [fp % p_per for fp in slots] if states is not None else None
                    ctrls[slots] = self.teacher.act_batch_controls(
                        entities=ent_src[idx_o],
                        entity_mask=em_src[idx_o],
                        action_mask=am_src[idx_o],
                        arena_states=states,
                        player_indices=lps,
                        temperature=opp_temp,
                        shared_gumbel=g_opp,
                    )
            else:
                assert ent_model is not None
                g_opp = None
                if opp_temp > 0.0:
                    logit_dim = FACTORED_TOTAL_LOGITS if getattr(ent_model, "is_factored", True) else NUM_ACTIONS
                    g_root = self._draw_crn_gumbel(self.team_size, logit_dim)
                    g_opp = torch.from_numpy(np.stack([g_root[r_id, ci] for (_, r_id, ci) in entries], axis=0))
                ctrls[slots] = _entity_act_controls(
                    ent_model,
                    ent_src[idx_o],
                    em_src[idx_o],
                    am_src[idx_o],
                    device=self.device,
                    use_bf16=self.use_bf16,
                    temperature=opp_temp,
                    shared_gumbel=g_opp,
                )

        if override_ego_ctrls is not None:
            for a in range(n_arenas):
                ctrls[a * p_per + int(ego_lps[a])] = override_ego_ctrls[a]

        return ctrls

    @torch.no_grad()
    def search_roots(
        self,
        snapshots: list[ArenaSnapshot],
        ego_local_indices: list[int],
        teacher_logits90: torch.Tensor,
        legal_mask90: torch.Tensor,
        root_v: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Run batched 2-stage Sequential Halving on a list of root snapshots.

        Returns:
            pi_target_90: [N_roots, 90] float32 Margin-Gated Completed-Q soft targets.
            stats:        aggregated search diagnostics (override_rate, mean_q_gain, etc.).
        """
        n_total = len(snapshots)
        if n_total == 0:
            return torch.empty((0, NUM_ACTIONS), dtype=torch.float32), {}

        out_pi90 = torch.empty((n_total, NUM_ACTIONS), dtype=torch.float32)
        stat_sums: dict[str, float] = {}
        n_stat_batches = 0
        gamma = float(self.cfg.search_gamma)
        p_per = self.p_per_arena
        m = self.m_cands
        k_surv = self.k_surv

        for b_start in range(0, n_total, self.batch_roots):
            b_end = min(b_start + self.batch_roots, n_total)
            r_cnt = b_end - b_start

            b_snaps = snapshots[b_start:b_end]
            b_egos = ego_local_indices[b_start:b_end]
            b_z90 = teacher_logits90[b_start:b_end]
            b_leg = legal_mask90[b_start:b_end]
            b_rv = root_v[b_start:b_end]

            # 1) Propose m candidates per root via Gumbel-Top-k (cand 0 == teacher argmax)
            cands = propose_gumbel_candidates(
                b_z90,
                b_leg,
                num_candidates=m,
                teacher_temp=self.eff_teacher_temp,
                h_max=self.cfg.h_max,
                t_min=self.cfg.t_min,
            )  # [r_cnt, m]

            # Pad snapshot list to coarse_grp.num_arenas (batch_roots * m)
            n_coarse = self.batch_roots * m
            snap_list: list[ArenaSnapshot] = []
            ego_lps_c = np.zeros(n_coarse, dtype=np.int64)
            cand_ctrls_c = np.zeros((n_coarse, 8), dtype=np.float32)
            for r in range(self.batch_roots):
                src_r = r if r < r_cnt else 0
                snap_r = b_snaps[src_r]
                ego_r = int(b_egos[src_r])
                for c in range(m):
                    ai = r * m + c
                    snap_list.append(snap_r)
                    ego_lps_c[ai] = ego_r
                    act_id = int(cands[src_r, c].item())
                    if act_id < 0:
                        act_id = int(cands[src_r, 0].item())
                    cand_ctrls_c[ai] = ACTION_TABLE_90[act_id]

            # Common Random Numbers: draw perturbation flag & opponent pool index ONCE per root,
            # then broadcast identically across all m coarse candidates AND all k_surv deep survivors!
            root_opp_pert, root_opp_model_idx = self._draw_root_opp_schedule()
            arena_root_ids_c = np.repeat(np.arange(self.batch_roots, dtype=np.int64), m)
            opp_pert_c = np.repeat(root_opp_pert, m)
            self.coarse_grp.restore_snapshots(snap_list)

            coarse_done = np.zeros(n_coarse, dtype=bool)
            coarse_q = np.zeros(n_coarse, dtype=np.float32)

            # 2) Stage 1: Coarse Prune (coarse_steps * tick_skip == 48 ticks) with physics/GPU overlap
            use_teacher_rollout = self.teacher.needs_arena_state and (
                self.ego_policy_name == "teacher" or self.opp_policy_name in {"teacher", "zoo_mix"}
            )
            can_overlap_c = (not use_teacher_rollout) or (self.coarse_raw is not None)
            for step_i in range(self.coarse_steps):
                ent_snap = self.coarse_buf.entities.clone() if can_overlap_c else None
                em_snap = self.coarse_buf.entity_mask.clone() if can_overlap_c else None
                am_snap = self.coarse_buf.action_mask.clone() if can_overlap_c else None
                raw_dev_c = None
                if use_teacher_rollout and self.coarse_raw is not None:
                    self.coarse_raw.capture(self.coarse_grp)
                    raw_dev_c = self.coarse_raw.to_device(self.device)
                if can_overlap_c:
                    self.coarse_grp.step_first_half_async()
                ctrls = self._rollout_step_controls(
                    self.coarse_grp,
                    self.coarse_buf,
                    n_coarse,
                    ego_lps_c,
                    opp_pert_c,
                    arena_root_ids_c,
                    root_opp_model_idx,
                    override_ego_ctrls=cand_ctrls_c if step_i == 0 else None,
                    raw_buf=self.coarse_raw,
                    raw_dev=raw_dev_c,
                    ent_snap=ent_snap,
                    em_snap=em_snap,
                    am_snap=am_snap,
                )
                if not can_overlap_c:
                    self.coarse_grp.step_first_half_async()
                self.coarse_grp.sync()
                self.coarse_buf.controls.copy_(torch.from_numpy(ctrls))
                self.coarse_grp.step_second_half_async()
                self.coarse_grp.sync()

                terms_a = self.coarse_buf.terminals[0::p_per].numpy()
                if np.any(terms_a == TERMINAL_NORMAL):
                    rews_a = self.coarse_buf.rewards[0::p_per, 0].numpy()
                    disc = gamma ** (step_i + 1)
                    for ai in np.nonzero(terms_a == TERMINAL_NORMAL)[0]:
                        a = int(ai)
                        if not coarse_done[a]:
                            ego_is_blue = int(ego_lps_c[a]) < self.team_size
                            blue_sgn = 1.0 if rews_a[a] > 0.0 else (-1.0 if rews_a[a] < 0.0 else 0.0)
                            coarse_q[a] = float((blue_sgn if ego_is_blue else -blue_sgn) * disc)
                            coarse_done[a] = True

            # Evaluate leaf values for non-terminated coarse branches
            alive_c = np.nonzero(~coarse_done)[0]
            if alive_c.size > 0:
                ego_flat_alive = torch.tensor(
                    [int(a) * p_per + int(ego_lps_c[a]) for a in alive_c], dtype=torch.long
                )
                v_leaf = eval_value_batch(
                    self.critic,
                    self.coarse_buf.entities[ego_flat_alive],
                    self.coarse_buf.entity_mask[ego_flat_alive],
                    device=self.device,
                    use_bf16=self.use_bf16,
                ).numpy()
                coarse_q[alive_c] = v_leaf * (gamma ** self.coarse_steps)

            # 3) Select top k_surv survivors per root (guaranteeing cand 0 == teacher argmax is included!)
            surv_cand_idx = np.zeros((self.batch_roots, k_surv), dtype=np.int64)
            surv_actions = torch.full((r_cnt, k_surv), -1, dtype=torch.long)
            for r in range(self.batch_roots):
                src_r = r if r < r_cnt else 0
                base_a = r * m
                scores = coarse_q[base_a : base_a + m].copy()
                # Mask padded invalid candidates
                for c in range(m):
                    if int(cands[src_r, c].item()) < 0:
                        scores[c] = -1e9
                # Rank all non-zero candidates; always include candidate 0 (teacher argmax) at slot 0
                other_order = np.argsort(-scores[1:]) + 1
                chosen = np.concatenate([[0], other_order[: k_surv - 1]])
                surv_cand_idx[r] = chosen
                if r < r_cnt:
                    for j, cj in enumerate(chosen):
                        surv_actions[r, j] = cands[r, int(cj)]

            # 4) Stage 2: Deep Verify (k_surv survivors for deep_steps * tick_skip == 128 ticks)
            if self.deep_steps > 0 and self.deep_grp is not None and self.deep_buf is not None:
                n_deep = self.batch_roots * k_surv
                surv_snaps: list[ArenaSnapshot] = []
                ego_lps_d = np.zeros(n_deep, dtype=np.int64)
                deep_done = np.zeros(n_deep, dtype=bool)
                deep_q = np.zeros(n_deep, dtype=np.float32)

                for r in range(self.batch_roots):
                    for j in range(k_surv):
                        di = r * k_surv + j
                        ci = r * m + int(surv_cand_idx[r, j])
                        surv_snaps.append(self.coarse_grp.capture_snapshot(ci))
                        ego_lps_d[di] = ego_lps_c[ci]
                        if coarse_done[ci]:
                            deep_done[di] = True
                            deep_q[di] = coarse_q[ci]

                arena_root_ids_d = np.repeat(np.arange(self.batch_roots, dtype=np.int64), k_surv)
                opp_pert_d = np.repeat(root_opp_pert, k_surv)
                self.deep_grp.restore_snapshots(surv_snaps)

                can_overlap_d = (not use_teacher_rollout) or (self.deep_raw is not None)
                for step_i in range(self.deep_steps):
                    ent_snap_d = self.deep_buf.entities.clone() if can_overlap_d else None
                    em_snap_d = self.deep_buf.entity_mask.clone() if can_overlap_d else None
                    am_snap_d = self.deep_buf.action_mask.clone() if can_overlap_d else None
                    raw_dev_d = None
                    if use_teacher_rollout and self.deep_raw is not None:
                        self.deep_raw.capture(self.deep_grp)
                        raw_dev_d = self.deep_raw.to_device(self.device)
                    if can_overlap_d:
                        self.deep_grp.step_first_half_async()
                    ctrls_d = self._rollout_step_controls(
                        self.deep_grp,
                        self.deep_buf,
                        n_deep,
                        ego_lps_d,
                        opp_pert_d,
                        arena_root_ids_d,
                        root_opp_model_idx,
                        override_ego_ctrls=None,
                        raw_buf=self.deep_raw,
                        raw_dev=raw_dev_d,
                        ent_snap=ent_snap_d,
                        em_snap=em_snap_d,
                        am_snap=am_snap_d,
                    )
                    if not can_overlap_d:
                        self.deep_grp.step_first_half_async()
                    self.deep_grp.sync()
                    self.deep_buf.controls.copy_(torch.from_numpy(ctrls_d))
                    self.deep_grp.step_second_half_async()
                    self.deep_grp.sync()

                    terms_d = self.deep_buf.terminals[0::p_per].numpy()
                    if np.any(terms_d == TERMINAL_NORMAL):
                        rews_d = self.deep_buf.rewards[0::p_per, 0].numpy()
                        disc = gamma ** (self.coarse_steps + step_i + 1)
                        for ai in np.nonzero(terms_d == TERMINAL_NORMAL)[0]:
                            a = int(ai)
                            if not deep_done[a]:
                                ego_is_blue = int(ego_lps_d[a]) < self.team_size
                                blue_sgn = 1.0 if rews_d[a] > 0.0 else (-1.0 if rews_d[a] < 0.0 else 0.0)
                                deep_q[a] = float((blue_sgn if ego_is_blue else -blue_sgn) * disc)
                                deep_done[a] = True

                alive_d = np.nonzero(~deep_done)[0]
                if alive_d.size > 0:
                    ego_flat_d = torch.tensor(
                        [int(a) * p_per + int(ego_lps_d[a]) for a in alive_d], dtype=torch.long
                    )
                    v_leaf_d = eval_value_batch(
                        self.critic,
                        self.deep_buf.entities[ego_flat_d],
                        self.deep_buf.entity_mask[ego_flat_d],
                        device=self.device,
                        use_bf16=self.use_bf16,
                    ).numpy()
                    deep_q[alive_d] = v_leaf_d * (gamma ** (self.coarse_steps + self.deep_steps))

                searched_actions = surv_actions  # [r_cnt, k_surv]
                searched_q = torch.from_numpy(deep_q[: r_cnt * k_surv].reshape(r_cnt, k_surv))
            else:
                searched_actions = cands
                searched_q = torch.from_numpy(coarse_q[: r_cnt * m].reshape(r_cnt, m))

            # Slot 0 is guaranteed to be teacher argmax -> exact apples-to-apples V_ref!
            ref_q = searched_q[:, 0]
            pi90, b_stats = build_completed_q_target(
                b_z90,
                b_leg,
                searched_actions,
                searched_q,
                b_rv,
                ref_q=ref_q,
                teacher_temp=self.eff_teacher_temp,
                h_max=self.cfg.h_max,
                t_min=self.cfg.t_min,
                delta_margin=self.cfg.delta_margin,
                tau_floor=self.cfg.tau_floor,
                beta=self.cfg.beta,
                v_mix_root_weight=self.cfg.v_mix_root_weight,
            )
            out_pi90[b_start:b_end] = pi90.cpu()
            for k, v in b_stats.items():
                stat_sums[k] = stat_sums.get(k, 0.0) + float(v)
            n_stat_batches += 1

        avg_stats = {k: round(v / max(n_stat_batches, 1), 4) for k, v in stat_sums.items()}
        return out_pi90, avg_stats


@torch.no_grad()
def collect_search_and_standard_data(
    *,
    team_size: int,
    student: ActorCriticEntityTx,
    critic: HLGaussCritic | ActorCriticEntityTx,
    teacher: DistillTeacher,
    cfg: SearchConfig,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Run student rollouts, gate critical frames into a bounded search queue, and keep standard frames."""
    num_arenas = max(1, int(cfg.collect_arenas))
    sim_threads = int(cfg.sim_threads) if cfg.sim_threads > 0 else max(1, min(num_arenas, os.cpu_count() or 4))
    snap_path = cfg.snapshot_banks.get(team_size)
    has_snaps = bool(snap_path and Path(snap_path).is_file())

    grp, buf = make_sim_group(
        num_arenas=num_arenas,
        team_size=team_size,
        base_seed=seed,
        num_threads=sim_threads,
        tick_skip=cfg.tick_skip,
        action_delay=min(cfg.tick_skip - 1, 7),
        no_touch_seconds=10.0,
        max_episode_seconds=cfg.subgame_seconds if has_snaps else 90.0,
        collision_meshes_dir=Path(cfg.repo_root) / "assets",
        pin_memory=(device.type == "cuda"),
        use_direct_controls=True,
    )
    if has_snaps and snap_path is not None:
        snaps, _ = load_snapshot_bank(snap_path)
        snaps = [s for s in snaps if s.num_blue == team_size and s.num_orange == team_size]
        if snaps:
            grp.push_snapshots(snaps)
            grp.set_setter_weights([cfg.kickoff_weight, 0.0, max(0.0, 1.0 - cfg.kickoff_weight)])
    grp.reset_all()

    p_per = 2 * team_size
    total_p = num_arenas * p_per
    n_steps = max(1, math.ceil(cfg.rollout_frames_per_mode / total_p))
    total_frames = n_steps * total_p
    is_factored = bool(getattr(student, "is_factored", True))
    tgt_dim = FACTORED_TOTAL_LOGITS if is_factored else NUM_ACTIONS
    # Rollout collection actions and critic value gating always run in fp32 to match fp32 evaluation bit-for-bit.
    use_bf16 = False

    std_ent = torch.empty((total_frames, ENTITY_COUNT, ENTITY_DIM), dtype=torch.bfloat16)
    std_em = torch.empty((total_frames, ENTITY_COUNT), dtype=torch.uint8)
    std_am = torch.empty((total_frames, NUM_ACTIONS), dtype=torch.uint8)
    std_tgt = torch.empty((total_frames, tgt_dim), dtype=torch.bfloat16)

    # Candidate gated queue items: store (score, snap, ego_lp, ent, em, am, logits90, root_v)
    gated_items: list[tuple[float, ArenaSnapshot, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]] = []
    target_roots = min(
        int(cfg.max_search_roots_per_mode),
        max(1, int(round(total_frames * float(cfg.target_gate_fraction)))),
    )

    prev_v = torch.zeros((total_p,), dtype=torch.float32)
    has_prev = torch.zeros((total_p,), dtype=torch.bool)
    all_arenas_t = torch.tensor([a for a in range(num_arenas) for _ in range(p_per)], dtype=torch.long, device=device)
    all_lps = [lp for _a in range(num_arenas) for lp in range(p_per)]
    all_lps_t = torch.tensor(all_lps, dtype=torch.long, device=device)
    raw_buf: RawStateBuffers | None = (
        RawStateBuffers(grp, pin_memory=(device.type == "cuda"))
        if (teacher.needs_arena_state and hasattr(grp, "fill_raw_states"))
        else None
    )
    cursor = 0
    trig_counts: dict[str, int] = {"dv": 0, "ent": 0, "prox": 0, "5050": 0, "shot": 0}

    for _step in range(n_steps):
        states = None
        raw_dev = None
        if raw_buf is not None:
            raw_buf.capture(grp)
            raw_dev = raw_buf.to_device(device)
        elif teacher.needs_arena_state:
            states = [grp.get_arena_state(a) for a in range(num_arenas)]
        q_states = [states[a] for a in range(num_arenas) for _ in range(p_per)] if states is not None else None

        raw_temp = cfg.teacher_temp if cfg.teacher_temp is not None else teacher.default_teacher_temp
        eff_teacher_temp: float | None = float(raw_temp) if float(raw_temp) > 0.0 else None
        t_out = teacher.denoised_targets(
            entities=buf.entities,
            entity_mask=buf.entity_mask,
            action_mask=buf.action_mask,
            arena_states=q_states,
            player_indices=all_lps_t if raw_dev is not None else (all_lps if states is not None else None),
            raw_states=raw_dev,
            arena_indices=all_arenas_t if raw_dev is not None else None,
            target_action_space="factored8" if is_factored else "discrete90",
            teacher_temp=eff_teacher_temp,
            h_max=cfg.h_max,
            t_min=cfg.t_min,
            return_logits90=True,
        )
        assert t_out.logits90 is not None

        cur_v = eval_value_batch(critic, buf.entities, buf.entity_mask, device=device, use_bf16=use_bf16)
        dv = torch.where(has_prev, cur_v - prev_v, torch.zeros_like(cur_v))
        triggered, scores, trig_comp = compute_frame_gate_mask_and_scores(
            buf.entities, buf.entity_mask, dv, t_out.ent_before, cfg, return_components=True
        )
        for ck, cm in trig_comp.items():
            trig_counts[ck] += int(cm.sum().item())

        # Store standard frames
        end = cursor + total_p
        std_ent[cursor:end] = buf.entities.to(torch.bfloat16)
        std_em[cursor:end] = buf.entity_mask
        std_am[cursor:end] = buf.action_mask
        std_tgt[cursor:end] = t_out.target_probs.to(torch.bfloat16)
        cursor = end

        # Capture ArenaSnapshots only for arenas that have at least one triggered car
        trig_indices = torch.nonzero(triggered, as_tuple=False).squeeze(-1).tolist()
        if trig_indices:
            snap_cache: dict[int, ArenaSnapshot] = {}
            for fp in trig_indices:
                a = fp // p_per
                lp = fp % p_per
                if a not in snap_cache:
                    snap_cache[a] = grp.capture_snapshot(a)
                gated_items.append(
                    (
                        float(scores[fp].item()),
                        snap_cache[a],
                        lp,
                        buf.entities[fp].clone(),
                        buf.entity_mask[fp].clone(),
                        buf.action_mask[fp].clone(),
                        t_out.logits90[fp].clone(),
                        float(cur_v[fp].item()),
                    )
                )

        # Advance rollouts with student policy (half vs teacher for realistic state distribution)
        stu_ctrls = _entity_act_controls(
            student, buf.entities, buf.entity_mask, buf.action_mask, device=device, use_bf16=use_bf16, temperature=0.0
        )
        n_half_arenas = num_arenas // 2
        for a in range(n_half_arenas):
            base = a * p_per
            stu_ctrls[base + team_size : base + p_per] = t_out.controls[base + team_size : base + p_per]

        buf.controls.copy_(torch.from_numpy(stu_ctrls))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()

        # Reset prev_v on terminated arenas
        prev_v = cur_v
        has_prev = buf.terminals == 0

    # Keep top `target_roots` most critical gated frames (bounded search queue!)
    raw_triggered = len(gated_items)
    if raw_triggered > target_roots:
        gated_items.sort(key=lambda item: item[0], reverse=True)
        gated_items = gated_items[:target_roots]

    gated_pack = {
        "snapshots": [it[1] for it in gated_items],
        "ego_lps": [it[2] for it in gated_items],
        "entities": torch.stack([it[3] for it in gated_items], dim=0) if gated_items else torch.empty((0, ENTITY_COUNT, ENTITY_DIM)),
        "entity_mask": torch.stack([it[4] for it in gated_items], dim=0) if gated_items else torch.empty((0, ENTITY_COUNT), dtype=torch.uint8),
        "action_mask": torch.stack([it[5] for it in gated_items], dim=0) if gated_items else torch.empty((0, NUM_ACTIONS), dtype=torch.uint8),
        "logits90": torch.stack([it[6] for it in gated_items], dim=0) if gated_items else torch.empty((0, NUM_ACTIONS)),
        "root_v": torch.tensor([it[7] for it in gated_items], dtype=torch.float32),
        "raw_triggered": raw_triggered,
        "trigger_rates": {k: round(v / max(total_frames, 1), 4) for k, v in trig_counts.items()},
        "selected_roots": len(gated_items),
        "total_rollout_frames": total_frames,
    }
    standard_pack = {
        "entities": std_ent,
        "entity_mask": std_em,
        "action_mask": std_am,
        "target_probs": std_tgt,
    }
    return gated_pack, standard_pack


def run_stage2_search_distill(cfg: SearchConfig) -> dict[str, Any]:
    """Run Stage 2: Frame-gated Sequential Halving search + mixed-minibatch distillation."""
    t_all = time.perf_counter()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = _resolve_device(cfg.device)
    use_bf16 = bool(cfg.use_bf16 and device.type == "cuda")
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    student, init_meta, _ = load_checkpoint_bundle(cfg.init_bundle, device=device, load_train_state=False)
    student.eval()
    is_factored = bool(getattr(student, "is_factored", True))

    if cfg.critic_path and Path(cfg.critic_path).is_file():
        critic: HLGaussCritic | ActorCriticEntityTx = HLGaussCritic.load(cfg.critic_path, device=device)[0]
    else:
        critic = student

    teacher = DistillTeacher(cfg.teacher, device=device, repo_root=cfg.repo_root)
    modes = list(cfg.modes) if cfg.modes else list(teacher.supported_modes)

    zoo_opps: list[ActorCriticEntityTx] = []
    for zb in cfg.zoo_opp_bundles:
        if Path(zb).is_dir():
            zm, _, _ = load_checkpoint_bundle(zb, device=device, load_train_state=False)
            zm.eval()
            zoo_opps.append(zm)

    print(
        f"[Stage 2] Search Distillation: teacher={teacher.name} modes={modes} "
        f"m={cfg.num_candidates}->{cfg.num_survivors} ({cfg.coarse_ticks}t->{cfg.deep_ticks}t) "
        f"gate_frac={cfg.target_gate_fraction:.3f} device={device}",
        flush=True,
    )

    search_ent_parts: list[torch.Tensor] = []
    search_em_parts: list[torch.Tensor] = []
    search_am_parts: list[torch.Tensor] = []
    search_tgt_parts: list[torch.Tensor] = []

    std_ent_parts: list[torch.Tensor] = []
    std_em_parts: list[torch.Tensor] = []
    std_am_parts: list[torch.Tensor] = []
    std_tgt_parts: list[torch.Tensor] = []

    mode_search_logs: dict[str, Any] = {}
    m90_to_29 = M_90_TO_29

    for ts in modes:
        mode = f"{ts}v{ts}"
        t_m = time.perf_counter()
        gated, standard = collect_search_and_standard_data(
            team_size=ts,
            student=student,
            critic=critic,
            teacher=teacher,
            cfg=cfg,
            device=device,
            seed=cfg.seed + ts * 31337,
        )
        std_ent_parts.append(standard["entities"])
        std_em_parts.append(standard["entity_mask"])
        std_am_parts.append(standard["action_mask"])
        std_tgt_parts.append(standard["target_probs"])

        n_roots = gated["selected_roots"]
        s_stats: dict[str, float] = {}
        if n_roots > 0:
            searcher = SequentialHalvingSearcher(
                team_size=ts,
                student=student,
                critic=critic,
                teacher=teacher,
                cfg=cfg,
                device=device,
                zoo_opps=zoo_opps,
            )
            pi_target_90, s_stats = searcher.search_roots(
                gated["snapshots"],
                gated["ego_lps"],
                gated["logits90"],
                gated["action_mask"],
                gated["root_v"],
            )
            pi_target = (pi_target_90 @ m90_to_29) if is_factored else pi_target_90
            search_ent_parts.append(gated["entities"].to(torch.bfloat16))
            search_em_parts.append(gated["entity_mask"])
            search_am_parts.append(gated["action_mask"])
            search_tgt_parts.append(pi_target.to(torch.bfloat16))

        mode_wall = round(time.perf_counter() - t_m, 2)
        mode_search_logs[mode] = {
            "rollout_frames": gated["total_rollout_frames"],
            "raw_triggered": gated["raw_triggered"],
            "trigger_rates": gated.get("trigger_rates", {}),
            "searched_roots": n_roots,
            "gate_ratio": round(n_roots / max(gated["total_rollout_frames"], 1), 4),
            "wall_s": mode_wall,
            **s_stats,
        }
        print(
            f"  [Stage 2] {mode} ({mode_wall}s): roots={n_roots:,}/{gated['total_rollout_frames']:,} "
            f"({mode_search_logs[mode]['gate_ratio']*100:.1f}%) | "
            f"override={s_stats.get('override_rate', 0)*100:.1f}% | "
            f"q_gain={s_stats.get('mean_q_gain', 0):+.4f}",
            flush=True,
        )

    # Concatenate search & standard datasets
    std_e = torch.cat(std_ent_parts, dim=0)
    std_m = torch.cat(std_em_parts, dim=0)
    std_a = torch.cat(std_am_parts, dim=0)
    std_p = torch.cat(std_tgt_parts, dim=0)

    has_search = len(search_ent_parts) > 0
    if has_search:
        sr_e = torch.cat(search_ent_parts, dim=0)
        sr_m = torch.cat(search_em_parts, dim=0)
        sr_a = torch.cat(search_am_parts, dim=0)
        sr_p = torch.cat(search_tgt_parts, dim=0)
        n_sr = int(sr_e.shape[0])
    else:
        sr_e = sr_m = sr_a = sr_p = None
        n_sr = 0

    n_std = int(std_e.shape[0])

    # Precompute frozen init_bundle anchor logits on standard frames in fp32 (prevents catastrophic forgetting
    # of a strong Stage 1 policy when refining on a small set of searched roots).
    w_anc = float(max(0.0, cfg.anchor_kl_weight))
    std_anc_logits: torch.Tensor | None = None
    if w_anc > 0.0 and n_std > 0:
        student.eval()
        anc_dim = FACTORED_TOTAL_LOGITS if is_factored else NUM_ACTIONS
        std_anc_logits = torch.empty((n_std, anc_dim), dtype=torch.bfloat16)
        anc_bs = min(4096, max(n_std, 1))
        with torch.no_grad():
            for s in range(0, n_std, anc_bs):
                e = min(s + anc_bs, n_std)
                eb = std_e[s:e].to(device=device, dtype=torch.float32)
                mb = std_m[s:e].to(device=device)
                ab = std_a[s:e].to(device=device)
                std_anc_logits[s:e] = student.actor_logits(eb, mb, ab).float().to(torch.bfloat16).cpu()

    # Mixed-minibatch distillation: w_sr * CE(search) + (1 - w_sr) * DenoisedKL(std) + w_anc * AnchorKL(init, stu)
    for p in student.critic_trunk.parameters():
        p.requires_grad_(False)
    for p in student.critic_head.parameters():
        p.requires_grad_(False)
    for p in student.actor_trunk.parameters():
        p.requires_grad_(True)
    for p in student.actor_head.parameters():
        p.requires_grad_(True)

    actor_params = list(student.actor_trunk.parameters()) + list(student.actor_head.parameters())
    opt_kw: dict[str, Any] = {"lr": float(cfg.lr), "weight_decay": float(cfg.weight_decay)}
    if device.type == "cuda":
        opt_kw["fused"] = True
    opt = torch.optim.AdamW(actor_params, **opt_kw)

    bs = min(int(cfg.batch_size), max(n_std, 1))
    steps_per_ep = max(1, math.ceil(n_std / bs))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, int(cfg.epochs) * steps_per_ep), eta_min=float(cfg.lr) * 0.1
    )

    w_sr = float(cfg.search_loss_weight) if has_search else 0.0
    w_std = 1.0 - w_sr
    # Scale searched-root minibatch size proportionally to steps_per_ep so each searched root is visited ~1-2x per
    # epoch instead of being memorized ~100x over the standard frames.
    sr_bs = min(n_sr, min(bs, max(128, math.ceil(n_sr / steps_per_ep)))) if n_sr > 0 else 0
    epoch_logs: list[dict[str, float]] = []

    for ep in range(1, max(1, int(cfg.epochs)) + 1):
        student.train()
        perm_std = torch.randperm(n_std)
        perm_sr = torch.randperm(n_sr) if n_sr > 0 else None
        sr_cursor = 0
        ep_sr_loss = ep_std_loss = ep_anc_loss = ep_tot = 0.0
        n_mb = 0

        for s in range(0, n_std, bs):
            idx_std = perm_std[s : s + bs]
            e_s = std_e[idx_std].to(device=device, dtype=torch.float32)
            m_s = std_m[idx_std].to(device=device)
            a_s = std_a[idx_std].to(device=device)
            p_s = std_p[idx_std].to(device=device, dtype=torch.float32)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits_s = student.actor_logits(e_s, m_s, a_s)
            if is_factored:
                act_s = factored_active_axis_mask(e_s, a_s)
                loss_std, _ = compute_denoised_kl_factored8(
                    logits_s, p_s, act_s, reverse_weight=cfg.reverse_kl_weight
                )
            else:
                act_s = None
                loss_std, _ = compute_denoised_kl_discrete90(
                    logits_s, p_s, a_s, reverse_weight=cfg.reverse_kl_weight
                )

            loss = w_std * loss_std
            if std_anc_logits is not None:
                anc_s = std_anc_logits[idx_std].to(device=device, dtype=torch.float32)
                loss_anc = compute_anchor_kl_per_sample(
                    logits_s,
                    anc_s,
                    is_factored=is_factored,
                    active_mask8=act_s,
                    action_mask90=a_s,
                    direction=cfg.anchor_kl_direction,
                ).mean()
                loss = loss + w_anc * loss_anc
                ep_anc_loss += float(loss_anc.item())

            if has_search and sr_e is not None and sr_m is not None and sr_a is not None and sr_p is not None and perm_sr is not None:
                if sr_cursor + sr_bs > n_sr:
                    perm_sr = torch.randperm(n_sr)
                    sr_cursor = 0
                idx_sr = perm_sr[sr_cursor : sr_cursor + sr_bs]
                sr_cursor += sr_bs
                e_r = sr_e[idx_sr].to(device=device, dtype=torch.float32)
                m_r = sr_m[idx_sr].to(device=device)
                a_r = sr_a[idx_sr].to(device=device)
                p_r = sr_p[idx_sr].to(device=device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits_r = student.actor_logits(e_r, m_r, a_r)
                act_r = factored_active_axis_mask(e_r, a_r) if is_factored else None
                loss_sr = compute_cross_entropy_target(
                    logits_r, p_r, is_factored=is_factored, active_mask8=act_r, action_mask90=a_r
                )
                loss = loss + w_sr * loss_sr
                ep_sr_loss += float(loss_sr.item())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            opt.step()
            sched.step()

            ep_std_loss += float(loss_std.item())
            ep_tot += float(loss.item())
            n_mb += 1

        epoch_logs.append(
            {
                "epoch": float(ep),
                "total_loss": round(ep_tot / max(n_mb, 1), 4),
                "search_ce": round(ep_sr_loss / max(n_mb, 1), 4),
                "std_kl": round(ep_std_loss / max(n_mb, 1), 4),
                "anchor_kl": round(ep_anc_loss / max(n_mb, 1), 4),
            }
        )

    final_bundle = out_dir / "bundles" / f"stage2_{teacher.name}_final"
    meta = save_checkpoint_bundle(
        final_bundle,
        student,
        step=init_meta.step + 1,
        iteration=init_meta.iteration + 1,
        run_name=f"distill-s2-{teacher.name}-final",
        parent_policy_hash=init_meta.policy_hash,
    )
    del std_e, std_m, std_a, std_p, sr_e, sr_m, sr_a, sr_p, std_anc_logits
    gc.collect()

    summary = {
        "stage": 2,
        "teacher": teacher.name,
        "modes": modes,
        "final_bundle": str(final_bundle),
        "policy_hash": meta.policy_hash,
        "searched_roots_total": n_sr,
        "standard_frames_total": n_std,
        "mode_search_logs": mode_search_logs,
        "train_epochs": epoch_logs,
        "wall_seconds": round(time.perf_counter() - t_all, 2),
        "config": asdict(cfg),
    }
    (out_dir / "stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
