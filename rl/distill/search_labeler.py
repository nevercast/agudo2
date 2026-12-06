"""Stage 2: Selective Gumbel MuZero Search Distillation (Expert Iteration).

Implements faithful, peer-reviewed Gumbel MuZero search (Danihelka et al., ICLR 2022,
*"Policy Improvement by Planning with Gumbel"*) within an Expert Iteration loop
(Anthony et al., 2017) using `sim_core`'s lossless `ArenaSnapshot` + `restore_snapshots`
with pure sparse goal rewards (`goal_weight=1.0`, all shaping `0.0`):

  1. Frame Gating: selects the top critical frames (|Delta V|, policy entropy, close ball
     proximity, 50/50 challenges, and imminent shots/saves) for tree search.
  2. Root Candidate Sampling (Danihelka et al. 2022, Alg. 1): draws Gumbel(0, 1) noise
     `g(a)` over legal actions and selects top-m candidates by `g(a) + prior_logits(a)`
     without replacement (default `prior_source="student"`, using exact joint Action90
     log-likelihoods via `factored29_logits_to_action90_logits` for `factored8` students).
  3. Multi-Phase Sequential Halving at the Root (Danihelka et al. 2022, Alg. 2):
     partitions `num_simulations` across `ceil(log2(m))` phases, ranking surviving
     candidates after each phase strictly by:
       `g(a) + prior_logits(a) + gumbel_sigma(q_hat(a), max_visit, c_visit, c_scale)`.
  4. Non-Root Interior Action Selection (Danihelka et al. 2022, Section 4):
     traverses expanded interior nodes by selecting:
       `argmax_{a legal} (pi_improved(a) - N(a) / (1 + sum_b N(b)))`
     using `build_completed_q_target` at each interior node.
  5. Batched Leaf Expansion & Exact Bellman Backup:
     expands waves of disjoint leaves in a single batched `SimGroup.restore_snapshots`
     + `edge_steps` physics step with CRN-consistent opponents per `(root, depth)`,
     evaluates non-terminal leaves in one fp32 GPU batch (`HLGaussCritic` + prior), and
     backs up exact discounted returns `G = r_edge + gamma_edge * G` along the full path.
  6. Improved Policy Distillation:
     computes guaranteed-improved targets `pi'_90` via `build_completed_q_target`
     (Theorem 1 monotonic policy improvement: `E_{pi'}[Q] >= E_{pi}[Q]`) and minimizes
     exact Forward KL `D_KL(pi'_search || pi_theta)` via cross-entropy (projecting
     `pi'_90 @ M_90_TO_29` for `factored8`), combined with standard-frame distillation
     and frozen-init anchor KL to prevent drift on unsearched states.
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

from rl.config import RewardConfig
from rl.curriculum.dataset import load_snapshot_bank
from rl.distill.fast_obs import RawStateBuffers
from rl.distill.losses import (
    HLGaussCritic,
    build_completed_q_target,
    compute_anchor_kl_per_sample,
    compute_cross_entropy_target,
    compute_denoised_kl_discrete90,
    compute_denoised_kl_factored8,
    gumbel_sigma,
    solve_entropy_capped_temperature,
)
from rl.distill.teachers import (
    DistillTeacher,
    M_90_TO_29,
    factored29_logits_to_action90_logits,
)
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


def _make_pure_sparse_reward_cfg() -> RewardConfig:
    """Return a RewardConfig with pure sparse goal rewards (goal_weight=1.0, all shaping=0.0)."""
    return RewardConfig(
        goal_weight=1.0,
        first_touch_weight=0.0,
        touch_weight=0.0,
        target_distance_weight=0.0,
        ball_progress_weight=0.0,
        vel_to_ball_weight=0.0,
        vel_ball_to_goal_weight=0.0,
        face_ball_weight=0.0,
        touch_accel_weight=0.0,
        aerial_touch_weight=0.0,
        boost_pickup_weight=0.0,
    )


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
    gate_entropy_thresh: float = 2.80       # Above Chronos/Nexto routine H~2.3-2.6 so gate focuses on tactical spikes
    gate_ball_prox_uu: float = 500.0
    gate_5050_ego_uu: float = 850.0
    gate_5050_opp_uu: float = 850.0
    gate_shot_y_uu: float = 3400.0
    gate_shot_vy_uu: float = 600.0

    # Gumbel MuZero MCTS & Sequential Halving (Danihelka et al., ICLR 2022)
    num_simulations: int = 48               # Total MCTS simulations per root (>= num_candidates)
    num_candidates: int = 16                # Initial Gumbel-Top-m root candidates (clamped to #legal)
    edge_steps: int = 1                     # Decision steps per tree edge (1 step = tick_skip=8 ticks)
    c_visit: float = 50.0                   # Danihelka et al. (2022) Eq. 8 c_visit
    c_scale: float = 1.0                    # Danihelka et al. (2022) Eq. 8 c_scale
    rescale_values: bool = False            # Min-max rescale completed_q; False for bounded [-1, 1] sparse goals
    prior_source: str = "student"           # "student" (on-policy Expert Iteration) | "teacher"
    tick_skip: int = 8
    search_gamma: float = 0.995
    search_batch_roots: int = 8             # Roots per full SimGroup batch (8 * 16 = 128 arenas)
    opp_perturb_frac: float = 0.35          # CRN-locked per-(root, depth) anti-bias opponent perturbation
    opp_perturb_temp: float = 1.0
    ego_rollout_policy: str = "student"     # student | teacher (for teammates and sub-steps when edge_steps > 1)
    opp_rollout_policy: str = "student"     # student | teacher | zoo_mix (CRN-locked per root)
    ego_rollout_temp: float = 0.0           # Continuation temperature for teammates / sub-steps
    rollout_policy: str | None = None       # Deprecated alias; overrides ego & opp if explicitly set
    zoo_opp_bundles: list[str] = field(default_factory=list)
    update_critic: bool = True              # Record & log v_mix consistency diagnostics per searched root

    # Teacher temperature & standard-frame KL (standard frames keep unsearched states anchored)
    teacher_temp: float | None = None       # None -> teacher.default_teacher_temp (<=0 uses legacy h_max cap)
    h_max: float = 0.75
    t_min: float = 0.02
    reverse_kl_weight: float = 0.0          # 0.0 = pure Forward KL on standard frames

    # Mixed-minibatch distillation optimization (calibrated to refine without overwriting Stage 1)
    epochs: int = 2
    batch_size: int = 2048
    lr: float = 1e-4
    weight_decay: float = 1e-4
    search_loss_weight: float = 0.15        # w_sr * ForwardKL(search) + (1 - w_sr) * KL(std) + w_anc * AnchorKL
    anchor_kl_weight: float = 0.25          # Frozen init_bundle anchor KL on standard frames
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


def _normalize_masked_logits(logits: torch.Tensor, legal_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(log_probs, legal)` with illegal entries set to `NEG_INF_MASK_VALUE`."""
    z = logits.float()
    legal = legal_mask.bool() & (z > -1e8)
    any_leg = legal.any(dim=-1, keepdim=True)
    legal = torch.where(any_leg, legal, torch.ones_like(legal))
    z_masked = z.masked_fill(~legal, NEG_INF_MASK_VALUE)
    log_p = F.log_softmax(z_masked, dim=-1).masked_fill(~legal, NEG_INF_MASK_VALUE)
    return log_p, legal


@torch.no_grad()
def eval_value_batch(
    critic: HLGaussCritic | ActorCriticEntityTx,
    ent: torch.Tensor,
    em: torch.Tensor,
    *,
    device: torch.device,
    use_bf16: bool = False,
    batch_size: int = 4096,
) -> torch.Tensor:
    """Evaluate calibrated sparse-goal value V(s) in [-1, 1] -> CPU float32 [N] (always fp32)."""
    del use_bf16  # Search critic evaluations strictly run in fp32 for bit-exact parity.
    n = ent.shape[0]
    out = torch.empty((n,), dtype=torch.float32)
    is_hl = isinstance(critic, HLGaussCritic)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        eb = ent[s:e].to(device=device, dtype=torch.float32, non_blocking=True)
        mb = em[s:e].to(device=device, non_blocking=True)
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
    use_bf16: bool = False,
    temperature: float = 0.0,
    shared_gumbel: torch.Tensor | None = None,
) -> np.ndarray:
    del use_bf16  # Search rollout actions strictly run in fp32.
    e_dev = ent.to(device=device, dtype=torch.float32, non_blocking=True)
    m_dev = em.to(device=device, non_blocking=True)
    a_dev = am.to(device=device, non_blocking=True)
    lf = model.actor_logits(e_dev, m_dev, a_dev).float()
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
    """Vectorized critical-frame gate using EntityObs geometry, |Delta V|, and policy entropy.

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
    prior_logits90: torch.Tensor,
    legal_mask90: torch.Tensor,
    *,
    num_candidates: int = 16,
    teacher_temp: float | None = None,
    h_max: float = 0.75,
    t_min: float = 0.02,
    force_argmax: bool = False,
    return_gumbel: bool = False,
    generator: torch.Generator | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Sample up to `num_candidates` distinct legal actions via textbook Gumbel-Top-k without replacement.

    Implements Danihelka et al. (ICLR 2022) Algorithm 1: draws `g(a) ~ Gumbel(0, 1)` for every
    legal action and selects the top-m actions by `g(a) + log_p(a)` without replacement.

    Args:
        prior_logits90: [B, A] raw or masked prior logits.
        legal_mask90:   [B, A] bool/uint8 legal action mask.
        num_candidates: Number of candidates m to sample (clamped to A and #legal).
        teacher_temp:   Optional softmax temperature (None -> 1.0; <=0 uses legacy h_max cap).
        force_argmax:   Default False (exact Gumbel-Top-k without replacement). If True, pins
                        prior argmax at slot 0 and samples remaining m-1 without replacement.
        return_gumbel:  If True, returns `(cands [B, m], gumbel [B, A])` so Sequential Halving
                        reuses the exact same root Gumbel noise `g(a)` for candidate ranking.
        generator:      Optional torch.Generator for deterministic sampling.

    Returns:
        cands: [B, m] int64 legal action indices (-1 for padded slots when #legal < m),
        or `(cands, gumbel)` when `return_gumbel=True`.
    """
    z = prior_logits90.float()
    legal = legal_mask90.bool() & (z > -1e8)
    any_leg = legal.any(dim=-1, keepdim=True)
    legal = torch.where(any_leg, legal, torch.ones_like(legal))

    bsz, n_act = z.shape
    m = max(1, min(int(num_candidates), n_act))

    if teacher_temp is None:
        temps = torch.ones((bsz,), dtype=torch.float32, device=z.device)
    elif float(teacher_temp) > 0.0:
        temps = torch.full((bsz,), max(1e-4, float(teacher_temp)), dtype=torch.float32, device=z.device)
    else:
        _, temps, _, _ = solve_entropy_capped_temperature(z, legal, h_max=h_max, t_min=t_min)

    z_masked = z.masked_fill(~legal, NEG_INF_MASK_VALUE)
    z_max = z_masked.max(dim=-1, keepdim=True).values
    log_p = F.log_softmax(
        torch.where(legal, (z_masked - z_max) / temps.unsqueeze(-1), torch.full_like(z, NEG_INF_MASK_VALUE)),
        dim=-1,
    )

    u = torch.empty_like(log_p).uniform_(1e-6, 1.0 - 1e-6, generator=generator)
    gumbel = -torch.log(-torch.log(u))
    gumbel_keys = (log_p + gumbel).masked_fill(~legal, -1e9)

    if not force_argmax:
        top_vals, top_idx = torch.topk(gumbel_keys, k=m, dim=-1)
        valid = top_vals > -1e8
        cands = torch.where(valid, top_idx, torch.full_like(top_idx, -1))
    else:
        argmax_a = z_masked.argmax(dim=-1)
        rem_mask = legal.clone()
        rem_mask.scatter_(1, argmax_a.unsqueeze(-1), False)
        rem_keys = (log_p + gumbel).masked_fill(~rem_mask, -1e9)

        cands = torch.full((bsz, m), -1, dtype=torch.long, device=z.device)
        cands[:, 0] = argmax_a
        if m > 1:
            top_vals, top_idx = torch.topk(rem_keys, k=m - 1, dim=-1)
            valid_rem = top_vals > -1e8
            cands[:, 1:] = torch.where(valid_rem, top_idx, torch.full_like(top_idx, -1))

    if return_gumbel:
        return cands, gumbel
    return cands


def _sequential_halving_schedule(num_candidates: int, num_simulations: int) -> list[tuple[int, int, int]]:
    """Compute exact Danihelka et al. (ICLR 2022) Algorithm 2 Sequential Halving phase schedule.

    Given `m` initial candidates and `n` total simulations (with `m` clamped to `min(m, n)`),
    partitions the `n` simulations across `P = ceil(log2(m))` phases so that:
      - In phase `p < P - 1` with `k` surviving candidates, each candidate receives
        `max(1, floor(n / (P * k)))` simulations (guarded so subsequent phases are never starved
        when `n` is sufficient).
      - In the final phase `P - 1`, all remaining simulations are spent evenly across the
        surviving candidates.
      - Total simulations summed across all phases equals `num_simulations` exactly.

    Returns:
        List of `(k_expected, n_full_rounds, extra_top)` tuples, one per phase.
    """
    n_sim = max(1, int(num_simulations))
    m = max(1, min(int(num_candidates), n_sim))
    if m == 1:
        return [(1, n_sim, 0)]

    n_phases = max(1, math.ceil(math.log2(m)))
    ks: list[int] = []
    k_cur = m
    for _ in range(n_phases):
        ks.append(k_cur)
        k_cur = max(1, (k_cur + 1) // 2)

    schedule: list[tuple[int, int, int]] = []
    rem = n_sim
    for p_idx, k in enumerate(ks):
        if rem <= 0:
            break
        if p_idx == len(ks) - 1:
            schedule.append((k, rem // k, rem % k))
            rem = 0
        else:
            min_future = sum(ks[p_idx + 1 :])
            target_extra = max(1, n_sim // (n_phases * k))
            if rem >= k + min_future:
                max_aff = max(1, (rem - min_future) // k)
                extra = min(target_extra, max_aff)
                schedule.append((k, extra, 0))
                rem -= extra * k
            elif rem >= k:
                schedule.append((k, 1, 0))
                rem -= k
            else:
                schedule.append((k, 0, rem))
                rem = 0
    return schedule


class _MCTSNode:
    """Single node in a deterministic Gumbel MuZero MCTS tree."""

    __slots__ = (
        "snapshot",
        "ego_lp",
        "depth",
        "is_terminal",
        "prior_logits",
        "legal_mask",
        "value",
        "visit_counts",
        "value_sums",
        "q_values",
        "children",
        "edge_rewards",
        "edge_discounts",
    )

    def __init__(
        self,
        *,
        snapshot: ArenaSnapshot | None,
        ego_lp: int,
        depth: int,
        is_terminal: bool,
        prior_logits: torch.Tensor | None,
        legal_mask: torch.Tensor | None,
        value: float,
    ) -> None:
        self.snapshot = snapshot
        self.ego_lp = int(ego_lp)
        self.depth = int(depth)
        self.is_terminal = bool(is_terminal)
        self.prior_logits = prior_logits
        self.legal_mask = legal_mask
        self.value = float(value)
        self.visit_counts = torch.zeros((NUM_ACTIONS,), dtype=torch.float32)
        self.value_sums = torch.zeros((NUM_ACTIONS,), dtype=torch.float32)
        self.q_values = torch.zeros((NUM_ACTIONS,), dtype=torch.float32)
        self.children: dict[int, _MCTSNode] = {}
        self.edge_rewards: dict[int, float] = {}
        self.edge_discounts: dict[int, float] = {}


@dataclass
class _LeafTask:
    root_idx: int
    parent: _MCTSNode
    action: int
    path: list[tuple[_MCTSNode, int]]


def _backpropagate_path(path: list[tuple[_MCTSNode, int]], leaf_value: float) -> None:
    """Backpropagate exact discounted return `G = r_edge + gamma_edge * G` up root-to-leaf path."""
    g = float(leaf_value)
    for node, act in reversed(path):
        r_edge = node.edge_rewards[act]
        gamma_edge = node.edge_discounts[act]
        g = r_edge + gamma_edge * g
        n_new = float(node.visit_counts[act].item()) + 1.0
        w_new = float(node.value_sums[act].item()) + g
        node.visit_counts[act] = n_new
        node.value_sums[act] = w_new
        node.q_values[act] = w_new / n_new


class GumbelMuZeroSearcher:
    """Reusable GPU-batched Gumbel MuZero MCTS searcher with Sequential Halving.

    Uses `sim_core` lossless `ArenaSnapshot` / `restore_snapshots` with pure sparse goal
    rewards (`goal_weight=1.0`, all shaping `0.0`).
    """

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
        # Search rollout actions, priors, and leaf critic evals always run in fp32 for parity.
        self.use_bf16 = False
        self.zoo_opps = zoo_opps or []

        self.prior_source = str(cfg.prior_source).strip().lower()
        if self.prior_source not in {"student", "teacher"}:
            raise ValueError(f"Unsupported prior_source={self.prior_source!r}; expected 'student' or 'teacher'")

        self.num_simulations = max(1, int(cfg.num_simulations))
        self.m_cands = max(1, min(int(cfg.num_candidates), NUM_ACTIONS, self.num_simulations))
        self.edge_steps = max(1, int(cfg.edge_steps))
        self.batch_roots = max(1, int(cfg.search_batch_roots))

        # Single reusable SimGroup sized to `batch_roots * m_cands` so every Sequential Halving
        # phase can execute at full arena utilization by chunking roots across waves.
        self.n_sim_arenas = max(1, self.batch_roots * self.m_cands)
        threads = int(cfg.sim_threads) if cfg.sim_threads > 0 else max(1, os.cpu_count() or 4)
        self._sparse_reward_cfg = _make_pure_sparse_reward_cfg()

        self.sim_grp, self.sim_buf = make_sim_group(
            num_arenas=self.n_sim_arenas,
            team_size=self.team_size,
            base_seed=cfg.seed + 50000 + self.team_size,
            num_threads=min(self.n_sim_arenas, threads),
            tick_skip=cfg.tick_skip,
            action_delay=min(cfg.tick_skip - 1, 7),
            no_touch_seconds=0.0,
            max_episode_seconds=0.0,
            collision_meshes_dir=Path(cfg.repo_root) / "assets",
            pin_memory=(device.type == "cuda"),
            reward_cfg=self._sparse_reward_cfg,
            use_direct_controls=True,
        )
        if not hasattr(self.sim_grp, "restore_snapshots"):
            raise RuntimeError(
                "Stage 2 GumbelMuZeroSearcher requires sim_core v3 with `SimGroup.restore_snapshots`. "
                "Rebuild sim_core v3 via `python scripts/build_sim_core.py --backend v3`."
            )
        self.sim_grp.reset_all()
        self.sim_raw: RawStateBuffers | None = (
            RawStateBuffers(self.sim_grp, pin_memory=(device.type == "cuda"))
            if (self.teacher.needs_arena_state and hasattr(self.sim_grp, "fill_raw_states"))
            else None
        )
        # Backward-compat attribute aliases for inspection/tests
        self.coarse_grp = self.sim_grp
        self.coarse_buf = self.sim_buf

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

        # Diagnostics captured on the most recent `search_roots` call
        self.last_v_mix: torch.Tensor | None = None
        self.last_root_visit_counts: torch.Tensor | None = None
        self.last_root_q_values: torch.Tensor | None = None

    def _draw_root_opp_schedule(self, num_roots: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Draw per-root `(opp_pert, opp_pool_idx)` ONCE per root for strict Common Random Numbers."""
        n_r = self.batch_roots if num_roots is None else int(num_roots)
        root_opp_pert = self._rng.random(n_r) < float(self.cfg.opp_perturb_frac)
        root_opp_idx = np.zeros(n_r, dtype=np.int64)
        n_pool = len(self._opp_pool)
        if self.opp_policy_name == "zoo_mix" and n_pool > 1:
            root_opp_idx = self._rng.integers(0, n_pool, size=n_r)
        elif n_pool > 1:
            for r in range(n_r):
                if root_opp_pert[r]:
                    root_opp_idx[r] = int(self._rng.integers(1, n_pool))
        return root_opp_pert, root_opp_idx

    def _get_crn_gumbel(
        self,
        cache: dict[tuple[Any, ...], np.ndarray],
        key: tuple[Any, ...],
        shape: tuple[int, ...],
    ) -> np.ndarray:
        """Lazily draw and cache a Gumbel(0, 1) tensor keyed by `(root_id, depth, sub_step, role, dim)`."""
        arr = cache.get(key)
        if arr is None:
            u = self._rng.uniform(1e-6, 1.0 - 1e-6, size=shape).astype(np.float32)
            arr = -np.log(-np.log(u))
            cache[key] = arr
        return arr

    @torch.no_grad()
    def compute_student_prior_logits90(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        batch_size: int = 4096,
    ) -> torch.Tensor:
        """Compute exact [N, 90] masked Action90 log-prior logits from the student in fp32.

        For `factored8` students, computes exact joint Action90 log-likelihoods via
        `factored29_logits_to_action90_logits(logits29, action_mask90, active_mask8)`.
        """
        n = entities.shape[0]
        out = torch.empty((n, NUM_ACTIONS), dtype=torch.float32)
        is_factored = bool(getattr(self.student, "is_factored", True))
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            eb = entities[s:e].to(device=self.device, dtype=torch.float32, non_blocking=True)
            mb = entity_mask[s:e].to(device=self.device, non_blocking=True)
            ab = action_mask[s:e].to(device=self.device, non_blocking=True)
            raw = self.student.actor_logits(eb, mb, ab).float()
            if is_factored:
                act8 = factored_active_axis_mask(eb, ab)
                z90 = factored29_logits_to_action90_logits(raw, ab, act8)
            else:
                z90 = raw
            lp90, _ = _normalize_masked_logits(z90, ab)
            out[s:e] = lp90.cpu()
        return out

    @torch.no_grad()
    def _prepare_teacher_prior_logits90(
        self,
        raw_logits90: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize teacher [N, 90] logits to temperature-calibrated masked log-probabilities."""
        z = raw_logits90.float()
        legal = action_mask.bool() & (z > -1e8)
        any_leg = legal.any(dim=-1, keepdim=True)
        legal = torch.where(any_leg, legal, torch.ones_like(legal))
        z_masked = z.masked_fill(~legal, NEG_INF_MASK_VALUE)
        # Action90-native teachers and native EntityTx bundle teachers return raw untempered logits90;
        # factored external teachers (Necto/Element) already apply eff_teacher_temp before projecting.
        if self.teacher.is_action90_native or self.teacher.kind == "bundle":
            if self.eff_teacher_temp is not None:
                t_val = max(1e-4, float(self.eff_teacher_temp))
                z_max = z_masked.max(dim=-1, keepdim=True).values
                z_masked = torch.where(
                    legal, (z_masked - z_max) / t_val, torch.full_like(z, NEG_INF_MASK_VALUE)
                )
            else:
                _, temps, _, _ = solve_entropy_capped_temperature(
                    z, legal, h_max=self.cfg.h_max, t_min=self.cfg.t_min
                )
                z_max = z_masked.max(dim=-1, keepdim=True).values
                z_masked = torch.where(
                    legal, (z_masked - z_max) / temps.unsqueeze(-1), torch.full_like(z, NEG_INF_MASK_VALUE)
                )
        return F.log_softmax(z_masked, dim=-1).masked_fill(~legal, NEG_INF_MASK_VALUE)

    @torch.no_grad()
    def _eval_leaves_prior_and_value(
        self,
        alive_arenas: np.ndarray,
        ego_lps: np.ndarray,
        *,
        batch_size: int = 4096,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate prior logits [L, 90], legal_mask [L, 90], and critic values [L] in ONE fp32 GPU pass."""
        p_per = self.p_per_arena
        ego_flat = torch.tensor(
            [int(a) * p_per + int(ego_lps[a]) for a in alive_arenas],
            dtype=torch.long,
        )
        ent_l = self.sim_buf.entities[ego_flat]
        em_l = self.sim_buf.entity_mask[ego_flat]
        am_l = self.sim_buf.action_mask[ego_flat]

        leaf_v = eval_value_batch(
            self.critic, ent_l, em_l, device=self.device, use_bf16=False, batch_size=batch_size
        )

        if self.prior_source == "student":
            prior_l = self.compute_student_prior_logits90(ent_l, em_l, am_l, batch_size=batch_size)
        else:
            if self.teacher.needs_arena_state:
                if self.sim_raw is not None:
                    self.sim_raw.capture(self.sim_grp)
                    raw_dev = self.sim_raw.to_device(self.device)
                    a_idx_t = torch.tensor([int(a) for a in alive_arenas], dtype=torch.long, device=self.device)
                    p_idx_t = torch.tensor([int(ego_lps[a]) for a in alive_arenas], dtype=torch.long, device=self.device)
                    t_out = self.teacher.denoised_targets(
                        entities=ent_l,
                        entity_mask=em_l,
                        action_mask=am_l,
                        raw_states=raw_dev,
                        arena_indices=a_idx_t,
                        player_indices=p_idx_t,
                        target_action_space="discrete90",
                        teacher_temp=self.eff_teacher_temp,
                        h_max=self.cfg.h_max,
                        t_min=self.cfg.t_min,
                        return_logits90=True,
                    )
                else:
                    states = [self.sim_grp.get_arena_state(int(a)) for a in alive_arenas]
                    p_list = [int(ego_lps[a]) for a in alive_arenas]
                    t_out = self.teacher.denoised_targets(
                        entities=ent_l,
                        entity_mask=em_l,
                        action_mask=am_l,
                        arena_states=states,
                        player_indices=p_list,
                        target_action_space="discrete90",
                        teacher_temp=self.eff_teacher_temp,
                        h_max=self.cfg.h_max,
                        t_min=self.cfg.t_min,
                        return_logits90=True,
                    )
            else:
                t_out = self.teacher.denoised_targets(
                    entities=ent_l,
                    entity_mask=em_l,
                    action_mask=am_l,
                    target_action_space="discrete90",
                    teacher_temp=self.eff_teacher_temp,
                    h_max=self.cfg.h_max,
                    t_min=self.cfg.t_min,
                    return_logits90=True,
                )
            assert t_out.logits90 is not None
            prior_l = self._prepare_teacher_prior_logits90(t_out.logits90, am_l)

        legal_l = am_l.bool() & (prior_l > -1e8)
        any_leg = legal_l.any(dim=-1, keepdim=True)
        legal_l = torch.where(any_leg, legal_l, torch.ones_like(legal_l))
        return prior_l, legal_l, leaf_v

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
        depths: np.ndarray | None = None,
        sub_step: int = 0,
        crn_cache: dict[tuple[Any, ...], np.ndarray] | None = None,
        raw_buf: RawStateBuffers | None = None,
        raw_dev: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        ent_snap: torch.Tensor | None = None,
        em_snap: torch.Tensor | None = None,
        am_snap: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Compute [n_arenas * p_per_arena, 8] controls with per-(root, depth) CRN consistency.

        All sibling branches sharing `(root_id, depth, sub_step)` receive:
          - the exact same opponent model (`_opp_pool[root_opp_model_idx[root_id]]`),
          - the exact same perturbation flag (`opp_perturb[a]`), and
          - the exact same per-slot Gumbel noise draw when temperature > 0.
        """
        p_per = self.p_per_arena
        total_p = n_arenas * p_per
        ent_src = buf.entities if ent_snap is None else ent_snap
        em_src = buf.entity_mask if em_snap is None else em_snap
        am_src = buf.action_mask if am_snap is None else am_snap
        local_cache: dict[tuple[Any, ...], np.ndarray] = crn_cache if crn_cache is not None else {}

        # Separate ego-team slots from opponent-team slots
        # Note: when override_ego_ctrls is provided, ego's own slot is overwritten immediately,
        # so we only need to query ego_rollout_policy for teammates (2v2/3v3) or non-overridden steps!
        ego_entries: list[tuple[int, int, int, int]] = []  # (flat_p, root_id, depth, team_car_i)
        opp_groups: dict[tuple[int, bool], list[tuple[int, int, int, int]]] = {}
        need_teacher = False

        for a in range(n_arenas):
            ego_lp_a = int(ego_lps[a])
            ego_is_blue = ego_lp_a < self.team_size
            is_pert = bool(opp_perturb[a])
            r_id = int(arena_root_ids[a])
            d_a = int(depths[a]) if depths is not None else 0
            m_idx = int(root_opp_model_idx[r_id])
            if 0 <= m_idx < len(self._opp_pool) and self._opp_pool[m_idx][0] == "teacher":
                need_teacher = True
            base = a * p_per
            ego_car_i = 0
            opp_car_i = 0
            for lp in range(p_per):
                is_opp = (lp >= self.team_size) if ego_is_blue else (lp < self.team_size)
                if is_opp:
                    opp_groups.setdefault((m_idx, is_pert), []).append((base + lp, r_id, d_a, opp_car_i))
                    opp_car_i += 1
                else:
                    if override_ego_ctrls is None or lp != ego_lp_a:
                        ego_entries.append((base + lp, r_id, d_a, ego_car_i))
                        if self.ego_policy_name == "teacher":
                            need_teacher = True
                    ego_car_i += 1

        if raw_dev is None and need_teacher and raw_buf is not None:
            raw_buf.capture(grp)
            raw_dev = raw_buf.to_device(self.device)

        ctrls = np.zeros((total_p, 8), dtype=np.float32)

        # 1) Ego-team continuation / teammate controls
        if ego_entries:
            ego_slots = [fp for (fp, _, _, _) in ego_entries]
            idx_e = torch.tensor(ego_slots, dtype=torch.long)
            ego_temp = float(self.cfg.ego_rollout_temp)
            g_ego: torch.Tensor | None = None
            if self.ego_policy_name == "teacher":
                if ego_temp > 0.0:
                    ldim = self.teacher.sample_logit_dim
                    g_ego = torch.from_numpy(
                        np.stack(
                            [
                                self._get_crn_gumbel(
                                    local_cache, (r_id, d_a, sub_step, "ego", ldim), (self.team_size, ldim)
                                )[ci]
                                for (_, r_id, d_a, ci) in ego_entries
                            ],
                            axis=0,
                        )
                    )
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
                    ldim = FACTORED_TOTAL_LOGITS if getattr(self.student, "is_factored", True) else NUM_ACTIONS
                    g_ego = torch.from_numpy(
                        np.stack(
                            [
                                self._get_crn_gumbel(
                                    local_cache, (r_id, d_a, sub_step, "ego", ldim), (self.team_size, ldim)
                                )[ci]
                                for (_, r_id, d_a, ci) in ego_entries
                            ],
                            axis=0,
                        )
                    )
                ctrls[ego_slots] = _entity_act_controls(
                    self.student,
                    ent_src[idx_e],
                    em_src[idx_e],
                    am_src[idx_e],
                    device=self.device,
                    use_bf16=False,
                    temperature=ego_temp,
                    shared_gumbel=g_ego,
                )

        # 2) Opponent-team controls (teacher / student / zoo_mix, CRN-locked per (root, depth))
        for (m_idx, is_pert), entries in opp_groups.items():
            kind, ent_model = self._opp_pool[m_idx] if 0 <= m_idx < len(self._opp_pool) else ("entity", self.student)
            opp_temp = float(self.cfg.opp_perturb_temp) if is_pert else 0.0
            slots = [fp for (fp, _, _, _) in entries]
            idx_o = torch.tensor(slots, dtype=torch.long)

            if kind == "teacher":
                g_opp: torch.Tensor | None = None
                if opp_temp > 0.0:
                    ldim = self.teacher.sample_logit_dim
                    g_opp = torch.from_numpy(
                        np.stack(
                            [
                                self._get_crn_gumbel(
                                    local_cache, (r_id, d_a, sub_step, "opp", ldim), (self.team_size, ldim)
                                )[ci]
                                for (_, r_id, d_a, ci) in entries
                            ],
                            axis=0,
                        )
                    )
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
                    ldim = FACTORED_TOTAL_LOGITS if getattr(ent_model, "is_factored", True) else NUM_ACTIONS
                    g_opp = torch.from_numpy(
                        np.stack(
                            [
                                self._get_crn_gumbel(
                                    local_cache, (r_id, d_a, sub_step, "opp", ldim), (self.team_size, ldim)
                                )[ci]
                                for (_, r_id, d_a, ci) in entries
                            ],
                            axis=0,
                        )
                    )
                ctrls[slots] = _entity_act_controls(
                    ent_model,
                    ent_src[idx_o],
                    em_src[idx_o],
                    am_src[idx_o],
                    device=self.device,
                    use_bf16=False,
                    temperature=opp_temp,
                    shared_gumbel=g_opp,
                )

        if override_ego_ctrls is not None:
            for a in range(n_arenas):
                ctrls[a * p_per + int(ego_lps[a])] = override_ego_ctrls[a]

        return ctrls

    def _rank_and_halve_root_candidates(
        self,
        root: _MCTSNode,
        active_cands: list[int],
        gumbel_noise: torch.Tensor,
    ) -> list[int]:
        """Rank surviving root candidates via Danihelka et al. (2022) Alg. 2 and retain top ceil(k/2).

        Exact score:
            `g(a) + prior_logits(a) + gumbel_sigma(q_hat(a), max_visit, c_visit, c_scale)`
        (never raw `q_hat` alone!).
        """
        k = len(active_cands)
        if k <= 1:
            return active_cands
        assert root.prior_logits is not None and root.legal_mask is not None
        idx = torch.tensor(active_cands, dtype=torch.long)
        max_visit = float(root.visit_counts.max().item())
        q_act = torch.where(
            root.visit_counts[idx] > 0.0,
            root.q_values[idx],
            torch.full((k,), root.value, dtype=torch.float32),
        )
        if self.cfg.rescale_values:
            visited_m = (root.visit_counts > 0.0) & root.legal_mask
            if bool(visited_m.any()):
                vis_q = root.q_values[visited_m]
                lo = min(float(vis_q.min().item()), root.value)
                hi = max(float(vis_q.max().item()), root.value)
            else:
                lo = hi = root.value
            span = hi - lo
            if span > 1e-8:
                q_for_sigma = (q_act - lo) / span
            else:
                q_for_sigma = torch.zeros_like(q_act)
        else:
            q_for_sigma = q_act

        sigma = gumbel_sigma(
            q_for_sigma,
            max_visit,
            c_visit=float(self.cfg.c_visit),
            c_scale=float(self.cfg.c_scale),
        )
        scores = gumbel_noise[idx] + root.prior_logits[idx] + sigma
        order = torch.argsort(scores, descending=True).tolist()
        next_k = max(1, (k + 1) // 2)
        return [active_cands[i] for i in order[:next_k]]

    @torch.no_grad()
    def _expand_leaf_tasks(
        self,
        tasks: list[_LeafTask],
        root_opp_pert: np.ndarray,
        root_opp_model_idx: np.ndarray,
        crn_cache: dict[tuple[Any, ...], np.ndarray],
        root_max_depths: list[int],
        root_node_counts: list[int],
    ) -> None:
        """Expand a wave of disjoint unexpanded `(parent, action)` edges in batched SimGroup calls."""
        if not tasks:
            return

        gamma = float(self.cfg.search_gamma)
        p_per = self.p_per_arena
        n_cap = self.n_sim_arenas
        use_teacher_ctrl = self.teacher.needs_arena_state and (
            self.ego_policy_name == "teacher" or self.opp_policy_name in {"teacher", "zoo_mix"}
        )
        can_overlap = (not use_teacher_ctrl) or (self.sim_raw is not None)

        for t_start in range(0, len(tasks), n_cap):
            batch_tasks = tasks[t_start : t_start + n_cap]
            n_real = len(batch_tasks)

            snap_list: list[ArenaSnapshot] = []
            ego_lps = np.zeros(n_cap, dtype=np.int64)
            arena_root_ids = np.zeros(n_cap, dtype=np.int64)
            opp_pert = np.zeros(n_cap, dtype=bool)
            depths = np.zeros(n_cap, dtype=np.int64)
            override_ctrls = np.zeros((n_cap, 8), dtype=np.float32)

            for i in range(n_cap):
                task = batch_tasks[i] if i < n_real else batch_tasks[0]
                assert task.parent.snapshot is not None
                snap_list.append(task.parent.snapshot)
                ego_lps[i] = task.parent.ego_lp
                arena_root_ids[i] = task.root_idx
                opp_pert[i] = root_opp_pert[task.root_idx]
                depths[i] = task.parent.depth
                override_ctrls[i] = ACTION_TABLE_90[task.action]

            self.sim_grp.restore_snapshots(snap_list)

            edge_done = np.zeros(n_real, dtype=bool)
            edge_reward = np.zeros(n_real, dtype=np.float32)
            edge_discount = np.full(n_real, gamma ** self.edge_steps, dtype=np.float32)

            for sub_step in range(self.edge_steps):
                ent_snap = self.sim_buf.entities.clone() if can_overlap else None
                em_snap = self.sim_buf.entity_mask.clone() if can_overlap else None
                am_snap = self.sim_buf.action_mask.clone() if can_overlap else None
                raw_dev = None
                if use_teacher_ctrl and self.sim_raw is not None:
                    self.sim_raw.capture(self.sim_grp)
                    raw_dev = self.sim_raw.to_device(self.device)
                if can_overlap:
                    self.sim_grp.step_first_half_async()

                ctrls = self._rollout_step_controls(
                    self.sim_grp,
                    self.sim_buf,
                    n_cap,
                    ego_lps,
                    opp_pert,
                    arena_root_ids,
                    root_opp_model_idx,
                    override_ego_ctrls=override_ctrls if sub_step == 0 else None,
                    depths=depths,
                    sub_step=sub_step,
                    crn_cache=crn_cache,
                    raw_buf=self.sim_raw,
                    raw_dev=raw_dev,
                    ent_snap=ent_snap,
                    em_snap=em_snap,
                    am_snap=am_snap,
                )
                if not can_overlap:
                    self.sim_grp.step_first_half_async()
                self.sim_grp.sync()
                self.sim_buf.controls.copy_(torch.from_numpy(ctrls))
                self.sim_grp.step_second_half_async()
                self.sim_grp.sync()

                terms_a = self.sim_buf.terminals[0::p_per].numpy()[:n_real]
                if np.any(terms_a == TERMINAL_NORMAL):
                    rews_a = self.sim_buf.rewards[0::p_per, 0].numpy()[:n_real]
                    step_disc = gamma ** sub_step
                    for ai in np.nonzero(terms_a == TERMINAL_NORMAL)[0]:
                        idx_a = int(ai)
                        if not edge_done[idx_a]:
                            ego_is_blue = int(ego_lps[idx_a]) < self.team_size
                            blue_sgn = 1.0 if rews_a[idx_a] > 0.0 else (-1.0 if rews_a[idx_a] < 0.0 else 0.0)
                            ego_sgn = blue_sgn if ego_is_blue else -blue_sgn
                            edge_reward[idx_a] = float(ego_sgn * step_disc)
                            edge_discount[idx_a] = 0.0
                            edge_done[idx_a] = True

            # Evaluate all non-terminal expanded leaves in ONE fp32 GPU batch
            alive_idx = np.nonzero(~edge_done)[0]
            alive_snaps: dict[int, ArenaSnapshot] = {}
            alive_priors: dict[int, torch.Tensor] = {}
            alive_legals: dict[int, torch.Tensor] = {}
            alive_vals: dict[int, float] = {}

            if alive_idx.size > 0:
                for ai in alive_idx:
                    idx_a = int(ai)
                    alive_snaps[idx_a] = self.sim_grp.capture_snapshot(idx_a)
                prior_l, legal_l, leaf_v = self._eval_leaves_prior_and_value(alive_idx, ego_lps)
                for pos, ai in enumerate(alive_idx):
                    idx_a = int(ai)
                    alive_priors[idx_a] = prior_l[pos]
                    alive_legals[idx_a] = legal_l[pos]
                    alive_vals[idx_a] = float(leaf_v[pos].item())

            # Attach child nodes and backpropagate exact Bellman returns
            for i, task in enumerate(batch_tasks):
                child_depth = task.parent.depth + 1
                is_term = bool(edge_done[i])
                child = _MCTSNode(
                    snapshot=None if is_term else alive_snaps[i],
                    ego_lp=task.parent.ego_lp,
                    depth=child_depth,
                    is_terminal=is_term,
                    prior_logits=None if is_term else alive_priors[i],
                    legal_mask=None if is_term else alive_legals[i],
                    value=0.0 if is_term else alive_vals[i],
                )
                task.parent.children[task.action] = child
                task.parent.edge_rewards[task.action] = float(edge_reward[i])
                task.parent.edge_discounts[task.action] = float(edge_discount[i])

                if child_depth > root_max_depths[task.root_idx]:
                    root_max_depths[task.root_idx] = child_depth
                root_node_counts[task.root_idx] += 1

                _backpropagate_path(task.path, 0.0 if is_term else child.value)

    @torch.no_grad()
    def _run_simulation_wave(
        self,
        roots: list[_MCTSNode],
        wave_root_actions: list[tuple[int, int]],
        root_opp_pert: np.ndarray,
        root_opp_model_idx: np.ndarray,
        crn_cache: dict[tuple[Any, ...], np.ndarray],
        root_max_depths: list[int],
        root_node_counts: list[int],
    ) -> tuple[int, list[int]]:
        """Execute one disjoint simulation wave in depth-lockstep using batched interior selection.

        Every `(root_idx, a_root)` pair in `wave_root_actions` starts from a distinct root action
        for each root, so all traversals in the wave enter completely disjoint subtrees.

        Returns:
            `(interior_visits, sim_depths)` for diagnostics.
        """
        leaf_tasks: list[_LeafTask] = []
        # Frontier items: (root_idx, current_interior_node, path_so_far)
        frontier: list[tuple[int, _MCTSNode, list[tuple[_MCTSNode, int]]]] = []
        interior_visits = 0
        sim_depths: list[int] = []

        # Depth 0: follow root action `a_root`
        for r_idx, a_root in wave_root_actions:
            root = roots[r_idx]
            path = [(root, a_root)]
            child = root.children.get(a_root)
            if child is None:
                leaf_tasks.append(_LeafTask(root_idx=r_idx, parent=root, action=a_root, path=path))
                sim_depths.append(1)
            elif child.is_terminal:
                _backpropagate_path(path, 0.0)
                sim_depths.append(1)
            else:
                frontier.append((r_idx, child, path))

        # Depth >= 1: exact Danihelka et al. (2022) Section 4 interior action selection,
        # batched across the entire frontier at each depth level!
        while frontier:
            interior_visits += len(frontier)
            f_priors = torch.stack([n.prior_logits for (_, n, _) in frontier], dim=0)  # type: ignore[arg-type]
            f_legals = torch.stack([n.legal_mask for (_, n, _) in frontier], dim=0)    # type: ignore[arg-type]
            f_visits = torch.stack([n.visit_counts for (_, n, _) in frontier], dim=0)
            f_qs = torch.stack([n.q_values for (_, n, _) in frontier], dim=0)
            f_vals = torch.tensor([n.value for (_, n, _) in frontier], dtype=torch.float32)

            pi_imp, _ = build_completed_q_target(
                f_priors,
                f_legals,
                f_visits,
                f_qs,
                f_vals,
                c_visit=float(self.cfg.c_visit),
                c_scale=float(self.cfg.c_scale),
                rescale_values=bool(self.cfg.rescale_values),
            )
            sum_n = f_visits.sum(dim=-1, keepdim=True)
            int_scores = (pi_imp - f_visits / (1.0 + sum_n)).masked_fill(~f_legals, -1e9)
            chosen_actions = int_scores.argmax(dim=-1).tolist()

            next_frontier: list[tuple[int, _MCTSNode, list[tuple[_MCTSNode, int]]]] = []
            for (r_idx, node, path), a_int in zip(frontier, chosen_actions):
                a_id = int(a_int)
                new_path = path + [(node, a_id)]
                child = node.children.get(a_id)
                if child is None:
                    leaf_tasks.append(_LeafTask(root_idx=r_idx, parent=node, action=a_id, path=new_path))
                    sim_depths.append(len(new_path))
                elif child.is_terminal:
                    _backpropagate_path(new_path, 0.0)
                    sim_depths.append(len(new_path))
                else:
                    next_frontier.append((r_idx, child, new_path))
            frontier = next_frontier

        # Expand all collected unexpanded leaves in batched SimGroup + GPU passes
        self._expand_leaf_tasks(
            leaf_tasks,
            root_opp_pert,
            root_opp_model_idx,
            crn_cache,
            root_max_depths,
            root_node_counts,
        )
        return interior_visits, sim_depths

    @torch.no_grad()
    def _eval_roots_from_snapshots(
        self,
        snapshots: list[ArenaSnapshot],
        ego_local_indices: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract `(prior_logits90, legal_mask90, root_v)` directly from root ArenaSnapshots."""
        n = len(snapshots)
        out_prior = torch.empty((n, NUM_ACTIONS), dtype=torch.float32)
        out_legal = torch.empty((n, NUM_ACTIONS), dtype=torch.bool)
        out_v = torch.empty((n,), dtype=torch.float32)
        n_cap = self.n_sim_arenas
        for s in range(0, n, n_cap):
            e = min(s + n_cap, n)
            cnt = e - s
            snap_batch = list(snapshots[s:e]) + [snapshots[s]] * (n_cap - cnt)
            ego_arr = np.zeros(n_cap, dtype=np.int64)
            for i in range(cnt):
                ego_arr[i] = int(ego_local_indices[s + i])
            self.sim_grp.restore_snapshots(snap_batch)
            alive = np.arange(cnt, dtype=np.int64)
            p_b, l_b, v_b = self._eval_leaves_prior_and_value(alive, ego_arr)
            out_prior[s:e] = p_b
            out_legal[s:e] = l_b
            out_v[s:e] = v_b
        return out_prior, out_legal, out_v

    @torch.no_grad()
    def search_roots(
        self,
        snapshots: list[ArenaSnapshot],
        ego_local_indices: list[int],
        prior_logits90: torch.Tensor | None = None,
        legal_mask90: torch.Tensor | None = None,
        root_v: torch.Tensor | None = None,
        *,
        entities: torch.Tensor | None = None,
        entity_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Run batched Gumbel MuZero MCTS with Sequential Halving on a list of root snapshots.

        Args:
            snapshots:         Root `ArenaSnapshot`s to search.
            ego_local_indices: Local player index of ego in each root snapshot.
            prior_logits90:    Optional [N, 90] root prior logits. If None, computed automatically
                               from `self.prior_source` ("student" or "teacher").
            legal_mask90:      Optional [N, 90] legal action mask (auto-extracted if None).
            root_v:            Optional [N] root value estimates V(s) (auto-evaluated if None).
            entities:          Optional [N, 42, 26] root observations (fast path when prior_logits90 is None).
            entity_mask:       Optional [N, 42] root entity masks.
            generator:         Optional torch.Generator for reproducible root Gumbel draws.

        Returns:
            pi_target_90: [N_roots, 90] float32 guaranteed-improved policy targets from
                          `build_completed_q_target`.
            stats:        Aggregated search diagnostics (expected_q_gain, mean_q_gain,
                          override_rate, mean_tree_depth, max_tree_depth, mean_max_visit,
                          v_mix_mean, v_mix_mae, etc.).
        """
        n_total = len(snapshots)
        if n_total == 0:
            self.last_v_mix = torch.empty((0,), dtype=torch.float32)
            self.last_root_visit_counts = torch.empty((0, NUM_ACTIONS), dtype=torch.float32)
            self.last_root_q_values = torch.empty((0, NUM_ACTIONS), dtype=torch.float32)
            return torch.empty((0, NUM_ACTIONS), dtype=torch.float32), {}

        # Resolve root prior logits, legal masks, and root values
        if legal_mask90 is None or (prior_logits90 is None and (entities is None or entity_mask is None or self.prior_source == "teacher")):
            auto_p, auto_l, auto_v = self._eval_roots_from_snapshots(snapshots, ego_local_indices)
            if prior_logits90 is None:
                prior_logits90 = auto_p
            if legal_mask90 is None:
                legal_mask90 = auto_l
            if root_v is None:
                root_v = auto_v
        else:
            if prior_logits90 is None:
                assert entities is not None and entity_mask is not None
                prior_logits90 = self.compute_student_prior_logits90(entities, entity_mask, legal_mask90)
            if root_v is None:
                assert entities is not None and entity_mask is not None
                root_v = eval_value_batch(self.critic, entities, entity_mask, device=self.device, use_bf16=False)

        norm_priors, norm_legals = _normalize_masked_logits(prior_logits90.cpu(), legal_mask90.cpu())
        rv_cpu = root_v.float().clamp(-1.0, 1.0).cpu()

        out_pi90 = torch.empty((n_total, NUM_ACTIONS), dtype=torch.float32)
        out_v_mix = torch.empty((n_total,), dtype=torch.float32)
        out_visits = torch.empty((n_total, NUM_ACTIONS), dtype=torch.float32)
        out_qs = torch.empty((n_total, NUM_ACTIONS), dtype=torch.float32)

        # Process roots in chunks large enough to keep the SimGroup busy even in the final 2-candidate phase.
        chunk_roots = max(self.batch_roots, min(n_total, max(1, self.n_sim_arenas // 2)))

        stat_weighted_sums: dict[str, float] = {}
        all_root_max_depths: list[int] = []
        all_root_node_counts: list[int] = []
        all_sim_depths: list[int] = []
        total_interior_visits = 0

        for c_start in range(0, n_total, chunk_roots):
            c_end = min(c_start + chunk_roots, n_total)
            r_cnt = c_end - c_start

            b_snaps = snapshots[c_start:c_end]
            b_egos = ego_local_indices[c_start:c_end]
            b_prior = norm_priors[c_start:c_end]
            b_legal = norm_legals[c_start:c_end]
            b_rv = rv_cpu[c_start:c_end]

            # 1) Root Gumbel-Top-m candidate sampling without replacement (Danihelka et al. 2022, Alg. 1)
            cands, gumbel_noise = propose_gumbel_candidates(
                b_prior,
                b_legal,
                num_candidates=self.m_cands,
                teacher_temp=1.0,
                force_argmax=False,
                return_gumbel=True,
                generator=generator,
            )  # cands: [r_cnt, m_cands], gumbel_noise: [r_cnt, 90]

            roots: list[_MCTSNode] = []
            active_cands: list[list[int]] = []
            schedules: list[list[tuple[int, int, int]]] = []
            for r in range(r_cnt):
                roots.append(
                    _MCTSNode(
                        snapshot=b_snaps[r],
                        ego_lp=int(b_egos[r]),
                        depth=0,
                        is_terminal=False,
                        prior_logits=b_prior[r],
                        legal_mask=b_legal[r],
                        value=float(b_rv[r].item()),
                    )
                )
                c_list = [int(a) for a in cands[r].tolist() if int(a) >= 0][: self.num_simulations]
                if not c_list:
                    c_list = [int(b_prior[r].argmax().item())]
                active_cands.append(c_list)
                schedules.append(_sequential_halving_schedule(len(c_list), self.num_simulations))

            # Per-root CRN opponent schedule and per-(root, depth, sub_step) Gumbel cache
            root_opp_pert, root_opp_model_idx = self._draw_root_opp_schedule(num_roots=r_cnt)
            crn_cache: dict[tuple[Any, ...], np.ndarray] = {}
            chunk_max_depths = [0] * r_cnt
            chunk_node_counts = [1] * r_cnt

            # 2) Multi-phase Sequential Halving at the root (Danihelka et al. 2022, Alg. 2)
            max_phases = max((len(sc) for sc in schedules), default=0)
            for phase_idx in range(max_phases):
                max_rounds = 0
                for sc in schedules:
                    if phase_idx < len(sc):
                        _, n_full, extra_top = sc[phase_idx]
                        r_rounds = n_full + (1 if extra_top > 0 else 0)
                        if r_rounds > max_rounds:
                            max_rounds = r_rounds

                for round_i in range(max_rounds):
                    wave_pairs: list[tuple[int, int]] = []
                    for r in range(r_cnt):
                        sc = schedules[r]
                        if phase_idx >= len(sc):
                            continue
                        _, n_full, extra_top = sc[phase_idx]
                        if round_i < n_full:
                            for a_root in active_cands[r]:
                                wave_pairs.append((r, a_root))
                        elif round_i == n_full and extra_top > 0:
                            for a_root in active_cands[r][:extra_top]:
                                wave_pairs.append((r, a_root))

                    if wave_pairs:
                        iv, s_depths = self._run_simulation_wave(
                            roots,
                            wave_pairs,
                            root_opp_pert,
                            root_opp_model_idx,
                            crn_cache,
                            chunk_max_depths,
                            chunk_node_counts,
                        )
                        total_interior_visits += iv
                        all_sim_depths.extend(s_depths)

                # Halve surviving root candidates using exact Danihelka et al. (2022) score
                for r in range(r_cnt):
                    if phase_idx < len(schedules[r]) - 1 and len(active_cands[r]) > 1:
                        active_cands[r] = self._rank_and_halve_root_candidates(
                            roots[r], active_cands[r], gumbel_noise[r]
                        )

            all_root_max_depths.extend(chunk_max_depths)
            all_root_node_counts.extend(chunk_node_counts)

            # 3) Exact Completed-Q Improved Policy Target (Danihelka et al. 2022, Theorem 1)
            chunk_N = torch.stack([rt.visit_counts for rt in roots], dim=0)
            chunk_Q = torch.stack([rt.q_values for rt in roots], dim=0)
            pi90, b_stats = build_completed_q_target(
                b_prior,
                b_legal,
                chunk_N,
                chunk_Q,
                b_rv,
                c_visit=float(self.cfg.c_visit),
                c_scale=float(self.cfg.c_scale),
                rescale_values=bool(self.cfg.rescale_values),
            )
            out_pi90[c_start:c_end] = pi90.cpu()
            out_visits[c_start:c_end] = chunk_N
            out_qs[c_start:c_end] = chunk_Q

            # Exact per-root prior-weighted v_mix (Danihelka et al. 2022, Eq. 33)
            prior_probs = F.softmax(b_prior, dim=-1)
            prior_probs = torch.where(b_legal, prior_probs, torch.zeros_like(prior_probs))
            visited = (chunk_N > 0.0) & b_legal
            sum_n = chunk_N.clamp_min(0.0).sum(dim=-1)
            pi_vis = torch.where(visited, prior_probs, torch.zeros_like(prior_probs)).sum(dim=-1)
            unweighted_q = (
                torch.where(visited, chunk_Q, torch.zeros_like(chunk_Q)).sum(dim=-1)
                / visited.float().sum(dim=-1).clamp_min(1.0)
            )
            weighted_q = torch.where(
                pi_vis > 1e-8,
                torch.where(visited, prior_probs * chunk_Q, torch.zeros_like(chunk_Q)).sum(dim=-1)
                / pi_vis.clamp_min(1e-8),
                torch.where(sum_n > 0.0, unweighted_q, b_rv),
            )
            out_v_mix[c_start:c_end] = (b_rv + sum_n * weighted_q) / (1.0 + sum_n)

            for k, v in b_stats.items():
                stat_weighted_sums[k] = stat_weighted_sums.get(k, 0.0) + float(v) * float(r_cnt)

        self.last_v_mix = out_v_mix
        self.last_root_visit_counts = out_visits
        self.last_root_q_values = out_qs

        avg_stats = {k: round(v / max(n_total, 1), 6) for k, v in stat_weighted_sums.items()}
        avg_stats["mean_tree_depth"] = round(float(np.mean(all_root_max_depths)) if all_root_max_depths else 0.0, 4)
        avg_stats["max_tree_depth"] = float(max(all_root_max_depths) if all_root_max_depths else 0)
        avg_stats["mean_sim_depth"] = round(float(np.mean(all_sim_depths)) if all_sim_depths else 0.0, 4)
        avg_stats["mean_nodes_per_tree"] = round(float(np.mean(all_root_node_counts)) if all_root_node_counts else 0.0, 4)
        avg_stats["mean_interior_visits"] = round(float(total_interior_visits) / max(n_total, 1), 4)
        avg_stats["root_v_mean"] = round(float(rv_cpu.mean().item()), 6)
        avg_stats["v_mix_mean"] = round(float(out_v_mix.mean().item()), 6)
        avg_stats["v_mix_mae"] = round(float((out_v_mix - rv_cpu).abs().mean().item()), 6)
        avg_stats["v_mix_bias"] = round(float((out_v_mix - rv_cpu).mean().item()), 6)
        avg_stats["mean_max_visit"] = round(float(out_visits.max(dim=-1).values.mean().item()), 4)
        return out_pi90, avg_stats


# Backward-compatibility alias
SequentialHalvingSearcher = GumbelMuZeroSearcher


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
        reward_cfg=_make_pure_sparse_reward_cfg(),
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

    std_ent = torch.empty((total_frames, ENTITY_COUNT, ENTITY_DIM), dtype=torch.bfloat16)
    std_em = torch.empty((total_frames, ENTITY_COUNT), dtype=torch.uint8)
    std_am = torch.empty((total_frames, NUM_ACTIONS), dtype=torch.uint8)
    std_tgt = torch.empty((total_frames, tgt_dim), dtype=torch.bfloat16)

    # Candidate gated queue items: (score, snap, ego_lp, ent, em, am, teacher_logits90, root_v)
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
    raw_temp = cfg.teacher_temp if cfg.teacher_temp is not None else teacher.default_teacher_temp
    eff_teacher_temp: float | None = float(raw_temp) if float(raw_temp) > 0.0 else None

    for _step in range(n_steps):
        states = None
        raw_dev = None
        if raw_buf is not None:
            raw_buf.capture(grp)
            raw_dev = raw_buf.to_device(device)
        elif teacher.needs_arena_state:
            states = [grp.get_arena_state(a) for a in range(num_arenas)]
        q_states = [states[a] for a in range(num_arenas) for _ in range(p_per)] if states is not None else None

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

        cur_v = eval_value_batch(critic, buf.entities, buf.entity_mask, device=device, use_bf16=False)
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

        # Capture ArenaSnapshots only for arenas with at least one triggered car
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
            student, buf.entities, buf.entity_mask, buf.action_mask, device=device, use_bf16=False, temperature=0.0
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

        prev_v = cur_v
        has_prev = buf.terminals == 0

    # Keep top `target_roots` most critical gated frames (bounded search queue)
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
    """Run Stage 2: Frame-gated Gumbel MuZero MCTS search + Forward-KL distillation."""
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
        critic.eval()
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
        f"[Stage 2] Gumbel MuZero Search Distillation: teacher={teacher.name} modes={modes} "
        f"prior={cfg.prior_source} sims={cfg.num_simulations} m={cfg.num_candidates} "
        f"edge_steps={cfg.edge_steps} c_visit={cfg.c_visit} c_scale={cfg.c_scale} "
        f"gate_frac={cfg.target_gate_fraction:.3f} device={device}",
        flush=True,
    )

    search_ent_parts: list[torch.Tensor] = []
    search_em_parts: list[torch.Tensor] = []
    search_am_parts: list[torch.Tensor] = []
    search_tgt_parts: list[torch.Tensor] = []
    search_vmix_parts: list[torch.Tensor] = []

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
            searcher = GumbelMuZeroSearcher(
                team_size=ts,
                student=student,
                critic=critic,
                teacher=teacher,
                cfg=cfg,
                device=device,
                zoo_opps=zoo_opps,
            )
            if searcher.prior_source == "student":
                root_prior_logits = searcher.compute_student_prior_logits90(
                    gated["entities"], gated["entity_mask"], gated["action_mask"]
                )
            else:
                root_prior_logits = searcher._prepare_teacher_prior_logits90(
                    gated["logits90"], gated["action_mask"]
                )

            pi_target_90, s_stats = searcher.search_roots(
                gated["snapshots"],
                gated["ego_lps"],
                root_prior_logits,
                gated["action_mask"],
                gated["root_v"],
            )
            pi_target = (pi_target_90 @ m90_to_29) if is_factored else pi_target_90
            search_ent_parts.append(gated["entities"].to(torch.bfloat16))
            search_em_parts.append(gated["entity_mask"])
            search_am_parts.append(gated["action_mask"])
            search_tgt_parts.append(pi_target.to(torch.bfloat16))
            if searcher.last_v_mix is not None:
                search_vmix_parts.append(searcher.last_v_mix)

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
            f"depth={s_stats.get('mean_tree_depth', 0):.2f} (max={int(s_stats.get('max_tree_depth', 0))}) | "
            f"override={s_stats.get('override_rate', 0)*100:.1f}% | "
            f"q_gain={s_stats.get('expected_q_gain', 0):+.5f} | "
            f"v_mix_mae={s_stats.get('v_mix_mae', 0):.4f}",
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
        sr_vmix = torch.cat(search_vmix_parts, dim=0) if search_vmix_parts else None
        n_sr = int(sr_e.shape[0])
    else:
        sr_e = sr_m = sr_a = sr_p = sr_vmix = None
        n_sr = 0

    n_std = int(std_e.shape[0])

    # Precompute frozen init_bundle anchor logits on standard frames in fp32 (prevents drift on unsearched states)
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

    # Mixed-minibatch distillation:
    #   w_sr * ForwardKL(pi'_search || pi_theta) + (1 - w_sr) * KL(std) + w_anc * AnchorKL(init, stu)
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

    # Search value consistency diagnostics (v_mix vs student's v_sparse critic head)
    search_value_consistency: dict[str, float] = {}
    if cfg.update_critic and has_search and sr_e is not None and sr_m is not None and sr_vmix is not None and n_sr > 0:
        student.eval()
        stu_v = eval_value_batch(student, sr_e.float(), sr_m, device=device, use_bf16=False)
        diff = sr_vmix.float() - stu_v
        search_value_consistency = {
            "v_mix_mean": round(float(sr_vmix.mean().item()), 6),
            "student_v_mean": round(float(stu_v.mean().item()), 6),
            "v_mix_vs_student_v_mae": round(float(diff.abs().mean().item()), 6),
            "v_mix_vs_student_v_rmse": round(float(torch.sqrt(diff.pow(2).mean()).item()), 6),
        }

    final_bundle = out_dir / "bundles" / f"stage2_{teacher.name}_final"
    meta = save_checkpoint_bundle(
        final_bundle,
        student,
        step=init_meta.step + 1,
        iteration=init_meta.iteration + 1,
        run_name=f"distill-s2-{teacher.name}-final",
        parent_policy_hash=init_meta.policy_hash,
    )
    del std_e, std_m, std_a, std_p, sr_e, sr_m, sr_a, sr_p, sr_vmix, std_anc_logits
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
        "search_value_consistency": search_value_consistency,
        "train_epochs": epoch_logs,
        "wall_seconds": round(time.perf_counter() - t_all, 2),
        "config": asdict(cfg),
    }
    (out_dir / "stage2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
