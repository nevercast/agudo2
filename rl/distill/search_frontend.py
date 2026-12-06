"""Test-Time Gumbel / Sampled MuZero Search Frontend for any EntityTx Policy.

Wraps an existing ActorCriticEntityTx checkpoint (e.g. `gen4_4b_final`) with a
RocketSim v3 (`SimGroup` + lossless `ArenaSnapshot`) lookahead engine on the side
so it can be evaluated directly head-to-head against the raw base policy or any
external anchor.

Supports two mathematically faithful Danihelka et al. (ICLR 2022) search modes:
  1. `sampled_factored8` (default for factored8 models like gen4_4b):
     Sampled Gumbel MuZero (Hubert et al., ICML 2021 + Danihelka et al., ICLR 2022).
     Samples m distinct native factored8 actions directly from the model's 8-head
     distribution (always including the model's exact deterministic greedy action at
     slot 0, preserving all +-0.5 half-bins with zero Action90 discretization loss),
     computes exact active-axis joint log-priors, and runs multi-phase Gumbel
     Sequential Halving + Section 4 interior action selection + exact discounted
     Bellman backups with RocketSim v3.
  2. `action90`:
     Standard Action90V2 Gumbel MuZero MCTS (via `factored29_logits_to_action90_logits`
     for factored8 models, or native 90-action logits for discrete90 models).

2-Second Lookahead Math (15 Hz, tick_skip=8 -> 15 steps = 1.0s):
  With `edge_steps=6` (48 ticks = 0.40s per tree edge), `num_candidates=8`, and
  `num_simulations=32`, Sequential Halving allocates 1 + 2 + 8 = 11 visits to the
  winning root branch, reaching tree depth ~5 edges = 2.00s (240 ticks) of true
  multi-step branching physics lookahead.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from rl.distill.losses import (
    HLGaussCritic,
    build_completed_q_target,
    gumbel_sigma,
)
from rl.distill.search_labeler import (
    _make_pure_sparse_reward_cfg,
    _sequential_halving_schedule,
    eval_value_batch,
)
from rl.distill.teachers import factored29_logits_to_action90_logits
from rl.eval.bots import ACTION_TABLE_90
from rl.models import (
    ActorCriticEntityTx,
    FACTORED_OFFSETS,
    FACTORED_TOTAL_LOGITS,
    factored_active_axis_mask,
    factored_bins_to_controls,
    greedy_factored_controls,
    project_sampled_factored8_to_marginals29,
)
from rl.models.heads import NEG_INF_MASK_VALUE, _logits29_to_padded8x5
from rl.zoo.bundle import load_checkpoint_bundle
from sim_core import (
    ArenaSnapshot,
    NUM_ACTIONS,
    TERMINAL_NORMAL,
    make_sim_group,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class MuZeroFrontendConfig:
    """Configuration for test-time Gumbel / Sampled MuZero search wrapping EntityTx."""

    bundle_path: str = ""                    # Optional when an in-memory `model` is passed to MuZeroSearchFrontend
    critic_path: str | None = None          # Optional standalone HLGaussCritic; None -> model's native v_sparse
    repo_root: str = str(REPO_ROOT)
    team_size: int = 1

    # Action-space & search mode
    action_mode: str = "sampled_factored8"  # "sampled_factored8" (lossless for factored8) | "action90"
    num_candidates: int = 8                 # m root/node candidate actions
    num_simulations: int = 32               # MCTS simulations per root (>= num_candidates)
    edge_steps: int = 10                    # Decision steps per tree edge (10 * 8 ticks = 0.667s/edge -> depth 3 = 2.0s)
    action_hold_steps: int = 1              # Steps inside each edge to hold the candidate action before base continuation
    tick_skip: int = 8
    search_gamma: float = 0.9965            # Matches gen4_4b's training gamma_sparse=0.9965

    # Proposal & Gumbel MuZero hyperparameters (Danihelka et al., ICLR 2022)
    proposal_temp: float = 1.0              # Temperature for sampling distinct factored8 candidate actions
    c_visit: float = 50.0
    c_scale: float = 1.0
    rescale_values: bool = False            # False for bounded [-1, 1] sparse goal values
    greedy_root_selection: bool = True      # True -> argmax(logits + sigma(completedQ)) (deterministic improved policy)

    # Opponent & continuation model inside the tree
    opp_perturb_frac: float = 0.0           # Fraction of roots with perturbed opponent rollouts (0.0 = deterministic self-model)
    opp_perturb_temp: float = 1.0
    ego_rollout_temp: float = 0.0           # Continuation policy temperature for sub_steps >= action_hold_steps
    opp_bundle_path: str | None = None      # Optional explicit opponent model inside tree; None -> base model (self-play)

    # Runtime
    max_batch_roots: int = 32               # Max simultaneous roots batched into SimGroup
    max_sim_arenas: int = 512               # Cap on internal RocketSim SimGroup arenas
    sim_threads: int = 0
    device: str = "auto"
    seed: int = 20260908
    use_bf16: bool = False                  # BF16 autocast on CUDA actor passes only (critic & completed-Q stay FP32/FP64)
    compile_cuda: bool = False              # Optional torch.compile on CUDA (kept off by default for zero warmup delay)


def _resolve_device(device: str) -> torch.device:
    d = str(device or "auto").strip().lower()
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(d)


@torch.no_grad()
def _propose_factored8_candidates_with_bins(
    logits29: torch.Tensor,
    active_mask8: torch.Tensor,
    *,
    num_candidates: int,
    proposal_temp: float = 1.0,
    rng_gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample up to `num_candidates` distinct native factored8 actions per state (Sampled MuZero).

    Slot 0 is ALWAYS the exact deterministic greedy action of the base policy, so search
    directly compares alternatives against what the raw base model would execute, while
    preserving all +-0.5 half-bins on steer/pitch/yaw/roll with zero discretization loss.

    Args:
        logits29:     [B, 29] fp32 masked factored8 logits.
        active_mask8: [B, 8]  fp32 active physics axis mask.

    Returns:
        cand_bins:       [B, K, 8] int64   factored bin indices for each candidate (CPU).
        cand_controls:   [B, K, 8] float32 RocketSim controls for each candidate (CPU).
        cand_log_priors: [B, K]    float32 exact active-axis joint log-probabilities under logits29 (CPU).
        cand_valid:      [B, K]    bool    mask (True for distinct candidates; False for padded slots) (CPU).
    """
    bsz = logits29.shape[0]
    k_max = max(1, int(num_candidates))
    dev = logits29.device

    padded = _logits29_to_padded8x5(logits29.float())  # [B, 8, 5]
    log_p_true = F.log_softmax(padded, dim=-1)         # [B, 8, 5] true model log-probs (T=1.0)
    act_m = active_mask8.float()                       # [B, 8]

    # Exact greedy action (slot 0)
    greedy_bins = padded.argmax(dim=-1)                # [B, 8] int64

    # Oversample candidate draws in parallel on GPU/CPU, then deduplicate on active axes
    n_draws = max(k_max * 6, 32)
    t_prop = max(1e-3, float(proposal_temp))
    if abs(t_prop - 1.0) < 1e-6:
        lp_prop = log_p_true
    else:
        legal_pad = padded > -1e8
        scaled = (padded / t_prop).masked_fill(~legal_pad, NEG_INF_MASK_VALUE)
        lp_prop = F.log_softmax(scaled, dim=-1)

    # Gumbel-max draws: [B, n_draws, 8]
    u = torch.empty((bsz, n_draws, 8, 5), dtype=torch.float32, device=dev).uniform_(
        1e-6, 1.0 - 1e-6, generator=rng_gen
    )
    g = -torch.log(-torch.log(u))
    sampled_bins = (lp_prop.unsqueeze(1) + g).argmax(dim=-1)  # [B, n_draws, 8]

    # Prepend greedy_bins at draw index 0 -> [B, 1 + n_draws, 8]
    all_bins = torch.cat([greedy_bins.unsqueeze(1), sampled_bins], dim=1)  # [B, D, 8]

    # Compute exact active-axis joint log-prior for every draw under the true (T=1.0) model
    # Gather along dim=2 of log_p_true [B, 8, 5]
    lp_exp = log_p_true.unsqueeze(1).expand(bsz, all_bins.shape[1], 8, 5)
    sel_lp = lp_exp.gather(3, all_bins.unsqueeze(-1)).squeeze(-1)  # [B, D, 8]
    all_joint_lp = (sel_lp * act_m.unsqueeze(1)).sum(dim=-1)       # [B, D]

    # Canonicalize inactive axes to greedy_bins so deduplication only treats physically distinct
    # controls as different candidates!
    act_bool = act_m > 0.5  # [B, 8]
    canon_bins = torch.where(act_bool.unsqueeze(1), all_bins, greedy_bins.unsqueeze(1))  # [B, D, 8]

    # Encode 8 small bin indices (each in 0..4) into a single int64 hash key (base 8: 3 bits/axis = 24 bits)
    shifts = torch.tensor([0, 3, 6, 9, 12, 15, 18, 21], dtype=torch.long, device=dev).view(1, 1, 8)
    keys = (canon_bins << shifts).sum(dim=-1)  # [B, D] int64

    # Move small [B, D] arrays to CPU for fast O(D) per-row unique extraction
    keys_np = keys.cpu().numpy()
    bins_np = canon_bins.cpu().numpy()
    jlp_np = all_joint_lp.cpu().numpy()

    out_bins = np.zeros((bsz, k_max, 8), dtype=np.int64)
    out_jlp = np.full((bsz, k_max), NEG_INF_MASK_VALUE, dtype=np.float32)
    out_valid = np.zeros((bsz, k_max), dtype=bool)

    for b in range(bsz):
        seen: set[int] = set()
        slot = 0
        row_keys = keys_np[b]
        for d in range(row_keys.shape[0]):
            kv = int(row_keys[d])
            if kv in seen:
                continue
            seen.add(kv)
            out_bins[b, slot] = bins_np[b, d]
            out_jlp[b, slot] = jlp_np[b, d]
            out_valid[b, slot] = True
            slot += 1
            if slot >= k_max:
                break

    out_bins_t = torch.from_numpy(out_bins)
    out_ctrls = factored_bins_to_controls(out_bins_t).float()  # [B, K, 8] CPU float32
    out_jlp_t = torch.from_numpy(out_jlp)                      # [B, K] CPU float32
    out_valid_t = torch.from_numpy(out_valid)                  # [B, K] CPU bool
    return out_bins_t, out_ctrls, out_jlp_t, out_valid_t


@torch.no_grad()
def _propose_factored8_candidates(
    logits29: torch.Tensor,
    active_mask8: torch.Tensor,
    *,
    num_candidates: int,
    proposal_temp: float = 1.0,
    rng_gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward-compatible wrapper returning `(cand_controls, cand_log_priors, cand_valid)`."""
    _, out_ctrls, out_jlp, out_valid = _propose_factored8_candidates_with_bins(
        logits29,
        active_mask8,
        num_candidates=num_candidates,
        proposal_temp=proposal_temp,
        rng_gen=rng_gen,
    )
    return out_ctrls, out_jlp, out_valid


@torch.no_grad()
def _action90_per_sample_diagnostics(
    prior_lp: torch.Tensor,
    legal_mask: torch.Tensor,
    visit_counts: torch.Tensor,
    q_values: torch.Tensor,
    root_v: torch.Tensor,
    pi_target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact per-sample `(q_gain [B], v_mix [B], kl_to_prior [B])` for action90 mode."""
    z = prior_lp.to(torch.float64)
    legal = legal_mask.bool() & (z > -1e8)
    any_leg = legal.any(dim=-1, keepdim=True)
    legal = torch.where(any_leg, legal, torch.ones_like(legal))

    z_masked = z.masked_fill(~legal, -float("inf"))
    z_max = z_masked.max(dim=-1, keepdim=True).values
    z_shift = torch.where(legal, z - z_max, torch.full_like(z, -float("inf")))
    log_prior = F.log_softmax(z_shift, dim=-1)
    log_prior = torch.where(legal, log_prior, torch.full_like(log_prior, -float("inf")))
    prior_p = torch.where(legal, log_prior.exp(), torch.zeros_like(log_prior))
    prior_p = prior_p / prior_p.sum(dim=-1, keepdim=True).clamp_min(1e-300)

    n_vis = torch.where(legal, visit_counts.to(torch.float64).clamp_min(0.0), torch.zeros_like(z))
    visited = (n_vis > 0.0) & legal
    has_visited = visited.any(dim=-1)
    sum_n = n_vis.sum(dim=-1)
    q_clean = torch.where(visited, q_values.to(torch.float64), torch.zeros_like(z))
    v_root = root_v.to(torch.float64).reshape(z.shape[0])

    vis_lp = torch.where(visited, log_prior, torch.full_like(log_prior, -float("inf")))
    vis_max = vis_lp.max(dim=-1, keepdim=True).values
    vis_w = torch.where(visited, (vis_lp - vis_max).exp(), torch.zeros_like(vis_lp))
    p_tilde = torch.where(
        has_visited.unsqueeze(-1),
        vis_w / vis_w.sum(dim=-1, keepdim=True).clamp_min(1e-300),
        torch.zeros_like(vis_w),
    )
    weighted_q = (p_tilde * q_clean).sum(dim=-1)
    v_mix = torch.where(has_visited, (v_root + sum_n * weighted_q) / (1.0 + sum_n), v_root)

    completed_q = torch.where(visited, q_clean, v_mix.unsqueeze(-1))
    pi_t = pi_target.to(torch.float64)
    q_gain = torch.where(legal, (pi_t - prior_p) * completed_q, torch.zeros_like(completed_q)).sum(dim=-1).clamp_min(0.0)

    pos = legal & (pi_t > 0.0)
    log_t = torch.where(pos, torch.log(pi_t.clamp_min(1e-300)), torch.zeros_like(pi_t))
    kl = torch.where(pos, pi_t * (log_t - log_prior), torch.zeros_like(pi_t)).sum(dim=-1).clamp_min(0.0)
    return q_gain.to(torch.float32), v_mix.to(torch.float32), kl.to(torch.float32)


class _FrontendNode:
    """Tree node for Sampled / Action90 Gumbel MuZero search."""

    __slots__ = (
        "snapshot",
        "ego_lp",
        "depth",
        "is_terminal",
        "cand_controls",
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
        cand_controls: torch.Tensor | None,
        prior_logits: torch.Tensor | None,
        legal_mask: torch.Tensor | None,
        value: float,
        num_slots: int,
    ) -> None:
        self.snapshot = snapshot
        self.ego_lp = int(ego_lp)
        self.depth = int(depth)
        self.is_terminal = bool(is_terminal)
        self.cand_controls = cand_controls        # [K, 8] float32 CPU
        self.prior_logits = prior_logits          # [K] float32 CPU (exact log-prior over slots)
        self.legal_mask = legal_mask              # [K] bool CPU
        self.value = float(value)
        self.visit_counts = torch.zeros((num_slots,), dtype=torch.float32)
        self.value_sums = torch.zeros((num_slots,), dtype=torch.float32)
        self.q_values = torch.zeros((num_slots,), dtype=torch.float32)
        self.children: dict[int, _FrontendNode] = {}
        self.edge_rewards: dict[int, float] = {}
        self.edge_discounts: dict[int, float] = {}


@dataclass
class _ExpandTask:
    root_idx: int
    parent: _FrontendNode
    slot_idx: int
    path: list[tuple[_FrontendNode, int]]


def _backprop(path: list[tuple[_FrontendNode, int]], leaf_value: float) -> None:
    g = float(leaf_value)
    for node, slot in reversed(path):
        r = node.edge_rewards[slot]
        disc = node.edge_discounts[slot]
        g = r + disc * g
        n_new = float(node.visit_counts[slot].item()) + 1.0
        w_new = float(node.value_sums[slot].item()) + g
        node.visit_counts[slot] = n_new
        node.value_sums[slot] = w_new
        node.q_values[slot] = w_new / n_new


@dataclass
class _SearchChunkResult:
    cand_controls: torch.Tensor
    prior_lp: torch.Tensor
    legal_mask: torch.Tensor
    root_v: torch.Tensor
    visit_counts: torch.Tensor
    q_values: torch.Tensor
    active_slots: list[list[int]]
    max_depths: list[int]
    interior_visits: int
    terminal_hits: int
    prior_logits29: torch.Tensor | None = None
    active_mask8: torch.Tensor | None = None
    cand_bins8: torch.Tensor | None = None


class MuZeroSearchFrontend:
    """Attachable test-time Gumbel / Sampled MuZero lookahead frontend for EntityTx models."""

    def __init__(
        self,
        cfg: MuZeroFrontendConfig,
        *,
        model: ActorCriticEntityTx | None = None,
        critic: HLGaussCritic | ActorCriticEntityTx | None = None,
        opp_model: ActorCriticEntityTx | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = _resolve_device(cfg.device)
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        self._use_bf16 = (
            bool(cfg.use_bf16)
            and self.device.type == "cuda"
            and bool(torch.cuda.is_bf16_supported())
        )
        self.team_size = int(cfg.team_size)
        self.p_per_arena = 2 * self.team_size
        self.action_mode = str(cfg.action_mode).strip().lower()
        if self.action_mode not in {"sampled_factored8", "action90"}:
            raise ValueError(f"Unsupported action_mode={cfg.action_mode!r}; expected 'sampled_factored8' or 'action90'")

        if model is None:
            if not str(cfg.bundle_path or "").strip():
                raise ValueError("MuZeroFrontendConfig.bundle_path is required when model is None")
            model, meta, _ = load_checkpoint_bundle(cfg.bundle_path, device=self.device, load_train_state=False)
            self.bundle_meta = meta
        else:
            self.bundle_meta = None
        self.model = model.to(self.device).eval()
        self.is_factored = bool(getattr(self.model, "is_factored", True))
        if (not self.is_factored) and self.action_mode == "sampled_factored8":
            self.action_mode = "action90"

        if critic is not None:
            self.critic: HLGaussCritic | ActorCriticEntityTx = critic.to(self.device).eval()
        elif cfg.critic_path and Path(cfg.critic_path).is_file():
            self.critic = HLGaussCritic.load(cfg.critic_path, device=self.device)[0].eval()
        else:
            self.critic = self.model

        if opp_model is not None:
            self.opp_model = opp_model.to(self.device).eval()
        elif cfg.opp_bundle_path and Path(cfg.opp_bundle_path).is_dir():
            om, _, _ = load_checkpoint_bundle(cfg.opp_bundle_path, device=self.device, load_train_state=False)
            self.opp_model = om.to(self.device).eval()
        else:
            self.opp_model = self.model

        self.num_slots = int(cfg.num_candidates) if self.action_mode == "sampled_factored8" else NUM_ACTIONS
        self.m_cands = max(2, min(int(cfg.num_candidates), self.num_slots))
        self.num_simulations = max(self.m_cands, int(cfg.num_simulations))
        self.edge_steps = max(1, int(cfg.edge_steps))
        self.action_hold_steps = max(1, min(self.edge_steps, int(cfg.action_hold_steps)))
        self.max_batch_roots = max(1, int(cfg.max_batch_roots))

        # Size internal RocketSim v3 SimGroup to step all root candidates in parallel
        # and choose chunk_roots = min(max_batch_roots, max_sim_arenas // 2) for 100% Phase-3 utilization.
        max_sim = max(self.m_cands, int(cfg.max_sim_arenas))
        self.max_sim_arenas = max_sim
        self.chunk_roots = max(1, min(self.max_batch_roots, max(1, max_sim // 2)))
        self.n_sim_arenas = max(self.m_cands, min(max_sim, self.max_batch_roots * self.m_cands))
        threads = int(cfg.sim_threads) if cfg.sim_threads > 0 else max(1, os.cpu_count() or 4)
        self.sim_grp, self.sim_buf = make_sim_group(
            num_arenas=self.n_sim_arenas,
            team_size=self.team_size,
            base_seed=int(cfg.seed) + 77000,
            num_threads=min(self.n_sim_arenas, threads),
            tick_skip=int(cfg.tick_skip),
            action_delay=min(int(cfg.tick_skip) - 1, 7),
            no_touch_seconds=0.0,
            max_episode_seconds=0.0,
            collision_meshes_dir=Path(cfg.repo_root) / "assets",
            pin_memory=(self.device.type == "cuda"),
            reward_cfg=_make_pure_sparse_reward_cfg(),
            use_direct_controls=True,
        )
        self.sim_grp.reset_all()
        self._table90_t = torch.from_numpy(ACTION_TABLE_90.astype(np.float32))
        self._rng = np.random.default_rng(int(cfg.seed) + 991)
        self._torch_gen = torch.Generator(device=self.device)
        self._torch_gen.manual_seed(int(cfg.seed) + 1337)
        self._cpu_gen = torch.Generator()
        self._cpu_gen.manual_seed(int(cfg.seed) + 2718)
        if cfg.compile_cuda and self.device.type == "cuda" and hasattr(torch, "compile"):
            self._actor_fn = torch.compile(self.model.actor_logits)
        else:
            self._actor_fn = self.model.actor_logits

    def close(self) -> None:
        """Release internal RocketSim SimGroup worker threads and pinned buffers cleanly."""
        sim_grp = getattr(self, "sim_grp", None)
        if sim_grp is not None:
            try:
                sim_grp.sync()
            except Exception:
                pass
        del sim_grp
        self.sim_grp = None  # type: ignore[assignment]
        self.sim_buf = None  # type: ignore[assignment]

    def __enter__(self) -> "MuZeroSearchFrontend":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def seconds_per_edge(self) -> float:
        return float(self.edge_steps * int(self.cfg.tick_skip)) / 120.0

    @torch.no_grad()
    def _eval_policy_and_value_full(
        self,
        ent: torch.Tensor,
        em: torch.Tensor,
        am: torch.Tensor,
        *,
        return_root_extras: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Evaluate candidate controls [B, K, 8], log-priors [B, K], legal_mask [B, K], and V(s) [B].

        BF16 autocast is restricted strictly to CUDA actor forward passes when `use_bf16=True`;
        critic evaluation and candidate/prior math always execute in FP32.
        """
        e_dev = ent.to(device=self.device, dtype=torch.float32, non_blocking=True)
        m_dev = em.to(device=self.device, non_blocking=True)
        a_dev = am.to(device=self.device, non_blocking=True)

        if self._use_bf16:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                logits = self._actor_fn(e_dev, m_dev, a_dev)
            logits = logits.float()
        else:
            logits = self._actor_fn(e_dev, m_dev, a_dev).float()

        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            if isinstance(self.critic, HLGaussCritic):
                v = self.critic.predict_value(e_dev, m_dev).float().clamp(-1.0, 1.0).cpu()
            else:
                v, _ = self.critic.critic_values(e_dev, m_dev)
                v = v.float().clamp(-1.0, 1.0).cpu()

        if self.action_mode == "sampled_factored8":
            act_m = factored_active_axis_mask(e_dev, a_dev)
            bins, ctrls, log_priors, valid = _propose_factored8_candidates_with_bins(
                logits,
                act_m,
                num_candidates=self.m_cands,
                proposal_temp=float(self.cfg.proposal_temp),
                rng_gen=self._torch_gen,
            )
            if return_root_extras:
                return ctrls, log_priors, valid, v, logits.cpu(), act_m.cpu(), bins
            return ctrls, log_priors, valid, v, None, None, None

        # action90 mode
        if self.is_factored:
            act_m = factored_active_axis_mask(e_dev, a_dev)
            z90 = factored29_logits_to_action90_logits(logits, a_dev, active_mask8=act_m).cpu()
        else:
            z90 = logits.cpu()
        legal = a_dev.bool().cpu() & (z90 > -1e8)
        any_leg = legal.any(dim=-1, keepdim=True)
        legal = torch.where(any_leg, legal, torch.ones_like(legal))
        z90_masked = z90.masked_fill(~legal, NEG_INF_MASK_VALUE)
        lp90 = F.log_softmax(z90_masked, dim=-1).masked_fill(~legal, NEG_INF_MASK_VALUE)
        ctrls90 = self._table90_t.unsqueeze(0).expand(ent.shape[0], NUM_ACTIONS, 8)
        return ctrls90, lp90, legal, v, None, None, None

    @torch.no_grad()
    def _eval_policy_and_value(
        self,
        ent: torch.Tensor,
        em: torch.Tensor,
        am: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate candidate controls [B, K, 8], log-priors [B, K], legal_mask [B, K], and V(s) [B] in fp32."""
        ctrls, log_priors, valid, v, _, _, _ = self._eval_policy_and_value_full(
            ent, em, am, return_root_extras=False
        )
        return ctrls, log_priors, valid, v

    @torch.no_grad()
    def _act_model_controls(
        self,
        model: ActorCriticEntityTx,
        ent: torch.Tensor,
        em: torch.Tensor,
        am: torch.Tensor,
        *,
        temperature: float = 0.0,
    ) -> np.ndarray:
        e_dev = ent if ent.device == self.device else ent.to(device=self.device, dtype=torch.float32, non_blocking=True)
        m_dev = em if em.device == self.device else em.to(device=self.device, non_blocking=True)
        a_dev = am if am.device == self.device else am.to(device=self.device, non_blocking=True)
        fn = self._actor_fn if model is self.model else model.actor_logits
        if self._use_bf16:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                lf = fn(e_dev, m_dev, a_dev)
            lf = lf.float()
        else:
            lf = fn(e_dev, m_dev, a_dev).float()
        if getattr(model, "is_factored", True):
            if temperature <= 0.0:
                _, ctrls = greedy_factored_controls(lf)
                return ctrls.cpu().numpy().astype(np.float32)
            bins = []
            for k in range(8):
                s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
                probs = F.softmax(lf[:, s:e] / float(temperature), dim=-1)
                bins.append(torch.multinomial(probs, num_samples=1, generator=self._torch_gen).squeeze(-1))
            return factored_bins_to_controls(torch.stack(bins, dim=-1)).cpu().numpy().astype(np.float32)

        if temperature <= 0.0:
            idxs = lf.argmax(dim=-1).cpu().numpy().astype(np.int32)
        else:
            probs = F.softmax(lf / float(temperature), dim=-1)
            idxs = torch.multinomial(probs, num_samples=1, generator=self._torch_gen).squeeze(-1).cpu().numpy().astype(np.int32)
        return ACTION_TABLE_90[idxs].copy()

    def _rank_and_halve_root(
        self,
        root: _FrontendNode,
        active_slots: list[int],
        gumbel_noise: torch.Tensor,
    ) -> list[int]:
        """Exact Danihelka et al. (2022) Alg. 2 Sequential Halving: g(a) + logits(a) + sigma(q_hat(a))."""
        k = len(active_slots)
        if k <= 1:
            return active_slots
        assert root.prior_logits is not None and root.legal_mask is not None
        idx = torch.tensor(active_slots, dtype=torch.long)
        max_visit = float(root.visit_counts.max().item())
        q_act = torch.where(
            root.visit_counts[idx] > 0.0,
            root.q_values[idx],
            torch.full((k,), root.value, dtype=torch.float32),
        )
        if self.cfg.rescale_values:
            vis_m = (root.visit_counts > 0.0) & root.legal_mask
            if bool(vis_m.any()):
                vq = root.q_values[vis_m]
                lo = min(float(vq.min().item()), root.value)
                hi = max(float(vq.max().item()), root.value)
            else:
                lo = hi = root.value
            span = hi - lo
            q_for_sigma = (q_act - lo) / span if span > 1e-8 else torch.zeros_like(q_act)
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
        return [active_slots[i] for i in order[:next_k]]

    @torch.no_grad()
    def _expand_tasks(
        self,
        tasks: list[_ExpandTask],
        root_opp_pert: np.ndarray,
        root_max_depths: list[int],
    ) -> int:
        """Expand a wave of disjoint unexpanded `(parent, slot)` edges in batched RocketSim + GPU calls."""
        if not tasks:
            return 0
        gamma = float(self.cfg.search_gamma)
        p_per = self.p_per_arena
        n_cap = self.n_sim_arenas
        terminal_hits = 0

        for start in range(0, len(tasks), n_cap):
            batch = tasks[start : start + n_cap]
            n_real = len(batch)

            snaps: list[ArenaSnapshot] = []
            ego_lps = np.zeros(n_cap, dtype=np.int64)
            opp_pert = np.zeros(n_cap, dtype=bool)
            cand_ctrls = np.zeros((n_cap, 8), dtype=np.float32)

            for i in range(n_cap):
                t = batch[i] if i < n_real else batch[0]
                assert t.parent.snapshot is not None and t.parent.cand_controls is not None
                snaps.append(t.parent.snapshot)
                ego_lps[i] = t.parent.ego_lp
                opp_pert[i] = root_opp_pert[t.root_idx]
                cand_ctrls[i] = t.parent.cand_controls[t.slot_idx].numpy()

            self.sim_grp.restore_snapshots(snaps)

            edge_done = np.zeros(n_real, dtype=bool)
            edge_reward = np.zeros(n_real, dtype=np.float32)
            edge_discount = np.full(n_real, gamma ** self.edge_steps, dtype=np.float32)

            # Precompute flat ego-team vs opponent-team slot partitions for active arenas only (0..n_real-1)
            active_p = n_real * p_per
            ego_team_slots: list[int] = []
            opp_det_slots: list[int] = []
            opp_pert_slots: list[int] = []
            for a in range(n_real):
                ego_is_blue = int(ego_lps[a]) < self.team_size
                base = a * p_per
                for lp in range(p_per):
                    is_opp = (lp >= self.team_size) if ego_is_blue else (lp < self.team_size)
                    if is_opp:
                        if opp_pert[a]:
                            opp_pert_slots.append(base + lp)
                        else:
                            opp_det_slots.append(base + lp)
                    else:
                        ego_team_slots.append(base + lp)

            ego_t_idx = torch.tensor(ego_team_slots, dtype=torch.long, device=self.device) if ego_team_slots else None
            opp_d_idx = torch.tensor(opp_det_slots, dtype=torch.long, device=self.device) if opp_det_slots else None
            opp_p_idx = torch.tensor(opp_pert_slots, dtype=torch.long, device=self.device) if opp_pert_slots else None

            for sub_step in range(self.edge_steps):
                # Copy only active arenas directly from pinned CPU buffer -> GPU (eliminates expensive CPU .clone())
                ent_dev = self.sim_buf.entities[:active_p].to(device=self.device, dtype=torch.float32, non_blocking=False)
                em_dev = self.sim_buf.entity_mask[:active_p].to(device=self.device, non_blocking=False)
                am_dev = self.sim_buf.action_mask[:active_p].to(device=self.device, non_blocking=False)

                # Overlap 7-tick Bullet physics with GPU neural inference!
                self.sim_grp.step_first_half_async()

                ctrls = np.zeros((n_cap * p_per, 8), dtype=np.float32)

                # If self.opp_model is self.model and no perturbation and all sub_steps need model,
                # batch active ego + opp in ONE single GPU forward pass!
                need_ego_nn = (sub_step >= self.action_hold_steps) or (self.team_size > 1)
                if (
                    self.opp_model is self.model
                    and float(self.cfg.ego_rollout_temp) <= 0.0
                    and opp_p_idx is None
                    and need_ego_nn
                ):
                    ctrls[:active_p] = self._act_model_controls(self.model, ent_dev, em_dev, am_dev, temperature=0.0)
                else:
                    if need_ego_nn and ego_t_idx is not None:
                        ctrls[ego_team_slots] = self._act_model_controls(
                            self.model,
                            ent_dev.index_select(0, ego_t_idx),
                            em_dev.index_select(0, ego_t_idx),
                            am_dev.index_select(0, ego_t_idx),
                            temperature=float(self.cfg.ego_rollout_temp),
                        )
                    if opp_d_idx is not None:
                        ctrls[opp_det_slots] = self._act_model_controls(
                            self.opp_model,
                            ent_dev.index_select(0, opp_d_idx),
                            em_dev.index_select(0, opp_d_idx),
                            am_dev.index_select(0, opp_d_idx),
                            temperature=0.0,
                        )
                    if opp_p_idx is not None:
                        ctrls[opp_pert_slots] = self._act_model_controls(
                            self.opp_model,
                            ent_dev.index_select(0, opp_p_idx),
                            em_dev.index_select(0, opp_p_idx),
                            am_dev.index_select(0, opp_p_idx),
                            temperature=float(self.cfg.opp_perturb_temp),
                        )

                if sub_step < self.action_hold_steps:
                    for a in range(n_real):
                        ctrls[a * p_per + int(ego_lps[a])] = cand_ctrls[a]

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
                            terminal_hits += 1

            alive_idx = np.nonzero(~edge_done)[0]
            alive_snaps: dict[int, ArenaSnapshot] = {}
            alive_ctrls: dict[int, torch.Tensor] = {}
            alive_priors: dict[int, torch.Tensor] = {}
            alive_legals: dict[int, torch.Tensor] = {}
            alive_vals: dict[int, float] = {}

            if alive_idx.size > 0:
                for ai in alive_idx:
                    idx_a = int(ai)
                    alive_snaps[idx_a] = self.sim_grp.capture_snapshot(idx_a)
                ego_flat = torch.tensor(
                    [int(ai) * p_per + int(ego_lps[int(ai)]) for ai in alive_idx], dtype=torch.long
                )
                c_l, p_l, leg_l, v_l = self._eval_policy_and_value(
                    self.sim_buf.entities[ego_flat],
                    self.sim_buf.entity_mask[ego_flat],
                    self.sim_buf.action_mask[ego_flat],
                )
                for pos, ai in enumerate(alive_idx):
                    idx_a = int(ai)
                    alive_ctrls[idx_a] = c_l[pos]
                    alive_priors[idx_a] = p_l[pos]
                    alive_legals[idx_a] = leg_l[pos]
                    alive_vals[idx_a] = float(v_l[pos].item())

            for i, task in enumerate(batch):
                child_depth = task.parent.depth + 1
                is_term = bool(edge_done[i])
                child = _FrontendNode(
                    snapshot=None if is_term else alive_snaps[i],
                    ego_lp=task.parent.ego_lp,
                    depth=child_depth,
                    is_terminal=is_term,
                    cand_controls=None if is_term else alive_ctrls[i],
                    prior_logits=None if is_term else alive_priors[i],
                    legal_mask=None if is_term else alive_legals[i],
                    value=0.0 if is_term else alive_vals[i],
                    num_slots=self.num_slots,
                )
                task.parent.children[task.slot_idx] = child
                task.parent.edge_rewards[task.slot_idx] = float(edge_reward[i])
                task.parent.edge_discounts[task.slot_idx] = float(edge_discount[i])
                if child_depth > root_max_depths[task.root_idx]:
                    root_max_depths[task.root_idx] = child_depth
                _backprop(task.path, 0.0 if is_term else child.value)

        return terminal_hits

    @torch.no_grad()
    def _run_wave(
        self,
        roots: list[_FrontendNode],
        wave_pairs: list[tuple[int, int]],
        root_opp_pert: np.ndarray,
        root_max_depths: list[int],
    ) -> tuple[int, int]:
        """Run one disjoint simulation wave in depth-lockstep with exact Danihelka Section 4 interior selection."""
        tasks: list[_ExpandTask] = []
        frontier: list[tuple[int, _FrontendNode, list[tuple[_FrontendNode, int]]]] = []
        interior_visits = 0

        for r_idx, slot_root in wave_pairs:
            root = roots[r_idx]
            path = [(root, slot_root)]
            child = root.children.get(slot_root)
            if child is None:
                tasks.append(_ExpandTask(root_idx=r_idx, parent=root, slot_idx=slot_root, path=path))
            elif child.is_terminal:
                _backprop(path, 0.0)
            else:
                frontier.append((r_idx, child, path))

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
            scores = (pi_imp - f_visits / (1.0 + sum_n)).masked_fill(~f_legals, -1e9)
            chosen_slots = scores.argmax(dim=-1).tolist()

            next_frontier: list[tuple[int, _FrontendNode, list[tuple[_FrontendNode, int]]]] = []
            for (r_idx, node, path), s_id in zip(frontier, chosen_slots):
                slot_i = int(s_id)
                new_path = path + [(node, slot_i)]
                child = node.children.get(slot_i)
                if child is None:
                    tasks.append(_ExpandTask(root_idx=r_idx, parent=node, slot_idx=slot_i, path=new_path))
                elif child.is_terminal:
                    _backprop(new_path, 0.0)
                else:
                    next_frontier.append((r_idx, child, new_path))
            frontier = next_frontier

        term_hits = self._expand_tasks(tasks, root_opp_pert, root_max_depths)
        return interior_visits, term_hits

    @torch.no_grad()
    def _search_chunk(
        self,
        snapshots: list[ArenaSnapshot],
        ego_lps: list[int],
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        need_root_extras: bool = False,
    ) -> _SearchChunkResult:
        """Run batched Gumbel Sequential Halving + interior MCTS on one chunk of roots."""
        if self.sim_grp is None or self.sim_buf is None:
            raise RuntimeError("MuZeroSearchFrontend has been closed")

        r_cnt = len(snapshots)
        (
            b_ctrls,
            b_prior,
            b_legal,
            b_rv,
            b_logits29,
            b_act_m,
            b_bins8,
        ) = self._eval_policy_and_value_full(
            entities,
            entity_mask,
            action_mask,
            return_root_extras=need_root_extras,
        )

        # Sample Gumbel(0, 1) noise for root Sequential Halving (isolated CPU generator)
        u = torch.empty_like(b_prior).uniform_(1e-6, 1.0 - 1e-6, generator=self._cpu_gen)
        gumbel_noise = -torch.log(-torch.log(u))

        roots: list[_FrontendNode] = []
        active_slots: list[list[int]] = []
        schedules: list[list[tuple[int, int, int]]] = []

        for r in range(r_cnt):
            roots.append(
                _FrontendNode(
                    snapshot=snapshots[r],
                    ego_lp=int(ego_lps[r]),
                    depth=0,
                    is_terminal=False,
                    cand_controls=b_ctrls[r],
                    prior_logits=b_prior[r],
                    legal_mask=b_legal[r],
                    value=float(b_rv[r].item()),
                    num_slots=self.num_slots,
                )
            )
            if self.action_mode == "sampled_factored8":
                # All valid sampled candidates (already <= m_cands, slot 0 = base greedy)
                c_list = torch.nonzero(b_legal[r], as_tuple=False).squeeze(-1).tolist()
            else:
                # Gumbel-Top-m over legal Action90 actions
                g_keys = (b_prior[r] + gumbel_noise[r]).masked_fill(~b_legal[r], -1e9)
                k_take = min(self.m_cands, int(b_legal[r].sum().item()))
                c_list = torch.topk(g_keys, k=max(1, k_take)).indices.tolist()
            c_list = [int(a) for a in c_list][: self.num_simulations]
            if not c_list:
                c_list = [0]
            active_slots.append(c_list)
            schedules.append(_sequential_halving_schedule(len(c_list), self.num_simulations))

        root_opp_pert = self._rng.random(r_cnt) < float(self.cfg.opp_perturb_frac)
        chunk_depths = [0] * r_cnt
        total_interior = 0
        total_term_hits = 0

        max_phases = max((len(sc) for sc in schedules), default=0)
        for phase_idx in range(max_phases):
            max_rounds = 0
            for sc in schedules:
                if phase_idx < len(sc):
                    _, n_full, extra_top = sc[phase_idx]
                    max_rounds = max(max_rounds, n_full + (1 if extra_top > 0 else 0))
            for round_i in range(max_rounds):
                wave_pairs: list[tuple[int, int]] = []
                for r in range(r_cnt):
                    sc = schedules[r]
                    if phase_idx >= len(sc):
                        continue
                    _, n_full, extra_top = sc[phase_idx]
                    if round_i < n_full:
                        for s_id in active_slots[r]:
                            wave_pairs.append((r, s_id))
                    elif round_i == n_full and extra_top > 0:
                        for s_id in active_slots[r][:extra_top]:
                            wave_pairs.append((r, s_id))
                if wave_pairs:
                    iv, th = self._run_wave(roots, wave_pairs, root_opp_pert, chunk_depths)
                    total_interior += iv
                    total_term_hits += th

            for r in range(r_cnt):
                if phase_idx < len(schedules[r]) - 1 and len(active_slots[r]) > 1:
                    active_slots[r] = self._rank_and_halve_root(roots[r], active_slots[r], gumbel_noise[r])

        chunk_N = torch.stack([rt.visit_counts for rt in roots], dim=0)
        chunk_Q = torch.stack([rt.q_values for rt in roots], dim=0)
        return _SearchChunkResult(
            cand_controls=b_ctrls,
            prior_lp=b_prior,
            legal_mask=b_legal,
            root_v=b_rv,
            visit_counts=chunk_N,
            q_values=chunk_Q,
            active_slots=active_slots,
            max_depths=chunk_depths,
            interior_visits=total_interior,
            terminal_hits=total_term_hits,
            prior_logits29=b_logits29,
            active_mask8=b_act_m,
            cand_bins8=b_bins8,
        )

    @torch.no_grad()
    def act_batch(
        self,
        snapshots: list[ArenaSnapshot],
        ego_lps: list[int],
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Run batched Gumbel / Sampled MuZero search and return chosen controls [B, 8] + diagnostics."""
        t0 = time.perf_counter()
        n_total = len(snapshots)
        if n_total == 0:
            return torch.empty((0, 8), dtype=torch.float32), {}

        out_ctrls = torch.empty((n_total, 8), dtype=torch.float32)
        all_max_depths: list[int] = []
        total_overrides = 0
        total_interior = 0
        total_term_hits = 0
        q_gain_sum = 0.0

        chunk = self.chunk_roots
        for c_start in range(0, n_total, chunk):
            c_end = min(c_start + chunk, n_total)
            r_cnt = c_end - c_start

            res = self._search_chunk(
                snapshots[c_start:c_end],
                ego_lps[c_start:c_end],
                entities[c_start:c_end],
                entity_mask[c_start:c_end],
                action_mask[c_start:c_end],
                need_root_extras=False,
            )
            all_max_depths.extend(res.max_depths)
            total_interior += res.interior_visits
            total_term_hits += res.terminal_hits

            # Final root action selection using exact Completed-Q improved policy (Danihelka et al. 2022)
            pi_imp, b_stats = build_completed_q_target(
                res.prior_lp,
                res.legal_mask,
                res.visit_counts,
                res.q_values,
                res.root_v,
                c_visit=float(self.cfg.c_visit),
                c_scale=float(self.cfg.c_scale),
                rescale_values=bool(self.cfg.rescale_values),
            )
            q_gain_sum += float(b_stats.get("expected_q_gain", 0.0)) * float(r_cnt)

            if self.action_mode == "sampled_factored8":
                base_greedy_slot = torch.zeros((r_cnt,), dtype=torch.long)
            else:
                base_greedy_slot = res.prior_lp.argmax(dim=-1)

            if self.cfg.greedy_root_selection:
                chosen = pi_imp.argmax(dim=-1)
            else:
                # Winner of Gumbel Sequential Halving (Alg. 1)
                chosen = torch.tensor([res.active_slots[r][0] for r in range(r_cnt)], dtype=torch.long)

            for r in range(r_cnt):
                ch_s = int(chosen[r].item())
                out_ctrls[c_start + r] = res.cand_controls[r, ch_s]
                if ch_s != int(base_greedy_slot[r].item()):
                    total_overrides += 1

        wall_ms = (time.perf_counter() - t0) * 1000.0
        mean_depth = float(np.mean(all_max_depths)) if all_max_depths else 0.0
        max_depth = float(max(all_max_depths)) if all_max_depths else 0.0
        return out_ctrls, {
            "roots": float(n_total),
            "override_rate": float(total_overrides) / max(n_total, 1),
            "expected_q_gain": q_gain_sum / max(n_total, 1),
            "mean_tree_depth": mean_depth,
            "max_tree_depth": max_depth,
            "mean_lookahead_s": mean_depth * self.seconds_per_edge,
            "max_lookahead_s": max_depth * self.seconds_per_edge,
            "interior_visits_per_root": float(total_interior) / max(n_total, 1),
            "terminal_hits": float(total_term_hits),
            "wall_ms": wall_ms,
        }

    @torch.no_grad()
    def solve_batch(
        self,
        snapshots: list[ArenaSnapshot],
        ego_lps: list[int],
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        """Run batched Gumbel / Sampled MuZero search and return exact improved policy targets.

        Returns (all CPU float32 tensors):
            target_probs: [B, 29] in `sampled_factored8` (exact prior-completed full-space
                          Danihelka marginals via `project_sampled_factored8_to_marginals29`),
                          or [B, 90] in `action90` (via `build_completed_q_target`).
            q_gain:       [B] exact Theorem 1 full-space Completed-Q gain >= 0.
            root_v:       [B] root value estimate v_pi(s).
            v_mix:        [B] exact Danihelka Eq. 33 mixed value.
            stats:        dict[str, float] of search & projection diagnostics.
        """
        t0 = time.perf_counter()
        n_total = len(snapshots)
        target_dim = FACTORED_TOTAL_LOGITS if self.action_mode == "sampled_factored8" else NUM_ACTIONS
        if n_total == 0:
            empty_p = torch.empty((0, target_dim), dtype=torch.float32)
            empty_1d = torch.empty((0,), dtype=torch.float32)
            return empty_p, empty_1d, empty_1d.clone(), empty_1d.clone(), {}

        out_probs = torch.empty((n_total, target_dim), dtype=torch.float32)
        out_q_gain = torch.empty((n_total,), dtype=torch.float32)
        out_root_v = torch.empty((n_total,), dtype=torch.float32)
        out_v_mix = torch.empty((n_total,), dtype=torch.float32)

        all_max_depths: list[int] = []
        total_interior = 0
        total_term_hits = 0
        z_m_sum = 0.0
        max_visit_sum = 0.0
        kl_prior_sum = 0.0
        override_sum = 0.0

        chunk = self.chunk_roots
        for c_start in range(0, n_total, chunk):
            c_end = min(c_start + chunk, n_total)
            r_cnt = c_end - c_start

            res = self._search_chunk(
                snapshots[c_start:c_end],
                ego_lps[c_start:c_end],
                entities[c_start:c_end],
                entity_mask[c_start:c_end],
                action_mask[c_start:c_end],
                need_root_extras=(self.action_mode == "sampled_factored8"),
            )
            all_max_depths.extend(res.max_depths)
            total_interior += res.interior_visits
            total_term_hits += res.terminal_hits

            if self.action_mode == "sampled_factored8":
                assert res.prior_logits29 is not None
                assert res.active_mask8 is not None
                assert res.cand_bins8 is not None
                chunk_probs, chunk_q_gain, chunk_v_mix, p_stats = project_sampled_factored8_to_marginals29(
                    res.prior_logits29,
                    res.active_mask8,
                    res.cand_bins8,
                    res.prior_lp,
                    res.legal_mask,
                    res.visit_counts,
                    res.q_values,
                    res.root_v,
                    c_visit=float(self.cfg.c_visit),
                    c_scale=float(self.cfg.c_scale),
                    rescale_values=bool(self.cfg.rescale_values),
                )
                z_m_sum += float(p_stats["mean_z_m"]) * float(r_cnt)
                max_visit_sum += float(p_stats["mean_max_visit"]) * float(r_cnt)
                kl_prior_sum += float(p_stats["mean_kl_to_prior"]) * float(r_cnt)
                override_sum += float(p_stats["override_rate"]) * float(r_cnt)
            else:
                chunk_probs, b_stats = build_completed_q_target(
                    res.prior_lp,
                    res.legal_mask,
                    res.visit_counts,
                    res.q_values,
                    res.root_v,
                    c_visit=float(self.cfg.c_visit),
                    c_scale=float(self.cfg.c_scale),
                    rescale_values=bool(self.cfg.rescale_values),
                )
                chunk_q_gain, chunk_v_mix, chunk_kl = _action90_per_sample_diagnostics(
                    res.prior_lp,
                    res.legal_mask,
                    res.visit_counts,
                    res.q_values,
                    res.root_v,
                    chunk_probs,
                )
                z_m_sum += 1.0 * float(r_cnt)
                max_visit_sum += float(b_stats.get("mean_max_visit", 0.0)) * float(r_cnt)
                kl_prior_sum += float(chunk_kl.sum().item())
                override_sum += float(b_stats.get("override_rate", 0.0)) * float(r_cnt)

            out_probs[c_start:c_end] = chunk_probs.cpu().float()
            out_q_gain[c_start:c_end] = chunk_q_gain.cpu().float()
            out_root_v[c_start:c_end] = res.root_v.cpu().float()
            out_v_mix[c_start:c_end] = chunk_v_mix.cpu().float()

        wall_ms = (time.perf_counter() - t0) * 1000.0
        mean_depth = float(np.mean(all_max_depths)) if all_max_depths else 0.0
        max_depth = float(max(all_max_depths)) if all_max_depths else 0.0
        mean_q_gain = float(out_q_gain.mean().item())
        return out_probs, out_q_gain, out_root_v, out_v_mix, {
            "roots": float(n_total),
            "mean_q_gain": mean_q_gain,
            "expected_q_gain": mean_q_gain,
            "v_mix_mean": float(out_v_mix.mean().item()),
            "root_v_mean": float(out_root_v.mean().item()),
            "mean_z_m": z_m_sum / max(n_total, 1),
            "mean_max_visit": max_visit_sum / max(n_total, 1),
            "mean_kl_to_prior": kl_prior_sum / max(n_total, 1),
            "override_rate": override_sum / max(n_total, 1),
            "mean_tree_depth": mean_depth,
            "max_tree_depth": max_depth,
            "mean_lookahead_s": mean_depth * self.seconds_per_edge,
            "max_lookahead_s": max_depth * self.seconds_per_edge,
            "interior_visits_per_root": float(total_interior) / max(n_total, 1),
            "terminal_hits": float(total_term_hits),
            "wall_ms": wall_ms,
            "roots_per_sec": float(n_total) / max(wall_ms / 1000.0, 1e-6),
        }
