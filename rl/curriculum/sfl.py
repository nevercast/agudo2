"""Sampling for Learnability (SFL v2) Curriculum Manager (Rutherford et al., ICLR 2025).

Upgraded for multi-mode two-player zero-sum Rocket League:
  1. Maintains a multi-bucket archive of validated `ArenaSnapshot` banks per mode with
     explicit per-bucket weights or an automatic synthetic-drill cap (`max_drill_fraction <= 0.18`,
     preserving `>= 82%` real SSL multi-mode snapshots across 1v1/2v2/3v3).
  2. Uses exact wave-synchronous `SimGroup.restore_snapshots()` so every candidate snapshot
     receives **exact fixed `N = rollouts_per_candidate` (default 4) rollouts** at fixed
     canonical orientation — eliminating Poisson `N_k ∈ {0,1}` dropoff, `ddof=1` small-`N`
     winner's-curse inflation, and short-episode survivorship bias.
  3. Probes Main (`team 0`, Blue) against **strong Zoo opponents (`T = 0.15`, Orange)**
     instead of `T = 1.0` mirror self-play, preventing passive kickoff / mirror stalemate
     blind spots.
  4. Computes orientation-fixed (non-sign-flipped) unbiased variance `L(s_k) = Var(r_main)`
     over `r_main ∈ {-1, 0, +1}`:
       - Inevitable empty-net goal `[+1,+1,+1,+1]` -> `L = 0.0` (filtered out)
       - Impossible 0%-WR opponent `[-1,-1,-1,-1]` -> `L = 0.0` (filtered out — NEVER sign-flipped!)
       - Dead timeouts `[0, 0, 0, 0]`              -> `L = 0.0` (filtered out)
       - Unilateral skill drill `[+1,+1,0,0]`      -> `L = 0.333` (exact p(1-p) SFL reduction)
       - Contested 50/50 `[+1,+1,-1,-1]`           -> `L = 1.333` (maximum learnability)
  5. Builds an active snapshot pool of `(1 - explore_floor)` learnability-weighted top-K
     snapshots (`top_k = 256+` to prevent over-cloning) + `explore_floor` bucket-weighted
     exploration states, and atomically swaps it into the live `SimGroup` via `push_snapshots()`.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rl.curriculum.dataset import load_snapshot_bank
from rl.models import (
    ActorCriticEntityTx,
    factored_active_axis_mask,
    greedy_factored_controls,
    sample_factored_gumbel_max,
    sample_masked_gumbel_max,
)
from rl.models.entity_tx import NUM_DYNAMIC_TOKENS, PAD_FEATURE_DIM
from sim_core import (
    TERMINAL_NORMAL,
    ArenaSnapshot,
    make_sim_group,
    snapshot_summary,
)


def compute_zero_sum_learnability(outcomes_main: list[float]) -> float:
    """Unbiased sample variance of Main's fixed-orientation sparse outcomes `r_main ∈ {-1, 0, +1}`.

    Properties (strictly valid for BOTH mirror and non-mirror Zoo opponent probing):
      - Dead timeouts `[0, 0, 0, 0]`          -> `0.0`
      - Inevitable free goal `[+1,+1,+1,+1]`  -> `0.0`
      - Impossible 0%-WR loss `[-1,-1,-1,-1]` -> `0.0`
      - Unilateral drill `[+1,+1,0,0]`        -> `0.3333`
      - Contested 50/50 `[+1,+1,-1,-1]`       -> `1.3333`
    """
    n = len(outcomes_main)
    if n < 2:
        return 0.0
    arr = np.asarray(outcomes_main, dtype=np.float64)
    return float(np.var(arr, ddof=1))


def compute_orientation_conditioned_learnability(
    outcomes_unswapped: list[float],
    outcomes_swapped: list[float],
) -> float:
    """Orientation-conditioned variance `mean(Var(r_main | sw=False), Var(r_main | sw=True))`.

    NEVER applies mirror sign-flip `-r` across orientations, so an impossible opponent that
    beats Main 100% of the time in both orientations (`[-1,-1]` and `[-1,-1]`) scores `0.0`
    rather than being falsely turned into `[-1,-1,+1,+1] -> 1.333`.
    """
    vars_list: list[float] = []
    if len(outcomes_unswapped) >= 2:
        vars_list.append(compute_zero_sum_learnability(outcomes_unswapped))
    if len(outcomes_swapped) >= 2:
        vars_list.append(compute_zero_sum_learnability(outcomes_swapped))
    if not vars_list:
        return 0.0
    return float(np.mean(vars_list))


def _resolve_bucket_weights(
    buckets: list[BucketSpec],
    *,
    explicit_weights: list[float] | None,
    max_drill_fraction: float,
) -> np.ndarray:
    """Compute normalized per-bucket sampling weights enforcing synthetic-drill cap `<= max_drill_fraction`."""
    k = len(buckets)
    if k == 0:
        return np.zeros((0,), dtype=np.float64)
    if explicit_weights is not None:
        if len(explicit_weights) != k:
            raise ValueError(
                f"Explicit bucket weights length ({len(explicit_weights)}) != num buckets ({k})"
            )
        w = np.asarray(explicit_weights, dtype=np.float64)
        if np.any(w < 0.0) or float(w.sum()) <= 0.0:
            raise ValueError(f"Explicit bucket weights must be non-negative with positive sum, got {w}")
        return w / float(w.sum())

    drill_idxs = [i for i, b in enumerate(buckets) if b.is_drill]
    ssl_idxs = [i for i, b in enumerate(buckets) if not b.is_drill]
    if drill_idxs and ssl_idxs:
        cap = max(0.0, min(1.0, float(max_drill_fraction)))
        total_drill_w = min(cap, len(drill_idxs) / float(k))
        total_ssl_w = 1.0 - total_drill_w
        w = np.zeros((k,), dtype=np.float64)
        for i in ssl_idxs:
            w[i] = total_ssl_w / float(len(ssl_idxs))
        for i in drill_idxs:
            w[i] = total_drill_w / float(len(drill_idxs))
        return w

    return np.full((k,), 1.0 / float(k), dtype=np.float64)


def _sample_actions_for_model(
    model: ActorCriticEntityTx,
    ents_full: torch.Tensor,
    emask8: torch.Tensor,
    amask: torch.Tensor,
    *,
    temperature: float,
    use_bf16: bool,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Run forward pass on `model` and return `(actions_i32_cpu, controls_f32_cpu)`."""
    trunk_dtype = next(model.actor_trunk.parameters()).dtype
    amp_enabled = bool(use_bf16 and device.type == "cuda" and trunk_dtype == torch.float32)
    dyn = ents_full[:, :NUM_DYNAMIC_TOKENS, :].to(dtype=trunk_dtype)
    pad = ents_full[:, NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM].to(dtype=trunk_dtype)

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        logits = model.actor_logits(dyn, emask8, amask, pads=pad)

    logits_f = logits.float()
    inv_temp = (1.0 / float(temperature)) if float(temperature) > 0.0 else 0.0
    if inv_temp > 0.0 and inv_temp != 1.0:
        scaled = torch.where(logits_f <= -1e8, logits_f, logits_f * inv_temp)
    else:
        scaled = logits_f

    if bool(model.is_factored):
        axis_mask = factored_active_axis_mask(dyn, amask)
        if inv_temp > 0.0:
            _, ctrls, _ = sample_factored_gumbel_max(scaled, axis_mask)
        else:
            _, ctrls = greedy_factored_controls(logits_f)
        return None, ctrls.cpu()

    if inv_temp > 0.0:
        acts, _ = sample_masked_gumbel_max(scaled)
    else:
        acts = logits_f.argmax(dim=-1)
    return acts.to(dtype=torch.int32).cpu(), None


@dataclass
class BucketSpec:
    name: str
    path: str
    snapshots: list[ArenaSnapshot]
    is_drill: bool = False


class SFLCurriculumManager:
    """Multi-mode, multi-bucket Sampling for Learnability (SFL v2) curriculum controller."""

    def __init__(
        self,
        *,
        group_team_sizes: list[int],
        group_orange_team_sizes: list[int] | None = None,
        group_bucket_paths: list[list[str]],
        group_bucket_weights: list[list[float]] | None = None,
        max_drill_fraction: float = 0.18,
        candidates_per_mode: int = 512,
        rollouts_per_candidate: int = 4,
        top_k_per_mode: int = 256,
        explore_floor: float = 0.20,
        active_pool_size: int = 2000,
        eval_max_seconds: float = 25.0,
        eval_temperature: float = 1.0,
        opponent_temperature: float = 0.15,
        tick_skip: int = 8,
        action_delay: int = 7,
        no_touch_seconds: float = 10.0,
        collision_meshes_dir: str | Path = "assets",
        seed: int = 20261211,
        max_ball_z: float | None = None,
    ) -> None:
        self.group_team_sizes = [int(ts) for ts in group_team_sizes]
        if group_orange_team_sizes is not None:
            if len(group_orange_team_sizes) != len(self.group_team_sizes):
                raise ValueError(
                    f"group_orange_team_sizes length ({len(group_orange_team_sizes)}) != "
                    f"group_team_sizes ({len(self.group_team_sizes)})"
                )
            self.group_orange_team_sizes = [int(ots) for ots in group_orange_team_sizes]
        else:
            self.group_orange_team_sizes = list(self.group_team_sizes)
        self.num_groups = len(self.group_team_sizes)
        self.max_drill_fraction = max(0.0, min(1.0, float(max_drill_fraction)))
        self.candidates_per_mode = max(4, int(candidates_per_mode))
        self.rollouts_per_candidate = max(2, int(rollouts_per_candidate))
        self.top_k_per_mode = max(2, min(int(top_k_per_mode), self.candidates_per_mode))
        self.explore_floor = max(0.0, min(1.0, float(explore_floor)))
        self.active_pool_size = max(16, int(active_pool_size))
        self.eval_max_seconds = max(2.0, float(eval_max_seconds))
        self.eval_temperature = max(0.0, float(eval_temperature))
        self.opponent_temperature = max(0.0, float(opponent_temperature))
        self.tick_skip = int(tick_skip)
        self.action_delay = int(action_delay)
        self.no_touch_seconds = float(no_touch_seconds)
        self.collision_meshes_dir = str(collision_meshes_dir)
        self.rng = np.random.default_rng(int(seed))
        self.refresh_count = 0

        if group_bucket_weights is not None and len(group_bucket_weights) != self.num_groups:
            raise ValueError(
                f"group_bucket_weights length ({len(group_bucket_weights)}) != num_groups ({self.num_groups})"
            )

        self.group_buckets: list[list[BucketSpec]] = []
        self.group_weights: list[np.ndarray] = []
        for g, paths in enumerate(group_bucket_paths):
            ts = self.group_team_sizes[g]
            ots = self.group_orange_team_sizes[g]
            buckets: list[BucketSpec] = []
            for p_str in paths:
                p = Path(p_str)
                if not p.is_file():
                    raise FileNotFoundError(f"SFL bucket file not found: {p}")
                snaps, meta = load_snapshot_bank(p)
                if max_ball_z is not None:
                    z_cap = float(max_ball_z)
                    snaps = [s for s in snaps if snapshot_summary(s)["ball_pos"][2] <= z_cap]
                valid = [
                    s for s in snaps
                    if int(s.num_blue) == ts and int(s.num_orange) == ots
                ]
                if not valid:
                    raise ValueError(f"SFL bucket {p} has 0 snapshots matching {ts}v{ots}")
                bname = str(meta.get("bucket") or p.stem)
                is_drill = bool(
                    meta.get("is_drill")
                    or p.stem.lower().startswith("drill_")
                    or bname.lower().startswith("drill_")
                )
                buckets.append(BucketSpec(name=bname, path=str(p), snapshots=valid, is_drill=is_drill))
            self.group_buckets.append(buckets)
            exp_w = group_bucket_weights[g] if group_bucket_weights is not None else None
            self.group_weights.append(
                _resolve_bucket_weights(
                    buckets,
                    explicit_weights=exp_w,
                    max_drill_fraction=self.max_drill_fraction,
                )
            )

        self.last_stats: dict[str, Any] = {}

    def _allocate_counts(self, group_idx: int, total: int) -> list[int]:
        """Deterministic largest-remainder count allocation matching `self.group_weights[group_idx]`."""
        w = self.group_weights[group_idx]
        k = len(w)
        if k == 0 or total <= 0:
            return [0] * k
        raw = w * float(total)
        counts = np.floor(raw).astype(np.int64)
        rem = int(total - int(counts.sum()))
        if rem > 0:
            order = np.argsort(-(raw - counts))
            for i in order[:rem]:
                counts[int(i)] += 1
        return [int(c) for c in counts]

    def build_uniform_static_pool(self, group_idx: int) -> list[ArenaSnapshot]:
        """Build a weighted static snapshot pool respecting `max_drill_fraction` (Control & iter-0)."""
        buckets = self.group_buckets[group_idx]
        if not buckets:
            return []
        counts = self._allocate_counts(group_idx, self.active_pool_size)
        pool: list[ArenaSnapshot] = []
        for b, take in zip(buckets, counts, strict=True):
            if take <= 0:
                continue
            n = len(b.snapshots)
            idxs = self.rng.choice(n, size=take, replace=(take > n))
            pool.extend(b.snapshots[int(i)] for i in idxs)
        return pool

    def _sample_stratified_candidates(
        self, group_idx: int
    ) -> tuple[list[ArenaSnapshot], list[str]]:
        """Draw `M` candidate snapshots stratified according to `self.group_weights[group_idx]`."""
        buckets = self.group_buckets[group_idx]
        counts = self._allocate_counts(group_idx, self.candidates_per_mode)
        snaps: list[ArenaSnapshot] = []
        names: list[str] = []
        for b, take in zip(buckets, counts, strict=True):
            if take <= 0:
                continue
            replace = take > len(b.snapshots)
            idxs = self.rng.choice(len(b.snapshots), size=take, replace=replace)
            for i in idxs:
                snaps.append(b.snapshots[int(i)])
                names.append(b.name)
        return snaps, names

    @torch.no_grad()
    def _rollout_score_group(
        self,
        group_idx: int,
        actor_model: ActorCriticEntityTx,
        device: torch.device,
        *,
        opponent_models: list[ActorCriticEntityTx] | None = None,
        use_bf16: bool = True,
        probe_threads: int = 4,
    ) -> tuple[list[ArenaSnapshot], list[str], list[float], dict[str, Any]]:
        """Score `M` stratified candidates with exact fixed `R` rollouts each via `restore_snapshots`.

        Main controls Blue (`team 0`), while active Zoo opponents (`T = opponent_temperature`)
        control Orange (`team 1`) when provided (falling back to Main mirror self-play if None).
        """
        ts = self.group_team_sizes[group_idx]
        ots = self.group_orange_team_sizes[group_idx]
        cands, cand_buckets = self._sample_stratified_candidates(group_idx)
        m = len(cands)
        r_per = self.rollouts_per_candidate
        p_per_arena = ts + ots
        is_factored = bool(actor_model.is_factored)

        # Pick wave arena count as an exact multiple of `r_per` for maximum GPU batch efficiency
        max_team = max(ts, ots)
        max_arenas_mode = 256 if max_team == 1 else (128 if max_team == 2 else 96)
        cands_per_wave = max(1, min(m, max_arenas_mode // r_per))
        n_arenas = cands_per_wave * r_per

        grp, buf = make_sim_group(
            num_arenas=n_arenas,
            team_size=ts,
            orange_team_size=ots,
            base_seed=int(self.rng.integers(1, 2**30)),
            num_threads=max(1, int(probe_threads)),
            tick_skip=self.tick_skip,
            action_delay=self.action_delay,
            no_touch_seconds=self.no_touch_seconds,
            max_episode_seconds=self.eval_max_seconds,
            collision_meshes_dir=self.collision_meshes_dir,
            pin_memory=False,
            use_direct_controls=is_factored,
            subgame_max_episode_seconds=self.eval_max_seconds,
        )

        # Precompute Blue (Main) and Orange (Opponent) flat player index tensors for this wave size
        arena_offsets = torch.arange(n_arenas, dtype=torch.long) * p_per_arena
        blue_idx_cpu = (arena_offsets[:, None] + torch.arange(ts, dtype=torch.long)[None, :]).reshape(-1)
        orange_idx_cpu = (
            arena_offsets[:, None] + torch.arange(ts, p_per_arena, dtype=torch.long)[None, :]
        ).reshape(-1)
        blue_idx_dev = blue_idx_cpu.to(device=device)
        orange_idx_dev = orange_idx_cpu.to(device=device)

        opps = list(opponent_models) if opponent_models else []
        using_zoo_opp = len(opps) > 0
        max_steps_per_wave = int(math.ceil(self.eval_max_seconds * 120.0 / self.tick_skip)) + 4

        outcomes_by_cand: list[list[float]] = [[] for _ in range(m)]
        episodes_done = 0
        decisive_done = 0

        for wave_idx, wave_start in enumerate(range(0, m, cands_per_wave)):
            wave_end = min(wave_start + cands_per_wave, m)
            wave_cands = wave_end - wave_start
            # Pad partial final wave cleanly (ignored when recording outcomes)
            wave_snaps: list[ArenaSnapshot] = []
            for ci in range(wave_start, wave_end):
                for _ in range(r_per):
                    wave_snaps.append(cands[ci])
            active_arenas = wave_cands * r_per
            while len(wave_snaps) < n_arenas:
                wave_snaps.append(cands[wave_start])

            grp.restore_snapshots(wave_snaps)
            opp_model = opps[wave_idx % len(opps)] if using_zoo_opp else None

            done_mask = np.zeros((n_arenas,), dtype=np.bool_)
            done_mask[active_arenas:] = True
            wave_outcomes = np.zeros((active_arenas,), dtype=np.float32)

            for _step in range(max_steps_per_wave):
                if bool(done_mask.all()):
                    break
                ents_full = buf.entities.to(device=device, non_blocking=False)
                emask8 = buf.entity_mask[:, :NUM_DYNAMIC_TOKENS].to(device=device, non_blocking=False)
                amask = buf.action_mask.to(device=device, non_blocking=False)
                grp.step_first_half_async()

                if opp_model is None:
                    acts_cpu, ctrls_cpu = _sample_actions_for_model(
                        actor_model,
                        ents_full,
                        emask8,
                        amask,
                        temperature=self.eval_temperature,
                        use_bf16=use_bf16,
                        device=device,
                    )
                    grp.sync()
                    if is_factored:
                        assert ctrls_cpu is not None
                        buf.controls.copy_(ctrls_cpu)
                    else:
                        assert acts_cpu is not None
                        buf.actions.copy_(acts_cpu)
                else:
                    b_acts, b_ctrls = _sample_actions_for_model(
                        actor_model,
                        ents_full.index_select(0, blue_idx_dev),
                        emask8.index_select(0, blue_idx_dev),
                        amask.index_select(0, blue_idx_dev),
                        temperature=self.eval_temperature,
                        use_bf16=use_bf16,
                        device=device,
                    )
                    o_acts, o_ctrls = _sample_actions_for_model(
                        opp_model,
                        ents_full.index_select(0, orange_idx_dev),
                        emask8.index_select(0, orange_idx_dev),
                        amask.index_select(0, orange_idx_dev),
                        temperature=self.opponent_temperature,
                        use_bf16=use_bf16,
                        device=device,
                    )
                    grp.sync()
                    if is_factored:
                        assert b_ctrls is not None and o_ctrls is not None
                        buf.controls[blue_idx_cpu] = b_ctrls
                        buf.controls[orange_idx_cpu] = o_ctrls
                    else:
                        assert b_acts is not None and o_acts is not None
                        buf.actions[blue_idx_cpu] = b_acts
                        buf.actions[orange_idx_cpu] = o_acts

                grp.step_second_half_async()
                grp.sync()

                terms = buf.terminals.numpy().reshape(n_arenas, p_per_arena)[:, 0]
                newly_done = np.flatnonzero((terms != 0) & (~done_mask))
                if len(newly_done) > 0:
                    sp_rews = buf.rewards.numpy().reshape(n_arenas, p_per_arena, 2)[:, 0, 0]
                    for a in newly_done:
                        ai = int(a)
                        done_mask[ai] = True
                        if int(terms[ai]) == TERMINAL_NORMAL:
                            r_main = 1.0 if sp_rews[ai] > 0.0 else (-1.0 if sp_rews[ai] < 0.0 else 0.0)
                            if r_main != 0.0:
                                decisive_done += 1
                        else:
                            r_main = 0.0
                        wave_outcomes[ai] = r_main
                        episodes_done += 1

            # Any arena still unfinished at `max_steps_per_wave` counts cleanly as timeout `0.0`
            unfinished = np.flatnonzero(~done_mask[:active_arenas])
            episodes_done += int(len(unfinished))

            for local_c in range(wave_cands):
                ci = wave_start + local_c
                a0 = local_c * r_per
                outcomes_by_cand[ci] = [float(x) for x in wave_outcomes[a0 : a0 + r_per]]

        scores = [compute_zero_sum_learnability(outs) for outs in outcomes_by_cand]
        scored_counts = [len(outs) for outs in outcomes_by_cand]
        stats = {
            "mode": f"{ts}v{ots}",
            "episodes": int(episodes_done),
            "zoo_probed": bool(using_zoo_opp),
            "num_probe_opponents": int(len(opps)),
            "decisive_frac": round(decisive_done / max(1, episodes_done), 4),
            "mean_learnability": round(float(np.mean(scores)), 4),
            "nonzero_learnability_frac": round(float(np.mean([s > 0.0 for s in scores])), 4),
            "min_rollouts_per_cand": int(min(scored_counts)) if scored_counts else 0,
            "max_rollouts_per_cand": int(max(scored_counts)) if scored_counts else 0,
            "mean_rollouts_per_cand": round(float(np.mean(scored_counts)), 2) if scored_counts else 0.0,
        }
        return cands, cand_buckets, scores, stats

    def _build_curated_pool(
        self,
        group_idx: int,
        cands: list[ArenaSnapshot],
        cand_buckets: list[str],
        scores: list[float],
    ) -> tuple[list[ArenaSnapshot], dict[str, float]]:
        """Construct `(1 - explore_floor)` SFL top-K pool + `explore_floor` bucket-weighted floor."""
        n_total = self.active_pool_size
        n_explore = int(round(n_total * self.explore_floor))
        n_sfl = max(0, n_total - n_explore)

        ranked_idxs = sorted(range(len(cands)), key=lambda i: scores[i], reverse=True)
        eff_top_k = min(self.top_k_per_mode, len(cands))
        top_idxs = ranked_idxs[:eff_top_k]
        top_scores = np.array([max(0.0, float(scores[i])) for i in top_idxs], dtype=np.float64)

        pool: list[ArenaSnapshot] = []
        bucket_counts: dict[str, int] = {b.name: 0 for b in self.group_buckets[group_idx]}

        if n_sfl > 0 and top_idxs:
            if float(top_scores.sum()) > 1e-9:
                probs = top_scores / float(top_scores.sum())
            else:
                probs = np.full(len(top_idxs), 1.0 / len(top_idxs), dtype=np.float64)
            chosen = self.rng.choice(len(top_idxs), size=n_sfl, replace=True, p=probs)
            for ci in chosen:
                orig_i = top_idxs[int(ci)]
                pool.append(cands[orig_i])
                bucket_counts[cand_buckets[orig_i]] = bucket_counts.get(cand_buckets[orig_i], 0) + 1

        # Bucket-weighted anti-forgetting floor (preserves >=82% SSL / <=18% drills!)
        buckets = self.group_buckets[group_idx]
        if n_explore > 0 and buckets:
            exp_counts = self._allocate_counts(group_idx, n_explore)
            for b, take in zip(buckets, exp_counts, strict=True):
                if take <= 0:
                    continue
                idxs = self.rng.choice(len(b.snapshots), size=take, replace=(take > len(b.snapshots)))
                for i in idxs:
                    pool.append(b.snapshots[int(i)])
                bucket_counts[b.name] = bucket_counts.get(b.name, 0) + take

        tot_c = max(1, sum(bucket_counts.values()))
        bucket_shares = {k: round(v / tot_c, 4) for k, v in sorted(bucket_counts.items())}
        return pool, bucket_shares

    @torch.no_grad()
    def refresh(
        self,
        sim_groups: list[Any],
        actor_model: ActorCriticEntityTx,
        device: torch.device,
        *,
        group_opponent_models: list[list[ActorCriticEntityTx]] | None = None,
        use_bf16: bool = True,
        probe_threads: int = 4,
    ) -> dict[str, Any]:
        """Run one full SFL v2 learnability scoring & active-pool swap across all SimGroups."""
        t0 = time.perf_counter()
        self.refresh_count += 1
        was_training = actor_model.training
        actor_model.eval()
        per_mode: dict[str, Any] = {}
        try:
            for g in range(self.num_groups):
                if not self.group_buckets[g]:
                    continue
                g_opps = (
                    group_opponent_models[g]
                    if (group_opponent_models is not None and g < len(group_opponent_models))
                    else None
                )
                cands, cand_buckets, scores, stats = self._rollout_score_group(
                    g,
                    actor_model,
                    device,
                    opponent_models=g_opps,
                    use_bf16=use_bf16,
                    probe_threads=probe_threads,
                )
                curated_pool, bucket_shares = self._build_curated_pool(g, cands, cand_buckets, scores)
                if curated_pool:
                    sim_groups[g].push_snapshots(curated_pool)

                by_b: dict[str, list[float]] = {}
                for bn, sc in zip(cand_buckets, scores):
                    by_b.setdefault(bn, []).append(sc)
                bucket_learn = {bn: round(float(np.mean(vs)), 4) for bn, vs in sorted(by_b.items())}

                stats["bucket_shares"] = bucket_shares
                stats["bucket_learnability"] = bucket_learn
                stats["active_pool_size"] = len(curated_pool)
                per_mode[stats["mode"]] = stats
        finally:
            if was_training:
                actor_model.train()

        wall_s = round(time.perf_counter() - t0, 2)
        summary = {
            "refresh_count": self.refresh_count,
            "wall_s": wall_s,
            "mean_learnability": round(
                float(np.mean([m["mean_learnability"] for m in per_mode.values()])), 4
            ),
            "mean_decisive_frac": round(
                float(np.mean([m["decisive_frac"] for m in per_mode.values()])), 4
            ),
            "per_mode": per_mode,
        }
        self.last_stats = summary
        return summary
