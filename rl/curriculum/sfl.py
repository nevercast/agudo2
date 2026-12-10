"""Sampling for Learnability (SFL) Curriculum Manager (Rutherford et al., ICLR 2025).

Generalizes SFL Algorithm 1 to two-player zero-sum sparse-reward Rocket League:
  1. Maintains a multi-bucket archive of validated `ArenaSnapshot` banks per mode
     (e.g. 5 SSL tactical buckets + 4 targeted drill buckets in 1v1; subgames + 4 drills in 2v2/3v3).
  2. Periodically (every `interval_iters`) draws a stratified candidate batch of `M`
     snapshots per mode, rolls them out under the current Main policy (mirror self-play,
     25s subgame cap) inside a lightweight probe `SimGroup`, and recovers each episode's
     canonical snapshot identity `(cand_idx, team_swapped)` via exact 4-way Klein fingerprint matching.
  3. Canonicalizes each sparse outcome `r in {-1, 0, +1}` back into the snapshot's original
     Blue/Orange frame (`r_canon = -r_raw if team_swapped else r_raw`) so 100%-inevitable
     empty-net goals are NOT fooled by SimGroup's 50% random `swap_snapshot_teams` augmentation!
  4. Computes unbiased sample variance `L(s_k) = Var_unbiased(r_canon)` per candidate:
       - Dead timeouts [0, 0, 0, 0]          -> L = 0.0 (filtered out)
       - Inevitable free goal [+1,+1,+1,+1]  -> L = 0.0 (filtered out)
       - Unilateral skill drill [+1,+1,0,0]  -> L = 0.333 (exact p(1-p) SFL reduction!)
       - Knife-edge contest [+1,+1,-1,-1]    -> L = 1.333 (maximum learnability!)
  5. Builds an active snapshot pool of `(1 - explore_floor)` learnability-weighted top-K
     snapshots + `explore_floor` uniform exploration states across all buckets (anti-forgetting
     floor), and atomically pushes it to the live training `SimGroup` via `push_snapshots()`.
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


def build_klein_fingerprint_table(snaps: list[ArenaSnapshot]) -> tuple[np.ndarray, np.ndarray]:
    """Build `[4 * M, 10]` table covering all 4 Klein symmetries of `snaps` and `swapped` flags.

    Symmetries matching `sim_core/v3/src/setters.rs`:
      0: identity          (sx=+1, sy=+1, swapped=False)
      1: mirror_x          (sx=-1, sy=+1, swapped=False)
      2: swap_teams        (sx=-1, sy=-1, swapped=True)
      3: mirror_x + swap   (sx=+1, sy=-1, swapped=True)

    Vector layout (10 floats):
      `(bx, by, bz, bvx, bvy, bvz, mean_blue_x, mean_blue_y, mean_orange_x, mean_orange_y)`
    which transforms EXACTLY under all 4 Klein symmetries:
      id       : `( bx,  by, bz,  bvx,  bvy, bvz,  mbx,  mby,  mox,  moy)`
      mirror_x : `(-bx,  by, bz, -bvx,  bvy, bvz, -mbx,  mby, -mox,  moy)`
      swap     : `(-bx, -by, bz, -bvx, -bvy, bvz, -mox, -moy, -mbx, -mby)`
      mir+swap : `( bx, -by, bz,  bvx, -bvy, bvz,  mox, -moy,  mbx, -mby)`
    """
    m = len(snaps)
    table = np.zeros((4 * m, 10), dtype=np.float32)
    swapped = np.zeros((4 * m,), dtype=np.bool_)
    for idx, snap in enumerate(snaps):
        info = snapshot_summary(snap)
        bx, by, bz = info["ball_pos"]
        bvx, bvy, bvz = info["ball_vel"]
        car_pos = info.get("car_pos") or []
        nb = int(info.get("num_blue", 0))
        no = int(info.get("num_orange", 0))
        b_cars = car_pos[:nb]
        o_cars = car_pos[nb : nb + no]
        mbx = float(np.mean([p[0] for p in b_cars])) if b_cars else 0.0
        mby = float(np.mean([p[1] for p in b_cars])) if b_cars else 0.0
        mox = float(np.mean([p[0] for p in o_cars])) if o_cars else 0.0
        moy = float(np.mean([p[1] for p in o_cars])) if o_cars else 0.0

        # 0: identity
        table[4 * idx + 0] = (bx, by, bz, bvx, bvy, bvz, mbx, mby, mox, moy)
        swapped[4 * idx + 0] = False
        # 1: mirror_x
        table[4 * idx + 1] = (-bx, by, bz, -bvx, bvy, bvz, -mbx, mby, -mox, moy)
        swapped[4 * idx + 1] = False
        # 2: swap_teams (Blue_new = (-Ox, -Oy), Orange_new = (-Bx, -By), Ball_new = (-bx, -by))
        table[4 * idx + 2] = (-bx, -by, bz, -bvx, -bvy, bvz, -mox, -moy, -mbx, -mby)
        swapped[4 * idx + 2] = True
        # 3: mirror_x + swap_teams (Blue_new = (+Ox, -Oy), Orange_new = (+Bx, -By), Ball_new = (+bx, -by))
        table[4 * idx + 3] = (bx, -by, bz, bvx, -bvy, bvz, mox, -moy, mbx, -mby)
        swapped[4 * idx + 3] = True
    return table, swapped


def state_klein_vector(state: dict[str, Any]) -> np.ndarray:
    """Extract 10-float matching vector `(bx, by, bz, bvx, bvy, bvz, mbx, mby, mox, moy)`."""
    bx, by, bz = state["ball"]["pos"]
    bvx, bvy, bvz = state["ball"]["vel"]
    b_cars = [c["pos"] for c in state["cars"] if int(c["team"]) == 0]
    o_cars = [c["pos"] for c in state["cars"] if int(c["team"]) == 1]
    mbx = float(np.mean([p[0] for p in b_cars])) if b_cars else 0.0
    mby = float(np.mean([p[1] for p in b_cars])) if b_cars else 0.0
    mox = float(np.mean([p[0] for p in o_cars])) if o_cars else 0.0
    moy = float(np.mean([p[1] for p in o_cars])) if o_cars else 0.0
    return np.array([bx, by, bz, bvx, bvy, bvz, mbx, mby, mox, moy], dtype=np.float32)


def match_states_to_candidates(
    state_vecs: np.ndarray,
    klein_table: np.ndarray,
    klein_swapped: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized nearest-neighbor match of `[A, 10]` arena vectors against `[4*M, 10]` Klein table.

    Returns `(cand_indices[A], team_swapped[A])`.
    """
    scale = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    sv = state_vecs * scale[None, :]
    kt = klein_table * scale[None, :]
    diffs = sv[:, None, :] - kt[None, :, :]
    d2 = np.sum(diffs * diffs, axis=-1)
    best = np.argmin(d2, axis=-1)
    cand_idxs = best // 4
    is_swapped = klein_swapped[best]
    return cand_idxs.astype(np.int64), is_swapped.astype(np.bool_)


def compute_zero_sum_learnability(outcomes_canon: list[float]) -> float:
    """Unbiased sample variance of canonical sparse outcomes `r in {-1, 0, +1}`.

    Properties:
      - Dead timeouts `[0, 0, 0, 0]`          -> `0.0`
      - Inevitable free goal `[+1,+1,+1,+1]`  -> `0.0`
      - Inevitable loss `[-1,-1,-1,-1]`       -> `0.0`
      - Unilateral drill `[+1,+1,0,0]`        -> `0.3333` (reduces identically to SFL `p(1-p)`!)
      - Contested 50/50 `[+1,+1,-1,-1]`       -> `1.3333` (maximum learnability!)
    """
    n = len(outcomes_canon)
    if n < 2:
        return 0.0
    arr = np.asarray(outcomes_canon, dtype=np.float64)
    return float(np.var(arr, ddof=1))


@dataclass
class BucketSpec:
    name: str
    path: str
    snapshots: list[ArenaSnapshot]


class SFLCurriculumManager:
    """Multi-mode, multi-bucket Sampling for Learnability (SFL) curriculum controller."""

    def __init__(
        self,
        *,
        group_team_sizes: list[int],
        group_bucket_paths: list[list[str]],
        candidates_per_mode: int = 128,
        rollouts_per_candidate: int = 4,
        top_k_per_mode: int = 48,
        explore_floor: float = 0.20,
        active_pool_size: int = 2000,
        eval_max_seconds: float = 25.0,
        eval_temperature: float = 1.0,
        tick_skip: int = 8,
        action_delay: int = 7,
        no_touch_seconds: float = 10.0,
        collision_meshes_dir: str | Path = "assets",
        seed: int = 20261211,
        max_ball_z: float | None = None,
    ) -> None:
        self.group_team_sizes = [int(ts) for ts in group_team_sizes]
        self.num_groups = len(self.group_team_sizes)
        self.candidates_per_mode = max(8, int(candidates_per_mode))
        self.rollouts_per_candidate = max(2, int(rollouts_per_candidate))
        self.top_k_per_mode = max(4, min(int(top_k_per_mode), self.candidates_per_mode))
        self.explore_floor = max(0.0, min(1.0, float(explore_floor)))
        self.active_pool_size = max(64, int(active_pool_size))
        self.eval_max_seconds = max(2.0, float(eval_max_seconds))
        self.eval_temperature = max(0.0, float(eval_temperature))
        self.tick_skip = int(tick_skip)
        self.action_delay = int(action_delay)
        self.no_touch_seconds = float(no_touch_seconds)
        self.collision_meshes_dir = str(collision_meshes_dir)
        self.rng = np.random.default_rng(int(seed))
        self.refresh_count = 0

        # Load all buckets per group (filtering by team_size and optional max_ball_z)
        self.group_buckets: list[list[BucketSpec]] = []
        for g, paths in enumerate(group_bucket_paths):
            ts = self.group_team_sizes[g]
            buckets: list[BucketSpec] = []
            for p_str in paths:
                p = Path(p_str)
                if not p.is_file():
                    raise FileNotFoundError(f"SFL bucket file not found: {p}")
                snaps, meta = load_snapshot_bank(p)
                if max_ball_z is not None:
                    z_cap = float(max_ball_z)
                    snaps = [s for s in snaps if snapshot_summary(s)["ball_pos"][2] <= z_cap]
                # Keep snapshots matching this group's team_size
                valid = [
                    s for s in snaps
                    if int(s.num_blue) == ts and int(s.num_orange) == ts
                ]
                if not valid:
                    raise ValueError(f"SFL bucket {p} has 0 snapshots matching {ts}v{ts}")
                bname = str(meta.get("bucket") or p.stem)
                buckets.append(BucketSpec(name=bname, path=str(p), snapshots=valid))
            self.group_buckets.append(buckets)

        self.last_stats: dict[str, Any] = {}

    def build_uniform_static_pool(self, group_idx: int) -> list[ArenaSnapshot]:
        """Build a balanced static snapshot pool across all buckets (used for Control and iter-0)."""
        buckets = self.group_buckets[group_idx]
        if not buckets:
            return []
        # Equal representation per bucket so Control and SFL see the exact same initial bucket balance
        per_bucket = max(1, int(math.ceil(self.active_pool_size / len(buckets))))
        pool: list[ArenaSnapshot] = []
        for b in buckets:
            n = len(b.snapshots)
            if n <= per_bucket:
                pool.extend(b.snapshots)
            else:
                idxs = self.rng.choice(n, size=per_bucket, replace=False)
                pool.extend(b.snapshots[int(i)] for i in idxs)
        return pool

    def _sample_stratified_candidates(
        self, group_idx: int
    ) -> tuple[list[ArenaSnapshot], list[str]]:
        """Draw `M` candidate snapshots stratified uniformly across all buckets of `group_idx`."""
        buckets = self.group_buckets[group_idx]
        m = self.candidates_per_mode
        k_b = len(buckets)
        base_n = m // k_b
        rem = m % k_b
        snaps: list[ArenaSnapshot] = []
        names: list[str] = []
        order = self.rng.permutation(k_b)
        for rank, bi in enumerate(order):
            b = buckets[int(bi)]
            take = base_n + (1 if rank < rem else 0)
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
        use_bf16: bool = True,
        probe_threads: int = 4,
    ) -> tuple[list[ArenaSnapshot], list[str], list[float], dict[str, Any]]:
        """Score `M` stratified candidates in parallel using current Main policy (mirror self-play)."""
        ts = self.group_team_sizes[group_idx]
        cands, cand_buckets = self._sample_stratified_candidates(group_idx)
        m = len(cands)
        klein_table, klein_swapped = build_klein_fingerprint_table(cands)

        # Size probe arenas to fit comfortably while maximizing parallelism
        n_arenas = min(m, 64 if ts == 1 else (32 if ts == 2 else 24))
        p_per_arena = 2 * ts
        is_factored = bool(actor_model.is_factored)
        grp, buf = make_sim_group(
            num_arenas=n_arenas,
            team_size=ts,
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
        grp.push_snapshots(cands)
        grp.set_setter_weights([0.0, 0.0, 1.0])
        grp.reset_all()

        # Identify initial (cand_idx, swapped) for every probe arena
        init_vecs = np.stack([state_klein_vector(grp.get_arena_state(a)) for a in range(n_arenas)], axis=0)
        arena_cand, arena_swapped = match_states_to_candidates(init_vecs, klein_table, klein_swapped)

        outcomes_by_cand: list[list[float]] = [[] for _ in range(m)]
        target_episodes = m * self.rollouts_per_candidate
        max_steps = int(math.ceil(self.eval_max_seconds * 120.0 / self.tick_skip)) * (
            int(math.ceil(target_episodes / max(1, n_arenas))) + 2
        )

        episodes_done = 0
        decisive_done = 0
        trunk_dtype = next(actor_model.actor_trunk.parameters()).dtype
        amp_enabled = bool(use_bf16 and device.type == "cuda" and trunk_dtype == torch.float32)
        inv_temp = (1.0 / self.eval_temperature) if self.eval_temperature > 0.0 else 0.0

        for _step in range(max_steps):
            if episodes_done >= target_episodes:
                break
            ents_full = buf.entities.to(device=device, non_blocking=False)
            emask8 = buf.entity_mask[:, :NUM_DYNAMIC_TOKENS].to(device=device, non_blocking=False)
            amask = buf.action_mask.to(device=device, non_blocking=False)
            # Overlap first-half physics (action_delay ticks) with GPU inference (exact SimGroup contract)
            grp.step_first_half_async()

            dyn = ents_full[:, :NUM_DYNAMIC_TOKENS, :].to(dtype=trunk_dtype)
            pad = ents_full[:, NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM].to(dtype=trunk_dtype)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                logits = actor_model.actor_logits(dyn, emask8, amask, pads=pad)

            logits_f = logits.float()
            if inv_temp > 0.0 and inv_temp != 1.0:
                scaled_logits = torch.where(logits_f <= -1e8, logits_f, logits_f * inv_temp)
            else:
                scaled_logits = logits_f

            if is_factored:
                axis_mask = factored_active_axis_mask(dyn, amask)
                if inv_temp > 0.0:
                    _, ctrls, _ = sample_factored_gumbel_max(scaled_logits, axis_mask)
                else:
                    _, ctrls = greedy_factored_controls(logits_f)
                ctrls_cpu = ctrls.cpu()
                grp.sync()
                buf.controls.copy_(ctrls_cpu)
            else:
                if inv_temp > 0.0:
                    acts, _ = sample_masked_gumbel_max(scaled_logits)
                else:
                    acts = logits_f.argmax(dim=-1)
                acts_cpu = acts.to(dtype=torch.int32).cpu()
                grp.sync()
                buf.actions.copy_(acts_cpu)

            grp.step_second_half_async()
            grp.sync()

            # Inspect arena terminals (player 0 of each arena carries arena terminal & Blue sparse reward)
            terms = buf.terminals.numpy().reshape(n_arenas, p_per_arena)[:, 0]
            done_arenas = np.flatnonzero(terms != 0)
            if len(done_arenas) > 0:
                sp_rews = buf.rewards.numpy().reshape(n_arenas, p_per_arena, 2)[:, 0, 0]
                for a in done_arenas:
                    ai = int(a)
                    tflag = int(terms[ai])
                    if tflag == TERMINAL_NORMAL:
                        r_raw = 1.0 if sp_rews[ai] > 0.0 else (-1.0 if sp_rews[ai] < 0.0 else 0.0)
                        if r_raw != 0.0:
                            decisive_done += 1
                    else:
                        r_raw = 0.0
                    r_canon = -r_raw if bool(arena_swapped[ai]) else r_raw
                    outcomes_by_cand[int(arena_cand[ai])].append(r_canon)
                    episodes_done += 1

                # Re-match newly reset arenas to their new candidate IDs
                new_vecs = np.stack([state_klein_vector(grp.get_arena_state(int(a))) for a in done_arenas], axis=0)
                new_c, new_sw = match_states_to_candidates(new_vecs, klein_table, klein_swapped)
                for pos, a in enumerate(done_arenas):
                    arena_cand[int(a)] = int(new_c[pos])
                    arena_swapped[int(a)] = bool(new_sw[pos])

        scores = [compute_zero_sum_learnability(outs) for outs in outcomes_by_cand]
        scored_counts = [len(outs) for outs in outcomes_by_cand]
        stats = {
            "mode": f"{ts}v{ts}",
            "episodes": int(episodes_done),
            "decisive_frac": round(decisive_done / max(1, episodes_done), 4),
            "mean_learnability": round(float(np.mean(scores)), 4),
            "nonzero_learnability_frac": round(float(np.mean([s > 0.0 for s in scores])), 4),
            "min_rollouts_per_cand": int(min(scored_counts)) if scored_counts else 0,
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
        """Construct `(1 - explore_floor)` SFL top-K pool + `explore_floor` uniform bucket floor."""
        n_total = self.active_pool_size
        n_explore = int(round(n_total * self.explore_floor))
        n_sfl = max(0, n_total - n_explore)

        ranked_idxs = sorted(range(len(cands)), key=lambda i: scores[i], reverse=True)
        top_idxs = ranked_idxs[: self.top_k_per_mode]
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

        # Uniform anti-forgetting floor across all buckets
        buckets = self.group_buckets[group_idx]
        if n_explore > 0 and buckets:
            per_b = max(1, n_explore // len(buckets))
            for b in buckets:
                idxs = self.rng.choice(len(b.snapshots), size=per_b, replace=(per_b > len(b.snapshots)))
                for i in idxs:
                    pool.append(b.snapshots[int(i)])
                bucket_counts[b.name] = bucket_counts.get(b.name, 0) + per_b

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
        use_bf16: bool = True,
        probe_threads: int = 4,
    ) -> dict[str, Any]:
        """Run one full SFL learnability scoring & active-pool swap across all SimGroups."""
        t0 = time.perf_counter()
        self.refresh_count += 1
        was_training = actor_model.training
        actor_model.eval()
        per_mode: dict[str, Any] = {}
        try:
            for g in range(self.num_groups):
                cands, cand_buckets, scores, stats = self._rollout_score_group(
                    g,
                    actor_model,
                    device,
                    use_bf16=use_bf16,
                    probe_threads=probe_threads,
                )
                curated_pool, bucket_shares = self._build_curated_pool(g, cands, cand_buckets, scores)
                if curated_pool:
                    sim_groups[g].push_snapshots(curated_pool)

                # Mean learnability per bucket for telemetry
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
