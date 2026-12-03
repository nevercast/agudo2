"""Balanced, mirrored |Delta V| inflection subgame miner (Phase 2 & Phase 3).

Mines high-leverage contested moments directly from state-only trajectories:
  - Contested balance filter: |V(s_t)| < max_abs_v (default 0.35)
  - High leverage swing: max |V(s_{t+k}) - V(s_t)| over next [horizon_min_s, horizon_max_s] (1-2s)
  - Rewind before inflection: spawns rewind_s (1-3s) BEFORE the inflection point so agents
    play *through* the moment (and subgame timeouts terminate strictly as TRUNCATED).
  - Spatial zone deduplication to prevent flooding from repeated states.
  - Exact symmetry pairing: left-right mirror + team-swap twins (4-way Klein group).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from rl.curriculum.dataset import StateTrajectory
from rl.curriculum.value_model import score_snapshots_zero_sum
from sim_core import (
    ArenaSnapshot,
    mirror_snapshot,
    snapshot_summary,
    swap_snapshot_teams,
)


@dataclass
class MinerConfig:
    max_abs_v: float = 0.35           # Contested balance filter: |V(s_inflect)| < 0.35
    min_delta_v: float = 0.15         # Minimum |V(s_{t+dt}) - V(s_t)| swing
    horizon_min_s: float = 1.0        # Swing lookahead window start (seconds)
    horizon_max_s: float = 2.0        # Swing lookahead window end (seconds)
    rewind_s: float = 1.5             # Rewind 1-3s BEFORE inflection to choose spawn s_0
    nms_s: float = 2.0                # Non-maximum suppression window per trajectory
    max_unique_states: int = 2000     # Cap unique pre-symmetry mined states
    max_per_zone: int = 16            # Spatial zone deduplication cap
    pair_mirror: bool = True          # Pair every state with its exact left-right mirror
    pair_team_swap: bool = True       # Pair every state with its exact team-swapped twin


@dataclass
class MinedSubgame:
    snapshot: ArenaSnapshot
    inflection_v: float
    delta_v: float
    source_id: str
    inflection_step: int
    spawn_step: int
    zone_key: tuple[int, ...]


def _canonical_zone_key(snap: ArenaSnapshot) -> tuple[int, ...]:
    """Symmetry-invariant spatial zone key for deduplicating near-identical field states."""
    info = snapshot_summary(snap)
    bx, by, bz = info["ball_pos"]
    bvx, bvy, _ = info["ball_vel"]
    # Fold X and Y into canonical quadrant so mirrored/swapped duplicates share one zone bucket
    return (
        int(abs(bx) // 800.0),
        int(abs(by) // 800.0),
        int(max(0.0, bz) // 450.0),
        int(abs(bvx) // 1000.0),
        int(abs(bvy) // 1000.0),
    )


def mine_inflection_subgames(
    trajectories: list[StateTrajectory],
    value_model: nn.Module,
    cfg: MinerConfig,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 1024,
) -> tuple[list[ArenaSnapshot], dict[str, Any]]:
    """Mine balanced, high-|Delta V|, rewinded, deduplicated, symmetry-paired ArenaSnapshots."""
    candidates: list[MinedSubgame] = []
    total_frames = 0

    for traj in trajectories:
        n = len(traj.snapshots)
        total_frames += n
        k_min = max(1, int(round(cfg.horizon_min_s / traj.sample_dt)))
        k_max = max(k_min, int(round(cfg.horizon_max_s / traj.sample_dt)))
        k_rewind = max(0, int(round(cfg.rewind_s / traj.sample_dt)))
        k_nms = max(1, int(round(cfg.nms_s / traj.sample_dt)))

        if n <= k_min:
            continue

        vals = score_snapshots_zero_sum(
            value_model, traj.snapshots, device=device, batch_size=batch_size
        )

        # Compute max future |Delta V| over [t + k_min, min(n - 1, t + k_max)]
        scored_indices: list[tuple[float, int, float]] = []
        for t in range(0, n - k_min):
            v_t = float(vals[t].item())
            if abs(v_t) >= cfg.max_abs_v:
                continue
            hi = min(n, t + k_max + 1)
            future_vals = vals[t + k_min : hi]
            dv = float((future_vals - v_t).abs().max().item())
            if dv >= cfg.min_delta_v:
                scored_indices.append((dv, t, v_t))

        # Greedy temporal NMS within this trajectory (highest |Delta V| peaks first)
        scored_indices.sort(key=lambda item: item[0], reverse=True)
        taken: list[int] = []
        for dv, t, v_t in scored_indices:
            if any(abs(t - prev) < k_nms for prev in taken):
                continue
            taken.append(t)
            spawn_t = max(0, t - k_rewind)
            snap = traj.snapshots[spawn_t]
            candidates.append(
                MinedSubgame(
                    snapshot=snap,
                    inflection_v=v_t,
                    delta_v=dv,
                    source_id=traj.source_id,
                    inflection_step=t,
                    spawn_step=spawn_t,
                    zone_key=_canonical_zone_key(snap),
                )
            )

    # Sort globally by highest |Delta V| and apply spatial zone deduplication
    candidates.sort(key=lambda item: item.delta_v, reverse=True)
    zone_counts: dict[tuple[int, ...], int] = {}
    selected: list[MinedSubgame] = []
    for item in candidates:
        if len(selected) >= cfg.max_unique_states:
            break
        cur_z = zone_counts.get(item.zone_key, 0)
        if cfg.max_per_zone > 0 and cur_z >= cfg.max_per_zone:
            continue
        zone_counts[item.zone_key] = cur_z + 1
        selected.append(item)

    # Expand with exact left-right mirror and/or team-swap symmetry twins
    bank: list[ArenaSnapshot] = []
    for item in selected:
        base = item.snapshot
        bank.append(base)
        if cfg.pair_mirror:
            bank.append(mirror_snapshot(base))
        if cfg.pair_team_swap:
            sw = swap_snapshot_teams(base)
            bank.append(sw)
            if cfg.pair_mirror:
                bank.append(mirror_snapshot(sw))

    stats: dict[str, Any] = {
        "total_frames_scanned": total_frames,
        "raw_inflection_peaks": len(candidates),
        "unique_selected_states": len(selected),
        "unique_zones": len(zone_counts),
        "final_bank_size": len(bank),
        "mean_delta_v": (
            sum(s.delta_v for s in selected) / len(selected) if selected else 0.0
        ),
        "max_delta_v": max((s.delta_v for s in selected), default=0.0),
        "mean_abs_inflection_v": (
            sum(abs(s.inflection_v) for s in selected) / len(selected) if selected else 0.0
        ),
    }
    return bank, stats
