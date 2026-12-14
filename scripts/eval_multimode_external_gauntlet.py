#!/usr/bin/env python3
"""Parallel multi-mode (1v1 / 2v2 / 3v3) RocketSim Gauntlet vs External Nexto & Ripple.

Runs paired, side-swapped regulation matches (`--seed-pairs 8` = 16 games/matchup)
using faithful per-agent native cadences:
  - Agudo EntityTx / Nexto v2: 15 Hz (`tick_skip=8, action_delay=7`)
  - Ripple v1.1 ONNX:          30 Hz (`tick_skip=4, action_delay=0`, 200 ms FIFO queue,
                               batched per team via `act_team_controls`)

Reports full Winrate ± SE (95% CI), Kickoff vs Open-Play goal splits, paired Open-Play
Goal Diff (95% CI), and per-mode Bradley-Terry Elo anchored to Nexto (1v1=1102, 2v2=1596, 3v3=1512).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.eval.behavioral_metrics import (
    BehavioralTracker,
    aggregate_behavioral_records,
    format_behavioral_line,
)
from rl.eval.bots import ChronosBot, EntityTxPolicy, GalactusBot, NextoBot, policy_act_controls
from rl.eval.domain import (
    RLGYM_ANCHOR_NAME,
    RLGYM_RIPPLE_ANCHOR_NAME,
    Candidate,
    anchor_elo_for_mode,
    fit_bradley_terry,
    ripple_anchor_elo_for_mode,
)
from rl.eval.ripple import RIPPLE_TICK_SKIP, RippleActionMode, RippleBot
from rl.eval.runner import policy_cadence
from sim_core import TERMINAL_NORMAL, make_sim_group


class _TeamPolicy:
    """Unified multi-car team wrapper for EntityTx, Nexto, or batched Ripple."""

    def __init__(self, kind: str, spec: str, team_size: int, repo_root: Path, seed: int) -> None:
        self.kind = kind
        self.spec = spec
        self.team_size = int(team_size)
        tp = repo_root / "third_party_bots"
        if kind == "ripple":
            self.tick_skip = RIPPLE_TICK_SKIP
            self.action_delay = 0
            self._ripple = RippleBot(
                tp / "ripple" / "ripple-v1.1.onnx",
                base_path=tp / "ripple" / "ripple-v1.1-bcm.onnx",
                mode=RippleActionMode.DETERMINISTIC,
                stochastic_kickoffs=False,
                seed=int(seed),
                collision_meshes_dir=repo_root / "assets",
            )
            self._bots: list[Any] = []
        elif kind == "nexto":
            self.tick_skip = 8
            self.action_delay = 7
            self._ripple = None
            # Per-car NextoBot instances so each car maintains its own `_prev_action`
            self._bots = [NextoBot(tp / "nexto" / "nexto-model.pt", device="cpu") for _ in range(team_size)]
        elif kind == "galactus":
            self.tick_skip = 8
            self.action_delay = 7
            self._ripple = None
            # Per-car GalactusBot instances so each car maintains its own `_prev_action` and ball-pred cache
            self._bots = [
                GalactusBot(
                    tp / "galactus",
                    device="cpu",
                    collision_meshes_dir=repo_root / "assets",
                    seed=int(seed) + i,
                )
                for i in range(team_size)
            ]
        elif kind == "chronos":
            self.tick_skip = 8
            self.action_delay = 7
            self._ripple = None
            self._bots = [ChronosBot(tp / "chronos", device="cpu") for _ in range(team_size)]
        elif kind == "agudo":
            self._ripple = None
            pol = EntityTxPolicy(spec, device="cpu", deterministic=True)
            self.tick_skip, self.action_delay = policy_cadence(pol, default_tick_skip=8, default_action_delay=7)
            self._bots = [pol]
        else:
            raise ValueError(f"Unsupported policy kind: {kind!r}")

    def reset(self) -> None:
        if self._ripple is not None:
            self._ripple.reset()
        for b in self._bots:
            b.reset()

    def act_team(
        self,
        state: dict[str, Any],
        player_indices: list[int],
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> np.ndarray:
        if self._ripple is not None:
            return self._ripple.act_team_controls(state, player_indices, elapsed_ticks=self.tick_skip)
        out = np.zeros((len(player_indices), 8), dtype=np.float32)
        if self.kind == "agudo":
            pol = self._bots[0]
            for i, lp in enumerate(player_indices):
                out[i] = policy_act_controls(pol, state, lp, entities[lp], entity_mask[lp], action_mask[lp])
        else:
            for i, lp in enumerate(player_indices):
                out[i] = policy_act_controls(self._bots[i], state, lp, entities[lp], entity_mask[lp], action_mask[lp])
        return out


def _run_match_multimode(
    blue_team: _TeamPolicy,
    orange_team: _TeamPolicy,
    *,
    team_size: int,
    seed: int,
    regulation_seconds: float,
    kickoff_window_seconds: float,
    collision_meshes_dir: Path,
) -> dict[str, Any]:
    """Run one deterministic 1v1 / 2v2 / 3v3 regulation match at native per-team cadence."""
    p_per_arena = 2 * team_size
    blue_idxs = list(range(0, team_size))
    orange_idxs = list(range(team_size, p_per_arena))

    b_skip, b_delay = blue_team.tick_skip, blue_team.action_delay
    o_skip, o_delay = orange_team.tick_skip, orange_team.action_delay
    fast_15hz = (b_skip == 8 and b_delay == 7 and o_skip == 8 and o_delay == 7)

    if fast_15hz:
        grp, buf = make_sim_group(
            num_arenas=1,
            team_size=team_size,
            base_seed=int(seed),
            num_threads=1,
            tick_skip=8,
            action_delay=7,
            no_touch_seconds=0.0,
            max_episode_seconds=0.0,
            collision_meshes_dir=collision_meshes_dir,
            pin_memory=False,
            use_direct_controls=True,
        )
        grp.reset_all()
        blue_team.reset()
        orange_team.reset()

        total_steps = max(1, int(round(regulation_seconds * 15.0)))
        ko_steps = int(round(kickoff_window_seconds * 15.0))
        bg = og = bko = oko = bop = oop = 0
        steps_since_ko = 0
        tracker = BehavioralTracker(team_size=team_size)

        for _ in range(total_steps):
            st = grp.get_arena_state(0)
            tracker.observe(st, 8.0 / 120.0)
            bc = blue_team.act_team(st, blue_idxs, buf.entities, buf.entity_mask, buf.action_mask)
            oc = orange_team.act_team(st, orange_idxs, buf.entities, buf.entity_mask, buf.action_mask)
            buf.controls[:team_size].copy_(torch.from_numpy(bc))
            buf.controls[team_size:].copy_(torch.from_numpy(oc))
            grp.step_first_half_async()
            grp.sync()
            grp.step_second_half_async()
            grp.sync()
            steps_since_ko += 1

            if int(buf.terminals[0].item()) == TERMINAL_NORMAL:
                r0 = float(buf.rewards[0, 0].item())
                is_ko = steps_since_ko <= ko_steps
                if r0 > 0.0:
                    bg += 1
                    bko += int(is_ko)
                    bop += int(not is_ko)
                    tracker.on_goal(0)
                elif r0 < 0.0:
                    og += 1
                    oko += int(is_ko)
                    oop += int(not is_ko)
                    tracker.on_goal(1)
                else:
                    tracker.reset_kickoff()
                steps_since_ko = 0
                blue_team.reset()
                orange_team.reset()
    else:
        grp, buf = make_sim_group(
            num_arenas=1,
            team_size=team_size,
            base_seed=int(seed),
            num_threads=1,
            tick_skip=1,
            action_delay=0,
            no_touch_seconds=0.0,
            max_episode_seconds=0.0,
            collision_meshes_dir=collision_meshes_dir,
            pin_memory=False,
            use_direct_controls=True,
        )
        grp.reset_all()
        blue_team.reset()
        orange_team.reset()

        total_ticks = max(1, int(round(regulation_seconds * 120.0)))
        ko_ticks = int(round(kickoff_window_seconds * 120.0))
        bg = og = bko = oko = bop = oop = 0
        ticks_since_ko = 0
        tracker = BehavioralTracker(team_size=team_size)

        active_b = np.zeros((team_size, 8), dtype=np.float32)
        active_o = np.zeros((team_size, 8), dtype=np.float32)
        pending_b: np.ndarray | None = None
        pending_o: np.ndarray | None = None
        apply_b = -1
        apply_o = -1
        buf.controls.zero_()

        for _ in range(total_ticks):
            need_b = (ticks_since_ko % b_skip) == 0
            need_o = (ticks_since_ko % o_skip) == 0
            need_obs = (ticks_since_ko % 8) == 0
            b_dirty = False
            o_dirty = False
            if need_b or need_o or need_obs:
                st = grp.get_arena_state(0)
                if need_obs:
                    tracker.observe(st, 8.0 / 120.0)
                if need_b:
                    cb = blue_team.act_team(st, blue_idxs, buf.entities, buf.entity_mask, buf.action_mask)
                    if b_delay == 0:
                        active_b = cb
                        b_dirty = True
                    else:
                        pending_b = cb
                        apply_b = ticks_since_ko + b_delay
                if need_o:
                    co = orange_team.act_team(st, orange_idxs, buf.entities, buf.entity_mask, buf.action_mask)
                    if o_delay == 0:
                        active_o = co
                        o_dirty = True
                    else:
                        pending_o = co
                        apply_o = ticks_since_ko + o_delay

            if pending_b is not None and ticks_since_ko >= apply_b:
                active_b = pending_b
                pending_b = None
                apply_b = -1
                b_dirty = True
            if pending_o is not None and ticks_since_ko >= apply_o:
                active_o = pending_o
                pending_o = None
                apply_o = -1
                o_dirty = True

            if b_dirty:
                buf.controls[:team_size].copy_(torch.from_numpy(active_b))
            if o_dirty:
                buf.controls[team_size:].copy_(torch.from_numpy(active_o))

            grp.step_first_half_async()
            grp.sync()
            grp.step_second_half_async()
            grp.sync()
            ticks_since_ko += 1

            if int(buf.terminals[0].item()) == TERMINAL_NORMAL:
                r0 = float(buf.rewards[0, 0].item())
                is_ko = ticks_since_ko <= ko_ticks
                if r0 > 0.0:
                    bg += 1
                    bko += int(is_ko)
                    bop += int(not is_ko)
                    tracker.on_goal(0)
                elif r0 < 0.0:
                    og += 1
                    oko += int(is_ko)
                    oop += int(not is_ko)
                    tracker.on_goal(1)
                else:
                    tracker.reset_kickoff()
                ticks_since_ko = 0
                active_b.fill(0.0)
                active_o.fill(0.0)
                pending_b = None
                pending_o = None
                apply_b = -1
                apply_o = -1
                buf.controls.zero_()
                blue_team.reset()
                orange_team.reset()

    return {
        "blue_goals": bg,
        "orange_goals": og,
        "blue_ko": bko,
        "orange_ko": oko,
        "blue_op": bop,
        "orange_op": oop,
        "behavioral_raw": tracker.export_raw(),
    }


# Per-worker process cache so models/ONNX sessions load once per worker
_WORKER_CACHE: dict[tuple[str, str, int], _TeamPolicy] = {}


def _get_cached_team(kind: str, spec: str, team_size: int, repo_root: Path, seed: int) -> _TeamPolicy:
    key = (kind, spec, int(team_size))
    pol = _WORKER_CACHE.get(key)
    if pol is None:
        pol = _TeamPolicy(kind, spec, team_size, repo_root, seed)
        _WORKER_CACHE[key] = pol
    return pol


def _worker_game(job: dict[str, Any]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    t0 = time.perf_counter()
    repo_root = Path(job["repo_root"])
    team_size = int(job["team_size"])
    seed = int(job["seed"])
    side = int(job["side"])  # 0: A is Blue, 1: A is Orange

    team_a = _get_cached_team(job["a_kind"], job["a_spec"], team_size, repo_root, seed)
    team_b = _get_cached_team(job["b_kind"], job["b_spec"], team_size, repo_root, seed + 13)

    if side == 0:
        r = _run_match_multimode(
            team_a,
            team_b,
            team_size=team_size,
            seed=seed,
            regulation_seconds=float(job["regulation_seconds"]),
            kickoff_window_seconds=float(job["kickoff_window_seconds"]),
            collision_meshes_dir=repo_root / "assets",
        )
        ag, bg = r["blue_goals"], r["orange_goals"]
        ako, bko = r["blue_ko"], r["orange_ko"]
        aop, bop = r["blue_op"], r["orange_op"]
    else:
        r = _run_match_multimode(
            team_b,
            team_a,
            team_size=team_size,
            seed=seed,
            regulation_seconds=float(job["regulation_seconds"]),
            kickoff_window_seconds=float(job["kickoff_window_seconds"]),
            collision_meshes_dir=repo_root / "assets",
        )
        ag, bg = r["orange_goals"], r["blue_goals"]
        ako, bko = r["orange_ko"], r["blue_ko"]
        aop, bop = r["orange_op"], r["blue_op"]

    a_score = 0.5 if ag == bg else float(ag > bg)
    return {
        "mode": f"{team_size}v{team_size}",
        "team_size": team_size,
        "a_name": job["a_name"],
        "b_name": job["b_name"],
        "pair_idx": int(job["pair_idx"]),
        "seed": seed,
        "side": side,
        "a_goals": ag,
        "b_goals": bg,
        "a_ko": ako,
        "b_ko": bko,
        "a_op": aop,
        "b_op": bop,
        "a_score": a_score,
        "wall_s": round(time.perf_counter() - t0, 2),
        "behavioral_raw": r.get("behavioral_raw"),
    }


def _summarize_matchup(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    wins = sum(1 for r in rows if r["a_goals"] > r["b_goals"])
    draws = sum(1 for r in rows if r["a_goals"] == r["b_goals"])
    losses = sum(1 for r in rows if r["a_goals"] < r["b_goals"])
    pts = wins + 0.5 * draws
    wr = pts / max(n, 1)
    se = math.sqrt(wr * (1.0 - wr) / max(n, 1)) if 0.0 < wr < 1.0 else 0.0

    # Paired side-swapped OP goal diff per pair (sum of both sides)
    by_pair: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_pair.setdefault(r["pair_idx"], []).append(r)
    pair_op_gds = [
        sum(x["a_op"] - x["b_op"] for x in pr)
        for pr in by_pair.values()
        if len(pr) == 2
    ]
    if pair_op_gds:
        arr = np.asarray(pair_op_gds, dtype=np.float64)
        p_mean = float(arr.mean())
        p_se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
        p_ci = [round(p_mean - 1.96 * p_se, 3), round(p_mean + 1.96 * p_se, 3)]
    else:
        p_mean, p_se, p_ci = 0.0, 0.0, [0.0, 0.0]

    return {
        "games": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "points": pts,
        "winrate": round(wr, 4),
        "se": round(se, 4),
        "ci95": [round(max(0.0, wr - 1.96 * se), 4), round(min(1.0, wr + 1.96 * se), 4)],
        "goals_for": sum(r["a_goals"] for r in rows),
        "goals_against": sum(r["b_goals"] for r in rows),
        "ko_for": sum(r["a_ko"] for r in rows),
        "ko_against": sum(r["b_ko"] for r in rows),
        "op_for": sum(r["a_op"] for r in rows),
        "op_against": sum(r["b_op"] for r in rows),
        "pair_op_gd_mean": round(p_mean, 3),
        "pair_op_gd_se": round(p_se, 3),
        "pair_op_gd_ci95": p_ci,
        "behavioral": aggregate_behavioral_records(rows, side_key="side", raw_key="behavioral_raw"),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Multi-mode (1v1/2v2/3v3) Gauntlet vs External Nexto & Ripple")
    ap.add_argument(
        "--candidates",
        nargs="+",
        required=True,
        help="Candidate specs as `label=bundle_path`",
    )
    ap.add_argument(
        "--opponents",
        nargs="+",
        default=["ripple", "galactus", "chronos"],
        choices=["nexto", "ripple", "galactus", "chronos"],
    )
    ap.add_argument("--modes", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3])
    ap.add_argument("--seed-pairs", type=int, default=8, help="Paired side-swapped seeds (8 = 16 games/matchup)")
    ap.add_argument("--regulation-seconds", type=float, default=300.0)
    ap.add_argument("--kickoff-window-seconds", type=float, default=10.0)
    ap.add_argument("--base-seed", type=int, default=20261210)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--include-external-h2h", action="store_true", help="Also play nexto vs ripple per mode")
    ap.add_argument("--json-out", type=str, required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.perf_counter()

    cands: list[tuple[str, str]] = []
    for raw in args.candidates:
        if "=" not in raw:
            raise ValueError(f"Expected label=path, got {raw!r}")
        lbl, path = raw.split("=", 1)
        if not Path(path).is_dir():
            raise FileNotFoundError(f"Candidate bundle not found: {path}")
        cands.append((lbl.strip(), path.strip()))

    jobs: list[dict[str, Any]] = []
    for mode in args.modes:
        for ci, (lbl, path) in enumerate(cands):
            for oi, opp in enumerate(args.opponents):
                for pi in range(int(args.seed_pairs)):
                    seed = int(args.base_seed) + mode * 100_000 + oi * 10_000 + pi * 97
                    for side in (0, 1):
                        jobs.append(
                            {
                                "repo_root": str(REPO_ROOT),
                                "team_size": int(mode),
                                "a_name": lbl,
                                "a_kind": "agudo",
                                "a_spec": path,
                                "b_name": f"external_{opp}",
                                "b_kind": opp,
                                "b_spec": opp,
                                "pair_idx": pi,
                                "seed": seed,
                                "side": side,
                                "regulation_seconds": float(args.regulation_seconds),
                                "kickoff_window_seconds": float(args.kickoff_window_seconds),
                            }
                        )
        if args.include_external_h2h and len(args.opponents) >= 2:
            for ei in range(len(args.opponents)):
                for ej in range(ei + 1, len(args.opponents)):
                    opp_a, opp_b = args.opponents[ei], args.opponents[ej]
                    for pi in range(int(args.seed_pairs)):
                        seed = int(args.base_seed) + mode * 100_000 + (80 + ei * 4 + ej) * 1000 + pi * 97
                        for side in (0, 1):
                            jobs.append(
                                {
                                    "repo_root": str(REPO_ROOT),
                                    "team_size": int(mode),
                                    "a_name": f"external_{opp_b}",
                                    "a_kind": opp_b,
                                    "a_spec": opp_b,
                                    "b_name": f"external_{opp_a}",
                                    "b_kind": opp_a,
                                    "b_spec": opp_a,
                                    "pair_idx": pi,
                                    "seed": seed,
                                    "side": side,
                                    "regulation_seconds": float(args.regulation_seconds),
                                    "kickoff_window_seconds": float(args.kickoff_window_seconds),
                                }
                            )

    # Sort heavier Ripple 3v3/2v2 jobs first (LPT scheduling) to minimize tail latency
    def _weight(j: dict[str, Any]) -> int:
        has_rip = 2 if ("ripple" in (j["a_kind"], j["b_kind"])) else 1
        return -has_rip * int(j["team_size"])

    jobs.sort(key=_weight)

    print(
        f"Multi-mode External Gauntlet: {len(jobs)} total games | "
        f"modes={[f'{m}v{m}' for m in args.modes]} | "
        f"candidates={[c[0] for c in cands]} | opponents={args.opponents} | "
        f"seed_pairs={args.seed_pairs} ({2*args.seed_pairs}g/matchup) | "
        f"reg={args.regulation_seconds:.0f}s | workers={min(len(jobs), args.workers)}",
        flush=True,
    )

    ctx = multiprocessing.get_context("spawn")
    results: list[dict[str, Any]] = []
    done = 0
    report_every = max(1, len(jobs) // 20)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=max(1, min(len(jobs), int(args.workers))), mp_context=ctx
    ) as pool:
        futs = [pool.submit(_worker_game, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            if done % report_every == 0 or done == len(jobs):
                elapsed = time.perf_counter() - t0
                rate = done / max(elapsed, 1e-6)
                eta = (len(jobs) - done) / max(rate, 1e-6)
                print(
                    f"  progress {done}/{len(jobs)} ({100.0*done/len(jobs):.1f}%) | "
                    f"elapsed={elapsed:.1f}s | eta={eta:.1f}s | last={res['mode']} "
                    f"{res['a_name']} vs {res['b_name']} {res['a_goals']}-{res['b_goals']} "
                    f"(OP {res['a_op']}-{res['b_op']}, {res['wall_s']:.1f}s)",
                    flush=True,
                )

    # Aggregate per mode and matchup + fit per-mode Bradley-Terry Elo anchored to external_nexto
    by_mode: dict[str, dict[str, Any]] = {}
    for mode in args.modes:
        mk = f"{mode}v{mode}"
        m_rows = [r for r in results if r["mode"] == mk]
        matchups: dict[str, dict[str, Any]] = {}
        bt_games: list[dict[str, Any]] = []
        players_set: set[str] = set()
        for r in m_rows:
            key = f"{r['a_name']} vs {r['b_name']}"
            matchups.setdefault(key, [])  # type: ignore[arg-type]
            bt_games.append(
                {
                    "left_policy_hash": r["a_name"],
                    "right_policy_hash": r["b_name"],
                    "left_score": float(r["a_score"]),
                }
            )
            players_set.add(r["a_name"])
            players_set.add(r["b_name"])

        matchup_summaries: dict[str, dict[str, Any]] = {}
        for key in sorted(matchups.keys()):
            sub = [r for r in m_rows if f"{r['a_name']} vs {r['b_name']}" == key]
            matchup_summaries[key] = _summarize_matchup(sub)

        bt_elos: dict[str, dict[str, float]] = {}
        bt_anchor_name = None
        bt_anchor_elo = 0.0
        if RLGYM_ANCHOR_NAME in players_set and len(players_set) >= 2:
            bt_anchor_name = RLGYM_ANCHOR_NAME
            bt_anchor_elo = anchor_elo_for_mode(mk)
        elif RLGYM_RIPPLE_ANCHOR_NAME in players_set and len(players_set) >= 2:
            bt_anchor_name = RLGYM_RIPPLE_ANCHOR_NAME
            bt_anchor_elo = ripple_anchor_elo_for_mode(mk)

        if bt_anchor_name is not None:
            bt_cands = [
                Candidate(
                    policy_hash=pname,
                    name=pname,
                    step=0,
                    source_run_id=pname,
                    kind="external" if pname.startswith("external_") else "checkpoint",
                    anchor=(pname == bt_anchor_name),
                )
                for pname in sorted(players_set)
            ]
            bt = fit_bradley_terry(
                bt_cands,
                bt_games,
                anchor_hash=bt_anchor_name,
                anchor_elo=bt_anchor_elo,
            )
            for pname, info in bt.items():
                bt_elos[pname] = {
                    "elo": round(float(info["elo"]), 1),
                    "se": round(float(info["standard_error"]), 1),
                    "ci95": [round(float(info["lower_95"]), 1), round(float(info["upper_95"]), 1)],
                }

        by_mode[mk] = {
            "anchor_name": bt_anchor_name or RLGYM_ANCHOR_NAME,
            "anchor_elo": bt_anchor_elo if bt_anchor_name else anchor_elo_for_mode(mk),
            "anchor_nexto_elo": anchor_elo_for_mode(mk),
            "bt_elos": bt_elos,
            "matchups": matchup_summaries,
        }

        hdr_anchor = (
            f"Nexto={bt_anchor_elo:.0f}"
            if bt_anchor_name == RLGYM_ANCHOR_NAME
            else f"Ripple={bt_anchor_elo:.1f}"
        )
        print(f"\n=== {mk} SUMMARY (anchored {hdr_anchor}) ===", flush=True)
        for key, s in matchup_summaries.items():
            print(
                f"  {key:38s} | WR={s['winrate']*100:5.1f}%±{s['se']*100:4.1f}% "
                f"({s['wins']:2d}-{s['draws']:2d}-{s['losses']:2d}) | "
                f"TOT {s['goals_for']:3d}-{s['goals_against']:3d} | "
                f"KO {s['ko_for']:3d}-{s['ko_against']:3d} | "
                f"OP {s['op_for']:3d}-{s['op_against']:3d} | "
                f"pairOP={s['pair_op_gd_mean']:+.2f} {s['pair_op_gd_ci95']}",
                flush=True,
            )
            beh_line = format_behavioral_line(s.get("behavioral") or {})
            if beh_line:
                print(f"      beh(Ag/Opp): {beh_line}", flush=True)
        if bt_elos:
            ranked = sorted(bt_elos.items(), key=lambda kv: kv[1]["elo"], reverse=True)
            print("  Per-mode BT Elo:", ", ".join(f"{k}={v['elo']:.1f}±{v['se']:.1f}" for k, v in ranked), flush=True)

    wall_s = round(time.perf_counter() - t0, 1)
    payload = {
        "modes": [f"{m}v{m}" for m in args.modes],
        "candidates": dict(cands),
        "opponents": list(args.opponents),
        "seed_pairs": int(args.seed_pairs),
        "regulation_seconds": float(args.regulation_seconds),
        "kickoff_window_seconds": float(args.kickoff_window_seconds),
        "total_games": len(results),
        "wall_seconds": wall_s,
        "by_mode": by_mode,
        "games": [{k: v for k, v in r.items() if k != "behavioral_raw"} for r in results],
    }
    out = Path(args.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out} ({len(results)} games in {wall_s:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
