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
import multiprocessing.connection
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# Set BLAS/OMP thread counts BEFORE importing numpy/torch so spawned workers never oversubscribe.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.distill.fast_obs import (
    BatchedGalactusBallPredictor,
    RawStateBuffers,
    build_chronos_obs_batch,
    build_galactus_obs_batch,
    build_nexto_obs_batch,
)
from rl.eval.behavioral_metrics import (
    BehavioralTracker,
    aggregate_behavioral_records,
    format_behavioral_line,
)
from rl.eval.bots import (
    ACTION90_MIRROR_X_T,
    ACTION_TABLE_90,
    ChronosBot,
    EntityTxPolicy,
    GalactusBot,
    NextoBot,
    policy_act_controls,
)
from rl.eval.domain import (
    RLGYM_ANCHOR_NAME,
    RLGYM_RIPPLE_ANCHOR_NAME,
    Candidate,
    anchor_elo_for_mode,
    fit_bradley_terry,
    ripple_anchor_elo_for_mode,
)
from rl.eval.fast_batch import BatchedEvalContext
from rl.eval.ripple import RIPPLE_TICK_SKIP, RippleActionMode, RippleBot
from rl.eval.runner import policy_cadence
from sim_core import TERMINAL_NORMAL, make_sim_group


class _TeamPolicy:
    """Unified multi-car team wrapper for EntityTx, Nexto, Galactus, Chronos, or batched Ripple."""

    def __init__(self, kind: str, spec: str, team_size: int, repo_root: Path, seed: int) -> None:
        self.kind = kind
        self.spec = spec
        self.team_size = int(team_size)
        self._prev_actions = np.zeros((self.team_size, 8), dtype=np.float32)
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
            self._bots = [NextoBot(tp / "nexto" / "nexto-model.pt", device="cpu")]
        elif kind == "galactus":
            self.tick_skip = 8
            self.action_delay = 7
            self._ripple = None
            # Share ONE GalactusBot (weights + ball predictor) across teammates on the same arena
            self._bots = [
                GalactusBot(
                    tp / "galactus",
                    device="cpu",
                    collision_meshes_dir=repo_root / "assets",
                    seed=int(seed),
                )
            ]
        elif kind == "chronos":
            self.tick_skip = 8
            self.action_delay = 7
            self._ripple = None
            self._bots = [ChronosBot(tp / "chronos", device="cpu")]
        elif kind == "agudo":
            self._ripple = None
            pol = EntityTxPolicy(spec, device="cpu", deterministic=True)
            self.tick_skip, self.action_delay = policy_cadence(pol, default_tick_skip=8, default_action_delay=7)
            self._bots = [pol]
        else:
            raise ValueError(f"Unsupported policy kind: {kind!r}")

    def reset(self) -> None:
        self._prev_actions.fill(0.0)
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
        if self.kind == "agudo":
            pol: EntityTxPolicy = self._bots[0]
            return pol.act_batch_controls(
                entities[player_indices],
                entity_mask[player_indices],
                action_mask[player_indices],
            )
        if self.kind == "chronos":
            bot: ChronosBot = self._bots[0]
            obs_list = []
            mirrors = []
            for i, lp in enumerate(player_indices):
                obs_np, mx = bot.build_obs_225(state, lp, prev_action=self._prev_actions[i])
                obs_list.append(obs_np)
                mirrors.append(mx)
            with torch.inference_mode():
                x = torch.from_numpy(np.stack(obs_list, axis=0)).to(bot.device)
                logits = bot.policy(bot.shared_head(x)).float().cpu()
                for i, mx in enumerate(mirrors):
                    if mx:
                        logits[i] = logits[i, ACTION90_MIRROR_X_T]
                logits = logits.masked_fill(~action_mask[player_indices].cpu().bool(), -1e9)
                idxs = logits.argmax(dim=-1).numpy()
            out = ACTION_TABLE_90[idxs].copy()
            self._prev_actions[:] = out
            return out
        if self.kind == "galactus":
            gbot: GalactusBot = self._bots[0]
            obs_list = [
                gbot.build_obs_258(state, lp, prev_action=self._prev_actions[i], shuffle_slots=False)
                for i, lp in enumerate(player_indices)
            ]
            with torch.inference_mode():
                x = torch.from_numpy(np.stack(obs_list, axis=0)).to(gbot.device)
                logits = gbot.policy(gbot.shared_head(x)).float().cpu()
                logits = logits.masked_fill(~action_mask[player_indices].cpu().bool(), -1e9)
                idxs = logits.argmax(dim=-1).numpy()
            out = ACTION_TABLE_90[idxs].copy()
            self._prev_actions[:] = out
            return out
        if self.kind == "nexto":
            nbot: NextoBot = self._bots[0]
            qs, kvs, ms = [], [], []
            for i, lp in enumerate(player_indices):
                q, kv, m = nbot.build_obs(state, lp, prev_action=self._prev_actions[i])
                qs.append(q)
                kvs.append(kv)
                ms.append(m)
            with torch.inference_mode():
                logits, _ = nbot.actor((torch.cat(qs, dim=0), torch.cat(kvs, dim=0), torch.cat(ms, dim=0)))
                idxs = logits.reshape(len(player_indices), -1).argmax(dim=-1).cpu().numpy()
            out = ACTION_TABLE_90[idxs].copy()
            self._prev_actions[:] = out
            return out
        out = np.zeros((len(player_indices), 8), dtype=np.float32)
        for i, lp in enumerate(player_indices):
            out[i] = policy_act_controls(self._bots[0], state, lp, entities[lp], entity_mask[lp], action_mask[lp])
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


def _resolve_device(device: str) -> torch.device:
    d = str(device or "auto").strip().lower()
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(d)


def _parse_pair_spec(raw: str) -> tuple[int, str]:
    """Parse `1v1:chronos` / `2v2/ripple` / `3:galactus` into `(mode_int, opp_str)`."""
    s = raw.strip().lower().replace("/", ":")
    if ":" not in s:
        raise ValueError(f"Expected pair spec like `2v2:ripple`, got {raw!r}")
    m_raw, opp = s.split(":", 1)
    m_raw = m_raw.strip()
    if m_raw.endswith(f"v{m_raw[0]}") and len(m_raw) == 3 and m_raw[0] in ("1", "2", "3"):
        mode = int(m_raw[0])
    elif m_raw in ("1", "2", "3"):
        mode = int(m_raw)
    else:
        raise ValueError(f"Invalid mode in pair spec {raw!r}; expected 1v1/2v2/3v3 or 1/2/3")
    opp = opp.strip()
    if opp not in ("nexto", "ripple", "galactus", "chronos"):
        raise ValueError(f"Invalid opponent in pair spec {raw!r}")
    return mode, opp


def _resolve_eval_plan(args: argparse.Namespace) -> tuple[list[tuple[int, str]], list[str]]:
    """Return `(selected_pairs, warnings)` applying `--profile`, `--only-pairs`, `--skip-pairs`."""
    modes = list(dict.fromkeys(int(m) for m in args.modes))
    opps = list(dict.fromkeys(str(o).lower() for o in args.opponents))
    profile = str(getattr(args, "profile", "full") or "full").strip().lower()

    if profile == "1v1-only":
        modes = [m for m in modes if m == 1] or [1]
    elif profile == "frontier":
        opps = [o for o in opps if o != "nexto"]
    elif profile == "fast-gpu":
        opps = [o for o in opps if o != "ripple"]
    elif profile == "ripple-ood":
        opps = ["ripple"]

    pairs: list[tuple[int, str]] = [(m, o) for m in modes for o in opps]
    only_raw = getattr(args, "only_pairs", None) or []
    if only_raw:
        allow = {_parse_pair_spec(r) for r in only_raw}
        pairs = [p for p in pairs if p in allow]
    skip_raw = getattr(args, "skip_pairs", None) or []
    if skip_raw:
        deny = {_parse_pair_spec(r) for r in skip_raw}
        pairs = [p for p in pairs if p not in deny]

    warns: list[str] = []
    if int(args.seed_pairs) < 8:
        warns.append(
            f"[WARN] --seed-pairs={args.seed_pairs} ({2*int(args.seed_pairs)}g/matchup) is below "
            "AGENTS.md statistical floor (seed_pairs>=8 / >=16g)."
        )
    pair_set = set(pairs)
    missing_ood = [m for m in (2, 3) if (m in modes or profile == "fast-gpu") and (m, "ripple") not in pair_set]
    if missing_ood or ("ripple" not in {o for _, o in pairs} and profile != "1v1-only"):
        warns.append(
            "[WARN] Skipping held-out OOD Ripple in 2v2/3v3 removes out-of-distribution generalization signal; "
            "keep Ripple 2v2/3v3 for final promotion gates!"
        )
    if float(args.regulation_seconds) < 300.0:
        warns.append(
            f"[INFO] regulation={args.regulation_seconds:.0f}s vs 300s saves ~{100.0*(1.0 - float(args.regulation_seconds)/300.0):.0f}% "
            "wall time per game with slightly higher draw rate in low-scoring 3v3."
        )
    return pairs, warns


def _estimate_wall_seconds_32vcpu_5080(
    pairs: list[tuple[int, str]],
    n_cands: int,
    seed_pairs: int,
    regulation_seconds: float,
    device_type: str,
) -> float:
    """Rough throughput model for 32-vCPU Ryzen 7950X + RTX 5080 vs legacy CPU."""
    scale = float(regulation_seconds) / 300.0
    n_games_per_pair = 2 * int(seed_pairs) * max(1, n_cands)
    if device_type == "cuda":
        # GPU-batched 15Hz opponents (~0.10-0.18s/game at 300s) + GPU-assisted parallel Ripple (~0.35-0.65s/game)
        per_game = {
            (1, "chronos"): 0.12, (2, "chronos"): 0.16, (3, "chronos"): 0.22,
            (1, "galactus"): 0.15, (2, "galactus"): 0.20, (3, "galactus"): 0.28,
            (1, "nexto"): 0.22, (2, "nexto"): 0.30, (3, "nexto"): 0.40,
            (1, "ripple"): 0.38, (2, "ripple"): 0.50, (3, "ripple"): 0.65,
        }
    else:
        per_game = {
            (1, "chronos"): 0.45, (2, "chronos"): 0.70, (3, "chronos"): 1.00,
            (1, "galactus"): 0.60, (2, "galactus"): 0.95, (3, "galactus"): 1.35,
            (1, "nexto"): 0.65, (2, "nexto"): 1.00, (3, "nexto"): 1.40,
            (1, "ripple"): 0.70, (2, "ripple"): 0.95, (3, "ripple"): 1.30,
        }
    return sum(per_game.get(p, 0.8) * n_games_per_pair * scale for p in pairs)


class _RemoteAgudoTeam:
    """Worker-side Agudo team proxy sending batched team observations to the main GPU server."""

    def __init__(self, spec_id: int, team_size: int, pad_dim: int, conn: Any, tick_skip: int = 8, action_delay: int = 7) -> None:
        self.spec_id = int(spec_id)
        self.team_size = int(team_size)
        self.pad_dim = int(pad_dim)
        self.conn = conn
        self.tick_skip = int(tick_skip)
        self.action_delay = int(action_delay)

    def reset(self) -> None:
        pass

    def act_team(
        self,
        state: dict[str, Any],
        player_indices: list[int],
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> np.ndarray:
        del state
        dyn_np = entities[player_indices, :8, :].contiguous().numpy()
        pads_np = entities[player_indices, 8:, : self.pad_dim].contiguous().numpy()
        em_np = entity_mask[player_indices, :8].contiguous().numpy()
        am_np = action_mask[player_indices].contiguous().numpy()
        self.conn.send(("INFER", self.spec_id, dyn_np, pads_np, em_np, am_np))
        return self.conn.recv()


def _ripple_gpu_worker_main(
    jobs: list[dict[str, Any]],
    cand_meta: dict[str, tuple[int, int, int, int]],
    child_conn: Any,
) -> None:
    """Worker process running Ripple CPU games while offloading Agudo EntityTx inference over Pipe."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    try:
        local_cache: dict[tuple[str, str, int], Any] = {}
        for job in jobs:
            t0 = time.perf_counter()
            repo_root = Path(job["repo_root"])
            team_size = int(job["team_size"])
            seed = int(job["seed"])
            side = int(job["side"])

            def _get_team(kind: str, spec: str, s: int) -> Any:
                key = (kind, spec, team_size)
                t = local_cache.get(key)
                if t is None:
                    if kind == "agudo" and spec in cand_meta:
                        sid, pad_dim, t_skip, a_delay = cand_meta[spec]
                        t = _RemoteAgudoTeam(sid, team_size, pad_dim, child_conn, t_skip, a_delay)
                    else:
                        t = _TeamPolicy(kind, spec, team_size, repo_root, s)
                    local_cache[key] = t
                return t

            team_a = _get_team(job["a_kind"], job["a_spec"], seed)
            team_b = _get_team(job["b_kind"], job["b_spec"], seed + 13)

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
            res = {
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
            child_conn.send(("RESULT", res))
        child_conn.send(("DONE", None))
    except BaseException:
        try:
            child_conn.send(("ERR", traceback.format_exc()))
        except Exception:
            pass
    finally:
        try:
            child_conn.close()
        except Exception:
            pass


def _run_ripple_jobs_batched_server(
    jobs: list[dict[str, Any]],
    *,
    workers: int,
    device: torch.device,
    entity_cache: dict[str, EntityTxPolicy],
    t_start: float,
    total_jobs_overall: int,
    done_offset: int,
) -> list[dict[str, Any]]:
    """Run Ripple CPU games across parallel workers while batching Agudo inference on `device`."""
    if not jobs:
        return []

    agudo_specs = sorted({j[k] for j in jobs for k in ("a_spec", "b_spec") if j[k[:-5] + "_kind"] == "agudo"})
    gpu_policies: dict[int, EntityTxPolicy] = {}
    cand_meta: dict[str, tuple[int, int, int, int]] = {}
    for sid, spec in enumerate(agudo_specs):
        pol = entity_cache.get(spec)
        if pol is None:
            pol = EntityTxPolicy(spec, device=device, deterministic=True)
            entity_cache[spec] = pol
        t_skip, a_delay = policy_cadence(pol, default_tick_skip=8, default_action_delay=7)
        gpu_policies[sid] = pol
        cand_meta[spec] = (sid, pol._pad_dim, t_skip, a_delay)

    n_workers = max(1, min(len(jobs), int(workers)))
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
    for i, j in enumerate(jobs):
        buckets[i % n_workers].append(j)
    buckets = [b for b in buckets if b]

    ctx = multiprocessing.get_context("spawn")
    procs: list[Any] = []
    parent_conns: list[Any] = []
    for b in buckets:
        p_conn, c_conn = ctx.Pipe(duplex=True)
        p = ctx.Process(target=_ripple_gpu_worker_main, args=(b, cand_meta, c_conn))
        p.start()
        c_conn.close()
        procs.append(p)
        parent_conns.append(p_conn)

    results: list[dict[str, Any]] = []
    report_every = max(1, total_jobs_overall // 20)
    active = {conn: idx for idx, conn in enumerate(parent_conns)}
    try:
        while active:
            ready = list(multiprocessing.connection.wait(list(active.keys())))
            if len(ready) < len(active):
                extra = multiprocessing.connection.wait(
                    [c for c in active.keys() if c not in ready], timeout=0.00015
                )
                if extra:
                    ready.extend(extra)

            infer_batches: dict[int, list[tuple[Any, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
            for conn in ready:
                try:
                    msg = conn.recv()
                except EOFError as exc:
                    w_idx = active.pop(conn)
                    raise RuntimeError(f"Ripple worker {w_idx} closed pipe unexpectedly") from exc
                mkind = msg[0]
                if mkind == "INFER":
                    _, sid, d_np, p_np, em_np, am_np = msg
                    infer_batches.setdefault(sid, []).append((conn, int(d_np.shape[0]), d_np, p_np, em_np, am_np))
                elif mkind == "RESULT":
                    res = msg[1]
                    results.append(res)
                    done_now = done_offset + len(results)
                    if done_now % report_every == 0 or done_now == total_jobs_overall:
                        elapsed = time.perf_counter() - t_start
                        rate = done_now / max(elapsed, 1e-6)
                        eta = (total_jobs_overall - done_now) / max(rate, 1e-6)
                        print(
                            f"  progress {done_now}/{total_jobs_overall} ({100.0*done_now/total_jobs_overall:.1f}%) | "
                            f"elapsed={elapsed:.1f}s | eta={eta:.1f}s | last={res['mode']} "
                            f"{res['a_name']} vs {res['b_name']} {res['a_goals']}-{res['b_goals']} "
                            f"(OP {res['a_op']}-{res['b_op']}, {res['wall_s']:.1f}s)",
                            flush=True,
                        )
                elif mkind == "ERR":
                    w_idx = active.pop(conn)
                    raise RuntimeError(f"Ripple worker {w_idx} error:\n{msg[1]}")
                elif mkind == "DONE":
                    active.pop(conn)

            for sid, reqs in infer_batches.items():
                pol = gpu_policies[sid]
                if len(reqs) == 1:
                    conn, _, d_np, p_np, em_np, am_np = reqs[0]
                    ctrls = pol.act_batch_controls_split(
                        torch.from_numpy(d_np),
                        torch.from_numpy(p_np),
                        torch.from_numpy(em_np),
                        torch.from_numpy(am_np),
                    )
                    conn.send(ctrls)
                else:
                    d_t = torch.from_numpy(np.concatenate([r[2] for r in reqs], axis=0))
                    p_t = torch.from_numpy(np.concatenate([r[3] for r in reqs], axis=0))
                    em_t = torch.from_numpy(np.concatenate([r[4] for r in reqs], axis=0))
                    am_t = torch.from_numpy(np.concatenate([r[5] for r in reqs], axis=0))
                    ctrls = pol.act_batch_controls_split(d_t, p_t, em_t, am_t)
                    off = 0
                    for conn, sz, *_ in reqs:
                        conn.send(ctrls[off : off + sz].copy())
                        off += sz
    finally:
        for conn in parent_conns:
            try:
                conn.close()
            except Exception:
                pass
        for p in procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)
    return results


@torch.inference_mode()
def _run_15hz_batched_matchups(
    matchups: list[dict[str, Any]],
    *,
    team_size: int,
    opp_kind: str,
    seed_pairs: int,
    regulation_seconds: float,
    kickoff_window_seconds: float,
    workers: int,
    device: torch.device,
    entity_cache: dict[str, EntityTxPolicy],
    ext_cache: dict[str, Any],
    repo_root: Path,
) -> list[dict[str, Any]]:
    """Run all `matchups` for `(team_size, opp_kind)` in lockstep paired SimGroups on GPU/CPU."""
    if not matchups:
        return []
    t0 = time.perf_counter()
    n_pairs = max(1, int(seed_pairs))
    ts = int(team_size)
    ppa = 2 * ts
    total_steps = max(1, int(round(float(regulation_seconds) * 15.0)))
    ko_steps = int(round(float(kickoff_window_seconds) * 15.0))
    step_dt = 8.0 / 120.0
    nb = device.type == "cuda"

    # Allocate 2 paired SimGroups (side=0: A=Blue, side=1: A=Orange) per matchup
    n_grps = 2 * len(matchups)
    t_per_grp = max(1, min(n_pairs, max(1, int(workers) // max(1, n_grps))))
    grps: list[Any] = []
    bufs: list[Any] = []
    raw_bufs: list[RawStateBuffers] = []
    grp_meta: list[tuple[int, int]] = []  # (matchup_idx, side)

    for mi, m in enumerate(matchups):
        for side in (0, 1):
            grp, buf = make_sim_group(
                num_arenas=n_pairs,
                team_size=ts,
                base_seed=int(m["base_seed"]),
                num_threads=t_per_grp,
                tick_skip=8,
                action_delay=7,
                no_touch_seconds=0.0,
                max_episode_seconds=0.0,
                collision_meshes_dir=repo_root / "assets",
                pin_memory=nb,
                use_direct_controls=True,
            )
            grp.reset_all()
            grps.append(grp)
            bufs.append(buf)
            raw_bufs.append(RawStateBuffers(grp, pin_memory=nb))
            grp_meta.append((mi, side))

    if not all(rb.supported for rb in raw_bufs):
        raise RuntimeError("SimGroup.fill_raw_states is required for batched 15Hz gauntlet")

    # Resolve/cache models once
    left_models: dict[int, Any] = {}
    for mi, m in enumerate(matchups):
        ak, aspec = m["a_kind"], m["a_spec"]
        if ak == "agudo":
            pol = entity_cache.get(aspec)
            if pol is None:
                pol = EntityTxPolicy(aspec, device=device, deterministic=True)
                entity_cache[aspec] = pol
            left_models[mi] = ("agudo", pol)
        else:
            left_models[mi] = (ak, _get_cached_ext_model(ak, device, ext_cache, repo_root))

    opp_model = _get_cached_ext_model(opp_kind, device, ext_cache, repo_root)
    opp_device = opp_model.device if hasattr(opp_model, "device") else device
    mirror_t = ACTION90_MIRROR_X_T.to(opp_device)
    cmn_to_canon_opp = raw_bufs[0].cmn_to_canon.to(opp_device)
    gal_pred = BatchedGalactusBallPredictor(repo_root / "assets") if opp_kind == "galactus" else None
    left_gal_preds = {
        mi: BatchedGalactusBallPredictor(repo_root / "assets")
        for mi, m in enumerate(matchups)
        if m["a_kind"] == "galactus"
    }

    blue_idx = torch.tensor([a * ppa + lp for a in range(n_pairs) for lp in range(ts)], dtype=torch.long)
    orange_idx = torch.tensor([a * ppa + lp for a in range(n_pairs) for lp in range(ts, ppa)], dtype=torch.long)
    n_half = int(blue_idx.numel())

    # Arena/player index vectors for combined opponent forward pass across all `n_grps`
    opp_a_list = []
    opp_p_list = []
    for gi, (_, side) in enumerate(grp_meta):
        a_off = gi * n_pairs
        lps = range(ts, ppa) if side == 0 else range(0, ts)
        for a in range(n_pairs):
            for lp in lps:
                opp_a_list.append(a_off + a)
                opp_p_list.append(lp)
    opp_arena_idxs_cpu = torch.tensor(opp_a_list, dtype=torch.long)
    opp_player_idxs_cpu = torch.tensor(opp_p_list, dtype=torch.long)
    opp_arena_idxs_dev = opp_arena_idxs_cpu.to(opp_device)
    opp_player_idxs_dev = opp_player_idxs_cpu.to(opp_device)

    n_games_total = n_grps * n_pairs
    ag = np.zeros(n_games_total, dtype=np.int64)
    og = np.zeros(n_games_total, dtype=np.int64)
    ako = np.zeros(n_games_total, dtype=np.int64)
    oko = np.zeros(n_games_total, dtype=np.int64)
    aop = np.zeros(n_games_total, dtype=np.int64)
    oop = np.zeros(n_games_total, dtype=np.int64)
    steps_since_ko = np.zeros(n_games_total, dtype=np.int64)
    trackers = [BehavioralTracker(team_size=ts) for _ in range(n_games_total)]

    try:
        for _ in range(total_steps):
            for gi in range(n_grps):
                raw_bufs[gi].capture(grps[gi])
                b_np = raw_bufs[gi].ball.numpy()
                c_np = raw_bufs[gi].cars.numpy()
                g_off = gi * n_pairs
                for a in range(n_pairs):
                    trackers[g_off + a].observe_raw(b_np[a], c_np[a], step_dt)

            # Left-side (Agudo or external) inference per matchup (batch = 2 * n_pairs * ts)
            for mi in range(len(matchups)):
                gi0 = 2 * mi
                gi1 = gi0 + 1
                ak, amod = left_models[mi]
                if ak == "agudo":
                    ent_l = torch.cat([bufs[gi0].entities[blue_idx], bufs[gi1].entities[orange_idx]], dim=0)
                    em_l = torch.cat([bufs[gi0].entity_mask[blue_idx], bufs[gi1].entity_mask[orange_idx]], dim=0)
                    am_l = torch.cat([bufs[gi0].action_mask[blue_idx], bufs[gi1].action_mask[orange_idx]], dim=0)
                    ctrls_l = amod.act_batch_controls(ent_l, em_l, am_l)
                    ctrls_l_t = torch.from_numpy(ctrls_l)
                    bufs[gi0].controls[blue_idx] = ctrls_l_t[:n_half]
                    bufs[gi1].controls[orange_idx] = ctrls_l_t[n_half:]
                else:
                    l_ball = torch.cat([raw_bufs[gi0].ball, raw_bufs[gi1].ball], dim=0)
                    l_cars = torch.cat([raw_bufs[gi0].cars, raw_bufs[gi1].cars], dim=0)
                    l_pads = torch.cat([raw_bufs[gi0].pads_canon, raw_bufs[gi1].pads_canon], dim=0)
                    l_am = torch.cat([bufs[gi0].action_mask[blue_idx], bufs[gi1].action_mask[orange_idx]], dim=0)
                    l_a_idxs = torch.tensor(
                        [a for a in range(n_pairs) for _ in range(ts)]
                        + [n_pairs + a for a in range(n_pairs) for _ in range(ts)],
                        dtype=torch.long,
                    )
                    l_p_idxs = torch.tensor(
                        [lp for _ in range(n_pairs) for lp in range(ts)]
                        + [lp for _ in range(n_pairs) for lp in range(ts, ppa)],
                        dtype=torch.long,
                    )
                    ctrls_l_t = _infer_ext_batch(
                        ak, amod, l_ball, l_cars, l_pads, raw_bufs[0].cmn_to_canon,
                        l_a_idxs, l_p_idxs, l_am,
                        ACTION90_MIRROR_X_T.to(amod.device if hasattr(amod, "device") else device),
                        gal_pred=left_gal_preds.get(mi),
                    )
                    bufs[gi0].controls[blue_idx] = ctrls_l_t[:n_half]
                    bufs[gi1].controls[orange_idx] = ctrls_l_t[n_half:]

            # Combined right-side (opponent) forward pass across ALL matchups in this mode
            ball_all_cpu = torch.cat([rb.ball for rb in raw_bufs], dim=0)
            cars_all_cpu = torch.cat([rb.cars for rb in raw_bufs], dim=0)
            pads_all_cpu = torch.cat([rb.pads_canon for rb in raw_bufs], dim=0)
            opp_am_cpu = torch.cat(
                [
                    bufs[gi].action_mask[orange_idx if side == 0 else blue_idx]
                    for gi, (_, side) in enumerate(grp_meta)
                ],
                dim=0,
            )
            ctrls_opp_t = _infer_ext_batch(
                opp_kind,
                opp_model,
                ball_all_cpu,
                cars_all_cpu,
                pads_all_cpu,
                cmn_to_canon_opp,
                opp_arena_idxs_dev if opp_device.type == "cuda" else opp_arena_idxs_cpu,
                opp_player_idxs_dev if opp_device.type == "cuda" else opp_player_idxs_cpu,
                opp_am_cpu,
                mirror_t,
                gal_pred=gal_pred,
            )
            off = 0
            for gi, (_, side) in enumerate(grp_meta):
                idx_slot = orange_idx if side == 0 else blue_idx
                bufs[gi].controls[idx_slot] = ctrls_opp_t[off : off + n_half]
                off += n_half

            for g in grps:
                g.step_first_half_async()
            for g in grps:
                g.sync()
            for g in grps:
                g.step_second_half_async()
            for g in grps:
                g.sync()

            steps_since_ko += 1
            for gi, (_, side) in enumerate(grp_meta):
                t_arr = bufs[gi].terminals[0::ppa].numpy()
                if np.any(t_arr == TERMINAL_NORMAL):
                    r_arr = bufs[gi].rewards[0::ppa, 0].numpy()
                    g_off = gi * n_pairs
                    for a in np.nonzero(t_arr == TERMINAL_NORMAL)[0]:
                        ai = int(a)
                        gid = g_off + ai
                        is_ko = steps_since_ko[gid] <= ko_steps
                        rb = float(r_arr[ai])
                        # In side=0: Blue is A, Orange is B; in side=1: Blue is B, Orange is A
                        if rb > 0.0:
                            if side == 0:
                                ag[gid] += 1
                                ako[gid] += int(is_ko)
                                aop[gid] += int(not is_ko)
                            else:
                                og[gid] += 1
                                oko[gid] += int(is_ko)
                                oop[gid] += int(not is_ko)
                            trackers[gid].on_goal(0)
                        elif rb < 0.0:
                            if side == 0:
                                og[gid] += 1
                                oko[gid] += int(is_ko)
                                oop[gid] += int(not is_ko)
                            else:
                                ag[gid] += 1
                                ako[gid] += int(is_ko)
                                aop[gid] += int(not is_ko)
                            trackers[gid].on_goal(1)
                        else:
                            trackers[gid].reset_kickoff()
                        steps_since_ko[gid] = 0
                        if gal_pred is not None and gal_pred._age_ticks is not None:
                            gal_pred._age_ticks[gid] = 10_000
                        lgp = left_gal_preds.get(gi // 2)
                        if lgp is not None and lgp._age_ticks is not None:
                            lgp._age_ticks[(gi % 2) * n_pairs + ai] = 10_000
    finally:
        del grps, bufs, raw_bufs

    wall_tot = round(time.perf_counter() - t0, 2)
    per_game_wall = round(wall_tot / max(1, n_games_total), 2)
    out_rows: list[dict[str, Any]] = []
    for gi, (mi, side) in enumerate(grp_meta):
        m = matchups[mi]
        g_off = gi * n_pairs
        for a in range(n_pairs):
            gid = g_off + a
            ag_i, bg_i = int(ag[gid]), int(og[gid])
            out_rows.append(
                {
                    "mode": f"{ts}v{ts}",
                    "team_size": ts,
                    "a_name": m["a_name"],
                    "b_name": m["b_name"],
                    "pair_idx": a,
                    "seed": int(m["base_seed"]) + a,
                    "side": side,
                    "a_goals": ag_i,
                    "b_goals": bg_i,
                    "a_ko": int(ako[gid]),
                    "b_ko": int(oko[gid]),
                    "a_op": int(aop[gid]),
                    "b_op": int(oop[gid]),
                    "a_score": 0.5 if ag_i == bg_i else float(ag_i > bg_i),
                    "wall_s": per_game_wall,
                    "behavioral_raw": trackers[gid].export_raw(),
                }
            )
    return out_rows


def _get_cached_ext_model(
    kind: str,
    device: torch.device,
    ext_cache: dict[str, Any],
    repo_root: Path,
) -> Any:
    bot = ext_cache.get(kind)
    if bot is not None:
        return bot
    tp = repo_root / "third_party_bots"
    if kind == "chronos":
        bot = ChronosBot(tp / "chronos", device=device)
    elif kind == "galactus":
        bot = GalactusBot(tp / "galactus", device=device, collision_meshes_dir=repo_root / "assets")
    elif kind == "nexto":
        bot = NextoBot(tp / "nexto" / "nexto-model.pt", device="cpu")
    else:
        raise ValueError(f"Unsupported 15Hz external kind: {kind!r}")
    ext_cache[kind] = bot
    return bot


def _infer_ext_batch(
    kind: str,
    model: Any,
    ball_cpu: torch.Tensor,
    cars_cpu: torch.Tensor,
    pads_can_cpu: torch.Tensor,
    cmn_to_canon: torch.Tensor,
    arena_idxs: torch.Tensor,
    player_idxs: torch.Tensor,
    am_cpu: torch.Tensor,
    mirror_t: torch.Tensor,
    *,
    gal_pred: BatchedGalactusBallPredictor | None,
) -> torch.Tensor:
    dev = model.device if hasattr(model, "device") else torch.device("cpu")
    nb = dev.type == "cuda"
    if kind == "nexto":
        pads_cmn = pads_can_cpu.index_select(1, cmn_to_canon.cpu())
        q, kv, m = build_nexto_obs_batch(ball_cpu, cars_cpu, pads_cmn, arena_idxs.cpu(), player_idxs.cpu())
        out, _ = model.actor((q, kv, m))
        logits = out.reshape(int(arena_idxs.shape[0]), -1)
        logits = logits.masked_fill(~am_cpu.bool(), -1e9)
        idxs = logits.argmax(dim=-1).cpu().numpy()
        return torch.from_numpy(ACTION_TABLE_90[idxs].copy())

    ball_d = ball_cpu.to(dev, non_blocking=nb)
    cars_d = cars_cpu.to(dev, non_blocking=nb)
    pads_cmn_d = pads_can_cpu.to(dev, non_blocking=nb).index_select(1, cmn_to_canon.to(dev))
    am_d = am_cpu.to(dev, non_blocking=nb).bool()

    if kind == "chronos":
        obs, mx = build_chronos_obs_batch(ball_d, cars_d, pads_cmn_d, arena_idxs, player_idxs)
        logits = model.policy(model.shared_head(obs)).float()
        logits = torch.where(mx.unsqueeze(-1), logits.index_select(1, mirror_t), logits)
        logits = logits.masked_fill(~am_d, -1e9)
        idxs = logits.argmax(dim=-1).cpu().numpy()
        return torch.from_numpy(ACTION_TABLE_90[idxs].copy())

    if kind == "galactus":
        pred = gal_pred if gal_pred is not None else BatchedGalactusBallPredictor(REPO_ROOT / "assets")
        bp = pred.update(ball_cpu, step_ticks=8).to(dev, non_blocking=nb)
        obs = build_galactus_obs_batch(ball_d, cars_d, pads_cmn_d, bp, arena_idxs, player_idxs)
        logits = model.policy(model.shared_head(obs)).float()
        logits = logits.masked_fill(~am_d, -1e9)
        idxs = logits.argmax(dim=-1).cpu().numpy()
        return torch.from_numpy(ACTION_TABLE_90[idxs].copy())

    raise ValueError(f"Unsupported 15Hz external kind: {kind!r}")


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
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument(
        "--profile",
        type=str,
        default="full",
        choices=["full", "frontier", "fast-gpu", "ripple-ood", "1v1-only"],
        help="Selective preset (`fast-gpu` skips CPU Ripple; `ripple-ood` runs held-out Ripple only).",
    )
    ap.add_argument(
        "--only-pairs",
        nargs="+",
        default=None,
        help="Optional allowlist of `mode:opp` pairs (e.g. `2v2:ripple 3v3:ripple 2v2:galactus`).",
    )
    ap.add_argument(
        "--skip-pairs",
        nargs="+",
        default=None,
        help="Optional exclusion list of `mode:opp` pairs (e.g. `1v1:ripple 1v1:galactus 1v1:chronos`).",
    )
    ap.add_argument(
        "--h2h-gate-ref",
        type=str,
        default=None,
        help="Optional `label=bundle_path` reference for fast GPU H2H pre-screen before external gauntlet.",
    )
    ap.add_argument("--h2h-gate-modes", nargs="+", type=int, default=None, choices=[1, 2, 3])
    ap.add_argument("--h2h-gate-seed-pairs", type=int, default=15, help="15 seed pairs = 30g/mode (AGENTS.md floor)")
    ap.add_argument("--h2h-gate-min-wr", type=float, default=0.50, help="Min mean H2H winrate to advance to external eval")
    ap.add_argument("--train-sps", type=float, default=151000.0, help="Reference training SPS for step-cost reporting")
    ap.add_argument("--dry-run", action="store_true", help="Print planned pair matrix, warnings, and step cost then exit")
    ap.add_argument("--include-external-h2h", action="store_true", help="Also play external vs external per mode")
    ap.add_argument("--json-out", type=str, required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.perf_counter()
    device = _resolve_device(args.device)

    cands: list[tuple[str, str]] = []
    for raw in args.candidates:
        if "=" not in raw:
            raise ValueError(f"Expected label=path, got {raw!r}")
        lbl, path = raw.split("=", 1)
        if not Path(path).is_dir():
            raise FileNotFoundError(f"Candidate bundle not found: {path}")
        cands.append((lbl.strip(), path.strip()))

    selected_pairs, plan_warnings = _resolve_eval_plan(args)
    if not selected_pairs:
        raise ValueError("No (mode, opponent) pairs remain after applying --profile / --only-pairs / --skip-pairs")

    active_modes = sorted({m for m, _ in selected_pairs})
    active_opps = list(dict.fromkeys(o for _, o in selected_pairs))
    est_s = _estimate_wall_seconds_32vcpu_5080(
        selected_pairs, len(cands), int(args.seed_pairs), float(args.regulation_seconds), device.type
    )
    est_m_steps = est_s * float(args.train_sps) / 1e6
    n_ext_h2h_pairs = 0
    if args.include_external_h2h:
        for m in active_modes:
            m_opps = [o for mm, o in selected_pairs if mm == m]
            n_ext_h2h_pairs += len(m_opps) * (len(m_opps) - 1) // 2
    total_planned_games = (len(selected_pairs) * len(cands) + n_ext_h2h_pairs) * 2 * int(args.seed_pairs)

    print(
        f"Multi-mode External Gauntlet: {total_planned_games} planned games | "
        f"device={device} | profile={args.profile} | pairs={[f'{m}v{m}:{o}' for m, o in selected_pairs]} | "
        f"candidates={[c[0] for c in cands]} | seed_pairs={args.seed_pairs} ({2*args.seed_pairs}g/matchup) | "
        f"reg={args.regulation_seconds:.0f}s | workers={args.workers} | "
        f"est_32vcpu_5080={est_s:.1f}s (~{est_m_steps:.1f}M train steps @ {args.train_sps/1e3:.0f}k SPS)",
        flush=True,
    )
    for w in plan_warnings:
        print(f"  {w}", flush=True)

    if args.dry_run:
        return

    # Optional fast GPU H2H preflight gate before launching full external gauntlet
    h2h_preflight: dict[str, Any] = {}
    if args.h2h_gate_ref:
        if "=" not in args.h2h_gate_ref:
            raise ValueError(f"Expected label=path for --h2h-gate-ref, got {args.h2h_gate_ref!r}")
        ref_lbl, ref_path = args.h2h_gate_ref.split("=", 1)
        ref_lbl, ref_path = ref_lbl.strip(), ref_path.strip()
        if not Path(ref_path).is_dir():
            raise FileNotFoundError(f"H2H gate reference bundle not found: {ref_path}")
        gate_modes = list(dict.fromkeys(args.h2h_gate_modes or active_modes))
        if int(args.h2h_gate_seed_pairs) < 15:
            print(
                f"  [WARN] --h2h-gate-seed-pairs={args.h2h_gate_seed_pairs} (<30g/mode) is below AGENTS.md 30g H2H floor.",
                flush=True,
            )
        ev_ctx = BatchedEvalContext(device=str(device), sim_threads=int(args.workers), use_bf16=(device.type == "cuda"), repo_root=REPO_ROOT)
        kept_cands: list[tuple[str, str]] = []
        for ci, (lbl, path) in enumerate(cands):
            if Path(path).resolve() == Path(ref_path).resolve():
                kept_cands.append((lbl, path))
                continue
            per_mode_h2h: dict[str, Any] = {}
            wrs: list[float] = []
            for gm in gate_modes:
                ev = ev_ctx.eval_matchup(
                    bundle=path,
                    opp_spec=ref_path,
                    team_size=gm,
                    seed_pairs=int(args.h2h_gate_seed_pairs),
                    regulation_seconds=min(180.0, float(args.regulation_seconds)),
                    base_seed=int(args.base_seed) + gm * 10_000 + ci * 100,
                )
                per_mode_h2h[f"{gm}v{gm}"] = ev
                wrs.append(float(ev["winrate"]))
            mean_wr = sum(wrs) / max(1, len(wrs))
            passed = mean_wr >= float(args.h2h_gate_min_wr)
            h2h_preflight[lbl] = {"ref": ref_lbl, "mean_winrate": round(mean_wr, 4), "passed": passed, "by_mode": per_mode_h2h}
            status = "PASS" if passed else "SKIP_EXT"
            print(f"  [H2H-GATE] {lbl} vs {ref_lbl}: mean_wr={mean_wr*100:.1f}% (min={args.h2h_gate_min_wr*100:.1f}%) -> {status}", flush=True)
            if passed:
                kept_cands.append((lbl, path))
        cands = kept_cands

    results: list[dict[str, Any]] = []
    entity_cache: dict[str, EntityTxPolicy] = {}
    ext_cache: dict[str, Any] = {}
    ripple_jobs: list[dict[str, Any]] = []
    batched_groups: dict[tuple[int, str], list[dict[str, Any]]] = {}
    fallback_jobs: list[dict[str, Any]] = []

    if cands:
        # Check candidate cadences once (non-15Hz candidates route safely to worker fallback)
        cand_cadences: dict[str, tuple[int, int]] = {}
        for _, path in cands:
            if path not in cand_cadences:
                pol = EntityTxPolicy(path, device=device, deterministic=True)
                entity_cache[path] = pol
                cand_cadences[path] = policy_cadence(pol, default_tick_skip=8, default_action_delay=7)

        opp_idx_map = {o: idx for idx, o in enumerate(args.opponents)}
        for mode, opp in selected_pairs:
            oi = opp_idx_map.get(opp, 0)
            for lbl, path in cands:
                m_seed = int(args.base_seed) + mode * 100_000 + oi * 10_000
                if opp == "ripple" or cand_cadences[path] != (8, 7):
                    for pi in range(int(args.seed_pairs)):
                        seed = m_seed + pi * 97
                        for side in (0, 1):
                            ripple_jobs.append(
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
                else:
                    batched_groups.setdefault((mode, opp), []).append(
                        {
                            "a_name": lbl,
                            "a_kind": "agudo",
                            "a_spec": path,
                            "b_name": f"external_{opp}",
                            "base_seed": m_seed,
                        }
                    )

        if args.include_external_h2h:
            for mode in active_modes:
                m_opps = [o for mm, o in selected_pairs if mm == mode]
                for ei in range(len(m_opps)):
                    for ej in range(ei + 1, len(m_opps)):
                        opp_a, opp_b = m_opps[ei], m_opps[ej]
                        m_seed = int(args.base_seed) + mode * 100_000 + (80 + ei * 4 + ej) * 1000
                        if "ripple" in (opp_a, opp_b):
                            for pi in range(int(args.seed_pairs)):
                                seed = m_seed + pi * 97
                                for side in (0, 1):
                                    ripple_jobs.append(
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
                        else:
                            batched_groups.setdefault((mode, opp_a), []).append(
                                {
                                    "a_name": f"external_{opp_b}",
                                    "a_kind": opp_b,
                                    "a_spec": opp_b,
                                    "b_name": f"external_{opp_a}",
                                    "base_seed": m_seed,
                                }
                            )

    # 1) Fast batched GPU/CPU execution for all 15Hz PyTorch matchups (Chronos, Galactus, Nexto)
    for (mode, opp), m_list in batched_groups.items():
        bt0 = time.perf_counter()
        rows = _run_15hz_batched_matchups(
            m_list,
            team_size=mode,
            opp_kind=opp,
            seed_pairs=int(args.seed_pairs),
            regulation_seconds=float(args.regulation_seconds),
            kickoff_window_seconds=float(args.kickoff_window_seconds),
            workers=int(args.workers),
            device=device,
            entity_cache=entity_cache,
            ext_cache=ext_cache,
            repo_root=REPO_ROOT,
        )
        results.extend(rows)
        print(
            f"  [BATCHED {mode}v{mode} vs {opp:8s}] {len(rows)} games finished in {time.perf_counter()-bt0:.1f}s ({device})",
            flush=True,
        )

    # 2) Ripple / non-15Hz matchups: LPT sort (heaviest 3v3 first) + GPU-batched Agudo server on CUDA
    def _weight(j: dict[str, Any]) -> int:
        has_rip = 2 if ("ripple" in (j["a_kind"], j["b_kind"])) else 1
        return -has_rip * int(j["team_size"])

    ripple_jobs.extend(fallback_jobs)
    ripple_jobs.sort(key=_weight)

    if ripple_jobs:
        if device.type == "cuda" and int(args.workers) > 1 and any(
            j["a_kind"] == "agudo" or j["b_kind"] == "agudo" for j in ripple_jobs
        ):
            r_rows = _run_ripple_jobs_batched_server(
                ripple_jobs,
                workers=int(args.workers),
                device=device,
                entity_cache=entity_cache,
                t_start=t0,
                total_jobs_overall=len(results) + len(ripple_jobs),
                done_offset=len(results),
            )
            results.extend(r_rows)
        elif int(args.workers) <= 1:
            for res in (_worker_game(j) for j in ripple_jobs):
                results.append(res)
        else:
            ctx = multiprocessing.get_context("spawn")
            done = len(results)
            tot_all = done + len(ripple_jobs)
            report_every = max(1, len(ripple_jobs) // 10)
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=max(1, min(len(ripple_jobs), int(args.workers))), mp_context=ctx
            ) as pool:
                futs = [pool.submit(_worker_game, j) for j in ripple_jobs]
                for idx_f, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    res = fut.result()
                    results.append(res)
                    done += 1
                    if idx_f % report_every == 0 or idx_f == len(ripple_jobs):
                        elapsed = time.perf_counter() - t0
                        rate = done / max(elapsed, 1e-6)
                        eta = (tot_all - done) / max(rate, 1e-6)
                        print(
                            f"  progress {done}/{tot_all} ({100.0*done/tot_all:.1f}%) | "
                            f"elapsed={elapsed:.1f}s | eta={eta:.1f}s | last={res['mode']} "
                            f"{res['a_name']} vs {res['b_name']} {res['a_goals']}-{res['b_goals']} "
                            f"(OP {res['a_op']}-{res['b_op']}, {res['wall_s']:.1f}s)",
                            flush=True,
                        )

    # Aggregate per mode and matchup + fit per-mode Bradley-Terry Elo anchored to external_nexto
    by_mode: dict[str, dict[str, Any]] = {}
    for mode in active_modes:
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
        "modes": [f"{m}v{m}" for m in active_modes],
        "profile": str(args.profile),
        "selected_pairs": [f"{m}v{m}:{o}" for m, o in selected_pairs],
        "candidates": dict(cands),
        "opponents": active_opps,
        "seed_pairs": int(args.seed_pairs),
        "regulation_seconds": float(args.regulation_seconds),
        "kickoff_window_seconds": float(args.kickoff_window_seconds),
        "total_games": len(results),
        "wall_seconds": wall_s,
        "step_cost_m": round(wall_s * float(args.train_sps) / 1e6, 2),
        "h2h_preflight": h2h_preflight,
        "by_mode": by_mode,
        "games": [{k: v for k, v in r.items() if k != "behavioral_raw"} for r in results],
    }
    out = Path(args.json_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out} ({len(results)} games in {wall_s:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
