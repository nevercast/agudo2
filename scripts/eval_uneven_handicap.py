#!/usr/bin/env python3
"""Isolated Uneven-Team Handicap Evaluator (1v2, 1v3, 2v3) for Post-Tier-2 London+ Benchmarks.

Uses Rust `sim_core.MatchSim(num_blue, num_orange)` directly — completely isolated from
equal-team Tier-2 Gauntlet configs/scripts so single-variable Tier-2 baselines are never
confounded.

For each `(handicap, opponent)` pair and seed pair `s in [0..seed_pairs-1]`:
  - Game A: Blue = Agudo (`n_agudo` cars) vs Orange = Opponent (`n_opp` cars)
  - Game B: Blue = Opponent (`n_opp` cars) vs Orange = Agudo (`n_agudo` cars)

Supports `london` (via 2-car ego+nearest-opponent 109-dim projection), `nexto`,
`ripple` (30 Hz native cadence), `galactus`, `chronos`, or another Agudo checkpoint
(`agudo:<bundle_path>`). Reports Winrate ± SE (95% CI), KO vs Open-Play goal splits,
paired Open-Play Goal Diff (95% CI), and behavioral telemetry.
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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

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
from rl.eval.bots import (
    ACTION90_MIRROR_X_T,
    ACTION_TABLE_90,
    ChronosBot,
    EntityTxPolicy,
    GalactusBot,
    LondonBot,
    NextoBot,
)
from rl.eval.ripple import RIPPLE_TICK_SKIP, RippleActionMode, RippleBot
from rl.eval.runner import policy_cadence
from sim_core import MatchSim

TICKS_PER_SEC = 120
KO_WINDOW_TICKS = int(6.0 * TICKS_PER_SEC)
ENTITY_COUNT = 42
ENTITY_DIM = 26
NUM_ACTIONS = 90


def parse_handicap(spec: str) -> tuple[int, int]:
    """Parse '1v2', '1v3', '2v3' -> (n_agudo, n_opp) with each in 1..3."""
    parts = spec.strip().lower().split("v")
    if len(parts) != 2:
        raise ValueError(f"Invalid handicap {spec!r}; expected e.g. '1v2', '1v3', '2v3'")
    n_a, n_b = int(parts[0]), int(parts[1])
    if not (1 <= n_a <= 3 and 1 <= n_b <= 3):
        raise ValueError(f"Handicap team sizes must be in 1..3, got {spec!r}")
    return n_a, n_b


def project_state_for_london(state: dict[str, Any], player_idx: int) -> dict[str, Any]:
    """Project an N-car arena_state to a 2-car view [ego, nearest_opponent] for LondonBot.

    LondonBot's AdvancedObs-109 expects exactly 2 cars (1v1). In 1v2/1v3 (where Agudo is
    the solo car), there is only 1 opponent so the projection is exact for each London car;
    in 2v3, each London car sees the nearest active (non-demoed) Agudo opponent to the ball
    (breaking ties by distance to ego).
    """
    cars = state["cars"]
    ego = cars[player_idx]
    ego_team = ego["team"]
    bx, by, bz = state["ball"]["pos"]
    ex, ey, ez = ego["pos"]

    opps = [c for c in cars if c["team"] != ego_team]
    if not opps:
        raise ValueError("No opponent cars present in arena_state")

    def _opp_key(c: dict[str, Any]) -> tuple[int, float, float]:
        demo_pen = 1 if c["is_demoed"] else 0
        cx, cy, cz = c["pos"]
        d_ball = (cx - bx) ** 2 + (cy - by) ** 2 + (cz - bz) ** 2
        d_ego = (cx - ex) ** 2 + (cy - ey) ** 2 + (cz - ez) ** 2
        return (demo_pen, d_ball, d_ego)

    chosen_opp = min(opps, key=_opp_key)
    return {
        "ball": state["ball"],
        "cars": [ego, chosen_opp],
        "boost_pads": state["boost_pads"],
    }


class UnevenTeamPolicy:
    """Multi-car policy wrapper supporting arbitrary team sizes (1..3) in MatchSim."""

    def __init__(
        self,
        spec: str,
        team_size: int,
        repo_root: Path,
        seed: int,
        device: str = "cpu",
        nexto_hardcoded_kickoffs: bool = True,
    ) -> None:
        self.spec = spec
        self.team_size = int(team_size)
        self.device = device
        self.nexto_hardcoded_kickoffs = bool(nexto_hardcoded_kickoffs)
        self._prev_actions = np.zeros((self.team_size, 8), dtype=np.float32)
        self._bots: list[NextoBot] | None = None
        tp = repo_root / "third_party_bots"

        if spec.startswith("agudo:"):
            self.kind = "agudo"
            bundle = spec.split(":", 1)[1]
            pol = EntityTxPolicy(bundle, device=device, deterministic=True)
            self.tick_skip, self.action_delay = policy_cadence(
                pol, default_tick_skip=8, default_action_delay=7
            )
            self._policy: Any = pol
        elif spec == "london":
            self.kind = "london"
            self.tick_skip = 8
            self.action_delay = 7
            self._policy = LondonBot(tp / "redd", device=device, temperature=0.0)
        elif spec == "nexto":
            self.kind = "nexto"
            if self.nexto_hardcoded_kickoffs:
                self.tick_skip = 4
                self.action_delay = 0
                self._bots = [
                    NextoBot(
                        tp / "nexto" / "nexto-model.pt",
                        device=device,
                        hardcoded_kickoffs=True,
                        stochastic_kickoffs=False,
                        seed=int(seed) + i * 97,
                    )
                    for i in range(self.team_size)
                ]
                self._policy = self._bots[0]
            else:
                self.tick_skip = 8
                self.action_delay = 7
                self._policy = NextoBot(
                    tp / "nexto" / "nexto-model.pt",
                    device=device,
                    hardcoded_kickoffs=False,
                )
        elif spec == "galactus":
            self.kind = "galactus"
            self.tick_skip = 8
            self.action_delay = 7
            self._policy = GalactusBot(
                tp / "galactus",
                device=device,
                collision_meshes_dir=repo_root / "assets",
                seed=int(seed),
            )
        elif spec == "chronos":
            self.kind = "chronos"
            self.tick_skip = 8
            self.action_delay = 7
            self._policy = ChronosBot(tp / "chronos", device=device)
        elif spec == "ripple":
            self.kind = "ripple"
            self.tick_skip = RIPPLE_TICK_SKIP
            self.action_delay = 0
            self._policy = RippleBot(
                tp / "ripple" / "ripple-v1.1.onnx",
                base_path=tp / "ripple" / "ripple-v1.1-bcm.onnx",
                mode=RippleActionMode.DETERMINISTIC,
                stochastic_kickoffs=False,
                seed=int(seed),
                collision_meshes_dir=repo_root / "assets",
            )
        else:
            raise ValueError(
                f"Unsupported opponent spec {spec!r}; expected one of "
                "london, nexto, ripple, galactus, chronos, or agudo:<bundle_path>"
            )

    def reset(self) -> None:
        self._prev_actions.fill(0.0)
        if self._bots is not None:
            for b in self._bots:
                b.reset()
        else:
            self._policy.reset()

    def act_team(
        self,
        state: dict[str, Any],
        player_indices: list[int],
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> np.ndarray:
        if self.kind == "ripple":
            return self._policy.act_team_controls(
                state, player_indices, elapsed_ticks=self.tick_skip
            )
        if self.kind == "agudo":
            return self._policy.act_batch_controls(
                entities[player_indices],
                entity_mask[player_indices],
                action_mask[player_indices],
            )
        if self.kind == "london":
            bot: LondonBot = self._policy
            obs_list = [
                bot.build_obs_109(
                    project_state_for_london(state, lp),
                    0,
                    prev_action=self._prev_actions[i],
                )
                for i, lp in enumerate(player_indices)
            ]
            with torch.inference_mode():
                x = torch.from_numpy(np.stack(obs_list, axis=0)).to(bot.device)
                logits = bot.policy(bot.shared_head(x)).float().cpu()
                logits = logits.masked_fill(~action_mask[player_indices].cpu().bool(), -1e9)
                idxs = logits.argmax(dim=-1).numpy()
            out = ACTION_TABLE_90[idxs].copy()
            self._prev_actions[:] = out
            return out
        if self.kind == "chronos":
            cbot: ChronosBot = self._policy
            obs_list = []
            mirrors = []
            for i, lp in enumerate(player_indices):
                obs_np, mx = cbot.build_obs_225(state, lp, prev_action=self._prev_actions[i])
                obs_list.append(obs_np)
                mirrors.append(mx)
            with torch.inference_mode():
                x = torch.from_numpy(np.stack(obs_list, axis=0)).to(cbot.device)
                logits = cbot.policy(cbot.shared_head(x)).float().cpu()
                for i, mx in enumerate(mirrors):
                    if mx:
                        logits[i] = logits[i, ACTION90_MIRROR_X_T]
                logits = logits.masked_fill(~action_mask[player_indices].cpu().bool(), -1e9)
                idxs = logits.argmax(dim=-1).numpy()
            out = ACTION_TABLE_90[idxs].copy()
            self._prev_actions[:] = out
            return out
        if self.kind == "galactus":
            gbot: GalactusBot = self._policy
            obs_list = [
                gbot.build_obs_258(
                    state, lp, prev_action=self._prev_actions[i], shuffle_slots=False
                )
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
            if self._bots is not None:
                out = np.zeros((len(player_indices), 8), dtype=np.float32)
                for i, lp in enumerate(player_indices):
                    out[i] = self._bots[i].act_controls(
                        state, lp, entities[lp], entity_mask[lp], action_mask[lp]
                    )
                self._prev_actions[:] = out
                return out
            nbot: NextoBot = self._policy
            qs, kvs, ms = [], [], []
            for i, lp in enumerate(player_indices):
                q, kv, m = nbot.build_obs(state, lp, prev_action=self._prev_actions[i])
                qs.append(q)
                kvs.append(kv)
                ms.append(m)
            with torch.inference_mode():
                logits, _ = nbot.actor(
                    (torch.cat(qs, dim=0), torch.cat(kvs, dim=0), torch.cat(ms, dim=0))
                )
                idxs = logits.reshape(len(player_indices), -1).argmax(dim=-1).cpu().numpy()
            out = ACTION_TABLE_90[idxs].copy()
            self._prev_actions[:] = out
            return out
        raise RuntimeError(f"Unhandled policy kind: {self.kind!r}")


@dataclass
class UnevenGameResult:
    seed: int
    agudo_team: int
    n_agudo: int
    n_opp: int
    agudo_goals: int
    opp_goals: int
    agudo_ko_goals: int
    opp_ko_goals: int
    agudo_op_goals: int
    opp_op_goals: int
    behavioral_raw: dict[str, Any]


def run_uneven_game(
    *,
    blue_policy: UnevenTeamPolicy,
    orange_policy: UnevenTeamPolicy,
    num_blue: int,
    num_orange: int,
    agudo_team: int,
    seed: int,
    match_seconds: float,
    collision_meshes_dir: str | Path = "assets",
) -> UnevenGameResult:
    """Run one regulation uneven match on MatchSim(num_blue, num_orange) with exact cadences."""
    total_cars = num_blue + num_orange
    sim = MatchSim(num_blue, num_orange, seed=int(seed), collision_meshes_dir=str(collision_meshes_dir))

    entities = torch.zeros((total_cars, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    entity_mask = torch.zeros((total_cars, ENTITY_COUNT), dtype=torch.uint8)
    action_mask = torch.zeros((total_cars, NUM_ACTIONS), dtype=torch.uint8)

    blue_indices = list(range(0, num_blue))
    orange_indices = list(range(num_blue, total_cars))

    blue_policy.reset()
    orange_policy.reset()

    sim.reset_kickoff(int(seed))
    state = sim.get_state()

    tracker = BehavioralTracker(team_size=max(num_blue, num_orange))

    max_ticks = int(round(match_seconds * TICKS_PER_SEC))
    ticks_since_ko = 0
    ko_counter = 1

    blue_goals = 0
    orange_goals = 0
    blue_ko_goals = 0
    orange_ko_goals = 0

    pending_blue: tuple[int, np.ndarray] | None = None
    pending_orange: tuple[int, np.ndarray] | None = None
    next_blue_decide = 0
    next_orange_decide = 0

    zero_ctrl = np.zeros((total_cars, 8), dtype=np.float32)
    sim.set_controls(zero_ctrl.tolist())

    for tick in range(max_ticks):
        need_obs = (tick == next_blue_decide) or (tick == next_orange_decide)
        if need_obs:
            sim.fill_all_obs(
                entities.data_ptr(),
                entity_mask.data_ptr(),
                action_mask.data_ptr(),
            )
            state = sim.get_state()

        if tick == next_blue_decide:
            ctrls_b = blue_policy.act_team(state, blue_indices, entities, entity_mask, action_mask)
            deliver_t = tick + blue_policy.action_delay
            if deliver_t == tick:
                for i, pidx in enumerate(blue_indices):
                    sim.set_car_controls(pidx, ctrls_b[i].tolist())
            else:
                pending_blue = (deliver_t, ctrls_b)
            next_blue_decide = tick + blue_policy.tick_skip

        if tick == next_orange_decide:
            ctrls_o = orange_policy.act_team(state, orange_indices, entities, entity_mask, action_mask)
            deliver_t = tick + orange_policy.action_delay
            if deliver_t == tick:
                for i, pidx in enumerate(orange_indices):
                    sim.set_car_controls(pidx, ctrls_o[i].tolist())
            else:
                pending_orange = (deliver_t, ctrls_o)
            next_orange_decide = tick + orange_policy.tick_skip

        if pending_blue is not None and tick >= pending_blue[0]:
            for i, pidx in enumerate(blue_indices):
                sim.set_car_controls(pidx, pending_blue[1][i].tolist())
            pending_blue = None

        if pending_orange is not None and tick >= pending_orange[0]:
            for i, pidx in enumerate(orange_indices):
                sim.set_car_controls(pidx, pending_orange[1][i].tolist())
            pending_orange = None

        sim.step_ticks(1)
        ticks_since_ko += 1

        # Sample behavioral telemetry at 15 Hz (every 8 ticks)
        if ticks_since_ko % 8 == 0:
            tracker.observe(sim.get_state(), dt=8.0 / TICKS_PER_SEC)

        scored = sim.ball_scored_team()
        if scored in (0, 1):
            is_ko = ticks_since_ko <= KO_WINDOW_TICKS
            if scored == 0:
                blue_goals += 1
                if is_ko:
                    blue_ko_goals += 1
            else:
                orange_goals += 1
                if is_ko:
                    orange_ko_goals += 1
            tracker.on_goal(scored)

            ko_counter += 1
            sim.reset_kickoff(int(seed) * 1009 + ko_counter)
            sim.set_controls(zero_ctrl.tolist())
            blue_policy.reset()
            orange_policy.reset()
            pending_blue = None
            pending_orange = None
            next_blue_decide = tick + 1
            next_orange_decide = tick + 1
            ticks_since_ko = 0

    agudo_goals = blue_goals if agudo_team == 0 else orange_goals
    opp_goals = orange_goals if agudo_team == 0 else blue_goals
    agudo_ko = blue_ko_goals if agudo_team == 0 else orange_ko_goals
    opp_ko = orange_ko_goals if agudo_team == 0 else blue_ko_goals

    return UnevenGameResult(
        seed=int(seed),
        agudo_team=agudo_team,
        n_agudo=num_blue if agudo_team == 0 else num_orange,
        n_opp=num_orange if agudo_team == 0 else num_blue,
        agudo_goals=agudo_goals,
        opp_goals=opp_goals,
        agudo_ko_goals=agudo_ko,
        opp_ko_goals=opp_ko,
        agudo_op_goals=agudo_goals - agudo_ko,
        opp_op_goals=opp_goals - opp_ko,
        behavioral_raw=tracker.export_raw(),
    )


def _worker_run_pair(task: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    torch.set_num_threads(1)
    repo_root = Path(task["repo_root"])
    n_agudo = int(task["n_agudo"])
    n_opp = int(task["n_opp"])
    seed = int(task["seed"])
    agudo_spec = f"agudo:{task['bundle']}"
    opp_spec = str(task["opponent"])
    match_seconds = float(task["match_seconds"])
    device = str(task["device"])

    nexto_ko = bool(task.get("nexto_hardcoded_kickoffs", True))

    agudo_pol = UnevenTeamPolicy(
        agudo_spec, n_agudo, repo_root, seed=seed, device=device, nexto_hardcoded_kickoffs=nexto_ko
    )
    opp_pol = UnevenTeamPolicy(
        opp_spec, n_opp, repo_root, seed=seed + 17, device=device, nexto_hardcoded_kickoffs=nexto_ko
    )

    # Game A: Blue = Agudo (n_agudo), Orange = Opp (n_opp)
    g_a = run_uneven_game(
        blue_policy=agudo_pol,
        orange_policy=opp_pol,
        num_blue=n_agudo,
        num_orange=n_opp,
        agudo_team=0,
        seed=seed,
        match_seconds=match_seconds,
        collision_meshes_dir=repo_root / "assets",
    )
    # Game B: Blue = Opp (n_opp), Orange = Agudo (n_agudo)
    g_b = run_uneven_game(
        blue_policy=opp_pol,
        orange_policy=agudo_pol,
        num_blue=n_opp,
        num_orange=n_agudo,
        agudo_team=1,
        seed=seed,
        match_seconds=match_seconds,
        collision_meshes_dir=repo_root / "assets",
    )
    return asdict(g_a), asdict(g_b)


def summarize_matchup(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    games = [g for p in pairs for g in p]
    n = len(games)
    wins = sum(1 for g in games if g["agudo_goals"] > g["opp_goals"])
    draws = sum(1 for g in games if g["agudo_goals"] == g["opp_goals"])
    losses = sum(1 for g in games if g["agudo_goals"] < g["opp_goals"])
    score = (wins + 0.5 * draws) / max(1, n)
    se = math.sqrt(max(0.0, score * (1.0 - score)) / max(1, n))

    pair_op_diffs = [
        ((a["agudo_op_goals"] - a["opp_op_goals"]) + (b["agudo_op_goals"] - b["opp_op_goals"]))
        for a, b in pairs
    ]
    mean_pair_op = float(np.mean(pair_op_diffs)) if pair_op_diffs else 0.0
    if len(pair_op_diffs) > 1:
        se_pair_op = float(np.std(pair_op_diffs, ddof=1) / math.sqrt(len(pair_op_diffs)))
    else:
        se_pair_op = 0.0

    beh = aggregate_behavioral_records(
        [{"side": g["agudo_team"], "behavioral_raw": g["behavioral_raw"]} for g in games]
    )
    return {
        "games": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "winrate": score,
        "winrate_se": se,
        "winrate_ci95": [max(0.0, score - 1.96 * se), min(1.0, score + 1.96 * se)],
        "agudo_goals": sum(g["agudo_goals"] for g in games),
        "opp_goals": sum(g["opp_goals"] for g in games),
        "agudo_ko_goals": sum(g["agudo_ko_goals"] for g in games),
        "opp_ko_goals": sum(g["opp_ko_goals"] for g in games),
        "agudo_op_goals": sum(g["agudo_op_goals"] for g in games),
        "opp_op_goals": sum(g["opp_op_goals"] for g in games),
        "pair_op_gd_mean": mean_pair_op,
        "pair_op_gd_ci95": 1.96 * se_pair_op,
        "behavioral": beh,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-Tier-2 Uneven Handicap Evaluator (1v2/1v3/2v3)")
    parser.add_argument("--bundle", required=True, help="Path to Agudo checkpoint bundle directory")
    parser.add_argument(
        "--handicaps",
        nargs="+",
        default=["1v2", "1v3", "2v3"],
        help="Handicap formats as AgudoVsOpp (e.g. 1v2 1v3 2v3)",
    )
    parser.add_argument(
        "--opponents",
        nargs="+",
        default=["london", "nexto"],
        help="Opponents: london, nexto, ripple, galactus, chronos, or agudo:<bundle_path>",
    )
    parser.add_argument("--seed-pairs", type=int, default=8, help="Side-swapped seed pairs per matchup")
    parser.add_argument("--base-seed", type=int, default=20260701, help="Base RNG seed")
    parser.add_argument("--match-seconds", type=float, default=180.0, help="Match duration in seconds")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    parser.add_argument("--device", default="cpu", help="Torch device (cpu or cuda)")
    parser.add_argument(
        "--nexto-hardcoded-kickoffs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use official RLBot Nexto hardcoded 30 Hz speedflip kickoffs (default: True)",
    )
    parser.add_argument("--json-out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "bundle": args.bundle,
        "match_seconds": args.match_seconds,
        "seed_pairs": args.seed_pairs,
        "nexto_hardcoded_kickoffs": bool(args.nexto_hardcoded_kickoffs),
        "matchups": {},
    }

    ctx = multiprocessing.get_context("spawn")
    for h_spec in args.handicaps:
        n_agudo, n_opp = parse_handicap(h_spec)
        for opp in args.opponents:
            key = f"{n_agudo}v{n_opp}_vs_{opp}"
            tasks = [
                {
                    "repo_root": str(REPO_ROOT),
                    "bundle": args.bundle,
                    "opponent": opp,
                    "n_agudo": n_agudo,
                    "n_opp": n_opp,
                    "seed": args.base_seed + i * 31,
                    "match_seconds": args.match_seconds,
                    "device": args.device,
                    "nexto_hardcoded_kickoffs": bool(args.nexto_hardcoded_kickoffs),
                }
                for i in range(args.seed_pairs)
            ]
            if args.workers <= 1 or len(tasks) == 1:
                pairs = [_worker_run_pair(t) for t in tasks]
            else:
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=min(args.workers, len(tasks)), mp_context=ctx
                ) as ex:
                    pairs = list(ex.map(_worker_run_pair, tasks))

            summary = summarize_matchup(pairs)
            results["matchups"][key] = summary
            print(
                f"[{key}] WR={summary['winrate']*100:.1f}% +/- {summary['winrate_se']*100:.1f}% "
                f"({summary['wins']}-{summary['draws']}-{summary['losses']}) "
                f"KO={summary['agudo_ko_goals']}-{summary['opp_ko_goals']} "
                f"OP={summary['agudo_op_goals']}-{summary['opp_op_goals']} "
                f"pairOP={summary['pair_op_gd_mean']:+.2f} +/- {summary['pair_op_gd_ci95']:.2f}"
            )
            print("  " + format_behavioral_line(summary["behavioral"]))

    results["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote {out_p}")


if __name__ == "__main__":
    main()
