#!/usr/bin/env python3
"""RLGym / RLBot Discord Role Challenge Evaluator (42 goals before opponent reaches 28).

Rule:
  "To be eligible to defeat an opponent and get the Discord role, you need to get
   42 goals before the opponent gets 28 on a single match."

Runs continuous kickoff-to-kickoff RocketSim matches (no regulation clock; terminates
immediately when Agudo reaches `--target-goals` [42] or the opponent reaches
`--opp-limit` [28], with a safety `--max-minutes` cap).

Supports all RocketSim-native external bots in `third_party_bots/` as well as any
Agudo checkpoint bundle:
  - 1v1: tensorbot, element, necto, nexto, london, ripple (30 Hz native cadence)
  - 2v2 / 3v3: necto, nexto (and Agudo bundles)

Examples:
  # Quick single 42-vs-28 official attempt against the 4 core 1v1 anchors
  python scripts/eval_discord_role.py --bundle runs/checkpoints/gen4_2b_3000m --opponents element necto nexto london --trials 1

  # Side-swapped 2-trial check across all 1v1 external bots (including ripple)
  python scripts/eval_discord_role.py --bundle runs/checkpoints/gen4_2b_3000m --opponents all --trials 2 --workers 8

  # 2v2 role check vs necto & nexto
  python scripts/eval_discord_role.py --bundle runs/checkpoints/gen4_2b_3000m --mode 2 --opponents necto nexto --trials 2
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.eval.bots import (
    ChronosBot,
    ElementBot,
    EntityTxPolicy,
    LondonBot,
    NectoBot,
    NextoBot,
    TensorBot,
    policy_act_controls,
)
from rl.eval.ripple import RippleActionMode, RippleBot
from rl.eval.runner import policy_cadence
from sim_core import TERMINAL_NORMAL, make_sim_group

ALL_EXTERNAL_1V1 = ["tensorbot", "element", "necto", "nexto", "london", "chronos", "ripple"]
MULTI_MODE_EXTERNAL = {"necto", "nexto", "chronos"}
ONE_V_ONE_ONLY = {"tensorbot", "element", "london", "ripple"}


def _build_opponent(opp_spec: str, repo_root: Path, seed: int = 0) -> Any:
    key = opp_spec.strip().lower()
    tp = repo_root / "third_party_bots"
    if key == "tensorbot":
        return TensorBot(tp / "tensorbot", device="cpu")
    if key == "element":
        return ElementBot(tp / "element" / "model.p", device="cpu")
    if key == "necto":
        return NectoBot(tp / "necto" / "necto-model.pt", device="cpu")
    if key == "nexto":
        return NextoBot(tp / "nexto" / "nexto-model.pt", device="cpu")
    if key == "london":
        return LondonBot(tp / "redd", device="cpu")
    if key == "chronos":
        return ChronosBot(tp / "chronos", device="cpu")
    if key == "ripple":
        return RippleBot(
            tp / "ripple" / "ripple-v1.1.onnx",
            base_path=tp / "ripple" / "ripple-v1.1-bcm.onnx",
            mode=RippleActionMode.DETERMINISTIC,
            stochastic_kickoffs=False,
            seed=seed,
            collision_meshes_dir=repo_root / "assets",
        )
    # Otherwise treat as an Agudo checkpoint bundle path
    return EntityTxPolicy(opp_spec, device="cpu", deterministic=True)


def _implied_role_pass_prob(goal_share: float, target: int, opp_limit: int) -> float:
    """Exact negative-binomial probability of reaching `target` before `opp_limit` under iid goal share `p`."""
    p = max(0.0, min(1.0, float(goal_share)))
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    q = 1.0 - p
    # P(Agudo reaches target before opp reaches opp_limit) = sum_{k=0}^{opp_limit-1} C(target-1+k, k) p^target q^k
    total = 0.0
    log_p = math.log(p)
    log_q = math.log(q)
    for k in range(opp_limit):
        log_c = math.lgamma(target + k) - math.lgamma(target) - math.lgamma(k + 1)
        total += math.exp(log_c + target * log_p + k * log_q)
    return max(0.0, min(1.0, total))


def _run_race_standard_15hz(
    stu_pol: EntityTxPolicy,
    opps: list[Any],
    *,
    team_size: int,
    blue_is_stu: bool,
    seed: int,
    target_goals: int,
    opp_limit: int,
    max_minutes: float,
    kickoff_window_seconds: float,
    collision_meshes_dir: Path,
) -> dict[str, Any]:
    """Fast 15 Hz (`tick_skip=8, action_delay=7`) continuous race-to-N match for 1v1/2v2/3v3."""
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=team_size,
        base_seed=seed,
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
    stu_pol.reset()
    for op in opps:
        op.reset()

    p_per_arena = 2 * team_size
    max_steps = max(1, int(round(max_minutes * 60.0 * 15.0)))
    ko_steps = int(round(kickoff_window_seconds * 15.0))

    ag = og = ako = oko = 0
    steps_since_ko = 0
    total_steps = 0

    for _ in range(max_steps):
        st = grp.get_arena_state(0)
        ctrls = np.zeros((p_per_arena, 8), dtype=np.float32)
        for lp in range(p_per_arena):
            is_blue = lp < team_size
            slot = lp if is_blue else (lp - team_size)
            is_stu_car = (is_blue and blue_is_stu) or ((not is_blue) and (not blue_is_stu))
            pol = stu_pol if is_stu_car else opps[slot]
            ctrls[lp] = policy_act_controls(
                pol, st, lp, buf.entities[lp], buf.entity_mask[lp], buf.action_mask[lp]
            )
        buf.controls.copy_(torch.from_numpy(ctrls))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()

        total_steps += 1
        steps_since_ko += 1
        if int(buf.terminals[0].item()) == TERMINAL_NORMAL:
            r0 = float(buf.rewards[0, 0].item())
            is_ko = steps_since_ko <= ko_steps
            if r0 > 0:
                if blue_is_stu:
                    ag += 1
                    ako += int(is_ko)
                else:
                    og += 1
                    oko += int(is_ko)
            elif r0 < 0:
                if blue_is_stu:
                    og += 1
                    oko += int(is_ko)
                else:
                    ag += 1
                    ako += int(is_ko)
            steps_since_ko = 0
            stu_pol.reset()
            for op in opps:
                op.reset()
            if ag >= target_goals or og >= opp_limit:
                break

    return {
        "agudo_goals": ag,
        "opp_goals": og,
        "agudo_ko_goals": ako,
        "opp_ko_goals": oko,
        "agudo_open_goals": ag - ako,
        "opp_open_goals": og - oko,
        "game_seconds": round(total_steps / 15.0, 1),
    }


def _run_race_native_cadence_1v1(
    stu_pol: EntityTxPolicy,
    opp_pol: Any,
    *,
    blue_is_stu: bool,
    seed: int,
    target_goals: int,
    opp_limit: int,
    max_minutes: float,
    kickoff_window_seconds: float,
    collision_meshes_dir: Path,
) -> dict[str, Any]:
    """120 Hz native-cadence continuous race-to-N match (required for 30 Hz Ripple)."""
    blue_pol = stu_pol if blue_is_stu else opp_pol
    orange_pol = opp_pol if blue_is_stu else stu_pol
    b_skip, b_delay = policy_cadence(blue_pol, default_tick_skip=8, default_action_delay=7)
    o_skip, o_delay = policy_cadence(orange_pol, default_tick_skip=8, default_action_delay=7)

    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=1,
        base_seed=seed,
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
    blue_pol.reset()
    orange_pol.reset()

    max_ticks = max(1, int(round(max_minutes * 60.0 * 120.0)))
    ko_ticks = int(round(kickoff_window_seconds * 120.0))

    zero_ctrl = np.zeros(8, dtype=np.float32)
    active_ctrl = [zero_ctrl.copy(), zero_ctrl.copy()]
    pending_ctrl: list[np.ndarray | None] = [None, None]
    apply_at_tick = [-1, -1]
    buf.controls.zero_()

    ag = og = ako = oko = 0
    ticks_since_reset = 0
    total_ticks = 0

    for _ in range(max_ticks):
        need_b = (ticks_since_reset % b_skip) == 0
        need_o = (ticks_since_reset % o_skip) == 0
        b_dirty = False
        o_dirty = False
        if need_b or need_o:
            st = grp.get_arena_state(0)
            if need_b:
                c0 = policy_act_controls(
                    blue_pol, st, 0, buf.entities[0], buf.entity_mask[0], buf.action_mask[0]
                )
                if b_delay == 0:
                    active_ctrl[0] = c0
                    b_dirty = True
                else:
                    pending_ctrl[0] = c0
                    apply_at_tick[0] = ticks_since_reset + b_delay
            if need_o:
                c1 = policy_act_controls(
                    orange_pol, st, 1, buf.entities[1], buf.entity_mask[1], buf.action_mask[1]
                )
                if o_delay == 0:
                    active_ctrl[1] = c1
                    o_dirty = True
                else:
                    pending_ctrl[1] = c1
                    apply_at_tick[1] = ticks_since_reset + o_delay

        if pending_ctrl[0] is not None and ticks_since_reset >= apply_at_tick[0]:
            active_ctrl[0] = pending_ctrl[0]
            pending_ctrl[0] = None
            b_dirty = True
        if pending_ctrl[1] is not None and ticks_since_reset >= apply_at_tick[1]:
            active_ctrl[1] = pending_ctrl[1]
            pending_ctrl[1] = None
            o_dirty = True

        if b_dirty or o_dirty:
            buf.controls[0].copy_(torch.from_numpy(active_ctrl[0]))
            buf.controls[1].copy_(torch.from_numpy(active_ctrl[1]))

        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()

        total_ticks += 1
        ticks_since_reset += 1
        if int(buf.terminals[0].item()) == TERMINAL_NORMAL:
            r0 = float(buf.rewards[0, 0].item())
            is_ko = ticks_since_reset <= ko_ticks
            if r0 > 0:
                if blue_is_stu:
                    ag += 1
                    ako += int(is_ko)
                else:
                    og += 1
                    oko += int(is_ko)
            elif r0 < 0:
                if blue_is_stu:
                    og += 1
                    oko += int(is_ko)
                else:
                    ag += 1
                    ako += int(is_ko)
            ticks_since_reset = 0
            active_ctrl = [zero_ctrl.copy(), zero_ctrl.copy()]
            pending_ctrl = [None, None]
            apply_at_tick = [-1, -1]
            buf.controls.zero_()
            blue_pol.reset()
            orange_pol.reset()
            if ag >= target_goals or og >= opp_limit:
                break

    return {
        "agudo_goals": ag,
        "opp_goals": og,
        "agudo_ko_goals": ako,
        "opp_ko_goals": oko,
        "agudo_open_goals": ag - ako,
        "opp_open_goals": og - oko,
        "game_seconds": round(total_ticks / 120.0, 1),
    }


def _worker_trial(payload: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    repo_root = Path(payload["repo_root"])
    bundle = str(payload["bundle"])
    opp_spec = str(payload["opponent"])
    team_size = int(payload["team_size"])
    trial_idx = int(payload["trial_idx"])
    seed = int(payload["seed"])
    blue_is_stu = bool(payload["blue_is_stu"])
    target_goals = int(payload["target_goals"])
    opp_limit = int(payload["opp_limit"])
    max_minutes = float(payload["max_minutes"])
    ko_win = float(payload["kickoff_window_seconds"])

    stu_pol = EntityTxPolicy(bundle, device="cpu", deterministic=True)
    opp_key = opp_spec.strip().lower()
    if opp_key == "ripple":
        if team_size != 1:
            raise ValueError("ripple only supports 1v1")
        opp_pol = _build_opponent(opp_spec, repo_root, seed=seed * 31 + trial_idx)
        res = _run_race_native_cadence_1v1(
            stu_pol,
            opp_pol,
            blue_is_stu=blue_is_stu,
            seed=seed,
            target_goals=target_goals,
            opp_limit=opp_limit,
            max_minutes=max_minutes,
            kickoff_window_seconds=ko_win,
            collision_meshes_dir=repo_root / "assets",
        )
    else:
        opps = [_build_opponent(opp_spec, repo_root, seed=seed + i) for i in range(team_size)]
        res = _run_race_standard_15hz(
            stu_pol,
            opps,
            team_size=team_size,
            blue_is_stu=blue_is_stu,
            seed=seed,
            target_goals=target_goals,
            opp_limit=opp_limit,
            max_minutes=max_minutes,
            kickoff_window_seconds=ko_win,
            collision_meshes_dir=repo_root / "assets",
        )

    ag = int(res["agudo_goals"])
    og = int(res["opp_goals"])
    if ag >= target_goals and og < opp_limit:
        outcome = "PASS"
    elif og >= opp_limit:
        outcome = "FAIL"
    else:
        outcome = "TIMEOUT"

    return {
        "opponent": opp_spec,
        "mode": f"{team_size}v{team_size}",
        "trial_idx": trial_idx,
        "side": "blue" if blue_is_stu else "orange",
        "seed": seed,
        "outcome": outcome,
        "passed": outcome == "PASS",
        "wall_seconds": round(time.perf_counter() - t0, 1),
        **res,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="RLGym / RLBot Discord Role Evaluator (42 goals before opponent gets 28)"
    )
    ap.add_argument("--bundle", type=str, required=True, help="Agudo checkpoint bundle directory")
    ap.add_argument(
        "--opponents",
        nargs="+",
        default=["element", "necto", "nexto", "london"],
        help="External bots (tensorbot, element, necto, nexto, london, ripple), 'all', or bundle paths",
    )
    ap.add_argument("--mode", type=int, default=1, choices=[1, 2, 3], help="Team size (1=1v1, 2=2v2, 3=3v3)")
    ap.add_argument("--target-goals", type=int, default=42, help="Goals Agudo must reach to pass (default: 42)")
    ap.add_argument("--opp-limit", type=int, default=28, help="Opponent goal limit causing failure (default: 28)")
    ap.add_argument(
        "--trials",
        type=int,
        default=2,
        help="Number of full matches per opponent (alternates Blue/Orange; default: 2)",
    )
    ap.add_argument("--max-minutes", type=float, default=60.0, help="Safety cap in game minutes per match")
    ap.add_argument("--kickoff-window-seconds", type=float, default=5.0, help="Seconds after kickoff counted as kickoff goal")
    ap.add_argument("--base-seed", type=int, default=20264228)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--json-out", type=str, default="", help="Optional JSON report path")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.perf_counter()
    bundle = Path(args.bundle)
    if not bundle.is_dir():
        raise FileNotFoundError(f"Bundle directory not found: {bundle}")

    raw_opps: list[str] = []
    for o in args.opponents:
        if o.strip().lower() == "all":
            raw_opps.extend(ALL_EXTERNAL_1V1 if args.mode == 1 else ["necto", "nexto", "chronos"])
        else:
            raw_opps.append(o.strip())

    opponents: list[str] = []
    for o in raw_opps:
        key = o.lower()
        if args.mode > 1 and key in ONE_V_ONE_ONLY:
            print(f"[skip] '{o}' is 1v1-only; skipping in {args.mode}v{args.mode} mode.", flush=True)
            continue
        if o not in opponents:
            opponents.append(o)

    if not opponents:
        raise ValueError("No valid opponents selected for the requested mode.")

    jobs: list[dict[str, Any]] = []
    for oi, opp in enumerate(opponents):
        for ti in range(int(args.trials)):
            # Pair every 2 trials on the same seed with swapped sides (Blue then Orange)
            seed = int(args.base_seed) + oi * 1000 + (ti // 2) * 17
            blue_is_stu = (ti % 2) == 0
            jobs.append(
                {
                    "repo_root": str(REPO_ROOT),
                    "bundle": str(bundle),
                    "opponent": opp,
                    "team_size": int(args.mode),
                    "trial_idx": ti,
                    "seed": seed,
                    "blue_is_stu": blue_is_stu,
                    "target_goals": int(args.target_goals),
                    "opp_limit": int(args.opp_limit),
                    "max_minutes": float(args.max_minutes),
                    "kickoff_window_seconds": float(args.kickoff_window_seconds),
                }
            )

    print(
        f"Discord Role Challenge ({args.mode}v{args.mode}): first to {args.target_goals} before opponent hits {args.opp_limit} | "
        f"bundle={bundle.name} | opponents={opponents} | trials={args.trials} | workers={min(len(jobs), args.workers)}",
        flush=True,
    )

    ctx = multiprocessing.get_context("spawn")
    all_trials: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=max(1, min(len(jobs), int(args.workers))), mp_context=ctx
    ) as pool:
        futs = [pool.submit(_worker_trial, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            all_trials.append(res)
            print(
                f"  [{res['outcome']:7s}] vs {res['opponent']:10s} "
                f"(trial {res['trial_idx']+1}/{args.trials}, {res['side']:6s}): "
                f"{res['agudo_goals']:2d}-{res['opp_goals']:2d} "
                f"(ko {res['agudo_ko_goals']}-{res['opp_ko_goals']}, "
                f"open {res['agudo_open_goals']}-{res['opp_open_goals']}) | "
                f"game={res['game_seconds']/60.0:4.1f}m wall={res['wall_seconds']:4.1f}s",
                flush=True,
            )

    # Aggregate per opponent in original order
    summary: dict[str, dict[str, Any]] = {}
    print("\n=== DISCORD ROLE ELIGIBILITY SUMMARY ===", flush=True)
    prob_hdr = f"P({args.target_goals}<{args.opp_limit})"
    print(
        f"{'Opponent':12s} | {'Role':10s} | {'Passes':7s} | {'Avg Score':10s} | "
        f"{'Goal Share':10s} | {prob_hdr:9s} | {'KO Split':9s}",
        flush=True,
    )
    print("-" * 82, flush=True)
    for opp in opponents:
        rows = sorted(
            [r for r in all_trials if r["opponent"] == opp],
            key=lambda r: r["trial_idx"],
        )
        passes = sum(1 for r in rows if r["passed"])
        n = len(rows)
        tot_ag = sum(r["agudo_goals"] for r in rows)
        tot_og = sum(r["opp_goals"] for r in rows)
        tot_ako = sum(r["agudo_ko_goals"] for r in rows)
        tot_oko = sum(r["opp_ko_goals"] for r in rows)
        share = tot_ag / max(1, tot_ag + tot_og)
        implied_p = _implied_role_pass_prob(share, int(args.target_goals), int(args.opp_limit))
        role_lbl = "ELIGIBLE" if passes > 0 and passes * 2 >= n else ("BORDERLINE" if passes > 0 else "NOT YET")
        summary[opp] = {
            "role_status": role_lbl,
            "passes": passes,
            "trials": n,
            "pass_rate": round(passes / max(1, n), 4),
            "avg_agudo_goals": round(tot_ag / max(1, n), 2),
            "avg_opp_goals": round(tot_og / max(1, n), 2),
            "total_agudo_goals": tot_ag,
            "total_opp_goals": tot_og,
            "goal_share": round(share, 4),
            "implied_single_match_pass_prob": round(implied_p, 4),
            "total_agudo_ko_goals": tot_ako,
            "total_opp_ko_goals": tot_oko,
            "trials_detail": rows,
        }
        print(
            f"{opp:12s} | {role_lbl:10s} | {passes:2d}/{n:<4d} | "
            f"{tot_ag/n:4.1f}-{tot_og/n:<5.1f} | {share*100:8.1f}%  | "
            f"{implied_p*100:7.1f}%  | {tot_ako:3d}-{tot_oko:<5d}",
            flush=True,
        )

    wall_total = round(time.perf_counter() - t0, 1)
    print(f"\nDone in {wall_total:.1f}s.", flush=True)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "bundle": str(bundle),
            "mode": f"{args.mode}v{args.mode}",
            "target_goals": int(args.target_goals),
            "opp_limit": int(args.opp_limit),
            "trials": int(args.trials),
            "wall_seconds": wall_total,
            "summary": summary,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
