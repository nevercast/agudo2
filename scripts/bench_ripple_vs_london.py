#!/usr/bin/env python3
"""Paired side-swapped 1v1 benchmark: Ripple v1.1 (ONNX, 30 Hz + 200 ms queue) vs Native London (15 Hz).

Runs both:
  1. Standard Kickoff-Start 1v1 matches (reporting Kickoff <=10s vs Open-Play >10s goal diffs separately)
  2. Pure Open-Play-Start 1v1 matches initialized from mined SSL 1v1 snapshots (subgames_1v1.bin)

Both bots run inside a 120 Hz RocketSim arena at their exact native cadence:
  - Ripple v1.1: tick_skip=4 (30 Hz), action_delay=0 (internal 6-step / 200 ms FIFO action queue)
  - London / Nexto / Agudo: tick_skip=8 (15 Hz), action_delay=7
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from rl.curriculum.dataset import load_snapshot_bank
from rl.eval.bots import EntityTxPolicy, LondonBot, NectoBot, NextoBot
from rl.eval.ripple import RippleActionMode, RippleBot
from rl.eval.runner import run_match_1v1_native_cadence


def _build_opponent(kind: str, bundle: str | None) -> Any:
    if kind == "london":
        return LondonBot(REPO_ROOT / "third_party_bots" / "redd", device="cpu")
    if kind == "nexto":
        return NextoBot(REPO_ROOT / "third_party_bots" / "nexto" / "nexto-model.pt", device="cpu")
    if kind == "necto":
        return NectoBot(REPO_ROOT / "third_party_bots" / "necto" / "necto-model.pt", device="cpu")
    if kind == "agudo":
        if not bundle:
            raise ValueError("--opponent agudo requires --opponent-bundle")
        return EntityTxPolicy(bundle, device="cpu", deterministic=True)
    raise ValueError(f"Unsupported opponent: {kind}")


def _worker_run_chunk(payload: dict[str, Any]) -> list[dict[str, Any]]:
    torch.set_num_threads(1)
    mode = str(payload["mode"])
    stoch_ko = bool(payload["stochastic_kickoffs"])
    opp_kind = str(payload["opponent"])
    opp_bundle = payload["opponent_bundle"]
    reg_s = float(payload["regulation_seconds"])
    ko_win = float(payload["kickoff_window_seconds"])
    snap_path = payload["snapshot_bank"]
    fixtures: list[dict[str, Any]] = payload["fixtures"]

    snapshots = None
    if snap_path:
        snapshots, _ = load_snapshot_bank(snap_path)

    ripple = RippleBot(
        REPO_ROOT / "third_party_bots" / "ripple" / "ripple-v1.1.onnx",
        base_path=REPO_ROOT / "third_party_bots" / "ripple" / "ripple-v1.1-bcm.onnx",
        mode=RippleActionMode(mode),
        stochastic_kickoffs=stoch_ko,
        seed=0,
        collision_meshes_dir=REPO_ROOT / "assets",
    )
    opp = _build_opponent(opp_kind, opp_bundle)

    out: list[dict[str, Any]] = []
    for fx in fixtures:
        seed = int(fx["seed"])
        side = int(fx["side"])  # 0 => Ripple=Blue, 1 => Ripple=Orange
        start_mode = str(fx["start_mode"])
        use_snaps = snapshots if start_mode == "open_play" else None

        ripple.reset(seed=seed * 1009 + side * 37 + 13)
        steps_before = ripple.steps
        pred_resets_before = ripple.ball_predictor.resets

        t0 = time.perf_counter()
        if side == 0:
            res = run_match_1v1_native_cadence(
                ripple,
                opp,
                seed=seed,
                regulation_seconds=reg_s,
                collision_meshes_dir=REPO_ROOT / "assets",
                kickoff_window_seconds=ko_win,
                open_play_snapshots=use_snaps,
            )
            r_g, o_g = res["blue_goals"], res["orange_goals"]
            r_ko, o_ko = res["blue_kickoff_goals"], res["orange_kickoff_goals"]
            r_op, o_op = res["blue_open_play_goals"], res["orange_open_play_goals"]
        else:
            res = run_match_1v1_native_cadence(
                opp,
                ripple,
                seed=seed,
                regulation_seconds=reg_s,
                collision_meshes_dir=REPO_ROOT / "assets",
                kickoff_window_seconds=ko_win,
                open_play_snapshots=use_snaps,
            )
            r_g, o_g = res["orange_goals"], res["blue_goals"]
            r_ko, o_ko = res["orange_kickoff_goals"], res["blue_kickoff_goals"]
            r_op, o_op = res["orange_open_play_goals"], res["blue_open_play_goals"]
        dt = time.perf_counter() - t0

        r_steps = ripple.steps - steps_before
        r_pred_resets = ripple.ball_predictor.resets - pred_resets_before
        score = 0.5 if r_g == o_g else float(r_g > o_g)
        out.append(
            {
                "mode": mode,
                "start_mode": start_mode,
                "seed": seed,
                "side": side,
                "ripple_goals": int(r_g),
                "opp_goals": int(o_g),
                "ripple_ko_goals": int(r_ko),
                "opp_ko_goals": int(o_ko),
                "ripple_op_goals": int(r_op),
                "opp_op_goals": int(o_op),
                "score": score,
                "ripple_steps": int(r_steps),
                "ball_pred_resets": int(r_pred_resets),
                "wall_seconds": round(dt, 3),
            }
        )
    return out


def _summarize(games: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(games)
    scores = np.array([g["score"] for g in games], dtype=np.float64)
    gd = np.array([g["ripple_goals"] - g["opp_goals"] for g in games], dtype=np.float64)
    ko_gd = np.array([g["ripple_ko_goals"] - g["opp_ko_goals"] for g in games], dtype=np.float64)
    op_gd = np.array([g["ripple_op_goals"] - g["opp_op_goals"] for g in games], dtype=np.float64)

    # Paired averages by seed (controls for Blue/Orange & kickoff symmetry)
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for g in games:
        by_seed.setdefault(g["seed"], []).append(g)
    pair_scores = np.array([np.mean([x["score"] for x in v]) for v in by_seed.values()], dtype=np.float64)
    pair_gd = np.array([np.mean([x["ripple_goals"] - x["opp_goals"] for x in v]) for v in by_seed.values()], dtype=np.float64)
    pair_ko_gd = np.array([np.mean([x["ripple_ko_goals"] - x["opp_ko_goals"] for x in v]) for v in by_seed.values()], dtype=np.float64)
    pair_op_gd = np.array([np.mean([x["ripple_op_goals"] - x["opp_op_goals"] for x in v]) for v in by_seed.values()], dtype=np.float64)

    def _se(arr: np.ndarray) -> float:
        return float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0

    wr = float(np.mean(scores))
    wr_se = _se(scores)
    wr_paired_se = _se(pair_scores)
    gd_mean = float(np.mean(gd))
    gd_se = _se(pair_gd) if len(pair_gd) > 1 else _se(gd)
    ko_gd_mean = float(np.mean(ko_gd))
    ko_gd_se = _se(pair_ko_gd) if len(pair_ko_gd) > 1 else _se(ko_gd)
    op_gd_mean = float(np.mean(op_gd))
    op_gd_se = _se(pair_op_gd) if len(pair_op_gd) > 1 else _se(op_gd)

    wins = sum(1 for g in games if g["ripple_goals"] > g["opp_goals"])
    draws = sum(1 for g in games if g["ripple_goals"] == g["opp_goals"])
    losses = sum(1 for g in games if g["ripple_goals"] < g["opp_goals"])

    total_steps = sum(g["ripple_steps"] for g in games)
    total_resets = sum(g["ball_pred_resets"] for g in games)
    cache_hit = 1.0 - (total_resets / max(1, total_steps))

    return {
        "games": n,
        "seed_pairs": len(by_seed),
        "record_wdl": f"{wins}-{draws}-{losses}",
        "winrate": round(wr, 4),
        "winrate_se": round(wr_se, 4),
        "winrate_paired_se": round(wr_paired_se, 4),
        "winrate_ci95": [round(max(0.0, wr - 1.96 * wr_paired_se), 4), round(min(1.0, wr + 1.96 * wr_paired_se), 4)],
        "goals_for": int(sum(g["ripple_goals"] for g in games)),
        "goals_against": int(sum(g["opp_goals"] for g in games)),
        "goal_diff_per_game": round(gd_mean, 3),
        "goal_diff_se": round(gd_se, 3),
        "goal_diff_ci95": [round(gd_mean - 1.96 * gd_se, 3), round(gd_mean + 1.96 * gd_se, 3)],
        "kickoff_goals_for": int(sum(g["ripple_ko_goals"] for g in games)),
        "kickoff_goals_against": int(sum(g["opp_ko_goals"] for g in games)),
        "kickoff_gd_per_game": round(ko_gd_mean, 3),
        "kickoff_gd_se": round(ko_gd_se, 3),
        "open_play_goals_for": int(sum(g["ripple_op_goals"] for g in games)),
        "open_play_goals_against": int(sum(g["opp_op_goals"] for g in games)),
        "open_play_gd_per_game": round(op_gd_mean, 3),
        "open_play_gd_se": round(op_gd_se, 3),
        "ball_pred_cache_hit_rate": round(cache_hit, 4),
        "mean_wall_seconds": round(float(np.mean([g["wall_seconds"] for g in games])), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired 1v1 benchmark: Ripple v1.1 vs London (native 120 Hz cadence)")
    ap.add_argument("--opponent", choices=["london", "nexto", "necto", "agudo"], default="london")
    ap.add_argument("--opponent-bundle", default=None)
    ap.add_argument("--modes", nargs="+", default=["deterministic"], choices=["deterministic", "stochastic", "kl", "inverse-kl"])
    ap.add_argument("--stochastic-kickoffs", action="store_true")
    ap.add_argument("--seed-pairs", type=int, default=16, help="Seed pairs per start_mode (16 = 32 side-swapped games)")
    ap.add_argument("--base-seed", type=int, default=202601)
    ap.add_argument("--regulation-seconds", type=float, default=180.0)
    ap.add_argument("--kickoff-window-seconds", type=float, default=10.0)
    ap.add_argument("--start-modes", nargs="+", default=["kickoff", "open_play"], choices=["kickoff", "open_play"])
    ap.add_argument("--snapshot-bank", default=str(REPO_ROOT / "data" / "kaggle_replays" / "subgames_1v1.bin"))
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--out", default=str(REPO_ROOT / "runs" / "ripple_bench" / "ripple_v1_1_vs_london_32g.json"))
    args = ap.parse_args()

    t_start = time.perf_counter()
    results_by_arm: dict[str, Any] = {}
    all_games: list[dict[str, Any]] = []

    for mode in args.modes:
        fixtures: list[dict[str, Any]] = []
        for start_mode in args.start_modes:
            for p_idx in range(args.seed_pairs):
                seed = args.base_seed + p_idx * 17
                fixtures.append({"seed": seed, "side": 0, "start_mode": start_mode})
                fixtures.append({"seed": seed, "side": 1, "start_mode": start_mode})

        n_workers = min(max(1, args.workers), len(fixtures))
        snap_path = args.snapshot_bank if "open_play" in args.start_modes else None
        if snap_path and not Path(snap_path).is_file():
            raise FileNotFoundError(f"Open-play snapshot bank not found: {snap_path}")

        print(
            f"[bench] mode={mode} vs {args.opponent} | start_modes={args.start_modes} | "
            f"games={len(fixtures)} ({args.seed_pairs} pairs/start_mode) | reg={args.regulation_seconds:.0f}s | workers={n_workers}",
            flush=True,
        )

        if n_workers <= 1:
            mode_games = _worker_run_chunk(
                {
                    "mode": mode,
                    "stochastic_kickoffs": args.stochastic_kickoffs,
                    "opponent": args.opponent,
                    "opponent_bundle": args.opponent_bundle,
                    "regulation_seconds": args.regulation_seconds,
                    "kickoff_window_seconds": args.kickoff_window_seconds,
                    "snapshot_bank": snap_path,
                    "fixtures": fixtures,
                }
            )
        else:
            buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
            for idx, fx in enumerate(fixtures):
                buckets[idx % n_workers].append(fx)
            payloads = [
                {
                    "mode": mode,
                    "stochastic_kickoffs": args.stochastic_kickoffs,
                    "opponent": args.opponent,
                    "opponent_bundle": args.opponent_bundle,
                    "regulation_seconds": args.regulation_seconds,
                    "kickoff_window_seconds": args.kickoff_window_seconds,
                    "snapshot_bank": snap_path,
                    "fixtures": b,
                }
                for b in buckets
                if b
            ]
            ctx = multiprocessing.get_context("spawn")
            mode_games = []
            with concurrent.futures.ProcessPoolExecutor(max_workers=len(payloads), mp_context=ctx) as ex:
                for chunk in ex.map(_worker_run_chunk, payloads):
                    mode_games.extend(chunk)

        all_games.extend(mode_games)
        for start_mode in args.start_modes:
            sub = [g for g in mode_games if g["start_mode"] == start_mode]
            s = _summarize(sub)
            key = f"{mode}__{start_mode}"
            results_by_arm[key] = s
            print(
                f"  [{key}] WR={100*s['winrate']:.1f}% +/- {100*s['winrate_paired_se']:.1f}% "
                f"(CI95 {100*s['winrate_ci95'][0]:.1f}-{100*s['winrate_ci95'][1]:.1f}%) | "
                f"WDL={s['record_wdl']} | Goals={s['goals_for']}-{s['goals_against']} "
                f"(GD={s['goal_diff_per_game']:+.2f}+/-{s['goal_diff_se']:.2f}/g; "
                f"KO={s['kickoff_goals_for']}-{s['kickoff_goals_against']} [{s['kickoff_gd_per_game']:+.2f}/g], "
                f"OP={s['open_play_goals_for']}-{s['open_play_goals_against']} [{s['open_play_gd_per_game']:+.2f}/g]) | "
                f"pred_cache={100*s['ball_pred_cache_hit_rate']:.1f}% | {s['mean_wall_seconds']:.1f}s/g",
                flush=True,
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "ripple_commit": "7ca4273a891ab1d04d001b48cb86f1bc8914aa85",
        "ripple_cadence": {"tick_skip": 4, "action_delay": 0, "queue_steps": 6, "queue_ms": 200},
        "opponent": args.opponent,
        "opponent_bundle": args.opponent_bundle,
        "opponent_cadence": {"tick_skip": 8, "action_delay": 7},
        "regulation_seconds": args.regulation_seconds,
        "kickoff_window_seconds": args.kickoff_window_seconds,
        "stochastic_kickoffs": args.stochastic_kickoffs,
        "seed_pairs": args.seed_pairs,
        "base_seed": args.base_seed,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "summary": results_by_arm,
        "games": all_games,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {out_path} ({report['elapsed_seconds']:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
