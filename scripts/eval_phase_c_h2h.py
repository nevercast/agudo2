#!/usr/bin/env python3
"""Parallel multi-mode (1v1 / 2v2 / 3v3) H2H Round-Robin & External Anchor Evaluator.

Used for Phase C Fair-Fight Epoch Ablations (strict AGENTS.md statistical rigor):
  - `>= 30` side-swapped games (`--seed-pairs 15`) per direct H2H pair per mode
  - Reports win rate, standard error, 95% CI, goals for/against, and kickoff/open-play split.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import math
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.eval.domain import anchor_policy_hash
from rl.eval.fast_batch import BatchedEvalContext
from rl.telemetry import checkpoint_dict_from_bundle, push_eval_matches


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Multi-Mode H2H Round-Robin Evaluator (Batched GPU/CPU)")
    ap.add_argument("--bundles", nargs="+", required=True, help="List of name=bundle_path entries")
    ap.add_argument("--modes", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--seed-pairs", type=int, default=15, help="15 seed pairs = 30 side-swapped games/pair")
    ap.add_argument("--regulation-seconds", type=float, default=180.0)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--device", type=str, default="auto", help="auto (CUDA if available else CPU), cuda, or cpu")
    ap.add_argument("--workers", type=int, default=16, help="Total C++ RocketSim worker threads across paired SimGroups")
    ap.add_argument("--external-opps", nargs="*", default=[], help="Optional external bots (e.g. nexto necto london chronos)")
    ap.add_argument("--external-pairs", type=int, default=8, help="8 seed pairs = 16 side-swapped games")
    ap.add_argument("--json-out", type=str, required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.perf_counter()
    entries: list[tuple[str, Path]] = []
    for raw in args.bundles:
        if "=" not in raw:
            raise ValueError(f"Expected name=path, got {raw!r}")
        nm, p = raw.split("=", 1)
        entries.append((nm.strip(), Path(p.strip())))

    ev_ctx = BatchedEvalContext(device=args.device, sim_threads=int(args.workers))
    print(
        f"BatchedEvalContext | device={ev_ctx.device} bf16={ev_ctx.use_bf16} "
        f"sim_threads={ev_ctx.sim_threads} | bundles={len(entries)} modes={args.modes}",
        flush=True,
    )
    results: dict[str, Any] = {
        "bundles": {nm: str(p) for nm, p in entries},
        "modes": args.modes,
        "seed_pairs": args.seed_pairs,
        "regulation_seconds": args.regulation_seconds,
        "device": str(ev_ctx.device),
        "h2h": {},
        "external": {},
    }

    for ts in args.modes:
        mode = f"{ts}v{ts}"
        results["h2h"][mode] = {}
        for pi, ((na, pa), (nb, pb)) in enumerate(itertools.combinations(entries, 2)):
            t_m = time.perf_counter()
            ev = ev_ctx.eval_matchup(
                bundle=pa,
                opp_spec=str(pb),
                team_size=ts,
                temp=args.temp,
                seed_pairs=args.seed_pairs,
                regulation_seconds=args.regulation_seconds,
                base_seed=900000 + ts * 10000 + pi * 500,
            )
            wr = ev["winrate"]
            se = ev["se"]
            ev["ci95_low"] = round(max(0.0, wr - 1.96 * se), 4)
            ev["ci95_high"] = round(min(1.0, wr + 1.96 * se), 4)
            key = f"{na}_vs_{nb}"
            results["h2h"][mode][key] = ev
            print(
                f"[H2H {mode}] {na:18s} vs {nb:18s}: "
                f"wr={wr*100:5.1f}% ± {se*100:4.1f}% "
                f"(CI95 {ev['ci95_low']*100:4.1f}-{ev['ci95_high']*100:4.1f}%, "
                f"pts={ev['points']:4.1f}/{ev['games']}, goals={ev['goals_for']}-{ev['goals_against']}) "
                f"[{time.perf_counter()-t_m:.1f}s]",
                flush=True,
            )

        if args.external_opps:
            results["external"][mode] = {}
            for ei, (na, pa) in enumerate(entries):
                for oi, opp in enumerate(args.external_opps):
                    if ts > 1 and opp in ("element", "london"):
                        continue
                    t_m = time.perf_counter()
                    ev = ev_ctx.eval_matchup(
                        bundle=pa,
                        opp_spec=opp,
                        team_size=ts,
                        temp=args.temp,
                        seed_pairs=args.external_pairs,
                        regulation_seconds=args.regulation_seconds,
                        base_seed=950000 + ts * 10000 + ei * 1000 + oi * 100,
                    )
                    wr = ev["winrate"]
                    se = ev["se"]
                    ev["ci95_low"] = round(max(0.0, wr - 1.96 * se), 4)
                    ev["ci95_high"] = round(min(1.0, wr + 1.96 * se), 4)
                    key = f"{na}_vs_{opp}"
                    results["external"][mode][key] = ev
                    print(
                        f"[EXT {mode}] {na:18s} vs {opp:18s}: "
                        f"wr={wr*100:5.1f}% ± {se*100:4.1f}% "
                        f"(pts={ev['points']:4.1f}/{ev['games']}, goals={ev['goals_for']}-{ev['goals_against']}) "
                        f"[{time.perf_counter()-t_m:.1f}s]",
                        flush=True,
                    )

    results["wall_seconds"] = round(time.perf_counter() - t0, 1)
    out_p = Path(args.json_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Push all multi-mode H2H and external anchor matches to central telemetry server
    cp_by_name: dict[str, dict[str, Any]] = {}
    for nm, p in entries:
        cp = checkpoint_dict_from_bundle(p, name=nm)
        if cp is None:
            cp = {"policy_hash": anchor_policy_hash(nm), "name": nm, "kind": "checkpoint", "step": 0}
        cp_by_name[nm] = cp

    checkpoints_out = list(cp_by_name.values())
    seen_ext: set[str] = set()
    matches_out: list[dict[str, Any]] = []
    ruleset = f"regulation_{int(round(args.regulation_seconds))}s"

    for mode, pairs_map in results["h2h"].items():
        for (na, _), (nb, _) in itertools.combinations(entries, 2):
            ev = pairs_map.get(f"{na}_vs_{nb}")
            if not ev:
                continue
            g = int(ev["games"])
            pts = float(ev["points"])
            matches_out.append(
                {
                    "policy_a_hash": cp_by_name[na]["policy_hash"],
                    "policy_b_hash": cp_by_name[nb]["policy_hash"],
                    "mode": mode,
                    "ruleset": ruleset,
                    "suite_id": "multimode-h2h",
                    "eval_kind": "h2h",
                    "games": g,
                    "a_points": pts,
                    "b_points": float(g) - pts,
                    "a_goals": int(ev.get("goals_for", 0)),
                    "b_goals": int(ev.get("goals_against", 0)),
                    "a_ko_goals": ev.get("kickoff_goals_for"),
                    "a_open_goals": ev.get("open_play_goals_for"),
                    "b_ko_goals": ev.get("kickoff_goals_against"),
                    "b_open_goals": ev.get("open_play_goals_against"),
                }
            )

    for mode, ext_map in results["external"].items():
        for na, _ in entries:
            for opp in args.external_opps:
                ev = ext_map.get(f"{na}_vs_{opp}")
                if not ev:
                    continue
                ext_name = opp if opp.startswith("external_") else f"external_{opp.lower()}"
                ext_hash = anchor_policy_hash(ext_name)
                if ext_hash not in seen_ext:
                    seen_ext.add(ext_hash)
                    checkpoints_out.append(
                        {"policy_hash": ext_hash, "name": ext_name, "kind": "external", "step": 0}
                    )
                g = int(ev["games"])
                pts = float(ev["points"])
                matches_out.append(
                    {
                        "policy_a_hash": cp_by_name[na]["policy_hash"],
                        "policy_b_hash": ext_hash,
                        "mode": mode,
                        "ruleset": ruleset,
                        "suite_id": "multimode-external",
                        "eval_kind": "gauntlet",
                        "games": g,
                        "a_points": pts,
                        "b_points": float(g) - pts,
                        "a_goals": int(ev.get("goals_for", 0)),
                        "b_goals": int(ev.get("goals_against", 0)),
                        "a_ko_goals": ev.get("kickoff_goals_for"),
                        "a_open_goals": ev.get("open_play_goals_for"),
                        "b_ko_goals": ev.get("kickoff_goals_against"),
                        "b_open_goals": ev.get("open_play_goals_against"),
                    }
                )

    if matches_out:
        push_eval_matches(matches_out, checkpoints=checkpoints_out)

    print(f"\nH2H ROUND-ROBIN COMPLETE -> {out_p} (wall={results['wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
