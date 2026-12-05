#!/usr/bin/env python3
"""Parallel side-swapped H2H evaluator between two EntityTx checkpoints (>=30 games)."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.eval.bots import ElementBot, EntityTxPolicy, LondonBot, NectoBot, NextoBot
from rl.eval.domain import anchor_policy_hash
from rl.eval.runner import run_match_1v1
from rl.telemetry import checkpoint_dict_from_bundle, push_eval_matches


def _build_policy(spec: str, device: str):
    low = spec.strip().lower()
    if low == "element":
        return ElementBot(REPO_ROOT / "third_party_bots" / "element" / "model.p", device=device)
    if low == "necto":
        return NectoBot(REPO_ROOT / "third_party_bots" / "necto" / "necto-model.pt", device=device)
    if low == "nexto":
        return NextoBot(REPO_ROOT / "third_party_bots" / "nexto" / "nexto-model.pt", device=device)
    if low == "london":
        return LondonBot(REPO_ROOT / "third_party_bots" / "redd", device=device)
    return EntityTxPolicy(spec, device=device, deterministic=True)


def _worker(payload: dict) -> list[dict]:
    torch.set_num_threads(1)
    pol_a = _build_policy(payload["bundle_a"], device=payload["device"])
    pol_b = _build_policy(payload["bundle_b"], device=payload["device"])
    out = []
    for seed, side in payload["jobs"]:
        if side == 0:
            r = run_match_1v1(
                pol_a, pol_b, seed=seed,
                regulation_seconds=payload["regulation_seconds"],
                collision_meshes_dir=payload["assets_dir"],
            )
            ag, bg = r["blue_goals"], r["orange_goals"]
            ako, bko = r["blue_kickoff_goals"], r["orange_kickoff_goals"]
            aop, bop = r["blue_open_play_goals"], r["orange_open_play_goals"]
        else:
            r = run_match_1v1(
                pol_b, pol_a, seed=seed,
                regulation_seconds=payload["regulation_seconds"],
                collision_meshes_dir=payload["assets_dir"],
            )
            ag, bg = r["orange_goals"], r["blue_goals"]
            ako, bko = r["orange_kickoff_goals"], r["blue_kickoff_goals"]
            aop, bop = r["orange_open_play_goals"], r["blue_open_play_goals"]
        score = 0.5 if ag == bg else float(ag > bg)
        out.append({
            "seed": seed, "side": side,
            "a_goals": ag, "b_goals": bg,
            "a_ko": ako, "b_ko": bko,
            "a_op": aop, "b_op": bop,
            "a_score": score,
        })
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--seed-pairs", type=int, default=15, help="15 pairs = 30 side-swapped games")
    p.add_argument("--regulation-seconds", type=float, default=180.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    t0 = time.perf_counter()
    jobs = [(20260905 + i * 97, side) for i in range(args.seed_pairs) for side in (0, 1)]
    buckets = [[] for _ in range(max(1, args.workers))]
    for idx, j in enumerate(jobs):
        buckets[idx % len(buckets)].append(j)
    payloads = [
        {
            "bundle_a": args.a,
            "bundle_b": args.b,
            "device": args.device,
            "regulation_seconds": args.regulation_seconds,
            "assets_dir": str(REPO_ROOT / "assets"),
            "jobs": b,
        }
        for b in buckets if b
    ]
    ctx = multiprocessing.get_context("spawn")
    rows: list[dict] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(payloads), mp_context=ctx) as ex:
        for part in ex.map(_worker, payloads):
            rows.extend(part)

    n = len(rows)
    pts_a = sum(r["a_score"] for r in rows)
    pts_b = n - pts_a
    wr = pts_a / max(n, 1)
    p_clip = min(max(wr, 1e-4), 1.0 - 1e-4)
    se = math.sqrt(p_clip * (1.0 - p_clip) / max(n, 1))
    elo_diff = 400.0 * math.log10(p_clip / (1.0 - p_clip))
    res = {
        "a": args.a,
        "b": args.b,
        "games": n,
        "a_points": pts_a,
        "b_points": pts_b,
        "a_winrate": wr,
        "se": se,
        "ci95": [max(0.0, wr - 1.96 * se), min(1.0, wr + 1.96 * se)],
        "elo_diff_a_minus_b": elo_diff,
        "a_goals": sum(r["a_goals"] for r in rows),
        "b_goals": sum(r["b_goals"] for r in rows),
        "a_kickoff_goals": sum(r["a_ko"] for r in rows),
        "a_open_play_goals": sum(r["a_op"] for r in rows),
        "b_kickoff_goals": sum(r["b_ko"] for r in rows),
        "b_open_play_goals": sum(r["b_op"] for r in rows),
        "wall_seconds": time.perf_counter() - t0,
    }
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(txt + "\n", encoding="utf-8")

    # Push H2H match to central telemetry server (no-op when unconfigured)
    def _spec_to_cp(spec: str) -> dict:
        low = spec.strip().lower()
        if low in {"element", "necto", "nexto", "london"}:
            nm = f"external_{low}"
            return {"policy_hash": anchor_policy_hash(nm), "name": nm, "kind": "external", "step": 0}
        cp = checkpoint_dict_from_bundle(spec)
        if cp is not None:
            return cp
        return {"policy_hash": anchor_policy_hash(spec), "name": Path(spec).name, "kind": "checkpoint", "step": 0}

    cp_a = _spec_to_cp(args.a)
    cp_b = _spec_to_cp(args.b)
    push_eval_matches(
        [
            {
                "policy_a_hash": cp_a["policy_hash"],
                "policy_b_hash": cp_b["policy_hash"],
                "mode": "1v1",
                "ruleset": f"regulation_{int(round(args.regulation_seconds))}s",
                "suite_id": "h2h",
                "eval_kind": "h2h",
                "games": n,
                "a_points": pts_a,
                "b_points": pts_b,
                "a_goals": res["a_goals"],
                "b_goals": res["b_goals"],
                "a_ko_goals": res["a_kickoff_goals"],
                "a_open_goals": res["a_open_play_goals"],
                "b_ko_goals": res["b_kickoff_goals"],
                "b_open_goals": res["b_open_play_goals"],
                "wall_seconds": res["wall_seconds"],
            }
        ],
        checkpoints=[cp_a, cp_b],
    )


if __name__ == "__main__":
    main()
