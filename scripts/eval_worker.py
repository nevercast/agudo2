#!/usr/bin/env python3
"""Isolated low-priority Gauntlet evaluation worker CLI for agudo2."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.config import EvalConfig
from rl.eval import calibrate_gauntlet_anchors, run_gauntlet


def _lower_process_priority() -> None:
    try:
        if hasattr(os, "nice"):
            os.nice(10)
    except OSError:
        pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="agudo2 Isolated Gauntlet Evaluation Worker")
    p.add_argument("--bundle", type=str, default=None, help="Path to checkpoint bundle directory")
    p.add_argument(
        "--calibrate-anchors",
        action="store_true",
        help="Run round-robin calibration tournament across Gauntlet anchors first",
    )
    p.add_argument("--ledger-dir", type=str, default="runs/gauntlet_ledger")
    p.add_argument("--pool-id", type=str, default="p1-gauntlet-1v1")
    p.add_argument("--regulation-seconds", type=float, default=300.0)
    p.add_argument("--seed-pairs", type=int, default=2)
    p.add_argument("--seed", type=int, default=20260905)
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--workers", type=int, default=1, help="Parallel Gauntlet worker processes")
    p.add_argument("--no-external", action="store_true", help="Skip Nexto/London external bots")
    p.add_argument("--anchors", type=str, nargs="*", default=None, help="Subset of anchor names")
    p.add_argument("--json-out", type=str, default=None, help="Optional path to write JSON report")
    return p.parse_args()


def main() -> None:
    _lower_process_priority()
    args = parse_args()
    if not args.calibrate_anchors and not args.bundle:
        raise SystemExit("Specify --bundle <path> and/or --calibrate-anchors")
    cfg = EvalConfig(
        ledger_dir=args.ledger_dir,
        pool_id=args.pool_id,
        regulation_seconds=args.regulation_seconds,
        seed_pairs=args.seed_pairs,
        tournament_seed=args.seed,
        collision_meshes_dir=str(REPO_ROOT / "assets"),
        device=args.device,
        max_workers=max(1, int(args.workers)),
    )
    report: dict = {}
    if args.calibrate_anchors:
        cal = calibrate_gauntlet_anchors(
            cfg,
            repo_root=REPO_ROOT,
            include_external=not args.no_external,
            anchor_names=args.anchors,
        )
        report = cal
    if args.bundle:
        report = run_gauntlet(
            args.bundle,
            cfg,
            repo_root=REPO_ROOT,
            include_external=not args.no_external,
            anchor_names=args.anchors,
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
