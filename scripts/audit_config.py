#!/usr/bin/env python3
"""Automated config & technique audit CLI for agudo2 training YAMLs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.config import load_train_config
from rl.config_audit import (
    DEFAULT_BASELINE_PATH,
    format_config_audit_banner,
    summarize_config_audit,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit agudo2 TrainConfig YAML for drift & active techniques.")
    p.add_argument("--config", type=str, required=True, help="Target TrainConfig YAML path")
    p.add_argument(
        "--baseline",
        type=str,
        default=DEFAULT_BASELINE_PATH,
        help=f"Golden baseline YAML path for diffing (default: {DEFAULT_BASELINE_PATH}; '' to disable)",
    )
    p.add_argument("--json", action="store_true", help="Emit full JSON report")
    p.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero (1) if any CRITICAL warning is detected",
    )
    return p.parse_args()


def _fmt_val(v: object) -> str:
    if isinstance(v, list) and (len(v) > 4 or any(isinstance(x, (list, dict)) for x in v)):
        return f"[{len(v)} items]"
    if isinstance(v, dict) and len(v) > 3:
        return f"{{{len(v)} keys}}"
    return repr(v)


def main() -> int:
    args = parse_args()
    cfg = load_train_config(args.config)
    base_cfg = load_train_config(args.baseline) if args.baseline else None
    report = summarize_config_audit(
        cfg,
        baseline_cfg=base_cfg,
        baseline_name=args.baseline,
    )

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(format_config_audit_banner(report))
        info_warnings = [w for w in report["warnings"] if w["severity"] == "INFO"]
        if info_warnings:
            print("\nDormant / Info Details:")
            for w in info_warnings:
                print(f"  [INFO] {w['code']}: {w['message']}")
        if report["baseline_loaded"]:
            diffs = report["baseline_diffs"]
            print(f"\nConfig Diff vs {report['baseline_name']} ({len(diffs)} field(s)):")
            for d in diffs:
                print(
                    f"  {d['path']}: {_fmt_val(d['baseline_val'])} -> {_fmt_val(d['current_val'])}"
                )

    if args.strict and report["warning_counts"]["critical"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
