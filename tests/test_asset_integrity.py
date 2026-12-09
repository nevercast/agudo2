"""Integrity checks for Phase 0 protected canonical assets and clean Gen-5 config defaults."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_protected_ledgers_and_external_bots_present() -> None:
    ledger_8 = REPO_ROOT / "runs/gauntlet_8anchor_5b_ledger/ledger.sqlite"
    ledger_6 = REPO_ROOT / "runs/gauntlet_6anchor_ledger/ledger.sqlite"
    if ledger_8.is_file():
        with sqlite3.connect(ledger_8) as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
        assert cnt >= 900, f"Expected >= 900 games in 8-anchor ledger, got {cnt}"
    if ledger_6.is_file():
        with sqlite3.connect(ledger_6) as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
        assert cnt >= 700, f"Expected >= 700 games in 6-anchor ledger, got {cnt}"

    for bot_dir in ("chronos", "element", "necto", "nexto", "redd", "ripple", "tensorbot"):
        assert (REPO_ROOT / "third_party_bots" / bot_dir).is_dir(), f"Missing external bot {bot_dir}"


def test_active_gpu_configs_enforce_min_steady_sps() -> None:
    cfg_dir = REPO_ROOT / "configs"
    for p in sorted(cfg_dir.glob("*.yaml")):
        if "smoke_cpu" in p.name or "day1_bench" in p.name or "warmup" in p.name:
            continue
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        ppo = data.get("ppo", {})
        assert float(ppo.get("min_steady_sps", 0.0)) > 0.0, (
            f"GPU training config {p.name} must keep ppo.min_steady_sps > 0 (AGENTS.md)"
        )
