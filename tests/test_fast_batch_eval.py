"""Tests for BatchedEvalContext (fast paired-SimGroup GPU/CPU H2H & external eval)."""
from __future__ import annotations

from pathlib import Path

import pytest

from rl.eval.fast_batch import BatchedEvalContext

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_4B = REPO_ROOT / "runs" / "checkpoints" / "gen4_4b_final"
CKPT_3B = REPO_ROOT / "runs" / "checkpoints" / "gen4_2b_3000m"


@pytest.mark.skipif(not (CKPT_4B / "weights.pt").is_file(), reason="local 4B checkpoint not present")
def test_batched_h2h_and_external_smoke():
    ctx = BatchedEvalContext(device="cpu", sim_threads=4, repo_root=REPO_ROOT)

    # 1) EntityTx vs EntityTx H2H (1v1 & 2v2, deterministic paired seeds)
    ev1 = ctx.eval_matchup(
        bundle=CKPT_4B,
        opp_spec=str(CKPT_3B),
        team_size=1,
        seed_pairs=2,
        regulation_seconds=10.0,
        base_seed=12345,
    )
    assert ev1["games"] == 4
    assert 0.0 <= ev1["winrate"] <= 1.0
    assert ev1["ko_for"] + ev1["open_for"] == ev1["goals_for"]
    assert ev1["ko_against"] + ev1["open_against"] == ev1["goals_against"]

    # Deterministic repeat must match bit-for-bit
    ev1_rep = ctx.eval_matchup(
        bundle=CKPT_4B,
        opp_spec=str(CKPT_3B),
        team_size=1,
        seed_pairs=2,
        regulation_seconds=10.0,
        base_seed=12345,
    )
    assert ev1_rep == ev1

    # 2) External anchors (chronos 2v2 + nexto 1v1 + london 1v1)
    for opp, ts in (("london", 1), ("nexto", 1), ("chronos", 2)):
        ev_ext = ctx.eval_matchup(
            bundle=CKPT_4B,
            opp_spec=opp,
            team_size=ts,
            seed_pairs=1,
            regulation_seconds=8.0,
            base_seed=54321,
        )
        assert ev_ext["games"] == 2
        assert ev_ext["mode"] == f"{ts}v{ts}"
        assert ev_ext["ko_for"] + ev_ext["open_for"] == ev_ext["goals_for"]
