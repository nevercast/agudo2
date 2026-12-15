"""Unit & integration tests for the pruned Active-Frontier 1v1 Gauntlet + Galactus + 300s multi-mode suite."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from rl.eval.domain import (
    RLGYM_ANCHOR_NAME,
    RLGYM_RIPPLE_ANCHOR_NAME,
    Candidate,
    anchor_elo_for_mode,
    anchor_policy_hash,
    fit_bradley_terry,
    paired_games,
    ripple_anchor_elo_for_mode,
)
from rl.eval.ledger import GauntletLedger
from rl.eval.runner import run_match_1v1
import scripts.eval_gauntlet_8anchor as g8
import scripts.eval_multimode_external_gauntlet as gmm

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_active_frontier_roster_and_multimode_defaults() -> None:
    """Active 1v1 frontier must be [ripple, galactus, chronos]; 300s suite defaults to [ripple, galactus, chronos]."""
    assert [name for name, _ in g8.ACTIVE_FRONTIER_ANCHORS] == [
        "external_ripple",
        "external_galactus",
        "external_chronos",
    ]
    assert [name for name, _ in g8.LEGACY_SATURATED_ANCHORS] == [
        "cheese_atba_shooter",
        "external_tensorbot",
        "external_element",
        "external_necto",
        "external_nexto",
        "external_london",
    ]
    args = gmm.parse_args(["--candidates", "a=runs/fake", "--json-out", "out.json"])
    assert args.opponents == ["ripple", "galactus", "chronos"]


def test_pruned_frontier_connects_cleanly_to_existing_ledger_nexto_anchor(tmp_path: Path) -> None:
    """A new candidate playing ONLY [ripple, galactus, chronos] + H2H vs prior trunk must connect to Nexto=1102 in ledger.sqlite."""
    real_ledger = REPO_ROOT / "runs/gauntlet_8anchor_5b_ledger/ledger.sqlite"
    if not real_ledger.is_file():
        pytest.skip("Historical ledger.sqlite not present locally")

    # Copy ledger to tmp_path so the real ledger is NEVER touched
    tmp_ledger_dir = tmp_path / "ledger_copy"
    tmp_ledger_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(real_ledger, tmp_ledger_dir / "ledger.sqlite")

    with GauntletLedger(tmp_ledger_dir, pool_id=g8.POOL_ID) as ledger:
        prior_games = ledger.all_games()
        prior_cands = ledger.all_candidates()

    cand_map = {c.policy_hash: c for c in prior_cands}
    nexto_hash = anchor_policy_hash(RLGYM_ANCHOR_NAME)
    assert nexto_hash in cand_map, "external_nexto must remain in historical ledger"

    # Add external_galactus + synthetic 15B candidate playing ONLY frontier + H2H vs 14B trunk
    gal_cand = Candidate(
        policy_hash=anchor_policy_hash("external_galactus"),
        name="external_galactus",
        step=0,
        source_run_id="gauntlet-anchor",
        kind="external",
        anchor=True,
    )
    cand_15b = Candidate(
        policy_hash="synthetic_15b_frontier_test_hash",
        name="gen5-t2-25-test@15B",
        step=15_000_000_000,
        source_run_id="gen5-t2-25-test",
        kind="checkpoint",
        anchor=False,
    )
    cand_map.setdefault(gal_cand.policy_hash, gal_cand)
    cand_map[cand_15b.policy_hash] = cand_15b

    rip_cand = cand_map[anchor_policy_hash("external_ripple")]
    chr_cand = cand_map[anchor_policy_hash("external_chronos")]

    synth_games: list[dict] = []
    for opp, wins in ((rip_cand, 14), (gal_cand, 10), (chr_cand, 5)):
        fxs = paired_games(cand_15b, opp, tournament_seed=20260905, seed_pairs=8)
        for i, fx in enumerate(fxs):
            synth_games.append({**fx, "left_score": 1.0 if i < wins else 0.0})

    ratings = fit_bradley_terry(
        list(cand_map.values()),
        [*prior_games, *synth_games],
        anchor_hash=nexto_hash,
        anchor_elo=anchor_elo_for_mode("1v1"),
    )

    assert ratings[nexto_hash]["elo"] == pytest.approx(1102.0, abs=1e-6)
    assert ratings[nexto_hash]["standard_error"] == 0.0
    assert 1500.0 < ratings[cand_15b.policy_hash]["elo"] < 2300.0
    assert 0.0 < ratings[cand_15b.policy_hash]["standard_error"] < 150.0
    assert 1200.0 < ratings[gal_cand.policy_hash]["elo"] < 2600.0
    assert 0.0 < ratings[gal_cand.policy_hash]["standard_error"] < 250.0


def test_ripple_fallback_anchor_without_nexto() -> None:
    """When external_nexto is omitted (e.g. 300s ripple/galactus/chronos), BT fit pins calibrated external_ripple cleanly."""
    names = ["cand_a", "external_ripple", "external_galactus", "external_chronos"]
    cands = [
        Candidate(policy_hash=n, name=n, step=0, source_run_id=n, kind="external" if n.startswith("external_") else "checkpoint", anchor=(n == RLGYM_RIPPLE_ANCHOR_NAME))
        for n in names
    ]
    games = [
        {"left_policy_hash": "cand_a", "right_policy_hash": "external_ripple", "left_score": 1.0, "count": 12},
        {"left_policy_hash": "cand_a", "right_policy_hash": "external_ripple", "left_score": 0.0, "count": 4},
        {"left_policy_hash": "cand_a", "right_policy_hash": "external_galactus", "left_score": 1.0, "count": 10},
        {"left_policy_hash": "cand_a", "right_policy_hash": "external_galactus", "left_score": 0.0, "count": 6},
        {"left_policy_hash": "cand_a", "right_policy_hash": "external_chronos", "left_score": 1.0, "count": 4},
        {"left_policy_hash": "cand_a", "right_policy_hash": "external_chronos", "left_score": 0.0, "count": 12},
    ]
    for mode, expected_rip in (("1v1", 1398.7), ("2v2", 2243.1), ("3v3", 2085.0)):
        anchor_elo = ripple_anchor_elo_for_mode(mode)
        assert anchor_elo == pytest.approx(expected_rip)
        bt = fit_bradley_terry(cands, games, anchor_hash=RLGYM_RIPPLE_ANCHOR_NAME, anchor_elo=anchor_elo)
        assert bt[RLGYM_RIPPLE_ANCHOR_NAME]["elo"] == pytest.approx(expected_rip)
        assert bt["external_chronos"]["elo"] > bt["cand_a"]["elo"] > bt["external_galactus"]["elo"] > bt["external_ripple"]["elo"]


def test_galactus_worker_bot_1v1_match_smoke() -> None:
    """Verify _get_worker_bot('external_galactus') loads GalactusBot and completes a 3s RocketSim 1v1 match cleanly."""
    if not (REPO_ROOT / "third_party_bots/galactus").is_dir():
        pytest.skip("third_party_bots/galactus not present locally")

    g8._WORKER_BOTS.clear()
    g8._WORKER_REPO_ROOT = REPO_ROOT
    gal = g8._get_worker_bot("external_galactus")
    atba = g8._get_worker_bot("cheese_atba_shooter")
    res = run_match_1v1(
        gal,
        atba,
        seed=42,
        regulation_seconds=3.0,
        tick_skip=8,
        action_delay=7,
        collision_meshes_dir=REPO_ROOT / "assets",
    )
    assert res["blue_goals"] >= 0 and res["orange_goals"] >= 0
