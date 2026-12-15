"""Tests for isolated post-Tier-2 uneven handicap evaluation (1v2, 1v3, 2v3)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.eval_uneven_handicap import (
    ENTITY_COUNT,
    ENTITY_DIM,
    NUM_ACTIONS,
    UnevenTeamPolicy,
    parse_handicap,
    project_state_for_london,
    run_uneven_game,
    summarize_matchup,
)
from sim_core import MatchSim

REPO_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_16B = REPO_ROOT / "runs" / "tier2_ablations" / "checkpoints" / "t2_26_inoc"


def test_parse_handicap_valid_and_invalid() -> None:
    assert parse_handicap("1v2") == (1, 2)
    assert parse_handicap("1v3") == (1, 3)
    assert parse_handicap("2v3") == (2, 3)
    with pytest.raises(ValueError):
        parse_handicap("1v4")
    with pytest.raises(ValueError):
        parse_handicap("invalid")


@pytest.mark.parametrize("num_blue,num_orange", [(1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2)])
def test_matchsim_asymmetric_shapes_and_obs(num_blue: int, num_orange: int) -> None:
    sim = MatchSim(num_blue, num_orange, seed=42, collision_meshes_dir=str(REPO_ROOT / "assets"))
    sim.reset_kickoff(42)
    total = num_blue + num_orange
    entities = torch.zeros((total, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    entity_mask = torch.zeros((total, ENTITY_COUNT), dtype=torch.uint8)
    action_mask = torch.zeros((total, NUM_ACTIONS), dtype=torch.uint8)
    sim.fill_all_obs(entities.data_ptr(), entity_mask.data_ptr(), action_mask.data_ptr())

    st = sim.get_state()
    assert len(st["cars"]) == total
    assert sum(1 for c in st["cars"] if c["team"] == 0) == num_blue
    assert sum(1 for c in st["cars"] if c["team"] == 1) == num_orange
    assert torch.isfinite(entities).all()
    assert int(action_mask.sum().item()) > 0


def test_project_state_for_london_1v2_and_2v3() -> None:
    sim = MatchSim(2, 3, seed=7, collision_meshes_dir=str(REPO_ROOT / "assets"))
    sim.reset_kickoff(7)
    st = sim.get_state()
    # Project from Orange car idx 2 (team=1) -> must produce [ego(team=1), opp(team=0)]
    proj = project_state_for_london(st, 2)
    assert len(proj["cars"]) == 2
    assert proj["cars"][0]["team"] == 1
    assert proj["cars"][1]["team"] == 0


@pytest.mark.skipif(not CANONICAL_16B.exists(), reason="Canonical 16B checkpoint not present locally")
def test_side_swapped_uneven_1v2_london_and_2v3_nexto_smoke() -> None:
    agudo_1 = UnevenTeamPolicy(f"agudo:{CANONICAL_16B}", 1, REPO_ROOT, seed=101, device="cpu")
    london_2 = UnevenTeamPolicy("london", 2, REPO_ROOT, seed=102, device="cpu")

    # Side-swapped 1v2 vs London (short 5s smoke each)
    g_a = run_uneven_game(
        blue_policy=agudo_1,
        orange_policy=london_2,
        num_blue=1,
        num_orange=2,
        agudo_team=0,
        seed=101,
        match_seconds=5.0,
        collision_meshes_dir=REPO_ROOT / "assets",
    )
    g_b = run_uneven_game(
        blue_policy=london_2,
        orange_policy=agudo_1,
        num_blue=2,
        num_orange=1,
        agudo_team=1,
        seed=101,
        match_seconds=5.0,
        collision_meshes_dir=REPO_ROOT / "assets",
    )
    assert g_a.n_agudo == 1 and g_a.n_opp == 2
    assert g_b.n_agudo == 1 and g_b.n_opp == 2
    assert g_a.behavioral_raw["frames"] > 0 and g_b.behavioral_raw["frames"] > 0

    summary = summarize_matchup([(g_a.__dict__, g_b.__dict__)])
    assert summary["games"] == 2
    assert 0.0 <= summary["winrate"] <= 1.0
    assert "cand" in summary["behavioral"] and "opp" in summary["behavioral"]

    # 2v3 vs Nexto (short 3s smoke)
    agudo_2 = UnevenTeamPolicy(f"agudo:{CANONICAL_16B}", 2, REPO_ROOT, seed=201, device="cpu")
    nexto_3 = UnevenTeamPolicy("nexto", 3, REPO_ROOT, seed=202, device="cpu")
    g_2v3 = run_uneven_game(
        blue_policy=agudo_2,
        orange_policy=nexto_3,
        num_blue=2,
        num_orange=3,
        agudo_team=0,
        seed=201,
        match_seconds=3.0,
        collision_meshes_dir=REPO_ROOT / "assets",
    )
    assert g_2v3.n_agudo == 2 and g_2v3.n_opp == 3
    assert g_2v3.behavioral_raw["frames"] > 0
