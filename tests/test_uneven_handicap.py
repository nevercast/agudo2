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


def test_uneven_nexto_hardcoded_kickoffs_per_car_and_legacy_toggle() -> None:
    nexto_ko = UnevenTeamPolicy("nexto", 2, REPO_ROOT, seed=301, device="cpu")
    assert nexto_ko.nexto_hardcoded_kickoffs is True
    assert nexto_ko.tick_skip == 4
    assert nexto_ko.action_delay == 0
    assert nexto_ko._bots is not None
    assert len(nexto_ko._bots) == 2
    assert nexto_ko._bots[0] is not nexto_ko._bots[1]
    assert all(b.hardcoded_kickoffs is True for b in nexto_ko._bots)

    # Legacy opt-out preserves 15 Hz (tick_skip=8, action_delay=7)
    nexto_legacy = UnevenTeamPolicy(
        "nexto", 2, REPO_ROOT, seed=302, device="cpu", nexto_hardcoded_kickoffs=False
    )
    assert nexto_legacy.nexto_hardcoded_kickoffs is False
    assert nexto_legacy.tick_skip == 8
    assert nexto_legacy.action_delay == 7
    assert nexto_legacy._bots is None
    assert nexto_legacy._policy.hardcoded_kickoffs is False

    # Short 1v2 Nexto vs Nexto smoke verifies per-car hardcoded kickoff stepping & reset
    nexto_1 = UnevenTeamPolicy("nexto", 1, REPO_ROOT, seed=303, device="cpu")
    g = run_uneven_game(
        blue_policy=nexto_1,
        orange_policy=nexto_ko,
        num_blue=1,
        num_orange=2,
        agudo_team=0,
        seed=303,
        match_seconds=3.0,
        collision_meshes_dir=REPO_ROOT / "assets",
    )
    assert g.behavioral_raw["frames"] > 0


def test_discord_role_nexto_hardcoded_kickoffs_defaults_and_cadence() -> None:
    from rl.eval.fast_batch import BatchedEvalContext
    from rl.eval.runner import policy_cadence
    from scripts.eval_discord_role import (
        _build_opponent,
        _run_race_native_cadence,
        parse_args,
    )

    args_def = parse_args(["--bundle", "dummy"])
    assert args_def.nexto_hardcoded_kickoffs is True
    args_off = parse_args(["--bundle", "dummy", "--no-nexto-hardcoded-kickoffs"])
    assert args_off.nexto_hardcoded_kickoffs is False

    opp_on = _build_opponent("nexto", REPO_ROOT, seed=11, nexto_hardcoded_kickoffs=True)
    opp_off = _build_opponent("nexto", REPO_ROOT, seed=11, nexto_hardcoded_kickoffs=False)
    assert opp_on.hardcoded_kickoffs is True
    assert policy_cadence(opp_on) == (4, 0)
    assert opp_off.hardcoded_kickoffs is False
    assert policy_cadence(opp_off) == (8, 7)

    # BatchedEvalContext defaults to False to preserve canonical ledger.sqlite Nexto=1102 parity
    ctx = BatchedEvalContext(device="cpu", repo_root=REPO_ROOT)
    assert ctx.nexto_hardcoded_kickoffs is False
    b_def = ctx._get_external_bot("nexto")
    b_opt = ctx._get_external_bot("nexto", nexto_hardcoded_kickoffs=True)
    assert b_def.hardcoded_kickoffs is False
    assert b_opt.hardcoded_kickoffs is True
    assert b_def is not b_opt

    # Short 2v2 native-cadence race smoke with per-car hardcoded-KO Nexto bots
    if CANONICAL_16B.exists():
        from rl.eval.bots import EntityTxPolicy

        stu = EntityTxPolicy(CANONICAL_16B, device="cpu", deterministic=True)
        opps = [
            _build_opponent("nexto", REPO_ROOT, seed=50 + i, nexto_hardcoded_kickoffs=True)
            for i in range(2)
        ]
        res = _run_race_native_cadence(
            stu,
            opps,
            team_size=2,
            blue_is_stu=True,
            seed=50,
            target_goals=1,
            opp_limit=1,
            max_minutes=0.05,
            kickoff_window_seconds=5.0,
            collision_meshes_dir=REPO_ROOT / "assets",
        )
        assert res["game_seconds"] > 0.0
