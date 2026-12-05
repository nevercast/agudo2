from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rl.config import EvalConfig, ModelConfig
from rl.eval import (
    ATBAGoalShooterBot,
    DelayedKickoffBot,
    DemoChaserBot,
    ElementBot,
    GauntletLedger,
    GoalLineCamperBot,
    LondonBot,
    NectoBot,
    NextoBot,
    TensorBot,
    calibrate_gauntlet_anchors,
    run_gauntlet,
    run_match_1v1,
)
from rl.models import ActorCriticEntityTx
from rl.zoo import save_checkpoint_bundle
from sim_core import NUM_ACTIONS, make_sim_group

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets"


def test_all_gauntlet_bots_produce_valid_actions_on_rocketsim() -> None:
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=1,
        base_seed=101,
        num_threads=1,
        collision_meshes_dir=ASSETS_DIR,
        pin_memory=False,
    )
    grp.reset_all()
    state = grp.get_arena_state(0)

    bots = [
        ATBAGoalShooterBot(),
        DelayedKickoffBot(),
        GoalLineCamperBot(),
        DemoChaserBot(),
        NectoBot(REPO_ROOT / "third_party_bots" / "necto" / "necto-model.pt"),
        ElementBot(REPO_ROOT / "third_party_bots" / "element" / "model.p"),
        TensorBot(REPO_ROOT / "third_party_bots" / "tensorbot"),
        NextoBot(REPO_ROOT / "third_party_bots" / "nexto" / "nexto-model.pt"),
        LondonBot(REPO_ROOT / "third_party_bots" / "redd"),
    ]
    for bot in bots:
        bot.reset()
        for player_idx in (0, 1):
            act = bot.act(
                state,
                player_idx,
                buf.entities[player_idx],
                buf.entity_mask[player_idx],
                buf.action_mask[player_idx],
            )
            assert isinstance(act, int) and 0 <= act < NUM_ACTIONS, f"{bot.name} invalid action {act}"


def test_match_1v1_determinism_with_external_bots() -> None:
    """External RocketSim adapters (London, Nexto, Necto, Element) are deterministic under identical seeds."""
    london = LondonBot(REPO_ROOT / "third_party_bots" / "redd")
    nexto = NextoBot(REPO_ROOT / "third_party_bots" / "nexto" / "nexto-model.pt")
    r1 = run_match_1v1(
        london, nexto, seed=555, regulation_seconds=4.0, collision_meshes_dir=ASSETS_DIR
    )
    r2 = run_match_1v1(
        london, nexto, seed=555, regulation_seconds=4.0, collision_meshes_dir=ASSETS_DIR
    )
    assert r1 == r2

    necto = NectoBot(REPO_ROOT / "third_party_bots" / "necto" / "necto-model.pt")
    element = ElementBot(REPO_ROOT / "third_party_bots" / "element" / "model.p")
    ne1 = run_match_1v1(
        necto, element, seed=777, regulation_seconds=4.0, collision_meshes_dir=ASSETS_DIR
    )
    ne2 = run_match_1v1(
        necto, element, seed=777, regulation_seconds=4.0, collision_meshes_dir=ASSETS_DIR
    )
    assert ne1 == ne2


def test_atba_goal_shooter_scores_goals() -> None:
    """ATBAGoalShooterBot actively aligns behind the ball and scores against passive bots."""
    res = run_match_1v1(
        ATBAGoalShooterBot(),
        GoalLineCamperBot(),
        seed=43,
        regulation_seconds=90.0,
        collision_meshes_dir=ASSETS_DIR,
    )
    assert res["blue_goals"] >= 2
    assert res["blue_goals"] > res["orange_goals"]
    assert res["blue_kickoff_goals"] + res["blue_open_play_goals"] == res["blue_goals"]
    assert res["orange_kickoff_goals"] + res["orange_open_play_goals"] == res["orange_goals"]


def test_gauntlet_tournament_ledger_bt_and_snapshot(tmp_path: Path) -> None:
    # Create a tiny EntityTx checkpoint bundle
    model = ActorCriticEntityTx(
        ModelConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False)
    )
    bundle_dir = tmp_path / "bundle_step_100"
    save_checkpoint_bundle(bundle_dir, model, step=100, iteration=1, run_name="gauntlet-smoke")

    ledger_dir = tmp_path / "ledger"
    cfg = EvalConfig(
        ledger_dir=str(ledger_dir),
        pool_id="smoke-gauntlet",
        regulation_seconds=3.0,
        seed_pairs=1,  # 2 games (side 0 & side 1) per anchor for fast unit test
        tournament_seed=2026,
        collision_meshes_dir=str(ASSETS_DIR),
        device="cpu",
    )
    report = run_gauntlet(bundle_dir, cfg, repo_root=REPO_ROOT, include_external=True)

    assert report["games_played"] == 12  # 6 active anchors * 2 side-swapped games
    assert set(report["per_opponent_winrate"].keys()) == {
        "cheese_atba_shooter",
        "external_tensorbot",
        "external_necto",
        "external_element",
        "external_nexto",
        "external_london",
    }
    assert 0.0 <= report["worst_case_winrate"] <= 1.0
    assert report["ratings"]["cheese_atba_shooter"]["elo"] == pytest.approx(1000.0)
    assert report["elo_lower_95"] <= report["elo"] <= report["elo_upper_95"]
    gb = report["goal_breakdown"]
    assert gb["kickoff_window_seconds"] == pytest.approx(10.0)
    ov = gb["overall"]
    assert ov["kickoff_goals_for"] + ov["open_play_goals_for"] == ov["goals_for"]
    assert ov["kickoff_goals_against"] + ov["open_play_goals_against"] == ov["goals_against"]

    # Verify anchor round-robin calibration + SQLite ledger persistence & snapshot
    cal = calibrate_gauntlet_anchors(
        cfg,
        repo_root=REPO_ROOT,
        include_external=True,
        anchor_names=["cheese_atba_shooter", "external_tensorbot"],
    )
    assert cal["games_played"] == 2

    snap_dir = tmp_path / "ledger_snap"
    with GauntletLedger(ledger_dir, pool_id="smoke-gauntlet") as ledger:
        assert len(ledger.all_games()) == 14
        assert len(ledger.all_candidates()) == 7
        manifest = ledger.export_snapshot(snap_dir)
        assert (snap_dir / manifest["file"]).is_file()
        assert len(manifest["sha256"]) == 64

    # Verify parallel multi-worker execution produces exact same winrates as single-worker
    cfg_par = EvalConfig(
        ledger_dir=str(tmp_path / "ledger_par"),
        pool_id="smoke-gauntlet-par",
        regulation_seconds=3.0,
        seed_pairs=1,
        tournament_seed=2026,
        collision_meshes_dir=str(ASSETS_DIR),
        device="cpu",
        max_workers=2,
    )
    report_par = run_gauntlet(
        bundle_dir,
        cfg_par,
        repo_root=REPO_ROOT,
        include_external=True,
        anchor_names=["cheese_atba_shooter", "external_tensorbot"],
    )
    assert report_par["games_played"] == 4
    for opp, wr in report_par["per_opponent_winrate"].items():
        assert wr == pytest.approx(report["per_opponent_winrate"][opp])
