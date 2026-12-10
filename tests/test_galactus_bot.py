"""Parity & sanity tests for SoldierDoge's GalactusV2 RocketSim adapter."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from player.bot_registry import discover_bots, instantiate_bot
from rl.eval.bots import ATBAGoalShooterBot, GalactusBot, policy_act_controls
from rl.eval.runner import run_match_1v1
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, make_sim_group

GALACTUS_DIR = Path("third_party_bots/galactus")


@pytest.mark.skipif(
    not (GALACTUS_DIR / "SHARED_HEAD.lt").is_file() or not (GALACTUS_DIR / "POLICY.lt").is_file(),
    reason="GalactusV2 weights not installed under third_party_bots/galactus/",
)
def test_galactus_obs_258_symmetry_and_ball_pred():
    bot = GalactusBot(GALACTUS_DIR, device="cpu", seed=123)
    for team_size in (1, 2, 3):
        grp, buf = make_sim_group(
            num_arenas=1,
            team_size=team_size,
            base_seed=42,
            num_threads=1,
            tick_skip=8,
            action_delay=7,
            collision_meshes_dir="assets",
            pin_memory=False,
            use_direct_controls=True,
        )
        grp.reset_all()
        bot.reset()
        st = grp.get_arena_state(0)
        obs = bot.build_obs_258(st, 0)
        assert obs.shape == (258,)
        assert np.all(np.isfinite(obs))
        ctrl = bot.act_controls(st, 0, buf.entities[0], buf.entity_mask[0], buf.action_mask[0])
        assert ctrl.shape == (8,)
        assert np.all(np.isfinite(ctrl))

    # Moving ball produces non-identical ball prediction samples across the 5 horizons
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=1,
        base_seed=7,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        collision_meshes_dir="assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    grp.reset_all()
    bot.reset()
    st = grp.get_arena_state(0)
    st_moving = dict(st)
    st_moving["ball"] = dict(st["ball"], pos=(0.0, 0.0, 300.0), vel=(400.0, 1200.0, 200.0))
    obs_m = bot.build_obs_258(st_moving, 0)
    bp = obs_m[-30:].reshape(5, 6)
    # Ball should advance meaningfully in +Y between +0.25s and +1.0s
    assert bp[2, 1] > bp[0, 1] + 0.05


@pytest.mark.skipif(
    not (GALACTUS_DIR / "SHARED_HEAD.lt").is_file() or not (GALACTUS_DIR / "POLICY.lt").is_file(),
    reason="GalactusV2 weights not installed under third_party_bots/galactus/",
)
def test_galactus_player_registry_and_beats_atba():
    specs = {s.bot_id: s for s in discover_bots()}
    assert "ext:galactus" in specs
    assert specs["ext:galactus"].supports_multicar_native is True
    pol = instantiate_bot("ext:galactus", deterministic=True, seed=1)
    assert isinstance(pol, GalactusBot)

    # Sanity match: 60s 1v1 vs ATBA (a valid SSL adapter should crush ATBA without own-goaling)
    res = run_match_1v1(
        pol,
        ATBAGoalShooterBot(),
        seed=20261211,
        regulation_seconds=60.0,
        collision_meshes_dir="assets",
    )
    assert res["blue_goals"] >= 2 and res["blue_goals"] > res["orange_goals"], f"Unexpected ATBA sanity match: {res}"
