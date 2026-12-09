"""Phase 1B unit tests for sim_core/v3 Rust bugfixes and per-arena setter_modes / timeouts."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import sim_core
from rl.eval.bots import ACTION_TABLE_90
from sim_core import (
    BACKEND,
    NUM_ACTIONS,
    SETTER_KICKOFF,
    SETTER_PROCEDURAL,
    SETTER_SNAPSHOT,
    TERMINAL_NORMAL,
    TERMINAL_NOT_TERMINAL,
    TERMINAL_TRUNCATED,
    build_snapshot_from_state,
    make_sim_group,
)

pytestmark = pytest.mark.skipif(BACKEND != "v3", reason="Phase 1B fixes target sim_core v3")


def _step_once(grp) -> int:
    grp.step_first_half_async()
    grp.sync()
    grp.step_second_half_async()
    return grp.sync()


def _make_calm_1v1_snapshot(
    *,
    ball_pos=(0.0, 0.0, 93.15),
    ball_vel=(0.0, 0.0, 0.0),
    ball_ang_vel=(0.0, 0.0, 0.0),
    car0_kw: dict | None = None,
    car1_kw: dict | None = None,
):
    c0 = {
        "team": 0,
        "pos": (-1500.0, -2500.0, 17.0),
        "vel": (0.0, 0.0, 0.0),
        "ang_vel": (0.0, 0.0, 0.0),
        "yaw": 0.0,
        "pitch": 0.0,
        "roll": 0.0,
        "boost": 33.0,
        "is_on_ground": True,
    }
    c1 = {
        "team": 1,
        "pos": (1500.0, 2500.0, 17.0),
        "vel": (0.0, 0.0, 0.0),
        "ang_vel": (0.0, 0.0, 0.0),
        "yaw": math.pi,
        "pitch": 0.0,
        "roll": 0.0,
        "boost": 33.0,
        "is_on_ground": True,
    }
    if car0_kw:
        c0.update(car0_kw)
    if car1_kw:
        c1.update(car1_kw)
    return build_snapshot_from_state(
        1,
        1,
        0,
        ball_pos,
        ball_vel,
        ball_ang_vel,
        [c0, c1],
    )


def test_action90_mask_zero_boost_with_jump() -> None:
    grp, buf = make_sim_group(
        num_arenas=3,
        team_size=1,
        base_seed=11,
        num_threads=1,
        tick_skip=8,
        action_delay=0,
        collision_meshes_dir="assets",
        pin_memory=False,
    )

    # Arena 0: grounded, boost == 0.0 (allow_jump=True, no_boost=True)
    snap_dry_ground = _make_calm_1v1_snapshot(
        car0_kw={"boost": 0.0, "is_on_ground": True},
    )
    # Arena 1: airborne with flip available, boost == 0.0 (allow_jump=True, no_boost=True)
    snap_dry_air_flip = _make_calm_1v1_snapshot(
        car0_kw={
            "pos": (-1500.0, -2500.0, 400.0),
            "boost": 0.0,
            "is_on_ground": False,
            "has_jumped": True,
            "has_double_jumped": False,
            "has_flipped": False,
        },
    )
    # Arena 2: grounded, boost == 33.0 (allow_jump=True, no_boost=False)
    snap_wet_ground = _make_calm_1v1_snapshot(
        car0_kw={"boost": 33.0, "is_on_ground": True},
    )

    grp.restore_snapshots([snap_dry_ground, snap_dry_air_flip, snap_wet_ground])

    jump_col = ACTION_TABLE_90[:, 5] > 0.5
    boost_col = ACTION_TABLE_90[:, 6] > 0.5
    jump_and_boost = jump_col & boost_col
    jump_no_boost = jump_col & (~boost_col)
    assert int(jump_and_boost.sum()) > 0
    assert int(jump_no_boost.sum()) > 0

    # Arena 0, player 0 (dry ground): NEVER unmask any boost==1 action (including jump+boost)
    mask0 = buf.action_mask[0].numpy().astype(bool)
    assert not mask0[boost_col].any(), "dry ground unmasked boost=1 actions"
    assert not mask0[jump_and_boost].any(), "dry ground unmasked jump=1 & boost=1 actions"
    assert mask0[jump_no_boost].all(), "dry ground must still allow jump=1 & boost=0 actions"

    # Arena 1, player 0 (idx 2, dry air with flip): NEVER unmask any boost==1 action
    mask1 = buf.action_mask[2].numpy().astype(bool)
    assert not mask1[boost_col].any(), "dry air flip unmasked boost=1 actions"
    assert not mask1[jump_and_boost].any(), "dry air flip unmasked jump=1 & boost=1 actions"
    assert mask1[jump_no_boost].all(), "dry air flip must still allow jump=1 & boost=0 actions"

    # Arena 2, player 0 (idx 4, wet ground): MUST allow jump=1 & boost=1 actions
    mask2 = buf.action_mask[4].numpy().astype(bool)
    assert mask2[jump_and_boost].all(), "boosted ground car must allow jump=1 & boost=1 actions"


def test_apply_snapshot_clamps_ang_vel() -> None:
    grp, buf = make_sim_group(
        num_arenas=2,
        team_size=1,
        base_seed=23,
        num_threads=1,
        tick_skip=8,
        action_delay=0,
        collision_meshes_dir="assets",
        pin_memory=False,
    )

    snap_extreme = _make_calm_1v1_snapshot(
        ball_pos=(0.0, 0.0, 200.0),
        ball_ang_vel=(300.0, 400.0, 0.0),   # norm 500 -> clamped to (3.6, 4.8, 0.0)
        car0_kw={"ang_vel": (0.0, 0.0, -550.0)},  # norm 550 -> clamped to (0.0, 0.0, -5.5)
        car1_kw={"ang_vel": (1.0, 2.0, 1.0)},     # norm sqrt(6) < 5.5 -> preserved
    )

    # Path A: restore_snapshots
    grp.restore_snapshots([snap_extreme, snap_extreme])
    st = grp.get_arena_state(0)
    bw = np.array(st["ball"]["ang_vel"], dtype=np.float32)
    c0w = np.array(st["cars"][0]["ang_vel"], dtype=np.float32)
    c1w = np.array(st["cars"][1]["ang_vel"], dtype=np.float32)

    assert np.linalg.norm(bw) <= 6.0 + 1e-4
    np.testing.assert_allclose(bw, np.array([3.6, 4.8, 0.0], dtype=np.float32), atol=1e-4)
    assert np.linalg.norm(c0w) <= 5.5 + 1e-4
    np.testing.assert_allclose(c0w, np.array([0.0, 0.0, -5.5], dtype=np.float32), atol=1e-4)
    np.testing.assert_allclose(c1w, np.array([1.0, 2.0, 1.0], dtype=np.float32), atol=1e-5)

    # Verify Step-0 observations have zero 100x spikes (max |obs| well below 5.0)
    assert float(buf.entities.abs().max().item()) < 5.0

    # Path B: SetterPool snapshot reset (including random mirror/swap)
    grp.push_snapshots([snap_extreme])
    grp.set_setter_weights([0.0, 0.0, 1.0])
    grp.reset_all()
    for a in range(2):
        st_a = grp.get_arena_state(a)
        assert np.linalg.norm(st_a["ball"]["ang_vel"]) <= 6.0 + 1e-4
        for c in st_a["cars"]:
            assert np.linalg.norm(c["ang_vel"]) <= 5.5 + 1e-4
    assert float(buf.entities.abs().max().item()) < 5.0


def test_per_arena_kickoff_vs_subgame_timeout_and_setter_modes() -> None:
    # 1. Mixed Kickoff (0.4s = 6 steps) vs Snapshot (0.2s = 3 steps) timeouts + setter_modes tracking
    grp, buf = make_sim_group(
        num_arenas=16,
        team_size=1,
        base_seed=101,
        num_threads=2,
        tick_skip=8,
        action_delay=0,
        no_touch_seconds=0.0,
        max_episode_seconds=0.4,          # 48 ticks = 6 steps
        subgame_max_episode_seconds=0.2,  # 24 ticks = 3 steps
        collision_meshes_dir="assets",
        pin_memory=False,
    )
    assert hasattr(buf, "setter_modes")
    assert buf.setter_modes.shape == (16,)
    assert buf.setter_modes.dtype == torch.uint8

    calm_snap = _make_calm_1v1_snapshot()
    grp.push_snapshots([calm_snap])
    grp.set_setter_weights([0.5, 0.0, 0.5])
    grp.reset_all()

    init_modes = buf.setter_modes.clone()
    ko_mask = init_modes == SETTER_KICKOFF
    snap_mask = init_modes == SETTER_SNAPSHOT
    assert int(ko_mask.sum().item()) > 0
    assert int(snap_mask.sum().item()) > 0
    assert int((ko_mask | snap_mask).sum().item()) == 16

    # Coast all cars (action 8 = throttle=0, steer=0, boost=0, jump=0)
    buf.actions.fill_(8)

    # Switch setter weights to 100% procedural BEFORE stepping so auto-reset changes the mode!
    grp.set_setter_weights([0.0, 1.0, 0.0])

    # Steps 1 & 2: no arena truncates yet; setter_modes stays equal to init_modes
    for _ in range(2):
        _step_once(grp)
        assert (buf.terminals == TERMINAL_NOT_TERMINAL).all()
        assert torch.equal(buf.setter_modes, init_modes)

    # Step 3 (0.2s): ONLY snapshot arenas truncate, and buf.setter_modes MUST report SETTER_SNAPSHOT (2)
    _step_once(grp)
    arena_terms = buf.terminals.view(16, 2)[:, 0]
    assert (arena_terms[snap_mask] == TERMINAL_TRUNCATED).all()
    assert (arena_terms[ko_mask] == TERMINAL_NOT_TERMINAL).all()
    assert (buf.setter_modes[snap_mask] == SETTER_SNAPSHOT).all()
    assert (buf.setter_modes[ko_mask] == SETTER_KICKOFF).all()

    # Step 4: previously truncated snapshot arenas are now running SETTER_PROCEDURAL (1); KO arenas still 0
    _step_once(grp)
    arena_terms = buf.terminals.view(16, 2)[:, 0]
    assert (buf.setter_modes[snap_mask] == SETTER_PROCEDURAL).all()
    assert (buf.setter_modes[ko_mask] == SETTER_KICKOFF).all()
    assert (arena_terms[ko_mask] == TERMINAL_NOT_TERMINAL).all()

    # Step 5: KO arenas still running
    _step_once(grp)
    arena_terms = buf.terminals.view(16, 2)[:, 0]
    assert (arena_terms[ko_mask] == TERMINAL_NOT_TERMINAL).all()

    # Step 6 (0.4s): KO arenas truncate AND buf.setter_modes[ko_mask] MUST still report SETTER_KICKOFF (0)
    _step_once(grp)
    arena_terms = buf.terminals.view(16, 2)[:, 0]
    assert (arena_terms[ko_mask] == TERMINAL_TRUNCATED).all()
    assert (buf.setter_modes[ko_mask] == SETTER_KICKOFF).all()

    # Step 7: KO arenas that truncated at step 6 are now running SETTER_PROCEDURAL (1)
    _step_once(grp)
    assert (buf.setter_modes[ko_mask] == SETTER_PROCEDURAL).all()

    # 2. Terminal GOAL attribution: snapshot goal auto-resetting into kickoff MUST report SETTER_SNAPSHOT (2)
    goal_snap = _make_calm_1v1_snapshot(
        ball_pos=(0.0, 5150.0, 200.0),
        ball_vel=(0.0, 2000.0, 0.0),
    )
    grp_goal, buf_goal = make_sim_group(
        num_arenas=2,
        team_size=1,
        base_seed=202,
        num_threads=1,
        tick_skip=8,
        action_delay=0,
        no_touch_seconds=10.0,
        max_episode_seconds=60.0,
        subgame_max_episode_seconds=12.0,
        collision_meshes_dir="assets",
        pin_memory=False,
    )
    grp_goal.restore_snapshots([goal_snap, goal_snap])
    assert (buf_goal.setter_modes == SETTER_SNAPSHOT).all()

    # Set next reset mode to 100% kickoff so auto-reset after goal spawns a kickoff
    grp_goal.set_setter_weights([1.0, 0.0, 0.0])
    buf_goal.actions.fill_(8)
    _step_once(grp_goal)
    assert (buf_goal.terminals == TERMINAL_NORMAL).all(), "expected goal in 1 step"
    assert (buf_goal.setter_modes == SETTER_SNAPSHOT).all(), (
        "terminal goal step must report the scoring episode's setter_mode (SETTER_SNAPSHOT)"
    )
    # Next step runs the newly reset kickoff episode
    _step_once(grp_goal)
    assert (buf_goal.terminals == TERMINAL_NOT_TERMINAL).all()
    assert (buf_goal.setter_modes == SETTER_KICKOFF).all()

    # 3. no_touch_seconds remains active for both kickoff and subgame modes
    grp_nt, buf_nt = make_sim_group(
        num_arenas=4,
        team_size=1,
        base_seed=303,
        num_threads=1,
        tick_skip=8,
        action_delay=0,
        no_touch_seconds=0.2,             # 24 ticks = 3 steps
        max_episode_seconds=60.0,
        subgame_max_episode_seconds=12.0,
        collision_meshes_dir="assets",
        pin_memory=False,
    )
    grp_nt.push_snapshots([calm_snap])
    grp_nt.set_setter_weights([0.5, 0.0, 0.5])
    grp_nt.reset_all()
    buf_nt.actions.fill_(8)
    for _ in range(2):
        _step_once(grp_nt)
        assert (buf_nt.terminals == TERMINAL_NOT_TERMINAL).all()
    _step_once(grp_nt)
    assert (buf_nt.terminals == TERMINAL_TRUNCATED).all()

    # 4. Default subgame_max_episode_seconds=0.0 inherits max_episode_seconds for snapshot arenas
    grp_def, buf_def = make_sim_group(
        num_arenas=2,
        team_size=1,
        base_seed=404,
        num_threads=1,
        tick_skip=8,
        action_delay=0,
        no_touch_seconds=0.0,
        max_episode_seconds=0.2,  # 3 steps
        collision_meshes_dir="assets",
        pin_memory=False,
    )
    grp_def.restore_snapshots([calm_snap, calm_snap])
    buf_def.actions.fill_(8)
    for _ in range(2):
        _step_once(grp_def)
        assert (buf_def.terminals == TERMINAL_NOT_TERMINAL).all()
    _step_once(grp_def)
    assert (buf_def.terminals == TERMINAL_TRUNCATED).all()
    assert (buf_def.setter_modes == SETTER_SNAPSHOT).all()


def test_action90v2_rust_python_bit_exact_parity() -> None:
    assert sim_core.action_table_90 is not None
    rust_table = np.asarray(sim_core.action_table_90(), dtype=np.float32)
    assert rust_table.shape == (NUM_ACTIONS, 8)
    assert ACTION_TABLE_90.shape == (NUM_ACTIONS, 8)
    np.testing.assert_array_equal(rust_table, ACTION_TABLE_90)

    # Also verify live SimGroup action execution writes identical controls for all 90 actions
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=1,
        base_seed=505,
        num_threads=1,
        tick_skip=1,
        action_delay=0,
        no_touch_seconds=0.0,
        max_episode_seconds=0.0,
        collision_meshes_dir="assets",
        pin_memory=False,
    )
    calm_snap = _make_calm_1v1_snapshot()
    for act_idx in range(NUM_ACTIONS):
        grp.restore_snapshots([calm_snap])
        buf.actions[0] = act_idx
        buf.actions[1] = 8
        _step_once(grp)
        st = grp.get_arena_state(0)
        applied = np.asarray(st["cars"][0]["last_controls"], dtype=np.float32)
        np.testing.assert_array_equal(
            applied,
            ACTION_TABLE_90[act_idx],
            err_msg=f"Live SimGroup control mismatch at action index {act_idx}",
        )
