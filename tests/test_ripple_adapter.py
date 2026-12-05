"""Unit tests for faithful Ripple v1.1 RocketSim adapter and 120 Hz native-cadence runner."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from rl.eval.bots import LondonBot, NextoBot
from rl.eval.ripple import (
    RIPPLE_GOAL_THRESHOLD,
    RIPPLE_LOOKUP_TABLE,
    RippleActionMode,
    RippleBot,
    _RocketSimBallPredictor,
    _ball_vec9,
)
from rl.eval.runner import policy_cadence, run_match_1v1_native_cadence
from sim_core import BACKEND, build_snapshot_from_state, make_sim_group

RIPPLE_ONNX = Path("third_party_bots/ripple/ripple-v1.1.onnx")
RIPPLE_BCM_ONNX = Path("third_party_bots/ripple/ripple-v1.1-bcm.onnx")
LONDON_DIR = Path("third_party_bots/redd")


def _make_state_with_ball(
    *,
    team: int,
    car_x: float,
    car_y: float,
    yaw: float,
    ball_x: float,
    ball_y: float,
    vel_y: float,
) -> dict:
    grp, _buf = make_sim_group(
        num_arenas=1,
        team_size=1,
        base_seed=123,
        num_threads=1,
        tick_skip=4,
        action_delay=0,
        collision_meshes_dir="assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    opp_team = 1 - team
    opp_y = 4200.0 if team == 0 else -4200.0
    cars = [
        {
            "team": team,
            "pos": (car_x, car_y, 17.0),
            "vel": (0.0, vel_y, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": yaw,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 50.0,
            "is_on_ground": True,
        },
        {
            "team": opp_team,
            "pos": (0.0, opp_y, 17.0),
            "vel": (0.0, 0.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": -yaw,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 50.0,
            "is_on_ground": True,
        },
    ]
    if team == 1:
        cars = [cars[1], cars[0]]
    snap = build_snapshot_from_state(
        1,
        1,
        0,
        (ball_x, ball_y, 93.15),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        cars,
    )
    grp.set_setter_weights([0.0, 0.0, 1.0])
    grp.push_snapshots([snap])
    # Retry until SetterPool picks identity augmentation so test state matches requested coords exactly
    for _ in range(32):
        grp.reset_all()
        st = grp.get_arena_state(0)
        if abs(st["ball"]["pos"][0] - ball_x) < 1.0 and abs(st["cars"][team]["pos"][1] - car_y) < 1.0:
            return st
    raise RuntimeError("Failed to obtain un-augmented test state")


def test_lookup_table_shape_and_uniqueness() -> None:
    assert RIPPLE_LOOKUP_TABLE.shape == (276, 8)
    assert len(np.unique(RIPPLE_LOOKUP_TABLE, axis=0)) == 276


@pytest.mark.skipif(not RIPPLE_ONNX.is_file(), reason="Ripple v1.1 ONNX weights not present")
def test_ripple_1v1_2v2_3v3_forward_and_modes() -> None:
    for team_size in (1, 2, 3):
        grp, _buf = make_sim_group(
            num_arenas=1,
            team_size=team_size,
            base_seed=42 + team_size,
            num_threads=1,
            tick_skip=4,
            action_delay=0,
            collision_meshes_dir="assets",
            pin_memory=False,
            use_direct_controls=True,
        )
        grp.reset_all()
        st = grp.get_arena_state(0)
        bot = RippleBot(RIPPLE_ONNX, mode=RippleActionMode.DETERMINISTIC, seed=7)
        ctrls = bot.act_team_controls(st, list(range(team_size)))
        assert ctrls.shape == (team_size, 8)
        assert np.isfinite(ctrls).all()
        assert bot.last_logits is not None and bot.last_logits.shape == (team_size, 276)
        assert np.isfinite(bot.last_logits).all()

    if RIPPLE_BCM_ONNX.is_file():
        grp, _buf = make_sim_group(1, 1, 9, 1, 4, 0, collision_meshes_dir="assets", pin_memory=False)
        grp.reset_all()
        st = grp.get_arena_state(0)
        for mode in (RippleActionMode.STOCHASTIC, RippleActionMode.KL, RippleActionMode.INVERSE_KL):
            bot = RippleBot(RIPPLE_ONNX, base_path=RIPPLE_BCM_ONNX, mode=mode, seed=11)
            c = bot.act_team_controls(st, [0])
            assert c.shape == (1, 8) and np.isfinite(c).all()


@pytest.mark.skipif(not RIPPLE_ONNX.is_file(), reason="Ripple v1.1 ONNX weights not present")
def test_ripple_mirror_and_team_symmetry() -> None:
    """Verify Blue/Orange and x>0 / x<0 mirroring steer directly toward the ball."""
    bot = RippleBot(RIPPLE_ONNX, mode=RippleActionMode.DETERMINISTIC, seed=1)

    # Blue facing +Y: ball at x=-1500 is to car's RIGHT (steer > 0); x=+1500 is LEFT (steer < 0)
    for car_x in (+100.0, -100.0):
        bot.reset()
        st_r = _make_state_with_ball(
            team=0, car_x=car_x, car_y=-2000.0, yaw=math.pi / 2.0, ball_x=-1500.0, ball_y=0.0, vel_y=1000.0
        )
        c_r = bot.act_team_controls(st_r, [0])[0]
        assert c_r[1] > 0.0, f"Blue car_x={car_x} should steer right (>0) toward x=-1500, got {c_r}"

        bot.reset()
        st_l = _make_state_with_ball(
            team=0, car_x=car_x, car_y=-2000.0, yaw=math.pi / 2.0, ball_x=+1500.0, ball_y=0.0, vel_y=1000.0
        )
        c_l = bot.act_team_controls(st_l, [0])[0]
        assert c_l[1] < 0.0, f"Blue car_x={car_x} should steer left (<0) toward x=+1500, got {c_l}"

    # Orange facing -Y: ball at x=+1500 is to car's RIGHT (steer > 0); x=-1500 is LEFT (steer < 0)
    for car_x in (+100.0, -100.0):
        bot.reset()
        st_r = _make_state_with_ball(
            team=1, car_x=car_x, car_y=+2000.0, yaw=-math.pi / 2.0, ball_x=+1500.0, ball_y=0.0, vel_y=-1000.0
        )
        c_r = bot.act_team_controls(st_r, [1])[0]
        assert c_r[1] > 0.0, f"Orange car_x={car_x} should steer right (>0) toward x=+1500, got {c_r}"

        bot.reset()
        st_l = _make_state_with_ball(
            team=1, car_x=car_x, car_y=+2000.0, yaw=-math.pi / 2.0, ball_x=-1500.0, ball_y=0.0, vel_y=-1000.0
        )
        c_l = bot.act_team_controls(st_l, [1])[0]
        assert c_l[1] < 0.0, f"Orange car_x={car_x} should steer left (<0) toward x=-1500, got {c_l}"


    # Exact X-mirror equivariance and 180-deg Blue/Orange team-swap invariance
    bot.reset()
    st_blue_pos = _make_state_with_ball(
        team=0, car_x=+350.0, car_y=-1800.0, yaw=math.pi / 2.0, ball_x=-1100.0, ball_y=200.0, vel_y=900.0
    )
    c_bp = bot.act_team_controls(st_blue_pos, [0])[0]

    bot.reset()
    st_blue_mir = _make_state_with_ball(
        team=0, car_x=-350.0, car_y=-1800.0, yaw=math.pi / 2.0, ball_x=+1100.0, ball_y=200.0, vel_y=900.0
    )
    c_bm = bot.act_team_controls(st_blue_mir, [0])[0]
    np.testing.assert_allclose(c_bm, c_bp * np.array([1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32), atol=1e-5)

    bot.reset()
    st_orange_rot = _make_state_with_ball(
        team=1, car_x=-350.0, car_y=+1800.0, yaw=-math.pi / 2.0, ball_x=+1100.0, ball_y=-200.0, vel_y=-900.0
    )
    c_or = bot.act_team_controls(st_orange_rot, [1])[0]
    np.testing.assert_allclose(c_or, c_bp, atol=1e-5)


@pytest.mark.skipif(not RIPPLE_ONNX.is_file(), reason="Ripple v1.1 ONNX weights not present")
def test_ripple_200ms_queue_kickoff_and_midplay() -> None:
    grp, _buf = make_sim_group(1, 1, 17, 1, 4, 0, collision_meshes_dir="assets", pin_memory=False)
    grp.reset_all()
    ko_state = grp.get_arena_state(0)

    bot = RippleBot(RIPPLE_ONNX, mode=RippleActionMode.DETERMINISTIC, seed=1)
    planned: list[np.ndarray] = []
    executed: list[np.ndarray] = []
    for _ in range(8):
        c = bot.act_team_controls(ko_state, [0])[0].copy()
        executed.append(c)
        planned.append(bot.action_queue[0, 0].copy())

    # Kickoff starts with 6 zeroed slots (200 ms): calls 0..5 execute zeros, call 6 executes plan[0], call 7 plan[1]
    for k in range(6):
        np.testing.assert_array_equal(executed[k], np.zeros(8, dtype=np.float32))
    np.testing.assert_allclose(executed[6], planned[0], atol=1e-6)
    np.testing.assert_allclose(executed[7], planned[1], atol=1e-6)

    # Mid-play start fills all 6 queue slots with first choice and executes it immediately
    bot.reset()
    mp_state = _make_state_with_ball(
        team=0, car_x=200.0, car_y=-1800.0, yaw=math.pi / 2.0, ball_x=-900.0, ball_y=300.0, vel_y=900.0
    )
    c0 = bot.act_team_controls(mp_state, [0])[0]
    assert np.allclose(bot.action_queue[:, 0, :], c0[None, :], atol=1e-6)


def test_ball_predictor_matches_rocketsim_and_reuses_cache() -> None:
    pred = _RocketSimBallPredictor(tick_skip=4, ball_steps=5, collision_meshes_dir="assets")
    grp, buf = make_sim_group(
        1, 1, 99, 1, 4, 0, no_touch_seconds=0.0, max_episode_seconds=0.0, collision_meshes_dir="assets", pin_memory=False, use_direct_controls=True
    )
    demo_cars = _RocketSimBallPredictor._DEMO_CARS
    snap = build_snapshot_from_state(
        1, 1, 0, (400.0, -500.0, 600.0), (900.0, 700.0, 450.0), (1.0, -2.0, 0.5), demo_cars
    )
    grp.set_setter_weights([0.0, 0.0, 1.0])
    grp.push_snapshots([snap])
    grp.reset_all()
    buf.controls.zero_()

    st0 = grp.get_arena_state(0)
    slices = pred.update(_ball_vec9(st0["ball"])).copy()
    assert slices.shape == (6, 9)
    assert pred.resets == 1

    # Step ground-truth arena 5 seconds (150 steps of 4 ticks) and verify +1s..+5s match
    gt_sec: list[np.ndarray] = [_ball_vec9(st0["ball"])]
    for step in range(1, 151):
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()
        cur = _ball_vec9(grp.get_arena_state(0)["ball"])
        if step <= 20:
            pred.update(cur)
        if step % 30 == 0:
            gt_sec.append(cur)

    # First 20 unobstructed steps should hit cache without resetting!
    # RocketSim v3's asymmetric Bullet BVH floor mesh rounds mirrored floor bounces by ~0.02 uu/bounce (~0.12 uu over 5s).
    pos_atol = 0.25 if BACKEND == "v3" else 1e-2
    repeat_pos_atol = 0.25 if BACKEND == "v3" else 1e-3
    assert pred.resets == 1
    for s_idx in range(6):
        np.testing.assert_allclose(slices[s_idx, :3], gt_sec[s_idx][:3], atol=pos_atol)
        np.testing.assert_allclose(slices[s_idx, 3:6], gt_sec[s_idx][3:6], atol=1e-2)

    # Repeated resets across all 4 random SetterPool symmetry flips must produce identical trajectories
    b_probe = np.array([750.0, -1100.0, 500.0, 620.0, 840.0, 310.0, 1.2, -0.8, 0.4], dtype=np.float64)
    ref = pred.update(b_probe).copy()
    for _ in range(16):
        pred.reset_slices(b_probe)
        cur = pred.predictions[:: pred.step_size_ticks]
        np.testing.assert_allclose(cur[:, :3], ref[:, :3], atol=repeat_pos_atol)
        np.testing.assert_allclose(cur[:, 3:], ref[:, 3:], atol=1e-3)

    # Goal-bound shot freezes cleanly at/past GOAL_THRESHOLD
    goal_ball = np.array([0.0, 4600.0, 200.0, 0.0, 1800.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    goal_slices = pred.update(goal_ball)
    assert abs(goal_slices[-1, 1]) >= RIPPLE_GOAL_THRESHOLD


@pytest.mark.skipif(
    not (RIPPLE_ONNX.is_file() and (LONDON_DIR / "shared_head.lt").is_file()),
    reason="Ripple v1.1 or London weights not present",
)
def test_120hz_native_cadence_ripple_vs_london_smoke() -> None:
    ripple = RippleBot(RIPPLE_ONNX, mode=RippleActionMode.DETERMINISTIC, seed=1)
    london = LondonBot(LONDON_DIR, device="cpu")
    assert policy_cadence(ripple) == (4, 0)
    assert policy_cadence(london) == (8, 7)

    res = run_match_1v1_native_cadence(
        ripple,
        london,
        seed=42,
        regulation_seconds=20.0,
        collision_meshes_dir="assets",
    )
    assert res["blue_cadence"] == (4, 0)
    assert res["orange_cadence"] == (8, 7)
    # 20s at 30 Hz = ~600 decisions for Ripple, 20s at 15 Hz = ~300 decisions for London
    assert 595 <= res["blue_decisions"] <= 615
    assert 295 <= res["orange_decisions"] <= 315
    assert res["blue_goals"] + res["orange_goals"] == (
        res["blue_kickoff_goals"]
        + res["orange_kickoff_goals"]
        + res["blue_open_play_goals"]
        + res["orange_open_play_goals"]
    )
