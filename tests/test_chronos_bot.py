"""Unit & equivariance parity tests for ChronosBot (KingJake/Chronos v2.1)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from rl.eval.bots import (
    ACTION90_MIRROR_X,
    ACTION_TABLE_90,
    BOOST_PAD_MIRROR_X,
    COMMON_BOOST_LOCATIONS,
    ChronosBot,
    LondonBot,
    policy_act_controls,
)
from sim_core import make_sim_group

REPO_ROOT = Path(__file__).resolve().parents[1]
CHRONOS_DIR = REPO_ROOT / "third_party_bots" / "chronos"


def _mirror_state_x(st: dict) -> dict:
    """Apply exact world X-reflection (matching StateUtil::MirrorPhysX) to a RocketSim arena state."""
    m = copy.deepcopy(st)

    def _m_vec(v):
        return (-float(v[0]), float(v[1]), float(v[2]))

    def _m_right_ang(v):
        return (float(v[0]), -float(v[1]), -float(v[2]))

    m["ball"]["pos"] = _m_vec(m["ball"]["pos"])
    m["ball"]["vel"] = _m_vec(m["ball"]["vel"])
    m["ball"]["ang_vel"] = _m_right_ang(m["ball"]["ang_vel"])

    for c in m["cars"]:
        c["pos"] = _m_vec(c["pos"])
        c["vel"] = _m_vec(c["vel"])
        c["forward"] = _m_vec(c["forward"])
        c["up"] = _m_vec(c["up"])
        c["right"] = _m_right_ang(c["right"])
        c["ang_vel"] = _m_right_ang(c["ang_vel"])
        lc = list(c["last_controls"])
        lc[1] = -float(lc[1])
        lc[3] = -float(lc[3])
        lc[4] = -float(lc[4])
        c["last_controls"] = lc

    # Swap boost pad states across X-mirrored locations
    pads = m["boost_pads"]
    orig_pads = copy.deepcopy(pads)
    for i, p in enumerate(pads):
        px, py = float(p["pos"][0]), float(p["pos"][1])
        for op in orig_pads:
            ox, oy = float(op["pos"][0]), float(op["pos"][1])
            if abs(px + ox) < 3.0 and abs(py - oy) < 3.0:
                p["is_active"] = op["is_active"]
                p["cooldown"] = op["cooldown"]
                break
    return m


def test_boost_pad_and_action90_mirror_involutions():
    assert len(BOOST_PAD_MIRROR_X) == 34
    for i, j in enumerate(BOOST_PAD_MIRROR_X):
        assert BOOST_PAD_MIRROR_X[j] == i
        assert abs(COMMON_BOOST_LOCATIONS[i, 0] + COMMON_BOOST_LOCATIONS[j, 0]) < 3.0
        assert abs(COMMON_BOOST_LOCATIONS[i, 1] - COMMON_BOOST_LOCATIONS[j, 1]) < 3.0

    assert len(ACTION90_MIRROR_X) == 90
    for i, j in enumerate(ACTION90_MIRROR_X):
        assert ACTION90_MIRROR_X[j] == i
        ai, aj = ACTION_TABLE_90[i], ACTION_TABLE_90[j]
        assert np.allclose(ai[[0, 2, 5, 6, 7]], aj[[0, 2, 5, 6, 7]])
        assert np.allclose(ai[[1, 3, 4]], -aj[[1, 3, 4]])


@pytest.mark.skipif(not (CHRONOS_DIR / "policy.lt").is_file(), reason="Chronos weights not present")
def test_chronos_multimode_obs_and_equivariance():
    bot = ChronosBot(CHRONOS_DIR, device="cpu")

    for ts in (1, 2, 3):
        grp, buf = make_sim_group(
            num_arenas=1,
            team_size=ts,
            base_seed=4200 + ts,
            num_threads=1,
            tick_skip=8,
            action_delay=7,
            collision_meshes_dir=REPO_ROOT / "assets",
            pin_memory=False,
            use_direct_controls=True,
        )
        grp.reset_all()
        st = grp.get_arena_state(0)
        for pidx in range(2 * ts):
            obs, mx = bot.build_obs_225(st, pidx)
            assert obs.shape == (225,)
            assert np.isfinite(obs).all()
            idx = bot.act(st, pidx, buf.entities[pidx], buf.entity_mask[pidx], buf.action_mask[pidx])
            assert 0 <= idx < 90
            assert bool(buf.action_mask[pidx, idx].item())

    # Strict X-mirror equivariance check on a non-symmetric 1v1 state (x < 0 vs x > 0)
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=1,
        base_seed=777,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        collision_meshes_dir=REPO_ROOT / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    grp.reset_all()
    st = grp.get_arena_state(0)
    st["cars"][0]["pos"] = (-1250.0, -2100.0, 17.0)
    st["cars"][0]["vel"] = (420.0, 910.0, 0.0)
    st["cars"][0]["ang_vel"] = (0.1, -0.25, 0.8)
    st["cars"][0]["last_controls"] = [1.0, -1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0]
    st["ball"]["pos"] = (350.0, 400.0, 180.0)
    st["ball"]["vel"] = (-200.0, 600.0, 150.0)
    st["boost_pads"][1]["is_active"] = False
    st["boost_pads"][1]["cooldown"] = 4.2

    st_m = _mirror_state_x(st)
    obs_l, mx_l = bot.build_obs_225(st, 0, prev_action=np.asarray(st["cars"][0]["last_controls"], dtype=np.float32))
    obs_r, mx_r = bot.build_obs_225(st_m, 0, prev_action=np.asarray(st_m["cars"][0]["last_controls"], dtype=np.float32))
    assert mx_l is False and mx_r is True
    assert np.allclose(obs_l, obs_r, atol=1e-5), f"max diff={np.max(np.abs(obs_l - obs_r))}"

    amask = torch.ones((1, 90), dtype=torch.uint8)
    logits_l = bot.act_batch_world_logits([st], [0], amask)[0]
    logits_r = bot.act_batch_world_logits([st_m], [0], amask)[0]
    assert torch.allclose(logits_r, logits_l[torch.from_numpy(ACTION90_MIRROR_X)], atol=1e-4)


@pytest.mark.skipif(not (CHRONOS_DIR / "policy.lt").is_file(), reason="Chronos weights not present")
def test_chronos_vs_london_live_rally():
    chronos = ChronosBot(CHRONOS_DIR, device="cpu")
    london = LondonBot(REPO_ROOT / "third_party_bots" / "redd", device="cpu")
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=1,
        base_seed=12345,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        collision_meshes_dir=REPO_ROOT / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    grp.reset_all()
    chronos.reset()
    london.reset()
    speeds = []
    ball_moved = False
    for _ in range(150):  # 10s rally
        st = grp.get_arena_state(0)
        c0 = policy_act_controls(chronos, st, 0, buf.entities[0], buf.entity_mask[0], buf.action_mask[0])
        c1 = policy_act_controls(london, st, 1, buf.entities[1], buf.entity_mask[1], buf.action_mask[1])
        buf.controls[0].copy_(torch.from_numpy(c0))
        buf.controls[1].copy_(torch.from_numpy(c1))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()
        st2 = grp.get_arena_state(0)
        v = st2["cars"][0]["vel"]
        speeds.append(float(np.linalg.norm(v)))
        if float(np.linalg.norm(st2["ball"]["vel"])) > 50.0:
            ball_moved = True
    assert ball_moved
    assert float(np.mean(speeds)) > 800.0
