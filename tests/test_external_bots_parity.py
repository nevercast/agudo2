"""Parity & Blue/Orange symmetry tests for external RocketSim bot adapters."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from rl.eval.bots import (
    COMMON_BOOST_LOCATIONS,
    ElementBot,
    LondonBot,
    NectoBot,
    NextoBot,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_arena_state(team_size: int = 1, seed: int = 1234) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    def _rand_rot() -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
        # Random proper rotation matrix (det = +1) with columns (fwd, right, up)
        m = rng.normal(size=(3, 3))
        q, _ = np.linalg.qr(m)
        if np.linalg.det(q) < 0:
            q[:, 1] *= -1.0
        return (
            tuple(float(x) for x in q[:, 0]),
            tuple(float(x) for x in q[:, 1]),
            tuple(float(x) for x in q[:, 2]),
        )

    cars: list[dict[str, Any]] = []
    for team in (0, 1):
        for slot in range(team_size):
            fwd, right, up = _rand_rot()
            cars.append(
                {
                    "team": team,
                    "pos": (
                        float(rng.uniform(-3200, 3200)),
                        float(rng.uniform(-4200, 4200)),
                        float(rng.uniform(17, 1200)),
                    ),
                    "vel": tuple(float(x) for x in rng.uniform(-1800, 1800, size=3)),
                    "ang_vel": tuple(float(x) for x in rng.uniform(-4.5, 4.5, size=3)),
                    "forward": fwd,
                    "right": right,
                    "up": up,
                    "boost": float(rng.uniform(0, 100)),
                    "is_on_ground": bool(rng.integers(0, 2)),
                    "has_jumped": bool(rng.integers(0, 2)),
                    "has_double_jumped": bool(rng.integers(0, 2)),
                    "has_flip_or_jump": bool(rng.integers(0, 2)),
                    "is_demoed": bool(slot == 0 and rng.random() < 0.2),
                    "last_controls": [float(rng.choice([-1.0, 0.0, 1.0])) for _ in range(5)]
                    + [float(rng.choice([0.0, 1.0])) for _ in range(3)],
                }
            )

    pads: list[dict[str, Any]] = []
    # Permute boost pad ordering so _build_pad_index_map is exercised non-trivially
    perm = rng.permutation(34)
    for k in perm:
        loc = COMMON_BOOST_LOCATIONS[k]
        active = bool(rng.integers(0, 2))
        pads.append(
            {
                "pos": (float(loc[0]), float(loc[1]), float(loc[2])),
                "is_active": active,
                "cooldown": 0.0 if active else float(rng.uniform(0.5, 9.5)),
            }
        )

    return {
        "ball": {
            "pos": (
                float(rng.uniform(-3000, 3000)),
                float(rng.uniform(-4000, 4000)),
                float(rng.uniform(93, 1400)),
            ),
            "vel": tuple(float(x) for x in rng.uniform(-2200, 2200, size=3)),
            "ang_vel": tuple(float(x) for x in rng.uniform(-5.0, 5.0, size=3)),
        },
        "cars": cars,
        "boost_pads": pads,
    }


def _swap_teams_180(state: dict[str, Any]) -> dict[str, Any]:
    """Rotate world 180 deg around Z ((x,y,z)->(-x,-y,z)) and swap Blue<->Orange teams."""

    def _inv(v: tuple[float, float, float]) -> tuple[float, float, float]:
        return (-v[0], -v[1], v[2])

    out = copy.deepcopy(state)
    out["ball"]["pos"] = _inv(state["ball"]["pos"])
    out["ball"]["vel"] = _inv(state["ball"]["vel"])
    out["ball"]["ang_vel"] = _inv(state["ball"]["ang_vel"])

    for c in out["cars"]:
        c["team"] = 1 - int(c["team"])
        c["pos"] = _inv(c["pos"])
        c["vel"] = _inv(c["vel"])
        c["ang_vel"] = _inv(c["ang_vel"])
        c["forward"] = _inv(c["forward"])
        c["right"] = _inv(c["right"])
        c["up"] = _inv(c["up"])

    # Physical arena boost pads stay fixed; a 180-deg world rotation moves each pad's
    # active/cooldown state from (x, y) to the opposite pad at (-x, -y).
    orig_pads = state["boost_pads"]
    orig_xy = np.array([[p["pos"][0], p["pos"][1]] for p in orig_pads], dtype=np.float32)
    for dst in out["boost_pads"]:
        tx, ty = -dst["pos"][0], -dst["pos"][1]
        src_idx = int(np.argmin((orig_xy[:, 0] - tx) ** 2 + (orig_xy[:, 1] - ty) ** 2))
        dst["is_active"] = orig_pads[src_idx]["is_active"]
        dst["cooldown"] = orig_pads[src_idx]["cooldown"]
    return out


def _reference_nexto_v2_obs(state: dict[str, Any], player_idx: int, prev_action: np.ndarray):
    """Direct mirror of third_party_bots/nexto/nexto_v2_obs.py:Nexto_V2_ObsBuilder."""
    cars = state["cars"]
    ego = cars[player_idx]
    ego_team = ego["team"]
    ordered = (
        [ego]
        + [c for i, c in enumerate(cars) if i != player_idx and c["team"] == ego_team]
        + [c for i, c in enumerate(cars) if c["team"] != ego_team]
    )
    n_players = len(ordered)
    n_entities = n_players + 1 + 34

    # Map RocketSim pads to COMMON_BOOST_LOCATIONS order
    rs_xy = np.array([[p["pos"][0], p["pos"][1]] for p in state["boost_pads"]], dtype=np.float32)
    pad_active = np.zeros(34, dtype=np.float32)
    for k, loc in enumerate(COMMON_BOOST_LOCATIONS):
        idx = int(np.argmin((rs_xy[:, 0] - loc[0]) ** 2 + (rs_xy[:, 1] - loc[1]) ** 2))
        pad_active[k] = 1.0 if state["boost_pads"][idx]["is_active"] else 0.0

    _invert = np.array([1.0] * 5 + [-1.0, -1.0, 1.0] * 5 + [1.0] * 4, dtype=np.float32)
    _norm = np.array([1.0] * 5 + [2300.0] * 6 + [1.0] * 6 + [5.5] * 3 + [1.0] * 4, dtype=np.float32)

    kv = np.zeros((1, n_entities, 24), dtype=np.float32)
    m = np.zeros((1, n_entities), dtype=np.float32)

    sel_ball = n_players
    sel_boosts = slice(sel_ball + 1, None)
    kv[0, sel_ball, 3] = 1.0
    kv[0, sel_ball, 5:8] = state["ball"]["pos"]
    kv[0, sel_ball, 8:11] = state["ball"]["vel"]
    kv[0, sel_ball, 17:20] = state["ball"]["ang_vel"]

    kv[0, sel_boosts, 4] = 1.0
    kv[0, sel_boosts, 5:8] = COMMON_BOOST_LOCATIONS
    kv[0, sel_boosts, 20] = 0.12 + 0.88 * (COMMON_BOOST_LOCATIONS[:, 2] > 72.0)
    kv[0, sel_boosts, 21] = pad_active

    # Follow Nexto_V2_ObsBuilder exactly: set Blue IS_MATE/IS_OPP, set IS_SELF on ego, then invert+swap if Orange
    for i, c in enumerate(ordered):
        kv[0, i, 1] = 1.0 - float(c["team"])
        kv[0, i, 2] = float(c["team"])
        if i == 0:
            kv[0, i, 0] = 1.0
        kv[0, i, 5:8] = c["pos"]
        kv[0, i, 8:11] = c["vel"]
        kv[0, i, 11:14] = c["forward"]
        kv[0, i, 14:17] = c["up"]
        kv[0, i, 17:20] = c["ang_vel"]
        kv[0, i, 20] = float(c["boost"]) / 100.0
        kv[0, i, 21] = 1.0 if c["is_demoed"] else 0.0
        kv[0, i, 22] = 1.0 if c["is_on_ground"] else 0.0
        kv[0, i, 23] = 1.0 if c["has_flip_or_jump"] else 0.0

    if ego_team == 1:
        kv *= _invert
        kv[0, :n_players, [1, 2]] = kv[0, :n_players, [2, 1]]

    kv /= _norm
    q = np.zeros((1, 1, 32), dtype=np.float32)
    q[0, 0, :24] = kv[0, 0, :]
    q[0, 0, 24:32] = prev_action

    # convert_to_relative
    kv[..., 5:8] -= q[..., 5:8]
    fwd = q[..., 11:14]
    theta = np.arctan2(fwd[..., 0], fwd[..., 1])[..., None]
    ct, st = np.cos(theta), np.sin(theta)
    xs, ys = kv[..., 5:20:3], kv[..., 6:20:3]
    nx = ct * xs - st * ys
    ny = st * xs + ct * ys
    kv[..., 5:20:3] = nx
    kv[..., 6:20:3] = ny
    return q, kv, m


@pytest.mark.parametrize("team_size", [1, 2, 3])
def test_nexto_obs_matches_reference_and_sets_ego_is_mate(team_size: int) -> None:
    model_path = REPO_ROOT / "third_party_bots" / "nexto" / "nexto-model.pt"
    if not model_path.is_file():
        pytest.skip("nexto-model.pt not present")
    bot = NextoBot(model_path, device="cpu")
    st = _make_synthetic_arena_state(team_size=team_size, seed=100 + team_size)

    for pidx in range(2 * team_size):
        pa = np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
        q, kv, m = bot.build_obs(st, pidx, prev_action=pa)
        q_ref, kv_ref, m_ref = _reference_nexto_v2_obs(st, pidx, pa)

        # Ego must have BOTH IS_SELF=1 and IS_MATE=1 (and IS_OPP=0)
        assert float(q[0, 0, 0]) == 1.0
        assert float(q[0, 0, 1]) == 1.0
        assert float(q[0, 0, 2]) == 0.0
        assert float(kv[0, 0, 0]) == 1.0
        assert float(kv[0, 0, 1]) == 1.0
        assert float(kv[0, 0, 2]) == 0.0

        assert np.allclose(q.numpy(), q_ref, atol=1e-5)
        assert np.allclose(kv.numpy(), kv_ref, atol=1e-5)
        assert np.allclose(m.numpy(), m_ref, atol=1e-5)


@pytest.mark.parametrize("team_size", [1, 2, 3])
def test_nexto_and_necto_blue_orange_180_symmetry(team_size: int) -> None:
    st = _make_synthetic_arena_state(team_size=team_size, seed=200 + team_size)
    st_swap = _swap_teams_180(st)

    nexto_pt = REPO_ROOT / "third_party_bots" / "nexto" / "nexto-model.pt"
    if nexto_pt.is_file():
        bot = NextoBot(nexto_pt, device="cpu")
        for pidx in range(2 * team_size):
            pa = np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
            q1, kv1, _ = bot.build_obs(st, pidx, prev_action=pa)
            bot._pad_map = None
            q2, kv2, _ = bot.build_obs(st_swap, pidx, prev_action=pa)
            # q must match exactly; kv entities match up to boost pad permutation (33-k)
            assert np.allclose(q1.numpy(), q2.numpy(), atol=1e-5)
            n_dyn = 2 * team_size + 1
            assert np.allclose(kv1[:, :n_dyn].numpy(), kv2[:, :n_dyn].numpy(), atol=1e-5)
            # Boost pad k in Blue maps to boost pad (33-k) in Orange (within 2 uu on asymmetric 3308 vs 3310 pad)
            pads1 = kv1[0, n_dyn:].numpy()
            pads2 = kv2[0, n_dyn:].numpy()[::-1]
            assert np.allclose(pads1, pads2, atol=1e-3)

    necto_pt = REPO_ROOT / "third_party_bots" / "necto" / "necto-model.pt"
    if necto_pt.is_file():
        bot = NectoBot(necto_pt, device="cpu")
        for pidx in range(2 * team_size):
            pa = np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
            q1, kv1, _ = bot.build_obs(st, pidx, prev_action=pa)
            bot._pad_map = None
            q2, kv2, _ = bot.build_obs(st_swap, pidx, prev_action=pa)
            assert np.allclose(q1.numpy(), q2.numpy(), atol=1e-5)
            n_dyn = 1 + 2 * team_size
            assert np.allclose(kv1[:, :n_dyn].numpy(), kv2[:, :n_dyn].numpy(), atol=1e-5)
            pads1 = kv1[0, n_dyn:].numpy()
            pads2 = kv2[0, n_dyn:].numpy()[::-1]
            assert np.allclose(pads1, pads2, atol=1e-3)


def test_london_and_element_blue_orange_180_symmetry() -> None:
    st = _make_synthetic_arena_state(team_size=1, seed=303)
    st_swap = _swap_teams_180(st)

    london_dir = REPO_ROOT / "third_party_bots" / "redd"
    if (london_dir / "shared_head.lt").is_file() and (london_dir / "policy.lt").is_file():
        bot = LondonBot(london_dir, device="cpu")
        for pidx in (0, 1):
            pa = np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
            o1 = bot.build_obs_109(st, pidx, prev_action=pa)
            bot._pad_map = None
            o2 = bot.build_obs_109(st_swap, pidx, prev_action=pa)
            assert np.allclose(o1, o2, atol=1e-5), f"London Blue/Orange diff max={np.abs(o1-o2).max()}"

    elem_p = REPO_ROOT / "third_party_bots" / "element" / "model.p"
    if elem_p.is_file():
        bot = ElementBot(elem_p, device="cpu")
        for pidx in (0, 1):
            pa = np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
            o1 = bot.build_obs_107(st, pidx, prev_action=pa)
            bot._pad_map = None
            o2 = bot.build_obs_107(st_swap, pidx, prev_action=pa)
            assert np.allclose(o1, o2, atol=1e-5), f"Element Blue/Orange diff max={np.abs(o1-o2).max()}"
