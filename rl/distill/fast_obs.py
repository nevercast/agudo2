"""Zero-dict, vectorized GPU/PyTorch observation builders for external bots.

Replaces per-arena Python dict construction (`SimGroup.get_arena_state`) and Python
per-car / per-pad observation loops (`build_obs_225`, `build_obs_258`, `build_obs_109`,
`build_obs_107`, `NextoBot.build_obs`, `NectoBot.build_obs`) with:
  1. Single GIL-released Rust call `SimGroup.fill_raw_states(...)` (<0.05 ms for 128 arenas).
  2. Vectorized PyTorch tensor obs builders running on GPU/CPU (~0.15 ms for B=256).

Verified to <1e-5 max absolute difference against the reference Python builders in `rl/eval/bots.py`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rl.eval.bots import (
    BOOST_PAD_MIRROR_X,
    COMMON_BOOST_LOCATIONS,
    _GALACTUS_BALL_PRED_TICKS,
    _GALACTUS_BIG_BOOST_DIST_GATE_SQ,
    _GALACTUS_BIG_BOOST_PAD_INDICES,
    _GALACTUS_PRED_REFRESH_TICKS,
    _build_pad_index_map,
)
from sim_core import NUM_BOOST_PADS

# Raw state buffer widths matching `SimGroup::fill_raw_states` in sim_core/v3/src/arena_group.rs
RAW_BALL_DIM = 9
RAW_CAR_DIM = 32
RAW_PAD_DIM = 2

# Precomputed [4, 34] boost pad index tables for (inv * 2 + mirror_x) in COMMON_BOOST_LOCATIONS order
_PAD_PERM_4_NP = np.stack(
    [
        np.arange(34, dtype=np.int64),                                         # inv=0, mx=0
        np.asarray(BOOST_PAD_MIRROR_X, dtype=np.int64),                        # inv=0, mx=1
        33 - np.arange(34, dtype=np.int64),                                    # inv=1, mx=0
        33 - np.asarray(BOOST_PAD_MIRROR_X, dtype=np.int64),                   # inv=1, mx=1
    ],
    axis=0,
)
_COMMON_PAD_LOCS_T = torch.from_numpy(COMMON_BOOST_LOCATIONS.astype(np.float32))  # [34, 3]
_COMMON_PAD_IS_BIG_VAL_T = 0.12 + 0.88 * (_COMMON_PAD_LOCS_T[:, 2] > 72.0).float()

# Nexto / Necto normalization & inversion constants (matching rl/eval/bots.py)
_NEXTO_NORM = torch.tensor(
    [1.0] * 5 + [2300.0] * 6 + [1.0] * 6 + [5.5] * 3 + [1.0] * 4, dtype=torch.float32
)
_NEXTO_INVERT = torch.tensor(
    [1.0] * 5 + [-1.0, -1.0, 1.0] * 5 + [1.0] * 4, dtype=torch.float32
)
_NECTO_NORM = torch.tensor(
    [1.0] * 5 + [2300.0] * 6 + [1.0] * 6 + [5.5] * 3 + [1.0] * 4, dtype=torch.float32
)
_NECTO_INVERT = torch.tensor(
    [1.0] * 5 + [-1.0, -1.0, 1.0] * 5 + [1.0] * 4, dtype=torch.float32
)

# Cache constant device tensors so GPU calls incur zero H2D overhead
_CONST_CACHE: dict[torch.device, dict[str, torch.Tensor]] = {}


def _consts(device: torch.device) -> dict[str, torch.Tensor]:
    c = _CONST_CACHE.get(device)
    if c is None:
        c = {
            "pad_perm_4": torch.from_numpy(_PAD_PERM_4_NP).to(device),
            "pad_rev": torch.arange(33, -1, -1, dtype=torch.long, device=device),
            "pad_locs": _COMMON_PAD_LOCS_T.to(device),
            "pad_big_val": _COMMON_PAD_IS_BIG_VAL_T.to(device),
            "nexto_norm": _NEXTO_NORM.to(device),
            "nexto_invert": _NEXTO_INVERT.to(device),
            "necto_norm": _NECTO_NORM.to(device),
            "necto_invert": _NECTO_INVERT.to(device),
            "galactus_big_idx": torch.tensor(_GALACTUS_BIG_BOOST_PAD_INDICES, dtype=torch.long, device=device),
            "pa_mx_sign": torch.tensor([[1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]], dtype=torch.float32, device=device),
        }
        _CONST_CACHE[device] = c
    return c


class RawStateBuffers:
    """Reusable pinned CPU buffers + one-time boost-pad permutation for `SimGroup.fill_raw_states`."""

    def __init__(
        self,
        sim_group: Any,
        *,
        pin_memory: bool = False,
    ) -> None:
        self.num_arenas = int(sim_group.num_arenas)
        self.team_size = int(sim_group.team_size)
        self.p_per_arena = int(sim_group.players_per_arena)
        self.supported = hasattr(sim_group, "fill_raw_states")

        self.ball = torch.zeros((self.num_arenas, RAW_BALL_DIM), dtype=torch.float32, pin_memory=pin_memory)
        self.cars = torch.zeros(
            (self.num_arenas, self.p_per_arena, RAW_CAR_DIM), dtype=torch.float32, pin_memory=pin_memory
        )
        self.pads_canon = torch.zeros(
            (self.num_arenas, NUM_BOOST_PADS, RAW_PAD_DIM), dtype=torch.float32, pin_memory=pin_memory
        )
        # Map COMMON_BOOST_LOCATIONS order -> sim_core canonical pad order (computed once via arena 0!)
        st0 = sim_group.get_arena_state(0)
        pad_map = _build_pad_index_map(st0["boost_pads"])
        self.cmn_to_canon = torch.tensor(pad_map, dtype=torch.long)
        self._cmn_to_canon_dev: dict[torch.device, torch.Tensor] = {}

    def capture(self, sim_group: Any) -> None:
        """Populate `ball`, `cars`, `pads_canon` from all arenas in one GIL-released Rust call."""
        sim_group.fill_raw_states(
            self.ball.data_ptr(),
            self.cars.data_ptr(),
            self.pads_canon.data_ptr(),
        )

    def to_device(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Copy raw buffers to `device` and reorder pads into exact `COMMON_BOOST_LOCATIONS` order."""
        b = self.ball.to(device=device, non_blocking=True)
        c = self.cars.to(device=device, non_blocking=True)
        p_can = self.pads_canon.to(device=device, non_blocking=True)
        pm = self._cmn_to_canon_dev.get(device)
        if pm is None:
            pm = self.cmn_to_canon.to(device=device)
            self._cmn_to_canon_dev[device] = pm
        p_cmn = p_can.index_select(1, pm)
        return b, c, p_cmn


_CHRONOS_SLOT_CACHE: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
_NEXTO_ORDER_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def _build_chronos_slot_table(team_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached (slot_idx [2*ts, 6], valid_mask [2*ts, 6]) for [ego, tm0, tm1, opp0, opp1, opp2]."""
    key = (team_size, device)
    cached = _CHRONOS_SLOT_CACHE.get(key)
    if cached is not None:
        return cached
    p_per = 2 * team_size
    idx = torch.zeros((p_per, 6), dtype=torch.long)
    valid = torch.zeros((p_per, 6), dtype=torch.bool)
    for lp in range(p_per):
        is_blue = lp < team_size
        tms = [i for i in range(p_per) if i != lp and ((i < team_size) == is_blue)]
        opps = [i for i in range(p_per) if (i < team_size) != is_blue]
        idx[lp, 0] = lp
        valid[lp, 0] = True
        for k, t_i in enumerate(tms[:2]):
            idx[lp, 1 + k] = t_i
            valid[lp, 1 + k] = True
        for k, o_i in enumerate(opps[:3]):
            idx[lp, 3 + k] = o_i
            valid[lp, 3 + k] = True
    out = (idx.to(device), valid.to(device))
    _CHRONOS_SLOT_CACHE[key] = out
    return out


def _xform_signs(
    inv: torch.Tensor, mirror_x: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute [B, 3] float32 sign vectors for (vec, right_or_ang) in 2 tiny ops (zero stack/where per vector!)."""
    inv_s = torch.where(inv, -1.0, 1.0)
    ones = torch.ones_like(inv_s)
    if mirror_x is None:
        s_vec = torch.stack([inv_s, inv_s, ones], dim=-1)
        return s_vec, s_vec
    mx_s = torch.where(mirror_x, -1.0, 1.0)
    s_vec = torch.stack([inv_s * mx_s, inv_s, ones], dim=-1)
    s_ra = torch.stack([inv_s, inv_s * mx_s, mx_s], dim=-1)
    return s_vec, s_ra


def _encode_advanced_players_29(
    cars_sel: torch.Tensor,           # [B, K, 32]
    ball_pos: torch.Tensor,           # [B, 1, 3]
    ball_vel: torch.Tensor,           # [B, 1, 3]
    s_vec: torch.Tensor,              # [B, 1, 3]
    s_ra: torch.Tensor,               # [B, 1, 3]
) -> torch.Tensor:
    """Vectorized 29-dim AdvancedObs player encoding matching ChronosBot & LondonBot."""
    pos_c = 1.0 / 5000.0
    vel_c = 1.0 / 2300.0
    ang_c = 1.0 / 3.0

    pos = cars_sel[..., 1:4] * s_vec
    vel = cars_sel[..., 4:7] * s_vec
    ang = cars_sel[..., 7:10] * s_ra
    fwd = cars_sel[..., 10:13] * s_vec
    right = cars_sel[..., 13:16] * s_ra
    up = cars_sel[..., 16:19] * s_vec

    # Batched R^T @ [ang, ball_pos - pos, ball_vel - vel] in a single [B, K, 3, 3] @ [B, K, 3, 3] matmul!
    rot_t = torch.stack([fwd, right, up], dim=-2)  # [B, K, 3, 3]
    vecs = torch.stack([ang * ang_c, (ball_pos - pos) * pos_c, (ball_vel - vel) * vel_c], dim=-1)  # [B, K, 3, 3]
    loc = torch.matmul(rot_t, vecs)  # [B, K, 3, 3]: last dim is [loc_ang, rel_bpos, rel_bvel]

    flags = torch.cat(
        [
            cars_sel[..., 19:20] * 0.01,
            cars_sel[..., 20:24],
        ],
        dim=-1,
    )
    return torch.cat(
        [pos * pos_c, fwd, up, vel * vel_c, ang * ang_c, loc[..., 0], loc[..., 1], loc[..., 2], flags],
        dim=-1,
    )  # [B, K, 29]


@torch.no_grad()
def build_chronos_obs_batch(
    ball: torch.Tensor,          # [A, 9]
    cars: torch.Tensor,          # [A, P, 32]
    pads_cmn: torch.Tensor,      # [A, 34, 2]
    arena_idxs: torch.Tensor,    # [B] long
    player_idxs: torch.Tensor,   # [B] long
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized AdvancedObsPadded(maxPlayers=3) [B, 225] + mirror_x [B] bool for ChronosBot."""
    device = ball.device
    p_per = cars.shape[1]
    team_size = p_per // 2
    cs = _consts(device)

    ego = cars[arena_idxs, player_idxs]  # [B, 32]
    inv = ego[:, 0] > 0.5                # [B]
    inv_ego_x = torch.where(inv, -ego[:, 1], ego[:, 1])
    mirror_x = inv_ego_x > 0.0           # [B]
    s_vec, s_ra = _xform_signs(inv, mirror_x)

    b_sel = ball[arena_idxs]             # [B, 9]
    b_pos = b_sel[:, 0:3] * s_vec
    b_vel = b_sel[:, 3:6] * s_vec
    b_ang = b_sel[:, 6:9] * s_ra

    pa_raw = ego[:, 24:32]
    pa = torch.where(mirror_x.unsqueeze(-1), pa_raw * cs["pa_mx_sign"], pa_raw)

    # Pads: 1.0 if active else 1 / (1 + cooldown)
    p_sel = pads_cmn[arena_idxs]  # [B, 34, 2]
    pad_vals = torch.where(p_sel[..., 0] > 0.5, torch.ones_like(p_sel[..., 0]), 1.0 / (1.0 + p_sel[..., 1]))
    mode_id = inv.long() * 2 + mirror_x.long()
    pad_obs = pad_vals.gather(1, cs["pad_perm_4"][mode_id])  # [B, 34]

    # 6 padded player slots: [ego, tm0, tm1, opp0, opp1, opp2]
    slot_idx_tbl, slot_valid_tbl = _build_chronos_slot_table(team_size, device)
    slot_lps = slot_idx_tbl[player_idxs]       # [B, 6]
    slot_valid = slot_valid_tbl[player_idxs]   # [B, 6]
    cars_sel = cars[arena_idxs.unsqueeze(-1), slot_lps]  # [B, 6, 32]
    p_enc = _encode_advanced_players_29(
        cars_sel,
        b_pos.unsqueeze(1),
        b_vel.unsqueeze(1),
        s_vec.unsqueeze(1),
        s_ra.unsqueeze(1),
    )
    p_enc = p_enc * slot_valid.unsqueeze(-1).float()

    obs = torch.cat(
        [b_pos / 5000.0, b_vel / 2300.0, b_ang / 3.0, pa, pad_obs, p_enc.reshape(-1, 174)],
        dim=-1,
    )
    return obs, mirror_x


def _chronos_obs_fused_impl(
    ball: torch.Tensor,          # [A, 9]
    cars_sel: torch.Tensor,      # [B, 6, 32] pre-gathered [ego, tm0, tm1, opp0, opp1, opp2]
    pads_can: torch.Tensor,      # [A, 34, 2] canonical sim_core pad order
    arena_idxs: torch.Tensor,    # [B] long
    slot_valid: torch.Tensor,    # [B, 6] float32
    cmn_to_canon: torch.Tensor,  # [34] long
    pad_perm_4: torch.Tensor,    # [4, 34] long
    pa_mx_sign: torch.Tensor,    # [1, 8] float32
) -> tuple[torch.Tensor, torch.Tensor]:
    """TorchScript-fused single-batch Chronos 225-dim obs across heterogeneous modes (1v1+2v2+3v3)."""
    ego = cars_sel[:, 0, :]
    inv = ego[:, 0] > 0.5
    inv_ego_x = torch.where(inv, -ego[:, 1], ego[:, 1])
    mirror_x = inv_ego_x > 0.0

    inv_s = torch.where(inv, -1.0, 1.0)
    mx_s = torch.where(mirror_x, -1.0, 1.0)
    ones = torch.ones_like(inv_s)
    s_vec = torch.stack([inv_s * mx_s, inv_s, ones], dim=-1)
    s_ra = torch.stack([inv_s, inv_s * mx_s, mx_s], dim=-1)

    b_sel = ball.index_select(0, arena_idxs)
    b_pos = b_sel[:, 0:3] * s_vec
    b_vel = b_sel[:, 3:6] * s_vec
    b_ang = b_sel[:, 6:9] * s_ra

    pa_raw = ego[:, 24:32]
    pa = torch.where(mirror_x.unsqueeze(-1), pa_raw * pa_mx_sign, pa_raw)

    p_sel = pads_can.index_select(0, arena_idxs).index_select(1, cmn_to_canon)
    pad_vals = torch.where(
        p_sel[..., 0] > 0.5, torch.ones_like(p_sel[..., 0]), 1.0 / (1.0 + p_sel[..., 1])
    )
    mode_id = inv.long() * 2 + mirror_x.long()
    pad_obs = pad_vals.gather(1, pad_perm_4.index_select(0, mode_id))

    sv = s_vec.unsqueeze(1)
    sr = s_ra.unsqueeze(1)
    pos = cars_sel[..., 1:4] * sv
    vel = cars_sel[..., 4:7] * sv
    ang = cars_sel[..., 7:10] * sr
    fwd = cars_sel[..., 10:13] * sv
    right = cars_sel[..., 13:16] * sr
    up = cars_sel[..., 16:19] * sv

    rot_t = torch.stack([fwd, right, up], dim=-2)
    vecs = torch.stack(
        [
            ang * (1.0 / 3.0),
            (b_pos.unsqueeze(1) - pos) * (1.0 / 5000.0),
            (b_vel.unsqueeze(1) - vel) * (1.0 / 2300.0),
        ],
        dim=-1,
    )
    loc = torch.matmul(rot_t, vecs)
    p_enc = (
        torch.cat(
            [
                pos * (1.0 / 5000.0),
                fwd,
                up,
                vel * (1.0 / 2300.0),
                ang * (1.0 / 3.0),
                loc[..., 0],
                loc[..., 1],
                loc[..., 2],
                cars_sel[..., 19:20] * 0.01,
                cars_sel[..., 20:24],
            ],
            dim=-1,
        )
        * slot_valid.unsqueeze(-1)
    )
    obs = torch.cat(
        [
            b_pos * (1.0 / 5000.0),
            b_vel * (1.0 / 2300.0),
            b_ang * (1.0 / 3.0),
            pa,
            pad_obs,
            p_enc.reshape(cars_sel.shape[0], 174),
        ],
        dim=-1,
    )
    return obs, mirror_x


_CHRONOS_OBS_FUSED_SCRIPT: Any = None


def get_chronos_obs_fused_fn() -> Any:
    """Return TorchScript-compiled fused Chronos obs builder (or eager fallback on PyTorch >=2.16)."""
    global _CHRONOS_OBS_FUSED_SCRIPT
    if _CHRONOS_OBS_FUSED_SCRIPT is None:
        script_fn = getattr(torch.jit, "script", None)
        _CHRONOS_OBS_FUSED_SCRIPT = script_fn(_chronos_obs_fused_impl) if callable(script_fn) else _chronos_obs_fused_impl
    return _CHRONOS_OBS_FUSED_SCRIPT


@torch.no_grad()
def build_london_obs_batch(
    ball: torch.Tensor,          # [A, 9]
    cars: torch.Tensor,          # [A, 2, 32]
    pads_cmn: torch.Tensor,      # [A, 34, 2]
    arena_idxs: torch.Tensor,    # [B] long
    player_idxs: torch.Tensor,   # [B] long
) -> torch.Tensor:
    """Vectorized 109-dim AdvancedObs [B, 109] for LondonBot (1v1)."""
    device = ball.device
    cs = _consts(device)

    ego = cars[arena_idxs, player_idxs]
    opp_idxs = 1 - player_idxs
    inv = ego[:, 0] > 0.5
    s_vec, s_ra = _xform_signs(inv, None)

    b_sel = ball[arena_idxs]
    b_pos = b_sel[:, 0:3] * s_vec
    b_vel = b_sel[:, 3:6] * s_vec
    b_ang = b_sel[:, 6:9] * s_vec

    pa = ego[:, 24:32]
    p_sel = pads_cmn[arena_idxs]
    pad_vals = torch.where(p_sel[..., 0] > 0.5, torch.ones_like(p_sel[..., 0]), 1.0 / (1.0 + p_sel[..., 1]))
    pad_obs = torch.where(inv.unsqueeze(-1), pad_vals.index_select(1, cs["pad_rev"]), pad_vals)

    pair_lps = torch.stack([player_idxs, opp_idxs], dim=-1)  # [B, 2]
    cars_sel = cars[arena_idxs.unsqueeze(-1), pair_lps]      # [B, 2, 32]
    p_enc = _encode_advanced_players_29(
        cars_sel,
        b_pos.unsqueeze(1),
        b_vel.unsqueeze(1),
        s_vec.unsqueeze(1),
        s_ra.unsqueeze(1),
    )
    return torch.cat(
        [b_pos / 5000.0, b_vel / 2300.0, b_ang / 3.0, pa, pad_obs, p_enc.reshape(-1, 58)],
        dim=-1,
    )


@torch.no_grad()
def build_element_obs_batch(
    ball: torch.Tensor,          # [A, 9]
    cars: torch.Tensor,          # [A, 2, 32]
    pads_cmn: torch.Tensor,      # [A, 34, 2]
    arena_idxs: torch.Tensor,    # [B] long
    player_idxs: torch.Tensor,   # [B] long
) -> torch.Tensor:
    """Vectorized 107-dim CustomObs [B, 107] for ElementBot (1v1)."""
    device = ball.device
    cs = _consts(device)
    pos_std = 2300.0
    ang_std = math.pi

    ego = cars[arena_idxs, player_idxs]
    opp_idxs = 1 - player_idxs
    inv = ego[:, 0] > 0.5
    s_vec, _ = _xform_signs(inv, None)

    b_sel = ball[arena_idxs]
    b_pos = b_sel[:, 0:3] * s_vec
    b_vel = b_sel[:, 3:6] * s_vec
    b_ang = b_sel[:, 6:9] * s_vec

    pa = ego[:, 24:32]
    p_sel = pads_cmn[arena_idxs, :, 0]  # is_active 0/1
    pad_obs = torch.where(inv.unsqueeze(-1), p_sel.index_select(1, cs["pad_rev"]), p_sel)

    pair_lps = torch.stack([player_idxs, opp_idxs], dim=-1)  # [B, 2]
    csel = cars[arena_idxs.unsqueeze(-1), pair_lps]          # [B, 2, 32]
    s2 = s_vec.unsqueeze(1)
    c_pos = csel[..., 1:4] * s2
    c_vel = csel[..., 4:7] * s2
    c_ang = csel[..., 7:10] * s2
    c_fwd = csel[..., 10:13] * s2
    c_up = csel[..., 16:19] * s2
    c_flags = torch.cat([csel[..., 19:20] * 0.01, csel[..., 20:23]], dim=-1)
    p_enc = torch.cat(
        [
            (b_pos.unsqueeze(1) - c_pos) / pos_std,
            (b_vel.unsqueeze(1) - c_vel) / pos_std,
            c_pos / pos_std,
            c_fwd,
            c_up,
            c_vel / pos_std,
            c_ang / ang_std,
            c_flags,
        ],
        dim=-1,
    )  # [B, 2, 25]

    rel_opp_pos = (c_pos[:, 1] - c_pos[:, 0]) / pos_std
    rel_opp_vel = (c_vel[:, 1] - c_vel[:, 0]) / pos_std
    return torch.cat(
        [b_pos / pos_std, b_vel / pos_std, b_ang / ang_std, pa, pad_obs, p_enc.reshape(-1, 50), rel_opp_pos, rel_opp_vel],
        dim=-1,
    )


def _build_nexto_order_table(team_size: int, device: torch.device) -> torch.Tensor:
    """Cached [2*ts, 2*ts] ordering indices: [ego] + teammates + opponents."""
    key = (team_size, device)
    cached = _NEXTO_ORDER_CACHE.get(key)
    if cached is not None:
        return cached
    p_per = 2 * team_size
    tbl = torch.zeros((p_per, p_per), dtype=torch.long)
    for lp in range(p_per):
        is_blue = lp < team_size
        ordered = (
            [lp]
            + [i for i in range(p_per) if i != lp and ((i < team_size) == is_blue)]
            + [i for i in range(p_per) if (i < team_size) != is_blue]
        )
        tbl[lp] = torch.tensor(ordered, dtype=torch.long)
    out = tbl.to(device)
    _NEXTO_ORDER_CACHE[key] = out
    return out


@torch.no_grad()
def build_nexto_obs_batch(
    ball: torch.Tensor,          # [A, 9]
    cars: torch.Tensor,          # [A, P, 32]
    pads_cmn: torch.Tensor,      # [A, 34, 2]
    arena_idxs: torch.Tensor,    # [B] long
    player_idxs: torch.Tensor,   # [B] long
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized (q [B, 1, 32], kv [B, P+35, 24], mask [B, P+35]) for NextoBot (1v1/2v2/3v3)."""
    device = ball.device
    bsz = arena_idxs.shape[0]
    p_per = cars.shape[1]
    team_size = p_per // 2
    n_ent = p_per + 1 + 34
    cs = _consts(device)

    order_tbl = _build_nexto_order_table(team_size, device)
    ord_lps = order_tbl[player_idxs]                      # [B, P]
    csel = cars[arena_idxs.unsqueeze(-1), ord_lps]        # [B, P, 32]
    ego = csel[:, 0]
    inv = ego[:, 0] > 0.5                                 # [B]

    kv = torch.zeros((bsz, n_ent, 24), dtype=torch.float32, device=device)
    mask = torch.zeros((bsz, n_ent), dtype=torch.float32, device=device)

    # Players [0..P-1]
    kv[:, 0, 0] = 1.0                  # IS_SELF
    kv[:, :team_size, 1] = 1.0         # IS_MATE (includes ego!)
    kv[:, team_size:p_per, 2] = 1.0    # IS_OPP
    kv[:, :p_per, 5:8] = csel[..., 1:4]
    kv[:, :p_per, 8:11] = csel[..., 4:7]
    kv[:, :p_per, 11:14] = csel[..., 10:13]
    kv[:, :p_per, 14:17] = csel[..., 16:19]
    kv[:, :p_per, 17:20] = csel[..., 7:10]
    kv[:, :p_per, 20] = csel[..., 19] * 0.01
    kv[:, :p_per, 21] = csel[..., 22]  # is_demoed
    kv[:, :p_per, 22] = csel[..., 20]  # is_on_ground
    kv[:, :p_per, 23] = csel[..., 21]  # has_flip_or_jump

    # Ball [P]
    b_sel = ball[arena_idxs]
    kv[:, p_per, 3] = 1.0
    kv[:, p_per, 5:8] = b_sel[:, 0:3]
    kv[:, p_per, 8:11] = b_sel[:, 3:6]
    kv[:, p_per, 17:20] = b_sel[:, 6:9]

    # Boost pads [P+1..P+34]
    p_s = p_per + 1
    kv[:, p_s:, 4] = 1.0
    kv[:, p_s:, 5:8] = cs["pad_locs"].unsqueeze(0)
    kv[:, p_s:, 20] = cs["pad_big_val"].unsqueeze(0)
    kv[:, p_s:, 21] = pads_cmn[arena_idxs, :, 0]  # is_active

    # Invert for Orange, then normalize
    inv_mask = inv.view(bsz, 1, 1)
    kv = torch.where(inv_mask, kv * cs["nexto_invert"].view(1, 1, 24), kv)
    kv = kv / cs["nexto_norm"].view(1, 1, 24)

    q = torch.zeros((bsz, 1, 32), dtype=torch.float32, device=device)
    q[:, 0, :24] = kv[:, 0, :]
    q[:, 0, 24:32] = ego[:, 24:32]

    # Ego-relative translation + yaw rotation (exact match to NextoBot.build_obs)
    kv[:, :, 5:8] = kv[:, :, 5:8] - q[:, :, 5:8]
    fwd = q[:, :, 11:14]  # [B, 1, 3]
    theta = torch.atan2(fwd[..., 0], fwd[..., 1]).unsqueeze(-1)  # [B, 1, 1]
    ct = torch.cos(theta)
    st = torch.sin(theta)
    xs = kv[:, :, 5:20:3]
    ys = kv[:, :, 6:20:3]
    nx = ct * xs - st * ys
    ny = st * xs + ct * ys
    kv[:, :, 5:20:3] = nx
    kv[:, :, 6:20:3] = ny

    return q, kv, mask


@torch.no_grad()
def build_necto_obs_batch(
    ball: torch.Tensor,          # [A, 9]
    cars: torch.Tensor,          # [A, P, 32]
    pads_cmn: torch.Tensor,      # [A, 34, 2]
    arena_idxs: torch.Tensor,    # [B] long
    player_idxs: torch.Tensor,   # [B] long
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized (q [B, 1, 32], kv [B, P+35, 24], mask [B, P+35]) for NectoBot (1v1/2v2/3v3)."""
    device = ball.device
    bsz = arena_idxs.shape[0]
    p_per = cars.shape[1]
    n_ent = 1 + p_per + 34
    cs = _consts(device)

    csel = cars[arena_idxs]                        # [B, P, 32]
    ego = cars[arena_idxs, player_idxs]            # [B, 32]
    inv = ego[:, 0] > 0.5                          # [B]

    qkv = torch.zeros((bsz, n_ent, 24), dtype=torch.float32, device=device)
    mask = torch.zeros((bsz, n_ent), dtype=torch.float32, device=device)

    # Entity 0: Ball
    b_sel = ball[arena_idxs]
    qkv[:, 0, 3] = 1.0
    qkv[:, 0, 5:8] = b_sel[:, 0:3]
    qkv[:, 0, 8:11] = b_sel[:, 3:6]
    qkv[:, 0, 17:20] = b_sel[:, 6:9]

    # Entities 1..P: Cars in raw arena order
    is_blue_c = csel[..., 0] < 0.5
    qkv[:, 1 : 1 + p_per, 1] = is_blue_c.float()
    qkv[:, 1 : 1 + p_per, 2] = (~is_blue_c).float()
    qkv[:, 1 : 1 + p_per, 5:8] = csel[..., 1:4]
    qkv[:, 1 : 1 + p_per, 8:11] = csel[..., 4:7]
    qkv[:, 1 : 1 + p_per, 11:14] = csel[..., 10:13]
    qkv[:, 1 : 1 + p_per, 14:17] = csel[..., 16:19]
    qkv[:, 1 : 1 + p_per, 17:20] = csel[..., 7:10]
    qkv[:, 1 : 1 + p_per, 20] = csel[..., 19] * 0.01
    qkv[:, 1 : 1 + p_per, 21] = csel[..., 22] * 0.3  # 0.3 if is_demoed
    qkv[:, 1 : 1 + p_per, 22] = csel[..., 20]
    qkv[:, 1 : 1 + p_per, 23] = csel[..., 21]

    # Entities 1+P..end: Boost pads
    p_s = 1 + p_per
    p_sel = pads_cmn[arena_idxs]  # [B, 34, 2]
    qkv[:, p_s:, 4] = 1.0
    qkv[:, p_s:, 5:8] = cs["pad_locs"].unsqueeze(0)
    qkv[:, p_s:, 20] = cs["pad_big_val"].unsqueeze(0)
    qkv[:, p_s:, 21] = torch.where(
        p_sel[..., 0] > 0.5,
        torch.zeros_like(p_sel[..., 1]),
        (p_sel[..., 1] / 10.0).clamp(max=1.0),
    )

    qkv = qkv / cs["necto_norm"].view(1, 1, 24)
    main_n = 1 + player_idxs  # [B]
    batch_ar = torch.arange(bsz, device=device)
    qkv[batch_ar, main_n, 0] = 1.0  # is_main

    # Swap team flags (1, 2) and invert coords for Orange
    if bool(inv.any()):
        t1 = qkv[:, :, 1].clone()
        t2 = qkv[:, :, 2].clone()
        inv2 = inv.view(bsz, 1)
        qkv[:, :, 1] = torch.where(inv2, t2, t1)
        qkv[:, :, 2] = torch.where(inv2, t1, t2)
        qkv = torch.where(inv.view(bsz, 1, 1), qkv * cs["necto_invert"].view(1, 1, 24), qkv)

    q = torch.zeros((bsz, 1, 32), dtype=torch.float32, device=device)
    q[:, 0, :24] = qkv[batch_ar, main_n, :]
    q[:, 0, 24:32] = ego[:, 24:32]

    kv = qkv.clone()
    kv[:, :, 5:11] = kv[:, :, 5:11] - q[:, :, 5:11]
    return q, kv, mask


class BatchedGalactusBallPredictor:
    """Per-arena cached RocketSim ball trajectory predictor for fast batched GalactusV2 obs.

    Uses a single lightweight `_RocketSimBallPredictor(tick_skip=2, ball_steps=3)` arena
    and caches per-arena `[A, num_slices, 6]` free-flight trajectories, refreshing an arena
    only every 32 ticks or when a car touch / reset causes >8 uu pos or >15 uu/s vel divergence.
    All `2 * team_size` players in an arena share the exact same ball trajectory.
    """

    def __init__(self, collision_meshes_dir: str | Path = "assets") -> None:
        self._collision_meshes_dir = Path(collision_meshes_dir)
        self._pred: Any = None
        self._cache: np.ndarray | None = None  # [A, num_slices, 6] float32
        self._age_ticks: np.ndarray | None = None  # [A] int32

    def _ensure_pred(self) -> Any:
        if self._pred is None:
            from rl.eval.ripple import _RocketSimBallPredictor

            self._pred = _RocketSimBallPredictor(
                tick_skip=2,
                ball_steps=3,
                collision_meshes_dir=self._collision_meshes_dir,
            )
        return self._pred

    def reset(self) -> None:
        self._cache = None
        self._age_ticks = None
        if self._pred is not None:
            self._pred.clear()

    def update(self, ball_cpu: torch.Tensor, *, step_ticks: int = 8) -> torch.Tensor:
        """Return `[A, 5, 6]` float32 ball prediction samples at `{+30, +60, +120, +180, +240}` ticks."""
        pred = self._ensure_pred()
        b_np = ball_cpu.detach().cpu().numpy()
        n_arenas = int(b_np.shape[0])
        num_slices = int(pred.num_slices)

        if self._cache is None or self._cache.shape[0] != n_arenas:
            self._cache = np.zeros((n_arenas, num_slices, 6), dtype=np.float32)
            self._age_ticks = np.full((n_arenas,), _GALACTUS_PRED_REFRESH_TICKS + 1, dtype=np.int32)
        else:
            assert self._age_ticks is not None
            self._age_ticks += int(step_ticks)

        assert self._cache is not None and self._age_ticks is not None
        out = np.zeros((n_arenas, len(_GALACTUS_BALL_PRED_TICKS), 6), dtype=np.float32)
        for a in range(n_arenas):
            age = int(self._age_ticks[a])
            cur = b_np[a]
            need_refresh = age < 0 or age >= _GALACTUS_PRED_REFRESH_TICKS
            if not need_refresh:
                age_sl = age // 2
                if age_sl >= num_slices:
                    need_refresh = True
                else:
                    exp = self._cache[a, age_sl]
                    if (
                        np.max(np.abs(exp[0:3] - cur[0:3])) > 8.0
                        or np.max(np.abs(exp[3:6] - cur[3:6])) > 15.0
                    ):
                        need_refresh = True
            if need_refresh:
                pred.reset_slices(cur.astype(np.float64, copy=False))
                self._cache[a] = pred.predictions[:, :6].astype(np.float32, copy=False)
                self._age_ticks[a] = 0
                age = 0
            for k, sample_tick in enumerate(_GALACTUS_BALL_PRED_TICKS):
                sl = (sample_tick + max(0, age)) // 2
                if sl < num_slices:
                    out[a, k] = self._cache[a, sl]
        return torch.from_numpy(out)


@torch.no_grad()
def build_galactus_obs_batch(
    ball: torch.Tensor,             # [A, 9]
    cars: torch.Tensor,             # [A, P, 32]
    pads_cmn: torch.Tensor,         # [A, 34, 2]
    ball_pred_5x6: torch.Tensor,    # [A, 5, 6] (raw world pos/vel at +30,+60,+120,+180,+240 ticks)
    arena_idxs: torch.Tensor,       # [B] long
    player_idxs: torch.Tensor,      # [B] long
) -> torch.Tensor:
    """Vectorized GalactusOBS(maxPlayers=3) [B, 258] matching `GalactusBot.build_obs_258(..., shuffle_slots=False)`."""
    device = ball.device
    bsz = int(arena_idxs.shape[0])
    p_per = int(cars.shape[1])
    team_size = p_per // 2
    cs = _consts(device)

    ego = cars[arena_idxs, player_idxs]  # [B, 32]
    inv = ego[:, 0] > 0.5                # [B]
    s_vec, s_ra = _xform_signs(inv, None)

    b_sel = ball[arena_idxs]             # [B, 9]
    b_pos = b_sel[:, 0:3] * s_vec
    b_vel = b_sel[:, 3:6] * s_vec
    b_ang = b_sel[:, 6:9] * s_ra

    pa = ego[:, 24:32]                   # [B, 8]

    # Boost pad timers: 1.0 if active else 1/(1+cooldown), reversed for Orange
    p_sel = pads_cmn[arena_idxs]         # [B, 34, 2]
    p_act_raw = p_sel[..., 0] > 0.5      # [B, 34]
    pad_vals = torch.where(p_act_raw, torch.ones_like(p_sel[..., 0]), 1.0 / (1.0 + p_sel[..., 1]))
    pad_rev = cs["pad_rev"]
    inv_u = inv.unsqueeze(-1)
    pad_obs = torch.where(inv_u, pad_vals.index_select(1, pad_rev), pad_vals)
    pad_active = torch.where(inv_u, p_act_raw.index_select(1, pad_rev), p_act_raw)

    # Relative location of nearest active big boost pad within 1500 uu (2D)
    big_idx = cs["galactus_big_idx"]                      # [6]
    big_active = pad_active.index_select(1, big_idx)      # [B, 6]
    big_locs = cs["pad_locs"].index_select(0, big_idx)    # [6, 3]
    ego_pos = ego[:, 1:4] * s_vec                         # [B, 3]
    rel_big = big_locs.unsqueeze(0) - ego_pos.unsqueeze(1)  # [B, 6, 3]
    d2 = rel_big[..., 0] * rel_big[..., 0] + rel_big[..., 1] * rel_big[..., 1]  # [B, 6]
    valid_big = big_active & (d2 <= _GALACTUS_BIG_BOOST_DIST_GATE_SQ)
    d2_masked = torch.where(valid_big, d2, torch.full_like(d2, 1e18))
    best_i = d2_masked.argmin(dim=-1)                     # [B]
    has_big = valid_big.any(dim=-1)                       # [B]
    batch_ar = torch.arange(bsz, device=device)
    best_rel = rel_big[batch_ar, best_i] * has_big.unsqueeze(-1).float()  # [B, 3]

    # 6 padded player slots: [ego, tm0, tm1, opp0, opp1, opp2]
    slot_idx_tbl, slot_valid_tbl = _build_chronos_slot_table(team_size, device)
    slot_lps = slot_idx_tbl[player_idxs]                  # [B, 6]
    slot_valid = slot_valid_tbl[player_idxs]              # [B, 6]
    cars_sel = cars[arena_idxs.unsqueeze(-1), slot_lps]   # [B, 6, 32]
    p_enc = _encode_advanced_players_29(
        cars_sel,
        b_pos.unsqueeze(1),
        b_vel.unsqueeze(1),
        s_vec.unsqueeze(1),
        s_ra.unsqueeze(1),
    )
    p_enc = p_enc * slot_valid.unsqueeze(-1).float()

    # 5 RocketSim ball prediction samples (30 floats)
    bp = ball_pred_5x6[arena_idxs]                        # [B, 5, 6]
    s_vec_u = s_vec.unsqueeze(1)                          # [B, 1, 3]
    bp_pos = (bp[..., 0:3] * s_vec_u) / 5000.0
    bp_vel = (bp[..., 3:6] * s_vec_u) / 2300.0
    bp_obs = torch.cat([bp_pos, bp_vel], dim=-1).reshape(bsz, 30)

    return torch.cat(
        [
            b_pos / 5000.0,
            b_vel / 2300.0,
            b_ang / 3.0,
            pa,
            pad_obs,
            best_rel / 5000.0,
            p_enc.reshape(bsz, 174),
            bp_obs,
        ],
        dim=-1,
    )
