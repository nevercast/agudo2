"""Faithful RocketSim adapter for Rolv-Arild's Ripple v1.1 ONNX policy.

Preserves Ripple's exact native execution from Rolv-Arild/Ripple-RLBot@7ca4273:
  - 30 Hz decision cadence (tick_skip = 4 on 120 Hz RocketSim physics)
  - 200 ms (6-step) FIFO action queue fed into the ONNX network as `actions`
  - 5-second RocketSim ball trajectory predictions (+1s..+5s) with cache reuse
  - Internal physics timers (boost/jump/air/flip/handbrake) and team/side mirroring
  - Pinned fixed action selection mode (`deterministic`, `stochastic`, `kl`, `inverse-kl`)
    with reproducible RNG seeding (never using the adaptive multi-game bandit).
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sim_core import TERMINAL_NORMAL, build_snapshot_from_state, make_sim_group

RIPPLE_TICK_SKIP: int = 4
RIPPLE_TICKS_PER_SECOND: int = 120
RIPPLE_QUEUE_STEPS: int = 6  # 6 * 4 = 24 ticks = 200 ms
RIPPLE_BALL_STEPS: int = 5
RIPPLE_BALL_STEP_SIZE_TICKS: int = RIPPLE_TICKS_PER_SECOND // RIPPLE_TICK_SKIP  # 30 steps = 1.0 s
RIPPLE_GOAL_THRESHOLD: float = 5215.5
RIPPLE_DODGE_DEADZONE: float = 0.5
RIPPLE_INPUT_NAMES: tuple[str, ...] = ("main", "others", "ball", "actions", "boosts")

RIPPLE_BOOST_LOCATIONS: np.ndarray = np.array(
    (
        (0.0, -4240.0, 70.0),
        (-1792.0, -4184.0, 70.0),
        (1792.0, -4184.0, 70.0),
        (-3072.0, -4096.0, 73.0),
        (3072.0, -4096.0, 73.0),
        (-940.0, -3308.0, 70.0),
        (940.0, -3308.0, 70.0),
        (0.0, -2816.0, 70.0),
        (-3584.0, -2484.0, 70.0),
        (3584.0, -2484.0, 70.0),
        (-1788.0, -2300.0, 70.0),
        (1788.0, -2300.0, 70.0),
        (-2048.0, -1036.0, 70.0),
        (0.0, -1024.0, 70.0),
        (2048.0, -1036.0, 70.0),
        (-3584.0, 0.0, 73.0),
        (-1024.0, 0.0, 70.0),
        (1024.0, 0.0, 70.0),
        (3584.0, 0.0, 73.0),
        (-2048.0, 1036.0, 70.0),
        (0.0, 1024.0, 70.0),
        (2048.0, 1036.0, 70.0),
        (-1788.0, 2300.0, 70.0),
        (1788.0, 2300.0, 70.0),
        (-3584.0, 2484.0, 70.0),
        (3584.0, 2484.0, 70.0),
        (0.0, 2816.0, 70.0),
        (-940.0, 3310.0, 70.0),
        (940.0, 3308.0, 70.0),
        (-3072.0, 4096.0, 73.0),
        (3072.0, 4096.0, 73.0),
        (-1792.0, 4184.0, 70.0),
        (1792.0, 4184.0, 70.0),
        (0.0, 4240.0, 70.0),
    ),
    dtype=np.float64,
)

_INVERT_TEAM = np.array([-1, -1, 1] * 5 + [-1] + [1] * 16, dtype=np.float64)
_INVERT_SIDE = np.array([-1, 1, 1] * 2 + [1, -1, -1] + [-1, 1, 1] * 2 + [1] * 17, dtype=np.float64)
_INVERT_SIDE_RELATIVE = np.array(
    [1, -1, 1] * 2 + [-1, 1, -1] + [1, -1, 1] * 2 + [1] * 12 + [-1] + [1] * 4,
    dtype=np.float64,
)
_INVERT_SIDE_ACTIONS = np.array([1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float64)
_NORM = np.array(
    [2300] * 6 + [6] * 3 + [1] * 6 + [1, 3, 1, 1, 1, 1, 12, 24, 150, 120, 1, 1, 1, 1, 1, 1, 1],
    dtype=np.float64,
)
_BALL_PRED_TOLERANCE = np.array([1.0] * 6 + [0.1] * 3, dtype=np.float64)


class RippleActionMode(str, Enum):
    STOCHASTIC = "stochastic"
    DETERMINISTIC = "deterministic"
    KL = "kl"
    INVERSE_KL = "inverse-kl"


def make_ripple_lookup_table(
    throttle_bins: Any = (-1, 0, 0.5, 1),
    steer_bins: Any = 5,
    torque_bins: Any = 5,
    flip_bins: Any = 16,
    include_stall: bool = False,
) -> np.ndarray:
    """Exact 276-action lookup table from Rolv-Arild/Ripple-RLBot/src/act.py."""

    def parse_bin(b: Any, endpoint: bool = True) -> np.ndarray:
        if isinstance(b, int):
            return np.linspace(-1.0, 1.0, b, endpoint=endpoint)
        return np.asarray(b, dtype=np.float64)

    t_bins = parse_bin(throttle_bins)
    s_bins = parse_bin(steer_bins)
    q_bins = parse_bin(torque_bins)
    f_bins = (parse_bin(flip_bins, endpoint=False) + 1.0) * np.pi

    actions: list[list[float]] = []

    # Ground
    for throttle in t_bins:
        for steer in s_bins:
            for boost in (0, 1):
                for handbrake in (0, 1):
                    if boost == 1 and throttle != 1:
                        continue
                    actions.append([float(throttle), float(steer), 0.0, float(steer), 0.0, 0.0, float(boost), float(handbrake)])

    # Aerial
    for pitch in q_bins:
        for yaw in q_bins:
            for roll in q_bins:
                if pitch == 0.0 and roll == 0.0 and np.isclose(yaw, s_bins).any():
                    continue
                if max(abs(pitch), abs(yaw), abs(roll)) < 1.0:
                    continue
                for boost in (0, 1):
                    actions.append([float(boost), float(yaw), float(pitch), float(yaw), float(roll), 0.0, float(boost), 0.0])

    # Flips and jumps
    angles = [np.nan] + list(f_bins)
    for angle in angles:
        if np.isnan(angle):
            pitch = 0.0
            roll = 0.0
        else:
            pitch = float(np.sin(angle))
            roll = float(np.cos(angle))
            mag = max(abs(pitch), abs(roll))
            pitch /= mag
            roll /= mag
        for boost in (0, 1):
            actions.append([float(boost), 0.0, pitch, 0.0, roll, 1.0, float(boost), 1.0])

    if include_stall:
        actions.append([0.0, 0.0, 0.0, 1.0, -1.0, 1.0, 0.0, 1.0])

    arr = np.round(np.asarray(actions, dtype=np.float64), 3)
    assert arr.shape == (276, 8), f"Expected 276 Ripple actions, got {arr.shape}"
    assert len(np.unique(arr, axis=0)) == len(arr), "Duplicate actions in Ripple lookup table"
    return arr


RIPPLE_LOOKUP_TABLE: np.ndarray = make_ripple_lookup_table()


def build_ripple_m276_to_29() -> np.ndarray:
    """Exact barycentric [276, 29] projection from Ripple's 276 actions to Agudo factored8 bins.

    For every Ripple action row `u` (8 controls) and every factored8 axis `k` with sorted
    bin grid `b_0 < ... < b_{M-1}`:
      - Exact grid matches place weight 1.0 on the matching bin.
      - Intermediate values (e.g. throttle=+0.5, 16-angle flip pitch/roll) split linearly
        between adjacent bins so E[u_k] is preserved to floating-point precision.
    """
    from rl.models.heads import FACTORED_BIN_VALUES, FACTORED_OFFSETS, FACTORED_TOTAL_LOGITS

    mat = np.zeros((RIPPLE_LOOKUP_TABLE.shape[0], FACTORED_TOTAL_LOGITS), dtype=np.float32)
    for k, bins in enumerate(FACTORED_BIN_VALUES):
        grid = np.asarray(bins, dtype=np.float64)
        off = FACTORED_OFFSETS[k]
        vals = np.clip(RIPPLE_LOOKUP_TABLE[:, k], grid[0], grid[-1])
        hi = np.searchsorted(grid, vals, side="left")
        hi = np.clip(hi, 0, len(grid) - 1)
        for a in range(RIPPLE_LOOKUP_TABLE.shape[0]):
            v = float(vals[a])
            j_hi = int(hi[a])
            if j_hi == 0 or abs(v - float(grid[j_hi])) <= 1e-9:
                mat[a, off + j_hi] = 1.0
            else:
                j_lo = j_hi - 1
                w_hi = (v - float(grid[j_lo])) / (float(grid[j_hi]) - float(grid[j_lo]))
                mat[a, off + j_lo] = np.float32(1.0 - w_hi)
                mat[a, off + j_hi] = np.float32(w_hi)
    return mat


M_276_TO_29: np.ndarray = build_ripple_m276_to_29()


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float64) - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def ripple_target_probs_276(
    logits_rl: np.ndarray,
    logits_bcm: np.ndarray | None = None,
    *,
    target_mode: str = "cfg",
    cfg_alpha: float = 0.5,
    log_ratio_clip: float = 4.0,
    kl_argmax_weight: float = 0.5,
) -> np.ndarray:
    """Compute smooth 276-way target probability distribution for Soft-KL distillation.

    Modes:
      - ``"rl"``: pure Ripple RL softmax ``p_rl``.
      - ``"cfg"``: classifier-free / contrastive guidance
        ``softmax(log p_rl + cfg_alpha * clip(log p_rl - log p_bcm, -clip, +clip))``.
      - ``"kl_mix"``: ``kl_argmax_weight * one_hot(argmax_kl) + (1 - kl_argmax_weight) * p_rl``,
        guaranteeing top-1 matches Ripple's exact ``mode=kl`` argmax while keeping soft marginals.
    """
    log_p = _log_softmax(np.asarray(logits_rl, dtype=np.float64))
    if target_mode == "rl":
        return np.exp(log_p).astype(np.float32)

    if logits_bcm is None:
        raise ValueError(f"target_mode={target_mode!r} requires logits_bcm from Ripple's BCM model")
    log_b = _log_softmax(np.asarray(logits_bcm, dtype=np.float64))

    if target_mode == "cfg":
        delta = np.clip(log_p - log_b, -float(log_ratio_clip), float(log_ratio_clip))
        guided = log_p + float(cfg_alpha) * delta
        return np.exp(_log_softmax(guided)).astype(np.float32)

    if target_mode == "kl_mix":
        p_rl = np.exp(log_p)
        kl_scores = p_rl * (log_p - log_b)
        argmax_idx = np.argmax(kl_scores, axis=-1)
        one_hot = np.zeros_like(p_rl)
        if one_hot.ndim == 1:
            one_hot[int(argmax_idx)] = 1.0
        else:
            one_hot[np.arange(one_hot.shape[0]), argmax_idx] = 1.0
        w = float(np.clip(kl_argmax_weight, 0.0, 1.0))
        return (w * one_hot + (1.0 - w) * p_rl).astype(np.float32)

    raise ValueError(f"Unsupported Ripple target_mode: {target_mode!r} (expected 'rl', 'cfg', or 'kl_mix')")


def ripple_probs_276_to_29(probs_276: np.ndarray) -> np.ndarray:
    """Project 276-way Ripple probabilities to exact factored8 [..., 29] marginals."""
    return np.asarray(probs_276, dtype=np.float32) @ M_276_TO_29


def _build_ripple_pad_map(arena_pads: list[dict[str, Any]]) -> list[int]:
    rs_xy = np.array([[p["pos"][0], p["pos"][1]] for p in arena_pads], dtype=np.float64)
    mapping: list[int] = []
    for loc in RIPPLE_BOOST_LOCATIONS:
        d2 = (rs_xy[:, 0] - loc[0]) ** 2 + (rs_xy[:, 1] - loc[1]) ** 2
        mapping.append(int(np.argmin(d2)))
    return mapping


def _ball_vec9(ball: dict[str, Any]) -> np.ndarray:
    return np.array(
        [
            ball["pos"][0],
            ball["pos"][1],
            ball["pos"][2],
            ball["vel"][0],
            ball["vel"][1],
            ball["vel"][2],
            ball["ang_vel"][0],
            ball["ang_vel"][1],
            ball["ang_vel"][2],
        ],
        dtype=np.float64,
    )


class _RocketSimBallPredictor:
    """5-second RocketSim ball trajectory predictor backed by sim_core (zero extra deps)."""

    # Asymmetric demoed sentinel cars let us detect and invert SetterPool's random
    # left-right mirror / team-swap augmentation on every snapshot reset with 100% accuracy.
    _DEMO_CARS: list[dict[str, Any]] = [
        {
            "team": 0,
            "pos": (1000.0, 2000.0, 1900.0),
            "vel": (0.0, 0.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "is_on_ground": False,
            "is_demoed": True,
            "demo_respawn_timer": 100.0,
        },
        {
            "team": 1,
            "pos": (3000.0, 4000.0, 1900.0),
            "vel": (0.0, 0.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "is_on_ground": False,
            "is_demoed": True,
            "demo_respawn_timer": 100.0,
        },
    ]

    def __init__(
        self,
        *,
        tick_skip: int = RIPPLE_TICK_SKIP,
        ball_steps: int = RIPPLE_BALL_STEPS,
        collision_meshes_dir: str | Path = "assets",
    ) -> None:
        self.tick_skip = int(tick_skip)
        self.ball_steps = int(ball_steps)
        self.step_size_ticks = RIPPLE_TICKS_PER_SECOND // self.tick_skip  # 30 steps = 1.0 s
        self.num_slices = 1 + self.ball_steps * self.step_size_ticks  # 151 slices
        self.predictions = np.zeros((self.num_slices, 9), dtype=np.float64)
        self._scored = False
        self._inv_ball = np.ones(9, dtype=np.float64)
        self.resets = 0

        self._grp, self._buf = make_sim_group(
            num_arenas=1,
            team_size=1,
            base_seed=7771,
            num_threads=1,
            tick_skip=self.tick_skip,
            action_delay=0,
            no_touch_seconds=0.0,
            max_episode_seconds=0.0,
            collision_meshes_dir=collision_meshes_dir,
            pin_memory=False,
            use_direct_controls=True,
        )
        self._grp.set_setter_weights([0.0, 0.0, 1.0])
        self._buf.controls.zero_()
        self._dt = float(self.tick_skip) / float(RIPPLE_TICKS_PER_SECOND)

    def clear(self) -> None:
        self.predictions.fill(0.0)
        self._scored = False
        self._inv_ball.fill(1.0)

    def _step_one(self, prev_ball: np.ndarray) -> tuple[np.ndarray, bool]:
        if self._scored or abs(prev_ball[1]) >= RIPPLE_GOAL_THRESHOLD:
            self._scored = True
            return prev_ball.copy(), True
        self._grp.step_second_half_async()
        self._grp.sync()
        if int(self._buf.terminals[0].item()) == TERMINAL_NORMAL:
            # Ball crossed the goal threshold during this 4-tick step and SimGroup auto-reset.
            # Extrapolate one 4-tick step from prev_ball and freeze at/past goal threshold.
            b = prev_ball.copy()
            b[0:3] += b[3:6] * self._dt
            if abs(b[1]) < RIPPLE_GOAL_THRESHOLD:
                b[1] = float(np.copysign(RIPPLE_GOAL_THRESHOLD, b[1] if b[1] != 0.0 else b[4]))
            self._scored = True
            return b, True
        st = self._grp.get_arena_state(0)
        b = _ball_vec9(st["ball"]) * self._inv_ball
        if abs(b[1]) >= RIPPLE_GOAL_THRESHOLD:
            self._scored = True
            return b, True
        return b, False

    def reset_slices(self, cur_ball: np.ndarray) -> None:
        self.resets += 1
        self._scored = False
        self.predictions[0] = cur_ball
        if abs(cur_ball[1]) >= RIPPLE_GOAL_THRESHOLD:
            self._scored = True
            self.predictions[1:] = cur_ball
            return

        snap = build_snapshot_from_state(
            1,
            1,
            0,
            (float(cur_ball[0]), float(cur_ball[1]), float(cur_ball[2])),
            (float(cur_ball[3]), float(cur_ball[4]), float(cur_ball[5])),
            (float(cur_ball[6]), float(cur_ball[7]), float(cur_ball[8])),
            self._DEMO_CARS,
        )
        self._grp.push_snapshots([snap])
        self._grp.reset_all()

        # Recover exact dihedral flip applied by SetterPool (mirror_x / swap_teams) from car[0].
        st0 = self._grp.get_arena_state(0)
        c0_x, c0_y, _ = st0["cars"][0]["pos"]
        sx = 1.0 if c0_x > 0.0 else -1.0
        sy = 1.0 if c0_y > 0.0 else -1.0
        self._inv_ball = np.array([sx, sy, 1.0, sx, sy, 1.0, sy, sx, sx * sy], dtype=np.float64)

        prev = cur_ball
        for n in range(1, self.num_slices):
            b, scored = self._step_one(prev)
            if scored:
                self.predictions[n:] = b
                break
            self.predictions[n] = b
            prev = b

    def update(self, cur_ball: np.ndarray, *, elapsed_ticks: int = RIPPLE_TICK_SKIP) -> np.ndarray:
        if elapsed_ticks == self.tick_skip and (np.abs(self.predictions[1] - cur_ball) < _BALL_PRED_TOLERANCE).all():
            self.predictions[:-1] = self.predictions[1:]
            b, _ = self._step_one(self.predictions[-1])
            self.predictions[-1] = b
            self.predictions[0] = cur_ball
        else:
            self.reset_slices(cur_ball)
        return self.predictions[:: self.step_size_ticks]


class _OnnxRippleSession:
    def __init__(self, path: str | Path) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        got_inputs = tuple(x.name for x in self.session.get_inputs())
        if got_inputs != RIPPLE_INPUT_NAMES:
            raise ValueError(f"Unexpected Ripple ONNX inputs in {path}: {got_inputs}")

    def __call__(self, obs: tuple[np.ndarray, ...]) -> np.ndarray:
        feeds = {
            name: np.ascontiguousarray(arr, dtype=np.float32)
            for name, arr in zip(RIPPLE_INPUT_NAMES, obs)
        }
        return self.session.run(["logits"], feeds)[0]


class RippleBot:
    """RocketSim-native adapter for Ripple v1.1 (30 Hz, 200 ms action queue, 5s ball pred).

    Declares `native_tick_skip = 4` and `native_action_delay = 0` so a 120 Hz per-agent
    evaluator queries Ripple every 4 ticks and applies its internal 200 ms (6-step) FIFO
    action queue with zero double-delay distortion.
    """

    native_tick_skip: int = RIPPLE_TICK_SKIP
    native_action_delay: int = 0
    is_factored: bool = True  # Forces use_direct_controls=True in evaluation runners

    def __init__(
        self,
        model_path: str | Path = "third_party_bots/ripple/ripple-v1.1.onnx",
        *,
        base_path: str | Path | None = None,
        mode: str | RippleActionMode = RippleActionMode.DETERMINISTIC,
        load_base: bool = False,
        stochastic_kickoffs: bool = False,
        seed: int = 0,
        collision_meshes_dir: str | Path = "assets",
        name: str | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.mode = RippleActionMode(mode)
        self.stochastic_kickoffs = bool(stochastic_kickoffs)
        self.base_seed = int(seed)
        self.name = name or f"external_ripple_v1_1_{self.mode.value}"

        needs_base = bool(load_base) or self.mode in (RippleActionMode.KL, RippleActionMode.INVERSE_KL)
        if needs_base:
            bp = Path(base_path) if base_path is not None else self.model_path.with_name("ripple-v1.1-bcm.onnx")
            if not bp.is_file():
                raise FileNotFoundError(f"Ripple {self.mode.value} mode requires base BCM model at {bp}")
            self.base_model: _OnnxRippleSession | None = _OnnxRippleSession(bp)
        else:
            self.base_model = None

        self.model = _OnnxRippleSession(self.model_path)
        self.rng = np.random.default_rng(self.base_seed)
        self.ball_predictor = _RocketSimBallPredictor(
            tick_skip=RIPPLE_TICK_SKIP,
            ball_steps=RIPPLE_BALL_STEPS,
            collision_meshes_dir=collision_meshes_dir,
        )

        self._pad_map: list[int] | None = None
        self._initialized = False
        self._n_players = 0
        self._n_ctrl = 0
        self.action_queue = np.zeros((RIPPLE_QUEUE_STEPS, 1, 8), dtype=np.float64)
        self._last_executed = np.zeros((1, 8), dtype=np.float64)
        self.last_logits: np.ndarray | None = None
        self.last_base_logits: np.ndarray | None = None
        self.last_reset_fill: np.ndarray = np.zeros(0, dtype=bool)
        self.steps: int = 0

        # Internal RippleObs physics timers (per player in ordered_cars)
        self._boost_times = np.zeros(0, dtype=np.float64)
        self._prev_on_grounds = np.zeros(0, dtype=bool)
        self._is_jumpings = np.zeros(0, dtype=bool)
        self._has_jumpeds = np.zeros(0, dtype=bool)
        self._jump_times = np.zeros(0, dtype=np.float64)
        self._air_times = np.zeros(0, dtype=np.float64)
        self._has_double_jumpeds = np.zeros(0, dtype=bool)
        self._has_flippeds = np.zeros(0, dtype=bool)
        self._flip_times = np.zeros(0, dtype=np.float64)
        self._flip_dirs = np.zeros((0, 2), dtype=np.float64)
        # Preserve RippleObs's exact training-time dtype=bool quirk (src/obs.py:154):
        # subtracting 2*dt from False produces True (1.0) in NumPy, which Ripple trained on!
        self._handbrakes = np.zeros(0, dtype=bool)
        self._prev_prev_actions = np.zeros((0, 8), dtype=np.float64)

    def reset(self, *, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        self._initialized = False
        self._n_players = 0
        self._n_ctrl = 0
        self.last_logits = None
        self.last_base_logits = None
        self.last_reset_fill = np.zeros(0, dtype=bool)
        self.ball_predictor.clear()

    def _init_episode_state(self, arena_state: dict[str, Any], ordered_cars: list[dict[str, Any]], n_ctrl: int) -> None:
        n_players = len(ordered_cars)
        self._n_players = n_players
        self._n_ctrl = n_ctrl
        self.action_queue = np.zeros((RIPPLE_QUEUE_STEPS, n_ctrl, 8), dtype=np.float64)
        self.ball_predictor.clear()

        ball_pos = arena_state["ball"]["pos"]
        is_kickoff_start = (
            abs(float(ball_pos[0])) < 1e-3
            and abs(float(ball_pos[1])) < 1e-3
            and all(max(abs(v) for v in c["vel"]) < 10.0 for c in ordered_cars)
        )
        if is_kickoff_start:
            self.action_queue[:] = 0.0
        else:
            self.action_queue[:] = np.nan

        self._last_executed = np.nan_to_num(self.action_queue[-1], nan=0.0).copy()
        self._boost_times = np.zeros(n_players, dtype=np.float64)
        self._prev_on_grounds = np.zeros(n_players, dtype=bool)
        self._is_jumpings = np.zeros(n_players, dtype=bool)
        self._has_jumpeds = np.zeros(n_players, dtype=bool)
        self._jump_times = np.zeros(n_players, dtype=np.float64)
        self._air_times = np.zeros(n_players, dtype=np.float64)
        self._has_double_jumpeds = np.zeros(n_players, dtype=bool)
        self._has_flippeds = np.zeros(n_players, dtype=bool)
        self._flip_times = np.zeros(n_players, dtype=np.float64)
        self._flip_dirs = np.zeros((n_players, 2), dtype=np.float64)
        self._handbrakes = np.zeros(n_players, dtype=bool)
        self._prev_prev_actions = np.zeros((n_players, 8), dtype=np.float64)
        self._initialized = True

    def _update_player_timers(self, ordered_cars: list[dict[str, Any]], elapsed_ticks: int) -> None:
        ts = float(elapsed_ticks)
        for i, car in enumerate(ordered_cars):
            if i < self._n_ctrl:
                last_actions = np.nan_to_num(self.action_queue[-1, i], nan=0.0)
            else:
                last_actions = np.zeros(8, dtype=np.float64)

            # Boost timer
            if not last_actions[6] and self._boost_times[i] == 12.0:
                self._boost_times[i] = 0.0
            elif self._boost_times[i] != 0.0 or last_actions[6]:
                self._boost_times[i] = min(self._boost_times[i] + ts, 12.0)
            else:
                self._boost_times[i] = 0.0

            # Jump timer
            if self._prev_on_grounds[i] and not self._is_jumpings[i]:
                self._has_jumpeds[i] = False

            if self._is_jumpings[i]:
                self._is_jumpings[i] = self._jump_times[i] < 3.0 or (
                    bool(last_actions[5]) and self._jump_times[i] < 24.0
                )
            elif bool(last_actions[5]) and not bool(self._prev_prev_actions[i, 5]) and self._prev_on_grounds[i]:
                self._is_jumpings[i] = True
                self._jump_times[i] = 0.0

            if self._is_jumpings[i]:
                self._has_jumpeds[i] = True
                self._jump_times[i] = min(self._jump_times[i] + ts, 24.0)
            else:
                self._jump_times[i] = 0.0

            # Air time and flip time
            on_ground = bool(car["is_on_ground"])
            if on_ground:
                self._has_double_jumpeds[i] = False
                self._has_flippeds[i] = False
                self._air_times[i] = 0.0
                self._flip_times[i] = 0.0
                self._flip_dirs[i, :] = 0.0
            else:
                if self._has_jumpeds[i] and not self._is_jumpings[i]:
                    self._air_times[i] = min(self._air_times[i] + ts, 150.0)
                else:
                    self._air_times[i] = 0.0

                if (
                    self._has_jumpeds[i]
                    and bool(last_actions[5])
                    and not bool(self._prev_prev_actions[i, 5])
                    and self._air_times[i] < 150.0
                    and not self._has_double_jumpeds[i]
                    and not self._has_flippeds[i]
                ):
                    should_flip = float(np.sum(np.abs(last_actions[[2, 3, 4]]))) >= RIPPLE_DODGE_DEADZONE
                    if should_flip:
                        self._flip_times[i] = 0.0
                        self._has_flippeds[i] = True
                        flipdir = np.array([-last_actions[2], last_actions[3] + last_actions[4]], dtype=np.float64)
                        norm = float(np.linalg.norm(flipdir))
                        if norm > 0.0:
                            flipdir /= norm
                        self._flip_dirs[i] = flipdir
                    else:
                        self._has_double_jumpeds[i] = True

            if self._has_flippeds[i]:
                self._flip_times[i] = min(self._flip_times[i] + ts, 120.0)

            # Handbrake blend value (preserve exact src/obs.py:439-444 bool arithmetic!)
            if last_actions[7]:
                self._handbrakes[i] = min(bool(self._handbrakes[i]) + 5.0 * ts / RIPPLE_TICKS_PER_SECOND, 1.0) != 0.0
            else:
                # Match NumPy bool in-place -= semantics: False - delta -> True, then max(True, 0.) -> True
                hb_after_sub = (float(self._handbrakes[i]) - 2.0 * ts / RIPPLE_TICKS_PER_SECOND) != 0.0
                self._handbrakes[i] = max(float(hb_after_sub), 0.0) != 0.0

            self._prev_on_grounds[i] = on_ground

    def build_obs_batch(
        self,
        arena_state: dict[str, Any],
        controlled_indices: list[int],
        *,
        elapsed_ticks: int = RIPPLE_TICK_SKIP,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build Ripple's 5 ONNX input tensors for `controlled_indices`."""
        cars = arena_state["cars"]
        ctrl_set = set(controlled_indices)
        ordered_cars = [cars[i] for i in controlled_indices] + [
            c for idx, c in enumerate(cars) if idx not in ctrl_set
        ]
        n_ctrl = len(controlled_indices)
        n_players = len(ordered_cars)
        if (not self._initialized) or n_players != self._n_players or n_ctrl != self._n_ctrl:
            self._init_episode_state(arena_state, ordered_cars, n_ctrl)

        n_slots = max(6, n_players)
        players = np.zeros((n_ctrl, n_slots, 32), dtype=np.float64)
        balls = np.zeros((n_ctrl, 1 + RIPPLE_BALL_STEPS, 9), dtype=np.float64)
        actions = np.zeros((n_ctrl, RIPPLE_QUEUE_STEPS, 8), dtype=np.float64)
        boosts = np.zeros((n_ctrl, 34, 5), dtype=np.float64)

        cur_ball = _ball_vec9(arena_state["ball"])
        ball_slices = self.ball_predictor.update(cur_ball, elapsed_ticks=elapsed_ticks)
        self._update_player_timers(ordered_cars, elapsed_ticks)
        balls[:] = ball_slices

        is_kickoff = abs(float(cur_ball[0])) < 1e-3 and abs(float(cur_ball[1])) < 1e-3

        for i, car in enumerate(ordered_cars):
            players[:, i, 0:3] = car["pos"]
            players[:, i, 3:6] = car["vel"]
            players[:, i, 6:9] = car["ang_vel"]
            players[:, i, 9:12] = car["forward"]
            players[:, i, 12:15] = car["up"]
            players[:, i, 15] = 2.0 * float(car["team"]) - 1.0
            players[:, i, 16] = float(car["demo_respawn_timer"]) if car["is_demoed"] else 0.0
            players[:, i, 17] = 1.0 if car["is_on_ground"] else 0.0
            players[:, i, 18] = 0.0 if car["has_jumped"] else 1.0
            players[:, i, 19] = 1.0 if car["has_flip_or_jump"] else 0.0
            players[:, i, 20] = min(float(car["boost"]) / 100.0, 2.0)
            players[:, i, 21] = self._boost_times[i]
            players[:, i, 22] = self._jump_times[i]
            players[:, i, 23] = self._air_times[i]
            players[:, i, 24] = self._flip_times[i]
            players[:, i, 25] = self._handbrakes[i]
            players[:, i, 26:28] = self._flip_dirs[i]
            is_reset = bool(np.isnan(self.action_queue[:, i, :]).any()) if i < n_ctrl else False
            players[:, i, 28] = 1.0 if is_reset else 0.0
            players[:, i, 29] = 1.0 if is_kickoff else 0.0
            if (not is_reset) and i < n_ctrl:
                actions[i] = self.action_queue[:, i, :]

        pads = arena_state["boost_pads"]
        if self._pad_map is None:
            self._pad_map = _build_ripple_pad_map(pads)
        boosts[:, :, :3] = RIPPLE_BOOST_LOCATIONS
        boosts[:, :, 3] = 0.12 + 0.88 * (RIPPLE_BOOST_LOCATIONS[:, 2] > 72.0)
        pad_timers = np.array(
            [0.0 if pads[self._pad_map[k]]["is_active"] else float(pads[self._pad_map[k]]["cooldown"]) for k in range(34)],
            dtype=np.float64,
        )
        boosts[:, :, 4] = np.clip(pad_timers, 0.0, 10.0) / 10.0

        # Convert each controlled car's view to ego-relative, blue-side, right-side (x >= 0) canonical frame
        for i in range(n_ctrl):
            car = ordered_cars[i]
            rot = np.column_stack((car["forward"], car["right"], car["up"])).astype(np.float64)

            if i != 0:
                players[i, [0, i]] = players[i, [i, 0]]

            players[i, 1:, 0:6] -= players[i, 0, 0:6]
            players[i, 1:, 0:15] = (players[i, 1:, 0:15].reshape(-1, 3) @ rot).reshape(-1, 15)

            balls[i, :, 0:6] -= players[i, 0, 0:6]
            balls[i, :, 0:9] = (balls[i, :, 0:9].reshape(-1, 3) @ rot).reshape(-1, 9)

            boosts[i, :, 0:3] -= players[i, 0, 0:3]
            boosts[i, :, 0:3] = boosts[i, :, 0:3] @ rot

            if int(car["team"]) == 1:
                players[i, 0] *= _INVERT_TEAM
                players[i, 1:, 15:] *= _INVERT_TEAM[15:]
                players[i, 0, 31] = 1.0

            if players[i, 0, 0] < 0.0:
                balls[i] *= _INVERT_SIDE_RELATIVE[:9]
                players[i, 0] *= _INVERT_SIDE
                players[i, 1:, :] *= _INVERT_SIDE_RELATIVE
                boosts[i, :, :3] *= _INVERT_SIDE_RELATIVE[:3]
                actions[i] *= _INVERT_SIDE_ACTIONS
                players[i, 0, 29] *= -1.0
                players[i, 0, 30] = 1.0

        balls[..., :9] /= _NORM[:9]
        players /= _NORM
        boosts[..., :3] /= _NORM[:3]

        main_players = np.ascontiguousarray(players[:, 0], dtype=np.float32)
        other_players = np.ascontiguousarray(players[:, 1:, :21], dtype=np.float32)
        balls_f32 = np.ascontiguousarray(balls, dtype=np.float32)
        actions_f32 = np.ascontiguousarray(actions, dtype=np.float32)
        boosts_f32 = np.ascontiguousarray(boosts, dtype=np.float32)
        return main_players, other_players, balls_f32, actions_f32, boosts_f32

    def _select_action_indices(self, obs: tuple[np.ndarray, ...], *, force_stochastic: bool) -> np.ndarray:
        logits = self.model(obs)
        self.last_logits = logits.copy()
        base_logits = self.base_model(obs) if self.base_model is not None else None
        self.last_base_logits = base_logits.copy() if base_logits is not None else None
        mode = RippleActionMode.STOCHASTIC if force_stochastic else self.mode
        if mode == RippleActionMode.DETERMINISTIC:
            return logits.argmax(axis=-1)
        log_policy = _log_softmax(logits)
        if mode == RippleActionMode.STOCHASTIC:
            cdf = np.cumsum(np.exp(log_policy), axis=-1)
            u = self.rng.random((len(logits), 1))
            return np.minimum((u >= cdf).sum(axis=-1), logits.shape[-1] - 1)
        assert base_logits is not None
        log_base = _log_softmax(base_logits)
        weight = log_policy if mode == RippleActionMode.KL else log_base
        return (np.exp(weight) * (log_policy - log_base)).argmax(axis=-1)

    def predict_logits(
        self,
        arena_state: dict[str, Any],
        controlled_indices: list[int],
        *,
        elapsed_ticks: int = RIPPLE_TICK_SKIP,
        override_action_queue: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Run Ripple's obs builder + ONNX networks with an optional explicit 6-step action queue.

        Used for offline DAgger shadow-labeling of student trajectories: ``override_action_queue``
        has shape ``(6, n_ctrl, 8)`` where ``[-1]`` executes at ``[t..t+3]`` and ``[0]`` executes
        at ``[t+20..t+23]``. Returns ``(logits_rl, logits_bcm)`` targeting ticks ``[t+24..t+27]``.
        """
        cars = arena_state["cars"]
        ctrl_set = set(controlled_indices)
        ordered_cars = [cars[i] for i in controlled_indices] + [
            c for idx, c in enumerate(cars) if idx not in ctrl_set
        ]
        n_ctrl = len(controlled_indices)
        n_players = len(ordered_cars)
        if (not self._initialized) or n_players != self._n_players or n_ctrl != self._n_ctrl:
            self._init_episode_state(arena_state, ordered_cars, n_ctrl)

        if override_action_queue is not None:
            q = np.asarray(override_action_queue, dtype=np.float64)
            if q.shape != (RIPPLE_QUEUE_STEPS, n_ctrl, 8):
                raise ValueError(f"override_action_queue shape {q.shape} != {(RIPPLE_QUEUE_STEPS, n_ctrl, 8)}")
            self.action_queue[:, :n_ctrl, :] = q

        obs = self.build_obs_batch(arena_state, controlled_indices, elapsed_ticks=elapsed_ticks)
        self._prev_prev_actions[:n_ctrl] = self._last_executed
        self._last_executed = np.nan_to_num(self.action_queue[-1, :n_ctrl, :], nan=0.0).copy()

        logits = self.model(obs)
        base_logits = self.base_model(obs) if self.base_model is not None else None
        self.last_logits = logits.copy()
        self.last_base_logits = base_logits.copy() if base_logits is not None else None
        self.steps += 1
        return logits, base_logits

    def _push_and_pop_queue(self, chosen_indices: np.ndarray) -> np.ndarray:
        new_actions = RIPPLE_LOOKUP_TABLE[chosen_indices]  # (n_ctrl, 8)
        n_ctrl = new_actions.shape[0]
        invalid = np.isnan(self.action_queue[:, :n_ctrl, :])
        reset_fill = invalid.any(axis=(0, 2))
        self.last_reset_fill = reset_fill.copy()
        if reset_fill.any():
            for i in np.where(reset_fill)[0]:
                self.action_queue[:, i, :] = new_actions[i]
        next_actions = self.action_queue[-1, :n_ctrl, :].copy()
        self.action_queue[1:, :n_ctrl, :] = self.action_queue[:-1, :n_ctrl, :]
        self.action_queue[0, :n_ctrl, :] = new_actions
        return next_actions

    def act_team_controls(
        self,
        arena_state: dict[str, Any],
        controlled_indices: list[int],
        *,
        elapsed_ticks: int = RIPPLE_TICK_SKIP,
    ) -> np.ndarray:
        """Advance Ripple's 30 Hz obs + 200 ms action queue for one or more teammates.

        Returns float32 controls of shape (len(controlled_indices), 8).
        """
        obs = self.build_obs_batch(arena_state, controlled_indices, elapsed_ticks=elapsed_ticks)
        self._prev_prev_actions[: len(controlled_indices)] = self._last_executed
        ball_pos = arena_state["ball"]["pos"]
        force_stoch = self.stochastic_kickoffs and abs(float(ball_pos[0])) < 1e-3 and abs(float(ball_pos[1])) < 1e-3
        chosen = self._select_action_indices(obs, force_stochastic=force_stoch)
        executed = self._push_and_pop_queue(chosen)
        self._last_executed = executed.copy()
        self.steps += 1
        return executed.astype(np.float32, copy=False)

    def act_controls(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> np.ndarray:
        """EvalPolicy-compatible single-car interface returning float32[8] controls."""
        del entity_obs, entity_mask, action_mask
        return self.act_team_controls(arena_state, [int(player_idx)])[0]

    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        from rl.eval.bots import _controls8_to_action90_idx

        ctrl8 = self.act_controls(arena_state, player_idx, entity_obs, entity_mask, action_mask)
        car = arena_state["cars"][player_idx]
        return _controls8_to_action90_idx(
            ctrl8,
            is_on_ground=bool(car["is_on_ground"]),
            action_mask=action_mask,
        )
