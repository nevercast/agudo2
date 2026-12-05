"""Competition-ready ActorGameState abstraction and RLBot v5 observation/mask adapter.

Provides a unified `ActorGameState` interface consumed by `build_entity_obs_from_actor_state`
and `build_action_mask_from_actor_state` matching `sim_core/src/obs_entity.cpp` and
`sim_core/src/action_90v2.cpp` bit-for-bit, fronted by two adapters:

  1. `RocketSimStateAdapter`: lossless extraction from `sim_core.ArenaSnapshot` / `SimGroup`.
  2. `RLBotV5StateAdapter`: consumes strictly RLBot v5 `flat.GamePacket` (+ `FieldInfo`)
     and ego's 120 Hz sent `ControllerState` history, replicating RocketSim's internal
     Slot-7 ego mechanics timers (`jumpTime`, `flipTime`, `airTimeSinceJump`,
     `handbrakeVal`, `isAutoFlipping`) and ground/air/flip/demo/pad state transitions
     including multi-tick packet drops and kickoff/goal/respawn resets.
"""
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Sequence

import numpy as np

ENTITY_COUNT: int = 42
ENTITY_DIM: int = 26
NUM_BOOST_PADS: int = 34
MAX_CARS: int = 6
NUM_ACTIONS: int = 90

SLOT_EGO: int = 0
SLOT_BALL: int = 1
SLOT_TEAMMATES_START: int = 2
MAX_TEAMMATES: int = 2
SLOT_OPPONENTS_START: int = 4
MAX_OPPONENTS: int = 3
SLOT_CONTEXT: int = 7
SLOT_PADS_START: int = 8

TICK_RATE: float = 120.0
_F32_TICK_TIME = np.float32(1.0 / 120.0)
_F32_ZERO = np.float32(0.0)
_F32_ONE = np.float32(1.0)
_F32_JUMP_MIN_TIME = np.float32(0.025)
_F32_JUMP_RESET_TIME_PAD = np.float32(1.0 / 40.0)
_F32_JUMP_RESET_LIMIT = np.float32(_F32_JUMP_MIN_TIME + _F32_JUMP_RESET_TIME_PAD)
_F32_JUMP_MAX_TIME = np.float32(0.2)
_F32_DOUBLEJUMP_MAX_DELAY = np.float32(1.25)
_F32_FLIP_TORQUE_TIME = np.float32(0.65)
_F32_POWERSLIDE_RISE_RATE = np.float32(5.0)
_F32_POWERSLIDE_FALL_RATE = np.float32(2.0)
_F32_DODGE_DEADZONE = np.float32(0.5)
_F32_CAR_AUTOFLIP_TIME = np.float32(0.4)
_F32_CAR_AUTOFLIP_ROLL_THRESH = np.float32(2.8)
_F32_CAR_AUTOFLIP_NORMZ_THRESH = np.float32(math.sqrt(0.5))
_F32_PI = np.float32(math.pi)

BOOST_PAD_COOLDOWN_BIG: float = 10.0
BOOST_PAD_COOLDOWN_SMALL: float = 4.0

# Observation normalization constants matching sim_core/src/obs_entity.cpp
_INV_SIDE_WALL_X = np.float32(1.0 / 4096.0)
_INV_BACK_WALL_Y = np.float32(1.0 / 5120.0)
_INV_CEILING_Z = np.float32(1.0 / 2044.0)
_INV_CAR_MAX_SPEED = np.float32(1.0 / 2300.0)
_INV_BALL_MAX_SPEED = np.float32(1.0 / 6000.0)
_INV_CAR_MAX_ANG_VEL = np.float32(1.0 / 5.5)
_INV_BALL_MAX_ANG_VEL = np.float32(1.0 / 6.0)
_INV_FIELD_DIAG = np.float32(1.0 / 10240.0)
_BACK_WALL_Y = np.float32(5120.0)
_GOAL_CENTER_Z = np.float32(642.775 * 0.5)
_INV_JUMP_MAX_TIME = np.float32(1.0 / 0.2)
_INV_FLIP_TORQUE_TIME = np.float32(1.0 / 0.65)
_INV_AIR_TIME_NORM = np.float32(1.0 / 1.5)
_INV_DEMO_RESPAWN = np.float32(1.0 / 3.0)
_EPS_BALL_DIST = np.float32(1e-3)

# Exact RLConst::BoostPads Soccar positions: 6 big pads [0..5], then 28 small pads [6..33].
SOCCAR_BOOST_PADS_POS: np.ndarray = np.array(
    [
        # Big pads (6)
        [-3584.0, 0.0, 73.0],
        [3584.0, 0.0, 73.0],
        [-3072.0, 4096.0, 73.0],
        [3072.0, 4096.0, 73.0],
        [-3072.0, -4096.0, 73.0],
        [3072.0, -4096.0, 73.0],
        # Small pads (28)
        [0.0, -4240.0, 70.0],
        [-1792.0, -4184.0, 70.0],
        [1792.0, -4184.0, 70.0],
        [-940.0, -3308.0, 70.0],
        [940.0, -3308.0, 70.0],
        [0.0, -2816.0, 70.0],
        [-3584.0, -2484.0, 70.0],
        [3584.0, -2484.0, 70.0],
        [-1788.0, -2300.0, 70.0],
        [1788.0, -2300.0, 70.0],
        [-2048.0, -1036.0, 70.0],
        [0.0, -1024.0, 70.0],
        [2048.0, -1036.0, 70.0],
        [-1024.0, 0.0, 70.0],
        [1024.0, 0.0, 70.0],
        [-2048.0, 1036.0, 70.0],
        [0.0, 1024.0, 70.0],
        [2048.0, 1036.0, 70.0],
        [-1788.0, 2300.0, 70.0],
        [1788.0, 2300.0, 70.0],
        [-3584.0, 2484.0, 70.0],
        [3584.0, 2484.0, 70.0],
        [0.0, 2816.0, 70.0],
        [-940.0, 3308.0, 70.0],
        [940.0, 3308.0, 70.0],
        [-1792.0, 4184.0, 70.0],
        [1792.0, 4184.0, 70.0],
        [0.0, 4240.0, 70.0],
    ],
    dtype=np.float32,
)
SOCCAR_BOOST_PADS_IS_BIG: tuple[bool, ...] = tuple(i < 6 for i in range(NUM_BOOST_PADS))


def _compute_pad_swap_teams() -> tuple[int, ...]:
    swap: list[int] = []
    for i in range(NUM_BOOST_PADS):
        tx = -float(SOCCAR_BOOST_PADS_POS[i, 0])
        ty = -float(SOCCAR_BOOST_PADS_POS[i, 1])
        is_big = SOCCAR_BOOST_PADS_IS_BIG[i]
        best_j = -1
        best_d2 = float("inf")
        for j in range(NUM_BOOST_PADS):
            if SOCCAR_BOOST_PADS_IS_BIG[j] != is_big:
                continue
            dx = float(SOCCAR_BOOST_PADS_POS[j, 0]) - tx
            dy = float(SOCCAR_BOOST_PADS_POS[j, 1]) - ty
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_j = j
        assert best_j >= 0 and best_d2 <= 25.0
        swap.append(best_j)
    return tuple(swap)


SOCCAR_PAD_SWAP_TEAMS: tuple[int, ...] = _compute_pad_swap_teams()
# RLBot orders boost pads by (y, x): rlbot_idx -> canon_idx, and inverse canon_idx -> rlbot_idx.
RLBOT_TO_CANON_PAD_ORDER: tuple[int, ...] = tuple(
    sorted(
        range(NUM_BOOST_PADS),
        key=lambda k: (float(SOCCAR_BOOST_PADS_POS[k, 1]), float(SOCCAR_BOOST_PADS_POS[k, 0])),
    )
)
CANON_TO_RLBOT_PAD_ORDER: tuple[int, ...] = tuple(
    idx for idx, _ in sorted(enumerate(RLBOT_TO_CANON_PAD_ORDER), key=lambda pair: pair[1])
)


def _init_action90_masks() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ground_mask = np.zeros(NUM_ACTIONS, dtype=np.bool_)
    air_mask = np.zeros(NUM_ACTIONS, dtype=np.bool_)
    jump_mask = np.zeros(NUM_ACTIONS, dtype=np.bool_)
    boost_mask = np.zeros(NUM_ACTIONS, dtype=np.bool_)

    rows: list[tuple[float, float, float, float, float, float, float, float]] = []
    for throttle in (-1.0, 0.0, 1.0):
        for steer in (-1.0, 0.0, 1.0):
            for boost in (0.0, 1.0):
                for hb in (0.0, 1.0):
                    if boost == 1.0 and throttle != 1.0:
                        continue
                    rows.append((throttle, steer, 0.0, steer, 0.0, 0.0, boost, hb))
    num_ground = len(rows)
    for pitch in (-1.0, 0.0, 1.0):
        for yaw in (-1.0, 0.0, 1.0):
            for roll in (-1.0, 0.0, 1.0):
                for jump in (0.0, 1.0):
                    for boost in (0.0, 1.0):
                        if jump == 1.0 and yaw != 0.0:
                            continue
                        if pitch == 0.0 and roll == 0.0 and jump == 0.0:
                            continue
                        hb = (
                            1.0
                            if (jump == 1.0 and (pitch != 0.0 or yaw != 0.0 or roll != 0.0))
                            else 0.0
                        )
                        rows.append((boost, yaw, pitch, yaw, roll, jump, boost, hb))
    assert len(rows) == NUM_ACTIONS
    for i, (throttle, _steer, _pitch, _yaw, _roll, jump, boost, hb) in enumerate(rows):
        jump_mask[i] = jump != 0.0
        boost_mask[i] = boost != 0.0
        ground_mask[i] = i < num_ground
        if i >= num_ground:
            air_mask[i] = jump == 0.0
        else:
            air_mask[i] = (throttle == boost) and (hb == 0.0)
    return ground_mask, air_mask, jump_mask, boost_mask


_ACTION90_GROUND_MASK, _ACTION90_AIR_MASK, _ACTION90_JUMP_MASK, _ACTION90_BOOST_MASK = (
    _init_action90_masks()
)


# ---------------------------------------------------------------------------
# RLBot v5 FlatBuffers-Compatible Enums & Lightweight Duck-Typed Containers
# ---------------------------------------------------------------------------
class RLBotAirState(IntEnum):
    OnGround = 0
    Jumping = 1
    DoubleJumping = 2
    Dodging = 3
    InAir = 4


class RLBotMatchPhase(IntEnum):
    Inactive = 0
    Countdown = 1
    Kickoff = 2
    Active = 3
    GoalScored = 4
    Replay = 5
    Paused = 6
    Ended = 7


@dataclass(slots=True)
class RLBotVector3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass(slots=True)
class RLBotVector2:
    x: float = 0.0
    y: float = 0.0


@dataclass(slots=True)
class RLBotRotator:
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0


@dataclass(slots=True)
class RLBotPhysics:
    location: RLBotVector3
    rotation: RLBotRotator
    velocity: RLBotVector3
    angular_velocity: RLBotVector3


@dataclass(slots=True)
class RLBotControllerState:
    throttle: float = 0.0
    steer: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    jump: bool = False
    boost: bool = False
    handbrake: bool = False
    use_item: bool = False


@dataclass(slots=True)
class RLBotPlayerInfo:
    physics: RLBotPhysics
    boost: float
    team: int
    air_state: int
    dodge_timeout: float
    dodge_dir: RLBotVector2
    demolished_timeout: float
    is_supersonic: bool
    last_input: RLBotControllerState
    player_index: int = 0
    spawn_id: int = 0


@dataclass(slots=True)
class RLBotBallInfo:
    physics: RLBotPhysics


@dataclass(slots=True)
class RLBotBoostPadState:
    is_active: bool = True
    timer: float = 0.0


@dataclass(slots=True)
class RLBotBoostPadInfo:
    location: RLBotVector3
    is_full_boost: bool


@dataclass(slots=True)
class RLBotFieldInfo:
    boost_pads: list[RLBotBoostPadInfo]


@dataclass(slots=True)
class RLBotMatchInfo:
    seconds_elapsed: float = 0.0
    game_time_remaining: float = 300.0
    is_overtime: bool = False
    is_unlimited_time: bool = False
    match_phase: int = RLBotMatchPhase.Active
    world_gravity_z: float = -650.0
    game_speed: float = 1.0
    frame_num: int = 0


@dataclass(slots=True)
class RLBotGamePacket:
    players: list[RLBotPlayerInfo]
    boost_pads: list[RLBotBoostPadState]
    balls: list[RLBotBallInfo]
    match_info: RLBotMatchInfo | None = None


def default_rlbot_field_info() -> RLBotFieldInfo:
    """Return canonical Soccar FieldInfo with boost pads ordered by (y, x) like RLBot v5."""
    pads = [
        RLBotBoostPadInfo(
            location=RLBotVector3(
                float(SOCCAR_BOOST_PADS_POS[c_idx, 0]),
                float(SOCCAR_BOOST_PADS_POS[c_idx, 1]),
                float(SOCCAR_BOOST_PADS_POS[c_idx, 2]),
            ),
            is_full_boost=SOCCAR_BOOST_PADS_IS_BIG[c_idx],
        )
        for c_idx in RLBOT_TO_CANON_PAD_ORDER
    ]
    return RLBotFieldInfo(boost_pads=pads)


# ---------------------------------------------------------------------------
# Orientation & Controls Helpers
# ---------------------------------------------------------------------------
Vec3f = tuple[float, float, float]


def rotator_to_rotmat(pitch: float, yaw: float, roll: float) -> tuple[Vec3f, Vec3f, Vec3f]:
    """Convert RLBot / UE3 Rotator (pitch, yaw, roll in radians) to (forward, right, up).

    Matches `RocketSim::Angle(yaw, pitch, roll).ToRotMat()` (`btMatrix3x3::setEulerYPR`).
    """
    cp = math.cos(pitch)
    sp = math.sin(pitch)
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    cr = math.cos(roll)
    sr = math.sin(roll)

    forward = (cp * cy, cp * sy, sp)
    right = (
        sp * sr * cy - cr * sy,
        sp * sr * sy + cr * cy,
        -cp * sr,
    )
    up = (
        -sp * cr * cy - sr * sy,
        -sp * cr * sy + sr * cy,
        cp * cr,
    )
    return forward, right, up


def rotmat_to_euler(forward: Vec3f, right: Vec3f, up: Vec3f) -> tuple[float, float, float]:
    """Convert (forward, right, up) basis vectors to UE3 / RocketSim (pitch, yaw, roll) radians."""
    fz = max(-1.0, min(1.0, float(forward[2])))
    pitch = math.asin(fz)
    if math.hypot(float(forward[0]), float(forward[1])) < 1e-7:
        yaw = 0.0
        if fz > 0.0:
            roll = math.atan2(float(right[0]), float(right[1]))
        else:
            roll = math.atan2(-float(right[0]), float(right[1]))
    else:
        yaw = math.atan2(float(forward[1]), float(forward[0]))
        roll = math.atan2(-float(right[2]), float(up[2]))
    return pitch, yaw, roll


def build_rlbot_pad_index_map(field_info_pads: Sequence[Any]) -> tuple[int, ...]:
    """Map canonical RocketSim Soccar pad index [0..33] -> RLBot FieldInfo pad index."""
    if len(field_info_pads) != NUM_BOOST_PADS:
        raise ValueError(
            f"Expected {NUM_BOOST_PADS} boost pads in FieldInfo, got {len(field_info_pads)}"
        )
    coords: list[tuple[float, float, bool | None]] = []
    for pad in field_info_pads:
        loc = getattr(pad, "location", None)
        if loc is not None:
            px, py = float(loc.x), float(loc.y)
        else:
            pos = pad["location"] if isinstance(pad, dict) else pad
            px, py = float(pos[0]), float(pos[1])
        is_big = getattr(pad, "is_full_boost", None)
        if is_big is None and isinstance(pad, dict):
            is_big = pad.get("is_full_boost")
        coords.append((px, py, None if is_big is None else bool(is_big)))

    mapping: list[int] = []
    used: set[int] = set()
    for c_idx in range(NUM_BOOST_PADS):
        cx = float(SOCCAR_BOOST_PADS_POS[c_idx, 0])
        cy = float(SOCCAR_BOOST_PADS_POS[c_idx, 1])
        c_big = SOCCAR_BOOST_PADS_IS_BIG[c_idx]
        best_j = -1
        best_d2 = float("inf")
        for j, (px, py, p_big) in enumerate(coords):
            if j in used:
                continue
            if p_big is not None and p_big != c_big:
                continue
            d2 = (px - cx) ** 2 + (py - cy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_j = j
        if best_j < 0 or best_d2 > 2500.0:
            raise ValueError(
                f"Failed to match boost pad {c_idx} at ({cx}, {cy}): best_d2={best_d2}"
            )
        used.add(best_j)
        mapping.append(best_j)
    return tuple(mapping)


# ---------------------------------------------------------------------------
# Canonical ActorGameState Contract
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ActorControlsState:
    throttle: float = 0.0
    steer: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    jump: bool = False
    boost: bool = False
    handbrake: bool = False


@dataclass(frozen=True, slots=True)
class ActorCarState:
    team: int
    pos: Vec3f
    vel: Vec3f
    ang_vel: Vec3f
    forward: Vec3f
    right: Vec3f
    up: Vec3f
    boost: float
    is_on_ground: bool
    has_jumped: bool
    has_double_jumped: bool
    has_flipped: bool
    is_jumping: bool
    is_flipping: bool
    is_auto_flipping: bool
    is_supersonic: bool
    is_demoed: bool
    demo_respawn_timer: float
    jump_time: float
    flip_time: float
    air_time_since_jump: float
    handbrake_val: float
    last_controls: ActorControlsState
    auto_flip_eligible: bool = False

    @property
    def has_flip_or_jump(self) -> bool:
        """Matches RocketSim `CarState::HasFlipOrJump()` exactly."""
        return self.is_on_ground or (
            (not self.has_flipped)
            and (not self.has_double_jumped)
            and (self.air_time_since_jump < float(_F32_DOUBLEJUMP_MAX_DELAY))
        )


@dataclass(frozen=True, slots=True)
class ActorBallState:
    pos: Vec3f
    vel: Vec3f
    ang_vel: Vec3f


@dataclass(frozen=True, slots=True)
class ActorBoostPadState:
    is_active: bool
    cooldown: float
    is_big: bool
    pos: Vec3f


@dataclass(frozen=True, slots=True)
class ActorGameState:
    ball: ActorBallState
    cars: tuple[ActorCarState, ...]
    boost_pads: tuple[ActorBoostPadState, ...]
    tick_count: int = 0


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _normalize_controls(ctrl: Any) -> ActorControlsState:
    if ctrl is None:
        return ActorControlsState()
    if isinstance(ctrl, ActorControlsState):
        return ctrl
    if hasattr(ctrl, "throttle"):
        return ActorControlsState(
            throttle=_clamp(float(ctrl.throttle), -1.0, 1.0),
            steer=_clamp(float(ctrl.steer), -1.0, 1.0),
            pitch=_clamp(float(ctrl.pitch), -1.0, 1.0),
            yaw=_clamp(float(ctrl.yaw), -1.0, 1.0),
            roll=_clamp(float(ctrl.roll), -1.0, 1.0),
            jump=bool(ctrl.jump),
            boost=bool(ctrl.boost),
            handbrake=bool(ctrl.handbrake),
        )
    if isinstance(ctrl, dict):
        return ActorControlsState(
            throttle=_clamp(float(ctrl.get("throttle", 0.0)), -1.0, 1.0),
            steer=_clamp(float(ctrl.get("steer", 0.0)), -1.0, 1.0),
            pitch=_clamp(float(ctrl.get("pitch", 0.0)), -1.0, 1.0),
            yaw=_clamp(float(ctrl.get("yaw", 0.0)), -1.0, 1.0),
            roll=_clamp(float(ctrl.get("roll", 0.0)), -1.0, 1.0),
            jump=bool(ctrl.get("jump", False)),
            boost=bool(ctrl.get("boost", False)),
            handbrake=bool(ctrl.get("handbrake", False)),
        )
    arr = np.asarray(ctrl, dtype=np.float32).reshape(8)
    return ActorControlsState(
        throttle=_clamp(float(arr[0]), -1.0, 1.0),
        steer=_clamp(float(arr[1]), -1.0, 1.0),
        pitch=_clamp(float(arr[2]), -1.0, 1.0),
        yaw=_clamp(float(arr[3]), -1.0, 1.0),
        roll=_clamp(float(arr[4]), -1.0, 1.0),
        jump=float(arr[5]) > 0.5,
        boost=float(arr[6]) > 0.5,
        handbrake=float(arr[7]) > 0.5,
    )


def _is_single_control(obj: Any) -> bool:
    if obj is None or isinstance(obj, (ActorControlsState, dict)) or hasattr(obj, "throttle"):
        return True
    if isinstance(obj, np.ndarray):
        return obj.ndim == 1 and obj.shape[0] == 8
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        return len(obj) == 8 and isinstance(obj[0], (int, float, np.integer, np.floating))
    return False


# ---------------------------------------------------------------------------
# Pure-Python Observation & Action-Mask Builders (Bit-for-Bit sim_core Parity)
# ---------------------------------------------------------------------------
def _canon_vec3(v: Vec3f, flip_xy: bool) -> tuple[np.float32, np.float32, np.float32]:
    vx = np.float32(-v[0] if flip_xy else v[0])
    vy = np.float32(-v[1] if flip_xy else v[1])
    vz = np.float32(v[2])
    return vx, vy, vz


def _sub3(
    a: tuple[np.float32, np.float32, np.float32],
    b: tuple[np.float32, np.float32, np.float32],
) -> tuple[np.float32, np.float32, np.float32]:
    return np.float32(a[0] - b[0]), np.float32(a[1] - b[1]), np.float32(a[2] - b[2])


def _dot3(
    a: tuple[np.float32, np.float32, np.float32],
    b: tuple[np.float32, np.float32, np.float32],
) -> np.float32:
    return np.float32(
        np.float32(a[0] * b[0]) + np.float32(a[1] * b[1]) + np.float32(a[2] * b[2])
    )


def _len3(v: tuple[np.float32, np.float32, np.float32]) -> np.float32:
    return np.float32(np.sqrt(_dot3(v, v)))


def _to_ego_local(
    v: tuple[np.float32, np.float32, np.float32],
    ego_fwd: tuple[np.float32, np.float32, np.float32],
    ego_right: tuple[np.float32, np.float32, np.float32],
    ego_up: tuple[np.float32, np.float32, np.float32],
) -> tuple[np.float32, np.float32, np.float32]:
    return _dot3(v, ego_fwd), _dot3(v, ego_right), _dot3(v, ego_up)


def _write_car_token(
    dst: np.ndarray,
    car: ActorCarState,
    ego_pos: tuple[np.float32, np.float32, np.float32],
    ego_fwd: tuple[np.float32, np.float32, np.float32],
    ego_right: tuple[np.float32, np.float32, np.float32],
    ego_up: tuple[np.float32, np.float32, np.float32],
    *,
    is_ego: bool,
    flip_xy: bool,
) -> None:
    pos = _canon_vec3(car.pos, flip_xy)
    rel = _sub3(pos, ego_pos)
    vel = _canon_vec3(car.vel, flip_xy)
    fwd = _canon_vec3(car.forward, flip_xy)
    up = _canon_vec3(car.up, flip_xy)
    ang = _canon_vec3(car.ang_vel, flip_xy)

    dst[0] = pos[0] * _INV_SIDE_WALL_X
    dst[1] = pos[1] * _INV_BACK_WALL_Y
    dst[2] = pos[2] * _INV_CEILING_Z

    if is_ego:
        v_loc = _to_ego_local(vel, ego_fwd, ego_right, ego_up)
        dst[3] = v_loc[0] * _INV_CAR_MAX_SPEED
        dst[4] = v_loc[1] * _INV_CAR_MAX_SPEED
        dst[5] = v_loc[2] * _INV_CAR_MAX_SPEED
    else:
        rel_loc = _to_ego_local(rel, ego_fwd, ego_right, ego_up)
        dst[3] = rel_loc[0] * _INV_SIDE_WALL_X
        dst[4] = rel_loc[1] * _INV_SIDE_WALL_X
        dst[5] = rel_loc[2] * _INV_CEILING_Z

    dst[6] = vel[0] * _INV_CAR_MAX_SPEED
    dst[7] = vel[1] * _INV_CAR_MAX_SPEED
    dst[8] = vel[2] * _INV_CAR_MAX_SPEED

    dst[9] = fwd[0]
    dst[10] = fwd[1]
    dst[11] = fwd[2]

    dst[12] = up[0]
    dst[13] = up[1]
    dst[14] = up[2]

    dst[15] = ang[0] * _INV_CAR_MAX_ANG_VEL
    dst[16] = ang[1] * _INV_CAR_MAX_ANG_VEL
    dst[17] = ang[2] * _INV_CAR_MAX_ANG_VEL

    dst[18] = np.float32(car.boost) * np.float32(0.01)
    dst[19] = np.float32(1.0) if car.is_on_ground else np.float32(0.0)
    dst[20] = np.float32(1.0) if car.has_flip_or_jump else np.float32(0.0)
    dst[21] = np.float32(1.0) if car.is_demoed else np.float32(0.0)
    dst[22] = np.float32(car.demo_respawn_timer) / np.float32(3.0)
    dst[23] = np.float32(1.0) if car.is_supersonic else np.float32(0.0)
    dst[24] = np.float32(1.0) if car.has_jumped else np.float32(0.0)
    dst[25] = np.float32(1.0) if car.is_flipping else np.float32(0.0)


def build_entity_obs_from_actor_state(
    state: ActorGameState,
    ego_idx: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build canonical EntityObs ([42, 26] float32, [42] uint8) matching `obs_entity.cpp`."""
    n_players = len(state.cars)
    if ego_idx < 0 or ego_idx >= n_players:
        raise IndexError(f"ego_idx {ego_idx} out of range for {n_players} cars")
    if len(state.boost_pads) != NUM_BOOST_PADS:
        raise ValueError(f"Expected {NUM_BOOST_PADS} boost pads, got {len(state.boost_pads)}")

    entities = np.zeros((ENTITY_COUNT, ENTITY_DIM), dtype=np.float32)
    mask = np.zeros((ENTITY_COUNT,), dtype=np.uint8)

    ego = state.cars[ego_idx]
    ego_team = ego.team
    flip_xy = ego_team == 1

    ego_pos = _canon_vec3(ego.pos, flip_xy)
    ego_vel = _canon_vec3(ego.vel, flip_xy)
    ego_fwd = _canon_vec3(ego.forward, flip_xy)
    ego_right = _canon_vec3(ego.right, flip_xy)
    ego_up = _canon_vec3(ego.up, flip_xy)

    # Slot 0: Ego
    _write_car_token(
        entities[SLOT_EGO],
        ego,
        ego_pos,
        ego_fwd,
        ego_right,
        ego_up,
        is_ego=True,
        flip_xy=flip_xy,
    )
    mask[SLOT_EGO] = 1

    # Slot 1: Ball
    ball_pos = _canon_vec3(state.ball.pos, flip_xy)
    ball_vel = _canon_vec3(state.ball.vel, flip_xy)
    ball_ang = _canon_vec3(state.ball.ang_vel, flip_xy)
    ball_rel_pos = _sub3(ball_pos, ego_pos)
    ball_rel_vel = _sub3(ball_vel, ego_vel)
    ball_loc_pos = _to_ego_local(ball_rel_pos, ego_fwd, ego_right, ego_up)
    ball_loc_vel = _to_ego_local(ball_rel_vel, ego_fwd, ego_right, ego_up)
    ball_dist = _len3(ball_rel_pos)
    inv_ball_dist = np.float32(np.float32(1.0) / np.float32(ball_dist + _EPS_BALL_DIST))
    opp_goal = (np.float32(0.0), _BACK_WALL_Y, _GOAL_CENTER_Z)
    own_goal = (np.float32(0.0), np.float32(-_BACK_WALL_Y), _GOAL_CENTER_Z)
    ball_to_opp = _sub3(opp_goal, ball_pos)

    b_dst = entities[SLOT_BALL]
    b_dst[0] = ball_pos[0] * _INV_SIDE_WALL_X
    b_dst[1] = ball_pos[1] * _INV_BACK_WALL_Y
    b_dst[2] = ball_pos[2] * _INV_CEILING_Z
    b_dst[3] = ball_loc_pos[0] * _INV_SIDE_WALL_X
    b_dst[4] = ball_loc_pos[1] * _INV_SIDE_WALL_X
    b_dst[5] = ball_loc_pos[2] * _INV_CEILING_Z
    b_dst[6] = ball_vel[0] * _INV_CAR_MAX_SPEED
    b_dst[7] = ball_vel[1] * _INV_CAR_MAX_SPEED
    b_dst[8] = ball_vel[2] * _INV_CAR_MAX_SPEED
    b_dst[9] = ball_loc_vel[0] * _INV_CAR_MAX_SPEED
    b_dst[10] = ball_loc_vel[1] * _INV_CAR_MAX_SPEED
    b_dst[11] = ball_loc_vel[2] * _INV_CAR_MAX_SPEED
    b_dst[12] = ball_ang[0] * _INV_BALL_MAX_ANG_VEL
    b_dst[13] = ball_ang[1] * _INV_BALL_MAX_ANG_VEL
    b_dst[14] = ball_ang[2] * _INV_BALL_MAX_ANG_VEL
    b_dst[15] = ball_to_opp[0] * _INV_SIDE_WALL_X
    b_dst[16] = ball_to_opp[1] * _INV_BACK_WALL_Y
    b_dst[17] = ball_to_opp[2] * _INV_CEILING_Z
    b_dst[18] = ball_loc_pos[0] * inv_ball_dist
    b_dst[19] = ball_loc_pos[1] * inv_ball_dist
    b_dst[20] = ball_loc_pos[2] * inv_ball_dist
    b_dst[21] = _len3(ball_vel) * _INV_BALL_MAX_SPEED
    b_dst[22] = ball_dist * _INV_FIELD_DIAG
    b_dst[23] = np.float32(1.0)
    mask[SLOT_BALL] = 1

    # Slots 2..3 (Teammates) and 4..6 (Opponents)
    tm_count = 0
    opp_count = 0
    for i, car in enumerate(state.cars):
        if i == ego_idx:
            continue
        if car.team == ego_team:
            if tm_count < MAX_TEAMMATES:
                slot = SLOT_TEAMMATES_START + tm_count
                _write_car_token(
                    entities[slot],
                    car,
                    ego_pos,
                    ego_fwd,
                    ego_right,
                    ego_up,
                    is_ego=False,
                    flip_xy=flip_xy,
                )
                mask[slot] = 1
                tm_count += 1
        else:
            if opp_count < MAX_OPPONENTS:
                slot = SLOT_OPPONENTS_START + opp_count
                _write_car_token(
                    entities[slot],
                    car,
                    ego_pos,
                    ego_fwd,
                    ego_right,
                    ego_up,
                    is_ego=False,
                    flip_xy=flip_xy,
                )
                mask[slot] = 1
                opp_count += 1

    # Slot 7: Global / Ego mechanics context token
    c_dst = entities[SLOT_CONTEXT]
    ego_to_opp_loc = _to_ego_local(_sub3(opp_goal, ego_pos), ego_fwd, ego_right, ego_up)
    ego_to_own_loc = _to_ego_local(_sub3(own_goal, ego_pos), ego_fwd, ego_right, ego_up)

    c_dst[0] = ego_to_opp_loc[0] * _INV_BACK_WALL_Y
    c_dst[1] = ego_to_opp_loc[1] * _INV_BACK_WALL_Y
    c_dst[2] = ego_to_opp_loc[2] * _INV_CEILING_Z
    c_dst[3] = ego_to_own_loc[0] * _INV_BACK_WALL_Y
    c_dst[4] = ego_to_own_loc[1] * _INV_BACK_WALL_Y
    c_dst[5] = ego_to_own_loc[2] * _INV_CEILING_Z
    c_dst[6] = np.float32(tm_count) * np.float32(0.5)
    c_dst[7] = np.float32(opp_count) / np.float32(3.0)
    c_dst[8] = np.float32(1.0) if ego.has_jumped else np.float32(0.0)
    c_dst[9] = np.float32(1.0) if ego.has_double_jumped else np.float32(0.0)
    c_dst[10] = np.float32(1.0) if ego.has_flipped else np.float32(0.0)
    c_dst[11] = np.float32(1.0) if ego.is_jumping else np.float32(0.0)
    c_dst[12] = np.float32(1.0) if ego.is_flipping else np.float32(0.0)
    c_dst[13] = np.float32(1.0) if ego.is_auto_flipping else np.float32(0.0)
    c_dst[14] = np.float32(ego.jump_time) / np.float32(0.2)
    c_dst[15] = np.float32(ego.flip_time) / np.float32(0.65)
    c_dst[16] = np.float32(ego.air_time_since_jump) / np.float32(1.5)
    c_dst[17] = np.float32(ego.handbrake_val)

    lc = ego.last_controls
    c_dst[18] = np.float32(lc.throttle)
    c_dst[19] = np.float32(lc.steer)
    c_dst[20] = np.float32(lc.pitch)
    c_dst[21] = np.float32(lc.yaw)
    c_dst[22] = np.float32(lc.roll)
    c_dst[23] = np.float32(1.0) if lc.boost else np.float32(0.0)
    c_dst[24] = np.float32(1.0) if lc.jump else np.float32(0.0)
    c_dst[25] = np.float32(1.0) if lc.handbrake else np.float32(0.0)
    mask[SLOT_CONTEXT] = 1

    # Slots 8..41: 34 Boost pads
    for k in range(NUM_BOOST_PADS):
        phys_idx = SOCCAR_PAD_SWAP_TEAMS[k] if flip_xy else k
        ps = state.boost_pads[phys_idx]
        pad_pos = _canon_vec3(ps.pos, flip_xy)
        pad_rel = _sub3(pad_pos, ego_pos)
        pad_to_ball = _sub3(ball_pos, pad_pos)
        pad_loc = _to_ego_local(pad_rel, ego_fwd, ego_right, ego_up)

        p_dst = entities[SLOT_PADS_START + k]
        p_dst[0] = pad_pos[0] * _INV_SIDE_WALL_X
        p_dst[1] = pad_pos[1] * _INV_BACK_WALL_Y
        p_dst[2] = pad_pos[2] * _INV_CEILING_Z
        p_dst[3] = pad_loc[0] * _INV_SIDE_WALL_X
        p_dst[4] = pad_loc[1] * _INV_SIDE_WALL_X
        p_dst[5] = pad_loc[2] * _INV_CEILING_Z
        p_dst[6] = np.float32(1.0) if ps.is_big else np.float32(0.0)
        p_dst[7] = np.float32(1.0) if ps.is_active else np.float32(0.0)
        p_dst[8] = np.float32(ps.cooldown) * np.float32(0.1)
        p_dst[9] = _len3(pad_rel) * _INV_FIELD_DIAG
        p_dst[10] = _len3(pad_to_ball) * _INV_FIELD_DIAG
        mask[SLOT_PADS_START + k] = 1

    return entities, mask


def build_action_mask_from_actor_state(car: ActorCarState) -> np.ndarray:
    """Compute [90] uint8 Action90V2 legality mask matching `action_90v2.cpp`."""
    m = (_ACTION90_GROUND_MASK if car.is_on_ground else _ACTION90_AIR_MASK).copy()
    if car.boost <= 0.0:
        m &= ~_ACTION90_BOOST_MASK
    if car.has_flip_or_jump or car.auto_flip_eligible:
        m |= _ACTION90_JUMP_MASK
    return m.astype(np.uint8)


# ---------------------------------------------------------------------------
# RocketSim C++ ArenaSnapshot Lossless Adapter
# ---------------------------------------------------------------------------
class _Vec3Pod(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float)]


class _Mat3Pod(ctypes.Structure):
    _fields_ = [("forward", _Vec3Pod), ("right", _Vec3Pod), ("up", _Vec3Pod)]


class _ControlsPod(ctypes.Structure):
    _fields_ = [
        ("throttle", ctypes.c_float),
        ("steer", ctypes.c_float),
        ("pitch", ctypes.c_float),
        ("yaw", ctypes.c_float),
        ("roll", ctypes.c_float),
        ("jump", ctypes.c_uint8),
        ("boost", ctypes.c_uint8),
        ("handbrake", ctypes.c_uint8),
    ]


class _WheelSnapshot(ctypes.Structure):
    _fields_ = [
        ("steer_angle", ctypes.c_float),
        ("steering", ctypes.c_float),
        ("engine_force", ctypes.c_float),
        ("brake", ctypes.c_float),
        ("lat_friction", ctypes.c_float),
        ("long_friction", ctypes.c_float),
        ("suspension_length", ctypes.c_float),
    ]


class _CarSnapshot(ctypes.Structure):
    _fields_ = [
        ("team", ctypes.c_uint8),
        ("active", ctypes.c_uint8),
        ("is_on_ground", ctypes.c_uint8),
        ("has_jumped", ctypes.c_uint8),
        ("has_double_jumped", ctypes.c_uint8),
        ("has_flipped", ctypes.c_uint8),
        ("is_flipping", ctypes.c_uint8),
        ("is_jumping", ctypes.c_uint8),
        ("is_supersonic", ctypes.c_uint8),
        ("is_auto_flipping", ctypes.c_uint8),
        ("is_demoed", ctypes.c_uint8),
        ("world_has_contact", ctypes.c_uint8),
        ("wheels_with_contact", ctypes.c_uint8 * 4),
        ("pos", _Vec3Pod),
        ("vel", _Vec3Pod),
        ("ang_vel", _Vec3Pod),
        ("rot_mat", _Mat3Pod),
        ("flip_rel_torque", _Vec3Pod),
        ("world_contact_normal", _Vec3Pod),
        ("jump_time", ctypes.c_float),
        ("flip_time", ctypes.c_float),
        ("air_time", ctypes.c_float),
        ("air_time_since_jump", ctypes.c_float),
        ("boost", ctypes.c_float),
        ("time_spent_boosting", ctypes.c_float),
        ("supersonic_time", ctypes.c_float),
        ("handbrake_val", ctypes.c_float),
        ("auto_flip_timer", ctypes.c_float),
        ("auto_flip_torque_scale", ctypes.c_float),
        ("demo_respawn_timer", ctypes.c_float),
        ("car_contact_other_id", ctypes.c_uint32),
        ("car_contact_cooldown_timer", ctypes.c_float),
        ("last_controls", _ControlsPod),
        ("controls", _ControlsPod),
        ("wheels", _WheelSnapshot * 4),
        ("vel_impulse_cache", _Vec3Pod),
        ("ball_hit_valid", ctypes.c_uint8),
        ("ball_hit_rel_pos", _Vec3Pod),
        ("ball_hit_ball_pos", _Vec3Pod),
        ("ball_hit_extra_vel", _Vec3Pod),
        ("ball_hit_tick", ctypes.c_uint64),
        ("ball_hit_extra_impulse_tick", ctypes.c_uint64),
    ]


class _BallSnapshot(ctypes.Structure):
    _fields_ = [
        ("pos", _Vec3Pod),
        ("vel", _Vec3Pod),
        ("ang_vel", _Vec3Pod),
        ("rot_mat", _Mat3Pod),
        ("hs_y_target_dir", ctypes.c_float),
        ("hs_cur_target_speed", ctypes.c_float),
        ("hs_time_since_hit", ctypes.c_float),
    ]


class _BoostPadSnapshot(ctypes.Structure):
    _fields_ = [
        ("is_active", ctypes.c_uint8),
        ("cooldown", ctypes.c_float),
        ("prev_locked_car_id", ctypes.c_uint32),
    ]


class _ArenaSnapshotStruct(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("num_blue", ctypes.c_uint8),
        ("num_orange", ctypes.c_uint8),
        ("tick_count", ctypes.c_uint64),
        ("ball", _BallSnapshot),
        ("cars", _CarSnapshot * MAX_CARS),
        ("boost_pads", _BoostPadSnapshot * NUM_BOOST_PADS),
    ]


_SNAPSHOT_STRUCT_BYTES = ctypes.sizeof(_ArenaSnapshotStruct)


def _v3(pod: _Vec3Pod) -> Vec3f:
    return float(pod.x), float(pod.y), float(pod.z)


class RocketSimStateAdapter:
    """Lossless adapter converting `sim_core.ArenaSnapshot` / `SimGroup` to `ActorGameState`."""

    @staticmethod
    def from_snapshot_bytes(raw: bytes) -> ActorGameState:
        if len(raw) != _SNAPSHOT_STRUCT_BYTES:
            raise ValueError(
                f"ArenaSnapshot byte size mismatch: expected {_SNAPSHOT_STRUCT_BYTES}, "
                f"got {len(raw)}"
            )
        snap = _ArenaSnapshotStruct.from_buffer_copy(raw)
        n_players = int(snap.num_blue) + int(snap.num_orange)
        cars: list[ActorCarState] = []
        for i in range(n_players):
            c = snap.cars[i]
            fwd = _v3(c.rot_mat.forward)
            right = _v3(c.rot_mat.right)
            up = _v3(c.rot_mat.up)
            _, _, roll = rotmat_to_euler(fwd, right, up)
            auto_flip_eligible = (
                (c.world_has_contact != 0)
                and (float(c.world_contact_normal.z) > float(_F32_CAR_AUTOFLIP_NORMZ_THRESH))
                and (abs(roll) > float(_F32_CAR_AUTOFLIP_ROLL_THRESH))
            )
            lc = ActorControlsState(
                throttle=float(c.last_controls.throttle),
                steer=float(c.last_controls.steer),
                pitch=float(c.last_controls.pitch),
                yaw=float(c.last_controls.yaw),
                roll=float(c.last_controls.roll),
                jump=c.last_controls.jump != 0,
                boost=c.last_controls.boost != 0,
                handbrake=c.last_controls.handbrake != 0,
            )
            cars.append(
                ActorCarState(
                    team=int(c.team),
                    pos=_v3(c.pos),
                    vel=_v3(c.vel),
                    ang_vel=_v3(c.ang_vel),
                    forward=fwd,
                    right=right,
                    up=up,
                    boost=float(c.boost),
                    is_on_ground=c.is_on_ground != 0,
                    has_jumped=c.has_jumped != 0,
                    has_double_jumped=c.has_double_jumped != 0,
                    has_flipped=c.has_flipped != 0,
                    is_jumping=c.is_jumping != 0,
                    is_flipping=c.is_flipping != 0,
                    is_auto_flipping=c.is_auto_flipping != 0,
                    is_supersonic=c.is_supersonic != 0,
                    is_demoed=c.is_demoed != 0,
                    demo_respawn_timer=float(c.demo_respawn_timer),
                    jump_time=float(c.jump_time),
                    flip_time=float(c.flip_time),
                    air_time_since_jump=float(c.air_time_since_jump),
                    handbrake_val=float(c.handbrake_val),
                    last_controls=lc,
                    auto_flip_eligible=auto_flip_eligible,
                )
            )

        pads: list[ActorBoostPadState] = []
        for k in range(NUM_BOOST_PADS):
            ps = snap.boost_pads[k]
            pads.append(
                ActorBoostPadState(
                    is_active=ps.is_active != 0,
                    cooldown=float(ps.cooldown),
                    is_big=SOCCAR_BOOST_PADS_IS_BIG[k],
                    pos=(
                        float(SOCCAR_BOOST_PADS_POS[k, 0]),
                        float(SOCCAR_BOOST_PADS_POS[k, 1]),
                        float(SOCCAR_BOOST_PADS_POS[k, 2]),
                    ),
                )
            )

        ball = ActorBallState(
            pos=_v3(snap.ball.pos),
            vel=_v3(snap.ball.vel),
            ang_vel=_v3(snap.ball.ang_vel),
        )
        return ActorGameState(
            ball=ball,
            cars=tuple(cars),
            boost_pads=tuple(pads),
            tick_count=int(snap.tick_count),
        )

    @classmethod
    def from_snapshot(cls, snapshot: Any) -> ActorGameState:
        return cls.from_snapshot_bytes(snapshot.to_bytes())

    @classmethod
    def from_sim_group(cls, group: Any, arena_idx: int = 0) -> ActorGameState:
        return cls.from_snapshot(group.capture_snapshot(arena_idx))

    @staticmethod
    def project_to_rlbot_v5(
        state: ActorGameState,
        *,
        pad_map: Sequence[int] | None = None,
        pad_order: str = "rlbot",
        match_phase: int = RLBotMatchPhase.Active,
        seconds_elapsed: float | None = None,
        quantize_boost_uint: bool = False,
    ) -> RLBotGamePacket:
        """Project an `ActorGameState` down to strictly RLBot v5 `GamePacket`-only fields.

        Strips all RocketSim internal timers (`jump_time`, `flip_time`, `air_time_since_jump`,
        `handbrake_val`, `is_auto_flipping`, `has_jumped`, `has_double_jumped`, `has_flipped`,
        `world_has_contact`) so parity tests verify zero leakage from internal state.
        """
        players: list[RLBotPlayerInfo] = []
        for idx, c in enumerate(state.cars):
            pitch, yaw, roll = rotmat_to_euler(c.forward, c.right, c.up)
            if c.is_flipping:
                air_state = RLBotAirState.Dodging
            elif c.is_jumping:
                air_state = RLBotAirState.Jumping
            elif c.is_on_ground:
                air_state = RLBotAirState.OnGround
            else:
                air_state = RLBotAirState.InAir

            # RLBot v5 dodge_timeout: -1 while on ground, holding flip reset (!has_jumped),
            # expired (>= 1.25s), or already double-jumped / flipped.
            if (
                c.is_on_ground
                or c.has_double_jumped
                or c.has_flipped
                or (not c.has_jumped)
                or c.air_time_since_jump >= float(_F32_DOUBLEJUMP_MAX_DELAY)
            ):
                dodge_timeout = -1.0
            else:
                dodge_timeout = max(0.0, float(_F32_DOUBLEJUMP_MAX_DELAY) - c.air_time_since_jump)

            if c.is_flipping:
                mag = math.hypot(c.last_controls.pitch, c.last_controls.yaw + c.last_controls.roll)
                if mag > 1e-6:
                    dodge_dir = RLBotVector2(
                        x=-c.last_controls.pitch / mag,
                        y=(c.last_controls.yaw + c.last_controls.roll) / mag,
                    )
                else:
                    dodge_dir = RLBotVector2(0.0, 0.0)
            else:
                dodge_dir = RLBotVector2(0.0, 0.0)

            demo_timeout = float(c.demo_respawn_timer) if c.is_demoed else -1.0
            boost_val = float(round(c.boost)) if quantize_boost_uint else float(c.boost)

            lc = c.last_controls
            players.append(
                RLBotPlayerInfo(
                    physics=RLBotPhysics(
                        location=RLBotVector3(*c.pos),
                        rotation=RLBotRotator(pitch=pitch, yaw=yaw, roll=roll),
                        velocity=RLBotVector3(*c.vel),
                        angular_velocity=RLBotVector3(*c.ang_vel),
                    ),
                    boost=boost_val,
                    team=c.team,
                    air_state=int(air_state),
                    dodge_timeout=float(dodge_timeout),
                    dodge_dir=dodge_dir,
                    demolished_timeout=demo_timeout,
                    is_supersonic=bool(c.is_supersonic),
                    last_input=RLBotControllerState(
                        throttle=float(lc.throttle),
                        steer=float(lc.steer),
                        pitch=float(lc.pitch),
                        yaw=float(lc.yaw),
                        roll=float(lc.roll),
                        jump=bool(lc.jump),
                        boost=bool(lc.boost),
                        handbrake=bool(lc.handbrake),
                    ),
                    player_index=idx,
                    spawn_id=idx,
                )
            )

        if pad_map is not None:
            inv_map = [0] * NUM_BOOST_PADS
            for c_idx, pkt_idx in enumerate(pad_map):
                inv_map[pkt_idx] = c_idx
            order = inv_map
        elif pad_order == "rlbot":
            order = list(RLBOT_TO_CANON_PAD_ORDER)
        elif pad_order == "rocketsim":
            order = list(range(NUM_BOOST_PADS))
        else:
            raise ValueError(f"Unknown pad_order: {pad_order}")

        boost_pads: list[RLBotBoostPadState] = []
        for c_idx in order:
            ps = state.boost_pads[c_idx]
            if ps.is_active:
                boost_pads.append(RLBotBoostPadState(is_active=True, timer=0.0))
            else:
                total = BOOST_PAD_COOLDOWN_BIG if ps.is_big else BOOST_PAD_COOLDOWN_SMALL
                boost_pads.append(
                    RLBotBoostPadState(is_active=False, timer=max(0.0, total - ps.cooldown))
                )

        balls = [
            RLBotBallInfo(
                physics=RLBotPhysics(
                    location=RLBotVector3(*state.ball.pos),
                    rotation=RLBotRotator(0.0, 0.0, 0.0),
                    velocity=RLBotVector3(*state.ball.vel),
                    angular_velocity=RLBotVector3(*state.ball.ang_vel),
                )
            )
        ]
        sec = (state.tick_count / TICK_RATE) if seconds_elapsed is None else float(seconds_elapsed)
        match_info = RLBotMatchInfo(
            seconds_elapsed=sec,
            match_phase=int(match_phase),
            frame_num=int(state.tick_count),
        )
        return RLBotGamePacket(
            players=players,
            boost_pads=boost_pads,
            balls=balls,
            match_info=match_info,
        )


# ---------------------------------------------------------------------------
# RLBot v5 Stateful Mechanics Tracker & Adapter
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class _CarMechState:
    is_on_ground: bool = True
    has_jumped: bool = False
    has_double_jumped: bool = False
    has_flipped: bool = False
    is_jumping: bool = False
    is_flipping: bool = False
    is_auto_flipping: bool = False
    jump_time: np.float32 = _F32_ZERO
    flip_time: np.float32 = _F32_ZERO
    air_time_since_jump: np.float32 = _F32_ZERO
    handbrake_val: np.float32 = _F32_ZERO
    auto_flip_timer: np.float32 = _F32_ZERO
    auto_flip_torque_scale: float = 1.0
    prev_controls: ActorControlsState = ActorControlsState()
    prev_pos: Vec3f = (0.0, 0.0, 0.0)
    prev_vel: Vec3f = (0.0, 0.0, 0.0)
    prev_ang_vel: Vec3f = (0.0, 0.0, 0.0)
    prev_fwd: Vec3f = (1.0, 0.0, 0.0)
    prev_up: Vec3f = (0.0, 0.0, 1.0)
    prev_roll: float = 0.0
    prev_dodge_timeout: float = -1.0
    prev_is_demoed: bool = False

    def reset_mechanics(self) -> None:
        self.is_on_ground = True
        self.has_jumped = False
        self.has_double_jumped = False
        self.has_flipped = False
        self.is_jumping = False
        self.is_flipping = False
        self.is_auto_flipping = False
        self.jump_time = _F32_ZERO
        self.flip_time = _F32_ZERO
        self.air_time_since_jump = _F32_ZERO
        self.handbrake_val = _F32_ZERO
        self.auto_flip_timer = _F32_ZERO
        self.auto_flip_torque_scale = 1.0
        self.prev_controls = ActorControlsState()
        self.prev_dodge_timeout = -1.0


class RLBotV5StateAdapter:
    """Stateful RLBot v5 `flat.GamePacket` -> `ActorGameState` adapter.

    Maintains per-car RocketSim mechanics state across 120 Hz ticks (and multi-tick
    `elapsed_ticks` gaps) using strictly RLBot v5 `GamePacket` + ego's 120 Hz sent
    `ControllerState` history.
    """

    def __init__(
        self,
        field_info: Any | None = None,
        *,
        ego_player_index: int = 0,
        pad_order: str = "rlbot",
        dodge_deadzone: float = 0.5,
        use_optional_player_flags: bool = True,
    ) -> None:
        self.ego_player_index = int(ego_player_index)
        self.pad_order = pad_order
        self._dodge_deadzone = np.float32(dodge_deadzone)
        self.use_optional_player_flags = bool(use_optional_player_flags)

        self._pad_map: tuple[int, ...] | None = None
        if field_info is not None:
            self.set_field_info(field_info)

        self._initialized: bool = False
        self._cars: list[_CarMechState] = []
        self._car_teams: tuple[int, ...] = ()
        self._prev_ball_pos: Vec3f = (0.0, 0.0, 0.0)
        self._prev_frame_num: int | None = None
        self._prev_seconds_elapsed: float | None = None
        self._prev_match_phase: int | None = None
        self._last_state: ActorGameState | None = None

    def set_field_info(self, field_info: Any) -> None:
        pads = getattr(field_info, "boost_pads", field_info)
        self._pad_map = build_rlbot_pad_index_map(pads)

    def reset(self) -> None:
        self._initialized = False
        self._cars = []
        self._car_teams = ()
        self._prev_ball_pos = (0.0, 0.0, 0.0)
        self._prev_frame_num = None
        self._prev_seconds_elapsed = None
        self._prev_match_phase = None
        self._last_state = None

    def _resolve_pad_map(self) -> tuple[int, ...]:
        if self._pad_map is not None:
            return self._pad_map
        if self.pad_order == "rlbot":
            return CANON_TO_RLBOT_PAD_ORDER
        if self.pad_order == "rocketsim":
            return tuple(range(NUM_BOOST_PADS))
        raise ValueError(f"Unknown pad_order: {self.pad_order}")

    def _infer_elapsed_ticks(self, packet: Any, explicit_elapsed: int | None) -> int:
        if explicit_elapsed is not None:
            return max(0, int(explicit_elapsed))
        mi = getattr(packet, "match_info", None)
        if mi is None:
            return 1 if self._initialized else 0
        frame_num = getattr(mi, "frame_num", None)
        sec = getattr(mi, "seconds_elapsed", None)
        if frame_num is not None and self._prev_frame_num is not None:
            fn = int(frame_num)
            if fn > self._prev_frame_num:
                return fn - self._prev_frame_num
            if fn == self._prev_frame_num and (
                fn > 0 or (sec is not None and self._prev_seconds_elapsed == float(sec))
            ):
                return 0
        if sec is not None and self._prev_seconds_elapsed is not None:
            ds = float(sec) - self._prev_seconds_elapsed
            if ds > 1e-5:
                return max(1, int(round(ds * TICK_RATE)))
        return 1 if self._initialized else 0

    def _expand_control_steps(
        self,
        ego_controls: Any,
        fallback_ctrl: ActorControlsState,
        elapsed_ticks: int,
    ) -> list[ActorControlsState]:
        if elapsed_ticks <= 0:
            return []
        if ego_controls is None:
            return [fallback_ctrl] * elapsed_ticks
        if _is_single_control(ego_controls):
            return [_normalize_controls(ego_controls)] * elapsed_ticks
        seq = list(ego_controls)
        if not seq:
            return [fallback_ctrl] * elapsed_ticks
        if len(seq) >= elapsed_ticks:
            return [_normalize_controls(c) for c in seq[-elapsed_ticks:]]
        pad = [_normalize_controls(seq[0])] * (elapsed_ticks - len(seq))
        return pad + [_normalize_controls(c) for c in seq]

    def _detect_global_reset(
        self,
        packet: Any,
        player_pos: list[Vec3f],
        player_demoed: list[bool],
        player_teams: tuple[int, ...],
        ball_pos: Vec3f,
        elapsed_ticks: int,
    ) -> bool:
        if (
            (not self._initialized)
            or len(self._cars) != len(player_pos)
            or self._car_teams != player_teams
        ):
            return True
        mi = getattr(packet, "match_info", None)
        phase = (
            int(getattr(mi, "match_phase", RLBotMatchPhase.Active))
            if mi is not None
            else RLBotMatchPhase.Active
        )
        if phase in (
            RLBotMatchPhase.Inactive,
            RLBotMatchPhase.Countdown,
            RLBotMatchPhase.GoalScored,
            RLBotMatchPhase.Replay,
            RLBotMatchPhase.Ended,
        ):
            return True
        if self._prev_match_phase in (
            RLBotMatchPhase.GoalScored,
            RLBotMatchPhase.Replay,
            RLBotMatchPhase.Countdown,
        ) and phase in (RLBotMatchPhase.Kickoff, RLBotMatchPhase.Active):
            return True

        # Detect instant state/goal/snapshot resets (e.g. SimGroup auto-reset without Countdown).
        dt_steps = max(1, elapsed_ticks)
        max_ball_dist = max(300.0, 6500.0 * dt_steps / TICK_RATE + 150.0)
        bx, by, bz = ball_pos
        pbx, pby, pbz = self._prev_ball_pos
        if math.sqrt((bx - pbx) ** 2 + (by - pby) ** 2 + (bz - pbz) ** 2) > max_ball_dist:
            return True

        max_car_dist = max(300.0, 2600.0 * dt_steps / TICK_RATE + 150.0)
        for st, pos, demoed in zip(self._cars, player_pos, player_demoed):
            if st.prev_is_demoed or demoed:
                continue
            dx = pos[0] - st.prev_pos[0]
            dy = pos[1] - st.prev_pos[1]
            dz = pos[2] - st.prev_pos[2]
            if math.sqrt(dx * dx + dy * dy + dz * dz) > max_car_dist:
                return True
        return False

    def _step_car_mechanics_tick(self, st: _CarMechState, ctrl: ActorControlsState) -> None:
        """Advance RocketSim `Car.cpp` mechanics timers by one 120 Hz tick."""
        dt = _F32_TICK_TIME
        jump_pressed = ctrl.jump and (not st.prev_controls.jump)

        # Car::_UpdateWheels handbrakeVal rise/fall (runs regardless of isOnGround)
        if ctrl.handbrake:
            hb = np.float32(st.handbrake_val + _F32_POWERSLIDE_RISE_RATE * dt)
            st.handbrake_val = _F32_ONE if hb > _F32_ONE else hb
        else:
            hb = np.float32(st.handbrake_val - _F32_POWERSLIDE_FALL_RATE * dt)
            st.handbrake_val = _F32_ZERO if hb < _F32_ZERO else hb

        # Car::_PreTickUpdate / _UpdateAirTorque flip check
        if not st.is_on_ground:
            if st.is_flipping:
                st.is_flipping = st.has_flipped and (st.flip_time < _F32_FLIP_TORQUE_TIME)
        else:
            st.is_flipping = False

        # Car::_UpdateJump
        if st.is_on_ground and (not st.is_jumping):
            if st.has_jumped and (st.jump_time < _F32_JUMP_RESET_LIMIT):
                pass
            else:
                st.has_jumped = False
                st.jump_time = _F32_ZERO

        if st.is_jumping:
            if (st.jump_time < _F32_JUMP_MIN_TIME) or (
                ctrl.jump and (st.jump_time < _F32_JUMP_MAX_TIME)
            ):
                st.is_jumping = True
            else:
                st.is_jumping = False
        elif st.is_on_ground and jump_pressed:
            st.is_jumping = True
            st.jump_time = _F32_ZERO

        if st.is_jumping:
            st.has_jumped = True

        if st.is_jumping or st.has_jumped:
            st.jump_time = np.float32(st.jump_time + dt)

        # Car::_UpdateAutoFlip timer tick-down (trigger detection runs after packet state is known)
        if st.is_auto_flipping:
            if st.auto_flip_timer <= _F32_ZERO:
                st.is_auto_flipping = False
                st.auto_flip_timer = _F32_ZERO
            else:
                st.auto_flip_timer = np.float32(st.auto_flip_timer - dt)

        # Car::_UpdateDoubleJumpOrFlip
        if st.is_on_ground:
            st.has_double_jumped = False
            st.has_flipped = False
            st.air_time_since_jump = _F32_ZERO
            st.flip_time = _F32_ZERO
        else:
            if st.has_jumped and (not st.is_jumping):
                st.air_time_since_jump = np.float32(st.air_time_since_jump + dt)
            else:
                st.air_time_since_jump = _F32_ZERO

            if jump_pressed and (st.air_time_since_jump < _F32_DOUBLEJUMP_MAX_DELAY):
                mag = np.float32(abs(ctrl.yaw) + abs(ctrl.pitch) + abs(ctrl.roll))
                is_flip_input = mag >= self._dodge_deadzone
                can_use = (
                    (not st.has_double_jumped)
                    and (not st.has_flipped)
                    and (not st.is_auto_flipping)
                )
                if can_use:
                    if is_flip_input:
                        st.flip_time = _F32_ZERO
                        st.has_flipped = True
                        st.is_flipping = True
                    else:
                        st.has_double_jumped = True

        if st.is_flipping or st.has_flipped:
            st.flip_time = np.float32(st.flip_time + dt)

        st.prev_controls = ctrl

    def _reconcile_car_with_packet(
        self,
        st: _CarMechState,
        player: Any,
        *,
        air_state: int,
        dodge_timeout: float,
        pos: Vec3f,
        vel: Vec3f,
        ang_vel: Vec3f,
        fwd: Vec3f,
        up: Vec3f,
        roll: float,
        is_demoed: bool,
        ctrl_steps: list[ActorControlsState],
        last_input: ActorControlsState,
        cold_start: bool,
    ) -> None:
        if is_demoed:
            if not st.prev_is_demoed and not cold_start:
                # Car simulated this tick's _PreTickUpdate before being demolished mid-tick.
                for c in ctrl_steps:
                    self._step_car_mechanics_tick(st, c)
            st.prev_is_demoed = True
            st.prev_pos, st.prev_vel, st.prev_ang_vel = pos, vel, ang_vel
            st.prev_fwd, st.prev_up, st.prev_roll = fwd, up, roll
            st.prev_dodge_timeout = dodge_timeout
            return

        if st.prev_is_demoed and not is_demoed:
            st.reset_mechanics()

        had_flip_or_jump_before = st.is_on_ground or (
            (not st.has_flipped)
            and (not st.has_double_jumped)
            and (float(st.air_time_since_jump) < float(_F32_DOUBLEJUMP_MAX_DELAY))
        )
        was_auto_flipping_before = st.is_auto_flipping
        prev_jump_pressed_any = False
        prev_j = st.prev_controls.jump
        for c in ctrl_steps:
            if c.jump and not prev_j:
                prev_jump_pressed_any = True
            prev_j = c.jump

        if cold_start:
            st.reset_mechanics()
            st.handbrake_val = _F32_ZERO
            st.prev_controls = last_input
            if air_state == RLBotAirState.OnGround:
                st.is_on_ground = True
            elif air_state == RLBotAirState.Jumping:
                st.is_on_ground = False
                st.is_jumping = True
                st.has_jumped = True
                st.jump_time = _F32_TICK_TIME
            elif air_state == RLBotAirState.DoubleJumping:
                st.is_on_ground = False
                st.has_double_jumped = True
                if dodge_timeout < 0.0:
                    st.has_jumped = True
            elif air_state == RLBotAirState.Dodging:
                st.is_on_ground = False
                st.has_flipped = True
                st.is_flipping = True
                st.flip_time = _F32_TICK_TIME
            else:
                st.is_on_ground = False
                if dodge_timeout >= 0.0:
                    st.has_jumped = True
                    st.air_time_since_jump = np.float32(
                        max(0.0, float(_F32_DOUBLEJUMP_MAX_DELAY) - dodge_timeout)
                    )
                elif self.use_optional_player_flags:
                    hj = getattr(player, "has_jumped", None)
                    hdj = getattr(player, "has_double_jumped", None)
                    hd = getattr(player, "has_dodged", None)
                    if hj is not None:
                        st.has_jumped = bool(hj)
                    if hdj is not None:
                        st.has_double_jumped = bool(hdj)
                    if hd is not None:
                        st.has_flipped = bool(hd)
            st.prev_pos, st.prev_vel, st.prev_ang_vel = pos, vel, ang_vel
            st.prev_fwd, st.prev_up, st.prev_roll = fwd, up, roll
            st.prev_dodge_timeout = dodge_timeout
            st.prev_is_demoed = False
            return

        # Run exact Car.cpp step(s) first, then reconcile against authoritative RLBot v5 telemetry.
        was_jumping_before = st.is_jumping
        was_flipping_before = st.is_flipping
        had_jumped_before = st.has_jumped
        had_double_jumped_before = st.has_double_jumped
        had_flipped_before = st.has_flipped
        n_ctrl = len(ctrl_steps)
        for idx_c, c in enumerate(ctrl_steps):
            if idx_c == n_ctrl - 1:
                # Car::_UpdateWheels sets isOnGround before _UpdateJump / _UpdateDoubleJumpOrFlip.
                if air_state == RLBotAirState.OnGround:
                    st.is_on_ground = True
                elif air_state in (
                    RLBotAirState.InAir,
                    RLBotAirState.DoubleJumping,
                    RLBotAirState.Dodging,
                ):
                    st.is_on_ground = False
            self._step_car_mechanics_tick(st, c)

        if air_state == RLBotAirState.OnGround:
            st.is_on_ground = True
            st.is_jumping = False
            st.is_flipping = False
            st.has_double_jumped = False
            st.has_flipped = False
            st.flip_time = _F32_ZERO
            st.air_time_since_jump = _F32_ZERO
        elif air_state == RLBotAirState.Jumping:
            st.is_on_ground = False
            if not was_jumping_before:
                # Fresh jump (handles both OnGround->Jumping and same-tick land+jump InAir->Jumping)
                jump_ticks = len(ctrl_steps)
                prev_j = False
                for idx_c, c in enumerate(ctrl_steps):
                    if c.jump and not prev_j:
                        jump_ticks = len(ctrl_steps) - idx_c
                        break
                    prev_j = c.jump
                st.jump_time = np.float32(max(1, jump_ticks) * _F32_TICK_TIME)
            st.is_jumping = True
            st.has_jumped = True
            st.is_flipping = False
            st.has_double_jumped = False
            st.has_flipped = False
            st.air_time_since_jump = _F32_ZERO
            st.flip_time = _F32_ZERO
        elif air_state == RLBotAirState.DoubleJumping:
            st.is_on_ground = False
            st.is_jumping = False
            st.is_flipping = False
            st.has_double_jumped = True
        elif air_state == RLBotAirState.Dodging:
            st.is_on_ground = False
            st.is_jumping = False
            if not st.has_flipped:
                st.has_flipped = True
                st.flip_time = np.float32(max(1, len(ctrl_steps)) * _F32_TICK_TIME)
            st.is_flipping = True
        else:  # RLBotAirState.InAir
            st.is_on_ground = False
            st.is_jumping = False
            if was_flipping_before and (st.flip_time < _F32_FLIP_TORQUE_TIME):
                # e.g. dropped packet crossed flip end or live RL ended dodge early
                st.is_flipping = False
            if dodge_timeout >= 0.0:
                st.has_jumped = True
                expected_air = np.float32(
                    max(0.0, float(_F32_DOUBLEJUMP_MAX_DELAY) - dodge_timeout)
                )
                if abs(float(st.air_time_since_jump) - float(expected_air)) > 1e-4:
                    st.air_time_since_jump = expected_air
            else:
                # Reconcile double-jump / auto-flip if projection didn't emit DoubleJumping:
                # 1) Auto-flip check (upside-down turtle jump staying InAir without dodge)
                if (
                    prev_jump_pressed_any
                    and (not was_auto_flipping_before)
                    and abs(st.prev_roll) > float(_F32_CAR_AUTOFLIP_ROLL_THRESH)
                    and (not had_double_jumped_before)
                    and (not had_flipped_before)
                ):
                    sgn_r = 1.0 if st.prev_roll > 0.0 else -1.0
                    dw_fwd = (
                        (ang_vel[0] - st.prev_ang_vel[0]) * st.prev_fwd[0]
                        + (ang_vel[1] - st.prev_ang_vel[1]) * st.prev_fwd[1]
                        + (ang_vel[2] - st.prev_ang_vel[2]) * st.prev_fwd[2]
                    ) * sgn_r
                    dv_neg_up = -(
                        (vel[0] - st.prev_vel[0]) * st.prev_up[0]
                        + (vel[1] - st.prev_vel[1]) * st.prev_up[1]
                        + (vel[2] - st.prev_vel[2]) * st.prev_up[2]
                    )
                    if had_flip_or_jump_before or dw_fwd > 0.25 or dv_neg_up > 120.0:
                        # Auto-flip fired; undo any premature flip/double-jump flags.
                        st.has_flipped = False
                        st.is_flipping = False
                        st.has_double_jumped = False
                        st.flip_time = _F32_ZERO
                        st.is_auto_flipping = True
                        n_ticks = max(1, len(ctrl_steps))
                        init_timer = np.float32(
                            _F32_CAR_AUTOFLIP_TIME * (np.float32(abs(st.prev_roll)) / _F32_PI)
                        )
                        st.auto_flip_timer = np.float32(
                            init_timer - np.float32(n_ticks) * _F32_TICK_TIME
                        )
                        st.auto_flip_torque_scale = sgn_r
                # 2) Early drop of dodge_timeout from >0 to -1 without Dodging implies DoubleJump
                if (
                    (not st.is_auto_flipping)
                    and st.has_jumped
                    and (not st.has_flipped)
                    and (not st.has_double_jumped)
                    and st.prev_dodge_timeout >= 0.0
                    and float(st.air_time_since_jump)
                    < float(_F32_DOUBLEJUMP_MAX_DELAY) - (2.0 / TICK_RATE)
                ):
                    st.has_double_jumped = True
                # 3) Ceiling-drop double jump impulse check if DoubleJumping wasn't emitted
                if (
                    (not st.is_auto_flipping)
                    and (not had_jumped_before)
                    and (not had_flipped_before)
                    and (not had_double_jumped_before)
                    and prev_jump_pressed_any
                ):
                    dv_up = (
                        (vel[0] - st.prev_vel[0]) * st.prev_up[0]
                        + (vel[1] - st.prev_vel[1]) * st.prev_up[1]
                        + (vel[2] - st.prev_vel[2]) * st.prev_up[2]
                    )
                    if dv_up > 150.0:
                        st.has_double_jumped = True

        st.prev_pos = pos
        st.prev_vel = vel
        st.prev_ang_vel = ang_vel
        st.prev_fwd = fwd
        st.prev_up = up
        st.prev_roll = roll
        st.prev_dodge_timeout = dodge_timeout
        st.prev_is_demoed = False

    def update(
        self,
        packet: Any,
        *,
        ego_idx: int | None = None,
        ego_controls: Any = None,
        elapsed_ticks: int | None = None,
        field_info: Any | None = None,
    ) -> ActorGameState:
        """Consume an RLBot v5 `GamePacket` (+ ego controls) and return updated `ActorGameState`."""
        if field_info is not None:
            self.set_field_info(field_info)

        target_ego = self.ego_player_index if ego_idx is None else int(ego_idx)
        players = packet.players
        n_players = len(players)
        if target_ego < 0 or target_ego >= n_players:
            raise IndexError(f"ego_idx {target_ego} out of range for {n_players} players")

        balls = packet.balls
        if len(balls) > 0:
            bp = balls[0].physics
            ball_pos = (float(bp.location.x), float(bp.location.y), float(bp.location.z))
            ball_vel = (float(bp.velocity.x), float(bp.velocity.y), float(bp.velocity.z))
            ball_ang = (
                float(bp.angular_velocity.x),
                float(bp.angular_velocity.y),
                float(bp.angular_velocity.z),
            )
        else:
            ball_pos = (0.0, 0.0, 93.15)
            ball_vel = (0.0, 0.0, 0.0)
            ball_ang = (0.0, 0.0, 0.0)

        p_pos: list[Vec3f] = []
        p_vel: list[Vec3f] = []
        p_ang: list[Vec3f] = []
        p_rot: list[tuple[Vec3f, Vec3f, Vec3f]] = []
        p_rolls: list[float] = []
        p_teams: list[int] = []
        p_air_states: list[int] = []
        p_dodge_to: list[float] = []
        p_demo_to: list[float] = []
        p_demoed: list[bool] = []
        p_last_inputs: list[ActorControlsState] = []

        for p in players:
            phys = p.physics
            loc = phys.location
            vel = phys.velocity
            ang = phys.angular_velocity
            rot = phys.rotation
            p_pos.append((float(loc.x), float(loc.y), float(loc.z)))
            p_vel.append((float(vel.x), float(vel.y), float(vel.z)))
            p_ang.append((float(ang.x), float(ang.y), float(ang.z)))
            p_rot.append(rotator_to_rotmat(float(rot.pitch), float(rot.yaw), float(rot.roll)))
            p_rolls.append(float(rot.roll))
            p_teams.append(int(p.team))
            p_air_states.append(int(p.air_state))
            p_dodge_to.append(float(p.dodge_timeout))
            dt_demo = float(p.demolished_timeout)
            p_demo_to.append(dt_demo)
            is_dem = bool(getattr(p, "is_demolished", dt_demo >= 0.0)) or (dt_demo >= 0.0)
            p_demoed.append(is_dem)
            p_last_inputs.append(_normalize_controls(getattr(p, "last_input", None)))

        dt_ticks = self._infer_elapsed_ticks(packet, elapsed_ticks)
        teams_tuple = tuple(p_teams)
        is_reset = self._detect_global_reset(
            packet, p_pos, p_demoed, teams_tuple, ball_pos, dt_ticks
        )

        mi = getattr(packet, "match_info", None)
        cur_phase = (
            int(getattr(mi, "match_phase", RLBotMatchPhase.Active))
            if mi is not None
            else RLBotMatchPhase.Active
        )
        cur_frame = getattr(mi, "frame_num", None) if mi is not None else None
        cur_sec = getattr(mi, "seconds_elapsed", None) if mi is not None else None

        if (
            dt_ticks == 0
            and self._initialized
            and self._last_state is not None
            and len(self._cars) == n_players
            and self._car_teams == teams_tuple
            and ((not is_reset) or cur_phase == self._prev_match_phase)
        ):
            return self._last_state

        cold_start = False
        if not self._initialized or len(self._cars) != n_players or self._car_teams != teams_tuple:
            self._cars = [_CarMechState() for _ in range(n_players)]
            self._car_teams = teams_tuple
            cold_start = True
            self._initialized = True
        elif is_reset:
            for st in self._cars:
                st.reset_mechanics()
            cold_start = True

        actor_cars: list[ActorCarState] = []
        for i, p in enumerate(players):
            st = self._cars[i]
            fwd, right, up = p_rot[i]
            ctrl_steps = (
                self._expand_control_steps(ego_controls, p_last_inputs[i], max(1, dt_ticks))
                if i == target_ego
                else [p_last_inputs[i]] * max(1, dt_ticks)
            )
            self._reconcile_car_with_packet(
                st,
                p,
                air_state=p_air_states[i],
                dodge_timeout=p_dodge_to[i],
                pos=p_pos[i],
                vel=p_vel[i],
                ang_vel=p_ang[i],
                fwd=fwd,
                up=up,
                roll=p_rolls[i],
                is_demoed=p_demoed[i],
                ctrl_steps=ctrl_steps,
                last_input=p_last_inputs[i],
                cold_start=cold_start,
            )

            demo_timer = max(0.0, p_demo_to[i]) if p_demoed[i] else 0.0
            has_fj_base = st.is_on_ground or (
                (not st.has_flipped)
                and (not st.has_double_jumped)
                and (float(st.air_time_since_jump) < float(_F32_DOUBLEJUMP_MAX_DELAY))
            )
            auto_flip_eligible = (
                (not has_fj_base)
                and (not st.is_on_ground)
                and (abs(p_rolls[i]) > float(_F32_CAR_AUTOFLIP_ROLL_THRESH))
                and (p_pos[i][2] < 75.0)
                and (abs(p_vel[i][2]) < 120.0)
            )
            actor_cars.append(
                ActorCarState(
                    team=p_teams[i],
                    pos=p_pos[i],
                    vel=p_vel[i],
                    ang_vel=p_ang[i],
                    forward=fwd,
                    right=right,
                    up=up,
                    boost=float(p.boost),
                    is_on_ground=st.is_on_ground,
                    has_jumped=st.has_jumped,
                    has_double_jumped=st.has_double_jumped,
                    has_flipped=st.has_flipped,
                    is_jumping=st.is_jumping,
                    is_flipping=st.is_flipping,
                    is_auto_flipping=st.is_auto_flipping,
                    is_supersonic=bool(p.is_supersonic),
                    is_demoed=p_demoed[i],
                    demo_respawn_timer=demo_timer,
                    jump_time=float(st.jump_time),
                    flip_time=float(st.flip_time),
                    air_time_since_jump=float(st.air_time_since_jump),
                    handbrake_val=float(st.handbrake_val),
                    last_controls=p_last_inputs[i],
                    auto_flip_eligible=auto_flip_eligible,
                )
            )

        pad_map = self._resolve_pad_map()
        pkt_pads = packet.boost_pads
        if len(pkt_pads) != NUM_BOOST_PADS:
            raise ValueError(f"Expected {NUM_BOOST_PADS} boost pads in packet, got {len(pkt_pads)}")
        actor_pads: list[ActorBoostPadState] = []
        for c_idx in range(NUM_BOOST_PADS):
            ps = pkt_pads[pad_map[c_idx]]
            is_big = SOCCAR_BOOST_PADS_IS_BIG[c_idx]
            is_active = bool(ps.is_active)
            if is_active:
                cooldown = 0.0
            else:
                total = BOOST_PAD_COOLDOWN_BIG if is_big else BOOST_PAD_COOLDOWN_SMALL
                cooldown = max(0.0, total - float(ps.timer))
            actor_pads.append(
                ActorBoostPadState(
                    is_active=is_active,
                    cooldown=cooldown,
                    is_big=is_big,
                    pos=(
                        float(SOCCAR_BOOST_PADS_POS[c_idx, 0]),
                        float(SOCCAR_BOOST_PADS_POS[c_idx, 1]),
                        float(SOCCAR_BOOST_PADS_POS[c_idx, 2]),
                    ),
                )
            )

        self._prev_ball_pos = ball_pos
        self._prev_frame_num = None if cur_frame is None else int(cur_frame)
        self._prev_seconds_elapsed = None if cur_sec is None else float(cur_sec)
        self._prev_match_phase = cur_phase

        state = ActorGameState(
            ball=ActorBallState(pos=ball_pos, vel=ball_vel, ang_vel=ball_ang),
            cars=tuple(actor_cars),
            boost_pads=tuple(actor_pads),
            tick_count=0 if cur_frame is None else int(cur_frame),
        )
        self._last_state = state
        return state


__all__ = [
    "BOOST_PAD_COOLDOWN_BIG",
    "BOOST_PAD_COOLDOWN_SMALL",
    "CANON_TO_RLBOT_PAD_ORDER",
    "ENTITY_COUNT",
    "ENTITY_DIM",
    "MAX_CARS",
    "NUM_ACTIONS",
    "NUM_BOOST_PADS",
    "RLBOT_TO_CANON_PAD_ORDER",
    "RLBotAirState",
    "RLBotBallInfo",
    "RLBotBoostPadInfo",
    "RLBotBoostPadState",
    "RLBotControllerState",
    "RLBotFieldInfo",
    "RLBotGamePacket",
    "RLBotMatchInfo",
    "RLBotMatchPhase",
    "RLBotPhysics",
    "RLBotPlayerInfo",
    "RLBotRotator",
    "RLBotV5StateAdapter",
    "RLBotVector2",
    "RLBotVector3",
    "RocketSimStateAdapter",
    "SOCCAR_BOOST_PADS_IS_BIG",
    "SOCCAR_BOOST_PADS_POS",
    "SOCCAR_PAD_SWAP_TEAMS",
    "ActorBallState",
    "ActorBoostPadState",
    "ActorCarState",
    "ActorControlsState",
    "ActorGameState",
    "build_action_mask_from_actor_state",
    "build_entity_obs_from_actor_state",
    "build_rlbot_pad_index_map",
    "default_rlbot_field_info",
    "rotator_to_rotmat",
    "rotmat_to_euler",
]
