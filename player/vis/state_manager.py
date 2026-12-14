"""Local offline replay state manager (all UDP/network/pose-editor code stripped)."""
from __future__ import annotations

from threading import Lock
from typing import Any

from states import GameState


class StateManager:
    def __init__(self) -> None:
        self.state: GameState = GameState()


global_state_manager = StateManager()
global_state_mutex = Lock()

# HUD overlays populated directly by the local ReplayDriver (no network sockets)
hud_text: str = ""
scoreboard: dict[str, Any] | None = None
forced_spectate_idx: int | None = None
player_names: list[str] = []
player_teams: list[int] = []
player_meta: list[dict[str, Any]] = []
player_stats: list[dict[str, int]] = []
goal_info: dict[str, Any] | None = None
# Next-touch & segment lookahead populated by ReplayDriver for Auto Director (None when unavailable)
director_lookahead: dict[str, Any] | None = None

# Deterministic virtual simulation clock (offset by 1000.0 so age checks against 0.0 start clean)
CLOCK_BASE: float = 1000.0
_sim_time: float = CLOCK_BASE


def sim_now() -> float:
    """Return current playback timestamp on the renderer's virtual clock."""
    return _sim_time


def set_sim_time(video_seconds: float) -> float:
    """Set virtual clock to `CLOCK_BASE + video_seconds`."""
    global _sim_time
    _sim_time = CLOCK_BASE + max(0.0, float(video_seconds))
    return _sim_time


def is_input_captured() -> bool:
    return False


def is_pose_edit_allowed() -> bool:
    return False


pose_cam = None
edit_mode = False


def apply_frame_dict(frame: dict[str, Any], frame_time: float, frame_interval: float) -> None:
    """Apply a recorded replay frame dict directly to the live GameState and event detector."""
    import events as rl_events

    global hud_text, scoreboard, player_stats, goal_info

    st = global_state_manager.state
    st.read_from_json(frame)
    st.recv_interval = max(float(frame_interval), 1e-4)
    st.recv_time = CLOCK_BASE + float(frame_time)

    scoreboard = frame.get("scoreboard")
    hud_text = str(frame.get("hud", "") or "")
    ps = frame.get("player_stats")
    if ps is not None:
        player_stats = ps
    gc = frame.get("goal_celebration")
    if isinstance(gc, dict) and ("scorer" in gc or "speed_kph" in gc):
        goal_info = gc
    elif not frame.get("ball_hidden", False):
        goal_info = None
    rl_events.g_detector.process(frame, st.boost_pad_locations, CLOCK_BASE + float(frame_time))


def reset_state() -> None:
    """Clear state, overlays, and event detector (used on seek or loading a new match)."""
    import events as rl_events

    global hud_text, scoreboard, player_stats, goal_info, director_lookahead
    with global_state_mutex:
        global_state_manager.state = GameState()
        hud_text = ""
        scoreboard = None
        player_stats = []
        goal_info = None
        director_lookahead = None
        rl_events.event_queue.clear()
        rl_events.g_detector = rl_events.EventDetector()
