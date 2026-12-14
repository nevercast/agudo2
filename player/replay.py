"""Recorded match replay container with compact NumPy frame store, O(log T) touch index & gzipped persistence."""
from __future__ import annotations

import bisect
import gzip
import json
import math
import threading
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


# Bit flags packed into uint16 per car per frame
_F_TEAM = 1 << 0
_F_CTRL_BOOST = 1 << 1
_F_CTRL_JUMP = 1 << 2
_F_CTRL_HB = 1 << 3
_F_IS_BOOSTING = 1 << 4
_F_ON_GROUND = 1 << 5
_F_HAS_FLIP = 1 << 6
_F_HAS_FLIPPED = 1 << 7
_F_IS_FLIPPING = 1 << 8
_F_WORLD_CONTACT = 1 << 9
_F_BALL_TOUCHED = 1 << 10
_F_IS_DEMOED = 1 << 11


class _CompactFrameStore(Sequence):
    """Columnar NumPy-backed frame list (~400 B/frame vs ~35 KB/frame in Python dicts = ~90x less RAM).

    Presents a full list-compatible Sequence interface (len, indexing, slicing, iteration, append, extend)
    while storing zero per-frame Python dicts on the heap (eliminating Windows Memory Compression storms
    and Python Gen-2 GC pauses on 8 GB machines). Any non-standard synthetic frame falls back transparently
    to a sparse raw-dict override table.
    """

    def __init__(self, initial_cap: int = 256) -> None:
        self._n: int = 0
        self._cap: int = max(64, int(initial_cap))
        self._num_cars: int = -1
        self._pad_len: int = 34

        self._t = np.zeros(self._cap, dtype=np.float32)
        self._ball = np.zeros((self._cap, 9), dtype=np.float32)  # pos(3), vel(3), ang_vel(3)
        self._cars_f: np.ndarray | None = None   # (cap, C, 21) float32: phys(15) + ctrl(5) + boost(1)
        self._cars_fl: np.ndarray | None = None  # (cap, C) uint16 bitmask
        self._pads = np.zeros(self._cap, dtype=np.uint64)
        self._sb_scores = np.zeros((self._cap, 2), dtype=np.int16)
        self._sb_time = np.zeros(self._cap, dtype=np.float32)
        self._frame_flags = np.zeros(self._cap, dtype=np.uint8)  # bit0=is_ot, bit1=ball_hidden, bit2=has_raw

        # Deduplicated string / stats tables + sparse goal celebration refs
        self._hud_table: list[str] = [""]
        self._hud_map: dict[str, int] = {"": 0}
        self._hud_idx = np.zeros(self._cap, dtype=np.uint16)

        self._stats_table: list[list[dict[str, int]] | None] = [None]
        self._stats_map: dict[tuple[tuple[int, int, int, int], ...], int] = {}
        self._stats_idx = np.zeros(self._cap, dtype=np.uint16)

        self._goal_cels: dict[int, dict[str, Any]] = {}
        self._raw_overrides: dict[int, dict[str, Any]] = {}

    def _grow(self, min_cap: int) -> None:
        new_cap = self._cap
        while new_cap < min_cap:
            new_cap = max(new_cap * 2, 256)
        old_n = self._n

        def _resize(arr: np.ndarray) -> np.ndarray:
            out = np.empty((new_cap,) + arr.shape[1:], dtype=arr.dtype)
            if old_n > 0:
                out[:old_n] = arr[:old_n]
            return out

        self._t = _resize(self._t)
        self._ball = _resize(self._ball)
        if self._cars_f is not None:
            self._cars_f = _resize(self._cars_f)
        if self._cars_fl is not None:
            self._cars_fl = _resize(self._cars_fl)
        self._pads = _resize(self._pads)
        self._sb_scores = _resize(self._sb_scores)
        self._sb_time = _resize(self._sb_time)
        self._frame_flags = _resize(self._frame_flags)
        self._hud_idx = _resize(self._hud_idx)
        self._stats_idx = _resize(self._stats_idx)
        self._cap = new_cap

    def _is_packable(self, frame: dict[str, Any]) -> bool:
        if "ball_phys" not in frame or "cars" not in frame or "scoreboard" not in frame:
            return False
        cars = frame["cars"]
        if not isinstance(cars, list):
            return False
        c_len = len(cars)
        if self._num_cars >= 0 and c_len != self._num_cars:
            return False
        pads = frame.get("boost_pad_states")
        if pads is not None and len(pads) > 64:
            return False
        if c_len > 0:
            c0 = cars[0]
            if not isinstance(c0, dict) or "phys" not in c0 or "controls" not in c0:
                return False
        return True

    def append(self, frame: dict[str, Any]) -> None:
        idx = self._n
        if idx >= self._cap:
            self._grow(idx + 1)

        if not self._is_packable(frame):
            self._t[idx] = float(frame.get("t", 0.0))
            self._frame_flags[idx] = 4  # has_raw
            self._raw_overrides[idx] = frame
            self._n = idx + 1
            return

        cars = frame["cars"]
        c_len = len(cars)
        if self._num_cars < 0:
            self._num_cars = c_len
            self._cars_f = np.zeros((self._cap, c_len, 21), dtype=np.float32)
            self._cars_fl = np.zeros((self._cap, c_len), dtype=np.uint16)
            pads_init = frame.get("boost_pad_states")
            self._pad_len = len(pads_init) if pads_init is not None else 34

        self._t[idx] = float(frame.get("t", 0.0))
        bp = frame["ball_phys"]
        bpos = bp.get("pos") or (0.0, 0.0, 93.15)
        bvel = bp.get("vel") or (0.0, 0.0, 0.0)
        bang = bp.get("ang_vel") or (0.0, 0.0, 0.0)
        b_row = self._ball[idx]
        b_row[0], b_row[1], b_row[2] = bpos[0], bpos[1], bpos[2]
        b_row[3], b_row[4], b_row[5] = bvel[0], bvel[1], bvel[2]
        b_row[6], b_row[7], b_row[8] = bang[0], bang[1], bang[2]

        cf = self._cars_f[idx]
        cfl = self._cars_fl[idx]
        for ci, c in enumerate(cars):
            ph = c["phys"]
            ct = c["controls"]
            r = cf[ci]
            p_ = ph["pos"]
            v_ = ph["vel"]
            a_ = ph["ang_vel"]
            f_ = ph["forward"]
            u_ = ph["up"]
            r[0], r[1], r[2] = p_[0], p_[1], p_[2]
            r[3], r[4], r[5] = v_[0], v_[1], v_[2]
            r[6], r[7], r[8] = a_[0], a_[1], a_[2]
            r[9], r[10], r[11] = f_[0], f_[1], f_[2]
            r[12], r[13], r[14] = u_[0], u_[1], u_[2]
            r[15] = ct.get("throttle", 0.0)
            r[16] = ct.get("steer", 0.0)
            r[17] = ct.get("pitch", 0.0)
            r[18] = ct.get("yaw", 0.0)
            r[19] = ct.get("roll", 0.0)
            r[20] = c.get("boost_amount", 0.0)

            fl = 0
            if c.get("team_num", 0):
                fl |= _F_TEAM
            if ct.get("boost"):
                fl |= _F_CTRL_BOOST
            if ct.get("jump"):
                fl |= _F_CTRL_JUMP
            if ct.get("handbrake"):
                fl |= _F_CTRL_HB
            if c.get("is_boosting"):
                fl |= _F_IS_BOOSTING
            if c.get("on_ground"):
                fl |= _F_ON_GROUND
            if c.get("has_flip"):
                fl |= _F_HAS_FLIP
            if c.get("has_flipped_or_double_jumped"):
                fl |= _F_HAS_FLIPPED
            if c.get("is_flipping"):
                fl |= _F_IS_FLIPPING
            if c.get("world_contact"):
                fl |= _F_WORLD_CONTACT
            if c.get("ball_touched"):
                fl |= _F_BALL_TOUCHED
            if c.get("is_demoed"):
                fl |= _F_IS_DEMOED
            cfl[ci] = fl

        pads = frame.get("boost_pad_states") or ()
        pmask = 0
        for pi, active in enumerate(pads):
            if active:
                pmask |= 1 << pi
        self._pads[idx] = pmask

        sb = frame["scoreboard"]
        self._sb_scores[idx, 0] = int(sb.get("score_blue", 0))
        self._sb_scores[idx, 1] = int(sb.get("score_orange", 0))
        self._sb_time[idx] = float(sb.get("time_left", 0.0))

        ff = 0
        if sb.get("is_overtime"):
            ff |= 1
        if frame.get("ball_hidden"):
            ff |= 2
        self._frame_flags[idx] = ff

        hud = frame.get("hud") or ""
        if hud:
            hi = self._hud_map.get(hud)
            if hi is None:
                hi = len(self._hud_table)
                self._hud_table.append(hud)
                self._hud_map[hud] = hi
            self._hud_idx[idx] = hi
        else:
            self._hud_idx[idx] = 0

        gc_obj = frame.get("goal_celebration")
        if gc_obj is not None:
            self._goal_cels[idx] = gc_obj

        pstats = frame.get("player_stats")
        if pstats is not None:
            skey = tuple(
                (int(s.get("goals", 0)), int(s.get("assists", 0)), int(s.get("saves", 0)), int(s.get("shots", 0)))
                for s in pstats
            )
            si = self._stats_map.get(skey)
            if si is None:
                si = len(self._stats_table)
                self._stats_table.append([dict(s) for s in pstats])
                self._stats_map[skey] = si
            self._stats_idx[idx] = si
        else:
            self._stats_idx[idx] = 0

        self._n = idx + 1

    def extend(self, frames: list[dict[str, Any]]) -> None:
        if not frames:
            return
        need = self._n + len(frames)
        if need > self._cap:
            self._grow(need)
        for fr in frames:
            self.append(fr)

    def last_t(self, fps: float) -> float:
        if self._n == 0:
            return 0.0
        idx = self._n - 1
        if self._frame_flags[idx] & 4:
            fr = self._raw_overrides[idx]
            return float(fr.get("t", idx / max(fps, 1.0)))
        return float(self._t[idx])

    def _unpack_one(self, idx: int) -> dict[str, Any]:
        ff = int(self._frame_flags[idx])
        if ff & 4:
            return self._raw_overrides[idx]

        b = self._ball[idx].tolist()
        cars_out: list[dict[str, Any]] = []
        if self._num_cars > 0 and self._cars_f is not None and self._cars_fl is not None:
            cf_list = self._cars_f[idx].tolist()
            cfl_list = self._cars_fl[idx].tolist()
            for ci in range(self._num_cars):
                r = cf_list[ci]
                fl = cfl_list[ci]
                cars_out.append(
                    {
                        "team_num": 1 if (fl & _F_TEAM) else 0,
                        "phys": {
                            "pos": [r[0], r[1], r[2]],
                            "vel": [r[3], r[4], r[5]],
                            "ang_vel": [r[6], r[7], r[8]],
                            "forward": [r[9], r[10], r[11]],
                            "up": [r[12], r[13], r[14]],
                        },
                        "controls": {
                            "throttle": r[15],
                            "steer": r[16],
                            "pitch": r[17],
                            "yaw": r[18],
                            "roll": r[19],
                            "boost": bool(fl & _F_CTRL_BOOST),
                            "jump": bool(fl & _F_CTRL_JUMP),
                            "handbrake": bool(fl & _F_CTRL_HB),
                        },
                        "boost_amount": r[20],
                        "is_boosting": bool(fl & _F_IS_BOOSTING),
                        "on_ground": bool(fl & _F_ON_GROUND),
                        "has_flip": bool(fl & _F_HAS_FLIP),
                        "has_flipped_or_double_jumped": bool(fl & _F_HAS_FLIPPED),
                        "is_flipping": bool(fl & _F_IS_FLIPPING),
                        "world_contact": bool(fl & _F_WORLD_CONTACT),
                        "ball_touched": bool(fl & _F_BALL_TOUCHED),
                        "is_demoed": bool(fl & _F_IS_DEMOED),
                    }
                )

        pmask = int(self._pads[idx])
        pad_states = [bool((pmask >> pi) & 1) for pi in range(self._pad_len)]
        frame: dict[str, Any] = {
            "t": round(float(self._t[idx]), 5),
            "ball_phys": {
                "pos": [b[0], b[1], b[2]],
                "vel": [b[3], b[4], b[5]],
                "ang_vel": [b[6], b[7], b[8]],
            },
            "cars": cars_out,
            "boost_pad_states": pad_states,
            "scoreboard": {
                "score_blue": int(self._sb_scores[idx, 0]),
                "score_orange": int(self._sb_scores[idx, 1]),
                "time_left": round(float(self._sb_time[idx]), 2),
                "is_overtime": bool(ff & 1),
            },
        }
        hi = int(self._hud_idx[idx])
        if hi:
            frame["hud"] = self._hud_table[hi]
        if ff & 2:
            frame["ball_hidden"] = True
        gc_obj = self._goal_cels.get(idx)
        if gc_obj is not None:
            frame["goal_celebration"] = gc_obj
        si = int(self._stats_idx[idx])
        if si:
            frame["player_stats"] = self._stats_table[si]
        return frame

    def __len__(self) -> int:
        return self._n

    def __bool__(self) -> bool:
        return self._n > 0

    def __getitem__(self, item: int | slice) -> Any:
        if isinstance(item, slice):
            start, stop, step = item.indices(self._n)
            return [self._unpack_one(i) for i in range(start, stop, step)]
        idx = int(item)
        if idx < 0:
            idx += self._n
        if idx < 0 or idx >= self._n:
            raise IndexError(idx)
        return self._unpack_one(idx)

    def trim_to_fit(self) -> None:
        """Shrink over-allocated capacity down to exact frame count once buffering completes."""
        if self._n >= self._cap or self._n == 0:
            return
        n = self._n
        self._t = np.ascontiguousarray(self._t[:n])
        self._ball = np.ascontiguousarray(self._ball[:n])
        if self._cars_f is not None:
            self._cars_f = np.ascontiguousarray(self._cars_f[:n])
        if self._cars_fl is not None:
            self._cars_fl = np.ascontiguousarray(self._cars_fl[:n])
        self._pads = np.ascontiguousarray(self._pads[:n])
        self._sb_scores = np.ascontiguousarray(self._sb_scores[:n])
        self._sb_time = np.ascontiguousarray(self._sb_time[:n])
        self._frame_flags = np.ascontiguousarray(self._frame_flags[:n])
        self._hud_idx = np.ascontiguousarray(self._hud_idx[:n])
        self._stats_idx = np.ascontiguousarray(self._stats_idx[:n])
        self._cap = n

    def approx_nbytes(self) -> int:
        total = (
            self._t.nbytes
            + self._ball.nbytes
            + self._pads.nbytes
            + self._sb_scores.nbytes
            + self._sb_time.nbytes
            + self._frame_flags.nbytes
            + self._hud_idx.nbytes
            + self._stats_idx.nbytes
        )
        if self._cars_f is not None:
            total += self._cars_f.nbytes
        if self._cars_fl is not None:
            total += self._cars_fl.nbytes
        return int(total)


@dataclass
class PlayerInfo:
    slot_index: int
    team: int  # 0 = Blue, 1 = Orange
    bot_id: str
    display_name: str
    steps: int | None = None
    elo: float | None = None
    category: str = ""


@dataclass
class GoalMarker:
    video_time: float
    scorer_team: int  # 0 = Blue, 1 = Orange
    scorer_name: str
    score_blue: int
    score_orange: int
    clock_text: str
    is_overtime: bool = False
    ball_speed_kph: float = 0.0


@dataclass
class MatchReplay:
    """Self-contained RocketSim v3 match replay supporting live background buffering & video playback."""

    fps: float
    map_name: str
    seed: int
    regulation_seconds: float
    num_blue: int
    num_orange: int
    players: list[PlayerInfo] = field(default_factory=list)
    goals: list[GoalMarker] = field(default_factory=list)
    final_score_blue: int = 0
    final_score_orange: int = 0
    went_overtime: bool = False
    sim_elapsed_seconds: float = 0.0
    frames: Any = field(default_factory=_CompactFrameStore)
    is_complete: bool = True
    estimated_duration: float = 0.0
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False, compare=False)
    # Incremental O(1)-append / O(log T)-query touch & segment-boundary index for Auto Director lookahead
    _touch_times: list[float] = field(default_factory=list, init=False, repr=False, compare=False)
    _touch_records: list[tuple[int, float, tuple[int, ...]]] = field(default_factory=list, init=False, repr=False, compare=False)
    _segment_end_times: list[float] = field(default_factory=list, init=False, repr=False, compare=False)
    _goal_times: list[float] = field(default_factory=list, init=False, repr=False, compare=False)
    _goal_records: list[tuple[float, int | None, int]] = field(default_factory=list, init=False, repr=False, compare=False)
    _goal_banner_meta: list[tuple[int, str, float]] = field(default_factory=list, init=False, repr=False, compare=False)
    _last_ball_state: tuple[float, float, float, float, float, float, bool, bool] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.frames, _CompactFrameStore):
            raw_frames = list(self.frames) if self.frames else []
            store = _CompactFrameStore(initial_cap=max(256, len(raw_frames)))
            for idx, fr in enumerate(raw_frames):
                store.append(fr)
                self._index_frame_locked(idx, fr)
            self.frames = store
        elif len(self.frames) > 0:
            for idx in range(len(self.frames)):
                self._index_frame_locked(idx, self.frames[idx])

    def _index_frame_locked(self, frame_idx: int, frame: dict[str, Any]) -> None:
        """Incrementally index ball touches (explicit + Δv proximity fallback) and goal/reset boundaries."""
        ft = float(frame.get("t", frame_idx / max(self.fps, 1.0)))
        ball = frame.get("ball_phys") or frame.get("ball") or {}
        bpos = ball.get("pos") or (0.0, 0.0, 93.15)
        bvel = ball.get("vel") or (0.0, 0.0, 0.0)
        bx, by, bz = float(bpos[0]), float(bpos[1]), float(bpos[2])
        bvx, bvy, bvz = float(bvel[0]), float(bvel[1]), float(bvel[2])
        ball_hidden = bool(frame.get("ball_hidden", False))
        goal_cel = frame.get("goal_celebration")
        in_goal_cel = isinstance(goal_cel, dict) and bool(goal_cel)

        prev = self._last_ball_state
        is_teleport = False
        if prev is not None:
            pbx, pby, pbz, pbvx, pbvy, pbvz, prev_hidden, prev_cel = prev
            # Detect goal crossing (start of goal celebration)
            if in_goal_cel and not prev_cel:
                self._segment_end_times.append(ft)
                s_idx_raw = goal_cel.get("scorer_idx")
                s_idx = int(s_idx_raw) if s_idx_raw is not None else None
                if s_idx is None:
                    sname = str(goal_cel.get("scorer") or "")
                    for p in self.players:
                        if p.display_name == sname:
                            s_idx = p.slot_index
                            break
                s_team = int(goal_cel.get("team", 0))
                s_name = str(goal_cel.get("scorer") or "")
                s_kph = float(goal_cel.get("speed_kph", 0.0) or 0.0)
                self._goal_times.append(ft)
                self._goal_records.append((ft, s_idx, s_team))
                self._goal_banner_meta.append((s_team, s_name, s_kph))
            elif ball_hidden and not prev_hidden:
                self._segment_end_times.append(ft)
            elif (not ball_hidden) and (not prev_hidden):
                dx, dy, dz = bx - pbx, by - pby, bz - pbz
                if (dx * dx + dy * dy + dz * dz) > (900.0 * 900.0):
                    is_teleport = True
                    self._segment_end_times.append(ft)

        # Record ball touches while ball is live (not hidden/celebration/teleport)
        if not ball_hidden and not in_goal_cel and not is_teleport:
            cars = frame.get("cars") or ()
            touchers: list[int] = []
            for ci, c in enumerate(cars):
                if c.get("ball_touched"):
                    touchers.append(ci)
            # Legacy replay & wheel-only flip-reset fallback: sudden ball Δv while a non-demoed car is right on the ball
            if not touchers and prev is not None and not prev[6] and not prev[7]:
                dvx, dvy, dvz = bvx - prev[3], bvy - prev[4], bvz - prev[5]
                dv = math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)
                if dv > 280.0:
                    best_ci = -1
                    best_d2 = 215.0 * 215.0
                    for ci, c in enumerate(cars):
                        if c.get("is_demoed"):
                            continue
                        ph = c.get("phys")
                        cp = (ph.get("pos") if isinstance(ph, dict) else None) or c.get("pos") or (0.0, 0.0, 0.0)
                        cdx = float(cp[0]) - bx
                        cdy = float(cp[1]) - by
                        cdz = float(cp[2]) - bz
                        d2 = cdx * cdx + cdy * cdy + cdz * cdz
                        if d2 < best_d2:
                            best_d2 = d2
                            best_ci = ci
                    if best_ci >= 0:
                        touchers.append(best_ci)
            if touchers:
                self._touch_times.append(ft)
                self._touch_records.append((frame_idx, ft, tuple(touchers)))

        self._last_ball_state = (bx, by, bz, bvx, bvy, bvz, ball_hidden, in_goal_cel)

    def append_frame(self, frame: dict[str, Any]) -> None:
        with self._lock:
            idx = len(self.frames)
            self.frames.append(frame)
            self._index_frame_locked(idx, frame)

    def append_frames_batch(
        self,
        frames: list[dict[str, Any]],
        *,
        goals: list[GoalMarker] | None = None,
        estimated_duration: float | None = None,
    ) -> None:
        with self._lock:
            if frames:
                base = len(self.frames)
                self.frames.extend(frames)
                for offset, fr in enumerate(frames):
                    self._index_frame_locked(base + offset, fr)
            if goals:
                self.goals.extend(goals)
                last_g = goals[-1]
                self.final_score_blue = last_g.score_blue
                self.final_score_orange = last_g.score_orange
            if estimated_duration is not None:
                self.estimated_duration = float(estimated_duration)

    def append_goal(self, goal: GoalMarker) -> None:
        with self._lock:
            self.goals.append(goal)
            self.final_score_blue = goal.score_blue
            self.final_score_orange = goal.score_orange

    def mark_complete(
        self,
        *,
        final_score_blue: int,
        final_score_orange: int,
        went_overtime: bool,
        sim_elapsed_seconds: float,
    ) -> None:
        with self._lock:
            self.final_score_blue = int(final_score_blue)
            self.final_score_orange = int(final_score_orange)
            self.went_overtime = bool(went_overtime)
            self.sim_elapsed_seconds = float(sim_elapsed_seconds)
            if isinstance(self.frames, _CompactFrameStore):
                self.frames.trim_to_fit()
            self.is_complete = True

    def query_director_lookahead(self, video_time: float, horizon: float = 3.5) -> dict[str, Any]:
        """O(log T) lookahead query for Auto Director: next touches, prev touch, and upcoming goal inside current segment."""
        def _query() -> dict[str, Any]:
            t = float(video_time)
            buf_t = self.frames.last_t(self.fps) if isinstance(self.frames, _CompactFrameStore) else (
                float(self.frames[-1].get("t", (len(self.frames) - 1) / max(self.fps, 1.0))) if self.frames else 0.0
            )
            # Find the end of the current play segment (next goal celebration / reset / end of buffer)
            seg_i = bisect.bisect_right(self._segment_end_times, t + 1e-4)
            seg_end_t = self._segment_end_times[seg_i] if seg_i < len(self._segment_end_times) else buf_t
            max_t = min(seg_end_t, t + max(0.2, float(horizon)))

            # Previous touch (strictly <= t, inside the same segment)
            prev_seg_start = self._segment_end_times[seg_i - 1] if seg_i > 0 else -1.0
            ti = bisect.bisect_right(self._touch_times, t + 1e-4)
            prev_touch_t: float | None = None
            prev_touchers: tuple[int, ...] = ()
            if ti > 0:
                _, pt, ptouch = self._touch_records[ti - 1]
                if pt > prev_seg_start:
                    prev_touch_t = pt
                    prev_touchers = ptouch

            # Next up to 3 touches inside [t, max_t]
            upcoming: list[tuple[float, tuple[int, ...]]] = []
            k = ti
            n_t = len(self._touch_records)
            while k < n_t and len(upcoming) < 3:
                _, nt, ntouch = self._touch_records[k]
                if nt > max_t + 1e-4:
                    break
                upcoming.append((nt, ntouch))
                k += 1

            # Upcoming goal right at the end of this segment (within horizon)
            upcoming_goal: tuple[float, int | None, int] | None = None
            upcoming_goal_meta: tuple[int, str, float] | None = None
            gi = bisect.bisect_right(self._goal_times, t - 1e-4)
            if gi < len(self._goal_records):
                gt, gs_idx, gs_team = self._goal_records[gi]
                if gt <= min(seg_end_t + 0.05, t + max(0.2, float(horizon))):
                    upcoming_goal = (gt, gs_idx, gs_team)
                    if gi < len(self._goal_banner_meta):
                        upcoming_goal_meta = self._goal_banner_meta[gi]

            return {
                "t": t,
                "buffered_headroom": max(0.0, buf_t - t),
                "is_complete": self.is_complete,
                "segment_end_t": seg_end_t,
                "prev_touch_t": prev_touch_t,
                "prev_touchers": prev_touchers,
                "upcoming_touches": upcoming,
                "upcoming_goal": upcoming_goal,
                "upcoming_goal_meta": upcoming_goal_meta,
                "seed": self.seed,
            }

        if self.is_complete:
            return _query()
        with self._lock:
            return _query()

    def frame_count(self) -> int:
        if self.is_complete:
            return len(self.frames)
        with self._lock:
            return len(self.frames)

    def get_frame(self, idx: int) -> dict[str, Any]:
        if self.is_complete:
            return self.frames[idx]
        with self._lock:
            return self.frames[idx]

    def get_frames_slice(self, start: int, end_exclusive: int) -> list[dict[str, Any]]:
        if self.is_complete:
            return list(self.frames[start:end_exclusive])
        with self._lock:
            return list(self.frames[start:end_exclusive])

    def goals_snapshot(self) -> list[GoalMarker]:
        if self.is_complete:
            return self.goals
        with self._lock:
            return list(self.goals)

    @property
    def buffered_duration(self) -> float:
        if isinstance(self.frames, _CompactFrameStore):
            if self.is_complete:
                return self.frames.last_t(self.fps)
            with self._lock:
                return self.frames.last_t(self.fps)
        if self.is_complete:
            if not self.frames:
                return 0.0
            return float(self.frames[-1].get("t", (len(self.frames) - 1) / max(self.fps, 1.0)))
        with self._lock:
            if not self.frames:
                return 0.0
            return float(self.frames[-1].get("t", (len(self.frames) - 1) / max(self.fps, 1.0)))

    @property
    def duration(self) -> float:
        return self.buffered_duration

    @property
    def timeline_duration(self) -> float:
        buf = self.buffered_duration
        if self.is_complete:
            return buf
        return max(buf, float(self.estimated_duration), 1.0)

    @property
    def matchup_label(self) -> str:
        return f"{self.num_blue}v{self.num_orange}"

    def frame_index_for_time(self, t: float) -> int:
        if self.is_complete:
            n = len(self.frames)
            if n == 0:
                return 0
            idx = int(t * self.fps)
            return max(0, min(n - 1, idx))
        with self._lock:
            n = len(self.frames)
            if n == 0:
                return 0
            idx = int(t * self.fps)
            return max(0, min(n - 1, idx))

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "format": "agudo2_replay_v1",
                "fps": float(self.fps),
                "map_name": self.map_name,
                "seed": int(self.seed),
                "regulation_seconds": float(self.regulation_seconds),
                "num_blue": int(self.num_blue),
                "num_orange": int(self.num_orange),
                "players": [asdict(p) for p in self.players],
                "goals": [asdict(g) for g in self.goals],
                "final_score_blue": int(self.final_score_blue),
                "final_score_orange": int(self.final_score_orange),
                "went_overtime": bool(self.went_overtime),
                "sim_elapsed_seconds": float(self.sim_elapsed_seconds),
                "frames": list(self.frames),
            }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MatchReplay":
        frames = list(data.get("frames", []))
        fps = float(data.get("fps", 60.0))
        dur = float(frames[-1].get("t", (len(frames) - 1) / max(fps, 1.0))) if frames else 0.0
        rep = cls(
            fps=fps,
            map_name=str(data.get("map_name", "obsidian")),
            seed=int(data.get("seed", 1)),
            regulation_seconds=float(data.get("regulation_seconds", 300.0)),
            num_blue=int(data.get("num_blue", 1)),
            num_orange=int(data.get("num_orange", 1)),
            players=[PlayerInfo(**p) for p in data.get("players", [])],
            goals=[GoalMarker(**g) for g in data.get("goals", [])],
            final_score_blue=int(data.get("final_score_blue", 0)),
            final_score_orange=int(data.get("final_score_orange", 0)),
            went_overtime=bool(data.get("went_overtime", False)),
            sim_elapsed_seconds=float(data.get("sim_elapsed_seconds", 0.0)),
            frames=frames,
            is_complete=True,
            estimated_duration=dur,
        )
        if isinstance(rep.frames, _CompactFrameStore):
            rep.frames.trim_to_fit()
        return rep

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), separators=(",", ":")).encode("utf-8")
        with gzip.open(out, "wb", compresslevel=4) as f:
            f.write(payload)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "MatchReplay":
        import gc

        p = Path(path)
        with gzip.open(p, "rb") as f:
            data = json.loads(f.read().decode("utf-8"))
        rep = cls.from_dict(data)
        data.clear()
        del data
        gc.collect()
        return rep
