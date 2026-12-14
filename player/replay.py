"""Recorded match replay container with thread-safe live streaming buffer, O(log T) touch index & gzipped persistence."""
from __future__ import annotations

import bisect
import gzip
import json
import math
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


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
    frames: list[dict[str, Any]] = field(default_factory=list)
    is_complete: bool = True
    estimated_duration: float = 0.0
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False, compare=False)
    # Incremental O(1)-append / O(log T)-query touch & segment-boundary index for Auto Director lookahead
    _touch_times: list[float] = field(default_factory=list, init=False, repr=False, compare=False)
    _touch_records: list[tuple[int, float, tuple[int, ...]]] = field(default_factory=list, init=False, repr=False, compare=False)
    _segment_end_times: list[float] = field(default_factory=list, init=False, repr=False, compare=False)
    _goal_times: list[float] = field(default_factory=list, init=False, repr=False, compare=False)
    _goal_records: list[tuple[float, int | None, int]] = field(default_factory=list, init=False, repr=False, compare=False)
    _last_ball_state: tuple[float, float, float, float, float, float, bool, bool] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.frames:
            for idx, fr in enumerate(self.frames):
                self._index_frame_locked(idx, fr)

    def _index_frame_locked(self, frame_idx: int, frame: dict[str, Any]) -> None:
        """Incrementally index ball touches (explicit + Δv proximity fallback) and goal/reset boundaries."""
        ft = float(frame.get("t", frame_idx / max(self.fps, 1.0)))
        ball = frame.get("ball") or {}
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
                self._goal_times.append(ft)
                self._goal_records.append((ft, s_idx, s_team))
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
                        cp = c.get("pos") or (0.0, 0.0, 0.0)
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
            self.is_complete = True

    def query_director_lookahead(self, video_time: float, horizon: float = 3.5) -> dict[str, Any]:
        """O(log T) lookahead query for Auto Director: next touches, prev touch, and upcoming goal inside current segment."""
        def _query() -> dict[str, Any]:
            t = float(video_time)
            buf_t = float(self.frames[-1].get("t", (len(self.frames) - 1) / max(self.fps, 1.0))) if self.frames else 0.0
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
            gi = bisect.bisect_right(self._goal_times, t - 1e-4)
            if gi < len(self._goal_records):
                gt, gs_idx, gs_team = self._goal_records[gi]
                if gt <= min(seg_end_t + 0.05, t + max(0.2, float(horizon))):
                    upcoming_goal = (gt, gs_idx, gs_team)

            return {
                "t": t,
                "buffered_headroom": max(0.0, buf_t - t),
                "is_complete": self.is_complete,
                "segment_end_t": seg_end_t,
                "prev_touch_t": prev_touch_t,
                "prev_touchers": prev_touchers,
                "upcoming_touches": upcoming,
                "upcoming_goal": upcoming_goal,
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
            return self.frames[start:end_exclusive]
        with self._lock:
            return list(self.frames[start:end_exclusive])

    def goals_snapshot(self) -> list[GoalMarker]:
        if self.is_complete:
            return self.goals
        with self._lock:
            return list(self.goals)

    @property
    def buffered_duration(self) -> float:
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
        return cls(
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

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), separators=(",", ":")).encode("utf-8")
        with gzip.open(out, "wb", compresslevel=4) as f:
            f.write(payload)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "MatchReplay":
        p = Path(path)
        with gzip.open(p, "rb") as f:
            data = json.loads(f.read().decode("utf-8"))
        return cls.from_dict(data)
