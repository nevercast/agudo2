"""Recorded match replay container with thread-safe live streaming buffer & gzipped persistence."""
from __future__ import annotations

import gzip
import json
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

    def append_frame(self, frame: dict[str, Any]) -> None:
        with self._lock:
            self.frames.append(frame)

    def append_frames_batch(
        self,
        frames: list[dict[str, Any]],
        *,
        goals: list[GoalMarker] | None = None,
        estimated_duration: float | None = None,
    ) -> None:
        with self._lock:
            if frames:
                self.frames.extend(frames)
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

    def frame_count(self) -> int:
        with self._lock:
            return len(self.frames)

    def get_frame(self, idx: int) -> dict[str, Any]:
        with self._lock:
            return self.frames[idx]

    def get_frames_slice(self, start: int, end_exclusive: int) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.frames[start:end_exclusive])

    def goals_snapshot(self) -> list[GoalMarker]:
        with self._lock:
            return list(self.goals)

    @property
    def buffered_duration(self) -> float:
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
