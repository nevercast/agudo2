"""Deterministic ReplayDriver supporting live background buffering & smooth seeking."""
from __future__ import annotations

from typing import Any

from player.replay import MatchReplay


class ReplayDriver:
    """Controls play/pause, playback speed, live-buffer tracking, and seeking over a MatchReplay."""

    SPEED_OPTIONS: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0, 4.0)
    REBUFFER_RESUME_SECONDS: float = 0.95

    def __init__(self, *, lookahead_horizon: float = 3.5) -> None:
        self.replay: MatchReplay | None = None
        self.play_time: float = 0.0
        self.playing: bool = False
        self.buffering: bool = False
        self.speed: float = 1.0
        self._applied_idx: int = -1
        self.lookahead_horizon: float = max(0.5, float(lookahead_horizon))

    @property
    def buffered_duration(self) -> float:
        return self.replay.buffered_duration if self.replay is not None else 0.0

    @property
    def duration(self) -> float:
        return self.buffered_duration

    @property
    def timeline_duration(self) -> float:
        return self.replay.timeline_duration if self.replay is not None else 0.0

    @property
    def is_complete(self) -> bool:
        return bool(self.replay.is_complete) if self.replay is not None else True

    @property
    def frame_interval(self) -> float:
        if self.replay is None or self.replay.fps <= 0.0:
            return 1.0 / 60.0
        return 1.0 / float(self.replay.fps)

    def load(self, replay: MatchReplay, renderer: Any = None, *, autoplay: bool = True) -> None:
        import player.vis  # noqa: F401
        import state_manager

        self.replay = replay
        self.play_time = 0.0
        self.playing = bool(autoplay and (replay.frame_count() > 1 or not replay.is_complete))
        self.buffering = False
        self.speed = 1.0
        self._applied_idx = -1

        state_manager.player_names = [p.display_name for p in replay.players]
        state_manager.player_teams = [p.team for p in replay.players]
        state_manager.player_meta = [
            {
                "name": p.display_name,
                "team": p.team,
                "bot_id": p.bot_id,
                "steps": p.steps,
                "elo": p.elo,
                "category": p.category,
            }
            for p in replay.players
        ]
        state_manager.forced_spectate_idx = None

        if renderer is not None and replay.map_name:
            try:
                if getattr(renderer, "ctx", None) is not None and renderer.map_name != replay.map_name:
                    renderer.set_map(replay.map_name, save=False)
            except Exception:
                pass

        self.seek(0.0, renderer=renderer)

    def set_playing(self, playing: bool) -> None:
        if self.replay is None or self.replay.frame_count() == 0:
            self.playing = False
            self.buffering = False
            return
        if playing and self.replay.is_complete and self.play_time >= max(0.0, self.buffered_duration - 1e-3):
            self.seek(0.0)
        self.playing = bool(playing)
        if not self.playing:
            self.buffering = False

    def toggle_play(self, renderer: Any = None) -> bool:
        if self.replay is None or self.replay.frame_count() == 0:
            self.playing = False
            self.buffering = False
            return False
        if not self.playing and self.replay.is_complete and self.play_time >= max(0.0, self.buffered_duration - 1e-3):
            self.seek(0.0, renderer=renderer)
            self.playing = True
        else:
            self.playing = not self.playing
        if not self.playing:
            self.buffering = False
        return self.playing

    def set_speed(self, speed: float) -> None:
        self.speed = max(0.1, min(8.0, float(speed)))

    def seek(self, target_time: float, renderer: Any = None) -> None:
        """Jump cleanly to `target_time` (clamped to buffered frames) without stale trails/events."""
        import player.vis  # noqa: F401
        import events as rl_events
        import state_manager

        if self.replay is None or self.replay.frame_count() == 0:
            return

        max_t = self.buffered_duration
        t = max(0.0, min(max_t, float(target_time)))
        self.play_time = t
        self.buffering = False
        dt_f = self.frame_interval
        idx = self.replay.frame_index_for_time(t)

        state_manager.reset_state()
        state_manager.set_sim_time(t)

        start_idx = max(0, idx - 2)
        chunk = self.replay.get_frames_slice(start_idx, idx + 1)
        with state_manager.global_state_mutex:
            for offset, fr in enumerate(chunk):
                k = start_idx + offset
                ft = float(fr.get("t", k * dt_f))
                state_manager.apply_frame_dict(fr, ft, dt_f)
            rl_events.event_queue.clear()

        self._applied_idx = idx
        state_manager.director_lookahead = self.replay.query_director_lookahead(t, horizon=self.lookahead_horizon)
        if renderer is not None:
            renderer.reset_transient_fx()
            renderer._car_cam_offset_smooth = None
            renderer._car_cam_dir_smooth = None
            if hasattr(renderer, "reset_director_state"):
                renderer.reset_director_state()

    def advance(self, real_dt: float, renderer: Any = None) -> bool:
        """Advance playback by `real_dt * speed` seconds. Returns True when a completed replay finishes."""
        import player.vis  # noqa: F401
        import state_manager

        if self.replay is None or self.replay.frame_count() == 0:
            return False

        if not self.playing:
            self.buffering = False
            state_manager.set_sim_time(self.play_time)
            return False

        buf_dur = self.buffered_duration
        complete = self.replay.is_complete
        if self.buffering:
            # Hysteresis: stay paused at the buffer edge until enough headroom accumulates (prevents frame-by-frame stutter)
            if (not complete) and (buf_dur - self.play_time) < self.REBUFFER_RESUME_SECONDS:
                state_manager.set_sim_time(self.play_time)
                return False
            self.buffering = False

        step_s = max(0.0, min(0.1, float(real_dt))) * self.speed
        new_time = self.play_time + step_s
        reached_end = False

        if new_time >= buf_dur:
            new_time = buf_dur
            if complete:
                self.playing = False
                self.buffering = False
                reached_end = True
            else:
                # Hit the leading edge of the live CPU simulation buffer — hold until headroom rebuilds
                self.buffering = True
        else:
            self.buffering = False

        self.play_time = new_time
        dt_f = self.frame_interval
        target_idx = self.replay.frame_index_for_time(new_time)

        if target_idx < self._applied_idx or (target_idx - self._applied_idx) > int(self.replay.fps * 0.75):
            self.seek(new_time, renderer=renderer)
            return reached_end

        state_manager.set_sim_time(new_time)
        if target_idx > self._applied_idx:
            chunk = self.replay.get_frames_slice(self._applied_idx + 1, target_idx + 1)
            with state_manager.global_state_mutex:
                for offset, fr in enumerate(chunk):
                    k = self._applied_idx + 1 + offset
                    ft = float(fr.get("t", k * dt_f))
                    state_manager.apply_frame_dict(fr, ft, dt_f)
            self._applied_idx = target_idx

        state_manager.director_lookahead = self.replay.query_director_lookahead(new_time, horizon=self.lookahead_horizon)
        return reached_end

    def skip_by(self, delta_seconds: float, renderer: Any = None) -> None:
        if self.replay is None:
            return
        self.seek(self.play_time + float(delta_seconds), renderer=renderer)

    def jump_prev_goal(self, renderer: Any = None, *, lead_in_seconds: float = 4.0) -> bool:
        if self.replay is None:
            return False
        goals = self.replay.goals_snapshot()
        if not goals:
            return False
        candidates = [g for g in goals if max(0.0, g.video_time - lead_in_seconds) < self.play_time - 0.75]
        if not candidates:
            target = max(0.0, goals[0].video_time - lead_in_seconds)
        else:
            target = max(0.0, candidates[-1].video_time - lead_in_seconds)
        self.seek(target, renderer=renderer)
        return True

    def jump_next_goal(self, renderer: Any = None, *, lead_in_seconds: float = 4.0) -> bool:
        if self.replay is None:
            return False
        for g in self.replay.goals_snapshot():
            t_start = max(0.0, g.video_time - lead_in_seconds)
            if t_start > self.play_time + 0.5:
                self.seek(t_start, renderer=renderer)
                return True
        return False
