"""Main PyQt5 application window: Match Setup -> RocketSim v3 CPU Simulation -> BeautifulVis Video Player."""
from __future__ import annotations

import gc
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal

from player.bot_registry import REPO_ROOT, discover_bots, load_display_name_overrides
from player.match_engine import MatchConfig, MatchProgress
from player.playback_ui import PlayerTopBar, VideoTransportBar
from player.replay import MatchReplay
from player.replay_driver import ReplayDriver
from player.setup_ui import MatchSetupWidget, ModelLibraryDialog, SimulationProgressWidget
from player.sim_process import PersistentSimProcess
from player.video_export import export_replay_mp4, find_ffmpeg


class _SimWorker(QThread):
    """Drives the warm isolated child simulation process and streams frame chunks into MatchReplay."""

    progress_sig = pyqtSignal(object)  # MatchProgress
    ready_sig = pyqtSignal(object)     # MatchReplay (emitted as soon as initial buffer is ready)
    finished_sig = pyqtSignal(object)  # MatchReplay
    failed_sig = pyqtSignal(str)
    cancelled_sig = pyqtSignal()

    def __init__(
        self,
        sim_proc: PersistentSimProcess,
        config: MatchConfig,
        repo_root: Path | None = None,
        *,
        buffer_ahead_seconds: float = 1.5,
    ) -> None:
        super().__init__()
        self.sim_proc = sim_proc
        self.config = config
        self.repo_root = repo_root
        self.buffer_ahead_seconds = buffer_ahead_seconds
        self._cancel_local = threading.Event()

    def cancel(self) -> None:
        self._cancel_local.set()
        self.sim_proc.cancel_current()

    def run(self) -> None:
        repo_str = str(self.repo_root) if self.repo_root is not None else None
        replay: MatchReplay | None = None
        terminal_emitted = False

        try:
            job_id = self.sim_proc.start_job(self.config, repo_str, float(self.buffer_ahead_seconds))
            if self._cancel_local.is_set():
                self.sim_proc.cancel_current()
            recv_conn = self.sim_proc.out_recv

            while True:
                if self._cancel_local.is_set():
                    self.sim_proc.cancel_current()
                if recv_conn is None or not recv_conn.poll(0.05):
                    if not self.sim_proc.is_alive():
                        break
                    continue

                while True:
                    try:
                        msg = recv_conn.recv()
                    except EOFError:
                        msg = None
                    if msg is None:
                        break
                    tag = msg[0]
                    if tag == "boot_ok":
                        continue
                    if tag == "boot_error":
                        terminal_emitted = True
                        self.failed_sig.emit(str(msg[1]))
                        break
                    # Ignore any trailing messages from a previously cancelled job
                    if len(msg) < 2 or msg[1] != job_id:
                        if not recv_conn.poll(0.0):
                            break
                        continue

                    if tag == "progress":
                        self.progress_sig.emit(msg[2])
                    elif tag == "init":
                        meta = msg[2]
                        replay = MatchReplay(
                            fps=float(meta["fps"]),
                            map_name=str(meta["map_name"]),
                            seed=int(meta["seed"]),
                            regulation_seconds=float(meta["regulation_seconds"]),
                            num_blue=int(meta["num_blue"]),
                            num_orange=int(meta["num_orange"]),
                            players=list(meta["players"]),
                            is_complete=False,
                            estimated_duration=float(meta["estimated_duration"]),
                        )
                    elif tag == "chunk":
                        if replay is not None:
                            replay.append_frames_batch(
                                msg[2],
                                goals=msg[3],
                                estimated_duration=float(msg[4]),
                            )
                    elif tag == "ready":
                        if replay is not None and not self._cancel_local.is_set():
                            self.ready_sig.emit(replay)
                    elif tag == "done":
                        if replay is not None:
                            replay.mark_complete(
                                final_score_blue=int(msg[2]),
                                final_score_orange=int(msg[3]),
                                went_overtime=bool(msg[4]),
                                sim_elapsed_seconds=float(msg[5]),
                            )
                        terminal_emitted = True
                        if self._cancel_local.is_set():
                            self.cancelled_sig.emit()
                        elif replay is not None:
                            self.finished_sig.emit(replay)
                        break
                    elif tag == "cancelled":
                        terminal_emitted = True
                        self.cancelled_sig.emit()
                        break
                    elif tag == "error":
                        terminal_emitted = True
                        self.failed_sig.emit(str(msg[2]))
                        break

                    if not recv_conn.poll(0.0):
                        break

                if terminal_emitted:
                    break

            if not terminal_emitted:
                if self._cancel_local.is_set():
                    self.cancelled_sig.emit()
                else:
                    self.failed_sig.emit("Simulation worker exited unexpectedly.")
        except Exception as exc:
            import traceback

            traceback.print_exc()
            if not terminal_emitted:
                self.failed_sig.emit(f"{type(exc).__name__}: {exc}")


EXPORT_PRESETS: dict[str, dict[str, int | str]] = {
    "low": {"width": 1280, "height": 720, "fps": 30, "msaa": 2, "label": "Low — Fast (720p · 30 FPS · 2x MSAA)"},
    "medium": {"width": 1280, "height": 720, "fps": 60, "msaa": 4, "label": "Medium — Balanced (720p · 60 FPS · 4x MSAA)"},
    "high": {"width": 1920, "height": 1080, "fps": 60, "msaa": 4, "label": "High — Crisp (1080p · 60 FPS · 4x MSAA)"},
}


class _ExportOptionsDialog(QtWidgets.QDialog):
    """Compact dark dialog to choose MP4 export preset, resolution, FPS, and MSAA."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export MP4 Settings")
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.setModal(True)
        self.setMinimumWidth(390)
        self.setStyleSheet(
            """
            QDialog { background: #141820; color: #E2E8F0; }
            QLabel { color: #CBD5E1; font-size: 12px; }
            QComboBox {
                background: #1F2633; color: #F1F5F9; border: 1px solid #334155;
                border-radius: 5px; padding: 5px 8px; font-size: 12px;
            }
            QComboBox QAbstractItemView {
                background: #1B212C; color: #F1F5F9; border: 1px solid #334155;
                selection-background-color: #2563EB; selection-color: #FFFFFF; outline: 0;
            }
            QPushButton {
                background: #1F2633; color: #E2E8F0; border: 1px solid #334155;
                border-radius: 5px; padding: 6px 14px; font-size: 12px; font-weight: 600;
            }
            QPushButton:hover { background: #2C3648; }
            """
        )

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        title = QtWidgets.QLabel("MP4 Export Options")
        title.setStyleSheet("font-size: 15px; font-weight: 700; color: #F8FAFC;")
        lay.addWidget(title)

        form = QtWidgets.QFormLayout()
        form.setSpacing(8)

        self.preset_combo = QtWidgets.QComboBox()
        for key in ("low", "medium", "high"):
            self.preset_combo.addItem(str(EXPORT_PRESETS[key]["label"]), key)
        self.preset_combo.currentIndexChanged.connect(self._apply_preset)
        form.addRow("Preset:", self.preset_combo)

        self.res_combo = QtWidgets.QComboBox()
        self.res_combo.addItem("960 × 540 (540p)", "960x540")
        self.res_combo.addItem("1280 × 720 (720p)", "1280x720")
        self.res_combo.addItem("1920 × 1080 (1080p)", "1920x1080")
        form.addRow("Resolution:", self.res_combo)

        self.fps_combo = QtWidgets.QComboBox()
        self.fps_combo.addItem("30 FPS (2x faster)", 30)
        self.fps_combo.addItem("60 FPS (Smooth)", 60)
        form.addRow("Frame Rate:", self.fps_combo)

        self.msaa_combo = QtWidgets.QComboBox()
        self.msaa_combo.addItem("Off (0x)", 0)
        self.msaa_combo.addItem("2x MSAA", 2)
        self.msaa_combo.addItem("4x MSAA", 4)
        form.addRow("Anti-Aliasing:", self.msaa_combo)

        lay.addLayout(form)

        note = QtWidgets.QLabel("Uses async GPU→FFmpeg pipeline + multi-threaded H.264 (veryfast).")
        note.setStyleSheet("color: #94A3B8; font-size: 11px;")
        lay.addWidget(note)

        btns = QtWidgets.QHBoxLayout()
        btns.addStretch(1)
        cancel_btn = QtWidgets.QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(cancel_btn)

        ok_btn = QtWidgets.QPushButton("Choose File && Export")
        ok_btn.setStyleSheet(
            "QPushButton { background: #2563EB; color: #FFFFFF; border: none; border-radius: 5px; "
            "padding: 6px 14px; font-size: 12px; font-weight: 700; }"
            "QPushButton:hover { background: #3B82F6; }"
        )
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self.accept)
        btns.addWidget(ok_btn)
        lay.addLayout(btns)

        self._apply_preset()

    def _apply_preset(self) -> None:
        key = str(self.preset_combo.currentData() or "low")
        p = EXPORT_PRESETS[key]
        res_idx = self.res_combo.findData(f"{int(p['width'])}x{int(p['height'])}")
        if res_idx >= 0:
            self.res_combo.setCurrentIndex(res_idx)
        fps_idx = self.fps_combo.findData(int(p["fps"]))
        if fps_idx >= 0:
            self.fps_combo.setCurrentIndex(fps_idx)
        msaa_idx = self.msaa_combo.findData(int(p["msaa"]))
        if msaa_idx >= 0:
            self.msaa_combo.setCurrentIndex(msaa_idx)

    def selected_options(self) -> dict[str, Any]:
        w_str, h_str = str(self.res_combo.currentData() or "1280x720").split("x")
        return {
            "quality_preset": str(self.preset_combo.currentData() or "low"),
            "width": int(w_str),
            "height": int(h_str),
            "fps": int(self.fps_combo.currentData()),
            "msaa": int(self.msaa_combo.currentData()),
        }


class _ExportWorker(QThread):
    """Exports the current MatchReplay to an MP4 video off the GUI thread."""

    progress_sig = pyqtSignal(float, str)
    finished_sig = pyqtSignal(str)
    failed_sig = pyqtSignal(str)
    cancelled_sig = pyqtSignal()

    def __init__(
        self,
        replay: MatchReplay,
        out_path: str,
        *,
        width: int,
        height: int,
        fps: int,
        quality_preset: str,
        msaa: int,
        map_name: str,
        auto_cam: bool,
        spectate_idx: int,
        cam_manual: bool | None,
    ) -> None:
        super().__init__()
        self.replay = replay
        self.out_path = out_path
        self.width = width
        self.height = height
        self.fps = fps
        self.quality_preset = quality_preset
        self.msaa = msaa
        self.map_name = map_name
        self.auto_cam = auto_cam
        self.spectate_idx = spectate_idx
        self.cam_manual = cam_manual
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        try:
            path = export_replay_mp4(
                self.replay,
                self.out_path,
                width=self.width,
                height=self.height,
                fps=self.fps,
                quality_preset=self.quality_preset,
                msaa=self.msaa,
                map_name=self.map_name,
                auto_cam=self.auto_cam,
                spectate_idx=self.spectate_idx,
                cam_manual=self.cam_manual,
                progress_cb=self.progress_sig.emit,
                cancel_check=self._cancel.is_set,
            )
            self.finished_sig.emit(str(path))
        except InterruptedError:
            self.cancelled_sig.emit()
        except Exception as exc:
            import traceback

            traceback.print_exc()
            self.failed_sig.emit(f"{type(exc).__name__}: {exc}")


class _VideoPlayerPage(QtWidgets.QWidget):
    """Full BeautifulVis 3D playback page with top bar, GL viewport, settings dialog, and transport bar."""

    back_to_setup = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.driver = ReplayDriver()
        self.gl_widget = None
        self.settings_dialog = None
        self._hud_overlay_label = None
        self._hud_visible = False
        self._was_playing_before_scrub = False
        self._last_tick_wall = time.perf_counter()
        self._last_status_sync_wall = 0.0
        self._last_audio_active: bool | None = None
        self._paint_scheduled = False
        self._frame_period = 1.0 / 60.0
        self._next_frame_deadline = 0.0
        self._export_worker: _ExportWorker | None = None

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.top_bar = PlayerTopBar()
        self.top_bar.new_match_clicked.connect(self._on_back)
        self.top_bar.camera_selected.connect(self._on_camera_selected)
        self.top_bar.ball_cam_toggled.connect(self._on_ball_cam_toggle)
        self.top_bar.map_selected.connect(self._on_map_selected)
        self.top_bar.settings_clicked.connect(self._on_toggle_settings)
        self.top_bar.save_replay_clicked.connect(self._on_save_replay)
        self.top_bar.export_mp4_clicked.connect(self._on_export_mp4)
        lay.addWidget(self.top_bar)

        self.viewport_host = QtWidgets.QWidget()
        self.viewport_host.setStyleSheet("background: #000000;")
        self.viewport_layout = QtWidgets.QVBoxLayout(self.viewport_host)
        self.viewport_layout.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.viewport_host, 1)

        self.transport = VideoTransportBar()
        self.transport.play_pause_clicked.connect(self._on_play_pause)
        self.transport.skip_clicked.connect(self._on_skip)
        self.transport.prev_goal_clicked.connect(self._on_prev_goal)
        self.transport.next_goal_clicked.connect(self._on_next_goal)
        self.transport.goal_jump_clicked.connect(self._on_goal_jump)
        self.transport.speed_changed.connect(self._on_speed_changed)
        self.transport.seek_requested.connect(self._on_seek)
        self.transport.scrub_started.connect(self._on_scrub_started)
        self.transport.scrub_finished.connect(self._on_scrub_finished)
        lay.addWidget(self.transport)

        self.render_timer = QTimer(self)
        self.render_timer.setTimerType(Qt.PreciseTimer)
        self.render_timer.timeout.connect(self._on_frame_tick)

    def ensure_gl_initialized(self) -> None:
        if self.gl_widget is not None:
            return
        import player.vis  # noqa: F401
        import ui as vis_ui
        from renderer import QRSVGLWidget

        app = QtWidgets.QApplication.instance()
        if app is not None:
            vis_ui.update_scaling_factor(app)

        screen = app.primaryScreen() if app is not None else None
        self.gl_widget = QRSVGLWidget(screen)
        self.gl_widget.setCursor(Qt.PointingHandCursor)
        self.gl_widget.on_left_click = self._on_play_pause
        self.gl_widget.on_right_click = self._on_right_click_camera
        self.gl_widget.on_before_paint = self._on_before_paint
        self.gl_widget.on_after_paint = self._on_after_paint
        self.gl_widget.renderer.show_phys_hud = False
        self.viewport_layout.addWidget(self.gl_widget)

        # Floating collapsible telemetry HUD overlay (toggled with H)
        self._hud_overlay_label = QtWidgets.QLabel(self.gl_widget)
        self._hud_overlay_label.setStyleSheet(
            "background: rgba(12, 16, 24, 185); color: #E2E8F0; border: 1px solid #334155; "
            "border-radius: 6px; padding: 8px 10px; font-family: Consolas, monospace; font-size: 11px;"
        )
        self._hud_overlay_label.move(12, 12)
        self._hud_overlay_label.setVisible(self._hud_visible)

    def _set_audio_active(self, active: bool) -> None:
        if self.gl_widget is None:
            return
        audio = getattr(self.gl_widget.renderer, "audio", None)
        if audio is None:
            return
        active = bool(active)
        if self._last_audio_active is not active:
            self._last_audio_active = active
            audio.set_active(active)

    def _schedule_next_paint(self) -> None:
        if self._paint_scheduled or self.gl_widget is None or not self.isVisible():
            return
        win = self.window()
        if win is None or win.isMinimized():
            return
        if not self.driver.playing or self.driver.replay is None:
            return
        self._paint_scheduled = True
        # Deadline-locked 60 Hz pacing: averages exact 16.667 ms (no 17 ms beat-frequency judder)
        # while ALWAYS sleeping >= 2 ms between frames so the main thread yields the GIL cleanly to
        # the audio pump thread and avoids 0 ms Intel GL/kernel spin loops.
        now = time.perf_counter()
        period = self._frame_period
        if self._next_frame_deadline <= 0.0 or now > self._next_frame_deadline + period:
            self._next_frame_deadline = now + period
        else:
            self._next_frame_deadline += period
        wait_ms = max(2, int(round((self._next_frame_deadline - now) * 1000.0)))
        QTimer.singleShot(wait_ms, self._trigger_vsync_paint)

    def _trigger_vsync_paint(self) -> None:
        self._paint_scheduled = False
        if self.gl_widget is not None and self.isVisible() and self.driver.playing:
            win = self.window()
            if win is not None and not win.isMinimized():
                self.gl_widget.update()

    def load_replay(self, replay: MatchReplay) -> None:
        self.ensure_gl_initialized()
        assert self.gl_widget is not None

        self._pending_map = replay.map_name
        self._last_audio_active = None
        self._paint_scheduled = False
        self._next_frame_deadline = 0.0
        try:
            app = QtWidgets.QApplication.instance()
            hz = max(float(sc.refreshRate()) for sc in app.screens()) if app is not None else 60.0
            if hz < 30.0:
                hz = 60.0
        except Exception:
            hz = 60.0
        self._frame_period = 1.0 / min(hz, 60.0)
        self.top_bar.load_replay(replay)
        self.transport.load_replay(replay)
        self.driver.load(replay, renderer=self.gl_widget.renderer, autoplay=True)
        self.top_bar.sync_camera(self.gl_widget.renderer.current_camera_ui_key())
        self._last_tick_wall = time.perf_counter()

        # Lightweight 100 ms housekeeping/fallback timer (handles buffering/minimized/paused recovery;
        # active smooth playback is driven by deadline-locked 60 Hz paintGL() via _on_after_paint).
        self.render_timer.start(100)
        self.transport.update_state(self.driver.play_time, self.driver.playing)
        self.gl_widget.update()

    def pause_and_stop_timer(self) -> None:
        self.driver.set_playing(False)
        self.render_timer.stop()
        self._paint_scheduled = False
        self._next_frame_deadline = 0.0
        self._last_audio_active = None
        if self.gl_widget is not None:
            audio = getattr(self.gl_widget.renderer, "audio", None)
            if audio is not None:
                audio.set_active(False)
                audio.stop_all()

    def close_audio(self) -> None:
        if self.gl_widget is not None:
            audio = getattr(self.gl_widget.renderer, "audio", None)
            if audio is not None and hasattr(audio, "close"):
                audio.close()

    def refresh_player_display_names(self, repo_root: Path | None = None) -> None:
        """Apply updated Model Library display names live to the currently loaded replay & HUD."""
        rep = self.driver.replay
        if rep is None:
            return
        by_id = {s.bot_id: s.display_name for s in discover_bots(repo_root)}
        overrides = load_display_name_overrides()
        changed = False
        for p in rep.players:
            new_name = overrides.get(p.bot_id) or by_id.get(p.bot_id)
            if new_name and new_name != p.display_name:
                p.display_name = new_name
                changed = True
        if not changed:
            return
        import player.vis  # noqa: F401
        import state_manager

        state_manager.player_names = [p.display_name for p in rep.players]
        for idx, p in enumerate(rep.players):
            if idx < len(state_manager.player_meta):
                state_manager.player_meta[idx]["name"] = p.display_name
        # Preserve current camera selection while updating dropdown labels
        cur_cam = self.top_bar.cam_combo.currentData()
        self.top_bar.load_replay(rep)
        if cur_cam is not None:
            pos = self.top_bar.cam_combo.findData(cur_cam)
            if pos >= 0:
                self.top_bar.cam_combo.blockSignals(True)
                self.top_bar.cam_combo.setCurrentIndex(pos)
                self.top_bar.cam_combo.blockSignals(False)
        if self.gl_widget is not None:
            self.gl_widget.update()

    def _on_before_paint(self) -> None:
        """Advance replay time right inside VSync-paced paintGL() so frame cadence locks to display VBlank."""
        if self.gl_widget is None or not self.isVisible():
            return
        now = time.perf_counter()
        real_dt = max(0.0, min(0.1, now - self._last_tick_wall))
        self._last_tick_wall = now

        # Apply desired map once GL context is live
        if (
            self.driver.replay is not None
            and getattr(self.gl_widget.renderer, "ctx", None) is not None
            and getattr(self, "_pending_map", None) is not None
        ):
            target_map = self._pending_map
            self._pending_map = None
            if target_map != self.gl_widget.renderer.map_name:
                self.gl_widget.renderer.set_map(target_map, save=False)

        if self.driver.playing:
            self.driver.advance(real_dt, renderer=self.gl_widget.renderer)

        rep = self.driver.replay
        if rep is not None:
            self.transport.sync_replay(
                rep,
                self.driver.play_time,
                playing=self.driver.playing,
                buffering=self.driver.buffering,
            )
            if (not rep.is_complete) and (now - self._last_status_sync_wall) >= 0.2:
                self._last_status_sync_wall = now
                self.top_bar.update_buffer_status(rep)

        win = self.window()
        win_active = win is not None and not win.isMinimized()
        self._set_audio_active(bool(self.driver.playing and not self.driver.buffering and win_active))

    def _on_after_paint(self) -> None:
        if self._hud_overlay_label is not None and self._hud_visible and self.gl_widget is not None:
            txt = getattr(self.gl_widget.renderer, "last_ui_text", "")
            if txt:
                self._hud_overlay_label.setText(txt.strip())
                self._hud_overlay_label.adjustSize()
        self._schedule_next_paint()

    def _on_frame_tick(self) -> None:
        """100 ms housekeeping & resume fallback (handles un-minimizing, buffering recovery, and live progress)."""
        if self.gl_widget is None or not self.isVisible():
            return
        now = time.perf_counter()
        rep = self.driver.replay
        if rep is not None:
            if (not rep.is_complete) and (now - self._last_status_sync_wall) >= 0.2:
                self._last_status_sync_wall = now
                self.top_bar.update_buffer_status(rep)
            self.transport.sync_replay(
                rep,
                self.driver.play_time,
                playing=self.driver.playing,
                buffering=self.driver.buffering,
            )

        win = self.window()
        win_active = win is not None and not win.isMinimized()
        self._set_audio_active(bool(self.driver.playing and not self.driver.buffering and win_active))
        if win_active and self.driver.playing and not self._paint_scheduled:
            # Kick the VSync paint loop back into motion after un-minimizing or buffering pause
            self._last_tick_wall = now
            self.gl_widget.update()

    def notify_buffer_complete(self) -> None:
        rep = self.driver.replay
        if rep is not None:
            self.top_bar.update_buffer_status(rep)
            self.transport.sync_replay(
                rep,
                self.driver.play_time,
                playing=self.driver.playing,
                buffering=self.driver.buffering,
            )

    def _on_back(self) -> None:
        self.pause_and_stop_timer()
        if self.settings_dialog is not None and self.settings_dialog.isVisible():
            self.settings_dialog.hide()
        self.back_to_setup.emit()

    def _on_play_pause(self) -> None:
        renderer = self.gl_widget.renderer if self.gl_widget is not None else None
        self.driver.toggle_play(renderer=renderer)
        self._last_tick_wall = time.perf_counter()
        self.transport.update_state(self.driver.play_time, self.driver.playing)
        self._set_audio_active(bool(self.driver.playing and not self.driver.buffering))
        if self.gl_widget is not None:
            self.gl_widget.update()

    def _on_skip(self, delta_s: float) -> None:
        renderer = self.gl_widget.renderer if self.gl_widget is not None else None
        self.driver.skip_by(delta_s, renderer=renderer)
        self.transport.update_state(self.driver.play_time, self.driver.playing)
        if self.gl_widget is not None:
            self.gl_widget.update()

    def _on_prev_goal(self) -> None:
        renderer = self.gl_widget.renderer if self.gl_widget is not None else None
        if self.driver.jump_prev_goal(renderer=renderer):
            self.transport.update_state(self.driver.play_time, self.driver.playing)
            if self.gl_widget is not None:
                self.gl_widget.update()

    def _on_next_goal(self) -> None:
        renderer = self.gl_widget.renderer if self.gl_widget is not None else None
        if self.driver.jump_next_goal(renderer=renderer):
            self.transport.update_state(self.driver.play_time, self.driver.playing)
            if self.gl_widget is not None:
                self.gl_widget.update()

    def _on_goal_jump(self, target_t: float) -> None:
        renderer = self.gl_widget.renderer if self.gl_widget is not None else None
        self.driver.seek(target_t, renderer=renderer)
        self.driver.set_playing(True)
        self._last_tick_wall = time.perf_counter()
        self.transport.update_state(self.driver.play_time, self.driver.playing)
        if self.gl_widget is not None:
            self.gl_widget.update()

    def _on_speed_changed(self, speed: float) -> None:
        self.driver.set_speed(speed)

    def _on_scrub_started(self) -> None:
        self._was_playing_before_scrub = self.driver.playing
        self.driver.set_playing(False)

    def _on_seek(self, target_t: float) -> None:
        renderer = self.gl_widget.renderer if self.gl_widget is not None else None
        self.driver.seek(target_t, renderer=renderer)
        self.transport.update_state(self.driver.play_time, self.driver.playing)
        if self.gl_widget is not None:
            self.gl_widget.update()

    def _on_scrub_finished(self, target_t: float) -> None:
        renderer = self.gl_widget.renderer if self.gl_widget is not None else None
        self.driver.seek(target_t, renderer=renderer)
        if self._was_playing_before_scrub:
            self.driver.set_playing(True)
            self._last_tick_wall = time.perf_counter()
        self.transport.update_state(self.driver.play_time, self.driver.playing)
        if self.gl_widget is not None:
            self.gl_widget.update()

    def _on_camera_selected(self, mode) -> None:
        if self.gl_widget is None:
            return
        r = self.gl_widget.renderer
        r.set_camera_mode(mode)
        self.gl_widget.update()

    def _on_right_click_camera(self) -> None:
        if self.gl_widget is not None:
            self.top_bar.sync_camera(self.gl_widget.renderer.current_camera_ui_key())

    def _on_ball_cam_toggle(self) -> None:
        if self.gl_widget is None:
            return
        r = self.gl_widget.renderer
        cur = getattr(r, "cam_manual", None)
        if cur is None:
            r.cam_manual = True
        elif cur is True:
            r.cam_manual = False
        else:
            r.cam_manual = None
        self.top_bar.sync_ball_cam(r.cam_manual)
        self.gl_widget.update()

    def _on_map_selected(self, map_key: str) -> None:
        if self.gl_widget is None:
            return
        r = self.gl_widget.renderer
        if getattr(r, "ctx", None) is not None and r.map_name != map_key:
            r.set_map(map_key, save=False)
            self.gl_widget.update()
        else:
            self._pending_map = map_key

    def _on_toggle_settings(self) -> None:
        if self.gl_widget is None:
            return
        if self.settings_dialog is None:
            import player.vis  # noqa: F401
            from ui import QEditConfigWidget

            dlg = QtWidgets.QDialog(self)
            dlg.setWindowTitle("BeautifulVis HUD, Camera & Graphics Settings")
            dlg.setWindowFlags(dlg.windowFlags() & ~Qt.WindowContextHelpButtonHint)
            v = QtWidgets.QVBoxLayout(dlg)
            v.setContentsMargins(6, 6, 6, 6)
            panel = QEditConfigWidget(self.gl_widget.config, on_change=self.gl_widget.update)
            v.addWidget(panel)
            dlg.setStyleSheet(
                (Path(__file__).resolve().parent / "vis" / "qt_style_sheet.css").read_text(encoding="utf-8")
            )
            dlg.resize(340, 660)
            self.settings_dialog = dlg

        if self.settings_dialog.isVisible():
            self.settings_dialog.hide()
        else:
            self.settings_dialog.show()
            self.settings_dialog.raise_()

    def _on_save_replay(self) -> None:
        if self.driver.replay is None:
            return
        rep = self.driver.replay
        default_name = f"agudo2_{rep.matchup_label}_{rep.final_score_blue}-{rep.final_score_orange}_seed{rep.seed}.agudo.json.gz"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Match Replay",
            str(Path.cwd() / default_name),
            "Agudo2 Replay (*.agudo.json.gz)",
        )
        if not path:
            return
        try:
            saved = rep.save(path)
            QtWidgets.QMessageBox.information(self, "Replay Saved", f"Saved replay to:\n{saved}")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Save Failed", str(exc))

    def _on_export_mp4(self) -> None:
        if self.driver.replay is None:
            return
        if not find_ffmpeg():
            QtWidgets.QMessageBox.warning(
                self,
                "ffmpeg Not Found",
                "Could not find ffmpeg on PATH.\nInstall ffmpeg (e.g. `winget install Gyan.FFmpeg`) or set RSV_FFMPEG.",
            )
            return

        opts_dlg = _ExportOptionsDialog(self)
        if opts_dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        opts = opts_dlg.selected_options()

        rep = self.driver.replay
        default_name = f"agudo2_{rep.matchup_label}_{rep.final_score_blue}-{rep.final_score_orange}_seed{rep.seed}.mp4"
        out_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Full Match Video (MP4)",
            str(Path.cwd() / default_name),
            "MP4 Video (*.mp4)",
        )
        if not out_path:
            return

        was_playing = self.driver.playing
        self.driver.set_playing(False)
        self.render_timer.stop()

        map_name = self.gl_widget.renderer.map_name if self.gl_widget is not None else rep.map_name
        auto_cam = self.gl_widget.renderer.auto_cam_enabled() if self.gl_widget is not None else True
        spec_idx = self.gl_widget.renderer.spectate_idx if self.gl_widget is not None else 0
        cam_manual = getattr(self.gl_widget.renderer, "cam_manual", None) if self.gl_widget is not None else None

        prog_dlg = QtWidgets.QProgressDialog("Exporting MP4 video...", "Cancel", 0, 1000, self)
        prog_dlg.setWindowTitle("Exporting Match Video")
        prog_dlg.setWindowModality(Qt.WindowModal)
        prog_dlg.setMinimumWidth(460)
        prog_dlg.setMinimumDuration(0)
        prog_dlg.setValue(0)

        worker = _ExportWorker(
            rep,
            out_path,
            width=opts["width"],
            height=opts["height"],
            fps=opts["fps"],
            quality_preset=opts["quality_preset"],
            msaa=opts["msaa"],
            map_name=map_name,
            auto_cam=auto_cam,
            spectate_idx=spec_idx,
            cam_manual=cam_manual,
        )
        self._export_worker = worker

        def _on_prog(frac: float, msg: str) -> None:
            prog_dlg.setValue(int(max(0.0, min(1.0, frac)) * 1000))
            prog_dlg.setLabelText(msg)

        def _restore_timer() -> None:
            self._export_worker = None
            prog_dlg.close()
            if was_playing:
                self.driver.set_playing(True)
            self._last_tick_wall = time.perf_counter()
            self.render_timer.start(100)
            if self.gl_widget is not None:
                self.gl_widget.update()

        def _on_done(saved_path: str) -> None:
            _restore_timer()
            QtWidgets.QMessageBox.information(self, "Export Complete", f"MP4 video exported to:\n{saved_path}")

        def _on_fail(err: str) -> None:
            _restore_timer()
            QtWidgets.QMessageBox.critical(self, "Export Failed", err)

        def _on_cancel() -> None:
            _restore_timer()

        worker.progress_sig.connect(_on_prog)
        worker.finished_sig.connect(_on_done)
        worker.failed_sig.connect(_on_fail)
        worker.cancelled_sig.connect(_on_cancel)
        prog_dlg.canceled.connect(worker.cancel)
        worker.start()

    def toggle_hud(self) -> None:
        self._hud_visible = not self._hud_visible
        if self._hud_overlay_label is not None:
            self._hud_overlay_label.setVisible(self._hud_visible)
        if self.gl_widget is not None:
            self.gl_widget.renderer.show_phys_hud = self._hud_visible
            self.gl_widget.update()

    def handle_shortcut_key(self, event: QtGui.QKeyEvent) -> bool:
        key = event.key()
        if key in (Qt.Key_Space, Qt.Key_K) and not event.isAutoRepeat():
            self._on_play_pause()
            return True
        if key == Qt.Key_J:
            self._on_skip(-5.0)
            return True
        if key == Qt.Key_L:
            self._on_skip(5.0)
            return True
        # Arrow Left/Right scrub playback instead of falling through to BeautifulVis's legacy arrow-key map switcher!
        if key in (Qt.Key_Left, Qt.Key_Right):
            sgn = -1.0 if key == Qt.Key_Left else 1.0
            mods = event.modifiers()
            if mods & Qt.ShiftModifier:
                step = self.driver.frame_interval
            elif not self.driver.playing:
                step = 0.25
            else:
                step = 2.0
            self._on_skip(sgn * step)
            return True
        if key in (Qt.Key_Up, Qt.Key_Down):
            # Swallow Up/Down in Match Player so arrow keys never accidentally swap stadium maps mid-replay
            return True
        if key == Qt.Key_BracketLeft and not event.isAutoRepeat():
            self._on_prev_goal()
            return True
        if key == Qt.Key_BracketRight and not event.isAutoRepeat():
            self._on_next_goal()
            return True
        if key == Qt.Key_H and not event.isAutoRepeat():
            self.toggle_hud()
            return True
        if key == Qt.Key_Escape and not event.isAutoRepeat():
            if self.settings_dialog is not None and self.settings_dialog.isVisible():
                self.settings_dialog.hide()
            return True
        if self.gl_widget is not None:
            self.gl_widget.renderer.handle_key_press(event)
            self.top_bar.sync_map(self.gl_widget.renderer.map_name)
            self.top_bar.sync_ball_cam(self.gl_widget.renderer.cam_manual)
            self.top_bar.sync_camera(self.gl_widget.renderer.current_camera_ui_key())
            self.gl_widget.update()
            return True
        return False


class AgudoMatchPlayerWindow(QtWidgets.QMainWindow):
    """Top-level window orchestrating Match Setup -> CPU Simulation -> BeautifulVis Video Player."""

    def __init__(self, repo_root: Path | None = None, initial_replay: MatchReplay | None = None) -> None:
        super().__init__()
        self.repo_root = repo_root or REPO_ROOT
        self.setWindowTitle("Agudo2 Match Player — RocketSim v3 · BeautifulVis")
        self.setStyleSheet(
            """
            QMainWindow { background: #12151B; }
            QMenuBar {
                background: #171B24;
                color: #CBD5E1;
                border-bottom: 1px solid #262E3D;
                font-size: 12px;
                padding: 2px 6px;
            }
            QMenuBar::item { padding: 4px 10px; border-radius: 4px; }
            QMenuBar::item:selected { background: #252D3D; color: #FFFFFF; }
            QMenu {
                background: #1B202C;
                color: #E5E7EB;
                border: 1px solid #334155;
                padding: 4px;
            }
            QMenu::item { padding: 6px 18px; border-radius: 4px; }
            QMenu::item:selected { background: #2563EB; color: #FFFFFF; }
            """
        )

        # Top-level menu bar with Model Library menu (accessible from both Setup & Live Playback)
        lib_menu = self.menuBar().addMenu("Library")
        lib_action = QtWidgets.QAction("Model Library (Display Names)...", self)
        lib_action.setShortcut("Ctrl+L")
        lib_action.triggered.connect(self._open_model_library)
        lib_menu.addAction(lib_action)

        # Fit comfortably within the display's available geometry (respecting Windows DPI scaling & taskbar)
        app = QtWidgets.QApplication.instance()
        screen = app.primaryScreen() if app is not None else None
        if screen is not None:
            avail = screen.availableGeometry()
            w = min(1100, max(780, int(avail.width() * 0.85)))
            h = min(640, max(500, int(avail.height() * 0.84)))
            self.resize(w, h)
            self.move(avail.x() + (avail.width() - w) // 2, avail.y() + (avail.height() - h) // 2)
        else:
            self.resize(1060, 620)

        self.stack = QtWidgets.QStackedWidget()
        self.setCentralWidget(self.stack)

        self.setup_page = MatchSetupWidget(self.repo_root)
        self.progress_page = SimulationProgressWidget()
        self.player_page = _VideoPlayerPage()

        self.stack.addWidget(self.setup_page)
        self.stack.addWidget(self.progress_page)
        self.stack.addWidget(self.player_page)

        self.setup_page.start_match_requested.connect(self._start_simulation)
        self.setup_page.load_replay_requested.connect(self._load_replay_file)
        self.setup_page.model_library_requested.connect(self._open_model_library)
        self.progress_page.cancel_requested.connect(self._cancel_simulation)
        self.player_page.back_to_setup.connect(self._show_setup)

        self._sim_proc = PersistentSimProcess()
        self._sim_worker: _SimWorker | None = None

        if initial_replay is not None:
            self._open_player(initial_replay)
        else:
            self.stack.setCurrentWidget(self.setup_page)
            # Pre-warm the isolated simulation child process while the user picks teams
            QTimer.singleShot(250, self._sim_proc.ensure_started)

    def _open_model_library(self) -> None:
        dlg = ModelLibraryDialog(
            self.repo_root,
            extra_specs=self.setup_page.all_custom_specs(),
            parent=self,
        )
        if dlg.exec_() == QtWidgets.QDialog.Accepted:
            self.setup_page.refresh_bot_library()
            self.player_page.refresh_player_display_names(repo_root=self.repo_root)

    def _show_setup(self) -> None:
        if self._sim_worker is not None and self._sim_worker.isRunning():
            self._sim_worker.cancel()
            if not self._sim_worker.wait(1500):
                self._sim_proc.shutdown()
                self._sim_worker.wait(1000)
            self._sim_worker = None
        self.stack.setCurrentWidget(self.setup_page)

    def _start_simulation(self, config: MatchConfig) -> None:
        if self._sim_worker is not None and self._sim_worker.isRunning():
            self._sim_worker.cancel()
            self._sim_worker.wait(1500)

        specs = {s.bot_id: s.display_name for s in discover_bots(self.repo_root)}
        specs.update({k: v.display_name for k, v in config.bot_specs_override.items()})
        b_names = ", ".join(specs.get(b, b) for b in config.blue_bots)
        o_names = ", ".join(specs.get(o, o) for o in config.orange_bots)
        roster_text = f"BLUE ({len(config.blue_bots)}): {b_names}\nORANGE ({len(config.orange_bots)}): {o_names}"

        self.progress_page.reset_for_match(
            f"{len(config.blue_bots)}v{len(config.orange_bots)}",
            roster_text,
            config.regulation_seconds,
        )
        self.progress_page.status_lbl.setText("Loading CPU models & buffering kickoff...")
        self.stack.setCurrentWidget(self.progress_page)

        self._player_opened_for_sim = False
        worker = _SimWorker(self._sim_proc, config, self.repo_root, buffer_ahead_seconds=1.5)
        self._sim_worker = worker
        worker.progress_sig.connect(self.progress_page.update_progress)
        worker.ready_sig.connect(self._on_sim_ready)
        worker.finished_sig.connect(self._on_sim_finished)
        worker.failed_sig.connect(self._on_sim_failed)
        worker.cancelled_sig.connect(self._on_sim_cancelled)
        worker.start()

    def _cancel_simulation(self) -> None:
        if self._sim_worker is not None:
            self._sim_worker.cancel()

    def _on_sim_ready(self, replay: MatchReplay) -> None:
        if self._sim_worker is None or self._player_opened_for_sim:
            return
        self._player_opened_for_sim = True
        self._open_player(replay)

    def _on_sim_finished(self, replay: MatchReplay) -> None:
        self._sim_worker = None
        # Release PyTorch + bot model weights (~500-750 MB) immediately once full replay is buffered
        # so playback never triggers Windows Memory Compression / paging on 8 GB laptops.
        self._sim_proc.shutdown()
        gc.collect()
        if not getattr(self, "_player_opened_for_sim", False):
            self._player_opened_for_sim = True
            self._open_player(replay)
        else:
            self.player_page.notify_buffer_complete()

    def _on_sim_failed(self, err_msg: str) -> None:
        self._sim_worker = None
        if getattr(self, "_player_opened_for_sim", False):
            self.player_page.pause_and_stop_timer()
        QtWidgets.QMessageBox.critical(self, "Simulation Error", err_msg)
        self._show_setup()

    def _on_sim_cancelled(self) -> None:
        self._sim_worker = None
        if self.stack.currentWidget() is self.progress_page:
            self._show_setup()

    def _load_replay_file(self, path: str) -> None:
        try:
            replay = MatchReplay.load(path)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Load Replay Failed", str(exc))
            return
        self._open_player(replay)

    def _open_player(self, replay: MatchReplay) -> None:
        self.stack.setCurrentWidget(self.player_page)
        self.player_page.load_replay(replay)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if self.stack.currentWidget() is self.player_page:
            if self.player_page.handle_shortcut_key(event):
                return
        super().keyPressEvent(event)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._sim_worker is not None and self._sim_worker.isRunning():
            self._sim_worker.cancel()
            self._sim_worker.wait(1500)
        self._sim_proc.shutdown()
        self.player_page.pause_and_stop_timer()
        self.player_page.close_audio()
        super().closeEvent(event)


def launch_player(*, replay_path: str | Path | None = None, repo_root: Path | None = None) -> int:
    """Start the Agudo2 Match Player GUI."""
    import traceback

    def _excepthook(exc_type, exc_value, exc_tb) -> None:
        traceback.print_exception(exc_type, exc_value, exc_tb)
        sys.stderr.flush()

    sys.excepthook = _excepthook

    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_v, "1")

    QtWidgets.QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Agudo2 Match Player")

    initial_replay = MatchReplay.load(replay_path) if replay_path else None
    window = AgudoMatchPlayerWindow(repo_root=repo_root, initial_replay=initial_replay)
    window.show()
    return int(app.exec_())
