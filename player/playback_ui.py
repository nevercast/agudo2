"""Video Player controls (GoalTimelineSlider, top bar, transport bar) for BeautifulVis playback."""
from __future__ import annotations

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt, pyqtSignal

from player.replay import GoalMarker, MatchReplay
from player.replay_driver import ReplayDriver
from player.setup_ui import MAPS


def format_mmss(seconds: float) -> str:
    s = max(0, int(seconds))
    m, sec = divmod(s, 60)
    return f"{m:02d}:{sec:02d}"


class GoalTimelineSlider(QtWidgets.QWidget):
    """Interactive video scrubber with Blue/Orange goal markers and hover tooltips."""

    seek_requested = pyqtSignal(float)
    scrub_started = pyqtSignal()
    scrub_finished = pyqtSignal(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(28)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus)

        self._duration: float = 1.0
        self._buffered: float = 0.0
        self._position: float = 0.0
        self._goals: list[GoalMarker] = []
        self._dragging: bool = False
        self._last_paint_play_px: int = -1
        self._last_paint_buf_px: int = -1
        self._last_paint_dur: float = -1.0

    def set_replay_meta(self, duration: float, goals: list[GoalMarker], buffered: float | None = None) -> None:
        self._duration = max(0.001, float(duration))
        self._buffered = self._duration if buffered is None else max(0.0, min(self._duration, float(buffered)))
        self._goals = list(goals)
        self._last_paint_play_px = -1
        self._last_paint_buf_px = -1
        self._last_paint_dur = self._duration
        self.update()

    def set_position(self, seconds: float, *, buffered: float | None = None, duration: float | None = None) -> None:
        dur_changed = False
        if duration is not None:
            new_d = max(0.001, float(duration))
            if abs(new_d - self._duration) > 1e-3:
                self._duration = new_d
                dur_changed = True
        if buffered is not None:
            self._buffered = max(0.0, min(self._duration, float(buffered)))
        if not self._dragging:
            self._position = max(0.0, min(self._duration, float(seconds)))
            play_px = int(round(self._time_to_x(self._position)))
            buf_px = int(round(self._time_to_x(self._buffered)))
            if dur_changed or play_px != self._last_paint_play_px or buf_px != self._last_paint_buf_px:
                self._last_paint_play_px = play_px
                self._last_paint_buf_px = buf_px
                self._last_paint_dur = self._duration
                self.update()

    def _x_to_time(self, x: float) -> float:
        pad = 10.0
        span = max(1.0, self.width() - 2.0 * pad)
        frac = max(0.0, min(1.0, (x - pad) / span))
        return min(frac * self._duration, self._buffered)

    def _time_to_x(self, t: float) -> float:
        pad = 10.0
        span = max(1.0, self.width() - 2.0 * pad)
        frac = max(0.0, min(1.0, t / max(self._duration, 1e-6)))
        return pad + frac * span

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self._dragging = True
            self.scrub_started.emit()
            t = self._x_to_time(event.x())
            self._position = t
            self.seek_requested.emit(t)
            self.update()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._dragging:
            t = self._x_to_time(event.x())
            self._position = t
            self.seek_requested.emit(t)
            self.update()
            return

        # Show tooltip when hovering near a goal marker
        x = float(event.x())
        for g in self._goals:
            gx = self._time_to_x(g.video_time)
            if abs(x - gx) <= 8.0:
                team_str = "BLUE" if g.scorer_team == 0 else "ORANGE"
                tip = f"{team_str} GOAL ({g.score_blue}-{g.score_orange}) at {g.clock_text} — {g.scorer_name}"
                QtWidgets.QToolTip.showText(event.globalPos(), tip, self)
                return
        QtWidgets.QToolTip.hideText()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == Qt.LeftButton and self._dragging:
            self._dragging = False
            t = self._x_to_time(event.x())
            self._position = t
            self.scrub_finished.emit(t)
            self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)

        pad = 10.0
        cy = self.height() * 0.5
        track_h = 6.0
        w = max(1.0, self.width() - 2.0 * pad)

        # Track background (total/estimated match length)
        track_rect = QtCore.QRectF(pad, cy - track_h * 0.5, w, track_h)
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor("#222938"))
        p.drawRoundedRect(track_rect, 3.0, 3.0)

        # Buffered progress bar (YouTube-style gray fill racing ahead of playhead)
        buf_x = self._time_to_x(self._buffered)
        buf_rect = QtCore.QRectF(pad, cy - track_h * 0.5, max(0.0, buf_x - pad), track_h)
        p.setBrush(QtGui.QColor("#526077"))
        p.drawRoundedRect(buf_rect, 3.0, 3.0)

        # Played fill
        play_x = self._time_to_x(self._position)
        fill_rect = QtCore.QRectF(pad, cy - track_h * 0.5, max(0.0, play_x - pad), track_h)
        p.setBrush(QtGui.QColor("#38BDF8"))
        p.drawRoundedRect(fill_rect, 3.0, 3.0)

        # Goal markers
        for g in self._goals:
            gx = self._time_to_x(g.video_time)
            col = QtGui.QColor("#3B82F6") if g.scorer_team == 0 else QtGui.QColor("#F97316")
            p.setBrush(col)
            p.setPen(QtGui.QPen(QtGui.QColor("#0F172A"), 1.0))
            p.drawRoundedRect(QtCore.QRectF(gx - 2.5, cy - 9.0, 5.0, 18.0), 2.0, 2.0)

        # Playhead knob
        p.setPen(QtGui.QPen(QtGui.QColor("#0F172A"), 1.5))
        p.setBrush(QtGui.QColor("#F8FAFC"))
        p.drawEllipse(QtCore.QPointF(play_x, cy), 7.0, 7.0)
        p.end()


class PlayerTopBar(QtWidgets.QFrame):
    """Top video player bar: New Match, Match Summary, Camera/POV, Map, Settings, Save, Export MP4."""

    new_match_clicked = pyqtSignal()
    camera_selected = pyqtSignal(object)  # "auto" | "overview" | int car_idx
    ball_cam_toggled = pyqtSignal()
    map_selected = pyqtSignal(str)
    settings_clicked = pyqtSignal()
    save_replay_clicked = pyqtSignal()
    export_mp4_clicked = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(46)
        self.setStyleSheet(
            """
            QFrame {
                background: #141820;
                border-bottom: 1px solid #262E3D;
            }
            QPushButton {
                background: #1F2633;
                color: #E2E8F0;
                border: 1px solid #334155;
                border-radius: 5px;
                padding: 4px 10px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background: #2C3648;
                border-color: #64748B;
            }
            QComboBox {
                background: #1F2633;
                color: #F1F5F9;
                border: 1px solid #334155;
                border-radius: 5px;
                padding: 3px 8px;
                font-size: 12px;
            }
            QComboBox:hover {
                border-color: #60A5FA;
            }
            QComboBox QAbstractItemView {
                background-color: #1B212C;
                color: #F1F5F9;
                selection-background-color: #2563EB;
                selection-color: #FFFFFF;
                border: 1px solid #334155;
                outline: 0;
            }
            QComboBox QAbstractItemView::item {
                color: #F1F5F9;
                padding: 4px 8px;
                min-height: 22px;
            }
            QComboBox QAbstractItemView::item:selected {
                background-color: #2563EB;
                color: #FFFFFF;
            }
            QLabel {
                background: transparent;
                border: none;
                color: #CBD5E1;
                font-size: 12px;
            }
            """
        )

        self._last_summary_key: tuple | None = None

        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(6)

        self.back_btn = QtWidgets.QPushButton("← Setup")
        self.back_btn.setToolTip("Return to Match Setup")
        self.back_btn.setFocusPolicy(Qt.NoFocus)
        self.back_btn.setCursor(Qt.PointingHandCursor)
        self.back_btn.clicked.connect(self.new_match_clicked.emit)
        lay.addWidget(self.back_btn)

        self.summary_lbl = QtWidgets.QLabel("")
        self.summary_lbl.setMinimumWidth(0)
        self.summary_lbl.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.summary_lbl.setStyleSheet("font-weight: 700; color: #F8FAFC; padding: 0 4px;")
        lay.addWidget(self.summary_lbl, 1)

        cam_lbl = QtWidgets.QLabel("Cam:")
        lay.addWidget(cam_lbl)
        self.cam_combo = QtWidgets.QComboBox()
        self.cam_combo.setFocusPolicy(Qt.NoFocus)
        self.cam_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cam_combo.setMinimumContentsLength(12)
        self.cam_combo.setMinimumWidth(145)
        self.cam_combo.setMaximumWidth(235)
        cam_view = QtWidgets.QListView(self.cam_combo)
        cam_view.setMinimumWidth(260)
        cam_view.setStyleSheet(
            "QListView { background-color: #1B212C; color: #F1F5F9; border: 1px solid #334155; outline: 0; }"
            "QListView::item { color: #F1F5F9; padding: 4px 8px; }"
            "QListView::item:selected { background-color: #2563EB; color: #FFFFFF; }"
        )
        self.cam_combo.setView(cam_view)
        self.cam_combo.currentIndexChanged.connect(self._on_cam_changed)
        lay.addWidget(self.cam_combo)

        self.ball_cam_btn = QtWidgets.QPushButton("Ball (Auto) [B]")
        self.ball_cam_btn.setToolTip("Cycle Ball Cam (Auto Dribble) / Ball Cam (Locked) / Car Cam (B)")
        self.ball_cam_btn.setFocusPolicy(Qt.NoFocus)
        self.ball_cam_btn.setCursor(Qt.PointingHandCursor)
        self.ball_cam_btn.clicked.connect(self.ball_cam_toggled.emit)
        lay.addWidget(self.ball_cam_btn)
        self.sync_ball_cam(None)

        map_lbl = QtWidgets.QLabel("Map:")
        lay.addWidget(map_lbl)
        self.map_combo = QtWidgets.QComboBox()
        self.map_combo.setFocusPolicy(Qt.NoFocus)
        self.map_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.map_combo.setMinimumContentsLength(8)
        self.map_combo.setMinimumWidth(100)
        for key, title in MAPS:
            self.map_combo.addItem(title.split(" (")[0], key)
        self.map_combo.currentIndexChanged.connect(self._on_map_changed)
        lay.addWidget(self.map_combo)

        self.settings_btn = QtWidgets.QPushButton("Settings")
        self.settings_btn.setFocusPolicy(Qt.NoFocus)
        self.settings_btn.setCursor(Qt.PointingHandCursor)
        self.settings_btn.clicked.connect(self.settings_clicked.emit)
        lay.addWidget(self.settings_btn)

        self.save_btn = QtWidgets.QPushButton("Save")
        self.save_btn.setToolTip("Save match replay (.agudo.json.gz)")
        self.save_btn.setFocusPolicy(Qt.NoFocus)
        self.save_btn.setCursor(Qt.PointingHandCursor)
        self.save_btn.clicked.connect(self.save_replay_clicked.emit)
        lay.addWidget(self.save_btn)

        self.export_btn = QtWidgets.QPushButton("Export MP4")
        self.export_btn.setFocusPolicy(Qt.NoFocus)
        self.export_btn.setCursor(Qt.PointingHandCursor)
        self.export_btn.setStyleSheet(
            "QPushButton { background: #1D4ED8; color: #FFFFFF; border: none; border-radius: 5px; "
            "padding: 4px 10px; font-size: 12px; font-weight: 700; }"
            "QPushButton:hover { background: #2563EB; }"
        )
        self.export_btn.clicked.connect(self.export_mp4_clicked.emit)
        lay.addWidget(self.export_btn)

    def load_replay(self, replay: MatchReplay) -> None:
        self._last_summary_key = None
        self.update_buffer_status(replay)

        import player.vis  # noqa: F401
        from renderer import FIELD_CAMERA_SPECS

        self.cam_combo.blockSignals(True)
        self.cam_combo.clear()
        self.cam_combo.addItem("Auto Director [A]", "auto")
        for p in replay.players:
            dot = "🔵" if p.team == 0 else "🟠"
            self.cam_combo.addItem(f"{dot} {p.display_name}", p.slot_index)
        self.cam_combo.addItem("3/4 Car — Rear Chase (Level)", "car_chase_rear")
        self.cam_combo.addItem("3/4 Car — Forward (Level)", "car_chase_fwd")
        for cam_key, spec in FIELD_CAMERA_SPECS.items():
            self.cam_combo.addItem(str(spec["label"]), cam_key)
        self.cam_combo.setCurrentIndex(0)
        self.cam_combo.blockSignals(False)

        self.map_combo.blockSignals(True)
        idx = self.map_combo.findData(replay.map_name)
        if idx >= 0:
            self.map_combo.setCurrentIndex(idx)
        self.map_combo.blockSignals(False)

    def sync_camera(self, mode_key: object) -> None:
        self.cam_combo.blockSignals(True)
        idx = self.cam_combo.findData(mode_key)
        if idx >= 0:
            self.cam_combo.setCurrentIndex(idx)
        self.cam_combo.blockSignals(False)

    def update_buffer_status(self, replay: MatchReplay) -> None:
        if replay.is_complete:
            key = ("done", replay.final_score_blue, replay.final_score_orange, replay.went_overtime, replay.seed)
            if key == self._last_summary_key:
                return
            self._last_summary_key = key
            ot_tag = " (OT)" if replay.went_overtime else ""
            self.summary_lbl.setText(
                f"{replay.matchup_label}  ·  Final {replay.final_score_blue} – {replay.final_score_orange}{ot_tag}  ·  Seed {replay.seed}"
            )
            self.summary_lbl.setStyleSheet("font-weight: 700; color: #F8FAFC; padding: 0 6px;")
            self.save_btn.setEnabled(True)
            self.save_btn.setToolTip("Save match replay (.agudo.json.gz)")
            self.export_btn.setEnabled(True)
            self.export_btn.setToolTip("Export full match video to MP4")
        else:
            buf_s = replay.buffered_duration
            est_s = replay.timeline_duration
            pct = min(99, int(round(100.0 * buf_s / max(est_s, 1.0))))
            key = ("buf", int(buf_s), int(est_s), pct)
            if key == self._last_summary_key:
                return
            self._last_summary_key = key
            self.summary_lbl.setText(
                f"{replay.matchup_label}  ·  Buffering {format_mmss(buf_s)} / {format_mmss(est_s)} ({pct}%)"
            )
            self.summary_lbl.setStyleSheet("font-weight: 700; color: #38BDF8; padding: 0 6px;")
            self.save_btn.setEnabled(False)
            self.save_btn.setToolTip("Available once match buffering completes")
            self.export_btn.setEnabled(False)
            self.export_btn.setToolTip("Available once match buffering completes")

    def sync_map(self, map_name: str) -> None:
        self.map_combo.blockSignals(True)
        idx = self.map_combo.findData(map_name)
        if idx >= 0:
            self.map_combo.setCurrentIndex(idx)
        self.map_combo.blockSignals(False)

    def sync_ball_cam(self, mode: bool | None) -> None:
        self.ball_cam_btn.blockSignals(True)
        if mode is None:
            self.ball_cam_btn.setText("Ball (Auto) [B]")
            self.ball_cam_btn.setStyleSheet(
                "QPushButton { background: rgba(59, 130, 246, 65); color: #93C5FD; "
                "border: 1px solid #3B82F6; border-radius: 5px; padding: 4px 10px; font-size: 12px; font-weight: 700; }"
                "QPushButton:hover { background: rgba(59, 130, 246, 100); }"
            )
        elif mode is True:
            self.ball_cam_btn.setText("Ball (Lock) [B]")
            self.ball_cam_btn.setStyleSheet(
                "QPushButton { background: rgba(14, 165, 233, 80); color: #BAE6FD; "
                "border: 1px solid #38BDF8; border-radius: 5px; padding: 4px 10px; font-size: 12px; font-weight: 700; }"
                "QPushButton:hover { background: rgba(14, 165, 233, 115); }"
            )
        else:
            self.ball_cam_btn.setText("Car Cam [B]")
            self.ball_cam_btn.setStyleSheet(
                "QPushButton { background: #1F2633; color: #94A3B8; "
                "border: 1px solid #334155; border-radius: 5px; padding: 4px 10px; font-size: 12px; font-weight: 600; }"
                "QPushButton:hover { background: #2C3648; color: #E2E8F0; }"
            )
        self.ball_cam_btn.blockSignals(False)

    def _on_cam_changed(self, _idx: int) -> None:
        data = self.cam_combo.currentData()
        if data is not None:
            self.camera_selected.emit(data)

    def _on_map_changed(self, _idx: int) -> None:
        key = self.map_combo.currentData()
        if key:
            self.map_selected.emit(str(key))


class VideoTransportBar(QtWidgets.QFrame):
    """Bottom YouTube/Rocket League style video player transport bar with goal jump chips."""

    play_pause_clicked = pyqtSignal()
    skip_clicked = pyqtSignal(float)
    prev_goal_clicked = pyqtSignal()
    next_goal_clicked = pyqtSignal()
    goal_jump_clicked = pyqtSignal(float)
    speed_changed = pyqtSignal(float)
    seek_requested = pyqtSignal(float)
    scrub_started = pyqtSignal()
    scrub_finished = pyqtSignal(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setStyleSheet(
            """
            QFrame {
                background: #141820;
                border-top: 1px solid #262E3D;
            }
            QPushButton {
                background: #1F2633;
                color: #E2E8F0;
                border: 1px solid #334155;
                border-radius: 5px;
                padding: 4px 10px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background: #2C3648;
                border-color: #64748B;
            }
            QComboBox {
                background: #1F2633;
                color: #F1F5F9;
                border: 1px solid #334155;
                border-radius: 5px;
                padding: 3px 8px;
                font-size: 12px;
            }
            QComboBox QAbstractItemView {
                background-color: #1B212C;
                color: #F1F5F9;
                selection-background-color: #2563EB;
                selection-color: #FFFFFF;
                border: 1px solid #334155;
                outline: 0;
            }
            QComboBox QAbstractItemView::item {
                color: #F1F5F9;
                padding: 3px 8px;
            }
            QLabel {
                background: transparent;
                border: none;
                color: #CBD5E1;
                font-size: 12px;
            }
            """
        )

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(12, 6, 12, 8)
        outer.setSpacing(6)

        self.timeline = GoalTimelineSlider()
        self.timeline.seek_requested.connect(self.seek_requested.emit)
        self.timeline.scrub_started.connect(self.scrub_started.emit)
        self.timeline.scrub_finished.connect(self.scrub_finished.emit)
        outer.addWidget(self.timeline)

        ctrl_row = QtWidgets.QHBoxLayout()
        ctrl_row.setSpacing(6)

        def _mk_btn(text: str, tip: str, width: int | None = None) -> QtWidgets.QPushButton:
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.setFocusPolicy(Qt.NoFocus)
            b.setCursor(Qt.PointingHandCursor)
            if width is not None:
                b.setFixedWidth(width)
            return b

        self.prev_goal_btn = _mk_btn("⏮ Goal", "Jump to previous goal ([)")
        self.prev_goal_btn.clicked.connect(self.prev_goal_clicked.emit)
        ctrl_row.addWidget(self.prev_goal_btn)

        self.back5_btn = _mk_btn("-5s", "Rewind 5 seconds (J)")
        self.back5_btn.clicked.connect(lambda: self.skip_clicked.emit(-5.0))
        ctrl_row.addWidget(self.back5_btn)

        self.play_btn = _mk_btn("⏸ Pause", "Play / Pause (Space)", width=88)
        self.play_btn.setStyleSheet(
            "QPushButton { background: #2563EB; color: #FFFFFF; border: none; border-radius: 5px; "
            "padding: 5px 12px; font-size: 12px; font-weight: 700; }"
            "QPushButton:hover { background: #3B82F6; }"
        )
        self.play_btn.clicked.connect(self.play_pause_clicked.emit)
        ctrl_row.addWidget(self.play_btn)

        self.fwd5_btn = _mk_btn("+5s", "Forward 5 seconds (L)")
        self.fwd5_btn.clicked.connect(lambda: self.skip_clicked.emit(5.0))
        ctrl_row.addWidget(self.fwd5_btn)

        self.next_goal_btn = _mk_btn("Goal ⏭", "Jump to next goal (])")
        self.next_goal_btn.clicked.connect(self.next_goal_clicked.emit)
        ctrl_row.addWidget(self.next_goal_btn)

        self.time_lbl = QtWidgets.QLabel("00:00 / 00:00")
        self.time_lbl.setStyleSheet("font-family: Consolas, monospace; font-size: 13px; font-weight: 700; padding: 0 10px;")
        ctrl_row.addWidget(self.time_lbl)

        # Quick goal chips inside a zero-min-width horizontal scroll area so many goals NEVER widen the window
        self._goals_scroll = QtWidgets.QScrollArea()
        self._goals_scroll.setFocusPolicy(Qt.NoFocus)
        self._goals_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._goals_scroll.setWidgetResizable(True)
        self._goals_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._goals_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._goals_scroll.setFixedHeight(28)
        self._goals_scroll.setMinimumWidth(0)
        self._goals_scroll.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self._goals_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        goals_inner = QtWidgets.QWidget()
        goals_inner.setStyleSheet("background: transparent; border: none;")
        self.goals_container = QtWidgets.QHBoxLayout(goals_inner)
        self.goals_container.setContentsMargins(0, 0, 0, 0)
        self.goals_container.setSpacing(4)
        self.goals_container.addStretch(1)
        self._goals_scroll.setWidget(goals_inner)
        ctrl_row.addWidget(self._goals_scroll, 1)

        spd_lbl = QtWidgets.QLabel("Speed:")
        ctrl_row.addWidget(spd_lbl)
        self.speed_combo = QtWidgets.QComboBox()
        self.speed_combo.setFocusPolicy(Qt.NoFocus)
        for sp in ReplayDriver.SPEED_OPTIONS:
            self.speed_combo.addItem(f"{sp:g}x", sp)
        self.speed_combo.setCurrentIndex(ReplayDriver.SPEED_OPTIONS.index(1.0))
        self.speed_combo.currentIndexChanged.connect(self._on_speed_changed)
        ctrl_row.addWidget(self.speed_combo)

        outer.addLayout(ctrl_row)

        self._duration = 0.0
        self._goal_count_rendered = -1
        self._last_time_text = ""
        self._last_play_text = ""

    def load_replay(self, replay: MatchReplay) -> None:
        self._goal_count_rendered = -1
        self._last_time_text = ""
        self._last_play_text = ""
        self.sync_replay(replay, 0.0, playing=True, buffering=False)

    def sync_replay(
        self,
        replay: MatchReplay,
        play_time: float,
        *,
        playing: bool,
        buffering: bool = False,
    ) -> None:
        tl_dur = replay.timeline_duration
        buf_dur = replay.buffered_duration
        self._duration = tl_dur
        goals = replay.goals_snapshot()

        if len(goals) != self._goal_count_rendered:
            self._goal_count_rendered = len(goals)
            self.timeline.set_replay_meta(tl_dur, goals, buffered=buf_dur)
            has_goals = len(goals) > 0
            self.prev_goal_btn.setEnabled(has_goals)
            self.next_goal_btn.setEnabled(has_goals)

            while self.goals_container.count():
                item = self.goals_container.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.deleteLater()

            for g in goals:
                col = "#3B82F6" if g.scorer_team == 0 else "#F97316"
                rgb = "59, 130, 246" if g.scorer_team == 0 else "249, 115, 22"
                btn = QtWidgets.QPushButton(f"{g.score_blue}-{g.score_orange} ({g.clock_text})")
                btn.setFocusPolicy(Qt.NoFocus)
                btn.setCursor(Qt.PointingHandCursor)
                btn.setToolTip(f"Jump to {('Blue' if g.scorer_team == 0 else 'Orange')} goal by {g.scorer_name}")
                btn.setStyleSheet(
                    f"QPushButton {{ background: rgba({rgb}, 46); color: {col}; border: 1px solid rgba({rgb}, 150); "
                    "border-radius: 4px; padding: 2px 7px; font-size: 11px; font-weight: 700; }"
                    f"QPushButton:hover {{ background: rgba({rgb}, 88); }}"
                )
                btn.clicked.connect(lambda _c, t=max(0.0, g.video_time - 4.0): self.goal_jump_clicked.emit(t))
                self.goals_container.addWidget(btn)
            self.goals_container.addStretch(1)
            self.timeline.set_position(play_time, buffered=buf_dur, duration=tl_dur)
        else:
            self.timeline.set_position(play_time, buffered=buf_dur, duration=tl_dur)

        self._update_labels(play_time, playing, buffering=buffering)

    def _update_labels(self, play_time: float, playing: bool, *, buffering: bool = False) -> None:
        t_txt = f"{format_mmss(play_time)} / {format_mmss(self._duration)}"
        if t_txt != self._last_time_text:
            self._last_time_text = t_txt
            self.time_lbl.setText(t_txt)
        p_txt = "⏳ Buffering" if buffering else ("⏸ Pause" if playing else "▶ Play")
        if p_txt != self._last_play_text:
            self._last_play_text = p_txt
            self.play_btn.setText(p_txt)

    def update_state(self, play_time: float, playing: bool, *, buffering: bool = False) -> None:
        self.timeline.set_position(play_time)
        self._update_labels(play_time, playing, buffering=buffering)

    def _on_speed_changed(self, _idx: int) -> None:
        val = self.speed_combo.currentData()
        if val is not None:
            self.speed_changed.emit(float(val))
