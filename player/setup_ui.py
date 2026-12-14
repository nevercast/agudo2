"""Match Setup & Live CPU Simulation Progress screens (PyQt5)."""
from __future__ import annotations

import random
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt, pyqtSignal

from player.bot_registry import (
    BotSpec,
    _format_step,
    default_bot_id,
    default_external_bot_id,
    discover_bots,
    load_display_name_overrides,
    make_custom_checkpoint_spec,
    save_display_name_overrides,
)
from player.match_engine import MatchConfig, MatchProgress

MAPS: list[tuple[str, str]] = [
    ("obsidian", "Agudo Obsidian (Dark Cyber Night)"),
    ("paris", "Parc de Paris (Noon Stadium)"),
    ("temple", "Forbidden Temple (Dusk)"),
    ("valley", "Evening Valley (Countryside)"),
    ("space", "Orbit (Star Cruiser)"),
]

DURATION_PRESETS: list[tuple[str, float]] = [
    ("5:00 — Regulation (Standard)", 300.0),
    ("3:00 — Short Match", 180.0),
    ("2:00 — Quick Match", 120.0),
    ("1:00 — Mini Match", 60.0),
    ("0:30 — Fast Preview", 30.0),
]

MATCHUP_PRESETS: list[tuple[str, int, int]] = [
    ("1v1", 1, 1),
    ("2v2", 2, 2),
    ("3v3", 3, 3),
    ("1v2", 1, 2),
    ("2v3", 2, 3),
    ("1v3", 1, 3),
    ("3v2", 3, 2),
]


class _TeamCard(QtWidgets.QFrame):
    """Editable roster card for Blue or Orange team (1 to 3 players)."""

    count_changed = pyqtSignal(int)

    def __init__(
        self,
        team_name: str,
        accent_hex: str,
        accent_rgb: tuple[int, int, int],
        specs: list[BotSpec],
        default_id: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.team_name = team_name
        self.accent_hex = accent_hex
        self.accent_rgb = accent_rgb
        self.specs: list[BotSpec] = list(specs)
        self.custom_specs: dict[str, BotSpec] = {}
        self._count = 1

        r, g, b = accent_rgb
        self.setObjectName("TeamCard")
        self.setStyleSheet(
            f"""
            QFrame#TeamCard {{
                background: #1B1F27;
                border: 1px solid #2D3442;
                border-top: 3px solid {accent_hex};
                border-radius: 8px;
            }}
            """
        )

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        # Header row: team title + 1/2/3 player count toggle buttons
        hdr = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel(f"{team_name.upper()} TEAM")
        title.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {accent_hex}; border: none; background: transparent;")
        hdr.addWidget(title)
        hdr.addStretch(1)

        cnt_lbl = QtWidgets.QLabel("Players:")
        cnt_lbl.setStyleSheet("color: #9CA3AF; font-size: 12px; border: none; background: transparent;")
        hdr.addWidget(cnt_lbl)

        self._count_btns: list[QtWidgets.QPushButton] = []
        for n in (1, 2, 3):
            btn = QtWidgets.QPushButton(str(n))
            btn.setFixedSize(28, 26)
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _checked, val=n: self.set_player_count(val))
            self._count_btns.append(btn)
            hdr.addWidget(btn)
        root.addLayout(hdr)

        # 3 player slot rows (shown/hidden according to count)
        self._slot_rows: list[QtWidgets.QWidget] = []
        self._slot_combos: list[QtWidgets.QComboBox] = []
        for slot_i in range(3):
            row_w = QtWidgets.QWidget()
            row_w.setStyleSheet("background: transparent; border: none;")
            row = QtWidgets.QHBoxLayout(row_w)
            row.setContentsMargins(0, 1, 0, 1)
            row.setSpacing(6)

            badge = QtWidgets.QLabel(f"P{slot_i + 1}")
            badge.setFixedWidth(28)
            badge.setAlignment(Qt.AlignCenter)
            badge.setStyleSheet(
                f"background: rgba({r}, {g}, {b}, 46); color: {accent_hex}; font-weight: 700; "
                "border-radius: 4px; padding: 4px 0; border: none;"
            )
            row.addWidget(badge)

            combo = QtWidgets.QComboBox()
            combo.setMinimumHeight(30)
            combo.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            self._populate_combo(combo, default_id)
            row.addWidget(combo, 1)

            browse_btn = QtWidgets.QPushButton("...")
            browse_btn.setToolTip("Browse custom Agudo2 checkpoint directory...")
            browse_btn.setFixedSize(30, 30)
            browse_btn.setCursor(Qt.PointingHandCursor)
            browse_btn.clicked.connect(lambda _c, idx=slot_i: self._browse_custom(idx))
            row.addWidget(browse_btn)

            self._slot_rows.append(row_w)
            self._slot_combos.append(combo)
            root.addWidget(row_w)

        root.addStretch(1)
        self.set_player_count(1)

    def _populate_combo(self, combo: QtWidgets.QComboBox, select_id: str | None = None) -> None:
        combo.blockSignals(True)
        combo.clear()
        for idx, spec in enumerate(self.specs):
            combo.addItem(spec.display_name, spec.bot_id)
            combo.setItemData(idx, spec.description, Qt.ToolTipRole)
        if select_id is not None:
            pos = combo.findData(select_id)
            if pos >= 0:
                combo.setCurrentIndex(pos)
        combo.blockSignals(False)

    def _browse_custom(self, slot_i: int) -> None:
        start_dir = str((Path.cwd() / "runs").resolve()) if (Path.cwd() / "runs").is_dir() else str(Path.cwd())
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            f"Select Agudo2 Checkpoint Bundle for {self.team_name} P{slot_i + 1}",
            start_dir,
        )
        if not folder:
            return
        try:
            spec = make_custom_checkpoint_spec(folder)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid Checkpoint", str(exc))
            return
        self.custom_specs[spec.bot_id] = spec
        if all(s.bot_id != spec.bot_id for s in self.specs):
            self.specs.insert(0, spec)
            for combo in self._slot_combos:
                cur = combo.currentData()
                self._populate_combo(combo, cur)
        pos = self._slot_combos[slot_i].findData(spec.bot_id)
        if pos >= 0:
            self._slot_combos[slot_i].setCurrentIndex(pos)

    def set_player_count(self, count: int) -> None:
        count = max(1, min(3, int(count)))
        self._count = count
        for i, btn in enumerate(self._count_btns):
            active = (i + 1) == count
            btn.setChecked(active)
            if active:
                btn.setStyleSheet(
                    f"background: {self.accent_hex}; color: #FFFFFF; font-weight: 700; "
                    "border: none; border-radius: 4px;"
                )
            else:
                btn.setStyleSheet(
                    "background: #252B36; color: #CBD5E1; border: 1px solid #384152; border-radius: 4px;"
                )
        for i, row_w in enumerate(self._slot_rows):
            row_w.setVisible(i < count)
        self.count_changed.emit(count)

    def player_count(self) -> int:
        return self._count

    def selected_bot_ids(self) -> list[str]:
        return [str(self._slot_combos[i].currentData()) for i in range(self._count)]

    def refresh_specs(self, specs: list[BotSpec], *, all_specs: list[BotSpec] | None = None) -> None:
        """Reload bot dropdown labels (e.g. after Model Library renames or filter toggle) while keeping selections."""
        selected = [combo.currentData() for combo in self._slot_combos]
        overrides = load_display_name_overrides()
        updated_custom: dict[str, BotSpec] = {}
        for bid, spec in self.custom_specs.items():
            if bid in overrides:
                updated_custom[bid] = BotSpec(
                    bot_id=spec.bot_id,
                    display_name=overrides[bid],
                    category=spec.category,
                    description=spec.description,
                    path=spec.path,
                    supports_multicar_native=spec.supports_multicar_native,
                )
            elif spec.path:
                try:
                    updated_custom[bid] = make_custom_checkpoint_spec(spec.path)
                except Exception:
                    updated_custom[bid] = spec
            else:
                updated_custom[bid] = spec
        self.custom_specs = updated_custom
        merged = list(updated_custom.values()) + [s for s in specs if s.bot_id not in updated_custom]
        # Preserve any currently selected non-flagship bot so toggling the filter never silently swaps slots
        by_id_all = {s.bot_id: s for s in (all_specs if all_specs is not None else specs)}
        merged_ids = {s.bot_id for s in merged}
        for cur_id in selected:
            if cur_id is not None:
                sid = str(cur_id)
                if sid not in merged_ids and sid in by_id_all:
                    merged.append(by_id_all[sid])
                    merged_ids.add(sid)
        self.specs = merged
        for combo, cur_id in zip(self._slot_combos, selected):
            self._populate_combo(combo, str(cur_id) if cur_id is not None else None)

    def set_bot_ids(self, bot_ids: list[str]) -> None:
        self.set_player_count(len(bot_ids))
        for i, bid in enumerate(bot_ids[:3]):
            pos = self._slot_combos[i].findData(bid)
            if pos >= 0:
                self._slot_combos[i].setCurrentIndex(pos)


class ModelLibraryDialog(QtWidgets.QDialog):
    """Player-only Model Library menu for customizing how models are named inside the Match Player."""

    def __init__(
        self,
        repo_root: Path | None = None,
        *,
        extra_specs: dict[str, BotSpec] | None = None,
        overrides_path: Path | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.repo_root = repo_root
        self.overrides_path = overrides_path
        self.setWindowTitle("Model Library — Player Display Names")
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.resize(820, 520)

        self.setStyleSheet(
            """
            QDialog {
                background: #12151B;
                color: #E5E7EB;
                font-family: "Segoe UI", sans-serif;
            }
            QLabel {
                color: #E5E7EB;
                background: transparent;
            }
            QLineEdit {
                background: #1B1F27;
                color: #F3F4F6;
                border: 1px solid #374151;
                border-radius: 5px;
                padding: 5px 9px;
                font-size: 12px;
            }
            QLineEdit:focus {
                border-color: #F59E2D;
            }
            QTableWidget {
                background: #1B1F27;
                alternate-background-color: #161A22;
                color: #F3F4F6;
                gridline-color: #2A3140;
                border: 1px solid #2D3442;
                border-radius: 6px;
                selection-background-color: #26354D;
                selection-color: #FFFFFF;
                font-size: 12px;
            }
            QHeaderView::section {
                background: #1F2532;
                color: #CBD5E1;
                border: none;
                border-bottom: 1px solid #374151;
                padding: 6px 8px;
                font-weight: 700;
                font-size: 11px;
            }
            QPushButton {
                background: #252B36;
                color: #E5E7EB;
                border: 1px solid #374151;
                border-radius: 5px;
                padding: 6px 12px;
                font-size: 12px;
            }
            QPushButton:hover {
                background: #303846;
                border-color: #64748B;
            }
            """
        )

        # Build base (un-overridden) model catalog + existing player overrides
        base_specs = discover_bots(repo_root, apply_overrides=False)
        known_ids = {s.bot_id for s in base_specs}
        if extra_specs:
            for bid, spec in extra_specs.items():
                if bid not in known_ids:
                    if spec.path and bid.startswith("custom:"):
                        try:
                            base_specs.insert(0, make_custom_checkpoint_spec(spec.path, apply_overrides=False))
                        except Exception:
                            base_specs.insert(0, spec)
                    else:
                        base_specs.insert(0, spec)
                    known_ids.add(bid)

        self._base_specs: list[BotSpec] = base_specs
        self._overrides: dict[str, str] = load_display_name_overrides(overrides_path)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        hdr = QtWidgets.QLabel("Model Library")
        hdr.setStyleSheet("font-size: 17px; font-weight: 800; color: #F9FAFB;")
        lay.addWidget(hdr)

        hint = QtWidgets.QLabel(
            "Double-click any cell in the Display Name column to rename how a model appears inside the Match Player "
            "(roster dropdowns, live HUD, goal banners, and MP4 exports). Checkpoints and training files are never modified."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("font-size: 11.5px; color: #94A3B8;")
        lay.addWidget(hint)

        self.filter_edit = QtWidgets.QLineEdit()
        self.filter_edit.setPlaceholderText("Filter models by display name, default name, category, or ID...")
        self.filter_edit.textChanged.connect(self._apply_filter)
        lay.addWidget(self.filter_edit)

        self.table = QtWidgets.QTableWidget(len(self._base_specs), 6)
        self.table.setHorizontalHeaderLabels(
            ["Category", "Default Model Name", "Display Name (Player Only)", "Model ID", "Steps", "1v1 Elo"]
        )
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.DoubleClicked
            | QtWidgets.QAbstractItemView.EditKeyPressed
            | QtWidgets.QAbstractItemView.AnyKeyPressed
        )
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        hh.setSectionResizeMode(3, QtWidgets.QHeaderView.Interactive)
        hh.setSectionResizeMode(4, QtWidgets.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(5, QtWidgets.QHeaderView.ResizeToContents)
        self.table.setColumnWidth(3, 175)

        self._populating = True
        for row, spec in enumerate(self._base_specs):
            cat_it = QtWidgets.QTableWidgetItem(spec.category)
            cat_it.setFlags(cat_it.flags() & ~Qt.ItemIsEditable)
            cat_it.setForeground(QtGui.QColor("#94A3B8"))

            def_it = QtWidgets.QTableWidgetItem(spec.display_name)
            def_it.setFlags(def_it.flags() & ~Qt.ItemIsEditable)
            def_it.setToolTip(spec.description)

            custom_val = self._overrides.get(spec.bot_id, spec.display_name)
            disp_it = QtWidgets.QTableWidgetItem(custom_val)
            disp_it.setData(Qt.UserRole, spec.bot_id)
            disp_it.setData(Qt.UserRole + 1, spec.display_name)
            disp_it.setToolTip("Edit display name (clear to reset to default)")
            self._style_display_item(disp_it, is_custom=(spec.bot_id in self._overrides))

            id_it = QtWidgets.QTableWidgetItem(spec.bot_id)
            id_it.setFlags(id_it.flags() & ~Qt.ItemIsEditable)
            id_it.setForeground(QtGui.QColor("#64748B"))
            id_it.setToolTip(spec.path or spec.bot_id)

            step_txt = _format_step(spec.cumulative_steps) if spec.cumulative_steps else "—"
            step_it = QtWidgets.QTableWidgetItem(step_txt)
            step_it.setFlags(step_it.flags() & ~Qt.ItemIsEditable)
            step_it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            step_it.setForeground(QtGui.QColor("#CBD5E1"))
            if spec.lineage_summary:
                step_it.setToolTip(f"Lineage: {spec.lineage_summary}")

            elo_txt = f"{spec.elo:.0f}" if spec.elo is not None else "—"
            elo_it = QtWidgets.QTableWidgetItem(elo_txt)
            elo_it.setFlags(elo_it.flags() & ~Qt.ItemIsEditable)
            elo_it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            elo_it.setForeground(QtGui.QColor("#38BDF8" if spec.elo is not None else "#64748B"))
            if spec.elo is not None:
                se_s = f" ± {spec.elo_se:.0f}" if spec.elo_se is not None else ""
                g_s = f" ({spec.elo_games}g)" if spec.elo_games > 0 else ""
                elo_it.setToolTip(f"1v1 Gauntlet: {spec.elo:.1f}{se_s} Elo{g_s}")

            self.table.setItem(row, 0, cat_it)
            self.table.setItem(row, 1, def_it)
            self.table.setItem(row, 2, disp_it)
            self.table.setItem(row, 3, id_it)
            self.table.setItem(row, 4, step_it)
            self.table.setItem(row, 5, elo_it)
        self._populating = False
        self.table.itemChanged.connect(self._on_item_changed)
        lay.addWidget(self.table, 1)

        btn_row = QtWidgets.QHBoxLayout()
        reset_sel_btn = QtWidgets.QPushButton("Reset Selected")
        reset_sel_btn.setCursor(Qt.PointingHandCursor)
        reset_sel_btn.clicked.connect(self._reset_selected)
        btn_row.addWidget(reset_sel_btn)

        reset_all_btn = QtWidgets.QPushButton("Reset All")
        reset_all_btn.setCursor(Qt.PointingHandCursor)
        reset_all_btn.clicked.connect(self._reset_all)
        btn_row.addWidget(reset_all_btn)

        btn_row.addStretch(1)

        cancel_btn = QtWidgets.QPushButton("Cancel")
        cancel_btn.setCursor(Qt.PointingHandCursor)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        save_btn = QtWidgets.QPushButton("Save Display Names")
        save_btn.setCursor(Qt.PointingHandCursor)
        save_btn.setDefault(True)
        save_btn.setStyleSheet(
            "QPushButton { background: #2563EB; color: #FFFFFF; border: none; border-radius: 5px; "
            "padding: 6px 14px; font-weight: 700; }"
            "QPushButton:hover { background: #3B82F6; }"
        )
        save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(save_btn)
        lay.addLayout(btn_row)

    @staticmethod
    def _style_display_item(item: QtWidgets.QTableWidgetItem, *, is_custom: bool) -> None:
        font = item.font()
        font.setBold(is_custom)
        item.setFont(font)
        item.setForeground(QtGui.QColor("#F59E2D" if is_custom else "#F3F4F6"))

    def _on_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if self._populating or item.column() != 2:
            return
        default_name = str(item.data(Qt.UserRole + 1) or "")
        entered = item.text().strip()
        self._populating = True
        if not entered or entered == default_name:
            item.setText(default_name)
            self._style_display_item(item, is_custom=False)
        else:
            item.setText(entered)
            self._style_display_item(item, is_custom=True)
        self._populating = False

    def _apply_filter(self, query: str) -> None:
        q = query.strip().lower()
        for row in range(self.table.rowCount()):
            if not q:
                self.table.setRowHidden(row, False)
                continue
            hay = " ".join(
                (self.table.item(row, col).text() if self.table.item(row, col) is not None else "")
                for col in range(self.table.columnCount())
            ).lower()
            self.table.setRowHidden(row, q not in hay)

    def _reset_selected(self) -> None:
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()})
        self._populating = True
        for row in rows:
            item = self.table.item(row, 2)
            if item is not None:
                default_name = str(item.data(Qt.UserRole + 1) or "")
                item.setText(default_name)
                self._style_display_item(item, is_custom=False)
        self._populating = False

    def _reset_all(self) -> None:
        self._populating = True
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 2)
            if item is not None:
                default_name = str(item.data(Qt.UserRole + 1) or "")
                item.setText(default_name)
                self._style_display_item(item, is_custom=False)
        self._populating = False

    def collect_overrides(self) -> dict[str, str]:
        """Collect all customized `{bot_id: display_name}` entries (preserving overrides for unlisted bots)."""
        out = dict(self._overrides)
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 2)
            if item is None:
                continue
            bid = str(item.data(Qt.UserRole) or "")
            default_name = str(item.data(Qt.UserRole + 1) or "")
            val = item.text().strip()
            if val and val != default_name:
                out[bid] = val
            else:
                out.pop(bid, None)
        return out

    def apply_and_save(self) -> dict[str, str]:
        overrides = self.collect_overrides()
        save_display_name_overrides(overrides, self.overrides_path)
        self._overrides = overrides
        return overrides

    def _on_save(self) -> None:
        self.apply_and_save()
        self.accept()


class MatchSetupWidget(QtWidgets.QWidget):
    """Main Match Setup screen: up to 3 players per side (including uneven matchups like 2v3)."""

    start_match_requested = pyqtSignal(object)  # MatchConfig
    load_replay_requested = pyqtSignal(str)
    model_library_requested = pyqtSignal()

    def __init__(self, repo_root: Path | None = None, parent=None) -> None:
        super().__init__(parent)
        self.repo_root = repo_root
        self.specs = discover_bots(repo_root)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setObjectName("MatchSetupRoot")

        self.setStyleSheet(
            """
            QWidget#MatchSetupRoot, QScrollArea, QWidget#MatchSetupBody {
                background: #12151B;
                color: #E5E7EB;
                font-family: "Segoe UI", sans-serif;
            }
            QLabel {
                background: transparent;
                border: none;
                color: #E5E7EB;
            }
            QComboBox, QSpinBox, QDoubleSpinBox {
                background: #232834;
                color: #F3F4F6;
                border: 1px solid #374151;
                border-radius: 5px;
                padding: 3px 8px;
                font-size: 12px;
            }
            QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {
                border-color: #60A5FA;
            }
            QComboBox QAbstractItemView {
                background: #1E232E;
                color: #F3F4F6;
                selection-background-color: #2563EB;
                border: 1px solid #374151;
            }
            QPushButton {
                background: #252B36;
                color: #E5E7EB;
                border: 1px solid #374151;
                border-radius: 5px;
                padding: 5px 10px;
                font-size: 12px;
            }
            QPushButton:hover {
                background: #303846;
                border-color: #64748B;
            }
            QCheckBox {
                background: transparent;
                border: none;
                color: #E5E7EB;
                spacing: 6px;
                font-size: 12px;
            }
            """
        )

        root_wrap = QtWidgets.QVBoxLayout(self)
        root_wrap.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        body = QtWidgets.QWidget()
        body.setObjectName("MatchSetupBody")
        body.setAttribute(Qt.WA_StyledBackground, True)
        scroll.setWidget(body)
        root_wrap.addWidget(scroll)

        outer = QtWidgets.QVBoxLayout(body)
        outer.setContentsMargins(20, 16, 20, 16)
        outer.setSpacing(12)

        # ---- Top Header ----
        top_bar = QtWidgets.QHBoxLayout()
        title_col = QtWidgets.QVBoxLayout()
        title_col.setSpacing(1)
        h1 = QtWidgets.QLabel("AGUDO2 MATCH PLAYER")
        h1.setStyleSheet("font-size: 20px; font-weight: 800; letter-spacing: 0.8px; color: #F9FAFB;")
        sub = QtWidgets.QLabel("RocketSim v3 Physics  ·  CPU Model Inference  ·  BeautifulVis 3D Video Player")
        sub.setStyleSheet("font-size: 11px; color: #94A3B8;")
        title_col.addWidget(h1)
        title_col.addWidget(sub)
        top_bar.addLayout(title_col)
        top_bar.addStretch(1)

        refresh_btn = QtWidgets.QPushButton("↻ Refresh")
        refresh_btn.setToolTip("Rescan local checkpoints and Gauntlet ledger ratings")
        refresh_btn.setCursor(Qt.PointingHandCursor)
        refresh_btn.clicked.connect(self.refresh_bot_library)
        top_bar.addWidget(refresh_btn)

        library_btn = QtWidgets.QPushButton("Model Library...")
        library_btn.setToolTip("Rename how models appear inside the Match Player")
        library_btn.setCursor(Qt.PointingHandCursor)
        library_btn.clicked.connect(self.model_library_requested.emit)
        top_bar.addWidget(library_btn)

        load_btn = QtWidgets.QPushButton("Open Saved Replay...")
        load_btn.setCursor(Qt.PointingHandCursor)
        load_btn.clicked.connect(self._on_open_replay)
        top_bar.addWidget(load_btn)
        outer.addLayout(top_bar)

        # ---- Quick Matchup Presets ----
        preset_bar = QtWidgets.QHBoxLayout()
        preset_bar.setSpacing(6)
        p_lbl = QtWidgets.QLabel("Matchup Preset:")
        p_lbl.setStyleSheet("color: #94A3B8; font-size: 12px; font-weight: 600;")
        preset_bar.addWidget(p_lbl)
        for label, nb, no in MATCHUP_PRESETS:
            btn = QtWidgets.QPushButton(label)
            btn.setFixedHeight(26)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _c, b=nb, o=no: self._apply_preset(b, o))
            preset_bar.addWidget(btn)
        preset_bar.addStretch(1)

        self.show_all_chk = QtWidgets.QCheckBox("Show all ablations && zoo seeds")
        self.show_all_chk.setChecked(False)
        self.show_all_chk.setToolTip(
            "When unchecked, dropdowns show promoted Agudo2 trunk/flagships, External Neural bots, and Scripted bots. "
            "Check to reveal all side-branch ablations, exploiters, and Zoo seeds."
        )
        self.show_all_chk.toggled.connect(self._on_filter_toggled)
        preset_bar.addWidget(self.show_all_chk)
        preset_bar.addSpacing(6)

        swap_btn = QtWidgets.QPushButton("⇄ Swap Sides")
        swap_btn.setFixedHeight(26)
        swap_btn.setCursor(Qt.PointingHandCursor)
        swap_btn.clicked.connect(self._on_swap_teams)
        preset_bar.addWidget(swap_btn)
        outer.addLayout(preset_bar)

        # ---- Blue vs Orange Team Builder ----
        teams_row = QtWidgets.QHBoxLayout()
        teams_row.setSpacing(12)

        visible_specs = self._filtered_specs()
        blue_default = default_bot_id(visible_specs)
        orange_default = default_external_bot_id(visible_specs)

        self.blue_card = _TeamCard("Blue", "#3B82F6", (59, 130, 246), visible_specs, blue_default)
        self.orange_card = _TeamCard("Orange", "#F97316", (249, 115, 22), visible_specs, orange_default)
        self.blue_card.count_changed.connect(self._update_vs_badge)
        self.orange_card.count_changed.connect(self._update_vs_badge)

        vs_col = QtWidgets.QVBoxLayout()
        vs_col.addStretch(1)
        self.vs_label = QtWidgets.QLabel("2v2")
        self.vs_label.setAlignment(Qt.AlignCenter)
        self.vs_label.setFixedSize(52, 52)
        self.vs_label.setStyleSheet(
            "background: #1E2430; border: 2px solid #334155; border-radius: 26px; "
            "font-size: 15px; font-weight: 800; color: #F8FAFC;"
        )
        vs_col.addWidget(self.vs_label, 0, Qt.AlignCenter)
        vs_col.addStretch(1)

        teams_row.addWidget(self.blue_card, 1)
        teams_row.addLayout(vs_col)
        teams_row.addWidget(self.orange_card, 1)
        outer.addLayout(teams_row)

        # ---- Match Settings Card ----
        settings_card = QtWidgets.QFrame()
        settings_card.setObjectName("SettingsCard")
        settings_card.setStyleSheet(
            "QFrame#SettingsCard { background: #1B1F27; border: 1px solid #2D3442; border-radius: 8px; }"
        )
        sg = QtWidgets.QGridLayout(settings_card)
        sg.setContentsMargins(14, 12, 14, 12)
        sg.setHorizontalSpacing(14)
        sg.setVerticalSpacing(8)

        def _lbl(text: str) -> QtWidgets.QLabel:
            l = QtWidgets.QLabel(text)
            l.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: 600; border: none; background: transparent;")
            return l

        # Row 0: Arena Map + Duration
        sg.addWidget(_lbl("Arena Map"), 0, 0)
        self.map_combo = QtWidgets.QComboBox()
        self.map_combo.setMinimumHeight(30)
        for key, title in MAPS:
            self.map_combo.addItem(title, key)
        sg.addWidget(self.map_combo, 1, 0)

        sg.addWidget(_lbl("Match Length"), 0, 1)
        self.duration_combo = QtWidgets.QComboBox()
        self.duration_combo.setMinimumHeight(30)
        for label, secs in DURATION_PRESETS:
            self.duration_combo.addItem(label, secs)
        sg.addWidget(self.duration_combo, 1, 1)

        # Row 0 col 2: Seed
        sg.addWidget(_lbl("Kickoff Seed"), 0, 2)
        seed_row = QtWidgets.QHBoxLayout()
        seed_row.setSpacing(6)
        self.seed_spin = QtWidgets.QSpinBox()
        self.seed_spin.setRange(1, 999_999)
        self.seed_spin.setValue(random.randint(1, 9999))
        self.seed_spin.setMinimumHeight(30)
        rand_btn = QtWidgets.QPushButton("🎲")
        rand_btn.setToolTip("Randomize seed")
        rand_btn.setFixedSize(32, 30)
        rand_btn.setCursor(Qt.PointingHandCursor)
        rand_btn.clicked.connect(lambda: self.seed_spin.setValue(random.randint(1, 99999)))
        seed_row.addWidget(self.seed_spin, 1)
        seed_row.addWidget(rand_btn)
        sg.addLayout(seed_row, 1, 2)

        # Row 2: Options (Overtime + Temperature)
        opts_row = QtWidgets.QHBoxLayout()
        opts_row.setSpacing(18)
        self.overtime_chk = QtWidgets.QCheckBox("Sudden-Death Overtime if tied at 0:00")
        self.overtime_chk.setChecked(True)
        temp_lbl = QtWidgets.QLabel("Temperature:")
        temp_lbl.setStyleSheet("color: #CBD5E1; font-size: 12px;")
        self.temp_spin = QtWidgets.QDoubleSpinBox()
        self.temp_spin.setRange(0.0, 2.0)
        self.temp_spin.setSingleStep(0.05)
        self.temp_spin.setDecimals(2)
        self.temp_spin.setValue(0.30)
        self.temp_spin.setMinimumHeight(28)
        self.temp_spin.setFixedWidth(82)
        self.temp_spin.setToolTip(
            "Bot action sampling temperature: 0.00 = deterministic greedy, "
            "0.30 = natural varied play (default), 1.00 = full policy sampling"
        )
        opts_row.addWidget(self.overtime_chk)
        opts_row.addSpacing(8)
        opts_row.addWidget(temp_lbl)
        opts_row.addWidget(self.temp_spin)
        opts_row.addStretch(1)
        sg.addLayout(opts_row, 2, 0, 1, 3)

        sg.setColumnStretch(0, 2)
        sg.setColumnStretch(1, 2)
        sg.setColumnStretch(2, 1)
        outer.addWidget(settings_card)

        outer.addStretch(1)

        # ---- Launch Button ----
        bottom = QtWidgets.QHBoxLayout()
        note = QtWidgets.QLabel(
            "CPU RocketSim v3 simulation with authentic kickoffs, 0:00 ball-in-air rule, and goal explosions."
        )
        note.setStyleSheet("color: #64748B; font-size: 11px;")
        bottom.addWidget(note)
        bottom.addStretch(1)

        self.play_btn = QtWidgets.QPushButton("▶  Simulate && Watch Match")
        self.play_btn.setMinimumSize(220, 40)
        self.play_btn.setCursor(Qt.PointingHandCursor)
        self.play_btn.setStyleSheet(
            """
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2563EB, stop:1 #1D4ED8);
                color: #FFFFFF;
                font-size: 14px;
                font-weight: 700;
                border: none;
                border-radius: 7px;
                padding: 8px 20px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #3B82F6, stop:1 #2563EB);
            }
            QPushButton:pressed {
                background: #1E40AF;
            }
            """
        )
        self.play_btn.clicked.connect(self._on_start_clicked)
        bottom.addWidget(self.play_btn)
        outer.addLayout(bottom)

        # Default to 2v2 so user immediately sees multi-player slots ready to customize (e.g. 2v3)
        self._apply_preset(2, 2)

    def _apply_preset(self, nb: int, no: int) -> None:
        self.blue_card.set_player_count(nb)
        self.orange_card.set_player_count(no)
        self._update_vs_badge()

    def _update_vs_badge(self) -> None:
        self.vs_label.setText(f"{self.blue_card.player_count()}v{self.orange_card.player_count()}")

    def _on_swap_teams(self) -> None:
        b = self.blue_card.selected_bot_ids()
        o = self.orange_card.selected_bot_ids()
        self.blue_card.set_bot_ids(o)
        self.orange_card.set_bot_ids(b)
        self._update_vs_badge()

    def _on_open_replay(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open Agudo2 Match Replay",
            str(Path.cwd()),
            "Agudo2 Replay (*.agudo.json.gz *.json.gz);;All Files (*)",
        )
        if path:
            self.load_replay_requested.emit(path)

    def _filtered_specs(self) -> list[BotSpec]:
        if hasattr(self, "show_all_chk") and self.show_all_chk.isChecked():
            return list(self.specs)
        return [s for s in self.specs if s.is_flagship]

    def _on_filter_toggled(self, _checked: bool) -> None:
        vis = self._filtered_specs()
        self.blue_card.refresh_specs(vis, all_specs=self.specs)
        self.orange_card.refresh_specs(vis, all_specs=self.specs)

    def refresh_bot_library(self) -> None:
        """Reload bot specs (with updated checkpoints, ledger Elo, and display names) and refresh both team cards."""
        self.specs = discover_bots(self.repo_root)
        vis = self._filtered_specs()
        self.blue_card.refresh_specs(vis, all_specs=self.specs)
        self.orange_card.refresh_specs(vis, all_specs=self.specs)

    def all_custom_specs(self) -> dict[str, BotSpec]:
        merged: dict[str, BotSpec] = {}
        merged.update(self.blue_card.custom_specs)
        merged.update(self.orange_card.custom_specs)
        return merged

    def build_config(self) -> MatchConfig:
        custom = {}
        custom.update(self.blue_card.custom_specs)
        custom.update(self.orange_card.custom_specs)
        return MatchConfig(
            blue_bots=self.blue_card.selected_bot_ids(),
            orange_bots=self.orange_card.selected_bot_ids(),
            regulation_seconds=float(self.duration_combo.currentData()),
            overtime_enabled=bool(self.overtime_chk.isChecked()),
            seed=int(self.seed_spin.value()),
            temperature=float(self.temp_spin.value()),
            map_name=str(self.map_combo.currentData()),
            bot_specs_override=custom,
        )

    def _on_start_clicked(self) -> None:
        cfg = self.build_config()
        self.start_match_requested.emit(cfg)


class SimulationProgressWidget(QtWidgets.QWidget):
    """Live progress screen shown while RocketSim v3 simulates the match on CPU."""

    cancel_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setObjectName("SimProgressRoot")
        self.setStyleSheet(
            """
            QWidget#SimProgressRoot {
                background: #12151B;
                color: #E5E7EB;
                font-family: "Segoe UI", sans-serif;
            }
            QLabel {
                background: transparent;
                border: none;
            }
            """
        )

        outer = QtWidgets.QVBoxLayout(self)
        outer.setAlignment(Qt.AlignCenter)

        card = QtWidgets.QFrame()
        card.setFixedWidth(560)
        card.setStyleSheet(
            "QFrame { background: #1B1F27; border: 1px solid #2D3442; border-radius: 12px; }"
        )
        lay = QtWidgets.QVBoxLayout(card)
        lay.setContentsMargins(28, 26, 28, 26)
        lay.setSpacing(16)

        self.match_title = QtWidgets.QLabel("Simulating Match on RocketSim v3 (CPU)...")
        self.match_title.setAlignment(Qt.AlignCenter)
        self.match_title.setStyleSheet("font-size: 18px; font-weight: 700; color: #F9FAFB; border: none;")
        lay.addWidget(self.match_title)

        self.roster_lbl = QtWidgets.QLabel("")
        self.roster_lbl.setAlignment(Qt.AlignCenter)
        self.roster_lbl.setWordWrap(True)
        self.roster_lbl.setStyleSheet("font-size: 12px; color: #94A3B8; border: none;")
        lay.addWidget(self.roster_lbl)

        # Live mini scoreboard
        sb = QtWidgets.QHBoxLayout()
        sb.setSpacing(18)
        sb.addStretch(1)
        self.blue_score_lbl = QtWidgets.QLabel("0")
        self.blue_score_lbl.setStyleSheet("font-size: 40px; font-weight: 800; color: #3B82F6; border: none;")
        self.clock_lbl = QtWidgets.QLabel("5:00")
        self.clock_lbl.setStyleSheet(
            "font-size: 24px; font-weight: 700; color: #F8FAFC; background: #11141B; "
            "padding: 6px 18px; border-radius: 6px; border: 1px solid #334155;"
        )
        self.orange_score_lbl = QtWidgets.QLabel("0")
        self.orange_score_lbl.setStyleSheet("font-size: 40px; font-weight: 800; color: #F97316; border: none;")
        sb.addWidget(self.blue_score_lbl)
        sb.addWidget(self.clock_lbl)
        sb.addWidget(self.orange_score_lbl)
        sb.addStretch(1)
        lay.addLayout(sb)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setFixedHeight(22)
        self.progress.setStyleSheet(
            """
            QProgressBar {
                background: #11141B;
                border: 1px solid #334155;
                border-radius: 6px;
                text-align: center;
                color: #F8FAFC;
                font-weight: 600;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2563EB, stop:1 #38BDF8);
                border-radius: 5px;
            }
            """
        )
        lay.addWidget(self.progress)

        self.status_lbl = QtWidgets.QLabel("Loading CPU models...")
        self.status_lbl.setAlignment(Qt.AlignCenter)
        self.status_lbl.setStyleSheet("font-size: 13px; color: #CBD5E1; border: none;")
        lay.addWidget(self.status_lbl)

        self.stats_lbl = QtWidgets.QLabel("0 frames recorded · 0.0s elapsed")
        self.stats_lbl.setAlignment(Qt.AlignCenter)
        self.stats_lbl.setStyleSheet("font-size: 11px; color: #64748B; border: none;")
        lay.addWidget(self.stats_lbl)

        cancel_btn = QtWidgets.QPushButton("Cancel Simulation")
        cancel_btn.setFixedWidth(160)
        cancel_btn.setCursor(Qt.PointingHandCursor)
        cancel_btn.setStyleSheet(
            "QPushButton { background: #2D1F24; color: #FCA5A5; border: 1px solid #7F1D1D; "
            "border-radius: 6px; padding: 7px 14px; font-weight: 600; }"
            "QPushButton:hover { background: #451A22; }"
        )
        cancel_btn.clicked.connect(self.cancel_requested.emit)
        lay.addWidget(cancel_btn, 0, Qt.AlignCenter)

        outer.addWidget(card)

    def reset_for_match(self, matchup_label: str, roster_summary: str, reg_seconds: float) -> None:
        self.match_title.setText(f"Simulating {matchup_label} Match (RocketSim v3 · CPU)")
        self.roster_lbl.setText(roster_summary)
        self.blue_score_lbl.setText("0")
        self.orange_score_lbl.setText("0")
        mins, secs = divmod(int(round(reg_seconds)), 60)
        self.clock_lbl.setText(f"{mins}:{secs:02d}")
        self.progress.setValue(0)
        self.status_lbl.setText("Loading CPU models...")
        self.stats_lbl.setText("0 frames recorded · 0.0s elapsed")

    def update_progress(self, p: MatchProgress) -> None:
        self.progress.setValue(int(max(0.0, min(1.0, p.fraction)) * 1000))
        self.blue_score_lbl.setText(str(p.score_blue))
        self.orange_score_lbl.setText(str(p.score_orange))
        if p.is_overtime:
            self.clock_lbl.setText("OT")
        else:
            mins, secs = divmod(max(0, int(round(p.clock_seconds_left))), 60)
            self.clock_lbl.setText(f"{mins}:{secs:02d}")
        self.status_lbl.setText(p.status)
        self.stats_lbl.setText(f"{p.frames_recorded:,} frames recorded · {p.sim_elapsed_seconds:.1f}s elapsed")
