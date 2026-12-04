#!/usr/bin/env python3
"""Render broadcast-style 3D + tactical 20-30s MP4 highlight clips directly from RocketSim."""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.eval import (
    ATBAGoalShooterBot,
    ElementBot,
    EntityTxPolicy,
    EvalPolicy,
    LondonBot,
    NectoBot,
    NextoBot,
    TensorBot,
)
from rl.eval.bots import ACTION_TABLE_90, policy_act_controls
from sim_core import TERMINAL_NORMAL, make_sim_group

FIELD_X = 4096.0
FIELD_Y = 5120.0
FIELD_Z = 2044.0
GOAL_HALF_W = 893.0
GOAL_H = 643.0
GOAL_DEPTH = 880.0


def _decode_controls_label(ctrl: Any) -> str:
    c = [float(x) for x in ctrl]
    parts: list[str] = []
    if c[5] > 0.5:
        parts.append("JUMP/FLIP")
    if c[0] > 0.25:
        parts.append("FWD")
    elif c[0] < -0.25:
        parts.append("REV")
    if c[1] > 0.25:
        parts.append(f"R({c[1]:.1f})" if c[1] < 0.75 else "R")
    elif c[1] < -0.25:
        parts.append(f"L({-c[1]:.1f})" if c[1] > -0.75 else "L")
    if c[6] > 0.5:
        parts.append("BOOST")
    if c[7] > 0.5:
        parts.append("HB")
    return "+".join(parts) if parts else "COAST"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


class _BroadcastRenderer:
    """Renders 1280x720 dual-view (3D broadcast + top-down/elevation HUD) frames."""

    def __init__(self, blue_name: str, orange_name: str) -> None:
        self.w = 1280
        self.h = 720
        self.blue_name = blue_name
        self.orange_name = orange_name
        self.f_big = _load_font(28)
        self.f_med = _load_font(17)
        self.f_sm = _load_font(14)

        # Static 3D broadcast camera positioned on the sideline so BOTH goals fit cleanly in frame
        self.cam_pos = np.array([-9200.0, 0.0, 4700.0], dtype=np.float64)
        self.cam_target = np.array([0.0, 0.0, 260.0], dtype=np.float64)
        fwd = self.cam_target - self.cam_pos
        self.cam_fwd = fwd / np.linalg.norm(fwd)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.cam_right = np.cross(self.cam_fwd, world_up)
        self.cam_right /= np.linalg.norm(self.cam_right)
        self.cam_up = np.cross(self.cam_right, self.cam_fwd)
        self.focal = 620.0
        self.vp_cx = 435.0
        self.vp_cy = 375.0

    def _proj(self, x: float, y: float, z: float) -> tuple[float, float, float] | None:
        p = np.array([x, y, z], dtype=np.float64) - self.cam_pos
        cz = float(np.dot(p, self.cam_fwd))
        if cz < 50.0:
            return None
        cx = float(np.dot(p, self.cam_right))
        cy = float(np.dot(p, self.cam_up))
        sx = self.vp_cx + self.focal * (cx / cz)
        sy = self.vp_cy - self.focal * (cy / cz)
        return (sx, sy, cz)

    def _line3d(self, draw: ImageDraw.ImageDraw, p0: tuple[float, float, float], p1: tuple[float, float, float], color, width: int = 1) -> None:
        a = self._proj(*p0)
        b = self._proj(*p1)
        if a is not None and b is not None:
            draw.line([(a[0], a[1]), (b[0], b[1])], fill=color, width=width)

    def _draw_3d_pitch(self, draw: ImageDraw.ImageDraw) -> None:
        # Pitch floor quad
        corners = [
            (-FIELD_X, -FIELD_Y, 0.0),
            (FIELD_X, -FIELD_Y, 0.0),
            (FIELD_X, FIELD_Y, 0.0),
            (-FIELD_X, FIELD_Y, 0.0),
        ]
        pts = [self._proj(*c) for c in corners]
        if all(p is not None for p in pts):
            draw.polygon([(p[0], p[1]) for p in pts if p is not None], fill=(22, 46, 34))

        # Subtle turf stripes & grid
        for y in range(-4096, 4097, 1024):
            self._line3d(draw, (-FIELD_X, float(y), 0.0), (FIELD_X, float(y), 0.0), (34, 68, 50), 1)
        for x in range(-3072, 3073, 1024):
            self._line3d(draw, (float(x), -FIELD_Y, 0.0), (float(x), FIELD_Y, 0.0), (34, 68, 50), 1)

        # Midfield line & center circle
        self._line3d(draw, (-FIELD_X, 0.0, 0.0), (FIELD_X, 0.0, 0.0), (140, 185, 160), 2)
        n_seg = 28
        r_c = 1150.0
        for i in range(n_seg):
            a0 = 2.0 * math.pi * i / n_seg
            a1 = 2.0 * math.pi * (i + 1) / n_seg
            self._line3d(
                draw,
                (r_c * math.cos(a0), r_c * math.sin(a0), 0.0),
                (r_c * math.cos(a1), r_c * math.sin(a1), 0.0),
                (120, 165, 140),
                2,
            )

        # Stadium perimeter walls (floor & mid-wall rail)
        for z, col, w in [(0.0, (170, 190, 180), 2), (FIELD_Z, (52, 65, 80), 1)]:
            self._line3d(draw, (-FIELD_X, -FIELD_Y, z), (FIELD_X, -FIELD_Y, z), col, w)
            self._line3d(draw, (FIELD_X, -FIELD_Y, z), (FIELD_X, FIELD_Y, z), col, w)
            self._line3d(draw, (FIELD_X, FIELD_Y, z), (-FIELD_X, FIELD_Y, z), col, w)
            self._line3d(draw, (-FIELD_X, FIELD_Y, z), (-FIELD_X, -FIELD_Y, z), col, w)
        for cx in (-FIELD_X, FIELD_X):
            for cy in (-FIELD_Y, FIELD_Y):
                self._line3d(draw, (cx, cy, 0.0), (cx, cy, FIELD_Z), (52, 65, 80), 1)

        # Blue goal (y = -FIELD_Y) & Orange goal (y = +FIELD_Y)
        for sign, col in [(-1.0, (60, 150, 255)), (1.0, (255, 145, 50))]:
            gy = sign * FIELD_Y
            gy_back = sign * (FIELD_Y + GOAL_DEPTH)
            # Goal mouth frame
            self._line3d(draw, (-GOAL_HALF_W, gy, 0.0), (-GOAL_HALF_W, gy, GOAL_H), col, 3)
            self._line3d(draw, (GOAL_HALF_W, gy, 0.0), (GOAL_HALF_W, gy, GOAL_H), col, 3)
            self._line3d(draw, (-GOAL_HALF_W, gy, GOAL_H), (GOAL_HALF_W, gy, GOAL_H), col, 3)
            self._line3d(draw, (-GOAL_HALF_W, gy, 0.0), (GOAL_HALF_W, gy, 0.0), col, 2)
            # Goal depth box
            self._line3d(draw, (-GOAL_HALF_W, gy, GOAL_H), (-GOAL_HALF_W, gy_back, GOAL_H), col, 2)
            self._line3d(draw, (GOAL_HALF_W, gy, GOAL_H), (GOAL_HALF_W, gy_back, GOAL_H), col, 2)
            self._line3d(draw, (-GOAL_HALF_W, gy_back, 0.0), (-GOAL_HALF_W, gy_back, GOAL_H), col, 1)
            self._line3d(draw, (GOAL_HALF_W, gy_back, 0.0), (GOAL_HALF_W, gy_back, GOAL_H), col, 1)
            self._line3d(draw, (-GOAL_HALF_W, gy_back, GOAL_H), (GOAL_HALF_W, gy_back, GOAL_H), col, 1)
            self._line3d(draw, (-GOAL_HALF_W, gy_back, 0.0), (GOAL_HALF_W, gy_back, 0.0), col, 1)

    def _draw_3d_car(
        self,
        draw: ImageDraw.ImageDraw,
        car: dict[str, Any],
        act_idx: int,
        color: tuple[int, int, int],
        accent: tuple[int, int, int],
    ) -> None:
        pos = np.array(car["pos"], dtype=np.float64)
        fwd = np.array(car["forward"], dtype=np.float64)
        right = np.array(car["right"], dtype=np.float64)
        up = np.array(car["up"], dtype=np.float64)
        ctrl = ACTION_TABLE_90[act_idx]

        # Ground shadow & height drop-line when airborne/on-wall
        sh = self._proj(pos[0], pos[1], 0.0)
        pc = self._proj(pos[0], pos[1], pos[2])
        if sh is not None and pc is not None:
            r_sh = max(5.0, 95000.0 / sh[2])
            draw.ellipse((sh[0] - r_sh, sh[1] - r_sh * 0.55, sh[0] + r_sh, sh[1] + r_sh * 0.55), fill=(12, 24, 18))
            if pos[2] > 60.0:
                draw.line([(sh[0], sh[1]), (pc[0], pc[1])], fill=(150, 170, 180), width=1)

        # Oriented car box footprint (scaled up slightly for broadcast readability)
        hl, hw, hh = 150.0, 95.0, 55.0
        base_pts = [
            pos + fwd * hl + right * hw,
            pos + fwd * hl - right * hw,
            pos - fwd * hl - right * hw,
            pos - fwd * hl + right * hw,
        ]
        top_pts = [p + up * (hh * 1.4) for p in base_pts]
        proj_base = [self._proj(*p) for p in base_pts]
        proj_top = [self._proj(*p) for p in top_pts]

        if all(p is not None for p in proj_base):
            b2 = [(p[0], p[1]) for p in proj_base if p is not None]
            draw.polygon(b2, fill=color, outline=(245, 250, 255))
        if all(p is not None for p in proj_top):
            t2 = [(p[0], p[1]) for p in proj_top if p is not None]
            draw.polygon(t2, fill=accent, outline=(255, 255, 255))

        # Nose forward indicator
        nose = self._proj(*(pos + fwd * (hl * 1.55) + up * 25.0))
        if pc is not None and nose is not None:
            draw.line([(pc[0], pc[1]), (nose[0], nose[1])], fill=(255, 255, 255), width=3)

        # Boost flame behind car
        if ctrl[6] > 0.5 and float(car["boost"]) > 0.5:
            tail = self._proj(*(pos - fwd * (hl * 1.05) + up * 20.0))
            flame = self._proj(*(pos - fwd * (hl * 2.4) + up * 20.0))
            if tail is not None and flame is not None:
                draw.line([(tail[0], tail[1]), (flame[0], flame[1])], fill=(255, 215, 60), width=5)

        # Powerslide yellow halo / Jump cyan ring
        if pc is not None:
            if ctrl[7] > 0.5:
                draw.ellipse((pc[0] - 18, pc[1] - 12, pc[0] + 18, pc[1] + 12), outline=(255, 230, 70), width=2)
            if ctrl[5] > 0.5:
                draw.ellipse((pc[0] - 24, pc[1] - 24, pc[0] + 24, pc[1] + 24), outline=(120, 255, 255), width=3)

    def _draw_3d_ball(self, draw: ImageDraw.ImageDraw, ball: dict[str, Any], trail: list[tuple[float, float, float]]) -> None:
        # Fading ball trail
        n = len(trail)
        for i in range(1, n):
            alpha = i / max(n, 1)
            c = int(80 + 170 * alpha)
            self._line3d(draw, trail[i - 1], trail[i], (c, c, int(90 + 130 * alpha)), 2)

        bx, by, bz = ball["pos"]
        sh = self._proj(bx, by, 0.0)
        pb = self._proj(bx, by, bz)
        if sh is not None and pb is not None:
            r_sh = max(5.0, 92000.0 / sh[2])
            draw.ellipse((sh[0] - r_sh, sh[1] - r_sh * 0.5, sh[0] + r_sh, sh[1] + r_sh * 0.5), fill=(8, 16, 12))
            if bz > 110.0:
                draw.line([(sh[0], sh[1]), (pb[0], pb[1])], fill=(230, 230, 120), width=2)
            r_b = max(7.0, 95000.0 / pb[2])
            draw.ellipse((pb[0] - r_b, pb[1] - r_b, pb[0] + r_b, pb[1] + r_b), fill=(242, 245, 250), outline=(45, 55, 65), width=2)

    def _draw_topdown_and_elevation(
        self,
        draw: ImageDraw.ImageDraw,
        state: dict[str, Any],
        trail: list[tuple[float, float, float]],
    ) -> None:
        # Top-down tactical pitch box on right panel: x in [885..1235], y in [88..478]
        tx0, ty0, tw, th = 895, 86, 330, 412
        draw.rectangle((tx0, ty0, tx0 + tw, ty0 + th), fill=(20, 42, 32), outline=(140, 170, 155), width=2)
        mid_y = ty0 + th // 2
        draw.line([(tx0, mid_y), (tx0 + tw, mid_y)], fill=(100, 145, 125), width=1)
        # Goals (Orange top, Blue bottom -> map y in [-5120, +5120] to [ty0+th, ty0])
        def map_xy(x: float, y: float) -> tuple[float, float]:
            px = tx0 + ((x + FIELD_X) / (2.0 * FIELD_X)) * tw
            py = ty0 + ((FIELD_Y - y) / (2.0 * FIELD_Y)) * th
            return px, py

        # Goal mouths
        gx0, gy_o = map_xy(-GOAL_HALF_W, FIELD_Y)
        gx1, _ = map_xy(GOAL_HALF_W, FIELD_Y)
        draw.rectangle((gx0, gy_o - 10, gx1, gy_o), fill=(255, 140, 45))
        _, gy_b = map_xy(-GOAL_HALF_W, -FIELD_Y)
        draw.rectangle((gx0, gy_b, gx1, gy_b + 10), fill=(60, 150, 255))

        # Boost pads
        for pad in state["boost_pads"]:
            px, py = map_xy(pad["pos"][0], pad["pos"][1])
            r = 4 if pad["pos"][2] > 72.0 else 2
            col = (245, 200, 55) if pad["is_active"] else (65, 70, 60)
            draw.ellipse((px - r, py - r, px + r, py + r), fill=col)

        # Ball trail + ball
        for i in range(1, len(trail)):
            p0 = map_xy(trail[i - 1][0], trail[i - 1][1])
            p1 = map_xy(trail[i][0], trail[i][1])
            draw.line([p0, p1], fill=(180, 190, 160), width=1)
        bx, by, bz = state["ball"]["pos"]
        bpx, bpy = map_xy(bx, by)
        draw.ellipse((bpx - 6, bpy - 6, bpx + 6, bpy + 6), fill=(248, 250, 255), outline=(40, 40, 40))

        # Cars on top-down
        for idx, col in [(0, (65, 165, 255)), (1, (255, 145, 50))]:
            c = state["cars"][idx]
            cx, cy = map_xy(c["pos"][0], c["pos"][1])
            fx, fy = c["forward"][0], c["forward"][1]
            draw.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=col, outline=(255, 255, 255))
            draw.line([(cx, cy), (cx + fx * 14.0, cy - fy * 14.0)], fill=(255, 255, 255), width=2)

        # Side Elevation Strip (Y vs Z): shows height of ball vs cars!
        ex0, ey0, ew, eh = 895, 520, 330, 92
        draw.rectangle((ex0, ey0, ex0 + ew, ey0 + eh), fill=(18, 24, 34), outline=(100, 120, 140), width=1)
        draw.text((ex0 + 6, ey0 + 3), "ELEVATION (Y vs Z)", fill=(160, 180, 200), font=self.f_sm)

        def map_yz(y: float, z: float) -> tuple[float, float]:
            # Match 3D broadcast orientation: Orange (+Y) on LEFT, Blue (-Y) on RIGHT
            px = ex0 + ((FIELD_Y - y) / (2.0 * FIELD_Y)) * ew
            py = ey0 + eh - (max(0.0, min(FIELD_Z, z)) / FIELD_Z) * (eh - 18) - 4
            return px, py

        # Crossbar height guide (Orange left, Blue right)
        _, gz_y = map_yz(0.0, GOAL_H)
        draw.line([(ex0, gz_y), (ex0 + 18, gz_y)], fill=(255, 145, 50), width=2)
        draw.line([(ex0 + ew - 18, gz_y), (ex0 + ew, gz_y)], fill=(60, 150, 255), width=2)
        eb_x, eb_y = map_yz(by, bz)
        draw.ellipse((eb_x - 5, eb_y - 5, eb_x + 5, eb_y + 5), fill=(250, 250, 255))
        for idx, col in [(0, (65, 165, 255)), (1, (255, 145, 50))]:
            c = state["cars"][idx]
            ecx, ecy = map_yz(c["pos"][1], c["pos"][2])
            draw.rectangle((ecx - 5, ecy - 4, ecx + 5, ecy + 4), fill=col)

    def render_frame(
        self,
        state: dict[str, Any],
        act_blue: int,
        act_orange: int,
        blue_goals: int,
        orange_goals: int,
        clock_s: float,
        trail: list[tuple[float, float, float]],
        banner: str | None = None,
    ) -> bytes:
        img = Image.new("RGB", (self.w, self.h), (12, 16, 24))
        draw = ImageDraw.Draw(img)

        # 1) 3D broadcast view
        self._draw_3d_pitch(draw)
        # Depth-sort cars & ball roughly back-to-front
        self._draw_3d_car(draw, state["cars"][0], act_blue, (45, 130, 245), (105, 185, 255))
        self._draw_3d_car(draw, state["cars"][1], act_orange, (235, 115, 30), (255, 175, 85))
        self._draw_3d_ball(draw, state["ball"], trail)

        # 2) Clean right-panel backdrop + Top-down & elevation side panels
        draw.rectangle((872, 60, self.w, 628), fill=(12, 16, 24))
        draw.line([(872, 60), (872, 628)], fill=(50, 68, 90), width=2)
        self._draw_topdown_and_elevation(draw, state, trail)

        # 3) Top scoreboard HUD (matches 3D broadcast view: ORANGE on LEFT, BLUE on RIGHT)
        draw.rectangle((0, 0, self.w, 60), fill=(16, 22, 34))
        draw.line([(0, 60), (self.w, 60)], fill=(60, 80, 105), width=2)
        draw.text((24, 16), f"ORANGE: {self.orange_name}", fill=(255, 165, 80), font=self.f_med)
        mins = int(clock_s) // 60
        secs = int(clock_s) % 60
        # Color-coded score matching left=ORANGE, right=BLUE
        draw.text((480, 13), f"{orange_goals}", fill=(255, 165, 80), font=self.f_big)
        draw.text((512, 13), "-", fill=(220, 225, 235), font=self.f_big)
        draw.text((536, 13), f"{blue_goals}", fill=(95, 180, 255), font=self.f_big)
        draw.text((590, 13), f"[{mins:02d}:{secs:02d}]", fill=(245, 248, 255), font=self.f_big)
        draw.text((895, 16), f"BLUE: {self.blue_name}", fill=(95, 180, 255), font=self.f_med)

        # 4) Bottom telemetry bar
        draw.rectangle((0, 628, self.w, self.h), fill=(16, 22, 34))
        draw.line([(0, 628), (self.w, 628)], fill=(60, 80, 105), width=2)
        c0 = state["cars"][0]
        c1 = state["cars"][1]
        v0 = math.sqrt(sum(x * x for x in c0["vel"]))
        v1 = math.sqrt(sum(x * x for x in c1["vel"]))
        bv = math.sqrt(sum(x * x for x in state["ball"]["vel"]))
        draw.text(
            (20, 638),
            f"BLUE   boost={c0['boost']:5.1f}  spd={v0:4.0f}  z={c0['pos'][2]:4.0f}  "
            f"{'GND' if c0['is_on_ground'] else 'AIR'}  act={_decode_controls_label(c0['last_controls'])}",
            fill=(110, 195, 255),
            font=self.f_med,
        )
        draw.text(
            (20, 672),
            f"ORANGE boost={c1['boost']:5.1f}  spd={v1:4.0f}  z={c1['pos'][2]:4.0f}  "
            f"{'GND' if c1['is_on_ground'] else 'AIR'}  act={_decode_controls_label(c1['last_controls'])}",
            fill=(255, 175, 95),
            font=self.f_med,
        )
        draw.text(
            (895, 652),
            f"BALL spd={bv:4.0f} uu/s   z={state['ball']['pos'][2]:4.0f} uu",
            fill=(235, 240, 245),
            font=self.f_med,
        )

        # 5) Optional GOAL banner
        if banner:
            draw.rectangle((220, 260, 640, 340), fill=(15, 25, 45), outline=(255, 220, 80), width=3)
            draw.text((265, 286), banner, fill=(255, 230, 90), font=self.f_big)

        return img.tobytes()


def _build_policy(spec: str, device: str) -> EvalPolicy:
    low = spec.lower()
    if low == "atba":
        return ATBAGoalShooterBot()
    if low == "tensorbot":
        return TensorBot(REPO_ROOT / "third_party_bots" / "tensorbot", device=device)
    if low == "element":
        return ElementBot(REPO_ROOT / "third_party_bots" / "element" / "model.p", device=device)
    if low == "necto":
        return NectoBot(REPO_ROOT / "third_party_bots" / "necto" / "necto-model.pt", device=device)
    if low == "nexto":
        return NextoBot(REPO_ROOT / "third_party_bots" / "nexto" / "nexto-model.pt", device=device)
    if low == "london":
        return LondonBot(REPO_ROOT / "third_party_bots" / "redd", device=device)
    return EntityTxPolicy(spec, device=device, deterministic=True)


def _encode_mp4(frames_rgb: list[bytes], out_path: Path, fps: int = 30) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        "1280x720",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-preset",
        "fast",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for raw in frames_rgb:
        proc.stdin.write(raw)
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (rc={rc}): {err[-500:]}")


def record_and_render_clips(
    blue_spec: str,
    orange_spec: str,
    out_dir: Path,
    *,
    num_clips: int = 2,
    clip_seconds: float = 25.0,
    max_search_seconds: float = 240.0,
    seed: int = 2026,
    device: str = "cpu",
    require_blue_goal: bool = True,
) -> list[Path]:
    blue = _build_policy(blue_spec, device)
    orange = _build_policy(orange_spec, device)
    renderer = _BroadcastRenderer(blue.name, orange.name)

    use_direct = bool(
        getattr(blue, "is_factored", False) or getattr(orange, "is_factored", False)
    )
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=1,
        base_seed=seed,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        no_touch_seconds=0.0,
        max_episode_seconds=0.0,
        collision_meshes_dir=REPO_ROOT / "assets",
        pin_memory=False,
        use_direct_controls=use_direct,
    )
    grp.reset_all()
    blue.reset()
    orange.reset()

    hz = 15  # 120 / tick_skip(8)
    clip_steps = int(round(clip_seconds * hz))
    max_steps = int(round(max_search_seconds * hz))

    ring: list[dict[str, Any]] = []
    trail: list[tuple[float, float, float]] = []
    saved: list[Path] = []
    blue_goals = 0
    orange_goals = 0

    for step in range(max_steps):
        st = grp.get_arena_state(0)
        if use_direct:
            c0 = policy_act_controls(blue, st, 0, buf.entities[0], buf.entity_mask[0], buf.action_mask[0])
            c1 = policy_act_controls(orange, st, 1, buf.entities[1], buf.entity_mask[1], buf.action_mask[1])
            buf.controls[0].copy_(torch.from_numpy(c0))
            buf.controls[1].copy_(torch.from_numpy(c1))
            a0 = 0
            a1 = 0
        else:
            a0 = blue.act(st, 0, buf.entities[0], buf.entity_mask[0], buf.action_mask[0])
            a1 = orange.act(st, 1, buf.entities[1], buf.entity_mask[1], buf.action_mask[1])
            buf.actions[0] = a0
            buf.actions[1] = a1

        bpos = tuple(float(x) for x in st["ball"]["pos"])
        trail.append(bpos)
        if len(trail) > 18:
            trail.pop(0)

        ring.append(
            {
                "state": st,
                "a0": a0,
                "a1": a1,
                "bg": blue_goals,
                "og": orange_goals,
                "clock_s": step / float(hz),
                "trail": list(trail),
            }
        )
        if len(ring) > clip_steps:
            ring.pop(0)

        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()

        if int(buf.terminals[0].item()) == TERMINAL_NORMAL:
            r_blue = float(buf.rewards[0, 0].item())
            scored_blue = r_blue > 0.0
            if scored_blue:
                blue_goals += 1
            elif r_blue < 0.0:
                orange_goals += 1

            should_save = (scored_blue if require_blue_goal else True) and len(ring) >= int(hz * 4)
            if should_save:
                frames: list[bytes] = []
                for item in ring:
                    raw = renderer.render_frame(
                        item["state"],
                        item["a0"],
                        item["a1"],
                        item["bg"],
                        item["og"],
                        item["clock_s"],
                        item["trail"],
                    )
                    # 15 Hz sim -> 30 fps video (2 frames per sim step)
                    frames.append(raw)
                    frames.append(raw)
                # Hold 2.0s celebration banner on final frame
                last = ring[-1]
                banner = f"GOAL! ({blue.name})" if scored_blue else f"GOAL! ({orange.name})"
                banner_raw = renderer.render_frame(
                    last["state"],
                    last["a0"],
                    last["a1"],
                    blue_goals,
                    orange_goals,
                    last["clock_s"],
                    last["trail"],
                    banner=banner,
                )
                for _ in range(60):
                    frames.append(banner_raw)

                out_file = out_dir / f"clip_{len(saved) + 1:02d}_{blue.name}_vs_{orange.name}_s{seed}.mp4"
                _encode_mp4(frames, out_file, fps=30)
                saved.append(out_file)
                print(f"Saved clip {out_file} ({len(frames) / 30.0:.1f}s, score {blue_goals}-{orange_goals})")
                if len(saved) >= num_clips:
                    break

            blue.reset()
            orange.reset()
            trail.clear()
            ring.clear()

    return saved


def main() -> None:
    p = argparse.ArgumentParser(description="Render 20-30s RocketSim broadcast highlight clips to MP4")
    p.add_argument("--blue", required=True, help="Bundle path or bot name (atba|tensorbot|element|necto|nexto|london)")
    p.add_argument("--orange", required=True, help="Bundle path or bot name")
    p.add_argument("--out-dir", type=str, default="runs/clips")
    p.add_argument("--num-clips", type=int, default=2)
    p.add_argument("--clip-seconds", type=float, default=25.0)
    p.add_argument("--max-search-seconds", type=float, default=240.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--any-goal", action="store_true", help="Clip on either team's goal instead of Blue goals only")
    args = p.parse_args()

    clips = record_and_render_clips(
        args.blue,
        args.orange,
        Path(args.out_dir),
        num_clips=args.num_clips,
        clip_seconds=args.clip_seconds,
        max_search_seconds=args.max_search_seconds,
        seed=args.seed,
        device=args.device,
        require_blue_goal=not args.any_goal,
    )
    if not clips:
        print("No matching scoring clips found within max_search_seconds.")


if __name__ == "__main__":
    main()
