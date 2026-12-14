"""Agudo Broadcast HUD v2 — Matte Obsidian & Molten Amber telemetry overlays for live playback & MP4 export.

All HUD widgets are rasterized at 2x supersampling via PIL (downsampled with LANCZOS) and cached as
OpenGL RGBA textures keyed by content + viewport height, so both live 60 FPS playback and offline
720p/1080p MP4 exports stay razor-sharp and virtually free per frame.
"""
from __future__ import annotations

import math
import os
import re
from typing import Any

import moderngl
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from pyrr import Matrix44

# ---- Agudo Telemetry Dashboard v2 Palette (Matte Obsidian & Molten Amber) ----
COL_CARD = (16, 18, 22, 224)          # #101216 @ 88%
COL_CARD_SCORE = (16, 18, 22, 232)    # #101216 @ 91%
COL_WELL = (8, 9, 11, 214)            # #08090B @ 84%
COL_WELL_BOOST = (8, 9, 11, 206)      # #08090B @ 81%
COL_WELL_BANNER = (8, 9, 11, 232)     # #08090B @ 91%
COL_BORDER = (35, 39, 48, 255)        # #232730
COL_BORDER_EMPH = (46, 51, 64, 255)   # #2E3340

COL_AMBER = (245, 158, 45, 255)       # #F59E2D
COL_AMBER_HI = (255, 180, 67, 255)    # #FFB443
COL_AMBER_MUTE = (184, 106, 20, 255)  # #B86A14

COL_TEXT = (234, 236, 239, 255)       # #EAECEF
COL_TEXT_SEC = (216, 220, 227, 255)   # #D8DCE3
COL_TEXT_MUTE = (139, 146, 158, 255)  # #8B929E
COL_TEXT_DIM = (90, 98, 112, 255)     # #5A6270

COL_BLUE = (59, 130, 246, 255)        # #3B82F6
COL_BLUE_HI = (96, 165, 250, 255)     # #60A5FA
COL_BLUE_TINT = (59, 130, 246, 42)    # rgba(59,130,246,0.16)
COL_BLUE_CHIP_BORDER = (59, 130, 246, 155)

COL_ORANGE = (249, 115, 22, 255)      # #F97316
COL_ORANGE_HI = (251, 146, 60, 255)   # #FB923C
COL_ORANGE_TINT = (249, 115, 22, 42)  # rgba(249,115,22,0.16)
COL_ORANGE_CHIP_BORDER = (249, 115, 22, 155)

_HUD_VERT = """
#version 330
in vec2 in_pos;
in vec2 in_uv;
uniform mat4 m_vp;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = m_vp * vec4(in_pos, 0.0, 1.0);
}
"""

_HUD_FRAG = """
#version 330
uniform sampler2D u_tex;
uniform float u_alpha;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec4 c = texture(u_tex, v_uv);
    f_color = vec4(c.rgb, c.a * u_alpha);
}
"""

# Analytical GPU HDR Boost Gauge shader: obsidian well, brushed-silver metallic bezel,
# 270-deg molten-orange/amber arc that radiates multi-layer HDR bloom strictly where filled,
# plus a luminous fill-tip flare and dynamic inner reflection.
_BOOST_HDR_FRAG = """
#version 330
uniform float u_fill;    // 0.0 .. 1.0 smooth boost fraction
in vec2 v_uv;
out vec4 f_color;

const float PI = 3.14159265359;
const float START_ANG = 0.75 * PI;   // 135 deg (7:30 o'clock, y-down screen space)
const float SWEEP_ANG = 1.50 * PI;   // 270 deg clockwise sweep to 45 deg (4:30 o'clock)

// Shortest distance from point p (in normalized dial coords, dial radius = 1.0) to a circular arc
float dist_to_arc(vec2 p, float r_arc, float ang_rel, float fill_ang) {
    if (fill_ang <= 1e-4) return 10.0;
    float clamped_a = clamp(ang_rel, 0.0, fill_ang);
    float world_a = START_ANG + clamped_a;
    vec2 closest = vec2(cos(world_a), sin(world_a)) * r_arc;
    return length(p - closest);
}

void main() {
    // Map v_uv [0..1] (with top-left origin) -> centered p in [-1.32 .. +1.32] (extra margin for outer HDR bloom!)
    vec2 p = (v_uv * 2.0 - 1.0) * 1.32;
    float r = length(p);
    float aa = max(fwidth(r), 0.012);

    // Clockwise angle from START_ANG (y-down: 0 = right, PI/2 = bottom, PI = left, 1.5*PI = top)
    float a_raw = atan(p.y, p.x);
    if (a_raw < 0.0) a_raw += 2.0 * PI;
    float a_rel = mod(a_raw - START_ANG + 2.0 * PI, 2.0 * PI);   // 0 at 7:30 -> 1.5*PI at 4:30

    // Distance to nearest point on the 270 deg track
    float in_gap = step(SWEEP_ANG, a_rel);
    float a_track = (in_gap > 0.5) ? (a_rel > SWEEP_ANG + 0.25 * PI ? 0.0 : SWEEP_ANG) : a_rel;
    float r_arc = 0.835;
    float arc_half_w = 0.068;

    // ---- 1. Drop shadow + Matte Obsidian well + Brushed Silver metallic bezel ----
    float shadow = exp(-max(r - 0.96, 0.0) * 6.5) * 0.42 * smoothstep(1.30, 0.95, r);
    float disc_mask = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, r);

    // Subtle radial obsidian depth gradient
    vec3 well_col = mix(vec3(0.032, 0.036, 0.044), vec3(0.018, 0.020, 0.026), smoothstep(0.0, 0.92, r));
    // Brushed silver specular bezel (top-left overcast highlight -> bottom-right obsidian shadow)
    float rim_mask = smoothstep(0.955 - aa, 0.968, r) * (1.0 - smoothstep(1.0 - aa, 1.0 + aa, r));
    float bezel_dir = dot(normalize(p + vec2(1e-5)), normalize(vec2(-0.65, -0.76)));
    vec3 bezel_col = mix(vec3(0.11, 0.125, 0.155), vec3(0.36, 0.40, 0.48), bezel_dir * 0.5 + 0.5);

    // Unfilled recessed track groove + subtle brushed-silver 25% tick notches
    float d_track = length(p - vec2(cos(START_ANG + a_track), sin(START_ANG + a_track)) * r_arc);
    float track_mask = 1.0 - smoothstep(arc_half_w - aa, arc_half_w + aa, d_track);
    float tick_u = a_rel / SWEEP_ANG;
    float near_tick = 1.0 - smoothstep(0.0, 0.012, abs(fract(tick_u * 4.0 + 0.5) - 0.5) / 4.0);
    float tick_band = step(a_rel, SWEEP_ANG + 0.02) * smoothstep(0.73, 0.745, r) * (1.0 - smoothstep(0.92, 0.935, r));
    vec3 track_col = vec3(0.095, 0.105, 0.128) + vec3(0.12, 0.135, 0.16) * near_tick * tick_band * 0.65;

    vec3 base_rgb = well_col;
    base_rgb = mix(base_rgb, track_col, track_mask * 0.92);
    base_rgb = mix(base_rgb, bezel_col, rim_mask);
    float base_a = max(disc_mask * 0.88, rim_mask * 0.96);

    // ---- 2. HDR Active Fill Arc + Multi-Layer Molten Glow Where It Fills ----
    float fill_ang = clamp(u_fill, 0.0, 1.0) * SWEEP_ANG;
    vec3 hdr_glow = vec3(0.0);
    float glow_a = 0.0;

    if (u_fill > 0.004) {
        // Compute exact distance to the FILLED portion of the arc (0 .. fill_ang)
        float d_fill = dist_to_arc(p, r_arc, a_rel, fill_ang);
        // Handle wrap-around near the 7:30 start edge so angles just inside the bottom gap distance cleanly to start/tip
        vec2 p_start = vec2(cos(START_ANG), sin(START_ANG)) * r_arc;
        vec2 p_tip = vec2(cos(START_ANG + fill_ang), sin(START_ANG + fill_ang)) * r_arc;
        d_fill = min(d_fill, min(length(p - p_start), length(p - p_tip)));

        // Position along the filled arc (0 = start, 1 = leading fill edge)
        float t_along = clamp(a_rel / max(fill_ang, 1e-4), 0.0, 1.0);
        // Energy ramp: deep molten orange -> molten amber -> incandescent gold-white core near tip / high boost
        vec3 col_deep = vec3(0.92, 0.28, 0.03);
        vec3 col_amber = vec3(1.05, 0.62, 0.14);
        vec3 col_hot = vec3(1.55, 1.18, 0.64);
        vec3 fill_col = mix(col_deep, col_amber, smoothstep(0.0, 0.72, t_along));
        fill_col = mix(fill_col, col_hot, smoothstep(0.55, 1.0, t_along) * (0.45 + 0.55 * u_fill));

        // Crisp core stroke with incandescent center spine
        float fill_mask = 1.0 - smoothstep(arc_half_w - aa, arc_half_w + aa, d_fill);
        float core_spine = 1.0 - smoothstep(0.0, arc_half_w * 0.58, d_fill);
        vec3 arc_hdr = fill_col * (1.15 + 0.55 * u_fill) + vec3(0.65, 0.48, 0.22) * core_spine * (0.45 + 0.55 * u_fill);

        // Multi-layer HDR bloom strictly radiating from the filled arc
        float tight_halo = exp(-max(d_fill - arc_half_w * 0.5, 0.0) * 14.0);
        float wide_halo = exp(-max(d_fill - arc_half_w * 0.5, 0.0) * 4.8);
        float energy = 0.48 + 0.65 * u_fill;
        vec3 halo_col = mix(vec3(1.00, 0.44, 0.07), vec3(1.15, 0.72, 0.24), smoothstep(0.5, 1.0, u_fill));
        hdr_glow += halo_col * (tight_halo * 0.75 + wide_halo * 0.32) * energy;

        // Luminous leading-edge fill-tip flare (glows where it's actively filling!)
        float d_tip = length(p - p_tip);
        float tip_flare = exp(-d_tip * 11.5) * 1.15 + exp(-d_tip * 4.2) * 0.36;
        float tip_vis = smoothstep(0.01, 0.06, u_fill);
        hdr_glow += vec3(1.45, 0.92, 0.36) * tip_flare * tip_vis * (0.65 + 0.55 * u_fill);

        // Dynamic warm ambient light spilled inward onto the dark obsidian well
        float well_bounce = exp(-d_fill * 2.6) * disc_mask * (0.12 + 0.20 * u_fill);
        base_rgb += vec3(0.85, 0.38, 0.07) * well_bounce;

        // Combine solid filled arc + outer HDR glow
        base_rgb = mix(base_rgb, arc_hdr, fill_mask);
        base_a = max(base_a, fill_mask);
        glow_a = clamp((tight_halo * 0.65 + wide_halo * 0.35 + tip_flare * 0.55 * tip_vis) * energy * smoothstep(1.31, 0.92, r), 0.0, 0.92);
    }

    // Filmic HDR rolloff so incandescent cores turn silky white-gold instead of harsh clipped yellow
    vec3 out_hdr = base_rgb + hdr_glow * (1.0 - 0.25 * disc_mask);
    vec3 out_rgb = out_hdr / (1.0 + 0.32 * out_hdr);
    // Soft shadow outside disc, blended smoothly with outer molten HDR aura
    float out_a = max(base_a, max(shadow, glow_a));
    // Where only shadow exists (no disc and no glow), keep pixel dark so shadow never tints amber
    vec3 final_rgb = (base_a + glow_a) > 1e-4
        ? mix(vec3(0.0), out_rgb, clamp((base_a + glow_a) / max(out_a, 1e-4), 0.0, 1.0))
        : vec3(0.0);
    f_color = vec4(clamp(final_rgb, 0.0, 1.0), clamp(out_a, 0.0, 1.0));
}
"""

_FONTS_DIR = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")
_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _load_font(role: str, size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    sz = max(8, int(round(size_px)))
    key = (role, sz)
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        return cached

    if role == "sans_bold":
        candidates = [("segoeuib.ttf", None), ("seguisb.ttf", None), ("arialbd.ttf", None)]
    elif role == "sans_semi":
        candidates = [("seguisb.ttf", None), ("segoeuib.ttf", None), ("segoeui.ttf", None), ("arialbd.ttf", None)]
    elif role == "mono_bold":
        candidates = [("CascadiaMono.ttf", "Bold"), ("consolab.ttf", None), ("bahnschrift.ttf", "Bold"), ("arialbd.ttf", None)]
    else:  # mono_semi
        candidates = [("CascadiaMono.ttf", "SemiBold"), ("consolab.ttf", None), ("bahnschrift.ttf", "SemiBold"), ("consola.ttf", None)]

    font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None
    for fname, var_name in candidates:
        fpath = os.path.join(_FONTS_DIR, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            f = ImageFont.truetype(fpath, sz)
            if var_name:
                try:
                    f.set_variation_by_name(var_name)
                except Exception:
                    pass
            font = f
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: Any, tracking: float = 0.0) -> tuple[float, float, float, float]:
    """Return `(width, height, left_offset, top_offset)` for text with optional letter tracking."""
    if not text:
        return 0.0, 0.0, 0.0, 0.0
    if tracking <= 0.0:
        bb = draw.textbbox((0, 0), text, font=font)
        return float(bb[2] - bb[0]), float(bb[3] - bb[1]), float(bb[0]), float(bb[1])
    total_w = 0.0
    min_top = 1e9
    max_bot = -1e9
    for idx, ch in enumerate(text):
        adv = float(draw.textlength(ch, font=font))
        bb = draw.textbbox((0, 0), ch, font=font)
        min_top = min(min_top, float(bb[1]))
        max_bot = max(max_bot, float(bb[3]))
        total_w += adv + (tracking if idx < len(text) - 1 else 0.0)
    if min_top > max_bot:
        min_top, max_bot = 0.0, 0.0
    return total_w, max_bot - min_top, 0.0, min_top


def _draw_tracked_text(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    font: Any,
    fill: tuple[int, int, int, int],
    tracking: float = 0.0,
) -> float:
    """Draw text with optional letter spacing; returns total horizontal advance."""
    if not text:
        return 0.0
    if tracking <= 0.0:
        draw.text((x, y), text, font=font, fill=fill)
        return float(draw.textlength(text, font=font))
    cx = float(x)
    for idx, ch in enumerate(text):
        draw.text((cx, y), ch, font=font, fill=fill)
        cx += float(draw.textlength(ch, font=font))
        if idx < len(text) - 1:
            cx += tracking
    return cx - x


def _truncate_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: float) -> str:
    if draw.textlength(text, font=font) <= max_width:
        return text
    ell = "..."
    s = text
    while len(s) > 1 and draw.textlength(s + ell, font=font) > max_width:
        s = s[:-1]
    return s.rstrip() + ell


def _format_steps_label(steps: int | None) -> str | None:
    if steps is None or steps <= 0:
        return None
    if steps >= 1_000_000_000:
        return f"{steps / 1e9:.2f}B steps"
    if steps >= 1_000_000:
        return f"{steps / 1e6:.0f}M steps"
    if steps >= 1_000:
        return f"{steps / 1e3:.0f}k steps"
    return f"{steps} steps"


def _format_elo_label(elo: float | None) -> str | None:
    if elo is None or not math.isfinite(elo):
        return None
    return f"~{int(round(elo)):,} Elo"


def _clean_bot_display_name(raw_name: str) -> str:
    """Trim redundant step suffix like '(2.00B)' when steps are already shown in the metadata row."""
    cleaned = re.sub(r"\s*\(\d+(?:\.\d+)?[BMk]\)\s*$", "", str(raw_name or "").strip())
    if cleaned.startswith("Agudo2: "):
        cleaned = "Agudo2 " + cleaned[len("Agudo2: "):]
    return cleaned or str(raw_name or "Bot")


def _composite_clipped(base: Image.Image, overlay: Image.Image, mask: Image.Image) -> None:
    """Alpha-composite `overlay` onto `base`, clipped cleanly to `mask` without erasing base alpha."""
    clipped = overlay.copy()
    clipped.putalpha(ImageChops.multiply(overlay.split()[3], mask))
    base.alpha_composite(clipped)


def _with_soft_shadow(
    card_img: Image.Image,
    *,
    pad: int,
    offset_y: int,
    blur_radius: float,
    shadow_alpha: float = 0.45,
) -> Image.Image:
    """Place a crisp RGBA card onto a slightly padded canvas with a fast quarter-res Gaussian drop shadow."""
    cw, ch = card_img.size
    ow, oh = cw + 2 * pad, ch + 2 * pad
    out = Image.new("RGBA", (ow, oh), (0, 0, 0, 0))
    alpha_mask = card_img.split()[3]
    sh_alpha = alpha_mask.point(lambda a: int(a * shadow_alpha))
    # Blur the monochrome shadow mask at 1/4 resolution (~16x faster than full-res RGBA GaussianBlur, visually identical!)
    if blur_radius >= 2.0 and ow >= 64 and oh >= 32:
        sw, sh_h = max(8, ow // 4), max(8, oh // 4)
        full_m = Image.new("L", (ow, oh), 0)
        full_m.paste(sh_alpha, (pad, pad + offset_y))
        small_m = full_m.resize((sw, sh_h), Image.Resampling.BILINEAR)
        small_m = small_m.filter(ImageFilter.GaussianBlur(radius=max(0.8, blur_radius * 0.25)))
        blur_m = small_m.resize((ow, oh), Image.Resampling.BILINEAR)
        sh = Image.new("RGBA", (ow, oh), (0, 0, 0, 0))
        sh.putalpha(blur_m)
    else:
        sh = Image.new("RGBA", (ow, oh), (0, 0, 0, 0))
        sh.paste((0, 0, 0, 255), (pad, pad + offset_y), sh_alpha)
        sh = sh.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    out.alpha_composite(sh)
    out.alpha_composite(card_img, (pad, pad))
    return out


class _CachedQuad:
    __slots__ = ("key", "tex", "w", "h", "pad", "meta")

    def __init__(self) -> None:
        self.key: Any = None
        self.tex: moderngl.Texture | None = None
        self.w: int = 0
        self.h: int = 0
        self.pad: int = 0
        self.meta: dict[str, Any] = {}

    def release(self) -> None:
        if self.tex is not None:
            try:
                self.tex.release()
            except Exception:
                pass
            self.tex = None
        self.key = None
        self.meta.clear()


class _GlyphAtlas:
    """Single-texture 2x-supersampled GPU glyph/sprite atlas (eliminates per-frame PIL rebuilds)."""

    __slots__ = ("key", "tex", "w", "h", "glyphs", "meta")

    def __init__(self) -> None:
        self.key: Any = None
        self.tex: moderngl.Texture | None = None
        self.w: int = 0
        self.h: int = 0
        # maps (style, token) -> (u0, v0, u1, v1, draw_w, draw_h, pad_x, pad_y, vis_w, vis_h, adv_x)
        self.glyphs: dict[tuple[str, str], tuple[float, ...]] = {}
        self.meta: dict[str, Any] = {}

    def release(self) -> None:
        if self.tex is not None:
            try:
                self.tex.release()
            except Exception:
                pass
            self.tex = None
        self.key = None
        self.glyphs.clear()
        self.meta.clear()


def _pack_glyph_atlas(
    ctx: moderngl.Context,
    sprites: list[tuple[tuple[str, str], Image.Image, float, float, float, float, float]],
    *,
    gutter: int = 2,
) -> tuple[moderngl.Texture, int, int, dict[tuple[str, str], tuple[float, ...]]]:
    """Pack pre-rendered 1x RGBA glyph/label sprites into one OpenGL texture with clean gutters.

    Each sprite entry is ``((style, token), img_1x, pad_x, pad_y, vis_w, vis_h, adv_x)``.
    """
    if not sprites:
        tex = ctx.texture((4, 4), 4, bytes(4 * 4 * 4))
        return tex, 4, 4, {}

    # Simple shelf packer (atlas widths stay ~512-1024 px)
    max_w = max(512, max(s[1].width for s in sprites) + 2 * gutter)
    cur_x = gutter
    cur_y = gutter
    shelf_h = 0
    placements: list[tuple[tuple[str, str], Image.Image, int, int, float, float, float, float, float]] = []
    used_w = gutter
    for gkey, img, px, py, vw, vh, adv in sprites:
        iw, ih = img.size
        if cur_x + iw + gutter > max_w and cur_x > gutter:
            cur_x = gutter
            cur_y += shelf_h + gutter
            shelf_h = 0
        placements.append((gkey, img, cur_x, cur_y, px, py, vw, vh, adv))
        cur_x += iw + gutter
        used_w = max(used_w, cur_x)
        shelf_h = max(shelf_h, ih)
    atlas_w = max(4, int(used_w))
    atlas_h = max(4, int(cur_y + shelf_h + gutter))

    sheet = Image.new("RGBA", (atlas_w, atlas_h), (0, 0, 0, 0))
    glyphs: dict[tuple[str, str], tuple[float, ...]] = {}
    inv_w = 1.0 / float(atlas_w)
    inv_h = 1.0 / float(atlas_h)
    for gkey, img, ox, oy, px, py, vw, vh, adv in placements:
        iw, ih = img.size
        sheet.paste(img, (ox, oy))
        glyphs[gkey] = (
            ox * inv_w,
            oy * inv_h,
            (ox + iw) * inv_w,
            (oy + ih) * inv_h,
            float(iw),
            float(ih),
            float(px),
            float(py),
            float(vw),
            float(vh),
            float(adv),
        )

    tex = ctx.texture((atlas_w, atlas_h), 4, sheet.tobytes())
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    tex.repeat_x = False
    tex.repeat_y = False
    return tex, atlas_w, atlas_h, glyphs


def _render_glyph_sprite(
    ch: str,
    font: Any,
    fill: tuple[int, int, int, int],
    *,
    ss: int = 2,
    glow_fill: tuple[int, int, int, int] | None = None,
    glow_radius_ss: float = 0.0,
) -> tuple[Image.Image, float, float, float, float, float]:
    """Render a single glyph at 2x supersampling and downsample with LANCZOS -> (img_1x, pad_x, pad_y, vis_w, vis_h, adv_x)."""
    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    gw, gh, gl, gt = _text_size(probe, ch, font)
    adv_ss = float(probe.textlength(ch, font=font))
    pad_ss = max(4, int(math.ceil(glow_radius_ss * 2.5 + 4))) if glow_fill is not None else 4
    # Even-aligned 2x canvas so LANCZOS /ss lands on exact pixel boundaries
    cw_ss = int(math.ceil(max(gw, 1.0) + 2 * pad_ss))
    ch_ss = int(math.ceil(max(gh, 1.0) + 2 * pad_ss))
    cw_ss += cw_ss % ss
    ch_ss += ch_ss % ss

    canvas = Image.new("RGBA", (cw_ss, ch_ss), (0, 0, 0, 0))
    tx = float(pad_ss) - gl
    ty = float(pad_ss) - gt
    if glow_fill is not None and glow_radius_ss > 0.0:
        gl_img = Image.new("RGBA", (cw_ss, ch_ss), (0, 0, 0, 0))
        ImageDraw.Draw(gl_img).text((tx, ty), ch, font=font, fill=glow_fill)
        gl_img = gl_img.filter(ImageFilter.GaussianBlur(radius=glow_radius_ss))
        canvas.alpha_composite(gl_img)
    ImageDraw.Draw(canvas).text((tx, ty), ch, font=font, fill=fill)
    img_1x = canvas.resize((max(1, cw_ss // ss), max(1, ch_ss // ss)), Image.Resampling.LANCZOS)
    return img_1x, pad_ss / float(ss), pad_ss / float(ss), gw / float(ss), gh / float(ss), adv_ss / float(ss)


class AgudoBroadcastHUD:
    """Renders the Agudo Broadcast HUD v2 directly onto the OpenGL framebuffer.

    Dynamic numerals (boost gauge 0-100, scoreboard scores & clock) render via pre-baked GPU glyph
    atlases, and player cards use a multi-slot LRU texture cache, ensuring ZERO PIL rebuilds or GL
    texture reallocations during steady playback.
    """

    _MAX_PLAYER_CACHE = 16
    _MAX_SB_BG_CACHE = 4

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=_HUD_VERT, fragment_shader=_HUD_FRAG)
        # Dynamic batched quad VBO (up to 64 quads per draw call; orphaned cleanly before each write)
        self._vbo_max_quads = 64
        self.vbo = ctx.buffer(reserve=self._vbo_max_quads * 6 * 4 * 4, dynamic=True)
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "2f 2f", "in_pos", "in_uv")])
        self._boost_prog = ctx.program(vertex_shader=_HUD_VERT, fragment_shader=_BOOST_HDR_FRAG)
        self._boost_vao = ctx.vertex_array(self._boost_prog, [(self.vbo, "2f 2f", "in_pos", "in_uv")])
        self._q_scoreboard = _CachedQuad()
        self._sb_bg_cache: dict[tuple[bool, int, int], _CachedQuad] = {}
        self._sb_atlas = _GlyphAtlas()
        self._q_watermark = _CachedQuad()
        self._q_boost = _CachedQuad()
        self._boost_atlas = _GlyphAtlas()
        self._q_player = _CachedQuad()
        self._player_cache: dict[Any, _CachedQuad] = {}
        self._q_goal = _CachedQuad()
        self._q_status = _CachedQuad()
        self._status_cache: dict[Any, _CachedQuad] = {}
        self._ortho_key: tuple[int, int] | None = None
        self._ortho_bytes: bytes = b""
        # Pre-warm goal banner fonts & GL texture upload path up front so Goal #1 never stalls mid-play!
        try:
            _load_font("sans_bold", 41)
            _load_font("mono_semi", 17)
            w_img, w_pad = self.build_goal_banner_image(0, "WARMUP", 80.0, 720, hud_scale=1.40)
            self._upload_image(self._q_goal, ("__warmup__",), w_img, pad_px=w_pad)
        except Exception:
            pass
        self.pil_rebuilds: int = 0

    def release(self) -> None:
        for q in (
            self._q_scoreboard,
            self._q_watermark,
            self._q_boost,
            self._q_player,
            self._q_goal,
            self._q_status,
        ):
            q.release()
        for q in self._sb_bg_cache.values():
            q.release()
        self._sb_bg_cache.clear()
        for q in self._player_cache.values():
            q.release()
        self._player_cache.clear()
        for q in self._status_cache.values():
            q.release()
        self._status_cache.clear()
        self._sb_atlas.release()
        self._boost_atlas.release()
        for obj in (self.vao, self._boost_vao, self.vbo, self.prog, self._boost_prog):
            try:
                obj.release()
            except Exception:
                pass

    def _get_ortho_bytes(self, width: int, height: int) -> bytes:
        key = (int(width), int(height))
        if self._ortho_key != key:
            ortho = Matrix44.orthogonal_projection(0.0, float(width), float(height), 0.0, -1.0, 1.0)
            self._ortho_bytes = ortho.astype("f4").tobytes()
            self._ortho_key = key
        return self._ortho_bytes

    def _upload_image(
        self,
        slot: _CachedQuad,
        key: Any,
        img: Image.Image,
        pad_px: int = 0,
        meta: dict[str, Any] | None = None,
    ) -> None:
        if slot.tex is not None:
            try:
                slot.tex.release()
            except Exception:
                pass
        w, h = img.size
        tex = self.ctx.texture((w, h), 4, img.tobytes())
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = False
        tex.repeat_y = False
        slot.key = key
        slot.tex = tex
        slot.w = w
        slot.h = h
        slot.pad = pad_px
        slot.meta = dict(meta) if meta else {}
        self.pil_rebuilds += 1

    def _draw_quads_tex(
        self,
        tex: moderngl.Texture,
        target: Any,
        width: int,
        height: int,
        quads: list[tuple[float, float, float, float, float, float, float, float]],
        *,
        alpha: float = 1.0,
    ) -> None:
        """Draw 1..N textured quads from ``tex`` in a single orphaned-VBO draw call."""
        if not quads or alpha <= 1e-3:
            return
        n_q = min(len(quads), self._vbo_max_quads)
        verts = np.empty((n_q * 6, 4), dtype="f4")
        for i in range(n_q):
            x0, y0, x1, y1, u0, v0, u1, v1 = quads[i]
            b = i * 6
            verts[b + 0] = (x0, y0, u0, v0)
            verts[b + 1] = (x1, y0, u1, v0)
            verts[b + 2] = (x1, y1, u1, v1)
            verts[b + 3] = (x0, y0, u0, v0)
            verts[b + 4] = (x1, y1, u1, v1)
            verts[b + 5] = (x0, y1, u0, v1)
        self.vbo.write(verts.tobytes())
        self.prog["m_vp"].write(self._get_ortho_bytes(width, height))
        self.prog["u_tex"].value = 0
        self.prog["u_alpha"].value = float(max(0.0, min(1.0, alpha)))
        target.use()
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        tex.use(location=0)
        self.vao.render(moderngl.TRIANGLES, vertices=n_q * 6)

    def _draw_slot(
        self,
        slot: _CachedQuad,
        target: Any,
        width: int,
        height: int,
        x: float,
        y: float,
        *,
        scale: float = 1.0,
        alpha: float = 1.0,
    ) -> None:
        if slot.tex is None or alpha <= 1e-3:
            return
        dw = slot.w * scale
        dh = slot.h * scale
        # Adjust so (x, y) aligns with the visual card origin (ignoring drop-shadow padding)
        x0 = x - slot.pad * scale
        y0 = y - slot.pad * scale
        self._draw_quads_tex(
            slot.tex,
            target,
            width,
            height,
            [(x0, y0, x0 + dw, y0 + dh, 0.0, 0.0, 1.0, 1.0)],
            alpha=alpha,
        )

    # ------------------------------------------------------------------ #
    # 1. Top-Center Scoreboard                                           #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _clamp_hud_scale(hud_scale: float) -> float:
        return max(0.5, min(2.0, float(hud_scale)))

    @staticmethod
    def build_scoreboard_image(
        score_blue: int,
        score_orange: int,
        time_left: float,
        is_overtime: bool,
        height: int,
        hud_scale: float = 1.40,
    ) -> tuple[Image.Image, int]:
        sc = AgudoBroadcastHUD._clamp_hud_scale(hud_scale)
        s = max(0.55, height / 1080.0)
        ss = 2
        k = s * sc * ss

        mins, secs = divmod(max(0, int(round(time_left))), 60)
        clock_str = f"+{mins}:{secs:02d}" if is_overtime else f"{mins}:{secs:02d}"

        card_w = int(round(436 * k))
        card_h = int(round(68 * k))
        rad = max(2, int(round(5 * k)))
        bw = max(1, int(round(1.5 * k)))
        accent_w = max(4, int(round(4 * k)))

        side_w = int(round(130 * k))
        mid_x0 = side_w
        mid_x1 = card_w - side_w

        card = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)

        # Base rounded obsidian slate
        d.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, fill=COL_CARD_SCORE)

        # Subtle team tints on left & right score cells (clipped via rounded mask)
        inner_overlay = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
        di = ImageDraw.Draw(inner_overlay)
        di.rectangle([0, 0, mid_x0, card_h], fill=COL_BLUE_TINT)
        di.rectangle([mid_x1, 0, card_w, card_h], fill=COL_ORANGE_TINT)
        di.rectangle([mid_x0, 0, mid_x1, card_h], fill=COL_WELL)
        # 3px vertical team edge stripes
        di.rectangle([0, 0, accent_w - 1, card_h], fill=COL_BLUE)
        di.rectangle([card_w - accent_w, 0, card_w - 1, card_h], fill=COL_ORANGE)
        # Overtime bottom amber hairline inside clock well
        if is_overtime:
            di.rectangle([mid_x0, card_h - max(2, int(round(2 * k))), mid_x1, card_h], fill=COL_AMBER_MUTE)

        mask = Image.new("L", (card_w, card_h), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, fill=255)
        _composite_clipped(card, inner_overlay, mask)

        # Vertical dividers + crisp outer border
        d = ImageDraw.Draw(card)
        d.line([(mid_x0, bw), (mid_x0, card_h - bw - 1)], fill=COL_BORDER, width=bw)
        d.line([(mid_x1, bw), (mid_x1, card_h - bw - 1)], fill=COL_BORDER, width=bw)
        border_col = COL_BORDER_EMPH if is_overtime else COL_BORDER
        d.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, outline=border_col, width=bw)

        # Typography (broadcast-readable at 720p & mobile embeds)
        f_tag = _load_font("sans_bold", int(round(14 * k)))
        f_score = _load_font("mono_bold", int(round(38 * k)))
        f_clock = _load_font("mono_semi", int(round((28 if is_overtime else 30) * k)))
        f_ot = _load_font("sans_bold", int(round(12 * k)))

        # Left Blue cell: BLU micro-tag + score
        blu_tag_w, blu_tag_h, _, blu_tag_t = _text_size(d, "BLU", f_tag, tracking=1.1 * k)
        _draw_tracked_text(
            d,
            accent_w + 14 * k,
            (card_h - blu_tag_h) * 0.5 - blu_tag_t,
            "BLU",
            f_tag,
            COL_BLUE_HI,
            tracking=1.1 * k,
        )
        sb_str = str(score_blue)
        sb_w, sb_h, sb_l, sb_t = _text_size(d, sb_str, f_score)
        d.text(
            (mid_x0 - 18 * k - sb_w - sb_l, (card_h - sb_h) * 0.5 - sb_t - 1 * k),
            sb_str,
            font=f_score,
            fill=COL_TEXT,
        )

        # Right Orange cell: score + ORG micro-tag
        so_str = str(score_orange)
        so_w, so_h, so_l, so_t = _text_size(d, so_str, f_score)
        d.text(
            (mid_x1 + 18 * k - so_l, (card_h - so_h) * 0.5 - so_t - 1 * k),
            so_str,
            font=f_score,
            fill=COL_TEXT,
        )
        org_tag_w, org_tag_h, _, org_tag_t = _text_size(d, "ORG", f_tag, tracking=1.1 * k)
        _draw_tracked_text(
            d,
            card_w - accent_w - 14 * k - org_tag_w,
            (card_h - org_tag_h) * 0.5 - org_tag_t,
            "ORG",
            f_tag,
            COL_ORANGE_HI,
            tracking=1.1 * k,
        )

        # Center Clock well
        mid_cx = 0.5 * (mid_x0 + mid_x1)
        if is_overtime:
            ot_w, ot_h, _, ot_t = _text_size(d, "OT", f_ot, tracking=1.8 * k)
            ck_w, ck_h, ck_l, ck_t = _text_size(d, clock_str, f_clock)
            gap_y = 3 * k
            total_h = ot_h + gap_y + ck_h
            y_top = (card_h - total_h) * 0.5 - 1 * k
            _draw_tracked_text(d, mid_cx - ot_w * 0.5, y_top - ot_t, "OT", f_ot, COL_AMBER, tracking=1.8 * k)
            d.text((mid_cx - ck_w * 0.5 - ck_l, y_top + ot_h + gap_y - ck_t), clock_str, font=f_clock, fill=COL_AMBER_HI)
        else:
            ck_w, ck_h, ck_l, ck_t = _text_size(d, clock_str, f_clock)
            d.text((mid_cx - ck_w * 0.5 - ck_l, (card_h - ck_h) * 0.5 - ck_t - 0.5 * k), clock_str, font=f_clock, fill=COL_TEXT)

        pad_ss = max(6, int(round(10 * k)))
        final_ss = _with_soft_shadow(card, pad=pad_ss, offset_y=max(2, int(round(2 * k))), blur_radius=max(2.0, 5.0 * k))
        final_img = final_ss.resize((final_ss.width // ss, final_ss.height // ss), Image.Resampling.LANCZOS)
        return final_img, pad_ss // ss

    @staticmethod
    def _build_scoreboard_bg_image(
        is_overtime: bool,
        height: int,
        hud_scale: float = 1.40,
    ) -> tuple[Image.Image, int, dict[str, float]]:
        """Build the static scoreboard backdrop + shadow (cached once per OT state & size)."""
        sc = AgudoBroadcastHUD._clamp_hud_scale(hud_scale)
        s = max(0.55, height / 1080.0)
        ss = 2
        k = s * sc * ss

        card_w = int(round(436 * k))
        card_h = int(round(68 * k))
        rad = max(2, int(round(5 * k)))
        bw = max(1, int(round(1.5 * k)))
        accent_w = max(4, int(round(4 * k)))
        side_w = int(round(130 * k))
        mid_x0 = side_w
        mid_x1 = card_w - side_w

        card = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)
        d.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, fill=COL_CARD_SCORE)

        inner_overlay = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
        di = ImageDraw.Draw(inner_overlay)
        di.rectangle([0, 0, mid_x0, card_h], fill=COL_BLUE_TINT)
        di.rectangle([mid_x1, 0, card_w, card_h], fill=COL_ORANGE_TINT)
        di.rectangle([mid_x0, 0, mid_x1, card_h], fill=COL_WELL)
        di.rectangle([0, 0, accent_w - 1, card_h], fill=COL_BLUE)
        di.rectangle([card_w - accent_w, 0, card_w - 1, card_h], fill=COL_ORANGE)
        if is_overtime:
            di.rectangle([mid_x0, card_h - max(2, int(round(2 * k))), mid_x1, card_h], fill=COL_AMBER_MUTE)

        mask = Image.new("L", (card_w, card_h), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, fill=255)
        _composite_clipped(card, inner_overlay, mask)

        d = ImageDraw.Draw(card)
        d.line([(mid_x0, bw), (mid_x0, card_h - bw - 1)], fill=COL_BORDER, width=bw)
        d.line([(mid_x1, bw), (mid_x1, card_h - bw - 1)], fill=COL_BORDER, width=bw)
        border_col = COL_BORDER_EMPH if is_overtime else COL_BORDER
        d.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, outline=border_col, width=bw)

        f_tag = _load_font("sans_bold", int(round(14 * k)))
        f_ot = _load_font("sans_bold", int(round(12 * k)))
        _, blu_tag_h, _, blu_tag_t = _text_size(d, "BLU", f_tag, tracking=1.1 * k)
        _draw_tracked_text(
            d, accent_w + 14 * k, (card_h - blu_tag_h) * 0.5 - blu_tag_t, "BLU", f_tag, COL_BLUE_HI, tracking=1.1 * k
        )
        org_tag_w, org_tag_h, _, org_tag_t = _text_size(d, "ORG", f_tag, tracking=1.1 * k)
        _draw_tracked_text(
            d,
            card_w - accent_w - 14 * k - org_tag_w,
            (card_h - org_tag_h) * 0.5 - org_tag_t,
            "ORG",
            f_tag,
            COL_ORANGE_HI,
            tracking=1.1 * k,
        )

        mid_cx = 0.5 * (mid_x0 + mid_x1)
        f_clock = _load_font("mono_semi", int(round((28 if is_overtime else 30) * k)))
        _, ck_h, _, _ = _text_size(d, "0:00", f_clock)
        if is_overtime:
            ot_w, ot_h, _, ot_t = _text_size(d, "OT", f_ot, tracking=1.8 * k)
            gap_y = 3 * k
            total_h = ot_h + gap_y + ck_h
            y_top = (card_h - total_h) * 0.5 - 1 * k
            _draw_tracked_text(d, mid_cx - ot_w * 0.5, y_top - ot_t, "OT", f_ot, COL_AMBER, tracking=1.8 * k)
            clock_cy_ss = y_top + ot_h + gap_y + ck_h * 0.5
        else:
            clock_cy_ss = card_h * 0.5 - 0.5 * k

        pad_ss = max(6, int(round(10 * k)))
        final_ss = _with_soft_shadow(card, pad=pad_ss, offset_y=max(2, int(round(2 * k))), blur_radius=max(2.0, 5.0 * k))
        final_img = final_ss.resize((final_ss.width // ss, final_ss.height // ss), Image.Resampling.LANCZOS)
        inv_ss = 1.0 / float(ss)
        meta = {
            "card_w": card_w * inv_ss,
            "card_h": card_h * inv_ss,
            "sb_right_x": (mid_x0 - 18.0 * k) * inv_ss,
            "so_left_x": (mid_x1 + 18.0 * k) * inv_ss,
            "score_cy": (card_h * 0.5 - 1.0 * k) * inv_ss,
            "mid_cx": mid_cx * inv_ss,
            "clock_cy": clock_cy_ss * inv_ss,
        }
        return final_img, pad_ss // ss, meta

    def _ensure_scoreboard_atlas(self, height: int, hud_scale: float) -> None:
        sc = self._clamp_hud_scale(hud_scale)
        scale_q = int(round(sc * 100.0))
        key = (height, scale_q)
        if self._sb_atlas.key == key and self._sb_atlas.tex is not None:
            return
        self._sb_atlas.release()
        s = max(0.55, height / 1080.0)
        ss = 2
        k = s * sc * ss
        f_score = _load_font("mono_bold", int(round(38 * k)))
        f_clk = _load_font("mono_semi", int(round(30 * k)))
        f_clk_ot = _load_font("mono_semi", int(round(28 * k)))
        sprites: list[tuple[tuple[str, str], Image.Image, float, float, float, float, float]] = []
        for ch in "0123456789":
            sprites.append((("score", ch), *_render_glyph_sprite(ch, f_score, COL_TEXT, ss=ss)))
        for ch in "0123456789:":
            sprites.append((("clk", ch), *_render_glyph_sprite(ch, f_clk, COL_TEXT, ss=ss)))
        for ch in "0123456789:+":
            sprites.append((("clk_ot", ch), *_render_glyph_sprite(ch, f_clk_ot, COL_AMBER_HI, ss=ss)))
        tex, aw, ah, glyphs = _pack_glyph_atlas(self.ctx, sprites)
        self._sb_atlas.key = key
        self._sb_atlas.tex = tex
        self._sb_atlas.w = aw
        self._sb_atlas.h = ah
        self._sb_atlas.glyphs = glyphs
        self.pil_rebuilds += 1

    @staticmethod
    def _layout_atlas_string(
        atlas: _GlyphAtlas,
        style: str,
        text: str,
        anchor_x: float,
        center_y: float,
        align: str = "center",
    ) -> list[tuple[float, float, float, float, float, float, float, float]]:
        entries = [atlas.glyphs[(style, ch)] for ch in text if (style, ch) in atlas.glyphs]
        if not entries:
            return []
        total_w = sum(e[10] for e in entries)
        if align == "center":
            cx = anchor_x - total_w * 0.5
        elif align == "right":
            cx = anchor_x - total_w
        else:
            cx = anchor_x
        # Use max digit height in this string so ':' aligns cleanly to numeric midline
        ref_h = max(e[9] for e in entries)
        quads: list[tuple[float, float, float, float, float, float, float, float]] = []
        for u0, v0, u1, v1, dw, dh, px, py, vw, vh, adv in entries:
            # Center each glyph horizontally inside its tabular advance and vertically on center_y
            gx = cx + (adv - vw) * 0.5 - px
            gy = center_y - vh * 0.5 - py
            if vh < ref_h * 0.7:
                # Punctuation (':', '+') sits centered vertically on the numeral midline
                gy = center_y - vh * 0.5 - py
            quads.append((gx, gy, gx + dw, gy + dh, u0, v0, u1, v1))
            cx += adv
        return quads

    def render_scoreboard(
        self,
        target: Any,
        width: int,
        height: int,
        scoreboard: dict[str, Any] | None,
        *,
        hud_scale: float = 1.40,
    ) -> None:
        if not scoreboard:
            return
        sc = self._clamp_hud_scale(hud_scale)
        scale_q = int(round(sc * 100.0))
        sb = int(scoreboard.get("score_blue", 0) or 0)
        so = int(scoreboard.get("score_orange", 0) or 0)
        tl = max(0, int(round(float(scoreboard.get("time_left", 0.0) or 0.0))))
        ot = bool(scoreboard.get("is_overtime", False))

        bg_key = (ot, height, scale_q)
        bg_slot = self._sb_bg_cache.get(bg_key)
        if bg_slot is None:
            if len(self._sb_bg_cache) >= self._MAX_SB_BG_CACHE:
                old_k = next(iter(self._sb_bg_cache))
                self._sb_bg_cache.pop(old_k).release()
            bg_slot = _CachedQuad()
            img, pad, meta = self._build_scoreboard_bg_image(ot, height, hud_scale=sc)
            self._upload_image(bg_slot, bg_key, img, pad_px=pad, meta=meta)
            self._sb_bg_cache[bg_key] = bg_slot

        self._ensure_scoreboard_atlas(height, sc)

        s = max(0.55, height / 1080.0)
        top_y = max(12.0, round(20.0 * s))
        visual_w = bg_slot.w - 2 * bg_slot.pad
        x = (width - visual_w) * 0.5
        # 1) Static obsidian card + shadow
        self._draw_slot(bg_slot, target, width, height, x, top_y)

        # 2) Dynamic score & clock glyphs from GPU atlas (zero PIL rebuilds!)
        m = bg_slot.meta
        mins, secs = divmod(tl, 60)
        clock_str = f"+{mins}:{secs:02d}" if ot else f"{mins}:{secs:02d}"
        quads: list[tuple[float, float, float, float, float, float, float, float]] = []
        quads.extend(
            self._layout_atlas_string(
                self._sb_atlas, "score", str(sb), x + m["sb_right_x"], top_y + m["score_cy"], align="right"
            )
        )
        quads.extend(
            self._layout_atlas_string(
                self._sb_atlas, "score", str(so), x + m["so_left_x"], top_y + m["score_cy"], align="left"
            )
        )
        quads.extend(
            self._layout_atlas_string(
                self._sb_atlas,
                "clk_ot" if ot else "clk",
                clock_str,
                x + m["mid_cx"],
                top_y + m["clock_cy"],
                align="center",
            )
        )
        if self._sb_atlas.tex is not None and quads:
            self._draw_quads_tex(self._sb_atlas.tex, target, width, height, quads)

    # ------------------------------------------------------------------ #
    # 2. Bottom-Right Agudo Watermark (Scales & Aligns With Boost Gauge) #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _clamp_boost_scale(boost_scale: float) -> float:
        return max(0.5, min(2.5, float(boost_scale)))

    @staticmethod
    def build_watermark_image(height: int, boost_scale: float = 1.55) -> tuple[Image.Image, int]:
        sc = AgudoBroadcastHUD._clamp_boost_scale(boost_scale)
        s = max(0.55, height / 1080.0)
        ss = 2
        k = s * sc * ss

        f_mark = _load_font("sans_bold", max(10, int(round(20 * k))))
        track = 0.26 * 20.0 * k
        tick_w = max(2, int(round(3 * k)))
        tick_h = max(12, int(round(24 * k)))
        gap = max(4, int(round(11 * k)))

        probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
        agud_w, text_h, _, text_t = _text_size(probe, "AGUD", f_mark, tracking=track)
        o_w, _, _, _ = _text_size(probe, "O", f_mark, tracking=0.0)
        # Spacing between D and O matches the letter tracking
        total_w = int(math.ceil(tick_w + gap + agud_w + track + o_w + 4 * k))
        total_h = int(math.ceil(max(tick_h, text_h) + 4 * k))

        mark = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(mark)

        # Left vertical amber gradient tick: transparent -> #F59E2D -> transparent
        ty0 = int(round((total_h - tick_h) * 0.5))
        for dy in range(tick_h):
            u = dy / max(1.0, tick_h - 1.0)
            a_frac = math.sin(math.pi * u)  # smooth 0 -> 1 -> 0
            col = (COL_AMBER[0], COL_AMBER[1], COL_AMBER[2], int(round(255 * a_frac)))
            d.rectangle([0, ty0 + dy, tick_w - 1, ty0 + dy], fill=col)

        tx = tick_w + gap
        ty = (total_h - text_h) * 0.5 - text_t
        adv = _draw_tracked_text(d, tx, ty, "AGUD", f_mark, COL_TEXT, tracking=track)
        d.text((tx + adv + track, ty), "O", font=f_mark, fill=COL_AMBER)

        pad_ss = max(6, int(round(8 * k)))
        with_sh = _with_soft_shadow(
            mark,
            pad=pad_ss,
            offset_y=max(1, int(round(2.0 * k))),
            blur_radius=max(2.0, 4.5 * k),
            shadow_alpha=0.82,
        )
        final_img = with_sh.resize((with_sh.width // ss, with_sh.height // ss), Image.Resampling.LANCZOS)
        return final_img, pad_ss // ss

    def _ensure_watermark(self, height: int, boost_scale: float = 1.55) -> tuple[float, float]:
        sc = self._clamp_boost_scale(boost_scale)
        scale_q = int(round(sc * 100.0))
        key = (height, scale_q)
        if self._q_watermark.key != key:
            img, pad = self.build_watermark_image(height, boost_scale=sc)
            self._upload_image(self._q_watermark, key, img, pad_px=pad)
        vis_w = float(self._q_watermark.w - 2 * self._q_watermark.pad)
        vis_h = float(self._q_watermark.h - 2 * self._q_watermark.pad)
        return vis_w, vis_h

    def render_watermark(
        self,
        target: Any,
        width: int,
        height: int,
        *,
        center_x: float | None = None,
        boost_scale: float = 1.55,
    ) -> None:
        vis_w, vis_h = self._ensure_watermark(height, boost_scale=boost_scale)
        s = max(0.55, height / 1080.0)
        margin_r = round(36.0 * s)
        margin_b = round(16.0 * s)
        if center_x is not None:
            # Center directly on the boost dial's vertical axis, clamped inside safe horizontal margins
            x = max(margin_r * 0.5, min(width - margin_r * 0.5 - vis_w, center_x - vis_w * 0.5))
        else:
            x = width - margin_r - vis_w
        y = height - margin_b - vis_h
        self._draw_slot(self._q_watermark, target, width, height, x, y, alpha=0.88)

    # ------------------------------------------------------------------ #
    # 3. Bottom-Right Circular Boost Gauge (Stacked Above Watermark)     #
    # ------------------------------------------------------------------ #
    @staticmethod
    def build_boost_image(boost_int: int, height: int, boost_scale: float = 1.55) -> tuple[Image.Image, int]:
        sc = AgudoBroadcastHUD._clamp_boost_scale(boost_scale)
        s = max(0.55, height / 1080.0)
        ss = 2
        k = s * sc * ss

        diam = max(48, int(round(148 * k)))
        stroke = max(3, int(round(8.5 * k)))
        rim_w = max(1, int(round(1.5 * k)))
        inset = max(4, int(round(8 * k)))

        card = Image.new("RGBA", (diam, diam), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)

        # Circular dark obsidian well + 1px titanium rim
        d.ellipse([0, 0, diam - 1, diam - 1], fill=COL_WELL_BOOST, outline=COL_BORDER, width=rim_w)

        # 270 deg open-bottom arc: starts at 135 deg (bottom-left), sweeps clockwise to 405 deg (bottom-right)
        arc_box = [inset, inset, diam - 1 - inset, diam - 1 - inset]
        d.arc(arc_box, start=135, end=405, fill=COL_BORDER, width=stroke)

        frac = max(0.0, min(1.0, boost_int / 100.0))
        if frac > 0.0:
            arc_col = COL_AMBER_HI if boost_int >= 80 else COL_AMBER
            end_deg = 135.0 + 270.0 * frac
            d.arc(arc_box, start=135.0, end=end_deg, fill=arc_col, width=stroke)

        # Center bold tabular boost numeral
        f_num = _load_font("mono_bold", max(14, int(round(46 * k))))
        num_str = str(boost_int)
        nw, nh, nl, nt = _text_size(d, num_str, f_num)
        num_col = COL_TEXT_DIM if boost_int <= 0 else (COL_AMBER_HI if boost_int >= 95 else COL_TEXT)
        d.text(
            ((diam - nw) * 0.5 - nl, (diam - nh) * 0.5 - nt - 5 * k),
            num_str,
            font=f_num,
            fill=num_col,
        )

        # Crisp "BOOST" micro-label tucked into the open bottom gap of the 270 deg arc
        f_lbl = _load_font("sans_bold", max(8, int(round(12.5 * k))))
        lbl_track = 0.14 * 12.5 * k
        lw, lh, _, lt = _text_size(d, "BOOST", f_lbl, tracking=lbl_track)
        _draw_tracked_text(
            d,
            (diam - lw) * 0.5,
            diam - inset - lh - 3 * k - lt,
            "BOOST",
            f_lbl,
            COL_TEXT_MUTE,
            tracking=lbl_track,
        )

        pad_ss = max(6, int(round(10 * k)))
        with_sh = _with_soft_shadow(card, pad=pad_ss, offset_y=max(2, int(round(2.5 * k))), blur_radius=max(2.0, 5.5 * k))
        final_img = with_sh.resize((with_sh.width // ss, with_sh.height // ss), Image.Resampling.LANCZOS)
        return final_img, pad_ss // ss

    @staticmethod
    def build_boost_text_image(boost_int: int, height: int, boost_scale: float = 1.55) -> tuple[Image.Image, int]:
        """Rasterize ONLY the crisp tabular boost numeral + 'BOOST' label (drawn over the GPU HDR shader ring)."""
        sc = AgudoBroadcastHUD._clamp_boost_scale(boost_scale)
        s = max(0.55, height / 1080.0)
        ss = 2
        k = s * sc * ss

        diam = max(48, int(round(148 * k)))
        inset = max(4, int(round(8 * k)))
        card = Image.new("RGBA", (diam, diam), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)

        f_num = _load_font("mono_bold", max(14, int(round(46 * k))))
        num_str = str(boost_int)
        nw, nh, nl, nt = _text_size(d, num_str, f_num)
        num_x = (diam - nw) * 0.5 - nl
        num_y = (diam - nh) * 0.5 - nt - 5 * k

        # Warm HDR numeral glow when boost is high (>= 75)
        if boost_int >= 75:
            glow_layer = Image.new("RGBA", (diam, diam), (0, 0, 0, 0))
            gd = ImageDraw.Draw(glow_layer)
            g_col = (255, 175, 55, 195 if boost_int >= 95 else 135)
            gd.text((num_x, num_y), num_str, font=f_num, fill=g_col)
            glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=max(2.0, 5.5 * k)))
            card.alpha_composite(glow_layer)
            d = ImageDraw.Draw(card)

        num_col = COL_TEXT_DIM if boost_int <= 0 else ((255, 244, 224, 255) if boost_int >= 90 else COL_TEXT)
        d.text((num_x, num_y), num_str, font=f_num, fill=num_col)

        f_lbl = _load_font("sans_bold", max(8, int(round(12.5 * k))))
        lbl_track = 0.14 * 12.5 * k
        lw, lh, _, lt = _text_size(d, "BOOST", f_lbl, tracking=lbl_track)
        lbl_col = COL_AMBER_HI if boost_int >= 85 else COL_TEXT_MUTE
        _draw_tracked_text(
            d,
            (diam - lw) * 0.5,
            diam - inset - lh - 3 * k - lt,
            "BOOST",
            f_lbl,
            lbl_col,
            tracking=lbl_track,
        )

        final_img = card.resize((card.width // ss, card.height // ss), Image.Resampling.LANCZOS)
        return final_img, 0

    def _ensure_boost_atlas(self, height: int, boost_scale: float) -> None:
        """Build ONE supersampled GPU atlas for all boost numerals (0..100) + 'BOOST' label."""
        sc = self._clamp_boost_scale(boost_scale)
        scale_q = int(round(sc * 100.0))
        key = (height, scale_q)
        if self._boost_atlas.key == key and self._boost_atlas.tex is not None:
            return
        self._boost_atlas.release()
        s = max(0.55, height / 1080.0)
        ss = 2
        k = s * sc * ss
        diam_ss = max(48, int(round(148 * k)))
        inset_ss = max(4, int(round(8 * k)))
        f_num = _load_font("mono_bold", max(14, int(round(46 * k))))
        f_lbl = _load_font("sans_bold", max(8, int(round(12.5 * k))))
        lbl_track = 0.14 * 12.5 * k
        glow_r = max(2.0, 5.5 * k)

        sprites: list[tuple[tuple[str, str], Image.Image, float, float, float, float, float]] = []
        for ch in "0123456789":
            sprites.append((("dim", ch), *_render_glyph_sprite(ch, f_num, COL_TEXT_DIM, ss=ss)))
            sprites.append((("norm", ch), *_render_glyph_sprite(ch, f_num, COL_TEXT, ss=ss)))
            sprites.append(
                (
                    ("warm", ch),
                    *_render_glyph_sprite(
                        ch, f_num, COL_TEXT, ss=ss, glow_fill=(255, 175, 55, 135), glow_radius_ss=glow_r
                    ),
                )
            )
            sprites.append(
                (
                    ("hot", ch),
                    *_render_glyph_sprite(
                        ch,
                        f_num,
                        (255, 244, 224, 255),
                        ss=ss,
                        glow_fill=(255, 175, 55, 195),
                        glow_radius_ss=glow_r,
                    ),
                )
            )

        # Pre-render "BOOST" micro-label (muted and amber-hi variants)
        probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
        lw, lh, _, lt = _text_size(probe, "BOOST", f_lbl, tracking=lbl_track)
        lpad = 4
        lcw = int(math.ceil(lw + 2 * lpad))
        lch = int(math.ceil(lh + 2 * lpad))
        lcw += lcw % ss
        lch += lch % ss
        for style_name, lcol in (("lbl_norm", COL_TEXT_MUTE), ("lbl_hot", COL_AMBER_HI)):
            limg = Image.new("RGBA", (lcw, lch), (0, 0, 0, 0))
            _draw_tracked_text(ImageDraw.Draw(limg), float(lpad), float(lpad) - lt, "BOOST", f_lbl, lcol, tracking=lbl_track)
            l1x = limg.resize((max(1, lcw // ss), max(1, lch // ss)), Image.Resampling.LANCZOS)
            sprites.append(
                (
                    (style_name, "BOOST"),
                    l1x,
                    lpad / float(ss),
                    lpad / float(ss),
                    lw / float(ss),
                    lh / float(ss),
                    lw / float(ss),
                )
            )

        tex, aw, ah, glyphs = _pack_glyph_atlas(self.ctx, sprites)
        inv_ss = 1.0 / float(ss)
        self._boost_atlas.key = key
        self._boost_atlas.tex = tex
        self._boost_atlas.w = aw
        self._boost_atlas.h = ah
        self._boost_atlas.glyphs = glyphs
        self._boost_atlas.meta = {
            "diam": float(diam_ss // ss),
            "num_cy_off": (-5.0 * k) * inv_ss,
            "lbl_cy": (diam_ss - inset_ss - lh * 0.5 - 3.0 * k) * inv_ss,
        }
        self.pil_rebuilds += 1

    def render_boost(
        self,
        target: Any,
        width: int,
        height: int,
        boost_amount: float,
        *,
        boost_scale: float = 1.55,
    ) -> float:
        """Render the GPU HDR glowing boost gauge + zero-rebuild GPU digit atlas; return horizontal center x."""
        sc = self._clamp_boost_scale(boost_scale)
        boost_clamped = max(0.0, min(100.0, float(boost_amount)))
        b_int = int(round(boost_clamped))
        self._ensure_boost_atlas(height, sc)

        # Ensure watermark metrics for exact vertical clearance directly above the scaled Agudo mark
        _wm_w, wm_h = self._ensure_watermark(height, boost_scale=sc)
        s = max(0.55, height / 1080.0)
        margin_r = round(36.0 * s)
        wm_margin_b = round(16.0 * s)
        gap_y = round(10.0 * s * (0.6 + 0.4 * sc))
        margin_b = wm_margin_b + wm_h + gap_y
        diam = float(self._boost_atlas.meta["diam"])
        x = width - margin_r - diam
        y = height - margin_b - diam
        cx = x + diam * 0.5
        cy = y + diam * 0.5

        # 1) Draw analytical GPU HDR glowing dial (padded 1.32x for soft outer molten bloom)
        half_quad = diam * 0.5 * 1.32
        x0, y0 = cx - half_quad, cy - half_quad
        x1, y1 = cx + half_quad, cy + half_quad
        verts = np.asarray(
            [
                (x0, y0, 0.0, 0.0),
                (x1, y0, 1.0, 0.0),
                (x1, y1, 1.0, 1.0),
                (x0, y0, 0.0, 0.0),
                (x1, y1, 1.0, 1.0),
                (x0, y1, 0.0, 1.0),
            ],
            dtype="f4",
        )
        self.vbo.write(verts.tobytes())
        self._boost_prog["m_vp"].write(self._get_ortho_bytes(width, height))
        self._boost_prog["u_fill"].value = boost_clamped / 100.0
        target.use()
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self._boost_vao.render(moderngl.TRIANGLES, vertices=6)

        # 2) Composite GPU-atlas numerals + 'BOOST' label in ONE draw call (zero PIL work!)
        if self._boost_atlas.tex is not None:
            if b_int <= 0:
                num_style = "dim"
            elif b_int >= 90:
                num_style = "hot"
            elif b_int >= 75:
                num_style = "warm"
            else:
                num_style = "norm"
            quads = self._layout_atlas_string(
                self._boost_atlas,
                num_style,
                str(b_int),
                cx,
                cy + float(self._boost_atlas.meta["num_cy_off"]),
                align="center",
            )
            lbl_style = "lbl_hot" if b_int >= 85 else "lbl_norm"
            lbl_entry = self._boost_atlas.glyphs.get((lbl_style, "BOOST"))
            if lbl_entry is not None:
                u0, v0, u1, v1, dw, dh, px, py, vw, vh, _adv = lbl_entry
                lx = cx - vw * 0.5 - px
                ly = y + float(self._boost_atlas.meta["lbl_cy"]) - vh * 0.5 - py
                quads.append((lx, ly, lx + dw, ly + dh, u0, v0, u1, v1))
            self._draw_quads_tex(self._boost_atlas.tex, target, width, height, quads)
        return cx

    # ------------------------------------------------------------------ #
    # 4. Bottom-Left Spectated Bot Card (Opposite Boost)                 #
    # ------------------------------------------------------------------ #
    @staticmethod
    def build_player_card_image(
        name: str,
        team: int,
        steps: int | None,
        elo: float | None,
        category: str,
        stats: dict[str, int],
        show_assists: bool,
        height: int,
        hud_scale: float = 1.40,
    ) -> tuple[Image.Image, int]:
        sc = AgudoBroadcastHUD._clamp_hud_scale(hud_scale)
        s = max(0.55, height / 1080.0)
        ss = 2
        k = s * sc * ss

        card_w = int(round(404 * k))
        rad = max(2, int(round(5 * k)))
        bw = max(1, int(round(1.5 * k)))
        stripe_w = max(4, int(round(4 * k)))
        pad_l = stripe_w + int(round(16 * k))
        pad_r = int(round(16 * k))

        f_name = _load_font("sans_bold", int(round(21 * k)))
        f_chip = _load_font("sans_bold", int(round(12.5 * k)))
        f_meta = _load_font("mono_semi", int(round(15.5 * k)))
        f_stat_lbl = _load_font("sans_bold", int(round(12.5 * k)))
        f_stat_val = _load_font("mono_bold", int(round(25 * k)))

        # Compute row heights cleanly for legibility across phones, 720p embeds, and 1080p screens
        row1_h = int(round(36 * k))
        row2_h = int(round(26 * k))
        row3_h = int(round(62 * k))
        top_pad = int(round(12 * k))
        mid_gap = int(round(8 * k))
        card_h = top_pad + row1_h + row2_h + mid_gap + row3_h

        team_col = COL_BLUE if team == 0 else COL_ORANGE
        team_hi = COL_BLUE_HI if team == 0 else COL_ORANGE_HI
        chip_border = COL_BLUE_CHIP_BORDER if team == 0 else COL_ORANGE_CHIP_BORDER
        team_label = "BLUE" if team == 0 else "ORANGE"

        card = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)
        d.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, fill=COL_CARD)

        # Left 3px solid team accent stripe clipped to rounded corners
        stripe_layer = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
        ImageDraw.Draw(stripe_layer).rectangle([0, 0, stripe_w - 1, card_h], fill=team_col)
        mask = Image.new("L", (card_w, card_h), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, fill=255)
        _composite_clipped(card, stripe_layer, mask)

        d = ImageDraw.Draw(card)
        d.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, outline=COL_BORDER, width=bw)

        # Row 1: Team chip on right, bot display name on left (ellipsis-truncated)
        chip_track = 0.08 * 12.5 * k
        ct_w, ct_h, _, ct_t = _text_size(d, team_label, f_chip, tracking=chip_track)
        chip_px = int(round(9 * k))
        chip_py = int(round(4.5 * k))
        chip_w = int(round(ct_w + 2 * chip_px))
        chip_h = int(round(ct_h + 2 * chip_py))
        chip_x0 = card_w - pad_r - chip_w
        chip_y0 = top_pad + int(round((row1_h - chip_h) * 0.42))
        d.rounded_rectangle(
            [chip_x0, chip_y0, chip_x0 + chip_w, chip_y0 + chip_h],
            radius=max(2, int(round(3.5 * k))),
            fill=COL_WELL,
            outline=chip_border,
            width=bw,
        )
        _draw_tracked_text(
            d,
            chip_x0 + chip_px,
            chip_y0 + (chip_h - ct_h) * 0.5 - ct_t,
            team_label,
            f_chip,
            team_hi,
            tracking=chip_track,
        )

        clean_name = _clean_bot_display_name(name)
        max_name_w = max(50.0, chip_x0 - pad_l - 10 * k)
        shown_name = _truncate_text(d, clean_name, f_name, max_name_w)
        _, nh, nl, nt = _text_size(d, shown_name, f_name)
        d.text(
            (pad_l - nl, top_pad + (row1_h - nh) * 0.42 - nt),
            shown_name,
            font=f_name,
            fill=COL_TEXT,
        )

        # Row 2: Model metadata (steps · ~Elo, omitting missing fields gracefully)
        steps_str = _format_steps_label(steps)
        elo_str = _format_elo_label(elo)
        meta_y_base = top_pad + row1_h + int(round(2 * k))
        segments: list[tuple[str, tuple[int, int, int, int]]] = []
        if steps_str:
            segments.append((steps_str, COL_TEXT_MUTE))
            if elo_str:
                segments.append(("  ·  ", COL_TEXT_DIM))
                segments.append((elo_str, COL_TEXT_SEC))
        elif elo_str:
            is_ext = "external" in (category or "").lower()
            if is_ext:
                segments.append(("External", COL_TEXT_MUTE))
                segments.append(("  ·  ", COL_TEXT_DIM))
            segments.append((elo_str, COL_TEXT_SEC))
        else:
            fallback = "Scripted Bot" if "script" in (category or "").lower() else (category or "CPU Bot")
            segments.append((fallback, COL_TEXT_MUTE))

        mx = float(pad_l)
        for seg_txt, seg_col in segments:
            _, sh, sl, st = _text_size(d, seg_txt, f_meta)
            d.text((mx - sl, meta_y_base + (row2_h - sh) * 0.4 - st), seg_txt, font=f_meta, fill=seg_col)
            mx += float(d.textlength(seg_txt, font=f_meta))

        # Row 3: Live Match Stats Grid (3 cols in 1v1, 4 cols in 2v2/3v3)
        div_y = top_pad + row1_h + row2_h + mid_gap
        d.line([(stripe_w, div_y), (card_w - bw - 1, div_y)], fill=COL_BORDER, width=bw)

        if show_assists:
            cols = [
                ("GOALS", int(stats.get("goals", 0))),
                ("ASSISTS", int(stats.get("assists", 0))),
                ("SAVES", int(stats.get("saves", 0))),
                ("SHOTS", int(stats.get("shots", 0))),
            ]
        else:
            cols = [
                ("GOALS", int(stats.get("goals", 0))),
                ("SAVES", int(stats.get("saves", 0))),
                ("SHOTS", int(stats.get("shots", 0))),
            ]

        grid_x0 = stripe_w + int(round(6 * k))
        grid_x1 = card_w - int(round(6 * k))
        col_w = (grid_x1 - grid_x0) / float(len(cols))
        lbl_track = 0.08 * 12.5 * k

        for ci, (clbl, cval) in enumerate(cols):
            cx0 = grid_x0 + ci * col_w
            cx_mid = cx0 + col_w * 0.5
            if ci > 0:
                d.line(
                    [(int(round(cx0)), div_y + int(round(9 * k))), (int(round(cx0)), card_h - int(round(9 * k)))],
                    fill=COL_BORDER,
                    width=bw,
                )
            lw, lh, _, lt = _text_size(d, clbl, f_stat_lbl, tracking=lbl_track)
            _draw_tracked_text(
                d,
                cx_mid - lw * 0.5,
                div_y + int(round(11 * k)) - lt,
                clbl,
                f_stat_lbl,
                COL_TEXT_MUTE,
                tracking=lbl_track,
            )
            val_str = str(cval)
            vw, vh, vl, vt = _text_size(d, val_str, f_stat_val)
            v_col = COL_TEXT if cval > 0 else COL_TEXT_DIM
            d.text(
                (cx_mid - vw * 0.5 - vl, div_y + int(round(30 * k)) - vt),
                val_str,
                font=f_stat_val,
                fill=v_col,
            )

        pad_ss = max(6, int(round(10 * k)))
        with_sh = _with_soft_shadow(card, pad=pad_ss, offset_y=max(2, int(round(2 * k))), blur_radius=max(2.0, 5.0 * k))
        final_img = with_sh.resize((with_sh.width // ss, with_sh.height // ss), Image.Resampling.LANCZOS)
        return final_img, pad_ss // ss

    def render_player_card(
        self,
        target: Any,
        width: int,
        height: int,
        spectated: int,
        player_meta: list[dict[str, Any]],
        player_stats: list[dict[str, int]],
        *,
        hud_scale: float = 1.40,
    ) -> None:
        # Hide cleanly in Overview / Free camera mode
        if spectated < 0 or spectated >= len(player_meta):
            return
        sc = self._clamp_hud_scale(hud_scale)
        scale_q = int(round(sc * 100.0))
        meta = player_meta[spectated]
        stats = player_stats[spectated] if spectated < len(player_stats) else {}
        show_assists = len(player_meta) > 2

        name = str(meta.get("name", f"Car {spectated + 1}"))
        team = int(meta.get("team", 0)) & 1
        steps = meta.get("steps")
        elo = meta.get("elo")
        category = str(meta.get("category", "") or "")
        st_key = (
            int(stats.get("goals", 0)),
            int(stats.get("assists", 0)),
            int(stats.get("saves", 0)),
            int(stats.get("shots", 0)),
        )
        key = (spectated, name, team, steps, elo, category, st_key, show_assists, height, scale_q)
        slot = self._player_cache.get(key)
        if slot is None:
            if len(self._player_cache) >= self._MAX_PLAYER_CACHE:
                old_k = next(iter(self._player_cache))
                self._player_cache.pop(old_k).release()
            slot = _CachedQuad()
            img, pad = self.build_player_card_image(
                name, team, steps, elo, category, stats, show_assists, height, hud_scale=sc
            )
            self._upload_image(slot, key, img, pad_px=pad)
            self._player_cache[key] = slot
        else:
            # Refresh LRU recency in O(1)
            self._player_cache[key] = self._player_cache.pop(key)

        s = max(0.55, height / 1080.0)
        margin_l = round(36.0 * s)
        margin_b = round(24.0 * s)
        vis_h = slot.h - 2 * slot.pad
        x = float(margin_l)
        y = float(height - margin_b - vis_h)
        self._draw_slot(slot, target, width, height, x, y)

    # ------------------------------------------------------------------ #
    # 5. Goal & Kickoff / Status Banners (Center-Upper, 28% from top)    #
    # ------------------------------------------------------------------ #
    @staticmethod
    def build_goal_banner_image(
        team: int,
        scorer_name: str,
        speed_kph: float,
        height: int,
        hud_scale: float = 1.40,
    ) -> tuple[Image.Image, int]:
        sc = AgudoBroadcastHUD._clamp_hud_scale(hud_scale)
        s = max(0.55, height / 1080.0)
        # Native 1x FreeType rasterization + quarter-res soft shadow (~2 ms vs ~150 ms with 2x LANCZOS!)
        k = s * sc

        headline = "BLUE SCORED" if team == 0 else "ORANGE SCORED"
        team_col = COL_BLUE if team == 0 else COL_ORANGE

        f_head = _load_font("sans_bold", int(round(44 * k)))
        f_sub = _load_font("mono_semi", int(round(18 * k)))
        h_track = 0.12 * 44.0 * k

        sub_parts = []
        if scorer_name:
            sub_parts.append(_clean_bot_display_name(scorer_name))
        if speed_kph > 1.0:
            sub_parts.append(f"{int(round(speed_kph))} kph")
        sub_str = "  ·  ".join(sub_parts)

        probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
        hw, hh, _, ht = _text_size(probe, headline, f_head, tracking=h_track)
        sw, sh, sl, st = _text_size(probe, sub_str, f_sub) if sub_str else (0.0, 0.0, 0.0, 0.0)

        px = int(round(36 * k))
        py_top = int(round(18 * k))
        py_bot = int(round(18 * k))
        sub_gap = int(round(10 * k)) if sub_str else 0
        bar_h = max(3, int(round(4 * k)))
        rad = max(2, int(round(5 * k)))
        bw = max(1, int(round(1.5 * k)))

        card_w = int(math.ceil(max(hw, sw) + 2 * px))
        card_h = int(math.ceil(bar_h + py_top + hh + sub_gap + sh + py_bot))

        card = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)
        d.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, fill=COL_WELL_BANNER)

        bar_layer = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
        ImageDraw.Draw(bar_layer).rectangle([0, 0, card_w, bar_h - 1], fill=team_col)
        mask = Image.new("L", (card_w, card_h), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, fill=255)
        _composite_clipped(card, bar_layer, mask)

        d = ImageDraw.Draw(card)
        d.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, outline=COL_BORDER_EMPH, width=bw)

        hy = bar_h + py_top - ht
        _draw_tracked_text(d, (card_w - hw) * 0.5, hy, headline, f_head, COL_TEXT, tracking=h_track)
        if sub_str:
            sy = bar_h + py_top + hh + sub_gap - st
            d.text(((card_w - sw) * 0.5 - sl, sy), sub_str, font=f_sub, fill=COL_TEXT_SEC)

        pad_px = max(6, int(round(12 * k)))
        final_img = _with_soft_shadow(card, pad=pad_px, offset_y=max(2, int(round(3 * k))), blur_radius=max(2.0, 6.0 * k))
        return final_img, pad_px

    def prewarm_goal_banner(
        self,
        height: int,
        team: int,
        scorer_name: str,
        speed_kph: float,
        *,
        hud_scale: float = 1.40,
    ) -> None:
        """Build & upload the upcoming goal banner ahead of time so the goal crossing frame hits 0 PIL rebuilds."""
        sc = self._clamp_hud_scale(hud_scale)
        scale_q = int(round(sc * 100.0))
        key = (int(team) & 1, str(scorer_name or ""), int(round(speed_kph)), height, scale_q)
        if self._q_goal.key != key:
            img, pad = self.build_goal_banner_image(
                int(team) & 1, str(scorer_name or ""), float(speed_kph), height, hud_scale=sc
            )
            self._upload_image(self._q_goal, key, img, pad_px=pad)

    def render_goal_banner(
        self,
        target: Any,
        width: int,
        height: int,
        team: int,
        scorer_name: str,
        speed_kph: float,
        *,
        alpha: float = 1.0,
        scale: float = 1.0,
        hud_scale: float = 1.40,
    ) -> None:
        sc = self._clamp_hud_scale(hud_scale)
        scale_q = int(round(sc * 100.0))
        key = (int(team) & 1, str(scorer_name or ""), int(round(speed_kph)), height, scale_q)
        if self._q_goal.key != key:
            img, pad = self.build_goal_banner_image(
                int(team) & 1, str(scorer_name or ""), float(speed_kph), height, hud_scale=sc
            )
            self._upload_image(self._q_goal, key, img, pad_px=pad)

        vis_w = (self._q_goal.w - 2 * self._q_goal.pad) * scale
        vis_h = (self._q_goal.h - 2 * self._q_goal.pad) * scale
        x = (width - vis_w) * 0.5
        y = height * 0.28 - vis_h * 0.5
        self._draw_slot(self._q_goal, target, width, height, x, y, scale=scale, alpha=alpha)

    @staticmethod
    def build_status_banner_image(text: str, height: int, hud_scale: float = 1.40) -> tuple[Image.Image, int]:
        sc = AgudoBroadcastHUD._clamp_hud_scale(hud_scale)
        s = max(0.55, height / 1080.0)
        ss = 2
        k = s * sc * ss

        raw = str(text or "").strip().replace("!", "")
        rad = max(2, int(round(4 * k)))
        bw = max(1, int(round(1 * k)))
        probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))

        # Compact Kickoff / Overtime countdown badge: "KICKOFF — 3", "OVERTIME — 2", "GO"
        m_cd = re.match(r"^(KICKOFF|OVERTIME)\s*[—-]\s*(\d+)$", raw, flags=re.IGNORECASE)
        if m_cd or raw.upper() == "GO":
            micro = m_cd.group(1).upper() if m_cd else "KICKOFF"
            hero = m_cd.group(2) if m_cd else "GO"
            hero_col = COL_AMBER if hero == "GO" else COL_TEXT

            f_micro = _load_font("sans_bold", int(round(13 * k)))
            f_hero = _load_font("mono_bold", int(round(48 * k)))
            m_track = 0.14 * 13.0 * k

            mw, mh, _, mt = _text_size(probe, micro, f_micro, tracking=m_track)
            hw, hh, hl, ht = _text_size(probe, hero, f_hero)

            px = int(round(32 * k))
            py_t = int(round(14 * k))
            py_b = int(round(16 * k))
            gap = int(round(8 * k))
            card_w = int(math.ceil(max(mw, hw, 108 * k) + 2 * px))
            card_h = int(math.ceil(py_t + mh + gap + hh + py_b))

            card = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
            d = ImageDraw.Draw(card)
            d.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, fill=COL_WELL, outline=COL_BORDER, width=bw)
            _draw_tracked_text(d, (card_w - mw) * 0.5, py_t - mt, micro, f_micro, COL_TEXT_MUTE, tracking=m_track)
            d.text(((card_w - hw) * 0.5 - hl, py_t + mh + gap - ht), hero, font=f_hero, fill=hero_col)
        else:
            # General status / match-end banner (e.g. "0:00 — KEEP IT UP", "BLUE WINS (3 - 2)")
            label = raw.upper()
            f_lbl = _load_font("sans_bold", int(round(20 * k)))
            track = 0.10 * 20.0 * k
            lw, lh, _, lt = _text_size(probe, label, f_lbl, tracking=track)
            bar_h = max(2, int(round(2.5 * k)))
            px = int(round(22 * k))
            py = int(round(12 * k))
            card_w = int(math.ceil(lw + 2 * px))
            card_h = int(math.ceil(bar_h + lh + 2 * py))

            accent = COL_AMBER
            if "BLUE WINS" in label:
                accent = COL_BLUE
            elif "ORANGE WINS" in label:
                accent = COL_ORANGE

            card = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
            d = ImageDraw.Draw(card)
            d.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, fill=COL_WELL_BANNER)
            bar_layer = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
            ImageDraw.Draw(bar_layer).rectangle([0, 0, card_w, bar_h - 1], fill=accent)
            mask = Image.new("L", (card_w, card_h), 0)
            ImageDraw.Draw(mask).rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, fill=255)
            _composite_clipped(card, bar_layer, mask)
            d = ImageDraw.Draw(card)
            d.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=rad, outline=COL_BORDER_EMPH, width=bw)
            _draw_tracked_text(d, (card_w - lw) * 0.5, bar_h + py - lt, label, f_lbl, COL_TEXT, tracking=track)

        pad_ss = max(6, int(round(10 * k)))
        with_sh = _with_soft_shadow(card, pad=pad_ss, offset_y=max(2, int(round(2 * k))), blur_radius=max(2.0, 5.0 * k))
        final_img = with_sh.resize((with_sh.width // ss, with_sh.height // ss), Image.Resampling.LANCZOS)
        return final_img, pad_ss // ss

    def render_status_banner(
        self,
        target: Any,
        width: int,
        height: int,
        text: str,
        *,
        hud_scale: float = 1.40,
    ) -> None:
        if not text:
            return
        sc = self._clamp_hud_scale(hud_scale)
        scale_q = int(round(sc * 100.0))
        key = (str(text), height, scale_q)
        slot = self._status_cache.get(key)
        if slot is None:
            if len(self._status_cache) >= 16:
                old_k = next(iter(self._status_cache))
                self._status_cache.pop(old_k).release()
            slot = _CachedQuad()
            img, pad = self.build_status_banner_image(str(text), height, hud_scale=sc)
            self._upload_image(slot, key, img, pad_px=pad)
            self._status_cache[key] = slot
        else:
            self._status_cache[key] = self._status_cache.pop(key)

        vis_w = slot.w - 2 * slot.pad
        vis_h = slot.h - 2 * slot.pad
        x = (width - vis_w) * 0.5
        y = height * 0.28 - vis_h * 0.5
        self._draw_slot(slot, target, width, height, x, y)
