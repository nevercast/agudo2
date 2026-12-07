"""GPU-accelerated cinematic post-processing pipeline for BeautifulVis (Bloom, subtle DoF, Filmic Grading).

Designed to be modest, crisp, and fast (~1.5 ms on Intel Iris Xe at 720p):
  1. Soft-knee bright-pass + 2-level Dual-Kawase Bloom (half-res -> quarter-res -> half-res)
  2. Hardware-depth subtle Depth of Field focused dynamically on the action (cars & ball stay 100% sharp;
     only far stadium stands & horizon softly feather with depth-bleed protection)
  3. ACES-filmic tone rolloff + subtle Obsidian / Silver / Molten-Amber color grade + gentle vignette + dither
"""
from __future__ import annotations

import moderngl

_FULLSCREEN_VERT = """
#version 330
out vec2 v_uv;
void main() {
    vec2 pos = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_uv = pos;
    gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}
"""

# Pass 1: Extract bright highlights into half-res HDR texture (soft knee, preserves >1.0 additive FX)
_BRIGHT_FRAG = """
#version 330
uniform sampler2D uScene;
uniform vec2 uTexel;
uniform float uThreshold;
uniform float uKnee;
in vec2 v_uv;
out vec4 f_color;

vec3 to_lin(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
}

void main() {
    // 4-tap box downsample for clean anti-aliased bloom seed
    vec3 c0 = to_lin(texture(uScene, v_uv + vec2(-0.5, -0.5) * uTexel).rgb);
    vec3 c1 = to_lin(texture(uScene, v_uv + vec2( 0.5, -0.5) * uTexel).rgb);
    vec3 c2 = to_lin(texture(uScene, v_uv + vec2(-0.5,  0.5) * uTexel).rgb);
    vec3 c3 = to_lin(texture(uScene, v_uv + vec2( 0.5,  0.5) * uTexel).rgb);
    vec3 c = 0.25 * (c0 + c1 + c2 + c3);

    float br = max(c.r, max(c.g, c.b));
    float soft = clamp(br - uThreshold + uKnee, 0.0, 2.0 * uKnee);
    soft = (soft * soft) / max(4.0 * uKnee, 1e-4);
    float contrib = max(soft, br - uThreshold) / max(br, 1e-4);
    // Clamp fireflies so single-pixel specular spikes don't flash
    vec3 outc = min(c * contrib, vec3(3.5));
    f_color = vec4(outc, 1.0);
}
"""

# Pass 2: Dual-Kawase downsample (5-tap weighted kernel)
_KAWASE_DOWN_FRAG = """
#version 330
uniform sampler2D uSrc;
uniform vec2 uTexel;
in vec2 v_uv;
out vec4 f_color;

void main() {
    vec3 sum = texture(uSrc, v_uv).rgb * 4.0;
    sum += texture(uSrc, v_uv - uTexel).rgb;
    sum += texture(uSrc, v_uv + uTexel).rgb;
    sum += texture(uSrc, v_uv + vec2(uTexel.x, -uTexel.y)).rgb;
    sum += texture(uSrc, v_uv + vec2(-uTexel.x, uTexel.y)).rgb;
    f_color = vec4(sum / 8.0, 1.0);
}
"""

# Pass 3: Dual-Kawase upsample (8-tap smooth tent kernel)
_KAWASE_UP_FRAG = """
#version 330
uniform sampler2D uSrc;
uniform vec2 uTexel;
in vec2 v_uv;
out vec4 f_color;

void main() {
    vec2 h = uTexel * 1.35;
    vec3 sum = vec3(0.0);
    sum += texture(uSrc, v_uv + vec2(-h.x * 2.0, 0.0)).rgb;
    sum += texture(uSrc, v_uv + vec2(-h.x,  h.y)).rgb * 2.0;
    sum += texture(uSrc, v_uv + vec2( 0.0,  h.y * 2.0)).rgb;
    sum += texture(uSrc, v_uv + vec2( h.x,  h.y)).rgb * 2.0;
    sum += texture(uSrc, v_uv + vec2( h.x * 2.0, 0.0)).rgb;
    sum += texture(uSrc, v_uv + vec2( h.x, -h.y)).rgb * 2.0;
    sum += texture(uSrc, v_uv + vec2( 0.0, -h.y * 2.0)).rgb;
    sum += texture(uSrc, v_uv + vec2(-h.x, -h.y)).rgb * 2.0;
    f_color = vec4(sum / 12.0, 1.0);
}
"""

# Final composite: Depth-guarded subtle DoF + Modest Bloom + Filmic Obsidian/Silver/Molten-Amber Grade
_COMPOSITE_FRAG = """
#version 330
uniform sampler2D uScene;
uniform sampler2D uDepth;
uniform sampler2D uBloom;
uniform vec2 uTexel;
uniform float uFocusDist;
uniform float uZNear;
uniform float uZFar;
uniform float uBloomStrength;
uniform float uDofStrength;
uniform float uVignette;
uniform float uDarkMood;      // 1.0 on dark/overcast Obsidian theme, 0.45 on brighter daylight maps
uniform int uHqDof;           // 1 = 16-tap dual-ring cinema bokeh (offline High 1080p MP4 export)
in vec2 v_uv;
out vec4 f_color;

const vec2 DOF_TAPS[8] = vec2[8](
    vec2( 0.9239,  0.3827), vec2( 0.3827,  0.9239),
    vec2(-0.3827,  0.9239), vec2(-0.9239,  0.3827),
    vec2(-0.9239, -0.3827), vec2(-0.3827, -0.9239),
    vec2( 0.3827, -0.9239), vec2( 0.9239, -0.3827)
);
const vec2 DOF_INNER[8] = vec2[8](
    vec2( 0.5000,  0.0000), vec2( 0.3536,  0.3536),
    vec2( 0.0000,  0.5000), vec2(-0.3536,  0.3536),
    vec2(-0.5000,  0.0000), vec2(-0.3536, -0.3536),
    vec2( 0.0000, -0.5000), vec2( 0.3536, -0.3536)
);

float linearize_depth(float d) {
    float z = d * 2.0 - 1.0;
    return (2.0 * uZNear * uZFar) / max(uZFar + uZNear - z * (uZFar - uZNear), 1e-3);
}

vec3 to_lin(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
}

// Modest ACES-fitted filmic curve (smooth highlight rolloff without harsh ReShade crunch)
vec3 aces_modest(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

void main() {
    vec3 center_srgb = texture(uScene, v_uv).rgb;

    // ---- 1. Subtle Depth-of-Field (far background only; foreground action stays 100% tack-sharp) ----
    vec3 scene_srgb = center_srgb;
    if (uDofStrength > 0.01) {
        float center_d = texture(uDepth, v_uv).r;
        float center_z = linearize_depth(center_d);
        // Keep everything within focus + 3400 uu completely sharp; gently blur far stands/horizon
        float far_start = max(uFocusDist + 3400.0, 4200.0);
        float far_end = far_start + 13500.0;
        float coc = smoothstep(far_start, far_end, center_z) * uDofStrength;
        if (coc > 0.03) {
            float rad = coc * (uHqDof == 1 ? 3.1 : 2.15);   // modest cinema-lens feather (richer in offline HQ)
            vec3 acc = center_srgb;
            float wsum = 1.0;
            for (int i = 0; i < 8; i++) {
                vec2 suv = clamp(v_uv + DOF_TAPS[i] * uTexel * rad, vec2(0.001), vec2(0.999));
                float td = texture(uDepth, suv).r;
                float tz = linearize_depth(td);
                // Guard foreground edges: never pull sharp foreground car/ball pixels into blurred background
                float bg_w = smoothstep(far_start - 900.0, far_start + 500.0, tz);
                acc += texture(uScene, suv).rgb * bg_w;
                wsum += bg_w;
            }
            if (uHqDof == 1) {
                for (int i = 0; i < 8; i++) {
                    vec2 suv = clamp(v_uv + DOF_INNER[i] * uTexel * rad, vec2(0.001), vec2(0.999));
                    float td = texture(uDepth, suv).r;
                    float tz = linearize_depth(td);
                    float bg_w = smoothstep(far_start - 900.0, far_start + 500.0, tz) * 1.15;
                    acc += texture(uScene, suv).rgb * bg_w;
                    wsum += bg_w;
                }
            }
            scene_srgb = acc / wsum;
        }
    }

    // ---- 2. Linear HDR combine + Modest Bloom ----
    vec3 lin = to_lin(scene_srgb);
    if (uBloomStrength > 0.001) {
        vec3 bloom = texture(uBloom, v_uv).rgb;
        // Subtle warm-silver bloom balance so highlights feel natural & cinematic
        lin += bloom * (uBloomStrength * vec3(1.04, 0.99, 0.95));
    }

    // ---- 3. Modest Cinematic Color Grading (Obsidian · Silver · Molten Amber) ----
    // Exposure lift slight so ACES preserves midtone brightness while rolling off bright emissives cleanly
    float exp_k = mix(1.06, 1.04, uDarkMood);
    vec3 graded = mix(lin / (1.0 + 0.12 * lin), aces_modest(lin * exp_k), 0.72);

    // Subtle split-toning: cool obsidian-silver shadows, clean neutral-silver mids, warm molten highlights
    float luma = dot(graded, vec3(0.2126, 0.7152, 0.0722));
    float shadow_w = 1.0 - smoothstep(0.0, 0.34, luma);
    float high_w = smoothstep(0.45, 0.95, luma);
    vec3 shadow_tint = mix(vec3(0.97, 0.99, 1.03), vec3(0.92, 0.96, 1.05), uDarkMood);
    vec3 high_tint = mix(vec3(1.02, 1.00, 0.97), vec3(1.06, 0.99, 0.92), uDarkMood);
    graded *= mix(vec3(1.0), shadow_tint, shadow_w * 0.65);
    graded *= mix(vec3(1.0), high_tint, high_w * 0.55);

    // Modest contrast & saturation polish (keeps Cobalt Blue & Burnt Orange crisp, tames garish greens)
    float sat_k = mix(0.97, 0.93, uDarkMood);
    float g_luma = dot(graded, vec3(0.2126, 0.7152, 0.0722));
    graded = mix(vec3(g_luma), graded, sat_k);

    // Gentle S-curve in linear for crisp matte-obsidian black floor without muddiness
    vec3 srgb = pow(clamp(graded, 0.0, 1.0), vec3(1.0 / 2.2));
    vec3 scurve = srgb * srgb * (3.0 - 2.0 * srgb);
    srgb = mix(srgb, scurve, mix(0.10, 0.16, uDarkMood));

    // ---- 4. Gentle Broadcast Vignette (frames pitch without obscuring corners/HUD) ----
    vec2 dv = (v_uv - 0.5) * vec2(1.18, 1.0);
    float vig = 1.0 - smoothstep(0.42, 1.05, length(dv)) * uVignette;
    srgb *= vig;

    // ---- 5. Micro-dither (+-0.5/255) to eliminate H.264 8-bit banding in dark overcast skies ----
    float dither = (hash12(gl_FragCoord.xy) - 0.5) / 255.0;
    f_color = vec4(clamp(srgb + dither, 0.0, 1.0), 1.0);
}
"""


class CinematicPostFX:
    """Multi-pass GPU post-processor (Kawase Bloom + Depth-of-Field + Cinematic Color Grading)."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self._bright_prog = ctx.program(vertex_shader=_FULLSCREEN_VERT, fragment_shader=_BRIGHT_FRAG)
        self._down_prog = ctx.program(vertex_shader=_FULLSCREEN_VERT, fragment_shader=_KAWASE_DOWN_FRAG)
        self._up_prog = ctx.program(vertex_shader=_FULLSCREEN_VERT, fragment_shader=_KAWASE_UP_FRAG)
        self._comp_prog = ctx.program(vertex_shader=_FULLSCREEN_VERT, fragment_shader=_COMPOSITE_FRAG)

        self._bright_vao = ctx.vertex_array(self._bright_prog, [])
        self._down_vao = ctx.vertex_array(self._down_prog, [])
        self._up_vao = ctx.vertex_array(self._up_prog, [])
        self._comp_vao = ctx.vertex_array(self._comp_prog, [])

        self._size: tuple[int, int] = (0, 0)
        self._half_tex: moderngl.Texture | None = None
        self._half_fbo: moderngl.Framebuffer | None = None
        self._qtr_tex: moderngl.Texture | None = None
        self._qtr_fbo: moderngl.Framebuffer | None = None
        self._half2_tex: moderngl.Texture | None = None
        self._half2_fbo: moderngl.Framebuffer | None = None

    def _release_targets(self) -> None:
        for obj in (self._half_fbo, self._half_tex, self._qtr_fbo, self._qtr_tex, self._half2_fbo, self._half2_tex):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        self._half_fbo = self._half_tex = None
        self._qtr_fbo = self._qtr_tex = None
        self._half2_fbo = self._half2_tex = None
        self._size = (0, 0)

    def release(self) -> None:
        self._release_targets()
        for obj in (
            self._bright_vao,
            self._down_vao,
            self._up_vao,
            self._comp_vao,
            self._bright_prog,
            self._down_prog,
            self._up_prog,
            self._comp_prog,
        ):
            try:
                obj.release()
            except Exception:
                pass

    def _ensure_targets(self, render_w: int, render_h: int) -> None:
        if self._size == (render_w, render_h) and self._half_fbo is not None:
            return
        self._release_targets()
        hw, hh = max(1, render_w // 2), max(1, render_h // 2)
        qw, qh = max(1, render_w // 4), max(1, render_h // 4)

        def _mk(w: int, h: int) -> tuple[moderngl.Texture, moderngl.Framebuffer]:
            tex = self.ctx.texture((w, h), 4, dtype="f2")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            return tex, self.ctx.framebuffer(color_attachments=[tex])

        self._half_tex, self._half_fbo = _mk(hw, hh)
        self._qtr_tex, self._qtr_fbo = _mk(qw, qh)
        self._half2_tex, self._half2_fbo = _mk(hw, hh)
        self._size = (render_w, render_h)

    def apply(
        self,
        scene_tex: moderngl.Texture,
        depth_tex: moderngl.Texture | None,
        dst_fbo: moderngl.Framebuffer,
        dst_w: int,
        dst_h: int,
        *,
        focus_dist: float = 1200.0,
        z_near: float = 10.0,
        z_far: float = 120000.0,
        bloom_strength: float = 0.28,
        dof_strength: float = 0.85,
        vignette: float = 0.16,
        dark_mood: float = 1.0,
        hq_dof: bool = False,
    ) -> None:
        rw, rh = scene_tex.size
        self._ensure_targets(rw, rh)
        assert self._half_fbo is not None and self._qtr_fbo is not None and self._half2_fbo is not None
        assert self._half_tex is not None and self._qtr_tex is not None and self._half2_tex is not None

        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.disable(moderngl.BLEND)

        hw, hh = self._half_tex.size
        qw, qh = self._qtr_tex.size

        # 1) Bright-pass -> half_fbo
        self._half_fbo.use()
        self.ctx.viewport = (0, 0, hw, hh)
        scene_tex.use(location=0)
        self._bright_prog["uScene"].value = 0
        self._bright_prog["uTexel"].value = (1.0 / max(rw, 1), 1.0 / max(rh, 1))
        self._bright_prog["uThreshold"].value = 0.68 if dark_mood > 0.5 else 0.78
        self._bright_prog["uKnee"].value = 0.28
        self._bright_vao.render(moderngl.TRIANGLES, vertices=3)

        # 2) Kawase Downsample half -> quarter
        self._qtr_fbo.use()
        self.ctx.viewport = (0, 0, qw, qh)
        self._half_tex.use(location=0)
        self._down_prog["uSrc"].value = 0
        self._down_prog["uTexel"].value = (1.0 / max(hw, 1), 1.0 / max(hh, 1))
        self._down_vao.render(moderngl.TRIANGLES, vertices=3)

        # 3) Kawase Upsample quarter -> half2 (smooth soft glow)
        self._half2_fbo.use()
        self.ctx.viewport = (0, 0, hw, hh)
        self._qtr_tex.use(location=0)
        self._up_prog["uSrc"].value = 0
        self._up_prog["uTexel"].value = (1.0 / max(qw, 1), 1.0 / max(qh, 1))
        self._up_vao.render(moderngl.TRIANGLES, vertices=3)

        # 4) Final composite -> dst_fbo (DoF + Bloom + Filmic Color Grading)
        dst_fbo.use()
        self.ctx.viewport = (0, 0, dst_w, dst_h)
        scene_tex.use(location=0)
        if depth_tex is not None:
            depth_tex.use(location=1)
            eff_dof = float(dof_strength)
        else:
            scene_tex.use(location=1)
            eff_dof = 0.0
        self._half2_tex.use(location=2)
        self._comp_prog["uScene"].value = 0
        self._comp_prog["uDepth"].value = 1
        self._comp_prog["uBloom"].value = 2
        self._comp_prog["uTexel"].value = (1.0 / max(rw, 1), 1.0 / max(rh, 1))
        self._comp_prog["uFocusDist"].value = float(max(200.0, focus_dist))
        self._comp_prog["uZNear"].value = float(z_near)
        self._comp_prog["uZFar"].value = float(z_far)
        self._comp_prog["uBloomStrength"].value = float(bloom_strength)
        self._comp_prog["uDofStrength"].value = eff_dof
        self._comp_prog["uVignette"].value = float(vignette)
        self._comp_prog["uDarkMood"].value = float(dark_mood)
        self._comp_prog["uHqDof"].value = 1 if hq_dof else 0
        self._comp_vao.render(moderngl.TRIANGLES, vertices=3)
