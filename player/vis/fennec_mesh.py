"""Procedural Widebody Lancia Delta Integrale / Fennec Rally 3D mesh for Agudo bots.

Built to match RocketSim's Octane hitbox (~118 x 84 x 36 uu) and exact wheel hub pivots so
`carrig.WheelRig` (eased speed-calibrated steering + raycast suspension + wheel spin) works
seamlessly without any physics or hitbox divergence.

Material IDs match `CAR_FRAG` in `rl_shaders.py`:
  0 = primary body paint (team-colored metallic / satin)
  1 = carbon / matte obsidian trim (widebody arches, splitter, grille, side skirts, spoiler)
  2 = matte tire rubber
  3 = brushed alloy / gunmetal rally rim (procedural 5-spoke in CAR_FRAG)
  4 = tinted obsidian window glass
  5 = glowing C-bracket LED headlights & lower splitter accents (molten amber-gold)
  6 = glowing horizontal LED rear taillights
  7 = dark chassis underbody / wheel-well recesses
  8 = brushed silver metallic exhaust / badge / diffuser accents
"""
from __future__ import annotations

import math
import numpy as np


class _MeshBuilder:
    def __init__(self) -> None:
        self._pos: list[np.ndarray] = []
        self._mat: list[np.ndarray] = []

    def add_tri(self, a, b, c, mat_id: float) -> None:
        p = np.array([a, b, c], dtype="f4")
        self._pos.append(p)
        self._mat.append(np.full(3, float(mat_id), dtype="f4"))

    def add_quad(self, a, b, c, d, mat_id: float) -> None:
        # Counter-clockwise outward winding: (a,b,c) + (a,c,d)
        self.add_tri(a, b, c, mat_id)
        self.add_tri(a, c, d, mat_id)

    def add_box(self, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, mat_id: float) -> None:
        """Axis-aligned box with outward-facing triangles."""
        v = [
            (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        ]
        # Top (+z), Bottom (-z), Front (+x), Back (-x), Right (+y), Left (-y)
        self.add_quad(v[4], v[5], v[6], v[7], mat_id)
        self.add_quad(v[0], v[3], v[2], v[1], mat_id)
        self.add_quad(v[1], v[2], v[6], v[5], mat_id)
        self.add_quad(v[3], v[0], v[4], v[7], mat_id)
        self.add_quad(v[2], v[3], v[7], v[6], mat_id)
        self.add_quad(v[0], v[1], v[5], v[4], mat_id)

    def add_loft(self, rings: list[list[tuple[float, float, float]]], mat_id: float, cap_start: bool = True, cap_end: bool = True) -> None:
        """Loft closed polygonal cross-section rings (ordered along +X or -X with consistent CCW order)."""
        n_rings = len(rings)
        m = len(rings[0])
        for i in range(n_rings - 1):
            r0, r1 = rings[i], rings[i + 1]
            for j in range(m):
                j1 = (j + 1) % m
                self.add_quad(r0[j], r1[j], r1[j1], r0[j1], mat_id)
        if cap_start:
            r0 = rings[0]
            c0 = tuple(float(np.mean([p[k] for p in r0])) for k in range(3))
            for j in range(m):
                j1 = (j + 1) % m
                self.add_tri(c0, r0[j1], r0[j], mat_id)
        if cap_end:
            re = rings[-1]
            ce = tuple(float(np.mean([p[k] for p in re])) for k in range(3))
            for j in range(m):
                j1 = (j + 1) % m
                self.add_tri(ce, re[j], re[j1], mat_id)

    def add_sym_quad(self, a, b, c, d, mat_id: float) -> None:
        """Add a quad on +Y side and its exact mirror (with reversed winding) on -Y side."""
        self.add_quad(a, b, c, d, mat_id)
        ma = (a[0], -a[1], a[2])
        mb = (b[0], -b[1], b[2])
        mc = (c[0], -c[1], c[2])
        md = (d[0], -d[1], d[2])
        self.add_quad(ma, md, mc, mb, mat_id)

    def add_sym_box(self, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, mat_id: float) -> None:
        self.add_box(x0, x1, y0, y1, z0, z1, mat_id)
        self.add_box(x0, x1, -y1, -y0, z0, z1, mat_id)

    def finalize(self, crease_deg: float = 34.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tris_p = np.stack(self._pos, axis=0).astype("f4")     # (T, 3, 3)
        mats = np.concatenate(self._mat, axis=0).astype("f4") # (3*T,)
        p64 = tris_p.astype("f8")
        fn = np.cross(p64[:, 1] - p64[:, 0], p64[:, 2] - p64[:, 0])
        flen = np.linalg.norm(fn, axis=1, keepdims=True)
        funit = fn / np.maximum(flen, 1e-12)
        cos_thr = math.cos(math.radians(crease_deg))

        q = np.round(p64 * 20.0).astype("i8")
        buckets: dict[tuple[int, int, int], list[int]] = {}
        n_tris = len(tris_p)
        for ti in range(n_tris):
            for j in range(3):
                key = (int(q[ti, j, 0]), int(q[ti, j, 1]), int(q[ti, j, 2]))
                buckets.setdefault(key, []).append(ti)

        out_n = np.empty((n_tris, 3, 3), dtype="f4")
        for ti in range(n_tris):
            u0 = funit[ti]
            for j in range(3):
                key = (int(q[ti, j, 0]), int(q[ti, j, 1]), int(q[ti, j, 2]))
                acc = fn[ti].copy()
                for tj in buckets[key]:
                    if tj != ti and float(np.dot(u0, funit[tj])) >= cos_thr:
                        acc += fn[tj]
                ln = float(np.linalg.norm(acc))
                out_n[ti, j] = (acc / ln) if ln > 1e-12 else u0
        return tris_p.reshape(-1, 3), out_n.reshape(-1, 3), mats


def _build_rally_wheel(radius: float, width: float, side_sign: float, n_seg: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deep-dish widebody rally wheel (centered at origin, axle along Y, tire rubber mat=2, deep alloy rim mat=3)."""
    mb = _MeshBuilder()
    hw = width * 0.5
    r_outer = radius
    r_shoulder = radius * 0.94
    r_lip = radius * 0.72
    r_barrel = radius * 0.65
    # Outward side is +hw if side_sign > 0 else -hw
    out_y = side_sign * hw
    in_y = -side_sign * hw
    dish_y = side_sign * (hw * 0.34)   # deep concave dish toward axle center

    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    for i in range(n_seg):
        a0 = float(angles[i])
        a1 = float(angles[(i + 1) % n_seg])
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)

        def pt(rad: float, y: float, ca: float, sa: float) -> tuple[float, float, float]:
            return (rad * ca, y, rad * sa)

        # Tire tread & beveled shoulders (mat=2)
        t_in0, t_in1 = pt(r_shoulder, in_y, c0, s0), pt(r_shoulder, in_y, c1, s1)
        t_m0, t_m1 = pt(r_outer, in_y * 0.72, c0, s0), pt(r_outer, in_y * 0.72, c1, s1)
        t_o0, t_o1 = pt(r_outer, out_y * 0.72, c0, s0), pt(r_outer, out_y * 0.72, c1, s1)
        t_sh0, t_sh1 = pt(r_shoulder, out_y, c0, s0), pt(r_shoulder, out_y, c1, s1)
        l_o0, l_o1 = pt(r_lip, out_y, c0, s0), pt(r_lip, out_y, c1, s1)
        l_i0, l_i1 = pt(r_lip, in_y, c0, s0), pt(r_lip, in_y, c1, s1)
        b_o0, b_o1 = pt(r_barrel, dish_y, c0, s0), pt(r_barrel, dish_y, c1, s1)
        hub_o = (0.0, dish_y + side_sign * 1.4, 0.0)
        hub_i = (0.0, in_y, 0.0)

        if side_sign > 0:
            mb.add_quad(t_in0, t_in1, t_m1, t_m0, 2.0)
            mb.add_quad(t_m0, t_m1, t_o1, t_o0, 2.0)
            mb.add_quad(t_o0, t_o1, t_sh1, t_sh0, 2.0)
            # Outer sidewall (mat=2)
            mb.add_quad(t_sh0, t_sh1, l_o1, l_o0, 2.0)
            # Deep concave alloy barrel lip + spoke face (mat=3 -> procedural 5-spoke + amber rim ticks!)
            mb.add_quad(l_o0, l_o1, b_o1, b_o0, 3.0)
            mb.add_tri(b_o0, b_o1, hub_o, 3.0)
            # Inner sidewall & backing disc (mat=2)
            mb.add_quad(l_i0, l_i1, t_in1, t_in0, 2.0)
            mb.add_tri(l_i1, l_i0, hub_i, 7.0)
        else:
            mb.add_quad(t_in1, t_in0, t_m0, t_m1, 2.0)
            mb.add_quad(t_m1, t_m0, t_o0, t_o1, 2.0)
            mb.add_quad(t_o1, t_o0, t_sh0, t_sh1, 2.0)
            mb.add_quad(t_sh1, t_sh0, l_o0, l_o1, 2.0)
            mb.add_quad(l_o1, l_o0, b_o0, b_o1, 3.0)
            mb.add_tri(b_o1, b_o0, hub_o, 3.0)
            mb.add_quad(l_i1, l_i0, t_in0, t_in1, 2.0)
            mb.add_tri(l_i0, l_i1, hub_i, 7.0)

    return mb.finalize(crease_deg=48.0)


def build_fennec_widebody() -> dict[str, np.ndarray]:
    """Build the Agudo-exclusive Lancia Delta Integrale / Fennec Widebody mesh dictionary.

    Matches `_octane_from_obj()`'s exact key contract:
      pos, nrm, mat, w0..w3_{pos,nrm,mat}, wheel_centers, wheel_radius.
    """
    mb = _MeshBuilder()

    # Exact RocketSim Octane-compatible wheelbase (X=50.98 / -32.93), widened flush to the Integrale box-arches!
    wheel_centers = np.array(
        [
            [50.98, -32.6, -4.4],   # w0: Front Left (-Y)  -> bottom at -17.0, outer face at -39.2
            [50.98,  32.6, -4.4],   # w1: Front Right (+Y) -> bottom at -17.0, outer face at +39.2
            [-32.93, -33.6, -3.2],  # w2: Rear Left (-Y)   -> bottom at -17.0, outer face at -41.0
            [-32.93,  33.6, -3.2],  # w3: Rear Right (+Y)  -> bottom at -17.0, outer face at +41.0
        ],
        dtype="f4",
    )
    wheel_radii = np.array([12.6, 12.6, 13.8, 13.8], dtype="f4")

    # ---- 1. Main Muscular Rally Hatchback Lower Body (profile loft from rear X=-58 to nose X=+66) ----
    # Cross-section ring order: bottom-left -> bottom-right -> lower-mid-right -> belt-right -> belt-left -> lower-mid-left
    def lower_ring(x: float, hw_bot: float, hw_mid: float, hw_top: float, z_bot: float, z_mid: float, z_top: float):
        return [
            (x, -hw_bot, z_bot),
            (x,  hw_bot, z_bot),
            (x,  hw_mid, z_mid),
            (x,  hw_top, z_top),
            (x, -hw_top, z_top),
            (x, -hw_mid, z_mid),
        ]

    body_rings = [
        lower_ring(-57.5, 25.5, 29.5, 29.5, -1.5, 7.5, 17.8),   # rear bumper / diffuser line
        lower_ring(-46.0, 25.5, 28.5, 31.2, -3.0, 8.5, 18.4),   # rear wheel-well inner wall
        lower_ring(-18.0, 26.5, 30.8, 31.5, -3.8, 7.2, 18.2),   # rear door / C-pillar base
        lower_ring( 18.0, 26.5, 30.8, 31.2, -3.8, 7.2, 17.8),   # A-pillar base / cowl
        lower_ring( 48.0, 25.5, 28.0, 29.8, -3.0, 8.0, 16.4),   # front wheel-well inner wall
        lower_ring( 62.5, 26.0, 30.5, 28.8, -3.0, 6.2, 14.4),   # aggressive squared Integrale nose
        lower_ring( 65.5, 25.0, 28.5, 26.8, -2.5, 4.8, 12.0),   # front lip bevel
    ]
    mb.add_loft(body_rings, mat_id=0.0, cap_start=True, cap_end=True)

    # ---- 2. Sculpted Integrale Power-Dome Hood & Louvers (mat=0 + mat=1 carbon vents) ----
    hood_rings = [
        lower_ring(20.0, 18.5, 18.5, 15.0, 17.2, 17.5, 20.0),
        lower_ring(42.0, 17.5, 17.5, 14.0, 16.2, 16.5, 19.0),
        lower_ring(59.0, 15.5, 15.5, 12.2, 14.2, 14.5, 16.2),
    ]
    mb.add_loft(hood_rings, mat_id=0.0, cap_start=True, cap_end=True)
    # Carbon twin rally hood vents
    mb.add_sym_box(32.0, 44.0, 5.5, 13.5, 18.2, 19.6, mat_id=1.0)
    mb.add_box(46.0, 53.0, -9.5, 9.5, 16.5, 18.0, mat_id=1.0)

    # ---- 3. Boxy Fennec / Lancia Delta Integrale Greenhouse Cabin (raked windshield + steep rally hatch) ----
    cabin_rings = [
        lower_ring(-52.5, 28.5, 28.5, 22.0, 17.0, 17.5, 33.8),  # steep rear hatch glass
        lower_ring(-36.0, 29.2, 29.2, 23.0, 17.4, 17.8, 35.4),  # flat rally roofline rear
        lower_ring( -4.0, 29.0, 29.0, 22.8, 17.4, 17.8, 35.6),  # roofline mid
        lower_ring( 12.0, 28.5, 28.5, 22.2, 17.2, 17.6, 34.0),  # windshield header
        lower_ring( 25.5, 28.5, 28.5, 24.5, 17.0, 17.2, 19.2),  # windshield base
    ]
    mb.add_loft(cabin_rings, mat_id=0.0, cap_start=True, cap_end=True)

    # Tinted obsidian windshield, rear hatch glass, and side windows (cleanly proud of cabin pillars!)
    # Windshield (cabin face runs from X=25.5@z=19.2 to X=12.0@z=34.0; offset +1.3 along X)
    mb.add_quad((26.2, -22.2, 19.8), (26.2, 22.2, 19.8), (13.6, 20.0, 33.2), (13.6, -20.0, 33.2), mat_id=4.0)
    # Rear hatch window (cabin face runs from X=-52.5@z=17.5 to X=-36.0@z=35.4; offset -1.3 along X)
    mb.add_quad((-52.2, 20.8, 19.4), (-52.2, -20.8, 19.4), (-38.8, -19.2, 33.6), (-38.8, 19.2, 33.6), mat_id=4.0)
    # Side windows (cabin tapers y=29.2@z=17.8 to y=22.8@z=35.6; offset +1.15 outward along Y)
    mb.add_sym_quad((21.0, 29.8, 19.2), (-5.5, 30.2, 19.2), (-5.5, 25.0, 33.2), (11.5, 24.4, 32.8), mat_id=4.0)
    mb.add_sym_quad((-10.5, 30.2, 19.2), (-42.5, 29.6, 19.2), (-36.0, 24.8, 33.2), (-10.5, 25.0, 33.2), mat_id=4.0)
    # Roof carbon air scoop
    mb.add_box(-6.0, 7.0, -7.5, 7.5, 35.4, 37.6, mat_id=1.0)

    # ---- 4. Widebody Box-Arch Rally Fenders (Iconic Lancia Delta Integrale Evoluzione Blisters!) ----
    # High-arched box blisters sitting cleanly OVER the wide rally tires (never clipping the outer rims!)
    for cx, hw_arch, len_f, z_top_a, z_bot_a in (
        (50.5, 40.4, 18.5, 16.2, 8.6),
        (-33.0, 42.0, 20.5, 18.2, 10.8),
    ):
        arch_rings = [
            # Taper into door/bumper -> wide flared upper box fender -> taper out
            [(cx - len_f, 30.2, 1.5), (cx - len_f, 33.5, z_bot_a), (cx - len_f, 32.5, z_top_a - 1.5), (cx - len_f, 29.0, z_top_a)],
            [(cx - len_f * 0.56, 31.5, z_bot_a), (cx - len_f * 0.56, hw_arch, z_bot_a + 1.5), (cx - len_f * 0.56, hw_arch - 1.2, z_top_a - 0.5), (cx - len_f * 0.56, 29.5, z_top_a + 1.4)],
            [(cx + len_f * 0.56, 31.5, z_bot_a), (cx + len_f * 0.56, hw_arch, z_bot_a + 1.5), (cx + len_f * 0.56, hw_arch - 1.2, z_top_a - 0.5), (cx + len_f * 0.56, 29.5, z_top_a + 1.4)],
            [(cx + len_f, 30.2, 1.5), (cx + len_f, 33.5, z_bot_a), (cx + len_f, 32.5, z_top_a - 1.5), (cx + len_f, 29.0, z_top_a)],
        ]
        # Build both +Y and -Y blisters cleanly in satin carbon-obsidian (mat=1)
        for side_s in (1.0, -1.0):
            s_rings = [[(p[0], side_s * p[1], p[2]) for p in ring] for ring in arch_rings]
            if side_s < 0:
                s_rings = [list(reversed(ring)) for ring in s_rings]
            mb.add_loft(s_rings, mat_id=1.0, cap_start=True, cap_end=True)

    # Sleek tapered widebody aero side sill skirt connecting front & rear box-arches cleanly
    mb.add_sym_box(-13.5, 32.0, 28.0, 37.6, -4.8, 1.2, mat_id=1.0)
    mb.add_sym_box(-12.0, 30.0, 30.4, 33.2, 1.2, 5.2, mat_id=1.0)  # subtle sculpted lower door trim

    # ---- 5. Aggressive Widebody Front Splitter, Recessed Grille & Squared C-Bracket LED Headlights ----
    # Carbon front splitter chin + side canards
    mb.add_box(58.0, 68.2, -35.5, 35.5, -5.2, -1.6, mat_id=1.0)
    mb.add_sym_box(58.0, 66.8, 28.0, 36.8, -4.5, 2.5, mat_id=1.0)
    # Recessed dark obsidian front radiator grille
    mb.add_box(63.2, 66.0, -16.5, 16.5, 1.5, 11.2, mat_id=7.0)
    # Horizontal matte grille slats
    for gz in (3.5, 6.2, 8.9):
        mb.add_box(65.0, 66.4, -15.5, 15.5, gz, gz + 0.8, mat_id=1.0)
    # Squared Rally Headlight housings (mat=7 recess + mat=5 glowing C-bracket LED strips!)
    mb.add_sym_box(63.0, 65.8, 17.5, 28.8, 3.8, 11.4, mat_id=7.0)
    # Glowing C-bracket LED headlights (top bar, outer vertical bar, bottom bar)
    mb.add_sym_box(65.4, 66.4, 18.4, 28.2, 9.8, 11.1, mat_id=5.0)
    mb.add_sym_box(65.4, 66.4, 18.4, 28.2, 4.1, 5.4, mat_id=5.0)
    mb.add_sym_box(65.4, 66.4, 26.6, 28.2, 4.1, 11.1, mat_id=5.0)
    # Lower splitter glowing molten accent corner slits (straight from the concept art!)
    mb.add_sym_box(65.8, 67.6, 22.0, 31.5, -4.2, -2.9, mat_id=5.0)

    # ---- 6. Iconic Lancia Delta Integrale Adjustable Rally Roof Spoiler + Rear Diffuser + Exhausts ----
    # Side wing endplates + elevated angled carbon roof wing
    mb.add_sym_box(-59.5, -45.0, 21.0, 23.2, 31.0, 41.2, mat_id=1.0)
    mb.add_box(-60.0, -47.0, -23.0, 23.0, 38.0, 40.4, mat_id=1.0)
    # Subtle rear carbon diffuser + brushed-silver quad rally exhaust tips + horizontal LED taillights
    mb.add_box(-59.8, -55.0, -29.0, 29.0, -5.2, 2.2, mat_id=1.0)
    for ey in (-16.0, -10.5, 10.5, 16.0):
        mb.add_box(-61.2, -57.0, ey - 1.8, ey + 1.8, -3.5, 0.2, mat_id=8.0)
    # Twin horizontal glowing rear LED taillight bars + center cyber light strip (mat=6)
    mb.add_sym_box(-58.6, -57.2, 13.0, 28.5, 10.5, 13.8, mat_id=6.0)
    mb.add_box(-58.3, -57.2, -13.0, 13.0, 11.4, 12.8, mat_id=6.0)
    # Underbody dark skid floor
    mb.add_box(-56.0, 62.0, -28.0, 28.0, -5.4, -3.2, mat_id=7.0)

    pos, nrm, mat = mb.finalize(crease_deg=32.0)
    out: dict[str, np.ndarray] = {
        "pos": pos,
        "nrm": nrm,
        "mat": mat,
        "wheel_centers": wheel_centers,
        "wheel_radius": wheel_radii,
    }

    # Build 4 deep-dish widebody rally wheels (front slightly narrower than massive rear widebody tires)
    wheel_specs = [
        (12.6, 13.2, -1.0),  # w0: Front (-Y)
        (12.6, 13.2,  1.0),  # w1: Front (+Y)
        (13.8, 14.8, -1.0),  # w2: Rear (-Y)
        (13.8, 14.8,  1.0),  # w3: Rear (+Y)
    ]
    for k, (rad, wid, sgn) in enumerate(wheel_specs):
        wp, wn, wm = _build_rally_wheel(rad, wid, sgn)
        out[f"w{k}_pos"] = wp
        out[f"w{k}_nrm"] = wn
        out[f"w{k}_mat"] = wm

    return out


def is_agudo_bot_meta(meta: dict | None, fallback_name: str = "") -> bool:
    """Return True ONLY when a player slot is an Agudo bot (drives the exclusive widebody Fennec/Integrale).

    External neural bots (`ext:*`), scripted bots (`script:*`), and non-Agudo entries ALWAYS drive Octane.
    """
    if isinstance(meta, dict):
        bot_id = str(meta.get("bot_id") or "").strip().lower()
        if bot_id.startswith("ext:") or bot_id.startswith("script:"):
            return False
        if bot_id.startswith("ckpt:") or bot_id.startswith("custom:"):
            return True
        cat = str(meta.get("category") or "").strip().lower()
        if "agudo" in cat or cat == "custom":
            return True
        name = str(meta.get("name") or fallback_name or "").strip().lower()
        return "agudo" in name
    return "agudo" in str(fallback_name or "").strip().lower()
