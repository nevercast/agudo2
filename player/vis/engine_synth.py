"""Real-time cammed V8 / rally internal combustion engine synthesizer (pure NumPy).

Voiced directly against real cammed V8 idle/rev (2:50-3:14) and dyno-pull (4:12-4:24) Mel-spectrograms:
- Layer 1 (Dense Cross-Plane Combustion): 8-cylinder uneven firing order over a 720-degree 4-stroke cycle
  with authentic lumpy camshaft overlap at idle, stroke-rate band-limited combustion pressure variance
  (organic cycle-to-cycle IMEP irregularity without white-noise crackle), and slight exhaust-runner timing
  asymmetry that populates every half-order harmonic (eliminating sterile "tuba/synth" harmonic gaps).
- Layer 2 (Pulse-Synchronous Exhaust Gas Roar): Pink-sloped turbulent exhaust flow modulated smoothly by
  cylinder blowdown envelopes and shaped through broad, non-ringing (low-Q) exhaust formants (340 Hz chest,
  820 Hz mid-bark, 1950 Hz upper WOT rasp) with a clean 2-pole roll-off above ~3.8 kHz.
- Layer 3 (Asymmetric Manifold Saturation & 5-Speed Sequential Gearbox): Warm load-dependent saturation
  that glues harmonics and exhaust roar together, virtual 5-speed rally gearbox with crisp upshift spark
  cuts, subtle downshift rev-matching, and quiet hollow off-throttle coast-down.

Uses batched 32-sample exact Toeplitz biquads (~1.1 ms per 512-frame block on CPU, zero extra deps).
"""
from __future__ import annotations

import functools
import math

import numpy as np


# Batched 32-sample exact IIR block size (32x32 float32 matrix = 4 KB, fits in L1 cache)
_BLK = 32


@functools.lru_cache(maxsize=512)
def _design_biquad_coeffs(mode: str, q_fc: int, q_q: int, sr: int) -> tuple[float, float, float, float, float]:
    fc = max(12.0, min(float(sr) * 0.42, float(q_fc)))
    q = max(0.35, min(12.0, float(q_q) / 20.0))
    w0 = 2.0 * math.pi * fc / float(sr)
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = sw / (2.0 * q)
    a0 = 1.0 + alpha
    if mode == "lpf":
        b0 = (1.0 - cw) * 0.5 / a0
        b1 = (1.0 - cw) / a0
        b2 = b0
    elif mode == "hpf":
        b0 = (1.0 + cw) * 0.5 / a0
        b1 = -(1.0 + cw) / a0
        b2 = b0
    else:  # "bpf" (constant 0 dB peak gain)
        b0 = alpha / a0
        b1 = 0.0
        b2 = -alpha / a0
    a1 = (-2.0 * cw) / a0
    a2 = (1.0 - alpha) / a0
    return b0, b1, b2, a1, a2


@functools.lru_cache(maxsize=512)
def _compute_biquad_matrices(
    mode: str, q_fc: int, q_q: int, sr: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float, np.ndarray, np.ndarray]:
    b0, b1, b2, a1, a2 = _design_biquad_coeffs(mode, q_fc, q_q, sr)
    h = np.zeros(_BLK, dtype=np.float64)
    c1 = np.zeros(_BLK, dtype=np.float64)
    c2 = np.zeros(_BLK, dtype=np.float64)

    z1 = z2 = 0.0
    for n in range(_BLK):
        xn = 1.0 if n == 0 else 0.0
        yn = b0 * xn + z1
        h[n] = yn
        nz1 = b1 * xn - a1 * yn + z2
        nz2 = b2 * xn - a2 * yn
        z1, z2 = nz1, nz2

    z1, z2 = 1.0, 0.0
    for n in range(_BLK):
        yn = z1
        c1[n] = yn
        nz1 = -a1 * yn + z2
        nz2 = -a2 * yn
        z1, z2 = nz1, nz2
    d11, d21 = z1, z2

    z1, z2 = 0.0, 1.0
    for n in range(_BLK):
        yn = z1
        c2[n] = yn
        nz1 = -a1 * yn + z2
        nz2 = -a2 * yn
        z1, z2 = nz1, nz2
    d12, d22 = z1, z2

    H = np.zeros((_BLK, _BLK), dtype=np.float32)
    h32 = h.astype(np.float32)
    for k in range(_BLK):
        H[k:, k] = h32[: _BLK - k]

    # Single O(_BLK) recurrence (replaces 528-iteration nested loop; bit-identical)
    g1 = np.empty(_BLK, dtype=np.float32)
    g2 = np.empty(_BLK, dtype=np.float32)
    sz1 = b1 - a1 * b0
    sz2 = b2 - a2 * b0
    for k in range(_BLK):
        idx = _BLK - 1 - k
        g1[idx] = sz1
        g2[idx] = sz2
        yn = sz1
        sz1 = -a1 * yn + sz2
        sz2 = -a2 * yn

    return (
        np.ascontiguousarray(H.T),
        c1.astype(np.float32),
        c2.astype(np.float32),
        d11,
        d12,
        d21,
        d22,
        g1,
        g2,
    )


class _Biquad:
    """Exact sample-continuous 2nd-order IIR biquad (LPF / BPF / HPF) via batched 32-sample Toeplitz matmul."""

    __slots__ = ("mode", "z1", "z2", "_cache_key", "_HT", "_c1", "_c2", "_d11", "_d12", "_d21", "_d22", "_g1", "_g2")

    def __init__(self, mode: str = "lpf") -> None:
        self.mode = mode  # "lpf", "bpf", "hpf"
        self.z1: float = 0.0
        self.z2: float = 0.0
        self._cache_key: tuple[int, int, int] | None = None
        self._HT: np.ndarray | None = None
        self._c1: np.ndarray | None = None
        self._c2: np.ndarray | None = None
        self._d11 = self._d12 = self._d21 = self._d22 = 0.0
        self._g1: np.ndarray | None = None
        self._g2: np.ndarray | None = None

    def reset(self) -> None:
        self.z1 = 0.0
        self.z2 = 0.0

    def _design(self, fc: float, q: float, sr: int) -> tuple[float, float, float, float, float]:
        return _design_biquad_coeffs(self.mode, int(round(fc)), int(round(q * 20.0)), int(sr))

    def _get_matrices(self, fc: float, q: float, sr: int) -> None:
        # Quantize fc to ~3% steps (at least 8 Hz) and Q to 0.05 for fast shared LRU reuse with zero audible stepping
        step = max(8.0, fc * 0.03)
        q_fc = max(12, int(round(fc / step) * step))
        q_q = max(7, int(round(q * 20.0)))
        key = (q_fc, q_q, int(sr))
        if self._cache_key == key and self._HT is not None:
            return

        HT, c1, c2, d11, d12, d21, d22, g1, g2 = _compute_biquad_matrices(self.mode, q_fc, q_q, int(sr))
        self._cache_key = key
        self._HT = HT
        self._c1 = c1
        self._c2 = c2
        self._d11, self._d12, self._d21, self._d22 = d11, d12, d21, d22
        self._g1 = g1
        self._g2 = g2

    def process(self, x: np.ndarray, fc: float, q: float, sr: int) -> np.ndarray:
        n = x.shape[0]
        if n == 0:
            return x
        self._get_matrices(fc, q, sr)
        HT = self._HT
        c1 = self._c1
        c2 = self._c2
        g1 = self._g1
        g2 = self._g2
        d11, d12, d21, d22 = self._d11, self._d12, self._d21, self._d22

        n_full = n // _BLK
        rem = n - n_full * _BLK
        out = np.empty(n, dtype=np.float32)
        z1 = self.z1
        z2 = self.z2

        if n_full > 0:
            chunks = x[: n_full * _BLK].reshape(n_full, _BLK)
            y_loc = chunks @ HT
            dz1 = chunks @ g1
            dz2 = chunks @ g2
            s1 = np.empty(n_full, dtype=np.float32)
            s2 = np.empty(n_full, dtype=np.float32)
            for k in range(n_full):
                s1[k] = z1
                s2[k] = z2
                nz1 = float(dz1[k]) + d11 * z1 + d12 * z2
                nz2 = float(dz2[k]) + d21 * z1 + d22 * z2
                z1, z2 = nz1, nz2
            y_loc += s1[:, None] * c1[None, :] + s2[:, None] * c2[None, :]
            out[: n_full * _BLK] = y_loc.ravel()

        if rem > 0:
            b0, b1, b2, a1, a2 = self._design(
                float(self._cache_key[0]), self._cache_key[1] / 20.0, sr  # type: ignore[index]
            )
            tail = x[n_full * _BLK :]
            base = n_full * _BLK
            for i in range(rem):
                xn = float(tail[i])
                yn = b0 * xn + z1
                out[base + i] = yn
                nz1 = b1 * xn - a1 * yn + z2
                nz2 = b2 * xn - a2 * yn
                z1, z2 = nz1, nz2

        self.z1 = z1
        self.z2 = z2
        return out


class PhysicalEngineSynth:
    """Real-time cammed cross-plane V8 / rally 4-stroke internal combustion synthesizer."""

    # Cross-plane V8 firing angles with slight real-world unequal-length header arrival offsets (over 720 deg):
    # Populates dense half-order harmonics (0.5x, 1x, 1.5x, 2x, 2.5x, 3x, 3.5x, 4x...) like a real V8 dyno!
    _BANK_A_PHASES = np.array([0.0 / 720.0, 94.0 / 720.0, 267.0 / 720.0, 545.0 / 720.0], dtype=np.float64)
    _BANK_B_PHASES = np.array([183.0 / 720.0, 356.0 / 720.0, 454.0 / 720.0, 628.0 / 720.0], dtype=np.float64)

    # Lumpy cam-overlap per-cylinder variation at idle -> rich uneven cross-plane power balance under load
    _BANK_A_IDLE = np.array([1.45, 0.42, 1.32, 0.60], dtype=np.float32)
    _BANK_B_IDLE = np.array([0.52, 1.48, 0.46, 1.24], dtype=np.float32)
    _BANK_A_RUN = np.array([1.14, 0.86, 1.09, 0.91], dtype=np.float32)
    _BANK_B_RUN = np.array([0.89, 1.13, 0.85, 1.11], dtype=np.float32)

    # Wide-ratio 5-speed muscle/rally gearbox (uu/s) — long meaty pulls with real RPM drop between gears!
    _GEAR_UPSHIFT = (640.0, 1160.0, 1640.0, 2040.0, 9999.0)
    _GEAR_DOWNSHIFT = (0.0, 440.0, 880.0, 1340.0, 1740.0)
    _GEAR_SCALE = (1.00, 0.58, 0.41, 0.31, 0.25)

    def __init__(self, sr: int = 44100, seed: int = 4207) -> None:
        self.sr = int(sr)
        self.rng = np.random.default_rng(seed)

        # Mechanical engine state
        self.rpm: float = 860.0
        self.target_rpm: float = 860.0
        self.load: float = 0.0
        self.target_load: float = 0.0
        self.gear: int = 0
        self.shift_cut: float = 0.0      # weighty clutch/ignition cut on upshift (seconds)
        self.shift_blip: float = 0.0     # crisp rev-match blip on downshift (seconds)
        self.shift_cooldown: float = 0.0 # prevents unrealistic rapid-fire multi-shifts
        self.bog: float = 0.0            # heavy standing-start low-RPM torque lugging (0..1)
        self.overrun: float = 0.0        # off-throttle coast-down intensity (0..1)
        self.tire_gain: float = 0.0      # grounded turf/asphalt rolling bed (0..1)
        self.speed_norm: float = 0.0
        self.active: bool = False
        self.env_gain: float = 0.0
        self.target_gain: float = 0.0

        # Continuous phase & bus-compressor envelope state (smoothly ramped across every block!)
        self.cycle_phase: float = 0.0    # 720-degree 4-stroke cycle phase [0, 1)
        self._lope_phase: float = 0.0    # ~3.7 Hz organic cam-hunt LFO phase [0, 1)
        self._prev_thr: float = 0.0
        self._comp_env: float = 0.0      # smooth RMS bus compressor detector
        self._prev_rpm: float = 860.0
        self._prev_comp_gain: float = 1.0
        self._prev_cut_scale: float = 1.0

        # Stroke-rate band-limited combustion irregularity filters (organic IMEP jitter, ZERO fizz!)
        self._lp_imep_a = _Biquad("lpf")
        self._lp_imep_b = _Biquad("lpf")

        # Pulse-synchronous turbulent exhaust gas roar (pink-sloped & broad low-Q formants — ZERO tin-can!)
        self._lp_roar_hi = _Biquad("lpf")
        self._lp_roar_lo = _Biquad("lpf")
        self._bpf_chest = _Biquad("bpf")     # ~340 Hz exhaust collector chest
        self._bpf_midbark = _Biquad("bpf")   # ~820 Hz ferocious mid-range dyno roar
        self._bpf_rasp = _Biquad("bpf")      # ~1950 Hz aggressive WOT upper exhaust rasp

        # Final exhaust body & cleanup filters
        self._hp_dc = _Biquad("hpf")         # 28 Hz pre-saturation DC cleaner
        self._hp_out = _Biquad("hpf")        # 20 Hz post-saturation DC blocker (removes quadratic bias)
        self._lp_body = _Biquad("lpf")       # load-tracking combustion harmonic body filter
        self._lp_master = _Biquad("lpf")     # smooth 3.8-4.5 kHz ceiling (keeps >4 kHz clean)
        self._lp_tire = _Biquad("lpf")

    def set_sample_rate(self, sr: int) -> None:
        sr = int(sr)
        if sr <= 0 or sr == self.sr:
            return
        self.sr = sr
        self._reset_filters()

    def _reset_filters(self) -> None:
        for flt in (
            self._lp_imep_a,
            self._lp_imep_b,
            self._lp_roar_hi,
            self._lp_roar_lo,
            self._bpf_chest,
            self._bpf_midbark,
            self._bpf_rasp,
            self._hp_dc,
            self._hp_out,
            self._lp_body,
            self._lp_master,
            self._lp_tire,
        ):
            flt.reset()

    def reset_silent(self) -> None:
        self.env_gain = 0.0
        self.target_gain = 0.0
        self.active = False
        self.rpm = 860.0
        self.target_rpm = 860.0
        self.load = 0.0
        self.target_load = 0.0
        self.gear = 0
        self.shift_cut = 0.0
        self.shift_blip = 0.0
        self.shift_cooldown = 0.0
        self.bog = 0.0
        self.overrun = 0.0
        self.tire_gain = 0.0
        self._prev_thr = 0.0
        self._comp_env = 0.0
        self._prev_rpm = 860.0
        self._prev_comp_gain = 1.0
        self._prev_cut_scale = 1.0
        self._reset_filters()

    def silence(self) -> None:
        self.target_gain = 0.0
        self.active = False

    def update(self, eng: dict | None) -> None:
        """Update virtual 5-speed gearbox, RPM inertia, throttle load, overrun coast-down, and tire roll."""
        if eng is None:
            self.silence()
            return

        speed = max(0.0, float(eng.get("speed", 0.0)))
        v_fwd = abs(float(eng.get("v_fwd", 0.0)))
        on_ground = bool(eng.get("on_ground", True))
        boosting = bool(eng.get("boosting", False))
        dt = max(0.001, min(0.1, float(eng.get("dt", 1.0 / 60.0))))

        raw_thr = eng.get("throttle", None)
        if raw_thr is None:
            thr = min(1.0, speed / 1200.0) if on_ground else (0.18 + 0.35 * min(1.0, speed / 2300.0))
        else:
            thr = min(1.0, abs(float(raw_thr)))

        # Wide-ratio 5-speed gearbox with realistic shift dwell & heavy mechanical engagement
        drive_spd = max(v_fwd, speed * 0.85)
        if self.shift_cooldown > 0.0:
            self.shift_cooldown = max(0.0, self.shift_cooldown - dt)
        if on_ground and self.shift_cooldown <= 0.0:
            if self.gear < 4 and drive_spd > self._GEAR_UPSHIFT[self.gear] and thr > 0.25:
                self.gear += 1
                self.shift_cut = 0.125       # weighty 125 ms clutch + spark cut
                self.shift_cooldown = 0.32   # car has mass — never machine-gun shifts
                # Real mechanical RPM drop as next taller gear engages
                self.rpm = max(1450.0, self.rpm * 0.72)
            elif self.gear > 0 and drive_spd < self._GEAR_DOWNSHIFT[self.gear]:
                self.gear -= 1
                self.shift_cooldown = 0.22
                if speed > 360.0:
                    self.shift_blip = 0.085  # crisp sequential downshift rev-match blip

        if self.shift_cut > 0.0:
            self.shift_cut = max(0.0, self.shift_cut - dt)
        if self.shift_blip > 0.0:
            self.shift_blip = max(0.0, self.shift_blip - dt)

        # Target RPM (840 lumpy cam idle .. 5200 deep muscular redline)
        # From 0 speed in 1st gear, tires hook up and engine lugs/bogs from low RPM instead of spiking instantly!
        g_scale = self._GEAR_SCALE[self.gear]
        if on_ground:
            wheel_rpm = 840.0 + drive_spd * 6.2 * g_scale
            # Minimal clutch slip near 0 speed so standing launch genuinely bogs under vehicle mass
            launch_frac = min(1.0, drive_spd / 450.0)
            slip_rev = thr * (260.0 * launch_frac if self.gear == 0 else 210.0)
            blip_rev = 460.0 if self.shift_blip > 0.0 else 0.0
            target_rpm = wheel_rpm + slip_rev + blip_rev + (340.0 if boosting else 0.0)
        else:
            # Free-revving (airborne / neutral blip) responds snappily without vehicle ground inertia
            target_rpm = 1220.0 + thr * 2350.0 + (speed / 2300.0) * 760.0 + (360.0 if boosting else 0.0)

        self.target_rpm = max(820.0, min(5200.0, target_rpm))

        # Heavy drivetrain momentum when wheels are hooked up on the ground; snappy when free-revving!
        if on_ground:
            if self.shift_blip > 0.0:
                tau = 0.070  # crisp unloaded downshift rev-match blip
            elif self.target_rpm > self.rpm:
                # Extra launch-bog weight below 2200 RPM in 1st gear as heavy car accelerates from 0
                tau = 0.34 if (self.gear == 0 and drive_spd < 420.0) else 0.23
            else:
                tau = 0.28  # weighted engine braking inertia
        else:
            tau = 0.088 if self.target_rpm > self.rpm else 0.24
        alpha = 1.0 - math.exp(-dt / tau)
        self.rpm += (self.target_rpm - self.rpm) * alpha

        # Standing-start bog detection: heavy throttle at low RPM while hooked up on the ground
        bog_tgt = 0.0
        if on_ground and thr > 0.35 and self.rpm < 2450.0 and drive_spd < 650.0:
            bog_tgt = thr * max(0.0, min(1.0, (2450.0 - self.rpm) / 1450.0))
        self.bog += (bog_tgt - self.bog) * (1.0 - math.exp(-dt / 0.065))

        # Engine load (WOT = full bark; heavy bog = max combustion pressure at low RPM; lifted = coast-down)
        raw_load = (thr * (0.96 if on_ground else 0.52)) + (0.24 if boosting else 0.0)
        if self.shift_blip > 0.0:
            raw_load = max(raw_load, 0.58)
        if self.shift_cut > 0.0:
            raw_load *= 0.06
        self.target_load = max(0.0, min(1.0, raw_load))
        self.load += (self.target_load - self.load) * (1.0 - math.exp(-dt / 0.055))

        # Off-throttle overrun coast-down when lifting above 1800 RPM
        lifted = (self._prev_thr > 0.40 and thr < 0.20) or (thr < 0.16 and self.rpm > 1800.0)
        overrun_tgt = min(1.0, max(0.0, (self.rpm - 1650.0) / 2400.0)) if lifted else 0.0
        self.overrun += (overrun_tgt - self.overrun) * (1.0 - math.exp(-dt / 0.10))
        self._prev_thr = thr

        # Grounded tire/turf rolling rumble
        self.speed_norm = min(1.0, speed / 2300.0)
        tire_tgt = (self.speed_norm ** 1.15) if on_ground else 0.0
        self.tire_gain += (tire_tgt - self.tire_gain) * (1.0 - math.exp(-dt / 0.08))

        # Perceptual loudness curve (Fletcher-Munson compensation!):
        # Idle energy lives mostly at 55-280 Hz (lower ear sensitivity), while WOT shifts into 500-2200 Hz
        # (peak ear sensitivity). Keeping raw amplitude higher at idle and tamer at high-RPM WOT keeps
        # perceived loudness (dBA) within a tight, comfortable ~5-6 dB range — audible idle, gentle peaks!
        rpm_norm = max(0.0, min(1.0, (self.rpm - 820.0) / 4380.0))
        idle_w = max(0.0, 1.0 - rpm_norm * 3.0)
        coast_duck = 1.0 - 0.12 * self.overrun * (1.0 - self.load)
        run_g = 0.56 - 0.14 * rpm_norm + 0.05 * self.load
        base_g = (1.18 * idle_w + run_g * (1.0 - idle_w)) * coast_duck
        self.target_gain = base_g * (0.64 if boosting else 1.0)
        self.active = True

    def snapshot_params(self) -> tuple[float, float, float, float, float, float, float, float, int]:
        """Lightweight immutable snapshot of control parameters for lock-free DSP rendering."""
        return (
            self.target_gain,
            self.rpm,
            self.load,
            self.bog,
            self.shift_cut,
            self.overrun,
            self.tire_gain,
            self.speed_norm,
            self.sr,
        )

    def render(
        self,
        mix: np.ndarray,
        n_frames: int,
        cat_gain: float,
        params: tuple[float, float, float, float, float, float, float, float, int] | None = None,
    ) -> None:
        """Synthesize `n_frames` of stereo dyno-matched cammed V8 engine audio into `mix`."""
        if params is not None:
            target_gain, rpm, load, bog, shift_cut, overrun, tire_gain, speed_norm, sr = params
        else:
            target_gain = self.target_gain
            rpm = self.rpm
            load = self.load
            bog = self.bog
            shift_cut = self.shift_cut
            overrun = self.overrun
            tire_gain = self.tire_gain
            speed_norm = self.speed_norm
            sr = self.sr

        if self.env_gain < 1e-5 and target_gain < 1e-5:
            self.env_gain = 0.0
            return
        if cat_gain < 1e-5:
            f_cyc = rpm / 120.0
            self.cycle_phase = (self.cycle_phase + f_cyc * (n_frames / float(sr))) % 1.0
            return

        block_dt = n_frames / float(sr)
        tau_g = 0.038 if target_gain > self.env_gain else 0.078
        next_gain = self.env_gain + (target_gain - self.env_gain) * (1.0 - math.exp(-block_dt / tau_g))
        if target_gain == 0.0 and next_gain < 1e-4:
            next_gain = 0.0

        rpm_norm = max(0.0, min(1.0, (rpm - 820.0) / 4380.0))
        idle_w_render = max(0.0, 1.0 - rpm_norm * 3.0)
        idle_lope = max(0.0, min(1.0, (1850.0 - rpm) / 1000.0)) * (1.0 - 0.65 * load)
        cut_target = 0.16 if shift_cut > 0.0 else 1.0
        cut_env = np.linspace(self._prev_cut_scale, cut_target, n_frames, endpoint=False, dtype=np.float32)
        self._prev_cut_scale = cut_target

        # 1. Slow 3.7 Hz organic cam-hunt LFO (matches the exact 3.7 Hz idle lope cadence in reference!)
        t_arr = np.arange(n_frames, dtype=np.float64) / float(sr)
        lope_ph = (self._lope_phase + t_arr * 3.7) % 1.0
        self._lope_phase = float((self._lope_phase + block_dt * 3.7) % 1.0)
        lope_wave = np.sin(2.0 * math.pi * lope_ph) + 0.35 * np.sin(4.0 * math.pi * lope_ph + 0.9)

        # Continuous per-sample RPM ramp + smooth 3.7 Hz cam-hunt wander (ZERO 46 ms frequency stair-stepping!)
        rpm_arr = np.linspace(self._prev_rpm, rpm, n_frames, endpoint=False, dtype=np.float64)
        self._prev_rpm = float(rpm)
        eff_rpm_arr = rpm_arr + (idle_lope * 36.0) * lope_wave
        f_cyc_arr = np.maximum(5.5, eff_rpm_arr / 120.0)   # ~7..43 Hz
        f_fire = float(f_cyc_arr[-1]) * 8.0                # ~56..347 Hz primary V8 firing rate

        # Stroke-rate organic combustion pressure irregularity (band-limited strictly below 1.2*f_fire ->
        # gives authentic fuzzy cycle-to-cycle roughness & lumpy idle chug with ZERO chip-bag fizz!)
        raw_ja = self.rng.standard_normal(n_frames).astype(np.float32)
        raw_jb = self.rng.standard_normal(n_frames).astype(np.float32)
        imep_fc = max(35.0, min(320.0, f_fire * 1.15))
        imep_a = self._lp_imep_a.process(raw_ja, imep_fc, 0.70, sr)
        imep_b = self._lp_imep_b.process(raw_jb, imep_fc, 0.70, sr)
        # Normalize LP noise std (~sqrt(2*fc/sr)) back to ~O(1) so jitter stays uniform across all RPMs
        norm_j = np.float32(1.0 / max(0.03, math.sqrt(2.0 * imep_fc / float(sr))))
        imep_a = np.clip(imep_a * norm_j, -1.8, 1.8)
        imep_b = np.clip(imep_b * norm_j, -1.8, 1.8)

        # Continuous phase integral (sample-exact continuity across 512/1024/2048-frame block boundaries!)
        jitter_depth = 0.0055 * idle_lope + 0.0018 * (0.3 + 0.7 * load)
        dph = np.cumsum(f_cyc_arr) / float(sr)
        ph = (self.cycle_phase + dph - f_cyc_arr[0] / float(sr) + imep_a.astype(np.float64) * jitter_depth) % 1.0
        self.cycle_phase = float((self.cycle_phase + dph[-1]) % 1.0)

        # 2. Layer 1: Dense asymmetric exhaust-valve blowdown pulses across all 8 uneven cylinders
        #    Crisper blowdown edge + cycle-to-cycle IMEP variance populates dense half-order harmonics!
        w_rise = 0.016 - 0.006 * load - 0.002 * rpm_norm
        w_fall = 0.048 - 0.016 * load - 0.006 * rpm_norm
        inv_rise = 1.0 / max(0.006, w_rise)
        inv_fall = 1.0 / max(0.018, w_fall)

        amps_a = self._BANK_A_IDLE * np.float32(idle_lope) + self._BANK_A_RUN * np.float32(1.0 - idle_lope)
        amps_b = self._BANK_B_IDLE * np.float32(idle_lope) + self._BANK_B_RUN * np.float32(1.0 - idle_lope)

        da = (ph[:, None] - self._BANK_A_PHASES[None, :] + 0.5) % 1.0 - 0.5
        ua = np.where(da < 0.0, (-da) * inv_rise, da * inv_fall)
        pa = np.maximum(0.0, 1.0 - ua).astype(np.float32)
        pulse_a = (pa * (np.float32(0.45) + np.float32(0.55) * pa)) @ amps_a

        db = (ph[:, None] - self._BANK_B_PHASES[None, :] + 0.5) % 1.0 - 0.5
        ub = np.where(db < 0.0, (-db) * inv_rise, db * inv_fall)
        pb = np.maximum(0.0, 1.0 - ub).astype(np.float32)
        pulse_b = (pb * (np.float32(0.45) + np.float32(0.55) * pb)) @ amps_b

        # Apply stroke-rate IMEP amplitude variance + 3.7 Hz cam-hunt surge + heavy launch-bog lugging!
        var_depth = np.float32(0.36 * idle_lope + 0.24 * bog + 0.15 * (0.4 + 0.6 * load))
        lope_amp = (1.0 + 0.28 * idle_lope * lope_wave).astype(np.float32)
        bank_a = pulse_a * np.maximum(np.float32(0.25), np.float32(1.0) + var_depth * imep_a) * lope_amp * cut_env
        bank_b = pulse_b * np.maximum(np.float32(0.25), np.float32(1.0) + var_depth * imep_b) * lope_amp * cut_env

        # Firing pressure envelope (0..~2) drives the pulse-synchronous exhaust roar!
        fire_env = bank_a + bank_b

        # Clean DC removal on harmonic combustion core
        comb_raw = self._hp_dc.process(np.float32(0.55) * fire_env, 28.0, 0.707, sr)
        # Load-dependent harmonic warmth: warm 320 Hz cam-lope punch at idle; deeper chug during launch bog
        body_cut = max(230.0, 320.0 + 680.0 * (load ** 0.75) + 400.0 * rpm_norm - 260.0 * bog)
        comb_body = self._lp_body.process(comb_raw, body_cut, 0.75, sr)

        # 3. Layer 2: Pulse-synchronous exhaust gas texture + harmonic exhaust bark
        #    Key insight from Dyno Mel-spectrogram (4:12-4:24): the 600 Hz - 2.5 kHz roar in a real V8 is
        #    predominantly dense, heavily saturated *combustion harmonics* with subtle pulsed gas turbulence
        #    glued underneath — NOT a loud steady noise/wind layer!
        n1 = self.rng.standard_normal(n_frames).astype(np.float32)
        n2 = self.rng.standard_normal(n_frames).astype(np.float32)
        roar_hi = self._lp_roar_hi.process(n1, 2100.0 + 900.0 * load, 0.65, sr)
        roar_lo = self._lp_roar_lo.process(n2, 460.0 + 340.0 * load, 0.65, sr)

        # Strictly pulse-gated at idle (zero steady hiss between cam thumps!), smoothly denser at high RPM
        env_mod = np.float32(0.02 + 0.14 * rpm_norm * load) + np.float32(0.78) * np.minimum(fire_env, np.float32(2.4))
        gas_stream = (roar_lo * np.float32(0.78) + roar_hi * np.float32(0.28)) * env_mod

        # Harmonic-rich asymmetric blowdown saturator feeds genuine striated engine harmonics into 500-2500 Hz!
        bark_drive = np.float32(2.2 + 3.2 * load + 1.2 * rpm_norm)
        comb_bark = np.tanh(
            comb_raw * bark_drive + np.float32(0.38) * (comb_raw * comb_raw) * bark_drive
        ).astype(np.float32, copy=False)

        # Broad low-Q exhaust acoustic bands (Q ~ 0.9-1.15 -> warm acoustic body, zero tin-can ring!)
        # Driven primarily by saturated combustion harmonics + subtle cohesive exhaust turbulence!
        chest = self._bpf_chest.process(comb_bark * np.float32(0.92) + gas_stream * np.float32(0.42), 340.0, 1.15, sr)
        midbark = self._bpf_midbark.process(
            comb_bark * np.float32(0.95) + gas_stream * np.float32(0.32), 820.0 + 240.0 * rpm_norm, 0.95, sr
        )
        rasp = self._bpf_rasp.process(
            comb_bark * np.float32(0.88) + gas_stream * np.float32(0.24), 1700.0 + 450.0 * rpm_norm, 0.85, sr
        )

        # Blend exhaust bands dynamically by RPM, throttle load, and launch bog
        # Give idle extra warm 340 Hz exhaust-box chest so lumpy idle reads clearly at comfortable volume!
        w_chest = np.float32(0.72 * idle_w_render + (0.28 + 0.72 * max(load, rpm_norm * 0.60)) * (1.0 - idle_w_render) + 0.28 * bog)
        w_mid = np.float32((0.26 * idle_w_render + (0.08 + 0.74 * load * (0.28 + 0.72 * rpm_norm) + 0.12 * rpm_norm) * (1.0 - idle_w_render)) * (1.0 - 0.38 * bog))
        # Keep crisp rev-match bark on downshifts, hold back rasp while bogging/coasting, tame harsh peaks
        rasp_load = load * (1.0 - 0.55 * bog)
        w_rasp = np.float32(0.035 + 0.48 * (rasp_load ** 1.15) * (0.20 + 0.80 * (rpm_norm ** 0.85)))
        if overrun > 0.15 and load < 0.25:
            coast = np.float32(1.0 - 0.45 * overrun)
            w_mid *= coast
            w_rasp *= np.float32(0.24)

        pre_sat = (
            comb_body * np.float32(1.15 + 0.35 * idle_lope + 0.35 * bog)
            + chest * w_chest
            + midbark * w_mid
            + rasp * w_rasp
        )

        # 4. Layer 3: Asymmetric manifold saturation glues combustion harmonics & exhaust flow into one engine!
        drive = np.float32(1.25 + 0.75 * load + 0.18 * rpm_norm)
        d = pre_sat * drive
        core = np.tanh(d + np.float32(0.14 * (0.30 + load)) * d * d).astype(np.float32, copy=False)

        # Clean smooth upper ceiling (keeps >3.5 kHz smooth & non-fatiguing) + 20 Hz post-sat DC blocker
        ceil_hz = 1450.0 + 1650.0 * load + 750.0 * rpm_norm
        core = self._lp_master.process(core, ceil_hz, 0.68, sr)
        core = self._hp_out.process(core, 20.0, 0.707, sr)

        # Subtle grounded turf/tire rolling bed (strictly sub-180 Hz, only when wheels touch ground)
        if tire_gain > 0.02:
            tire_raw = self.rng.standard_normal(n_frames).astype(np.float32)
            tire = self._lp_tire.process(tire_raw, 110.0 + 70.0 * speed_norm, 0.70, sr)
            core = core + tire * np.float32(0.12 * tire_gain)

        # Smooth per-sample-ramped RMS bus compressor (ZERO block-boundary gain stepping & no extra clipping!)
        blk_rms = float(np.sqrt(np.mean(core * core))) + 1e-6
        tau_c = 0.025 if blk_rms > self._comp_env else 0.160
        self._comp_env += (blk_rms - self._comp_env) * (1.0 - math.exp(-block_dt / tau_c))
        comp_thresh = 0.30
        if self._comp_env > comp_thresh:
            # 3:1 smooth compression above threshold without flat-top waveform squashing
            comp_gain = (comp_thresh / self._comp_env) ** 0.67
        else:
            comp_gain = 1.0
        comp_env = np.linspace(self._prev_comp_gain, comp_gain, n_frames, endpoint=False, dtype=np.float32)
        self._prev_comp_gain = float(comp_gain)
        core = core * (comp_env * np.float32(0.92))

        # Natural subtle stereo header width (left vs right bank firing rhythm, gently scaled)
        bank_diff = np.float32(0.04 * (0.35 + 0.65 * load)) * (bank_a - bank_b) * comp_env

        # Smooth block gain envelope + category volume (generous headroom so close-up engine + boost never clip!)
        g_env = np.linspace(self.env_gain, next_gain, n_frames, endpoint=False, dtype=np.float32) * np.float32(
            0.76 * cat_gain
        )
        mix[:, 0] += (core + bank_diff) * g_env
        mix[:, 1] += (core - bank_diff) * g_env
        self.env_gain = next_gain
