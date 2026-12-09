"""Procedural vehicle foley, physics, bump, engine, and boost sound stems.

Pure-NumPy 44.1 kHz studio synthesis built on `player.vis.sound_synth.dsp`.
Tuned for the dark-cyber *Agudo Obsidian* aesthetic: punchy low-end, crisp
tactile transients, warm harmonic saturation, zero harsh screeching, and
sample-accurate seamless loops.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import dsp

SR = dsp.SR


# --------------------------------------------------------------------------- #
# DSP Helpers (Zero-Phase Swept Filters, Perspectives, Loop Alignment)        #
# --------------------------------------------------------------------------- #
def _norm_rms(x: np.ndarray, target_rms: float = 1.0) -> np.ndarray:
    """Scale signal to a predictable RMS so filtered noise layers mix reliably."""
    arr = np.asarray(x, dtype=np.float64)
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms < 1e-9:
        return np.zeros_like(arr)
    return arr * (float(target_rms) / rms)


def _swept_bandpass(
    x: np.ndarray,
    fc_curve: np.ndarray,
    bw_ratio: float = 0.65,
    n_bands: int = 8,
    order: float = 2.0,
) -> np.ndarray:
    """Smooth, constant-energy time-varying bandpass via zero-phase FFT filterbank."""
    fc = np.asarray(fc_curve, dtype=np.float64)
    f_min = max(30.0, float(np.min(fc)))
    f_max = max(f_min * 1.05, float(np.max(fc)))
    grid = np.geomspace(f_min, f_max, n_bands)
    half_span = max(0.25, float(bw_ratio))
    bands = np.empty((n_bands, len(x)), dtype=np.float64)
    for k, center in enumerate(grid):
        f_lo = max(20.0, center / (1.0 + half_span))
        f_hi = min(0.45 * SR, center * (1.0 + half_span))
        bands[k] = _norm_rms(dsp.bandpass(x, f_lo, f_hi, order=order), target_rms=0.35)

    log_min = math.log(f_min)
    log_span = max(math.log(f_max) - log_min, 1e-6)
    pos = np.clip((np.log(np.maximum(fc, f_min)) - log_min) / log_span, 0.0, 1.0) * (n_bands - 1)
    idx0 = np.minimum(np.floor(pos).astype(np.int64), n_bands - 2)
    frac = pos - idx0
    n_idx = np.arange(len(x))
    return (1.0 - frac) * bands[idx0, n_idx] + frac * bands[idx0 + 1, n_idx]


def _shifted(sig: np.ndarray, delay_sec: float) -> np.ndarray:
    """Delay a 1D signal by delay_sec with zero-padding (truncates tail to original length)."""
    d = int(round(delay_sec * SR))
    if d <= 0:
        return sig.copy()
    if d >= len(sig):
        return np.zeros_like(sig)
    out = np.zeros_like(sig)
    out[d:] = sig[:-d]
    return out


def _other_perspective(
    x: np.ndarray,
    *,
    lp_hz: float = 4400.0,
    rt60: float = 0.80,
    wet: float = 0.25,
    seed: int = 301,
) -> np.ndarray:
    """Darker, slightly more stadium-reverberant distance perspective for opponent cars."""
    y = dsp.lowpass(x, lp_hz, order=1.8)
    y = dsp.stadium_reverb(y, rt60=rt60, wet=wet, predelay_ms=13.5, damping_hz=2800.0, seed=seed)
    return y


def _align_loop_zero_crossing(x: np.ndarray) -> np.ndarray:
    """Circularly rotate a seamless loop so sample 0 sits on a quiet, minimal-slope seam."""
    y = np.asarray(x, dtype=np.float64)
    y = y - float(np.mean(y))
    prev = np.roll(y, 1)
    cost = np.abs(y) * 1.4 + np.abs(y - prev) * 2.5
    best = int(np.argmin(cost))
    return np.roll(y, -best)


def _finish_oneshot(x: np.ndarray, fade_in_ms: float = 1.5, fade_out_ms: float = 24.0) -> np.ndarray:
    """Remove DC before fading so post-normalization head/tail sit cleanly at 0.0."""
    y = np.asarray(x, dtype=np.float64)
    y = y - float(np.mean(y))
    return dsp.fade_io(y, fade_in_ms=fade_in_ms, fade_out_ms=fade_out_ms)


def _snap_loop_freq(target_hz: float, dur_sec: float) -> float:
    """Snap frequency to an exact integer number of cycles over dur_sec."""
    cycles = max(1, int(round(target_hz * dur_sec)))
    return float(cycles) / float(dur_sec)


# --------------------------------------------------------------------------- #
# 1. Jump (Local & Other)                                                     #
# --------------------------------------------------------------------------- #
def _synth_jump(variant: int, is_other: bool) -> np.ndarray:
    seed = 1100 + variant * 31 + (500 if is_other else 0)
    rng = np.random.default_rng(seed)
    dur = 0.28 + float(rng.uniform(-0.01, 0.015))
    t = dsp.time_axis(dur)
    n = len(t)
    pitch = 1.0 + float(rng.uniform(-0.035, 0.035))

    # Layer 1: crisp pneumatic hydraulic pop transient
    pop_f0 = 265.0 * pitch
    pop_f1 = 92.0 * pitch
    pop_env = dsp.attack_decay(t, 0.0018, 0.015)
    pop = dsp.exp_sweep(pop_f0, pop_f1, t) * pop_env * 0.72

    # Layer 2: rapid upward air-spring sweep (160 -> 500 Hz)
    t_sw = np.minimum(t, 0.165)
    u = t_sw / 0.165
    f_sw = (160.0 * pitch) * ((500.0 / 160.0) ** (u ** 0.85))
    sw_env = dsp.attack_decay(t, 0.005, 0.064)
    spring = (
        0.75 * dsp.sine(f_sw, t)
        + 0.24 * dsp.sine(f_sw * 2.0, t)
        + 0.14 * dsp.triangle(f_sw, t, harmonics=5)
    ) * sw_env * 0.78

    # Layer 3: tactile mechanical hydraulic release click
    click_modes = dsp.modal_bank(
        t,
        freqs=[1480.0 * pitch, 2420.0 * pitch, 3720.0 * pitch],
        taus=[0.007, 0.006, 0.0045],
        amps=[0.38, 0.28, 0.16],
        rng=rng,
        pitch_jitter=0.04,
    )
    click_air = _norm_rms(dsp.bandpass(dsp.pink_noise(n, rng), 1800.0, 5200.0, order=2.0), 0.35)
    click_air *= dsp.exp_decay(t, 0.009) * 0.55

    # Layer 4: compressed pneumatic air puff rising with the spring
    air_fc = 850.0 * ((2650.0 / 850.0) ** np.clip(t / 0.13, 0.0, 1.0))
    air_puff = _swept_bandpass(dsp.pink_noise(n, rng), air_fc, bw_ratio=0.75, n_bands=6)
    air_puff *= dsp.attack_decay(t, 0.006, 0.046) * 0.62

    sig = pop + spring + click_modes + click_air + air_puff
    sig = dsp.highpass(sig, 45.0, order=2.0)
    sig = dsp.soft_clip(sig, drive=1.28)
    if is_other:
        sig = _other_perspective(sig, lp_hz=4300.0, rt60=0.75, wet=0.25, seed=seed + 7)
    else:
        sig = dsp.stadium_reverb(sig, rt60=0.55, wet=0.08, predelay_ms=9.0, damping_hz=3600.0, seed=seed + 7)
    return _finish_oneshot(sig, fade_in_ms=1.2, fade_out_ms=22.0)


# --------------------------------------------------------------------------- #
# 2. Double Jump (Local & Other)                                              #
# --------------------------------------------------------------------------- #
def _synth_doublejump(variant: int, is_other: bool) -> np.ndarray:
    seed = 1200 + variant * 37 + (500 if is_other else 0)
    rng = np.random.default_rng(seed)
    dur = 0.28 + float(rng.uniform(-0.01, 0.015))
    t = dsp.time_axis(dur)
    n = len(t)
    pitch = 1.0 + float(rng.uniform(-0.035, 0.035))

    # Layer 1: tighter second-stage thruster pop
    pop = dsp.exp_sweep(355.0 * pitch, 138.0 * pitch, t) * dsp.attack_decay(t, 0.0015, 0.011) * 0.68

    # Layer 2: brighter upward thruster sweep (240 -> 740 Hz)
    u = np.clip(t / 0.145, 0.0, 1.0)
    f_sw = (240.0 * pitch) * ((740.0 / 240.0) ** (u ** 0.80))
    sw_env = dsp.attack_decay(t, 0.004, 0.055)
    thruster = (
        0.74 * dsp.sine(f_sw, t)
        + 0.20 * dsp.sine(f_sw * 1.5, t)
        + 0.18 * dsp.sine(f_sw * 2.0, t)
    ) * sw_env * 0.78

    # Layer 3: airy jet puff (opening bright compressed-gas burst)
    jet_fc = 1150.0 * ((3600.0 / 1150.0) ** np.clip(t / 0.09, 0.0, 1.0)) * np.exp(-np.maximum(t - 0.09, 0.0) / 0.16)
    jet_fc = np.maximum(jet_fc, 950.0)
    jet_raw = 0.7 * dsp.pink_noise(n, rng) + 0.3 * dsp.lowpass(dsp.white_noise(n, rng), 6500.0)
    jet_puff = _swept_bandpass(jet_raw, jet_fc, bw_ratio=0.80, n_bands=7)
    jet_puff *= dsp.attack_decay(t, 0.004, 0.054) * 0.72

    # Layer 4: crisp second-stage valve click
    valve = dsp.modal_bank(
        t,
        freqs=[2150.0 * pitch, 3480.0 * pitch, 5050.0 * pitch],
        taus=[0.006, 0.005, 0.0035],
        amps=[0.28, 0.22, 0.12],
        rng=rng,
        pitch_jitter=0.04,
    )

    sig = pop + thruster + jet_puff + valve
    sig = dsp.highpass(sig, 55.0, order=2.0)
    sig = dsp.lowpass(sig, 8500.0, order=1.8)
    sig = dsp.soft_clip(sig, drive=1.22)
    if is_other:
        sig = _other_perspective(sig, lp_hz=4800.0, rt60=0.78, wet=0.26, seed=seed + 11)
    else:
        sig = dsp.stadium_reverb(sig, rt60=0.58, wet=0.09, predelay_ms=9.5, damping_hz=4000.0, seed=seed + 11)
    return _finish_oneshot(sig, fade_in_ms=1.2, fade_out_ms=22.0)


# --------------------------------------------------------------------------- #
# 3. Dodge / Directional Flip Whoosh (Local & Other)                          #
# --------------------------------------------------------------------------- #
def _synth_dodge(variant: int, is_other: bool) -> np.ndarray:
    seed = 1300 + variant * 41 + (500 if is_other else 0)
    rng = np.random.default_rng(seed)
    dur = 0.36 + float(rng.uniform(-0.015, 0.018))
    t = dsp.time_axis(dur)
    n = len(t)
    pitch = 1.0 + float(rng.uniform(-0.04, 0.04))

    # Layer 1: snappy initial kinetic punch
    punch_sub = dsp.exp_sweep(180.0 * pitch, 56.0 * pitch, t) * dsp.attack_decay(t, 0.002, 0.024) * 0.75
    punch_snap = _norm_rms(dsp.bandpass(dsp.pink_noise(n, rng), 950.0, 3600.0, order=2.0), 0.35)
    punch_snap *= dsp.exp_decay(t, 0.012) * 0.65

    # Layer 2: sweeping mid-low turbine swipe (Doppler parabolic pitch arc)
    u = np.clip(t / 0.27, 0.0, 1.0)
    arc = np.sin(math.pi * (u ** 0.72))
    f_turb = (122.0 + 225.0 * arc) * pitch
    turb_core = (
        0.58 * dsp.saw_bandlimited(f_turb, t, harmonics=9, rolloff=1.10)
        + 0.42 * dsp.sine(f_turb, t)
    )
    turb_core = dsp.lowpass(turb_core, 1700.0, order=2.0)
    turb_env = dsp.attack_decay(t, 0.036, 0.072)
    turbine = turb_core * turb_env * 0.54

    # Layer 3: crisp directional air-cut burst (whipping bandpass whoosh)
    air_fc = 420.0 + 2100.0 * (np.sin(math.pi * np.clip(t / 0.24, 0.0, 1.0)) ** 1.25)
    air_raw = 0.75 * dsp.pink_noise(n, rng) + 0.25 * dsp.brown_noise(n, rng)
    air_cut = _swept_bandpass(air_raw, air_fc, bw_ratio=0.72, n_bands=8)
    air_cut *= dsp.attack_decay(t, 0.035, 0.078) * 0.92

    # Layer 4: subtle chassis rotational metallic resonance
    chassis = dsp.modal_bank(
        t,
        freqs=[390.0 * pitch, 650.0 * pitch, 1120.0 * pitch],
        taus=[0.042, 0.030, 0.018],
        amps=[0.18, 0.12, 0.08],
        rng=rng,
        pitch_jitter=0.03,
    )

    sig = punch_sub + punch_snap + turbine + air_cut + chassis
    sig = dsp.highpass(sig, 40.0, order=2.0)
    sig = dsp.eq_peak(sig, 310.0, q=1.5, gain_db=2.5)
    sig = dsp.soft_clip(sig, drive=1.35)
    if is_other:
        sig = _other_perspective(sig, lp_hz=4200.0, rt60=0.82, wet=0.27, seed=seed + 13)
    else:
        sig = dsp.stadium_reverb(sig, rt60=0.65, wet=0.10, predelay_ms=10.0, damping_hz=3500.0, seed=seed + 13)
    return _finish_oneshot(sig, fade_in_ms=1.5, fade_out_ms=28.0)


# --------------------------------------------------------------------------- #
# 4. Flip Reset (Local & Other)                                               #
# --------------------------------------------------------------------------- #
def _synth_flipreset(variant: int, is_other: bool) -> np.ndarray:
    seed = 1400 + variant * 43 + (500 if is_other else 0)
    rng = np.random.default_rng(seed)
    dur = 0.42 + float(rng.uniform(-0.01, 0.015))
    t = dsp.time_axis(dur)
    n = len(t)
    # Keep musical D5-A5 fifth very tight (tiny micro-variation only)
    pitch = 1.0 + (0.008 if variant % 2 == 1 else -0.006)

    # Layer 1: two-stage magnetic underbody lock-in ("ka-CHIK")
    contact = dsp.exp_sweep(195.0 * pitch, 72.0 * pitch, t) * dsp.attack_decay(t, 0.0015, 0.015) * 0.62
    latch_t = np.maximum(t - 0.013, 0.0)
    latch_gate = (t >= 0.013).astype(np.float64)
    latch_modes = dsp.modal_bank(
        latch_t,
        freqs=[1680.0 * pitch, 2940.0 * pitch, 4420.0 * pitch],
        taus=[0.011, 0.008, 0.006],
        amps=[0.42, 0.30, 0.18],
        rng=rng,
        pitch_jitter=0.02,
    ) * latch_gate
    latch_snap = _shifted(
        dsp.bandpass(dsp.pink_noise(n, rng), 2400.0, 6800.0, order=2.0) * dsp.exp_decay(t, 0.006),
        0.013,
    ) * 0.34

    # Layer 2: warm cyber-magnetic lock-in body (D4 = 293.66 Hz)
    f_root = 293.66 * pitch
    mag_body = (
        0.70 * dsp.sine(f_root, t)
        + 0.30 * dsp.triangle(f_root, t, harmonics=4)
    ) * dsp.attack_decay(t, 0.008, 0.072) * 0.44

    # Layer 3: clean crystalline harmonic fifth chime (D5 587.33 Hz + A5 880.0 Hz + D6 shimmer)
    f_d5 = 587.33 * pitch
    f_a5 = 880.00 * pitch
    f_d6 = 1174.66 * pitch
    f_a6 = 1760.00 * pitch

    t_c1 = np.maximum(t - 0.008, 0.0)
    g_c1 = (t >= 0.008).astype(np.float64)
    env_d5 = dsp.attack_decay(t_c1, 0.004, 0.145) * g_c1
    chime_d5 = 0.5 * (dsp.sine(f_d5 - 0.9, t_c1) + dsp.sine(f_d5 + 0.9, t_c1)) * env_d5 * 0.62

    t_c2 = np.maximum(t - 0.020, 0.0)
    g_c2 = (t >= 0.020).astype(np.float64)
    env_a5 = dsp.attack_decay(t_c2, 0.005, 0.160) * g_c2
    chime_a5 = 0.5 * (dsp.sine(f_a5 - 1.1, t_c2) + dsp.sine(f_a5 + 1.1, t_c2)) * env_a5 * 0.54

    env_d6 = dsp.attack_decay(t_c2, 0.006, 0.105) * g_c2
    chime_shimmer = (
        0.22 * dsp.sine(f_d6, t_c2) * env_d6
        + 0.08 * dsp.sine(f_a6, t_c2) * dsp.attack_decay(t_c2, 0.005, 0.058) * g_c2
    )

    chime = dsp.lowpass(chime_d5 + chime_a5 + chime_shimmer, 6800.0, order=2.0)

    sig = contact + latch_modes + latch_snap + mag_body + chime
    sig = dsp.highpass(sig, 50.0, order=2.0)
    sig = dsp.soft_clip(sig, drive=1.18)
    if is_other:
        sig = _other_perspective(sig, lp_hz=4600.0, rt60=0.95, wet=0.31, seed=seed + 17)
    else:
        sig = dsp.stadium_reverb(sig, rt60=0.90, wet=0.18, predelay_ms=11.0, damping_hz=4200.0, seed=seed + 17)
    return _finish_oneshot(sig, fade_in_ms=1.2, fade_out_ms=34.0)


# --------------------------------------------------------------------------- #
# 5. Landing Thump + Turf Tire Slap (Local & Other)                           #
# --------------------------------------------------------------------------- #
def _synth_land(variant: int, is_other: bool) -> np.ndarray:
    seed = 1500 + variant * 47 + (500 if is_other else 0)
    rng = np.random.default_rng(seed)
    dur = 0.26 + float(rng.uniform(-0.01, 0.015))
    t = dsp.time_axis(dur)
    n = len(t)
    pitch = 1.0 + float(rng.uniform(-0.045, 0.045))

    # Layer 1: rally suspension compression thump (120 -> 48 Hz)
    u = np.clip(t / 0.085, 0.0, 1.0)
    f_thud = (120.0 * pitch) * ((48.0 / 120.0) ** (u ** 0.72))
    thud = (
        0.80 * dsp.sine(f_thud, t)
        + 0.20 * dsp.triangle(f_thud, t, harmonics=4)
    ) * dsp.attack_decay(t, 0.0025, 0.046) * 0.92

    # Layer 2: secondary coilover rebound settle (~42 ms later)
    rebound = _shifted(
        dsp.exp_sweep(84.0 * pitch, 52.0 * pitch, t) * dsp.attack_decay(t, 0.012, 0.032),
        0.042,
    ) * 0.24

    # Layer 3: tire rubber slap + muffled wet-turf splash burst
    rubber = _norm_rms(
        dsp.bandpass(0.6 * dsp.brown_noise(n, rng) + 0.4 * dsp.pink_noise(n, rng), 170.0, 860.0, order=2.0),
        0.38,
    ) * dsp.attack_decay(t, 0.002, 0.026) * 0.85

    turf_splash = _norm_rms(dsp.bandpass(dsp.pink_noise(n, rng), 850.0, 2600.0, order=2.0), 0.35)
    turf_splash *= dsp.attack_decay(t, 0.003, 0.028) * 0.62

    # Layer 4: subtle damped undercarriage knock
    chassis = dsp.modal_bank(
        t,
        freqs=[295.0 * pitch, 485.0 * pitch, 790.0 * pitch],
        taus=[0.022, 0.016, 0.010],
        amps=[0.18, 0.12, 0.06],
        rng=rng,
        pitch_jitter=0.05,
    )

    sig = thud + rebound + rubber + turf_splash + chassis
    sig = dsp.highpass(sig, 32.0, order=2.0)
    sig = dsp.lowpass(sig, 3600.0, order=2.0)
    sig = dsp.soft_clip(sig, drive=1.42)
    if is_other:
        sig = _other_perspective(sig, lp_hz=3000.0, rt60=0.72, wet=0.23, seed=seed + 19)
    else:
        sig = dsp.stadium_reverb(sig, rt60=0.52, wet=0.08, predelay_ms=10.0, damping_hz=2600.0, seed=seed + 19)
    return _finish_oneshot(sig, fade_in_ms=1.2, fade_out_ms=22.0)


# --------------------------------------------------------------------------- #
# 6. Body / Roof / Wall Scrape-Thump (Local & Other)                          #
# --------------------------------------------------------------------------- #
def _synth_body(variant: int, is_other: bool) -> np.ndarray:
    seed = 1600 + variant * 53 + (500 if is_other else 0)
    rng = np.random.default_rng(seed)
    dur = 0.32 + float(rng.uniform(-0.015, 0.02))
    t = dsp.time_axis(dur)
    n = len(t)
    pitch = 1.0 + float(rng.uniform(-0.045, 0.045))

    # Layer 1: low chassis wall impact
    thump = dsp.exp_sweep(148.0 * pitch, 52.0 * pitch, t) * dsp.attack_decay(t, 0.002, 0.040) * 0.82
    low_noise = dsp.lowpass(dsp.brown_noise(n, rng), 260.0, order=2.0) * dsp.exp_decay(t, 0.036) * 0.42

    # Layer 2: hollow steel bodywork panel ring
    panel = dsp.modal_bank(
        t,
        freqs=[242.0 * pitch, 388.0 * pitch, 612.0 * pitch, 975.0 * pitch, 1480.0 * pitch],
        taus=[0.052, 0.040, 0.032, 0.024, 0.018],
        amps=[0.32, 0.28, 0.24, 0.18, 0.12],
        rng=rng,
        pitch_jitter=0.045,
    )

    # Layer 3: short crunchy metallic scrape/rattle (multi-grain AM burst)
    scrape_env = np.zeros(n, dtype=np.float64)
    for g_idx in range(6):
        t0 = 0.004 + g_idx * 0.022 + float(rng.uniform(-0.004, 0.005))
        amp_g = float(rng.uniform(0.45, 1.0)) * math.exp(-g_idx * 0.28)
        tau_g = float(rng.uniform(0.010, 0.019))
        scrape_env += amp_g * _shifted(dsp.attack_decay(t, 0.002, tau_g), t0)
    scrape_noise = dsp.bandpass(dsp.pink_noise(n, rng), 620.0, 3900.0, order=2.0)
    scrape = dsp.soft_clip(scrape_noise * scrape_env * 1.4, drive=1.85) * 0.52
    scrape = dsp.eq_peak(scrape, 1320.0 * pitch, q=2.4, gain_db=4.5)

    sig = thump + low_noise + panel + scrape
    sig = dsp.highpass(sig, 36.0, order=2.0)
    sig = dsp.lowpass(sig, 5600.0, order=2.0)
    sig = dsp.soft_clip(sig, drive=1.45)
    if is_other:
        sig = _other_perspective(sig, lp_hz=3600.0, rt60=0.80, wet=0.26, seed=seed + 23)
    else:
        sig = dsp.stadium_reverb(sig, rt60=0.65, wet=0.11, predelay_ms=10.5, damping_hz=3000.0, seed=seed + 23)
    return _finish_oneshot(sig, fade_in_ms=1.2, fade_out_ms=26.0)


# --------------------------------------------------------------------------- #
# 7. Escalating Car-to-Car Bumps (bump_0 .. bump_3)                           #
# --------------------------------------------------------------------------- #
def _synth_bump(stage: int, variant: int) -> np.ndarray:
    seed = 1700 + stage * 100 + variant * 37
    rng = np.random.default_rng(seed)
    durs = (0.24, 0.32, 0.42, 0.56)
    dur = durs[stage] + float(rng.uniform(-0.012, 0.015))
    t = dsp.time_axis(dur)
    n = len(t)
    pitch = 1.0 + float(rng.uniform(-0.04, 0.04))

    if stage == 0:
        # Light fender knock
        thud = dsp.exp_sweep(168.0 * pitch, 76.0 * pitch, t) * dsp.attack_decay(t, 0.0018, 0.026) * 0.78
        metal = dsp.modal_bank(
            t,
            freqs=[315.0 * pitch, 535.0 * pitch, 895.0 * pitch, 1440.0 * pitch],
            taus=[0.032, 0.024, 0.018, 0.012],
            amps=[0.34, 0.28, 0.22, 0.14],
            rng=rng,
            pitch_jitter=0.04,
        )
        tap = dsp.bandpass(dsp.pink_noise(n, rng), 900.0, 3400.0, order=2.0) * dsp.exp_decay(t, 0.013) * 0.36
        sig = thud + metal + tap
        sig = dsp.soft_clip(sig, drive=1.35)
        sig = dsp.stadium_reverb(sig, rt60=0.55, wet=0.10, predelay_ms=10.0, damping_hz=3200.0, seed=seed + 5)

    elif stage == 1:
        # Crisp metal crunch
        thud = dsp.exp_sweep(154.0 * pitch, 58.0 * pitch, t) * dsp.attack_decay(t, 0.0018, 0.040) * 0.85
        metal = dsp.modal_bank(
            t,
            freqs=[245.0 * pitch, 412.0 * pitch, 685.0 * pitch, 1185.0 * pitch, 1860.0 * pitch],
            taus=[0.048, 0.038, 0.030, 0.022, 0.015],
            amps=[0.36, 0.32, 0.26, 0.20, 0.14],
            rng=rng,
            pitch_jitter=0.045,
        )
        crunch_env = dsp.attack_decay(t, 0.002, 0.028) + 0.65 * _shifted(dsp.attack_decay(t, 0.002, 0.032), 0.016)
        crunch = dsp.bandpass(dsp.pink_noise(n, rng), 720.0, 4200.0, order=2.0) * crunch_env
        crunch = dsp.soft_clip(crunch * 1.4, drive=1.85) * 0.56
        sig = thud + metal + crunch
        sig = dsp.soft_clip(sig, drive=1.55)
        sig = dsp.stadium_reverb(sig, rt60=0.68, wet=0.14, predelay_ms=10.5, damping_hz=3100.0, seed=seed + 5)

    elif stage == 2:
        # Heavy door slam
        slam_lo = dsp.exp_sweep(138.0 * pitch, 43.0 * pitch, t) * dsp.attack_decay(t, 0.002, 0.062) * 0.92
        sub_body = dsp.exp_sweep(68.0 * pitch, 35.0 * pitch, t) * dsp.attack_decay(t, 0.004, 0.080) * 0.58
        door_modes = dsp.modal_bank(
            t,
            freqs=[185.0 * pitch, 318.0 * pitch, 528.0 * pitch, 868.0 * pitch, 1345.0 * pitch, 2120.0 * pitch],
            taus=[0.068, 0.052, 0.040, 0.030, 0.022, 0.015],
            amps=[0.40, 0.36, 0.28, 0.22, 0.17, 0.11],
            rng=rng,
            pitch_jitter=0.05,
        )
        crunch_env = (
            dsp.attack_decay(t, 0.002, 0.038)
            + 0.72 * _shifted(dsp.attack_decay(t, 0.003, 0.044), 0.019)
        )
        crunch = dsp.bandpass(dsp.pink_noise(n, rng), 520.0, 4400.0, order=2.0) * crunch_env
        crunch = dsp.soft_clip(crunch * 1.6, drive=2.05) * 0.64
        low_air = dsp.lowpass(dsp.brown_noise(n, rng), 240.0, order=2.0) * dsp.exp_decay(t, 0.065) * 0.45
        sig = slam_lo + sub_body + door_modes + crunch + low_air
        sig = dsp.soft_clip(sig, drive=1.70)
        sig = dsp.stadium_reverb(sig, rt60=0.85, wet=0.18, predelay_ms=11.0, damping_hz=2900.0, seed=seed + 5)

    else:
        # Stage 3: violent chassis crunch + deep sub punch
        sub_wave = dsp.exp_sweep(115.0 * pitch, 31.0 * pitch, t) * dsp.attack_decay(t, 0.002, 0.105) * 1.05
        deep_sub = dsp.exp_sweep(56.0 * pitch, 28.0 * pitch, t) * dsp.attack_decay(t, 0.004, 0.135) * 0.72
        buckle_0 = dsp.modal_bank(
            t,
            freqs=[158.0 * pitch, 276.0 * pitch, 465.0 * pitch, 780.0 * pitch, 1290.0 * pitch, 2040.0 * pitch],
            taus=[0.095, 0.078, 0.060, 0.045, 0.032, 0.022],
            amps=[0.44, 0.38, 0.32, 0.25, 0.19, 0.13],
            rng=rng,
            pitch_jitter=0.055,
        )
        buckle_1 = _shifted(
            dsp.modal_bank(
                t,
                freqs=[210.0 * pitch, 385.0 * pitch, 710.0 * pitch, 1520.0 * pitch],
                taus=[0.060, 0.048, 0.036, 0.022],
                amps=[0.30, 0.26, 0.20, 0.14],
                rng=rng,
                pitch_jitter=0.06,
            ),
            0.022,
        )
        crunch_env = (
            dsp.attack_decay(t, 0.002, 0.048)
            + 0.85 * _shifted(dsp.attack_decay(t, 0.003, 0.055), 0.018)
            + 0.55 * _shifted(dsp.attack_decay(t, 0.004, 0.065), 0.044)
        )
        crunch_raw = dsp.bandpass(dsp.pink_noise(n, rng), 420.0, 4800.0, order=2.0) * crunch_env
        crunch = dsp.soft_clip(crunch_raw * 1.9, drive=2.35) * 0.74
        debris = dsp.bandpass(dsp.pink_noise(n, rng), 2200.0, 6200.0, order=2.0)
        debris *= _shifted(dsp.attack_decay(t, 0.010, 0.105), 0.015) * 0.24
        rumble = dsp.lowpass(dsp.brown_noise(n, rng), 210.0, order=2.0) * dsp.exp_decay(t, 0.125) * 0.58
        sig = sub_wave + deep_sub + buckle_0 + buckle_1 + crunch + debris + rumble
        sig = dsp.soft_clip(sig, drive=1.85)
        sig = dsp.stadium_reverb(sig, rt60=1.05, wet=0.23, predelay_ms=12.0, damping_hz=2700.0, seed=seed + 5)

    sig = dsp.highpass(sig, 28.0, order=2.0)
    sig = dsp.lowpass(sig, 6800.0, order=2.0)
    return _finish_oneshot(sig, fade_in_ms=1.0, fade_out_ms=30.0)


# --------------------------------------------------------------------------- #
# 8. Supersonic Mach-Cone Boom                                                #
# --------------------------------------------------------------------------- #
def _synth_supersonic(variant: int) -> np.ndarray:
    seed = 2100 + variant * 59
    rng = np.random.default_rng(seed)
    dur = 0.75 + float(rng.uniform(-0.02, 0.025))
    t = dsp.time_axis(dur)
    n = len(t)
    pitch = 1.0 + float(rng.uniform(-0.03, 0.03))

    # Layer 1: brief pre-compression swell + double N-wave Mach boom (30 ms & 58 ms)
    t_b1 = np.maximum(t - 0.030, 0.0)
    g_b1 = (t >= 0.030).astype(np.float64)
    boom1 = dsp.exp_sweep(104.0 * pitch, 35.0 * pitch, t_b1) * dsp.attack_decay(t_b1, 0.006, 0.088) * g_b1 * 0.68

    t_b2 = np.maximum(t - 0.058, 0.0)
    g_b2 = (t >= 0.058).astype(np.float64)
    boom2 = dsp.exp_sweep(80.0 * pitch, 33.0 * pitch, t_b2) * dsp.attack_decay(t_b2, 0.008, 0.140) * g_b2 * 0.48

    # Warm sub-pressure wave body
    sub_wave = dsp.exp_sweep(58.0 * pitch, 34.0 * pitch, t) * dsp.attack_decay(t, 0.032, 0.185) * 0.44
    sub_rumble = _norm_rms(dsp.lowpass(dsp.brown_noise(n, rng), 185.0, order=2.0), 0.35)
    sub_rumble *= dsp.attack_decay(t, 0.030, 0.180) * 0.58

    # Layer 2: exhilarating airy high-pass slipstream rush
    u_rush = np.clip(t / 0.14, 0.0, 1.0)
    fc_rush = 780.0 + 2450.0 * (u_rush ** 0.75) * np.exp(-np.maximum(t - 0.14, 0.0) / 0.45)
    fc_rush = np.maximum(fc_rush, 1150.0)
    rush_raw = 0.72 * dsp.pink_noise(n, rng) + 0.28 * dsp.lowpass(dsp.white_noise(n, rng), 7000.0)
    rush = _swept_bandpass(rush_raw, fc_rush, bw_ratio=0.85, n_bands=8)
    rush = dsp.highpass(rush, 520.0, order=1.8)
    rush *= dsp.attack_decay(t, 0.036, 0.215) * 1.15

    # Layer 3: restrained obsidian aerodynamic shimmer (adds exhilarating speed cue)
    t_sh = np.maximum(t - 0.032, 0.0)
    g_sh = (t >= 0.032).astype(np.float64)
    f_sh = (490.0 * pitch) * ((735.0 / 490.0) ** np.clip(t_sh / 0.24, 0.0, 1.0))
    shimmer = (
        0.65 * dsp.sine(f_sh, t_sh)
        + 0.35 * dsp.sine(f_sh * 1.5, t_sh)
    ) * dsp.attack_decay(t_sh, 0.025, 0.155) * g_sh * 0.16

    sig = boom1 + boom2 + sub_wave + sub_rumble + rush + shimmer
    sig = dsp.highpass(sig, 26.0, order=2.0)
    sig = dsp.lowpass(sig, 7600.0, order=1.8)
    sig = dsp.soft_clip(sig, drive=1.25)
    sig = dsp.stadium_reverb(sig, rt60=1.0, wet=0.20, predelay_ms=13.0, damping_hz=3200.0, seed=seed + 9)
    return _finish_oneshot(sig, fade_in_ms=8.0, fade_out_ms=55.0)


# --------------------------------------------------------------------------- #
# 9. Boost Start (Heavy Gritty Afterburner Ignition)                          #
# --------------------------------------------------------------------------- #
def _synth_boost_start(variant: int) -> np.ndarray:
    seed = 2200 + variant * 61
    rng = np.random.default_rng(seed)
    dur = 0.44 + float(rng.uniform(-0.015, 0.018))
    t = dsp.time_axis(dur)
    n = len(t)
    pitch = 1.0 + float(rng.uniform(-0.03, 0.03))

    # Layer 1: chest-thumping low afterburner ignition slam (94 -> 34 Hz)
    ign_boom = dsp.exp_sweep(94.0 * pitch, 34.0 * pitch, t) * dsp.attack_decay(t, 0.005, 0.085) * 0.92
    ign_sub = _norm_rms(dsp.bandpass(dsp.brown_noise(n, rng), 32.0, 175.0, order=2.0), 0.42)
    ign_sub *= dsp.attack_decay(t, 0.010, 0.140) * 0.95

    # Layer 2: gritty dark combustion catch (low-end turbulent flutter, NO harsh high static)
    u_jet = np.clip(t / 0.16, 0.0, 1.0)
    fc_jet = 165.0 * ((760.0 / 165.0) ** (u_jet ** 0.78))
    flut = 0.70 + 0.30 * dsp.lowpass(dsp.white_noise(n, rng), 32.0, order=2.0) * 2.2
    jet_raw = 0.72 * dsp.brown_noise(n, rng) + 0.28 * dsp.pink_noise(n, rng)
    jet_roar = _swept_bandpass(jet_raw, fc_jet, bw_ratio=0.85, n_bands=7) * np.clip(flut, 0.35, 1.55)
    jet_roar = dsp.soft_clip(jet_roar * 1.45, drive=2.05) * dsp.attack_decay(t, 0.018, 0.145) * 0.92

    # Layer 3: gritty low exhaust bark (54 -> 82 Hz distorted core, non-gimmicky)
    f_core = (54.0 * pitch) * ((82.0 / 54.0) ** np.clip(t / 0.20, 0.0, 1.0))
    core = dsp.saw_bandlimited(f_core, t, harmonics=6, rolloff=1.35)
    core = dsp.soft_clip(core * 1.15 + 0.14 * (core ** 2), drive=2.0)
    core = dsp.lowpass(core, 440.0, order=2.2) * dsp.attack_decay(t, 0.014, 0.125) * 0.38

    sig = ign_boom + ign_sub + jet_roar + core
    sig = dsp.highpass(sig, 28.0, order=2.0)
    sig = dsp.lowpass(sig, 1300.0, order=2.6)
    sig = dsp.eq_peak(sig, 115.0, q=1.1, gain_db=3.2)
    sig = dsp.soft_clip(sig, drive=1.55)
    sig = dsp.stadium_reverb(sig, rt60=0.72, wet=0.14, predelay_ms=10.0, damping_hz=1500.0, seed=seed + 11)
    return _finish_oneshot(sig, fade_in_ms=2.5, fade_out_ms=38.0)


# --------------------------------------------------------------------------- #
# 10. Boost End (Deep Afterburner Decompression Tail)                         #
# --------------------------------------------------------------------------- #
def _synth_boost_end(variant: int) -> np.ndarray:
    seed = 2300 + variant * 67
    rng = np.random.default_rng(seed)
    dur = 0.36 + float(rng.uniform(-0.015, 0.015))
    t = dsp.time_axis(dur)
    n = len(t)
    pitch = 1.0 + float(rng.uniform(-0.03, 0.03))

    # Layer 1: dark downward-sweeping exhaust decompression rumble (640 -> 110 Hz)
    u = np.clip(t / (dur * 0.85), 0.0, 1.0)
    fc_air = 640.0 * ((115.0 / 640.0) ** (u ** 0.85))
    air_raw = 0.72 * dsp.brown_noise(n, rng) + 0.28 * dsp.pink_noise(n, rng)
    air_tail = _swept_bandpass(air_raw, fc_air, bw_ratio=0.85, n_bands=7)
    air_tail = dsp.soft_clip(air_tail * 1.25, drive=1.65) * dsp.attack_decay(t, 0.012, 0.100) * 0.85

    # Layer 2: low burner core drop (96 -> 42 Hz, warm & heavy)
    f_sp = (96.0 * pitch) * ((42.0 / 96.0) ** (u ** 0.90))
    spool = (0.75 * dsp.sine(f_sp, t) + 0.25 * dsp.sine(f_sp * 2.0, t)) * dsp.attack_decay(t, 0.010, 0.095) * 0.30

    # Layer 3: low exhaust pressure flutter
    exh = _norm_rms(dsp.bandpass(dsp.brown_noise(n, rng), 34.0, 210.0, order=2.0), 0.36)
    exh *= dsp.attack_decay(t, 0.008, 0.085) * 0.62

    sig = air_tail + spool + exh
    sig = dsp.highpass(sig, 30.0, order=2.0)
    sig = dsp.lowpass(sig, 1050.0, order=2.6)
    sig = dsp.soft_clip(sig, drive=1.28)
    sig = dsp.stadium_reverb(sig, rt60=0.60, wet=0.12, predelay_ms=10.0, damping_hz=1400.0, seed=seed + 13)
    return _finish_oneshot(sig, fade_in_ms=6.0, fade_out_ms=40.0)


# --------------------------------------------------------------------------- #
# 11. Engine Idle Loop (Deep Gritty Big-Block / Rally Lope, ~2.0s)            #
# --------------------------------------------------------------------------- #
def _synth_engine_idle() -> np.ndarray:
    rng = np.random.default_rng(3101)
    dur = 2.0
    cf_sec = 0.28
    L = int(round(dur * SR))
    n_cf = int(round(cf_sec * SR))
    t = np.arange(L, dtype=np.float64) / float(SR)

    # Exact integer cycles over dur = 2.0s: deep muscular 38 Hz firing rumble (76 cycles)
    f0 = _snap_loop_freq(38.0, dur)
    f_lfo1 = _snap_loop_freq(1.5, dur)  # 3 cycles
    f_lfo2 = _snap_loop_freq(4.0, dur)  # 8 cycles

    # Uneven heavy cam lope + organic combustion jitter
    phase_mod = 0.12 * np.sin(2.0 * math.pi * f_lfo1 * t) + 0.06 * np.sin(2.0 * math.pi * f_lfo2 * t + 0.7)
    base_ph = 2.0 * math.pi * f0 * t + phase_mod

    # Big-bore uneven firing order: sub-half lope (19 Hz) + heavy chesty lower harmonics (38..304 Hz)
    tonal = (
        0.34 * np.sin(0.5 * base_ph + 0.20)
        + 1.00 * np.sin(1.0 * base_ph)
        + 0.44 * np.sin(1.5 * base_ph + 0.55)
        + 0.86 * np.sin(2.0 * base_ph + 0.30)
        + 0.54 * np.sin(3.0 * base_ph + 0.95)
        + 0.38 * np.sin(4.0 * base_ph + 0.15)
        + 0.24 * np.sin(5.0 * base_ph + 0.80)
        + 0.15 * np.sin(6.0 * base_ph + 1.35)
        + 0.09 * np.sin(7.0 * base_ph + 0.40)
        + 0.05 * np.sin(8.0 * base_ph + 1.05)
    )
    # Gritty firing-stroke pulse shaping + asymmetric exhaust manifold overdrive
    lope = 1.0 + 0.24 * np.sin(0.5 * base_ph - 0.35) + 0.10 * np.sin(2.0 * math.pi * f_lfo2 * t)
    tonal = tonal * lope
    tonal = dsp.soft_clip(tonal * 0.58 + 0.14 * (tonal * 0.58) ** 2, drive=2.20)

    # Gritty low-end exhaust chug & mechanical crankcase grit (seamless loop)
    n_ext = L + n_cf
    exh_raw = _norm_rms(
        dsp.bandpass(0.75 * dsp.brown_noise(n_ext, rng) + 0.25 * dsp.pink_noise(n_ext, rng), 36.0, 340.0, order=2.0),
        0.42,
    )
    grit_raw = _norm_rms(dsp.bandpass(dsp.pink_noise(n_ext, rng), 180.0, 520.0, order=2.2), 0.16)
    noise_loop = dsp.make_seamless_loop(exh_raw * 0.72 + grit_raw, crossfade_sec=cf_sec)
    # Chop exhaust grit synchronously with cylinder firing strokes for authentic mechanical texture
    stroke_gate = 0.58 + 0.42 * np.clip(np.sin(base_ph) + 0.4 * np.sin(0.5 * base_ph), -1.0, 1.0)
    noise_loop = dsp.soft_clip(noise_loop * stroke_gate * 1.35, drive=1.85)

    sig = tonal * 0.78 + noise_loop * 0.52
    sig = dsp.highpass(sig, 24.0, order=2.0)
    sig = dsp.lowpass(sig, 460.0, order=2.5)
    sig = dsp.eq_peak(sig, 76.0, q=1.2, gain_db=3.0)
    sig = dsp.soft_clip(sig, drive=1.35)
    return _align_loop_zero_crossing(sig)


# --------------------------------------------------------------------------- #
# 12. Engine Rev Loop (Deep Gritty Big-Bore Racing Growl, ~2.0s)              #
# --------------------------------------------------------------------------- #
def _synth_engine_rev() -> np.ndarray:
    rng = np.random.default_rng(3202)
    dur = 2.0
    cf_sec = 0.28
    L = int(round(dur * SR))
    n_cf = int(round(cf_sec * SR))
    t = np.arange(L, dtype=np.float64) / float(SR)

    # Exact integer cycles over dur = 2.0s: deep throaty 68 Hz fundamental (half the old 135 Hz; ZERO high whine!)
    f0 = _snap_loop_freq(68.0, dur)        # 68.0 Hz (136 cycles) -> 56..101 Hz across 0.82..1.48x pitch!
    f_vib = _snap_loop_freq(3.0, dur)      # 3.0 Hz (6 cycles)
    f_sh = _snap_loop_freq(1.5, dur)       # 1.5 Hz (3 cycles)

    ph_mod = 0.08 * np.sin(2.0 * math.pi * f_vib * t) + 0.04 * np.sin(2.0 * math.pi * f_sh * t + 0.9)
    ph = 2.0 * math.pi * f0 * t + ph_mod

    # Heavy band-limited sawtooth + sub/half-order exhaust rasp (massive big-car growl)
    saw = np.zeros(L, dtype=np.float64)
    for k in range(1, 11):
        saw += ((-1.0) ** (k + 1)) * np.sin(k * ph + 0.18 * k) / (float(k) ** 1.05)
    saw *= 2.0 / math.pi

    growl = (
        0.36 * np.sin(0.5 * ph + 0.22)
        + 0.88 * np.sin(1.0 * ph)
        + 0.42 * np.sin(1.5 * ph + 0.55)
        + 0.72 * np.sin(2.0 * ph + 0.25)
        + 0.46 * np.sin(3.0 * ph + 0.75)
        + 0.28 * np.sin(4.0 * ph + 0.40)
        + 0.82 * saw
    )
    # Gritty firing-stroke pulse + asymmetric exhaust manifold clipping
    growl *= 1.0 + 0.14 * np.sin(0.5 * ph - 0.25) + 0.06 * np.sin(2.0 * math.pi * f_vib * t)
    growl = dsp.soft_clip(growl * 0.56 + 0.15 * (growl * 0.56) ** 2, drive=2.30)

    # Gritty intake roar + cylinder exhaust crackle bed (dark, zero screeching!)
    n_ext = L + n_cf
    combust_raw = _norm_rms(
        dsp.bandpass(0.70 * dsp.brown_noise(n_ext, rng) + 0.30 * dsp.pink_noise(n_ext, rng), 58.0, 580.0, order=2.0),
        0.42,
    )
    rasp_raw = _norm_rms(dsp.bandpass(dsp.pink_noise(n_ext, rng), 260.0, 820.0, order=2.2), 0.20)
    noise_loop = dsp.make_seamless_loop(combust_raw * 0.76 + rasp_raw * 0.55, crossfade_sec=cf_sec)
    # Modulate combustion rasp tightly by cylinder firing cadence for raw mechanical grit
    fire_mod = 0.55 + 0.45 * np.clip(np.sin(ph) + 0.35 * np.sin(2.0 * ph), -1.0, 1.0)
    noise_loop = dsp.soft_clip(noise_loop * fire_mod * 1.45, drive=2.00)

    sig = growl * 0.76 + noise_loop * 0.56
    # Deep chesty voicing: hard rolloff above 880 Hz so even at max RPM it sounds HUGE and muscular, never high-pitched
    sig = dsp.highpass(sig, 34.0, order=2.0)
    sig = dsp.lowpass(sig, 880.0, order=2.8)
    sig = dsp.eq_peak(sig, 136.0, q=1.1, gain_db=3.2)
    sig = dsp.eq_peak(sig, 310.0, q=1.3, gain_db=2.0)
    sig = dsp.soft_clip(sig, drive=1.32)
    return _align_loop_zero_crossing(sig)


# --------------------------------------------------------------------------- #
# 13. Boost Loop (Deep Gritty Rocket Afterburner Thrust, ~2.4s)               #
# --------------------------------------------------------------------------- #
def _synth_boost_loop() -> np.ndarray:
    rng = np.random.default_rng(3303)
    dur = 2.4
    cf_sec = 0.32
    L = int(round(dur * SR))
    n_cf = int(round(cf_sec * SR))
    n_ext = L + n_cf
    t_ext = np.arange(n_ext, dtype=np.float64) / float(SR)
    t_loop = np.arange(L, dtype=np.float64) / float(SR)

    # Layer 1: massive sub-thruster rumble bed (deep brown thrust, 34..165 Hz)
    sub_jet = _norm_rms(dsp.bandpass(dsp.brown_noise(n_ext, rng), 34.0, 165.0, order=2.0), 0.44)
    sub_jet = dsp.soft_clip(sub_jet * 1.35, drive=1.75) * 0.92

    # Layer 2: gritty rocket combustion crackle & turbulent thrust flutter (85..540 Hz, NOT bright TV static!)
    # Low-frequency turbulent envelope gives authentic crackling rocket roar instead of flat white-noise hiss
    turb_a = 0.65 + 0.35 * np.clip(dsp.lowpass(dsp.white_noise(n_ext, rng), 24.0, order=2.0) * 2.8, -0.8, 1.2)
    turb_b = 0.68 + 0.32 * np.clip(dsp.lowpass(dsp.white_noise(n_ext, rng), 42.0, order=2.0) * 2.6, -0.8, 1.2)
    fc_grit = 215.0 + 75.0 * np.sin(2.0 * math.pi * (2.0 / dur) * t_ext + 0.4)
    grit_src = 0.72 * dsp.brown_noise(n_ext, rng) + 0.28 * dsp.pink_noise(n_ext, rng)
    grit_body = _swept_bandpass(grit_src, fc_grit, bw_ratio=0.82, n_bands=6) * turb_a
    grit_body = dsp.soft_clip(grit_body * 1.55 + 0.10 * (grit_body ** 2), drive=2.20) * 0.88

    # Layer 3: dark controlled mid-low afterburner roar (240..780 Hz, zero harsh 1.5-4 kHz hiss)
    fc_roar = 470.0 + 130.0 * np.sin(2.0 * math.pi * (3.0 / dur) * t_ext + 1.1)
    roar_src = 0.55 * dsp.brown_noise(n_ext, rng) + 0.45 * dsp.pink_noise(n_ext, rng)
    mid_roar = _swept_bandpass(roar_src, fc_roar, bw_ratio=0.72, n_bands=6) * turb_b
    mid_roar = dsp.soft_clip(mid_roar * 1.25, drive=1.65) * 0.46

    jet_loop = dsp.make_seamless_loop(sub_jet + grit_body + mid_roar, crossfade_sec=cf_sec)

    # Layer 4: deep gritty burner resonance (52 Hz + 104 Hz distorted core — feels HUGE, never gimmicky sine!)
    f1 = _snap_loop_freq(52.0, dur)
    f_br = _snap_loop_freq(2.5, dur)  # 6 cycles over 2.4s
    core_env = 0.84 + 0.16 * np.sin(2.0 * math.pi * f_br * t_loop)
    core_raw = (
        0.60 * np.sin(2.0 * math.pi * f1 * t_loop)
        + 0.38 * np.sin(2.0 * math.pi * (2.0 * f1) * t_loop + 0.4)
        + 0.22 * np.sin(2.0 * math.pi * (3.0 * f1) * t_loop + 1.0)
    ) * core_env
    core = dsp.soft_clip(core_raw * 0.75, drive=1.95) * 0.26

    sig = jet_loop * 0.92 + core
    # Steep 920 Hz ceiling removes all noisy static hiss while keeping massive gritty low-end weight
    sig = dsp.highpass(sig, 28.0, order=2.0)
    sig = dsp.lowpass(sig, 920.0, order=3.0)
    sig = dsp.eq_peak(sig, 95.0, q=1.0, gain_db=3.5)
    sig = dsp.eq_peak(sig, 240.0, q=1.2, gain_db=1.8)
    sig = dsp.soft_clip(sig, drive=1.35)
    return _align_loop_zero_crossing(sig)


# --------------------------------------------------------------------------- #
# Public Entry Point                                                          #
# --------------------------------------------------------------------------- #
def generate(out_dir: Path) -> dict[str, dict]:
    """Synthesize all vehicle foley, bump, engine, and boost WAV stems into out_dir."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}

    def _emit_variants(
        key: str,
        count: int,
        synth_fn,
        *,
        category: str,
        gain: float,
        target_db: float = -1.5,
    ) -> None:
        files: list[str] = []
        for idx in range(count):
            fname = f"{key}_{idx}.wav"
            audio = synth_fn(idx)
            dsp.save_wav(out_path / fname, audio, target_db=target_db)
            files.append(fname)
        manifest[key] = {
            "files": files,
            "category": category,
            "gain": float(gain),
            "loop": False,
        }

    def _emit_loop(
        key: str,
        synth_fn,
        *,
        category: str,
        gain: float,
        target_db: float = -2.0,
    ) -> None:
        fname = f"{key}.wav"
        audio = synth_fn()
        dsp.save_wav(out_path / fname, audio, target_db=target_db)
        manifest[key] = {
            "files": [fname],
            "category": category,
            "gain": float(gain),
            "loop": True,
        }

    # --- One-shots ---
    _emit_variants("jump_local", 3, lambda i: _synth_jump(i, False), category="vol_flips", gain=0.90)
    _emit_variants("jump_other", 2, lambda i: _synth_jump(i, True), category="vol_flips", gain=0.75)

    _emit_variants("doublejump_local", 3, lambda i: _synth_doublejump(i, False), category="vol_flips", gain=0.92)
    _emit_variants("doublejump_other", 2, lambda i: _synth_doublejump(i, True), category="vol_flips", gain=0.75)

    _emit_variants("dodge_local", 3, lambda i: _synth_dodge(i, False), category="vol_flips", gain=0.95)
    _emit_variants("dodge_other", 2, lambda i: _synth_dodge(i, True), category="vol_flips", gain=0.78)

    _emit_variants("flipreset_local", 2, lambda i: _synth_flipreset(i, False), category="vol_reset", gain=0.95)
    _emit_variants("flipreset_other", 2, lambda i: _synth_flipreset(i, True), category="vol_reset", gain=0.72)

    _emit_variants("land_local", 3, lambda i: _synth_land(i, False), category="vol_impact", gain=0.85)
    _emit_variants("land_other", 2, lambda i: _synth_land(i, True), category="vol_impact", gain=0.70)

    _emit_variants("body_local", 3, lambda i: _synth_body(i, False), category="vol_impact", gain=0.85)
    _emit_variants("body_other", 2, lambda i: _synth_body(i, True), category="vol_impact", gain=0.70)

    for stage, gain in ((0, 0.70), (1, 0.82), (2, 0.92), (3, 1.0)):
        _emit_variants(
            f"bump_{stage}",
            2,
            lambda i, s=stage: _synth_bump(s, i),
            category="vol_impact",
            gain=gain,
        )

    _emit_variants("supersonic", 2, _synth_supersonic, category="vol_boost", gain=0.85)
    _emit_variants("boost_start", 2, _synth_boost_start, category="vol_boost", gain=0.78)
    _emit_variants("boost_end", 2, _synth_boost_end, category="vol_boost", gain=0.64)

    # --- Seamless continuous loops ---
    _emit_loop("engine_idle", _synth_engine_idle, category="vol_engine", gain=0.52)
    _emit_loop("engine_rev", _synth_engine_rev, category="vol_engine", gain=0.56)
    _emit_loop("boost_loop", _synth_boost_loop, category="vol_boost", gain=0.54)

    return manifest
