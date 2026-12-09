"""Procedural ball, arena surface, and goalpost impact sound stems for Agudo2 Match Player.

Synthesizes 13 mono 44.1 kHz 16-bit PCM WAV event families (31 total round-robin variants)
using pure NumPy via ``player.vis.sound_synth.dsp``.

Aesthetic: tactile, punchy competitive car-soccer feel matching the dark-cyber Agudo Obsidian
stadium — tight sub-bass punch, pressurized hollow carbon-ball cavity resonance, crisp surface
differentiation (chassis, turf, acrylic wall, structural steel post, singing crossbar ping),
and progressive stadium spatialization with zero clipping, DC offset, or tail clicks.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np

from . import dsp

SR: int = dsp.SR


# --------------------------------------------------------------------------- #
# Internal DSP Helpers                                                        #
# --------------------------------------------------------------------------- #
def _pad_filter(x: np.ndarray, fn: Callable[[np.ndarray], np.ndarray], pre: int = 256, post: int = 4096) -> np.ndarray:
    """Apply an FFT-based zero-phase filter without circular wraparound onto the tail."""
    arr = np.asarray(x, dtype=np.float64)
    padded = np.pad(arr, (pre, post), mode="constant")
    filtered = fn(padded)
    return filtered[pre : pre + len(arr)]


def _pitch_drop_sine(
    t: np.ndarray,
    f_start: float,
    f_end: float,
    tau_pitch: float,
    phase: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exponentially relaxing pitch-drop oscillator; returns (fundamental, instantaneous_phase)."""
    f_inst = float(f_end) + (float(f_start) - float(f_end)) * np.exp(-t / max(float(tau_pitch), 1e-4))
    ph = 2.0 * math.pi * np.cumsum(f_inst) / float(SR) + float(phase)
    return np.sin(ph), ph


def _smooth_onset(t: np.ndarray, rise_s: float) -> np.ndarray:
    """Click-free exponential onset multiplier (0 at t=0, asymptotically 1)."""
    return 1.0 - np.exp(-t / max(float(rise_s), 1e-5))


def _delay_samples(x: np.ndarray, delay_ms: float) -> np.ndarray:
    """Shift mono signal right by delay_ms with zero padding."""
    d = max(0, int(round(float(delay_ms) * 1e-3 * SR)))
    if d == 0 or d >= len(x):
        return np.zeros_like(x)
    out = np.zeros_like(x)
    out[d:] = x[:-d]
    return out


def _finalize_mono(
    x: np.ndarray,
    *,
    target_db: float = -1.5,
    hp_hz: float = 24.0,
    fade_in_ms: float = 0.8,
    fade_out_ms: float = 35.0,
) -> np.ndarray:
    """Remove DC/sub-rumble, apply clean cosine fades, and peak-normalize cleanly to target_db."""
    y = _pad_filter(x, lambda s: dsp.highpass(s, hp_hz, order=2.0))
    y = y - float(np.mean(y))
    y = dsp.fade_io(y, fade_in_ms=fade_in_ms, fade_out_ms=fade_out_ms)
    pk = float(np.max(np.abs(y)))
    if pk > 1e-9:
        target = 10.0 ** (float(target_db) / 20.0)
        y = y * (target / pk)
    # Guarantee exact zero endpoints after scaling
    y = dsp.fade_io(y, fade_in_ms=min(fade_in_ms, 0.5), fade_out_ms=min(fade_out_ms, 12.0))
    return y


# --------------------------------------------------------------------------- #
# 1. Car-to-Ball Strikes (close / mid / far)                                  #
# --------------------------------------------------------------------------- #
def _synth_ball_hit(distance: str, variant: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cfg = {
        "close": dict(
            dur=0.36,
            click_lvl=0.42,
            chassis_lvl=0.28,
            lp_hz=7200.0,
            attack_scale=1.0,
            rt60=0.36,
            wet=0.10,
            predelay_ms=7.0,
            damping_hz=3800.0,
            fade_out_ms=26.0,
            lowmid_boost_db=0.0,
        ),
        "mid": dict(
            dur=0.48,
            click_lvl=0.24,
            chassis_lvl=0.18,
            lp_hz=4200.0,
            attack_scale=1.5,
            rt60=0.65,
            wet=0.22,
            predelay_ms=13.0,
            damping_hz=3100.0,
            fade_out_ms=52.0,
            lowmid_boost_db=1.2,
        ),
        "far": dict(
            dur=0.70,
            click_lvl=0.08,
            chassis_lvl=0.07,
            lp_hz=1800.0,
            attack_scale=2.4,
            rt60=1.0,
            wet=0.38,
            predelay_ms=20.0,
            damping_hz=2100.0,
            fade_out_ms=85.0,
            lowmid_boost_db=2.8,
        ),
    }[distance]

    t = dsp.time_axis(cfg["dur"])
    n = len(t)
    # Natural round-robin pitch & strike-angle shifts
    p_shift = (1.0, 1.032, 0.968)[variant % 3] * float(rng.uniform(0.992, 1.008))
    att = 0.0011 * cfg["attack_scale"]

    # Layer 1: Tight sub-bass kick thump (115 -> 52 Hz fast pitch drop)
    sub_osc, sub_ph = _pitch_drop_sine(
        t,
        f_start=115.0 * p_shift,
        f_end=52.0 * p_shift,
        tau_pitch=0.029 * float(rng.uniform(0.92, 1.08)),
    )
    sub_env = dsp.attack_decay(t, attack=att, decay_tau=0.068)
    sub_2nd = np.sin(2.0 * sub_ph) * dsp.attack_decay(t, attack=att, decay_tau=0.028) * 0.20
    sub_layer = (sub_osc * sub_env + sub_2nd) * 0.95

    # Layer 2: Hollow pressurized carbon-ball shell resonance (~170, 310, 520 Hz + upper shell)
    # Slight elastic pitch dip on fundamental shell mode (186 -> 170 Hz)
    shell_f0, _ = _pitch_drop_sine(t, f_start=186.0 * p_shift, f_end=170.0 * p_shift, tau_pitch=0.013)
    shell_fund = shell_f0 * dsp.attack_decay(t, attack=att * 1.1, decay_tau=0.078) * 0.56
    shell_modes = dsp.modal_bank(
        t,
        freqs=[310.0 * p_shift, 520.0 * p_shift, 785.0 * p_shift],
        taus=[0.052, 0.032, 0.018],
        amps=[0.36, 0.22, 0.09],
        rng=rng,
        pitch_jitter=0.015,
    ) * _smooth_onset(t, att * 0.85)
    body_layer = shell_fund + shell_modes

    # Layer 3: Snappy car-chassis contact transient click + brief bumper body knock
    n_snap = _pad_filter(
        dsp.white_noise(n, rng) * 0.65 + dsp.pink_noise(n, rng) * 0.35,
        lambda s: dsp.bandpass(s, 1150.0, 4800.0, order=2.0),
    )
    snap_env = dsp.attack_decay(t, attack=0.00045 * cfg["attack_scale"], decay_tau=0.0058)
    click_layer = n_snap * snap_env * cfg["click_lvl"]

    chassis_knock = dsp.modal_bank(
        t,
        freqs=[960.0 * p_shift, 1590.0 * p_shift, 2420.0 * p_shift],
        taus=[0.0095, 0.0062, 0.0040],
        amps=[0.50, 0.35, 0.18],
        rng=rng,
        pitch_jitter=0.03,
    ) * _smooth_onset(t, 0.0004 * cfg["attack_scale"]) * cfg["chassis_lvl"]

    # Blend & warm saturation
    dry = sub_layer + body_layer + click_layer + chassis_knock
    dry = dsp.soft_clip(dry, drive=1.45)
    dry = _pad_filter(dry, lambda s: dsp.eq_peak(s, 172.0 * p_shift, q=1.7, gain_db=2.0))
    if cfg["lowmid_boost_db"] > 0.0:
        dry = _pad_filter(dry, lambda s: dsp.eq_peak(s, 130.0, q=1.2, gain_db=cfg["lowmid_boost_db"]))
    dry = _pad_filter(dry, lambda s: dsp.lowpass(s, cfg["lp_hz"], order=2.0))

    # Stadium room & reflections
    wet = dsp.stadium_reverb(
        dry,
        rt60=cfg["rt60"],
        wet=cfg["wet"],
        predelay_ms=cfg["predelay_ms"],
        damping_hz=cfg["damping_hz"],
        seed=seed + 1009,
    )
    if distance == "far":
        wet = _pad_filter(wet, lambda s: dsp.lowpass(s, 1850.0, order=1.8))

    return _finalize_mono(wet, target_db=-1.5, fade_in_ms=0.6 * cfg["attack_scale"], fade_out_ms=cfg["fade_out_ms"])


# --------------------------------------------------------------------------- #
# 2. Turf / Floor Bounces (close / mid / far)                                 #
# --------------------------------------------------------------------------- #
def _synth_bounce_floor(distance: str, variant: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cfg = {
        "close": dict(
            dur=0.32,
            turf_lvl=0.34,
            lp_hz=3200.0,
            attack_scale=1.0,
            rt60=0.32,
            wet=0.09,
            predelay_ms=6.5,
            damping_hz=2800.0,
            fade_out_ms=28.0,
        ),
        "mid": dict(
            dur=0.45,
            turf_lvl=0.22,
            lp_hz=2100.0,
            attack_scale=1.35,
            rt60=0.62,
            wet=0.22,
            predelay_ms=13.0,
            damping_hz=2300.0,
            fade_out_ms=52.0,
        ),
        "far": dict(
            dur=0.64,
            turf_lvl=0.12,
            lp_hz=1250.0,
            attack_scale=1.85,
            rt60=0.95,
            wet=0.38,
            predelay_ms=21.0,
            damping_hz=1650.0,
            fade_out_ms=80.0,
        ),
    }[distance]

    t = dsp.time_axis(cfg["dur"])
    n = len(t)
    p_shift = (1.0, 0.962, 1.035)[variant % 3] * float(rng.uniform(0.992, 1.008))
    # Rounder attack than car hit (turf compression)
    att = 0.0026 * cfg["attack_scale"]

    # Layer 1: Warm woody-turf subfloor thud (90-185 Hz core)
    thud_osc, _ = _pitch_drop_sine(
        t,
        f_start=108.0 * p_shift,
        f_end=58.0 * p_shift,
        tau_pitch=0.036 * float(rng.uniform(0.93, 1.07)),
    )
    thud_env = dsp.attack_decay(t, attack=att, decay_tau=0.064)
    woody_modes = dsp.modal_bank(
        t,
        freqs=[102.0 * p_shift, 146.0 * p_shift, 182.0 * p_shift],
        taus=[0.058, 0.044, 0.030],
        amps=[0.42, 0.36, 0.20],
        rng=rng,
        pitch_jitter=0.018,
    ) * _smooth_onset(t, att * 0.9)
    turf_thud = thud_osc * thud_env * 0.88 + woody_modes * 0.72

    # Layer 2: Hollow pressurized ball cavity (softer high overtones than car hit)
    cav_f0, _ = _pitch_drop_sine(t, f_start=178.0 * p_shift, f_end=164.0 * p_shift, tau_pitch=0.014)
    cavity = (
        cav_f0 * dsp.attack_decay(t, attack=att * 1.05, decay_tau=0.070) * 0.48
        + dsp.modal_bank(
            t,
            freqs=[296.0 * p_shift, 475.0 * p_shift],
            taus=[0.042, 0.022],
            amps=[0.28, 0.12],
            rng=rng,
            pitch_jitter=0.016,
        )
        * _smooth_onset(t, att)
    )

    # Layer 3: Muffled synthetic-turf impact brush (zero metallic click)
    n_turf = _pad_filter(
        dsp.pink_noise(n, rng) * 0.65 + dsp.brown_noise(n, rng) * 0.35,
        lambda s: dsp.bandpass(s, 170.0, 1150.0, order=2.0),
    )
    turf_brush = n_turf * dsp.attack_decay(t, attack=att * 0.85, decay_tau=0.014) * cfg["turf_lvl"]

    dry = turf_thud + cavity + turf_brush
    dry = dsp.soft_clip(dry, drive=1.25)
    dry = _pad_filter(dry, lambda s: dsp.eq_peak(s, 138.0 * p_shift, q=1.4, gain_db=2.2))
    dry = _pad_filter(dry, lambda s: dsp.lowpass(s, cfg["lp_hz"], order=2.0))

    wet = dsp.stadium_reverb(
        dry,
        rt60=cfg["rt60"],
        wet=cfg["wet"],
        predelay_ms=cfg["predelay_ms"],
        damping_hz=cfg["damping_hz"],
        seed=seed + 2017,
    )
    if distance == "far":
        wet = _pad_filter(wet, lambda s: dsp.lowpass(s, 1350.0, order=1.8))

    return _finalize_mono(wet, target_db=-1.5, fade_in_ms=1.0 * cfg["attack_scale"], fade_out_ms=cfg["fade_out_ms"])


# --------------------------------------------------------------------------- #
# 3. Acrylic / Glass Wall Rebounds (close / mid / far)                        #
# --------------------------------------------------------------------------- #
def _synth_bounce_wall(distance: str, variant: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cfg = {
        "close": dict(
            dur=0.34,
            snap_lvl=0.52,
            panel_lvl=0.36,
            lp_hz=6000.0,
            attack_scale=1.0,
            rt60=0.38,
            wet=0.11,
            predelay_ms=8.0,
            damping_hz=4000.0,
            fade_out_ms=28.0,
        ),
        "mid": dict(
            dur=0.48,
            snap_lvl=0.34,
            panel_lvl=0.25,
            lp_hz=3500.0,
            attack_scale=1.35,
            rt60=0.68,
            wet=0.24,
            predelay_ms=14.0,
            damping_hz=2900.0,
            fade_out_ms=54.0,
        ),
        "far": dict(
            dur=0.66,
            snap_lvl=0.16,
            panel_lvl=0.13,
            lp_hz=1850.0,
            attack_scale=1.9,
            rt60=1.0,
            wet=0.38,
            predelay_ms=22.0,
            damping_hz=1950.0,
            fade_out_ms=82.0,
        ),
    }[distance]

    t = dsp.time_axis(cfg["dur"])
    n = len(t)
    p_shift = (1.0, 1.036, 0.966)[variant % 3] * float(rng.uniform(0.992, 1.008))
    att = 0.0012 * cfg["attack_scale"]

    # Layer 1: Hollow ball cavity rebound thump
    thump_osc, _ = _pitch_drop_sine(
        t,
        f_start=112.0 * p_shift,
        f_end=56.0 * p_shift,
        tau_pitch=0.027 * float(rng.uniform(0.93, 1.07)),
    )
    thump = thump_osc * dsp.attack_decay(t, attack=att, decay_tau=0.056) * 0.78

    cav_f0, _ = _pitch_drop_sine(t, f_start=188.0 * p_shift, f_end=174.0 * p_shift, tau_pitch=0.012)
    cavity = (
        cav_f0 * dsp.attack_decay(t, attack=att, decay_tau=0.064) * 0.48
        + dsp.modal_bank(
            t,
            freqs=[318.0 * p_shift, 535.0 * p_shift],
            taus=[0.042, 0.024],
            amps=[0.30, 0.16],
            rng=rng,
            pitch_jitter=0.018,
        )
        * _smooth_onset(t, att * 0.8)
    )

    # Layer 2: Crisp glass / acrylic barrier slap (500-2200 Hz bandpassed snap + quick micro-slap)
    raw_snap = dsp.white_noise(n, rng) * 0.55 + dsp.pink_noise(n, rng) * 0.45
    bp_snap = _pad_filter(raw_snap, lambda s: dsp.bandpass(s, 500.0, 2200.0, order=2.2))
    snap = bp_snap * dsp.attack_decay(t, attack=0.00055 * cfg["attack_scale"], decay_tau=0.0082)
    # Subtle micro-reflection off flat wall plane (3.2 ms)
    snap = (snap + 0.24 * _delay_samples(snap, 3.2)) * cfg["snap_lvl"]

    # Layer 3: Taut polycarbonate/acrylic panel flex modes (short, crisp, non-ringing)
    panel = dsp.modal_bank(
        t,
        freqs=[650.0 * p_shift, 1090.0 * p_shift, 1690.0 * p_shift, 2280.0 * p_shift],
        taus=[0.025, 0.017, 0.011, 0.0065],
        amps=[0.42, 0.34, 0.22, 0.11],
        rng=rng,
        pitch_jitter=0.024,
    ) * _smooth_onset(t, 0.0005 * cfg["attack_scale"]) * cfg["panel_lvl"]

    dry = thump + cavity + snap + panel
    dry = dsp.soft_clip(dry, drive=1.35)
    dry = _pad_filter(dry, lambda s: dsp.eq_peak(s, 1150.0 * p_shift, q=1.3, gain_db=1.8))
    dry = _pad_filter(dry, lambda s: dsp.lowpass(s, cfg["lp_hz"], order=2.0))

    wet = dsp.stadium_reverb(
        dry,
        rt60=cfg["rt60"],
        wet=cfg["wet"],
        predelay_ms=cfg["predelay_ms"],
        damping_hz=cfg["damping_hz"],
        seed=seed + 3023,
    )
    if distance == "far":
        wet = _pad_filter(wet, lambda s: dsp.lowpass(s, 1950.0, order=1.8))

    return _finalize_mono(wet, target_db=-1.5, fade_in_ms=0.6 * cfg["attack_scale"], fade_out_ms=cfg["fade_out_ms"])


# --------------------------------------------------------------------------- #
# 4. Structural Goalpost Hits (close / mid / far)                             #
# --------------------------------------------------------------------------- #
def _synth_post_hit(distance: str, variant: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cfg = {
        "close": dict(
            dur=0.46,
            clank_lvl=0.46,
            strike_lvl=0.38,
            lp_hz=5600.0,
            attack_scale=1.0,
            rt60=0.45,
            wet=0.13,
            predelay_ms=8.5,
            damping_hz=3600.0,
            fade_out_ms=42.0,
        ),
        "mid": dict(
            dur=0.60,
            clank_lvl=0.34,
            strike_lvl=0.24,
            lp_hz=3300.0,
            attack_scale=1.35,
            rt60=0.72,
            wet=0.25,
            predelay_ms=14.5,
            damping_hz=2700.0,
            fade_out_ms=65.0,
        ),
        "far": dict(
            dur=0.76,
            clank_lvl=0.22,
            strike_lvl=0.11,
            lp_hz=1800.0,
            attack_scale=1.9,
            rt60=1.05,
            wet=0.40,
            predelay_ms=22.0,
            damping_hz=1900.0,
            fade_out_ms=92.0,
        ),
    }[distance]

    t = dsp.time_axis(cfg["dur"])
    n = len(t)
    p_shift = (1.0, 0.964)[variant % 2] * float(rng.uniform(0.992, 1.008))
    att = 0.0010 * cfg["attack_scale"]

    # Layer 1: Heavy hollow-steel pillar structural thud
    pillar_osc, pillar_ph = _pitch_drop_sine(
        t,
        f_start=132.0 * p_shift,
        f_end=46.0 * p_shift,
        tau_pitch=0.032,
    )
    pillar_sub = (
        pillar_osc * dsp.attack_decay(t, attack=att, decay_tau=0.088) * 0.95
        + np.sin(2.0 * pillar_ph) * dsp.attack_decay(t, attack=att, decay_tau=0.038) * 0.24
    )
    girder_body = dsp.modal_bank(
        t,
        freqs=[142.0 * p_shift, 238.0 * p_shift, 386.0 * p_shift],
        taus=[0.115, 0.082, 0.056],
        amps=[0.48, 0.36, 0.24],
        rng=rng,
        pitch_jitter=0.015,
    ) * _smooth_onset(t, att)

    # Layer 2: Damped metallic clank (thick-walled steel frame modes, heavily damped vs crossbar ping)
    clank_modes = dsp.modal_bank(
        t,
        freqs=[
            545.0 * p_shift,
            915.0 * p_shift,
            1490.0 * p_shift,
            2240.0 * p_shift,
            3120.0 * p_shift,
        ],
        taus=[0.095, 0.068, 0.044, 0.025, 0.013],
        amps=[0.46, 0.36, 0.24, 0.14, 0.07],
        rng=rng,
        pitch_jitter=0.020,
    ) * _smooth_onset(t, 0.0007 * cfg["attack_scale"]) * cfg["clank_lvl"]

    # Layer 3: Crisp steel-impact transient strike
    n_strike = _pad_filter(
        dsp.white_noise(n, rng) * 0.7 + dsp.pink_noise(n, rng) * 0.3,
        lambda s: dsp.bandpass(s, 950.0, 3900.0, order=2.0),
    )
    strike = n_strike * dsp.attack_decay(t, attack=0.00045 * cfg["attack_scale"], decay_tau=0.0068) * cfg["strike_lvl"]

    # Heavy warm structural saturation on core thud/strike; keep metallic clank articulate
    heavy_core = dsp.soft_clip(pillar_sub + girder_body + strike, drive=1.55)
    dry = heavy_core + dsp.soft_clip(clank_modes, drive=1.18)
    dry = _pad_filter(dry, lambda s: dsp.eq_peak(s, 145.0 * p_shift, q=1.5, gain_db=2.0))
    dry = _pad_filter(dry, lambda s: dsp.lowpass(s, cfg["lp_hz"], order=2.0))

    wet = dsp.stadium_reverb(
        dry,
        rt60=cfg["rt60"],
        wet=cfg["wet"],
        predelay_ms=cfg["predelay_ms"],
        damping_hz=cfg["damping_hz"],
        seed=seed + 4027,
    )
    if distance == "far":
        wet = _pad_filter(wet, lambda s: dsp.lowpass(s, 1850.0, order=1.8))

    return _finalize_mono(wet, target_db=-1.5, fade_in_ms=0.6 * cfg["attack_scale"], fade_out_ms=cfg["fade_out_ms"])


# --------------------------------------------------------------------------- #
# 5. Iconic Tubular-Steel Crossbar "PING!"                                    #
# --------------------------------------------------------------------------- #
def _synth_post_ping(variant: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Long clean 0.65-0.85s musical ring inside ~0.92s buffer with silky tail fade
    dur = (0.90, 0.94, 0.88)[variant % 3]
    t = dsp.time_axis(dur)
    n = len(t)

    # Slight per-variant crossbar detune & strike-position modal weighting
    detune = (1.000, 1.018, 0.984)[variant % 3]
    m2_weight = (1.00, 1.12, 0.90)[variant % 3]
    m3_weight = (1.00, 0.88, 1.10)[variant % 3]

    # Layer 1: Crisp mallet / pressurized-ball strike transient (grounded physical impact)
    impact_osc, _ = _pitch_drop_sine(t, f_start=146.0 * detune, f_end=60.0 * detune, tau_pitch=0.022)
    impact_thud = impact_osc * dsp.attack_decay(t, attack=0.0007, decay_tau=0.044) * 0.54

    mallet_noise = _pad_filter(
        dsp.white_noise(n, rng) * 0.75 + dsp.pink_noise(n, rng) * 0.25,
        lambda s: dsp.bandpass(s, 1400.0, 5000.0, order=2.0),
    )
    mallet_click = mallet_noise * dsp.attack_decay(t, attack=0.0003, decay_tau=0.0042) * 0.42

    # Brief metallic attack "tink" right at impact (decays in ~15ms, cuts through match mix)
    attack_tink = dsp.modal_bank(
        t,
        freqs=[1920.0 * detune, 3180.0 * detune, 4680.0 * detune],
        taus=[0.015, 0.010, 0.0065],
        amps=[0.24, 0.18, 0.10],
        rng=rng,
        pitch_jitter=0.012,
    ) * _smooth_onset(t, 0.00035)

    transient_core = dsp.soft_clip(impact_thud + mallet_click + attack_tink, drive=1.42)

    # Layer 2: Singing hollow tubular-steel inharmonic modal partials
    # Core iconic frequencies (~660, 1345, 2290, 3520 Hz) + natural cylindrical-tube twin-mode beating
    # Higher partials decay progressively faster -> musical, iconic, ZERO harsh screeching.
    ring_freqs = [
        326.0 * detune,                    # hollow tubular air/body support
        660.0 * detune,                    # primary singing fundamental
        (660.0 + 4.3) * detune,            # natural tube ovality beat twin
        1345.0 * detune,                   # 2nd inharmonic steel partial
        (1345.0 - 5.6) * detune,           # 2nd mode beat twin
        2290.0 * detune,                   # 3rd inharmonic steel partial
        (2290.0 + 7.2) * detune,           # 3rd mode beat twin
        3520.0 * detune,                   # 4th bright steel partial (faster decay)
        4860.0 * detune,                   # brief upper metallic sheen (decays fast)
    ]
    ring_taus = [
        0.135,
        0.310,
        0.265,
        0.235,
        0.195,
        0.140,
        0.112,
        0.068,
        0.024,
    ]
    ring_amps = [
        0.16,
        0.74,
        0.24,
        0.54 * m2_weight,
        0.18 * m2_weight,
        0.30 * m3_weight,
        0.09 * m3_weight,
        0.14,
        0.055,
    ]

    # Controlled initial phases (close to 0/pi/2 with tiny jitter) so attack stays crisp and full
    ring = np.zeros_like(t, dtype=np.float64)
    for idx, (f, tau, amp) in enumerate(zip(ring_freqs, ring_taus, ring_amps)):
        fj = f * (1.0 + float(rng.uniform(-0.0025, 0.0025)))
        ph = float(rng.uniform(-0.25, 0.25)) if idx in (1, 3, 5) else float(rng.uniform(0.0, 2.0 * math.pi))
        ring += amp * np.sin(2.0 * math.pi * fj * t + ph) * np.exp(-t / tau)
    ring *= _smooth_onset(t, 0.0009)

    # Keep the singing modal bank clean (no intermodulation grit); subtle warm sheen only
    dry = transient_core * 0.85 + ring * 0.62
    dry = _pad_filter(dry, lambda s: dsp.eq_peak(s, 660.0 * detune, q=2.2, gain_db=1.5))
    dry = _pad_filter(dry, lambda s: dsp.eq_peak(s, 3900.0, q=1.5, gain_db=-2.0))  # tame harshness
    dry = _pad_filter(dry, lambda s: dsp.lowpass(s, 7000.0, order=2.0))

    wet = dsp.stadium_reverb(
        dry,
        rt60=0.76,
        wet=0.18,
        predelay_ms=11.0,
        damping_hz=3400.0,
        seed=seed + 5039,
    )
    return _finalize_mono(wet, target_db=-1.5, fade_in_ms=0.5, fade_out_ms=80.0)


# --------------------------------------------------------------------------- #
# Public Generator Entrypoint                                                 #
# --------------------------------------------------------------------------- #
_STEM_SPECS: list[tuple[str, int, str, float, Callable[[int, int], np.ndarray], int]] = [
    ("ball_hit_close",          3, "vol_ball", 1.00, lambda v, s: _synth_ball_hit("close", v, s),     1101),
    ("ball_hit_mid",            3, "vol_ball", 0.90, lambda v, s: _synth_ball_hit("mid", v, s),       1201),
    ("ball_hit_far",            2, "vol_ball", 0.80, lambda v, s: _synth_ball_hit("far", v, s),       1301),
    ("ball_bounce_floor_close", 3, "vol_ball", 0.85, lambda v, s: _synth_bounce_floor("close", v, s), 2101),
    ("ball_bounce_floor_mid",   2, "vol_ball", 0.75, lambda v, s: _synth_bounce_floor("mid", v, s),   2201),
    ("ball_bounce_floor_far",   2, "vol_ball", 0.65, lambda v, s: _synth_bounce_floor("far", v, s),   2301),
    ("ball_bounce_wall_close",  3, "vol_ball", 0.88, lambda v, s: _synth_bounce_wall("close", v, s),  3101),
    ("ball_bounce_wall_mid",    2, "vol_ball", 0.78, lambda v, s: _synth_bounce_wall("mid", v, s),    3201),
    ("ball_bounce_wall_far",    2, "vol_ball", 0.68, lambda v, s: _synth_bounce_wall("far", v, s),    3301),
    ("ball_post_close",         2, "vol_post", 0.95, lambda v, s: _synth_post_hit("close", v, s),     4101),
    ("ball_post_mid",           2, "vol_post", 0.85, lambda v, s: _synth_post_hit("mid", v, s),       4201),
    ("ball_post_far",           2, "vol_post", 0.75, lambda v, s: _synth_post_hit("far", v, s),       4301),
    ("ball_post_ping",          3, "vol_post", 0.95, lambda v, s: _synth_post_ping(v, s),             5101),
]


def generate(out_dir: Path) -> dict[str, dict]:
    """Synthesize all 13 ball, bounce, and goalpost sound families into ``out_dir``.

    Saves mono 44.1 kHz 16-bit PCM WAV files and returns manifest metadata:
    ``{key: {"files": [...], "category": ..., "gain": ..., "loop": False}}``.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, dict] = {}
    for key, n_variants, category, gain, synth_fn, base_seed in _STEM_SPECS:
        files: list[str] = []
        for idx in range(n_variants):
            fname = f"{key}_{idx + 1:02d}.wav"
            audio = synth_fn(idx, base_seed + idx * 37)
            dsp.save_wav(out_path / fname, audio, target_db=None, sr=SR)
            files.append(fname)
        manifest[key] = {
            "files": files,
            "category": category,
            "gain": float(gain),
            "loop": False,
        }
    return manifest
