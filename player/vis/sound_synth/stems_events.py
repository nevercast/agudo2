"""Procedural demolition, boost pad, and goal celebration audio stems.

Authors 100% original 44.1 kHz 16-bit PCM stereo WAV stems tailored to the
dark-cyber *Agudo Obsidian* aesthetic using the pure-NumPy toolkit in `dsp.py`.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import dsp

SR: int = dsp.SR


# --------------------------------------------------------------------------- #
# Stereo, Panning & Time-Varying Filter Helpers                               #
# --------------------------------------------------------------------------- #
def _mono_to_stereo(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    return np.stack([arr, arr], axis=1)


def _pan_stereo(mono: np.ndarray, pan: float = 0.0) -> np.ndarray:
    """Equal-power pan (-1.0 = full left, 0.0 = center, +1.0 = full right)."""
    p = float(np.clip(pan, -1.0, 1.0))
    ang = 0.25 * math.pi * (p + 1.0)
    return np.stack([mono * math.cos(ang), mono * math.sin(ang)], axis=1)


def _stereo_noise(
    n: int,
    rng: np.random.Generator,
    kind: str = "pink",
    corr: float = 0.25,
) -> np.ndarray:
    """Partially decorrelated stereo noise (white, pink, or brown)."""
    fn = {"white": dsp.white_noise, "pink": dsp.pink_noise, "brown": dsp.brown_noise}[kind]
    mid = fn(n, rng)
    side_l = fn(n, rng)
    side_r = fn(n, rng)
    c = float(np.clip(corr, 0.0, 1.0))
    s = math.sqrt(max(1.0 - c * c, 0.0))
    return np.stack([c * mid + s * side_l, c * mid + s * side_r], axis=1)


def _tv_resonant_lowpass(
    x: np.ndarray,
    fc_curve: np.ndarray,
    q: float = 1.25,
    win_len: int = 2048,
    hop: int = 512,
) -> np.ndarray:
    """Vectorized overlap-add STFT time-varying 2-pole resonant lowpass filter.

    Uses root-Hann analysis/synthesis windows at 75% overlap (exact COLA) for
    silky-smooth cutoff sweeps with zero zipper noise and guaranteed stability.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 2:
        return np.stack(
            [
                _tv_resonant_lowpass(arr[:, ch], fc_curve, q=q, win_len=win_len, hop=hop)
                for ch in range(arr.shape[1])
            ],
            axis=1,
        )

    n = len(arr)
    fc = np.asarray(fc_curve, dtype=np.float64)
    if fc.ndim == 0:
        fc = np.full(n, float(fc), dtype=np.float64)

    pad = win_len
    xp = np.pad(arr, (pad, pad + win_len), mode="constant")
    n_frames = (len(xp) - win_len) // hop + 1
    win = np.sin(math.pi * np.arange(win_len, dtype=np.float64) / float(win_len))

    starts = np.arange(n_frames, dtype=np.int64) * hop
    idx = starts[:, None] + np.arange(win_len, dtype=np.int64)[None, :]
    frames = xp[idx] * win[None, :]

    centers = np.clip(starts + (win_len // 2) - pad, 0, n - 1)
    fc_f = np.clip(fc[centers], 30.0, 0.44 * SR)
    freqs = np.fft.rfftfreq(win_len, 1.0 / float(SR))
    u = freqs[None, :] / fc_f[:, None]
    q_eff = max(float(q), 0.5)
    H = 1.0 / np.sqrt((1.0 - u * u) ** 2 + (u / q_eff) ** 2)

    spec = np.fft.rfft(frames, axis=1) * H
    y_frames = np.fft.irfft(spec, n=win_len, axis=1) * win[None, :]

    out = np.zeros(len(xp), dtype=np.float64)
    w_sum = np.zeros(len(xp), dtype=np.float64)
    w2 = win * win
    for m in range(n_frames):
        s0 = int(starts[m])
        out[s0 : s0 + win_len] += y_frames[m]
        w_sum[s0 : s0 + win_len] += w2

    out = out / np.maximum(w_sum, 1e-8)
    return out[pad : pad + n]


def _stadium_echo(
    sig: np.ndarray,
    taps: list[tuple[float, float, float]],
    lp_hz: float = 1800.0,
) -> np.ndarray:
    """Add warm lowpassed stereo stadium slapback taps: list of (delay_ms, gain, pan)."""
    st = _mono_to_stereo(sig)
    n = st.shape[0]
    mono = 0.5 * (st[:, 0] + st[:, 1])
    filtered = dsp.lowpass(mono, lp_hz, order=2.0)
    wet = np.zeros_like(st)
    for delay_ms, gain, pan in taps:
        d = int(round(delay_ms * 1e-3 * SR))
        if 0 < d < n:
            panned = _pan_stereo(filtered[:-d], pan) * float(gain)
            wet[d:, :] += panned
    return st + wet


def _stadium_space(
    sig: np.ndarray,
    *,
    rt60: float,
    wet_mix: float,
    predelay_ms: float = 12.0,
    damping_hz: float = 3400.0,
    hp_wet_hz: float = 110.0,
    seed: int = 101,
) -> np.ndarray:
    """Apply `dsp.stadium_reverb` with calibrated RMS-matched wet/dry balance.

    Extracts the pure convolved stadium tail from `dsp.stadium_reverb`, applies
    clean low-end management to the wet return, and blends at an exact ratio so
    punchy transients and sub-bass stay tight while the arena tail blooms wide.
    """
    arr = np.asarray(sig, dtype=np.float64)
    if wet_mix <= 0.0:
        return arr
    raw = dsp.stadium_reverb(
        arr,
        rt60=rt60,
        wet=1.0,
        predelay_ms=predelay_ms,
        damping_hz=damping_hz,
        seed=seed,
    )
    wet_only = raw - 0.65 * arr
    if hp_wet_hz > 15.0:
        wet_only = dsp.highpass(wet_only, hp_wet_hz, order=1.8)
    dry_rms = float(np.sqrt(np.mean(arr * arr)))
    wet_rms = float(np.sqrt(np.mean(wet_only * wet_only)))
    if wet_rms > 1e-9 and dry_rms > 1e-9:
        wet_only = wet_only * (dry_rms / wet_rms)
    return arr + float(wet_mix) * wet_only


def _glue_clip(sig: np.ndarray, drive: float = 1.25) -> np.ndarray:
    """Peak-calibrated warm soft saturation (never accidentally brickwalls)."""
    arr = np.asarray(sig, dtype=np.float64)
    pk = float(np.max(np.abs(arr)))
    if pk < 1e-9:
        return arr
    return dsp.soft_clip(arr / pk, drive=drive)


def _place_grain_stereo(buf: np.ndarray, start_idx: int, grain_mono: np.ndarray, pan: float) -> None:
    """Accumulate a short mono grain into stereo buffer `buf` at `start_idx`."""
    n = buf.shape[0]
    if start_idx >= n:
        return
    m = min(len(grain_mono), n - start_idx)
    if m <= 0:
        return
    g = grain_mono[:m]
    p = float(np.clip(pan, -1.0, 1.0))
    ang = 0.25 * math.pi * (p + 1.0)
    buf[start_idx : start_idx + m, 0] += g * math.cos(ang)
    buf[start_idx : start_idx + m, 1] += g * math.sin(ang)


def _detuned_saw_stereo(
    freq: float | np.ndarray,
    t: np.ndarray,
    detune_cents: float = 7.0,
    harmonics: int = 16,
    rolloff: float = 0.85,
) -> np.ndarray:
    """3-voice lush stereo detuned band-limited sawtooth (L/C/R)."""
    ratio = 2.0 ** (float(detune_cents) / 1200.0)
    f = np.asarray(freq, dtype=np.float64)
    v_lo = dsp.saw_bandlimited(f / ratio, t, harmonics=harmonics, rolloff=rolloff)
    v_mid = dsp.saw_bandlimited(f, t, harmonics=harmonics, rolloff=rolloff)
    v_hi = dsp.saw_bandlimited(f * ratio, t, harmonics=harmonics, rolloff=rolloff)
    left = 0.55 * v_mid + 0.58 * v_lo + 0.18 * v_hi
    right = 0.55 * v_mid + 0.58 * v_hi + 0.18 * v_lo
    return np.stack([left, right], axis=1) * 0.72


# --------------------------------------------------------------------------- #
# 1. Demolition Stems                                                         #
# --------------------------------------------------------------------------- #
def _synth_demo(variant: int) -> np.ndarray:
    """Massive visceral demolition explosion (~1.65s)."""
    cfgs = [
        (1001, 132.0, 28.0, 1.00, 4200.0, 32),
        (1002, 126.0, 27.0, 1.07, 3850.0, 36),
        (1003, 138.0, 29.5, 0.93, 4550.0, 28),
    ]
    seed, sub_f0, sub_f1, crunch_scale, blast_fc_hi, n_debris = cfgs[variant]
    rng = np.random.default_rng(seed)

    dur = 1.65
    t = dsp.time_axis(dur)
    n = len(t)

    # 1) Sharp 18ms metallic crunch pre-transient (0..28 ms)
    crunch_env = dsp.attack_decay(t, 0.0022, 0.011)
    crunch_noise = dsp.bandpass(dsp.white_noise(n, rng), 900.0, 5600.0, order=2.0) * crunch_env
    crunch_modes_l = dsp.modal_bank(
        t,
        [f * crunch_scale for f in (840.0, 1410.0, 2180.0, 3240.0, 4420.0)],
        [0.022, 0.018, 0.014, 0.011, 0.008],
        [0.45, 0.38, 0.30, 0.22, 0.16],
        rng=rng,
        pitch_jitter=0.04,
    )
    crunch_modes_r = dsp.modal_bank(
        t,
        [f * crunch_scale for f in (860.0, 1370.0, 2240.0, 3150.0, 4560.0)],
        [0.021, 0.017, 0.013, 0.010, 0.008],
        [0.45, 0.38, 0.30, 0.22, 0.16],
        rng=rng,
        pitch_jitter=0.04,
    )
    crunch = _mono_to_stereo(crunch_noise * 0.85) + np.stack([crunch_modes_l, crunch_modes_r], axis=1) * 0.42
    crunch = dsp.soft_clip(crunch * 1.3, drive=1.5)

    # 2) Huge sub-bass shockwave drop (130 -> 28 Hz, starts at 14 ms)
    t0_sub = 0.014
    t_sub = np.maximum(t - t0_sub, 0.0)
    gate_sub = (t >= t0_sub).astype(np.float64)
    f_sub = sub_f1 + (sub_f0 - sub_f1) * np.exp(-t_sub / 0.145)
    sub_body = dsp.sine(f_sub, t) * dsp.attack_decay(t_sub, 0.0055, 0.46) * gate_sub
    sub_h2 = dsp.sine(2.0 * f_sub, t) * dsp.attack_decay(t_sub, 0.005, 0.18) * gate_sub
    sub_mono = dsp.soft_clip((sub_body + 0.30 * sub_h2) * 1.35, drive=1.55)
    sub_mono = dsp.lowpass(sub_mono, 185.0, order=2.5)
    sub = _mono_to_stereo(sub_mono) * 1.15

    # 3) Dense fiery broadband blast with time-varying sweep + soft saturation
    t0_bl = 0.015
    t_bl = np.maximum(t - t0_bl, 0.0)
    gate_bl = (t >= t0_bl).astype(np.float64)
    n_pink = _stereo_noise(n, rng, kind="pink", corr=0.35)
    n_brown = _stereo_noise(n, rng, kind="brown", corr=0.55)
    n_white = _stereo_noise(n, rng, kind="white", corr=0.15)
    blast_raw = 0.56 * n_pink + 0.38 * n_brown + 0.22 * n_white
    blast_env = (
        0.90 * dsp.attack_decay(t_bl, 0.006, 0.20)
        + 0.68 * dsp.attack_decay(t_bl, 0.042, 0.50)
    ) * gate_bl
    fc_blast = 210.0 + (blast_fc_hi - 210.0) * np.exp(-t_bl / 0.165)
    blast = _tv_resonant_lowpass(blast_raw * blast_env[:, None], fc_blast, q=1.18)
    blast = dsp.soft_clip(blast * 1.65, drive=1.80)
    blast = dsp.highpass(blast, 34.0, order=2.0)
    blast = dsp.eq_peak(blast, 210.0, q=1.4, gain_db=2.8)

    # 4) Crackling metallic debris spray (stereo)
    debris = np.zeros((n, 2), dtype=np.float64)
    for _ in range(n_debris):
        u = float(rng.random())
        onset_s = 0.024 + 0.58 * (u ** 1.65)
        start_idx = int(round(onset_s * SR))
        pan = float(rng.uniform(-0.88, 0.88))
        amp = float(rng.uniform(0.14, 0.42)) * math.exp(-onset_s / 0.38)
        g_dur = 0.075
        tg = dsp.time_axis(g_dur)
        if rng.random() < 0.58:
            # Metallic shrapnel ping
            f_base = float(rng.uniform(1100.0, 4400.0))
            grain = dsp.modal_bank(
                tg,
                [f_base, f_base * float(rng.uniform(1.38, 1.92))],
                [float(rng.uniform(0.010, 0.028)), float(rng.uniform(0.006, 0.016))],
                [0.75, 0.45],
                rng=rng,
            )
            grain *= np.clip(tg / 0.0012, 0.0, 1.0)
        else:
            # Crisp spark crackle
            gn = dsp.bandpass(dsp.white_noise(len(tg), rng), 2100.0, 7200.0, order=2.0)
            grain = gn * dsp.attack_decay(tg, 0.0008, float(rng.uniform(0.004, 0.012)))
        _place_grain_stereo(debris, start_idx, grain * amp, pan)
    debris = dsp.lowpass(debris, 8200.0, order=2.0)

    # Mix & wide stadium reverb boom (rt60=1.2)
    dry = 0.85 * crunch + 1.00 * sub + 0.92 * blast + 0.62 * debris
    wet = _stadium_space(
        dry,
        rt60=1.2,
        wet_mix=0.40,
        predelay_ms=14.0,
        damping_hz=2800.0,
        hp_wet_hz=55.0,
        seed=seed + 50,
    )
    out = dsp.highpass(wet, 24.0, order=2.0)
    out = _glue_clip(out, drive=1.30)
    return dsp.fade_io(out, fade_in_ms=1.5, fade_out_ms=160.0)


def _synth_demo_small(variant: int, is_local: bool) -> np.ndarray:
    """Secondary close-range metallic chassis shatter & spark burst (~0.65s)."""
    seed = (1101 if is_local else 1201) + variant
    rng = np.random.default_rng(seed)

    dur = 0.65
    t = dsp.time_axis(dur)
    n = len(t)
    pitch_scale = (1.00, 1.09)[variant] * (1.0 if is_local else 0.94)

    # Tight chassis crunch body
    f_thump = 56.0 + (165.0 * pitch_scale) * np.exp(-t / 0.032)
    thump = dsp.sine(f_thump, t) * dsp.attack_decay(t, 0.003 if is_local else 0.006, 0.062)
    thump = dsp.lowpass(dsp.soft_clip(thump * 1.3, drive=1.4), 320.0, order=2.0)

    crunch_n = _stereo_noise(n, rng, kind="pink", corr=0.25)
    crunch_n = dsp.bandpass(crunch_n, 480.0, 4600.0 if is_local else 3400.0, order=2.0)
    crunch_n *= dsp.attack_decay(t, 0.002 if is_local else 0.005, 0.055)[:, None]

    # Metallic panel shatter modal cluster
    base_modes = [680.0, 990.0, 1340.0, 1890.0, 2480.0, 3190.0, 3920.0, 4710.0]
    taus = [0.068, 0.058, 0.050, 0.042, 0.035, 0.028, 0.022, 0.018]
    amps = [0.36, 0.32, 0.30, 0.26, 0.22, 0.18, 0.15, 0.12]
    shatter_l = dsp.modal_bank(t, [f * pitch_scale for f in base_modes], taus, amps, rng=rng, pitch_jitter=0.05)
    shatter_r = dsp.modal_bank(t, [f * pitch_scale for f in base_modes], taus, amps, rng=rng, pitch_jitter=0.05)
    shatter = np.stack([shatter_l, shatter_r], axis=1) * np.clip(t / (0.0018 if is_local else 0.004), 0.0, 1.0)[:, None]

    # Stereo spark spray
    sparks = np.zeros((n, 2), dtype=np.float64)
    n_sparks = 26 if is_local else 20
    for _ in range(n_sparks):
        u = float(rng.random())
        onset_s = 0.006 + 0.34 * (u ** 1.5)
        start_idx = int(round(onset_s * SR))
        pan = float(rng.uniform(-0.85, 0.85))
        amp = float(rng.uniform(0.18, 0.45)) * math.exp(-onset_s / 0.19)
        tg = dsp.time_axis(0.045)
        if rng.random() < 0.48:
            f0 = float(rng.uniform(1600.0, 5200.0))
            g = dsp.modal_bank(tg, [f0, f0 * 1.61], [0.012, 0.007], [0.7, 0.4], rng=rng)
            g *= np.clip(tg / 0.0008, 0.0, 1.0)
        else:
            g = dsp.bandpass(dsp.white_noise(len(tg), rng), 2400.0, 7600.0, order=2.0)
            g *= dsp.attack_decay(tg, 0.0006, float(rng.uniform(0.003, 0.010)))
        _place_grain_stereo(sparks, start_idx, g * amp, pan)

    mix = _mono_to_stereo(thump * (0.64 if is_local else 0.48)) + crunch_n * 0.86 + shatter * 0.68 + sparks * 0.72
    mix = _glue_clip(mix, drive=1.40)
    if not is_local:
        mix = dsp.lowpass(mix, 6200.0, order=1.8)
    mix = _stadium_space(
        mix,
        rt60=0.45 if is_local else 0.68,
        wet_mix=0.22 if is_local else 0.36,
        predelay_ms=8.0 if is_local else 13.0,
        damping_hz=4500.0 if is_local else 3200.0,
        hp_wet_hz=150.0,
        seed=seed + 30,
    )
    mix = dsp.highpass(mix, 38.0, order=2.0)
    return dsp.fade_io(mix, fade_in_ms=1.0 if is_local else 1.8, fade_out_ms=80.0)


def _synth_demolish_stinger(variant: int) -> np.ndarray:
    """Punchy dark-cyber 2-note industrial synth/brass confirmation sting (~0.66s)."""
    seed = 1301 + variant
    rng = np.random.default_rng(seed)

    dur = 0.66
    t = dsp.time_axis(dur)
    n = len(t)

    # D3 -> A3+D4 authoritative Obsidian industrial power hit
    t2 = 0.092 if variant == 0 else 0.084
    d2, d3, a3, d4, a4 = 73.42, 146.83, 220.00, 293.66, 440.00

    # Note 1: tight percussive D3 + D2 stab
    env1 = dsp.attack_decay(t, 0.004, 0.058) * np.clip((t2 + 0.015 - t) / 0.015, 0.0, 1.0)
    n1_saw = _detuned_saw_stereo(d3, t, detune_cents=7.5, harmonics=14, rolloff=0.88)
    n1_sub = _mono_to_stereo(dsp.sine(d2, t) * 0.52)
    fm1_idx = 1.6 * np.exp(-t / 0.024)
    n1_fm = _mono_to_stereo(np.sin(2.0 * math.pi * d3 * t + fm1_idx * np.sin(2.0 * math.pi * 2.0 * d3 * t)))
    note1 = (0.72 * n1_saw + n1_sub + 0.28 * n1_fm) * env1[:, None]

    # Note 2: authoritative A3 + D4 power hit with dark D2 anchor
    t_b = np.maximum(t - t2, 0.0)
    gate2 = (t >= t2).astype(np.float64)
    env2 = dsp.attack_decay(t_b, 0.005, 0.21) * gate2
    scoop2 = 1.0 - 0.010 * np.exp(-t_b / 0.020)
    n2_a3 = _detuned_saw_stereo(a3 * scoop2, t, detune_cents=8.0, harmonics=15, rolloff=0.86)
    n2_d4 = _detuned_saw_stereo(d4 * scoop2, t, detune_cents=6.5, harmonics=14, rolloff=0.92)
    n2_sub = _mono_to_stereo(dsp.sine(d2, t) * 0.58 * dsp.attack_decay(t_b, 0.005, 0.24) * gate2)
    fm2_idx = (1.8 if variant == 0 else 2.1) * np.exp(-t_b / 0.030)
    n2_fm = _mono_to_stereo(
        np.sin(2.0 * math.pi * d4 * t_b + fm2_idx * np.sin(2.0 * math.pi * 1.5 * d4 * t_b))
    ) * env2[:, None]
    note2 = (0.64 * n2_a3 + 0.62 * n2_d4) * env2[:, None] + n2_sub + 0.22 * n2_fm

    # Dynamic brass/industrial filter envelope snapping open on each hit
    fc1 = 780.0 + 3100.0 * np.exp(-t / 0.042)
    fc2 = 820.0 + (3400.0 if variant == 0 else 3800.0) * np.exp(-t_b / 0.095)
    fc = np.where(t < t2, fc1, fc2)
    synth = _tv_resonant_lowpass(note1 + note2, fc, q=1.55)
    synth = dsp.soft_clip(synth * 1.35, drive=1.45)

    # Crisp tactile industrial onset clicks
    clk_n = dsp.bandpass(dsp.white_noise(n, rng), 1500.0, 5200.0, order=2.0)
    clk_env = dsp.attack_decay(t, 0.0008, 0.006) + 1.15 * dsp.attack_decay(t_b, 0.0008, 0.008) * gate2
    clicks = _mono_to_stereo(clk_n * clk_env * 0.30)

    # Short shimmering metallic tail on Note 2
    shim_freqs = [a4, d4 * 2.0, a4 * 2.0] if variant == 0 else [a4, d4 * 2.0, 659.25 * 2.0]
    shim_l = dsp.modal_bank(t_b, shim_freqs, [0.16, 0.14, 0.10], [0.22, 0.18, 0.11], rng=rng, pitch_jitter=0.004)
    shim_r = dsp.modal_bank(t_b, shim_freqs, [0.16, 0.14, 0.10], [0.22, 0.18, 0.11], rng=rng, pitch_jitter=0.004)
    shimmer = np.stack([shim_l, shim_r], axis=1) * (np.clip(t_b / 0.006, 0.0, 1.0) * gate2)[:, None]

    mix = synth + clicks + 0.38 * shimmer
    mix = _stadium_space(
        mix,
        rt60=0.48,
        wet_mix=0.26,
        predelay_ms=10.0,
        damping_hz=4200.0,
        hp_wet_hz=140.0,
        seed=seed + 19,
    )
    mix = dsp.highpass(mix, 38.0, order=2.0)
    mix = _glue_clip(mix, drive=1.22)
    return dsp.fade_io(mix, fade_in_ms=1.5, fade_out_ms=85.0)


# --------------------------------------------------------------------------- #
# 2. Boost Pad Stems                                                          #
# --------------------------------------------------------------------------- #
def _synth_pad_pickup(variant: int) -> np.ndarray:
    """Iconic big 100-boost pad pickup (~0.48s): glowing dual-harmonic swell + chime onset."""
    seed = 2001 + variant
    rng = np.random.default_rng(seed)

    dur = 0.48
    t = dsp.time_axis(dur)
    n = len(t)

    # Unified luminous D-power harmonic core with subtle variant texture
    d4, a4, d5, a5, d6 = 293.66, 440.00, 587.33, 880.00, 1174.66
    glide_tau = (0.056, 0.048, 0.062)[variant]
    swell_att = (0.042, 0.036, 0.048)[variant]
    detune_hz = (2.2, 2.8, 3.4)[variant]

    # 1) Crisp tactile chime onset
    chime_freqs = [d5, a5, d6, a5 * 2.0, d6 * 2.0]
    chime_l = dsp.modal_bank(
        t, chime_freqs, [0.075, 0.062, 0.048, 0.032, 0.022], [0.42, 0.36, 0.28, 0.20, 0.14], rng=rng, pitch_jitter=0.003
    )
    chime_r = dsp.modal_bank(
        t, chime_freqs, [0.075, 0.062, 0.048, 0.032, 0.022], [0.42, 0.36, 0.28, 0.20, 0.14], rng=rng, pitch_jitter=0.003
    )
    chime = np.stack([chime_l, chime_r], axis=1) * np.clip(t / 0.0018, 0.0, 1.0)[:, None]
    snap = _mono_to_stereo(
        dsp.bandpass(dsp.white_noise(n, rng), 2600.0, 6800.0, order=2.0) * dsp.attack_decay(t, 0.001, 0.008) * 0.26
    )

    # 2) Dual-harmonic power-up swell (warm root + fifth + octave shimmer rising cleanly)
    glide = 1.0 - 0.24 * np.exp(-t / glide_tau)
    body_env = dsp.attack_decay(t, swell_att, 0.145)
    shim_env = dsp.attack_decay(t, swell_att * 1.35, 0.155)

    root_core = 0.65 * dsp.sine(d4 * glide, t) + 0.35 * dsp.triangle(d4 * glide, t, harmonics=5)
    sub_warm = (0.32 if variant == 2 else 0.22) * dsp.sine((d4 * 0.5) * glide, t) * dsp.attack_decay(t, 0.028, 0.13)
    fifth_l = 0.60 * dsp.sine((a4 - detune_hz * 0.5) * glide, t) + 0.30 * dsp.triangle(a4 * glide, t, harmonics=5)
    fifth_r = 0.60 * dsp.sine((a4 + detune_hz * 0.5) * glide, t) + 0.30 * dsp.triangle(a4 * glide, t, harmonics=5)

    oct_l = dsp.sine((d5 - detune_hz) * glide, t) + 0.55 * dsp.sine((a5 + detune_hz * 0.8) * glide, t)
    oct_r = dsp.sine((d5 + detune_hz) * glide, t) + 0.55 * dsp.sine((a5 - detune_hz * 0.8) * glide, t)
    if variant == 1:
        oct_l += 0.32 * dsp.sine((d6 - 3.0) * glide, t)
        oct_r += 0.32 * dsp.sine((d6 + 3.0) * glide, t)

    body = _mono_to_stereo(root_core * body_env + sub_warm) + np.stack([fifth_l, fifth_r], axis=1) * (0.58 * body_env)[:, None]
    shimmer = np.stack([oct_l, oct_r], axis=1) * (0.34 * shim_env)[:, None]

    # 3) Silky rising energy air-whoosh
    air_raw = _stereo_noise(n, rng, kind="pink", corr=0.20)
    air_env = dsp.attack_decay(t, 0.045, 0.115)
    fc_air = 750.0 + 3400.0 * (1.0 - np.exp(-t / 0.095)) * np.exp(-t / 0.30)
    air = _tv_resonant_lowpass(air_raw * air_env[:, None], fc_air, q=1.35)
    air = dsp.highpass(air, 480.0, order=2.0) * 0.26

    mix = 0.62 * chime + snap + 0.80 * body + shimmer + air
    mix = _stadium_space(
        mix,
        rt60=0.38,
        wet_mix=0.22,
        predelay_ms=9.0,
        damping_hz=5800.0,
        hp_wet_hz=200.0,
        seed=seed + 13,
    )
    mix = dsp.highpass(mix, 80.0, order=2.0)
    mix = dsp.lowpass(mix, 9500.0, order=2.0)
    return dsp.fade_io(mix, fade_in_ms=1.5, fade_out_ms=65.0)


def _synth_pad_pickup_small(variant: int) -> np.ndarray:
    """Quick, ultra-clean high-tech pill pickup blip (~0.20s) for joyful pad chaining."""
    seed = 2101 + variant
    rng = np.random.default_rng(seed)

    dur = 0.20
    t = dsp.time_axis(dur)
    n = len(t)

    # Harmonious D-pentatonic/power upward chirps so chaining 3-4 pads feels effortless
    pairs = [
        (587.33, 880.00),   # D5 -> A5
        (659.25, 987.77),   # E5 -> B5
        (587.33, 1174.66),  # D5 -> D6
    ]
    f0, f1 = pairs[variant]

    # Brisk crystalline pitch chirp
    f_curve = f1 - (f1 - f0) * np.exp(-t / 0.024)
    env_main = dsp.attack_decay(t, 0.0022, 0.048)
    env_over = dsp.attack_decay(t, 0.0018, 0.028)

    # Clean stereo shimmer pair + warm octave-below anchor
    core_l = dsp.sine(f_curve - 2.0, t) + 0.28 * dsp.triangle(f_curve, t, harmonics=4)
    core_r = dsp.sine(f_curve + 2.0, t) + 0.28 * dsp.triangle(f_curve, t, harmonics=4)
    over_l = dsp.sine(2.0 * f_curve + 3.0, t) * env_over
    over_r = dsp.sine(2.0 * f_curve - 3.0, t) * env_over
    under = dsp.sine(0.5 * f_curve, t) * dsp.attack_decay(t, 0.003, 0.042)

    # Tiny crystalline tactile onset
    tick = dsp.bandpass(dsp.white_noise(n, rng), 3000.0, 6800.0, order=2.0) * dsp.attack_decay(t, 0.0006, 0.0045)

    mix = (
        np.stack([core_l, core_r], axis=1) * (0.72 * env_main)[:, None]
        + np.stack([over_l, over_r], axis=1) * 0.28
        + _mono_to_stereo(under * 0.34 + tick * 0.22)
    )
    mix = _stadium_space(
        mix,
        rt60=0.24,
        wet_mix=0.16,
        predelay_ms=6.0,
        damping_hz=6200.0,
        hp_wet_hz=260.0,
        seed=seed + 7,
    )
    mix = dsp.highpass(mix, 140.0, order=2.0)
    mix = dsp.lowpass(mix, 7800.0, order=2.0)
    return dsp.fade_io(mix, fade_in_ms=1.0, fade_out_ms=34.0)


def _synth_pad_respawn_loop() -> np.ndarray:
    """Subtle, clean futuristic plasma-orb charging hum (~1.60s seamless loop)."""
    rng = np.random.default_rng(2201)

    loop_dur = 1.60
    cf_sec = 0.25
    pad_sec = 0.15
    raw_dur = loop_dur + cf_sec + 2.0 * pad_sec
    t = dsp.time_axis(raw_dur)
    n = len(t)

    # Exact integer multiples of 1 / loop_dur (= 0.625 Hz) so tonal phase aligns seamlessly
    f_unit = 1.0 / loop_dur
    f_root = 235.0 * f_unit   # 146.875 Hz (~D3)
    f_fifth = 352.0 * f_unit  # 220.000 Hz (A3)
    f_oct = 470.0 * f_unit    # 293.750 Hz (~D4)
    f_hi5 = 704.0 * f_unit    # 440.000 Hz (A4)
    f_hi8 = 940.0 * f_unit    # 587.500 Hz (~D5)

    # Smooth integer-cycle breathing LFOs (2, 3, and 1 cycles per 1.60 s)
    breath = 0.86 + 0.14 * np.sin(2.0 * math.pi * (2.0 * f_unit) * t)
    shimmer_lfo_l = 0.78 + 0.22 * np.sin(2.0 * math.pi * (1.0 * f_unit) * t)
    shimmer_lfo_r = 0.78 + 0.22 * np.sin(2.0 * math.pi * (1.0 * f_unit) * t + 0.65 * math.pi)
    pulse_lfo = 0.82 + 0.18 * np.sin(2.0 * math.pi * (3.0 * f_unit) * t)

    core = (
        0.62 * dsp.sine(f_root, t)
        + 0.34 * dsp.triangle(f_fifth, t, harmonics=4)
        + 0.26 * dsp.sine(f_oct, t)
    ) * breath
    upper_l = (0.18 * dsp.sine(f_hi5, t, phase=0.2) + 0.10 * dsp.sine(f_hi8, t, phase=0.7)) * shimmer_lfo_l
    upper_r = (0.18 * dsp.sine(f_hi5, t, phase=1.4) + 0.10 * dsp.sine(f_hi8, t, phase=2.1)) * shimmer_lfo_r

    # Subtle filtered plasma air-hum
    air = _stereo_noise(n, rng, kind="pink", corr=0.20)
    air = dsp.bandpass(air, 440.0, 2100.0, order=2.0) * (0.13 * pulse_lfo)[:, None]

    sig = _mono_to_stereo(core) + np.stack([upper_l, upper_r], axis=1) + air
    sig = dsp.lowpass(sig, 3800.0, order=2.0)
    sig = dsp.highpass(sig, 65.0, order=2.0)

    # Discard FFT filter edge padding, then apply equal-power seamless loop crossfade
    n_pad = int(round(pad_sec * SR))
    n_needed = int(round((loop_dur + cf_sec) * SR))
    trimmed = sig[n_pad : n_pad + n_needed]
    return dsp.make_seamless_loop(trimmed, crossfade_sec=cf_sec, sr=SR)


def _synth_pad_respawn_end(variant: int) -> np.ndarray:
    """Crisp crystalline energy-orb pop/bloom (~0.32s) signaling pad is ready."""
    seed = 2301 + variant
    rng = np.random.default_rng(seed)

    dur = 0.32
    t = dsp.time_axis(dur)
    n = len(t)

    # 1) Energy-orb pop impulse (fast upward bubble-pop)
    f_pop = 660.0 - 440.0 * np.exp(-t / 0.0085)
    pop = dsp.sine(f_pop, t) * dsp.attack_decay(t, 0.0018, 0.017)
    snap = dsp.bandpass(dsp.white_noise(n, rng), 2000.0, 5600.0, order=2.0) * dsp.attack_decay(t, 0.0008, 0.006)

    # 2) Crystalline harmonic bloom chord
    if variant == 0:
        freqs = [587.33, 880.00, 1174.66, 1760.00, 2349.32]
    else:
        freqs = [587.33, 880.00, 1318.51, 1760.00, 2637.02]
    taus = [0.105, 0.092, 0.076, 0.052, 0.032]
    amps = [0.40, 0.34, 0.28, 0.18, 0.10]
    t_b = np.maximum(t - 0.005, 0.0)
    bloom_att = np.clip(t_b / 0.006, 0.0, 1.0) * (t >= 0.005).astype(np.float64)
    bl_l = dsp.modal_bank(t_b, freqs, taus, amps, rng=rng, pitch_jitter=0.003) * bloom_att
    bl_r = dsp.modal_bank(t_b, freqs, taus, amps, rng=rng, pitch_jitter=0.003) * bloom_att

    # 3) Warm orb settle body (D4)
    warm = dsp.triangle(293.66, t, harmonics=5) * dsp.attack_decay(t, 0.005, 0.082)

    mix = _mono_to_stereo(0.62 * pop + 0.26 * snap + 0.42 * warm) + np.stack([bl_l, bl_r], axis=1) * 0.85
    mix = _stadium_space(
        mix,
        rt60=0.35,
        wet_mix=0.24,
        predelay_ms=8.0,
        damping_hz=6000.0,
        hp_wet_hz=220.0,
        seed=seed + 11,
    )
    mix = dsp.highpass(mix, 110.0, order=2.0)
    mix = dsp.lowpass(mix, 9000.0, order=2.0)
    return dsp.fade_io(mix, fade_in_ms=1.0, fade_out_ms=48.0)


# --------------------------------------------------------------------------- #
# 3. Goal Celebration Stems                                                   #
# --------------------------------------------------------------------------- #
def _synth_goal_explosion_default(variant: int) -> np.ndarray:
    """Colossal arena-shaking goal shockwave (~2.40s)."""
    seed = 3001 + variant
    rng = np.random.default_rng(seed)

    dur = 2.40
    t = dsp.time_axis(dur)
    n = len(t)

    sub_f0, sub_f1 = (110.0, 26.0) if variant == 0 else (116.0, 25.0)
    wave_fc_hi = 4800.0 if variant == 0 else 5300.0

    # 1) Crisp impact snap (0..28 ms)
    snap_hi = dsp.highpass(dsp.white_noise(n, rng), 1400.0, order=2.0) * dsp.attack_decay(t, 0.0012, 0.012)
    snap_mid = dsp.bandpass(dsp.pink_noise(n, rng), 450.0, 2600.0, order=2.0) * dsp.attack_decay(t, 0.0015, 0.018)
    snap_ring = dsp.modal_bank(
        t, [760.0, 1480.0, 2650.0], [0.025, 0.018, 0.012], [0.35, 0.28, 0.20], rng=rng, pitch_jitter=0.04
    )
    snap = _mono_to_stereo(0.68 * snap_hi + 0.75 * snap_mid + 0.35 * snap_ring)

    # 2) Tectonic sub-bass boom (110 -> 26 Hz)
    t0_sub = 0.009
    t_s = np.maximum(t - t0_sub, 0.0)
    gate_s = (t >= t0_sub).astype(np.float64)
    f_sub = sub_f1 + (sub_f0 - sub_f1) * np.exp(-t_s / 0.24)
    sub_core = dsp.sine(f_sub, t) * dsp.attack_decay(t_s, 0.007, 0.72) * gate_s
    sub_h2 = dsp.sine(2.0 * f_sub, t) * dsp.attack_decay(t_s, 0.006, 0.28) * gate_s
    sub_mono = dsp.lowpass(dsp.soft_clip((sub_core + 0.32 * sub_h2) * 1.4, drive=1.65), 165.0, order=2.5)
    sub = _mono_to_stereo(sub_mono) * 1.18

    # 3) Sweeping molten energy wave (rich noise + pitch-falling thick plasma roar)
    t0_w = 0.014
    t_w = np.maximum(t - t0_w, 0.0)
    gate_w = (t >= t0_w).astype(np.float64)
    w_noise = (
        0.55 * _stereo_noise(n, rng, kind="pink", corr=0.30)
        + 0.40 * _stereo_noise(n, rng, kind="brown", corr=0.50)
        + 0.22 * _stereo_noise(n, rng, kind="white", corr=0.15)
    )
    f_molten = 73.42 + 73.42 * np.exp(-t_w / 0.38)
    w_synth = _detuned_saw_stereo(f_molten, t, detune_cents=10.0, harmonics=14, rolloff=0.92)
    wave_env = (
        0.85 * dsp.attack_decay(t_w, 0.010, 0.30)
        + 0.75 * dsp.attack_decay(t_w, 0.065, 0.68)
    ) * gate_w
    fc_wave = 240.0 + (wave_fc_hi - 240.0) * np.exp(-t_w / 0.38)
    wave = _tv_resonant_lowpass((0.78 * w_noise + 0.42 * w_synth) * wave_env[:, None], fc_wave, q=1.45)
    wave = dsp.soft_clip(wave * 1.55, drive=1.70)
    wave = dsp.highpass(wave, 34.0, order=2.0)

    # 4) Sparkling high-energy debris burst (stereo cascade)
    sparks = np.zeros((n, 2), dtype=np.float64)
    n_sparks = 52
    for _ in range(n_sparks):
        u = float(rng.random())
        onset_s = 0.028 + 1.18 * (u ** 1.75)
        start_idx = int(round(onset_s * SR))
        pan = float(rng.uniform(-0.92, 0.92))
        amp = float(rng.uniform(0.12, 0.36)) * math.exp(-onset_s / 0.62)
        tg = dsp.time_axis(0.095)
        if rng.random() < 0.55:
            # High-energy crystalline/metallic debris sparkle
            f0 = float(rng.uniform(1350.0, 5800.0))
            g = dsp.modal_bank(
                tg,
                [f0, f0 * float(rng.uniform(1.45, 2.02))],
                [float(rng.uniform(0.014, 0.042)), float(rng.uniform(0.008, 0.022))],
                [0.72, 0.42],
                rng=rng,
            )
            g *= np.clip(tg / 0.0014, 0.0, 1.0)
        else:
            # Plasma crackle
            g = dsp.bandpass(dsp.white_noise(len(tg), rng), 2400.0, 8200.0, order=2.0)
            g *= dsp.attack_decay(tg, 0.0008, float(rng.uniform(0.004, 0.014)))
        _place_grain_stereo(sparks, start_idx, g * amp, pan)
    sparks = dsp.lowpass(sparks, 8800.0, order=2.0)

    # 5) Stadium reflections + lush stadium hall reverb tail (rt60=1.5)
    dry = 0.82 * snap + 1.00 * sub + 0.92 * wave + 0.62 * sparks
    echoed = _stadium_echo(dry, [(210.0, 0.16, -0.35), (390.0, 0.10, 0.35)], lp_hz=1600.0)
    wet = _stadium_space(
        echoed,
        rt60=1.5,
        wet_mix=0.45,
        predelay_ms=18.0,
        damping_hz=3200.0,
        hp_wet_hz=50.0,
        seed=seed + 41,
    )
    out = dsp.highpass(wet, 22.0, order=2.0)
    out = _glue_clip(out, drive=1.28)
    return dsp.fade_io(out, fade_in_ms=1.5, fade_out_ms=240.0)


def _synth_goal_explosion(variant: int) -> np.ndarray:
    """Secondary cinematic harmonic swell + filtered cheering/roar air-rush layer (~2.20s)."""
    seed = 3101 + variant
    rng = np.random.default_rng(seed)

    dur = 2.20
    t = dsp.time_axis(dur)
    n = len(t)

    # 1) Cinematic Obsidian harmonic swell (D-power-9th: D3 + A3 + D4 + E4 + A4)
    chord_notes = [146.83, 220.00, 293.66, 329.63, 440.00]
    chord_gains = [0.55, 0.50, 0.46, 0.28, 0.36]
    if variant == 1:
        chord_notes.append(587.33)
        chord_gains.append(0.24)

    pad = np.zeros((n, 2), dtype=np.float64)
    for idx_n, (f_note, g_note) in enumerate(zip(chord_notes, chord_gains)):
        det = 7.5 + 1.2 * idx_n
        v_saw = _detuned_saw_stereo(f_note, t, detune_cents=det, harmonics=12, rolloff=1.05)
        v_tri = _mono_to_stereo(dsp.triangle(f_note, t, harmonics=5))
        pad += (0.68 * v_saw + 0.32 * v_tri) * g_note

    swell_env = dsp.attack_decay(t, 0.22 if variant == 0 else 0.18, 0.72)
    fc_pad = 480.0 + 2250.0 * np.sin(np.clip(t / 0.75, 0.0, 1.0) * math.pi * 0.5) * np.exp(-np.maximum(t - 0.35, 0.0) / 0.85)
    pad = _tv_resonant_lowpass(pad * swell_env[:, None], fc_pad, q=1.15)

    # 2) Filtered stadium crowd roar & air-rush excitement layer
    roar_env = dsp.attack_decay(t, 0.14, 0.88)
    undul_l = 0.86 + 0.08 * np.sin(2.0 * math.pi * 2.1 * t + 0.4) + 0.06 * np.sin(2.0 * math.pi * 5.3 * t)
    undul_r = 0.86 + 0.08 * np.sin(2.0 * math.pi * 2.3 * t + 1.9) + 0.06 * np.sin(2.0 * math.pi * 4.9 * t + 1.1)
    undul = np.stack([undul_l, undul_r], axis=1)

    crowd_low = dsp.bandpass(_stereo_noise(n, rng, kind="pink", corr=0.25), 340.0, 820.0, order=2.0)
    crowd_mid = dsp.bandpass(_stereo_noise(n, rng, kind="pink", corr=0.12), 950.0, 2150.0, order=2.0)
    crowd_air = dsp.bandpass(_stereo_noise(n, rng, kind="pink", corr=0.10), 2500.0, 5600.0, order=2.0)
    crowd = (0.48 * crowd_low + 0.62 * crowd_mid + 0.32 * crowd_air) * roar_env[:, None] * undul

    # 3) Rising celebratory air-shimmer sweep
    wash_raw = _stereo_noise(n, rng, kind="pink", corr=0.18)
    wash_env = dsp.attack_decay(t, 0.08, 0.36)
    fc_wash = 650.0 + 3400.0 * (1.0 - np.exp(-t / 0.28)) * np.exp(-t / 0.95)
    wash = _tv_resonant_lowpass(wash_raw * wash_env[:, None], fc_wash, q=1.3)
    wash = dsp.highpass(wash, 420.0, order=2.0)

    # Delicate upper harmonic bloom
    t_sh = np.maximum(t - 0.08, 0.0)
    sh_att = np.clip(t_sh / 0.14, 0.0, 1.0) * (t >= 0.08).astype(np.float64)
    sh_l = dsp.modal_bank(t_sh, [880.0, 1174.66, 1318.51], [0.55, 0.48, 0.38], [0.22, 0.18, 0.12], rng=rng, pitch_jitter=0.004) * sh_att
    sh_r = dsp.modal_bank(t_sh, [880.0, 1174.66, 1318.51], [0.55, 0.48, 0.38], [0.22, 0.18, 0.12], rng=rng, pitch_jitter=0.004) * sh_att

    mix = 0.78 * pad + 0.78 * crowd + 0.34 * wash + 0.32 * np.stack([sh_l, sh_r], axis=1)
    # Keep sub-bass clear so it layers cleanly with `goal_explosion_default`
    mix = dsp.highpass(mix, 105.0, order=2.0)
    mix = _stadium_space(
        mix,
        rt60=1.4,
        wet_mix=0.42,
        predelay_ms=16.0,
        damping_hz=3800.0,
        hp_wet_hz=140.0,
        seed=seed + 29,
    )
    return dsp.fade_io(mix, fade_in_ms=8.0, fade_out_ms=240.0)


def _synth_goal_horn(variant: int) -> np.ndarray:
    """Deep, authoritative stadium brass/foghorn power chord (~1.90s)."""
    seed = 3201 + variant
    rng = np.random.default_rng(seed)

    dur = 1.90
    t = dsp.time_axis(dur)
    n = len(t)

    # Deep stadium brass power chord: D2 + A2 + D3 (+ warm A3 upper brass weight)
    notes = [73.42, 110.00, 146.83, 220.00]
    gains = [0.78, 0.62, 0.70, 0.24] if variant == 0 else [0.82, 0.66, 0.68, 0.28]
    detunes = [7.5, 8.5, 6.8, 9.0] if variant == 0 else [9.5, 10.5, 8.2, 11.0]

    # Authentic brass lip-attack pitch scoop + subtle slow vibrato
    scoop = 1.0 - 0.014 * np.exp(-t / 0.032)
    vib_depth = 0.0032 * np.clip((t - 0.18) / 0.30, 0.0, 1.0)
    vib = 1.0 + vib_depth * np.sin(2.0 * math.pi * (4.6 if variant == 0 else 4.9) * t)
    pitch_mod = scoop * vib

    brass = np.zeros((n, 2), dtype=np.float64)
    for f0, g, det in zip(notes, gains, detunes):
        brass += _detuned_saw_stereo(f0 * pitch_mod, t, detune_cents=det, harmonics=18, rolloff=0.82) * g

    # Main horn amplitude envelope (bold blast + majestic release into stadium echo)
    env = dsp.adsr(t, a=0.038, d=0.14, s_lvl=0.88, r=0.72)
    # Trim active horn body smoothly before echo tail so arena echo rings out naturally
    horn_gate = np.where(t < 1.05, 1.0, np.exp(-(t - 1.05) / 0.16))
    if variant == 1:
        # Subtle brass flare/accent swell mid-blast for dramatic second variant
        flare = 1.0 - 0.18 * np.exp(-((t - 0.30) / 0.065) ** 2) + 0.10 * np.exp(-((t - 0.50) / 0.09) ** 2)
        env = env * flare
    amp_env = env * horn_gate

    # Subtle pressurized air-column breath grit
    breath = dsp.bandpass(_stereo_noise(n, rng, kind="pink", corr=0.35), 650.0, 2400.0, order=2.0)
    brass_in = (brass + 0.14 * breath) * amp_env[:, None]

    # Warm resonant brass lowpass sweep: 450 -> 1800 -> 900 Hz
    t_rise = np.clip(t / 0.16, 0.0, 1.0)
    rise_curve = 0.5 * (1.0 - np.cos(math.pi * t_rise))
    fall_curve = np.exp(-np.maximum(t - 0.24, 0.0) / 0.42)
    fc_horn = np.where(
        t < 0.16,
        450.0 + (1800.0 - 450.0) * rise_curve,
        900.0 + (1800.0 - 900.0) * fall_curve,
    )
    horn = _tv_resonant_lowpass(brass_in, fc_horn, q=1.75)

    # Brass warmth, chest weight & subtle saturation
    horn = _glue_clip(horn, drive=1.45)
    horn = dsp.eq_peak(horn, 250.0, q=1.5, gain_db=2.8)
    horn = dsp.highpass(horn, 34.0, order=2.0)

    # Huge stadium slapback echo + arena hall reverb
    echoed = _stadium_echo(
        horn,
        taps=[(220.0, 0.26, -0.36), (430.0, 0.16, 0.38), (660.0, 0.09, -0.22)],
        lp_hz=1650.0,
    )
    wet = _stadium_space(
        echoed,
        rt60=1.35,
        wet_mix=0.42,
        predelay_ms=22.0,
        damping_hz=2600.0,
        hp_wet_hz=90.0,
        seed=seed + 37,
    )
    return dsp.fade_io(wet, fade_in_ms=3.0, fade_out_ms=190.0)


# --------------------------------------------------------------------------- #
# Public Generator Entrypoint                                                 #
# --------------------------------------------------------------------------- #
def generate(out_dir: Path) -> dict[str, dict]:
    """Synthesize all demolition, boost pad, and goal celebration WAV stems.

    Writes 44.1 kHz 16-bit PCM WAV files into `out_dir` and returns manifest
    metadata `{key: {"files": [...], "category": ..., "gain": ..., "loop": bool}}`.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}

    def _emit_variants(
        key: str,
        count: int,
        category: str,
        gain: float,
        synth_fn,
        *,
        target_db: float = -1.5,
        loop: bool = False,
    ) -> None:
        files: list[str] = []
        for idx in range(count):
            fname = f"{key}.wav" if (loop and count == 1) else f"{key}_{idx + 1:02d}.wav"
            audio = synth_fn(idx)
            dsp.save_wav(out_path / fname, audio, target_db=target_db, sr=SR)
            files.append(fname)
        manifest[key] = {
            "files": files,
            "category": category,
            "gain": float(gain),
            "loop": bool(loop),
        }

    # Demolition stems
    _emit_variants("demo", 3, "vol_demo", 1.0, _synth_demo, target_db=-1.0)
    _emit_variants(
        "demo_small_local",
        2,
        "vol_demo",
        0.85,
        lambda i: _synth_demo_small(i, is_local=True),
        target_db=-1.5,
    )
    _emit_variants(
        "demo_small_other",
        2,
        "vol_demo",
        0.70,
        lambda i: _synth_demo_small(i, is_local=False),
        target_db=-2.0,
    )
    _emit_variants("demolish_stinger", 2, "vol_demo", 0.85, _synth_demolish_stinger, target_db=-1.5)

    # Boost pad stems
    _emit_variants("pad_pickup", 3, "vol_boost", 0.88, _synth_pad_pickup, target_db=-1.8)
    _emit_variants("pad_pickup_small", 3, "vol_boost", 0.80, _synth_pad_pickup_small, target_db=-2.2)
    _emit_variants(
        "pad_respawn_loop",
        1,
        "vol_boost",
        0.40,
        lambda _i: _synth_pad_respawn_loop(),
        target_db=-3.5,
        loop=True,
    )
    _emit_variants("pad_respawn_end", 2, "vol_boost", 0.75, _synth_pad_respawn_end, target_db=-2.0)

    # Goal celebration stems
    _emit_variants("goal_explosion_default", 2, "vol_demo", 1.0, _synth_goal_explosion_default, target_db=-1.0)
    _emit_variants("goal_explosion", 2, "vol_demo", 0.88, _synth_goal_explosion, target_db=-1.8)
    _emit_variants("goal_horn", 2, "vol_demo", 0.85, _synth_goal_horn, target_db=-1.2)

    return manifest
