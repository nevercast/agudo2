"""Pure-NumPy 44.1 kHz studio DSP toolkit for authoring original Rocket-League-replacement sound stems.

Zero external dependencies beyond NumPy + stdlib `wave`. Designed so multiple sound-designer modules
can craft rich, layered, non-fatiguing stereo/mono stems with consistent loudness and clean tails.
"""
from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np

SR: int = 44100


def time_axis(dur: float, sr: int = SR) -> np.ndarray:
    """Return float64 time array [0, dur) of length round(dur * sr)."""
    n = max(1, int(round(float(dur) * sr)))
    return np.arange(n, dtype=np.float64) / float(sr)


# --------------------------------------------------------------------------- #
# Oscillators, Sweeps & Noise                                                 #
# --------------------------------------------------------------------------- #
def sine(freq: float | np.ndarray, t: np.ndarray, phase: float = 0.0) -> np.ndarray:
    if np.ndim(freq) == 0:
        return np.sin(2.0 * math.pi * float(freq) * t + phase)
    f = np.asarray(freq, dtype=np.float64)
    ph = 2.0 * math.pi * np.cumsum(f) / float(SR) + phase
    return np.sin(ph)


def exp_sweep(f0: float, f1: float, t: np.ndarray, phase: float = 0.0) -> np.ndarray:
    """Exponential frequency sweep from f0 to f1 over t."""
    dur = max(float(t[-1]) if len(t) > 1 else 1.0 / SR, 1e-6)
    u = np.clip(t / dur, 0.0, 1.0)
    f = float(f0) * ((float(f1) / max(float(f0), 1e-3)) ** u)
    return sine(f, t, phase=phase)


def saw_bandlimited(freq: float | np.ndarray, t: np.ndarray, harmonics: int = 12, rolloff: float = 1.0) -> np.ndarray:
    """Warm band-limited sawtooth (additive harmonics, zero aliasing)."""
    f = np.asarray(freq, dtype=np.float64)
    ph = (2.0 * math.pi * float(f) * t) if f.ndim == 0 else (2.0 * math.pi * np.cumsum(f) / float(SR))
    out = np.zeros_like(t, dtype=np.float64)
    nyq = 0.45 * SR
    f_max = float(np.max(f)) if f.ndim > 0 else float(f)
    for k in range(1, harmonics + 1):
        if k * f_max >= nyq:
            break
        out += ((-1.0) ** (k + 1)) * np.sin(k * ph) / (float(k) ** rolloff)
    return out * (2.0 / math.pi)


def triangle(freq: float | np.ndarray, t: np.ndarray, harmonics: int = 7) -> np.ndarray:
    f = np.asarray(freq, dtype=np.float64)
    ph = (2.0 * math.pi * float(f) * t) if f.ndim == 0 else (2.0 * math.pi * np.cumsum(f) / float(SR))
    out = np.zeros_like(t, dtype=np.float64)
    for i in range(harmonics):
        k = 2 * i + 1
        out += ((-1.0) ** i) * np.sin(k * ph) / float(k * k)
    return out * (8.0 / (math.pi * math.pi))


def white_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n).astype(np.float64)


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f spectral slope noise via FFT shaping."""
    x = rng.standard_normal(n).astype(np.float64)
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    scale[0] = 0.0
    y = np.fft.irfft(X * scale, n=n)
    mx = float(np.max(np.abs(y)))
    return y / max(mx, 1e-9)


def brown_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f^2 deep rumble noise via FFT shaping."""
    x = rng.standard_normal(n).astype(np.float64)
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    scale = 1.0 / np.maximum(freqs, 18.0)
    scale[0] = 0.0
    y = np.fft.irfft(X * scale, n=n)
    mx = float(np.max(np.abs(y)))
    return y / max(mx, 1e-9)


# --------------------------------------------------------------------------- #
# Envelopes & Shaping                                                         #
# --------------------------------------------------------------------------- #
def exp_decay(t: np.ndarray, tau: float) -> np.ndarray:
    return np.exp(-t / max(float(tau), 1e-5))


def attack_decay(t: np.ndarray, attack: float, decay_tau: float) -> np.ndarray:
    att = np.clip(t / max(float(attack), 1e-5), 0.0, 1.0)
    return (att * att) * np.exp(-np.maximum(t - attack, 0.0) / max(float(decay_tau), 1e-5))


def adsr(t: np.ndarray, a: float, d: float, s_lvl: float, r: float) -> np.ndarray:
    dur = float(t[-1]) if len(t) > 1 else 0.0
    env = np.zeros_like(t, dtype=np.float64)
    r_start = max(a + d, dur - r)
    m_a = t < a
    m_d = (t >= a) & (t < a + d)
    m_s = (t >= a + d) & (t < r_start)
    m_r = t >= r_start
    if a > 0:
        env[m_a] = t[m_a] / a
    if d > 0:
        env[m_d] = 1.0 - (1.0 - s_lvl) * ((t[m_d] - a) / d)
    env[m_s] = s_lvl
    if r > 0:
        env[m_r] = s_lvl * np.clip(1.0 - (t[m_r] - r_start) / r, 0.0, 1.0)
    return env


def fade_io(x: np.ndarray, fade_in_ms: float = 2.0, fade_out_ms: float = 12.0, sr: int = SR) -> np.ndarray:
    y = np.array(x, dtype=np.float64, copy=True)
    n = y.shape[0]
    ni = min(n // 2, int(round(fade_in_ms * 1e-3 * sr)))
    no = min(n // 2, int(round(fade_out_ms * 1e-3 * sr)))
    if ni > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, ni)))
        y[:ni] *= ramp[:, None] if y.ndim == 2 else ramp
    if no > 1:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, no)))
        y[-no:] *= ramp[:, None] if y.ndim == 2 else ramp
    return y


def soft_clip(x: np.ndarray, drive: float = 1.5) -> np.ndarray:
    d = max(float(drive), 1e-3)
    return np.tanh(x * d) / math.tanh(d)


# --------------------------------------------------------------------------- #
# Filters (FFT-exact Static Filters + Time-Varying Resonant SVF)              #
# --------------------------------------------------------------------------- #
def _fft_shape(x: np.ndarray, gain_fn) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 2:
        return np.stack([_fft_shape(arr[:, c], gain_fn) for c in range(arr.shape[1])], axis=1)
    n = len(arr)
    X = np.fft.rfft(arr)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    H = np.asarray(gain_fn(freqs), dtype=np.float64)
    return np.fft.irfft(X * H, n=n)


def lowpass(x: np.ndarray, cutoff_hz: float, order: float = 2.0) -> np.ndarray:
    fc = max(float(cutoff_hz), 10.0)
    return _fft_shape(x, lambda f: 1.0 / np.sqrt(1.0 + (f / fc) ** (2.0 * order)))


def highpass(x: np.ndarray, cutoff_hz: float, order: float = 2.0) -> np.ndarray:
    fc = max(float(cutoff_hz), 5.0)
    return _fft_shape(x, lambda f: 1.0 / np.sqrt(1.0 + (fc / np.maximum(f, 1e-3)) ** (2.0 * order)))


def bandpass(x: np.ndarray, f_lo: float, f_hi: float, order: float = 2.0) -> np.ndarray:
    lo = max(float(f_lo), 10.0)
    hi = max(float(f_hi), lo + 10.0)
    return _fft_shape(
        x,
        lambda f: (1.0 / np.sqrt(1.0 + (lo / np.maximum(f, 1e-3)) ** (2.0 * order)))
        * (1.0 / np.sqrt(1.0 + (f / hi) ** (2.0 * order))),
    )


def eq_peak(x: np.ndarray, center_hz: float, q: float = 2.0, gain_db: float = 4.0) -> np.ndarray:
    fc = max(float(center_hz), 20.0)
    g = 10.0 ** (float(gain_db) / 20.0)
    bw = fc / max(float(q), 0.2)
    return _fft_shape(x, lambda f: 1.0 + (g - 1.0) * np.exp(-0.5 * ((f - fc) / bw) ** 2))


def modal_bank(
    t: np.ndarray,
    freqs: list[float],
    taus: list[float],
    amps: list[float],
    rng: np.random.Generator | None = None,
    pitch_jitter: float = 0.0,
) -> np.ndarray:
    """Sum of exponentially decaying damped sinusoids (metallic rings, hollow shells, chimes)."""
    out = np.zeros_like(t, dtype=np.float64)
    for f, tau, amp in zip(freqs, taus, amps):
        ph = float(rng.uniform(0.0, 2.0 * math.pi)) if rng is not None else 0.0
        fj = f * (1.0 + float(rng.uniform(-pitch_jitter, pitch_jitter))) if (rng is not None and pitch_jitter > 0) else f
        out += float(amp) * np.sin(2.0 * math.pi * fj * t + ph) * np.exp(-t / max(float(tau), 1e-4))
    return out


# --------------------------------------------------------------------------- #
# Stadium Space, Seamless Looping & WAV Output                                #
# --------------------------------------------------------------------------- #
def stadium_reverb(
    x: np.ndarray,
    rt60: float = 0.85,
    wet: float = 0.22,
    predelay_ms: float = 12.0,
    damping_hz: float = 3400.0,
    seed: int = 101,
) -> np.ndarray:
    """Fast FFT-convolved stadium early-reflections + warm diffuse tail (returns mono or stereo matching input)."""
    arr = np.asarray(x, dtype=np.float64)
    is_stereo = arr.ndim == 2
    rng = np.random.default_rng(seed)
    ir_dur = max(0.25, min(2.2, float(rt60) * 1.15))
    n_ir = int(round(ir_dur * SR))
    t_ir = np.arange(n_ir, dtype=np.float64) / float(SR)
    tau = max(float(rt60) / 6.91, 0.04)

    def _make_ir(ch_seed: int) -> np.ndarray:
        r = np.random.default_rng(ch_seed)
        ir = r.standard_normal(n_ir) * np.exp(-t_ir / tau)
        ir = lowpass(ir, damping_hz, order=1.5)
        # Stadium early reflection taps (10..58 ms)
        for ms, tap_g in ((11.0, 0.45), (19.5, 0.34), (29.0, 0.26), (41.0, 0.19), (56.0, 0.14)):
            idx = int(round((ms + float(r.uniform(-1.5, 1.5))) * 1e-3 * SR))
            if 0 <= idx < n_ir:
                ir[idx] += tap_g * (1.0 if r.random() > 0.5 else -1.0)
        pd = int(round(predelay_ms * 1e-3 * SR))
        if pd > 0:
            ir = np.concatenate([np.zeros(pd), ir[:-pd]])
        rms = float(np.sqrt(np.mean(ir * ir)))
        return ir / max(rms * 18.0, 1e-6)

    def _conv(sig: np.ndarray, ir: np.ndarray) -> np.ndarray:
        n_out = len(sig) + len(ir) - 1
        n_fft = 1 << (n_out - 1).bit_length()
        y = np.fft.irfft(np.fft.rfft(sig, n=n_fft) * np.fft.rfft(ir, n=n_fft), n=n_fft)[: len(sig)]
        return y

    if is_stereo:
        wL = _conv(arr[:, 0], _make_ir(seed))
        wR = _conv(arr[:, 1], _make_ir(seed + 17))
        return arr * (1.0 - wet * 0.35) + np.stack([wL, wR], axis=1) * wet
    w = _conv(arr, _make_ir(seed))
    return arr * (1.0 - wet * 0.35) + w * wet


def make_seamless_loop(x: np.ndarray, crossfade_sec: float = 0.25, sr: int = SR) -> np.ndarray:
    """Turn a signal of length L + crossfade into a click-free equal-power seamless loop of length L."""
    arr = np.asarray(x, dtype=np.float64)
    n_cf = max(64, min(arr.shape[0] // 4, int(round(crossfade_sec * sr))))
    L = arr.shape[0] - n_cf
    out = arr[:L].copy()
    ang = np.linspace(0.0, 0.5 * math.pi, n_cf)
    fade_in = np.sin(ang)
    fade_out = np.cos(ang)
    if arr.ndim == 2:
        out[:n_cf] = out[:n_cf] * fade_in[:, None] + arr[L : L + n_cf] * fade_out[:, None]
    else:
        out[:n_cf] = out[:n_cf] * fade_in + arr[L : L + n_cf] * fade_out
    return out


def normalize_peak(x: np.ndarray, target_db: float = -1.5) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    arr = arr - np.mean(arr, axis=0, keepdims=True)  # remove DC offset
    pk = float(np.max(np.abs(arr)))
    if pk < 1e-9:
        return np.zeros_like(arr)
    target = 10.0 ** (float(target_db) / 20.0)
    return arr * (target / pk)


def save_wav(path: str | Path, audio: np.ndarray, *, target_db: float | None = -1.5, sr: int = SR) -> Path:
    """Normalize (optional), soft-limit, and write 16-bit PCM WAV."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(audio, dtype=np.float64)
    if target_db is not None:
        y = normalize_peak(y, target_db=target_db)
    y = np.clip(y, -0.995, 0.995)
    pcm = np.round(y * 32767.0).astype("<i2")
    nch = 2 if pcm.ndim == 2 and pcm.shape[1] == 2 else 1
    with wave.open(str(out_p), "wb") as wf:
        wf.setnchannels(nch)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return out_p
