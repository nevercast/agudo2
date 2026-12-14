"""Real-time stereo 3D game audio engine for Agudo2 Match Player.

Zero external dependencies beyond PyQt5.QtMultimedia, NumPy, and stdlib wave:
- Loads procedural WAV stems listed in ``data/sounds/manifest.json``.
- Pull-mode streaming via ``QAudioOutput`` + ``QIODevice`` at 44.1 kHz, 2 ch, 16-bit PCM.
- 32-voice one-shot pool with anti-repeat variant selection, equal-power stereo panning,
  and arena-scale 3D distance attenuation.
- Smooth, click-free continuous loop synthesizers for rocket boost (per-car with start/end
  edges & speed pitch shift), spectated car engine (idle/rev crossfade with RPM inertia and
  0.85..2.05x live pitch shift), and nearest recharging boost pad (< 2400 uu).
- Gentle master soft-clipping (``tanh``) and graceful silent fallback when offscreen,
  headless, missing ``manifest.json``, or lacking an audio output device.
"""
from __future__ import annotations

import atexit
import json
import math
import os
import random
import threading
import wave
from dataclasses import dataclass

import numpy as np

try:
    from .engine_synth import PhysicalEngineSynth
except ImportError:
    from engine_synth import PhysicalEngineSynth  # type: ignore[no-redef]

try:
    from PyQt5 import QtCore, QtMultimedia
except Exception:  # pragma: no cover - headless / non-Qt fallback
    QtCore = None  # type: ignore[assignment]
    QtMultimedia = None  # type: ignore[assignment]


SAMPLE_RATE = 44100
CHANNELS = 2
SAMPLE_WIDTH = 2
FRAME_BYTES = CHANNELS * SAMPLE_WIDTH
BUFFER_FRAMES = 16384  # ~371.5 ms ring buffer at 44.1 kHz (immune to GPU/OS/paging hiccups)
CHUNK_FRAMES = 1024    # ~23.2 ms push quantum (halves Python/NumPy DSP overhead)
MAX_VOICES = 48
INV_SQRT2 = 0.7071067811865476

DEFAULT_SOUNDS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "sounds"
)

SOUND_CATEGORIES = (
    "vol_ball",
    "vol_demo",
    "vol_impact",
    "vol_post",
    "vol_boost",
    "vol_engine",
    "vol_flips",
    "vol_reset",
)


def _to_vec3(v) -> tuple[float, float, float] | None:
    if v is None:
        return None
    try:
        return (float(v[0]), float(v[1]), float(v[2]))
    except (TypeError, ValueError, IndexError):
        return None


def _load_wav(path: str, target_sr: int = SAMPLE_RATE) -> np.ndarray | None:
    """Load an uncompressed PCM WAV file into normalized float32 ``(N,)`` or ``(N, 2)``."""
    try:
        with wave.open(path, "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            if nframes <= 0 or nch <= 0 or sr <= 0:
                return None
            raw = wf.readframes(nframes)
    except (OSError, wave.Error, EOFError):
        return None

    if sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) * (1.0 / 32768.0)
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) * (1.0 / 128.0)
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) * (1.0 / 2147483648.0)
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        vals = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
        data = vals.astype(np.float32) * (1.0 / 8388608.0)
    else:
        return None

    if nch == 1:
        arr = np.ascontiguousarray(data, dtype=np.float32)
    else:
        total = (data.size // nch) * nch
        arr = np.ascontiguousarray(data[:total].reshape(-1, nch)[:, :2], dtype=np.float32)

    if sr != target_sr and arr.shape[0] > 1:
        new_len = max(1, int(round(arr.shape[0] * (target_sr / float(sr)))))
        x_old = np.linspace(0.0, 1.0, arr.shape[0], dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
        if arr.ndim == 1:
            arr = np.interp(x_new, x_old, arr).astype(np.float32)
        else:
            c0 = np.interp(x_new, x_old, arr[:, 0])
            c1 = np.interp(x_new, x_old, arr[:, 1])
            arr = np.ascontiguousarray(np.column_stack((c0, c1)), dtype=np.float32)

    return arr


@dataclass
class _StemBank:
    variants: list[np.ndarray]
    category: str
    gain: float
    loop: bool
    last_idx: int = -1

    def pick(self, rng: random.Random) -> np.ndarray:
        n = len(self.variants)
        if n == 1:
            idx = 0
        elif n == 2:
            idx = 1 - self.last_idx if self.last_idx in (0, 1) else rng.randrange(2)
        else:
            idx = rng.randrange(n)
            if idx == self.last_idx:
                idx = (idx + 1 + rng.randrange(n - 1)) % n
        self.last_idx = idx
        return self.variants[idx]


@dataclass
class _OneShotVoice:
    data: np.ndarray
    pos: int
    gain: float
    pan: float
    category: str
    seq: int


class _LoopVoice:
    """Click-free, variable-pitch looping voice with per-block parameter smoothing."""

    __slots__ = (
        "data",
        "phase",
        "gain",
        "target_gain",
        "pan",
        "target_pan",
        "pitch",
        "target_pitch",
        "stem_gain",
        "category",
        "attack_tau",
        "release_tau",
        "param_tau",
    )

    def __init__(
        self,
        data: np.ndarray,
        stem_gain: float = 1.0,
        category: str = "",
        phase: float = 0.0,
        pitch: float = 1.0,
        attack_tau: float = 0.035,
        release_tau: float = 0.065,
        param_tau: float = 0.045,
    ) -> None:
        self.data = data
        self.phase = float(phase % max(1, data.shape[0]))
        self.gain = 0.0
        self.target_gain = 0.0
        self.pan = 0.0
        self.target_pan = 0.0
        self.pitch = float(pitch)
        self.target_pitch = float(pitch)
        self.stem_gain = float(stem_gain)
        self.category = category
        self.attack_tau = float(attack_tau)
        self.release_tau = float(release_tau)
        self.param_tau = float(param_tau)

    def reset_silent(self) -> None:
        self.gain = 0.0
        self.target_gain = 0.0

    def render(self, mix: np.ndarray, n_frames: int, sr: int, cat_gain: float) -> None:
        if self.gain < 1e-5 and self.target_gain < 1e-5:
            self.gain = 0.0
            self.pan = self.target_pan
            self.pitch = self.target_pitch
            return

        n_len = self.data.shape[0]
        if n_len <= 1:
            return

        block_dt = n_frames / float(sr)
        tau_g = self.attack_tau if self.target_gain > self.gain else self.release_tau
        alpha_g = 1.0 - math.exp(-block_dt / max(1e-4, tau_g))
        next_gain = self.gain + (self.target_gain - self.gain) * alpha_g
        if self.target_gain == 0.0 and next_gain < 1e-4:
            next_gain = 0.0

        alpha_p = 1.0 - math.exp(-block_dt / max(1e-4, self.param_tau))
        next_pan = self.pan + (self.target_pan - self.pan) * alpha_p
        next_pitch = self.pitch + (self.target_pitch - self.pitch) * alpha_p
        next_pitch = max(0.25, min(4.0, next_pitch))

        eff_scale = self.stem_gain * cat_gain
        if eff_scale < 1e-5:
            # Advance phase smoothly even when category muted
            self.phase = float((self.phase + 0.5 * (self.pitch + next_pitch) * n_frames) % n_len)
            self.gain = next_gain
            self.pan = next_pan
            self.pitch = next_pitch
            return

        p_ramp = np.linspace(self.pitch, next_pitch, n_frames, endpoint=False, dtype=np.float64)
        cs = np.cumsum(p_ramp)
        positions = np.empty(n_frames, dtype=np.float64)
        positions[0] = self.phase
        if n_frames > 1:
            positions[1:] = self.phase + cs[:-1]
        positions %= n_len
        self.phase = float((self.phase + cs[-1]) % n_len)

        idx0 = positions.astype(np.int64)
        frac = (positions - idx0).astype(np.float32)
        idx1 = idx0 + 1
        idx1[idx1 >= n_len] = 0

        g_env = np.linspace(self.gain, next_gain, n_frames, endpoint=False, dtype=np.float32) * np.float32(eff_scale)

        if abs(self.pan) < 1e-4 and abs(next_pan) < 1e-4:
            # Fast centered path
            if self.data.ndim == 1:
                sig = self.data[idx0] * (1.0 - frac) + self.data[idx1] * frac
                out = sig * (g_env * np.float32(INV_SQRT2))
                mix[:, 0] += out
                mix[:, 1] += out
            else:
                f2 = frac[:, None]
                sig = self.data[idx0] * (1.0 - f2) + self.data[idx1] * f2
                g2 = (g_env * np.float32(INV_SQRT2))[:, None]
                mix += sig * g2
        else:
            pan_ramp = np.linspace(self.pan, next_pan, n_frames, endpoint=False, dtype=np.float32)
            theta = (pan_ramp + np.float32(1.0)) * np.float32(math.pi * 0.25)
            gl = np.cos(theta)
            gr = np.sin(theta)
            if self.data.ndim == 1:
                sig = self.data[idx0] * (1.0 - frac) + self.data[idx1] * frac
                sg = sig * g_env
                mix[:, 0] += sg * gl
                mix[:, 1] += sg * gr
            else:
                f2 = frac[:, None]
                sig = self.data[idx0] * (1.0 - f2) + self.data[idx1] * f2
                mono = np.float32(0.5) * (sig[:, 0] + sig[:, 1])
                side = np.float32(0.5) * (sig[:, 0] - sig[:, 1]) * (np.float32(1.0) - np.abs(pan_ramp))
                mix[:, 0] += (mono * gl + side * np.float32(INV_SQRT2)) * g_env
                mix[:, 1] += (mono * gr - side * np.float32(INV_SQRT2)) * g_env

        self.gain = next_gain
        self.pan = next_pan
        self.pitch = next_pitch


@dataclass
class _BoostCarState:
    voice: _LoopVoice
    active: bool
    pos: tuple[float, float, float] | None
    is_local: bool
    speed: float


if QtCore is not None and QtMultimedia is not None:

    class _AudioPumpThread(QtCore.QThread):
        """Dedicated high-priority push-mode QAudioOutput thread (isolated from OpenGL GUI thread)."""

        def __init__(self, engine: "Audio") -> None:
            super().__init__()
            self._engine = engine
            self._stop_ev = threading.Event()
            self._ready_ev = threading.Event()
            self.started_ok: bool = False
            self.underrun_count: int = 0

        def request_stop(self) -> None:
            self._stop_ev.set()
            self.quit()

        def run(self) -> None:
            out = None
            io = None
            timer = None
            try:
                dev = QtMultimedia.QAudioDeviceInfo.defaultOutputDevice()
                if dev.isNull():
                    self._ready_ev.set()
                    return

                fmt = QtMultimedia.QAudioFormat()
                fmt.setSampleRate(self._engine.sample_rate)
                fmt.setChannelCount(CHANNELS)
                fmt.setSampleSize(16)
                fmt.setCodec("audio/pcm")
                fmt.setByteOrder(QtMultimedia.QAudioFormat.LittleEndian)
                fmt.setSampleType(QtMultimedia.QAudioFormat.SignedInt)

                if not dev.isFormatSupported(fmt):
                    fmt = dev.nearestFormat(fmt)
                    if (
                        fmt.channelCount() != CHANNELS
                        or fmt.sampleSize() != 16
                        or fmt.sampleType() != QtMultimedia.QAudioFormat.SignedInt
                    ):
                        self._ready_ev.set()
                        return
                    if fmt.sampleRate() > 0:
                        self._engine.sample_rate = int(fmt.sampleRate())
                        if self._engine._engine_synth is not None:
                            self._engine._engine_synth.set_sample_rate(self._engine.sample_rate)

                out = QtMultimedia.QAudioOutput(dev, fmt)
                out.setBufferSize(BUFFER_FRAMES * FRAME_BYTES)
                io = out.start()
                if io is None or out.error() not in (
                    QtMultimedia.QAudio.NoError,
                    QtMultimedia.QAudio.UnderrunError,
                ):
                    if out is not None:
                        out.stop()
                    self._ready_ev.set()
                    return

                # Pre-fill the entire Windows waveOut ring buffer before returning so startup never clicks
                prefill_frames = max(CHUNK_FRAMES, out.bytesFree() // FRAME_BYTES)
                if prefill_frames > 0:
                    io.write(self._engine._mix_pcm16(prefill_frames))

                self.started_ok = True
                self._ready_ev.set()

                def _pump() -> None:
                    if self._stop_ev.is_set() or out is None or io is None:
                        return
                    if out.error() == QtMultimedia.QAudio.UnderrunError:
                        self.underrun_count += 1
                    free_frames = out.bytesFree() // FRAME_BYTES
                    # Top the 371 ms waveOut ring buffer back up in 2048-frame (~46.4 ms) blocks to
                    # keep Python/biquad dispatch overhead minimal while staying immune to CPU spikes.
                    while free_frames >= CHUNK_FRAMES and not self._stop_ev.is_set():
                        take = min(free_frames, 2048)
                        pcm = self._engine._mix_pcm16(take)
                        written = io.write(pcm)
                        if written <= 0:
                            break
                        free_frames = out.bytesFree() // FRAME_BYTES

                timer = QtCore.QTimer()
                timer.setTimerType(QtCore.Qt.PreciseTimer)
                timer.setInterval(15)
                timer.timeout.connect(_pump)
                timer.start()
                self.exec_()
            except Exception:
                self._ready_ev.set()
            finally:
                try:
                    if timer is not None:
                        timer.stop()
                except Exception:
                    pass
                try:
                    if out is not None:
                        out.stop()
                except Exception:
                    pass


class Audio:
    """Real-time stereo 3D audio engine for Agudo2 Match Player."""

    def __init__(self, volume: float = 0.7, sounds_dir: str | None = None, *, offline: bool = False) -> None:
        self.ok: bool = False
        self.volume: float = max(0.0, min(1.0, float(volume)))
        self.muted: bool = False
        self.offline: bool = bool(offline)
        self.listener: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
        self.cat: dict[str, float] = {k: 1.0 for k in SOUND_CATEGORIES}

        self.sample_rate: int = SAMPLE_RATE
        self._sounds_dir: str = sounds_dir if sounds_dir is not None else DEFAULT_SOUNDS_DIR
        self._stems: dict[str, _StemBank] = {}
        self._stems_loaded: bool = False

        self._lock = threading.Lock()      # tiny staging lock (<5 us); NEVER held during NumPy DSP
        self._mix_lock = threading.Lock()  # mixer-only lock (never contended by GUI thread)
        self._rng = random.Random()
        self._active: bool = True
        self._voice_seq: int = 0
        self._voices: list[_OneShotVoice] = []
        self._pending_voices: list[_OneShotVoice] = []
        self._pending_stop_all: bool = False
        self._pending_silence: bool = False
        self._pending_boost_targets: dict[int, tuple[float, float, float, _LoopVoice | None]] | None = None
        self._pending_pad_target: tuple[float, float, float] | None = None

        # Master output envelope (smooths mute/pause/volume changes with zero clicks)
        self._master_gain_cur: float = self.volume

        # Continuous loop & real-time physical engine state
        self._boost_cars: dict[int, _BoostCarState] = {}
        self._boost_gui_state: dict[int, tuple[tuple[float, float, float] | None, bool]] = {}
        self._engine_synth: PhysicalEngineSynth | None = PhysicalEngineSynth(sr=self.sample_rate)
        self._engine_idle: _LoopVoice | None = None
        self._engine_rev: _LoopVoice | None = None
        self._engine_rpm: float = 0.0
        self._pad_voice: _LoopVoice | None = None

        # Dedicated QtMultimedia audio pump thread (lazily initialized once QApplication exists)
        self._pump_thread = None
        self._output_failed: bool = bool(offline)
        self._closed: bool = False

        self._load_manifest()
        if self._stems_loaded:
            self._init_loop_voices()
            if not self.offline:
                self._ensure_output()
                atexit.register(self.close)

    # ---- Loading & Qt output lifecycle ----------------------------------------------------------

    def _load_manifest(self) -> None:
        manifest_path = os.path.join(self._sounds_dir, "manifest.json")
        if not os.path.isfile(manifest_path):
            return
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return

        stems: dict[str, _StemBank] = {}
        for key, entry in raw.items():
            if not isinstance(entry, dict):
                continue
            files = entry.get("files", [])
            if isinstance(files, str):
                files = [files]
            if not isinstance(files, list) or not files:
                continue
            loaded: list[np.ndarray] = []
            for fname in files:
                if not isinstance(fname, str):
                    continue
                wav_path = fname if os.path.isabs(fname) else os.path.join(self._sounds_dir, fname)
                arr = _load_wav(wav_path, target_sr=self.sample_rate)
                if arr is not None and arr.shape[0] > 0:
                    loaded.append(arr)
            if not loaded:
                continue
            category = str(entry.get("category") or "")
            try:
                gain = float(entry.get("gain", 1.0))
            except (TypeError, ValueError):
                gain = 1.0
            loop = bool(entry.get("loop", False))
            stems[str(key)] = _StemBank(
                variants=loaded,
                category=category,
                gain=max(0.0, gain),
                loop=loop,
            )

        if stems:
            self._stems = stems
            self._stems_loaded = True

    def _init_loop_voices(self) -> None:
        idle_bank = self._stems.get("engine_idle")
        if idle_bank is not None:
            self._engine_idle = _LoopVoice(
                idle_bank.variants[0],
                stem_gain=idle_bank.gain,
                category=idle_bank.category or "vol_engine",
                pitch=0.85,
                attack_tau=0.06,
                release_tau=0.08,
                param_tau=0.05,
            )
        rev_bank = self._stems.get("engine_rev")
        if rev_bank is not None:
            self._engine_rev = _LoopVoice(
                rev_bank.variants[0],
                stem_gain=rev_bank.gain,
                category=rev_bank.category or "vol_engine",
                pitch=0.95,
                attack_tau=0.06,
                release_tau=0.08,
                param_tau=0.05,
            )
        pad_bank = self._stems.get("pad_respawn_loop")
        if pad_bank is not None:
            self._pad_voice = _LoopVoice(
                pad_bank.variants[0],
                stem_gain=pad_bank.gain,
                category=pad_bank.category or "vol_boost",
                pitch=0.75,
                attack_tau=0.08,
                release_tau=0.10,
                param_tau=0.06,
            )

    def _ensure_output(self) -> bool:
        """Lazily start the dedicated push-mode QAudioOutput thread once QApplication exists."""
        if self._pump_thread is not None:
            return True
        if self._closed or self._output_failed or not self._stems_loaded:
            return False
        if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
            return False
        if QtCore is None or QtMultimedia is None:
            self._output_failed = True
            return False
        if QtCore.QCoreApplication.instance() is None:
            # QApplication not created yet; will retry lazily on set_active(True) or play().
            return False

        try:
            th = _AudioPumpThread(self)
            # HighPriority keeps audio buffer topped up even under heavy GPU/OS/paging load;
            # because mix_block() runs DSP lock-free, it never blocks the GUI thread.
            th.start(QtCore.QThread.HighPriority)
            if not th._ready_ev.wait(timeout=2.0) or not th.started_ok:
                th.request_stop()
                th.wait(1000)
                self._output_failed = True
                self.ok = False
                return False

            self._pump_thread = th
            self.ok = True
            return True
        except Exception:
            self._output_failed = True
            self.ok = False
            return False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.ok = False
        self.stop_all()
        th = self._pump_thread
        self._pump_thread = None
        if th is not None:
            try:
                th.request_stop()
                th.wait(1500)
            except Exception:
                pass

    # ---- Configuration & listener ---------------------------------------------------------------

    def sync_config(self, config) -> None:
        """Pull master volume and per-category SOUND_MIX percentages (0..100) from Config."""
        if config is None:
            return
        vol_obj = getattr(config, "volume", None)
        if vol_obj is not None:
            try:
                raw = float(getattr(vol_obj, "val", vol_obj))
                self.volume = max(0.0, min(1.0, raw / 100.0))
            except (TypeError, ValueError):
                pass
        mix_keys = getattr(config, "SOUND_MIX", SOUND_CATEGORIES)
        for name in mix_keys:
            obj = getattr(config, name, None)
            if obj is not None:
                try:
                    raw = float(getattr(obj, "val", obj))
                    self.cat[name] = max(0.0, min(1.0, raw / 100.0))
                except (TypeError, ValueError):
                    pass

    def set_listener(self, pos, right) -> None:
        p = _to_vec3(pos)
        r = _to_vec3(right)
        if p is None or r is None:
            self.listener = None
            return
        rlen = math.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
        if rlen > 1e-6:
            r = (r[0] / rlen, r[1] / rlen, r[2] / rlen)
        else:
            r = (1.0, 0.0, 0.0)
        self.listener = (p, r)

    def set_active(self, active: bool) -> None:
        active = bool(active)
        if active and self._stems_loaded and self._pump_thread is None:
            self._ensure_output()
        with self._lock:
            self._active = active
            if not active:
                if self._engine_synth is not None:
                    self._engine_synth.silence()
                self._pending_silence = True

    def distance(self, pos) -> float:
        lst = self.listener
        p = _to_vec3(pos)
        if lst is None or p is None:
            return 1000.0
        lp = lst[0]
        dx = p[0] - lp[0]
        dy = p[1] - lp[1]
        dz = p[2] - lp[2]
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def _spatial(self, pos, local: bool) -> tuple[float, float]:
        """Return ``(distance_attenuation, stereo_pan)`` for a world position."""
        if local or pos is None or self.listener is None:
            return (1.0, 0.0)
        p = _to_vec3(pos)
        if p is None:
            return (1.0, 0.0)
        lp, lr = self.listener
        dx = p[0] - lp[0]
        dy = p[1] - lp[1]
        dz = p[2] - lp[2]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)

        # Arena-scale rolloff: punchy close (<1500 uu), clear mid (~3500 uu), subtle far (>6000 uu)
        if dist <= 350.0:
            atten = 1.0
        else:
            atten = 1.0 / (1.0 + ((dist - 350.0) / 1600.0) ** 1.35)
            if dist > 8500.0:
                atten *= max(0.0, 1.0 - (dist - 8500.0) / 2500.0)

        if dist < 1e-3:
            pan = 0.0
        else:
            dot = (dx * lr[0] + dy * lr[1] + dz * lr[2]) / dist
            near_scale = min(1.0, dist / 250.0)
            pan = max(-1.0, min(1.0, dot * near_scale * 0.92))

        return (atten, pan)

    def _resolve_key(self, key: str, is_local: bool = False) -> str | None:
        if key in self._stems:
            return key
        alt = key + ("_local" if is_local else "_other")
        if alt in self._stems:
            return alt
        return None

    # ---- Playback control -----------------------------------------------------------------------

    def toggle_mute(self) -> None:
        self.muted = not self.muted

    def _silence_loops_locked(self) -> None:
        for st in self._boost_cars.values():
            st.active = False
            st.voice.target_gain = 0.0
        if self._engine_synth is not None:
            self._engine_synth.silence()
        if self._engine_idle is not None:
            self._engine_idle.target_gain = 0.0
        if self._engine_rev is not None:
            self._engine_rev.target_gain = 0.0
        if self._pad_voice is not None:
            self._pad_voice.target_gain = 0.0

    def stop_all(self) -> None:
        with self._lock:
            self._pending_voices.clear()
            self._pending_boost_targets = None
            self._pending_pad_target = None
            self._pending_stop_all = True
            self._boost_gui_state.clear()
            if self._engine_synth is not None:
                self._engine_synth.silence()
            self._engine_rpm = 0.0

    def play(self, key: str, pos=None, gain: float = 1.0, local: bool = False) -> None:
        if not self._stems_loaded:
            return
        if self._pump_thread is None:
            self._ensure_output()
        if not self._active:
            return
        bank = self._stems.get(key)
        if bank is None:
            return
        try:
            g_in = float(gain)
        except (TypeError, ValueError):
            g_in = 1.0
        if g_in <= 1e-5:
            return

        atten, pan = self._spatial(pos, bool(local))
        base_gain = g_in * bank.gain * atten
        if base_gain < 1e-4:
            return

        sample = bank.pick(self._rng)
        with self._lock:
            self._voice_seq += 1
            voice = _OneShotVoice(
                data=sample,
                pos=0,
                gain=base_gain,
                pan=pan,
                category=bank.category,
                seq=self._voice_seq,
            )
            if len(self._pending_voices) >= MAX_VOICES:
                self._pending_voices.pop(0)
            self._pending_voices.append(voice)

    # ---- Continuous loops -----------------------------------------------------------------------

    def update_boost(self, boosting: dict | None) -> None:
        """Update per-car rocket boost loops and rising/falling start/end one-shots."""
        if not self._stems_loaded:
            return
        if not self._active:
            with self._lock:
                self._pending_silence = True
                self._boost_gui_state.clear()
            return

        active_map = boosting if isinstance(boosting, dict) else {}
        edges_start: list[tuple[str, tuple[float, float, float] | None, float, bool]] = []
        edges_end: list[tuple[str, tuple[float, float, float] | None, float, bool]] = []
        staged: dict[int, tuple[float, float, float, _LoopVoice | None]] = {}

        for cid, info in active_map.items():
            try:
                raw_pos, is_local, raw_speed = info
            except (TypeError, ValueError):
                continue
            pos = _to_vec3(raw_pos)
            is_local = bool(is_local)
            speed = max(0.0, float(raw_speed))
            atten, pan = self._spatial(pos, is_local)
            speed_norm = min(1.0, speed / 2300.0)
            pitch = 0.84 + 0.22 * speed_norm
            tgt_gain = (0.88 if is_local else 0.56 * atten)

            prev_gui = self._boost_gui_state.get(cid)
            new_voice: _LoopVoice | None = None
            if prev_gui is None:
                loop_key = self._resolve_key("boost_loop", is_local)
                if loop_key is None:
                    continue
                bank = self._stems[loop_key]
                data = bank.pick(self._rng)
                init_phase = self._rng.uniform(0.0, float(data.shape[0]))
                new_voice = _LoopVoice(
                    data,
                    stem_gain=bank.gain,
                    category=bank.category or "vol_boost",
                    phase=init_phase,
                    pitch=pitch,
                    attack_tau=0.030,
                    release_tau=0.060,
                    param_tau=0.040,
                )
                new_voice.pan = pan
                new_voice.target_pan = pan
                new_voice.target_gain = tgt_gain
                new_voice.target_pitch = pitch
                start_key = self._resolve_key("boost_start", is_local)
                if start_key is not None:
                    edges_start.append((start_key, pos, 0.95 if is_local else 0.72, is_local))
            self._boost_gui_state[cid] = (pos, is_local)
            staged[cid] = (tgt_gain, pan, pitch, new_voice)

        ended = [cid for cid in self._boost_gui_state if cid not in staged]
        for cid in ended:
            prev_pos, prev_local = self._boost_gui_state.pop(cid)
            end_key = self._resolve_key("boost_end", prev_local)
            if end_key is not None:
                edges_end.append((end_key, prev_pos, 0.85 if prev_local else 0.60, prev_local))

        with self._lock:
            self._pending_boost_targets = staged

        for k, p, g, loc in edges_start:
            self.play(k, p, g, loc)
        for k, p, g, loc in edges_end:
            self.play(k, p, g, loc)

    def update_engine(self, eng: dict | None) -> None:
        """Update spectated car physically modeled 4-stroke engine (gearbox, load, exhaust waveguides, overrun)."""
        if not self._stems_loaded:
            return
        if self._engine_synth is not None:
            with self._lock:
                self._engine_synth.update(None if (not self._active or eng is None) else eng)
                self._engine_rpm = max(0.0, min(1.0, (self._engine_synth.rpm - 880.0) / 4620.0))
            return
        if self._engine_idle is None and self._engine_rev is None:
            return

        with self._lock:
            if not self._active or eng is None:
                if self._engine_idle is not None:
                    self._engine_idle.target_gain = 0.0
                if self._engine_rev is not None:
                    self._engine_rev.target_gain = 0.0
                return

            speed = max(0.0, float(eng.get("speed", 0.0)))
            v_fwd = abs(float(eng.get("v_fwd", 0.0)))
            on_ground = bool(eng.get("on_ground", True))
            boosting = bool(eng.get("boosting", False))
            dt = max(0.001, min(0.1, float(eng.get("dt", 1.0 / 60.0))))

            raw_thr = eng.get("throttle", None)
            if raw_thr is None:
                thr = min(1.0, speed / 1400.0) if on_ground else (0.25 + 0.40 * min(1.0, speed / 2300.0))
            else:
                thr = min(1.0, abs(float(raw_thr)))

            raw_steer = eng.get("steer", None)
            steer_load = 0.0 if raw_steer is None else min(1.0, abs(float(raw_steer)))

            speed_norm = min(1.0, speed / 2300.0)
            drive_norm = min(1.0, max(v_fwd, speed * 0.7) / 1500.0)

            if on_ground:
                target_rpm = (
                    0.55 * drive_norm
                    + 0.30 * thr
                    + (0.22 if boosting else 0.0)
                    + 0.04 * steer_load
                )
            else:
                target_rpm = 0.35 * speed_norm + 0.25 * thr + (0.28 if boosting else 0.0)
            target_rpm = max(0.0, min(1.0, target_rpm))

            # Smooth engine inertia (snappier rev-up, smoother overrun rev-down)
            tau_rpm = 0.13 if target_rpm > self._engine_rpm else 0.24
            alpha = 1.0 - math.exp(-dt / tau_rpm)
            self._engine_rpm += (target_rpm - self._engine_rpm) * alpha
            rpm = self._engine_rpm

            # Deep, muscular pitch shift (keeps big-bore growl weighty even at supersonic speed)
            idle_pitch = max(0.82, min(1.30, 0.86 + 0.28 * rpm))
            rev_pitch = max(0.80, min(1.52, 0.82 + 0.66 * rpm))

            # Equal-power crossfade while keeping a heavy low-end idle floor glued underneath
            xfade = max(0.0, min(1.0, (rpm - 0.12) / 0.78))
            idle_w = max(0.32, math.cos(xfade * (math.pi * 0.5)))
            rev_w = math.sin(xfade * (math.pi * 0.5))

            # Heavy, non-fatiguing level; cleanly ducked when the gritty afterburner boost fires
            base_level = (0.38 + 0.34 * rpm) * (0.68 if boosting else 1.0)

            if self._engine_idle is not None:
                self._engine_idle.target_gain = base_level * idle_w
                self._engine_idle.target_pitch = idle_pitch
                self._engine_idle.target_pan = 0.0
            if self._engine_rev is not None:
                self._engine_rev.target_gain = base_level * rev_w
                self._engine_rev.target_pitch = rev_pitch
                self._engine_rev.target_pan = 0.0

    def update_pad_respawn(self, recharging: list | None) -> None:
        """Update subtle pitch-rising loop for the closest recharging boost pad (< 2400 uu)."""
        if not self._stems_loaded or self._pad_voice is None:
            return

        if not self._active or not recharging or self.listener is None:
            with self._lock:
                self._pending_pad_target = (0.0, 0.75, 0.0)
            return

        lp = self.listener[0]
        best_d = 2400.0
        best_pos: tuple[float, float, float] | None = None
        best_prog = 0.0

        for item in recharging:
            try:
                _idx, raw_pos, raw_prog = item
            except (TypeError, ValueError):
                continue
            p = _to_vec3(raw_pos)
            if p is None:
                continue
            dx = p[0] - lp[0]
            dy = p[1] - lp[1]
            dz = p[2] - lp[2]
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d < best_d:
                best_d = d
                best_pos = p
                best_prog = max(0.0, min(1.0, float(raw_prog)))

        if best_pos is None:
            with self._lock:
                self._pending_pad_target = (0.0, 0.75, 0.0)
            return

        _, pan = self._spatial(best_pos, False)
        dist_gain = (1.0 - best_d / 2400.0) ** 1.5
        prog_env = min(1.0, best_prog / 0.05) * (0.55 + 0.45 * best_prog)
        tgt_g = 0.45 * dist_gain * prog_env
        tgt_p = 0.75 + 0.85 * best_prog
        with self._lock:
            self._pending_pad_target = (tgt_g, tgt_p, pan)

    # ---- Real-time NumPy stereo mixer -----------------------------------------------------------

    def mix_block(self, n_frames: int) -> np.ndarray:
        """Render ``n_frames`` of stereo float32 audio ``(n_frames, 2)``.

        Acquires ``self._lock`` for <5 us to drain staged control updates and snapshot scalars,
        then executes all NumPy/biquad DSP lock-free so the GUI thread never blocks on audio DSP.
        """
        n_frames = int(n_frames)
        if n_frames <= 0:
            return np.zeros((0, CHANNELS), dtype=np.float32)

        mix = np.zeros((n_frames, CHANNELS), dtype=np.float32)
        if not self._stems_loaded:
            return mix

        # ---- Phase 1: <5 us staging drain & scalar snapshot (ONLY time self._lock is held!) ----
        with self._lock:
            do_stop_all = self._pending_stop_all
            self._pending_stop_all = False
            do_silence = self._pending_silence
            self._pending_silence = False
            new_voices = self._pending_voices
            if new_voices:
                self._pending_voices = []
            staged_boost = self._pending_boost_targets
            self._pending_boost_targets = None
            staged_pad = self._pending_pad_target
            self._pending_pad_target = None
            target_master = 0.0 if (self.muted or not self._active) else max(0.0, min(1.0, float(self.volume)))
            sr = self.sample_rate
            cat_map = dict(self.cat)
            eng_params = self._engine_synth.snapshot_params() if self._engine_synth is not None else None

        # ---- Phase 2: Lock-free DSP (never blocks GUI thread!) ----
        with self._mix_lock:
            if do_stop_all:
                self._voices.clear()
                self._boost_cars.clear()
                if self._engine_synth is not None:
                    self._engine_synth.env_gain = 0.0
                    self._engine_synth._comp_env = 0.0
                    self._engine_synth._prev_comp_gain = 1.0
                    self._engine_synth._prev_cut_scale = 1.0
                    self._engine_synth._prev_rpm = self._engine_synth.rpm
                    self._engine_synth._reset_filters()
                if self._engine_idle is not None:
                    self._engine_idle.reset_silent()
                if self._engine_rev is not None:
                    self._engine_rev.reset_silent()
                if self._pad_voice is not None:
                    self._pad_voice.reset_silent()
            elif do_silence:
                self._silence_loops_locked()

            if new_voices:
                for voice in new_voices:
                    if len(self._voices) >= MAX_VOICES:
                        oldest_idx = min(range(len(self._voices)), key=lambda i: self._voices[i].seq)
                        self._voices[oldest_idx] = voice
                    else:
                        self._voices.append(voice)

            if staged_boost is not None:
                for cid, (tgt_gain, pan, pitch, new_voice) in staged_boost.items():
                    st = self._boost_cars.get(cid)
                    if st is None:
                        if new_voice is not None:
                            self._boost_cars[cid] = _BoostCarState(
                                voice=new_voice, active=True, pos=None, is_local=False, speed=0.0
                            )
                    else:
                        st.active = True
                        st.voice.target_gain = tgt_gain
                        st.voice.target_pan = pan
                        st.voice.target_pitch = pitch
                to_remove: list[int] = []
                for cid, st in self._boost_cars.items():
                    if cid not in staged_boost:
                        if st.active:
                            st.active = False
                            st.voice.target_gain = 0.0
                        elif st.voice.gain < 1e-4:
                            to_remove.append(cid)
                for cid in to_remove:
                    del self._boost_cars[cid]

            if staged_pad is not None and self._pad_voice is not None:
                self._pad_voice.target_gain = staged_pad[0]
                self._pad_voice.target_pitch = staged_pad[1]
                self._pad_voice.target_pan = staged_pad[2]

            start_master = self._master_gain_cur

            # Fast silent exit once master envelope has fully ramped to zero
            if target_master < 1e-5 and start_master < 1e-5:
                self._master_gain_cur = 0.0
                return mix

            # 1. One-shot voices
            if self._voices:
                alive: list[_OneShotVoice] = []
                for v in self._voices:
                    data = v.data
                    rem = data.shape[0] - v.pos
                    if rem <= 0:
                        continue
                    take = n_frames if rem >= n_frames else rem
                    cat_g = cat_map.get(v.category, 1.0) if v.category else 1.0
                    g = v.gain * cat_g
                    if g > 1e-5:
                        if abs(v.pan) < 1e-4:
                            g_c = np.float32(g * INV_SQRT2)
                            if data.ndim == 1:
                                out = data[v.pos : v.pos + take] * g_c
                                mix[:take, 0] += out
                                mix[:take, 1] += out
                            else:
                                mix[:take] += data[v.pos : v.pos + take] * g_c
                        else:
                            theta = (v.pan + 1.0) * (math.pi * 0.25)
                            gl = np.float32(math.cos(theta))
                            gr = np.float32(math.sin(theta))
                            g_f = np.float32(g)
                            if data.ndim == 1:
                                chunk = data[v.pos : v.pos + take] * g_f
                                mix[:take, 0] += chunk * gl
                                mix[:take, 1] += chunk * gr
                            else:
                                chunk = data[v.pos : v.pos + take]
                                mono = np.float32(0.5) * (chunk[:, 0] + chunk[:, 1])
                                side = np.float32(0.5) * (chunk[:, 0] - chunk[:, 1]) * np.float32(1.0 - abs(v.pan))
                                mix[:take, 0] += (mono * gl + side * np.float32(INV_SQRT2)) * g_f
                                mix[:take, 1] += (mono * gr - side * np.float32(INV_SQRT2)) * g_f
                    v.pos += take
                    if v.pos < data.shape[0]:
                        alive.append(v)
                self._voices = alive

            # 2. Continuous loops: boost, engine, pad respawn
            if self._boost_cars:
                for st in self._boost_cars.values():
                    lv = st.voice
                    cat_g = cat_map.get(lv.category, 1.0) if lv.category else 1.0
                    lv.render(mix, n_frames, sr, cat_g)

            if self._engine_synth is not None:
                cat_g = cat_map.get("vol_engine", 1.0)
                self._engine_synth.render(mix, n_frames, cat_g, params=eng_params)
            else:
                if self._engine_idle is not None:
                    cat_g = cat_map.get(self._engine_idle.category, 1.0) if self._engine_idle.category else 1.0
                    self._engine_idle.render(mix, n_frames, sr, cat_g)

                if self._engine_rev is not None:
                    cat_g = cat_map.get(self._engine_rev.category, 1.0) if self._engine_rev.category else 1.0
                    self._engine_rev.render(mix, n_frames, sr, cat_g)

            if self._pad_voice is not None:
                cat_g = cat_map.get(self._pad_voice.category, 1.0) if self._pad_voice.category else 1.0
                self._pad_voice.render(mix, n_frames, sr, cat_g)

            # 3. Master gain ramp (click-free mute/pause/volume transitions)
            if abs(target_master - start_master) < 1e-5:
                self._master_gain_cur = target_master
                if target_master != 1.0:
                    mix *= np.float32(target_master)
            else:
                alpha = 1.0 - math.exp(-(n_frames / float(sr)) / 0.008)
                end_master = start_master + (target_master - start_master) * alpha
                if target_master == 0.0 and end_master < 1e-4:
                    end_master = 0.0
                elif abs(end_master - target_master) < 1e-4:
                    end_master = target_master
                env = np.linspace(start_master, end_master, n_frames, endpoint=False, dtype=np.float32)
                mix *= env[:, None]
                self._master_gain_cur = end_master

        # 4. Gentle master soft-clipping (prevents harsh digital clipping on heavy stacks)
        np.multiply(mix, np.float32(0.9), out=mix)
        np.tanh(mix, out=mix)
        return mix

    def _mix_pcm16(self, n_frames: int) -> bytes:
        block = self.mix_block(n_frames)
        pcm = np.clip(block * 32767.0, -32767.0, 32767.0).astype("<i2", copy=False)
        return pcm.tobytes()
