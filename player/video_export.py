"""Headless / offscreen BeautifulVis -> MP4 exporter using standalone ModernGL + multi-threaded ffmpeg."""
from __future__ import annotations

import os
import queue
import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Callable

import moderngl

from player.replay import MatchReplay
from player.replay_driver import ReplayDriver


def find_ffmpeg() -> str | None:
    env_bin = os.environ.get("RSV_FFMPEG")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    found = shutil.which("ffmpeg")
    if found:
        return found
    # Check common Windows winget location
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        winget_dir = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if winget_dir.is_dir():
            for p in winget_dir.rglob("ffmpeg.exe"):
                return str(p)
    return None


def _fmt_eta(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    m, sec = divmod(s, 60)
    return f"{m:02d}:{sec:02d}"


def export_replay_mp4(
    replay: MatchReplay,
    output_path: str | Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    quality_preset: str = "low",
    msaa: int = 2,
    encoder_preset: str = "veryfast",
    map_name: str | None = None,
    auto_cam: bool = True,
    spectate_idx: int = 0,
    cam_manual: bool | None = None,
    include_audio: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """Render a full MatchReplay offscreen through BeautifulVis and encode to MP4 (H.264 + stereo AAC audio).

    Uses a pipelined architecture: the GPU renders frames continuously while a dedicated writer
    thread feeds multi-threaded `libx264` (`-threads 0`) over stdin so encoding never stalls GPU draws,
    while the offline stereo audio mixer renders sample-accurate 44.1 kHz PCM synced to every frame.
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg not found on PATH. Install ffmpeg (e.g. `winget install Gyan.FFmpeg`) or set RSV_FFMPEG."
        )
    if not replay.frames:
        raise ValueError("Cannot export an empty replay")

    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    import player.vis  # noqa: F401
    from renderer import RSVRenderer

    ctx = moderngl.create_standalone_context(require=330)
    fbo = None
    color_tex = None
    depth_rb = None
    proc = None
    write_queue: queue.Queue[bytes | None] | None = None
    writer_thread: threading.Thread | None = None
    wav_file: wave.Wave_write | None = None
    tmp_video: Path | None = None
    tmp_wav: Path | None = None

    try:
        if progress_cb is not None:
            progress_cb(0.0, "Initializing BeautifulVis OpenGL renderer...")

        renderer = RSVRenderer(offline_audio=True)
        renderer.window_mode = False
        renderer.show_phys_hud = False
        preset_key = str(quality_preset).lower()
        if preset_key in ("low", "medium", "high"):
            renderer.config.apply_preset(preset_key)
        renderer.samples = max(0, int(msaa))
        renderer.config.gfx_aa = renderer.samples
        renderer.hq_post_fx = (preset_key == "high")
        chosen_map = map_name or replay.map_name or "obsidian"
        renderer.initial_map = chosen_map
        renderer.init_gl(ctx)
        if chosen_map != renderer.map_name:
            renderer.set_map(chosen_map, save=False)

        renderer._auto_cam_key = bool(auto_cam)
        if not auto_cam:
            renderer.spectate_idx = int(spectate_idx)
        renderer.cam_manual = cam_manual

        color_tex = ctx.texture((width, height), 3)
        depth_rb = ctx.depth_renderbuffer((width, height))
        fbo = ctx.framebuffer(color_attachments=[color_tex], depth_attachment=depth_rb)

        driver = ReplayDriver(lookahead_horizon=4.0)
        driver.load(replay, renderer=renderer, autoplay=True)

        # Configure offline deterministic stereo audio mixer if sound stems are present
        audio_eng = getattr(renderer, "audio", None)
        render_audio = bool(include_audio and audio_eng is not None and getattr(audio_eng, "_stems_loaded", False))
        audio_sr = int(getattr(audio_eng, "sample_rate", 44100)) if render_audio else 44100
        if render_audio:
            audio_eng.sync_config(renderer.config)
            audio_eng.set_active(True)
            tmp_video = out.with_name(f".{out.stem}.{os.getpid()}.video_tmp.mp4")
            tmp_wav = out.with_name(f".{out.stem}.{os.getpid()}.audio_tmp.wav")
            wav_file = wave.open(str(tmp_wav), "wb")
            wav_file.setnchannels(2)
            wav_file.setsampwidth(2)
            wav_file.setframerate(audio_sr)
        video_target = tmp_video if render_audio and tmp_video is not None else out

        total_frames = max(1, int(round(replay.duration * fps)) + 1)
        dt = 1.0 / float(fps)

        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-vf",
            "vflip",
            "-c:v",
            "libx264",
            "-preset",
            str(encoder_preset),
            "-threads",
            "0",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video_target),
        ]
        creationflags = 0x08000000 if os.name == "nt" else 0
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
        )
        assert proc.stdin is not None

        # Dedicated background writer thread so ffmpeg pipe writes never stall GPU rendering
        write_queue = queue.Queue(maxsize=12)
        writer_err: list[BaseException] = []

        def _pipe_writer() -> None:
            assert proc is not None and proc.stdin is not None and write_queue is not None
            try:
                while True:
                    chunk = write_queue.get()
                    if chunk is None:
                        break
                    proc.stdin.write(chunk)
            except BaseException as exc:
                writer_err.append(exc)
            finally:
                try:
                    proc.stdin.close()
                except Exception:
                    pass

        writer_thread = threading.Thread(target=_pipe_writer, name="mp4-pipe-writer", daemon=True)
        writer_thread.start()

        t_render_start = time.perf_counter()
        audio_sample_pos = 0
        for frame_i in range(total_frames):
            if cancel_check is not None and cancel_check():
                raise InterruptedError("MP4 export cancelled")
            if writer_err:
                raise RuntimeError(f"ffmpeg pipe write failed: {writer_err[0]}")

            if frame_i > 0:
                driver.advance(dt, renderer=renderer)

            renderer.paint(width, height, fbo, clip_capture=False)
            raw = fbo.read(components=3, alignment=1)
            write_queue.put(raw)

            if render_audio and wav_file is not None and audio_eng is not None:
                target_sample = int(round((frame_i + 1) * audio_sr / float(fps)))
                n_audio = max(1, target_sample - audio_sample_pos)
                audio_sample_pos = target_sample
                wav_file.writeframes(audio_eng._mix_pcm16(n_audio))

            if progress_cb is not None and (frame_i % 15 == 0 or frame_i == total_frames - 1):
                done = frame_i + 1
                frac = (done / float(total_frames)) * (0.97 if render_audio else 0.99)
                elapsed = max(1e-3, time.perf_counter() - t_render_start)
                cur_fps = done / elapsed
                eta = (total_frames - done) / max(cur_fps, 0.1)
                progress_cb(
                    frac,
                    f"Rendering MP4 ({preset_key.title()} · {fps}fps · {renderer.samples}x MSAA): "
                    f"{done}/{total_frames} ({cur_fps:.1f} fps · ETA {_fmt_eta(eta)})",
                )

        if progress_cb is not None:
            progress_cb(0.98, "Muxing stereo AAC audio & finalizing MP4..." if render_audio else "Finalizing MP4 container...")

        if wav_file is not None:
            wav_file.close()
            wav_file = None

        write_queue.put(None)
        writer_thread.join()
        writer_thread = None

        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if writer_err:
            raise RuntimeError(f"ffmpeg pipe write failed: {writer_err[0]}\n{stderr_out}")
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (code {rc}): {stderr_out}")

        if render_audio and tmp_video is not None and tmp_wav is not None:
            mux_cmd = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(tmp_video),
                "-i",
                str(tmp_wav),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(out),
            ]
            mux_res = subprocess.run(
                mux_cmd,
                capture_output=True,
                text=True,
                creationflags=creationflags,
            )
            if mux_res.returncode != 0:
                raise RuntimeError(f"ffmpeg audio mux failed (code {mux_res.returncode}): {mux_res.stderr}")
        return out
    finally:
        if wav_file is not None:
            try:
                wav_file.close()
            except Exception:
                pass
        if write_queue is not None and writer_thread is not None and writer_thread.is_alive():
            try:
                while not write_queue.empty():
                    write_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                write_queue.put_nowait(None)
            except queue.Full:
                pass
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        if writer_thread is not None and writer_thread.is_alive():
            writer_thread.join(timeout=1.0)
        for tmp_p in (tmp_video, tmp_wav):
            if tmp_p is not None and tmp_p.exists():
                try:
                    tmp_p.unlink()
                except OSError:
                    pass
        for obj in (fbo, color_tex, depth_rb):
            try:
                if obj is not None:
                    obj.release()
            except Exception:
                pass
        try:
            ctx.release()
        except Exception:
            pass
