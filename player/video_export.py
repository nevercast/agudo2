"""Headless / offscreen BeautifulVis -> MP4 exporter using standalone ModernGL + multi-threaded ffmpeg."""
from __future__ import annotations

import os
import queue
import shutil
import subprocess
import threading
import time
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
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """Render a full MatchReplay offscreen through BeautifulVis and encode to MP4.

    Uses a pipelined architecture: the GPU renders frames continuously while a dedicated writer
    thread feeds multi-threaded `libx264` (`-threads 0`) over stdin so encoding never stalls GPU draws.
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

    try:
        if progress_cb is not None:
            progress_cb(0.0, "Initializing BeautifulVis OpenGL renderer...")

        renderer = RSVRenderer()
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

        driver = ReplayDriver()
        driver.load(replay, renderer=renderer, autoplay=True)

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
            str(out),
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

            if progress_cb is not None and (frame_i % 15 == 0 or frame_i == total_frames - 1):
                done = frame_i + 1
                frac = done / float(total_frames)
                elapsed = max(1e-3, time.perf_counter() - t_render_start)
                cur_fps = done / elapsed
                eta = (total_frames - done) / max(cur_fps, 0.1)
                progress_cb(
                    frac,
                    f"Rendering MP4 ({preset_key.title()} · {fps}fps · {renderer.samples}x MSAA): "
                    f"{done}/{total_frames} ({cur_fps:.1f} fps · ETA {_fmt_eta(eta)})",
                )

        if progress_cb is not None:
            progress_cb(0.99, "Finalizing MP4 container...")

        write_queue.put(None)
        writer_thread.join()
        writer_thread = None

        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if writer_err:
            raise RuntimeError(f"ffmpeg pipe write failed: {writer_err[0]}\n{stderr_out}")
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (code {rc}): {stderr_out}")
        return out
    finally:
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
