"""Isolated persistent child-process worker for CPU match simulation (zero GIL contention with OpenGL)."""
from __future__ import annotations

import gc
import multiprocessing
import os
import sys
import traceback
from typing import Any


def _lower_process_priority() -> None:
    """Drop background simulation worker priority so live OpenGL & Audio never starve on 4-core CPUs."""
    if sys.platform == "win32":
        try:
            import ctypes

            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            handle = k32.GetCurrentProcess()
            k32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    else:
        try:
            os.nice(5)
        except Exception:
            pass


def sim_worker_server_loop(cmd_conn: Any, out_conn: Any, cancel_ev: Any) -> None:
    """Long-lived child process: pre-imports torch/sim_core once, then serves matches on demand."""
    _lower_process_priority()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    try:
        import torch

        try:
            torch.set_num_threads(1)
        except Exception:
            pass
        from player.match_engine import simulate_match
    except Exception as exc:
        traceback.print_exc()
        try:
            out_conn.send(("boot_error", f"{type(exc).__name__}: {exc}"))
        except Exception:
            pass
        return

    try:
        out_conn.send(("boot_ok",))
    except (BrokenPipeError, EOFError, OSError):
        return

    while True:
        try:
            cmd = cmd_conn.recv()
        except (EOFError, OSError):
            break
        if not cmd:
            break
        op = cmd[0]
        if op == "shutdown":
            break
        if op != "run":
            continue

        _, job_id, config, repo_root_str, buffer_ahead_seconds = cmd

        def _on_progress(prog: Any) -> None:
            try:
                out_conn.send(("progress", job_id, prog))
            except (BrokenPipeError, EOFError, OSError):
                pass

        def _on_init(rep: Any) -> None:
            out_conn.send(
                (
                    "init",
                    job_id,
                    {
                        "fps": rep.fps,
                        "map_name": rep.map_name,
                        "seed": rep.seed,
                        "regulation_seconds": rep.regulation_seconds,
                        "num_blue": rep.num_blue,
                        "num_orange": rep.num_orange,
                        "players": rep.players,
                        "estimated_duration": rep.estimated_duration,
                    },
                )
            )

        def _on_chunk(frames: list[dict[str, Any]], goals: list[Any], est_dur: float) -> None:
            out_conn.send(("chunk", job_id, frames, goals, est_dur))

        def _on_ready(_rep: Any) -> None:
            out_conn.send(("ready", job_id))

        try:
            replay = simulate_match(
                config,
                progress_cb=_on_progress,
                on_init=_on_init,
                on_ready=_on_ready,
                on_chunk=_on_chunk,
                chunk_size=12,
                buffer_ahead_seconds=float(buffer_ahead_seconds),
                cancel_check=cancel_ev.is_set,
                repo_root=repo_root_str,
                keep_frames=False,
            )
            if cancel_ev.is_set():
                out_conn.send(("cancelled", job_id))
            else:
                out_conn.send(
                    (
                        "done",
                        job_id,
                        replay.final_score_blue,
                        replay.final_score_orange,
                        replay.went_overtime,
                        replay.sim_elapsed_seconds,
                    )
                )
            del replay
            gc.collect()
        except InterruptedError:
            try:
                out_conn.send(("cancelled", job_id))
            except (BrokenPipeError, EOFError, OSError):
                break
        except Exception as exc:
            traceback.print_exc()
            try:
                out_conn.send(("error", job_id, f"{type(exc).__name__}: {exc}"))
            except (BrokenPipeError, EOFError, OSError):
                break


class PersistentSimProcess:
    """Manages one warm spawned simulation child process for instant match startup + zero GIL contention."""

    def __init__(self) -> None:
        self._ctx = multiprocessing.get_context("spawn")
        self._proc: Any = None
        self._cmd_send: Any = None
        self._out_recv: Any = None
        self._cancel_ev: Any = None
        self._booted = False
        self._job_counter = 0

    def ensure_started(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        self.shutdown()
        cmd_recv, cmd_send = self._ctx.Pipe(duplex=False)
        out_recv, out_send = self._ctx.Pipe(duplex=False)
        cancel_ev = self._ctx.Event()
        proc = self._ctx.Process(
            target=sim_worker_server_loop,
            args=(cmd_recv, out_send, cancel_ev),
            daemon=True,
        )
        proc.start()
        cmd_recv.close()
        out_send.close()
        self._proc = proc
        self._cmd_send = cmd_send
        self._out_recv = out_recv
        self._cancel_ev = cancel_ev
        self._booted = False

    def next_job_id(self) -> int:
        self._job_counter += 1
        return self._job_counter

    def start_job(self, config: Any, repo_root_str: str | None, buffer_ahead_seconds: float) -> int:
        self.ensure_started()
        assert self._cancel_ev is not None and self._cmd_send is not None
        self._cancel_ev.clear()
        job_id = self.next_job_id()
        self._cmd_send.send(("run", job_id, config, repo_root_str, float(buffer_ahead_seconds)))
        return job_id

    def cancel_current(self) -> None:
        if self._cancel_ev is not None:
            try:
                self._cancel_ev.set()
            except Exception:
                pass

    @property
    def out_recv(self) -> Any:
        return self._out_recv

    def is_alive(self) -> bool:
        return self._proc is not None and bool(self._proc.is_alive())

    def shutdown(self) -> None:
        if self._cancel_ev is not None:
            try:
                self._cancel_ev.set()
            except Exception:
                pass
        if self._cmd_send is not None:
            try:
                self._cmd_send.send(("shutdown",))
            except Exception:
                pass
            try:
                self._cmd_send.close()
            except Exception:
                pass
            self._cmd_send = None
        if self._out_recv is not None:
            try:
                self._out_recv.close()
            except Exception:
                pass
            self._out_recv = None
        if self._proc is not None:
            try:
                self._proc.join(0.6)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(0.5)
            except Exception:
                pass
            self._proc = None
        self._cancel_ev = None
        self._booted = False
