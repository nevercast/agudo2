"""Non-blocking HTTP telemetry shipper for Agudo Dashboard v2.

Designed to have zero impact on training SPS:
- Pure stdlib (`urllib.request` + background daemon thread + bounded queue)
- Discovers `AGUDO_TELEMETRY_URL` and `AGUDO_INGEST_TOKEN` from process env,
  `/workspace/.telemetry.env` (RunPod network volume), or `dashboard/.env.local`
- Silent no-op when unconfigured or `AGUDO_TELEMETRY_DISABLED=1`
- Never raises into the training or evaluation loop on network errors
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    try:
        for raw in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                out[k] = v
    except OSError:
        pass
    return out


def resolve_telemetry_config(
    *,
    url: str | None = None,
    token: str | None = None,
) -> tuple[str, str]:
    """Resolve `(base_url, ingest_token)` from explicit args, env vars, RunPod `/etc/rp_environment`, or `.telemetry.env`."""
    if os.environ.get("AGUDO_TELEMETRY_DISABLED", "").strip().lower() in {"1", "true", "yes"}:
        return "", ""

    # Never accidentally ship synthetic pytest runs to live prod via local .env files
    in_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))

    merged: dict[str, str] = {}
    if not in_pytest:
        candidate_files: list[Path] = [
            REPO_ROOT / "dashboard" / ".env.local",
            Path("/etc/rp_environment"),
            Path("/workspace/.telemetry.env"),
        ]
        explicit_env = os.environ.get("AGUDO_TELEMETRY_ENV_FILE", "").strip()
        if explicit_env:
            candidate_files.append(Path(explicit_env))

        for env_path in candidate_files:
            merged.update(_parse_env_file(env_path))
    else:
        explicit_env = os.environ.get("AGUDO_TELEMETRY_ENV_FILE", "").strip()
        if explicit_env:
            merged.update(_parse_env_file(Path(explicit_env)))

    resolved_url = (
        url
        or os.environ.get("AGUDO_TELEMETRY_URL")
        or merged.get("AGUDO_TELEMETRY_URL")
        or ""
    ).strip().rstrip("/")
    resolved_token = (
        token
        or os.environ.get("AGUDO_INGEST_TOKEN")
        or merged.get("AGUDO_INGEST_TOKEN")
        or ""
    ).strip()
    return resolved_url, resolved_token


def detect_git_sha(repo_root: Path = REPO_ROOT) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        return out.decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""


def detect_gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    return ""


def checkpoint_dict_from_bundle(
    bundle_dir: str | Path,
    *,
    name: str | None = None,
    kind: str = "checkpoint",
    run_id: str | None = None,
    parent_policy_hash: str | None = None,
) -> dict[str, Any] | None:
    """Build a `/api/v1/ingest/checkpoints` payload dict from a bundle's `meta.json`."""
    bdir = Path(bundle_dir)
    meta_path = bdir / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    ph = str(raw.get("policy_hash") or "").strip()
    if not ph:
        return None
    step = int(raw.get("step", 0) or 0)
    iteration = int(raw.get("iteration", 0) or 0)
    rname = str(run_id or raw.get("run_name") or "").strip() or None
    if name:
        cp_name = name
    elif rname and step > 0:
        step_m = step / 1_000_000.0
        step_lbl = f"{step_m:.1f}M" if step_m >= 1.0 else f"{step // 1000}K"
        cp_name = f"{rname}@{step_lbl}"
    elif rname:
        cp_name = f"{rname}@0m"
    else:
        cp_name = bdir.name

    return {
        "policy_hash": ph,
        "run_id": rname,
        "step": step,
        "iteration": iteration,
        "name": cp_name,
        "kind": kind,
        "parent_policy_hash": parent_policy_hash or raw.get("parent_policy_hash"),
        "obs_schema": str(raw.get("obs_schema") or ""),
        "action_schema": str(raw.get("action_schema") or ""),
        "bundle_uri": str(bdir),
    }


def _post_json(
    base_url: str,
    path: str,
    payload: dict[str, Any],
    *,
    token: str = "",
    timeout_s: float = 8.0,
    retries: int = 3,
) -> tuple[bool, str]:
    url = f"{base_url.rstrip('/')}{path}"
    body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Agudo-Learner/2.0",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    last_err = ""
    for attempt in range(max(1, retries)):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if 200 <= resp.status < 300:
                    return True, ""
                last_err = f"HTTP {resp.status}"
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}: {exc.reason}"
            # Don't retry client auth/schema errors (4xx except 429)
            if 400 <= exc.code < 500 and exc.code != 429:
                return False, last_err
        except Exception as exc:
            last_err = str(exc)
        if attempt + 1 < retries:
            time.sleep(min(4.0, 0.5 * (2**attempt)))
    return False, last_err


def _sanitize_row(row: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, float):
            if v != v or v in (float("inf"), float("-inf")):
                continue
            clean[k] = v
        elif isinstance(v, (int, str, bool)) or v is None:
            clean[k] = v
    return clean


class TelemetryClient:
    """Async background telemetry shipper for `AsyncPPORunner`."""

    def __init__(
        self,
        run_id: str,
        *,
        url: str | None = None,
        token: str | None = None,
        flush_interval_s: float = 3.0,
        max_batch_rows: int = 12,
        max_queue_size: int = 256,
        timeout_s: float = 8.0,
    ) -> None:
        self.run_id = str(run_id).strip()
        self.base_url, self.token = resolve_telemetry_config(url=url, token=token)
        self.enabled = bool(self.base_url and self.run_id)
        self.flush_interval_s = max(0.25, float(flush_interval_s))
        self.max_batch_rows = max(1, int(max_batch_rows))
        self.timeout_s = float(timeout_s)

        self._queue: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue(
            maxsize=max(16, int(max_queue_size))
        )
        self._stop_event = threading.Event()
        self._last_warn_ts = 0.0
        self._thread: threading.Thread | None = None

        if self.enabled:
            self._thread = threading.Thread(
                target=self._worker_loop,
                name="agudo-telemetry",
                daemon=True,
            )
            self._thread.start()

    def _warn_throttled(self, msg: str) -> None:
        now = time.monotonic()
        if now - self._last_warn_ts >= 60.0:
            self._last_warn_ts = now
            print(f"[telemetry] warning: {msg}", file=sys.stderr, flush=True)

    def _enqueue(self, path: str, payload: dict[str, Any]) -> None:
        if not self.enabled or self._stop_event.is_set():
            return
        try:
            self._queue.put_nowait((path, payload))
        except queue.Full:
            # Drop oldest item so trainer never stalls or grows unbounded memory
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait((path, payload))
            except queue.Full:
                pass

    def _worker_loop(self) -> None:
        metrics_path = f"/api/v1/ingest/runs/{urllib.parse.quote(self.run_id, safe='')}/metrics"
        pending_metrics: list[dict[str, Any]] = []
        last_flush = time.monotonic()

        def _flush_metrics() -> None:
            nonlocal last_flush
            if not pending_metrics:
                return
            batch = list(pending_metrics)
            pending_metrics.clear()
            last_flush = time.monotonic()
            ok, err = _post_json(
                self.base_url,
                metrics_path,
                {"rows": batch},
                token=self.token,
                timeout_s=self.timeout_s,
            )
            if not ok:
                self._warn_throttled(f"metrics push failed ({err})")

        while True:
            timeout = max(0.05, self.flush_interval_s - (time.monotonic() - last_flush))
            try:
                item = self._queue.get(timeout=timeout)
            except queue.Empty:
                _flush_metrics()
                continue

            if item is None:
                _flush_metrics()
                self._queue.task_done()
                break

            path, payload = item
            try:
                if path == "__metric__":
                    pending_metrics.append(payload)
                    if len(pending_metrics) >= self.max_batch_rows or (
                        time.monotonic() - last_flush >= self.flush_interval_s
                    ):
                        _flush_metrics()
                else:
                    # Flush buffered metrics before zoo/checkpoint/finish so timestamps & iterations align
                    _flush_metrics()
                    ok, err = _post_json(
                        self.base_url,
                        path,
                        payload,
                        token=self.token,
                        timeout_s=self.timeout_s,
                    )
                    if not ok:
                        self._warn_throttled(f"POST {path} failed ({err})")
            finally:
                self._queue.task_done()

    def start_run(
        self,
        *,
        display_name: str | None = None,
        experiment_group: str | None = None,
        tags: list[str] | None = None,
        is_scratch: bool | None = None,
        total_timesteps: float | None = None,
        max_wall_seconds: float | None = None,
        git_sha: str | None = None,
        gpu_name: str | None = None,
        parent_policy_hash: str | None = None,
        parent_run_id: str | None = None,
        parent_relation: str = "",
        config: dict[str, Any] | None = None,
        initial_checkpoint: dict[str, Any] | None = None,
    ) -> None:
        if not self.enabled:
            return
        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "display_name": display_name or self.run_id,
            "git_sha": git_sha if git_sha is not None else detect_git_sha(),
            "gpu_name": gpu_name if gpu_name is not None else detect_gpu_name(),
            "parent_policy_hash": parent_policy_hash,
            "parent_run_id": parent_run_id,
            "parent_relation": parent_relation,
            "config": config or {},
        }
        if experiment_group:
            payload["experiment_group"] = experiment_group
        if tags is not None:
            payload["tags"] = tags
        if is_scratch is not None:
            payload["is_scratch"] = bool(is_scratch)
        if total_timesteps is not None:
            payload["total_timesteps"] = float(total_timesteps)
        if max_wall_seconds is not None and float(max_wall_seconds) > 0:
            payload["max_wall_seconds"] = float(max_wall_seconds)
        if initial_checkpoint:
            payload["initial_checkpoint"] = initial_checkpoint
        self._enqueue("/api/v1/ingest/runs/start", payload)

    def log_metrics(self, row: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self._enqueue("__metric__", _sanitize_row(row))

    def push_zoo(
        self,
        *,
        iteration: int,
        wall_s: float,
        entries: list[dict[str, Any]],
    ) -> None:
        if not self.enabled:
            return
        path = f"/api/v1/ingest/runs/{urllib.parse.quote(self.run_id, safe='')}/zoo"
        self._enqueue(
            path,
            {
                "iteration": int(iteration),
                "wall_s": float(wall_s),
                "entries": entries,
            },
        )

    def register_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        if not self.enabled or not checkpoint:
            return
        self._enqueue("/api/v1/ingest/checkpoints", checkpoint)

    def finish_run(self, status: str = "completed", *, flush_timeout_s: float = 10.0) -> None:
        if not self.enabled:
            return
        path = f"/api/v1/ingest/runs/{urllib.parse.quote(self.run_id, safe='')}/finish"
        self._enqueue(path, {"status": status})
        self._stop_event.set()
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=max(0.5, float(flush_timeout_s)))


# ---------------------------------------------------------------------------
# One-shot synchronous helpers for eval workers & offline scripts
# ---------------------------------------------------------------------------
def push_checkpoints(
    checkpoints: list[dict[str, Any]],
    *,
    url: str | None = None,
    token: str | None = None,
) -> bool:
    base_url, tok = resolve_telemetry_config(url=url, token=token)
    if not base_url or not checkpoints:
        return False
    ok, err = _post_json(
        base_url,
        "/api/v1/ingest/checkpoints",
        {"checkpoints": checkpoints},
        token=tok,
    )
    if not ok:
        print(f"[telemetry] checkpoint push failed: {err}", file=sys.stderr, flush=True)
    return ok


def push_eval_matches(
    matches: list[dict[str, Any]],
    *,
    checkpoints: list[dict[str, Any]] | None = None,
    url: str | None = None,
    token: str | None = None,
) -> bool:
    base_url, tok = resolve_telemetry_config(url=url, token=token)
    if not base_url or not matches:
        return False
    payload: dict[str, Any] = {"matches": matches}
    if checkpoints:
        payload["checkpoints"] = checkpoints
    ok, err = _post_json(
        base_url,
        "/api/v1/ingest/evals/matches",
        payload,
        token=tok,
        timeout_s=15.0,
    )
    if not ok:
        print(f"[telemetry] eval match push failed: {err}", file=sys.stderr, flush=True)
    return ok


def push_diag_probes(
    probes: list[dict[str, Any]],
    *,
    checkpoint: dict[str, Any] | None = None,
    mode: str = "1v1",
    deterministic: bool | None = None,
    url: str | None = None,
    token: str | None = None,
) -> bool:
    base_url, tok = resolve_telemetry_config(url=url, token=token)
    if not base_url or not probes:
        return False
    payload: dict[str, Any] = {
        "mode": mode,
        "probes": probes,
    }
    if checkpoint:
        payload["checkpoint"] = checkpoint
    if deterministic is not None:
        payload["deterministic"] = bool(deterministic)
    ok, err = _post_json(
        base_url,
        "/api/v1/ingest/evals/diag",
        payload,
        token=tok,
        timeout_s=15.0,
    )
    if not ok:
        print(f"[telemetry] diag probe push failed: {err}", file=sys.stderr, flush=True)
    return ok
