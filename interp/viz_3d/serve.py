"""Local HTTP + SSE streaming server for the EntityTx-v2 Three.js 3D Visualizer.

Usage:
    python interp/viz_3d/serve.py --port 8765
    python interp/viz_3d/serve.py --port 8765 --open
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import socketserver
import sys
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

VIZ_DIR = Path(__file__).resolve().parent
REPO_ROOT = VIZ_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from interp.viz_3d.export_trace import (  # noqa: E402
    BALL_FEATURE_NAMES,
    CAR_FEATURE_NAMES,
    CONTEXT_FEATURE_NAMES,
    DEFAULT_CHECKPOINTS,
    ENTITY_SLOT_NAMES,
    QUANT_SCALE,
    extract_static_causal_graph,
    format_action90_label,
    trace_single_frame,
)
from rl.models.entity_tx import DYNAMIC_TYPE_IDS, NUM_DYNAMIC_TOKENS, PAD_FEATURE_DIM  # noqa: E402
from rl.zoo.bundle import load_checkpoint_bundle  # noqa: E402


class MatchStreamEngine:
    """Thread-safe CPU match replay store + on-demand EntityTx-v2 single-frame tracer."""

    def __init__(
        self,
        replay_path: Path,
        checkpoint_specs: Sequence[tuple[str, str | Path]] = DEFAULT_CHECKPOINTS,
    ) -> None:
        self.replay_path = Path(replay_path).resolve()
        if not self.replay_path.is_file():
            raise FileNotFoundError(f"Match replay not found: {self.replay_path}")

        with np.load(self.replay_path, allow_pickle=False) as npz:
            self.meta: dict[str, Any] = json.loads(str(npz["meta_json"].item()))
            self.dyn_features_q = np.array(npz["dyn_features_q"], copy=True)
            self.valid_mask = np.array(npz["valid_mask"], copy=True)
            self.pad_features_q = np.array(npz["pad_features_q"], copy=True)
            self.action_mask = np.array(npz["action_mask"], copy=True)
            self.score = np.array(npz["score"], copy=True)
            self.time_remaining = np.array(npz["time_remaining"], copy=True)
            self.is_kickoff = np.array(npz["is_kickoff"], copy=True)
            self.action_taken = np.array(npz["action_taken"], copy=True)

        self.feat_scale = float(self.meta.get("quant_scale", 1000.0))
        self.num_frames = int(self.dyn_features_q.shape[0])

        self._infer_lock = threading.Lock()
        self.models: dict[str, Any] = {}
        self.causal_graphs: dict[str, dict[str, Any]] = {}
        self.checkpoint_order: list[str] = []

        for name, rel_or_abs in checkpoint_specs:
            p = Path(rel_or_abs)
            if not p.is_absolute():
                p = (REPO_ROOT / p).resolve()
            if not (p / "weights.pt").is_file():
                continue
            mdl, _meta, _ = load_checkpoint_bundle(p, device="cpu", load_train_state=False)
            mdl.eval()
            self.models[name] = mdl
            self.checkpoint_order.append(name)
            self.causal_graphs[name] = extract_static_causal_graph(mdl, topk=16, geva_topk=6)

        if not self.models:
            raise FileNotFoundError(f"No valid checkpoints found in {checkpoint_specs}")

        self.default_checkpoint = self.checkpoint_order[0]
        prim_mdl = self.models[self.default_checkpoint]
        cfg = prim_mdl.cfg
        self.arch: dict[str, Any] = {
            "name": "ActorCriticEntityTx-v2",
            "d_model": int(cfg.d_model),
            "n_heads": int(cfg.n_heads),
            "n_layers": int(cfg.n_layers),
            "ffn_dim": int(cfg.ffn_dim),
            "activation": str(cfg.activation),
            "entity_count": int(cfg.entity_count),
            "entity_dim": int(cfg.entity_dim),
            "num_dynamic_tokens": NUM_DYNAMIC_TOKENS,
            "num_pads": 34,
            "pad_feature_dim": PAD_FEATURE_DIM,
            "num_actions": int(cfg.num_actions),
            "equivariant_x_mirror": bool(cfg.equivariant_x_mirror),
            "actor_params": int(prim_mdl.parameter_counts()["actor"]),
            "total_params": int(prim_mdl.parameter_counts()["total"]),
            "slot_names": list(ENTITY_SLOT_NAMES),
            "dynamic_type_ids": list(DYNAMIC_TYPE_IDS),
            "pool_slots": ["Ego", "Ball", "Context", "Mean"],
            "action_labels": [format_action90_label(i) for i in range(90)],
            "action_mirror_perm": prim_mdl._action_mirror_perm.detach().cpu().tolist(),
            "car_feature_names": list(CAR_FEATURE_NAMES),
            "ball_feature_names": list(BALL_FEATURE_NAMES),
            "context_feature_names": list(CONTEXT_FEATURE_NAMES),
        }

    def status_payload(self) -> dict[str, Any]:
        return {
            "available": True,
            "num_frames": self.num_frames,
            "fps": int(self.meta.get("fps", 15)),
            "duration_s": float(self.meta.get("duration_s", self.num_frames / 15.0)),
            "mode": str(self.meta.get("mode", "1v1")),
            "blue_name": str(self.meta.get("blue_name", "Blue")),
            "orange_name": str(self.meta.get("orange_name", "Orange")),
            "final_score": list(self.meta.get("final_score", [0, 0])),
            "goal_frames": list(self.meta.get("goal_frames", [])),
            "checkpoints": list(self.checkpoint_order),
            "default_checkpoint": self.default_checkpoint,
            "quant_scale": QUANT_SCALE,
            "arch": self.arch,
        }

    def causal_graph_payload(self, ckpt_name: str | None) -> dict[str, Any]:
        name = ckpt_name if ckpt_name in self.causal_graphs else self.default_checkpoint
        return {
            "checkpoint": name,
            "quant_scale": QUANT_SCALE,
            "causal_graph": self.causal_graphs[name],
            "arch": self.arch,
        }

    def _build_obs_tensors(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        entities = torch.zeros((42, 26), dtype=torch.float32)
        entities[:8, :26] = torch.from_numpy(self.dyn_features_q[idx].astype(np.float32) / self.feat_scale)
        entities[8:42, :11] = torch.from_numpy(self.pad_features_q[idx].astype(np.float32) / self.feat_scale)

        entity_mask = torch.ones((42,), dtype=torch.uint8)
        entity_mask[:8] = torch.from_numpy(self.valid_mask[idx])
        action_mask = torch.from_numpy(self.action_mask[idx].copy())
        return entities, entity_mask, action_mask

    def compute_frame_payload(
        self,
        idx: int,
        *,
        ckpt_name: str | None = None,
        include_diff: bool = False,
    ) -> dict[str, Any]:
        clamped_idx = max(0, min(self.num_frames - 1, int(idx)))
        prim_name = ckpt_name if ckpt_name in self.models else self.default_checkpoint
        sec_name: str | None = None
        if include_diff and len(self.checkpoint_order) > 1:
            sec_name = self.checkpoint_order[1] if prim_name == self.checkpoint_order[0] else self.checkpoint_order[0]

        entities, entity_mask, action_mask = self._build_obs_tensors(clamped_idx)
        t_rem = float(self.time_remaining[clamped_idx])
        mode_tag = str(self.meta.get("mode", "1v1"))
        frame_label = f"{mode_tag} t-{t_rem:05.1f}s (#{clamped_idx})"
        desc = f"{self.meta.get('blue_name', 'Blue')} vs {self.meta.get('orange_name', 'Orange')}"

        with self._infer_lock:
            prim_frame = trace_single_frame(
                self.models[prim_name],
                entities,
                entity_mask,
                action_mask,
                frame_id=f"match_{clamped_idx}",
                label=frame_label,
                description=desc,
                mode=mode_tag,
                include_extras=True,
            )
            sec_frame = None
            if sec_name is not None:
                sec_frame = trace_single_frame(
                    self.models[sec_name],
                    entities,
                    entity_mask,
                    action_mask,
                    frame_id=f"match_{clamped_idx}",
                    label=frame_label,
                    description=desc,
                    mode=mode_tag,
                    include_extras=False,
                )

        act_taken = int(self.action_taken[clamped_idx])
        return {
            "checkpoint": prim_name,
            "secondary_checkpoint": sec_name,
            "quant_scale": QUANT_SCALE,
            "frame": prim_frame,
            "secondary_frame": sec_frame,
            "match": {
                "idx": clamped_idx,
                "num_frames": self.num_frames,
                "fps": int(self.meta.get("fps", 15)),
                "score": [int(self.score[clamped_idx, 0]), int(self.score[clamped_idx, 1])],
                "time_remaining": round(t_rem, 2),
                "is_kickoff": bool(self.is_kickoff[clamped_idx] > 0),
                "action_taken": act_taken,
                "action_taken_label": format_action90_label(act_taken),
            },
        }


class _MatchEngineHolder:
    """Lazy thread-safe container for an optional MatchStreamEngine."""

    def __init__(
        self,
        replay_path: Path,
        checkpoint_specs: Sequence[tuple[str, str | Path]] = DEFAULT_CHECKPOINTS,
    ) -> None:
        self.replay_path = Path(replay_path).resolve()
        self.checkpoint_specs = checkpoint_specs
        self._lock = threading.Lock()
        self._engine: MatchStreamEngine | None = None
        self._checked = False

    def get(self) -> MatchStreamEngine | None:
        if self._checked:
            return self._engine
        with self._lock:
            if not self._checked:
                if self.replay_path.is_file():
                    self._engine = MatchStreamEngine(self.replay_path, self.checkpoint_specs)
                self._checked = True
        return self._engine


class _VizHTTPHandler(http.server.SimpleHTTPRequestHandler):
    """Static + live single-frame / SSE match streaming HTTP handler."""

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".html": "text/html; charset=utf-8",
    }

    def __init__(self, *args: Any, engine_holder: _MatchEngineHolder, **kwargs: Any) -> None:
        self.engine_holder = engine_holder
        super().__init__(*args, **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, must-revalidate")
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        if not parsed.path.startswith("/api/"):
            super().do_GET()
            return

        qs = urllib.parse.parse_qs(parsed.query)
        engine = self.engine_holder.get()

        if parsed.path == "/api/match/status":
            if engine is None:
                self._send_json(200, {"available": False})
                return
            self._send_json(200, engine.status_payload())
            return

        if engine is None:
            self._send_json(404, {"error": "No match_replay.npz loaded on server."})
            return

        if parsed.path == "/api/match/causal_graph":
            ckpt = qs.get("ckpt", [None])[0]
            self._send_json(200, engine.causal_graph_payload(ckpt))
            return

        if parsed.path == "/api/match/frame":
            try:
                idx = int(qs.get("idx", ["0"])[0])
            except ValueError:
                idx = 0
            ckpt = qs.get("ckpt", [None])[0]
            diff = qs.get("diff", ["0"])[0] in ("1", "true", "yes")
            payload = engine.compute_frame_payload(idx, ckpt_name=ckpt, include_diff=diff)
            self._send_json(200, payload)
            return

        if parsed.path == "/api/match/stream":
            try:
                start_idx = max(0, int(qs.get("start", ["0"])[0]))
            except ValueError:
                start_idx = 0
            try:
                fps = float(qs.get("fps", [str(engine.meta.get("fps", 15))])[0])
            except ValueError:
                fps = 15.0
            fps = max(1.0, min(60.0, fps))
            dt = 1.0 / fps
            ckpt = qs.get("ckpt", [None])[0]
            diff = qs.get("diff", ["0"])[0] in ("1", "true", "yes")

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            next_t = time.perf_counter()
            try:
                for idx in range(start_idx, engine.num_frames):
                    payload = engine.compute_frame_payload(idx, ckpt_name=ckpt, include_diff=diff)
                    msg = f"event: frame\nid: {idx}\ndata: {json.dumps(payload, separators=(',', ':'), allow_nan=False)}\n\n"
                    self.wfile.write(msg.encode("utf-8"))
                    self.wfile.flush()

                    next_t += dt
                    sleep_s = next_t - time.perf_counter()
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
                    elif sleep_s < -0.25:
                        next_t = time.perf_counter()

                self.wfile.write(b'event: end\ndata: {"done":true}\n\n')
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return
            return

        self._send_json(404, {"error": f"Unknown endpoint: {parsed.path}"})


class ReusableThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_server(
    port: int = 8765,
    directory: str | Path = VIZ_DIR,
    host: str = "127.0.0.1",
    match_replay_path: str | Path | None = None,
    checkpoint_specs: Sequence[tuple[str, str | Path]] = DEFAULT_CHECKPOINTS,
) -> ReusableThreadingHTTPServer:
    """Create a configured local HTTP + SSE streaming server serving `directory`."""
    replay = Path(match_replay_path) if match_replay_path is not None else (Path(directory) / "match_replay.npz")
    holder = _MatchEngineHolder(replay, checkpoint_specs=checkpoint_specs)
    # Pre-warm when replay exists so first UI request is instant
    holder.get()
    handler = functools.partial(
        _VizHTTPHandler,
        directory=str(Path(directory).resolve()),
        engine_holder=holder,
    )
    return ReusableThreadingHTTPServer((host, int(port)), handler)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Serve EntityTx-v2 Three.js 3D Visualizer + live SSE streaming.")
    ap.add_argument("--host", type=str, default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765)")
    ap.add_argument("--match-replay", type=str, default=None, help="Optional path to match_replay.npz")
    ap.add_argument("--open", action="store_true", help="Open viewer in default browser")
    args = ap.parse_args(argv)

    server = create_server(
        port=args.port,
        directory=VIZ_DIR,
        host=args.host,
        match_replay_path=args.match_replay,
    )
    actual_port = int(server.server_address[1])
    url = f"http://{args.host}:{actual_port}/index.html"
    print(f"Serving EntityTx-v2 3D Visualizer at {url} (Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down visualizer server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
