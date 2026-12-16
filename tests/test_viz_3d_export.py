"""Tests for EntityTx-v2 3D WebGL trace exporter, match recorder, and SSE streaming server."""
from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import numpy as np

from interp.viz_3d.export_trace import (
    DEFAULT_CHECKPOINTS,
    export_trace_json,
    format_action90_label,
)
from interp.viz_3d.record_match import record_regulation_match
from interp.viz_3d.serve import VIZ_DIR, create_server


def test_action90_labels_complete() -> None:
    labels = [format_action90_label(i) for i in range(90)]
    assert len(labels) == 90
    assert all(isinstance(lbl, str) and len(lbl) > 0 for lbl in labels)


def test_export_trace_shape_parity_and_size(tmp_path: Path) -> None:
    out_json = tmp_path / "trace.json"
    written = export_trace_json(out_json, DEFAULT_CHECKPOINTS, seed=2026, topk=16)
    assert written.is_file()

    size_bytes = written.stat().st_size
    assert size_bytes < 2 * 1024 * 1024, f"Trace JSON exceeded 2 MB: {size_bytes} bytes"

    data = json.loads(written.read_text(encoding="utf-8"))
    arch = data["arch"]
    assert arch["d_model"] == 256
    assert arch["n_heads"] == 4
    assert arch["n_layers"] == 3
    assert arch["ffn_dim"] == 768
    assert arch["num_dynamic_tokens"] == 8
    assert arch["num_pads"] == 34
    assert arch["num_actions"] == 90
    assert len(arch["action_labels"]) == 90
    assert len(arch["action_mirror_perm"]) == 90

    prim = data["default_checkpoint"]
    ckpt = data["checkpoints"][prim]
    frames = ckpt["frames"]
    assert len(frames) == 4
    assert [f["id"] for f in frames] == [
        "kickoff",
        "midfield_challenge",
        "shadow_defense",
        "high_aerial",
    ]

    q_scale = float(data["quant_scale"])
    for frame in frames:
        assert frame["trace_parity_err"] < 1e-4
        assert len(frame["valid_mask"]) == 8
        assert len(frame["action_mask"]) == 90
        assert len(frame["pitch"]["entities"]) == 8
        assert len(frame["pitch"]["pads"]) == 34
        assert len(frame["in_proj_q"]) == 8 * 256
        assert len(frame["pad_attn_q"]) == 4 * 8 * 34  # 4 pad cross-attn heads
        assert len(frame["pad_out_q"]) == 8 * 256
        assert len(frame["blocks"]) == 3

        total_mlp_per_track = 0
        total_self_attn_heads = 0
        for blk in frame["blocks"]:
            assert len(blk["self_attn_q"]) == 4 * 8 * 8  # 4 heads x 8 x 8
            assert len(blk["ffn_act_q"]) == 8 * 768      # 8 tracks x 768 MLP neurons
            assert len(blk["resid_q"]) == 8 * 256
            assert len(blk["h2_q"]) == 8 * 256
            total_mlp_per_track += len(blk["ffn_act_q"]) // 8
            total_self_attn_heads += 4

        assert total_mlp_per_track == 2304
        assert total_self_attn_heads == 12
        assert len(frame["pool_in_q"]) == 1024
        assert len(frame["pool_out_q"]) == 256
        assert len(frame["actor_logits_q"]) == 90
        assert len(frame["actor_probs_q"]) == 90
        prob_sum = sum(frame["actor_probs_q"]) / q_scale
        assert 0.98 <= prob_sum <= 1.02

    # Verify static Top-16 causal graph indices & bounds
    cg = ckpt["causal_graph"]
    assert cg["topk"] == 16
    assert len(cg["in_proj_up_i"]) == 256
    assert all(len(row) == 16 and all(0 <= idx < 26 for idx in row) for row in cg["in_proj_up_i"])

    assert len(cg["blocks"]) == 3
    for blk_cg in cg["blocks"]:
        assert len(blk_cg["fc1_up_i"]) == 768
        assert len(blk_cg["fc2_dn_i"]) == 768
        assert len(blk_cg["geva_i"]) == 768
        assert all(len(row) == 16 and all(0 <= idx < 256 for idx in row) for row in blk_cg["fc1_up_i"])
        assert all(len(row) == 16 and all(0 <= idx < 256 for idx in row) for row in blk_cg["fc2_dn_i"])
        assert all(len(row) == 6 and all(0 <= idx < 90 for idx in row) for row in blk_cg["geva_i"])

    assert len(cg["pool_up_i"]) == 256
    assert all(len(row) == 16 and all(0 <= idx < 1024 for idx in row) for row in cg["pool_up_i"])

    assert len(cg["head_up_i"]) == 90
    assert all(len(row) == 16 and all(0 <= idx < 256 for idx in row) for row in cg["head_up_i"])


def test_serve_static_endpoints_200_ok() -> None:
    assert (VIZ_DIR / "sample_trace.json").is_file()
    assert (VIZ_DIR / "sample_trace.json").stat().st_size < 2 * 1024 * 1024

    server = create_server(port=0, directory=VIZ_DIR)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for path, expected_ct in (
            ("/index.html", "text/html"),
            ("/style.css", "text/css"),
            ("/app.js", "application/javascript"),
            ("/sample_trace.json", "application/json"),
        ):
            url = f"http://127.0.0.1:{port}{path}"
            with urllib.request.urlopen(url, timeout=5) as resp:
                assert resp.status == 200
                ct = resp.headers.get("Content-Type", "")
                assert expected_ct in ct, f"Unexpected Content-Type for {path}: {ct}"
                body = resp.read()
                assert len(body) > 0
                if path == "/sample_trace.json":
                    parsed = json.loads(body.decode("utf-8"))
                    assert parsed["arch"]["name"] == "ActorCriticEntityTx-v2"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_record_match_and_sse_streaming(tmp_path: Path) -> None:
    npz_path = tmp_path / "mini_match.npz"
    written = record_regulation_match(
        mode="1v1",
        blue_spec="interp/outputs/candidates/soup_19b_20b_50",
        orange_spec="atba",
        seconds=4.0,
        seed=42,
        out_path=npz_path,
    )
    assert written.is_file()

    with np.load(written, allow_pickle=False) as npz:
        meta = json.loads(str(npz["meta_json"].item()))
        n_frames = int(meta["num_frames"])
        assert n_frames >= 60
        assert meta["fps"] == 15
        assert npz["dyn_features_q"].shape == (n_frames, 8, 26)
        assert npz["dyn_features_q"].dtype == np.int16
        assert npz["valid_mask"].shape == (n_frames, 8)
        assert npz["valid_mask"].dtype == np.uint8
        assert npz["pads"].shape == (n_frames, 34)
        assert npz["pad_features_q"].shape == (n_frames, 34, 11)
        assert npz["action_mask"].shape == (n_frames, 90)
        assert npz["cars"].shape == (n_frames, 8, 7)
        assert npz["cars"].dtype == np.float16
        assert npz["ball"].shape == (n_frames, 6)
        assert npz["ball"].dtype == np.float16
        assert npz["score"].shape == (n_frames, 2)
        assert npz["time_remaining"].shape == (n_frames,)
        assert npz["is_kickoff"].shape == (n_frames,)
        assert npz["action_taken"].shape == (n_frames,)

    # Spin up serve.py pointing at the temporary match replay and test live APIs + SSE
    server = create_server(port=0, directory=VIZ_DIR, match_replay_path=written)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/match/status", timeout=5) as r:
            assert r.status == 200
            status = json.loads(r.read().decode("utf-8"))
            assert status["available"] is True
            assert status["num_frames"] == n_frames
            assert status["fps"] == 15
            assert "soup_19b_20b_50" in status["checkpoints"]

        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/match/causal_graph?ckpt=soup_19b_20b_50", timeout=5
        ) as r:
            assert r.status == 200
            cg_resp = json.loads(r.read().decode("utf-8"))
            assert cg_resp["causal_graph"]["topk"] == 16
            assert len(cg_resp["causal_graph"]["blocks"]) == 3

        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/match/frame?idx=10&ckpt=soup_19b_20b_50&diff=1", timeout=5
        ) as r:
            assert r.status == 200
            fr_resp = json.loads(r.read().decode("utf-8"))
            assert fr_resp["match"]["idx"] == 10
            assert fr_resp["frame"]["trace_parity_err"] < 1e-4
            assert len(fr_resp["frame"]["blocks"]) == 3
            assert fr_resp["secondary_frame"] is not None

        # Test SSE /api/match/stream pushing multiple live frames
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/match/stream?start=0&fps=60&ckpt=soup_19b_20b_50",
            timeout=5,
        ) as r:
            assert r.status == 200
            assert "text/event-stream" in r.headers.get("Content-Type", "")
            received_frames: list[int] = []
            for raw_line in r:
                line = raw_line.decode("utf-8").strip()
                if line.startswith("data: "):
                    payload = json.loads(line[6:])
                    if "match" in payload:
                        received_frames.append(int(payload["match"]["idx"]))
                        assert payload["frame"]["trace_parity_err"] < 1e-4
                        if len(received_frames) >= 3:
                            break
            assert received_frames == [0, 1, 2]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
