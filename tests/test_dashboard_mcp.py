"""Comprehensive tests for the authenticated /mcp Streamable HTTP endpoint and SSE push notifications."""
from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import uvicorn
from fastapi.testclient import TestClient

from dashboard.backend.app import create_app
from dashboard.backend.config import ServerConfig
from dashboard.backend.db import TelemetryDB


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_client(
    tmp_path: Path,
    *,
    ingest_token: str = "tok-ingest",
    ui_token: str = "tok-ui",
    mcp_token: str = "tok-mcp-secret",
    seed_default_rules: bool = True,
    stale_seconds: int = 180,
) -> TestClient:
    cfg = ServerConfig(
        db_path=tmp_path / "telemetry.sqlite",
        ingest_token=ingest_token,
        ui_token=ui_token,
        cookie_secret="test-cookie",
        default_webhook_url="",
        stale_seconds=stale_seconds,
        mcp_token=mcp_token,
    )
    app = create_app(
        config=cfg,
        seed_default_rules=seed_default_rules,
        start_monitor=False,
    )
    return TestClient(app)


def _rpc(
    client: TestClient,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    req_id: int | None = 1,
    token: str = "tok-mcp-secret",
    session_id: str | None = None,
    use_api_key_header: bool = False,
) -> Any:
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if token:
        if use_api_key_header:
            headers["X-API-Key"] = token
        else:
            headers["Authorization"] = f"Bearer {token}"
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if req_id is not None:
        body["id"] = req_id
    if params is not None:
        body["params"] = params
    return client.post("/mcp", headers=headers, json=body)


def _call_tool(
    client: TestClient,
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    session_id: str | None = None,
    token: str = "tok-mcp-secret",
) -> dict[str, Any]:
    resp = _rpc(
        client,
        "tools/call",
        {"name": name, "arguments": arguments or {}},
        session_id=session_id,
        token=token,
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert "result" in payload, payload
    result = payload["result"]
    assert not result.get("isError"), result
    return json.loads(result["content"][0]["text"])


def test_mcp_strict_auth_isolation_and_fail_closed(tmp_path: Path) -> None:
    # 1) Fail-closed 503 when AGUDO_MCP_TOKEN is unset
    disabled_client = _make_client(tmp_path / "disabled", mcp_token="")
    r_disabled = _rpc(disabled_client, "initialize", token="anything")
    assert r_disabled.status_code == 503

    # 2) Strict isolation: ingest & UI tokens rejected on /mcp; MCP token rejected on ingest & UI
    client = _make_client(tmp_path / "enabled")
    assert _rpc(client, "initialize", token="").status_code == 401
    assert _rpc(client, "initialize", token="tok-ingest").status_code == 401
    assert _rpc(client, "initialize", token="tok-ui").status_code == 401
    assert client.get("/mcp", headers={"Authorization": "Bearer tok-ui"}).status_code == 401

    assert (
        client.get("/api/v1/runs", headers={"Authorization": "Bearer tok-mcp-secret"}).status_code
        == 401
    )
    assert (
        client.post(
            "/api/v1/ingest/runs/start",
            headers={"Authorization": "Bearer tok-mcp-secret"},
            json={"run_id": "nope"},
        ).status_code
        == 401
    )

    # 3) Dedicated MCP token works via Bearer and X-API-Key
    r_ok = _rpc(client, "initialize", {"protocolVersion": "2025-03-26"}, token="tok-mcp-secret")
    assert r_ok.status_code == 200
    sid = r_ok.headers.get("mcp-session-id")
    assert sid
    assert r_ok.json()["result"]["serverInfo"]["name"] == "agudo-telemetry"

    r_apikey = _rpc(client, "ping", session_id=sid, token="tok-mcp-secret", use_api_key_header=True)
    assert r_apikey.status_code == 200
    assert r_apikey.json()["result"] == {}


def test_mcp_all_monitoring_analytics_and_alert_tools(tmp_path: Path) -> None:
    client = _make_client(tmp_path, seed_default_rules=True, stale_seconds=120)
    ingest_hdr = {"Authorization": "Bearer tok-ingest"}

    # Initialize MCP session
    init_r = _rpc(client, "initialize", {"protocolVersion": "2025-03-26"})
    assert init_r.status_code == 200
    sid = init_r.headers["mcp-session-id"]
    assert _rpc(client, "notifications/initialized", req_id=None, session_id=sid).status_code == 202

    # Verify tools/list & resources/list
    tools_r = _rpc(client, "tools/list", session_id=sid).json()["result"]["tools"]
    tool_names = {t["name"] for t in tools_r}
    assert {
        "get_fleet_status",
        "inspect_run",
        "get_metric_series",
        "update_run_meta",
        "get_league",
        "get_benchmarks",
        "get_lineage",
        "list_alert_rules",
        "upsert_alert_rule",
        "delete_alert_rule",
        "list_alert_events",
        "ack_alerts",
        "wait_for_alert",
    }.issubset(tool_names)

    res_list = _rpc(client, "resources/list", session_id=sid).json()["result"]["resources"]
    assert len(res_list) == 5

    # Seed parent checkpoint + 2 runs: one active (with ETA, hardware TDP cap, ExIt phase, Zoo) + one failed with reason
    parent_hash = "11" * 32
    child_hash = "22" * 32
    anchor_hash = "33" * 32
    client.post(
        "/api/v1/ingest/checkpoints",
        headers=ingest_hdr,
        json={
            "checkpoints": [
                {"policy_hash": parent_hash, "name": "gen5-sl-root@0m", "kind": "sl_warmstart", "step": 0},
                {"policy_hash": anchor_hash, "name": "external_nexto", "kind": "external", "step": 0},
            ]
        },
    )

    client.post(
        "/api/v1/ingest/runs/start",
        headers=ingest_hdr,
        json={
            "run_id": "gen5-active-run",
            "gpu_name": "NVIDIA RTX 5090",
            "total_timesteps": 100_000_000,
            "parent_policy_hash": parent_hash,
            "parent_relation": "init_from_bundle",
            "config": {"ppo": {"epochs": 2}, "exit": {"enabled": True, "max_phases": 4}},
            "dispatch_webhooks": False,
        },
    )
    client.post(
        "/api/v1/ingest/runs/gen5-active-run/metrics",
        headers=ingest_hdr,
        json={
            "dispatch_webhooks": False,
            "rows": [
                {
                    "iteration": 1,
                    "timesteps": 20_000_000,
                    "wall_s": 100.0,
                    "perf/overall_sps": 200_000.0,
                    "ppo/ev_sparse": 0.81,
                    "ppo/entropy": 2.35,
                    "ppo/approx_kl": 0.002,
                    "hw/gpu_util_pct": 100.0,
                    "hw/gpu_power_w": 199.0,
                    "hw/gpu_power_limit_w": 200.0,
                    "hw/gpu_power_pct": 99.5,
                    "hw/gpu_clock_mhz": 2150.0,
                    "hw/gpu_temp_c": 74.0,
                },
                {
                    "iteration": 2,
                    "timesteps": 40_000_000,
                    "wall_s": 200.0,
                    "perf/overall_sps": 200_000.0,
                    "ppo/ev_sparse": 0.83,
                    "ppo/entropy": 2.30,
                    "ppo/approx_kl": 0.0021,
                    "event": "exit_phase",
                    "exit/round": 1.0,
                    "exit/step": 40_000_000.0,
                    "exit/accepted": 1.0,
                    "exit/h2h_win_rate": 0.62,
                },
            ],
        },
    )
    client.post(
        "/api/v1/ingest/runs/gen5-active-run/zoo",
        headers=ingest_hdr,
        json={
            "iteration": 2,
            "wall_s": 200.0,
            "entries": [
                {
                    "entry_id": "seed_nexto",
                    "kind": "seed",
                    "games": 20,
                    "wins": 11,
                    "losses": 9,
                    "goals_for": 32,
                    "goals_against": 28,
                    "ema_winrate": 0.55,
                }
            ],
            "dispatch_webhooks": False,
        },
    )
    client.post(
        "/api/v1/ingest/evals/matches",
        headers=ingest_hdr,
        json={
            "checkpoints": [
                {"policy_hash": child_hash, "name": "gen5-active-run@40M", "run_id": "gen5-active-run", "step": 40_000_000}
            ],
            "matches": [
                {
                    "policy_a_hash": child_hash,
                    "policy_b_hash": anchor_hash,
                    "mode": "1v1",
                    "games": 16,
                    "a_points": 10.0,
                    "a_goals": 40,
                    "b_goals": 30,
                }
            ],
        },
    )

    # Failed run with explicit finish_reason
    client.post(
        "/api/v1/ingest/runs/start",
        headers=ingest_hdr,
        json={"run_id": "gen5-crashed-run", "gpu_name": "NVIDIA L4", "dispatch_webhooks": False},
    )
    client.post(
        "/api/v1/ingest/runs/gen5-crashed-run/finish",
        headers=ingest_hdr,
        json={
            "status": "failed",
            "reason": "RuntimeError: Low SPS watchdog triggered (14,200 < 45,000)",
            "dispatch_webhooks": False,
        },
    )

    # 1) get_fleet_status
    fleet = _call_tool(client, "get_fleet_status", session_id=sid)
    assert fleet["counts_by_status"]["running"] == 1
    assert fleet["counts_by_status"]["failed"] == 1
    by_rid = {r["run_id"]: r for r in fleet["runs"]}
    assert by_rid["gen5-active-run"]["steady_sps"] == 200000.0
    assert by_rid["gen5-active-run"]["eta_seconds"] == 300.0
    assert by_rid["gen5-active-run"]["hardware"]["hw/gpu_power_pct"] == 99.5
    assert "Low SPS watchdog" in by_rid["gen5-crashed-run"]["finish_reason"]

    # 2) inspect_run (running with TDP cap finding + failed with finish_reason diagnosis)
    doc_active = _call_tool(client, "inspect_run", {"run_id": "gen5-active-run"}, session_id=sid)
    assert doc_active["progress"]["eta_seconds"] == 300.0
    assert any("power-capped" in f for f in doc_active["diagnosis"]["findings"])
    assert doc_active["exit"]["rounds"] == 1

    doc_fail = _call_tool(client, "inspect_run", {"run_id": "gen5-crashed-run"}, session_id=sid)
    assert doc_fail["diagnosis"]["health"] == "critical"
    assert any("Low SPS watchdog" in f for f in doc_fail["diagnosis"]["findings"])

    # 3) get_metric_series with metric filtering
    series = _call_tool(
        client,
        "get_metric_series",
        {"run_ids": ["gen5-active-run"], "metrics": ["ppo/ev_sparse"], "max_points": 50},
        session_id=sid,
    )
    row0 = series["runs"]["gen5-active-run"]["rows"][0]
    assert "ppo/ev_sparse" in row0
    assert "ppo/entropy" not in row0
    assert len(series["runs"]["gen5-active-run"]["exit_phases"]) == 1

    # 4) update_run_meta
    upd = _call_tool(
        client,
        "update_run_meta",
        {"run_id": "gen5-active-run", "display_name": "Gen5 Active (5090)", "tags": ["gen5", "exit"]},
        session_id=sid,
    )
    assert upd["display_name"] == "Gen5 Active (5090)"

    # 5) get_league (with opponent history)
    league = _call_tool(
        client, "get_league", {"run_ids": ["gen5-active-run"], "entry_id": "seed_nexto"}, session_id=sid
    )
    assert league["summary"]["zoo_size"] == 1
    assert len(league["history"]["points"]) == 1

    # 6) get_benchmarks & get_lineage
    bm = _call_tool(client, "get_benchmarks", {"mode": "1v1"}, session_id=sid)
    assert len(bm["leaderboard"]) == 2
    lin = _call_tool(client, "get_lineage", {"mode": "1v1"}, session_id=sid)
    assert any(e["target"] == "run:gen5-active-run" for e in lin["edges"])

    # 7) Alert rules CRUD + ack via MCP
    rules = _call_tool(client, "list_alert_rules", session_id=sid)["rules"]
    assert len(rules) == 2  # seeded defaults
    created = _call_tool(
        client,
        "upsert_alert_rule",
        {"name": "Temp High", "metric_key": "hw/gpu_temp_c", "condition_type": "gt", "threshold": 85.0},
        session_id=sid,
    )
    assert created["threshold"] == 85.0
    edited = _call_tool(
        client,
        "upsert_alert_rule",
        {"rule_id": created["id"], "threshold": 82.0, "enabled": False},
        session_id=sid,
    )
    assert edited["threshold"] == 82.0 and edited["enabled"] is False
    deleted = _call_tool(client, "delete_alert_rule", {"rule_id": created["id"]}, session_id=sid)
    assert deleted["ok"] is True

    evs = _call_tool(client, "list_alert_events", {"unacknowledged_only": True}, session_id=sid)
    assert evs["unread_count"] >= 2
    _call_tool(client, "ack_alerts", {"ack_all": True}, session_id=sid)
    evs_after = _call_tool(client, "list_alert_events", {"unacknowledged_only": True}, session_id=sid)
    assert evs_after["unread_count"] == 0

    # 8) Resource read
    res_read = _rpc(client, "resources/read", {"uri": "agudo://fleet/status"}, session_id=sid).json()
    fleet_res = json.loads(res_read["result"]["contents"][0]["text"])
    assert len(fleet_res["runs"]) == 2

    # 9) Clean session delete
    assert client.delete("/mcp", headers={"Authorization": "Bearer tok-mcp-secret", "Mcp-Session-Id": sid}).status_code == 204


def test_mcp_live_sse_push_notifications_and_replay(tmp_path: Path) -> None:
    """Verify real-time SSE alert push over GET /mcp and Last-Event-ID replay on reconnect."""
    db_path = tmp_path / "telemetry.sqlite"
    cfg = ServerConfig(
        db_path=db_path,
        ingest_token="tok-ingest",
        ui_token="tok-ui",
        cookie_secret="secret",
        default_webhook_url="",
        stale_seconds=180,
        mcp_token="tok-mcp-live",
    )
    db = TelemetryDB(db_path)
    app = create_app(config=cfg, db=db, seed_default_rules=True, start_monitor=False)

    port = _find_free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    try:
        deadline = time.monotonic() + 5.0
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started

        base = f"http://127.0.0.1:{port}"
        # Initialize MCP session
        init_req = urllib.request.Request(
            f"{base}/mcp",
            data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer tok-mcp-live"},
            method="POST",
        )
        with urllib.request.urlopen(init_req, timeout=5.0) as r:
            sid = r.headers.get("Mcp-Session-Id")
            assert sid

        received_frames: list[tuple[str | None, dict[str, Any]]] = []
        connected_evt = threading.Event()
        stop_evt = threading.Event()

        def _sse_reader() -> None:
            sse_req = urllib.request.Request(
                f"{base}/mcp",
                headers={
                    "Authorization": "Bearer tok-mcp-live",
                    "Mcp-Session-Id": sid,
                    "Accept": "text/event-stream",
                },
                method="GET",
            )
            with urllib.request.urlopen(sse_req, timeout=10.0) as resp:
                cur_id: str | None = None
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if line.startswith(": connected"):
                        connected_evt.set()
                        continue
                    if line.startswith("id:"):
                        cur_id = line[3:].strip()
                    elif line.startswith("data:"):
                        received_frames.append((cur_id, json.loads(line[5:].strip())))
                        cur_id = None
                        if len(received_frames) >= 2 or stop_evt.is_set():
                            break

        reader = threading.Thread(target=_sse_reader, daemon=True)
        reader.start()
        assert connected_evt.wait(timeout=4.0), "SSE stream did not connect"

        # Trigger a live Run State Changed alert via /ingest/runs/start
        start_req = urllib.request.Request(
            f"{base}/api/v1/ingest/runs/start",
            data=json.dumps({"run_id": "sse_live_run", "dispatch_webhooks": False}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer tok-ingest"},
            method="POST",
        )
        with urllib.request.urlopen(start_req, timeout=5.0) as r:
            assert r.status == 200

        reader.join(timeout=5.0)
        stop_evt.set()

        methods = [f[1].get("method") for f in received_frames]
        assert "notifications/message" in methods
        assert "notifications/resources/updated" in methods

        msg_frame = next(f for f in received_frames if f[1].get("method") == "notifications/message")
        first_ev_id = int(msg_frame[0] or "0")
        assert first_ev_id >= 1
        assert msg_frame[1]["params"]["logger"] == "agudo.alerts"
        assert msg_frame[1]["params"]["data"]["run_id"] == "sse_live_run"

        # Trigger a second alert while disconnected (finish -> failed) and verify Last-Event-ID replay!
        fin_req = urllib.request.Request(
            f"{base}/api/v1/ingest/runs/sse_live_run/finish",
            data=json.dumps(
                {"status": "failed", "reason": "CUDA OOM", "dispatch_webhooks": False}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer tok-ingest"},
            method="POST",
        )
        with urllib.request.urlopen(fin_req, timeout=5.0) as r:
            assert r.status == 200

        replayed: list[dict[str, Any]] = []
        replay_req = urllib.request.Request(
            f"{base}/mcp",
            headers={
                "Authorization": "Bearer tok-mcp-live",
                "Mcp-Session-Id": sid,
                "Last-Event-ID": str(first_ev_id),
                "Accept": "text/event-stream",
            },
            method="GET",
        )
        with urllib.request.urlopen(replay_req, timeout=5.0) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if line.startswith("data:"):
                    replayed.append(json.loads(line[5:].strip()))
                    if any(m.get("method") == "notifications/message" for m in replayed):
                        break

        replay_msg = next(m for m in replayed if m.get("method") == "notifications/message")
        assert "CUDA OOM" in replay_msg["params"]["data"]["message"]
        assert replay_msg["params"]["data"]["id"] > first_ev_id
    finally:
        server.should_exit = True
        t.join(timeout=3.0)


def test_mcp_stratified_pagination_and_time_slicing(tmp_path: Path) -> None:
    """Verify compact stratified defaults, container envelopes, pagination, slicing, and single serialization."""
    client = _make_client(tmp_path, seed_default_rules=True, stale_seconds=120)
    ingest_hdr = {"Authorization": "Bearer tok-ingest"}

    init_r = _rpc(client, "initialize", {"protocolVersion": "2025-03-26"})
    sid = init_r.headers["mcp-session-id"]

    # Seed parent checkpoint + 3 runs (1 running, 1 completed, 1 failed) across 2 groups
    parent_hash = "aa" * 32
    anchor_hash = "bb" * 32
    child1_hash = "cc" * 32
    child2_hash = "dd" * 32
    client.post(
        "/api/v1/ingest/checkpoints",
        headers=ingest_hdr,
        json={
            "checkpoints": [
                {"policy_hash": parent_hash, "name": "sl-root@0m", "kind": "sl_warmstart", "step": 0},
                {"policy_hash": anchor_hash, "name": "external_nexto", "kind": "external", "step": 0},
            ]
        },
    )

    for rid, grp, status, steps in [
        ("run-alpha", "grp-a", "running", [100, 200, 300, 400, 500]),
        ("run-beta", "grp-a", "completed", [100, 200, 300]),
        ("run-gamma", "grp-b", "failed", [100]),
    ]:
        client.post(
            "/api/v1/ingest/runs/start",
            headers=ingest_hdr,
            json={
                "run_id": rid,
                "experiment_group": grp,
                "gpu_name": "RTX 5080",
                "total_timesteps": 1000,
                "parent_policy_hash": parent_hash,
                "parent_relation": "init_from_bundle",
                "config": {"ppo": {"epochs": 2, "lr": 1e-4}, "big_blob": "x" * 200},
                "dispatch_webhooks": False,
            },
        )
        rows = [
            {
                "iteration": idx + 1,
                "timesteps": s,
                "wall_s": float((idx + 1) * 10),
                "perf/overall_sps": 180_000.0,
                "ppo/ev_sparse": 0.8 + idx * 0.01,
                "ppo/entropy": 2.0 - idx * 0.05,
                "ppo/approx_kl": 0.002,
                "hw/gpu_temp_c": 68.0 + idx,
            }
            for idx, s in enumerate(steps)
        ]
        client.post(
            f"/api/v1/ingest/runs/{rid}/metrics",
            headers=ingest_hdr,
            json={"rows": rows, "dispatch_webhooks": False},
        )
        for idx, s in enumerate(steps):
            client.post(
                f"/api/v1/ingest/runs/{rid}/zoo",
                headers=ingest_hdr,
                json={
                    "iteration": idx + 1,
                    "wall_s": float((idx + 1) * 10),
                    "entries": [
                        {
                            "entry_id": "exp_hard",
                            "kind": "exploiter",
                            "games": 10,
                            "wins": 3,
                            "losses": 7,
                            "goals_for": 10,
                            "goals_against": 20,
                            "ema_winrate": 0.30 + idx * 0.02,
                        },
                        {
                            "entry_id": "seed_easy",
                            "kind": "seed",
                            "games": 10,
                            "wins": 8,
                            "losses": 2,
                            "goals_for": 25,
                            "goals_against": 8,
                            "ema_winrate": 0.80,
                        },
                    ],
                    "dispatch_webhooks": False,
                },
            )
        if status != "running":
            client.post(
                f"/api/v1/ingest/runs/{rid}/finish",
                headers=ingest_hdr,
                json={"status": status, "reason": "done" if status == "completed" else "boom", "dispatch_webhooks": False},
            )

    client.post(
        "/api/v1/ingest/evals/matches",
        headers=ingest_hdr,
        json={
            "checkpoints": [
                {"policy_hash": child1_hash, "name": "run-alpha@500", "run_id": "run-alpha", "step": 500},
                {"policy_hash": child2_hash, "name": "run-beta@300", "run_id": "run-beta", "step": 300},
            ],
            "matches": [
                {"policy_a_hash": child1_hash, "policy_b_hash": anchor_hash, "mode": "1v1", "games": 16, "a_points": 11.0, "a_goals": 40, "b_goals": 25},
                {"policy_a_hash": child2_hash, "policy_b_hash": anchor_hash, "mode": "1v1", "games": 16, "a_points": 9.0, "a_goals": 32, "b_goals": 28},
                {"policy_a_hash": child1_hash, "policy_b_hash": child2_hash, "mode": "1v1", "games": 16, "a_points": 10.0, "a_goals": 35, "b_goals": 26},
            ],
        },
    )

    # 1) Single serialization: no duplicate structuredContent on wire
    raw_rpc = _rpc(client, "tools/call", {"name": "get_fleet_status", "arguments": {}}, session_id=sid).json()
    assert "structuredContent" not in raw_rpc["result"]

    # 2) get_fleet_status pagination, filters, and container
    fl_p1 = _call_tool(client, "get_fleet_status", {"limit": 2, "offset": 0}, session_id=sid)
    assert fl_p1["container"]["total_count"] == 3
    assert fl_p1["container"]["returned_count"] == 2
    assert fl_p1["container"]["has_more"] is True
    assert fl_p1["container"]["next_offset"] == 2
    assert set(fl_p1["container"]["groups"]) == {"grp-a", "grp-b"}

    fl_active = _call_tool(client, "get_fleet_status", {"status": "active"}, session_id=sid)
    assert fl_active["container"]["total_count"] == 2
    assert {r["run_id"] for r in fl_active["runs"]} == {"run-alpha", "run-gamma"}

    fl_grp = _call_tool(client, "get_fleet_status", {"experiment_group": "grp-b"}, session_id=sid)
    assert [r["run_id"] for r in fl_grp["runs"]] == ["run-gamma"]

    # 3) inspect_run defaults include_config=False
    insp_default = _call_tool(client, "inspect_run", {"run_id": "run-alpha"}, session_id=sid)
    assert "config" not in insp_default
    assert insp_default["container"]["config_included"] is False
    insp_cfg = _call_tool(client, "inspect_run", {"run_id": "run-alpha", "include_config": True}, session_id=sid)
    assert insp_cfg["config"]["ppo"]["epochs"] == 2
    assert insp_cfg["container"]["config_included"] is True

    # 4) get_metric_series core-6 preset, metrics=['*'], last_n, start_step/end_step
    ms_default = _call_tool(client, "get_metric_series", {"run_ids": ["run-alpha"]}, session_id=sid)
    r_alpha = ms_default["runs"]["run-alpha"]
    assert "config" not in r_alpha
    assert "alert_markers" not in r_alpha
    assert "ppo/ev_sparse" in r_alpha["rows"][0]
    assert "hw/gpu_temp_c" not in r_alpha["rows"][0]
    assert ms_default["container"]["runs"]["run-alpha"]["total_rows"] == 5
    assert ms_default["container"]["runs"]["run-alpha"]["step_range"] == [100.0, 500.0]
    assert "hw" in ms_default["container"]["runs"]["run-alpha"]["available_metric_groups"]

    ms_slice = _call_tool(
        client,
        "get_metric_series",
        {"run_ids": ["run-alpha"], "metrics": ["*"], "start_step": 200, "end_step": 400},
        session_id=sid,
    )
    steps_got = [row["timesteps"] for row in ms_slice["runs"]["run-alpha"]["rows"]]
    assert steps_got == [200, 300, 400]
    assert "hw/gpu_temp_c" in ms_slice["runs"]["run-alpha"]["rows"][0]

    ms_last = _call_tool(
        client,
        "get_metric_series",
        {"run_ids": ["run-alpha"], "last_n": 2},
        session_id=sid,
    )
    assert [row["timesteps"] for row in ms_last["runs"]["run-alpha"]["rows"]] == [400, 500]

    # 5) get_league stratification, kind filter, compare deduplication, history last_n
    lg_one = _call_tool(
        client,
        "get_league",
        {"run_ids": ["run-alpha"], "kind": "exploiter", "entry_id": "exp_hard", "last_n": 2},
        session_id=sid,
    )
    assert lg_one["container"]["total_entries"] == 2
    assert lg_one["container"]["returned_count"] == 1
    assert lg_one["entries"][0]["entry_id"] == "exp_hard"
    assert lg_one["history"]["container"]["total_points"] == 5
    assert lg_one["history"]["container"]["returned_points"] == 2

    lg_cmp = _call_tool(
        client,
        "get_league",
        {"run_ids": ["run-alpha", "run-beta"], "limit": 1},
        session_id=sid,
    )
    assert "entries" not in lg_cmp["runs"]["run-alpha"]
    assert lg_cmp["container"]["has_more"] is True
    assert lg_cmp["container"]["shared_opponents"] == 2

    # 6) get_benchmarks compact defaults vs detail='full' & include_h2h
    bm_sum = _call_tool(client, "get_benchmarks", {"mode": "1v1", "exclude_anchors": True, "limit": 1}, session_id=sid)
    assert bm_sum["container"]["total_count"] == 2
    assert bm_sum["container"]["has_more"] is True
    assert bm_sum["container"]["total_h2h"] >= 1
    assert bm_sum["h2h"] == []
    assert "anchor_winrates" not in bm_sum["leaderboard"][0]
    assert "anchor_count" in bm_sum["leaderboard"][0]

    bm_full = _call_tool(
        client, "get_benchmarks", {"mode": "1v1", "detail": "full", "include_h2h": True}, session_id=sid
    )
    assert "anchor_winrates" in bm_full["leaderboard"][0]
    assert len(bm_full["h2h"]) >= 1

    # 7) get_lineage compact + ancestor_of + active_only
    lin_anc = _call_tool(client, "get_lineage", {"ancestor_of": "run-alpha", "compact": True}, session_id=sid)
    node_ids = {n["id"] for n in lin_anc["nodes"]}
    assert "run:run-alpha" in node_ids
    assert "run:run-beta" not in node_ids
    for n in lin_anc["nodes"]:
        if n.get("policy_hash"):
            assert len(n["policy_hash"]) == 12

    lin_act = _call_tool(client, "get_lineage", {"active_only": True}, session_id=sid)
    act_nids = {n["id"] for n in lin_act["nodes"]}
    assert "run:run-alpha" in act_nids and "run:run-gamma" in act_nids
    assert "run:run-beta" not in act_nids

    # 8) list_alert_events pagination & time_range
    ev_page = _call_tool(client, "list_alert_events", {"last_n": 2, "offset": 0}, session_id=sid)
    assert ev_page["container"]["total_count"] >= 3
    assert ev_page["container"]["returned_count"] == 2
    assert ev_page["container"]["has_more"] is True
    assert ev_page["container"]["time_range"] is not None

    # 9) Universal inline_budget_bytes guard trims wide/multi-run series, league, and full fleet cleanly
    wide_rows = [
        {
            "iteration": 10 + i,
            "timesteps": 1000 + i * 100,
            "wall_s": 100.0 + i * 5.0,
            **{f"ppo/extra_metric_{k}": 0.123456789 + k * 0.01 for k in range(45)},
        }
        for i in range(20)
    ]
    client.post(
        "/api/v1/ingest/runs/run-alpha/metrics",
        headers=ingest_hdr,
        json={"rows": wide_rows, "dispatch_webhooks": False},
    )
    ms_wide = _call_tool(
        client,
        "get_metric_series",
        {"run_ids": ["run-alpha"], "metrics": ["*"], "max_points": 20, "inline_budget_bytes": 4500},
        session_id=sid,
    )
    assert len(json.dumps(ms_wide, separators=(",", ":"))) <= 4500
    assert ms_wide["container"]["budget_applied"] is True
    assert ms_wide["container"]["auto_capped_points"] < 20

    # Explicit inline_budget_bytes=0 opts out of budget trimming
    ms_uncapped = _call_tool(
        client,
        "get_metric_series",
        {"run_ids": ["run-alpha"], "metrics": ["*"], "max_points": 20, "inline_budget_bytes": 0},
        session_id=sid,
    )
    assert ms_uncapped["container"]["budget_applied"] is False
    assert len(ms_uncapped["runs"]["run-alpha"]["rows"]) == 20

    # detail='full' on fleet respects inline_budget_bytes and updates pagination metadata accurately
    fl_tight = _call_tool(
        client,
        "get_fleet_status",
        {"detail": "full", "limit": 10, "inline_budget_bytes": 2200},
        session_id=sid,
    )
    assert len(fl_tight["runs"]) < 3
    assert fl_tight["container"]["returned_count"] == len(fl_tight["runs"])
    assert fl_tight["container"]["has_more"] is True
    assert fl_tight["container"]["budget_applied"] is True


def test_lineage_cp_to_run_parent_zero_step_synthesis_and_multiparent_refs(tmp_path: Path) -> None:
    """Verify cp->run parent resolution, 0-step synthesis cumulative step continuity, and secondary refs."""
    client = _make_client(tmp_path, seed_default_rules=False)
    ingest_hdr = {"Authorization": "Bearer tok-ingest"}
    init_r = _rpc(client, "initialize", {"protocolVersion": "2025-03-26"})
    sid = init_r.headers["mcp-session-id"]

    h_26 = "9d" * 32
    h_27_ctrl = "75" * 32
    h_27_inoc = "31" * 32
    h_synth = "a3" * 32
    h_burn = "d7" * 32

    # 1) Base run 26-inoc (15.77B steps) -> 27-ctrl (+1.0B = 16.77B) & 27-inoc (+1.0B = 16.77B)
    client.post(
        "/api/v1/ingest/runs/start",
        headers=ingest_hdr,
        json={"run_id": "gen5-t2-26-inoc", "dispatch_webhooks": False},
    )
    client.post(
        "/api/v1/ingest/runs/gen5-t2-26-inoc/metrics",
        headers=ingest_hdr,
        json={"rows": [{"iteration": 1, "timesteps": 15_766_848_000, "wall_s": 100.0}], "dispatch_webhooks": False},
    )
    client.post(
        "/api/v1/ingest/checkpoints",
        headers=ingest_hdr,
        json={"checkpoints": [{"policy_hash": h_26, "run_id": "gen5-t2-26-inoc", "step": 15_766_848_000, "name": "26-inoc@15.77B"}]},
    )

    for rid, ph in [("gen5-t2-27-ctrl", h_27_ctrl), ("gen5-t2-27-inoc", h_27_inoc)]:
        client.post(
            "/api/v1/ingest/runs/start",
            headers=ingest_hdr,
            json={"run_id": rid, "parent_policy_hash": h_26, "parent_relation": "init_from_bundle", "dispatch_webhooks": False},
        )
        client.post(
            f"/api/v1/ingest/runs/{rid}/metrics",
            headers=ingest_hdr,
            json={"rows": [{"iteration": 1, "timesteps": 1_000_051_200, "wall_s": 50.0}], "dispatch_webhooks": False},
        )
        client.post(
            "/api/v1/ingest/checkpoints",
            headers=ingest_hdr,
            json={"checkpoints": [{"policy_hash": ph, "run_id": rid, "step": 1_000_051_200, "name": f"{rid}@1.0B"}]},
        )

    # 2) Zero-step weight synthesis checkpoint (gs_inoc_contrast) derived at 27-ctrl with 2 secondary parents
    recipe = "GS orthogonal contrast: θ(27_ctrl) + 4.075·e₂ (27_inoc ⊥ 27_ctrl from 26_inoc; 0 PPO steps)"
    client.post(
        "/api/v1/ingest/checkpoints",
        headers=ingest_hdr,
        json={
            "checkpoints": [
                {
                    "policy_hash": h_synth,
                    "step": 1_000_051_200,
                    "name": "gs_inoc_contrast@1000.1M",
                    "kind": "synthesis",
                    "parent_policy_hash": h_27_ctrl,
                    "annotation": recipe,
                    "added_steps": 0,
                    "extra_parents": [
                        {"policy_hash": h_27_inoc, "role": "signal"},
                        {"policy_hash": h_26, "role": "anchor"},
                    ],
                }
            ]
        },
    )

    # 3) Burn-in 300M -> Sprint 2.7B
    client.post(
        "/api/v1/ingest/runs/start",
        headers=ingest_hdr,
        json={"run_id": "gen5-t2-contrast-burnin-300m", "parent_policy_hash": h_synth, "parent_relation": "init_from_bundle", "dispatch_webhooks": False},
    )
    client.post(
        "/api/v1/ingest/runs/gen5-t2-contrast-burnin-300m/metrics",
        headers=ingest_hdr,
        json={"rows": [{"iteration": 1, "timesteps": 300_096_000, "wall_s": 20.0}], "dispatch_webhooks": False},
    )
    client.post(
        "/api/v1/ingest/checkpoints",
        headers=ingest_hdr,
        json={"checkpoints": [{"policy_hash": h_burn, "run_id": "gen5-t2-contrast-burnin-300m", "step": 300_096_000, "name": "burnin@300M"}]},
    )

    client.post(
        "/api/v1/ingest/runs/start",
        headers=ingest_hdr,
        json={"run_id": "gen5-t2-sprint-17b3-to-20b", "parent_policy_hash": h_burn, "parent_relation": "init_from_bundle", "dispatch_webhooks": False},
    )
    client.post(
        "/api/v1/ingest/runs/gen5-t2-sprint-17b3-to-20b/metrics",
        headers=ingest_hdr,
        json={"rows": [{"iteration": 1, "timesteps": 2_700_096_000, "wall_s": 120.0}], "dispatch_webhooks": False},
    )

    # Verify UI lineage API: cp->run connection, 0-step synthesis cumulative continuity, secondary edges & recipe
    ui_lin = client.get("/api/v1/lineage?mode=1v1", headers={"Authorization": "Bearer tok-ui"}).json()
    by_id = {n["id"]: n for n in ui_lin["nodes"]}
    synth_id = f"cp:{h_synth}"
    assert by_id[synth_id]["parent_node_id"] == "run:gen5-t2-27-ctrl"
    assert by_id[synth_id]["cumulative_step"] == 16_766_899_200
    assert by_id[synth_id]["is_zero_step"] is True
    assert by_id[synth_id]["annotation"] == recipe
    assert by_id["run:gen5-t2-contrast-burnin-300m"]["cumulative_base_steps"] == 16_766_899_200
    assert by_id["run:gen5-t2-contrast-burnin-300m"]["cumulative_step"] == 17_066_995_200
    assert by_id["run:gen5-t2-sprint-17b3-to-20b"]["cumulative_base_steps"] == 17_066_995_200
    assert by_id["run:gen5-t2-sprint-17b3-to-20b"]["cumulative_step"] == 19_767_091_200

    sec_edges = [e for e in ui_lin["edges"] if e.get("secondary")]
    assert {(e["source"], e["target"], e["relation"]) for e in sec_edges} == {
        ("run:gen5-t2-27-inoc", synth_id, "signal"),
        ("run:gen5-t2-26-inoc", synth_id, "anchor"),
    }

    # Verify compare_runs / get_metric_series cumulative offsets stay 100% consistent!
    ms = _call_tool(
        client,
        "get_metric_series",
        {"run_ids": ["gen5-t2-contrast-burnin-300m", "gen5-t2-sprint-17b3-to-20b"], "metrics": ["*"]},
        session_id=sid,
    )
    assert ms["runs"]["gen5-t2-contrast-burnin-300m"]["lineage_step_offset"] == 16_766_899_200
    assert ms["runs"]["gen5-t2-sprint-17b3-to-20b"]["lineage_step_offset"] == 17_066_995_200

    # Verify MCP get_lineage compact response stays well under 9.5 KB and carries annotation + secondary edges
    mcp_lin = _call_tool(client, "get_lineage", {"ancestor_of": "gen5-t2-sprint-17b3-to-20b"}, session_id=sid)
    assert len(json.dumps(mcp_lin, separators=(",", ":"))) < 9500
    mcp_by_id = {n["id"]: n for n in mcp_lin["nodes"]}
    assert mcp_by_id[synth_id]["annotation"] == recipe
    assert mcp_by_id["run:gen5-t2-sprint-17b3-to-20b"]["cumulative_step"] == 19_767_091_200
    assert any(e.get("secondary") and e["source"] == "run:gen5-t2-27-inoc" for e in mcp_lin["edges"])


def test_cross_device_key_provisioning_board_rest_and_mcp(tmp_path: Path) -> None:
    """Verify device key provisioning, anti-spoofing, REST + MCP board paging, inline budgets, and revocation."""
    client = _make_client(tmp_path, seed_default_rules=False)
    ui_hdr = {"Authorization": "Bearer tok-ui"}

    # 1) Unauthenticated cannot provision or read board
    assert client.post("/api/v1/devices", json={"device_name": "rogue"}).status_code == 401
    assert client.get("/api/v1/board/topics").status_code == 401

    # 2) Provision two devices via admin UI auth
    p1 = client.post("/api/v1/devices", headers=ui_hdr, json={"device_name": "laptop-nz"})
    assert p1.status_code == 200
    d1 = p1.json()
    key1 = d1["api_key"]
    assert key1.startswith("agdev_") and len(key1) > 30
    dev1_id = d1["device"]["device_id"]

    p2 = client.post("/api/v1/devices", headers=ui_hdr, json={"device_name": "workstation-gpu"})
    assert p2.status_code == 200
    d2 = p2.json()
    key2 = d2["api_key"]
    dev2_id = d2["device"]["device_id"]

    # Listing devices never leaks plaintext api_key or key_hash
    dev_list = client.get("/api/v1/devices", headers=ui_hdr).json()
    assert dev_list["active_count"] == 2
    for d in dev_list["devices"]:
        assert "key_hash" not in d
        assert "api_key" not in d
        assert d["key_prefix"].startswith("agdev_")

    # Device keys CANNOT provision or revoke other devices (admin-only!)
    assert client.post("/api/v1/devices", headers={"Authorization": f"Bearer {key1}"}, json={"device_name": "x"}).status_code == 401
    assert client.post(f"/api/v1/devices/{dev2_id}/revoke", headers={"Authorization": f"Bearer {key1}"}).status_code == 401

    # 3) Device 1 authenticates directly on /mcp with its provisioned device key and posts freely defined topic
    init1 = _rpc(client, "initialize", {"protocolVersion": "2025-03-26"}, token=key1)
    assert init1.status_code == 200
    sid1 = init1.headers["mcp-session-id"]

    tools = _rpc(client, "tools/list", session_id=sid1, token=key1).json()["result"]["tools"]
    tool_names = {t["name"] for t in tools}
    assert {"board_list_topics", "board_post_message", "board_read_messages"}.issubset(tool_names)

    m1 = _call_tool(
        client,
        "board_post_message",
        {"topic": "gen5-handoff", "message": "20B checkpoint uploaded to R2.", "metadata": {"step": "20B"}},
        session_id=sid1,
        token=key1,
    )
    assert m1["ok"] is True
    assert m1["message"]["seq"] == 1
    assert m1["message"]["device_id"] == dev1_id
    assert m1["message"]["device_name"] == "laptop-nz"
    m1_id = m1["message"]["id"]

    # 4) Device 2 posts via REST with X-Device-Key and replies to m1
    r2 = client.post(
        "/api/v1/board/messages",
        headers={"X-Device-Key": key2},
        json={"topic": "gen5-handoff", "message": "Pulling 20B on 5090 for Gauntlet.", "reply_to_id": m1_id},
    )
    assert r2.status_code == 200
    m2 = r2.json()["message"]
    assert m2["seq"] == 2
    assert m2["device_id"] == dev2_id
    assert m2["device_name"] == "workstation-gpu"
    assert m2["reply_to_id"] == m1_id

    # Admin posts seq=3 via MCP admin token (stamps 'admin')
    m3 = _call_tool(
        client,
        "board_post_message",
        {"topic": "gen5-handoff", "message": "Director watching from dashboard."},
        token="tok-mcp-secret",
    )
    assert m3["message"]["seq"] == 3
    assert m3["message"]["device_name"] == "admin"

    # Second topic created automatically on first post
    _call_tool(
        client,
        "board_post_message",
        {"topic": "ops-notes", "message": "Vast host healthy at 188k SPS."},
        session_id=sid1,
        token=key1,
    )

    # 5) List topics via MCP with pagination & participants
    topics = _call_tool(client, "board_list_topics", {"limit": 10}, session_id=sid1, token=key1)
    assert topics["container"]["total_count"] == 2
    by_topic = {t["topic"]: t for t in topics["topics"]}
    assert by_topic["gen5-handoff"]["message_count"] == 3
    assert by_topic["gen5-handoff"]["latest_seq"] == 3
    assert set(by_topic["gen5-handoff"]["participants"]) == {"admin", "laptop-nz", "workstation-gpu"}

    # 6) Read messages with cursor/after_seq/before_seq pagination & container stats
    page_asc = _call_tool(
        client,
        "board_read_messages",
        {"topic": "gen5-handoff", "after_seq": 0, "limit": 2, "order": "asc"},
        session_id=sid1,
        token=key1,
    )
    assert [m["seq"] for m in page_asc["messages"]] == [1, 2]
    assert page_asc["container"]["total_count"] == 3
    assert page_asc["container"]["min_seq"] == 1
    assert page_asc["container"]["max_seq"] == 2
    assert page_asc["container"]["has_more"] is True
    assert page_asc["container"]["next_cursor"] == 2

    page_asc_2 = _call_tool(
        client,
        "board_read_messages",
        {"topic": "gen5-handoff", "cursor": page_asc["container"]["next_cursor"], "limit": 2, "order": "asc"},
        session_id=sid1,
        token=key1,
    )
    assert [m["seq"] for m in page_asc_2["messages"]] == [3]
    assert page_asc_2["container"]["has_more"] is False

    # 7) Inline byte-budget guard trims huge message pages safely under budget
    for i in range(6):
        _call_tool(
            client,
            "board_post_message",
            {"topic": "bulk-log", "message": f"chunk-{i}: " + ("A" * 1200)},
            session_id=sid1,
            token=key1,
        )
    tight_read = _call_tool(
        client,
        "board_read_messages",
        {"topic": "bulk-log", "limit": 20, "inline_budget_bytes": 3500},
        session_id=sid1,
        token=key1,
    )
    assert len(json.dumps(tight_read, separators=(",", ":"))) <= 3500
    assert tight_read["container"]["budget_applied"] is True
    assert tight_read["container"]["has_more"] is True
    assert tight_read["container"]["returned_count"] == len(tight_read["messages"])

    # 8) Revoking Device 2 immediately blocks both REST and MCP (401), while Device 1 remains valid
    rev = client.post(f"/api/v1/devices/{dev2_id}/revoke", headers=ui_hdr)
    assert rev.status_code == 200
    assert client.get("/api/v1/board/topics", headers={"X-Device-Key": key2}).status_code == 401
    assert _rpc(client, "ping", token=key2).status_code == 401
    assert _rpc(client, "ping", session_id=sid1, token=key1).status_code == 200

    # 9) Web UI-only '#*' all-topics feed returns newest posts across all topics with 1-depth reply_to preview
    assert client.post("/api/v1/board/messages", headers=ui_hdr, json={"topic": "*", "message": "nope"}).status_code == 422
    all_feed = client.get("/api/v1/board/messages/all?limit=15", headers=ui_hdr)
    assert all_feed.status_code == 200
    af = all_feed.json()
    assert af["topic"] == "*"
    seen_topics = {m["topic"] for m in af["messages"]}
    assert {"gen5-handoff", "ops-notes", "bulk-log"}.issubset(seen_topics)
    reply_msg = next(m for m in af["messages"] if m["id"] == m2["id"])
    assert reply_msg["reply_to"]["id"] == m1_id
    assert reply_msg["reply_to"]["device_name"] == "laptop-nz"
    assert "20B checkpoint uploaded" in reply_msg["reply_to"]["message"]
    # Verify MCP board_read_messages still stays lean (no reply_to bloat) and rejects '*'
    mcp_star = _rpc(client, "tools/call", {"name": "board_read_messages", "arguments": {"topic": "*"}}, session_id=sid1, token=key1).json()
    assert mcp_star["result"]["isError"] is True


def test_public_hosted_onboarding_skill_md(tmp_path: Path) -> None:
    """Verify GET /SKILL.md (and aliases) serve public zero-secret onboarding instructions without auth."""
    client = _make_client(
        tmp_path,
        ingest_token="SUPER-SECRET-INGEST-123",
        ui_token="SUPER-SECRET-UI-456",
        mcp_token="SUPER-SECRET-MCP-789",
        seed_default_rules=False,
    )
    for path in ("/SKILL.md", "/channel/SKILL.md", "/api/v1/board/skill.md"):
        resp = client.get(path, headers={"Host": "agudo-telemetry.taild9ffa.ts.net", "X-Forwarded-Proto": "https"})
        assert resp.status_code == 200, path
        assert "text/markdown" in resp.headers.get("content-type", "")
        text = resp.text
        # Must NOT leak any configured secrets
        assert "SUPER-SECRET-INGEST-123" not in text
        assert "SUPER-SECRET-UI-456" not in text
        assert "SUPER-SECRET-MCP-789" not in text
        # Must contain dynamic base URL, key placeholder prep, MCP wiring ("url"), and announce workflow
        assert '"url": "https://agudo-telemetry.taild9ffa.ts.net/mcp"' in text
        assert "agudo-telemetry-key.txt" in text
        assert "mcp_config.json" in text
        assert "board_list_topics" in text
        assert "board_post_message" in text
        assert "board_read_messages" in text
        assert '"announce"' in text
        assert 'encoding="utf-8-sig"' in text
        assert "/api/v1/board/stream" in text


def test_board_sse_stream_realtime_replay_and_topic_filter(tmp_path: Path) -> None:
    """Verify live GET /api/v1/board/stream pushes REST & MCP posts, filters topics, bypasses gzip, and replays."""
    import httpx
    import uvicorn

    db_path = tmp_path / "board_sse.sqlite"
    cfg = ServerConfig(
        db_path=db_path,
        ingest_token="tok-ingest",
        ui_token="tok-ui",
        cookie_secret="secret",
        default_webhook_url="",
        stale_seconds=180,
        mcp_token="tok-mcp",
    )
    app = create_app(config=cfg, seed_default_rules=False, start_monitor=False)

    # Pick an available ephemeral port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started

    try:
        ui_hdr = {"Authorization": "Bearer tok-ui"}
        with httpx.Client(base_url=base_url, timeout=10.0) as http:
            # Provision a device key for SSE client
            prov = http.post("/api/v1/devices", headers=ui_hdr, json={"device_name": "ares-2060"})
            assert prov.status_code == 200
            dev_key = prov.json()["api_key"]
            dev_hdr = {"Authorization": f"Bearer {dev_key}"}

            # Unauthenticated stream must fail 401
            assert http.get("/api/v1/board/stream").status_code == 401

            # Seed one message BEFORE subscribing to verify Last-Event-ID / after_id catch-up
            m1 = http.post(
                "/api/v1/board/messages",
                headers=ui_hdr,
                json={"topic": "announce", "message": "boot message"},
            ).json()["message"]
            m2 = http.post(
                "/api/v1/board/messages",
                headers=ui_hdr,
                json={
                    "topic": "ares-ops",
                    "message": "queued before stream connect",
                    "metadata": {"wake": True, "target_devices": ["ares-2060"]},
                },
            ).json()["message"]

            # Open live SSE stream filtered to topics=ares-ops with after_id=m1["id"] (plus Accept-Encoding: gzip!)
            received: list[dict[str, Any]] = []
            resp_headers: dict[str, str] = {}
            stream_ready = threading.Event()

            def _reader() -> None:
                with httpx.Client(base_url=base_url, timeout=10.0) as stream_http:
                    with stream_http.stream(
                        "GET",
                        f"/api/v1/board/stream?topics=ares-ops&after_id={m1['id']}",
                        headers={**dev_hdr, "Accept-Encoding": "gzip"},
                    ) as resp:
                        assert resp.status_code == 200
                        for k, v in resp.headers.items():
                            resp_headers[k.lower()] = v
                        stream_ready.set()
                        ev_type = "message"
                        data_buf: list[str] = []
                        for line in resp.iter_lines():
                            if not line:
                                if data_buf and ev_type == "message":
                                    received.append(json.loads("\n".join(data_buf)))
                                    if len(received) >= 3:
                                        return
                                ev_type = "message"
                                data_buf = []
                                continue
                            if line.startswith(":"):
                                continue
                            if line.startswith("event:"):
                                ev_type = line.split(":", 1)[1].strip()
                            elif line.startswith("data:"):
                                data_buf.append(line.split(":", 1)[1].lstrip())

            t_reader = threading.Thread(target=_reader, daemon=True)
            t_reader.start()
            assert stream_ready.wait(timeout=5.0)
            time.sleep(0.15)

            # Post on unrelated topic (must be filtered out by topics=ares-ops)
            http.post(
                "/api/v1/board/messages",
                headers=ui_hdr,
                json={"topic": "announce", "message": "filtered out"},
            )

            # Post live reply via REST on ares-ops (should include reply_to preview on SSE!)
            m3 = http.post(
                "/api/v1/board/messages",
                headers=ui_hdr,
                json={"topic": "ares-ops", "message": "live rest reply", "reply_to_id": m2["id"]},
            ).json()["message"]

            # Post live message via MCP board_post_message on ares-ops (must ALSO push over SSE!)
            mcp_init = http.post(
                "/mcp",
                headers={"Authorization": "Bearer tok-mcp"},
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
            )
            sid = mcp_init.headers["mcp-session-id"]
            mcp_post = http.post(
                "/mcp",
                headers={"Authorization": "Bearer tok-mcp", "Mcp-Session-Id": sid},
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "board_post_message",
                        "arguments": {"topic": "ares-ops", "message": "live mcp broadcast"},
                    },
                },
            )
            assert mcp_post.status_code == 200

            t_reader.join(timeout=6.0)
            assert len(received) == 3, f"expected 3 SSE events, got {received}"
            assert [ev["message"] for ev in received] == [
                "queued before stream connect",
                "live rest reply",
                "live mcp broadcast",
            ]
            # Reply preview enriched on SSE stream
            assert received[1]["id"] == m3["id"]
            assert received[1]["reply_to"]["id"] == m2["id"]
            assert "queued before stream connect" in received[1]["reply_to"]["message"]
            # Must NOT be gzipped and must disable proxy buffering
            assert resp_headers.get("content-encoding") != "gzip"
            assert resp_headers.get("x-accel-buffering") == "no"
            assert "no-cache" in resp_headers.get("cache-control", "")
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def test_sync_sse_stream_and_etag_304_consistency(tmp_path: Path) -> None:
    """Verify GET /api/v1/sync/stream push/catch-up/restart-resync and ETag/304 across heavy read routes."""
    import httpx
    import uvicorn

    db_path = tmp_path / "sync_etag.sqlite"
    cfg = ServerConfig(
        db_path=db_path,
        ingest_token="tok-ingest",
        ui_token="tok-ui",
        cookie_secret="secret",
        default_webhook_url="",
        stale_seconds=180,
        mcp_token="tok-mcp",
    )
    app = create_app(config=cfg, seed_default_rules=False, start_monitor=False)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started

    try:
        ui_hdr = {"Authorization": "Bearer tok-ui"}
        ing_hdr = {"Authorization": "Bearer tok-ingest"}
        with httpx.Client(base_url=base_url, timeout=10.0) as http:
            # Seed a run + metrics
            http.post(
                "/api/v1/ingest/runs/start",
                headers=ing_hdr,
                json={"run_id": "sync-run-1", "dispatch_webhooks": False},
            )
            http.post(
                "/api/v1/ingest/runs/sync-run-1/metrics",
                headers=ing_hdr,
                json={
                    "rows": [{"iteration": 1, "timesteps": 1000, "wall_s": 5.0, "perf/overall_sps": 200000.0}],
                    "dispatch_webhooks": False,
                },
            )

            # 1) Verify ETag + 304 Not Modified on /runs/compare, /lineage, /benchmarks, /league/compare
            for path in (
                "/api/v1/runs/compare?run_ids=sync-run-1&max_points=400",
                "/api/v1/lineage?include_scratch=false&mode=1v1",
                "/api/v1/benchmarks?mode=1v1",
                "/api/v1/league/compare?run_ids=sync-run-1",
            ):
                r1 = http.get(path, headers=ui_hdr)
                assert r1.status_code == 200, path
                etag = r1.headers.get("etag")
                assert etag and etag.startswith('W/"'), f"missing ETag on {path}"
                r2 = http.get(path, headers={**ui_hdr, "If-None-Match": etag})
                assert r2.status_code == 304, f"expected 304 on {path}, got {r2.status_code}"
                assert r2.content == b""

            # 2) Open live /api/v1/sync/stream and verify hello + live invalidation + ETag bust on write
            received: list[tuple[str, dict[str, Any]]] = []
            resp_headers: dict[str, str] = {}
            stream_ready = threading.Event()

            def _reader() -> None:
                with httpx.Client(base_url=base_url, timeout=10.0) as shttp:
                    with shttp.stream(
                        "GET",
                        "/api/v1/sync/stream",
                        headers={**ui_hdr, "Accept-Encoding": "gzip"},
                    ) as resp:
                        assert resp.status_code == 200
                        for k, v in resp.headers.items():
                            resp_headers[k.lower()] = v
                        stream_ready.set()
                        ev_type = "message"
                        data_buf: list[str] = []
                        for line in resp.iter_lines():
                            if not line:
                                if data_buf:
                                    received.append((ev_type, json.loads("\n".join(data_buf))))
                                    if len(received) >= 2:
                                        return
                                ev_type = "message"
                                data_buf = []
                                continue
                            if line.startswith(":"):
                                continue
                            if line.startswith("event:"):
                                ev_type = line.split(":", 1)[1].strip()
                            elif line.startswith("data:"):
                                data_buf.append(line.split(":", 1)[1].lstrip())

            t_reader = threading.Thread(target=_reader, daemon=True)
            t_reader.start()
            assert stream_ready.wait(timeout=5.0)
            time.sleep(0.15)

            r_before = http.get("/api/v1/runs/compare?run_ids=sync-run-1&max_points=400", headers=ui_hdr)
            old_etag = r_before.headers["etag"]

            # Ingest new metric row -> must push sync invalidation AND bust ETag!
            http.post(
                "/api/v1/ingest/runs/sync-run-1/metrics",
                headers=ing_hdr,
                json={
                    "rows": [{"iteration": 2, "timesteps": 2000, "wall_s": 10.0, "perf/overall_sps": 210000.0}],
                    "dispatch_webhooks": False,
                },
            )
            t_reader.join(timeout=6.0)

            assert len(received) >= 2, f"expected hello + sync event, got {received}"
            assert received[0][0] == "hello"
            boot_id = received[0][1]["boot_id"]
            rev_before = received[0][1]["rev"]
            assert received[1][0] == "sync"
            assert received[1][1]["scope"] == "metrics"
            assert received[1][1]["run_id"] == "sync-run-1"
            assert resp_headers.get("content-encoding") != "gzip"
            assert resp_headers.get("x-accel-buffering") == "no"

            # ETag must now bust and return 200 with 2 rows!
            r_after = http.get(
                "/api/v1/runs/compare?run_ids=sync-run-1&max_points=400",
                headers={**ui_hdr, "If-None-Match": old_etag},
            )
            assert r_after.status_code == 200
            assert r_after.json()["runs"]["sync-run-1"]["total_rows"] == 2

            # 3) Catch-up test: reconnect with after_rev=rev_before + matching boot_id -> missed contains metrics
            with http.stream(
                "GET",
                f"/api/v1/sync/stream?after_rev={rev_before}&boot_id={boot_id}",
                headers=ui_hdr,
            ) as resp:
                hello_data = None
                for line in resp.iter_lines():
                    if line.startswith("data:"):
                        hello_data = json.loads(line.split(":", 1)[1].lstrip())
                        break
                assert hello_data is not None
                assert hello_data["resync"] is False
                assert any(m["scope"] == "metrics" and m.get("run_id") == "sync-run-1" for m in hello_data["missed"])

            # 4) Server-restart catch-up test: mismatched boot_id -> resync=True!
            with http.stream(
                "GET",
                f"/api/v1/sync/stream?after_rev={rev_before}&boot_id=staleboot000",
                headers=ui_hdr,
            ) as resp:
                hello_data = None
                for line in resp.iter_lines():
                    if line.startswith("data:"):
                        hello_data = json.loads(line.split(":", 1)[1].lstrip())
                        break
                assert hello_data is not None
                assert hello_data["resync"] is True
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)







