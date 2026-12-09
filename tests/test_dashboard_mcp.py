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
