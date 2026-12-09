"""Authenticated MCP Streamable HTTP endpoint (/mcp) with real-time SSE alert push."""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from dashboard.backend.auth import verify_mcp_request
from dashboard.backend.config import ServerConfig
from dashboard.backend.db import TelemetryDB
from dashboard.backend.event_bus import AlertEventBus
from dashboard.backend.service import (
    ack_alert_event_data,
    ack_all_alerts_data,
    compare_runs_data,
    create_alert_rule_data,
    delete_alert_rule_data,
    get_benchmarks_data,
    get_fleet_status_data,
    get_league_compare_data,
    get_league_history_compare_data,
    get_lineage_data,
    get_run_league_data,
    get_run_league_history_data,
    inspect_run_dossier,
    list_alert_events_data,
    list_alert_rules_data,
    update_alert_rule_data,
    update_run_meta_data,
)

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
SESSION_TTL_SECONDS = 2 * 3600
SSE_KEEPALIVE_SECONDS = 25.0

_LOG_LEVEL_RANK = {
    "debug": 10,
    "info": 20,
    "notice": 25,
    "warning": 30,
    "error": 40,
    "critical": 50,
    "alert": 60,
    "emergency": 70,
}

MCP_SERVER_INSTRUCTIONS = (
    "Agudo RL Telemetry MCP server. Use get_fleet_status and inspect_run to check active, "
    "stale, or failed training runs (last heartbeat, steady SPS, ETA, hardware TDP/clocks/temp, "
    "and synthesized failure/health diagnosis). Use get_metric_series for training curves and "
    "MuZero (ExIt) refinement phases; get_league, get_benchmarks, and get_lineage for Zoo "
    "standings, Bradley-Terry Elo, H2H, mechanics diagnostics, and model family trees; and "
    "list_alert_rules / upsert_alert_rule / delete_alert_rule / list_alert_events / ack_alerts / "
    "wait_for_alert to manage alerts. Live alerts are also pushed over GET /mcp SSE as "
    "notifications/message and notifications/resources/updated."
)


@dataclass
class _McpSession:
    session_id: str
    protocol_version: str = DEFAULT_PROTOCOL_VERSION
    created_at: float = field(default_factory=time.monotonic)
    last_seen_at: float = field(default_factory=time.monotonic)
    log_level: str = "info"
    subscribed_uris: set[str] = field(default_factory=lambda: {"agudo://alerts/unread"})
    active_streams: int = 0


def _jsonrpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _tool_result(data: Any, *, is_error: bool = False) -> dict[str, Any]:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    res: dict[str, Any] = {
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
    }
    if isinstance(data, dict) and not is_error:
        res["structuredContent"] = data
    return res


def _sse_frame(payload: dict[str, Any], *, event_id: int | None = None) -> str:
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append("event: message")
    lines.append(f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}")
    return "\n".join(lines) + "\n\n"


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_fleet_status",
        "description": (
            "Return an operational overview of all training runs (running, stale, failed, completed), "
            "including last check-in timestamp and age, current steady SPS, remaining ETA, progress %, "
            "latest RL metrics, hardware TDP/clock/temp/CPU snapshot, unread alert count, and failure reason."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_scratch": {"type": "boolean", "default": False},
                "include_archived": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "inspect_run",
        "description": (
            "Deep diagnostic dossier for a single training run: exact status, last heartbeat age, "
            "steady SPS, step & wall ETA breakdown, finish_reason, auto-synthesized health/failure diagnosis, "
            "latest RL metrics, hardware telemetry, plasticity, MuZero (ExIt) phases, recent alerts, and config."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "Exact run_id to inspect."},
                "include_config": {"type": "boolean", "default": True},
            },
            "required": ["run_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_metric_series",
        "description": (
            "Query downsampled training graph series for 1 to 6 runs, including summary stats, "
            "pinned MuZero (ExIt) refinement phases, alert markers, and hyperparameter config_diff "
            "when comparing multiple runs. Optionally filter to specific metric keys for compact output."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 6,
                    "description": "List of 1-6 run_ids to fetch/compare.",
                },
                "metrics": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of metric keys to retain per point (e.g. ['ppo/ev_sparse', 'ppo/entropy', 'perf/overall_sps', 'hw/gpu_power_w']).",
                },
                "max_points": {"type": "integer", "minimum": 10, "maximum": 1200, "default": 200},
                "include_exit_phases": {"type": "boolean", "default": True},
            },
            "required": ["run_ids"],
            "additionalProperties": False,
        },
    },
    {
        "name": "update_run_meta",
        "description": "Update metadata on a run (display_name, experiment_group, tags, archived, or is_scratch).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string"},
                "display_name": {"type": "string"},
                "experiment_group": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "archived": {"type": "boolean"},
                "is_scratch": {"type": "boolean"},
            },
            "required": ["run_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_league",
        "description": (
            "Fetch League Zoo opponent standings, PFSP weights, and Agudo winrates for one or more runs "
            "(sorted hardest challenger first), plus optional winrate-over-time history for a specific entry_id."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 6,
                },
                "entry_id": {
                    "type": "string",
                    "description": "Optional opponent entry_id to also return winrate progression history.",
                },
            },
            "required": ["run_ids"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_benchmarks",
        "description": (
            "Fetch Regularized Bradley-Terry Elo leaderboard (with 95% CIs and per-anchor KO vs Open-Play splits), "
            "direct H2H matches, and mechanics/speed/action-similarity diagnostic probes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "default": "1v1"},
                "suite_id": {"type": "string"},
                "run_ids": {"type": "array", "items": {"type": "string"}},
                "include_h2h": {"type": "boolean", "default": True},
                "include_diag": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_lineage",
        "description": "Fetch the full model family tree DAG (nodes and parent->child edges with branch_step, Elo, EV, and Zoo winrate).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "default": "1v1"},
                "include_scratch": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "list_alert_rules",
        "description": "List all configured telemetry alert rules (metric thresholds, per-minute rates, run state_change, and run/eta_seconds).",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "upsert_alert_rule",
        "description": (
            "Create a new alert rule (omit rule_id) or modify an existing alert rule (provide rule_id). "
            "Supports metric thresholds ('gt', 'lt'), per-minute rates ('rate_gt', 'rate_lt', 'abs_rate_gt'), "
            "run lifecycle transitions ('state_change' on 'run/status'), and dynamic ETA ('run/eta_seconds')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "rule_id": {"type": "integer", "description": "Existing rule ID to update; omit to create a new rule."},
                "name": {"type": "string"},
                "metric_key": {"type": "string"},
                "condition_type": {
                    "type": "string",
                    "enum": ["gt", "lt", "rate_gt", "rate_lt", "abs_rate_gt", "state_change"],
                },
                "threshold": {"type": "number"},
                "window_seconds": {"type": "number"},
                "min_elapsed_seconds": {"type": "number"},
                "min_steps": {"type": "number"},
                "consecutive_hits": {"type": "integer", "minimum": 1},
                "cooldown_seconds": {"type": "number"},
                "scope_type": {"type": "string", "enum": ["all", "group", "run"]},
                "scope_value": {"type": "string"},
                "webhook_url": {"type": "string"},
                "enabled": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "delete_alert_rule",
        "description": "Delete an alert rule by rule_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rule_id": {"type": "integer"},
            },
            "required": ["rule_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_alert_events",
        "description": "List recent or unacknowledged alert events across all runs or for a specific run_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "unacknowledged_only": {"type": "boolean", "default": False},
                "run_id": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 50},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ack_alerts",
        "description": "Acknowledge a single alert event (event_id) or all unread alerts (ack_all=true).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "event_id": {"type": "integer"},
                "ack_all": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "wait_for_alert",
        "description": (
            "Wait up to timeout_s seconds (max 50s) for the next live alert event to fire on the server. "
            "Returns immediately when an alert occurs, or returns timed_out=true with current unread_count."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "timeout_s": {"type": "number", "minimum": 0.5, "maximum": 50.0, "default": 25.0},
                "run_id": {"type": "string", "description": "Optional run_id filter."},
            },
            "additionalProperties": False,
        },
    },
]

MCP_RESOURCES: list[dict[str, Any]] = [
    {
        "uri": "agudo://fleet/status",
        "name": "Fleet Status",
        "description": "Live operational status of all training runs (status, heartbeat age, SPS, ETA, hardware, unread alerts).",
        "mimeType": "application/json",
    },
    {
        "uri": "agudo://alerts/unread",
        "name": "Unread Alerts",
        "description": "Unacknowledged alert events (subscribable; pushes notifications/resources/updated on new alerts).",
        "mimeType": "application/json",
    },
    {
        "uri": "agudo://alerts/rules",
        "name": "Alert Rules",
        "description": "All configured telemetry alert rules.",
        "mimeType": "application/json",
    },
    {
        "uri": "agudo://benchmarks/1v1",
        "name": "1v1 Elo Benchmarks",
        "description": "Regularized Bradley-Terry 1v1 Elo leaderboard, H2H, and mechanics diagnostics.",
        "mimeType": "application/json",
    },
    {
        "uri": "agudo://lineage",
        "name": "Model Lineage DAG",
        "description": "Model family tree across SL warmstarts, critic warmups, and RL runs.",
        "mimeType": "application/json",
    },
]


def build_mcp_router(
    db: TelemetryDB,
    cfg: ServerConfig,
    alert_bus: AlertEventBus,
    *,
    sse_keepalive_s: float = SSE_KEEPALIVE_SECONDS,
) -> APIRouter:
    router = APIRouter(tags=["mcp"])
    sessions: dict[str, _McpSession] = {}

    def _mcp_auth(request: Request) -> None:
        verify_mcp_request(request, cfg)

    def _prune_sessions() -> None:
        now = time.monotonic()
        stale_ids = [
            sid
            for sid, s in sessions.items()
            if s.active_streams == 0 and (now - s.last_seen_at) > SESSION_TTL_SECONDS
        ]
        for sid in stale_ids:
            sessions.pop(sid, None)

    def _get_or_create_session(sid: str | None) -> _McpSession:
        _prune_sessions()
        if sid and sid in sessions:
            sess = sessions[sid]
            sess.last_seen_at = time.monotonic()
            return sess
        new_id = sid or uuid.uuid4().hex
        sess = _McpSession(session_id=new_id)
        sessions[new_id] = sess
        return sess

    def _read_resource(uri: str) -> dict[str, Any]:
        if uri == "agudo://fleet/status":
            data = get_fleet_status_data(db, cfg)
        elif uri == "agudo://alerts/unread":
            data = list_alert_events_data(db, unacknowledged_only=True, limit=100)
        elif uri == "agudo://alerts/rules":
            data = list_alert_rules_data(db)
        elif uri == "agudo://benchmarks/1v1":
            data = get_benchmarks_data(db, mode="1v1")
        elif uri == "agudo://lineage":
            data = get_lineage_data(db, cfg, mode="1v1")
        else:
            raise KeyError(f"Unknown resource URI: {uri}")
        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(data, ensure_ascii=False, separators=(",", ":")),
                }
            ]
        }

    async def _call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "get_fleet_status":
                data = await asyncio.to_thread(
                    get_fleet_status_data,
                    db,
                    cfg,
                    include_scratch=bool(args.get("include_scratch", False)),
                    include_archived=bool(args.get("include_archived", False)),
                )
                return _tool_result(data)

            if name == "inspect_run":
                run_id = str(args.get("run_id") or "").strip()
                if not run_id:
                    return _tool_result({"error": "run_id is required"}, is_error=True)
                data = await asyncio.to_thread(
                    inspect_run_dossier,
                    db,
                    cfg,
                    run_id,
                    include_config=bool(args.get("include_config", True)),
                )
                return _tool_result(data)

            if name == "get_metric_series":
                raw_ids = args.get("run_ids")
                if not isinstance(raw_ids, list) or not raw_ids:
                    return _tool_result({"error": "run_ids must be a non-empty list"}, is_error=True)
                metrics_raw = args.get("metrics")
                metrics_filter = (
                    [str(m) for m in metrics_raw if str(m).strip()]
                    if isinstance(metrics_raw, list) and metrics_raw
                    else None
                )
                max_pts = max(10, min(1200, int(args.get("max_points", 200) or 200)))
                data = await asyncio.to_thread(
                    compare_runs_data,
                    db,
                    cfg,
                    [str(r) for r in raw_ids],
                    max_points=max_pts,
                    metrics_filter=metrics_filter,
                )
                if not bool(args.get("include_exit_phases", True)):
                    for r in data["runs"].values():
                        r.pop("exit_phases", None)
                return _tool_result(data)

            if name == "update_run_meta":
                run_id = str(args.get("run_id") or "").strip()
                if not run_id:
                    return _tool_result({"error": "run_id is required"}, is_error=True)
                payload = {k: v for k, v in args.items() if k != "run_id" and v is not None}
                data = await asyncio.to_thread(update_run_meta_data, db, run_id, payload)
                return _tool_result(data)

            if name == "get_league":
                raw_ids = args.get("run_ids")
                if not isinstance(raw_ids, list) or not raw_ids:
                    return _tool_result({"error": "run_ids must be a non-empty list"}, is_error=True)
                ids = [str(r).strip() for r in raw_ids if str(r).strip()][:6]
                entry_id = str(args.get("entry_id") or "").strip()
                if len(ids) == 1:
                    data = await asyncio.to_thread(get_run_league_data, db, ids[0])
                    if entry_id:
                        data["history"] = await asyncio.to_thread(
                            get_run_league_history_data, db, ids[0], entry_id
                        )
                else:
                    data = await asyncio.to_thread(get_league_compare_data, db, ids)
                    if entry_id:
                        data["history"] = await asyncio.to_thread(
                            get_league_history_compare_data, db, ids, entry_id
                        )
                return _tool_result(data)

            if name == "get_benchmarks":
                mode = str(args.get("mode") or "1v1")
                suite_id = str(args["suite_id"]).strip() if args.get("suite_id") else None
                raw_ids = args.get("run_ids")
                rids = [str(r) for r in raw_ids] if isinstance(raw_ids, list) else None
                data = await asyncio.to_thread(
                    get_benchmarks_data,
                    db,
                    mode=mode,
                    suite_id=suite_id,
                    run_ids=rids,
                )
                if not bool(args.get("include_h2h", True)):
                    data["h2h"] = []
                if not bool(args.get("include_diag", True)):
                    data["diag_summaries"] = []
                    data["diag_probes"] = []
                return _tool_result(data)

            if name == "get_lineage":
                data = await asyncio.to_thread(
                    get_lineage_data,
                    db,
                    cfg,
                    include_scratch=bool(args.get("include_scratch", False)),
                    mode=str(args.get("mode") or "1v1"),
                )
                return _tool_result(data)

            if name == "list_alert_rules":
                data = await asyncio.to_thread(list_alert_rules_data, db)
                return _tool_result(data)

            if name == "upsert_alert_rule":
                rule_id = args.get("rule_id")
                payload = {k: v for k, v in args.items() if k != "rule_id" and v is not None}
                if rule_id is not None:
                    data = await asyncio.to_thread(update_alert_rule_data, db, int(rule_id), payload)
                else:
                    data = await asyncio.to_thread(create_alert_rule_data, db, payload)
                return _tool_result(data)

            if name == "delete_alert_rule":
                if args.get("rule_id") is None:
                    return _tool_result({"error": "rule_id is required"}, is_error=True)
                data = await asyncio.to_thread(delete_alert_rule_data, db, int(args["rule_id"]))
                return _tool_result(data)

            if name == "list_alert_events":
                data = await asyncio.to_thread(
                    list_alert_events_data,
                    db,
                    unacknowledged_only=bool(args.get("unacknowledged_only", False)),
                    run_id=str(args["run_id"]).strip() if args.get("run_id") else None,
                    limit=int(args.get("limit", 50) or 50),
                )
                return _tool_result(data)

            if name == "ack_alerts":
                if bool(args.get("ack_all", False)):
                    data = await asyncio.to_thread(ack_all_alerts_data, db)
                elif args.get("event_id") is not None:
                    data = await asyncio.to_thread(ack_alert_event_data, db, int(args["event_id"]))
                else:
                    return _tool_result(
                        {"error": "Provide either event_id or ack_all=true"}, is_error=True
                    )
                return _tool_result(data)

            if name == "wait_for_alert":
                timeout_s = max(0.5, min(50.0, float(args.get("timeout_s", 25.0) or 25.0)))
                filter_rid = str(args["run_id"]).strip() if args.get("run_id") else None
                sub_id = f"wait:{uuid.uuid4().hex}"
                q, _ = alert_bus.subscribe(sub_id)
                deadline = time.monotonic() + timeout_s
                try:
                    while True:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            unread = await asyncio.to_thread(
                                list_alert_events_data, db, unacknowledged_only=True, limit=5
                            )
                            return _tool_result(
                                {
                                    "timed_out": True,
                                    "unread_count": unread["unread_count"],
                                    "event": None,
                                }
                            )
                        try:
                            ev = await asyncio.wait_for(q.get(), timeout=rem)
                        except asyncio.TimeoutError:
                            unread = await asyncio.to_thread(
                                list_alert_events_data, db, unacknowledged_only=True, limit=5
                            )
                            return _tool_result(
                                {
                                    "timed_out": True,
                                    "unread_count": unread["unread_count"],
                                    "event": None,
                                }
                            )
                        if filter_rid and ev.get("run_id") != filter_rid:
                            continue
                        return _tool_result({"timed_out": False, "event": ev})
                finally:
                    alert_bus.unsubscribe(sub_id)

            return _tool_result({"error": f"Unknown tool: {name}"}, is_error=True)
        except HTTPException as exc:
            return _tool_result({"error": exc.detail, "status_code": exc.status_code}, is_error=True)
        except Exception as exc:
            return _tool_result({"error": str(exc)}, is_error=True)

    async def _handle_rpc(
        msg: dict[str, Any], session_header: str | None
    ) -> tuple[dict[str, Any] | None, str | None]:
        method = msg.get("method")
        req_id = msg.get("id")
        is_notification = "id" not in msg or req_id is None
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        if not isinstance(method, str):
            if is_notification:
                return None, None
            return _jsonrpc_error(req_id, -32600, "Invalid Request: missing method"), None

        if method == "initialize":
            client_ver = str(params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION)
            negotiated = (
                client_ver if client_ver in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
            )
            sess = _get_or_create_session(None)
            sess.protocol_version = negotiated
            return (
                _jsonrpc_result(
                    req_id,
                    {
                        "protocolVersion": negotiated,
                        "capabilities": {
                            "tools": {"listChanged": False},
                            "resources": {"subscribe": True, "listChanged": False},
                            "logging": {},
                        },
                        "serverInfo": {
                            "name": "agudo-telemetry",
                            "version": "2.0.0",
                        },
                        "instructions": MCP_SERVER_INSTRUCTIONS,
                    },
                ),
                sess.session_id,
            )

        sess = _get_or_create_session(session_header)

        if method in {"notifications/initialized", "notifications/cancelled"}:
            return None, sess.session_id

        if method == "ping":
            return _jsonrpc_result(req_id, {}), sess.session_id

        if method == "logging/setLevel":
            lvl = str(params.get("level") or "info").lower()
            if lvl in _LOG_LEVEL_RANK:
                sess.log_level = lvl
            return (None if is_notification else _jsonrpc_result(req_id, {})), sess.session_id

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": MCP_TOOLS}), sess.session_id

        if method == "tools/call":
            tname = str(params.get("name") or "").strip()
            targs = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            if not tname:
                return _jsonrpc_error(req_id, -32602, "tools/call requires params.name"), sess.session_id
            result = await _call_tool(tname, targs)
            return _jsonrpc_result(req_id, result), sess.session_id

        if method == "resources/list":
            return _jsonrpc_result(req_id, {"resources": MCP_RESOURCES}), sess.session_id

        if method == "resources/read":
            uri = str(params.get("uri") or "").strip()
            try:
                res = await asyncio.to_thread(_read_resource, uri)
            except KeyError as exc:
                return _jsonrpc_error(req_id, -32002, str(exc)), sess.session_id
            return _jsonrpc_result(req_id, res), sess.session_id

        if method == "resources/subscribe":
            uri = str(params.get("uri") or "").strip()
            if uri:
                sess.subscribed_uris.add(uri)
            return _jsonrpc_result(req_id, {}), sess.session_id

        if method == "resources/unsubscribe":
            uri = str(params.get("uri") or "").strip()
            sess.subscribed_uris.discard(uri)
            return _jsonrpc_result(req_id, {}), sess.session_id

        if is_notification:
            return None, sess.session_id
        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}"), sess.session_id

    @router.post("/mcp", dependencies=[Depends(_mcp_auth)])
    async def mcp_post(request: Request) -> Response:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                status_code=400,
                content=_jsonrpc_error(None, -32700, "Parse error: invalid JSON"),
            )

        session_header = request.headers.get("mcp-session-id")

        if isinstance(body, list):
            if not body:
                return JSONResponse(
                    status_code=400,
                    content=_jsonrpc_error(None, -32600, "Invalid Request: empty batch"),
                )
            responses: list[dict[str, Any]] = []
            out_sid = session_header
            for item in body:
                if not isinstance(item, dict):
                    responses.append(_jsonrpc_error(None, -32600, "Invalid Request"))
                    continue
                resp, sid = await _handle_rpc(item, out_sid)
                if sid:
                    out_sid = sid
                if resp is not None:
                    responses.append(resp)
            headers = {"Mcp-Session-Id": out_sid} if out_sid else {}
            if not responses:
                return Response(status_code=202, headers=headers)
            return JSONResponse(content=responses, headers=headers)

        if not isinstance(body, dict):
            return JSONResponse(
                status_code=400,
                content=_jsonrpc_error(None, -32600, "Invalid Request"),
            )

        resp, out_sid = await _handle_rpc(body, session_header)
        headers = {"Mcp-Session-Id": out_sid} if out_sid else {}
        if resp is None:
            return Response(status_code=202, headers=headers)
        return JSONResponse(content=resp, headers=headers)

    @router.get("/mcp", dependencies=[Depends(_mcp_auth)])
    async def mcp_sse_stream(request: Request) -> StreamingResponse:
        """Streamable HTTP SSE channel pushing real-time alert notifications to MCP clients."""
        session_header = request.headers.get("mcp-session-id")
        sess = _get_or_create_session(session_header)
        raw_last_id = request.headers.get("last-event-id", "").strip()
        last_event_id: int | None = None
        if raw_last_id.isdigit():
            last_event_id = int(raw_last_id)

        sub_id = f"sse:{sess.session_id}:{uuid.uuid4().hex[:8]}"
        q, missed = alert_bus.subscribe(sub_id, last_event_id=last_event_id)
        sess.active_streams += 1

        def _format_alert_notifications(ev: dict[str, Any]) -> list[str]:
            ev_sev = str(ev.get("severity") or "warning").lower()
            min_rank = _LOG_LEVEL_RANK.get(sess.log_level, 20)
            ev_rank = _LOG_LEVEL_RANK.get(ev_sev, 30)
            frames: list[str] = []
            ev_id = int(ev.get("id", 0) or 0) or None
            if ev_rank >= min_rank:
                notif = {
                    "jsonrpc": "2.0",
                    "method": "notifications/message",
                    "params": {
                        "level": ev_sev,
                        "logger": "agudo.alerts",
                        "data": ev,
                    },
                }
                frames.append(_sse_frame(notif, event_id=ev_id))
            if "agudo://alerts/unread" in sess.subscribed_uris:
                res_notif = {
                    "jsonrpc": "2.0",
                    "method": "notifications/resources/updated",
                    "params": {"uri": "agudo://alerts/unread"},
                }
                frames.append(_sse_frame(res_notif))
            return frames

        async def _event_gen() -> AsyncIterator[str]:
            try:
                # Initial SSE comment confirms stream establishment immediately
                yield f": connected session={sess.session_id}\n\n"
                for ev in missed:
                    for frame in _format_alert_notifications(ev):
                        yield frame
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        ev = await asyncio.wait_for(q.get(), timeout=sse_keepalive_s)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    sess.last_seen_at = time.monotonic()
                    for frame in _format_alert_notifications(ev):
                        yield frame
            finally:
                alert_bus.unsubscribe(sub_id)
                sess.active_streams = max(0, sess.active_streams - 1)
                sess.last_seen_at = time.monotonic()

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "Mcp-Session-Id": sess.session_id,
            },
        )

    @router.delete("/mcp", dependencies=[Depends(_mcp_auth)])
    async def mcp_delete_session(request: Request) -> Response:
        sid = request.headers.get("mcp-session-id")
        if sid:
            sessions.pop(sid, None)
        return Response(status_code=204)

    return router
