"""Authenticated MCP Streamable HTTP endpoint (/mcp) with stratified pagination & SSE alert push."""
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

from dashboard.backend.auth import resolve_mcp_identity
from dashboard.backend.config import ServerConfig
from dashboard.backend.db import TelemetryDB
from dashboard.backend.event_bus import AlertEventBus, BoardEventBus, SyncEventBus
from dashboard.backend.service import (
    ack_alert_event_data,
    ack_all_alerts_data,
    compare_runs_data,
    create_alert_rule_data,
    delete_alert_rule_data,
    downsample_indices,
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
    list_board_topics_data,
    post_board_message_data,
    read_board_messages_data,
    update_alert_rule_data,
    update_run_meta_data,
)

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
SESSION_TTL_SECONDS = 2 * 3600
SSE_KEEPALIVE_SECONDS = 25.0
DEFAULT_INLINE_BUDGET_BYTES = 9000

CORE_METRIC_PRESET: tuple[str, ...] = (
    "perf/overall_sps",
    "ppo/ev_sparse",
    "ppo/entropy",
    "ppo/approx_kl",
    "league/main_winrate_vs_zoo",
)


def _compact_num(key: str, val: Any) -> Any:
    """Round floats cleanly for compact MCP transport without losing diagnostic precision."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return val
    if isinstance(val, int):
        return val
    if key in ("iteration", "timesteps", "step") or key.endswith("_sps"):
        return round(val)
    if key in ("wall_s", "eta_seconds", "heartbeat_age_s") or key.endswith("_pct"):
        return round(val, 1)
    if "kl" in key or "lr" in key or "coef" in key or "q_gain" in key:
        return round(val, 5)
    return round(val, 4)


def _compact_row(row: dict[str, Any]) -> dict[str, Any]:
    return {k: _compact_num(k, v) for k, v in row.items() if v is not None}


def _json_len(data: Any) -> int:
    return len(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _resolve_budget(args: dict[str, Any], default: int = DEFAULT_INLINE_BUDGET_BYTES) -> int:
    raw = args.get("inline_budget_bytes")
    if raw is None:
        return default
    val = int(raw)
    if val <= 0:
        return 0
    return max(2048, min(500_000, val))


def _apply_page_byte_budget(
    data: dict[str, Any],
    items_key: str,
    *,
    budget_bytes: int,
    total_filtered: int,
    offset: int,
    limit: int,
) -> None:
    """Trim a paginated list in-place so total serialized JSON fits within budget_bytes."""
    if budget_bytes <= 0:
        return
    items = data.get(items_key)
    if not isinstance(items, list) or len(items) <= 1:
        return
    if _json_len(data) <= budget_bytes:
        return

    # Binary search largest prefix length >= 1 that fits under budget_bytes
    lo, hi = 1, len(items)
    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        data[items_key] = items[:mid]
        if _json_len(data) <= budget_bytes:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    data[items_key] = items[:best]
    cont = data.get("container")
    if isinstance(cont, dict):
        has_more = (offset + best) < total_filtered
        cont["returned_count"] = best
        cont["has_more"] = has_more
        cont["next_offset"] = (offset + best) if has_more else None
        cont["budget_applied"] = True
        cont["inline_budget_bytes"] = budget_bytes


def _apply_series_byte_budget(data: dict[str, Any], *, budget_bytes: int) -> None:
    """Adaptively downsample rows across 1-6 runs (and metrics=['*']) so payload fits under budget_bytes."""
    if budget_bytes <= 0 or _json_len(data) <= budget_bytes:
        return

    runs_map = data.get("runs") or {}
    if not isinstance(runs_map, dict) or not runs_map:
        return
    cont = data.get("container") or {}
    run_conts = cont.get("runs") or {}

    # Step 1: Drop optional exit_phases if present and over budget
    dropped_exit = False
    for r in runs_map.values():
        if r.get("exit_phases"):
            r["exit_phases"] = []
            dropped_exit = True
    if dropped_exit and _json_len(data) <= budget_bytes:
        cont["budget_applied"] = True
        cont["inline_budget_bytes"] = budget_bytes
        cont["exit_phases_trimmed"] = True
        return

    # Step 2: Binary-search uniform per-run row cap down to 1 row/run
    orig_rows = {rid: list(r.get("rows") or []) for rid, r in runs_map.items()}
    max_len = max((len(v) for v in orig_rows.values()), default=0)
    if max_len > 1:
        lo, hi = 1, max_len
        best = 1
        while lo <= hi:
            mid = (lo + hi) // 2
            for rid, r in runs_map.items():
                src = orig_rows[rid]
                if len(src) > mid:
                    idxs = downsample_indices(len(src), mid)
                    r["rows"] = [src[i] for i in idxs]
                else:
                    r["rows"] = src
            if _json_len(data) <= budget_bytes:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1

        for rid, r in runs_map.items():
            src = orig_rows[rid]
            if len(src) > best:
                idxs = downsample_indices(len(src), best)
                r["rows"] = [src[i] for i in idxs]
            else:
                r["rows"] = src
            r["returned_rows"] = len(r["rows"])
            if rid in run_conts:
                run_conts[rid]["returned_rows"] = len(r["rows"])
        cont["budget_applied"] = True
        cont["inline_budget_bytes"] = budget_bytes
        cont["auto_capped_points"] = best

    # Step 3: If STILL over budget (e.g. 6 runs x metrics=['*']), strip duplicate summary.latest
    if _json_len(data) > budget_bytes:
        for r in runs_map.values():
            summ = r.get("summary")
            if isinstance(summ, dict):
                summ.pop("latest", None)
                summ.pop("plasticity", None)
                summ.pop("hardware", None)
        cont["budget_applied"] = True
        cont["inline_budget_bytes"] = budget_bytes
        cont["summary_trimmed"] = True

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
    "Agudo RL Telemetry MCP server. All list, graph, and time-series tools return compact, "
    "stratified responses by default with a top-level `container` summary envelope "
    "(total_count, returned_count, has_more, step_range/time_range, status/kind counts). "
    "Pass `detail='full'`, `limit`/`offset`, `last_n`/`start_step`/`end_step`, or `metrics=['*']` "
    "when you need deeper slices. Live alerts are also pushed over GET /mcp SSE."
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
    # Serialize once in content[0].text (avoiding 2x wire duplication with structuredContent)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return {
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
    }


def _sse_frame(payload: dict[str, Any], *, event_id: int | None = None) -> str:
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append("event: message")
    lines.append(f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}")
    return "\n".join(lines) + "\n\n"


def _page_meta(total: int, returned: int, offset: int, limit: int, **extra: Any) -> dict[str, Any]:
    has_more = (offset + returned) < total
    out: dict[str, Any] = {
        "total_count": total,
        "returned_count": returned,
        "offset": offset,
        "limit": limit,
        "has_more": has_more,
        "next_offset": (offset + returned) if has_more else None,
    }
    out.update(extra)
    return out


def _stratify_fleet(
    raw: dict[str, Any],
    *,
    status: str | None = None,
    experiment_group: str | None = None,
    search: str | None = None,
    detail: str = "summary",
    limit: int = 8,
    offset: int = 0,
) -> dict[str, Any]:
    all_runs = raw.get("runs", [])
    groups = sorted({str(r.get("experiment_group") or "") for r in all_runs if r.get("experiment_group")})

    filtered = all_runs
    if status:
        st = status.strip().lower()
        if st == "active":
            filtered = [r for r in filtered if r.get("effective_status") in {"running", "stale", "failed"}]
        else:
            filtered = [r for r in filtered if str(r.get("effective_status") or "").lower() == st]
    if experiment_group:
        eg = experiment_group.strip().lower()
        filtered = [r for r in filtered if str(r.get("experiment_group") or "").lower() == eg]
    if search:
        q = search.strip().lower()
        filtered = [
            r
            for r in filtered
            if q in str(r.get("run_id") or "").lower()
            or q in str(r.get("display_name") or "").lower()
            or q in str(r.get("experiment_group") or "").lower()
        ]

    safe_limit = max(1, min(200, int(limit)))
    safe_offset = max(0, int(offset))
    page = filtered[safe_offset : safe_offset + safe_limit]

    if detail != "full":
        compact_runs: list[dict[str, Any]] = []
        for r in page:
            eff = r.get("effective_status")
            lm = r.get("latest_metrics") or {}
            slim_lm = {
                k: _compact_num(k, lm[k])
                for k in ("timesteps", "wall_s", "overall_sps", "ev_sparse", "zoo_winrate", "approx_kl", "entropy")
                if lm.get(k) is not None
            }
            item: dict[str, Any] = {
                "run_id": r["run_id"],
                "display_name": r["display_name"],
                "effective_status": eff,
                "latest_metrics": slim_lm,
            }
            if r.get("experiment_group"):
                item["experiment_group"] = r["experiment_group"]
            if r.get("heartbeat_age_s") is not None:
                item["heartbeat_age_s"] = round(float(r["heartbeat_age_s"]), 1)
            if r.get("heartbeat_age_human"):
                item["heartbeat_age_human"] = r["heartbeat_age_human"]
            if r.get("steady_sps") is not None:
                item["steady_sps"] = round(float(r["steady_sps"]))
            if r.get("eta_seconds") is not None:
                item["eta_seconds"] = round(float(r["eta_seconds"]))
            if r.get("eta_human"):
                item["eta_human"] = r["eta_human"]
            if r.get("progress_pct") is not None:
                item["progress_pct"] = round(float(r["progress_pct"]), 1)
            if r.get("total_timesteps") is not None:
                item["total_timesteps"] = r["total_timesteps"]
            if r.get("gpu_name"):
                item["gpu_name"] = r["gpu_name"]
            if r.get("unread_alerts"):
                item["unread_alerts"] = r["unread_alerts"]
            if r.get("finish_reason"):
                item["finish_reason"] = r["finish_reason"]
            if eff in {"running", "stale"} and r.get("hardware"):
                item["hardware"] = {k: _compact_num(k, v) for k, v in r["hardware"].items() if v is not None}
            compact_runs.append(item)
        out_runs = compact_runs
    else:
        out_runs = page

    return {
        "synced_at": raw["synced_at"],
        "stale_threshold_seconds": raw["stale_threshold_seconds"],
        "unread_alerts_total": raw["unread_alerts_total"],
        "counts_by_status": raw["counts_by_status"],
        "container": _page_meta(
            len(filtered),
            len(out_runs),
            safe_offset,
            safe_limit,
            total_unfiltered=len(all_runs),
            counts_by_status=raw["counts_by_status"],
            groups=groups,
            unread_alerts_total=raw["unread_alerts_total"],
            detail=detail,
        ),
        "runs": out_runs,
    }


def _stratify_benchmarks(
    raw: dict[str, Any],
    *,
    detail: str = "summary",
    include_h2h: bool = False,
    include_diag: bool = False,
    include_diag_probes: bool = False,
    exclude_anchors: bool = False,
    limit: int = 15,
    offset: int = 0,
) -> dict[str, Any]:
    all_lb = raw.get("leaderboard", [])
    lb_pool = [r for r in all_lb if not r.get("is_anchor")] if exclude_anchors else all_lb
    safe_limit = max(1, min(200, int(limit)))
    safe_offset = max(0, int(offset))
    lb_page = lb_pool[safe_offset : safe_offset + safe_limit]

    if detail != "full":
        out_lb: list[dict[str, Any]] = []
        for row in lb_page:
            slim: dict[str, Any] = {}
            for k, v in row.items():
                if k == "anchor_winrates" or v is None:
                    continue
                if k in ("elo", "lower_95", "upper_95", "standard_error") and isinstance(v, (int, float)):
                    slim[k] = round(float(v), 1)
                elif k in ("mean_anchor_winrate", "worst_anchor_winrate") and isinstance(v, (int, float)):
                    slim[k] = round(float(v), 3)
                else:
                    slim[k] = v
            slim["anchor_count"] = len(row.get("anchor_winrates") or {})
            out_lb.append(slim)
    else:
        out_lb = lb_page

    all_h2h = raw.get("h2h", [])
    out_h2h = all_h2h[safe_offset : safe_offset + safe_limit] if include_h2h else []
    all_diag_s = raw.get("diag_summaries", [])
    all_diag_p = raw.get("diag_probes", [])
    out_diag_s = all_diag_s[:safe_limit] if include_diag else []
    out_diag_p = all_diag_p[:safe_limit] if (include_diag_probes or (include_diag and detail == "full")) else []

    non_anchor_elos = [r["elo"] for r in all_lb if not r.get("is_anchor") and r.get("elo") is not None]
    top_elo = round(max(non_anchor_elos), 2) if non_anchor_elos else None

    return {
        "synced_at": raw["synced_at"],
        "mode": raw["mode"],
        "modes": raw.get("modes", []),
        "suite_id": raw.get("suite_id", ""),
        "suites": raw.get("suites", []),
        "elo_anchor": raw.get("elo_anchor"),
        "elo_anchor_rating": raw.get("elo_anchor_rating"),
        "anchors": raw.get("anchors", []),
        "container": _page_meta(
            len(lb_pool),
            len(out_lb),
            safe_offset,
            safe_limit,
            total_policies=len(all_lb),
            total_h2h=len(all_h2h),
            returned_h2h=len(out_h2h),
            total_diag_summaries=len(all_diag_s),
            total_diag_probes=len(all_diag_p),
            top_elo=top_elo,
            detail=detail,
        ),
        "leaderboard": out_lb,
        "h2h": out_h2h,
        "diag_summaries": out_diag_s,
        "diag_probes": out_diag_p,
    }


def _stratify_lineage(
    raw: dict[str, Any],
    *,
    root_id: str | None = None,
    ancestor_of: str | None = None,
    experiment_group: str | None = None,
    max_depth: int | None = None,
    active_only: bool = False,
    compact: bool = True,
    limit: int = 20,
    offset: int = 0,
) -> dict[str, Any]:
    all_nodes = raw.get("nodes", [])
    all_edges = raw.get("edges", [])
    groups = sorted({str(n.get("experiment_group") or "") for n in all_nodes if n.get("experiment_group")})

    by_id = {n["id"]: n for n in all_nodes}
    children: dict[str, list[str]] = {}
    parents: dict[str, list[str]] = {}
    for e in all_edges:
        children.setdefault(e["source"], []).append(e["target"])
        parents.setdefault(e["target"], []).append(e["source"])

    def _resolve_nid(raw_ref: str) -> str | None:
        ref = raw_ref.strip()
        if ref in by_id:
            return ref
        if f"run:{ref}" in by_id:
            return f"run:{ref}"
        if f"cp:{ref}" in by_id:
            return f"cp:{ref}"
        for nid, n in by_id.items():
            if n.get("label") == ref or n.get("run_id") == ref:
                return nid
        return None

    selected_ids: set[str] | None = None

    if root_id:
        start = _resolve_nid(root_id)
        keep: set[str] = set()
        if start:
            frontier: list[tuple[str, int]] = [(start, 0)]
            while frontier:
                cur, dep = frontier.pop(0)
                if cur in keep:
                    continue
                keep.add(cur)
                if max_depth is None or dep < max_depth:
                    for cid in children.get(cur, []):
                        frontier.append((cid, dep + 1))
        selected_ids = keep

    if ancestor_of:
        start = _resolve_nid(ancestor_of)
        keep_anc: set[str] = set()
        if start:
            frontier = [(start, 0)]
            while frontier:
                cur, dep = frontier.pop(0)
                if cur in keep_anc:
                    continue
                keep_anc.add(cur)
                if max_depth is None or dep < max_depth:
                    for pid in parents.get(cur, []):
                        frontier.append((pid, dep + 1))
        selected_ids = keep_anc if selected_ids is None else (selected_ids & keep_anc)

    if experiment_group:
        eg = experiment_group.strip().lower()
        eg_ids = {n["id"] for n in all_nodes if str(n.get("experiment_group") or "").lower() == eg}
        # Include immediate parent anchors so branch edges remain connected
        for nid in list(eg_ids):
            for pid in parents.get(nid, []):
                eg_ids.add(pid)
        selected_ids = eg_ids if selected_ids is None else (selected_ids & eg_ids)

    if active_only:
        act_ids = {n["id"] for n in all_nodes if n.get("status") in {"running", "stale", "failed"}}
        # Walk up ancestors for active runs so lineage context is preserved
        q = list(act_ids)
        while q:
            cur = q.pop(0)
            for pid in parents.get(cur, []):
                if pid not in act_ids:
                    act_ids.add(pid)
                    q.append(pid)
        selected_ids = act_ids if selected_ids is None else (selected_ids & act_ids)

    filtered_nodes = [n for n in all_nodes if selected_ids is None or n["id"] in selected_ids]
    # Order newest-first for pagination consistency
    filtered_nodes.sort(key=lambda n: str(n.get("created_at") or ""), reverse=True)

    safe_limit = max(1, min(500, int(limit)))
    safe_offset = max(0, int(offset))
    page_nodes = filtered_nodes[safe_offset : safe_offset + safe_limit]
    page_node_ids = {n["id"] for n in page_nodes}
    page_edges = [e for e in all_edges if e["source"] in page_node_ids and e["target"] in page_node_ids]

    if compact:
        out_nodes: list[dict[str, Any]] = []
        for n in page_nodes:
            item: dict[str, Any] = {
                "id": n["id"],
                "label": n["label"],
                "kind": n["kind"],
                "status": n["status"],
                "step": n["step"],
                "cumulative_step": n.get("cumulative_step", n["step"]),
            }
            if n.get("run_id"):
                item["run_id"] = n["run_id"]
            if n.get("policy_hash"):
                item["policy_hash"] = str(n["policy_hash"])[:12]
            if n.get("experiment_group"):
                item["experiment_group"] = n["experiment_group"]
            if n.get("created_at"):
                item["created_at"] = n["created_at"]
            if n.get("elo") is not None:
                item["elo"] = round(float(n["elo"]), 1)
            if n.get("ev_sparse") is not None:
                item["ev_sparse"] = round(float(n["ev_sparse"]), 3)
            if n.get("zoo_winrate") is not None:
                item["zoo_winrate"] = round(float(n["zoo_winrate"]), 3)
            if n.get("annotation"):
                item["annotation"] = n["annotation"]
            if n.get("extra_parents"):
                item["extra_parents"] = [
                    {"node_id": ep["node_id"], "role": ep.get("role", "ref")}
                    for ep in n["extra_parents"]
                ]
            out_nodes.append(item)
        out_edges = [
            {
                k: v
                for k, v in e.items()
                if (k in ("source", "target", "relation", "branch_step") and v is not None)
                or (k == "secondary" and v is True)
            }
            for e in page_edges
        ]
    else:
        out_nodes = page_nodes
        out_edges = page_edges

    return {
        "synced_at": raw["synced_at"],
        "mode": raw["mode"],
        "container": _page_meta(
            len(filtered_nodes),
            len(out_nodes),
            safe_offset,
            safe_limit,
            total_nodes=len(all_nodes),
            total_edges=len(all_edges),
            returned_edges=len(out_edges),
            groups=groups,
            compact=compact,
        ),
        "nodes": out_nodes,
        "edges": out_edges,
    }


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_fleet_status",
        "description": (
            "Return an operational overview of training runs (running/stale/failed sorted first) "
            "with a `container` summary envelope (total_count, counts_by_status, groups, pagination). "
            "Defaults to compact inline summary (`limit=8, detail='summary'`); pass `status='active'`, "
            "`experiment_group`, `search`, `limit`, `offset`, or `detail='full'` as needed."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_scratch": {"type": "boolean", "default": False},
                "include_archived": {"type": "boolean", "default": False},
                "status": {
                    "type": "string",
                    "description": "Filter by status: 'active' (running/stale/failed), 'running', 'stale', 'failed', 'completed', or 'stopped'.",
                },
                "experiment_group": {"type": "string"},
                "search": {"type": "string", "description": "Substring match against run_id, display_name, or experiment_group."},
                "detail": {"type": "string", "enum": ["summary", "full"], "default": "summary"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 8},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "inline_budget_bytes": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 500000,
                    "default": DEFAULT_INLINE_BUDGET_BYTES,
                    "description": "Soft byte budget to stay inline (default 9000; pass 0 to disable).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "inspect_run",
        "description": (
            "Deep diagnostic dossier for a single training run: status, heartbeat age, steady SPS, "
            "step & wall ETA, finish_reason, synthesized diagnosis, latest metrics, hardware, plasticity, "
            "MuZero (ExIt) summary, recent alerts, and optional full config (`include_config=false` by default)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "Exact run_id to inspect."},
                "include_config": {"type": "boolean", "default": False},
                "max_alerts": {"type": "integer", "minimum": 0, "maximum": 100, "default": 10},
                "max_exit_phases": {"type": "integer", "minimum": 0, "maximum": 200, "default": 20},
            },
            "required": ["run_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_metric_series",
        "description": (
            "Query downsampled training graph series for 1 to 6 runs with full `container` stats "
            "(total_rows, step_range, wall_range, available_metric_groups). Defaults to curated core-5 "
            "metrics (`max_points=30`, `include_config=false`, `include_alert_markers=false`) to stay inline. "
            "Pass `metrics=['*']`, higher `max_points`, or slice with `last_n`, `start_step`, and `end_step`."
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
                    "description": "Metric keys to retain (defaults to core-5 preset; pass ['*'] for all metrics).",
                },
                "max_points": {"type": "integer", "minimum": 2, "maximum": 1200, "default": 30},
                "last_n": {"type": "integer", "minimum": 1, "maximum": 50000, "description": "Keep only the last N rows before downsampling."},
                "start_step": {"type": "number", "description": "Filter rows with timesteps >= start_step."},
                "end_step": {"type": "number", "description": "Filter rows with timesteps <= end_step."},
                "include_config": {"type": "boolean", "default": False},
                "include_alert_markers": {"type": "boolean", "default": False},
                "include_exit_phases": {"type": "boolean", "default": True},
                "inline_budget_bytes": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 500000,
                    "default": DEFAULT_INLINE_BUDGET_BYTES,
                    "description": "Adaptive byte budget to stay inline even for multi-run or metrics=['*'] calls (default 9000; pass 0 to disable).",
                },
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
            "Fetch League Zoo opponent standings, PFSP weights, and Agudo winrates for 1-6 runs "
            "(sorted hardest challenger first) with `container` summary & pagination, plus optional "
            "downsampled winrate-over-time history for a specific `entry_id`."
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
                "detail": {"type": "string", "enum": ["summary", "full"], "default": "summary"},
                "kind": {"type": "string", "description": "Filter opponents by kind (e.g. 'exploiter', 'seed', 'historical', 'external')."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 15},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "last_n": {"type": "integer", "minimum": 1, "maximum": 10000, "description": "Keep last N history points for entry_id before downsampling."},
                "max_history_points": {"type": "integer", "minimum": 10, "maximum": 500, "default": 40},
                "inline_budget_bytes": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 500000,
                    "default": DEFAULT_INLINE_BUDGET_BYTES,
                    "description": "Soft byte budget to stay inline across multi-run league matrices (default 9000; pass 0 to disable).",
                },
            },
            "required": ["run_ids"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_benchmarks",
        "description": (
            "Fetch Regularized Bradley-Terry Elo leaderboard, optional direct H2H matches, and optional "
            "mechanics diagnostics with a `container` summary envelope. Defaults to compact leaderboard "
            "(`detail='summary', limit=15, include_h2h=false, include_diag=false`); pass `detail='full'` "
            "for full per-anchor KO/Open matrices or `include_h2h=true` / `include_diag=true`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "default": "1v1"},
                "suite_id": {"type": "string"},
                "run_ids": {"type": "array", "items": {"type": "string"}},
                "detail": {"type": "string", "enum": ["summary", "full"], "default": "summary"},
                "include_h2h": {"type": "boolean", "default": False},
                "include_diag": {"type": "boolean", "default": False},
                "include_diag_probes": {"type": "boolean", "default": False},
                "exclude_anchors": {"type": "boolean", "default": False},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 15},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_lineage",
        "description": (
            "Fetch model family tree DAG (nodes & edges with cumulative step, Elo, EV, Zoo WR) "
            "with `container` summary, compact mode, subtree/ancestor/group filters, and pagination."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "default": "1v1"},
                "include_scratch": {"type": "boolean", "default": False},
                "root_id": {"type": "string", "description": "Start subtree from this node id, run_id, or label."},
                "ancestor_of": {"type": "string", "description": "Return ancestor chain leading to this node id, run_id, or label."},
                "experiment_group": {"type": "string"},
                "max_depth": {"type": "integer", "minimum": 1, "maximum": 20},
                "active_only": {"type": "boolean", "default": False},
                "compact": {"type": "boolean", "default": True},
                "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 18},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "inline_budget_bytes": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 500000,
                    "default": DEFAULT_INLINE_BUDGET_BYTES,
                    "description": "Soft byte budget to stay inline (default 9000; pass 0 to disable).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "list_alert_rules",
        "description": "List configured telemetry alert rules (optional `enabled_only` filter).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "enabled_only": {"type": "boolean", "default": False},
            },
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
        "description": (
            "List recent or unacknowledged alert events with `container` summary (total_count, unread_count, "
            "time_range, has_more) and pagination/time slicing (`limit=12`, `offset`, `last_n`, `rule_id`, `since`, `until`)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "unacknowledged_only": {"type": "boolean", "default": False},
                "run_id": {"type": "string"},
                "rule_id": {"type": "integer"},
                "since": {"type": "string", "description": "ISO-8601 lower bound on triggered_at."},
                "until": {"type": "string", "description": "ISO-8601 upper bound on triggered_at."},
                "last_n": {"type": "integer", "minimum": 1, "maximum": 500, "description": "Alias for limit (most recent N events)."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 12},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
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
    {
        "name": "board_list_topics",
        "description": (
            "List cross-device communication board topics (freely created on first post) with message count, "
            "latest seq/timestamp, participants, and paginated `container` summary."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "search": {"type": "string", "description": "Optional substring filter on topic name."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "inline_budget_bytes": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 500000,
                    "default": DEFAULT_INLINE_BUDGET_BYTES,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "board_post_message",
        "description": (
            "Append a message to any freely defined topic on the cross-device communication board. "
            "Automatically stamps monotonic per-topic `seq`, UTC `created_at`, and authenticated `device_id`/`device_name`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Topic slug (created automatically if new)."},
                "message": {"type": "string", "description": "Message body text (<= 16000 chars)."},
                "reply_to_id": {"type": "integer", "description": "Optional parent message id within the same topic."},
                "metadata": {"type": "object", "description": "Optional JSON metadata object."},
            },
            "required": ["topic", "message"],
            "additionalProperties": False,
        },
    },
    {
        "name": "board_read_messages",
        "description": (
            "Read messages from a cross-device board topic with seq-cursor or offset pagination and `container` "
            "summary stats (total_count, returned_count, min_seq, max_seq, has_more, next_cursor), capped under 9 KB inline."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Topic slug to read."},
                "after_seq": {"type": "integer", "description": "Read messages strictly after this per-topic seq."},
                "before_seq": {"type": "integer", "description": "Read messages strictly before this per-topic seq."},
                "cursor": {"type": "integer", "description": "Cursor seq alias (after_seq when order='asc', before_seq when order='desc')."},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                "order": {"type": "string", "enum": ["asc", "desc"], "description": "Sort by seq ('asc' default when after_seq is set, else 'desc')."},
                "inline_budget_bytes": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 500000,
                    "default": DEFAULT_INLINE_BUDGET_BYTES,
                },
            },
            "required": ["topic"],
            "additionalProperties": False,
        },
    },
]

MCP_RESOURCES: list[dict[str, Any]] = [
    {
        "uri": "agudo://fleet/status",
        "name": "Fleet Status",
        "description": "Compact live operational summary of training runs (status, heartbeat age, SPS, ETA, hardware, unread alerts).",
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
        "description": "Compact Regularized Bradley-Terry 1v1 Elo leaderboard summary.",
        "mimeType": "application/json",
    },
    {
        "uri": "agudo://lineage",
        "name": "Model Lineage DAG",
        "description": "Compact model family tree across SL warmstarts, critic warmups, and RL runs.",
        "mimeType": "application/json",
    },
]


def build_mcp_router(
    db: TelemetryDB,
    cfg: ServerConfig,
    alert_bus: AlertEventBus,
    board_bus: BoardEventBus | None = None,
    sync_bus: SyncEventBus | None = None,
    *,
    sse_keepalive_s: float = SSE_KEEPALIVE_SECONDS,
) -> APIRouter:
    router = APIRouter(tags=["mcp"])
    sessions: dict[str, _McpSession] = {}

    def _mcp_auth(request: Request) -> None:
        request.state.mcp_identity = resolve_mcp_identity(request, cfg, db)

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
            raw = get_fleet_status_data(db, cfg)
            data = _stratify_fleet(raw, detail="summary", limit=8, offset=0)
        elif uri == "agudo://alerts/unread":
            raw = list_alert_events_data(db, unacknowledged_only=True, limit=15, offset=0)
            data = {
                **raw,
                "container": _page_meta(
                    raw["total_count"],
                    len(raw["events"]),
                    0,
                    15,
                    unread_count=raw["unread_count"],
                    time_range=raw["time_range"],
                ),
            }
        elif uri == "agudo://alerts/rules":
            data = list_alert_rules_data(db)
        elif uri == "agudo://benchmarks/1v1":
            raw = get_benchmarks_data(db, mode="1v1")
            data = _stratify_benchmarks(raw, detail="summary", limit=15, offset=0)
        elif uri == "agudo://lineage":
            raw = get_lineage_data(db, cfg, mode="1v1")
            data = _stratify_lineage(raw, compact=True, limit=20, offset=0)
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

    async def _call_tool(
        name: str,
        args: dict[str, Any],
        identity: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        caller = identity or {"device_id": "admin", "device_name": "admin", "is_admin": True}
        try:
            if name == "get_fleet_status":
                raw = await asyncio.to_thread(
                    get_fleet_status_data,
                    db,
                    cfg,
                    include_scratch=bool(args.get("include_scratch", False)),
                    include_archived=bool(args.get("include_archived", False)),
                )
                data = _stratify_fleet(
                    raw,
                    status=args.get("status"),
                    experiment_group=args.get("experiment_group"),
                    search=args.get("search"),
                    detail=str(args.get("detail") or "summary").lower(),
                    limit=int(args.get("limit", 8) or 8),
                    offset=int(args.get("offset", 0) or 0),
                )
                _apply_page_byte_budget(
                    data,
                    "runs",
                    budget_bytes=_resolve_budget(args),
                    total_filtered=data["container"]["total_count"],
                    offset=data["container"]["offset"],
                    limit=data["container"]["limit"],
                )
                return _tool_result(data)

            if name == "inspect_run":
                run_id = str(args.get("run_id") or "").strip()
                if not run_id:
                    return _tool_result({"error": "run_id is required"}, is_error=True)
                include_cfg = bool(args.get("include_config", False))
                max_alerts = max(0, min(100, int(args.get("max_alerts", 10) if args.get("max_alerts") is not None else 10)))
                max_exit = max(0, min(200, int(args.get("max_exit_phases", 20) if args.get("max_exit_phases") is not None else 20)))
                data = await asyncio.to_thread(
                    inspect_run_dossier,
                    db,
                    cfg,
                    run_id,
                    include_config=include_cfg,
                )
                all_alerts = data.get("recent_alerts") or []
                all_exit = data.get("exit_phases") or []
                data["recent_alerts"] = all_alerts[:max_alerts]
                data["exit_phases"] = all_exit[-max_exit:] if max_exit > 0 else []
                data["container"] = {
                    "total_alerts": len(all_alerts),
                    "returned_alerts": len(data["recent_alerts"]),
                    "total_exit_phases": len(all_exit),
                    "returned_exit_phases": len(data["exit_phases"]),
                    "config_included": include_cfg,
                }
                return _tool_result(data)

            if name == "get_metric_series":
                raw_ids = args.get("run_ids")
                if not isinstance(raw_ids, list) or not raw_ids:
                    return _tool_result({"error": "run_ids must be a non-empty list"}, is_error=True)
                metrics_raw = args.get("metrics")
                all_metrics_requested = False
                if isinstance(metrics_raw, list) and metrics_raw:
                    cleaned = [str(m).strip() for m in metrics_raw if str(m).strip()]
                    if "*" in cleaned:
                        all_metrics_requested = True
                        metrics_filter = None
                    else:
                        metrics_filter = cleaned
                else:
                    metrics_filter = list(CORE_METRIC_PRESET)

                if args.get("max_points") is not None:
                    max_pts = max(2, min(1200, int(args["max_points"])))
                else:
                    # Adaptive initial point count scaled by run count and metric breadth
                    per_run_base = 8 if all_metrics_requested else 30
                    max_pts = max(2, per_run_base // max(1, len(raw_ids)))
                last_n = int(args["last_n"]) if args.get("last_n") is not None else None
                start_step = float(args["start_step"]) if args.get("start_step") is not None else None
                end_step = float(args["end_step"]) if args.get("end_step") is not None else None
                include_cfg = bool(args.get("include_config", False))
                include_markers = bool(args.get("include_alert_markers", False))
                include_exit = bool(args.get("include_exit_phases", True))

                data = await asyncio.to_thread(
                    compare_runs_data,
                    db,
                    cfg,
                    [str(r) for r in raw_ids],
                    max_points=max_pts,
                    metrics_filter=metrics_filter,
                    start_step=start_step,
                    end_step=end_step,
                    last_n=last_n,
                )

                run_containers: dict[str, Any] = {}
                for rid, r in data["runs"].items():
                    summ = r.get("summary") or {}
                    lat = summ.get("latest") or {}
                    groups = sorted({k.split("/", 1)[0] for k in lat.keys() if "/" in k})
                    if not all_metrics_requested and metrics_filter is not None and isinstance(lat, dict):
                        keep_lat = set(metrics_filter) | {"iteration", "timesteps", "wall_s"}
                        slim_lat = {k: _compact_num(k, v) for k, v in lat.items() if k in keep_lat and v is not None}
                        r["summary"] = {
                            k: _compact_num(k, v)
                            for k, v in summ.items()
                            if k
                            in (
                                "effective_status",
                                "timesteps",
                                "wall_s",
                                "steady_sps",
                                "eta_seconds",
                                "progress_pct",
                                "heartbeat_age_s",
                            )
                            and v is not None
                        }
                        r["summary"]["latest"] = slim_lat
                        r["rows"] = [_compact_row(row) for row in (r.get("rows") or [])]
                        for drop_k in (
                            "git_sha",
                            "finish_reason",
                            "started_at",
                            "last_heartbeat_at",
                            "finished_at",
                            "parent_policy_hash",
                            "parent_relation",
                            "parent_step",
                            "lineage_step_offset",
                            "lineage_wall_offset",
                        ):
                            if not r.get(drop_k) or drop_k in ("parent_policy_hash", "started_at", "last_heartbeat_at"):
                                r.pop(drop_k, None)
                    else:
                        # Still round IEEE-754 floats on metrics=['*'] rows so 60-key snapshots stay compact
                        r["rows"] = [_compact_row(row) for row in (r.get("rows") or [])]
                        if isinstance(lat, dict):
                            r["summary"]["latest"] = {
                                k: _compact_num(k, v) for k, v in lat.items() if v is not None
                            }
                    if not include_cfg:
                        r.pop("config", None)
                    if not include_markers:
                        r.pop("alert_markers", None)
                    raw_exit = r.get("exit_phases") or []
                    if not include_exit:
                        r.pop("exit_phases", None)
                    elif not all_metrics_requested and raw_exit:
                        # Keep compact last-5 exit/* phase summaries by default (pass metrics=['*'] for all)
                        r["exit_phases"] = [
                            _compact_row(
                                {
                                    k: v
                                    for k, v in row.items()
                                    if k
                                    in (
                                        "iteration",
                                        "timesteps",
                                        "wall_s",
                                        "exit/round",
                                        "exit/accepted",
                                        "exit/h2h_win_rate",
                                        "exit/search_kept_mean_q_gain",
                                        "exit/refine_kl_anchor_end",
                                        "exit/keep_rate",
                                    )
                                }
                            )
                            for row in raw_exit[-5:]
                        ]
                    run_containers[rid] = {
                        "total_rows": r.get("total_rows", 0),
                        "filtered_rows": r.get("filtered_rows", r.get("total_rows", 0)),
                        "returned_rows": r.get("returned_rows", len(r.get("rows", []))),
                        "total_exit_phases": len(raw_exit),
                        "step_range": r.get("step_range"),
                        "wall_range": r.get("wall_range"),
                        "available_metric_groups": groups,
                    }
                cfg_diff_count = len(data.get("config_diff") or [])
                if not include_cfg:
                    data.pop("config_diff", None)
                data["container"] = {
                    "runs": run_containers,
                    "config_diff_count": cfg_diff_count,
                    "config_included": include_cfg,
                    "metrics_mode": "all" if all_metrics_requested else "filtered",
                    "metrics_requested": ["*"] if all_metrics_requested else metrics_filter,
                    "max_points": max_pts,
                    "last_n": last_n,
                    "start_step": start_step,
                    "end_step": end_step,
                    "budget_applied": False,
                }
                _apply_series_byte_budget(data, budget_bytes=_resolve_budget(args))
                return _tool_result(data)

            if name == "update_run_meta":
                run_id = str(args.get("run_id") or "").strip()
                if not run_id:
                    return _tool_result({"error": "run_id is required"}, is_error=True)
                payload = {k: v for k, v in args.items() if k != "run_id" and v is not None}
                data = await asyncio.to_thread(update_run_meta_data, db, run_id, payload)
                if sync_bus is not None:
                    sync_bus.bump("runs", run_id=run_id)
                    sync_bus.bump("lineage", run_id=run_id)
                return _tool_result(data)

            if name == "get_league":
                raw_ids = args.get("run_ids")
                if not isinstance(raw_ids, list) or not raw_ids:
                    return _tool_result({"error": "run_ids must be a non-empty list"}, is_error=True)
                ids = [str(r).strip() for r in raw_ids if str(r).strip()][:6]
                entry_id = str(args.get("entry_id") or "").strip()
                detail = str(args.get("detail") or "summary").lower()
                kind_filter = str(args.get("kind") or "").strip().lower() or None
                limit = max(1, min(200, int(args.get("limit", 15) or 15)))
                offset = max(0, int(args.get("offset", 0) or 0))
                last_n = int(args["last_n"]) if args.get("last_n") is not None else None
                max_hist = max(10, min(500, int(args.get("max_history_points", 40) or 40)))

                def _slice_hist_points(pts: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
                    tot = len(pts)
                    s_range = (
                        [float(pts[0].get("run_timesteps", 0.0)), float(pts[-1].get("run_timesteps", 0.0))]
                        if pts
                        else None
                    )
                    w_range = (
                        [float(pts[0].get("wall_s", 0.0)), float(pts[-1].get("wall_s", 0.0))]
                        if pts
                        else None
                    )
                    sub = pts[-last_n:] if (last_n is not None and last_n > 0 and len(pts) > last_n) else pts
                    idxs = downsample_indices(len(sub), max_hist)
                    sampled = [sub[i] for i in idxs]
                    return sampled, {
                        "total_points": tot,
                        "returned_points": len(sampled),
                        "step_range": s_range,
                        "wall_range": w_range,
                    }

                if len(ids) == 1:
                    data = await asyncio.to_thread(get_run_league_data, db, ids[0])
                    all_entries = data.get("entries", [])
                    counts_by_kind: dict[str, int] = {}
                    for e in all_entries:
                        k = str(e.get("kind") or "unknown")
                        counts_by_kind[k] = counts_by_kind.get(k, 0) + 1
                    filt = (
                        [e for e in all_entries if str(e.get("kind") or "").lower() == kind_filter]
                        if kind_filter
                        else all_entries
                    )
                    page = filt[offset : offset + limit]
                    if detail != "full":
                        page = [
                            {
                                k: (
                                    round(float(v), 3)
                                    if k in ("ema_winrate", "pfsp_weight") and isinstance(v, (int, float))
                                    else v
                                )
                                for k, v in e.items()
                                if k not in ("opponent_policy_hash", "recorded_at", "wall_s") and v is not None
                            }
                            for e in page
                        ]
                    data["entries"] = page
                    data["container"] = _page_meta(
                        len(filt),
                        len(page),
                        offset,
                        limit,
                        total_entries=len(all_entries),
                        counts_by_kind=counts_by_kind,
                        pfsp=data.get("pfsp"),
                    )
                    if entry_id:
                        hist = await asyncio.to_thread(get_run_league_history_data, db, ids[0], entry_id)
                        sampled_pts, h_meta = _slice_hist_points(hist.get("points", []))
                        hist["points"] = sampled_pts
                        hist["container"] = h_meta
                        data["history"] = hist
                    _apply_page_byte_budget(
                        data,
                        "entries",
                        budget_bytes=_resolve_budget(args),
                        total_filtered=data["container"]["total_count"],
                        offset=data["container"]["offset"],
                        limit=data["container"]["limit"],
                    )
                else:
                    data = await asyncio.to_thread(get_league_compare_data, db, ids)
                    all_opps = data.get("opponents", [])
                    counts_by_kind = {}
                    for o in all_opps:
                        k = str(o.get("kind") or "unknown")
                        counts_by_kind[k] = counts_by_kind.get(k, 0) + 1
                    filt_opps = (
                        [o for o in all_opps if str(o.get("kind") or "").lower() == kind_filter]
                        if kind_filter
                        else all_opps
                    )
                    page_opps = filt_opps[offset : offset + limit]
                    if detail != "full":
                        slim_opps: list[dict[str, Any]] = []
                        for o in page_opps:
                            by_run_slim: dict[str, Any] = {}
                            for rid, cell in (o.get("by_run") or {}).items():
                                by_run_slim[rid] = {
                                    k: (
                                        round(float(v), 3)
                                        if k in ("ema_winrate", "pfsp_weight") and isinstance(v, (int, float))
                                        else v
                                    )
                                    for k, v in cell.items()
                                    if k in ("ema_winrate", "pfsp_weight", "games", "goal_diff", "status")
                                    and v is not None
                                }
                            slim_o: dict[str, Any] = {
                                "entry_id": o["entry_id"],
                                "kind": o["kind"],
                                "shared_count": o.get("shared_count", 0),
                                "total_games": o.get("total_games", 0),
                                "by_run": by_run_slim,
                            }
                            if o.get("mean_winrate") is not None:
                                slim_o["mean_winrate"] = round(float(o["mean_winrate"]), 3)
                            slim_opps.append(slim_o)
                        page_opps = slim_opps
                    data["opponents"] = page_opps
                    if detail != "full":
                        # Avoid duplicating full per-run entries inside `runs` when `opponents` matrix already carries them
                        data["runs"] = {
                            rid: {
                                "run_id": r["run_id"],
                                "display_name": r.get("display_name"),
                                "latest_iteration": r.get("latest_iteration"),
                                "snapshot_count": r.get("snapshot_count"),
                                "pfsp": r.get("pfsp"),
                                "summary": r.get("summary"),
                            }
                            for rid, r in data.get("runs", {}).items()
                        }
                    data["container"] = _page_meta(
                        len(filt_opps),
                        len(page_opps),
                        offset,
                        limit,
                        total_opponents=len(all_opps),
                        shared_opponents=sum(1 for o in all_opps if o.get("shared_count", 0) >= 2),
                        counts_by_kind=counts_by_kind,
                        detail=detail,
                    )
                    if entry_id:
                        hist = await asyncio.to_thread(get_league_history_compare_data, db, ids, entry_id)
                        h_meta_by_run: dict[str, Any] = {}
                        for rid, pts in list(hist.get("series", {}).items()):
                            sampled_pts, hm = _slice_hist_points(pts)
                            hist["series"][rid] = sampled_pts
                            h_meta_by_run[rid] = hm
                        hist["container"] = h_meta_by_run
                        data["history"] = hist
                    _apply_page_byte_budget(
                        data,
                        "opponents",
                        budget_bytes=_resolve_budget(args),
                        total_filtered=data["container"]["total_count"],
                        offset=data["container"]["offset"],
                        limit=data["container"]["limit"],
                    )
                return _tool_result(data)

            if name == "get_benchmarks":
                mode = str(args.get("mode") or "1v1")
                suite_id = str(args["suite_id"]).strip() if args.get("suite_id") else None
                raw_ids = args.get("run_ids")
                rids = [str(r) for r in raw_ids] if isinstance(raw_ids, list) else None
                raw = await asyncio.to_thread(
                    get_benchmarks_data,
                    db,
                    mode=mode,
                    suite_id=suite_id,
                    run_ids=rids,
                )
                data = _stratify_benchmarks(
                    raw,
                    detail=str(args.get("detail") or "summary").lower(),
                    include_h2h=bool(args.get("include_h2h", False)),
                    include_diag=bool(args.get("include_diag", False)),
                    include_diag_probes=bool(args.get("include_diag_probes", False)),
                    exclude_anchors=bool(args.get("exclude_anchors", False)),
                    limit=int(args.get("limit", 15) or 15),
                    offset=int(args.get("offset", 0) or 0),
                )
                return _tool_result(data)

            if name == "get_lineage":
                raw = await asyncio.to_thread(
                    get_lineage_data,
                    db,
                    cfg,
                    include_scratch=bool(args.get("include_scratch", False)),
                    mode=str(args.get("mode") or "1v1"),
                )
                data = _stratify_lineage(
                    raw,
                    root_id=args.get("root_id"),
                    ancestor_of=args.get("ancestor_of"),
                    experiment_group=args.get("experiment_group"),
                    max_depth=int(args["max_depth"]) if args.get("max_depth") is not None else None,
                    active_only=bool(args.get("active_only", False)),
                    compact=bool(args.get("compact", True)),
                    limit=int(args.get("limit", 18) or 18),
                    offset=int(args.get("offset", 0) or 0),
                )
                budget = _resolve_budget(args)
                if budget > 0 and _json_len(data) > budget:
                    _apply_page_byte_budget(
                        data,
                        "nodes",
                        budget_bytes=budget,
                        total_filtered=data["container"]["total_count"],
                        offset=data["container"]["offset"],
                        limit=data["container"]["limit"],
                    )
                    kept_ids = {n["id"] for n in data["nodes"]}
                    data["edges"] = [
                        e for e in data["edges"] if e["source"] in kept_ids and e["target"] in kept_ids
                    ]
                    data["container"]["returned_edges"] = len(data["edges"])
                return _tool_result(data)

            if name == "list_alert_rules":
                data = await asyncio.to_thread(list_alert_rules_data, db)
                all_rules = data.get("rules", [])
                enabled_only = bool(args.get("enabled_only", False))
                rules_out = [r for r in all_rules if r.get("enabled")] if enabled_only else all_rules
                data["rules"] = rules_out
                data["container"] = {
                    "total_count": len(all_rules),
                    "enabled_count": sum(1 for r in all_rules if r.get("enabled")),
                    "returned_count": len(rules_out),
                }
                return _tool_result(data)

            if name == "upsert_alert_rule":
                rule_id = args.get("rule_id")
                payload = {k: v for k, v in args.items() if k != "rule_id" and v is not None}
                if rule_id is not None:
                    data = await asyncio.to_thread(update_alert_rule_data, db, int(rule_id), payload)
                else:
                    data = await asyncio.to_thread(create_alert_rule_data, db, payload)
                if sync_bus is not None:
                    sync_bus.bump("alerts")
                return _tool_result(data)

            if name == "delete_alert_rule":
                if args.get("rule_id") is None:
                    return _tool_result({"error": "rule_id is required"}, is_error=True)
                data = await asyncio.to_thread(delete_alert_rule_data, db, int(args["rule_id"]))
                if sync_bus is not None:
                    sync_bus.bump("alerts")
                return _tool_result(data)

            if name == "list_alert_events":
                eff_limit = int(
                    args["last_n"]
                    if args.get("last_n") is not None
                    else (args.get("limit", 12) or 12)
                )
                eff_limit = max(1, min(500, eff_limit))
                eff_offset = max(0, int(args.get("offset", 0) or 0))
                raw = await asyncio.to_thread(
                    list_alert_events_data,
                    db,
                    unacknowledged_only=bool(args.get("unacknowledged_only", False)),
                    run_id=str(args["run_id"]).strip() if args.get("run_id") else None,
                    rule_id=int(args["rule_id"]) if args.get("rule_id") is not None else None,
                    since=str(args["since"]).strip() if args.get("since") else None,
                    until=str(args["until"]).strip() if args.get("until") else None,
                    limit=eff_limit,
                    offset=eff_offset,
                )
                raw["container"] = _page_meta(
                    raw["total_count"],
                    len(raw["events"]),
                    eff_offset,
                    eff_limit,
                    unread_count=raw["unread_count"],
                    time_range=raw["time_range"],
                )
                return _tool_result(raw)

            if name == "ack_alerts":
                if bool(args.get("ack_all", False)):
                    data = await asyncio.to_thread(ack_all_alerts_data, db)
                elif args.get("event_id") is not None:
                    data = await asyncio.to_thread(ack_alert_event_data, db, int(args["event_id"]))
                else:
                    return _tool_result(
                        {"error": "Provide either event_id or ack_all=true"}, is_error=True
                    )
                if sync_bus is not None:
                    sync_bus.bump("alerts")
                    sync_bus.bump("runs")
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

            if name == "board_list_topics":
                data = await asyncio.to_thread(
                    list_board_topics_data,
                    db,
                    search=args.get("search"),
                    limit=int(args.get("limit", 20) or 20),
                    offset=int(args.get("offset", 0) or 0),
                )
                data["viewer"] = {"device_id": caller["device_id"], "device_name": caller["device_name"]}
                _apply_page_byte_budget(
                    data,
                    "topics",
                    budget_bytes=_resolve_budget(args),
                    total_filtered=data["container"]["total_count"],
                    offset=data["container"]["offset"],
                    limit=data["container"]["limit"],
                )
                return _tool_result(data)

            if name == "board_post_message":
                data = await asyncio.to_thread(
                    post_board_message_data,
                    db,
                    topic=str(args.get("topic") or ""),
                    message=str(args.get("message") or ""),
                    device_id=str(caller["device_id"]),
                    device_name=str(caller["device_name"]),
                    reply_to_id=int(args["reply_to_id"]) if args.get("reply_to_id") is not None else None,
                    metadata=args.get("metadata"),
                    on_message=board_bus.publish if board_bus is not None else None,
                )
                if sync_bus is not None:
                    sync_bus.bump("board", topic=data["message"]["topic"])
                return _tool_result(data)

            if name == "board_read_messages":
                data = await asyncio.to_thread(
                    read_board_messages_data,
                    db,
                    topic=str(args.get("topic") or ""),
                    after_seq=int(args["after_seq"]) if args.get("after_seq") is not None else None,
                    before_seq=int(args["before_seq"]) if args.get("before_seq") is not None else None,
                    cursor=int(args["cursor"]) if args.get("cursor") is not None else None,
                    offset=int(args.get("offset", 0) or 0),
                    limit=int(args.get("limit", 20) or 20),
                    order=args.get("order"),
                )
                data["viewer"] = {"device_id": caller["device_id"], "device_name": caller["device_name"]}
                budget = _resolve_budget(args)
                if budget > 0 and _json_len(data) > budget:
                    cont = data["container"]
                    _apply_page_byte_budget(
                        data,
                        "messages",
                        budget_bytes=budget,
                        total_filtered=cont["filtered_count"],
                        offset=cont["offset"],
                        limit=cont["limit"],
                    )
                    msgs = data["messages"]
                    seqs = [m["seq"] for m in msgs]
                    cont["min_seq"] = min(seqs) if seqs else None
                    cont["max_seq"] = max(seqs) if seqs else None
                    cont["next_cursor"] = msgs[-1]["seq"] if (cont["has_more"] and msgs) else None
                return _tool_result(data)

            return _tool_result({"error": f"Unknown tool: {name}"}, is_error=True)
        except HTTPException as exc:
            return _tool_result({"error": exc.detail, "status_code": exc.status_code}, is_error=True)
        except Exception as exc:
            return _tool_result({"error": str(exc)}, is_error=True)

    async def _handle_rpc(
        msg: dict[str, Any],
        session_header: str | None,
        identity: dict[str, Any] | None = None,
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
                            "version": "2.1.0",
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
            result = await _call_tool(tname, targs, identity)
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
        identity = getattr(request.state, "mcp_identity", None)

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
                resp, sid = await _handle_rpc(item, out_sid, identity)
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

        resp, out_sid = await _handle_rpc(body, session_header, identity)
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
