"""UI read/CRUD API routes for Agudo Telemetry Dashboard v2."""
from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse

from dashboard.backend.alerts import send_webhook_sync
from dashboard.backend.auth import (
    check_ui_passphrase,
    clear_session_cookie,
    is_ui_authenticated,
    resolve_board_identity,
    set_session_cookie,
    verify_ui_request,
)
from dashboard.backend.config import ServerConfig
from dashboard.backend.db import TelemetryDB, utc_now_iso
from dashboard.backend.elo import DEFAULT_ELO_ANCHOR_NAME
from dashboard.backend.event_bus import BoardEventBus
from dashboard.backend.service import (
    ack_alert_event_data,
    ack_all_alerts_data,
    compare_runs_data,
    create_alert_rule_data,
    delete_alert_rule_data,
    get_benchmarks_data,
    get_league_compare_data,
    get_league_history_compare_data,
    get_lineage_data,
    get_run_league_data,
    get_run_league_history_data,
    list_alert_events_data,
    list_alert_rules_data,
    list_board_topics_data,
    list_device_keys_data,
    list_runs_data,
    post_board_message_data,
    provision_device_key_data,
    read_all_board_messages_data,
    read_board_messages_data,
    revoke_device_key_data,
    update_alert_rule_data,
    update_run_meta_data,
)


def build_ui_router(
    db: TelemetryDB,
    cfg: ServerConfig,
    board_bus: BoardEventBus | None = None,
    *,
    sse_keepalive_s: float = 25.0,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1", tags=["ui"])
    bus = board_bus or BoardEventBus()

    def _ui_auth(request: Request) -> None:
        verify_ui_request(request, cfg)

    # --- Auth ---
    @router.get("/auth/status")
    def auth_status(request: Request) -> dict[str, Any]:
        return {
            "ui_auth_enabled": cfg.ui_auth_enabled,
            "ingest_auth_enabled": cfg.ingest_auth_enabled,
            "mcp_auth_enabled": cfg.mcp_auth_enabled,
            "authenticated": is_ui_authenticated(request, cfg),
        }

    @router.post("/auth/login")
    def auth_login(payload: dict[str, Any], request: Request, response: Response) -> dict[str, Any]:
        passphrase = str(payload.get("passphrase") or "")
        if not check_ui_passphrase(passphrase, cfg):
            raise HTTPException(status_code=401, detail="Invalid passphrase")
        is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
        set_session_cookie(response, cfg, secure=is_https)
        return {"ok": True, "authenticated": True}

    @router.post("/auth/logout")
    def auth_logout(response: Response) -> dict[str, Any]:
        clear_session_cookie(response)
        return {"ok": True}

    # --- Health ---
    @router.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "app": "Agudo",
            "version": "2.0",
            "counts": db.table_counts(),
        }

    # --- Runs ---
    @router.get("/runs", dependencies=[Depends(_ui_auth)])
    def list_runs(
        include_scratch: bool = Query(default=False),
        include_archived: bool = Query(default=False),
    ) -> dict[str, Any]:
        return list_runs_data(
            db,
            cfg,
            include_scratch=include_scratch,
            include_archived=include_archived,
        )

    @router.patch("/runs/{run_id}", dependencies=[Depends(_ui_auth)])
    def update_run_meta(run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return update_run_meta_data(db, run_id, payload)

    @router.get("/runs/compare", dependencies=[Depends(_ui_auth)])
    def compare_runs(
        run_ids: str = Query(..., description="Comma-separated run IDs (1 to 6)"),
        max_points: int = Query(default=1000, ge=50, le=10000),
    ) -> dict[str, Any]:
        return compare_runs_data(db, cfg, run_ids.split(","), max_points=max_points)

    # --- League ---
    @router.get("/runs/{run_id}/league", dependencies=[Depends(_ui_auth)])
    def get_run_league(run_id: str) -> dict[str, Any]:
        return get_run_league_data(db, run_id)

    @router.get("/runs/{run_id}/league/history", dependencies=[Depends(_ui_auth)])
    def get_run_league_history(
        run_id: str,
        entry_id: str = Query(...),
    ) -> dict[str, Any]:
        return get_run_league_history_data(db, run_id, entry_id)

    @router.get("/league/compare", dependencies=[Depends(_ui_auth)])
    def compare_league(
        run_ids: str = Query(..., description="Comma-separated run IDs (1 to 6)"),
    ) -> dict[str, Any]:
        return get_league_compare_data(db, run_ids.split(","))

    @router.get("/league/history/compare", dependencies=[Depends(_ui_auth)])
    def compare_league_history(
        run_ids: str = Query(..., description="Comma-separated run IDs (1 to 6)"),
        entry_id: str = Query(...),
    ) -> dict[str, Any]:
        return get_league_history_compare_data(db, run_ids.split(","), entry_id)

    # --- Lineage Family Tree ---
    @router.get("/lineage", dependencies=[Depends(_ui_auth)])
    def get_lineage(
        include_scratch: bool = Query(default=False),
        mode: str = Query(default="1v1"),
    ) -> dict[str, Any]:
        return get_lineage_data(db, cfg, include_scratch=include_scratch, mode=mode)

    # --- Benchmarks & Unified Leaderboard ---
    @router.get("/benchmarks", dependencies=[Depends(_ui_auth)])
    def get_benchmarks(
        mode: str = Query(default="1v1"),
        suite_id: str | None = Query(default=None),
        run_ids: str | None = Query(default=None),
        policy_hashes: str | None = Query(default=None),
    ) -> dict[str, Any]:
        return get_benchmarks_data(
            db,
            mode=mode,
            suite_id=suite_id,
            run_ids=run_ids.split(",") if run_ids else None,
            policy_hashes=policy_hashes.split(",") if policy_hashes else None,
        )

    # --- Alerts ---
    @router.get("/alerts/rules", dependencies=[Depends(_ui_auth)])
    def list_alert_rules() -> dict[str, Any]:
        return list_alert_rules_data(db)

    @router.post("/alerts/rules", dependencies=[Depends(_ui_auth)])
    def create_alert_rule(payload: dict[str, Any]) -> dict[str, Any]:
        return create_alert_rule_data(db, payload)

    @router.put("/alerts/rules/{rule_id}", dependencies=[Depends(_ui_auth)])
    def update_alert_rule(rule_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        return update_alert_rule_data(db, rule_id, payload)

    @router.delete("/alerts/rules/{rule_id}", dependencies=[Depends(_ui_auth)])
    def delete_alert_rule(rule_id: int) -> dict[str, Any]:
        return delete_alert_rule_data(db, rule_id)

    @router.get("/alerts/events", dependencies=[Depends(_ui_auth)])
    def list_alert_events(
        unacknowledged_only: bool = Query(default=False),
        run_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        return list_alert_events_data(
            db,
            unacknowledged_only=unacknowledged_only,
            run_id=run_id,
            limit=limit,
        )

    @router.post("/alerts/events/{event_id}/ack", dependencies=[Depends(_ui_auth)])
    def ack_alert_event(event_id: int) -> dict[str, Any]:
        return ack_alert_event_data(db, event_id)

    @router.post("/alerts/events/ack-all", dependencies=[Depends(_ui_auth)])
    def ack_all_alert_events() -> dict[str, Any]:
        return ack_all_alerts_data(db)

    @router.post("/alerts/test-webhook", dependencies=[Depends(_ui_auth)])
    def test_webhook(payload: dict[str, Any]) -> dict[str, Any]:
        url = str(payload.get("webhook_url") or "").strip() or db.get_setting(
            "default_webhook_url", cfg.default_webhook_url
        )
        return send_webhook_sync(
            url,
            title="Agudo Alert Test",
            message="Test notification from Agudo Telemetry Dashboard v2.",
            payload={"test": True, "timestamp": utc_now_iso()},
        )

    # --- Settings & Backup ---
    @router.get("/settings", dependencies=[Depends(_ui_auth)])
    def get_settings() -> dict[str, Any]:
        return {
            "ingest_auth_enabled": cfg.ingest_auth_enabled,
            "ui_auth_enabled": cfg.ui_auth_enabled,
            "mcp_auth_enabled": cfg.mcp_auth_enabled,
            "stale_seconds": cfg.stale_seconds,
            "default_webhook_url": db.get_setting("default_webhook_url", cfg.default_webhook_url),
            "elo_anchor_name": db.get_setting("elo_anchor_name", DEFAULT_ELO_ANCHOR_NAME),
            "db_path": str(db.db_path),
            "counts": db.table_counts(),
        }

    @router.post("/settings", dependencies=[Depends(_ui_auth)])
    def save_settings(payload: dict[str, Any]) -> dict[str, Any]:
        if "default_webhook_url" in payload:
            db.set_setting("default_webhook_url", str(payload["default_webhook_url"] or "").strip())
        if "elo_anchor_name" in payload:
            val = str(payload["elo_anchor_name"] or "").strip() or DEFAULT_ELO_ANCHOR_NAME
            db.set_setting("elo_anchor_name", val)
        return get_settings()

    @router.get("/backup", dependencies=[Depends(_ui_auth)])
    def ui_backup(background_tasks: BackgroundTasks) -> FileResponse:
        snap = db.create_online_backup()
        background_tasks.add_task(lambda p=snap: os.unlink(p) if p.exists() else None)
        return FileResponse(
            str(snap),
            media_type="application/x-sqlite3",
            filename="agudo_telemetry_backup.sqlite",
        )

    # --- Device Key Provisioning (Dashboard Admin / UI Auth Only) ---
    @router.get("/devices", dependencies=[Depends(_ui_auth)])
    def list_devices(include_revoked: bool = Query(default=True)) -> dict[str, Any]:
        return list_device_keys_data(db, include_revoked=include_revoked)

    @router.post("/devices", dependencies=[Depends(_ui_auth)])
    def provision_device(payload: dict[str, Any]) -> dict[str, Any]:
        return provision_device_key_data(db, str(payload.get("device_name") or ""))

    @router.post("/devices/{device_id}/revoke", dependencies=[Depends(_ui_auth)])
    def revoke_device(device_id: str) -> dict[str, Any]:
        return revoke_device_key_data(db, device_id)

    # --- Cross-Device Topic Message Board (Device Key OR Dashboard Admin/MCP Auth) ---
    @router.get("/board/topics")
    def board_list_topics(
        request: Request,
        search: str | None = Query(default=None),
        limit: int = Query(default=25, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        ident = resolve_board_identity(request, cfg, db)
        data = list_board_topics_data(db, search=search, limit=limit, offset=offset)
        data["viewer"] = {"device_id": ident["device_id"], "device_name": ident["device_name"]}
        return data

    @router.post("/board/messages")
    def board_post_message(payload: dict[str, Any], request: Request) -> dict[str, Any]:
        ident = resolve_board_identity(request, cfg, db)
        return post_board_message_data(
            db,
            topic=str(payload.get("topic") or ""),
            message=str(payload.get("message") or ""),
            device_id=ident["device_id"],
            device_name=ident["device_name"],
            reply_to_id=payload.get("reply_to_id"),
            metadata=payload.get("metadata"),
            on_message=bus.publish,
        )

    @router.get("/board/stream")
    async def board_stream(
        request: Request,
        topics: str | None = Query(default=None),
        after_id: int | None = Query(default=None, ge=0),
    ) -> StreamingResponse:
        """Real-time SSE stream of cross-device board messages with replay & topic filter."""
        ident = resolve_board_identity(request, cfg, db)

        # Parse optional comma-separated topic filter (empty or '*' subscribes to all topics)
        topic_filter: set[str] | None = None
        if topics is not None and topics.strip():
            raw_topics = [t.strip().lower().lstrip("#") for t in topics.split(",") if t.strip()]
            if raw_topics and "*" not in raw_topics:
                topic_filter = set(raw_topics)

        # Resolve cursor from Last-Event-ID header and/or after_id query param
        cursor_id: int | None = after_id
        raw_last_id = request.headers.get("last-event-id", "").strip()
        if raw_last_id.isdigit():
            hdr_id = int(raw_last_id)
            cursor_id = max(cursor_id, hdr_id) if cursor_id is not None else hdr_id

        # Subscribe BEFORE DB catch-up so zero events are missed in the gap
        sub_id = f"board:{ident['device_id']}:{uuid.uuid4().hex[:8]}"
        q, bus_missed = bus.subscribe(sub_id, last_event_id=cursor_id)

        catchup_events: list[dict[str, Any]] = []
        if cursor_id is not None:
            oldest_buf_id = bus.oldest_replay_id()
            if oldest_buf_id is None or cursor_id < oldest_buf_id:
                def _load_db_catchup(start_id: int) -> list[dict[str, Any]]:
                    out: list[dict[str, Any]] = []
                    cur_after = start_id
                    for _ in range(5):
                        page = read_all_board_messages_data(
                            db,
                            after_id=cur_after,
                            limit=100,
                            order="asc",
                        )
                        msgs = page.get("messages") or []
                        if not msgs:
                            break
                        out.extend(msgs)
                        cur_after = int(msgs[-1]["id"])
                        if len(msgs) < 100:
                            break
                    return out

                db_missed = await asyncio.to_thread(_load_db_catchup, cursor_id)
                merged_by_id: dict[int, dict[str, Any]] = {}
                for ev in db_missed:
                    eid = int(ev.get("id", 0) or 0)
                    if eid > cursor_id:
                        merged_by_id[eid] = ev
                for ev in bus_missed:
                    eid = int(ev.get("id", 0) or 0)
                    if eid > cursor_id:
                        merged_by_id[eid] = ev
                catchup_events = [merged_by_id[k] for k in sorted(merged_by_id)]
            else:
                catchup_events = bus_missed

        def _matches_topic(ev: dict[str, Any]) -> bool:
            if topic_filter is None:
                return True
            return str(ev.get("topic") or "").lower() in topic_filter

        def _format_sse_frame(ev: dict[str, Any]) -> str:
            eid = int(ev.get("id", 0) or 0)
            data_str = json.dumps(ev, ensure_ascii=False, separators=(",", ":"))
            return f"id: {eid}\nevent: message\ndata: {data_str}\n\n"

        async def _event_gen() -> AsyncIterator[str]:
            sent_max_id = cursor_id if cursor_id is not None else 0
            try:
                yield f": connected device={ident['device_name']}\n\n"
                for ev in catchup_events:
                    eid = int(ev.get("id", 0) or 0)
                    if eid <= sent_max_id:
                        continue
                    sent_max_id = eid
                    if _matches_topic(ev):
                        yield _format_sse_frame(ev)
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        ev = await asyncio.wait_for(q.get(), timeout=sse_keepalive_s)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    eid = int(ev.get("id", 0) or 0)
                    if eid and eid <= sent_max_id:
                        continue
                    if eid:
                        sent_max_id = eid
                    if _matches_topic(ev):
                        yield _format_sse_frame(ev)
            finally:
                bus.unsubscribe(sub_id)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @router.get("/board/messages/all")
    def board_read_all_messages(
        request: Request,
        after_id: int | None = Query(default=None),
        before_id: int | None = Query(default=None),
        limit: int = Query(default=25, ge=1, le=100),
        order: str | None = Query(default=None),
    ) -> dict[str, Any]:
        ident = resolve_board_identity(request, cfg, db)
        data = read_all_board_messages_data(
            db,
            after_id=after_id,
            before_id=before_id,
            limit=limit,
            order=order,
        )
        data["viewer"] = {"device_id": ident["device_id"], "device_name": ident["device_name"]}
        return data

    @router.get("/board/messages")
    def board_read_messages(
        request: Request,
        topic: str = Query(...),
        after_seq: int | None = Query(default=None),
        before_seq: int | None = Query(default=None),
        cursor: int | None = Query(default=None),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=20, ge=1, le=100),
        order: str | None = Query(default=None),
    ) -> dict[str, Any]:
        ident = resolve_board_identity(request, cfg, db)
        if topic.strip() == "*":
            data = read_all_board_messages_data(
                db,
                after_id=after_seq,
                before_id=before_seq,
                limit=limit,
                order=order,
            )
        else:
            data = read_board_messages_data(
                db,
                topic=topic,
                after_seq=after_seq,
                before_seq=before_seq,
                cursor=cursor,
                offset=offset,
                limit=limit,
                order=order,
                include_reply_preview=True,
            )
        data["viewer"] = {"device_id": ident["device_id"], "device_name": ident["device_name"]}
        return data

    return router
