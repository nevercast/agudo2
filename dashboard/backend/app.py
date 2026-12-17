"""FastAPI application entrypoint for Agudo Telemetry Dashboard v2."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from dashboard.backend.alerts import ensure_default_lifecycle_rules, evaluate_run_state_alerts
from dashboard.backend.config import REPO_ROOT, ServerConfig, load_server_config
from dashboard.backend.db import TelemetryDB
from dashboard.backend.event_bus import AlertEventBus, BoardEventBus, SyncEventBus
from dashboard.backend.routes_ingest import build_ingest_router
from dashboard.backend.routes_mcp import build_mcp_router
from dashboard.backend.routes_ui import build_ui_router

DEFAULT_DIST_DIR = REPO_ROOT / "dashboard" / "frontend" / "dist"
CHANNEL_SKILL_PATH = Path(__file__).resolve().parent / "channel_skill.md"


def _resolve_public_base_url(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme or "https"
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    if host:
        return f"{proto}://{host}".rstrip("/")
    return str(request.base_url).rstrip("/")


def render_channel_skill_md(base_url: str) -> str:
    raw = CHANNEL_SKILL_PATH.read_text(encoding="utf-8")
    return raw.replace("{{BASE_URL}}", base_url.rstrip("/"))


def create_app(
    *,
    config: ServerConfig | None = None,
    db: TelemetryDB | None = None,
    dist_dir: Path | None = None,
    seed_default_rules: bool = True,
    start_monitor: bool = True,
    monitor_interval_s: float = 15.0,
) -> FastAPI:
    cfg = config or load_server_config()
    database = db or TelemetryDB(cfg.db_path)
    static_root = dist_dir or DEFAULT_DIST_DIR
    alert_bus = AlertEventBus()
    board_bus = BoardEventBus()
    sync_bus = SyncEventBus()

    if seed_default_rules:
        ensure_default_lifecycle_rules(database)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> Any:
        loop = asyncio.get_running_loop()
        alert_bus.bind_loop(loop)
        board_bus.bind_loop(loop)
        sync_bus.bind_loop(loop)
        task: asyncio.Task[None] | None = None
        if start_monitor:
            interval = max(1.0, float(monitor_interval_s))

            def _on_watchdog_alert(ev: dict[str, Any]) -> None:
                alert_bus.publish(ev)
                sync_bus.bump("alerts", run_id=ev.get("run_id"))
                sync_bus.bump("runs", run_id=ev.get("run_id"))

            async def _watchdog() -> None:
                while True:
                    await asyncio.sleep(interval)
                    try:
                        await asyncio.to_thread(
                            evaluate_run_state_alerts,
                            database,
                            cfg.stale_seconds,
                            cfg.default_webhook_url,
                            on_event=_on_watchdog_alert,
                        )
                    except Exception:
                        pass

            task = asyncio.create_task(_watchdog(), name="agudo-run-state-watchdog")
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            database.close()

    app = FastAPI(
        title="Agudo Telemetry Dashboard v2",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )

    # Compress large JSON/asset payloads (10x smaller compareRuns on mobile) while bypassing SSE streams
    class _SelectiveGZipMiddleware:
        def __init__(self, asgi_app: Any, minimum_size: int = 1024, compresslevel: int = 4) -> None:
            self.raw_app = asgi_app
            self.gzip_app = GZipMiddleware(asgi_app, minimum_size=minimum_size, compresslevel=compresslevel)

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            path = str(scope.get("path", ""))
            if (
                scope.get("type") == "http"
                and not path.startswith("/mcp")
                and path not in {"/api/v1/board/stream", "/api/v1/sync/stream"}
            ):
                await self.gzip_app(scope, receive, send)
                return
            await self.raw_app(scope, receive, send)

    app.add_middleware(_SelectiveGZipMiddleware, minimum_size=1024)
    app.state.config = cfg
    app.state.db = database
    app.state.alert_bus = alert_bus
    app.state.board_bus = board_bus
    app.state.sync_bus = sync_bus

    @app.middleware("http")
    async def _no_store_api(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        if request.url.path.startswith("/api/") and "cache-control" not in response.headers:
            response.headers["Cache-Control"] = "no-store"
        return response

    app.include_router(build_ingest_router(database, cfg, alert_bus=alert_bus, sync_bus=sync_bus))
    app.include_router(build_ui_router(database, cfg, board_bus=board_bus, sync_bus=sync_bus))
    app.include_router(build_mcp_router(database, cfg, alert_bus, board_bus=board_bus, sync_bus=sync_bus))

    # Public, zero-secret machine onboarding SKILL.md (intentionally unauthenticated for fresh PCs)
    @app.get("/SKILL.md", include_in_schema=False)
    @app.get("/channel/SKILL.md", include_in_schema=False)
    @app.get("/api/v1/board/skill.md", include_in_schema=False)
    def serve_channel_skill_md(request: Request) -> PlainTextResponse:
        content = render_channel_skill_md(_resolve_public_base_url(request))
        return PlainTextResponse(
            content,
            media_type="text/markdown; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        if request.url.path.startswith("/api/") or request.url.path.startswith("/mcp"):
            return JSONResponse(status_code=500, content={"detail": str(exc)})
        raise exc

    if static_root.is_dir():
        assets_dir = static_root / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> Any:
            if full_path.startswith("api/") or full_path == "mcp" or full_path.startswith("mcp/"):
                raise HTTPException(status_code=404, detail="Not found")
            candidate = (static_root / full_path).resolve()
            root_res = static_root.resolve()
            if (
                full_path
                and candidate.is_file()
                and (candidate == root_res or root_res in candidate.parents)
            ):
                return FileResponse(str(candidate))
            index_file = static_root / "index.html"
            if index_file.is_file():
                return FileResponse(
                    str(index_file),
                    headers={
                        "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                        "Pragma": "no-cache",
                        "Expires": "0",
                    },
                )
            raise HTTPException(status_code=404, detail="Frontend build missing.")

    return app


app = create_app()
