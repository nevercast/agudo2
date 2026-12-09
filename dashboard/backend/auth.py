"""Authentication helpers: Bearer ingest token + optional signed HttpOnly UI cookie."""
from __future__ import annotations

import hashlib
import hmac
import time
from typing import Any

from fastapi import HTTPException, Request, Response

from dashboard.backend.config import ServerConfig

SESSION_COOKIE_NAME = "agudo_session"
SESSION_TTL_SECONDS = 30 * 24 * 3600  # 30 days


def _sign_session(secret: str, issued_at: int) -> str:
    payload = f"agudo-ui:{issued_at}"
    sig = hmac.new(
        secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return f"{issued_at}.{sig}"


def verify_session_cookie(cookie_value: str | None, secret: str) -> bool:
    if not cookie_value or "." not in cookie_value:
        return False
    ts_str, sig = cookie_value.split(".", 1)
    try:
        issued_at = int(ts_str)
    except ValueError:
        return False
    now = int(time.time())
    if issued_at > now + 60 or (now - issued_at) > SESSION_TTL_SECONDS:
        return False
    expected = _sign_session(secret, issued_at).split(".", 1)[1]
    return hmac.compare_digest(sig, expected)


def set_session_cookie(response: Response, cfg: ServerConfig, secure: bool = False) -> None:
    token = _sign_session(cfg.cookie_secret, int(time.time()))
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=secure,
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")


def _extract_bearer(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def verify_ingest_request(request: Request, cfg: ServerConfig) -> None:
    if not cfg.ingest_auth_enabled:
        return
    token = _extract_bearer(request)
    if not token or not hmac.compare_digest(token, cfg.ingest_token):
        raise HTTPException(status_code=401, detail="Invalid or missing ingest bearer token")


def is_ui_authenticated(request: Request, cfg: ServerConfig) -> bool:
    if not cfg.ui_auth_enabled:
        return True
    cookie = request.cookies.get(SESSION_COOKIE_NAME)
    if verify_session_cookie(cookie, cfg.cookie_secret):
        return True
    bearer = _extract_bearer(request)
    if bearer and hmac.compare_digest(bearer, cfg.ui_token):
        return True
    if cfg.ingest_auth_enabled and bearer and hmac.compare_digest(bearer, cfg.ingest_token):
        return True
    return False


def verify_ui_request(request: Request, cfg: ServerConfig) -> None:
    if not is_ui_authenticated(request, cfg):
        raise HTTPException(status_code=401, detail="Authentication required")


def check_ui_passphrase(passphrase: str, cfg: ServerConfig) -> bool:
    if not cfg.ui_auth_enabled:
        return True
    return bool(passphrase) and hmac.compare_digest(passphrase.strip(), cfg.ui_token)


def verify_mcp_request(request: Request, cfg: ServerConfig) -> None:
    """Authenticate /mcp requests exclusively with dedicated AGUDO_MCP_TOKEN (fail-closed)."""
    if not cfg.mcp_auth_enabled:
        raise HTTPException(
            status_code=503,
            detail="MCP endpoint disabled: AGUDO_MCP_TOKEN is not configured",
        )
    token = _extract_bearer(request) or request.headers.get("x-api-key", "").strip()
    if not token or not hmac.compare_digest(token, cfg.mcp_token):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing MCP bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
