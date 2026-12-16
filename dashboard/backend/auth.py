"""Authentication helpers: Bearer ingest token + optional signed HttpOnly UI cookie."""
from __future__ import annotations

import hashlib
import hmac
import time
from typing import Any

from fastapi import HTTPException, Request, Response

from dashboard.backend.config import ServerConfig
from dashboard.backend.db import TelemetryDB, utc_now_iso

SESSION_COOKIE_NAME = "agudo_session"
SESSION_TTL_SECONDS = 30 * 24 * 3600  # 30 days
DEVICE_KEY_PREFIX = "agdev_"


def hash_device_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def authenticate_device_key(db: TelemetryDB, raw_key: str) -> dict[str, Any] | None:
    """Validate a provisioned device key via SHA-256 digest and stamp last_used_at."""
    key = raw_key.strip()
    if not key:
        return None
    digest = hash_device_key(key)
    with db.read_conn() as conn:
        row = conn.execute(
            """
            SELECT device_id, device_name, key_prefix, key_hash, revoked_at
            FROM device_keys
            WHERE key_hash = ?
            LIMIT 1
            """,
            (digest,),
        ).fetchone()
    if row is None or row["revoked_at"] is not None:
        return None
    if not hmac.compare_digest(str(row["key_hash"]), digest):
        return None
    now = utc_now_iso()
    with db.write_conn() as conn:
        conn.execute(
            "UPDATE device_keys SET last_used_at = ? WHERE device_id = ? AND revoked_at IS NULL",
            (now, row["device_id"]),
        )
    return {
        "device_id": str(row["device_id"]),
        "device_name": str(row["device_name"]),
        "key_prefix": str(row["key_prefix"]),
        "is_admin": False,
    }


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


def resolve_mcp_identity(request: Request, cfg: ServerConfig, db: TelemetryDB) -> dict[str, Any]:
    """Authenticate /mcp via provisioned device key (agdev_...) OR AGUDO_MCP_TOKEN (+ optional X-Device-Key)."""
    dev_hdr = request.headers.get("x-device-key", "").strip()
    token = _extract_bearer(request) or request.headers.get("x-api-key", "").strip()

    # 1) Provisioned device key supplied directly as Bearer / X-API-Key / X-Device-Key
    if token.startswith(DEVICE_KEY_PREFIX):
        ident = authenticate_device_key(db, token)
        if ident is None:
            raise HTTPException(
                status_code=401,
                detail="Invalid or revoked device key",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return ident

    if dev_hdr and not token:
        ident = authenticate_device_key(db, dev_hdr)
        if ident is None:
            raise HTTPException(
                status_code=401,
                detail="Invalid or revoked device key",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return ident

    # 2) Standard dedicated AGUDO_MCP_TOKEN (strictly fail-closed when unset)
    verify_mcp_request(request, cfg)
    if dev_hdr:
        ident = authenticate_device_key(db, dev_hdr)
        if ident is None:
            raise HTTPException(
                status_code=401,
                detail="Invalid or revoked X-Device-Key header",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return ident
    return {"device_id": "admin", "device_name": "admin", "is_admin": True}


def resolve_board_identity(request: Request, cfg: ServerConfig, db: TelemetryDB) -> dict[str, Any]:
    """Authenticate /api/v1/board/* via provisioned device key OR dashboard admin/UI/MCP session."""
    dev_hdr = request.headers.get("x-device-key", "").strip()
    if dev_hdr:
        ident = authenticate_device_key(db, dev_hdr)
        if ident is None:
            raise HTTPException(status_code=401, detail="Invalid or revoked device key")
        return ident

    token = _extract_bearer(request) or request.headers.get("x-api-key", "").strip()
    if token.startswith(DEVICE_KEY_PREFIX):
        ident = authenticate_device_key(db, token)
        if ident is None:
            raise HTTPException(status_code=401, detail="Invalid or revoked device key")
        return ident

    if is_ui_authenticated(request, cfg):
        return {"device_id": "admin", "device_name": "admin", "is_admin": True}

    if cfg.mcp_auth_enabled and token and hmac.compare_digest(token, cfg.mcp_token):
        return {"device_id": "admin", "device_name": "admin", "is_admin": True}

    raise HTTPException(status_code=401, detail="Authentication required (device key or dashboard session)")
