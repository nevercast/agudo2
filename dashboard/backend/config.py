"""Runtime configuration for Agudo Telemetry Dashboard v2."""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = REPO_ROOT / "dashboard"
DEFAULT_DB_PATH = DASHBOARD_DIR / "data" / "telemetry.sqlite"
DEFAULT_ENV_PATH = DASHBOARD_DIR / ".env.local"


def _load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in {"'", '"'}:
            v = v[1:-1]
        values[k] = v
    return values


@dataclass(frozen=True)
class ServerConfig:
    db_path: Path
    ingest_token: str
    ui_token: str
    cookie_secret: str
    stale_seconds: int
    default_webhook_url: str
    mcp_token: str = ""

    @property
    def ingest_auth_enabled(self) -> bool:
        return bool(self.ingest_token)

    @property
    def ui_auth_enabled(self) -> bool:
        return bool(self.ui_token)

    @property
    def mcp_auth_enabled(self) -> bool:
        return bool(self.mcp_token)


def load_server_config(
    *,
    db_path: Path | None = None,
    env_path: Path | None = None,
    ingest_token: str | None = None,
    ui_token: str | None = None,
    mcp_token: str | None = None,
) -> ServerConfig:
    file_env = _load_env_file(env_path or DEFAULT_ENV_PATH)

    def _get(key: str, default: str = "") -> str:
        val = os.environ.get(key)
        if val is not None and val != "":
            return val.strip()
        fval = file_env.get(key)
        if fval is not None and fval != "":
            return fval.strip()
        return default

    resolved_db = db_path or Path(_get("AGUDO_DB_PATH", str(DEFAULT_DB_PATH)))
    resolved_ingest = (
        ingest_token if ingest_token is not None else _get("AGUDO_INGEST_TOKEN", "")
    )
    resolved_ui = ui_token if ui_token is not None else _get("AGUDO_UI_TOKEN", "")
    resolved_mcp = mcp_token if mcp_token is not None else _get("AGUDO_MCP_TOKEN", "")
    cookie_secret = _get("AGUDO_COOKIE_SECRET", "") or (
        f"agudo-{resolved_ui}" if resolved_ui else secrets.token_hex(24)
    )
    try:
        stale_sec = max(30, int(_get("AGUDO_STALE_SECONDS", "300")))
    except ValueError:
        stale_sec = 300

    return ServerConfig(
        db_path=resolved_db,
        ingest_token=resolved_ingest,
        ui_token=resolved_ui,
        cookie_secret=cookie_secret,
        stale_seconds=stale_sec,
        default_webhook_url=_get("AGUDO_DEFAULT_WEBHOOK_URL", ""),
        mcp_token=resolved_mcp,
    )
