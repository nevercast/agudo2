"""Configuration loading and secret redaction for `tools.board_bridge`."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

DEFAULT_BOARD_URL = "https://agudo-telemetry.taild9ffa.ts.net"
DEFAULT_KEY_FILE = Path.home() / ".gemini" / "antigravity" / "agudo-telemetry-key.txt"
DEFAULT_STATE_FILE = Path.home() / ".gemini" / "antigravity" / "board_bridge_state.json"


def redact_secret(text: str, *secrets: str | None) -> str:
    """Replace any occurrence of secret values in logs or error messages."""
    out = str(text)
    for sec in secrets:
        if sec and len(sec) >= 6:
            out = out.replace(sec, "[REDACTED]")
    return out


def load_env_file(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE env file (UTF-8 / UTF-8-BOM safe)."""
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
            v = v[1:-1]
        if k:
            out[k] = v
    return out


def read_device_key_file(path: Path) -> str:
    """Read an `agdev_...` device key from disk, safely stripping UTF-8 BOMs and comments."""
    if not path.is_file():
        raise ValueError(f"Board device key file not found: {path}")
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not lines:
        raise ValueError(f"Board device key file is empty: {path}")
    key = lines[0]
    if not key.startswith("agdev_"):
        raise ValueError(
            f"Expected device key starting with 'agdev_' in {path} (got prefix {key[:8]!r})"
        )
    return key


def parse_topics_csv(raw: str | None) -> tuple[str, ...]:
    """Parse a comma-separated topic filter. Empty or '*' returns ('*',)."""
    if not raw or not raw.strip():
        return ("*",)
    items = [t.strip().lower().lstrip("#") for t in raw.split(",") if t.strip()]
    if not items or "*" in items:
        return ("*",)
    # Preserve order while deduplicating
    seen: set[str] = set()
    out: list[str] = []
    for t in items:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return tuple(out)


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not str(raw).strip():
        return default
    val = str(raw).strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    return default


@dataclass(frozen=True, slots=True)
class BoardBridgeConfig:
    base_url: str
    device_key: str
    conversation_id: str
    topics: tuple[str, ...] = ("*",)
    max_hops: int = 5
    rate_max_wakes: int = 10
    rate_window_s: float = 60.0
    coalesce_s: float = 2.0
    busy_poll_s: float = 3.0
    busy_max_wait_s: float = 120.0
    state_path: Path = DEFAULT_STATE_FILE
    agentapi_exe: str | None = None
    bridge_model: str | None = None
    admin_as_user: str = "auto"  # "auto" | "true" | "false"
    peer_as_user: bool = False
    bridge_timeout_s: float = 30.0
    sse_read_timeout_s: float = 65.0
    env_file: Path | None = None

    @property
    def topics_query_param(self) -> str | None:
        if not self.topics or "*" in self.topics:
            return None
        return ",".join(self.topics)

    @property
    def key_prefix(self) -> str:
        return self.device_key[:14]

    @classmethod
    def from_env(
        cls,
        *,
        env: Mapping[str, str] | None = None,
        env_file: Path | None = None,
        require_conversation_id: bool = True,
    ) -> BoardBridgeConfig:
        merged: dict[str, str] = {}
        if env_file is not None:
            merged.update(load_env_file(env_file))
        src = os.environ if env is None else env
        for k, v in src.items():
            if v is not None and str(v) != "":
                merged[k] = str(v)

        base_url = (merged.get("AGUDO_BOARD_URL") or DEFAULT_BOARD_URL).strip().rstrip("/")
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(f"AGUDO_BOARD_URL must start with http:// or https:// (got {base_url!r})")

        direct_key = (merged.get("AGUDO_BOARD_KEY") or "").strip().lstrip("\ufeff")
        if direct_key:
            device_key = direct_key
        else:
            key_file_raw = (merged.get("AGUDO_BOARD_KEY_FILE") or "").strip()
            key_path = Path(key_file_raw).expanduser() if key_file_raw else DEFAULT_KEY_FILE
            device_key = read_device_key_file(key_path)

        conv_id = (
            merged.get("AGUDO_BOARD_CONVERSATION_ID")
            or merged.get("AGUDO_CONVERSATION_ID")
            or ""
        ).strip()
        if require_conversation_id and not conv_id:
            raise ValueError(
                "AGUDO_BOARD_CONVERSATION_ID is required (target Antigravity conversation UUID)"
            )

        topics = parse_topics_csv(merged.get("AGUDO_BOARD_TOPICS"))
        max_hops = max(1, int(merged.get("AGUDO_BOARD_MAX_HOPS", "5")))
        rate_max_wakes = max(1, int(merged.get("AGUDO_BOARD_RATE_MAX_WAKES", "10")))
        rate_window_s = max(1.0, float(merged.get("AGUDO_BOARD_RATE_WINDOW_S", "60.0")))
        coalesce_s = max(0.0, float(merged.get("AGUDO_BOARD_COALESCE_S", "2.0")))
        busy_poll_s = max(0.2, float(merged.get("AGUDO_BOARD_BUSY_POLL_S", "3.0")))
        busy_max_wait_s = max(0.0, float(merged.get("AGUDO_BOARD_BUSY_MAX_WAIT_S", "120.0")))

        state_raw = (merged.get("AGUDO_BOARD_STATE_PATH") or "").strip()
        state_path = Path(state_raw).expanduser() if state_raw else DEFAULT_STATE_FILE

        agentapi_exe = (
            merged.get("AGUDO_BOARD_AGENTAPI_EXE")
            or merged.get("ANTIGRAVITY_AGENTAPI_EXE")
            or ""
        ).strip() or None
        bridge_model = (merged.get("AGUDO_BOARD_BRIDGE_MODEL") or "").strip() or None

        admin_as_user = (merged.get("AGUDO_BOARD_ADMIN_AS_USER") or "auto").strip().lower()
        if admin_as_user not in {"auto", "true", "false"}:
            admin_as_user = "auto"

        peer_as_user = _parse_bool(merged.get("AGUDO_BOARD_PEER_AS_USER"), default=False)
        bridge_timeout_s = max(5.0, float(merged.get("AGUDO_BOARD_BRIDGE_TIMEOUT_S", "30.0")))
        sse_read_timeout_s = max(10.0, float(merged.get("AGUDO_BOARD_SSE_READ_TIMEOUT_S", "65.0")))

        return cls(
            base_url=base_url,
            device_key=device_key,
            conversation_id=conv_id,
            topics=topics,
            max_hops=max_hops,
            rate_max_wakes=rate_max_wakes,
            rate_window_s=rate_window_s,
            coalesce_s=coalesce_s,
            busy_poll_s=busy_poll_s,
            busy_max_wait_s=busy_max_wait_s,
            state_path=state_path,
            agentapi_exe=agentapi_exe,
            bridge_model=bridge_model,
            admin_as_user=admin_as_user,
            peer_as_user=peer_as_user,
            bridge_timeout_s=bridge_timeout_s,
            sse_read_timeout_s=sse_read_timeout_s,
            env_file=env_file,
        )
