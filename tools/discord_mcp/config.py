"""Configuration, `.env.discord` loading, and secret redaction for Agudo Lab Discord MCP."""
from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

DEFAULT_DIRECTOR_CONVERSATION_ID = "61a3ec4e-18a8-4019-9580-f7f6815d50ff"
DEFAULT_DISCORD_API_URL = "https://discord.com/api/v10"

_SNOWFLAKE_RE = re.compile(r"^\d{15,22}$")
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def _default_repo_root() -> Path:
    env_root = os.environ.get("AGUDO2_REPO_ROOT") or os.environ.get("DISCORD_MCP_REPO_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def normalize_snowflake(raw: str | int | None, *, field_name: str, required: bool = False) -> str:
    """Validate and normalize a Discord snowflake ID string."""
    if raw is None:
        if required:
            raise ValueError(f"{field_name} is required.")
        return ""
    value = str(raw).strip()
    if not value:
        if required:
            raise ValueError(f"{field_name} is required.")
        return ""
    if not _SNOWFLAKE_RE.match(value):
        raise ValueError(f"{field_name} must be a numeric Discord snowflake ID (15-22 digits), got {value!r}.")
    return value


def parse_snowflake_list(raw: str | None, *, field_name: str) -> tuple[str, ...]:
    """Parse comma-separated Discord snowflake IDs."""
    if not raw:
        return ()
    items: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        norm = normalize_snowflake(stripped, field_name=field_name, required=True)
        if norm not in seen:
            seen.add(norm)
            items.append(norm)
    return tuple(items)


def parse_conversation_ids(raw: str | None) -> tuple[str, ...]:
    """Parse comma-separated Antigravity conversation UUIDs (lowercased)."""
    if not raw:
        return (DEFAULT_DIRECTOR_CONVERSATION_ID,)
    items: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        stripped = part.strip().lower()
        if not stripped:
            continue
        if not _UUID_RE.match(stripped):
            raise ValueError(f"DIRECTOR_CONVERSATION_ID entry {part!r} is not a valid UUID.")
        if stripped not in seen:
            seen.add(stripped)
            items.append(stripped)
    if not items:
        return (DEFAULT_DIRECTOR_CONVERSATION_ID,)
    return tuple(items)


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean config value: {raw!r}")


def _parse_as_user_mode(raw: str | None) -> str:
    value = (raw or "auto").strip().lower()
    if value not in ("auto", "true", "false"):
        raise ValueError(f"DISCORD_BRIDGE_AS_USER must be 'auto', 'true', or 'false'; got {raw!r}.")
    return value


def _parse_typing_mode(raw: str | None) -> str:
    value = (raw or "always").strip().lower()
    if value not in ("always", "discord_only"):
        raise ValueError(f"DISCORD_BRIDGE_TYPING_MODE must be 'always' or 'discord_only'; got {raw!r}.")
    return value


def load_env_file(env_path: Path) -> dict[str, str]:
    """Read key=value pairs from `.env.discord` without mutating process env."""
    if not _safe_is_file(env_path):
        return {}
    parsed = dotenv_values(env_path)
    return {k: v for k, v in parsed.items() if k and v is not None}


def redact_secret(text: str, *secrets: str | None) -> str:
    """Replace any accidental occurrence of secret tokens in logs or error messages."""
    out = text
    for secret in secrets:
        if secret and secret in out:
            out = out.replace(secret, "[REDACTED]")
    return out


@dataclass(slots=True)
class DiscordConfig:
    """Runtime configuration for Agudo Lab Discord MCP server and bridge daemon."""

    repo_root: Path = field(default_factory=_default_repo_root)
    env_file: Path | None = None
    state_path: Path | None = None
    api_base_url: str = DEFAULT_DISCORD_API_URL

    # Auth & identity
    bot_token: str = ""
    guild_id: str = ""
    allowed_user_ids: tuple[str, ...] = ()

    # Channel IDs (strict isolation)
    general_channel_id: str = ""
    agents_forum_id: str = ""
    director_channel_id: str = ""
    alerts_channel_id: str = ""
    read_only_channel_ids: tuple[str, ...] = ()

    # Director authorization
    director_conversation_ids: tuple[str, ...] = (DEFAULT_DIRECTOR_CONVERSATION_ID,)
    director_auth_token: str = ""
    allow_unverified_director_id: bool = False
    hide_director_tools: bool = False

    # #alerts rate limits & formatting
    alerts_rate_limit_max: int = 3
    alerts_rate_limit_window_s: float = 900.0
    alerts_min_cooldown_s: float = 30.0
    alerts_dedupe_seconds: float = 300.0
    alerts_ping_on_critical: bool = True

    # Message limits
    max_chunks_per_message: int = 5
    request_timeout_s: float = 15.0

    # Inbound #director -> Antigravity bridge
    bridge_as_user: str = "auto"
    bridge_model: str = ""
    bridge_ack_reactions: bool = True
    bridge_eyes_reaction: bool = True
    bridge_typing_indicator: bool = True
    bridge_typing_mode: str = "always"
    bridge_typing_poll_s: float = 3.0
    bridge_typing_refresh_s: float = 7.5
    bridge_timeout_s: float = 60.0
    bridge_delivery_max_attempts: int = 3
    bridge_delivery_retry_backoff_s: float = 2.0
    bridge_catchup_limit: int = 20
    bridge_catchup_max_age_s: float = 600.0
    bridge_catchup_delay_s: float = 15.0
    agentapi_exe: str = ""

    def __post_init__(self) -> None:
        self.repo_root = Path(self.repo_root).expanduser().resolve()
        self.api_base_url = self.api_base_url.rstrip("/")

        if self.state_path is None:
            self.state_path = self.repo_root / "tools" / "discord_mcp" / "state.json"
        else:
            self.state_path = Path(self.state_path).expanduser().resolve()

        self.guild_id = normalize_snowflake(self.guild_id, field_name="DISCORD_GUILD_ID")
        self.general_channel_id = normalize_snowflake(
            self.general_channel_id, field_name="DISCORD_GENERAL_CHANNEL_ID"
        )
        self.agents_forum_id = normalize_snowflake(
            self.agents_forum_id, field_name="DISCORD_AGENTS_FORUM_ID"
        )
        self.director_channel_id = normalize_snowflake(
            self.director_channel_id, field_name="DISCORD_DIRECTOR_CHANNEL_ID"
        )
        self.alerts_channel_id = normalize_snowflake(
            self.alerts_channel_id, field_name="DISCORD_ALERTS_CHANNEL_ID"
        )
        self.read_only_channel_ids = tuple(
            dict.fromkeys(
                normalize_snowflake(cid, field_name="DISCORD_READ_ONLY_CHANNEL_IDS", required=True)
                for cid in self.read_only_channel_ids
            )
        )
        self.allowed_user_ids = tuple(
            normalize_snowflake(uid, field_name="DISCORD_USER_ID", required=True)
            for uid in self.allowed_user_ids
        )
        self.director_conversation_ids = tuple(cid.strip().lower() for cid in self.director_conversation_ids)
        for cid in self.director_conversation_ids:
            if not _UUID_RE.match(cid):
                raise ValueError(f"Invalid DIRECTOR_CONVERSATION_ID UUID: {cid!r}")

        self.bridge_as_user = _parse_as_user_mode(self.bridge_as_user)
        self.bridge_typing_mode = _parse_typing_mode(self.bridge_typing_mode)
        if self.bridge_typing_poll_s < 0.5:
            raise ValueError("DISCORD_BRIDGE_TYPING_POLL_S must be >= 0.5.")
        if not (1.0 <= self.bridge_typing_refresh_s <= 9.5):
            raise ValueError("DISCORD_BRIDGE_TYPING_REFRESH_S must be between 1.0 and 9.5.")
        if self.bridge_timeout_s < 1.0:
            raise ValueError("DISCORD_BRIDGE_TIMEOUT_S must be >= 1.0.")
        if not (1 <= self.bridge_delivery_max_attempts <= 5):
            raise ValueError("DISCORD_BRIDGE_DELIVERY_MAX_ATTEMPTS must be between 1 and 5.")
        if self.bridge_delivery_retry_backoff_s < 0.0:
            raise ValueError("DISCORD_BRIDGE_DELIVERY_RETRY_BACKOFF_S must be >= 0.")
        if not (0 <= self.bridge_catchup_limit <= 100):
            raise ValueError("DISCORD_BRIDGE_CATCHUP_LIMIT must be between 0 and 100.")
        if self.bridge_catchup_max_age_s < 0.0:
            raise ValueError("DISCORD_BRIDGE_CATCHUP_MAX_AGE_S must be >= 0.")
        if self.bridge_catchup_delay_s < 0.0:
            raise ValueError("DISCORD_BRIDGE_CATCHUP_DELAY_S must be >= 0.")

        if self.alerts_rate_limit_max < 1:
            raise ValueError("ALERTS_RATE_LIMIT_MAX must be >= 1.")
        if self.alerts_rate_limit_window_s <= 0:
            raise ValueError("ALERTS_RATE_LIMIT_WINDOW_S must be > 0.")
        if self.alerts_min_cooldown_s < 0:
            raise ValueError("ALERTS_MIN_COOLDOWN_S must be >= 0.")
        if self.alerts_dedupe_seconds < 0:
            raise ValueError("ALERTS_DEDUPE_SECONDS must be >= 0.")

        self.validate_channel_isolation()

    def validate_channel_isolation(self) -> None:
        """Ensure #general and restricted channels never collide in configuration."""
        if self.general_channel_id:
            for name, cid in (
                ("DISCORD_AGENTS_FORUM_ID", self.agents_forum_id),
                ("DISCORD_DIRECTOR_CHANNEL_ID", self.director_channel_id),
                ("DISCORD_ALERTS_CHANNEL_ID", self.alerts_channel_id),
            ):
                if cid and cid == self.general_channel_id:
                    raise ValueError(
                        f"Configuration error: {name} cannot equal DISCORD_GENERAL_CHANNEL_ID "
                        f"(#general is strictly human-only)."
                    )
            for cid in self.read_only_channel_ids:
                if cid == self.general_channel_id:
                    raise ValueError(
                        "Configuration error: DISCORD_READ_ONLY_CHANNEL_IDS cannot equal "
                        "DISCORD_GENERAL_CHANNEL_ID (#general is strictly human-only)."
                    )

        configured: dict[str, str] = {}
        for name, cid in (
            ("DISCORD_AGENTS_FORUM_ID", self.agents_forum_id),
            ("DISCORD_DIRECTOR_CHANNEL_ID", self.director_channel_id),
            ("DISCORD_ALERTS_CHANNEL_ID", self.alerts_channel_id),
        ):
            if cid:
                if cid in configured:
                    raise ValueError(
                        f"Configuration error: {name} collides with {configured[cid]} ({cid}). "
                        "Each channel must be distinct."
                    )
                configured[cid] = name

        for cid in self.read_only_channel_ids:
            if cid in configured:
                raise ValueError(
                    f"Configuration error: DISCORD_READ_ONLY_CHANNEL_IDS ({cid}) collides with "
                    f"{configured[cid]} ({cid}). Each channel must be distinct."
                )
            configured[cid] = "DISCORD_READ_ONLY_CHANNEL_IDS"

    @property
    def primary_director_conversation_id(self) -> str:
        return self.director_conversation_ids[0]

    @property
    def allowed_channel_ids(self) -> frozenset[str]:
        return frozenset(
            cid
            for cid in (
                self.agents_forum_id,
                self.director_channel_id,
                self.alerts_channel_id,
                *self.read_only_channel_ids,
            )
            if cid
        )

    def has_bot_token(self) -> bool:
        return bool(self.bot_token.strip())

    def resolve_director_auth_token(self) -> str:
        """Return active DIRECTOR_AUTH_TOKEN, hot-reloading from env_file if updated on disk."""
        if self.env_file is not None and not os.environ.get("DIRECTOR_AUTH_TOKEN"):
            fresh = (load_env_file(self.env_file).get("DIRECTOR_AUTH_TOKEN") or "").strip()
            if fresh:
                return fresh
        return self.director_auth_token

    def require_bot_token(self) -> str:
        token = self.bot_token.strip()
        if not token:
            raise RuntimeError(
                "DISCORD_BOT_TOKEN is not configured. Copy .env.discord.example to .env.discord "
                "and set DISCORD_BOT_TOKEN."
            )
        return token

    @classmethod
    def from_env(
        cls,
        *,
        repo_root: Path | None = None,
        env_file: Path | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> DiscordConfig:
        root = Path(repo_root).expanduser().resolve() if repo_root else _default_repo_root()
        resolved_env_file = (
            Path(env_file).expanduser().resolve()
            if env_file
            else Path(
                (environ or os.environ).get("DISCORD_ENV_FILE")
                or (root / ".env.discord")
            ).expanduser().resolve()
        )
        file_values = load_env_file(resolved_env_file)
        live_env = environ if environ is not None else os.environ

        def get_val(key: str, default: str = "") -> str:
            if key in live_env and live_env[key] != "":
                return live_env[key]
            if key in file_values and file_values[key] != "":
                return file_values[key]
            return default

        state_raw = get_val("DISCORD_MCP_STATE_PATH")
        read_only_parts = [
            get_val("DISCORD_READ_ONLY_CHANNEL_IDS"),
            get_val("DISCORD_ANNOUNCEMENTS_CHANNEL_ID"),
        ]
        read_only_ids = parse_snowflake_list(
            ",".join(part for part in read_only_parts if part),
            field_name="DISCORD_READ_ONLY_CHANNEL_IDS",
        )
        return cls(
            repo_root=root,
            env_file=resolved_env_file if _safe_is_file(resolved_env_file) else None,
            state_path=Path(state_raw).expanduser().resolve() if state_raw else None,
            api_base_url=get_val("DISCORD_API_BASE_URL", DEFAULT_DISCORD_API_URL),
            bot_token=get_val("DISCORD_BOT_TOKEN").strip(),
            guild_id=get_val("DISCORD_GUILD_ID"),
            allowed_user_ids=parse_snowflake_list(
                get_val("DISCORD_USER_ID"), field_name="DISCORD_USER_ID"
            ),
            general_channel_id=get_val("DISCORD_GENERAL_CHANNEL_ID"),
            agents_forum_id=get_val("DISCORD_AGENTS_FORUM_ID"),
            director_channel_id=get_val("DISCORD_DIRECTOR_CHANNEL_ID"),
            alerts_channel_id=get_val("DISCORD_ALERTS_CHANNEL_ID"),
            read_only_channel_ids=read_only_ids,
            director_conversation_ids=parse_conversation_ids(
                get_val("DIRECTOR_CONVERSATION_ID", DEFAULT_DIRECTOR_CONVERSATION_ID)
            ),
            director_auth_token=get_val("DIRECTOR_AUTH_TOKEN").strip(),
            allow_unverified_director_id=_parse_bool(
                get_val("DISCORD_ALLOW_UNVERIFIED_DIRECTOR_ID"), False
            ),
            hide_director_tools=_parse_bool(
                get_val("DISCORD_MCP_HIDE_DIRECTOR_TOOLS"), False
            ),
            alerts_rate_limit_max=int(get_val("ALERTS_RATE_LIMIT_MAX", "3")),
            alerts_rate_limit_window_s=float(get_val("ALERTS_RATE_LIMIT_WINDOW_S", "900")),
            alerts_min_cooldown_s=float(get_val("ALERTS_MIN_COOLDOWN_S", "30")),
            alerts_dedupe_seconds=float(get_val("ALERTS_DEDUPE_SECONDS", "300")),
            alerts_ping_on_critical=_parse_bool(get_val("ALERTS_PING_ON_CRITICAL"), True),
            max_chunks_per_message=int(get_val("DISCORD_MAX_CHUNKS_PER_MESSAGE", "5")),
            request_timeout_s=float(get_val("DISCORD_REQUEST_TIMEOUT_S", "15.0")),
            bridge_as_user=get_val("DISCORD_BRIDGE_AS_USER", "auto"),
            bridge_model=get_val("DISCORD_BRIDGE_MODEL").strip(),
            bridge_ack_reactions=_parse_bool(get_val("DISCORD_BRIDGE_ACK_REACTIONS"), True),
            bridge_eyes_reaction=_parse_bool(get_val("DISCORD_BRIDGE_EYES_REACTION"), True),
            bridge_typing_indicator=_parse_bool(get_val("DISCORD_BRIDGE_TYPING_INDICATOR"), True),
            bridge_typing_mode=get_val("DISCORD_BRIDGE_TYPING_MODE", "always"),
            bridge_typing_poll_s=float(get_val("DISCORD_BRIDGE_TYPING_POLL_S", "3.0")),
            bridge_typing_refresh_s=float(get_val("DISCORD_BRIDGE_TYPING_REFRESH_S", "7.5")),
            bridge_timeout_s=float(get_val("DISCORD_BRIDGE_TIMEOUT_S", "60.0")),
            bridge_delivery_max_attempts=int(get_val("DISCORD_BRIDGE_DELIVERY_MAX_ATTEMPTS", "3")),
            bridge_delivery_retry_backoff_s=float(
                get_val("DISCORD_BRIDGE_DELIVERY_RETRY_BACKOFF_S", "2.0")
            ),
            bridge_catchup_limit=int(get_val("DISCORD_BRIDGE_CATCHUP_LIMIT", "20")),
            bridge_catchup_max_age_s=float(get_val("DISCORD_BRIDGE_CATCHUP_MAX_AGE_S", "600.0")),
            bridge_catchup_delay_s=float(get_val("DISCORD_BRIDGE_CATCHUP_DELAY_S", "15.0")),
            agentapi_exe=get_val("ANTIGRAVITY_AGENTAPI_EXE").strip(),
        )
