"""Strict channel isolation, #general hard block, and Director authorization guards."""
from __future__ import annotations

import hmac
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import unquote

from tools.discord_mcp.config import DiscordConfig, normalize_snowflake

THREAD_CHANNEL_TYPES: frozenset[int] = frozenset({10, 11, 12})
FORUM_CHANNEL_TYPE: int = 15

_CHANNEL_PATH_RE = re.compile(r"^/channels/(?P<channel_id>[^/]+)(?P<suffix>/.*)?$")
_GUILD_ACTIVE_THREADS_RE = re.compile(r"^/guilds/(?P<guild_id>[^/]+)/threads/active$")
_SINGLE_MESSAGE_SUFFIX_RE = re.compile(r"^/messages/(?P<message_id>[^/]+)$")
_REACTION_SUFFIX_RE = re.compile(
    r"^/messages/(?P<message_id>[^/]+)/reactions/(?P<emoji>[^/]+)/@me$"
)


class DiscordPolicyError(PermissionError):
    """Base error for all Discord MCP access-control and safety violations."""


class GeneralChannelBlockedError(DiscordPolicyError):
    """Raised whenever an action targets #general (strictly human-only)."""


class ChannelAccessDeniedError(DiscordPolicyError):
    """Raised when an action targets a channel outside the configured allowlist."""


class DirectorAccessDeniedError(DiscordPolicyError):
    """Raised when a non-Director or unauthenticated caller invokes #director tools."""


class AlertPolicyError(DiscordPolicyError):
    """Raised when an alert fails urgent-only policy validation."""


class AlertRateLimitError(DiscordPolicyError):
    """Raised when raise_urgent_alert hits rate-limit or duplicate cooldown guards."""


@dataclass(frozen=True, slots=True)
class CallerContext:
    """Resolved identity metadata for the caller invoking an MCP tool."""

    verified_conversation_id: str | None = None
    verification_source: Literal[
        "meta",
        "env_override",
        "env_conv",
        "env_source_meta",
        "none",
    ] = "none"
    declared_conversation_id: str | None = None
    director_token: str | None = None
    agent_role: str | None = None

    @property
    def effective_conversation_id(self) -> str | None:
        return self.verified_conversation_id or self.declared_conversation_id

    @property
    def short_conversation_id(self) -> str:
        cid = self.effective_conversation_id
        if not cid:
            return "unknown"
        cleaned = re.sub(r"[^A-Za-z0-9_-]", "", cid)
        return cleaned[:8] if cleaned else "unknown"


def _extract_meta_mapping(meta: Any) -> dict[str, Any]:
    if meta is None:
        return {}
    out: dict[str, Any] = {}
    if isinstance(meta, Mapping):
        out.update(meta)
        return out
    extra = getattr(meta, "model_extra", None)
    if isinstance(extra, Mapping):
        out.update(extra)
    for key in (
        "conversationId",
        "conversation_id",
        "antigravityConversationId",
        "antigravity_conversation_id",
        "directorToken",
        "director_token",
    ):
        val = getattr(meta, key, None)
        if val is not None:
            out[key] = val
    return out


def _extract_source_metadata_conv_id(raw_json: str | None) -> str | None:
    if not raw_json or not raw_json.strip():
        return None
    try:
        parsed = json.loads(raw_json)
    except Exception:
        return None
    if not isinstance(parsed, Mapping):
        return None
    tool_block = parsed.get("tool")
    if isinstance(tool_block, Mapping):
        conv = tool_block.get("conversationId") or tool_block.get("conversation_id")
        if isinstance(conv, str) and conv.strip():
            return conv.strip().lower()
    conv = parsed.get("conversationId") or parsed.get("conversation_id")
    if isinstance(conv, str) and conv.strip():
        return conv.strip().lower()
    return None


def resolve_caller_context(
    *,
    ctx: Any = None,
    environ: Mapping[str, str] | None = None,
    declared_conversation_id: str | None = None,
    director_token: str | None = None,
    agent_role: str | None = None,
) -> CallerContext:
    """Resolve caller identity from MCP request `_meta`, host env vars, and optional args."""
    env = environ if environ is not None else os.environ

    req_ctx = getattr(ctx, "request_context", None) if ctx is not None else None
    meta_map = _extract_meta_mapping(getattr(req_ctx, "meta", None) if req_ctx is not None else None)

    verified_conv: str | None = None
    source: Literal["meta", "env_override", "env_conv", "env_source_meta", "none"] = "none"

    for key in (
        "conversationId",
        "conversation_id",
        "antigravityConversationId",
        "antigravity_conversation_id",
    ):
        raw = meta_map.get(key)
        if isinstance(raw, str) and raw.strip():
            verified_conv = raw.strip().lower()
            source = "meta"
            break

    if verified_conv is None:
        override = (env.get("DISCORD_MCP_CALLER_CONVERSATION_ID") or "").strip()
        if override:
            verified_conv = override.lower()
            source = "env_override"

    if verified_conv is None:
        env_conv = (env.get("ANTIGRAVITY_CONVERSATION_ID") or "").strip()
        if env_conv:
            verified_conv = env_conv.lower()
            source = "env_conv"

    if verified_conv is None:
        src_conv = _extract_source_metadata_conv_id(env.get("ANTIGRAVITY_SOURCE_METADATA"))
        if src_conv:
            verified_conv = src_conv
            source = "env_source_meta"

    meta_token = meta_map.get("directorToken") or meta_map.get("director_token")
    resolved_token = director_token
    if not resolved_token and isinstance(meta_token, str) and meta_token.strip():
        resolved_token = meta_token.strip()
    if not resolved_token:
        env_tok = (env.get("DISCORD_MCP_DIRECTOR_TOKEN") or "").strip()
        if env_tok:
            resolved_token = env_tok

    cleaned_declared = (
        declared_conversation_id.strip().lower()
        if isinstance(declared_conversation_id, str) and declared_conversation_id.strip()
        else None
    )
    cleaned_role = agent_role.strip() if isinstance(agent_role, str) and agent_role.strip() else None

    return CallerContext(
        verified_conversation_id=verified_conv,
        verification_source=source,
        declared_conversation_id=cleaned_declared,
        director_token=resolved_token.strip() if isinstance(resolved_token, str) and resolved_token.strip() else None,
        agent_role=cleaned_role,
    )


def _is_general_name(channel_name: str | None) -> bool:
    if not channel_name:
        return False
    return channel_name.strip().lstrip("#").lower() == "general"


class DiscordAccessPolicy:
    """Enforces #general hard block, strict channel allowlisting, and Director-only guards."""

    def __init__(self, config: DiscordConfig) -> None:
        self.config = config

    def assert_not_general(
        self,
        channel_id: str | int | None,
        *,
        channel_name: str | None = None,
    ) -> str:
        """Refuse any target matching #general by configured ID or channel name."""
        norm_id = normalize_snowflake(channel_id, field_name="channel_id", required=True)
        if self.config.general_channel_id and norm_id == self.config.general_channel_id:
            raise GeneralChannelBlockedError(
                f"Channel {norm_id} is #general (HUMAN-ONLY) and is strictly blocked (zero reads, zero writes)."
            )
        if _is_general_name(channel_name):
            raise GeneralChannelBlockedError(
                "Channel #general is HUMAN-ONLY and is strictly blocked (zero reads, zero writes)."
            )
        return norm_id

    def assert_channel_configured(self, channel_id: str, *, role_name: str, env_var: str) -> str:
        if not channel_id:
            raise ChannelAccessDeniedError(
                f"{role_name} channel is not configured ({env_var} is empty in .env.discord)."
            )
        return self.assert_not_general(channel_id)

    def assert_forum_channel_target(self, channel_id: str | int) -> str:
        forum_id = self.assert_channel_configured(
            self.config.agents_forum_id,
            role_name="agents forum",
            env_var="DISCORD_AGENTS_FORUM_ID",
        )
        target = self.assert_not_general(channel_id)
        if target != forum_id:
            raise ChannelAccessDeniedError(
                f"Forum operation denied: target {target} is not configured AGENTS_FORUM_ID ({forum_id})."
            )
        return target

    def assert_topic_candidate_id(self, topic_id: str | int) -> str:
        """Pre-flight check on a topic/thread ID before fetching metadata."""
        forum_id = self.assert_channel_configured(
            self.config.agents_forum_id,
            role_name="agents forum",
            env_var="DISCORD_AGENTS_FORUM_ID",
        )
        target = self.assert_not_general(topic_id)
        if target == forum_id:
            raise ChannelAccessDeniedError(
                f"Target {target} is the forum channel itself, not a topic thread ID."
            )
        if self.config.director_channel_id and target == self.config.director_channel_id:
            raise ChannelAccessDeniedError(
                f"Target {target} is #director; forum tools cannot read or write #director."
            )
        if self.config.alerts_channel_id and target == self.config.alerts_channel_id:
            raise ChannelAccessDeniedError(
                f"Target {target} is #alerts; forum tools cannot read or write #alerts."
            )
        if target in self.config.read_only_channel_ids:
            raise ChannelAccessDeniedError(
                f"Target {target} is a read-only channel; forum tools cannot read or write read-only channels."
            )
        return target

    def assert_verified_forum_topic(self, channel_obj: Mapping[str, Any]) -> str:
        """Verify fetched Discord channel object is actually a thread inside AGENTS_FORUM_ID."""
        forum_id = self.assert_channel_configured(
            self.config.agents_forum_id,
            role_name="agents forum",
            env_var="DISCORD_AGENTS_FORUM_ID",
        )
        topic_id = self.assert_not_general(
            channel_obj.get("id"),
            channel_name=channel_obj.get("name"),
        )
        parent_id = str(channel_obj.get("parent_id") or "").strip()
        if self.config.general_channel_id and parent_id == self.config.general_channel_id:
            raise GeneralChannelBlockedError(
                "Threads inside #general are strictly blocked (zero reads, zero writes)."
            )
        if parent_id != forum_id:
            raise ChannelAccessDeniedError(
                f"Topic {topic_id} does not belong to configured AGENTS_FORUM_ID ({forum_id})."
            )
        ch_type = channel_obj.get("type")
        if ch_type not in THREAD_CHANNEL_TYPES:
            raise ChannelAccessDeniedError(
                f"Channel {topic_id} (type={ch_type!r}) is not a Discord forum topic thread."
            )
        if self.config.guild_id and channel_obj.get("guild_id"):
            if str(channel_obj["guild_id"]) != self.config.guild_id:
                raise ChannelAccessDeniedError(
                    f"Topic {topic_id} belongs to an unauthorized guild."
                )
        return topic_id

    def assert_director_channel_target(self, channel_id: str | int | None = None) -> str:
        director_id = self.assert_channel_configured(
            self.config.director_channel_id,
            role_name="#director",
            env_var="DISCORD_DIRECTOR_CHANNEL_ID",
        )
        if channel_id is not None:
            target = self.assert_not_general(channel_id)
            if target != director_id:
                raise ChannelAccessDeniedError(
                    f"Director operation denied for channel {target}; only #director ({director_id}) is allowed."
                )
        return director_id

    def assert_alerts_channel_target(self, channel_id: str | int | None = None) -> str:
        alerts_id = self.assert_channel_configured(
            self.config.alerts_channel_id,
            role_name="#alerts",
            env_var="DISCORD_ALERTS_CHANNEL_ID",
        )
        if channel_id is not None:
            target = self.assert_not_general(channel_id)
            if target != alerts_id:
                raise ChannelAccessDeniedError(
                    f"Alert operation denied for channel {target}; only #alerts ({alerts_id}) is allowed."
                )
        return alerts_id

    def assert_read_only_channel_target(self, channel_id: str | int) -> str:
        """Ensure target channel is configured in DISCORD_READ_ONLY_CHANNEL_IDS and not blocked."""
        target = self.assert_not_general(channel_id)
        if not self.config.read_only_channel_ids:
            raise ChannelAccessDeniedError(
                "No read-only channels are configured (set DISCORD_READ_ONLY_CHANNEL_IDS)."
            )
        if target not in self.config.read_only_channel_ids:
            raise ChannelAccessDeniedError(
                f"Channel {target} is not in configured DISCORD_READ_ONLY_CHANNEL_IDS."
            )
        return target

    def assert_rest_path_allowed(
        self,
        method: str,
        path: str,
        *,
        verified_parent_id: str | None = None,
    ) -> None:
        """Low-level HTTP transport guard enforcing allowlist + #general block on every request."""
        norm_method = method.strip().upper()
        clean_path = path.split("?", 1)[0]

        guild_match = _GUILD_ACTIVE_THREADS_RE.match(clean_path)
        if guild_match:
            if norm_method != "GET":
                raise ChannelAccessDeniedError(f"Unsupported method {norm_method} on {clean_path}.")
            guild_id = normalize_snowflake(
                guild_match.group("guild_id"), field_name="guild_id", required=True
            )
            if self.config.guild_id and guild_id != self.config.guild_id:
                raise ChannelAccessDeniedError(f"Guild {guild_id} is not allowlisted.")
            return

        chan_match = _CHANNEL_PATH_RE.match(clean_path)
        if not chan_match:
            raise ChannelAccessDeniedError(f"Discord REST path blocked by allowlist: {clean_path}")

        channel_id = self.assert_not_general(chan_match.group("channel_id"))
        suffix = chan_match.group("suffix") or ""

        # Channel metadata inspection (GET /channels/{id}) is permitted for configured channels
        # or candidate topic threads (not #general / #director / #alerts when inspecting threads).
        if norm_method == "GET" and suffix == "":
            return

        if suffix in ("/threads", "/threads/archived/public"):
            self.assert_forum_channel_target(channel_id)
            return

        if suffix == "/messages" or (suffix == "" and norm_method == "PATCH"):
            if suffix == "/messages" and norm_method not in ("GET", "POST"):
                raise ChannelAccessDeniedError(
                    f"Method {norm_method} is not permitted on {clean_path}."
                )
            if channel_id in (self.config.director_channel_id, self.config.alerts_channel_id):
                if norm_method == "PATCH":
                    raise ChannelAccessDeniedError("Cannot modify #director or #alerts channel metadata.")
                if channel_id == self.config.alerts_channel_id and norm_method != "POST":
                    raise ChannelAccessDeniedError(
                        "Reading #alerts history is prohibited; only raise_urgent_alert writes are allowed."
                    )
                return
            if channel_id in self.config.read_only_channel_ids:
                if norm_method == "PATCH":
                    raise ChannelAccessDeniedError(
                        f"Cannot modify read-only channel {channel_id} metadata."
                    )
                if norm_method != "GET":
                    raise ChannelAccessDeniedError(
                        f"Channel {channel_id} is strictly read-only; {norm_method} {clean_path} is prohibited."
                    )
                return
            if self.config.agents_forum_id and verified_parent_id == self.config.agents_forum_id:
                return
            raise ChannelAccessDeniedError(
                f"Access blocked for channel {channel_id} ({norm_method} {clean_path}): "
                "must be an allowlisted channel or verified agents forum topic."
            )

        single_msg_match = _SINGLE_MESSAGE_SUFFIX_RE.match(suffix)
        if single_msg_match:
            if norm_method != "GET":
                raise ChannelAccessDeniedError(
                    f"Method {norm_method} is not permitted on {clean_path}."
                )
            normalize_snowflake(
                single_msg_match.group("message_id"),
                field_name="message_id",
                required=True,
            )
            if channel_id == self.config.director_channel_id or (
                self.config.agents_forum_id and verified_parent_id == self.config.agents_forum_id
            ):
                return
            raise ChannelAccessDeniedError(
                f"Reading single message blocked for channel {channel_id}."
            )

        reaction_match = _REACTION_SUFFIX_RE.match(suffix)
        if reaction_match:
            if norm_method not in ("PUT", "DELETE"):
                raise ChannelAccessDeniedError(
                    f"Method {norm_method} is not permitted on {clean_path}."
                )
            if not (
                (self.config.director_channel_id and channel_id == self.config.director_channel_id)
                or (self.config.agents_forum_id and verified_parent_id == self.config.agents_forum_id)
            ):
                raise ChannelAccessDeniedError(
                    f"Bot reaction edits are restricted to #director and verified agents forum topics; "
                    f"blocked for channel {channel_id}."
                )
            normalize_snowflake(
                reaction_match.group("message_id"),
                field_name="message_id",
                required=True,
            )
            decoded_emoji = unquote(reaction_match.group("emoji")).strip()
            if (
                not decoded_emoji
                or decoded_emoji in (".", "..")
                or any(bad in decoded_emoji for bad in ("/", "\\", "?", "#", "@", "\r", "\n"))
            ):
                raise ChannelAccessDeniedError("Invalid reaction emoji path segment.")
            return

        raise ChannelAccessDeniedError(f"Discord REST path blocked by allowlist: {norm_method} {clean_path}")

    def authorize_director(self, caller: CallerContext) -> str:
        """Enforce strict Research Director allowlist / auth guard for #director."""
        allowed = set(self.config.director_conversation_ids)
        expected_token = self.config.resolve_director_auth_token()
        verified = caller.verified_conversation_id
        declared = caller.declared_conversation_id

        if verified is not None:
            if verified not in allowed:
                raise DirectorAccessDeniedError(
                    f"Access denied to #director: conversation {verified} is not in DIRECTOR_CONVERSATION_ID allowlist."
                )
            if declared is not None and declared != verified:
                raise DirectorAccessDeniedError(
                    "Access denied to #director: declared conversation_id does not match verified caller identity."
                )
            if (
                expected_token
                and caller.director_token is not None
                and not hmac.compare_digest(caller.director_token, expected_token)
            ):
                raise DirectorAccessDeniedError("Access denied to #director: invalid director_token.")
            return verified

        # No host-verified identity on this MCP connection.
        if expected_token:
            if not declared or declared not in allowed:
                raise DirectorAccessDeniedError(
                    "Access denied to #director: caller conversation_id is missing or not allowlisted."
                )
            if not caller.director_token or not hmac.compare_digest(
                caller.director_token, expected_token
            ):
                raise DirectorAccessDeniedError(
                    "Access denied to #director: valid director_token is required."
                )
            return declared

        if self.config.allow_unverified_director_id and declared and declared in allowed:
            return declared

        raise DirectorAccessDeniedError(
            "Access denied to #director: unverified caller blocked. Host conversation identity "
            "(ANTIGRAVITY_CONVERSATION_ID / _meta) or DIRECTOR_AUTH_TOKEN is required."
        )

    def authorize_inbound_event(
        self,
        *,
        guild_id: str | int | None,
        channel_id: str | int | None,
        user_id: str | int | None,
        is_bot: bool,
        channel_name: str | None = None,
        parent_id: str | int | None = None,
        bot_mentioned: bool = False,
    ) -> tuple[Literal["director", "forum"] | None, str]:
        """Strictly gate inbound Discord events for `#director` and `@bot`-mentioned `agents` forum topics."""
        if is_bot:
            return None, "ignored_bot"

        if guild_id is None:
            return None, "ignored_dm"

        norm_guild = str(guild_id).strip()
        if self.config.guild_id and norm_guild != self.config.guild_id:
            return None, "ignored_other_guild"

        if channel_id is None:
            return None, "ignored_missing_channel"

        norm_channel = str(channel_id).strip()
        norm_parent = str(parent_id).strip() if parent_id is not None else ""
        if (
            (self.config.general_channel_id and norm_channel == self.config.general_channel_id)
            or (self.config.general_channel_id and norm_parent == self.config.general_channel_id)
            or _is_general_name(channel_name)
        ):
            return None, "blocked_general"

        route: Literal["director", "forum"] | None = None
        if self.config.director_channel_id and norm_channel == self.config.director_channel_id:
            route = "director"
        elif norm_channel in self.config.read_only_channel_ids or (
            norm_parent and norm_parent in self.config.read_only_channel_ids
        ):
            return None, "ignored_non_bridged_channel"
        elif self.config.agents_forum_id and norm_parent == self.config.agents_forum_id:
            if not bot_mentioned:
                return None, "ignored_forum_no_mention"
            route = "forum"
        else:
            return None, "ignored_non_bridged_channel"

        if not self.config.allowed_user_ids:
            return None, "blocked_no_user_allowlist"

        norm_user = str(user_id or "").strip()
        if norm_user not in self.config.allowed_user_ids:
            return None, "blocked_unauthorized_user"

        return route, "allowed"

    def authorize_inbound_user(
        self,
        *,
        guild_id: str | int | None,
        channel_id: str | int | None,
        user_id: str | int | None,
        is_bot: bool,
        channel_name: str | None = None,
    ) -> tuple[bool, str]:
        """Strictly gate inbound Discord messages for the #director -> Antigravity bridge."""
        route, reason = self.authorize_inbound_event(
            guild_id=guild_id,
            channel_id=channel_id,
            user_id=user_id,
            is_bot=is_bot,
            channel_name=channel_name,
        )
        return route == "director", reason
