"""Agudo Lab Discord Bot + strictly access-controlled MCP Server."""
from __future__ import annotations

from tools.discord_mcp.bridge import (
    AntigravityBridge,
    BridgeDeliveryError,
    DeliveryResult,
    format_inbound_discord_message,
    format_inbound_forum_mention,
    resolve_agentapi_prefix,
)
from tools.discord_mcp.client import DiscordAPIError, DiscordRestClient
from tools.discord_mcp.config import (
    DEFAULT_DIRECTOR_CONVERSATION_ID,
    DiscordConfig,
    redact_secret,
)
from tools.discord_mcp.daemon import DiscordBridgeBot, build_minimal_intents
from tools.discord_mcp.policy import (
    AlertPolicyError,
    AlertRateLimitError,
    CallerContext,
    ChannelAccessDeniedError,
    DirectorAccessDeniedError,
    DiscordAccessPolicy,
    DiscordPolicyError,
    GeneralChannelBlockedError,
    resolve_caller_context,
)
from tools.discord_mcp.server import build_mcp_server
from tools.discord_mcp.service import DiscordService, chunk_discord_message
from tools.discord_mcp.state import AlertRecord, DiscordStateStore

__all__ = [
    "AlertPolicyError",
    "AlertRateLimitError",
    "AlertRecord",
    "AntigravityBridge",
    "BridgeDeliveryError",
    "CallerContext",
    "ChannelAccessDeniedError",
    "DEFAULT_DIRECTOR_CONVERSATION_ID",
    "DeliveryResult",
    "DirectorAccessDeniedError",
    "DiscordAPIError",
    "DiscordAccessPolicy",
    "DiscordBridgeBot",
    "DiscordConfig",
    "DiscordPolicyError",
    "DiscordRestClient",
    "DiscordService",
    "DiscordStateStore",
    "GeneralChannelBlockedError",
    "build_mcp_server",
    "build_minimal_intents",
    "chunk_discord_message",
    "format_inbound_discord_message",
    "format_inbound_forum_mention",
    "redact_secret",
    "resolve_agentapi_prefix",
    "resolve_caller_context",
]
