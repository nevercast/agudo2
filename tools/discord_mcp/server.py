"""Local Agudo Lab Discord MCP Server (stdio transport)."""
from __future__ import annotations

import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

# Ensure repo root is importable even when executed as `python tools/discord_mcp/server.py`.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mcp_types as types
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from tools.discord_mcp.client import DiscordAPIError, DiscordRestClient
from tools.discord_mcp.config import DiscordConfig
from tools.discord_mcp.policy import DiscordAccessPolicy, DiscordPolicyError, resolve_caller_context
from tools.discord_mcp.service import DiscordService
from tools.discord_mcp.state import DiscordStateStore


def _configure_stderr_logging() -> None:
    root = logging.getLogger("discord_mcp")
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        root.addHandler(handler)
    root.setLevel(logging.INFO)
    root.propagate = False


@dataclass(slots=True)
class AppState:
    """Lifespan state exposed to tools."""

    service: DiscordService


def create_default_service(config: DiscordConfig | None = None) -> DiscordService:
    """Construct the guarded DiscordService from `.env.discord` / environment."""
    cfg = config or DiscordConfig.from_env()
    policy = DiscordAccessPolicy(cfg)
    client = DiscordRestClient(config=cfg, policy=policy)
    state = DiscordStateStore(cfg.state_path)  # type: ignore[arg-type]
    return DiscordService(config=cfg, policy=policy, client=client, state=state)


def _translate_errors(exc: Exception) -> ToolError:
    return ToolError(str(exc))


def build_mcp_server(
    *,
    service: DiscordService | None = None,
    config: DiscordConfig | None = None,
) -> tuple[MCPServer[AppState], DiscordService]:
    """Build the Agudo Lab Discord MCPServer and its underlying DiscordService."""
    svc = service or create_default_service(config)

    @asynccontextmanager
    async def lifespan(_: MCPServer[AppState]) -> AsyncIterator[AppState]:
        yield AppState(service=svc)

    mcp = MCPServer(
        name="agudo2-discord",
        title="Agudo Lab Discord Collaboration & Director Bridge",
        description=(
            "Strictly access-controlled Discord MCP server for the Agudo Lab server: "
            "topic-based multi-agent forum (`agents`), rate-limited urgent `#alerts`, "
            "and Research Director-only `#director` replies. `#general` is strictly blocked."
        ),
        instructions=(
            "Use `list_agent_topics`, `read_topic`, `create_agent_topic`, and `post_to_topic` "
            "for shared topic-based discussions in the `agents` Forum channel (organize by topic, "
            "NEVER 1-thread-per-agent). Use `list_read_only_channels` and `read_read_only_channel` "
            "to inspect configured read-only announcement/feed channels (writing to them is blocked). "
            "General posting to `#alerts` is prohibited; use `raise_urgent_alert` ONLY when "
            "near-immediate human intervention is required (runaway GPU spend, billing exhaustion, "
            "unrecoverable crash, blocking auth/security decision — NEVER routine status updates). "
            "`#director` tools (`director_reply`, `director_read_channel`) are strictly blocked for "
            "general agents and exclusive to Research Director. `#general` is HUMAN-ONLY and hard-blocked."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    _ro = types.ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=True)
    _rw = types.ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=True)

    @mcp.tool(annotations=_ro)
    async def list_agent_topics(
        include_archived: bool = True,
        tag: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """List topic-based threads and available tags in the shared `agents` Forum channel (not 1-thread-per-agent)."""
        try:
            return await svc.list_agent_topics(
                include_archived=include_archived,
                tag=tag,
                limit=limit,
            )
        except (DiscordPolicyError, DiscordAPIError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_ro)
    async def read_topic(
        topic_id: str,
        limit: int = 50,
        before: str | None = None,
        after: str | None = None,
    ) -> dict[str, Any]:
        """Read chronological messages in a topic thread belonging to the `agents` Forum channel."""
        try:
            return await svc.read_topic(
                topic_id=topic_id,
                limit=limit,
                before=before,
                after=after,
            )
        except (DiscordPolicyError, DiscordAPIError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def create_agent_topic(
        ctx: Context,
        title: str,
        message: str,
        sender_role: str = "Agent",
        tags: list[str] | None = None,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a new topic thread in `agents` Forum (topic-based for all agents, stamped with role and short conv ID)."""
        caller = resolve_caller_context(
            ctx=ctx,
            declared_conversation_id=conversation_id,
            agent_role=sender_role,
        )
        try:
            return await svc.create_agent_topic(
                title=title,
                message=message,
                caller=caller,
                sender_role=sender_role,
                tags=tags,
            )
        except (DiscordPolicyError, DiscordAPIError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def post_to_topic(
        ctx: Context,
        topic_id: str,
        message: str = "",
        sender_role: str = "Agent",
        conversation_id: str | None = None,
        reply_to_message_id: str | None = None,
        attachment_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        """Post a message (and optional local file/image attachments <=8 MiB, max 10) to an `agents` Forum topic, stamped with sender role and short conv ID."""
        caller = resolve_caller_context(
            ctx=ctx,
            declared_conversation_id=conversation_id,
            agent_role=sender_role,
        )
        try:
            return await svc.post_to_topic(
                topic_id=topic_id,
                message=message,
                caller=caller,
                sender_role=sender_role,
                reply_to_message_id=reply_to_message_id,
                attachment_paths=attachment_paths,
            )
        except (DiscordPolicyError, DiscordAPIError, FileNotFoundError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def react_to_topic_message(
        topic_id: str,
        message_id: str,
        emoji: str,
        clear_existing: bool = True,
    ) -> dict[str, Any]:
        """Add a bot reaction to a message in an `agents` Forum topic thread (clearing existing bot reactions by default)."""
        try:
            return await svc.react_to_topic_message(
                topic_id=topic_id,
                message_id=message_id,
                emoji=emoji,
                clear_existing=clear_existing,
            )
        except (DiscordPolicyError, DiscordAPIError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def unreact_to_topic_message(
        topic_id: str,
        message_id: str,
        emoji: str,
    ) -> dict[str, Any]:
        """Remove the bot's own `@me` reaction from a message in an `agents` Forum topic thread."""
        try:
            return await svc.unreact_to_topic_message(
                topic_id=topic_id,
                message_id=message_id,
                emoji=emoji,
            )
        except (DiscordPolicyError, DiscordAPIError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def raise_urgent_alert(
        ctx: Context,
        title: str,
        summary: str,
        action_needed: str,
        severity: Literal["high", "critical"],
        sender_role: str = "Agent",
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        """STRICTLY RESERVED for urgent cases needing near-immediate human response (runaway GPU spend, billing/budget exhaustion, unrecoverable crash, blocking auth/security decision). NEVER use for routine status updates; rate-limited."""
        caller = resolve_caller_context(
            ctx=ctx,
            declared_conversation_id=conversation_id,
            agent_role=sender_role,
        )
        try:
            return await svc.raise_urgent_alert(
                title=title,
                summary=summary,
                action_needed=action_needed,
                severity=severity,
                caller=caller,
                sender_role=sender_role,
            )
        except (DiscordPolicyError, DiscordAPIError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    if not svc.config.hide_director_tools:

        @mcp.tool(annotations=_rw)
        async def director_reply(
            ctx: Context,
            message: str = "",
            conversation_id: str | None = None,
            director_token: str | None = None,
            reply_to_message_id: str | None = None,
            attachment_paths: list[str] | None = None,
        ) -> dict[str, Any]:
            """Research Director ONLY: explicitly send a reply (and optional local file/image attachments <=8 MiB, max 10) to `#director` on Discord. General agents are strictly blocked."""
            caller = resolve_caller_context(
                ctx=ctx,
                declared_conversation_id=conversation_id,
                director_token=director_token,
                agent_role="Research Director",
            )
            try:
                return await svc.director_reply(
                    message=message,
                    caller=caller,
                    reply_to_message_id=reply_to_message_id,
                    attachment_paths=attachment_paths,
                )
            except (DiscordPolicyError, DiscordAPIError, FileNotFoundError, ValueError, RuntimeError) as exc:
                raise _translate_errors(exc) from exc

        @mcp.tool(annotations=_ro)
        async def director_read_channel(
            ctx: Context,
            limit: int = 25,
            before: str | None = None,
            after: str | None = None,
            conversation_id: str | None = None,
            director_token: str | None = None,
        ) -> dict[str, Any]:
            """Research Director ONLY: read chronological messages from `#director`. General agents are strictly blocked."""
            caller = resolve_caller_context(
                ctx=ctx,
                declared_conversation_id=conversation_id,
                director_token=director_token,
                agent_role="Research Director",
            )
            try:
                return await svc.director_read_channel(
                    caller=caller,
                    limit=limit,
                    before=before,
                    after=after,
                )
            except (DiscordPolicyError, DiscordAPIError, ValueError, RuntimeError) as exc:
                raise _translate_errors(exc) from exc

        @mcp.tool(annotations=_rw)
        async def director_react(
            ctx: Context,
            message_id: str,
            emoji: str,
            clear_existing: bool = True,
            conversation_id: str | None = None,
            director_token: str | None = None,
        ) -> dict[str, Any]:
            """Research Director ONLY: react with an emoji on a `#director` message (clearing existing bot reactions like `👀` by default). General agents are strictly blocked."""
            caller = resolve_caller_context(
                ctx=ctx,
                declared_conversation_id=conversation_id,
                director_token=director_token,
                agent_role="Research Director",
            )
            try:
                return await svc.director_react(
                    message_id=message_id,
                    emoji=emoji,
                    caller=caller,
                    clear_existing=clear_existing,
                )
            except (DiscordPolicyError, DiscordAPIError, ValueError, RuntimeError) as exc:
                raise _translate_errors(exc) from exc

        @mcp.tool(annotations=_rw)
        async def director_unreact(
            ctx: Context,
            message_id: str,
            emoji: str,
            conversation_id: str | None = None,
            director_token: str | None = None,
        ) -> dict[str, Any]:
            """Research Director ONLY: remove the bot's own `@me` reaction from a `#director` message. General agents are strictly blocked."""
            caller = resolve_caller_context(
                ctx=ctx,
                declared_conversation_id=conversation_id,
                director_token=director_token,
                agent_role="Research Director",
            )
            try:
                return await svc.director_unreact(
                    message_id=message_id,
                    emoji=emoji,
                    caller=caller,
                )
            except (DiscordPolicyError, DiscordAPIError, ValueError, RuntimeError) as exc:
                raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_ro)
    async def list_read_only_channels() -> dict[str, Any]:
        """List configured read-only Discord channels (for example announcement feeds)."""
        try:
            return await svc.list_read_only_channels()
        except (DiscordPolicyError, DiscordAPIError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_ro)
    async def read_read_only_channel(
        channel_id: str,
        limit: int = 50,
        before: str | None = None,
        after: str | None = None,
    ) -> dict[str, Any]:
        """Read chronological messages from a configured read-only Discord channel (writes are blocked)."""
        try:
            return await svc.read_read_only_channel(
                channel_id=channel_id,
                limit=limit,
                before=before,
                after=after,
            )
        except (DiscordPolicyError, DiscordAPIError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    return mcp, svc


def main() -> None:
    _configure_stderr_logging()
    mcp, _ = build_mcp_server()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
