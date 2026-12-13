"""Outbound-only discord.py Gateway bridge daemon for `#director` -> Antigravity."""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when run directly.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import discord

from tools.discord_mcp.bridge import AntigravityBridge, BridgeDeliveryError
from tools.discord_mcp.config import DiscordConfig, redact_secret
from tools.discord_mcp.policy import DiscordAccessPolicy
from tools.discord_mcp.state import DiscordStateStore

logger = logging.getLogger("discord_mcp.daemon")


def build_minimal_intents() -> discord.Intents:
    """Minimal text-only Gateway intents (no voice states, presences, or members)."""
    intents = discord.Intents.none()
    intents.guilds = True
    intents.guild_messages = True
    intents.message_content = True
    return intents


class DiscordBridgeBot(discord.Client):
    """Outbound-only discord.py client bridging allowlisted `#director` messages to Antigravity."""

    def __init__(
        self,
        *,
        config: DiscordConfig,
        policy: DiscordAccessPolicy | None = None,
        state: DiscordStateStore | None = None,
        bridge: AntigravityBridge | None = None,
        intents: discord.Intents | None = None,
        bot_user_id: int | str | None = None,
    ) -> None:
        super().__init__(intents=intents or build_minimal_intents())
        self.config = config
        self.policy = policy or DiscordAccessPolicy(config)
        self.state = state or DiscordStateStore(config.state_path)  # type: ignore[arg-type]
        self.bridge = bridge or AntigravityBridge(config=config)
        self._bot_user_id_override = str(bot_user_id) if bot_user_id is not None else None
        self._inflight_ids: set[str] = set()

    def _is_bot_mentioned(self, message: Any, content: str) -> bool:
        bot_id = self._bot_user_id_override or (
            str(self.user.id) if getattr(self, "user", None) is not None else None
        )
        if not bot_id:
            return False
        for user in getattr(message, "mentions", None) or ():
            if str(getattr(user, "id", "")) == bot_id:
                return True
        return f"<@{bot_id}>" in content or f"<@!{bot_id}>" in content

    async def on_ready(self) -> None:
        bot_tag = str(self.user) if self.user else "unknown"
        logger.info(
            "Connected to Discord Gateway as %s (director_channel=%s, target_conv=%s)",
            bot_tag,
            self.config.director_channel_id or "<unset>",
            self.config.primary_director_conversation_id,
        )
        # Validate channel names never conflict with #general without reading any messages.
        for guild in self.guilds:
            if self.config.guild_id and str(guild.id) != self.config.guild_id:
                continue
            for cid_name, cid in (
                ("agents_forum", self.config.agents_forum_id),
                ("director", self.config.director_channel_id),
                ("alerts", self.config.alerts_channel_id),
            ):
                if not cid:
                    continue
                ch = guild.get_channel(int(cid))
                if ch is not None and getattr(ch, "name", "").strip().lower() == "general":
                    logger.error(
                        "MISCONFIGURATION: %s (%s) is named #general! Closing bot immediately.",
                        cid_name,
                        cid,
                    )
                    await self.close()
                    return

    async def handle_inbound_message(self, message: Any) -> bool:
        """Process one Discord message event; returns True iff injected into Antigravity."""
        author = getattr(message, "author", None)
        channel = getattr(message, "channel", None)
        guild = getattr(message, "guild", None)
        content = str(getattr(message, "content", "") or "")
        bot_mentioned = self._is_bot_mentioned(message, content)

        route, reason = self.policy.authorize_inbound_event(
            guild_id=getattr(guild, "id", None),
            channel_id=getattr(channel, "id", None),
            user_id=getattr(author, "id", None),
            is_bot=bool(getattr(author, "bot", False)),
            channel_name=getattr(channel, "name", None),
            parent_id=getattr(channel, "parent_id", None),
            bot_mentioned=bot_mentioned,
        )
        if route is None:
            if reason == "blocked_unauthorized_user":
                logger.warning(
                    "Ignored unauthorized user %s on %s (%s).",
                    getattr(author, "id", "?"),
                    getattr(channel, "name", "?"),
                    getattr(channel, "id", "?"),
                )
            return False

        msg_id = str(getattr(message, "id", "") or "")
        if msg_id:
            already_done = (
                self.state.is_director_message_processed(msg_id)
                if route == "director"
                else self.state.is_forum_message_processed(msg_id)
            )
            if already_done or msg_id in self._inflight_ids:
                logger.debug("Skipping duplicate %s message %s", route, msg_id)
                return False

        attachments = [
            (str(getattr(att, "filename", "attachment")), str(getattr(att, "url", "")))
            for att in (getattr(message, "attachments", None) or ())
            if getattr(att, "url", None)
        ]
        if not content.strip() and not attachments:
            return False

        author_name = (
            getattr(author, "display_name", None)
            or getattr(author, "global_name", None)
            or getattr(author, "name", None)
            or "Operator"
        )
        author_id = str(getattr(author, "id", ""))
        channel_id = str(getattr(channel, "id", "") or "")
        channel_name = str(getattr(channel, "name", "") or "topic")

        add_eyes = bool(self.config.bridge_ack_reactions and self.config.bridge_eyes_reaction)
        if msg_id:
            self._inflight_ids.add(msg_id)
        try:
            if route == "director":
                result = await self.bridge.deliver_director_message(
                    author_name=str(author_name),
                    author_id=author_id,
                    content=content,
                    attachments=attachments,
                    message_id=msg_id or None,
                )
                if msg_id:
                    self.state.mark_director_message_processed(
                        msg_id,
                        mark_pending_eyes=add_eyes,
                    )
            else:
                result = await self.bridge.deliver_forum_mention(
                    topic_id=channel_id,
                    topic_title=channel_name,
                    author_name=str(author_name),
                    author_id=author_id,
                    content=content,
                    attachments=attachments,
                    message_id=msg_id or None,
                )
                if msg_id:
                    self.state.mark_forum_message_processed(
                        channel_id,
                        msg_id,
                        mark_pending_eyes=add_eyes,
                    )
            logger.info(
                "Delivered %s message %s -> conv=%s (mode=%s)",
                route,
                msg_id or "<unknown>",
                result.conversation_id,
                result.mode,
            )
            if add_eyes and hasattr(message, "add_reaction"):
                try:
                    await message.add_reaction("\U0001f440")
                except Exception:
                    pass
            return True
        except BridgeDeliveryError as exc:
            logger.error(
                "Failed delivering %s message %s: %s",
                route,
                msg_id or "<unknown>",
                redact_secret(
                    str(exc),
                    self.config.bot_token,
                    self.config.resolve_director_auth_token(),
                ),
            )
            if self.config.bridge_ack_reactions and hasattr(message, "add_reaction"):
                try:
                    await message.add_reaction("\u26a0\ufe0f")
                except Exception:
                    pass
            return False
        finally:
            if msg_id:
                self._inflight_ids.discard(msg_id)

    async def on_message(self, message: discord.Message) -> None:
        await self.handle_inbound_message(message)


def _validate_daemon_config(config: DiscordConfig) -> None:
    config.require_bot_token()
    if not config.director_channel_id:
        raise RuntimeError("DISCORD_DIRECTOR_CHANNEL_ID is required to run the #director bridge daemon.")
    if not config.allowed_user_ids:
        raise RuntimeError(
            "DISCORD_USER_ID is required for the #director inbound allowlist (fail-closed)."
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the outbound-only Agudo Lab Discord #director bridge daemon."
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional path to .env.discord config file.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration and agentapi availability, then exit without connecting.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = DiscordConfig.from_env(env_file=args.env_file)
    _validate_daemon_config(config)

    if args.check:
        from tools.discord_mcp.bridge import resolve_agentapi_prefix

        prefix = resolve_agentapi_prefix(config.agentapi_exe)
        print(
            f"Config OK | director_channel={config.director_channel_id} | "
            f"director_conv={config.primary_director_conversation_id} | "
            f"allowed_users={list(config.allowed_user_ids)} | agentapi={prefix}"
        )
        return

    bot = DiscordBridgeBot(config=config)
    asyncio.run(bot.start(config.require_bot_token()))


if __name__ == "__main__":
    main()
