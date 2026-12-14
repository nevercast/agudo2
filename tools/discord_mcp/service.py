"""Core Discord MCP domain service implementing strict channel isolation and topic collaboration."""
from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Literal

import anyio

from tools.discord_mcp.client import (
    AttachmentFile,
    DiscordAPIError,
    DiscordRestClient,
    load_attachment_files,
    normalize_reaction_emoji,
)
from tools.discord_mcp.config import DiscordConfig, normalize_snowflake
from tools.discord_mcp.policy import (
    FORUM_CHANNEL_TYPE,
    AlertPolicyError,
    AlertRateLimitError,
    CallerContext,
    ChannelAccessDeniedError,
    DiscordAccessPolicy,
)
from tools.discord_mcp.state import DiscordStateStore

logger = logging.getLogger("discord_mcp.service")

DISCORD_MAX_CONTENT = 2000
DISCORD_MAX_TOPIC_TITLE = 100
DISCORD_MAX_APPLIED_TAGS = 5
EYES_EMOJI = "\U0001f440"
URGENT_SEVERITIES = frozenset({"high", "critical"})

_SEVERITY_COLORS = {
    "high": 0xF59E0B,
    "critical": 0xDC2626,
}


def chunk_discord_message(text: str, *, max_len: int = DISCORD_MAX_CONTENT, max_chunks: int = 5) -> list[str]:
    """Split a long message cleanly into <=2000 char Discord chunks with continuation tags."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Message content cannot be empty.")
    if len(stripped) <= max_len:
        return [stripped]

    # Reserve space for continuation tag like "\n[cont. 2/5]"
    reserve = 16
    budget = max(200, max_len - reserve)
    raw_chunks: list[str] = []
    remaining = stripped

    while remaining:
        if len(remaining) <= max_len and (not raw_chunks or len(remaining) <= budget):
            raw_chunks.append(remaining)
            break

        window = remaining[:budget]
        split_at = max(window.rfind("\n\n"), window.rfind("\n"), window.rfind(" "))
        if split_at < budget // 3:
            split_at = budget

        chunk = remaining[:split_at].rstrip()
        if not chunk:
            chunk = remaining[:budget]
            split_at = len(chunk)
        raw_chunks.append(chunk)
        remaining = remaining[split_at:].lstrip()

        if len(raw_chunks) >= max_chunks and remaining:
            raise ValueError(
                f"Message exceeds maximum allowed length ({len(raw_chunks)}+ chunks > max {max_chunks} chunks; "
                f"~{max_chunks * budget} chars). Please summarize instead of dumping raw logs."
            )

    if len(raw_chunks) == 1:
        return raw_chunks

    total = len(raw_chunks)
    return [
        f"{chunk}\n[part {idx}/{total}]" if idx > 1 else f"{chunk}\n[part 1/{total}]"
        for idx, chunk in enumerate(raw_chunks, start=1)
    ]


def _format_stamp(sender_role: str, caller: CallerContext) -> str:
    clean_role = re.sub(r"[\r\n*`]+", " ", sender_role).strip() or "Agent"
    return f"**[Agent: {clean_role} | conv:{caller.short_conversation_id}]**"


def _truncate(text: str, limit: int) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def _summarize_message(msg: Mapping[str, Any]) -> dict[str, Any]:
    author = msg.get("author") or {}
    attachments = [
        {
            "filename": att.get("filename"),
            "url": att.get("url"),
            "size": att.get("size"),
        }
        for att in (msg.get("attachments") or [])
    ]
    embeds = [
        {
            "title": emb.get("title"),
            "description": emb.get("description"),
        }
        for emb in (msg.get("embeds") or [])
    ]
    ref = msg.get("message_reference") or {}
    return {
        "id": str(msg.get("id") or ""),
        "timestamp": msg.get("timestamp"),
        "edited_timestamp": msg.get("edited_timestamp"),
        "author": {
            "id": str(author.get("id") or ""),
            "username": author.get("username"),
            "global_name": author.get("global_name"),
            "bot": bool(author.get("bot", False)),
        },
        "content": msg.get("content") or "",
        "attachments": attachments,
        "embeds": embeds,
        "referenced_message_id": str(ref["message_id"]) if ref.get("message_id") else None,
    }


def _summarize_topic(thread: Mapping[str, Any], tag_map: Mapping[str, str]) -> dict[str, Any]:
    meta = thread.get("thread_metadata") or {}
    applied_ids = [str(tid) for tid in (thread.get("applied_tags") or [])]
    return {
        "id": str(thread.get("id") or ""),
        "title": thread.get("name") or "",
        "parent_id": str(thread.get("parent_id") or ""),
        "tag_ids": applied_ids,
        "tags": [tag_map.get(tid, tid) for tid in applied_ids],
        "archived": bool(meta.get("archived", False)),
        "locked": bool(meta.get("locked", False)),
        "message_count": thread.get("message_count"),
        "total_message_sent": thread.get("total_message_sent"),
        "last_message_id": str(thread["last_message_id"]) if thread.get("last_message_id") else None,
        "create_timestamp": meta.get("create_timestamp"),
    }


class DiscordService:
    """High-level operations for Agudo Lab Discord channels and policy enforcement."""

    def __init__(
        self,
        *,
        config: DiscordConfig,
        policy: DiscordAccessPolicy,
        client: DiscordRestClient,
        state: DiscordStateStore,
    ) -> None:
        self.config = config
        self.policy = policy
        self.client = client
        self.state = state
        self._alert_lock = anyio.Lock()

    async def _fetch_forum_meta(self) -> tuple[str, str, list[dict[str, Any]]]:
        forum_id = self.policy.assert_forum_channel_target(self.config.agents_forum_id)
        forum = await self.client.get_channel(forum_id)
        self.policy.assert_not_general(forum.get("id"), channel_name=forum.get("name"))
        if forum.get("type") != FORUM_CHANNEL_TYPE:
            raise ChannelAccessDeniedError(
                f"Configured AGENTS_FORUM_ID ({forum_id}) has Discord channel type {forum.get('type')!r}, "
                f"expected Forum channel ({FORUM_CHANNEL_TYPE})."
            )
        guild_id = self.config.guild_id or str(forum.get("guild_id") or "")
        if not guild_id:
            raise ChannelAccessDeniedError(f"Could not resolve guild_id for forum {forum_id}.")
        if self.config.guild_id and str(forum.get("guild_id") or "") != self.config.guild_id:
            raise ChannelAccessDeniedError("Configured AGENTS_FORUM_ID does not belong to DISCORD_GUILD_ID.")
        tags = list(forum.get("available_tags") or [])
        return forum_id, guild_id, tags

    def _resolve_forum_tags(
        self,
        requested: list[str] | None,
        available_tags: list[dict[str, Any]],
    ) -> tuple[list[str], list[str]]:
        if not requested:
            return [], []
        if len(requested) > DISCORD_MAX_APPLIED_TAGS:
            raise ValueError(f"At most {DISCORD_MAX_APPLIED_TAGS} forum tags may be applied per topic.")

        by_id = {str(t["id"]): str(t.get("name") or t["id"]) for t in available_tags if t.get("id")}
        by_name = {
            str(t["name"]).strip().lower(): (str(t["id"]), str(t["name"]))
            for t in available_tags
            if t.get("id") and t.get("name")
        }

        resolved_ids: list[str] = []
        resolved_names: list[str] = []
        unknown: list[str] = []

        for raw in requested:
            key = str(raw).strip()
            if not key:
                continue
            if key in by_id:
                tid, tname = key, by_id[key]
            elif key.lower() in by_name:
                tid, tname = by_name[key.lower()]
            else:
                unknown.append(key)
                continue
            if tid not in resolved_ids:
                resolved_ids.append(tid)
                resolved_names.append(tname)

        if unknown:
            valid = sorted(by_id.values())
            raise ValueError(
                f"Unknown forum tag(s): {', '.join(unknown)}. Available tags on agents forum: {valid}"
            )
        return resolved_ids, resolved_names

    async def list_agent_topics(
        self,
        *,
        include_archived: bool = True,
        tag: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """List topic-based threads in the shared `agents` Forum channel."""
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100.")
        forum_id, guild_id, available_tags = await self._fetch_forum_meta()
        tag_map = {str(t["id"]): str(t.get("name") or t["id"]) for t in available_tags if t.get("id")}

        filter_tag_ids: set[str] = set()
        if tag and tag.strip():
            ids, _ = self._resolve_forum_tags([tag.strip()], available_tags)
            filter_tag_ids = set(ids)

        active_resp = await self.client.get_active_guild_threads(guild_id)
        merged: dict[str, dict[str, Any]] = {}
        for thread in active_resp.get("threads") or []:
            if str(thread.get("parent_id") or "") == forum_id:
                merged[str(thread["id"])] = thread

        if include_archived:
            arch_resp = await self.client.get_archived_public_threads(forum_id, limit=min(100, max(limit, 50)))
            for thread in arch_resp.get("threads") or []:
                if str(thread.get("parent_id") or "") == forum_id:
                    merged.setdefault(str(thread["id"]), thread)

        topics = [_summarize_topic(t, tag_map) for t in merged.values()]
        if filter_tag_ids:
            topics = [t for t in topics if filter_tag_ids.intersection(t["tag_ids"])]

        def _sort_key(item: dict[str, Any]) -> tuple[int, int]:
            last_id = item.get("last_message_id") or item.get("id") or "0"
            try:
                return (0 if not item["archived"] else 1, -int(last_id))
            except ValueError:
                return (0 if not item["archived"] else 1, 0)

        topics.sort(key=_sort_key)
        topics = topics[:limit]
        return {
            "forum_id": forum_id,
            "available_tags": [
                {"id": str(t["id"]), "name": t.get("name", ""), "moderated": bool(t.get("moderated", False))}
                for t in available_tags
                if t.get("id")
            ],
            "count": len(topics),
            "topics": topics,
        }

    async def _fetch_verified_topic(self, topic_id: str) -> dict[str, Any]:
        candidate = self.policy.assert_topic_candidate_id(topic_id)
        channel_obj = await self.client.get_channel(candidate)
        self.policy.assert_verified_forum_topic(channel_obj)
        return channel_obj

    async def read_topic(
        self,
        *,
        topic_id: str,
        limit: int = 50,
        before: str | None = None,
        after: str | None = None,
    ) -> dict[str, Any]:
        """Read messages in an existing topic thread inside the `agents` Forum channel."""
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100.")
        forum_id, _, available_tags = await self._fetch_forum_meta()
        tag_map = {str(t["id"]): str(t.get("name") or t["id"]) for t in available_tags if t.get("id")}
        thread = await self._fetch_verified_topic(topic_id)
        verified_topic_id = str(thread["id"])

        norm_before = normalize_snowflake(before, field_name="before") if before else None
        norm_after = normalize_snowflake(after, field_name="after") if after else None

        raw_messages = await self.client.get_messages(
            verified_topic_id,
            limit=limit,
            before=norm_before or None,
            after=norm_after or None,
            verified_parent_id=forum_id,
        )
        # Sort oldest -> newest so agents read chronologically.
        raw_messages.sort(key=lambda m: int(m["id"]) if str(m.get("id", "")).isdigit() else 0)
        return {
            "topic": _summarize_topic(thread, tag_map),
            "count": len(raw_messages),
            "messages": [_summarize_message(m) for m in raw_messages],
        }

    async def create_agent_topic(
        self,
        *,
        title: str,
        message: str,
        caller: CallerContext,
        sender_role: str = "Agent",
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Create a new topic-based discussion thread in the `agents` Forum channel."""
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Topic title cannot be empty.")
        if len(clean_title) > DISCORD_MAX_TOPIC_TITLE:
            raise ValueError(
                f"Topic title exceeds Discord {DISCORD_MAX_TOPIC_TITLE}-character limit ({len(clean_title)})."
            )
        if not message.strip():
            raise ValueError("Initial topic message cannot be empty.")

        forum_id, _, available_tags = await self._fetch_forum_meta()
        tag_ids, tag_names = self._resolve_forum_tags(tags, available_tags)

        stamped = f"{_format_stamp(sender_role, caller)}\n{message.strip()}"
        chunks = chunk_discord_message(stamped, max_chunks=self.config.max_chunks_per_message)

        thread = await self.client.create_forum_thread(
            forum_id,
            name=clean_title,
            content=chunks[0],
            applied_tags=tag_ids or None,
            allowed_mentions={"parse": []},
        )
        topic_id = str(thread["id"])
        sent_ids: list[str] = []
        if isinstance(thread.get("message"), dict) and thread["message"].get("id"):
            sent_ids.append(str(thread["message"]["id"]))
        elif thread.get("last_message_id"):
            sent_ids.append(str(thread["last_message_id"]))

        for extra in chunks[1:]:
            posted = await self.client.send_message(
                topic_id,
                content=extra,
                allowed_mentions={"parse": []},
                verified_parent_id=forum_id,
            )
            if posted.get("id"):
                sent_ids.append(str(posted["id"]))

        return {
            "topic_id": topic_id,
            "forum_id": forum_id,
            "title": clean_title,
            "tags": tag_names,
            "tag_ids": tag_ids,
            "sender_role": sender_role.strip() or "Agent",
            "conversation_id_short": caller.short_conversation_id,
            "chunks_sent": len(chunks),
            "message_ids": sent_ids,
        }

    async def _resolve_reply_reference(
        self,
        channel_id: str,
        reply_to_message_id: str | None,
        *,
        verified_parent_id: str | None = None,
    ) -> tuple[str | None, dict[str, Any] | None]:
        """Return `(norm_ref, discord_message_reference)`, omitting Discord reply link if `norm_ref` is already latest."""
        if not reply_to_message_id or not reply_to_message_id.strip():
            return None, None
        norm_ref = normalize_snowflake(
            reply_to_message_id,
            field_name="reply_to_message_id",
            required=True,
        )
        try:
            recent = await self.client.get_messages(
                channel_id,
                limit=1,
                verified_parent_id=verified_parent_id,
            )
            if recent:
                latest = max(
                    recent,
                    key=lambda m: int(m["id"]) if str(m.get("id", "")).isdigit() else 0,
                )
                if str(latest.get("id") or "") == norm_ref:
                    return norm_ref, None
        except DiscordAPIError as exc:
            logger.debug("Unable to inspect latest message in %s before reply: %s", channel_id, exc)
        return norm_ref, {"message_id": norm_ref, "fail_if_not_exists": False}

    async def _send_chunked_messages(
        self,
        channel_id: str,
        chunks: list[str],
        *,
        message_reference: dict[str, Any] | None = None,
        attachments: list[AttachmentFile] | None = None,
        verified_parent_id: str | None = None,
    ) -> list[str]:
        if not chunks:
            if not attachments:
                return []
            posted = await self.client.send_message(
                channel_id,
                content=None,
                allowed_mentions={"parse": []},
                message_reference=message_reference,
                attachments=attachments,
                verified_parent_id=verified_parent_id,
            )
            return [str(posted["id"])] if posted.get("id") else []

        message_ids: list[str] = []
        last_idx = len(chunks) - 1
        for idx, chunk in enumerate(chunks):
            posted = await self.client.send_message(
                channel_id,
                content=chunk,
                allowed_mentions={"parse": []},
                message_reference=message_reference if idx == 0 else None,
                attachments=attachments if (attachments and idx == last_idx) else None,
                verified_parent_id=verified_parent_id,
            )
            if posted.get("id"):
                message_ids.append(str(posted["id"]))
        return message_ids

    async def post_to_topic(
        self,
        *,
        topic_id: str,
        message: str = "",
        caller: CallerContext,
        sender_role: str = "Agent",
        reply_to_message_id: str | None = None,
        attachment_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        """Post a stamped reply (with optional file attachments) to an `agents` Forum topic."""
        forum_id, _, _ = await self._fetch_forum_meta()
        thread = await self._fetch_verified_topic(topic_id)
        verified_topic_id = str(thread["id"])

        meta = thread.get("thread_metadata") or {}
        if meta.get("locked"):
            raise ChannelAccessDeniedError(f"Topic {verified_topic_id} is locked by moderators.")

        attachments = load_attachment_files(attachment_paths)
        body_text = message.strip()
        if not body_text and not attachments:
            raise ValueError("Message content or attachment_paths must be non-empty.")

        if meta.get("archived"):
            await self.client.patch_channel(
                verified_topic_id,
                {"archived": False},
                verified_parent_id=forum_id,
            )

        norm_ref, ref = await self._resolve_reply_reference(
            verified_topic_id,
            reply_to_message_id,
            verified_parent_id=forum_id,
        )

        stamp = _format_stamp(sender_role, caller)
        stamped = f"{stamp}\n{body_text}" if body_text else stamp
        chunks = chunk_discord_message(stamped, max_chunks=self.config.max_chunks_per_message)

        message_ids = await self._send_chunked_messages(
            verified_topic_id,
            chunks,
            message_reference=ref,
            attachments=attachments,
            verified_parent_id=forum_id,
        )

        eyes_cleared = await self._clear_pending_eyes(
            verified_topic_id,
            target_message_id=norm_ref,
            verified_parent_id=forum_id,
            topic_id=verified_topic_id,
        )

        return {
            "topic_id": verified_topic_id,
            "title": thread.get("name") or "",
            "sender_role": sender_role.strip() or "Agent",
            "conversation_id_short": caller.short_conversation_id,
            "chunks_sent": len(chunks),
            "message_ids": message_ids,
            "attachments": [att.filename for att in attachments],
            "reply_reference_used": ref is not None,
            "eyes_cleared_message_ids": eyes_cleared,
        }

    async def react_to_topic_message(
        self,
        *,
        topic_id: str,
        message_id: str,
        emoji: str,
        clear_existing: bool = True,
    ) -> dict[str, Any]:
        """Add a bot reaction to a message in an `agents` Forum topic thread."""
        forum_id, _, _ = await self._fetch_forum_meta()
        thread = await self._fetch_verified_topic(topic_id)
        verified_topic_id = str(thread["id"])
        norm_msg_id = normalize_snowflake(message_id, field_name="message_id", required=True)
        clean_emoji = normalize_reaction_emoji(emoji)

        cleared_reactions: list[str] = []
        if clear_existing:
            cleared_reactions = await self._clear_existing_bot_reactions(
                verified_topic_id,
                norm_msg_id,
                keep_emoji=clean_emoji,
                verified_parent_id=forum_id,
                topic_id=verified_topic_id,
            )

        await self.client.add_reaction(
            verified_topic_id,
            norm_msg_id,
            clean_emoji,
            verified_parent_id=forum_id,
        )

        return {
            "topic_id": verified_topic_id,
            "message_id": norm_msg_id,
            "emoji": clean_emoji,
            "cleared_reactions": cleared_reactions,
        }

    async def unreact_to_topic_message(
        self,
        *,
        topic_id: str,
        message_id: str,
        emoji: str,
    ) -> dict[str, Any]:
        """Remove the bot's own `@me` reaction from a message in an `agents` Forum topic thread."""
        forum_id, _, _ = await self._fetch_forum_meta()
        thread = await self._fetch_verified_topic(topic_id)
        verified_topic_id = str(thread["id"])
        norm_msg_id = normalize_snowflake(message_id, field_name="message_id", required=True)
        clean_emoji = normalize_reaction_emoji(emoji)

        removed = await self.client.remove_own_reaction(
            verified_topic_id,
            norm_msg_id,
            clean_emoji,
            ignore_not_found=True,
            verified_parent_id=forum_id,
        )
        if clean_emoji == EYES_EMOJI:
            self.state.pop_pending_topic_eyes_message_ids(verified_topic_id, norm_msg_id)

        return {
            "topic_id": verified_topic_id,
            "message_id": norm_msg_id,
            "emoji": clean_emoji,
            "removed": removed,
        }

    async def raise_urgent_alert(
        self,
        *,
        title: str,
        summary: str,
        action_needed: str,
        severity: Literal["high", "critical"] | str,
        caller: CallerContext,
        sender_role: str = "Agent",
    ) -> dict[str, Any]:
        """Post a rate-limited urgent alert to `#alerts` when immediate human action is required."""
        alerts_id = self.policy.assert_alerts_channel_target()

        norm_severity = str(severity or "").strip().lower()
        if norm_severity not in URGENT_SEVERITIES:
            raise AlertPolicyError(
                f"Invalid alert severity {severity!r}. #alerts only accepts urgent severities "
                f"{sorted(URGENT_SEVERITIES)}; routine updates belong in the `agents` forum."
            )

        clean_title = title.strip()
        clean_summary = summary.strip()
        clean_action = action_needed.strip()
        if not clean_title or not clean_summary or not clean_action:
            raise AlertPolicyError(
                "raise_urgent_alert requires non-empty title, summary, and action_needed."
            )

        normalized_title = re.sub(r"\s+", " ", clean_title.lower())
        fingerprint_src = f"{norm_severity}|{normalized_title}"
        fingerprint = hashlib.sha256(fingerprint_src.encode("utf-8")).hexdigest()[:16]

        async with self._alert_lock:
            allowed, reason, retry_after_s = self.state.check_alert_rate_limit(
                fingerprint=fingerprint,
                max_per_window=self.config.alerts_rate_limit_max,
                window_s=self.config.alerts_rate_limit_window_s,
                min_cooldown_s=self.config.alerts_min_cooldown_s,
                dedupe_s=self.config.alerts_dedupe_seconds,
            )
            if not allowed:
                raise AlertRateLimitError(f"{reason} (retry_after_s={retry_after_s:.0f})")

            now_ts = self.state.now()
            timestamp_iso = datetime.fromtimestamp(now_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            clean_role = re.sub(r"[\r\n*`]+", " ", sender_role).strip() or "Agent"

            embed: dict[str, Any] = {
                "title": _truncate(f"[{norm_severity.upper()}] {clean_title}", 256),
                "description": _truncate(clean_summary, 3500),
                "color": _SEVERITY_COLORS[norm_severity],
                "fields": [
                    {
                        "name": "Action Needed",
                        "value": _truncate(clean_action, 1024),
                        "inline": False,
                    },
                    {
                        "name": "Reported By",
                        "value": f"{clean_role} (conv:{caller.short_conversation_id})",
                        "inline": True,
                    },
                    {
                        "name": "Severity",
                        "value": norm_severity.upper(),
                        "inline": True,
                    },
                ],
                "timestamp": timestamp_iso,
            }

            content = ""
            allowed_mentions: dict[str, Any] = {"parse": []}
            if (
                norm_severity == "critical"
                and self.config.alerts_ping_on_critical
                and self.config.allowed_user_ids
            ):
                uid = self.config.allowed_user_ids[0]
                content = f"<@{uid}> Urgent intervention required."
                allowed_mentions = {"parse": [], "users": [uid]}

            posted = await self.client.send_message(
                alerts_id,
                content=content or None,
                embeds=[embed],
                allowed_mentions=allowed_mentions,
            )

            self.state.record_alert(
                fingerprint=fingerprint,
                severity=norm_severity,
                title=clean_title,
                retention_s=max(
                    self.config.alerts_rate_limit_window_s,
                    self.config.alerts_min_cooldown_s,
                    self.config.alerts_dedupe_seconds,
                ),
            )

            return {
                "channel_id": alerts_id,
                "message_id": str(posted.get("id") or ""),
                "severity": norm_severity,
                "title": clean_title,
                "fingerprint": fingerprint,
                "timestamp": timestamp_iso,
                "pinged_user": bool(content),
            }

    @staticmethod
    def _extract_bot_reaction_emojis(message_obj: Mapping[str, Any]) -> list[str]:
        emojis: list[str] = []
        for entry in message_obj.get("reactions") or []:
            if not isinstance(entry, Mapping) or not entry.get("me"):
                continue
            emoji_obj = entry.get("emoji") or {}
            if not isinstance(emoji_obj, Mapping):
                continue
            name = str(emoji_obj.get("name") or "").strip()
            eid = str(emoji_obj.get("id") or "").strip()
            if not name:
                continue
            formatted = f"{name}:{eid}" if eid else name
            if formatted not in emojis:
                emojis.append(formatted)
        return emojis

    async def _clear_pending_eyes(
        self,
        channel_id: str,
        *,
        target_message_id: str | None = None,
        verified_parent_id: str | None = None,
        topic_id: str | None = None,
    ) -> list[str]:
        if topic_id is not None:
            target_ids = self.state.pop_pending_topic_eyes_message_ids(topic_id, target_message_id)
        else:
            target_ids = self.state.pop_pending_eyes_message_ids(target_message_id)
        cleared: list[str] = []
        for mid in target_ids:
            try:
                removed = await self.client.remove_own_reaction(
                    channel_id,
                    mid,
                    EYES_EMOJI,
                    ignore_not_found=True,
                    verified_parent_id=verified_parent_id,
                )
                if removed:
                    cleared.append(mid)
            except DiscordAPIError as exc:
                logger.warning("Failed clearing bot eyes reaction on %s: %s", mid, exc)
        return cleared

    async def _clear_existing_bot_reactions(
        self,
        channel_id: str,
        message_id: str,
        *,
        keep_emoji: str,
        verified_parent_id: str | None = None,
        topic_id: str | None = None,
    ) -> list[str]:
        candidates: list[str] = []
        try:
            msg_obj = await self.client.get_message(
                channel_id,
                message_id,
                verified_parent_id=verified_parent_id,
            )
            candidates.extend(self._extract_bot_reaction_emojis(msg_obj))
        except DiscordAPIError as exc:
            logger.warning("Failed inspecting existing reactions on %s: %s", message_id, exc)

        if keep_emoji != EYES_EMOJI:
            if topic_id is not None:
                self.state.pop_pending_topic_eyes_message_ids(topic_id, message_id)
            else:
                self.state.pop_pending_eyes_message_ids(message_id)
            if EYES_EMOJI not in candidates:
                candidates.append(EYES_EMOJI)

        cleared: list[str] = []
        for existing in candidates:
            if existing == keep_emoji:
                continue
            try:
                removed = await self.client.remove_own_reaction(
                    channel_id,
                    message_id,
                    existing,
                    ignore_not_found=True,
                    verified_parent_id=verified_parent_id,
                )
                if removed:
                    cleared.append(existing)
            except DiscordAPIError as exc:
                logger.warning("Failed removing existing reaction %r on %s: %s", existing, message_id, exc)
        return cleared

    async def director_reply(
        self,
        *,
        message: str = "",
        caller: CallerContext,
        reply_to_message_id: str | None = None,
        attachment_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        """Send an explicit Research Director reply (with optional file attachments) to `#director`."""
        verified_director_id = self.policy.authorize_director(caller)
        director_channel = self.policy.assert_director_channel_target()
        attachments = load_attachment_files(attachment_paths)
        body_text = message.strip()
        if not body_text and not attachments:
            raise ValueError("Reply message or attachment_paths must be non-empty.")

        norm_ref, ref = await self._resolve_reply_reference(
            director_channel,
            reply_to_message_id,
        )

        chunks = (
            chunk_discord_message(body_text, max_chunks=self.config.max_chunks_per_message)
            if body_text
            else []
        )
        message_ids = await self._send_chunked_messages(
            director_channel,
            chunks,
            message_reference=ref,
            attachments=attachments,
        )

        eyes_cleared = await self._clear_pending_eyes(
            director_channel,
            target_message_id=norm_ref,
        )

        return {
            "channel_id": director_channel,
            "director_conversation_id": verified_director_id,
            "chunks_sent": len(chunks) if chunks else (1 if attachments else 0),
            "message_ids": message_ids,
            "attachments": [att.filename for att in attachments],
            "reply_reference_used": ref is not None,
            "eyes_cleared_message_ids": eyes_cleared,
        }

    async def director_react(
        self,
        *,
        message_id: str,
        emoji: str,
        caller: CallerContext,
        clear_existing: bool = True,
    ) -> dict[str, Any]:
        """Add a bot reaction to a `#director` message (optionally clearing prior bot reactions)."""
        verified_director_id = self.policy.authorize_director(caller)
        director_channel = self.policy.assert_director_channel_target()
        norm_msg_id = normalize_snowflake(message_id, field_name="message_id", required=True)
        clean_emoji = normalize_reaction_emoji(emoji)

        cleared_reactions: list[str] = []
        if clear_existing:
            cleared_reactions = await self._clear_existing_bot_reactions(
                director_channel,
                norm_msg_id,
                keep_emoji=clean_emoji,
            )

        await self.client.add_reaction(director_channel, norm_msg_id, clean_emoji)

        return {
            "channel_id": director_channel,
            "director_conversation_id": verified_director_id,
            "message_id": norm_msg_id,
            "emoji": clean_emoji,
            "cleared_reactions": cleared_reactions,
        }

    async def director_unreact(
        self,
        *,
        message_id: str,
        emoji: str,
        caller: CallerContext,
    ) -> dict[str, Any]:
        """Remove the bot's own `@me` reaction from a `#director` message."""
        verified_director_id = self.policy.authorize_director(caller)
        director_channel = self.policy.assert_director_channel_target()
        norm_msg_id = normalize_snowflake(message_id, field_name="message_id", required=True)
        clean_emoji = normalize_reaction_emoji(emoji)

        removed = await self.client.remove_own_reaction(
            director_channel,
            norm_msg_id,
            clean_emoji,
            ignore_not_found=True,
        )
        if clean_emoji == EYES_EMOJI:
            self.state.pop_pending_eyes_message_ids(norm_msg_id)

        return {
            "channel_id": director_channel,
            "director_conversation_id": verified_director_id,
            "message_id": norm_msg_id,
            "emoji": clean_emoji,
            "removed": removed,
        }

    async def director_read_channel(
        self,
        *,
        caller: CallerContext,
        limit: int = 25,
        before: str | None = None,
        after: str | None = None,
    ) -> dict[str, Any]:
        """Read recent `#director` messages chronologically (strictly Director-only)."""
        verified_director_id = self.policy.authorize_director(caller)
        director_channel = self.policy.assert_director_channel_target()
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100.")

        norm_before = normalize_snowflake(before, field_name="before") if before else None
        norm_after = normalize_snowflake(after, field_name="after") if after else None

        raw_messages = await self.client.get_messages(
            director_channel,
            limit=limit,
            before=norm_before or None,
            after=norm_after or None,
        )
        raw_messages.sort(key=lambda m: int(m["id"]) if str(m.get("id", "")).isdigit() else 0)
        return {
            "channel_id": director_channel,
            "director_conversation_id": verified_director_id,
            "count": len(raw_messages),
            "messages": [_summarize_message(m) for m in raw_messages],
        }

    async def _fetch_read_only_channel_meta(self, channel_id: str) -> dict[str, Any]:
        """Validate a configured read-only channel and verify guild and #general isolation."""
        target_id = self.policy.assert_read_only_channel_target(channel_id)
        channel = await self.client.get_channel(target_id)
        self.policy.assert_not_general(channel.get("id"), channel_name=channel.get("name"))
        if self.config.guild_id and str(channel.get("guild_id") or "") != self.config.guild_id:
            raise ChannelAccessDeniedError(
                f"Read-only channel {target_id} does not belong to DISCORD_GUILD_ID."
            )
        return channel

    async def list_read_only_channels(self) -> dict[str, Any]:
        """List configured read-only Discord channels (for example announcement feeds)."""
        channels: list[dict[str, Any]] = []
        for cid in self.config.read_only_channel_ids:
            channel = await self._fetch_read_only_channel_meta(cid)
            channels.append(
                {
                    "id": str(channel.get("id") or cid),
                    "name": channel.get("name") or "",
                    "type": channel.get("type"),
                    "topic": channel.get("topic") or "",
                    "guild_id": str(channel.get("guild_id") or ""),
                    "last_message_id": (
                        str(channel["last_message_id"]) if channel.get("last_message_id") else None
                    ),
                }
            )
        return {
            "count": len(channels),
            "channels": channels,
        }

    async def read_read_only_channel(
        self,
        *,
        channel_id: str,
        limit: int = 50,
        before: str | None = None,
        after: str | None = None,
    ) -> dict[str, Any]:
        """Read messages chronologically from a configured read-only channel."""
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100.")

        channel = await self._fetch_read_only_channel_meta(channel_id)
        target_id = str(channel.get("id") or normalize_snowflake(channel_id, field_name="channel_id", required=True))
        norm_before = normalize_snowflake(before, field_name="before") if before else None
        norm_after = normalize_snowflake(after, field_name="after") if after else None

        raw_messages = await self.client.get_messages(
            target_id,
            limit=limit,
            before=norm_before or None,
            after=norm_after or None,
        )
        raw_messages.sort(key=lambda m: int(m["id"]) if str(m.get("id", "")).isdigit() else 0)
        return {
            "channel_id": target_id,
            "channel_name": channel.get("name") or "",
            "channel_type": channel.get("type"),
            "read_only": True,
            "count": len(raw_messages),
            "messages": [_summarize_message(m) for m in raw_messages],
        }
