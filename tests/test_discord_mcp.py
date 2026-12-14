"""Unit and MCP integration tests for tools/discord_mcp."""
from __future__ import annotations

import asyncio
import copy
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote

import anyio
import discord
import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp.shared.memory import create_client_server_memory_streams
from mcp.types import RequestParamsMeta

from tools.discord_mcp import (
    DEFAULT_DIRECTOR_CONVERSATION_ID,
    AlertPolicyError,
    AlertRateLimitError,
    AntigravityBridge,
    BridgeDeliveryError,
    CallerContext,
    ChannelAccessDeniedError,
    DirectorAccessDeniedError,
    DiscordAccessPolicy,
    DiscordBridgeBot,
    DiscordConfig,
    DiscordRestClient,
    DiscordService,
    DiscordStateStore,
    GeneralChannelBlockedError,
    build_mcp_server,
    build_minimal_intents,
    chunk_discord_message,
    format_inbound_discord_message,
    format_inbound_forum_mention,
    redact_secret,
    resolve_agentapi_prefix,
    resolve_caller_context,
)

GUILD_ID = "111111111111111111"
USER_ID = "222222222222222222"
OTHER_USER_ID = "222222222222222999"
GENERAL_ID = "333333333333333333"
FORUM_ID = "444444444444444444"
DIRECTOR_CH_ID = "555555555555555555"
ALERTS_CH_ID = "666666666666666666"
TOPIC_1_ID = "777777777777777771"
TOPIC_2_ID = "777777777777777772"
GENERAL_THREAD_ID = "888888888888888881"
UNKNOWN_CH_ID = "999999999999999991"
READ_ONLY_ANNOUNCEMENTS_ID = "1581953414076563466"

TAG_TRAINING_ID = "101010101010101010"
TAG_EVAL_ID = "101010101010101011"


class VirtualClock:
    def __init__(self, start: float = 1_750_000_000.0) -> None:
        self.now_ts = start

    def __call__(self) -> float:
        return self.now_ts

    def advance(self, seconds: float) -> float:
        self.now_ts += seconds
        return self.now_ts


class FakeDiscordTransport:
    """In-memory mock Discord REST v10 API server."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []
        self.channels: dict[str, dict[str, Any]] = {
            GENERAL_ID: {
                "id": GENERAL_ID,
                "guild_id": GUILD_ID,
                "name": "general",
                "type": 0,
            },
            FORUM_ID: {
                "id": FORUM_ID,
                "guild_id": GUILD_ID,
                "name": "agents",
                "type": 15,
                "available_tags": [
                    {"id": TAG_TRAINING_ID, "name": "training", "moderated": False},
                    {"id": TAG_EVAL_ID, "name": "eval", "moderated": False},
                ],
            },
            DIRECTOR_CH_ID: {
                "id": DIRECTOR_CH_ID,
                "guild_id": GUILD_ID,
                "name": "director",
                "type": 0,
            },
            ALERTS_CH_ID: {
                "id": ALERTS_CH_ID,
                "guild_id": GUILD_ID,
                "name": "alerts",
                "type": 0,
            },
            TOPIC_1_ID: {
                "id": TOPIC_1_ID,
                "guild_id": GUILD_ID,
                "parent_id": FORUM_ID,
                "name": "Gen5 PPO hyperparams",
                "type": 11,
                "applied_tags": [TAG_TRAINING_ID],
                "message_count": 2,
                "total_message_sent": 2,
                "last_message_id": "900000000000000002",
                "thread_metadata": {
                    "archived": False,
                    "locked": False,
                    "create_timestamp": "2026-12-13T01:00:00Z",
                },
            },
            TOPIC_2_ID: {
                "id": TOPIC_2_ID,
                "guild_id": GUILD_ID,
                "parent_id": FORUM_ID,
                "name": "8-anchor gauntlet drift",
                "type": 11,
                "applied_tags": [TAG_EVAL_ID],
                "message_count": 1,
                "total_message_sent": 1,
                "last_message_id": "900000000000000003",
                "thread_metadata": {
                    "archived": True,
                    "locked": False,
                    "create_timestamp": "2026-12-12T10:00:00Z",
                },
            },
            GENERAL_THREAD_ID: {
                "id": GENERAL_THREAD_ID,
                "guild_id": GUILD_ID,
                "parent_id": GENERAL_ID,
                "name": "chat-in-general",
                "type": 11,
                "thread_metadata": {"archived": False, "locked": False},
            },
            UNKNOWN_CH_ID: {
                "id": UNKNOWN_CH_ID,
                "guild_id": GUILD_ID,
                "name": "random-human-chat",
                "type": 0,
            },
            READ_ONLY_ANNOUNCEMENTS_ID: {
                "id": READ_ONLY_ANNOUNCEMENTS_ID,
                "guild_id": GUILD_ID,
                "name": "rlgym-announcements",
                "topic": "RLGym upstream releases & breaking changes",
                "type": 5,
                "last_message_id": "900000000000000021",
            },
        }
        self.messages: dict[str, list[dict[str, Any]]] = {
            TOPIC_1_ID: [
                {
                    "id": "900000000000000002",
                    "timestamp": "2026-12-13T01:05:00Z",
                    "author": {"id": "123", "username": "bot", "global_name": "Agudo", "bot": True},
                    "content": "Second message",
                    "attachments": [],
                    "embeds": [],
                },
                {
                    "id": "900000000000000001",
                    "timestamp": "2026-12-13T01:00:00Z",
                    "author": {"id": "123", "username": "bot", "global_name": "Agudo", "bot": True},
                    "content": "First message",
                    "attachments": [],
                    "embeds": [],
                },
            ],
            TOPIC_2_ID: [
                {
                    "id": "900000000000000003",
                    "timestamp": "2026-12-12T10:05:00Z",
                    "author": {"id": USER_ID, "username": "josh", "global_name": "Josh", "bot": False},
                    "content": "Check Ripple seed",
                    "attachments": [],
                    "embeds": [],
                }
            ],
            DIRECTOR_CH_ID: [
                {
                    "id": "900000000000000010",
                    "timestamp": "2026-12-13T02:00:00Z",
                    "author": {"id": USER_ID, "username": "josh", "global_name": "Josh", "bot": False},
                    "content": "Hold the 5090 pod for Exp 2.3.",
                    "attachments": [],
                    "embeds": [],
                }
            ],
            ALERTS_CH_ID: [],
            GENERAL_ID: [
                {
                    "id": "999",
                    "timestamp": "2026-12-13T00:00:00Z",
                    "author": {"id": USER_ID, "username": "josh", "bot": False},
                    "content": "TOP SECRET HUMAN MESSAGE",
                }
            ],
            READ_ONLY_ANNOUNCEMENTS_ID: [
                {
                    "id": "900000000000000021",
                    "timestamp": "2026-12-14T02:00:00Z",
                    "author": {"id": USER_ID, "username": "saltie", "global_name": "Saltie", "bot": False},
                    "content": "RLGym v2.1.0 released.",
                    "attachments": [],
                    "embeds": [],
                },
                {
                    "id": "900000000000000020",
                    "timestamp": "2026-12-14T01:00:00Z",
                    "author": {"id": USER_ID, "username": "saltie", "global_name": "Saltie", "bot": False},
                    "content": "Release candidate posted for testing.",
                    "attachments": [],
                    "embeds": [],
                },
            ],
        }
        self._msg_seq = 900000000000000100
        self._thread_seq = 777777777777777800
        self.raise_error_once_429 = False
        self.multipart_calls: list[tuple[str, str, dict[str, Any], list[tuple[str, str, int, str]]]] = []

    async def request_multipart(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        data: dict[str, str],
        files: list[tuple[str, tuple[str, bytes, str]]],
        timeout_s: float,
    ) -> tuple[int, dict[str, str], Any]:
        assert "Content-Type" not in headers
        assert "payload_json" in data
        payload = json.loads(data["payload_json"])
        path, _, _ = url.split("/api/v10", 1)[-1].partition("?")
        file_meta = [
            (field, fname, len(raw), ctype) for field, (fname, raw, ctype) in files
        ]
        self.multipart_calls.append((method, path, copy.deepcopy(payload), file_meta))
        status, resp_headers, body = await self.request_json(
            method, url, headers, payload, timeout_s
        )
        if status < 400 and isinstance(body, dict):
            body["attachments"] = [
                {
                    "id": str(idx),
                    "filename": fname,
                    "size": len(raw),
                    "content_type": ctype,
                    "url": f"https://cdn.discordapp.com/attachments/1/{fname}",
                }
                for idx, (_, (fname, raw, ctype)) in enumerate(files)
            ]
            if self.messages.get(path.strip("/").split("/")[1]):
                self.messages[path.strip("/").split("/")[1]][-1]["attachments"] = copy.deepcopy(
                    body["attachments"]
                )
        return status, resp_headers, body

    async def request_json(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any] | None,
        timeout_s: float,
    ) -> tuple[int, dict[str, str], Any]:
        assert headers.get("Authorization", "").startswith("Bot ")
        path, _, query = url.split("/api/v10", 1)[-1].partition("?")
        self.calls.append((method, path, copy.deepcopy(payload)))

        if self.raise_error_once_429:
            self.raise_error_once_429 = False
            return 429, {"Retry-After": "0.01"}, {"message": "rate limited", "retry_after": 0.01}

        if method == "GET" and path == f"/guilds/{GUILD_ID}/threads/active":
            active = [
                copy.deepcopy(c)
                for c in self.channels.values()
                if c.get("type") in (10, 11, 12)
                and not (c.get("thread_metadata") or {}).get("archived", False)
            ]
            return 200, {}, {"threads": active}

        if method == "GET" and path == f"/channels/{FORUM_ID}/threads/archived/public":
            archived = [
                copy.deepcopy(c)
                for c in self.channels.values()
                if c.get("parent_id") == FORUM_ID
                and (c.get("thread_metadata") or {}).get("archived", False)
            ]
            return 200, {}, {"threads": archived, "has_more": False}

        if method == "POST" and path == f"/channels/{FORUM_ID}/threads":
            assert payload is not None
            self._thread_seq += 1
            self._msg_seq += 1
            tid = str(self._thread_seq)
            mid = str(self._msg_seq)
            msg = {
                "id": mid,
                "timestamp": "2026-12-13T05:00:00Z",
                "author": {"id": "123", "username": "bot", "bot": True},
                "content": payload["message"]["content"],
                "allowed_mentions": payload["message"].get("allowed_mentions"),
                "attachments": [],
                "embeds": [],
            }
            thread = {
                "id": tid,
                "guild_id": GUILD_ID,
                "parent_id": FORUM_ID,
                "name": payload["name"],
                "type": 11,
                "applied_tags": payload.get("applied_tags") or [],
                "last_message_id": mid,
                "message_count": 1,
                "total_message_sent": 1,
                "thread_metadata": {"archived": False, "locked": False},
                "message": msg,
            }
            self.channels[tid] = copy.deepcopy(thread)
            self.messages[tid] = [msg]
            return 201, {}, copy.deepcopy(thread)

        if path.startswith("/channels/"):
            parts = path.strip("/").split("/")
            cid = parts[1]
            if len(parts) == 2 and method == "GET":
                if cid not in self.channels:
                    return 404, {}, {"message": "Unknown Channel"}
                return 200, {}, copy.deepcopy(self.channels[cid])

            if len(parts) == 2 and method == "PATCH":
                ch = self.channels[cid]
                if "archived" in (payload or {}):
                    ch.setdefault("thread_metadata", {})["archived"] = bool(payload["archived"])
                return 200, {}, copy.deepcopy(ch)

            if len(parts) == 3 and parts[2] == "messages":
                if method == "GET":
                    msgs = copy.deepcopy(self.messages.get(cid, []))
                    msgs.sort(
                        key=lambda m: int(m["id"]) if str(m.get("id", "")).isdigit() else 0,
                        reverse=True,
                    )
                    if "limit=" in query:
                        for part in query.split("&"):
                            if part.startswith("limit="):
                                msgs = msgs[: int(part.split("=", 1)[1])]
                    return 200, {}, msgs
                if method == "POST":
                    assert payload is not None
                    self._msg_seq += 1
                    mid = str(self._msg_seq)
                    msg = {
                        "id": mid,
                        "timestamp": "2026-12-13T06:00:00Z",
                        "author": {"id": "123", "username": "bot", "bot": True},
                        "content": payload.get("content") or "",
                        "embeds": payload.get("embeds") or [],
                        "allowed_mentions": payload.get("allowed_mentions"),
                        "message_reference": payload.get("message_reference"),
                        "attachments": [],
                    }
                    self.messages.setdefault(cid, []).append(msg)
                    return 200, {}, copy.deepcopy(msg)

            if len(parts) == 4 and parts[2] == "messages" and method == "GET":
                mid = parts[3]
                for m in self.messages.get(cid, []):
                    if str(m.get("id")) == mid:
                        return 200, {}, copy.deepcopy(m)
                return 404, {}, {"message": "Unknown Message"}

            if (
                len(parts) == 7
                and parts[2] == "messages"
                and parts[4] == "reactions"
                and parts[6] == "@me"
            ):
                mid = parts[3]
                emoji = unquote(parts[5])
                target_msg = next(
                    (m for m in self.messages.get(cid, []) if str(m.get("id")) == mid),
                    None,
                )
                if target_msg is None:
                    return 404, {}, {"message": "Unknown Message"}
                reactions = target_msg.setdefault("reactions", [])
                if method == "PUT":
                    existing = next(
                        (r for r in reactions if r["emoji"]["name"] == emoji),
                        None,
                    )
                    if existing is None:
                        reactions.append(
                            {"count": 1, "me": True, "emoji": {"id": None, "name": emoji}}
                        )
                    else:
                        if not existing.get("me"):
                            existing["count"] = int(existing.get("count", 0)) + 1
                        existing["me"] = True
                    return 204, {}, None
                if method == "DELETE":
                    existing = next(
                        (r for r in reactions if r["emoji"]["name"] == emoji and r.get("me")),
                        None,
                    )
                    if existing is None:
                        return 404, {}, {"message": "Unknown Reaction"}
                    existing["me"] = False
                    existing["count"] = max(0, int(existing.get("count", 1)) - 1)
                    if existing["count"] == 0:
                        reactions.remove(existing)
                    return 204, {}, None

        return 404, {}, {"message": f"Unhandled mock route: {method} {path}"}


def _make_config(
    tmp_path: Path,
    *,
    director_auth_token: str = "",
    allow_unverified_director_id: bool = False,
    hide_director_tools: bool = False,
    bridge_as_user: str = "auto",
    read_only_channel_ids: tuple[str, ...] = (READ_ONLY_ANNOUNCEMENTS_ID,),
) -> DiscordConfig:
    return DiscordConfig(
        repo_root=tmp_path,
        state_path=tmp_path / "discord_state.json",
        bot_token="secret-bot-token-xyz",
        guild_id=GUILD_ID,
        allowed_user_ids=(USER_ID,),
        general_channel_id=GENERAL_ID,
        agents_forum_id=FORUM_ID,
        director_channel_id=DIRECTOR_CH_ID,
        alerts_channel_id=ALERTS_CH_ID,
        read_only_channel_ids=read_only_channel_ids,
        director_conversation_ids=(DEFAULT_DIRECTOR_CONVERSATION_ID,),
        director_auth_token=director_auth_token,
        allow_unverified_director_id=allow_unverified_director_id,
        hide_director_tools=hide_director_tools,
        alerts_rate_limit_max=2,
        alerts_rate_limit_window_s=600.0,
        alerts_min_cooldown_s=30.0,
        alerts_dedupe_seconds=180.0,
        bridge_as_user=bridge_as_user,
        agentapi_exe="agentapi",
    )


def _make_service(
    tmp_path: Path,
    *,
    director_auth_token: str = "",
    hide_director_tools: bool = False,
    read_only_channel_ids: tuple[str, ...] = (READ_ONLY_ANNOUNCEMENTS_ID,),
) -> tuple[DiscordService, FakeDiscordTransport, VirtualClock]:
    cfg = _make_config(
        tmp_path,
        director_auth_token=director_auth_token,
        hide_director_tools=hide_director_tools,
        read_only_channel_ids=read_only_channel_ids,
    )
    clock = VirtualClock()
    policy = DiscordAccessPolicy(cfg)
    transport = FakeDiscordTransport()
    client = DiscordRestClient(config=cfg, policy=policy, transport=transport)
    state = DiscordStateStore(cfg.state_path, clock=clock)  # type: ignore[arg-type]
    svc = DiscordService(config=cfg, policy=policy, client=client, state=state)
    return svc, transport, clock


# ---------------------------------------------------------------------------
# 1. Configuration & Secret Redaction Tests
# ---------------------------------------------------------------------------


def test_config_rejects_general_channel_collision_and_duplicates(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="human-only"):
        DiscordConfig(
            repo_root=tmp_path,
            general_channel_id=GENERAL_ID,
            agents_forum_id=GENERAL_ID,
            director_channel_id=DIRECTOR_CH_ID,
            alerts_channel_id=ALERTS_CH_ID,
        )

    with pytest.raises(ValueError, match="collides"):
        DiscordConfig(
            repo_root=tmp_path,
            general_channel_id=GENERAL_ID,
            agents_forum_id=FORUM_ID,
            director_channel_id=ALERTS_CH_ID,
            alerts_channel_id=ALERTS_CH_ID,
        )

    with pytest.raises(ValueError, match="snowflake"):
        DiscordConfig(repo_root=tmp_path, general_channel_id="not-a-snowflake")

    with pytest.raises(ValueError, match="UUID"):
        DiscordConfig(repo_root=tmp_path, director_conversation_ids=("not-a-uuid",))


def test_config_loads_env_file_without_overwriting_environ(tmp_path: Path) -> None:
    env_file = tmp_path / ".env.discord"
    env_file.write_text(
        "\n".join(
            [
                "DISCORD_BOT_TOKEN=file-token-123",
                f"DISCORD_GUILD_ID={GUILD_ID}",
                f"DISCORD_USER_ID={USER_ID}",
                f"DISCORD_GENERAL_CHANNEL_ID={GENERAL_ID}",
                f"DISCORD_AGENTS_FORUM_ID={FORUM_ID}",
                f"DISCORD_DIRECTOR_CHANNEL_ID={DIRECTOR_CH_ID}",
                f"DISCORD_ALERTS_CHANNEL_ID={ALERTS_CH_ID}",
            ]
        ),
        encoding="utf-8",
    )
    cfg = DiscordConfig.from_env(
        repo_root=tmp_path,
        env_file=env_file,
        environ={"DISCORD_BOT_TOKEN": "override-token-999"},
    )
    assert cfg.bot_token == "override-token-999"
    assert cfg.general_channel_id == GENERAL_ID
    assert cfg.primary_director_conversation_id == DEFAULT_DIRECTOR_CONVERSATION_ID
    assert redact_secret("fail token=override-token-999", cfg.bot_token) == "fail token=[REDACTED]"


def test_director_auth_token_hot_reloads_from_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DIRECTOR_AUTH_TOKEN", raising=False)
    env_file = tmp_path / ".env.discord"
    env_file.write_text(
        "\n".join(
            [
                "DISCORD_BOT_TOKEN=file-token-123",
                f"DISCORD_USER_ID={USER_ID}",
                f"DISCORD_GENERAL_CHANNEL_ID={GENERAL_ID}",
                f"DISCORD_AGENTS_FORUM_ID={FORUM_ID}",
                f"DISCORD_DIRECTOR_CHANNEL_ID={DIRECTOR_CH_ID}",
                f"DISCORD_ALERTS_CHANNEL_ID={ALERTS_CH_ID}",
            ]
        ),
        encoding="utf-8",
    )
    cfg = DiscordConfig.from_env(repo_root=tmp_path, env_file=env_file, environ={})
    policy = DiscordAccessPolicy(cfg)
    assert cfg.resolve_director_auth_token() == ""

    # Update DIRECTOR_AUTH_TOKEN on disk after startup -> hot-reloaded immediately!
    env_file.write_text(
        env_file.read_text(encoding="utf-8") + "\nDIRECTOR_AUTH_TOKEN=hot-rotated-secret\n",
        encoding="utf-8",
    )
    assert cfg.resolve_director_auth_token() == "hot-rotated-secret"
    authed = policy.authorize_director(
        CallerContext(
            declared_conversation_id=DEFAULT_DIRECTOR_CONVERSATION_ID,
            director_token="hot-rotated-secret",
        )
    )
    assert authed == DEFAULT_DIRECTOR_CONVERSATION_ID


# ---------------------------------------------------------------------------
# 2. #general Hard Block & Channel Allowlist Tests
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_general_channel_hard_blocked_zero_reads_zero_writes(tmp_path: Path) -> None:
    svc, transport, _ = _make_service(tmp_path)
    caller = CallerContext(verified_conversation_id="18a4db44-9e44-4e98-8997-3ec1fd3ca5b1")

    with pytest.raises(GeneralChannelBlockedError, match="HUMAN-ONLY"):
        await svc.read_topic(topic_id=GENERAL_ID)

    with pytest.raises(GeneralChannelBlockedError, match="HUMAN-ONLY"):
        await svc.post_to_topic(topic_id=GENERAL_ID, message="hi", caller=caller)

    # Even a thread nested inside #general must be blocked before reading any messages!
    with pytest.raises(GeneralChannelBlockedError, match="blocked"):
        await svc.read_topic(topic_id=GENERAL_THREAD_ID)

    with pytest.raises(GeneralChannelBlockedError, match="blocked"):
        await svc.post_to_topic(topic_id=GENERAL_THREAD_ID, message="hi", caller=caller)

    # Confirm zero /messages calls hit #general or #general thread.
    msg_calls = [c for c in transport.calls if c[1].endswith("/messages")]
    assert msg_calls == []


@pytest.mark.anyio
async def test_rest_client_blocks_general_alerts_read_and_unknown_channels(tmp_path: Path) -> None:
    svc, transport, _ = _make_service(tmp_path)
    client = svc.client

    with pytest.raises(GeneralChannelBlockedError):
        await client.get_messages(GENERAL_ID)

    with pytest.raises(GeneralChannelBlockedError):
        await client.send_message(GENERAL_ID, content="nope")

    # Reading #alerts history is strictly prohibited.
    with pytest.raises(ChannelAccessDeniedError, match="Reading #alerts"):
        await client.get_messages(ALERTS_CH_ID)

    # Unknown channel outside allowlist is blocked.
    with pytest.raises(ChannelAccessDeniedError):
        await client.get_messages(UNKNOWN_CH_ID)

    with pytest.raises(ChannelAccessDeniedError):
        await client.send_message(UNKNOWN_CH_ID, content="nope")

    # Arbitrary non-allowlisted REST paths (e.g., DMs, guild members) are blocked.
    with pytest.raises(ChannelAccessDeniedError):
        await client.request("GET", "/users/@me/channels")

    # Forum tools cannot target #director, #alerts, or unknown channels.
    caller = CallerContext(verified_conversation_id="18a4db44-9e44-4e98-8997-3ec1fd3ca5b1")
    with pytest.raises(ChannelAccessDeniedError):
        await svc.read_topic(topic_id=DIRECTOR_CH_ID)
    with pytest.raises(ChannelAccessDeniedError):
        await svc.post_to_topic(topic_id=ALERTS_CH_ID, message="spam", caller=caller)
    with pytest.raises(ChannelAccessDeniedError):
        await svc.read_topic(topic_id=UNKNOWN_CH_ID)

    assert [c for c in transport.calls if UNKNOWN_CH_ID in c[1] and c[1].endswith("/messages")] == []


# ---------------------------------------------------------------------------
# 3. agents Forum Tools (Topic-Based, Sender Stamping, Tag Resolution)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_agents_forum_topic_lifecycle_and_stamping(tmp_path: Path) -> None:
    svc, transport, _ = _make_service(tmp_path)
    transport.raise_error_once_429 = True

    topics = await svc.list_agent_topics(include_archived=True)
    assert topics["forum_id"] == FORUM_ID
    assert topics["count"] == 2
    assert {t["id"] for t in topics["topics"]} == {TOPIC_1_ID, TOPIC_2_ID}

    eval_only = await svc.list_agent_topics(tag="eval")
    assert [t["id"] for t in eval_only["topics"]] == [TOPIC_2_ID]

    read_res = await svc.read_topic(topic_id=TOPIC_1_ID)
    # Chronological oldest -> newest
    assert [m["content"] for m in read_res["messages"]] == ["First message", "Second message"]

    caller = CallerContext(
        verified_conversation_id="18a4db44-9e44-4e98-8997-3ec1fd3ca5b1",
        verification_source="env_conv",
    )
    created = await svc.create_agent_topic(
        title="Ripple calibration notes",
        message="Observed kickoff gap on seed 8.",
        caller=caller,
        sender_role="Eval Engineer",
        tags=["Eval"],
    )
    assert created["tag_ids"] == [TAG_EVAL_ID]
    assert created["conversation_id_short"] == "18a4db44"
    new_tid = created["topic_id"]
    assert transport.messages[new_tid][0]["content"].startswith(
        "**[Agent: Eval Engineer | conv:18a4db44]**\nObserved kickoff gap"
    )
    assert transport.messages[new_tid][0]["allowed_mentions"] == {"parse": []}

    # Unknown tags fail clearly.
    with pytest.raises(ValueError, match="Unknown forum tag"):
        await svc.create_agent_topic(
            title="Bad tag",
            message="test",
            caller=caller,
            tags=["nonexistent"],
        )

    # Posting to archived topic unarchives it and stamps sender.
    posted = await svc.post_to_topic(
        topic_id=TOPIC_2_ID,
        message="Follow-up @everyone should not ping",
        caller=caller,
        sender_role="PPO Researcher",
    )
    assert posted["topic_id"] == TOPIC_2_ID
    assert transport.channels[TOPIC_2_ID]["thread_metadata"]["archived"] is False
    latest = transport.messages[TOPIC_2_ID][-1]
    assert latest["content"].startswith("**[Agent: PPO Researcher | conv:18a4db44]**")
    assert latest["allowed_mentions"] == {"parse": []}


def test_chunk_discord_message_splits_cleanly() -> None:
    text = ("word " * 700).strip()
    chunks = chunk_discord_message(text, max_len=2000, max_chunks=5)
    assert len(chunks) >= 2
    assert all(len(c) <= 2000 for c in chunks)
    assert chunks[0].endswith("[part 1/2]")
    assert chunks[1].endswith("[part 2/2]")

    with pytest.raises(ValueError, match="exceeds maximum"):
        chunk_discord_message("x" * 15000, max_len=2000, max_chunks=3)


# ---------------------------------------------------------------------------
# 4. #alerts Urgent-Only Guard & Rate-Limiting
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_raise_urgent_alert_policy_and_rate_limiting(tmp_path: Path) -> None:
    svc, transport, clock = _make_service(tmp_path)
    caller = CallerContext(verified_conversation_id="18a4db44-9e44-4e98-8997-3ec1fd3ca5b1")

    with pytest.raises(AlertPolicyError, match="urgent severities"):
        await svc.raise_urgent_alert(
            title="Epoch 10 done",
            summary="Routine update",
            action_needed="None",
            severity="info",
            caller=caller,
        )

    with pytest.raises(AlertPolicyError, match="non-empty"):
        await svc.raise_urgent_alert(
            title="Crash",
            summary="OOM",
            action_needed="   ",
            severity="high",
            caller=caller,
        )

    # 1st critical alert succeeds and pings primary user.
    res1 = await svc.raise_urgent_alert(
        title="Runaway RunPod pod spend",
        summary="Pod pod_xyz failed auto-reap and is still billing $2.89/hr.",
        action_needed="Terminate pod_xyz in RunPod console immediately.",
        severity="critical",
        caller=caller,
        sender_role="GPU Reaper",
    )
    assert res1["pinged_user"] is True
    assert transport.messages[ALERTS_CH_ID][-1]["allowed_mentions"] == {
        "parse": [],
        "users": [USER_ID],
    }

    # Immediate 2nd alert blocked by min cooldown (30s).
    with pytest.raises(AlertRateLimitError, match="cooldown"):
        await svc.raise_urgent_alert(
            title="Billing exhausted",
            summary="Vast balance $0.05",
            action_needed="Top up balance",
            severity="high",
            caller=caller,
        )

    # Advance past min cooldown (35s), same fingerprint blocked by dedupe (180s).
    clock.advance(35.0)
    with pytest.raises(AlertRateLimitError, match="Duplicate"):
        await svc.raise_urgent_alert(
            title="Runaway   RunPod pod spend",
            summary="Still billing",
            action_needed="Terminate pod_xyz",
            severity="critical",
            caller=caller,
        )

    # Different alert passes after min cooldown.
    res2 = await svc.raise_urgent_alert(
        title="Vast.ai billing exhausted",
        summary="Balance < $0.10",
        action_needed="Add funds",
        severity="high",
        caller=caller,
    )
    assert res2["pinged_user"] is False

    # 3rd alert within window (max=2) blocked even after cooldown!
    clock.advance(40.0)
    with pytest.raises(AlertRateLimitError, match="rate limit exceeded"):
        await svc.raise_urgent_alert(
            title="Unrecoverable C++ crash",
            summary="Segfault on sim_core",
            action_needed="Inspect core dump",
            severity="critical",
            caller=caller,
        )

    # Reload state from disk on a new service instance -> rate limit persists!
    cfg2 = _make_config(tmp_path)
    state2 = DiscordStateStore(cfg2.state_path, clock=clock)  # type: ignore[arg-type]
    svc2 = DiscordService(
        config=cfg2,
        policy=DiscordAccessPolicy(cfg2),
        client=DiscordRestClient(config=cfg2, policy=DiscordAccessPolicy(cfg2), transport=transport),
        state=state2,
    )
    with pytest.raises(AlertRateLimitError, match="rate limit exceeded"):
        await svc2.raise_urgent_alert(
            title="Another crash",
            summary="Still within 600s window",
            action_needed="Check",
            severity="high",
            caller=caller,
        )

    # Once window expires, alerting resumes.
    clock.advance(605.0)
    res3 = await svc2.raise_urgent_alert(
        title="Auth token revoked",
        summary="R2 credentials rejected",
        action_needed="Rotate R2 secret",
        severity="critical",
        caller=caller,
    )
    assert res3["severity"] == "critical"


# ---------------------------------------------------------------------------
# 5. #director Strict Director-Only Authorization Tests
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_director_tools_block_general_agents_and_spoofing(tmp_path: Path) -> None:
    svc, transport, _ = _make_service(tmp_path, director_auth_token="dir-secret-token")

    # 1. Unverified caller with no token -> blocked.
    with pytest.raises(DirectorAccessDeniedError):
        await svc.director_reply(message="hello", caller=CallerContext())

    # 2. General agent verified by host env attempting to spoof Director ID -> blocked.
    spoof_caller = CallerContext(
        verified_conversation_id="18a4db44-9e44-4e98-8997-3ec1fd3ca5b1",
        verification_source="env_conv",
        declared_conversation_id=DEFAULT_DIRECTOR_CONVERSATION_ID,
        director_token="dir-secret-token",
    )
    with pytest.raises(DirectorAccessDeniedError, match="allowlist"):
        await svc.director_reply(message="sneaky", caller=spoof_caller)
    with pytest.raises(DirectorAccessDeniedError, match="allowlist"):
        await svc.director_read_channel(caller=spoof_caller)

    # 3. Declared Director ID without valid token -> blocked.
    bad_tok_caller = CallerContext(
        declared_conversation_id=DEFAULT_DIRECTOR_CONVERSATION_ID,
        director_token="wrong-token",
    )
    with pytest.raises(DirectorAccessDeniedError, match="director_token"):
        await svc.director_reply(message="nope", caller=bad_tok_caller)

    # 4. Verified Director conversation ID -> allowed!
    # Replying to the latest message omits Discord message_reference to save UI space.
    dir_caller = CallerContext(
        verified_conversation_id=DEFAULT_DIRECTOR_CONVERSATION_ID,
        verification_source="meta",
    )
    reply_latest = await svc.director_reply(
        message="Ack, pausing 5090 sweep until Gauntlet finishes.",
        caller=dir_caller,
        reply_to_message_id="900000000000000010",
    )
    assert reply_latest["channel_id"] == DIRECTOR_CH_ID
    assert reply_latest["reply_reference_used"] is False
    assert transport.messages[DIRECTOR_CH_ID][-1]["message_reference"] is None

    # Replying to an older message after newer traffic keeps Discord message_reference.
    reply_older = await svc.director_reply(
        message="Following up on your earlier note.",
        caller=dir_caller,
        reply_to_message_id="900000000000000010",
    )
    assert reply_older["reply_reference_used"] is True
    assert transport.messages[DIRECTOR_CH_ID][-1]["message_reference"] == {
        "message_id": "900000000000000010",
        "fail_if_not_exists": False,
    }

    # 5. Token-authenticated Director (when MCP host doesn't inject env/_meta) -> allowed!
    tok_caller = CallerContext(
        declared_conversation_id=DEFAULT_DIRECTOR_CONVERSATION_ID,
        director_token="dir-secret-token",
    )
    hist = await svc.director_read_channel(caller=tok_caller)
    assert hist["count"] == 3
    assert hist["messages"][0]["content"] == "Hold the 5090 pod for Exp 2.3."


def test_resolve_caller_context_precedence() -> None:
    fake_ctx = SimpleNamespace(
        request_context=SimpleNamespace(
            meta=RequestParamsMeta(conversationId=DEFAULT_DIRECTOR_CONVERSATION_ID)
        )
    )
    ctx_caller = resolve_caller_context(
        ctx=fake_ctx,
        environ={"ANTIGRAVITY_CONVERSATION_ID": "18a4db44-9e44-4e98-8997-3ec1fd3ca5b1"},
    )
    assert ctx_caller.verified_conversation_id == DEFAULT_DIRECTOR_CONVERSATION_ID
    assert ctx_caller.verification_source == "meta"

    src_caller = resolve_caller_context(
        environ={
            "ANTIGRAVITY_SOURCE_METADATA": json.dumps(
                {"tool": {"conversationId": "18a4db44-9e44-4e98-8997-3ec1fd3ca5b1"}}
            )
        }
    )
    assert src_caller.verified_conversation_id == "18a4db44-9e44-4e98-8997-3ec1fd3ca5b1"
    assert src_caller.verification_source == "env_source_meta"


# ---------------------------------------------------------------------------
# 6. Inbound #director -> Antigravity Bridge & discord.py Bot Tests
# ---------------------------------------------------------------------------


class FakeSubprocessRunner:
    def __init__(self, plan: list[tuple[int, str, str] | BaseException]) -> None:
        self.plan = list(plan)
        self.invocations: list[list[str]] = []
        self.timeouts: list[float] = []

    async def run(
        self,
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> tuple[int, str, str]:
        self.invocations.append(list(argv))
        self.timeouts.append(timeout_s)
        if not self.plan:
            return 0, "{}", ""
        step = self.plan.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


@pytest.mark.anyio
async def test_antigravity_bridge_as_user_and_auto_fallback(tmp_path: Path) -> None:
    fake_exe = tmp_path / "language_server.exe"
    fake_exe.write_bytes(b"")
    cfg = _make_config(tmp_path, bridge_as_user="auto")
    cfg.agentapi_exe = str(fake_exe)

    # Case 1: Sidecar mode succeeds directly with --as-user (and NEVER passes --title with --as-user).
    runner_ok = FakeSubprocessRunner([(0, '{"response":{}}', "")])
    bridge_ok = AntigravityBridge(config=cfg, runner=runner_ok)
    res_ok = await bridge_ok.deliver_director_message(
        author_name="Josh",
        author_id=USER_ID,
        content="Pause Exp 2.2",
        message_id="12345",
    )
    assert res_ok.mode == "as-user"
    argv = runner_ok.invocations[0]
    assert argv[:4] == [str(fake_exe), "agentapi", "send-message", "--as-user"]
    assert "--title" not in " ".join(argv)
    assert DEFAULT_DIRECTOR_CONVERSATION_ID in argv
    assert "[via Discord #director]" in argv[-1]

    # Case 2: Outside sidecar in 'auto' mode -> falls back to --title=[via Discord #director].
    runner_fb = FakeSubprocessRunner(
        [
            (1, '{"error":"--as-user can only be used by a sidecar, such as a scheduled automation"}', ""),
            (0, '{"response":{}}', ""),
        ]
    )
    bridge_fb = AntigravityBridge(config=cfg, runner=runner_fb)
    res_fb = await bridge_fb.deliver_director_message(
        author_name="Josh",
        author_id=USER_ID,
        content="Start gauntlet",
    )
    assert res_fb.mode == "agent-message"
    assert len(runner_fb.invocations) == 2
    assert "--as-user" not in runner_fb.invocations[1]
    assert "--title=[via Discord #director]" in runner_fb.invocations[1]

    # Case 3: Strict sidecar mode ('true') refuses fallback.
    cfg_strict = _make_config(tmp_path, bridge_as_user="true")
    cfg_strict.agentapi_exe = str(fake_exe)
    runner_strict = FakeSubprocessRunner(
        [(1, '{"error":"--as-user can only be used by a sidecar"}', "")]
    )
    bridge_strict = AntigravityBridge(config=cfg_strict, runner=runner_strict)
    with pytest.raises(BridgeDeliveryError, match="sidecar"):
        await bridge_strict.deliver_director_message(
            author_name="Josh",
            author_id=USER_ID,
            content="Strict check",
        )


def test_resolve_agentapi_prefix_extracts_exe_from_bat(tmp_path: Path) -> None:
    ls_exe = tmp_path / "language_server.exe"
    ls_exe.write_bytes(b"")
    bat = tmp_path / "agentapi.bat"
    bat.write_text(f'@echo off\n"{ls_exe}" agentapi %*\n', encoding="utf-8")
    assert resolve_agentapi_prefix(str(bat)) == [str(ls_exe), "agentapi"]


def test_minimal_intents_exclude_voice_presence_members() -> None:
    intents = build_minimal_intents()
    assert isinstance(intents, discord.Intents)
    assert intents.guilds is True
    assert intents.guild_messages is True
    assert intents.message_content is True
    assert intents.voice_states is False
    assert intents.presences is False
    assert intents.members is False
    assert intents.dm_messages is False


class FakeDiscordMessage:
    def __init__(
        self,
        *,
        msg_id: str,
        channel_id: int | None,
        channel_name: str,
        guild_id: int | None,
        author_id: int,
        is_bot: bool,
        content: str,
        parent_id: int | None = None,
        mentions: list[Any] | None = None,
        created_at: datetime | None = None,
        reactions: list[str] | None = None,
    ) -> None:
        self.id = int(msg_id)
        self.channel = (
            SimpleNamespace(id=channel_id, name=channel_name, parent_id=parent_id)
            if channel_id
            else None
        )
        self.guild = SimpleNamespace(id=guild_id) if guild_id else None
        self.author = SimpleNamespace(
            id=author_id,
            bot=is_bot,
            display_name="Josh",
            name="josh",
            global_name="Josh",
        )
        self.content = content
        self.mentions = list(mentions or [])
        self.attachments = []
        self.created_at = created_at
        self.reactions: list[str] = list(reactions or [])

    async def add_reaction(self, emoji: str) -> None:
        self.reactions.append(emoji)

    async def remove_reaction(self, emoji: str, member: Any) -> None:
        if emoji in self.reactions:
            self.reactions.remove(emoji)


@pytest.mark.anyio
async def test_discord_bridge_bot_strictly_filters_inbound_messages(tmp_path: Path) -> None:
    fake_exe = tmp_path / "language_server.exe"
    fake_exe.write_bytes(b"")
    cfg = _make_config(tmp_path, bridge_as_user="auto")
    cfg.agentapi_exe = str(fake_exe)
    runner = FakeSubprocessRunner([(0, "{}", ""), (0, "{}", "")])
    bridge = AntigravityBridge(config=cfg, runner=runner)
    state = DiscordStateStore(cfg.state_path)  # type: ignore[arg-type]
    bot_uid = 999888777666555444

    async def _exercise() -> None:
        bot = DiscordBridgeBot(config=cfg, state=state, bridge=bridge, bot_user_id=bot_uid)

        # 1. #general ignored completely.
        assert (
            await bot.handle_inbound_message(
                FakeDiscordMessage(
                    msg_id="1001",
                    channel_id=int(GENERAL_ID),
                    channel_name="general",
                    guild_id=int(GUILD_ID),
                    author_id=int(USER_ID),
                    is_bot=False,
                    content="Human chat in general",
                )
            )
            is False
        )
        # 2. Bot messages ignored.
        assert (
            await bot.handle_inbound_message(
                FakeDiscordMessage(
                    msg_id="1002",
                    channel_id=int(DIRECTOR_CH_ID),
                    channel_name="director",
                    guild_id=int(GUILD_ID),
                    author_id=int(USER_ID),
                    is_bot=True,
                    content="Echo",
                )
            )
            is False
        )
        # 3. DMs ignored.
        assert (
            await bot.handle_inbound_message(
                FakeDiscordMessage(
                    msg_id="1003",
                    channel_id=int(DIRECTOR_CH_ID),
                    channel_name="director",
                    guild_id=None,
                    author_id=int(USER_ID),
                    is_bot=False,
                    content="DM attempt",
                )
            )
            is False
        )
        # 4. Unauthorized user in #director ignored.
        assert (
            await bot.handle_inbound_message(
                FakeDiscordMessage(
                    msg_id="1004",
                    channel_id=int(DIRECTOR_CH_ID),
                    channel_name="director",
                    guild_id=int(GUILD_ID),
                    author_id=int(OTHER_USER_ID),
                    is_bot=False,
                    content="Unauthorized user",
                )
            )
            is False
        )
        # 5. Non-#director channel (#alerts) ignored.
        assert (
            await bot.handle_inbound_message(
                FakeDiscordMessage(
                    msg_id="1005",
                    channel_id=int(ALERTS_CH_ID),
                    channel_name="alerts",
                    guild_id=int(GUILD_ID),
                    author_id=int(USER_ID),
                    is_bot=False,
                    content="Comment in alerts",
                )
            )
            is False
        )
        # 6. Passive forum note without @bot mention -> ignored with zero reactions!
        passive_forum = FakeDiscordMessage(
            msg_id="10055",
            channel_id=int(TOPIC_1_ID),
            channel_name="Gen5 PPO hyperparams",
            parent_id=int(FORUM_ID),
            guild_id=int(GUILD_ID),
            author_id=int(USER_ID),
            is_bot=False,
            content="Just leaving a note for myself here",
        )
        assert await bot.handle_inbound_message(passive_forum) is False
        assert passive_forum.reactions == []

        # 7. Thread inside #general with @bot mention -> still hard-blocked!
        general_thread_mention = FakeDiscordMessage(
            msg_id="10056",
            channel_id=int(GENERAL_THREAD_ID),
            channel_name="chat-in-general",
            parent_id=int(GENERAL_ID),
            guild_id=int(GUILD_ID),
            author_id=int(USER_ID),
            is_bot=False,
            content=f"<@{bot_uid}> help",
            mentions=[SimpleNamespace(id=bot_uid)],
        )
        assert await bot.handle_inbound_message(general_thread_mention) is False
        assert general_thread_mention.reactions == []

        # 8. Unauthorized user @mentioning bot in agents forum -> blocked!
        unauth_forum = FakeDiscordMessage(
            msg_id="10057",
            channel_id=int(TOPIC_1_ID),
            channel_name="Gen5 PPO hyperparams",
            parent_id=int(FORUM_ID),
            guild_id=int(GUILD_ID),
            author_id=int(OTHER_USER_ID),
            is_bot=False,
            content=f"<@{bot_uid}> hijack",
            mentions=[SimpleNamespace(id=bot_uid)],
        )
        assert await bot.handle_inbound_message(unauth_forum) is False
        assert len(runner.invocations) == 0

        # 9. Allowlisted user in #director -> delivered & acked with 👀 (never ✅)!
        good_msg = FakeDiscordMessage(
            msg_id="1006",
            channel_id=int(DIRECTOR_CH_ID),
            channel_name="director",
            guild_id=int(GUILD_ID),
            author_id=int(USER_ID),
            is_bot=False,
            content="Run Ripple gauntlet tonight",
        )
        assert await bot.handle_inbound_message(good_msg) is True
        assert good_msg.reactions == ["\U0001f440"]
        assert "1006" in state.pending_eyes_message_ids
        assert len(runner.invocations) == 1
        assert "[via Discord #director]" in runner.invocations[0][-1]

        # 10. Allowlisted user @mentioning bot in agents Forum topic -> forwarded & acked with 👀!
        forum_mention = FakeDiscordMessage(
            msg_id="1007",
            channel_id=int(TOPIC_1_ID),
            channel_name="Gen5 PPO hyperparams",
            parent_id=int(FORUM_ID),
            guild_id=int(GUILD_ID),
            author_id=int(USER_ID),
            is_bot=False,
            content=f"<@{bot_uid}> please compare KL=0.01 vs 0.02",
            mentions=[SimpleNamespace(id=bot_uid)],
        )
        assert await bot.handle_inbound_message(forum_mention) is True
        assert forum_mention.reactions == ["\U0001f440"]
        assert state.pending_topic_eyes[TOPIC_1_ID] == ["1007"]
        assert len(runner.invocations) == 2
        assert f"[via Discord agents/Gen5 PPO hyperparams (topic_id:{TOPIC_1_ID})]" in runner.invocations[1][-1]

        # 11. Duplicate replays of same message IDs skipped.
        assert await bot.handle_inbound_message(good_msg) is False
        assert await bot.handle_inbound_message(forum_mention) is False
        assert len(runner.invocations) == 2

    await _exercise()

    formatted = format_inbound_discord_message(
        author_name="Josh",
        author_id=USER_ID,
        content="Check status",
        attachments=[("log.txt", "https://cdn.discordapp.com/attachments/1/log.txt")],
        message_id="42",
    )
    assert formatted.startswith("[via Discord #director] Josh")
    assert "log.txt" in formatted

    formatted_forum = format_inbound_forum_mention(
        topic_id=TOPIC_1_ID,
        topic_title="Gen5 PPO hyperparams",
        author_name="Josh",
        author_id=USER_ID,
        content="Compare runs",
        message_id="43",
    )
    assert formatted_forum.startswith(
        f"[via Discord agents/Gen5 PPO hyperparams (topic_id:{TOPIC_1_ID})] Josh"
    )


@pytest.mark.anyio
async def test_bridge_eyes_reaction_disabled_skips_eyes_but_delivers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_exe = tmp_path / "language_server.exe"
    fake_exe.write_bytes(b"")
    monkeypatch.setenv("DISCORD_BRIDGE_EYES_REACTION", "false")
    cfg = DiscordConfig.from_env(
        repo_root=tmp_path,
        environ={
            "DISCORD_BOT_TOKEN": "tok",
            "DISCORD_GUILD_ID": GUILD_ID,
            "DISCORD_USER_ID": USER_ID,
            "DISCORD_GENERAL_CHANNEL_ID": GENERAL_ID,
            "DISCORD_AGENTS_FORUM_ID": FORUM_ID,
            "DISCORD_DIRECTOR_CHANNEL_ID": DIRECTOR_CH_ID,
            "DISCORD_ALERTS_CHANNEL_ID": ALERTS_CH_ID,
            "DISCORD_MCP_STATE_PATH": str(tmp_path / "state.json"),
            "DISCORD_BRIDGE_EYES_REACTION": "false",
            "DISCORD_BRIDGE_DELIVERY_MAX_ATTEMPTS": "1",
            "ANTIGRAVITY_AGENTAPI_EXE": str(fake_exe),
        },
    )
    assert cfg.bridge_eyes_reaction is False
    runner = FakeSubprocessRunner(
        [
            (0, "{}", ""),
            (0, "{}", ""),
            (1, '{"error":"delivery down"}', ""),
        ]
    )
    bridge = AntigravityBridge(config=cfg, runner=runner)
    state = DiscordStateStore(cfg.state_path)  # type: ignore[arg-type]
    bot_uid = 999888777666555444
    bot = DiscordBridgeBot(config=cfg, state=state, bridge=bridge, bot_user_id=bot_uid)

    dir_msg = FakeDiscordMessage(
        msg_id="2001",
        channel_id=int(DIRECTOR_CH_ID),
        channel_name="director",
        guild_id=int(GUILD_ID),
        author_id=int(USER_ID),
        is_bot=False,
        content="No eyes please",
    )
    assert await bot.handle_inbound_message(dir_msg) is True
    assert dir_msg.reactions == []
    assert state.pending_eyes_message_ids == []

    forum_msg = FakeDiscordMessage(
        msg_id="2002",
        channel_id=int(TOPIC_1_ID),
        channel_name="Gen5 PPO hyperparams",
        parent_id=int(FORUM_ID),
        guild_id=int(GUILD_ID),
        author_id=int(USER_ID),
        is_bot=False,
        content=f"<@{bot_uid}> ping without eyes",
        mentions=[SimpleNamespace(id=bot_uid)],
    )
    assert await bot.handle_inbound_message(forum_msg) is True
    assert forum_msg.reactions == []
    assert state.pending_topic_eyes == {}

    # Failures still surface ⚠️ when bridge_ack_reactions=True.
    fail_msg = FakeDiscordMessage(
        msg_id="2003",
        channel_id=int(DIRECTOR_CH_ID),
        channel_name="director",
        guild_id=int(GUILD_ID),
        author_id=int(USER_ID),
        is_bot=False,
        content="Fail delivery",
    )
    assert await bot.handle_inbound_message(fail_msg) is False
    assert fail_msg.reactions == ["\u26a0\ufe0f"]


class FakeStatusTransport:
    def __init__(self, states: list[tuple[int, dict[str, Any]]]) -> None:
        self.states = list(states)
        self.requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    async def post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float = 5.0,
    ) -> tuple[int, Any]:
        self.requests.append((url, dict(headers), dict(payload)))
        if not self.states:
            return 200, {"state": {"runState": "RUN_STATE_IDLE"}}
        return self.states.pop(0)


class FakeTypingChannel:
    def __init__(self, channel_id: int, name: str = "director") -> None:
        self.id = channel_id
        self.name = name
        self.parent_id = None
        self.typing_calls = 0

    async def typing(self) -> None:
        self.typing_calls += 1


def test_typing_indicator_config_validation(tmp_path: Path) -> None:
    cfg = DiscordConfig.from_env(
        repo_root=tmp_path,
        environ={
            "DISCORD_BRIDGE_TYPING_INDICATOR": "true",
            "DISCORD_BRIDGE_TYPING_MODE": "discord_only",
            "DISCORD_BRIDGE_TYPING_POLL_S": "2.5",
            "DISCORD_BRIDGE_TYPING_REFRESH_S": "8.0",
        },
    )
    assert cfg.bridge_typing_indicator is True
    assert cfg.bridge_typing_mode == "discord_only"
    assert cfg.bridge_typing_poll_s == 2.5
    assert cfg.bridge_typing_refresh_s == 8.0

    with pytest.raises(ValueError, match="DISCORD_BRIDGE_TYPING_MODE"):
        DiscordConfig(repo_root=tmp_path, bridge_typing_mode="invalid")
    with pytest.raises(ValueError, match="DISCORD_BRIDGE_TYPING_POLL_S"):
        DiscordConfig(repo_root=tmp_path, bridge_typing_poll_s=0.1)
    with pytest.raises(ValueError, match="DISCORD_BRIDGE_TYPING_REFRESH_S"):
        DiscordConfig(repo_root=tmp_path, bridge_typing_refresh_s=12.0)


@pytest.mark.anyio
async def test_bridge_get_director_run_state_and_typing_indicator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_exe = tmp_path / "language_server.exe"
    fake_exe.write_bytes(b"")
    cfg = _make_config(tmp_path)
    cfg.agentapi_exe = str(fake_exe)
    cfg.bridge_typing_indicator = True
    cfg.bridge_typing_mode = "always"
    cfg.bridge_typing_refresh_s = 7.5

    # Missing LS env returns None gracefully.
    monkeypatch.delenv("ANTIGRAVITY_LS_ADDRESS", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_CSRF_TOKEN", raising=False)
    status_tp = FakeStatusTransport(
        [
            (200, {"state": {"runState": "RUN_STATE_RUNNING"}}),
            (200, {"state": {"runState": "RUN_STATE_RUNNING"}}),
            (200, {"state": {"runState": "RUN_STATE_RUNNING"}}),
            (200, {"state": {"runState": "RUN_STATE_IDLE"}}),
            (200, {"state": {"runState": "RUN_STATE_RUNNING"}}),
            (500, {}),
        ]
    )
    bridge = AntigravityBridge(config=cfg, status_transport=status_tp)
    assert await bridge.get_director_run_state() is None

    monkeypatch.setenv("ANTIGRAVITY_LS_ADDRESS", "localhost:1265")
    monkeypatch.setenv("ANTIGRAVITY_CSRF_TOKEN", "csrf-abc")

    clock = VirtualClock(start=100.0)
    bot = DiscordBridgeBot(config=cfg, bridge=bridge, clock=clock)
    dir_ch = FakeTypingChannel(int(DIRECTOR_CH_ID), "director")

    # Verify real discord.TextChannel exposes `.typing()` (discord.py 2.x removed `trigger_typing`).
    assert hasattr(discord.TextChannel, "typing")

    # 1. Transition to RUNNING triggers typing immediately + verifies exact RPC payload/headers.
    assert await bot.sync_typing_once(dir_ch) is True
    assert dir_ch.typing_calls == 1
    req_url, req_headers, req_body = status_tp.requests[0]
    assert req_url == "http://localhost:1265/product.v1.ConversationService/GetConversation"
    assert req_headers["Connect-Protocol-Version"] == "1"
    assert req_headers["x-antigravity-csrf-token"] == "csrf-abc"
    assert req_body == {"conversationId": DEFAULT_DIRECTOR_CONVERSATION_ID}

    # 2. Within refresh window (4s < 7.5s): does not spam typing.
    clock.advance(4.0)
    assert await bot.sync_typing_once(dir_ch) is False
    assert dir_ch.typing_calls == 1

    # 3. Past refresh window (8s >= 7.5s): refreshes typing pulse.
    clock.advance(4.0)
    assert await bot.sync_typing_once(dir_ch) is True
    assert dir_ch.typing_calls == 2

    # 4. IDLE clears timer; next RUNNING pulses immediately.
    assert await bot.sync_typing_once(dir_ch) is False
    assert await bot.sync_typing_once(dir_ch) is True
    assert dir_ch.typing_calls == 3

    # 5. HTTP 500 handled gracefully without raising.
    assert await bot.sync_typing_once(dir_ch) is False

    # 6. Security: typing check strictly refuses #general or #alerts.
    with pytest.raises(GeneralChannelBlockedError):
        await bot.sync_typing_once(FakeTypingChannel(int(GENERAL_ID), "general"))
    with pytest.raises(ChannelAccessDeniedError):
        await bot.sync_typing_once(FakeTypingChannel(int(ALERTS_CH_ID), "alerts"))

    # 7. discord_only mode ignores non-Discord runs until an inbound #director message arrives.
    cfg_only = _make_config(tmp_path)
    cfg_only.agentapi_exe = str(fake_exe)
    cfg_only.bridge_typing_indicator = True
    cfg_only.bridge_typing_mode = "discord_only"
    cfg_only.bridge_eyes_reaction = False
    status_only = FakeStatusTransport(
        [
            (200, {"state": {"runState": "RUN_STATE_RUNNING"}}),
            (200, {"state": {"runState": "RUN_STATE_RUNNING"}}),
            (200, {"state": {"runState": "RUN_STATE_IDLE"}}),
            (200, {"state": {"runState": "RUN_STATE_RUNNING"}}),
        ]
    )
    runner_only = FakeSubprocessRunner([(0, "{}", "")])
    bridge_only = AntigravityBridge(config=cfg_only, runner=runner_only, status_transport=status_only)
    clock_only = VirtualClock(start=200.0)
    bot_only = DiscordBridgeBot(config=cfg_only, bridge=bridge_only, clock=clock_only)
    dir_ch2 = FakeTypingChannel(int(DIRECTOR_CH_ID), "director")

    # Non-Discord run does not trigger typing in discord_only mode.
    assert await bot_only.sync_typing_once(dir_ch2) is False
    assert dir_ch2.typing_calls == 0

    # Inbound #director message triggers immediate typing + enables refresh until IDLE.
    inbound = FakeDiscordMessage(
        msg_id="3001",
        channel_id=int(DIRECTOR_CH_ID),
        channel_name="director",
        guild_id=int(GUILD_ID),
        author_id=int(USER_ID),
        is_bot=False,
        content="Ping Director",
    )
    inbound.channel = dir_ch2  # type: ignore[assignment]
    assert await bot_only.handle_inbound_message(inbound) is True
    assert dir_ch2.typing_calls == 1

    clock_only.advance(8.0)
    assert await bot_only.sync_typing_once(dir_ch2) is True
    assert dir_ch2.typing_calls == 2

    # Transition to IDLE resets _typing_active_for_discord -> subsequent non-Discord run is ignored.
    assert await bot_only.sync_typing_once(dir_ch2) is False
    assert await bot_only.sync_typing_once(dir_ch2) is False
    assert dir_ch2.typing_calls == 2

    # Disabled typing indicator never polls or triggers typing.
    cfg_off = _make_config(tmp_path)
    cfg_off.bridge_typing_indicator = False
    bot_off = DiscordBridgeBot(config=cfg_off, bridge=bridge_only)
    assert await bot_off.sync_typing_once(dir_ch2) is False


@pytest.mark.anyio
async def test_eyes_clearing_and_reactions_director_and_forum(tmp_path: Path) -> None:
    svc, transport, _ = _make_service(tmp_path)
    dir_caller = CallerContext(verified_conversation_id=DEFAULT_DIRECTOR_CONVERSATION_ID, verification_source="meta")
    agent_caller = CallerContext(verified_conversation_id="18a4db44-9e44-4e98-8997-3ec1fd3ca5b1", verification_source="env_conv")

    # Seed bot 👀 reaction on #director message 900000000000000010 and track in state.json.
    transport.messages[DIRECTOR_CH_ID][0]["reactions"] = [
        {"count": 1, "me": True, "emoji": {"id": None, "name": "\U0001f440"}},
        {"count": 1, "me": False, "emoji": {"id": None, "name": "\u2764\ufe0f"}},
    ]
    svc.state.mark_director_message_processed("900000000000000010", mark_pending_eyes=True)

    # 1. director_react(clear_existing=True) clears bot's 👀 (keeps non-me ❤️) and adds 👍.
    react_res = await svc.director_react(
        message_id="900000000000000010",
        emoji="\U0001f44d",
        caller=dir_caller,
        clear_existing=True,
    )
    assert react_res["cleared_reactions"] == ["\U0001f440"]
    dir_rxns = transport.messages[DIRECTOR_CH_ID][0]["reactions"]
    assert {r["emoji"]["name"] for r in dir_rxns if r.get("me")} == {"\U0001f44d"}
    assert {r["emoji"]["name"] for r in dir_rxns if not r.get("me")} == {"\u2764\ufe0f"}
    assert svc.state.pending_eyes_message_ids == []

    # 2. Switching to 🔥 with clear_existing=True clears 👍 and keeps 🔥; clear_existing=False keeps both.
    react_res2 = await svc.director_react(
        message_id="900000000000000010",
        emoji="\U0001f525",
        caller=dir_caller,
        clear_existing=True,
    )
    assert react_res2["cleared_reactions"] == ["\U0001f44d"]
    assert {r["emoji"]["name"] for r in transport.messages[DIRECTOR_CH_ID][0]["reactions"] if r.get("me")} == {"\U0001f525"}

    react_res3 = await svc.director_react(
        message_id="900000000000000010",
        emoji="\u2705",
        caller=dir_caller,
        clear_existing=False,
    )
    assert react_res3["cleared_reactions"] == []
    assert {r["emoji"]["name"] for r in transport.messages[DIRECTOR_CH_ID][0]["reactions"] if r.get("me")} == {"\U0001f525", "\u2705"}

    # 3. director_unreact removes only the requested bot reaction (404 ignored cleanly).
    unreact_res = await svc.director_unreact(
        message_id="900000000000000010",
        emoji="\U0001f525",
        caller=dir_caller,
    )
    assert unreact_res["removed"] is True
    unreact_missing = await svc.director_unreact(
        message_id="900000000000000010",
        emoji="\U0001f525",
        caller=dir_caller,
    )
    assert unreact_missing["removed"] is False

    # 4. director_reply with omitted reply_to_message_id clears all pending 👀 from state.json (ignoring 404).
    transport.messages[DIRECTOR_CH_ID][0]["reactions"].append(
        {"count": 1, "me": True, "emoji": {"id": None, "name": "\U0001f440"}}
    )
    svc.state.mark_director_message_processed("900000000000000010", mark_pending_eyes=True)
    svc.state.mark_director_message_processed("900000000000000099", mark_pending_eyes=True)
    reply_res = await svc.director_reply(message="All caught up.", caller=dir_caller)
    assert reply_res["eyes_cleared_message_ids"] == ["900000000000000010"]
    assert svc.state.pending_eyes_message_ids == []

    # 5. General agents strictly blocked from director_react / director_unreact.
    with pytest.raises(DirectorAccessDeniedError):
        await svc.director_react(message_id="900000000000000010", emoji="\U0001f44d", caller=agent_caller)
    with pytest.raises(DirectorAccessDeniedError):
        await svc.director_unreact(message_id="900000000000000010", emoji="\U0001f44d", caller=agent_caller)

    # 6. agents Forum topic reactions + post_to_topic auto-clearing pending_topic_eyes!
    topic_msg_id = transport.messages[TOPIC_1_ID][0]["id"]
    transport.messages[TOPIC_1_ID][0]["reactions"] = [
        {"count": 1, "me": True, "emoji": {"id": None, "name": "\U0001f440"}}
    ]
    svc.state.mark_forum_message_processed(TOPIC_1_ID, topic_msg_id, mark_pending_eyes=True)

    f_react = await svc.react_to_topic_message(
        topic_id=TOPIC_1_ID,
        message_id=topic_msg_id,
        emoji="\U0001f44d",
        clear_existing=True,
    )
    assert f_react["cleared_reactions"] == ["\U0001f440"]
    assert {r["emoji"]["name"] for r in transport.messages[TOPIC_1_ID][0]["reactions"] if r.get("me")} == {"\U0001f44d"}

    f_unreact = await svc.unreact_to_topic_message(
        topic_id=TOPIC_1_ID,
        message_id=topic_msg_id,
        emoji="\U0001f44d",
    )
    assert f_unreact["removed"] is True

    # Re-seed 👀 on latest topic message and verify post_to_topic(reply_to_message_id=...)
    # elides message_reference when it's latest, clears 👀, and keeps reference when older!
    latest_topic_msg_id = transport.messages[TOPIC_1_ID][0]["id"]
    older_topic_msg_id = transport.messages[TOPIC_1_ID][-1]["id"]
    transport.messages[TOPIC_1_ID][0]["reactions"] = [
        {"count": 1, "me": True, "emoji": {"id": None, "name": "\U0001f440"}}
    ]
    svc.state.mark_forum_message_processed(TOPIC_1_ID, latest_topic_msg_id, mark_pending_eyes=True)
    post_res = await svc.post_to_topic(
        topic_id=TOPIC_1_ID,
        message="Tested both KL values.",
        caller=agent_caller,
        sender_role="PPO Researcher",
        reply_to_message_id=latest_topic_msg_id,
    )
    assert post_res["reply_reference_used"] is False
    assert transport.messages[TOPIC_1_ID][-1]["message_reference"] is None
    assert post_res["eyes_cleared_message_ids"] == [latest_topic_msg_id]
    assert TOPIC_1_ID not in svc.state.pending_topic_eyes

    # Replying to an older message in the same topic retains message_reference.
    post_older = await svc.post_to_topic(
        topic_id=TOPIC_1_ID,
        message="Addressing older point.",
        caller=agent_caller,
        sender_role="PPO Researcher",
        reply_to_message_id=older_topic_msg_id,
    )
    assert post_older["reply_reference_used"] is True
    assert transport.messages[TOPIC_1_ID][-1]["message_reference"] == {
        "message_id": older_topic_msg_id,
        "fail_if_not_exists": False,
    }

    # 7. Reaction REST policy blocks #general, #alerts, unknown channels, and non-@me deletion.
    with pytest.raises(GeneralChannelBlockedError):
        await svc.react_to_topic_message(topic_id=GENERAL_ID, message_id="999", emoji="\U0001f44d")
    with pytest.raises(ChannelAccessDeniedError):
        await svc.react_to_topic_message(topic_id=ALERTS_CH_ID, message_id="999", emoji="\U0001f44d")
    with pytest.raises(ChannelAccessDeniedError):
        await svc.client.request(
            "DELETE",
            f"/channels/{DIRECTOR_CH_ID}/messages/900000000000000010/reactions/%F0%9F%91%80/{USER_ID}",
        )


@pytest.mark.anyio
async def test_director_reply_and_post_to_topic_png_attachments(tmp_path: Path) -> None:
    svc, transport, _ = _make_service(tmp_path)
    dir_caller = CallerContext(
        verified_conversation_id=DEFAULT_DIRECTOR_CONVERSATION_ID,
        verification_source="meta",
    )
    agent_caller = CallerContext(
        verified_conversation_id="18a4db44-9e44-4e98-8997-3ec1fd3ca5b1",
        verification_source="env_conv",
    )

    chart_png = tmp_path / "elo_curve.png"
    chart_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 128)
    notes_txt = tmp_path / "summary.txt"
    notes_txt.write_text("Gauntlet summary", encoding="utf-8")

    # 1. director_reply with PNG + text sends multipart upload.
    res = await svc.director_reply(
        message="Here is the latest Elo curve.",
        caller=dir_caller,
        attachment_paths=[str(chart_png)],
    )
    assert res["attachments"] == ["elo_curve.png"]
    assert res["chunks_sent"] == 1
    assert len(transport.multipart_calls) == 1
    method, path, payload, file_meta = transport.multipart_calls[0]
    assert method == "POST"
    assert path == f"/channels/{DIRECTOR_CH_ID}/messages"
    assert payload["content"] == "Here is the latest Elo curve."
    assert payload["attachments"] == [{"id": 0, "filename": "elo_curve.png"}]
    assert file_meta == [("files[0]", "elo_curve.png", 136, "image/png")]

    # 2. Attachment-only director_reply (empty message) works cleanly.
    res_only = await svc.director_reply(
        message="",
        caller=dir_caller,
        attachment_paths=[str(chart_png), str(notes_txt)],
    )
    assert res_only["attachments"] == ["elo_curve.png", "summary.txt"]
    assert res_only["chunks_sent"] == 1
    assert transport.multipart_calls[1][2].get("content") is None
    assert len(transport.multipart_calls[1][3]) == 2

    # 3. post_to_topic with PNG attachment stamps sender and uploads multipart.
    res_topic = await svc.post_to_topic(
        topic_id=TOPIC_1_ID,
        message="",
        caller=agent_caller,
        sender_role="Eval Lead",
        attachment_paths=[str(chart_png)],
    )
    assert res_topic["attachments"] == ["elo_curve.png"]
    assert transport.multipart_calls[2][1] == f"/channels/{TOPIC_1_ID}/messages"
    assert transport.multipart_calls[2][2]["content"].startswith("**[Agent: Eval Lead | conv:18a4db44]**")

    # 4. Validation errors: missing file, oversized >8 MiB, >10 files, sensitive .env file.
    with pytest.raises(FileNotFoundError):
        await svc.director_reply(
            message="missing",
            caller=dir_caller,
            attachment_paths=[str(tmp_path / "does_not_exist.png")],
        )

    huge_png = tmp_path / "huge.png"
    huge_png.write_bytes(b"x" * (8 * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="8 MiB"):
        await svc.director_reply(
            message="too big",
            caller=dir_caller,
            attachment_paths=[str(huge_png)],
        )

    with pytest.raises(ValueError, match="at most 10"):
        await svc.director_reply(
            message="too many",
            caller=dir_caller,
            attachment_paths=[str(chart_png)] * 11,
        )

    secret_env = tmp_path / ".env.discord"
    secret_env.write_text("DISCORD_BOT_TOKEN=secret\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sensitive file"):
        await svc.director_reply(
            message="oops",
            caller=dir_caller,
            attachment_paths=[str(secret_env)],
        )

    # 5. Security: general agent blocked from director_reply BEFORE touching disk, and #general blocked on post_to_topic.
    with pytest.raises(DirectorAccessDeniedError):
        await svc.director_reply(
            message="hijack",
            caller=agent_caller,
            attachment_paths=[str(tmp_path / "nonexistent_should_not_even_stat.png")],
        )
    with pytest.raises(GeneralChannelBlockedError):
        await svc.post_to_topic(
            topic_id=GENERAL_ID,
            message="nope",
            caller=agent_caller,
            attachment_paths=[str(chart_png)],
        )


# ---------------------------------------------------------------------------
# 7. Full MCP Protocol Round-Trip & Schema Tests
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_mcp_server_tool_schemas_and_access_control_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTIGRAVITY_CONVERSATION_ID", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_SOURCE_METADATA", raising=False)
    monkeypatch.delenv("DISCORD_MCP_CALLER_CONVERSATION_ID", raising=False)

    svc, _, _ = _make_service(tmp_path)
    mcp, _ = build_mcp_server(service=svc)

    async with create_client_server_memory_streams() as (client_streams, server_streams):
        async with anyio.create_task_group() as tg:
            tg.start_soon(
                mcp._lowlevel_server.run,
                server_streams[0],
                server_streams[1],
                mcp._lowlevel_server.create_initialization_options(),
            )
            async with ClientSession(client_streams[0], client_streams[1]) as session:
                await session.initialize()
                listed = await session.list_tools()
                tools_by_name = {t.name: t for t in listed.tools}

                assert set(tools_by_name) == {
                    "list_agent_topics",
                    "read_topic",
                    "create_agent_topic",
                    "post_to_topic",
                    "react_to_topic_message",
                    "unreact_to_topic_message",
                    "list_read_only_channels",
                    "read_read_only_channel",
                    "raise_urgent_alert",
                    "director_reply",
                    "director_read_channel",
                    "director_react",
                    "director_unreact",
                }
                # No general #alerts posting tool or general channel read/write tools exist.
                assert "post_to_alerts" not in tools_by_name
                assert "read_channel" not in tools_by_name

                alert_schema = tools_by_name["raise_urgent_alert"].input_schema
                assert alert_schema["properties"]["severity"]["enum"] == ["high", "critical"]
                assert "NEVER use for routine status updates" in (
                    tools_by_name["raise_urgent_alert"].description or ""
                )

                # #general blocked over MCP.
                res_gen = await session.call_tool("read_topic", {"topic_id": GENERAL_ID})
                assert res_gen.is_error is True
                assert "HUMAN-ONLY" in res_gen.content[0].text

                # General agent blocked from #director over MCP (both unverified and wrong _meta).
                res_dir_denied = await session.call_tool(
                    "director_reply",
                    {
                        "message": "hijack",
                        "conversation_id": DEFAULT_DIRECTOR_CONVERSATION_ID,
                    },
                )
                assert res_dir_denied.is_error is True
                assert "Access denied" in res_dir_denied.content[0].text

                res_dir_other_meta = await session.call_tool(
                    "director_reply",
                    {
                        "message": "hijack2",
                        "conversation_id": DEFAULT_DIRECTOR_CONVERSATION_ID,
                    },
                    meta=RequestParamsMeta(
                        conversationId="18a4db44-9e44-4e98-8997-3ec1fd3ca5b1"
                    ),
                )
                assert res_dir_other_meta.is_error is True
                assert "allowlist" in res_dir_other_meta.content[0].text

                # Routine severity rejected at MCP schema/validation level.
                res_low = await session.call_tool(
                    "raise_urgent_alert",
                    {
                        "title": "Routine",
                        "summary": "All good",
                        "action_needed": "None",
                        "severity": "low",
                    },
                )
                assert res_low.is_error is True

                # Topic creation & listing works over MCP.
                res_list = await session.call_tool("list_agent_topics", {})
                assert res_list.is_error is False
                payload = json.loads(res_list.content[0].text)
                assert payload["count"] == 2

                # Director allowed via wire _meta.conversationId even without env var.
                res_dir_meta_ok = await session.call_tool(
                    "director_reply",
                    {"message": "Wire meta check."},
                    meta=RequestParamsMeta(conversationId=DEFAULT_DIRECTOR_CONVERSATION_ID),
                )
                assert res_dir_meta_ok.is_error is False
                meta_payload = json.loads(res_dir_meta_ok.content[0].text)
                assert meta_payload["channel_id"] == DIRECTOR_CH_ID
                assert meta_payload["director_conversation_id"] == DEFAULT_DIRECTOR_CONVERSATION_ID

                # Director allowed when ANTIGRAVITY_CONVERSATION_ID matches allowlist.
                monkeypatch.setenv("ANTIGRAVITY_CONVERSATION_ID", DEFAULT_DIRECTOR_CONVERSATION_ID)
                assert "attachment_paths" in tools_by_name["director_reply"].input_schema["properties"]
                assert "attachment_paths" in tools_by_name["post_to_topic"].input_schema["properties"]
                mcp_png = tmp_path / "mcp_plot.png"
                mcp_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"1" * 32)
                res_dir_ok = await session.call_tool(
                    "director_reply",
                    {
                        "message": "Proceed with 8B->9B run.",
                        "attachment_paths": [str(mcp_png)],
                    },
                )
                assert res_dir_ok.is_error is False
                ok_payload = json.loads(res_dir_ok.content[0].text)
                assert ok_payload["attachments"] == ["mcp_plot.png"]
                assert ok_payload["channel_id"] == DIRECTOR_CH_ID
                assert ok_payload["director_conversation_id"] == DEFAULT_DIRECTOR_CONVERSATION_ID

            tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_hide_director_tools_option(tmp_path: Path) -> None:
    svc, _, _ = _make_service(tmp_path, hide_director_tools=True)
    mcp, _ = build_mcp_server(service=svc)

    async with create_client_server_memory_streams() as (client_streams, server_streams):
        async with anyio.create_task_group() as tg:
            tg.start_soon(
                mcp._lowlevel_server.run,
                server_streams[0],
                server_streams[1],
                mcp._lowlevel_server.create_initialization_options(),
            )
            async with ClientSession(client_streams[0], client_streams[1]) as session:
                await session.initialize()
                listed = await session.list_tools()
                names = {t.name for t in listed.tools}
                assert "director_reply" not in names
                assert "director_read_channel" not in names
                assert "director_react" not in names
                assert "director_unreact" not in names
                assert {
                    "list_agent_topics",
                    "read_topic",
                    "create_agent_topic",
                    "post_to_topic",
                    "react_to_topic_message",
                    "unreact_to_topic_message",
                    "raise_urgent_alert",
                    "list_read_only_channels",
                    "read_read_only_channel",
                } == names
            tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_stdio_entrypoint_roundtrip(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env_file = tmp_path / ".env.discord"
    env_file.write_text(
        "\n".join(
            [
                f"DISCORD_GENERAL_CHANNEL_ID={GENERAL_ID}",
                f"DISCORD_AGENTS_FORUM_ID={FORUM_ID}",
                f"DISCORD_DIRECTOR_CHANNEL_ID={DIRECTOR_CH_ID}",
                f"DISCORD_ALERTS_CHANNEL_ID={ALERTS_CH_ID}",
                f"DISCORD_READ_ONLY_CHANNEL_IDS={READ_ONLY_ANNOUNCEMENTS_ID}",
                f"DISCORD_MCP_STATE_PATH={tmp_path / 'state.json'}",
            ]
        ),
        encoding="utf-8",
    )
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "tools.discord_mcp"],
        env={
            "PYTHONPATH": str(repo_root),
            "AGUDO2_REPO_ROOT": str(repo_root),
            "DISCORD_ENV_FILE": str(env_file),
            "PYTHONUNBUFFERED": "1",
        },
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init_res = await session.initialize()
            assert init_res.server_info.name == "agudo2-discord"
            listed = await session.list_tools()
            names = {t.name for t in listed.tools}
            assert "list_agent_topics" in names
            assert "raise_urgent_alert" in names
            assert "director_reply" in names
            assert "director_react" in names
            assert "director_unreact" in names
            assert "react_to_topic_message" in names
            assert "unreact_to_topic_message" in names
            assert "list_read_only_channels" in names
            assert "read_read_only_channel" in names


def test_read_only_channel_config_validation_and_env(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="DISCORD_GENERAL_CHANNEL_ID"):
        _make_config(tmp_path, read_only_channel_ids=(GENERAL_ID,))

    for bad_id in (FORUM_ID, DIRECTOR_CH_ID, ALERTS_CH_ID):
        with pytest.raises(ValueError, match="collides with"):
            _make_config(tmp_path, read_only_channel_ids=(bad_id,))

    dedup_cfg = _make_config(
        tmp_path,
        read_only_channel_ids=(READ_ONLY_ANNOUNCEMENTS_ID, READ_ONLY_ANNOUNCEMENTS_ID),
    )
    assert dedup_cfg.read_only_channel_ids == (READ_ONLY_ANNOUNCEMENTS_ID,)
    assert READ_ONLY_ANNOUNCEMENTS_ID in dedup_cfg.allowed_channel_ids

    env_file = tmp_path / ".env.discord"
    extra_ro_id = "1581953414076563499"
    env_file.write_text(
        "\n".join(
            [
                f"DISCORD_GENERAL_CHANNEL_ID={GENERAL_ID}",
                f"DISCORD_AGENTS_FORUM_ID={FORUM_ID}",
                f"DISCORD_DIRECTOR_CHANNEL_ID={DIRECTOR_CH_ID}",
                f"DISCORD_ALERTS_CHANNEL_ID={ALERTS_CH_ID}",
                f"DISCORD_READ_ONLY_CHANNEL_IDS={READ_ONLY_ANNOUNCEMENTS_ID},{extra_ro_id}",
                f"DISCORD_ANNOUNCEMENTS_CHANNEL_ID={READ_ONLY_ANNOUNCEMENTS_ID}",
            ]
        ),
        encoding="utf-8",
    )
    loaded = DiscordConfig.from_env(repo_root=tmp_path, env_file=env_file, environ={})
    assert loaded.read_only_channel_ids == (READ_ONLY_ANNOUNCEMENTS_ID, extra_ro_id)
    assert extra_ro_id in loaded.allowed_channel_ids


@pytest.mark.anyio
async def test_read_only_channels_list_read_and_write_blocks(tmp_path: Path) -> None:
    svc, _, _ = _make_service(tmp_path)

    listed = await svc.list_read_only_channels()
    assert listed["count"] == 1
    assert listed["channels"][0]["id"] == READ_ONLY_ANNOUNCEMENTS_ID
    assert listed["channels"][0]["name"] == "rlgym-announcements"
    assert listed["channels"][0]["type"] == 5

    res = await svc.read_read_only_channel(channel_id=READ_ONLY_ANNOUNCEMENTS_ID, limit=20)
    assert res["channel_id"] == READ_ONLY_ANNOUNCEMENTS_ID
    assert res["channel_name"] == "rlgym-announcements"
    assert res["channel_type"] == 5
    assert res["read_only"] is True
    assert res["count"] == 2
    assert [m["id"] for m in res["messages"]] == [
        "900000000000000020",
        "900000000000000021",
    ]

    with pytest.raises(GeneralChannelBlockedError):
        await svc.read_read_only_channel(channel_id=GENERAL_ID)
    for forbidden_id in (DIRECTOR_CH_ID, ALERTS_CH_ID, UNKNOWN_CH_ID, FORUM_ID):
        with pytest.raises(ChannelAccessDeniedError):
            await svc.read_read_only_channel(channel_id=forbidden_id)

    for method, path in (
        ("POST", f"/channels/{READ_ONLY_ANNOUNCEMENTS_ID}/messages"),
        ("PATCH", f"/channels/{READ_ONLY_ANNOUNCEMENTS_ID}"),
        ("DELETE", f"/channels/{READ_ONLY_ANNOUNCEMENTS_ID}/messages"),
        ("POST", f"/channels/{READ_ONLY_ANNOUNCEMENTS_ID}/threads"),
        ("PUT", f"/channels/{READ_ONLY_ANNOUNCEMENTS_ID}/messages/900000000000000021/reactions/%F0%9F%91%80/@me"),
        ("DELETE", f"/channels/{READ_ONLY_ANNOUNCEMENTS_ID}/messages/900000000000000021/reactions/%F0%9F%91%80/@me"),
    ):
        with pytest.raises(ChannelAccessDeniedError):
            await svc.client.request(method, path)

    caller = CallerContext(agent_role="Tester", declared_conversation_id="tester-1")
    with pytest.raises(ChannelAccessDeniedError):
        await svc.post_to_topic(
            topic_id=READ_ONLY_ANNOUNCEMENTS_ID,
            message="Should never be sent",
            caller=caller,
        )

    empty_svc, _, _ = _make_service(tmp_path, read_only_channel_ids=())
    assert await empty_svc.list_read_only_channels() == {"count": 0, "channels": []}
    with pytest.raises(ChannelAccessDeniedError):
        await empty_svc.read_read_only_channel(channel_id=READ_ONLY_ANNOUNCEMENTS_ID)


def test_daemon_ignores_read_only_channels(tmp_path: Path) -> None:
    policy = DiscordAccessPolicy(_make_config(tmp_path))
    route, reason = policy.authorize_inbound_event(
        guild_id=GUILD_ID,
        channel_id=READ_ONLY_ANNOUNCEMENTS_ID,
        user_id=USER_ID,
        is_bot=False,
        channel_name="rlgym-announcements",
        bot_mentioned=True,
    )
    assert route is None
    assert reason == "ignored_non_bridged_channel"

    thread_route, thread_reason = policy.authorize_inbound_event(
        guild_id=GUILD_ID,
        channel_id="1581953414076563477",
        parent_id=READ_ONLY_ANNOUNCEMENTS_ID,
        user_id=USER_ID,
        is_bot=False,
        channel_name="release-thread",
        bot_mentioned=True,
    )
    assert thread_route is None
    assert thread_reason == "ignored_non_bridged_channel"


@pytest.mark.anyio
async def test_mcp_read_only_channels_roundtrip(tmp_path: Path) -> None:
    svc, _, _ = _make_service(tmp_path)
    mcp, _ = build_mcp_server(service=svc)

    async with create_client_server_memory_streams() as (client_streams, server_streams):
        async with anyio.create_task_group() as tg:
            tg.start_soon(
                mcp._lowlevel_server.run,
                server_streams[0],
                server_streams[1],
                mcp._lowlevel_server.create_initialization_options(),
            )
            async with ClientSession(client_streams[0], client_streams[1]) as session:
                await session.initialize()

                listed_res = await session.call_tool("list_read_only_channels", {})
                assert listed_res.is_error is False
                listed_payload = json.loads(listed_res.content[0].text)
                assert listed_payload["count"] == 1
                assert listed_payload["channels"][0]["id"] == READ_ONLY_ANNOUNCEMENTS_ID

                read_res = await session.call_tool(
                    "read_read_only_channel",
                    {"channel_id": READ_ONLY_ANNOUNCEMENTS_ID, "limit": 10},
                )
                assert read_res.is_error is False
                read_payload = json.loads(read_res.content[0].text)
                assert read_payload["read_only"] is True
                assert read_payload["count"] == 2
                assert read_payload["messages"][-1]["content"] == "RLGym v2.1.0 released."

                blocked_res = await session.call_tool(
                    "read_read_only_channel",
                    {"channel_id": GENERAL_ID},
                )
                assert blocked_res.is_error is True

            tg.cancel_scope.cancel()


class FakeHistoryChannel:
    def __init__(
        self,
        channel_id: int,
        messages: list[FakeDiscordMessage],
        *,
        name: str = "director",
        guild_id: int | None = None,
    ) -> None:
        self.id = channel_id
        self.name = name
        self.parent_id = None
        self.guild = SimpleNamespace(id=guild_id or int(GUILD_ID))
        self._messages = list(messages)
        self.history_limits: list[int] = []

    async def history(self, *, limit: int = 20):
        self.history_limits.append(limit)
        # Discord history() defaults to newest-first.
        ordered = sorted(self._messages, key=lambda m: m.id, reverse=True)[:limit]
        for msg in ordered:
            yield msg


@pytest.mark.anyio
async def test_bridge_timeout_retry_and_catchup_config_validation(tmp_path: Path) -> None:
    default_cfg = _make_config(tmp_path)
    assert default_cfg.bridge_timeout_s == 60.0
    assert default_cfg.bridge_delivery_max_attempts == 3
    assert default_cfg.bridge_delivery_retry_backoff_s == 2.0
    assert default_cfg.bridge_catchup_limit == 20
    assert default_cfg.bridge_catchup_max_age_s == 600.0
    assert default_cfg.bridge_catchup_delay_s == 15.0

    cfg = DiscordConfig.from_env(
        repo_root=tmp_path,
        environ={
            "DISCORD_BRIDGE_TIMEOUT_S": "75.5",
            "DISCORD_BRIDGE_DELIVERY_MAX_ATTEMPTS": "4",
            "DISCORD_BRIDGE_DELIVERY_RETRY_BACKOFF_S": "1.5",
            "DISCORD_BRIDGE_CATCHUP_LIMIT": "35",
            "DISCORD_BRIDGE_CATCHUP_MAX_AGE_S": "900",
            "DISCORD_BRIDGE_CATCHUP_DELAY_S": "10",
        },
    )
    assert cfg.bridge_timeout_s == 75.5
    assert cfg.bridge_delivery_max_attempts == 4
    assert cfg.bridge_delivery_retry_backoff_s == 1.5
    assert cfg.bridge_catchup_limit == 35
    assert cfg.bridge_catchup_max_age_s == 900.0
    assert cfg.bridge_catchup_delay_s == 10.0

    with pytest.raises(ValueError, match="DISCORD_BRIDGE_TIMEOUT_S"):
        DiscordConfig(repo_root=tmp_path, bridge_timeout_s=0.5)
    with pytest.raises(ValueError, match="DISCORD_BRIDGE_DELIVERY_MAX_ATTEMPTS"):
        DiscordConfig(repo_root=tmp_path, bridge_delivery_max_attempts=0)
    with pytest.raises(ValueError, match="DISCORD_BRIDGE_DELIVERY_MAX_ATTEMPTS"):
        DiscordConfig(repo_root=tmp_path, bridge_delivery_max_attempts=6)
    with pytest.raises(ValueError, match="DISCORD_BRIDGE_DELIVERY_RETRY_BACKOFF_S"):
        DiscordConfig(repo_root=tmp_path, bridge_delivery_retry_backoff_s=-1.0)
    with pytest.raises(ValueError, match="DISCORD_BRIDGE_CATCHUP_LIMIT"):
        DiscordConfig(repo_root=tmp_path, bridge_catchup_limit=101)
    with pytest.raises(ValueError, match="DISCORD_BRIDGE_CATCHUP_MAX_AGE_S"):
        DiscordConfig(repo_root=tmp_path, bridge_catchup_max_age_s=-1.0)
    with pytest.raises(ValueError, match="DISCORD_BRIDGE_CATCHUP_DELAY_S"):
        DiscordConfig(repo_root=tmp_path, bridge_catchup_delay_s=-1.0)

    fake_exe = tmp_path / "language_server.exe"
    fake_exe.write_bytes(b"")
    cfg.agentapi_exe = str(fake_exe)
    runner = FakeSubprocessRunner([(0, "{}", "")])
    bridge = AntigravityBridge(config=cfg, runner=runner)
    await bridge.deliver_director_message(
        author_name="Josh",
        author_id=USER_ID,
        content="Check timeout propagation",
    )
    assert runner.timeouts == [75.5]


@pytest.mark.anyio
async def test_daemon_retries_transient_timeout_with_backoff_and_preserves_state(
    tmp_path: Path,
) -> None:
    fake_exe = tmp_path / "language_server.exe"
    fake_exe.write_bytes(b"")
    cfg = _make_config(tmp_path, bridge_as_user="auto")
    cfg.agentapi_exe = str(fake_exe)
    cfg.bridge_timeout_s = 60.0
    cfg.bridge_delivery_max_attempts = 3
    cfg.bridge_delivery_retry_backoff_s = 2.0
    cfg.bridge_eyes_reaction = False
    cfg.bridge_ack_reactions = True

    sleep_calls: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    bot_uid = 999888777666555444

    # 1. Two timeouts then success on attempt 3 for #director.
    runner = FakeSubprocessRunner(
        [
            BridgeDeliveryError("Timed out after 60.0s waiting for agentapi send-message."),
            BridgeDeliveryError("Timed out after 60.0s waiting for agentapi send-message."),
            (0, "{}", ""),
            # Forum mention: 1 transient timeout then success on attempt 2.
            BridgeDeliveryError("Timed out after 60.0s waiting for agentapi send-message."),
            (0, "{}", ""),
            # Exhausted #director failure: 3 consecutive timeouts.
            BridgeDeliveryError("Timed out after 60.0s waiting for agentapi send-message."),
            BridgeDeliveryError("Timed out after 60.0s waiting for agentapi send-message."),
            BridgeDeliveryError("Timed out after 60.0s waiting for agentapi send-message."),
        ]
    )
    bridge = AntigravityBridge(config=cfg, runner=runner)
    state = DiscordStateStore(cfg.state_path)  # type: ignore[arg-type]
    bot = DiscordBridgeBot(
        config=cfg,
        state=state,
        bridge=bridge,
        bot_user_id=bot_uid,
        sleep=fake_sleep,
    )

    dir_ok = FakeDiscordMessage(
        msg_id="5001",
        channel_id=int(DIRECTOR_CH_ID),
        channel_name="director",
        guild_id=int(GUILD_ID),
        author_id=int(USER_ID),
        is_bot=False,
        content="2400 RLGym would be how many Elo in our scale?",
    )
    assert await bot.handle_inbound_message(dir_ok) is True
    assert sleep_calls == [2.0, 4.0]
    assert len(runner.invocations) == 3
    assert runner.timeouts == [60.0, 60.0, 60.0]
    assert dir_ok.reactions == []
    assert state.is_director_message_processed("5001") is True
    assert state.last_director_message_id == "5001"

    sleep_calls.clear()
    forum_ok = FakeDiscordMessage(
        msg_id="5002",
        channel_id=int(TOPIC_1_ID),
        channel_name="Gen5 PPO hyperparams",
        parent_id=int(FORUM_ID),
        guild_id=int(GUILD_ID),
        author_id=int(USER_ID),
        is_bot=False,
        content=f"<@{bot_uid}> retry check",
        mentions=[SimpleNamespace(id=bot_uid)],
    )
    assert await bot.handle_inbound_message(forum_ok) is True
    assert sleep_calls == [2.0]
    assert state.is_forum_message_processed("5002") is True

    # 3. Exhausted failure leaves state.json unrecorded, marks ⚠️, and flags pending catch-up.
    sleep_calls.clear()
    dir_fail = FakeDiscordMessage(
        msg_id="5003",
        channel_id=int(DIRECTOR_CH_ID),
        channel_name="director",
        guild_id=int(GUILD_ID),
        author_id=int(USER_ID),
        is_bot=False,
        content="Should remain uncheckpointed on exhaustion",
    )
    assert await bot.handle_inbound_message(dir_fail) is False
    assert sleep_calls == [2.0, 4.0]
    assert dir_fail.reactions == ["\u26a0\ufe0f"]
    assert state.is_director_message_processed("5003") is False
    assert state.last_director_message_id == "5001"
    assert bot._pending_director_catchup is True


@pytest.mark.anyio
async def test_daemon_catchup_recovers_missed_message_without_double_delivery_or_cursor_regression(
    tmp_path: Path,
) -> None:
    fake_exe = tmp_path / "language_server.exe"
    fake_exe.write_bytes(b"")
    cfg = _make_config(tmp_path, bridge_as_user="auto")
    cfg.agentapi_exe = str(fake_exe)
    cfg.bridge_delivery_max_attempts = 1
    cfg.bridge_catchup_limit = 20
    cfg.bridge_catchup_max_age_s = 600.0
    cfg.bridge_eyes_reaction = False
    cfg.bridge_ack_reactions = True

    now_dt = datetime(2026, 12, 14, 13, 0, 0, tzinfo=UTC)
    now_ts = now_dt.timestamp()
    bot_uid = 999888777666555444

    # 1. Cold-start guard: empty state with reason="ready" skips pre-existing backlog.
    runner_empty = FakeSubprocessRunner([(0, "{}", "")])
    state_empty = DiscordStateStore(tmp_path / "empty_state.json")
    bot_empty = DiscordBridgeBot(
        config=cfg,
        state=state_empty,
        bridge=AntigravityBridge(config=cfg, runner=runner_empty),
        bot_user_id=bot_uid,
        wall_clock=lambda: now_ts,
    )
    recent_msg = FakeDiscordMessage(
        msg_id="1582017287752388701",
        channel_id=int(DIRECTOR_CH_ID),
        channel_name="director",
        guild_id=int(GUILD_ID),
        author_id=int(USER_ID),
        is_bot=False,
        content="Missed before fresh startup",
        created_at=now_dt - timedelta(seconds=30),
    )
    empty_hist_ch = FakeHistoryChannel(int(DIRECTOR_CH_ID), [recent_msg])
    assert await bot_empty.catch_up_director_messages(channel=empty_hist_ch, reason="ready") == 0
    assert len(runner_empty.invocations) == 0
    # On Gateway resume, recent unprocessed messages ARE recovered.
    assert await bot_empty.catch_up_director_messages(channel=empty_hist_ch, reason="resumed") == 1
    assert len(runner_empty.invocations) == 1

    # 2. Realistic outage/timeout scenario: M_old stale, M0 checkpointed, M1 missed (⚠️), M2 newer checkpointed.
    state = DiscordStateStore(cfg.state_path)  # type: ignore[arg-type]
    state.mark_director_message_processed("1582015777702412350")
    state.mark_director_message_processed("1582017567835291731")
    assert state.last_director_message_id == "1582017567835291731"

    m_stale = FakeDiscordMessage(
        msg_id="1582000000000000001",
        channel_id=int(DIRECTOR_CH_ID),
        channel_name="director",
        guild_id=int(GUILD_ID),
        author_id=int(USER_ID),
        is_bot=False,
        content="Too old to replay",
        created_at=now_dt - timedelta(seconds=1200),
    )
    m0 = FakeDiscordMessage(
        msg_id="1582015777702412350",
        channel_id=int(DIRECTOR_CH_ID),
        channel_name="director",
        guild_id=int(GUILD_ID),
        author_id=int(USER_ID),
        is_bot=False,
        content="Already delivered earlier",
        created_at=now_dt - timedelta(seconds=300),
    )
    m1_missed = FakeDiscordMessage(
        msg_id="1582017287752388701",
        channel_id=int(DIRECTOR_CH_ID),
        channel_name="director",
        guild_id=int(GUILD_ID),
        author_id=int(USER_ID),
        is_bot=False,
        content="2400 RLGym would be how many Elo in our scale?",
        created_at=now_dt - timedelta(seconds=90),
        reactions=["\u26a0\ufe0f"],
    )
    m2_followup = FakeDiscordMessage(
        msg_id="1582017567835291731",
        channel_id=int(DIRECTOR_CH_ID),
        channel_name="director",
        guild_id=int(GUILD_ID),
        author_id=int(USER_ID),
        is_bot=False,
        content="Huh - did that message fail to deliver?",
        created_at=now_dt - timedelta(seconds=30),
    )
    m_bot = FakeDiscordMessage(
        msg_id="1582017567835291799",
        channel_id=int(DIRECTOR_CH_ID),
        channel_name="director",
        guild_id=int(GUILD_ID),
        author_id=bot_uid,
        is_bot=True,
        content="Bot reply",
        created_at=now_dt - timedelta(seconds=20),
    )
    hist_ch = FakeHistoryChannel(
        int(DIRECTOR_CH_ID),
        [m_stale, m0, m1_missed, m2_followup, m_bot],
    )

    async def slow_ok_run(*args: Any, **kwargs: Any) -> tuple[int, str, str]:
        await asyncio.sleep(0.01)
        return 0, "{}", ""

    runner = FakeSubprocessRunner([])
    runner.run = slow_ok_run  # type: ignore[method-assign]
    delivered_texts: list[str] = []
    bridge = AntigravityBridge(config=cfg, runner=runner)
    orig_deliver = bridge.deliver_director_message

    async def spying_deliver(**kwargs: Any):
        delivered_texts.append(str(kwargs.get("message_id")))
        return await orig_deliver(**kwargs)

    bridge.deliver_director_message = spying_deliver  # type: ignore[method-assign]
    bot = DiscordBridgeBot(
        config=cfg,
        state=state,
        bridge=bridge,
        bot_user_id=bot_uid,
        wall_clock=lambda: now_ts,
    )
    bot._pending_director_catchup = True

    c1, c2 = await asyncio.gather(
        bot.catch_up_director_messages(channel=hist_ch, reason="resumed"),
        bot.catch_up_director_messages(channel=hist_ch, reason="delivery_failure"),
    )
    assert c1 + c2 == 1
    assert delivered_texts == ["1582017287752388701"]
    assert m1_missed.reactions == []
    assert state.is_director_message_processed("1582017287752388701") is True
    # Monotonic cursor preserved: catching up older M1 does NOT regress last_director_message_id below M2!
    assert state.last_director_message_id == "1582017567835291731"
    assert bot._pending_director_catchup is False

    # Subsequent catch-up delivers zero duplicates.
    assert await bot.catch_up_director_messages(channel=hist_ch, reason="resumed") == 0

    # Policy isolation: #general and #alerts remain strictly rejected.
    with pytest.raises(GeneralChannelBlockedError):
        await bot.catch_up_director_messages(channel=FakeHistoryChannel(int(GENERAL_ID), []))
    with pytest.raises(ChannelAccessDeniedError):
        await bot.catch_up_director_messages(channel=FakeHistoryChannel(int(ALERTS_CH_ID), []))

