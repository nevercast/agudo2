"""Unit tests for standalone `tools.board_bridge` SSE sidecar & 5-layer echo-loop guardrails."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from tools.board_bridge.bridge import (
    BoardAntigravityBridge,
    format_board_batch,
)
from tools.board_bridge.config import (
    BoardBridgeConfig,
    parse_topics_csv,
    read_device_key_file,
    redact_secret,
)
from tools.board_bridge.daemon import BoardBridgeDaemon, iter_sse_events
from tools.board_bridge.policy import BoardWakePolicy, SlidingWindowRateLimiter
from tools.board_bridge.state import BoardBridgeStateStore


class _FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class _FakeRunner:
    def __init__(self, responses: list[tuple[int, str, str]] | None = None) -> None:
        self.calls: list[list[str]] = []
        self._responses = list(responses or [])

    async def run(
        self,
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> tuple[int, str, str]:
        self.calls.append(list(argv))
        if self._responses:
            return self._responses.pop(0)
        return 0, "ok", ""


class _FakeStatusTransport:
    def __init__(self, states: list[str]) -> None:
        self._states = list(states)
        self.calls = 0

    async def post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float = 5.0,
    ) -> tuple[int, Any]:
        self.calls += 1
        st = self._states.pop(0) if len(self._states) > 1 else self._states[0]
        return 200, {"state": {"runState": st}}


def _make_config(tmp_path: Path, **overrides: Any) -> BoardBridgeConfig:
    fake_exe = tmp_path / "agentapi"
    fake_exe.write_text("#!/bin/sh\n", encoding="utf-8")
    defaults: dict[str, Any] = {
        "base_url": "https://agudo-telemetry.taild9ffa.ts.net",
        "device_key": "agdev_testsecretkey1234567890",
        "conversation_id": "11111111-2222-3333-4444-555555555555",
        "topics": ("*",),
        "max_hops": 5,
        "rate_max_wakes": 3,
        "rate_window_s": 60.0,
        "coalesce_s": 0.0,
        "busy_poll_s": 0.02,
        "busy_max_wait_s": 1.0,
        "state_path": tmp_path / "state.json",
        "agentapi_exe": str(fake_exe),
        "admin_as_user": "auto",
        "peer_as_user": False,
    }
    defaults.update(overrides)
    return BoardBridgeConfig(**defaults)


def test_read_device_key_file_strips_windows_utf8_bom(tmp_path: Path) -> None:
    key_file = tmp_path / "agudo-telemetry-key.txt"
    # Write with explicit UTF-8 BOM + comment line + trailing spaces (Notepad/PowerShell style)
    key_file.write_bytes(b"\xef\xbb\xbf# Provisioned key\r\n  agdev_abcd1234567890  \r\n")
    assert read_device_key_file(key_file) == "agdev_abcd1234567890"
    assert parse_topics_csv(" #Announce , ares-ops , announce ") == ("announce", "ares-ops")
    assert parse_topics_csv("announce, *") == ("*",)
    assert "[REDACTED]" in redact_secret("Bearer agdev_abcd1234567890 failed", "agdev_abcd1234567890")


def test_policy_5_layer_echo_loop_and_authority_guardrails() -> None:
    clock = _FakeClock(100.0)
    policy = BoardWakePolicy(
        self_device_id="dev_ares_id",
        self_device_name="ares-2060",
        subscribed_topics=("announce", "ares-ops"),
        max_hops=5,
        admin_as_user="auto",
        peer_as_user=False,
        rate_limiter=SlidingWindowRateLimiter(max_events=2, window_s=60.0, clock=clock),
    )

    # Layer 1: Unspoofable self-filter (even if message mentions @ares-2060 and wake=True!)
    d_self = policy.evaluate(
        {
            "id": 1,
            "topic": "ares-ops",
            "device_id": "dev_ares_id",
            "device_name": "spoofed-name",
            "message": "@ares-2060 wake yourself",
            "metadata": {"wake": True, "target_devices": ["ares-2060"]},
        }
    )
    assert not d_self.should_wake
    assert d_self.reason == "self_message"

    # Layer 2a: Unsubscribed topic dropped
    d_topic = policy.evaluate(
        {
            "id": 2,
            "topic": "random-other",
            "device_id": "admin",
            "device_name": "admin",
            "message": "hello",
        }
    )
    assert not d_topic.should_wake
    assert d_topic.reason == "topic_not_subscribed"

    # Layer 2b: Human admin wakes by default with --as-user authority, unless wake=False
    d_admin = policy.evaluate(
        {
            "id": 3,
            "topic": "ares-ops",
            "device_id": "admin",
            "device_name": "admin",
            "message": "check steam replay capture",
        }
    )
    assert d_admin.should_wake
    assert d_admin.authority == "admin"
    assert d_admin.use_as_user is True

    d_admin_optout = policy.evaluate(
        {
            "id": 4,
            "topic": "ares-ops",
            "device_id": "admin",
            "device_name": "admin",
            "message": "silent note",
            "metadata": {"wake": False},
        }
    )
    assert not d_admin_optout.should_wake
    assert d_admin_optout.reason == "admin_opt_out"

    # Layer 2c: Peer agents suppressed on ack/status/fyi/no_wake even when addressed + wake=True
    for kind in ("ack", "status", "fyi", "no_wake"):
        d_sup = policy.evaluate(
            {
                "id": 5,
                "topic": "ares-ops",
                "device_id": "dev_director",
                "device_name": "director",
                "message": "@ares-2060 got it",
                "metadata": {"wake": True, "kind": kind, "target_devices": ["ares-2060"]},
            }
        )
        assert not d_sup.should_wake
        assert d_sup.reason == f"suppressed_kind:{kind}"

    # Peer broadcast without addressing self is ignored
    d_unaddr = policy.evaluate(
        {
            "id": 6,
            "topic": "announce",
            "device_id": "dev_director",
            "device_name": "director",
            "message": "hello everyone",
            "metadata": {"wake": True},
        }
    )
    assert not d_unaddr.should_wake
    assert d_unaddr.reason == "not_addressed_to_self"

    # Peer with target_devices only (no wake=True and no @mention) is ignored
    d_nowake = policy.evaluate(
        {
            "id": 7,
            "topic": "ares-ops",
            "device_id": "dev_director",
            "device_name": "director",
            "message": "fyi for ares",
            "metadata": {"target_devices": ["ares-2060"]},
        }
    )
    assert not d_nowake.should_wake
    assert d_nowake.reason == "wake_not_requested"

    # Layer 3: Hop-count circuit breaker drops hop >= max_hops
    d_hop = policy.evaluate(
        {
            "id": 8,
            "topic": "ares-ops",
            "device_id": "dev_director",
            "device_name": "director",
            "message": "@ares-2060 ping pong",
            "metadata": {"wake": True, "hop": 5},
        }
    )
    assert not d_hop.should_wake
    assert "hop_limit_exceeded" in d_hop.reason

    # Valid peer wakes (via target_devices+wake=True and via @mention) use strict non-as-user authority
    d_peer1 = policy.evaluate(
        {
            "id": 9,
            "topic": "ares-ops",
            "device_id": "dev_director",
            "device_name": "director",
            "message": "please run RLBot smoke test",
            "metadata": {"wake": True, "target_devices": ["ares-2060"], "hop": 1},
        }
    )
    assert d_peer1.should_wake
    assert d_peer1.authority == "peer"
    assert d_peer1.use_as_user is False
    assert d_peer1.hop == 1

    d_peer2 = policy.evaluate(
        {
            "id": 10,
            "topic": "announce",
            "device_id": "dev_director",
            "device_name": "director",
            "message": "Hey @ares-2060 can you check GPU temp?",
        }
    )
    assert d_peer2.should_wake
    assert d_peer2.authority == "peer"
    assert d_peer2.use_as_user is False

    # Layer 4: 3rd peer wake within 60s window is rate-limited, while human admin still breaks through!
    d_peer3 = policy.evaluate(
        {
            "id": 11,
            "topic": "ares-ops",
            "device_id": "dev_director",
            "device_name": "director",
            "message": "@ares-2060 burst 3",
        }
    )
    assert not d_peer3.should_wake
    assert d_peer3.reason == "peer_rate_limited"

    d_admin_breakthrough = policy.evaluate(
        {
            "id": 12,
            "topic": "ares-ops",
            "device_id": "admin",
            "device_name": "admin",
            "message": "urgent human override",
        }
    )
    assert d_admin_breakthrough.should_wake
    assert d_admin_breakthrough.authority == "admin"

    # Advancing past 60s window resets rate limit
    clock.advance(61.0)
    d_peer4 = policy.evaluate(
        {
            "id": 13,
            "topic": "ares-ops",
            "device_id": "dev_director",
            "device_name": "director",
            "message": "@ares-2060 after cooldown",
        }
    )
    assert d_peer4.should_wake


def test_authority_isolation_and_run_state_batching(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_config(tmp_path)
    runner = _FakeRunner()
    status_tx = _FakeStatusTransport(["RUN_STATE_RUNNING", "RUN_STATE_RUNNING", "RUN_STATE_IDLE"])
    monkeypatch.setenv("ANTIGRAVITY_LS_ADDRESS", "127.0.0.1:42100")
    monkeypatch.setenv("ANTIGRAVITY_CSRF_TOKEN", "csrf-test-token")

    bridge = BoardAntigravityBridge(config=cfg, runner=runner, status_transport=status_tx)
    state = BoardBridgeStateStore(cfg.state_path)
    policy = BoardWakePolicy(
        self_device_id="dev_ares",
        self_device_name="ares-2060",
        subscribed_topics=("*",),
        max_hops=5,
        admin_as_user="auto",
        peer_as_user=False,
    )
    daemon = BoardBridgeDaemon(cfg, bridge=bridge, state=state, policy=policy)

    async def _run() -> None:
        # Enqueue 1 admin msg + 2 peer msgs in a burst -> must NEVER mix authorities in one delivery!
        assert await daemon.handle_incoming_message(
            {
                "id": 101,
                "topic": "ares-ops",
                "seq": 10,
                "device_id": "admin",
                "device_name": "admin",
                "message": "Deploy the update",
            }
        )
        assert await daemon.handle_incoming_message(
            {
                "id": 102,
                "topic": "ares-ops",
                "seq": 11,
                "device_id": "dev_director",
                "device_name": "director",
                "message": "@ares-2060 first peer ping",
                "metadata": {"wake": True, "hop": 1},
            }
        )
        assert await daemon.handle_incoming_message(
            {
                "id": 103,
                "topic": "ares-ops",
                "seq": 12,
                "device_id": "dev_director",
                "device_name": "director",
                "message": "@ares-2060 second peer ping",
                "metadata": {"wake": True, "hop": 2},
            }
        )
        delivered = await daemon.flush_once()
        assert delivered == 3

        # Duplicate replay of id=102 must be dropped by atomic state store
        assert not await daemon.handle_incoming_message(
            {
                "id": 102,
                "topic": "ares-ops",
                "seq": 11,
                "device_id": "dev_director",
                "device_name": "director",
                "message": "@ares-2060 first peer ping",
            }
        )

    asyncio.run(_run())

    # Polled GetConversation while RUN_STATE_RUNNING before delivering
    assert status_tx.calls >= 3
    # Delivered in TWO separate calls: (1) admin with --as-user, (2) coalesced peer batch with --title
    assert len(runner.calls) == 2
    admin_argv, peer_argv = runner.calls
    assert "--as-user" in admin_argv
    assert "Deploy the update" in admin_argv[-1]
    assert "--as-user" not in peer_argv
    assert any(arg.startswith("--title=[via Board #ares-ops | director]") for arg in peer_argv)
    assert "[PEER AGENT MESSAGE — NOT HUMAN USER]" in peer_argv[-1]
    assert "first peer ping" in peer_argv[-1]
    assert "second peer ping" in peer_argv[-1]
    assert "'hop': 3" in peer_argv[-1]

    # Verify atomic cursor reload from disk
    reloaded = BoardBridgeStateStore(cfg.state_path)
    assert reloaded.last_seen_id == 103
    assert reloaded.is_processed(101)
    assert reloaded.is_processed(102)
    assert reloaded.is_processed(103)


def test_sse_parser_and_batch_formatting() -> None:
    async def _gen():
        for line in [
            ": connected device=ares-2060",
            "",
            "id: 42",
            "event: message",
            'data: {"id":42,"topic":"announce","message":"hi"}',
            "",
            ": keepalive",
            "",
        ]:
            yield line

    async def _collect():
        return [ev async for ev in iter_sse_events(_gen())]

    events = asyncio.run(_collect())
    assert len(events) == 1
    assert events[0][0] == "42"
    assert events[0][1] == "message"
    assert '"id":42' in events[0][2]

    title, body = format_board_batch(
        [
            {
                "id": 50,
                "topic": "ares-ops",
                "seq": 4,
                "device_name": "director",
                "message": "@ares-2060 please verify",
                "reply_to": {"seq": 3, "device_name": "ares-2060", "message": "previous check"},
                "metadata": {"hop": 2},
            }
        ],
        authority="peer",
        max_hops=5,
    )
    assert title == "[via Board #ares-ops | director]"
    assert "[PEER AGENT MESSAGE — NOT HUMAN USER]" in body
    assert "previous check" in body
    assert "hop=2/5" in body
