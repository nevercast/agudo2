"""Standalone outbound SSE daemon for `tools.board_bridge` (Antigravity sidecar)."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
import sys
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from tools.board_bridge.bridge import (
    BoardAntigravityBridge,
    BridgeDeliveryError,
    resolve_agentapi_prefix,
)
from tools.board_bridge.config import BoardBridgeConfig, redact_secret
from tools.board_bridge.policy import BoardWakePolicy, SlidingWindowRateLimiter
from tools.board_bridge.state import BoardBridgeStateStore

logger = logging.getLogger("board_bridge.daemon")


@dataclass(slots=True)
class QueuedMessage:
    message: dict[str, Any]
    authority: Literal["admin", "peer"]
    use_as_user: bool


async def iter_sse_events(lines: AsyncIterator[str]) -> AsyncIterator[tuple[str | None, str, str]]:
    """Incrementally parse an SSE line stream into `(event_id, event_type, data)` tuples."""
    ev_id: str | None = None
    ev_type = "message"
    data_lines: list[str] = []

    async for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if not line:
            if data_lines:
                yield ev_id, ev_type, "\n".join(data_lines)
            ev_id = None
            ev_type = "message"
            data_lines = []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "id":
            ev_id = value
        elif field == "event":
            ev_type = value or "message"
        elif field == "data":
            data_lines.append(value)

    if data_lines:
        yield ev_id, ev_type, "\n".join(data_lines)


class BoardBridgeDaemon:
    """Connects to `/api/v1/board/stream` over HTTPS SSE and wakes Antigravity safely."""

    def __init__(
        self,
        config: BoardBridgeConfig,
        *,
        bridge: BoardAntigravityBridge | None = None,
        state: BoardBridgeStateStore | None = None,
        client: httpx.AsyncClient | None = None,
        policy: BoardWakePolicy | None = None,
    ) -> None:
        self.config = config
        self.bridge = bridge or BoardAntigravityBridge(config=config)
        self.state = state or BoardBridgeStateStore(config.state_path)
        self._external_client = client
        self.policy = policy
        self.self_device_id: str = ""
        self.self_device_name: str = ""

        self._stop_event = asyncio.Event()
        self._pending_lock = asyncio.Lock()
        self._pending_admin: list[QueuedMessage] = []
        self._pending_peer: list[QueuedMessage] = []
        self._flush_event = asyncio.Event()

    def _auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.config.device_key}",
            "Accept": "application/json",
        }

    def request_stop(self) -> None:
        self._stop_event.set()
        self._flush_event.set()

    async def discover_identity(self, client: httpx.AsyncClient) -> tuple[str, str]:
        """Fetch server-stamped `viewer.device_id` and `viewer.device_name` from `/api/v1/board/topics`."""
        url = f"{self.config.base_url}/api/v1/board/topics"
        resp = await client.get(url, params={"limit": 1}, headers=self._auth_headers(), timeout=15.0)
        resp.raise_for_status()
        body = resp.json()
        viewer = body.get("viewer") if isinstance(body, dict) else None
        if not isinstance(viewer, dict) or not viewer.get("device_id"):
            raise RuntimeError("Server response missing viewer.device_id on /api/v1/board/topics")
        self.self_device_id = str(viewer["device_id"]).strip()
        self.self_device_name = str(viewer.get("device_name") or self.self_device_id).strip()
        if self.policy is None:
            self.policy = BoardWakePolicy(
                self_device_id=self.self_device_id,
                self_device_name=self.self_device_name,
                subscribed_topics=self.config.topics,
                max_hops=self.config.max_hops,
                admin_as_user=self.config.admin_as_user,
                peer_as_user=self.config.peer_as_user,
                rate_limiter=SlidingWindowRateLimiter(
                    max_events=self.config.rate_max_wakes,
                    window_s=self.config.rate_window_s,
                ),
            )
        return self.self_device_id, self.self_device_name

    async def initialize_cursor_if_fresh(self, client: httpx.AsyncClient) -> int:
        """On a brand-new state file (`last_seen_id == 0`), start at the current tip so history isn't replayed."""
        if self.state.last_seen_id > 0:
            return self.state.last_seen_id
        url = f"{self.config.base_url}/api/v1/board/messages/all"
        resp = await client.get(
            url,
            params={"limit": 1, "order": "desc"},
            headers=self._auth_headers(),
            timeout=15.0,
        )
        resp.raise_for_status()
        body = resp.json()
        msgs = body.get("messages") if isinstance(body, dict) else None
        if isinstance(msgs, list) and msgs:
            tip_id = int(msgs[0].get("id", 0) or 0)
            if tip_id > 0:
                self.state.advance_seen(tip_id, persist=True)
                logger.info("Initialized fresh cursor at board tip id=%s", tip_id)
        return self.state.last_seen_id

    async def catchup_missed_messages(self, client: httpx.AsyncClient) -> int:
        """Pull any messages committed after `state.last_seen_id` via REST before streaming."""
        if self.state.last_seen_id <= 0:
            return 0
        total = 0
        url = f"{self.config.base_url}/api/v1/board/messages/all"
        for _ in range(5):
            resp = await client.get(
                url,
                params={"after_id": self.state.last_seen_id, "limit": 100, "order": "asc"},
                headers=self._auth_headers(),
                timeout=15.0,
            )
            resp.raise_for_status()
            body = resp.json()
            msgs = body.get("messages") if isinstance(body, dict) else None
            if not isinstance(msgs, list) or not msgs:
                break
            for m in msgs:
                await self.handle_incoming_message(m)
                total += 1
            if len(msgs) < 100:
                break
        return total

    async def handle_incoming_message(self, msg: dict[str, Any]) -> bool:
        """Evaluate an inbound message against dedupe + 5-layer policy and enqueue if qualifying."""
        if not isinstance(msg, dict):
            return False
        try:
            msg_id = int(msg.get("id", 0) or 0)
        except (TypeError, ValueError):
            msg_id = 0

        if msg_id > 0 and self.state.is_processed(msg_id):
            self.state.advance_seen(msg_id, persist=False)
            return False

        if self.policy is None:
            raise RuntimeError("BoardWakePolicy is not initialized; call discover_identity() first")

        decision = self.policy.evaluate(msg)
        if not decision.should_wake:
            logger.debug(
                "Ignored board msg id=%s topic=#%s sender=%s reason=%s",
                msg_id,
                msg.get("topic"),
                msg.get("device_name"),
                decision.reason,
            )
            if msg_id > 0:
                self.state.advance_seen(msg_id, persist=True)
            return False

        item = QueuedMessage(
            message=dict(msg),
            authority="admin" if decision.authority == "admin" else "peer",
            use_as_user=decision.use_as_user,
        )
        async with self._pending_lock:
            if item.authority == "admin":
                self._pending_admin.append(item)
            else:
                self._pending_peer.append(item)
            self._flush_event.set()
        logger.info(
            "Queued wake msg id=%s topic=#%s sender=%s authority=%s hop=%s",
            msg_id,
            msg.get("topic"),
            msg.get("device_name"),
            decision.authority,
            decision.hop,
        )
        return True

    async def _has_pending(self) -> bool:
        async with self._pending_lock:
            return bool(self._pending_admin or self._pending_peer)

    async def _drain_next_authority_batch(self) -> tuple[Literal["admin", "peer"], list[QueuedMessage]] | None:
        """Pop all queued messages for one authority (prioritizing human `admin` over `peer`)."""
        async with self._pending_lock:
            if self._pending_admin:
                batch = list(self._pending_admin)
                self._pending_admin.clear()
                return "admin", batch
            if self._pending_peer:
                batch = list(self._pending_peer)
                self._pending_peer.clear()
                return "peer", batch
            return None

    async def _wait_for_idle_conversation(self) -> None:
        if self.config.busy_max_wait_s <= 0:
            return
        deadline = time.monotonic() + self.config.busy_max_wait_s
        while not self._stop_event.is_set():
            run_state = await self.bridge.get_conversation_run_state()
            if run_state != "RUN_STATE_RUNNING":
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.info(
                    "Conversation still RUN_STATE_RUNNING after %.1fs; flushing queued batch anyway",
                    self.config.busy_max_wait_s,
                )
                return
            await asyncio.sleep(min(self.config.busy_poll_s, remaining))

    async def flush_once(self) -> int:
        """Deliver any pending single-authority batches, coalescing and waiting if busy."""
        delivered_count = 0
        while await self._has_pending():
            if self.config.coalesce_s > 0:
                await asyncio.sleep(self.config.coalesce_s)
            await self._wait_for_idle_conversation()
            popped = await self._drain_next_authority_batch()
            if popped is None:
                break
            authority, batch = popped
            use_as_user = any(q.use_as_user for q in batch)
            raw_msgs = [q.message for q in batch]
            try:
                res = await self.bridge.deliver_batch(
                    raw_msgs,
                    authority=authority,
                    use_as_user=use_as_user,
                )
                for m in raw_msgs:
                    mid = int(m.get("id", 0) or 0)
                    if mid > 0:
                        self.state.mark_processed(mid, persist=False)
                self.state.save()
                delivered_count += len(raw_msgs)
                logger.info(
                    "Delivered %d %s board message(s) via %s to %s",
                    len(raw_msgs),
                    authority,
                    res.mode,
                    res.conversation_id[:8],
                )
            except BridgeDeliveryError as exc:
                logger.error("Board wake delivery failed (%s): %s", authority, exc)
                # Re-advance seen cursor? No — keep unprocessed on transient delivery failure?
                # To avoid infinite tight-loop retries on bad config, mark processed only if non-transient;
                # here we sleep briefly and drop back to SSE loop without crashing the daemon.
                await asyncio.sleep(2.0)
        return delivered_count

    async def _flush_worker(self) -> None:
        while not self._stop_event.is_set():
            await self._flush_event.wait()
            self._flush_event.clear()
            if self._stop_event.is_set():
                break
            await self.flush_once()

    async def _stream_once(self, client: httpx.AsyncClient) -> None:
        params: dict[str, Any] = {}
        if self.config.topics_query_param:
            params["topics"] = self.config.topics_query_param
        if self.state.last_seen_id > 0:
            params["after_id"] = self.state.last_seen_id

        headers = {
            "Authorization": f"Bearer {self.config.device_key}",
            "Accept": "text/event-stream",
            "Cache-Control": "no-cache",
        }
        if self.state.last_seen_id > 0:
            headers["Last-Event-ID"] = str(self.state.last_seen_id)

        url = f"{self.config.base_url}/api/v1/board/stream"
        timeout = httpx.Timeout(
            connect=10.0,
            read=self.config.sse_read_timeout_s,
            write=10.0,
            pool=10.0,
        )
        async with client.stream("GET", url, params=params, headers=headers, timeout=timeout) as resp:
            resp.raise_for_status()
            logger.info(
                "Connected to board SSE stream %s (device=%s topics=%s after_id=%s)",
                url,
                self.self_device_name,
                ",".join(self.config.topics),
                self.state.last_seen_id,
            )
            async for ev_id, ev_type, data in iter_sse_events(resp.aiter_lines()):
                if self._stop_event.is_set():
                    break
                if ev_type != "message" or not data.strip():
                    continue
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError:
                    logger.warning("Skipping malformed SSE JSON frame (id=%s)", ev_id)
                    continue
                if isinstance(payload, dict):
                    await self.handle_incoming_message(payload)

    async def run_forever(self) -> None:
        owns_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient()
        flush_task = asyncio.create_task(self._flush_worker(), name="board-bridge-flusher")
        backoff_s = 1.0
        try:
            while not self._stop_event.is_set():
                try:
                    if not self.self_device_id:
                        dev_id, dev_name = await self.discover_identity(client)
                        logger.info(
                            "Authenticated on board as device_name=%s (device_id=%s key=%s...)",
                            dev_name,
                            dev_id,
                            self.config.key_prefix,
                        )
                    await self.initialize_cursor_if_fresh(client)
                    caught = await self.catchup_missed_messages(client)
                    if caught:
                        logger.info("Caught up %d missed board message(s) after id=%s", caught, self.state.last_seen_id)
                    backoff_s = 1.0
                    await self._stream_once(client)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    msg = redact_secret(str(exc), self.config.device_key)
                    logger.warning("Board SSE stream disconnected (%s); reconnecting in %.1fs", msg, backoff_s)
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=backoff_s)
                    except asyncio.TimeoutError:
                        pass
                    backoff_s = min(30.0, backoff_s * 2.0)
        finally:
            self.request_stop()
            flush_task.cancel()
            try:
                await flush_task
            except asyncio.CancelledError:
                pass
            if owns_client:
                await client.aclose()


async def _run_check(config: BoardBridgeConfig) -> int:
    print(f"board_url       : {config.base_url}")
    print(f"key_prefix      : {config.key_prefix}...")
    print(f"topics          : {','.join(config.topics)}")
    print(f"conversation_id : {config.conversation_id or '(not set)'}")
    print(f"state_path      : {config.state_path}")
    print(f"max_hops        : {config.max_hops}")
    print(f"rate_limit      : {config.rate_max_wakes} / {config.rate_window_s:.0f}s")
    print(f"admin_as_user   : {config.admin_as_user}")
    print(f"peer_as_user    : {config.peer_as_user}")
    try:
        prefix = resolve_agentapi_prefix(config.agentapi_exe)
        print(f"agentapi        : {' '.join(prefix)}")
    except BridgeDeliveryError as exc:
        print(f"agentapi        : WARNING ({exc})")

    daemon = BoardBridgeDaemon(config)
    async with httpx.AsyncClient() as client:
        dev_id, dev_name = await daemon.discover_identity(client)
    print(f"board_identity  : OK (device_name={dev_name}, device_id={dev_id})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.board_bridge",
        description="Standalone outbound SSE sidecar bridging Agudo Cross-Device Board to Antigravity.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional .env file with AGUDO_BOARD_* settings.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate config, agentapi binary resolution, and live /api/v1/board/topics auth, then exit.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = BoardBridgeConfig.from_env(
        env_file=args.env_file,
        require_conversation_id=not args.check,
    )
    if args.check:
        return asyncio.run(_run_check(config))

    daemon = BoardBridgeDaemon(config)

    async def _runner() -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, daemon.request_stop)
            except NotImplementedError:
                pass
        await daemon.run_forever()

    try:
        asyncio.run(_runner())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
