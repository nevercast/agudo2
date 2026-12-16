"""Thread-safe in-process event buses for real-time MCP and board SSE push notifications."""
from __future__ import annotations

import asyncio
import threading
from collections import deque
from typing import Any


class AlertEventBus:
    """Bridges synchronous writer threads to async SSE subscriber queues with bounded replay."""

    def __init__(self, *, replay_size: int = 200, queue_maxsize: int = 256) -> None:
        self._lock = threading.RLock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._replay: deque[dict[str, Any]] = deque(maxlen=max(16, int(replay_size)))
        self._queue_maxsize = max(16, int(queue_maxsize))
        self._subscribers: dict[str, asyncio.Queue[dict[str, Any]]] = {}

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        with self._lock:
            self._loop = loop

    def oldest_replay_id(self) -> int | None:
        """Return the smallest event ID currently buffered in the in-memory replay deque."""
        with self._lock:
            if not self._replay:
                return None
            return int(self._replay[0].get("id", 0) or 0) or None

    def subscribe(
        self,
        subscriber_id: str,
        *,
        last_event_id: int | None = None,
    ) -> tuple[asyncio.Queue[dict[str, Any]], list[dict[str, Any]]]:
        """Register an async queue and return `(queue, missed_events)` since `last_event_id`."""
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._queue_maxsize)
        with self._lock:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                pass
            self._subscribers[subscriber_id] = q
            missed: list[dict[str, Any]] = []
            if last_event_id is not None:
                for ev in self._replay:
                    ev_id = int(ev.get("id", 0) or 0)
                    if ev_id > last_event_id:
                        missed.append(dict(ev))
        return q, missed

    def unsubscribe(self, subscriber_id: str) -> None:
        with self._lock:
            self._subscribers.pop(subscriber_id, None)

    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def _enqueue_nowait(self, q: asyncio.Queue[dict[str, Any]], item: dict[str, Any]) -> None:
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
            try:
                q.put_nowait(item)
            except asyncio.QueueFull:
                pass

    def publish(self, event: dict[str, Any]) -> None:
        """Broadcast an alert event safely from any sync or async thread."""
        payload = dict(event)
        with self._lock:
            self._replay.append(payload)
            loop = self._loop
            queues = list(self._subscribers.values())

        if not queues:
            return

        if loop is not None and not loop.is_closed():
            for q in queues:
                try:
                    loop.call_soon_threadsafe(self._enqueue_nowait, q, payload)
                except RuntimeError:
                    pass
        else:
            for q in queues:
                self._enqueue_nowait(q, payload)


class BoardEventBus(AlertEventBus):
    """Thread-safe in-process pub/sub bus for real-time cross-device board message SSE."""

    def __init__(self, *, replay_size: int = 200, queue_maxsize: int = 256) -> None:
        super().__init__(replay_size=replay_size, queue_maxsize=queue_maxsize)
