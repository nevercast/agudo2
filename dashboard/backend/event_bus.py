"""Thread-safe in-process event buses for real-time MCP and board SSE push notifications."""
from __future__ import annotations

import asyncio
import threading
import time
import uuid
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


class SyncEventBus(AlertEventBus):
    """Monotonic revision & invalidation bus for frontend worker cache sync + ETag versioning."""

    def __init__(self, *, replay_size: int = 400, queue_maxsize: int = 256) -> None:
        super().__init__(replay_size=replay_size, queue_maxsize=queue_maxsize)
        self.boot_id: str = uuid.uuid4().hex[:12]
        self._rev: int = 1
        self._scopes: dict[str, int] = {
            "runs": 1,
            "benchmarks": 1,
            "lineage": 1,
            "alerts": 1,
            "board": 1,
            "devices": 1,
        }
        self._metrics_rev: dict[str, int] = {}
        self._league_rev: dict[str, int] = {}

    @property
    def current_rev(self) -> int:
        with self._lock:
            return self._rev

    def scope_rev(self, scope: str, *, run_ids: list[str] | None = None) -> str:
        """Return a compact deterministic revision token for ETag computation (O(1))."""
        with self._lock:
            if scope == "metrics" and run_ids:
                per_run = ",".join(f"{r}:{self._metrics_rev.get(r, 0)}" for r in run_ids)
                return f"{self.boot_id}:r{self._scopes['runs']}:a{self._scopes['alerts']}:m[{per_run}]"
            if scope == "league" and run_ids:
                per_run = ",".join(f"{r}:{self._league_rev.get(r, 0)}" for r in run_ids)
                return f"{self.boot_id}:r{self._scopes['runs']}:l[{per_run}]"
            if scope == "runs":
                return f"{self.boot_id}:r{self._scopes['runs']}:a{self._scopes['alerts']}"
            if scope == "lineage":
                return f"{self.boot_id}:r{self._scopes['runs']}:lin{self._scopes['lineage']}:bm{self._scopes['benchmarks']}"
            if scope == "benchmarks":
                return f"{self.boot_id}:bm{self._scopes['benchmarks']}"
            return f"{self.boot_id}:{scope}:{self._scopes.get(scope, 0)}"

    def bump(
        self,
        scope: str,
        *,
        run_id: str | None = None,
        topic: str | None = None,
    ) -> dict[str, Any]:
        """Increment global + scope revision and broadcast a tiny invalidation frame."""
        with self._lock:
            self._rev += 1
            rev = self._rev
            if scope == "metrics" and run_id:
                self._metrics_rev[run_id] = rev
                self._scopes["runs"] = rev
            elif scope == "league" and run_id:
                self._league_rev[run_id] = rev
            else:
                self._scopes[scope] = rev
            event: dict[str, Any] = {
                "id": rev,
                "rev": rev,
                "boot_id": self.boot_id,
                "scope": scope,
                "ts": round(time.time(), 3),
            }
            if run_id:
                event["run_id"] = run_id
            if topic:
                event["topic"] = topic
        self.publish(event)
        return event

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "boot_id": self.boot_id,
                "rev": self._rev,
                "scopes": dict(self._scopes),
            }

    def catchup_since(
        self,
        *,
        after_rev: int | None,
        client_boot_id: str | None,
    ) -> dict[str, Any]:
        """Compute exact missed invalidation scopes or signal full ETag resync after restart/gap."""
        with self._lock:
            snap = {
                "boot_id": self.boot_id,
                "rev": self._rev,
                "scopes": dict(self._scopes),
            }
            if after_rev is None or after_rev <= 0:
                return {**snap, "resync": False, "missed": []}
            if client_boot_id and client_boot_id != self.boot_id:
                return {**snap, "resync": True, "missed": []}
            if after_rev >= self._rev:
                return {**snap, "resync": False, "missed": []}
            oldest = self.oldest_replay_id()
            if oldest is None or after_rev < (oldest - 1):
                return {**snap, "resync": True, "missed": []}
            # Deduplicate missed (scope, run_id, topic) tuples cleanly
            seen: set[tuple[str, str | None, str | None]] = set()
            missed: list[dict[str, Any]] = []
            for ev in self._replay:
                eid = int(ev.get("id", 0) or 0)
                if eid <= after_rev:
                    continue
                sig = (str(ev.get("scope") or ""), ev.get("run_id"), ev.get("topic"))
                if sig in seen:
                    continue
                seen.add(sig)
                missed.append(dict(ev))
            return {**snap, "resync": False, "missed": missed}
