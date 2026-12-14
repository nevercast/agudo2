"""Persistent atomic JSON state for #alerts rate-limiting and bridge message deduplication."""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class AlertRecord:
    """Recorded urgent alert timestamp and fingerprint."""

    timestamp: float
    fingerprint: str
    severity: str
    title: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "fingerprint": self.fingerprint,
            "severity": self.severity,
            "title": self.title,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AlertRecord:
        return cls(
            timestamp=float(raw["timestamp"]),
            fingerprint=str(raw["fingerprint"]),
            severity=str(raw.get("severity", "high")),
            title=str(raw.get("title", "")),
        )


@dataclass(slots=True)
class DiscordStateStore:
    """Atomic JSON store tracking #alerts sliding-window rate limits and #director cursor."""

    path: Path
    clock: Callable[[], float] = time.time
    alert_history: list[AlertRecord] = field(default_factory=list)
    last_director_message_id: str | None = None
    processed_director_message_ids: list[str] = field(default_factory=list)
    pending_eyes_message_ids: list[str] = field(default_factory=list)
    processed_forum_message_ids: list[str] = field(default_factory=list)
    pending_topic_eyes: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.load()

    def now(self) -> float:
        return float(self.clock())

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        alerts = raw.get("alert_history") or []
        loaded: list[AlertRecord] = []
        for item in alerts:
            if isinstance(item, dict) and "timestamp" in item and "fingerprint" in item:
                try:
                    loaded.append(AlertRecord.from_dict(item))
                except Exception:
                    continue
        self.alert_history = loaded
        last_id = raw.get("last_director_message_id")
        self.last_director_message_id = str(last_id) if last_id else None
        recent_ids = raw.get("processed_director_message_ids") or []
        self.processed_director_message_ids = [str(mid) for mid in recent_ids if mid][-200:]
        pending_eyes = raw.get("pending_eyes_message_ids") or []
        self.pending_eyes_message_ids = [str(mid) for mid in pending_eyes if mid][-50:]
        forum_ids = raw.get("processed_forum_message_ids") or []
        self.processed_forum_message_ids = [str(mid) for mid in forum_ids if mid][-200:]
        raw_topic_eyes = raw.get("pending_topic_eyes") or {}
        if isinstance(raw_topic_eyes, dict):
            self.pending_topic_eyes = {
                str(tid): [str(mid) for mid in mids if mid][-50:]
                for tid, mids in raw_topic_eyes.items()
                if tid and isinstance(mids, list) and mids
            }
        else:
            self.pending_topic_eyes = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "alert_history": [rec.to_dict() for rec in self.alert_history],
            "last_director_message_id": self.last_director_message_id,
            "processed_director_message_ids": self.processed_director_message_ids[-200:],
            "pending_eyes_message_ids": self.pending_eyes_message_ids[-50:],
            "processed_forum_message_ids": self.processed_forum_message_ids[-200:],
            "pending_topic_eyes": {
                tid: mids[-50:] for tid, mids in self.pending_topic_eyes.items() if mids
            },
        }
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)

    def prune_alerts(self, *, retention_s: float) -> None:
        cutoff = self.now() - max(retention_s, 0.0)
        self.alert_history = [rec for rec in self.alert_history if rec.timestamp >= cutoff]

    def check_alert_rate_limit(
        self,
        *,
        fingerprint: str,
        max_per_window: int,
        window_s: float,
        min_cooldown_s: float,
        dedupe_s: float,
    ) -> tuple[bool, str | None, float]:
        """Return (allowed, reason, retry_after_s) without mutating history."""
        self.load()
        now_ts = self.now()
        self.prune_alerts(retention_s=max(window_s, min_cooldown_s, dedupe_s))

        if min_cooldown_s > 0 and self.alert_history:
            latest = max(rec.timestamp for rec in self.alert_history)
            elapsed = now_ts - latest
            if elapsed < min_cooldown_s:
                retry_after = max(1.0, min_cooldown_s - elapsed)
                return (
                    False,
                    f"Urgent alert cooldown active ({retry_after:.0f}s remaining; min interval {min_cooldown_s:.0f}s).",
                    retry_after,
                )

        if dedupe_s > 0:
            for rec in reversed(self.alert_history):
                if rec.fingerprint == fingerprint:
                    elapsed = now_ts - rec.timestamp
                    if elapsed < dedupe_s:
                        retry_after = max(1.0, dedupe_s - elapsed)
                        return (
                            False,
                            f"Duplicate urgent alert suppressed for {retry_after:.0f}s "
                            f"(dedupe window {dedupe_s:.0f}s).",
                            retry_after,
                        )

        in_window = [rec for rec in self.alert_history if (now_ts - rec.timestamp) < window_s]
        if len(in_window) >= max_per_window:
            oldest = min(rec.timestamp for rec in in_window)
            retry_after = max(1.0, window_s - (now_ts - oldest))
            return (
                False,
                f"Urgent alert rate limit exceeded ({len(in_window)}/{max_per_window} alerts in "
                f"{window_s:.0f}s window; retry in {retry_after:.0f}s).",
                retry_after,
            )

        return True, None, 0.0

    def record_alert(
        self,
        *,
        fingerprint: str,
        severity: str,
        title: str,
        retention_s: float,
    ) -> None:
        self.load()
        self.prune_alerts(retention_s=retention_s)
        self.alert_history.append(
            AlertRecord(
                timestamp=self.now(),
                fingerprint=fingerprint,
                severity=severity,
                title=title,
            )
        )
        self.save()

    def is_director_message_processed(self, message_id: str | int) -> bool:
        self.load()
        return str(message_id) in self.processed_director_message_ids

    def mark_director_message_processed(
        self,
        message_id: str | int,
        *,
        mark_pending_eyes: bool = False,
    ) -> None:
        self.load()
        mid = str(message_id)
        if mid not in self.processed_director_message_ids:
            self.processed_director_message_ids.append(mid)
            if len(self.processed_director_message_ids) > 200:
                self.processed_director_message_ids = self.processed_director_message_ids[-200:]
        if mark_pending_eyes:
            if mid in self.pending_eyes_message_ids:
                self.pending_eyes_message_ids.remove(mid)
            self.pending_eyes_message_ids.append(mid)
            if len(self.pending_eyes_message_ids) > 50:
                self.pending_eyes_message_ids = self.pending_eyes_message_ids[-50:]
        if self.last_director_message_id is None:
            self.last_director_message_id = mid
        elif mid.isdigit() and self.last_director_message_id.isdigit():
            if int(mid) > int(self.last_director_message_id):
                self.last_director_message_id = mid
        else:
            self.last_director_message_id = mid
        self.save()

    def pop_pending_eyes_message_ids(self, target_message_id: str | None = None) -> list[str]:
        """Pop either a specific target message ID or all pending eyes IDs from state."""
        self.load()
        if target_message_id:
            mid = str(target_message_id)
            if mid in self.pending_eyes_message_ids:
                self.pending_eyes_message_ids = [x for x in self.pending_eyes_message_ids if x != mid]
                self.save()
            return [mid]

        pending = list(self.pending_eyes_message_ids)
        if pending:
            self.pending_eyes_message_ids.clear()
            self.save()
        return pending

    def is_forum_message_processed(self, message_id: str | int) -> bool:
        self.load()
        return str(message_id) in self.processed_forum_message_ids

    def mark_forum_message_processed(
        self,
        topic_id: str | int,
        message_id: str | int,
        *,
        mark_pending_eyes: bool = False,
    ) -> None:
        self.load()
        tid = str(topic_id)
        mid = str(message_id)
        if mid not in self.processed_forum_message_ids:
            self.processed_forum_message_ids.append(mid)
            if len(self.processed_forum_message_ids) > 200:
                self.processed_forum_message_ids = self.processed_forum_message_ids[-200:]
        if mark_pending_eyes:
            mids = list(self.pending_topic_eyes.get(tid) or [])
            if mid in mids:
                mids.remove(mid)
            mids.append(mid)
            self.pending_topic_eyes[tid] = mids[-50:]
        self.save()

    def pop_pending_topic_eyes_message_ids(
        self,
        topic_id: str | int,
        target_message_id: str | None = None,
    ) -> list[str]:
        """Pop either a specific target message ID or all pending eyes IDs for a forum topic."""
        self.load()
        tid = str(topic_id)
        mids = list(self.pending_topic_eyes.get(tid) or [])
        if target_message_id:
            mid = str(target_message_id)
            if mid in mids:
                remaining = [x for x in mids if x != mid]
                if remaining:
                    self.pending_topic_eyes[tid] = remaining
                else:
                    self.pending_topic_eyes.pop(tid, None)
                self.save()
            return [mid]

        if mids:
            self.pending_topic_eyes.pop(tid, None)
            self.save()
        return mids
