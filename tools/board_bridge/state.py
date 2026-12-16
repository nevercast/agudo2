"""Atomic JSON cursor & deduplication store for `tools.board_bridge`."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class BoardBridgeStateStore:
    """Persists `last_seen_id` and recent processed message IDs atomically on disk."""

    path: Path
    max_processed_ids: int = 500
    last_seen_id: int = 0
    processed_ids: list[int] = field(default_factory=list)
    _processed_set: set[int] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        try:
            self.last_seen_id = max(0, int(raw.get("last_seen_id", 0) or 0))
        except (TypeError, ValueError):
            self.last_seen_id = 0
        raw_ids = raw.get("processed_ids") or []
        cleaned: list[int] = []
        seen: set[int] = set()
        for item in raw_ids:
            try:
                val = int(item)
            except (TypeError, ValueError):
                continue
            if val > 0 and val not in seen:
                seen.add(val)
                cleaned.append(val)
        self.processed_ids = cleaned[-self.max_processed_ids :]
        self._processed_set = set(self.processed_ids)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "last_seen_id": int(self.last_seen_id),
            "processed_ids": list(self.processed_ids[-self.max_processed_ids :]),
        }
        tmp_path = self.path.with_suffix(self.path.suffix + f".tmp.{os.getpid()}")
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, self.path)

    def is_processed(self, msg_id: int) -> bool:
        return int(msg_id) in self._processed_set

    def advance_seen(self, msg_id: int, *, persist: bool = True) -> None:
        val = int(msg_id)
        if val > self.last_seen_id:
            self.last_seen_id = val
            if persist:
                self.save()

    def mark_processed(self, msg_id: int, *, persist: bool = True) -> None:
        val = int(msg_id)
        if val > self.last_seen_id:
            self.last_seen_id = val
        if val > 0 and val not in self._processed_set:
            self.processed_ids.append(val)
            self._processed_set.add(val)
            if len(self.processed_ids) > self.max_processed_ids:
                evicted = self.processed_ids[: -self.max_processed_ids]
                self.processed_ids = self.processed_ids[-self.max_processed_ids :]
                for old in evicted:
                    self._processed_set.discard(old)
        if persist:
            self.save()
