"""Persistent timed lease store and grace-period reaper state evaluation."""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(slots=True)
class LeaseRecord:
    """Persisted timed lease entry for a managed RunPod pod."""

    pod_id: str
    created_at: float
    lease_minutes: int
    lease_expires_at: float
    grace_minutes: int
    grace_expires_at: float
    pod_name: str | None = None
    grace_notified: bool = False
    last_error: str | None = None
    ssh_host: str | None = None
    ssh_port: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pod_id": self.pod_id,
            "pod_name": self.pod_name,
            "created_at": self.created_at,
            "lease_minutes": self.lease_minutes,
            "lease_expires_at": self.lease_expires_at,
            "grace_minutes": self.grace_minutes,
            "grace_expires_at": self.grace_expires_at,
            "grace_notified": self.grace_notified,
            "last_error": self.last_error,
            "ssh_host": self.ssh_host,
            "ssh_port": self.ssh_port,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LeaseRecord:
        return cls(
            pod_id=str(raw["pod_id"]),
            pod_name=raw.get("pod_name"),
            created_at=float(raw["created_at"]),
            lease_minutes=int(raw["lease_minutes"]),
            lease_expires_at=float(raw["lease_expires_at"]),
            grace_minutes=int(raw["grace_minutes"]),
            grace_expires_at=float(raw["grace_expires_at"]),
            grace_notified=bool(raw.get("grace_notified", False)),
            last_error=raw.get("last_error"),
            ssh_host=raw.get("ssh_host"),
            ssh_port=int(raw["ssh_port"]) if raw.get("ssh_port") is not None else None,
        )

    def to_view(self, now: float) -> dict[str, Any]:
        lease_rem = max(0.0, self.lease_expires_at - now)
        grace_rem = max(0.0, self.grace_expires_at - now)
        in_grace = now >= self.lease_expires_at
        return {
            "pod_id": self.pod_id,
            "pod_name": self.pod_name,
            "created_at": _iso_utc(self.created_at),
            "lease_minutes": self.lease_minutes,
            "lease_expires_at": _iso_utc(self.lease_expires_at),
            "lease_remaining_s": round(lease_rem, 2),
            "grace_minutes": self.grace_minutes,
            "grace_expires_at": _iso_utc(self.grace_expires_at),
            "grace_remaining_s": round(grace_rem, 2),
            "in_grace": in_grace,
            "grace_expired": now >= self.grace_expires_at,
            "grace_notified": self.grace_notified,
            "last_error": self.last_error,
            "ssh_host": self.ssh_host,
            "ssh_port": self.ssh_port,
        }


class LeaseStore:
    """Atomic JSON-backed lease store surviving server restarts."""

    def __init__(
        self,
        state_path: Path,
        *,
        default_grace_minutes: int = 5,
        default_lease_minutes: int = 20,
        max_lease_minutes: int = 240,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.state_path = Path(state_path)
        self.default_lease_minutes = default_lease_minutes
        self.max_lease_minutes = max_lease_minutes
        self._clock: Callable[[], float] = clock or time.time
        self.grace_minutes: int = default_grace_minutes
        self.leases: dict[str, LeaseRecord] = {}
        self.load()

    def now(self) -> float:
        return float(self._clock())

    def load(self) -> None:
        if not self.state_path.is_file():
            return
        text = self.state_path.read_text(encoding="utf-8").strip()
        if not text:
            return
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid lease state root in {self.state_path}")
        if "grace_minutes" in payload and payload["grace_minutes"] is not None:
            self.grace_minutes = int(payload["grace_minutes"])
        raw_leases = payload.get("leases") or {}
        if not isinstance(raw_leases, dict):
            raise ValueError(f"Invalid leases map in {self.state_path}")
        self.leases = {
            str(pod_id): LeaseRecord.from_dict(entry)
            for pod_id, entry in raw_leases.items()
            if isinstance(entry, dict)
        }

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "grace_minutes": self.grace_minutes,
            "updated_at": _iso_utc(self.now()),
            "leases": {pod_id: rec.to_dict() for pod_id, rec in sorted(self.leases.items())},
        }
        tmp_path = self.state_path.with_name(f"{self.state_path.name}.tmp.{os.getpid()}")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, self.state_path)

    def _validate_lease_minutes(self, minutes: int) -> int:
        if not isinstance(minutes, int) or isinstance(minutes, bool):
            raise ValueError("lease_minutes must be an integer.")
        if minutes < 1:
            raise ValueError("lease_minutes must be >= 1.")
        if minutes > self.max_lease_minutes:
            raise ValueError(
                f"lease_minutes={minutes} exceeds configured max_lease_minutes={self.max_lease_minutes}."
            )
        return minutes

    def create_lease(
        self,
        pod_id: str,
        *,
        lease_minutes: int | None = None,
        pod_name: str | None = None,
        ssh_host: str | None = None,
        ssh_port: int | None = None,
    ) -> LeaseRecord:
        minutes = self._validate_lease_minutes(
            self.default_lease_minutes if lease_minutes is None else lease_minutes
        )
        now = self.now()
        lease_exp = now + minutes * 60.0
        grace_exp = lease_exp + self.grace_minutes * 60.0
        rec = LeaseRecord(
            pod_id=pod_id,
            pod_name=pod_name,
            created_at=now,
            lease_minutes=minutes,
            lease_expires_at=lease_exp,
            grace_minutes=self.grace_minutes,
            grace_expires_at=grace_exp,
            grace_notified=False,
            last_error=None,
            ssh_host=ssh_host,
            ssh_port=ssh_port,
        )
        self.leases[pod_id] = rec
        self.save()
        return rec

    def attach_lease(
        self,
        pod_id: str,
        *,
        lease_minutes: int | None = None,
        pod_name: str | None = None,
        ssh_host: str | None = None,
        ssh_port: int | None = None,
    ) -> LeaseRecord:
        return self.create_lease(
            pod_id,
            lease_minutes=lease_minutes,
            pod_name=pod_name,
            ssh_host=ssh_host,
            ssh_port=ssh_port,
        )

    def renew_lease(
        self,
        pod_id: str,
        *,
        lease_minutes: int | None = None,
        add_minutes: int | None = None,
    ) -> LeaseRecord:
        if lease_minutes is not None and add_minutes is not None:
            raise ValueError("Specify either lease_minutes or add_minutes, not both.")
        rec = self.leases.get(pod_id)
        if rec is None:
            raise KeyError(
                f"No active lease for pod_id={pod_id!r}. Call attach_lease(pod_id, lease_minutes) first."
            )

        now = self.now()
        if add_minutes is not None:
            added = self._validate_lease_minutes(add_minutes)
            base = max(now, rec.lease_expires_at)
            new_exp = min(base + added * 60.0, now + self.max_lease_minutes * 60.0)
            effective_minutes = max(1, int(round((new_exp - now) / 60.0)))
        else:
            effective_minutes = self._validate_lease_minutes(
                self.default_lease_minutes if lease_minutes is None else lease_minutes
            )
            new_exp = now + effective_minutes * 60.0

        rec.lease_minutes = effective_minutes
        rec.lease_expires_at = new_exp
        rec.grace_minutes = self.grace_minutes
        rec.grace_expires_at = new_exp + self.grace_minutes * 60.0
        rec.grace_notified = False
        rec.last_error = None
        self.save()
        return rec

    def update_ssh_endpoint(self, pod_id: str, host: str, port: int) -> None:
        rec = self.leases.get(pod_id)
        if rec is None:
            return
        if rec.ssh_host == host and rec.ssh_port == port:
            return
        rec.ssh_host = host
        rec.ssh_port = port
        self.save()

    def set_grace_minutes(self, grace_minutes: int, *, apply_to_existing: bool = True) -> int:
        if not isinstance(grace_minutes, int) or isinstance(grace_minutes, bool):
            raise ValueError("grace_minutes must be an integer.")
        if grace_minutes < 0 or grace_minutes > 120:
            raise ValueError("grace_minutes must be between 0 and 120.")
        self.grace_minutes = grace_minutes
        updated = 0
        if apply_to_existing:
            for rec in self.leases.values():
                rec.grace_minutes = grace_minutes
                rec.grace_expires_at = rec.lease_expires_at + grace_minutes * 60.0
                updated += 1
        self.save()
        return updated

    def mark_grace_notified(self, pod_id: str) -> LeaseRecord | None:
        rec = self.leases.get(pod_id)
        if rec is None:
            return None
        if not rec.grace_notified:
            rec.grace_notified = True
            self.save()
        return rec

    def record_reap_error(self, pod_id: str, error: str) -> None:
        rec = self.leases.get(pod_id)
        if rec is None:
            return
        rec.last_error = error
        self.save()

    def remove_lease(self, pod_id: str) -> LeaseRecord | None:
        rec = self.leases.pop(pod_id, None)
        if rec is not None:
            self.save()
        return rec

    def get_lease(self, pod_id: str) -> LeaseRecord | None:
        return self.leases.get(pod_id)

    def list_leases(self) -> list[dict[str, Any]]:
        now = self.now()
        items = [rec.to_view(now) for rec in self.leases.values()]
        items.sort(key=lambda item: (item["lease_remaining_s"], item["pod_id"]))
        return items

    def evaluate_reaper_actions(self) -> tuple[list[LeaseRecord], list[LeaseRecord]]:
        """Return (leases_entering_grace_to_notify, leases_past_grace_to_terminate)."""
        now = self.now()
        to_notify: list[LeaseRecord] = []
        to_terminate: list[LeaseRecord] = []
        for rec in self.leases.values():
            if now >= rec.grace_expires_at:
                to_terminate.append(rec)
            elif now >= rec.lease_expires_at and not rec.grace_notified:
                to_notify.append(rec)
        return to_notify, to_terminate
