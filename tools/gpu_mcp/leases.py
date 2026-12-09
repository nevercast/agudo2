"""Persistent provider-scoped timed lease store and grace-period reaper evaluation."""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tools.gpu_mcp.config import DEFAULT_WARNING_MINUTES


def iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_lease_key(provider: str, pod_id: str) -> str:
    return f"{provider.strip().lower()}:{str(pod_id).strip()}"


@dataclass(slots=True)
class LeaseRecord:
    """Persisted timed lease entry uniquely identified by (provider, pod_id)."""

    provider: str
    pod_id: str
    created_at: float
    lease_minutes: int
    lease_expires_at: float
    grace_minutes: int
    grace_expires_at: float
    pod_name: str | None = None
    notified_warning_minutes: list[int] = field(default_factory=list)
    grace_notified: bool = False
    last_error: str | None = None
    ssh_host: str | None = None
    ssh_port: int | None = None

    @property
    def key(self) -> str:
        return make_lease_key(self.provider, self.pod_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "pod_id": self.pod_id,
            "pod_name": self.pod_name,
            "created_at": self.created_at,
            "lease_minutes": self.lease_minutes,
            "lease_expires_at": self.lease_expires_at,
            "grace_minutes": self.grace_minutes,
            "grace_expires_at": self.grace_expires_at,
            "notified_warning_minutes": sorted(set(self.notified_warning_minutes), reverse=True),
            "grace_notified": self.grace_notified,
            "last_error": self.last_error,
            "ssh_host": self.ssh_host,
            "ssh_port": self.ssh_port,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LeaseRecord:
        raw_warned = raw.get("notified_warning_minutes") or []
        return cls(
            provider=str(raw["provider"]).strip().lower(),
            pod_id=str(raw["pod_id"]),
            pod_name=raw.get("pod_name"),
            created_at=float(raw["created_at"]),
            lease_minutes=int(raw["lease_minutes"]),
            lease_expires_at=float(raw["lease_expires_at"]),
            grace_minutes=int(raw["grace_minutes"]),
            grace_expires_at=float(raw["grace_expires_at"]),
            notified_warning_minutes=sorted({int(w) for w in raw_warned}, reverse=True),
            grace_notified=bool(raw.get("grace_notified", False)),
            last_error=raw.get("last_error"),
            ssh_host=raw.get("ssh_host"),
            ssh_port=int(raw["ssh_port"]) if raw.get("ssh_port") is not None else None,
        )

    def to_view(self, now: float) -> dict[str, Any]:
        lease_rem = max(0.0, self.lease_expires_at - now)
        grace_rem = max(0.0, self.grace_expires_at - now)
        return {
            "provider": self.provider,
            "pod_id": self.pod_id,
            "pod_ref": self.key,
            "pod_name": self.pod_name,
            "created_at": iso_utc(self.created_at),
            "lease_minutes": self.lease_minutes,
            "lease_expires_at": iso_utc(self.lease_expires_at),
            "lease_remaining_s": round(lease_rem, 2),
            "grace_minutes": self.grace_minutes,
            "grace_expires_at": iso_utc(self.grace_expires_at),
            "grace_remaining_s": round(grace_rem, 2),
            "in_grace": now >= self.lease_expires_at,
            "grace_expired": now >= self.grace_expires_at,
            "notified_warning_minutes": sorted(set(self.notified_warning_minutes), reverse=True),
            "grace_notified": self.grace_notified,
            "last_error": self.last_error,
            "ssh_host": self.ssh_host,
            "ssh_port": self.ssh_port,
        }


class LeaseStore:
    """Atomic JSON-backed multi-provider lease store keyed by '<provider>:<pod_id>'."""

    def __init__(
        self,
        state_path: Path,
        *,
        default_grace_minutes: int = 5,
        default_lease_minutes: int = 20,
        max_lease_minutes: int = 240,
        warning_minutes: Iterable[int] = DEFAULT_WARNING_MINUTES,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.state_path = Path(state_path)
        self.default_lease_minutes = default_lease_minutes
        self.max_lease_minutes = max_lease_minutes
        self.warning_minutes: tuple[int, ...] = tuple(
            sorted({int(m) for m in warning_minutes if int(m) > 0}, reverse=True)
        )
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
        if payload.get("grace_minutes") is not None:
            self.grace_minutes = int(payload["grace_minutes"])
        raw_leases = payload.get("leases") or {}
        if not isinstance(raw_leases, dict):
            raise ValueError(f"Invalid leases map in {self.state_path}")
        loaded: dict[str, LeaseRecord] = {}
        for entry in raw_leases.values():
            if isinstance(entry, dict):
                rec = LeaseRecord.from_dict(entry)
                loaded[rec.key] = rec
        self.leases = loaded

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "grace_minutes": self.grace_minutes,
            "updated_at": iso_utc(self.now()),
            "leases": {key: rec.to_dict() for key, rec in sorted(self.leases.items())},
        }
        tmp_path = self.state_path.with_name(f"{self.state_path.name}.tmp.{os.getpid()}")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, self.state_path)

    def validate_lease_minutes(self, minutes: int) -> int:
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
        provider: str,
        pod_id: str,
        *,
        lease_minutes: int | None = None,
        pod_name: str | None = None,
        ssh_host: str | None = None,
        ssh_port: int | None = None,
    ) -> LeaseRecord:
        minutes = self.validate_lease_minutes(
            self.default_lease_minutes if lease_minutes is None else lease_minutes
        )
        now = self.now()
        lease_exp = now + minutes * 60.0
        grace_exp = lease_exp + self.grace_minutes * 60.0
        # Suppress thresholds >= the initial lease duration so short leases do not fire immediately.
        initial_warned = [w for w in self.warning_minutes if w >= minutes]
        rec = LeaseRecord(
            provider=provider.strip().lower(),
            pod_id=str(pod_id),
            pod_name=pod_name,
            created_at=now,
            lease_minutes=minutes,
            lease_expires_at=lease_exp,
            grace_minutes=self.grace_minutes,
            grace_expires_at=grace_exp,
            notified_warning_minutes=initial_warned,
            grace_notified=False,
            last_error=None,
            ssh_host=ssh_host,
            ssh_port=ssh_port,
        )
        self.leases[rec.key] = rec
        self.save()
        return rec

    def find_lease(self, pod_id: str, *, provider: str | None = None) -> LeaseRecord | None:
        if provider is not None:
            return self.leases.get(make_lease_key(provider, pod_id))
        matches = [rec for rec in self.leases.values() if rec.pod_id == str(pod_id)]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            provs = ", ".join(sorted(m.provider for m in matches))
            raise ValueError(
                f"Lease for pod_id={pod_id!r} exists on multiple providers ({provs}); "
                "specify provider=... or '<provider>:<pod_id>'."
            )
        return None

    def renew_lease(
        self,
        pod_id: str,
        *,
        provider: str | None = None,
        lease_minutes: int | None = None,
        add_minutes: int | None = None,
    ) -> LeaseRecord:
        if lease_minutes is not None and add_minutes is not None:
            raise ValueError("Specify either lease_minutes or add_minutes, not both.")
        rec = self.find_lease(pod_id, provider=provider)
        if rec is None:
            raise KeyError(
                f"No active lease for pod_id={pod_id!r}. Call attach_lease(pod_id, ...) first."
            )

        now = self.now()
        if add_minutes is not None:
            added = self.validate_lease_minutes(add_minutes)
            base = max(now, rec.lease_expires_at)
            new_exp = min(base + added * 60.0, now + self.max_lease_minutes * 60.0)
            effective_minutes = max(1, int(round((new_exp - now) / 60.0)))
        else:
            effective_minutes = self.validate_lease_minutes(
                self.default_lease_minutes if lease_minutes is None else lease_minutes
            )
            new_exp = now + effective_minutes * 60.0

        rec.lease_minutes = effective_minutes
        rec.lease_expires_at = new_exp
        rec.grace_minutes = self.grace_minutes
        rec.grace_expires_at = new_exp + self.grace_minutes * 60.0
        rem_minutes = (new_exp - now) / 60.0
        rec.notified_warning_minutes = [w for w in self.warning_minutes if w >= rem_minutes]
        rec.grace_notified = False
        rec.last_error = None
        self.save()
        return rec

    def update_ssh_endpoint(self, provider: str, pod_id: str, host: str, port: int) -> None:
        rec = self.leases.get(make_lease_key(provider, pod_id))
        if rec is None or (rec.ssh_host == host and rec.ssh_port == port):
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

    def mark_warnings_notified(
        self, provider: str, pod_id: str, thresholds: Iterable[int]
    ) -> LeaseRecord | None:
        rec = self.leases.get(make_lease_key(provider, pod_id))
        if rec is None:
            return None
        existing = set(rec.notified_warning_minutes)
        added = {int(t) for t in thresholds} - existing
        if added:
            rec.notified_warning_minutes = sorted(existing | added, reverse=True)
            self.save()
        return rec

    def mark_grace_notified(self, provider: str, pod_id: str) -> LeaseRecord | None:
        rec = self.leases.get(make_lease_key(provider, pod_id))
        if rec is None:
            return None
        if not rec.grace_notified:
            rec.grace_notified = True
            self.save()
        return rec

    def record_reap_error(self, provider: str, pod_id: str, error: str) -> None:
        rec = self.leases.get(make_lease_key(provider, pod_id))
        if rec is None:
            return
        rec.last_error = error
        self.save()

    def remove_lease(self, provider: str, pod_id: str) -> LeaseRecord | None:
        rec = self.leases.pop(make_lease_key(provider, pod_id), None)
        if rec is not None:
            self.save()
        return rec

    def list_leases(self, *, provider: str | None = None) -> list[dict[str, Any]]:
        now = self.now()
        recs = self.leases.values()
        if provider is not None:
            target = provider.strip().lower()
            recs = [r for r in recs if r.provider == target]
        items = [rec.to_view(now) for rec in recs]
        items.sort(key=lambda item: (item["lease_remaining_s"], item["provider"], item["pod_id"]))
        return items

    def evaluate_reaper_actions(
        self,
    ) -> tuple[list[tuple[LeaseRecord, int, list[int]]], list[LeaseRecord], list[LeaseRecord]]:
        """Return (expiry_warnings, grace_notifications, overdue_terminations)."""
        now = self.now()
        to_warn_expiry: list[tuple[LeaseRecord, int, list[int]]] = []
        to_notify_grace: list[LeaseRecord] = []
        to_terminate: list[LeaseRecord] = []
        for rec in self.leases.values():
            if now >= rec.grace_expires_at:
                to_terminate.append(rec)
            elif now >= rec.lease_expires_at:
                if not rec.grace_notified:
                    to_notify_grace.append(rec)
            else:
                remaining_s = rec.lease_expires_at - now
                crossed = [
                    w
                    for w in self.warning_minutes
                    if remaining_s <= w * 60.0 and w not in rec.notified_warning_minutes
                ]
                if crossed:
                    to_warn_expiry.append((rec, min(crossed), crossed))
        return to_warn_expiry, to_notify_grace, to_terminate
