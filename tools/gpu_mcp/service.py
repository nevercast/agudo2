"""Provider-agnostic GPU orchestration service: provisioning, timed leases, reaper, and SSH/SFTP."""
from __future__ import annotations

import logging
import posixpath
import re
import shlex
import time
import warnings
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

import anyio
from mcp.server.session import ServerSession
from mcp.shared.exceptions import MCPDeprecationWarning

from tools.gpu_mcp.config import GPUConfig, load_ssh_public_keys
from tools.gpu_mcp.leases import LeaseStore, iso_utc, make_lease_key
from tools.gpu_mcp.providers.base import (
    CloudProvider,
    GPUInstance,
    GPUOffer,
    ProviderAccountStatus,
    ProvisionRequest,
)
from tools.gpu_mcp.providers.registry import ProviderRegistry, canonical_provider_name
from tools.gpu_mcp.ssh import SSHTransport, build_workspace_tar_gz

logger = logging.getLogger("gpu_mcp")

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
LogLevel = Literal["debug", "info", "notice", "warning", "error", "critical", "alert", "emergency"]
NotificationListener = Callable[[LogLevel, str], Awaitable[None]]


class SessionNotifier:
    """Broadcasts MCP log notifications to connected clients and optional listeners."""

    def __init__(self) -> None:
        self._sessions: dict[int, ServerSession] = {}
        self._listeners: list[NotificationListener] = []

    def register_session(self, session: ServerSession) -> None:
        conn = session._connection  # noqa: SLF001 - connection identity tracks stdio lifetime
        conn_id = id(conn)
        self._sessions[conn_id] = session
        if not conn.state.get("_gpu_mcp_registered"):
            conn.state["_gpu_mcp_registered"] = True
            conn.exit_stack.callback(self._unregister_connection, conn_id)

    def _unregister_connection(self, conn_id: int) -> None:
        self._sessions.pop(conn_id, None)

    def add_listener(self, listener: NotificationListener) -> None:
        self._listeners.append(listener)

    async def emit(self, level: LogLevel, message: str) -> None:
        log_fn = getattr(logger, "warning" if level in ("warning", "notice") else level, logger.info)
        log_fn("%s", message)

        stale: list[int] = []
        for conn_id, session in list(self._sessions.items()):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", MCPDeprecationWarning)
                    await session.send_log_message(
                        level=level,
                        data=message,
                        logger="gpu-mcp",
                    )
            except Exception:
                logger.debug("Failed sending MCP log notification to session %s", conn_id, exc_info=True)
                stale.append(conn_id)
        for conn_id in stale:
            self._sessions.pop(conn_id, None)

        for listener in list(self._listeners):
            try:
                await listener(level, message)
            except Exception:
                logger.debug("Notification listener raised", exc_info=True)


@dataclass(slots=True)
class ReaperSummary:
    """Result of one reaper pass across all providers."""

    expiry_warned: list[tuple[str, int]]
    grace_warned: list[str]
    terminated: list[str]
    errors: dict[str, str]


class GPUService:
    """Multi-provider GPU pod orchestrator backing the timed-lease MCP server."""

    def __init__(
        self,
        *,
        config: GPUConfig,
        providers: ProviderRegistry,
        leases: LeaseStore,
        ssh: SSHTransport,
        notifier: SessionNotifier | None = None,
        sleep_fn: Callable[[float], Awaitable[Any]] | None = None,
    ) -> None:
        self.config = config
        self.providers = providers
        self.leases = leases
        self.ssh = ssh
        self.notifier = notifier or SessionNotifier()
        self._sleep = sleep_fn or anyio.sleep
        self._lease_lock = anyio.Lock()

    def list_providers(self) -> dict[str, Any]:
        items = self.providers.list_info()
        return {
            "default_provider": self.providers.default_provider,
            "count": len(items),
            "providers": items,
        }

    async def reap_once(self) -> ReaperSummary:
        """Inspect leases across all providers for 15/10/5m warnings, grace warnings, and auto-termination."""
        pending_notices: list[tuple[LogLevel, str]] = []
        expiry_warned: list[tuple[str, int]] = []
        grace_warned: list[str] = []
        terminated: list[str] = []
        errors: dict[str, str] = {}

        async with self._lease_lock:
            to_warn_expiry, to_notify_grace, to_terminate = self.leases.evaluate_reaper_actions()
            now = self.leases.now()

            for rec, threshold_min, crossed in to_warn_expiry:
                self.leases.mark_warnings_notified(rec.provider, rec.pod_id, crossed)
                expiry_warned.append((rec.key, threshold_min))
                rem_min = max(0.0, (rec.lease_expires_at - now) / 60.0)
                msg = (
                    f"LEASE EXPIRING SOON ({threshold_min}m warning, {rem_min:.1f}m remaining): "
                    f"[{rec.provider}] Pod {rec.pod_id} ({rec.pod_name or 'unnamed'}) lease expires "
                    f"at {iso_utc(rec.lease_expires_at)} and will be collected at "
                    f"{iso_utc(rec.grace_expires_at)} unless renew_lease(pod_id={rec.key!r}) is called."
                )
                pending_notices.append(("warning", msg))

            for rec in to_notify_grace:
                self.leases.mark_grace_notified(rec.provider, rec.pod_id)
                grace_warned.append(rec.key)
                msg = (
                    f"BORROWED TIME (grace period): [{rec.provider}] Pod {rec.pod_id} "
                    f"({rec.pod_name or 'unnamed'}) lease expired at {iso_utc(rec.lease_expires_at)}. "
                    f"Auto-termination scheduled at {iso_utc(rec.grace_expires_at)} unless "
                    f"renew_lease(pod_id={rec.key!r}) is called."
                )
                pending_notices.append(("warning", msg))

            for rec in to_terminate:
                try:
                    prov = self.providers.get(rec.provider)
                    term_res = await prov.terminate_pod(rec.pod_id)
                    verified = await self._verify_pod_deleted(prov, rec.pod_id)
                    if not verified:
                        raise RuntimeError(
                            f"[{prov.name}] Pod {rec.pod_id} still present after terminate request."
                        )
                    self.leases.remove_lease(rec.provider, rec.pod_id)
                    terminated.append(rec.key)
                    note = " (already absent remotely)" if term_res.get("already_absent") else ""
                    msg = (
                        f"AUTO-TERMINATED: [{prov.name}] Pod {rec.pod_id} ({rec.pod_name or 'unnamed'}) "
                        f"exceeded grace deadline {iso_utc(rec.grace_expires_at)} and was "
                        f"terminated{note}."
                    )
                    pending_notices.append(("warning", msg))
                except Exception as exc:
                    err_str = f"{type(exc).__name__}: {exc}"
                    self.leases.record_reap_error(rec.provider, rec.pod_id, err_str)
                    errors[rec.key] = err_str
                    pending_notices.append(
                        (
                            "error",
                            f"AUTO-TERMINATE FAILED for [{rec.provider}] pod {rec.pod_id}: "
                            f"{err_str}. Will retry on next reaper tick.",
                        )
                    )

        for level, msg in pending_notices:
            await self.notifier.emit(level, msg)

        return ReaperSummary(
            expiry_warned=expiry_warned,
            grace_warned=grace_warned,
            terminated=terminated,
            errors=errors,
        )

    async def run_reaper_loop(self) -> None:
        """Background loop running every `reaper_interval_s` for the lifetime of the server."""
        while True:
            try:
                await self.reap_once()
            except anyio.get_cancelled_exc_class():
                raise
            except Exception:
                logger.exception("Unhandled error in GPU lease reaper tick")
            await self._sleep(self.config.reaper_interval_s)

    async def _verify_pod_deleted(
        self,
        provider: CloudProvider,
        pod_id: str,
        *,
        attempts: int = 3,
    ) -> bool:
        for idx in range(attempts):
            pods = await provider.list_pods()
            matching = [p for p in pods if p.pod_id == str(pod_id)]
            if not matching:
                return True
            status = str(matching[0].status or "").upper()
            if status in ("TERMINATED", "DELETED", "DESTROYED", "UNLOADED"):
                return True
            if idx + 1 < attempts:
                await self._sleep(min(0.5, self.config.reaper_interval_s))
        return False

    async def account_status(self, *, provider: str | None = None) -> dict[str, Any]:
        if provider is not None and provider.strip().lower() != "all":
            prov = self.providers.get(provider)
            st = await prov.account_status()
            leases = self.leases.list_leases(provider=prov.name)
            return {
                "providers": {prov.name: st.to_dict()},
                "total_active_pods": st.active_pod_count,
                "total_spend_per_hr": st.current_spend_per_hr or 0.0,
                "active_lease_count": len(leases),
                "grace_minutes": self.leases.grace_minutes,
                "pods_in_grace": sum(1 for item in leases if item["in_grace"]),
                "leases": leases,
            }

        configured = self.providers.configured()
        statuses: dict[str, ProviderAccountStatus] = {}
        for prov in self.providers.all():
            if not prov.is_configured():
                statuses[prov.name] = ProviderAccountStatus(provider=prov.name, configured=False)
                continue
            try:
                statuses[prov.name] = await prov.account_status()
            except Exception as exc:
                if len(configured) == 1:
                    raise
                statuses[prov.name] = ProviderAccountStatus(
                    provider=prov.name,
                    configured=True,
                    error=str(exc),
                )

        ok = [s for s in statuses.values() if s.configured and s.error is None]
        if configured and not ok:
            first_err = next((s.error for s in statuses.values() if s.error), "Provider query failed")
            raise RuntimeError(f"All configured providers failed account_status: {first_err}")

        leases = self.leases.list_leases()
        return {
            "providers": {name: st.to_dict() for name, st in statuses.items()},
            "total_active_pods": sum(s.active_pod_count for s in ok),
            "total_spend_per_hr": round(sum(float(s.current_spend_per_hr or 0.0) for s in ok), 4),
            "active_lease_count": len(leases),
            "grace_minutes": self.leases.grace_minutes,
            "pods_in_grace": sum(1 for item in leases if item["in_grace"]),
            "leases": leases,
        }

    async def find_gpus(
        self,
        *,
        provider: str = "all",
        min_vcpu: int = 16,
        min_ram_gb: int = 40,
        region: str | None = None,
        gpu_prefs: list[str] | None = None,
        max_price_hr: float | None = None,
        min_reliability: float = 0.95,
        verified_only: bool = True,
        include_out_of_stock: bool = False,
        limit: int = 25,
    ) -> dict[str, Any]:
        if min_vcpu < 1:
            raise ValueError("min_vcpu must be >= 1.")
        if min_ram_gb < 1:
            raise ValueError("min_ram_gb must be >= 1.")

        target = canonical_provider_name(provider)
        offers: list[GPUOffer] = []
        provider_errors: dict[str, str] = {}
        queried: list[str] = []

        if target == "all":
            candidates = [
                p for p in self.providers.all() if p.is_configured() or p.public_offer_search
            ]
            for prov in candidates:
                queried.append(prov.name)
                try:
                    found = await prov.find_gpus(
                        min_vcpu=min_vcpu,
                        min_ram_gb=min_ram_gb,
                        region=region,
                        gpu_prefs=gpu_prefs,
                        max_price_hr=max_price_hr,
                        min_reliability=min_reliability,
                        verified_only=verified_only,
                        include_out_of_stock=include_out_of_stock,
                        limit=limit,
                    )
                    offers.extend(found)
                except Exception as exc:
                    provider_errors[prov.name] = str(exc)
            offers.sort(
                key=lambda item: (
                    0 if item.in_stock else 1,
                    item.price_hr if item.price_hr is not None else float("inf"),
                    item.provider,
                    item.gpu_id,
                )
            )
            if limit > 0:
                offers = offers[:limit]
        else:
            prov = self.providers.get(target)
            queried.append(prov.name)
            offers = await prov.find_gpus(
                min_vcpu=min_vcpu,
                min_ram_gb=min_ram_gb,
                region=region,
                gpu_prefs=gpu_prefs,
                max_price_hr=max_price_hr,
                min_reliability=min_reliability,
                verified_only=verified_only,
                include_out_of_stock=include_out_of_stock,
                limit=limit,
            )

        out: dict[str, Any] = {
            "provider": target,
            "queried_providers": queried,
            "region": region,
            "min_vcpu": min_vcpu,
            "min_ram_gb": min_ram_gb,
            "count": len(offers),
            "offers": [o.to_dict() for o in offers],
        }
        if provider_errors:
            out["provider_errors"] = provider_errors
        return out

    async def provision_pod(
        self,
        *,
        name: str,
        provider: str | None = None,
        gpu_prefs: list[str] | None = None,
        min_vcpu: int | None = None,
        min_ram_gb: int | None = None,
        lease_minutes: int | None = None,
        region: str | None = None,
        network_volume_id: str | None = None,
        disk_gb: int | None = None,
        image_name: str | None = None,
        wait_for_ssh: bool = True,
        env: dict[str, str] | None = None,
        offer_id: str | None = None,
        max_price_hr: float | None = None,
        min_reliability: float | None = None,
        verified_only: bool | None = None,
        bid_price_hr: float | None = None,
    ) -> dict[str, Any]:
        prov = self.providers.get(provider)
        eff_min_vcpu = self.config.default_min_vcpu if min_vcpu is None else int(min_vcpu)
        eff_min_ram = self.config.default_min_ram_gb if min_ram_gb is None else int(min_ram_gb)
        if eff_min_vcpu < 1:
            raise ValueError("min_vcpu must be >= 1.")
        if eff_min_ram < 1:
            raise ValueError("min_ram_gb must be >= 1.")

        eff_lease_minutes = (
            self.config.default_lease_minutes if lease_minutes is None else int(lease_minutes)
        )
        self.leases.validate_lease_minutes(eff_lease_minutes)

        eff_disk = self.config.default_disk_gb if disk_gb is None else int(disk_gb)
        eff_prefs = list(gpu_prefs) if gpu_prefs else list(self.config.default_gpu_prefs)
        pub_keys = load_ssh_public_keys(self.config.ssh_pubkey_path)

        req = ProvisionRequest(
            name=name,
            gpu_prefs=eff_prefs,
            min_vcpu=eff_min_vcpu,
            min_ram_gb=eff_min_ram,
            region=region,
            network_volume_id=network_volume_id,
            disk_gb=eff_disk,
            image_name=image_name,
            env=dict(env or {}),
            ssh_public_keys=pub_keys,
            offer_id=offer_id,
            max_price_hr=max_price_hr,
            min_reliability=(
                self.config.vast_min_reliability if min_reliability is None else float(min_reliability)
            ),
            verified_only=self.config.vast_verified_only if verified_only is None else bool(verified_only),
            bid_price_hr=bid_price_hr,
        )

        outcome = await prov.provision_pod(req)
        inst = outcome.instance
        pod_id = inst.pod_id
        endpoint = inst.ssh_endpoint()

        async with self._lease_lock:
            rec = self.leases.create_lease(
                prov.name,
                pod_id,
                lease_minutes=eff_lease_minutes,
                pod_name=inst.name or name,
                ssh_host=endpoint[0] if endpoint else None,
                ssh_port=endpoint[1] if endpoint else None,
            )

        ssh_ready = False
        if wait_for_ssh:
            inst, endpoint, ssh_ready = await self._wait_for_ssh_ready(
                prov,
                pod_id,
                inst,
                eff_min_vcpu=eff_min_vcpu,
            )
            if not ssh_ready:
                view = rec.to_view(self.leases.now())
                raise TimeoutError(
                    f"[{prov.name}] Pod {pod_id} was provisioned and locked until "
                    f"{view['lease_expires_at']} (grace until {view['grace_expires_at']}), "
                    f"but SSH did not become ready within {self.config.ssh_ready_timeout_s:.0f}s."
                )

        if endpoint is not None:
            async with self._lease_lock:
                self.leases.update_ssh_endpoint(prov.name, pod_id, endpoint[0], endpoint[1])

        view = rec.to_view(self.leases.now())
        out: dict[str, Any] = {
            "provider": prov.name,
            "pod_id": pod_id,
            "pod_ref": make_lease_key(prov.name, pod_id),
            "name": inst.name or name,
            "status": inst.status,
            "gpu": inst.gpu,
            "region": inst.region,
            "vcpu_count": inst.vcpu_count,
            "memory_gb": inst.memory_gb,
            "cost_per_hr": inst.cost_per_hr,
            "ssh_host": endpoint[0] if endpoint else None,
            "ssh_port": endpoint[1] if endpoint else None,
            "ssh_user": endpoint[2] if endpoint else inst.ssh_user,
            "ssh_ready": ssh_ready,
            "lease_minutes": view["lease_minutes"],
            "lease_expires_at": view["lease_expires_at"],
            "grace_minutes": view["grace_minutes"],
            "grace_expires_at": view["grace_expires_at"],
            "lease_remaining_s": view["lease_remaining_s"],
            "attempts": outcome.attempts,
        }
        if outcome.warnings:
            out["warnings"] = outcome.warnings
        return out

    async def _wait_for_ssh_ready(
        self,
        provider: CloudProvider,
        pod_id: str,
        initial: GPUInstance,
        *,
        eff_min_vcpu: int,
    ) -> tuple[GPUInstance, tuple[str, int, str] | None, bool]:
        deadline = time.monotonic() + self.config.ssh_ready_timeout_s
        latest = initial
        endpoint = latest.ssh_endpoint()
        while time.monotonic() < deadline:
            if endpoint is None:
                fetched = await provider.get_pod(pod_id)
                if fetched is not None:
                    latest = fetched
                    if latest.vcpu_count is not None and latest.vcpu_count < eff_min_vcpu:
                        await provider.terminate_pod(pod_id)
                        async with self._lease_lock:
                            self.leases.remove_lease(provider.name, pod_id)
                        raise RuntimeError(
                            f"[{provider.name}] Pod {pod_id} reported vcpu_count="
                            f"{latest.vcpu_count} < min_vcpu={eff_min_vcpu}; terminated."
                        )
                    endpoint = latest.ssh_endpoint()
            if endpoint is not None:
                host, port, user = endpoint
                if await self.ssh.probe(host, port, username=user, timeout_s=8.0):
                    return latest, endpoint, True
            await self._sleep(self.config.ssh_poll_interval_s)
        return latest, endpoint, False

    async def list_pods(self, *, provider: str | None = None) -> dict[str, Any]:
        if provider is not None and provider.strip().lower() != "all":
            target_providers = [self.providers.get(provider)]
        else:
            target_providers = self.providers.configured()

        live_pods: list[GPUInstance] = []
        provider_errors: dict[str, str] = {}
        for prov in target_providers:
            try:
                live_pods.extend(await prov.list_pods())
            except Exception as exc:
                if len(target_providers) == 1:
                    raise
                provider_errors[prov.name] = str(exc)

        now = self.leases.now()
        merged: list[dict[str, Any]] = []
        live_keys: set[str] = set()
        for inst in live_pods:
            key = make_lease_key(inst.provider, inst.pod_id)
            live_keys.add(key)
            rec = self.leases.leases.get(key)
            lease_view = rec.to_view(now) if rec is not None else None
            merged.append(
                {
                    "provider": inst.provider,
                    "pod_id": inst.pod_id,
                    "pod_ref": key,
                    "name": inst.name,
                    "status": inst.status,
                    "gpu": inst.gpu,
                    "region": inst.region,
                    "vcpu_count": inst.vcpu_count,
                    "memory_gb": inst.memory_gb,
                    "cost_per_hr": inst.cost_per_hr,
                    "uptime_s": inst.uptime_s,
                    "ssh_host": inst.ssh_host,
                    "ssh_port": inst.ssh_port,
                    "ssh_user": inst.ssh_user,
                    "managed_lease": lease_view is not None,
                    "lease_remaining_s": lease_view["lease_remaining_s"] if lease_view else None,
                    "in_grace": lease_view["in_grace"] if lease_view else False,
                    "grace_remaining_s": lease_view["grace_remaining_s"] if lease_view else None,
                    "lease_expires_at": lease_view["lease_expires_at"] if lease_view else None,
                    "grace_expires_at": lease_view["grace_expires_at"] if lease_view else None,
                    "grace_notified": lease_view["grace_notified"] if lease_view else False,
                }
            )

        queried_names = {p.name for p in target_providers if p.name not in provider_errors}
        stale_leases = [
            rec.to_view(now)
            for rec in self.leases.leases.values()
            if rec.provider in queried_names and rec.key not in live_keys
        ]
        out: dict[str, Any] = {
            "count": len(merged),
            "pods": merged,
            "unmatched_local_leases": stale_leases,
        }
        if provider_errors:
            out["provider_errors"] = provider_errors
        return out

    async def list_leases(self, *, provider: str | None = None) -> dict[str, Any]:
        eff_prov = (
            canonical_provider_name(provider)
            if provider is not None and provider.strip().lower() != "all"
            else None
        )
        leases = self.leases.list_leases(provider=eff_prov)
        return {
            "grace_minutes": self.leases.grace_minutes,
            "warning_minutes": list(self.leases.warning_minutes),
            "count": len(leases),
            "leases": leases,
        }

    async def renew_lease(
        self,
        pod_id: str,
        *,
        provider: str | None = None,
        lease_minutes: int | None = None,
        add_minutes: int | None = None,
    ) -> dict[str, Any]:
        explicit_prov, raw_id = self.providers.parse_pod_ref(pod_id, provider)
        if lease_minutes is None and add_minutes is None:
            lease_minutes = self.config.default_lease_minutes
        async with self._lease_lock:
            rec = self.leases.renew_lease(
                raw_id,
                provider=explicit_prov,
                lease_minutes=lease_minutes,
                add_minutes=add_minutes,
            )
            return rec.to_view(self.leases.now())

    async def attach_lease(
        self,
        pod_id: str,
        *,
        lease_minutes: int = 20,
        provider: str | None = None,
    ) -> dict[str, Any]:
        prov, raw_id, inst = await self._lookup_pod(pod_id, provider=provider)
        if inst is None:
            raise ValueError(f"Pod {raw_id!r} was not found on {prov.display_name}.")
        endpoint = inst.ssh_endpoint()
        async with self._lease_lock:
            rec = self.leases.create_lease(
                prov.name,
                raw_id,
                lease_minutes=lease_minutes,
                pod_name=inst.name,
                ssh_host=endpoint[0] if endpoint else None,
                ssh_port=endpoint[1] if endpoint else None,
            )
            return rec.to_view(self.leases.now())

    async def set_grace_minutes(self, grace_minutes: int) -> dict[str, Any]:
        async with self._lease_lock:
            updated = self.leases.set_grace_minutes(grace_minutes, apply_to_existing=True)
            return {
                "grace_minutes": self.leases.grace_minutes,
                "updated_leases": updated,
                "leases": self.leases.list_leases(),
            }

    async def delete_pod(self, pod_id: str, *, provider: str | None = None) -> dict[str, Any]:
        prov, raw_id = await self._resolve_provider_for_pod(pod_id, provider=provider, allow_missing=True)
        term_res = await prov.terminate_pod(raw_id)
        verified = await self._verify_pod_deleted(prov, raw_id)
        if not verified:
            raise RuntimeError(f"[{prov.name}] Pod {raw_id} is still present after termination.")
        async with self._lease_lock:
            self.leases.remove_lease(prov.name, raw_id)
        live_pods = await prov.list_pods()
        return {
            "provider": prov.name,
            "pod_id": raw_id,
            "pod_ref": make_lease_key(prov.name, raw_id),
            "terminated": True,
            "already_absent": bool(term_res.get("already_absent")),
            "verified_deleted": verified,
            "active_pod_count": len(live_pods),
            "active_pod_ids": [p.pod_id for p in live_pods],
        }

    async def _resolve_provider_for_pod(
        self,
        pod_id: str,
        *,
        provider: str | None = None,
        allow_missing: bool = False,
    ) -> tuple[CloudProvider, str]:
        explicit_prov, raw_id = self.providers.parse_pod_ref(pod_id, provider)
        if explicit_prov is not None:
            return self.providers.get(explicit_prov), raw_id

        rec = self.leases.find_lease(raw_id)
        if rec is not None:
            return self.providers.get(rec.provider), raw_id

        configured = self.providers.configured()
        if len(configured) == 1:
            return configured[0], raw_id

        ordered = sorted(configured, key=lambda p: (0 if p.matches_pod_id_hint(raw_id) else 1))
        matches: list[CloudProvider] = []
        for prov in ordered:
            try:
                inst = await prov.get_pod(raw_id)
            except Exception:
                continue
            if inst is not None:
                matches.append(prov)
        if len(matches) == 1:
            return matches[0], raw_id
        if len(matches) > 1:
            names = ", ".join(p.name for p in matches)
            raise ValueError(
                f"Pod {raw_id!r} exists on multiple providers ({names}); pass provider=... or '<provider>:{raw_id}'."
            )
        if allow_missing:
            for prov in ordered:
                if prov.matches_pod_id_hint(raw_id):
                    return prov, raw_id
            return self.providers.get(None), raw_id
        raise ValueError(f"Pod {raw_id!r} was not found on any configured provider.")

    async def _lookup_pod(
        self,
        pod_id: str,
        *,
        provider: str | None = None,
    ) -> tuple[CloudProvider, str, GPUInstance | None]:
        explicit_prov, raw_id = self.providers.parse_pod_ref(pod_id, provider)
        if explicit_prov is not None:
            prov = self.providers.get(explicit_prov)
            return prov, raw_id, await prov.get_pod(raw_id)

        rec = self.leases.find_lease(raw_id)
        if rec is not None:
            prov = self.providers.get(rec.provider)
            return prov, raw_id, await prov.get_pod(raw_id)

        configured = self.providers.configured()
        if len(configured) == 1:
            prov = configured[0]
            return prov, raw_id, await prov.get_pod(raw_id)

        ordered = sorted(configured, key=lambda p: (0 if p.matches_pod_id_hint(raw_id) else 1))
        found: list[tuple[CloudProvider, GPUInstance]] = []
        for prov in ordered:
            try:
                inst = await prov.get_pod(raw_id)
            except Exception:
                continue
            if inst is not None:
                found.append((prov, inst))
        if len(found) == 1:
            return found[0][0], raw_id, found[0][1]
        if len(found) > 1:
            names = ", ".join(p.name for p, _ in found)
            raise ValueError(
                f"Pod {raw_id!r} exists on multiple providers ({names}); pass provider=... or '<provider>:{raw_id}'."
            )
        return self.providers.get(None), raw_id, None

    async def _resolve_ssh_endpoint(
        self,
        pod_id: str,
        *,
        provider: str | None = None,
    ) -> tuple[str, str, str, int, str]:
        prov, raw_id, inst = await self._lookup_pod(pod_id, provider=provider)
        if inst is None:
            raise ValueError(f"Pod {raw_id!r} does not exist on {prov.display_name}.")
        endpoint = inst.ssh_endpoint()
        if endpoint is None:
            raise RuntimeError(
                f"[{prov.name}] Pod {raw_id!r} has no SSH endpoint yet (status={inst.status!r})."
            )
        host, port, user = endpoint
        async with self._lease_lock:
            self.leases.update_ssh_endpoint(prov.name, raw_id, host, port)
        return prov.name, raw_id, host, port, user

    async def upload_files(
        self,
        pod_id: str,
        files: list[dict[str, str]],
        *,
        fix_crlf: bool = True,
        provider: str | None = None,
    ) -> dict[str, Any]:
        if not files:
            raise ValueError("files must be a non-empty list of {local, remote} mappings.")
        prov_name, raw_id, host, port, user = await self._resolve_ssh_endpoint(pod_id, provider=provider)
        uploaded = await self.ssh.upload_files(host, port, files, username=user, fix_crlf=fix_crlf)
        return {
            "provider": prov_name,
            "pod_id": raw_id,
            "ssh_host": host,
            "ssh_port": port,
            "count": len(uploaded),
            "files": uploaded,
        }

    async def download_files(
        self,
        pod_id: str,
        files: list[dict[str, str]],
        *,
        provider: str | None = None,
    ) -> dict[str, Any]:
        if not files:
            raise ValueError("files must be a non-empty list of {remote, local} mappings.")
        prov_name, raw_id, host, port, user = await self._resolve_ssh_endpoint(pod_id, provider=provider)
        downloaded = await self.ssh.download_files(host, port, files, username=user)
        return {
            "provider": prov_name,
            "pod_id": raw_id,
            "ssh_host": host,
            "ssh_port": port,
            "count": len(downloaded),
            "files": downloaded,
        }

    async def sync_workspace(
        self,
        pod_id: str,
        paths: list[str] | None = None,
        *,
        remote_root: str = "/workspace/agudo2",
        fix_crlf: bool = True,
        exclude: list[str] | None = None,
        use_gitignore: bool = True,
        provider: str | None = None,
    ) -> dict[str, Any]:
        sync_paths = paths if paths is not None else ["."]
        archive_bytes, meta = await anyio.to_thread.run_sync(
            lambda: build_workspace_tar_gz(
                self.config.repo_root,
                sync_paths,
                fix_crlf=fix_crlf,
                exclude=exclude,
                use_gitignore=use_gitignore,
            )
        )
        prov_name, raw_id, host, port, user = await self._resolve_ssh_endpoint(pod_id, provider=provider)
        res = await self.ssh.upload_archive(host, port, archive_bytes, remote_root, username=user)
        if res.exit_code != 0:
            raise RuntimeError(
                f"Workspace archive extraction failed (exit={res.exit_code}): {res.stderr or res.stdout}"
            )
        return {
            "provider": prov_name,
            "pod_id": raw_id,
            "ssh_host": host,
            "ssh_port": port,
            "remote_root": remote_root,
            "files_synced": meta["files_synced"],
            "raw_bytes": meta["raw_bytes"],
            "archive_bytes": meta["archive_bytes"],
            "use_gitignore": meta["use_gitignore"],
            "exclude_patterns": meta["exclude_patterns"],
            "excluded_dir_count": meta["excluded_dir_count"],
            "excluded_dirs": meta["excluded_dirs"],
            "excluded_file_count": meta["excluded_file_count"],
            "crlf_normalized_files": meta["crlf_normalized_files"],
            "file_paths": meta["file_paths"],
        }

    async def run_remote(
        self,
        pod_id: str,
        command: str,
        *,
        cwd: str | None = "/workspace/agudo2",
        timeout_s: float = 60.0,
        provider: str | None = None,
    ) -> dict[str, Any]:
        if not command or not command.strip():
            raise ValueError("command must be a non-empty string.")
        prov_name, raw_id, host, port, user = await self._resolve_ssh_endpoint(pod_id, provider=provider)
        res = await self.ssh.exec_command(
            host,
            port,
            command,
            username=user,
            cwd=cwd,
            timeout_s=timeout_s,
        )
        out = res.to_dict()
        out["provider"] = prov_name
        out["pod_id"] = raw_id
        out["cwd"] = cwd
        return out

    async def launch_job(
        self,
        pod_id: str,
        command: str,
        log_path: str,
        *,
        cwd: str = "/workspace/agudo2",
        env: dict[str, str] | None = None,
        provider: str | None = None,
    ) -> dict[str, Any]:
        if not command or not command.strip():
            raise ValueError("command must be a non-empty string.")
        if not log_path or not log_path.strip():
            raise ValueError("log_path must be a non-empty remote file path.")

        export_parts: list[str] = []
        for k, v in (env or {}).items():
            if not _ENV_KEY_RE.match(k):
                raise ValueError(f"Invalid environment variable name: {k!r}")
            export_parts.append(f"export {k}={shlex.quote(str(v))}")
        exports_prefix = ("; ".join(export_parts) + "; ") if export_parts else ""

        inner_cmd = f"cd {shlex.quote(cwd)} && {exports_prefix}{command}"
        log_posix = log_path.replace("\\", "/")
        log_dir = posixpath.dirname(log_posix) or "."
        launch_cmd = (
            f"mkdir -p {shlex.quote(log_dir)} && "
            f"setsid bash -c {shlex.quote(inner_cmd)} > {shlex.quote(log_posix)} 2>&1 < /dev/null & "
            f"pid=$!; echo $pid"
        )

        prov_name, raw_id, host, port, user = await self._resolve_ssh_endpoint(pod_id, provider=provider)
        launch_res = await self.ssh.exec_command(
            host, port, launch_cmd, username=user, cwd=None, timeout_s=20.0
        )
        if launch_res.exit_code != 0:
            raise RuntimeError(
                f"Failed to launch background job (exit={launch_res.exit_code}): "
                f"{launch_res.stderr or launch_res.stdout}"
            )

        pid_lines = [line.strip() for line in launch_res.stdout.splitlines() if line.strip()]
        if not pid_lines or not pid_lines[-1].isdigit():
            raise RuntimeError(f"Unable to parse launched PID from output: {launch_res.stdout!r}")
        pid = int(pid_lines[-1])

        await self._sleep(self.config.launch_verify_delay_s)

        verify_cmd = (
            f"if kill -0 {pid} 2>/dev/null; then echo __ALIVE__=1; else echo __ALIVE__=0; fi; "
            f"echo __PS__; ps -p {pid} -o pid=,ppid=,stat=,etime=,%cpu=,%mem=,args= 2>/dev/null || true; "
            f"echo __LOG__; if [ -f {shlex.quote(log_posix)} ]; then tail -n 30 {shlex.quote(log_posix)}; fi"
        )
        verify_res = await self.ssh.exec_command(
            host, port, verify_cmd, username=user, cwd=None, timeout_s=20.0
        )
        alive, ps_text, initial_log = _parse_launch_verify(verify_res.stdout)
        return {
            "provider": prov_name,
            "pod_id": raw_id,
            "pid": pid,
            "alive": alive,
            "log_path": log_posix,
            "cwd": cwd,
            "command": command,
            "process_info": ps_text,
            "initial_log": initial_log,
        }

    async def job_status(
        self,
        pod_id: str,
        *,
        pid: int | None = None,
        process_pattern: str | None = None,
        log_path: str | None = None,
        tail_lines: int = 40,
        include_gpu: bool = True,
        provider: str | None = None,
    ) -> dict[str, Any]:
        if tail_lines < 0:
            raise ValueError("tail_lines must be >= 0.")
        prov_name, raw_id, host, port, user = await self._resolve_ssh_endpoint(pod_id, provider=provider)

        parts: list[str] = []
        if pid is not None:
            parts.append(
                f"echo __AGUDO_PID__; if kill -0 {int(pid)} 2>/dev/null; then echo ALIVE; else echo DEAD; fi; "
                f"ps -p {int(pid)} -o pid=,ppid=,stat=,etime=,%cpu=,%mem=,args= 2>/dev/null || true"
            )
        if process_pattern is not None:
            parts.append("echo __AGUDO_PS__; ps -eo pid=,ppid=,stat=,etime=,%cpu=,%mem=,args= 2>/dev/null || true")
        if log_path is not None:
            log_posix = log_path.replace("\\", "/")
            parts.append(
                f"echo __AGUDO_LOG__; "
                f"if [ -f {shlex.quote(log_posix)} ]; then "
                f"wc -c {shlex.quote(log_posix)} | awk '{{print \"__BYTES__=\" $1}}'; "
                f"tail -n {int(tail_lines)} {shlex.quote(log_posix)}; "
                f"else echo __MISSING_LOG__; fi"
            )
        if include_gpu:
            parts.append(
                "echo __AGUDO_GPU__; "
                "if command -v nvidia-smi >/dev/null 2>&1; then "
                "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw "
                "--format=csv,noheader,nounits 2>/dev/null || true; "
                "fi"
            )

        if not parts:
            return {
                "provider": prov_name,
                "pod_id": raw_id,
                "alive": None,
                "matches": [],
                "log_tail": None,
                "gpus": [],
            }

        res = await self.ssh.exec_command(
            host, port, "\n".join(parts), username=user, cwd=None, timeout_s=25.0
        )
        sections = _split_markers(
            res.stdout,
            ("__AGUDO_PID__", "__AGUDO_PS__", "__AGUDO_LOG__", "__AGUDO_GPU__"),
        )

        alive: bool | None = None
        pid_info: str | None = None
        if pid is not None:
            pid_lines = [ln for ln in sections.get("__AGUDO_PID__", "").splitlines() if ln.strip()]
            if pid_lines:
                alive = pid_lines[0].strip() == "ALIVE"
                pid_info = "\n".join(pid_lines[1:]).strip() or None
            else:
                alive = False

        matches: list[str] = []
        if process_pattern is not None:
            for line in sections.get("__AGUDO_PS__", "").splitlines():
                if process_pattern in line and "ps -eo" not in line and "__AGUDO_PS__" not in line:
                    matches.append(line.strip())
            if alive is None:
                alive = len(matches) > 0

        log_tail: str | None = None
        log_exists: bool | None = None
        log_bytes: int | None = None
        if log_path is not None:
            raw_log_lines = sections.get("__AGUDO_LOG__", "").splitlines()
            if raw_log_lines and raw_log_lines[0].strip() == "__MISSING_LOG__":
                log_exists = False
                log_tail = ""
            else:
                log_exists = True
                if raw_log_lines and raw_log_lines[0].startswith("__BYTES__="):
                    try:
                        log_bytes = int(raw_log_lines[0].split("=", 1)[1])
                    except ValueError:
                        log_bytes = None
                    raw_log_lines = raw_log_lines[1:]
                log_tail = "\n".join(raw_log_lines)

        gpus: list[dict[str, Any]] = []
        if include_gpu:
            for line in sections.get("__AGUDO_GPU__", "").splitlines():
                cols = [c.strip() for c in line.split(",")]
                if len(cols) >= 7:
                    gpus.append(
                        {
                            "index": cols[0],
                            "name": cols[1],
                            "util_pct": cols[2],
                            "mem_used_mb": cols[3],
                            "mem_total_mb": cols[4],
                            "temp_c": cols[5],
                            "power_w": cols[6],
                        }
                    )

        return {
            "provider": prov_name,
            "pod_id": raw_id,
            "pid": pid,
            "process_pattern": process_pattern,
            "alive": alive,
            "pid_info": pid_info,
            "matches": matches,
            "log_path": log_path,
            "log_exists": log_exists,
            "log_bytes": log_bytes,
            "log_tail": log_tail,
            "gpus": gpus,
        }


def _parse_launch_verify(stdout: str) -> tuple[bool, str, str]:
    sections = _split_markers(stdout, ("__PS__", "__LOG__"))
    header = sections.get("__HEAD__", "")
    alive = "__ALIVE__=1" in header
    ps_text = sections.get("__PS__", "").strip()
    log_text = sections.get("__LOG__", "")
    return alive, ps_text, log_text


def _split_markers(text: str, markers: tuple[str, ...]) -> dict[str, str]:
    out: dict[str, list[str]] = {"__HEAD__": []}
    current = "__HEAD__"
    marker_set = set(markers)
    for line in text.splitlines():
        stripped = line.strip()
        if stripped in marker_set:
            current = stripped
            out.setdefault(current, [])
            continue
        out.setdefault(current, []).append(line)
    return {k: "\n".join(v) for k, v in out.items()}
