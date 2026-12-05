"""Core RunPod orchestration service: provisioning, timed leases, reaper, and SSH/SFTP."""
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

from tools.runpod_mcp.config import RunPodConfig, load_ssh_public_keys
from tools.runpod_mcp.graphql import RunPodClient, extract_ssh_endpoint
from tools.runpod_mcp.leases import LeaseRecord, LeaseStore, _iso_utc
from tools.runpod_mcp.ssh import SSHTransport, build_workspace_tar_gz

logger = logging.getLogger("runpod_mcp")

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
DEFAULT_POD_SECRET_ENV: dict[str, str] = {
    "AGUDO_TELEMETRY_URL": "{{ RUNPOD_SECRET_AGUDO_TELEMETRY_URL }}",
    "AGUDO_INGEST_TOKEN": "{{ RUNPOD_SECRET_AGUDO_INGEST_TOKEN }}",
}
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
        if not conn.state.get("_runpod_mcp_registered"):
            conn.state["_runpod_mcp_registered"] = True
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
                        logger="runpod-mcp",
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
    """Result of one reaper pass (helpful for tests and diagnostics)."""

    grace_warned: list[str]
    terminated: list[str]
    errors: dict[str, str]


class RunPodService:
    """Stateful orchestrator backing the agudo2 RunPod MCP tools and reaper."""

    def __init__(
        self,
        *,
        config: RunPodConfig,
        client: RunPodClient,
        leases: LeaseStore,
        ssh: SSHTransport,
        notifier: SessionNotifier | None = None,
        sleep_fn: Callable[[float], Awaitable[Any]] | None = None,
    ) -> None:
        self.config = config
        self.client = client
        self.leases = leases
        self.ssh = ssh
        self.notifier = notifier or SessionNotifier()
        self._sleep = sleep_fn or anyio.sleep
        self._lease_lock = anyio.Lock()

    async def reap_once(self) -> ReaperSummary:
        """Inspect leases for grace-period entry or hard expiration and act atomically."""
        pending_notices: list[tuple[LogLevel, str]] = []
        grace_warned: list[str] = []
        terminated: list[str] = []
        errors: dict[str, str] = {}

        async with self._lease_lock:
            to_notify, to_terminate = self.leases.evaluate_reaper_actions()

            for rec in to_notify:
                self.leases.mark_grace_notified(rec.pod_id)
                grace_warned.append(rec.pod_id)
                msg = (
                    f"BORROWED TIME (grace period): Pod {rec.pod_id} "
                    f"({rec.pod_name or 'unnamed'}) lease expired at {_iso_utc(rec.lease_expires_at)}. "
                    f"Auto-termination scheduled at {_iso_utc(rec.grace_expires_at)} unless "
                    f"renew_lease(pod_id={rec.pod_id!r}) is called."
                )
                pending_notices.append(("warning", msg))

            for rec in to_terminate:
                try:
                    term_res = await self.client.terminate_pod(rec.pod_id)
                    verified = await self._verify_pod_deleted(rec.pod_id)
                    if not verified:
                        raise RuntimeError(
                            f"Pod {rec.pod_id} still present in RunPod pods list after podTerminate."
                        )
                    self.leases.remove_lease(rec.pod_id)
                    terminated.append(rec.pod_id)
                    note = " (already absent remotely)" if term_res.get("already_absent") else ""
                    msg = (
                        f"AUTO-TERMINATED: Pod {rec.pod_id} ({rec.pod_name or 'unnamed'}) "
                        f"exceeded grace deadline {_iso_utc(rec.grace_expires_at)} and was "
                        f"terminated via podTerminate{note}."
                    )
                    pending_notices.append(("warning", msg))
                except Exception as exc:
                    err_str = f"{type(exc).__name__}: {exc}"
                    self.leases.record_reap_error(rec.pod_id, err_str)
                    errors[rec.pod_id] = err_str
                    pending_notices.append(
                        (
                            "error",
                            f"AUTO-TERMINATE FAILED for pod {rec.pod_id}: {err_str}. Will retry on next reaper tick.",
                        )
                    )

        for level, msg in pending_notices:
            await self.notifier.emit(level, msg)

        return ReaperSummary(grace_warned=grace_warned, terminated=terminated, errors=errors)

    async def run_reaper_loop(self) -> None:
        """Background loop running every `reaper_interval_s` for the lifetime of the server."""
        while True:
            try:
                await self.reap_once()
            except anyio.get_cancelled_exc_class():
                raise
            except Exception:
                logger.exception("Unhandled error in RunPod lease reaper tick")
            await self._sleep(self.config.reaper_interval_s)

    async def _verify_pod_deleted(self, pod_id: str, *, attempts: int = 3) -> bool:
        for idx in range(attempts):
            pods = await self.client.list_pods()
            matching = [p for p in pods if p.get("id") == pod_id]
            if not matching:
                return True
            status = str(matching[0].get("desiredStatus") or "").upper()
            if status == "TERMINATED":
                return True
            if idx + 1 < attempts:
                await self._sleep(min(0.5, self.config.reaper_interval_s))
        return False

    async def account_status(self) -> dict[str, Any]:
        myself = await self.client.account_myself()
        pods = [p for p in (myself.get("pods") or []) if isinstance(p, dict)]
        leases = self.leases.list_leases()
        return {
            "account_id": myself.get("id"),
            "client_balance": myself.get("clientBalance"),
            "current_spend_per_hr": myself.get("currentSpendPerHr"),
            "active_pod_count": len(pods),
            "active_lease_count": len(leases),
            "grace_minutes": self.leases.grace_minutes,
            "pods_in_grace": sum(1 for item in leases if item["in_grace"]),
            "leases": leases,
        }

    async def find_gpus(
        self,
        *,
        min_vcpu: int = 16,
        data_center: str = "EU-RO-1",
        secure_cloud: bool = True,
        include_out_of_stock: bool = False,
    ) -> dict[str, Any]:
        if min_vcpu < 1:
            raise ValueError("min_vcpu must be >= 1.")
        gpus = await self.client.find_gpus(
            min_vcpu=min_vcpu,
            data_center=data_center,
            secure_cloud=secure_cloud,
            include_out_of_stock=include_out_of_stock,
        )
        return {
            "data_center": data_center,
            "min_vcpu": min_vcpu,
            "secure_cloud": secure_cloud,
            "count": len(gpus),
            "gpus": gpus,
        }

    async def provision_pod(
        self,
        *,
        name: str,
        gpu_prefs: list[str] | None = None,
        min_vcpu: int | None = None,
        min_ram_gb: int | None = None,
        lease_minutes: int | None = None,
        data_center: str | None = None,
        network_volume_id: str | None = "xhyw9g8dbn",
        container_disk_gb: int | None = None,
        image_name: str | None = None,
        wait_for_ssh: bool = True,
        env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        eff_min_vcpu = self.config.default_min_vcpu if min_vcpu is None else int(min_vcpu)
        eff_min_ram = self.config.default_min_ram_gb if min_ram_gb is None else int(min_ram_gb)
        if eff_min_vcpu < 1:
            raise ValueError("min_vcpu must be >= 1.")
        if eff_min_ram < 1:
            raise ValueError("min_ram_gb must be >= 1.")

        eff_lease_minutes = (
            self.config.default_lease_minutes if lease_minutes is None else int(lease_minutes)
        )
        self.leases._validate_lease_minutes(eff_lease_minutes)

        eff_dc = data_center or self.config.default_data_center
        eff_disk = self.config.default_container_disk_gb if container_disk_gb is None else int(container_disk_gb)
        eff_image = image_name or self.config.default_image_name
        eff_prefs = list(gpu_prefs) if gpu_prefs else list(self.config.default_gpu_prefs)
        eff_vol = self.config.default_network_volume_id if network_volume_id is None else network_volume_id

        pub_keys = load_ssh_public_keys(self.config.ssh_pubkey_path)
        merged_env: dict[str, str] = dict(DEFAULT_POD_SECRET_ENV)
        for k, v in (env or {}).items():
            if k == "PUBLIC_KEY":
                continue
            if v is None or str(v) == "":
                merged_env.pop(str(k), None)
            else:
                merged_env[str(k)] = str(v)
        env_list: list[dict[str, str]] = [
            {"key": k, "value": v} for k, v in merged_env.items()
        ]
        env_list.append({"key": "PUBLIC_KEY", "value": pub_keys})

        attempts: list[dict[str, str]] = []
        deployed_pod: dict[str, Any] | None = None
        for gpu_id in eff_prefs:
            deploy_input: dict[str, Any] = {
                "cloudType": self.config.default_cloud_type,
                "gpuCount": 1,
                "gpuTypeId": gpu_id,
                "minVcpuCount": eff_min_vcpu,
                "minMemoryInGb": eff_min_ram,
                "dataCenterId": eff_dc,
                "containerDiskInGb": eff_disk,
                "name": name,
                "imageName": eff_image,
                "volumeMountPath": "/workspace",
                "ports": self.config.default_ports,
                "startSsh": True,
                "env": env_list,
            }
            if eff_vol:
                deploy_input["networkVolumeId"] = eff_vol
                deploy_input["volumeInGb"] = 0
            else:
                deploy_input["volumeInGb"] = 20

            try:
                pod = await self.client.deploy_on_demand(deploy_input)
            except Exception as exc:
                attempts.append({"gpu_id": gpu_id, "error": str(exc)})
                continue

            vcpu = pod.get("vcpuCount")
            if vcpu is not None and int(vcpu) < eff_min_vcpu:
                bad_id = str(pod.get("id"))
                try:
                    await self.client.terminate_pod(bad_id)
                except Exception:
                    logger.warning("Failed terminating under-vCPU pod %s", bad_id, exc_info=True)
                attempts.append(
                    {
                        "gpu_id": gpu_id,
                        "error": f"Pod {bad_id} allocated {vcpu} vCPUs < min_vcpu={eff_min_vcpu}; terminated.",
                    }
                )
                continue

            deployed_pod = pod
            break

        if deployed_pod is None:
            raise RuntimeError(
                f"Unable to provision pod with min_vcpu={eff_min_vcpu} in {eff_dc}. Attempts: {attempts}"
            )

        pod_id = str(deployed_pod["id"])
        ssh_endpoint = extract_ssh_endpoint(deployed_pod)
        async with self._lease_lock:
            rec = self.leases.create_lease(
                pod_id,
                lease_minutes=eff_lease_minutes,
                pod_name=deployed_pod.get("name"),
                ssh_host=ssh_endpoint[0] if ssh_endpoint else None,
                ssh_port=ssh_endpoint[1] if ssh_endpoint else None,
            )

        ssh_ready = False
        if wait_for_ssh:
            deployed_pod, ssh_endpoint, ssh_ready = await self._wait_for_ssh_ready(
                pod_id,
                deployed_pod,
                eff_min_vcpu=eff_min_vcpu,
            )
            if not ssh_ready:
                view = rec.to_view(self.leases.now())
                raise TimeoutError(
                    f"Pod {pod_id} was provisioned and locked until {view['lease_expires_at']} "
                    f"(grace until {view['grace_expires_at']}), but SSH did not become ready within "
                    f"{self.config.ssh_ready_timeout_s:.0f}s."
                )

        if ssh_endpoint is not None:
            async with self._lease_lock:
                self.leases.update_ssh_endpoint(pod_id, ssh_endpoint[0], ssh_endpoint[1])

        view = rec.to_view(self.leases.now())
        machine = deployed_pod.get("machine") or {}
        return {
            "pod_id": pod_id,
            "name": deployed_pod.get("name"),
            "desired_status": deployed_pod.get("desiredStatus"),
            "gpu": machine.get("gpuDisplayName"),
            "data_center": machine.get("dataCenterId") or eff_dc,
            "vcpu_count": deployed_pod.get("vcpuCount"),
            "memory_gb": deployed_pod.get("memoryInGb"),
            "cost_per_hr": deployed_pod.get("costPerHr"),
            "ssh_host": ssh_endpoint[0] if ssh_endpoint else None,
            "ssh_port": ssh_endpoint[1] if ssh_endpoint else None,
            "ssh_ready": ssh_ready,
            "lease_minutes": view["lease_minutes"],
            "lease_expires_at": view["lease_expires_at"],
            "grace_minutes": view["grace_minutes"],
            "grace_expires_at": view["grace_expires_at"],
            "lease_remaining_s": view["lease_remaining_s"],
            "attempts": attempts,
        }

    async def _wait_for_ssh_ready(
        self,
        pod_id: str,
        initial_pod: dict[str, Any],
        *,
        eff_min_vcpu: int,
    ) -> tuple[dict[str, Any], tuple[str, int] | None, bool]:
        deadline = time.monotonic() + self.config.ssh_ready_timeout_s
        latest_pod = initial_pod
        endpoint = extract_ssh_endpoint(latest_pod)
        while time.monotonic() < deadline:
            if endpoint is None:
                fetched = await self.client.get_pod(pod_id)
                if fetched is not None:
                    latest_pod = fetched
                    vcpu = latest_pod.get("vcpuCount")
                    if vcpu is not None and int(vcpu) < eff_min_vcpu:
                        await self.client.terminate_pod(pod_id)
                        async with self._lease_lock:
                            self.leases.remove_lease(pod_id)
                        raise RuntimeError(
                            f"Pod {pod_id} reported vcpuCount={vcpu} < min_vcpu={eff_min_vcpu}; terminated."
                        )
                    endpoint = extract_ssh_endpoint(latest_pod)
            if endpoint is not None:
                host, port = endpoint
                if await self.ssh.probe(host, port, timeout_s=8.0):
                    return latest_pod, endpoint, True
            await self._sleep(self.config.ssh_poll_interval_s)
        return latest_pod, endpoint, False

    async def list_pods(self) -> dict[str, Any]:
        live_pods = await self.client.list_pods()
        now = self.leases.now()
        merged: list[dict[str, Any]] = []
        live_ids: set[str] = set()
        for pod in live_pods:
            pod_id = str(pod.get("id") or "")
            live_ids.add(pod_id)
            machine = pod.get("machine") or {}
            runtime = pod.get("runtime") or {}
            endpoint = extract_ssh_endpoint(pod)
            rec = self.leases.get_lease(pod_id)
            lease_view = rec.to_view(now) if rec is not None else None
            merged.append(
                {
                    "pod_id": pod_id,
                    "name": pod.get("name"),
                    "desired_status": pod.get("desiredStatus"),
                    "gpu": machine.get("gpuDisplayName"),
                    "data_center": machine.get("dataCenterId"),
                    "vcpu_count": pod.get("vcpuCount"),
                    "memory_gb": pod.get("memoryInGb"),
                    "cost_per_hr": pod.get("costPerHr"),
                    "uptime_s": runtime.get("uptimeInSeconds"),
                    "ssh_host": endpoint[0] if endpoint else None,
                    "ssh_port": endpoint[1] if endpoint else None,
                    "managed_lease": lease_view is not None,
                    "lease_remaining_s": lease_view["lease_remaining_s"] if lease_view else None,
                    "in_grace": lease_view["in_grace"] if lease_view else False,
                    "grace_remaining_s": lease_view["grace_remaining_s"] if lease_view else None,
                    "lease_expires_at": lease_view["lease_expires_at"] if lease_view else None,
                    "grace_expires_at": lease_view["grace_expires_at"] if lease_view else None,
                    "grace_notified": lease_view["grace_notified"] if lease_view else False,
                }
            )
        stale_leases = [
            rec.to_view(now)
            for pid, rec in self.leases.leases.items()
            if pid not in live_ids
        ]
        return {
            "count": len(merged),
            "pods": merged,
            "unmatched_local_leases": stale_leases,
        }

    async def list_leases(self) -> dict[str, Any]:
        leases = self.leases.list_leases()
        return {
            "grace_minutes": self.leases.grace_minutes,
            "count": len(leases),
            "leases": leases,
        }

    async def renew_lease(
        self,
        pod_id: str,
        *,
        lease_minutes: int | None = None,
        add_minutes: int | None = None,
    ) -> dict[str, Any]:
        if lease_minutes is None and add_minutes is None:
            lease_minutes = self.config.default_lease_minutes
        async with self._lease_lock:
            rec = self.leases.renew_lease(
                pod_id,
                lease_minutes=lease_minutes,
                add_minutes=add_minutes,
            )
            return rec.to_view(self.leases.now())

    async def attach_lease(self, pod_id: str, *, lease_minutes: int = 20) -> dict[str, Any]:
        pod = await self.client.get_pod(pod_id)
        if pod is None:
            raise ValueError(f"Pod {pod_id!r} was not found on your RunPod account.")
        endpoint = extract_ssh_endpoint(pod)
        async with self._lease_lock:
            rec = self.leases.attach_lease(
                pod_id,
                lease_minutes=lease_minutes,
                pod_name=pod.get("name"),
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

    async def delete_pod(self, pod_id: str) -> dict[str, Any]:
        term_res = await self.client.terminate_pod(pod_id)
        verified = await self._verify_pod_deleted(pod_id)
        if not verified:
            raise RuntimeError(f"Pod {pod_id} is still present after podTerminate.")
        async with self._lease_lock:
            self.leases.remove_lease(pod_id)
        live_pods = await self.client.list_pods()
        return {
            "pod_id": pod_id,
            "terminated": True,
            "already_absent": bool(term_res.get("already_absent")),
            "verified_deleted": verified,
            "active_pod_count": len(live_pods),
            "active_pod_ids": [p.get("id") for p in live_pods],
        }

    async def _resolve_ssh_endpoint(self, pod_id: str) -> tuple[str, int]:
        pod = await self.client.get_pod(pod_id)
        if pod is None:
            raise ValueError(f"Pod {pod_id!r} does not exist.")
        endpoint = extract_ssh_endpoint(pod)
        if endpoint is None:
            raise RuntimeError(
                f"Pod {pod_id!r} has no public SSH port 22 mapping yet "
                f"(desiredStatus={pod.get('desiredStatus')!r})."
            )
        async with self._lease_lock:
            self.leases.update_ssh_endpoint(pod_id, endpoint[0], endpoint[1])
        return endpoint

    async def upload_files(
        self,
        pod_id: str,
        files: list[dict[str, str]],
        *,
        fix_crlf: bool = True,
    ) -> dict[str, Any]:
        if not files:
            raise ValueError("files must be a non-empty list of {local, remote} mappings.")
        host, port = await self._resolve_ssh_endpoint(pod_id)
        uploaded = await self.ssh.upload_files(host, port, files, fix_crlf=fix_crlf)
        return {
            "pod_id": pod_id,
            "ssh_host": host,
            "ssh_port": port,
            "count": len(uploaded),
            "files": uploaded,
        }

    async def download_files(
        self,
        pod_id: str,
        files: list[dict[str, str]],
    ) -> dict[str, Any]:
        if not files:
            raise ValueError("files must be a non-empty list of {remote, local} mappings.")
        host, port = await self._resolve_ssh_endpoint(pod_id)
        downloaded = await self.ssh.download_files(host, port, files)
        return {
            "pod_id": pod_id,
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
    ) -> dict[str, Any]:
        sync_paths = paths if paths is not None else ["."]
        archive_bytes, meta = build_workspace_tar_gz(
            self.config.repo_root,
            sync_paths,
            fix_crlf=fix_crlf,
        )
        host, port = await self._resolve_ssh_endpoint(pod_id)
        res = await self.ssh.upload_archive(host, port, archive_bytes, remote_root)
        if res.exit_code != 0:
            raise RuntimeError(
                f"Workspace archive extraction failed (exit={res.exit_code}): {res.stderr or res.stdout}"
            )
        return {
            "pod_id": pod_id,
            "ssh_host": host,
            "ssh_port": port,
            "remote_root": remote_root,
            "files_synced": meta["files_synced"],
            "raw_bytes": meta["raw_bytes"],
            "archive_bytes": meta["archive_bytes"],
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
    ) -> dict[str, Any]:
        if not command or not command.strip():
            raise ValueError("command must be a non-empty string.")
        host, port = await self._resolve_ssh_endpoint(pod_id)
        res = await self.ssh.exec_command(host, port, command, cwd=cwd, timeout_s=timeout_s)
        out = res.to_dict()
        out["pod_id"] = pod_id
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
        rp_env_prefix = "[ -f /etc/rp_environment ] && . /etc/rp_environment; "

        inner_cmd = f"cd {shlex.quote(cwd)} && {rp_env_prefix}{exports_prefix}{command}"
        log_dir = posixpath.dirname(log_path.replace("\\", "/")) or "."
        log_posix = log_path.replace("\\", "/")
        launch_cmd = (
            f"mkdir -p {shlex.quote(log_dir)} && "
            f"setsid bash -c {shlex.quote(inner_cmd)} > {shlex.quote(log_posix)} 2>&1 < /dev/null & "
            f"pid=$!; echo $pid"
        )

        host, port = await self._resolve_ssh_endpoint(pod_id)
        launch_res = await self.ssh.exec_command(host, port, launch_cmd, cwd=None, timeout_s=20.0)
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
        verify_res = await self.ssh.exec_command(host, port, verify_cmd, cwd=None, timeout_s=20.0)
        alive, ps_text, initial_log = _parse_launch_verify(verify_res.stdout)
        return {
            "pod_id": pod_id,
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
    ) -> dict[str, Any]:
        if tail_lines < 0:
            raise ValueError("tail_lines must be >= 0.")
        host, port = await self._resolve_ssh_endpoint(pod_id)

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
            return {"pod_id": pod_id, "alive": None, "matches": [], "log_tail": None, "gpus": []}

        res = await self.ssh.exec_command(host, port, "\n".join(parts), cwd=None, timeout_s=25.0)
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
            "pod_id": pod_id,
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
