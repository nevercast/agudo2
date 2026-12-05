"""Local RunPod Pod Management MCP Server entry point and tool definitions."""
from __future__ import annotations

import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure repo root is importable even when executed as `python tools/runpod_mcp/server.py`.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import anyio
import mcp_types as types
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from tools.runpod_mcp.config import RunPodConfig, load_api_key
from tools.runpod_mcp.graphql import RunPodAPIError, RunPodClient
from tools.runpod_mcp.leases import LeaseStore
from tools.runpod_mcp.service import RunPodService, SessionNotifier
from tools.runpod_mcp.ssh import ParamikoSSHTransport, SSHError


def _configure_stderr_logging() -> None:
    root = logging.getLogger("runpod_mcp")
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        root.addHandler(handler)
    root.setLevel(logging.INFO)
    root.propagate = False


@dataclass(slots=True)
class AppState:
    """Lifespan state exposed to tools."""

    service: RunPodService


class UploadFileSpec(BaseModel):
    """Mapping from a local file path to a remote file path on the pod."""

    local: str = Field(description="Local Windows/POSIX file path to upload.")
    remote: str = Field(description="Remote destination path on the pod.")


class DownloadFileSpec(BaseModel):
    """Mapping from a remote file path on the pod to a local file path."""

    remote: str = Field(description="Remote file path on the pod.")
    local: str = Field(description="Local destination file path.")


class _SessionRegistryMiddleware:
    """Captures active MCP ServerSessions for background reaper notifications."""

    def __init__(self, notifier: SessionNotifier) -> None:
        self._notifier = notifier

    async def __call__(
        self,
        ctx: ServerRequestContext[Any, Any],
        call_next: CallNext,
    ) -> HandlerResult:
        self._notifier.register_session(ctx.session)
        return await call_next(ctx)


def create_default_service(config: RunPodConfig | None = None) -> RunPodService:
    """Construct the production RunPodService backed by GraphQL and Paramiko SSH."""
    cfg = config or RunPodConfig.from_env()
    notifier = SessionNotifier()
    client = RunPodClient(
        graphql_url=cfg.graphql_url,
        api_key_provider=lambda: load_api_key(cfg.runpod_config_path),
    )
    leases = LeaseStore(
        cfg.state_path,  # type: ignore[arg-type]
        default_grace_minutes=cfg.default_grace_minutes,
        default_lease_minutes=cfg.default_lease_minutes,
        max_lease_minutes=cfg.max_lease_minutes,
    )
    ssh = ParamikoSSHTransport(explicit_key_path=cfg.ssh_key_path)
    return RunPodService(
        config=cfg,
        client=client,
        leases=leases,
        ssh=ssh,
        notifier=notifier,
    )


def _translate_errors(exc: Exception) -> ToolError:
    return ToolError(str(exc))


def build_mcp_server(
    *,
    service: RunPodService | None = None,
    config: RunPodConfig | None = None,
) -> tuple[MCPServer[AppState], RunPodService]:
    """Build the configured MCPServer and its RunPodService (reusable in unit tests)."""
    svc = service or create_default_service(config)

    @asynccontextmanager
    async def lifespan(_: MCPServer[AppState]) -> AsyncIterator[AppState]:
        async with anyio.create_task_group() as tg:
            tg.start_soon(svc.run_reaper_loop)
            try:
                yield AppState(service=svc)
            finally:
                tg.cancel_scope.cancel()

    mcp = MCPServer(
        name="agudo2-runpod",
        title="agudo2 RunPod Pod Manager",
        description=(
            "Provision, lease-manage, sync, run commands/jobs on, and tear down "
            "RunPod GPU pods over GraphQL and Paramiko SSH/SFTP."
        ),
        instructions=(
            "Every managed pod runs under an explicit timed lease with a grace period "
            "auto-reaper. Provision pods with `provision_pod(name, lease_minutes=...)`, "
            "renew before expiry with `renew_lease`, and delete promptly with `delete_pod`."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    mcp.middleware.append(_SessionRegistryMiddleware(svc.notifier))

    async def _handle_set_logging_level(
        ctx: ServerRequestContext[AppState, Any],
        params: types.SetLevelRequestParams,
    ) -> types.EmptyResult:
        ctx.session._connection.state["client_log_level"] = params.level  # noqa: SLF001
        return types.EmptyResult()

    mcp._lowlevel_server.add_request_handler(  # noqa: SLF001
        "logging/setLevel",
        types.SetLevelRequestParams,
        _handle_set_logging_level,
    )

    _ro = types.ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=True)
    _rw = types.ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=True)
    _del = types.ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=True)

    @mcp.tool(annotations=_ro)
    async def account_status(ctx: Context) -> dict[str, Any]:
        """Get RunPod account balance, currentSpendPerHr, active pod count, and active leases."""
        svc.notifier.register_session(ctx.request_context.session)
        try:
            return await svc.account_status()
        except (RunPodAPIError, SSHError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_ro)
    async def find_gpus(
        min_vcpu: int = 16,
        data_center: str = "EU-RO-1",
        secure_cloud: bool = True,
        include_out_of_stock: bool = False,
    ) -> dict[str, Any]:
        """Query live RunPod GPU catalog, pricing, and stock filtered by minVcpuCount."""
        try:
            return await svc.find_gpus(
                min_vcpu=min_vcpu,
                data_center=data_center,
                secure_cloud=secure_cloud,
                include_out_of_stock=include_out_of_stock,
            )
        except (RunPodAPIError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def provision_pod(
        ctx: Context,
        name: str,
        gpu_prefs: list[str] | None = None,
        min_vcpu: int = 16,
        min_ram_gb: int = 40,
        lease_minutes: int = 20,
        data_center: str = "EU-RO-1",
        network_volume_id: str | None = "xhyw9g8dbn",
        container_disk_gb: int = 30,
        image_name: str | None = None,
        wait_for_ssh: bool = True,
        env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Deploy an on-demand GPU pod across gpu_prefs, enforce min_vcpu, wait for SSH, and start a timed lease."""
        svc.notifier.register_session(ctx.request_context.session)
        try:
            return await svc.provision_pod(
                name=name,
                gpu_prefs=gpu_prefs,
                min_vcpu=min_vcpu,
                min_ram_gb=min_ram_gb,
                lease_minutes=lease_minutes,
                data_center=data_center,
                network_volume_id=network_volume_id,
                container_disk_gb=container_disk_gb,
                image_name=image_name,
                wait_for_ssh=wait_for_ssh,
                env=env,
            )
        except (RunPodAPIError, SSHError, ValueError, TimeoutError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_ro)
    async def list_pods(ctx: Context) -> dict[str, Any]:
        """List live RunPod pods merged with local lease countdowns and grace status."""
        svc.notifier.register_session(ctx.request_context.session)
        try:
            return await svc.list_pods()
        except (RunPodAPIError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_ro)
    async def list_leases() -> dict[str, Any]:
        """List all persisted pod leases with remaining lock time and grace countdowns."""
        try:
            return await svc.list_leases()
        except (ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def renew_lease(
        ctx: Context,
        pod_id: str,
        lease_minutes: int | None = None,
        add_minutes: int | None = None,
    ) -> dict[str, Any]:
        """Extend an active pod lease (either reset to now+lease_minutes or add_minutes) and clear grace state."""
        svc.notifier.register_session(ctx.request_context.session)
        try:
            return await svc.renew_lease(
                pod_id,
                lease_minutes=lease_minutes,
                add_minutes=add_minutes,
            )
        except (KeyError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def attach_lease(ctx: Context, pod_id: str, lease_minutes: int = 20) -> dict[str, Any]:
        """Attach an explicit timed lease to a pre-existing RunPod pod on the account."""
        svc.notifier.register_session(ctx.request_context.session)
        try:
            return await svc.attach_lease(pod_id, lease_minutes=lease_minutes)
        except (RunPodAPIError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def set_grace_minutes(grace_minutes: int) -> dict[str, Any]:
        """Update the global grace period (minutes) before expired leases auto-terminate."""
        try:
            return await svc.set_grace_minutes(grace_minutes)
        except (ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_del)
    async def delete_pod(ctx: Context, pod_id: str) -> dict[str, Any]:
        """Terminate a pod via RunPod podTerminate, remove its lease, and verify active pod count."""
        svc.notifier.register_session(ctx.request_context.session)
        try:
            return await svc.delete_pod(pod_id)
        except (RunPodAPIError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def upload_files(
        pod_id: str,
        files: list[UploadFileSpec],
        fix_crlf: bool = True,
    ) -> dict[str, Any]:
        """Upload files via SFTP (overwriting cleanly) with safe CRLF->LF normalization for text/scripts."""
        try:
            items = [{"local": f.local, "remote": f.remote} for f in files]
            return await svc.upload_files(pod_id, items, fix_crlf=fix_crlf)
        except (RunPodAPIError, SSHError, FileNotFoundError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def download_files(
        pod_id: str,
        files: list[DownloadFileSpec],
    ) -> dict[str, Any]:
        """Download files from the pod via SFTP, creating local parent directories automatically."""
        try:
            items = [{"remote": f.remote, "local": f.local} for f in files]
            return await svc.download_files(pod_id, items)
        except (RunPodAPIError, SSHError, FileNotFoundError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def sync_workspace(
        pod_id: str,
        paths: list[str] | None = None,
        remote_root: str = "/workspace/agudo2",
        fix_crlf: bool = True,
    ) -> dict[str, Any]:
        """Sync repo files/dirs (excluding .git, .venv, runs, __pycache__, node_modules) via SFTP tar.gz."""
        try:
            return await svc.sync_workspace(
                pod_id,
                paths=paths,
                remote_root=remote_root,
                fix_crlf=fix_crlf,
            )
        except (RunPodAPIError, SSHError, FileNotFoundError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def run_remote(
        pod_id: str,
        command: str,
        cwd: str | None = "/workspace/agudo2",
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        """Run a synchronous command on the pod over Paramiko SSH returning exit_code, stdout, stderr."""
        try:
            return await svc.run_remote(pod_id, command, cwd=cwd, timeout_s=timeout_s)
        except (RunPodAPIError, SSHError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def launch_job(
        pod_id: str,
        command: str,
        log_path: str,
        cwd: str = "/workspace/agudo2",
        env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Launch a detached setsid background job, wait 3s to confirm PID liveness, and return initial log."""
        try:
            return await svc.launch_job(pod_id, command, log_path, cwd=cwd, env=env)
        except (RunPodAPIError, SSHError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_ro)
    async def job_status(
        pod_id: str,
        pid: int | None = None,
        process_pattern: str | None = None,
        log_path: str | None = None,
        tail_lines: int = 40,
        include_gpu: bool = True,
    ) -> dict[str, Any]:
        """Check process liveness (by PID or safe pattern), log tail, and nvidia-smi GPU telemetry."""
        try:
            return await svc.job_status(
                pod_id,
                pid=pid,
                process_pattern=process_pattern,
                log_path=log_path,
                tail_lines=tail_lines,
                include_gpu=include_gpu,
            )
        except (RunPodAPIError, SSHError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    return mcp, svc


def main() -> None:
    _configure_stderr_logging()
    mcp, _ = build_mcp_server()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
