"""Local Multi-Provider Timed-Lease GPU MCP Server (RunPod, Vast.ai, extensible)."""
from __future__ import annotations

import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure repo root is importable even when executed as `python tools/gpu_mcp/server.py`.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import anyio
import mcp_types as types
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from tools.gpu_mcp.config import GPUConfig, load_runpod_api_key, load_vast_api_key
from tools.gpu_mcp.leases import LeaseStore
from tools.gpu_mcp.providers import (
    ProviderAPIError,
    ProviderRegistry,
    RunPodClient,
    RunPodProvider,
    VastClient,
    VastProvider,
)
from tools.gpu_mcp.service import GPUService, SessionNotifier
from tools.gpu_mcp.ssh import ParamikoSSHTransport, SSHError


def _configure_stderr_logging() -> None:
    root = logging.getLogger("gpu_mcp")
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

    service: GPUService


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


def create_default_service(config: GPUConfig | None = None) -> GPUService:
    """Construct the multi-provider GPUService (RunPod + Vast.ai + Paramiko SSH)."""
    cfg = config or GPUConfig.from_env()
    notifier = SessionNotifier()

    registry = ProviderRegistry(default_provider=cfg.default_provider)
    registry.register(
        RunPodProvider(
            config=cfg,
            client=RunPodClient(
                graphql_url=cfg.runpod_graphql_url,
                api_key_provider=lambda: load_runpod_api_key(cfg.runpod_config_path),
            ),
        )
    )
    registry.register(
        VastProvider(
            config=cfg,
            client=VastClient(
                base_url=cfg.vast_api_url,
                api_key_provider=lambda: load_vast_api_key(cfg.vast_api_key_path),
            ),
        )
    )

    leases = LeaseStore(
        cfg.state_path,  # type: ignore[arg-type]
        default_grace_minutes=cfg.default_grace_minutes,
        default_lease_minutes=cfg.default_lease_minutes,
        max_lease_minutes=cfg.max_lease_minutes,
        warning_minutes=cfg.warning_minutes,
    )
    ssh = ParamikoSSHTransport(explicit_key_path=cfg.ssh_key_path)
    return GPUService(
        config=cfg,
        providers=registry,
        leases=leases,
        ssh=ssh,
        notifier=notifier,
    )


def _translate_errors(exc: Exception) -> ToolError:
    return ToolError(str(exc))


def build_mcp_server(
    *,
    service: GPUService | None = None,
    config: GPUConfig | None = None,
) -> tuple[MCPServer[AppState], GPUService]:
    """Build the multi-provider MCPServer and its GPUService."""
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
        name="agudo2-gpu",
        title="agudo2 Multi-Provider Timed-Lease GPU Manager",
        description=(
            "Provision, timed-lease manage, sync, run commands/jobs on, and tear down "
            "GPU instances across RunPod, Vast.ai, and additional registered cloud providers "
            "via native APIs and Paramiko SSH/SFTP."
        ),
        instructions=(
            "Multi-provider timed-lease GPU manager supporting 'runpod', 'vast' (Vast.ai), "
            "and 'all' for cross-provider offer comparison. Every provisioned pod is locked "
            "with an explicit lease, advance expiry notifications at 15/10/5 minutes remaining, "
            "and a grace-period auto-reaper. Use `list_providers`, "
            "`find_gpus(provider='all'|'vast'|'runpod')`, `provision_pod(name, provider=..., "
            "lease_minutes=...)`, `renew_lease`, and `delete_pod`."
        ),
        version="2.0.0",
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
    async def list_providers() -> dict[str, Any]:
        """List registered GPU providers (runpod, vast, ...), credential status, and default provider."""
        return svc.list_providers()

    @mcp.tool(annotations=_ro)
    async def account_status(ctx: Context, provider: str | None = None) -> dict[str, Any]:
        """Get balances, active spend/hr, active pod counts, and active leases across providers."""
        svc.notifier.register_session(ctx.request_context.session)
        try:
            return await svc.account_status(provider=provider)
        except (ProviderAPIError, SSHError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_ro)
    async def find_gpus(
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
        """Search live GPU pricing and availability on 'all' (cheapest-first), 'vast', or 'runpod'."""
        try:
            return await svc.find_gpus(
                provider=provider,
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
        except (ProviderAPIError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def provision_pod(
        ctx: Context,
        name: str,
        provider: str | None = None,
        gpu_prefs: list[str] | None = None,
        min_vcpu: int = 16,
        min_ram_gb: int = 40,
        lease_minutes: int = 20,
        region: str | None = None,
        network_volume_id: str | None = None,
        disk_gb: int = 30,
        image_name: str | None = None,
        wait_for_ssh: bool = True,
        env: dict[str, str] | None = None,
        offer_id: str | None = None,
        max_price_hr: float | None = None,
        min_reliability: float | None = None,
        verified_only: bool | None = None,
        bid_price_hr: float | None = None,
    ) -> dict[str, Any]:
        """Deploy a GPU instance on 'runpod' or 'vast', enforce min_vcpu, wait for SSH, and start a timed lease."""
        svc.notifier.register_session(ctx.request_context.session)
        try:
            return await svc.provision_pod(
                name=name,
                provider=provider,
                gpu_prefs=gpu_prefs,
                min_vcpu=min_vcpu,
                min_ram_gb=min_ram_gb,
                lease_minutes=lease_minutes,
                region=region,
                network_volume_id=network_volume_id,
                disk_gb=disk_gb,
                image_name=image_name,
                wait_for_ssh=wait_for_ssh,
                env=env,
                offer_id=offer_id,
                max_price_hr=max_price_hr,
                min_reliability=min_reliability,
                verified_only=verified_only,
                bid_price_hr=bid_price_hr,
            )
        except (ProviderAPIError, SSHError, ValueError, TimeoutError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_ro)
    async def list_pods(ctx: Context, provider: str | None = None) -> dict[str, Any]:
        """List live GPU pods across configured providers (or a single provider) merged with local leases."""
        svc.notifier.register_session(ctx.request_context.session)
        try:
            return await svc.list_pods(provider=provider)
        except (ProviderAPIError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_ro)
    async def list_leases(provider: str | None = None) -> dict[str, Any]:
        """List persisted pod leases across providers with remaining lock and grace countdowns."""
        try:
            return await svc.list_leases(provider=provider)
        except (ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def renew_lease(
        ctx: Context,
        pod_id: str,
        provider: str | None = None,
        lease_minutes: int | None = None,
        add_minutes: int | None = None,
    ) -> dict[str, Any]:
        """Extend an active pod lease (reset to now+lease_minutes or add_minutes) and clear grace state."""
        svc.notifier.register_session(ctx.request_context.session)
        try:
            return await svc.renew_lease(
                pod_id,
                provider=provider,
                lease_minutes=lease_minutes,
                add_minutes=add_minutes,
            )
        except (KeyError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def attach_lease(
        ctx: Context,
        pod_id: str,
        lease_minutes: int = 20,
        provider: str | None = None,
    ) -> dict[str, Any]:
        """Attach an explicit timed lease to a pre-existing GPU instance on any configured provider."""
        svc.notifier.register_session(ctx.request_context.session)
        try:
            return await svc.attach_lease(pod_id, lease_minutes=lease_minutes, provider=provider)
        except (ProviderAPIError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def set_grace_minutes(grace_minutes: int) -> dict[str, Any]:
        """Update the global grace period (minutes) before expired leases auto-terminate."""
        try:
            return await svc.set_grace_minutes(grace_minutes)
        except (ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_del)
    async def delete_pod(
        ctx: Context,
        pod_id: str,
        provider: str | None = None,
    ) -> dict[str, Any]:
        """Terminate a pod on its owning provider, remove its lease, and verify active pod count."""
        svc.notifier.register_session(ctx.request_context.session)
        try:
            return await svc.delete_pod(pod_id, provider=provider)
        except (ProviderAPIError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def upload_files(
        pod_id: str,
        files: list[UploadFileSpec],
        fix_crlf: bool = True,
        provider: str | None = None,
    ) -> dict[str, Any]:
        """Upload files via SFTP (overwriting cleanly) with safe CRLF->LF normalization for text/scripts."""
        try:
            items = [{"local": f.local, "remote": f.remote} for f in files]
            return await svc.upload_files(pod_id, items, fix_crlf=fix_crlf, provider=provider)
        except (ProviderAPIError, SSHError, FileNotFoundError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def download_files(
        pod_id: str,
        files: list[DownloadFileSpec],
        provider: str | None = None,
    ) -> dict[str, Any]:
        """Download files from the pod via SFTP, creating local parent directories automatically."""
        try:
            items = [{"remote": f.remote, "local": f.local} for f in files]
            return await svc.download_files(pod_id, items, provider=provider)
        except (ProviderAPIError, SSHError, FileNotFoundError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def sync_workspace(
        pod_id: str,
        paths: list[str] | None = None,
        remote_root: str = "/workspace/agudo2",
        fix_crlf: bool = True,
        exclude: list[str] | None = None,
        use_gitignore: bool = True,
        provider: str | None = None,
    ) -> dict[str, Any]:
        """Sync repo files/dirs via SFTP tar.gz, honoring .gitignore/.gpuignore, build-artifact defaults, and custom exclude globs."""
        try:
            return await svc.sync_workspace(
                pod_id,
                paths=paths,
                remote_root=remote_root,
                fix_crlf=fix_crlf,
                exclude=exclude,
                use_gitignore=use_gitignore,
                provider=provider,
            )
        except (ProviderAPIError, SSHError, FileNotFoundError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def run_remote(
        pod_id: str,
        command: str,
        cwd: str | None = "/workspace/agudo2",
        timeout_s: float = 60.0,
        provider: str | None = None,
    ) -> dict[str, Any]:
        """Run a synchronous command on the pod over Paramiko SSH returning exit_code, stdout, stderr."""
        try:
            return await svc.run_remote(
                pod_id,
                command,
                cwd=cwd,
                timeout_s=timeout_s,
                provider=provider,
            )
        except (ProviderAPIError, SSHError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_rw)
    async def launch_job(
        pod_id: str,
        command: str,
        log_path: str,
        cwd: str = "/workspace/agudo2",
        env: dict[str, str] | None = None,
        provider: str | None = None,
    ) -> dict[str, Any]:
        """Launch a detached setsid background job, wait 3s to confirm PID liveness, and return initial log."""
        try:
            return await svc.launch_job(
                pod_id,
                command,
                log_path,
                cwd=cwd,
                env=env,
                provider=provider,
            )
        except (ProviderAPIError, SSHError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    @mcp.tool(annotations=_ro)
    async def job_status(
        pod_id: str,
        pid: int | None = None,
        process_pattern: str | None = None,
        log_path: str | None = None,
        tail_lines: int = 40,
        include_gpu: bool = True,
        provider: str | None = None,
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
                provider=provider,
            )
        except (ProviderAPIError, SSHError, ValueError, RuntimeError) as exc:
            raise _translate_errors(exc) from exc

    return mcp, svc


def main() -> None:
    _configure_stderr_logging()
    mcp, _ = build_mcp_server()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
