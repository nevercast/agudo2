"""Provider-agnostic contracts and normalized models for multi-cloud GPU management."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class ProviderAPIError(RuntimeError):
    """Structured error raised by any cloud GPU provider adapter."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        code: str | None = None,
        status_code: int | None = None,
        errors: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.code = code
        self.status_code = status_code
        self.errors = errors or []


@dataclass(slots=True)
class ProviderAccountStatus:
    """Normalized billing & account status for one GPU provider."""

    provider: str
    configured: bool
    account_id: str | None = None
    balance: float | None = None
    current_spend_per_hr: float | None = None
    active_pod_count: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "configured": self.configured,
            "account_id": self.account_id,
            "balance": self.balance,
            "current_spend_per_hr": self.current_spend_per_hr,
            "active_pod_count": self.active_pod_count,
            "error": self.error,
        }


@dataclass(slots=True)
class GPUOffer:
    """Normalized GPU rental offer or catalog entry across providers."""

    provider: str
    gpu_id: str
    display_name: str
    offer_id: str | None = None
    gpu_count: int = 1
    vram_gb: float | None = None
    vcpu_count: float | None = None
    ram_gb: float | None = None
    disk_gb: float | None = None
    price_hr: float | None = None
    min_bid_hr: float | None = None
    stock_status: str | None = None
    in_stock: bool = True
    region: str | None = None
    min_vcpu: int | None = None
    verified: bool | None = None
    reliability: float | None = None
    cuda_max: float | None = None
    inet_down_mbps: float | None = None
    inet_up_mbps: float | None = None
    direct_port_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "provider": self.provider,
            "gpu_id": self.gpu_id,
            "display_name": self.display_name,
            "gpu_count": self.gpu_count,
            "vram_gb": self.vram_gb,
            "price_hr": self.price_hr,
            "min_bid_hr": self.min_bid_hr,
            "stock_status": self.stock_status,
            "in_stock": self.in_stock,
            "region": self.region,
            "verified": self.verified,
        }
        if self.offer_id is not None:
            out["offer_id"] = self.offer_id
        if self.vcpu_count is not None:
            out["vcpu_count"] = self.vcpu_count
        if self.ram_gb is not None:
            out["ram_gb"] = self.ram_gb
        if self.disk_gb is not None:
            out["disk_gb"] = self.disk_gb
        if self.reliability is not None:
            out["reliability"] = self.reliability
        if self.cuda_max is not None:
            out["cuda_max"] = self.cuda_max
        if self.inet_down_mbps is not None:
            out["inet_down_mbps"] = self.inet_down_mbps
        if self.inet_up_mbps is not None:
            out["inet_up_mbps"] = self.inet_up_mbps
        if self.direct_port_count is not None:
            out["direct_port_count"] = self.direct_port_count
        return out


@dataclass(slots=True)
class GPUInstance:
    """Normalized running/provisioning pod or instance across cloud providers."""

    provider: str
    pod_id: str
    name: str | None = None
    status: str | None = None
    gpu: str | None = None
    region: str | None = None
    vcpu_count: float | None = None
    memory_gb: float | None = None
    cost_per_hr: float | None = None
    uptime_s: float | None = None
    ssh_host: str | None = None
    ssh_port: int | None = None
    ssh_user: str = "root"

    def ssh_endpoint(self) -> tuple[str, int, str] | None:
        if self.ssh_host and self.ssh_port:
            return self.ssh_host, int(self.ssh_port), self.ssh_user
        return None


@dataclass(slots=True)
class ProvisionRequest:
    """Normalized GPU provisioning request dispatched to a CloudProvider."""

    name: str
    gpu_prefs: list[str]
    min_vcpu: int
    min_ram_gb: int
    region: str | None
    network_volume_id: str | None
    disk_gb: int
    image_name: str | None
    env: dict[str, str]
    ssh_public_keys: str
    offer_id: str | None = None
    max_price_hr: float | None = None
    min_reliability: float = 0.95
    verified_only: bool = True
    bid_price_hr: float | None = None


@dataclass(slots=True)
class ProvisionResult:
    """Outcome returned by a CloudProvider after creating an instance."""

    instance: GPUInstance
    attempts: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class HTTPTransport(Protocol):
    """Injectable async JSON HTTP transport used by provider clients."""

    async def request_json(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any] | None,
        timeout_s: float,
    ) -> tuple[int, Any]: ...


class CloudProvider(Protocol):
    """Plugin interface implemented by every GPU cloud provider (RunPod, Vast, Clore, ...)."""

    name: str
    display_name: str
    public_offer_search: bool

    def is_configured(self) -> bool: ...

    def matches_pod_id_hint(self, pod_id: str) -> bool: ...

    async def account_status(self) -> ProviderAccountStatus: ...

    async def find_gpus(
        self,
        *,
        min_vcpu: int = 16,
        min_ram_gb: int = 40,
        region: str | None = None,
        gpu_prefs: list[str] | None = None,
        max_price_hr: float | None = None,
        min_reliability: float = 0.95,
        verified_only: bool = True,
        include_out_of_stock: bool = False,
        limit: int = 25,
    ) -> list[GPUOffer]: ...

    async def list_pods(self) -> list[GPUInstance]: ...

    async def get_pod(self, pod_id: str) -> GPUInstance | None: ...

    async def provision_pod(self, req: ProvisionRequest) -> ProvisionResult: ...

    async def terminate_pod(self, pod_id: str) -> dict[str, Any]: ...
