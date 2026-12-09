"""Multi-cloud GPU provider plugins (RunPod, Vast.ai, and extensible ProviderRegistry)."""
from __future__ import annotations

from tools.gpu_mcp.providers.base import (
    CloudProvider,
    GPUInstance,
    GPUOffer,
    HTTPTransport,
    ProviderAccountStatus,
    ProviderAPIError,
    ProvisionRequest,
    ProvisionResult,
)
from tools.gpu_mcp.providers.http import HttpxTransport
from tools.gpu_mcp.providers.registry import ProviderRegistry, canonical_provider_name
from tools.gpu_mcp.providers.runpod import (
    RunPodClient,
    RunPodProvider,
    extract_runpod_ssh_endpoint,
    normalize_runpod_gpu_id,
)
from tools.gpu_mcp.providers.vast import (
    VastClient,
    VastProvider,
    extract_vast_ssh_endpoint,
    normalize_vast_gpu_name,
)

__all__ = [
    "CloudProvider",
    "GPUInstance",
    "GPUOffer",
    "HTTPTransport",
    "HttpxTransport",
    "ProviderAccountStatus",
    "ProviderAPIError",
    "ProviderRegistry",
    "ProvisionRequest",
    "ProvisionResult",
    "RunPodClient",
    "RunPodProvider",
    "VastClient",
    "VastProvider",
    "canonical_provider_name",
    "extract_runpod_ssh_endpoint",
    "extract_vast_ssh_endpoint",
    "normalize_runpod_gpu_id",
    "normalize_vast_gpu_name",
]
