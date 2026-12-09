"""Extensible multi-cloud GPU provider registry (RunPod, Vast.ai, future Clore, ...)."""
from __future__ import annotations

from typing import Any

from tools.gpu_mcp.providers.base import CloudProvider

_ALIASES: dict[str, str] = {
    "runpod": "runpod",
    "runpod.io": "runpod",
    "vast": "vast",
    "vast.ai": "vast",
    "vastai": "vast",
    "clore": "clore",
    "clore.ai": "clore",
}


def canonical_provider_name(name: str) -> str:
    cleaned = name.strip().lower()
    return _ALIASES.get(cleaned, cleaned)


class ProviderRegistry:
    """Registry managing CloudProvider backends with alias normalization and dynamic lookup."""

    def __init__(self, *, default_provider: str = "runpod") -> None:
        self._providers: dict[str, CloudProvider] = {}
        self.default_provider = canonical_provider_name(default_provider)

    def register(self, provider: CloudProvider) -> None:
        self._providers[canonical_provider_name(provider.name)] = provider

    def names(self) -> list[str]:
        return list(self._providers.keys())

    def all(self) -> list[CloudProvider]:
        return list(self._providers.values())

    def configured(self) -> list[CloudProvider]:
        return [p for p in self._providers.values() if p.is_configured()]

    def parse_pod_ref(self, pod_id: str, provider: str | None = None) -> tuple[str | None, str]:
        """Parse optional '<provider>:<pod_id>' prefix against registered providers."""
        raw = str(pod_id).strip()
        if provider is not None:
            return canonical_provider_name(provider), raw
        if ":" in raw:
            prefix, rest = raw.split(":", 1)
            canon = canonical_provider_name(prefix)
            if canon in self._providers and rest:
                return canon, rest
        return None, raw

    def get(self, name: str | None = None) -> CloudProvider:
        target = canonical_provider_name(name) if name else self.default_provider
        provider = self._providers.get(target)
        if provider is None:
            available = ", ".join(self._providers.keys()) or "(none)"
            raise ValueError(
                f"Unknown GPU provider {name!r}. Registered providers: {available}."
            )
        return provider

    def list_info(self) -> list[dict[str, Any]]:
        return [
            {
                "name": p.name,
                "display_name": p.display_name,
                "configured": p.is_configured(),
                "public_offer_search": p.public_offer_search,
                "is_default": p.name == self.default_provider,
            }
            for p in self._providers.values()
        ]
