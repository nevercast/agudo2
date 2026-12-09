"""Vast.ai REST API v0 client and CloudProvider implementation."""
from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

from tools.gpu_mcp.config import GPUConfig, has_vast_api_key, redact_secret
from tools.gpu_mcp.providers.base import (
    GPUInstance,
    GPUOffer,
    HTTPTransport,
    ProviderAccountStatus,
    ProviderAPIError,
    ProvisionRequest,
    ProvisionResult,
)
from tools.gpu_mcp.providers.http import HttpxTransport

logger = logging.getLogger("gpu_mcp.providers.vast")

_VAST_GPU_ALIASES: dict[str, str] = {
    "nvidia geforce rtx 4090": "RTX 4090",
    "rtx 4090": "RTX 4090",
    "nvidia geforce rtx 5090": "RTX 5090",
    "rtx 5090": "RTX 5090",
    "nvidia geforce rtx 5080": "RTX 5080",
    "nvidia geforce rtx 4080 super": "RTX 4080S",
    "nvidia geforce rtx 4080": "RTX 4080",
    "nvidia geforce rtx 3090": "RTX 3090",
    "nvidia rtx pro 4000 blackwell": "RTX PRO 4000",
    "rtx pro 4000": "RTX PRO 4000",
    "nvidia rtx pro 4500 blackwell": "RTX PRO 4500",
    "rtx pro 4500": "RTX PRO 4500",
    "nvidia rtx pro 5000 blackwell": "RTX PRO 5000",
    "nvidia rtx pro 6000 blackwell server edition": "RTX PRO 6000 S",
    "nvidia rtx pro 6000 blackwell workstation edition": "RTX PRO 6000 WS",
    "nvidia rtx 6000 ada generation": "RTX 6000Ada",
    "nvidia rtx 4000 ada generation": "RTX 4000Ada",
    "nvidia a100 80gb pcie": "A100 PCIE",
    "nvidia a100-sxm4-80gb": "A100 SXM4",
    "nvidia h100 80gb hbm3": "H100 SXM",
    "nvidia h100 pcie": "H100 PCIE",
    "nvidia h200": "H200",
    "nvidia l40s": "L40S",
    "nvidia l40": "L40",
    "nvidia l4": "L4",
    "nvidia a40": "A40",
}

_EU_COUNTRY_CODES: frozenset[str] = frozenset(
    {
        "AT", "BE", "BG", "CH", "CY", "CZ", "DE", "DK", "EE", "ES", "FI", "FR",
        "GB", "GR", "HR", "HU", "IE", "IS", "IT", "LT", "LU", "LV", "MT", "NL",
        "NO", "PL", "PT", "RO", "SE", "SI", "SK", "UK",
    }
)


def normalize_vast_gpu_name(name: str) -> str:
    """Translate canonical or RunPod GPU names to Vast.ai's `gpu_name` identifier."""
    cleaned = " ".join(name.strip().split())
    lower = cleaned.lower()
    if lower in _VAST_GPU_ALIASES:
        return _VAST_GPU_ALIASES[lower]
    stripped = re.sub(r"^nvidia\s+(?:geforce\s+)?", "", cleaned, flags=re.IGNORECASE)
    stripped = re.sub(r"\s+(?:blackwell|generation)$", "", stripped, flags=re.IGNORECASE)
    return stripped.strip() or cleaned


def _matches_region(geolocation: str | None, region_filter: str | None) -> bool:
    if not region_filter or not region_filter.strip():
        return True
    geo = (geolocation or "").strip()
    if not geo:
        return False
    rf = region_filter.strip()
    if rf.upper() == "EU":
        parts = [p.strip().upper() for p in geo.split(",")]
        return any(p in _EU_COUNTRY_CODES for p in parts)
    return rf.lower() in geo.lower()


def extract_vast_ssh_endpoint(inst: dict[str, Any]) -> tuple[str, int] | None:
    """Extract (host, port) from a Vast.ai instance, preferring direct public 22/tcp mapping."""
    public_ip = inst.get("public_ipaddr")
    ports = inst.get("ports")
    if public_ip and isinstance(ports, dict):
        mappings = ports.get("22/tcp")
        if isinstance(mappings, list):
            for entry in mappings:
                if isinstance(entry, dict) and entry.get("HostPort"):
                    try:
                        return str(public_ip).strip(), int(entry["HostPort"])
                    except (TypeError, ValueError):
                        continue

    ssh_host = inst.get("ssh_host")
    ssh_port = inst.get("ssh_port")
    if ssh_host and ssh_port:
        try:
            return str(ssh_host).strip(), int(ssh_port)
        except (TypeError, ValueError):
            return None
    return None


def _to_instance(inst: dict[str, Any]) -> GPUInstance:
    endpoint = extract_vast_ssh_endpoint(inst)
    vcpu = inst.get("cpu_cores_effective")
    if vcpu is None:
        vcpu = inst.get("cpu_cores")
    ram_mb = inst.get("cpu_ram")
    cost = inst.get("dph_total")
    if cost is None:
        cost = inst.get("dph_base")
    status = inst.get("actual_status") or inst.get("cur_state") or inst.get("intended_status")
    uptime = inst.get("uptime")

    return GPUInstance(
        provider="vast",
        pod_id=str(inst.get("id") or ""),
        name=inst.get("label") or None,
        status=str(status) if status is not None else None,
        gpu=inst.get("gpu_name"),
        region=inst.get("geolocation"),
        vcpu_count=round(float(vcpu), 2) if vcpu is not None else None,
        memory_gb=round(float(ram_mb) / 1024.0, 2) if ram_mb is not None else None,
        cost_per_hr=round(float(cost), 4) if cost is not None else None,
        uptime_s=float(uptime) if isinstance(uptime, (int, float)) else None,
        ssh_host=endpoint[0] if endpoint else None,
        ssh_port=endpoint[1] if endpoint else None,
        ssh_user="root",
    )


def _extract_vast_error(body: Any, status_code: int) -> str:
    if isinstance(body, dict):
        for key in ("msg", "message", "detail", "error"):
            val = body.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return f"Vast.ai HTTP {status_code}: {body}"
    return f"Vast.ai HTTP {status_code}"


class VastClient:
    """Async REST client for Vast.ai (`https://console.vast.ai/api/v0` + `/v1/instances/`)."""

    def __init__(
        self,
        *,
        base_url: str = "https://console.vast.ai/api/v0",
        api_key_provider: Callable[[], str],
        transport: HTTPTransport | None = None,
    ) -> None:
        cleaned = base_url.rstrip("/")
        if cleaned.endswith("/v0") or cleaned.endswith("/v1"):
            self.api_root = cleaned[:-3]
        else:
            self.api_root = cleaned
        self.base_url = f"{self.api_root}/v0"
        self._api_key_provider = api_key_provider
        self._transport: HTTPTransport = transport or HttpxTransport()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        api_version: str = "v0",
        payload: dict[str, Any] | None = None,
        auth_required: bool = True,
        timeout_s: float = 25.0,
    ) -> Any:
        api_key: str | None = None
        if auth_required:
            api_key = self._api_key_provider()
        else:
            try:
                api_key = self._api_key_provider()
            except Exception:
                api_key = None

        headers = {"Accept": "application/json", "User-Agent": "agudo2-gpu-mcp/2.0"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        url = f"{self.api_root}/{api_version}/{path.lstrip('/')}"
        try:
            status_code, body = await self._transport.request_json(
                method,
                url,
                headers,
                payload,
                timeout_s,
            )
        except Exception as exc:
            msg = redact_secret(f"Vast.ai API request failed: {exc}", api_key)
            raise ProviderAPIError(msg, provider="vast") from exc

        if status_code >= 400 or (isinstance(body, dict) and body.get("success") is False):
            err_msg = redact_secret(_extract_vast_error(body, status_code), api_key)
            code = body.get("error") if isinstance(body, dict) and isinstance(body.get("error"), str) else None
            raise ProviderAPIError(err_msg, provider="vast", code=code, status_code=status_code)

        return body

    async def get_current_user(self) -> dict[str, Any]:
        body = await self._request("GET", "users/current/", api_version="v0", auth_required=True)
        if not isinstance(body, dict):
            raise ProviderAPIError("Unexpected Vast.ai users/current response.", provider="vast")
        return body

    async def search_bundles(self, query: dict[str, Any]) -> list[dict[str, Any]]:
        body = await self._request("POST", "bundles/", api_version="v0", payload=query, auth_required=False)
        raw = body.get("offers") if isinstance(body, dict) else body
        return [o for o in (raw or []) if isinstance(o, dict)]

    async def list_instances(self) -> list[dict[str, Any]]:
        active: list[dict[str, Any]] = []
        next_token: str | None = None
        seen_tokens: set[str] = set()
        while True:
            path = f"instances/?next_token={next_token}" if next_token else "instances/"
            body = await self._request("GET", path, api_version="v1", auth_required=True)
            raw = body.get("instances") if isinstance(body, dict) else body
            if isinstance(raw, list):
                for inst in raw:
                    if not isinstance(inst, dict):
                        continue
                    cur_state = str(inst.get("cur_state") or "").lower()
                    actual = str(inst.get("actual_status") or "").lower()
                    if cur_state == "unloaded" or actual in ("deleted", "destroyed"):
                        continue
                    active.append(inst)
            token = body.get("next_token") if isinstance(body, dict) else None
            if not token or not isinstance(token, str) or token in seen_tokens:
                break
            seen_tokens.add(token)
            next_token = token
        return active

    async def get_instance(self, instance_id: str) -> dict[str, Any] | None:
        try:
            body = await self._request("GET", f"instances/{instance_id}/", auth_required=True)
        except ProviderAPIError as exc:
            lower = str(exc).lower()
            if exc.status_code == 404 or "not found" in lower or "no_such_instance" in lower:
                return None
            raise
        if isinstance(body, dict):
            inst = body.get("instances")
            if isinstance(inst, dict):
                return inst
            if isinstance(inst, list):
                for item in inst:
                    if isinstance(item, dict) and str(item.get("id")) == str(instance_id):
                        return item
                return None
            if body.get("id") is not None:
                return body
        return None

    async def create_instance(self, offer_id: str, config: dict[str, Any]) -> str:
        body = await self._request(
            "PUT",
            f"asks/{offer_id}/",
            payload=config,
            auth_required=True,
            timeout_s=35.0,
        )
        if not isinstance(body, dict):
            raise ProviderAPIError(
                f"Unexpected Vast.ai create_instance response for offer {offer_id}.",
                provider="vast",
            )
        contract_id = body.get("new_contract")
        if contract_id is None:
            contract_id = body.get("new_instance")
        if contract_id is None:
            raise ProviderAPIError(
                f"Vast.ai PUT /asks/{offer_id}/ returned no new_contract ID.",
                provider="vast",
            )
        return str(contract_id)

    async def destroy_instance(self, instance_id: str) -> dict[str, Any]:
        try:
            await self._request("DELETE", f"instances/{instance_id}/", auth_required=True)
            return {"pod_id": str(instance_id), "terminated": True, "already_absent": False}
        except ProviderAPIError as exc:
            lower = str(exc).lower()
            if exc.status_code == 404 or "not found" in lower or "no_such_instance" in lower:
                return {"pod_id": str(instance_id), "terminated": True, "already_absent": True}
            raise

    async def list_ssh_keys(self) -> list[str]:
        body = await self._request("GET", "ssh/", auth_required=True)
        if isinstance(body, list):
            return [
                str(item.get("public_key") or item.get("ssh_key") or "").strip()
                for item in body
                if isinstance(item, dict)
            ]
        return []

    async def add_account_ssh_key(self, public_key: str) -> None:
        await self._request("POST", "ssh/", payload={"ssh_key": public_key}, auth_required=True)

    async def attach_instance_ssh_key(self, instance_id: str, public_key: str) -> None:
        await self._request(
            "POST",
            f"instances/{instance_id}/ssh/",
            payload={"ssh_key": public_key},
            auth_required=True,
        )


class VastProvider:
    """CloudProvider adapter for Vast.ai."""

    name = "vast"
    display_name = "Vast.ai"
    public_offer_search = True

    def __init__(
        self,
        *,
        config: GPUConfig,
        client: VastClient,
        configured_check: Callable[[], bool] | None = None,
    ) -> None:
        self.config = config
        self.client = client
        self._configured_check = configured_check or (
            lambda: has_vast_api_key(self.config.vast_api_key_path)
        )

    def is_configured(self) -> bool:
        return bool(self._configured_check())

    def matches_pod_id_hint(self, pod_id: str) -> bool:
        return bool(pod_id and str(pod_id).isdigit())

    async def account_status(self) -> ProviderAccountStatus:
        user = await self.client.get_current_user()
        instances = await self.client.list_instances()
        running_spend = sum(
            float(inst["dph_total"])
            for inst in instances
            if isinstance(inst.get("dph_total"), (int, float))
        )
        bal = user.get("credit") if user.get("credit") is not None else user.get("balance")
        return ProviderAccountStatus(
            provider=self.name,
            configured=True,
            account_id=str(user.get("id")) if user.get("id") is not None else None,
            balance=round(float(bal), 4) if isinstance(bal, (int, float)) else None,
            current_spend_per_hr=round(running_spend, 4),
            active_pod_count=len(instances),
        )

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
    ) -> list[GPUOffer]:
        query: dict[str, Any] = {
            "rentable": {"eq": True},
            "rented": {"eq": False},
            "type": "on-demand",
            "num_gpus": {"eq": 1},
            "cpu_cores_effective": {"gte": int(min_vcpu)},
            "cpu_ram": {"gte": int(min_ram_gb) * 1024},
            "disk_space": {"gte": int(self.config.default_disk_gb)},
            "direct_port_count": {"gte": 1},
            "order": [["dph_total", "asc"]],
            "limit": max(limit * 4, 64) if region else max(limit, 25),
        }
        if verified_only:
            query["verified"] = {"eq": True}
        if min_reliability > 0:
            query["reliability2"] = {"gte": float(min_reliability)}
        if max_price_hr is not None:
            query["dph_total"] = {"lte": float(max_price_hr)}
        if gpu_prefs:
            normalized = list(dict.fromkeys(normalize_vast_gpu_name(g) for g in gpu_prefs))
            query["gpu_name"] = {"eq": normalized[0]} if len(normalized) == 1 else {"in": normalized}

        offers = await self.client.search_bundles(query)
        results: list[GPUOffer] = []
        for offer in offers:
            geo = offer.get("geolocation")
            if not _matches_region(geo, region):
                continue
            gpu_name = str(offer.get("gpu_name") or "unknown")
            gpu_ram_mb = offer.get("gpu_ram")
            cpu_ram_mb = offer.get("cpu_ram")
            vcpu = offer.get("cpu_cores_effective")
            if vcpu is None:
                vcpu = offer.get("cpu_cores")
            dph = offer.get("dph_total")
            min_bid = offer.get("min_bid")
            rel = offer.get("reliability2") if offer.get("reliability2") is not None else offer.get("reliability")
            verified = (
                offer.get("verification") == "verified"
                if offer.get("verification") is not None
                else bool(offer.get("verified"))
            )
            results.append(
                GPUOffer(
                    provider=self.name,
                    offer_id=str(offer.get("id")),
                    gpu_id=gpu_name,
                    display_name=gpu_name,
                    gpu_count=int(offer.get("num_gpus") or 1),
                    vram_gb=round(float(gpu_ram_mb) / 1024.0, 1) if gpu_ram_mb is not None else None,
                    vcpu_count=round(float(vcpu), 1) if vcpu is not None else None,
                    ram_gb=round(float(cpu_ram_mb) / 1024.0, 1) if cpu_ram_mb is not None else None,
                    disk_gb=(
                        round(float(offer["disk_space"]), 1)
                        if offer.get("disk_space") is not None
                        else None
                    ),
                    price_hr=round(float(dph), 4) if dph is not None else None,
                    min_bid_hr=round(float(min_bid), 4) if min_bid is not None else None,
                    stock_status="Available",
                    in_stock=True,
                    region=str(geo) if geo else None,
                    min_vcpu=min_vcpu,
                    verified=verified,
                    reliability=round(float(rel), 4) if rel is not None else None,
                    cuda_max=float(offer["cuda_max_good"]) if offer.get("cuda_max_good") is not None else None,
                    inet_down_mbps=(
                        round(float(offer["inet_down"]), 1)
                        if offer.get("inet_down") is not None
                        else None
                    ),
                    inet_up_mbps=(
                        round(float(offer["inet_up"]), 1)
                        if offer.get("inet_up") is not None
                        else None
                    ),
                    direct_port_count=(
                        int(offer["direct_port_count"])
                        if offer.get("direct_port_count") is not None
                        else None
                    ),
                )
            )
            if limit > 0 and len(results) >= limit:
                break
        return results

    async def list_pods(self) -> list[GPUInstance]:
        return [_to_instance(inst) for inst in await self.client.list_instances()]

    async def get_pod(self, pod_id: str) -> GPUInstance | None:
        inst = await self.client.get_instance(pod_id)
        return _to_instance(inst) if inst is not None else None

    async def _ensure_ssh_keys(self, instance_id: str, ssh_public_keys: str) -> list[str]:
        warnings: list[str] = []
        pub_lines = [ln.strip() for ln in ssh_public_keys.splitlines() if ln.strip()]
        if not pub_lines:
            return warnings

        try:
            existing = set(await self.client.list_ssh_keys())
        except Exception as exc:
            existing = set()
            warnings.append(f"Could not list Vast account SSH keys: {exc}")

        for key_line in pub_lines:
            if key_line not in existing:
                try:
                    await self.client.add_account_ssh_key(key_line)
                except Exception as exc:
                    if "already" not in str(exc).lower():
                        warnings.append(f"Account SSH key registration warning: {exc}")
            try:
                await self.client.attach_instance_ssh_key(instance_id, key_line)
            except Exception as exc:
                if "already" not in str(exc).lower():
                    warnings.append(f"Instance SSH key attach warning: {exc}")
        return warnings

    async def provision_pod(self, req: ProvisionRequest) -> ProvisionResult:
        eff_image = req.image_name or self.config.vast_image
        env_dict: dict[str, str] = {"-p 22:22": "1", "TZ": "UTC"}
        for k, v in req.env.items():
            env_dict[str(k)] = str(v)

        create_payload: dict[str, Any] = {
            "client_id": "agudo2-gpu-mcp",
            "image": eff_image,
            "disk": int(req.disk_gb),
            "runtype": "ssh",
            "label": req.name,
            "env": env_dict,
        }
        if req.bid_price_hr is not None:
            create_payload["price"] = float(req.bid_price_hr)

        candidate_offers: list[tuple[str, str]] = []
        attempts: list[dict[str, str]] = []

        if req.offer_id:
            candidate_offers.append((str(req.offer_id), "explicit-offer"))
        else:
            for gpu_pref in req.gpu_prefs:
                vast_gpu = normalize_vast_gpu_name(gpu_pref)
                try:
                    offers = await self.find_gpus(
                        min_vcpu=req.min_vcpu,
                        min_ram_gb=req.min_ram_gb,
                        region=req.region,
                        gpu_prefs=[vast_gpu],
                        max_price_hr=req.max_price_hr,
                        min_reliability=req.min_reliability,
                        verified_only=req.verified_only,
                        limit=3,
                    )
                except Exception as exc:
                    attempts.append({"gpu_id": vast_gpu, "error": f"Search failed: {exc}"})
                    continue
                if not offers:
                    attempts.append(
                        {
                            "gpu_id": vast_gpu,
                            "error": (
                                f"No matching offers (min_vcpu={req.min_vcpu}, "
                                f"min_ram_gb={req.min_ram_gb}, region={req.region or 'any'})"
                            ),
                        }
                    )
                    continue
                for offer in offers:
                    if offer.offer_id:
                        candidate_offers.append((offer.offer_id, vast_gpu))

        deployed: GPUInstance | None = None
        warnings: list[str] = []

        for offer_id, gpu_label in candidate_offers:
            try:
                instance_id = await self.client.create_instance(offer_id, create_payload)
            except Exception as exc:
                attempts.append({"gpu_id": gpu_label, "offer_id": offer_id, "error": str(exc)})
                continue

            raw_inst = await self.client.get_instance(instance_id)
            inst = (
                _to_instance(raw_inst)
                if raw_inst is not None
                else GPUInstance(
                    provider=self.name,
                    pod_id=instance_id,
                    name=req.name,
                    status="loading",
                    gpu=gpu_label,
                    region=req.region,
                )
            )

            if inst.vcpu_count is not None and inst.vcpu_count < req.min_vcpu:
                try:
                    await self.client.destroy_instance(instance_id)
                except Exception:
                    logger.warning("Failed terminating under-vCPU Vast instance %s", instance_id, exc_info=True)
                attempts.append(
                    {
                        "gpu_id": gpu_label,
                        "offer_id": offer_id,
                        "error": (
                            f"Instance {instance_id} allocated {inst.vcpu_count} vCPUs "
                            f"< min_vcpu={req.min_vcpu}; terminated."
                        ),
                    }
                )
                continue

            warnings.extend(await self._ensure_ssh_keys(instance_id, req.ssh_public_keys))
            deployed = inst
            break

        if deployed is None:
            raise RuntimeError(
                f"Unable to provision Vast.ai instance with min_vcpu={req.min_vcpu}. Attempts: {attempts}"
            )
        return ProvisionResult(instance=deployed, attempts=attempts, warnings=warnings)

    async def terminate_pod(self, pod_id: str) -> dict[str, Any]:
        return await self.client.destroy_instance(pod_id)
