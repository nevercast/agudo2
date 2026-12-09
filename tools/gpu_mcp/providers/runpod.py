"""RunPod GraphQL API client and CloudProvider implementation."""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from tools.gpu_mcp.config import GPUConfig, has_runpod_api_key, redact_secret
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

logger = logging.getLogger("gpu_mcp.providers.runpod")

_RUNPOD_GPU_ALIASES: dict[str, str] = {
    "rtx 4090": "NVIDIA GeForce RTX 4090",
    "rtx 5090": "NVIDIA GeForce RTX 5090",
    "rtx 5080": "NVIDIA GeForce RTX 5080",
    "rtx 4080": "NVIDIA GeForce RTX 4080",
    "rtx 4080 super": "NVIDIA GeForce RTX 4080 SUPER",
    "rtx 4080s": "NVIDIA GeForce RTX 4080 SUPER",
    "rtx 3090": "NVIDIA GeForce RTX 3090",
    "rtx pro 4000": "NVIDIA RTX PRO 4000 Blackwell",
    "rtx pro 4500": "NVIDIA RTX PRO 4500 Blackwell",
    "rtx pro 5000": "NVIDIA RTX PRO 5000 Blackwell",
    "rtx pro 6000": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    "rtx pro 6000 s": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    "rtx pro 6000 ws": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
    "a100 pcie": "NVIDIA A100 80GB PCIe",
    "a100 sxm4": "NVIDIA A100-SXM4-80GB",
    "a100 sxm": "NVIDIA A100-SXM4-80GB",
    "h100 sxm": "NVIDIA H100 80GB HBM3",
    "h100 pcie": "NVIDIA H100 PCIe",
    "h200": "NVIDIA H200",
    "l40s": "NVIDIA L40S",
    "l40": "NVIDIA L40",
    "l4": "NVIDIA L4",
    "a40": "NVIDIA A40",
}

_POD_SELECTION = """
  id
  name
  desiredStatus
  costPerHr
  vcpuCount
  memoryInGb
  imageName
  machine {
    gpuDisplayName
    dataCenterId
  }
  runtime {
    uptimeInSeconds
    ports {
      ip
      isIpPublic
      privatePort
      publicPort
      type
    }
  }
"""

_QUERY_MYSELF = f"""
query {{
  myself {{
    id
    clientBalance
    currentSpendPerHr
    pods {{
      {_POD_SELECTION}
    }}
  }}
}}
"""

_QUERY_POD = f"""
query($id: String!) {{
  pod(input: {{podId: $id}}) {{
    {_POD_SELECTION}
  }}
}}
"""

_QUERY_FIND_GPUS = """
query($gpuCount: Int!, $minVcpu: Int, $dc: String, $secure: Boolean) {
  gpuTypes {
    id
    displayName
    memoryInGb
    lowestPrice(input: {
      gpuCount: $gpuCount,
      minVcpuCount: $minVcpu,
      dataCenterId: $dc,
      secureCloud: $secure
    }) {
      uninterruptablePrice
      minimumBidPrice
      stockStatus
      maxUnreservedGpuCount
    }
  }
}
"""

_MUTATION_DEPLOY = f"""
mutation($input: PodFindAndDeployOnDemandInput!) {{
  podFindAndDeployOnDemand(input: $input) {{
    {_POD_SELECTION}
  }}
}}
"""

_MUTATION_TERMINATE = """
mutation($input: PodTerminateInput!) {
  podTerminate(input: $input)
}
"""


def normalize_runpod_gpu_id(name: str) -> str:
    """Translate short/canonical GPU names to RunPod's gpuTypeId."""
    cleaned = " ".join(name.strip().split())
    return _RUNPOD_GPU_ALIASES.get(cleaned.lower(), cleaned)


def extract_runpod_ssh_endpoint(pod: dict[str, Any]) -> tuple[str, int] | None:
    """Extract (host, port) for SSH (privatePort == 22) from RunPod runtime ports."""
    runtime = pod.get("runtime") or {}
    ports = runtime.get("ports") or []
    candidates: list[tuple[int, str, int]] = []
    for entry in ports:
        if not isinstance(entry, dict) or entry.get("privatePort") != 22:
            continue
        ip = entry.get("ip")
        pub_port = entry.get("publicPort")
        if not ip or not pub_port:
            continue
        priority = (-2 if entry.get("isIpPublic") else 0) + (
            -1 if str(entry.get("type") or "").lower() == "tcp" else 0
        )
        candidates.append((priority, str(ip), int(pub_port)))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    _, host, port = candidates[0]
    return host, port


def _to_instance(pod: dict[str, Any], *, default_region: str | None = None) -> GPUInstance:
    machine = pod.get("machine") or {}
    runtime = pod.get("runtime") or {}
    endpoint = extract_runpod_ssh_endpoint(pod)
    vcpu = pod.get("vcpuCount")
    mem = pod.get("memoryInGb")
    cost = pod.get("costPerHr")
    uptime = runtime.get("uptimeInSeconds")
    return GPUInstance(
        provider="runpod",
        pod_id=str(pod.get("id") or ""),
        name=pod.get("name"),
        status=pod.get("desiredStatus"),
        gpu=machine.get("gpuDisplayName"),
        region=machine.get("dataCenterId") or default_region,
        vcpu_count=float(vcpu) if vcpu is not None else None,
        memory_gb=float(mem) if mem is not None else None,
        cost_per_hr=float(cost) if cost is not None else None,
        uptime_s=float(uptime) if uptime is not None else None,
        ssh_host=endpoint[0] if endpoint else None,
        ssh_port=endpoint[1] if endpoint else None,
        ssh_user="root",
    )


class RunPodClient:
    """Async GraphQL client for RunPod (`https://api.runpod.io/graphql`)."""

    def __init__(
        self,
        *,
        graphql_url: str = "https://api.runpod.io/graphql",
        api_key_provider: Callable[[], str],
        transport: HTTPTransport | None = None,
    ) -> None:
        self.graphql_url = graphql_url
        self._api_key_provider = api_key_provider
        self._transport: HTTPTransport = transport or HttpxTransport()

    async def execute(
        self,
        query: str,
        variables: dict[str, Any] | None = None,
        *,
        timeout_s: float = 25.0,
    ) -> dict[str, Any]:
        api_key = self._api_key_provider()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "agudo2-gpu-mcp/2.0",
        }
        payload: dict[str, Any] = {"query": query}
        if variables is not None:
            payload["variables"] = variables

        try:
            status_code, body = await self._transport.request_json(
                "POST",
                self.graphql_url,
                headers,
                payload,
                timeout_s,
            )
        except Exception as exc:
            msg = redact_secret(f"RunPod GraphQL request failed: {exc}", api_key)
            raise ProviderAPIError(msg, provider="runpod") from exc

        body_dict = body if isinstance(body, dict) else {"errors": [{"message": str(body)}]}
        errors = body_dict.get("errors")
        if status_code >= 400 or errors:
            err_list = errors if isinstance(errors, list) else []
            first = err_list[0] if err_list and isinstance(err_list[0], dict) else {}
            code = (first.get("extensions") or {}).get("code")
            msg = redact_secret(
                str(first.get("message") or body_dict.get("error") or f"RunPod HTTP {status_code}"),
                api_key,
            )
            raise ProviderAPIError(
                msg,
                provider="runpod",
                code=code,
                status_code=status_code,
                errors=err_list,
            )

        data = body_dict.get("data")
        if not isinstance(data, dict):
            raise ProviderAPIError("RunPod GraphQL response missing 'data' object.", provider="runpod")
        return data

    async def account_myself(self) -> dict[str, Any]:
        data = await self.execute(_QUERY_MYSELF)
        myself = data.get("myself")
        if not isinstance(myself, dict):
            raise ProviderAPIError("RunPod GraphQL response missing 'myself'.", provider="runpod")
        return myself

    async def list_pods(self) -> list[dict[str, Any]]:
        myself = await self.account_myself()
        return [p for p in (myself.get("pods") or []) if isinstance(p, dict)]

    async def get_pod(self, pod_id: str) -> dict[str, Any] | None:
        data = await self.execute(_QUERY_POD, {"id": pod_id})
        pod = data.get("pod")
        return pod if isinstance(pod, dict) else None

    async def gpu_types(
        self,
        *,
        min_vcpu: int,
        data_center: str,
        secure_cloud: bool,
        gpu_count: int = 1,
    ) -> list[dict[str, Any]]:
        data = await self.execute(
            _QUERY_FIND_GPUS,
            {
                "gpuCount": gpu_count,
                "minVcpu": min_vcpu,
                "dc": data_center,
                "secure": secure_cloud,
            },
        )
        return [g for g in (data.get("gpuTypes") or []) if isinstance(g, dict)]

    async def deploy_on_demand(self, deploy_input: dict[str, Any]) -> dict[str, Any]:
        data = await self.execute(_MUTATION_DEPLOY, {"input": deploy_input}, timeout_s=35.0)
        pod = data.get("podFindAndDeployOnDemand")
        if not isinstance(pod, dict) or not pod.get("id"):
            raise ProviderAPIError("podFindAndDeployOnDemand returned no pod.", provider="runpod")
        return pod

    async def terminate_pod(self, pod_id: str) -> dict[str, Any]:
        try:
            await self.execute(_MUTATION_TERMINATE, {"input": {"podId": pod_id}}, timeout_s=25.0)
            return {"pod_id": pod_id, "terminated": True, "already_absent": False}
        except ProviderAPIError as exc:
            if exc.code == "POD_NOT_FOUND" or "not found" in str(exc).lower():
                return {"pod_id": pod_id, "terminated": True, "already_absent": True}
            raise


class RunPodProvider:
    """CloudProvider adapter for RunPod."""

    name = "runpod"
    display_name = "RunPod"
    public_offer_search = False

    def __init__(
        self,
        *,
        config: GPUConfig,
        client: RunPodClient,
        configured_check: Callable[[], bool] | None = None,
    ) -> None:
        self.config = config
        self.client = client
        self._configured_check = configured_check or (
            lambda: has_runpod_api_key(self.config.runpod_config_path)
        )

    def is_configured(self) -> bool:
        return bool(self._configured_check())

    def matches_pod_id_hint(self, pod_id: str) -> bool:
        return bool(pod_id and not pod_id.isdigit())

    async def account_status(self) -> ProviderAccountStatus:
        myself = await self.client.account_myself()
        pods = [p for p in (myself.get("pods") or []) if isinstance(p, dict)]
        bal = myself.get("clientBalance")
        spend = myself.get("currentSpendPerHr")
        return ProviderAccountStatus(
            provider=self.name,
            configured=True,
            account_id=str(myself.get("id")) if myself.get("id") is not None else None,
            balance=round(float(bal), 4) if isinstance(bal, (int, float)) else None,
            current_spend_per_hr=round(float(spend), 4) if isinstance(spend, (int, float)) else None,
            active_pod_count=len(pods),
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
        eff_dc = region or self.config.runpod_data_center
        raw_types = await self.client.gpu_types(
            min_vcpu=min_vcpu,
            data_center=eff_dc,
            secure_cloud=verified_only,
        )
        pref_targets = (
            {normalize_runpod_gpu_id(p).lower() for p in gpu_prefs} | {p.strip().lower() for p in gpu_prefs}
            if gpu_prefs
            else None
        )

        offers: list[GPUOffer] = []
        for gpu in raw_types:
            lp = gpu.get("lowestPrice") or {}
            price = lp.get("uninterruptablePrice")
            stock = lp.get("stockStatus")
            max_cnt = lp.get("maxUnreservedGpuCount")
            in_stock = price is not None and (
                (isinstance(max_cnt, int) and max_cnt > 0) or stock in ("High", "Medium", "Low")
            )
            if not include_out_of_stock and not in_stock:
                continue
            if max_price_hr is not None and (price is None or float(price) > max_price_hr):
                continue

            gid = str(gpu.get("id") or "")
            dname = str(gpu.get("displayName") or gid)
            if pref_targets is not None:
                if gid.lower() not in pref_targets and dname.lower() not in pref_targets:
                    if not any(p in gid.lower() or p in dname.lower() for p in pref_targets):
                        continue

            offers.append(
                GPUOffer(
                    provider=self.name,
                    gpu_id=gid,
                    display_name=dname,
                    vram_gb=float(gpu["memoryInGb"]) if gpu.get("memoryInGb") is not None else None,
                    price_hr=round(float(price), 4) if price is not None else None,
                    min_bid_hr=(
                        round(float(lp["minimumBidPrice"]), 4)
                        if lp.get("minimumBidPrice") is not None
                        else None
                    ),
                    stock_status=stock,
                    in_stock=in_stock,
                    region=eff_dc,
                    min_vcpu=min_vcpu,
                    verified=verified_only,
                )
            )

        offers.sort(
            key=lambda item: (
                0 if item.in_stock else 1,
                item.price_hr if item.price_hr is not None else float("inf"),
                item.gpu_id,
            )
        )
        return offers[:limit] if limit > 0 else offers

    async def list_pods(self) -> list[GPUInstance]:
        return [_to_instance(p) for p in await self.client.list_pods()]

    async def get_pod(self, pod_id: str) -> GPUInstance | None:
        pod = await self.client.get_pod(pod_id)
        return _to_instance(pod) if pod is not None else None

    async def provision_pod(self, req: ProvisionRequest) -> ProvisionResult:
        eff_dc = req.region or self.config.runpod_data_center
        eff_image = req.image_name or self.config.runpod_image
        eff_vol = (
            self.config.runpod_network_volume_id
            if req.network_volume_id is None
            else req.network_volume_id
        )
        env_list = [{"key": str(k), "value": str(v)} for k, v in req.env.items() if k != "PUBLIC_KEY"]
        env_list.append({"key": "PUBLIC_KEY", "value": req.ssh_public_keys})

        attempts: list[dict[str, str]] = []
        deployed: dict[str, Any] | None = None
        for raw_gpu in req.gpu_prefs:
            gpu_id = normalize_runpod_gpu_id(raw_gpu)
            deploy_input: dict[str, Any] = {
                "cloudType": self.config.runpod_cloud_type,
                "gpuCount": 1,
                "gpuTypeId": gpu_id,
                "minVcpuCount": req.min_vcpu,
                "minMemoryInGb": req.min_ram_gb,
                "dataCenterId": eff_dc,
                "containerDiskInGb": req.disk_gb,
                "name": req.name,
                "imageName": eff_image,
                "volumeMountPath": "/workspace",
                "ports": self.config.runpod_ports,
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
            if vcpu is not None and int(vcpu) < req.min_vcpu:
                bad_id = str(pod.get("id"))
                try:
                    await self.client.terminate_pod(bad_id)
                except Exception:
                    logger.warning("Failed terminating under-vCPU RunPod pod %s", bad_id, exc_info=True)
                attempts.append(
                    {
                        "gpu_id": gpu_id,
                        "error": f"Pod {bad_id} allocated {vcpu} vCPUs < min_vcpu={req.min_vcpu}; terminated.",
                    }
                )
                continue

            deployed = pod
            break

        if deployed is None:
            raise RuntimeError(
                f"Unable to provision RunPod pod with min_vcpu={req.min_vcpu} in {eff_dc}. "
                f"Attempts: {attempts}"
            )
        return ProvisionResult(instance=_to_instance(deployed, default_region=eff_dc), attempts=attempts)

    async def terminate_pod(self, pod_id: str) -> dict[str, Any]:
        return await self.client.terminate_pod(pod_id)
