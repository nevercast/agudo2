"""Async RunPod GraphQL API client with injectable HTTP transport."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import httpx

from tools.runpod_mcp.config import redact_secret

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


class RunPodAPIError(RuntimeError):
    """Structured error raised when a RunPod GraphQL request fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        errors: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.errors = errors or []


class GraphQLTransport(Protocol):
    """Transport abstraction for posting GraphQL JSON payloads."""

    async def post_json(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float,
    ) -> tuple[int, dict[str, Any]]: ...


class HttpxGraphQLTransport:
    """Async httpx-backed GraphQL transport."""

    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        self._client = client

    async def post_json(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float,
    ) -> tuple[int, dict[str, Any]]:
        if self._client is not None:
            resp = await self._client.post(url, headers=headers, json=payload, timeout=timeout_s)
            return resp.status_code, _safe_json_dict(resp)

        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(url, headers=headers, json=payload, timeout=timeout_s)
            return resp.status_code, _safe_json_dict(resp)


def _safe_json_dict(resp: httpx.Response) -> dict[str, Any]:
    try:
        parsed = resp.json()
        if isinstance(parsed, dict):
            return parsed
        return {"errors": [{"message": f"Unexpected JSON type {type(parsed).__name__}"}]}
    except ValueError:
        text = resp.text[:400].strip()
        return {"errors": [{"message": text or f"HTTP {resp.status_code}"}]}


def extract_ssh_endpoint(pod: dict[str, Any]) -> tuple[str, int] | None:
    """Extract (host, port) for SSH (privatePort == 22) from pod runtime ports."""
    runtime = pod.get("runtime") or {}
    ports = runtime.get("ports") or []
    candidates: list[tuple[int, str, int]] = []
    for entry in ports:
        if not isinstance(entry, dict):
            continue
        if entry.get("privatePort") != 22:
            continue
        ip = entry.get("ip")
        pub_port = entry.get("publicPort")
        if not ip or not pub_port:
            continue
        priority = 0
        if entry.get("isIpPublic"):
            priority -= 2
        if str(entry.get("type") or "").lower() == "tcp":
            priority -= 1
        candidates.append((priority, str(ip), int(pub_port)))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    _, host, port = candidates[0]
    return host, port


class RunPodClient:
    """High-level async wrapper around RunPod's GraphQL API."""

    def __init__(
        self,
        *,
        graphql_url: str = "https://api.runpod.io/graphql",
        api_key_provider: Callable[[], str],
        transport: GraphQLTransport | None = None,
    ) -> None:
        self.graphql_url = graphql_url
        self._api_key_provider = api_key_provider
        self._transport: GraphQLTransport = transport or HttpxGraphQLTransport()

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
            "User-Agent": "agudo2-runpod-mcp/1.0",
        }
        payload: dict[str, Any] = {"query": query}
        if variables is not None:
            payload["variables"] = variables

        try:
            status_code, body = await self._transport.post_json(
                self.graphql_url,
                headers,
                payload,
                timeout_s,
            )
        except Exception as exc:
            msg = redact_secret(f"RunPod GraphQL request failed: {exc}", api_key)
            raise RunPodAPIError(msg) from exc

        errors = body.get("errors")
        if status_code >= 400 or errors:
            err_list = errors if isinstance(errors, list) else []
            first = err_list[0] if err_list and isinstance(err_list[0], dict) else {}
            code = (first.get("extensions") or {}).get("code")
            msg = first.get("message") or f"RunPod GraphQL HTTP {status_code}"
            msg = redact_secret(str(msg), api_key)
            raise RunPodAPIError(msg, code=code, status_code=status_code, errors=err_list)

        data = body.get("data")
        if not isinstance(data, dict):
            raise RunPodAPIError("RunPod GraphQL response missing 'data' object.")
        return data

    async def account_myself(self) -> dict[str, Any]:
        data = await self.execute(_QUERY_MYSELF)
        myself = data.get("myself")
        if not isinstance(myself, dict):
            raise RunPodAPIError("RunPod GraphQL response missing 'myself'.")
        return myself

    async def list_pods(self) -> list[dict[str, Any]]:
        myself = await self.account_myself()
        pods = myself.get("pods") or []
        return [p for p in pods if isinstance(p, dict)]

    async def get_pod(self, pod_id: str) -> dict[str, Any] | None:
        data = await self.execute(_QUERY_POD, {"id": pod_id})
        pod = data.get("pod")
        return pod if isinstance(pod, dict) else None

    async def find_gpus(
        self,
        *,
        min_vcpu: int = 16,
        data_center: str = "EU-RO-1",
        secure_cloud: bool = True,
        gpu_count: int = 1,
        include_out_of_stock: bool = False,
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
        raw_types = data.get("gpuTypes") or []
        results: list[dict[str, Any]] = []
        for gpu in raw_types:
            if not isinstance(gpu, dict):
                continue
            lp = gpu.get("lowestPrice") or {}
            price = lp.get("uninterruptablePrice")
            stock = lp.get("stockStatus")
            max_cnt = lp.get("maxUnreservedGpuCount")
            in_stock = price is not None and (
                (isinstance(max_cnt, int) and max_cnt > 0)
                or stock in ("High", "Medium", "Low")
            )
            if not include_out_of_stock and not in_stock:
                continue
            results.append(
                {
                    "id": gpu.get("id"),
                    "display_name": gpu.get("displayName"),
                    "memory_gb": gpu.get("memoryInGb"),
                    "uninterruptable_price_hr": price,
                    "minimum_bid_price_hr": lp.get("minimumBidPrice"),
                    "stock_status": stock,
                    "max_unreserved_gpu_count": max_cnt,
                    "in_stock": in_stock,
                    "data_center": data_center,
                    "min_vcpu": min_vcpu,
                    "secure_cloud": secure_cloud,
                }
            )
        results.sort(
            key=lambda item: (
                0 if item["in_stock"] else 1,
                item["uninterruptable_price_hr"]
                if item["uninterruptable_price_hr"] is not None
                else float("inf"),
                str(item["id"] or ""),
            )
        )
        return results

    async def deploy_on_demand(self, deploy_input: dict[str, Any]) -> dict[str, Any]:
        data = await self.execute(_MUTATION_DEPLOY, {"input": deploy_input}, timeout_s=35.0)
        pod = data.get("podFindAndDeployOnDemand")
        if not isinstance(pod, dict) or not pod.get("id"):
            raise RunPodAPIError("podFindAndDeployOnDemand returned no pod.")
        return pod

    async def terminate_pod(self, pod_id: str) -> dict[str, Any]:
        try:
            await self.execute(_MUTATION_TERMINATE, {"input": {"podId": pod_id}}, timeout_s=25.0)
            return {"pod_id": pod_id, "terminated": True, "already_absent": False}
        except RunPodAPIError as exc:
            if exc.code == "POD_NOT_FOUND" or "not found" in str(exc).lower():
                return {"pod_id": pod_id, "terminated": True, "already_absent": True}
            raise
