"""Unit and MCP integration tests for tools/gpu_mcp (RunPod, Vast.ai, and extensible providers)."""
from __future__ import annotations

import copy
import io
import json
import sys
import tarfile
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp.shared.memory import create_client_server_memory_streams

from tools.gpu_mcp.config import (
    GPUConfig,
    load_runpod_api_key,
    load_ssh_public_keys,
    load_vast_api_key,
)
from tools.gpu_mcp.leases import LeaseStore
from tools.gpu_mcp.providers import (
    GPUInstance,
    GPUOffer,
    ProviderAccountStatus,
    ProviderAPIError,
    ProviderRegistry,
    ProvisionRequest,
    ProvisionResult,
    RunPodClient,
    RunPodProvider,
    VastClient,
    VastProvider,
    extract_vast_ssh_endpoint,
    normalize_runpod_gpu_id,
    normalize_vast_gpu_name,
)
from tools.gpu_mcp.server import build_mcp_server
from tools.gpu_mcp.service import GPUService, SessionNotifier
from tools.gpu_mcp.ssh import RemoteCommandResult, _load_candidate_pkeys, build_workspace_tar_gz


class VirtualClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now_ts = start

    def __call__(self) -> float:
        return self.now_ts

    def advance(self, seconds: float) -> float:
        self.now_ts += seconds
        return self.now_ts


class FakeRunPodTransport:
    """In-memory mock RunPod GraphQL HTTP transport."""

    def __init__(self) -> None:
        self.balance = 25.50
        self.pods: dict[str, dict[str, Any]] = {}
        self.deploy_calls: list[dict[str, Any]] = []
        self.terminate_calls: list[str] = []
        self.get_pod_polls: dict[str, int] = {}
        self.deploy_plan: dict[str, list[dict[str, Any]]] = {}
        self.terminate_error: Exception | None = None
        self.ssh_port_delay_polls: int = 0
        self.raise_with_secret: str | None = None
        self._pod_seq = 0

    def add_pod(
        self,
        *,
        pod_id: str,
        name: str = "rp-pod",
        vcpu_count: int = 16,
        memory_gb: int = 64,
        cost_per_hr: float = 0.89,
        gpu: str = "RTX 4090",
        data_center: str = "EU-RO-1",
        ssh_host: str | None = "194.68.245.10",
        ssh_port: int | None = 22123,
    ) -> dict[str, Any]:
        ports = []
        if ssh_host and ssh_port:
            ports.append(
                {
                    "ip": ssh_host,
                    "isIpPublic": True,
                    "privatePort": 22,
                    "publicPort": ssh_port,
                    "type": "tcp",
                }
            )
        pod = {
            "id": pod_id,
            "name": name,
            "desiredStatus": "RUNNING",
            "costPerHr": cost_per_hr,
            "vcpuCount": vcpu_count,
            "memoryInGb": memory_gb,
            "imageName": "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404",
            "machine": {"gpuDisplayName": gpu, "dataCenterId": data_center},
            "runtime": {"uptimeInSeconds": 12, "ports": ports} if ports else None,
        }
        self.pods[pod_id] = pod
        return pod

    async def request_json(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any] | None,
        timeout_s: float,
    ) -> tuple[int, Any]:
        if self.raise_with_secret:
            raise RuntimeError(f"runpod fail token={self.raise_with_secret}")

        body = payload or {}
        query = body.get("query", "")
        variables = body.get("variables") or {}

        if "myself" in query:
            spend = round(sum(float(p.get("costPerHr") or 0.0) for p in self.pods.values()), 4)
            return 200, {
                "data": {
                    "myself": {
                        "id": "user_rp_123",
                        "clientBalance": self.balance,
                        "currentSpendPerHr": spend,
                        "pods": [copy.deepcopy(p) for p in self.pods.values()],
                    }
                }
            }

        if "gpuTypes" in query:
            assert "$gpuCount: Int!" in query
            min_vcpu = int(variables.get("minVcpu") or 1)
            return 200, {
                "data": {
                    "gpuTypes": [
                        {
                            "id": "NVIDIA GeForce RTX 4090",
                            "displayName": "RTX 4090",
                            "memoryInGb": 24,
                            "lowestPrice": {
                                "uninterruptablePrice": 0.89 if min_vcpu <= 16 else None,
                                "minimumBidPrice": None,
                                "stockStatus": "Low" if min_vcpu <= 16 else None,
                                "maxUnreservedGpuCount": None,
                            },
                        },
                        {
                            "id": "NVIDIA RTX PRO 4500 Blackwell",
                            "displayName": "RTX PRO 4500",
                            "memoryInGb": 32,
                            "lowestPrice": {
                                "uninterruptablePrice": 0.72,
                                "minimumBidPrice": None,
                                "stockStatus": "Low",
                                "maxUnreservedGpuCount": 2,
                            },
                        },
                    ]
                }
            }

        if "podFindAndDeployOnDemand" in query:
            inp = copy.deepcopy(variables["input"])
            self.deploy_calls.append(inp)
            gpu_id = inp["gpuTypeId"]
            plan = self.deploy_plan.get(gpu_id)
            if plan:
                step = plan.pop(0)
                if "error" in step:
                    return 200, {"errors": [{"message": step["error"]}]}
                pod_id = step.get("id") or f"rp-{self._next_seq()}"
                pod = self.add_pod(
                    pod_id=pod_id,
                    name=inp["name"],
                    vcpu_count=step.get("vcpuCount", inp["minVcpuCount"]),
                    memory_gb=step.get("memoryInGb", inp["minMemoryInGb"]),
                    cost_per_hr=step.get("costPerHr", 0.89),
                    gpu=step.get("gpuDisplayName", gpu_id),
                    data_center=inp["dataCenterId"],
                    ssh_host=step.get("ssh_host"),
                    ssh_port=step.get("ssh_port"),
                )
                return 200, {"data": {"podFindAndDeployOnDemand": copy.deepcopy(pod)}}

            if gpu_id == "NVIDIA GeForce RTX 4090":
                return 200, {"errors": [{"message": "No instances currently available"}]}

            pod_id = f"rp-{self._next_seq()}"
            pod = self.add_pod(
                pod_id=pod_id,
                name=inp["name"],
                vcpu_count=max(16, int(inp["minVcpuCount"])),
                memory_gb=48,
                cost_per_hr=0.72,
                gpu=gpu_id,
                data_center=inp["dataCenterId"],
                ssh_host=None,
                ssh_port=None,
            )
            return 200, {"data": {"podFindAndDeployOnDemand": copy.deepcopy(pod)}}

        if "pod(input:" in query:
            pod_id = variables["id"]
            self.get_pod_polls[pod_id] = self.get_pod_polls.get(pod_id, 0) + 1
            pod = self.pods.get(pod_id)
            if pod is None:
                return 200, {"data": {"pod": None}}
            if pod.get("runtime") is None and self.get_pod_polls[pod_id] >= self.ssh_port_delay_polls:
                pod["runtime"] = {
                    "uptimeInSeconds": 20,
                    "ports": [
                        {
                            "ip": "194.68.245.55",
                            "isIpPublic": True,
                            "privatePort": 22,
                            "publicPort": 22444,
                            "type": "tcp",
                        }
                    ],
                }
            return 200, {"data": {"pod": copy.deepcopy(pod)}}

        if "podTerminate" in query:
            pod_id = variables["input"]["podId"]
            self.terminate_calls.append(pod_id)
            if self.terminate_error is not None:
                raise self.terminate_error
            if pod_id not in self.pods:
                return 200, {
                    "errors": [
                        {
                            "message": "pod not found to terminate",
                            "extensions": {"code": "POD_NOT_FOUND"},
                        }
                    ],
                    "data": {"podTerminate": None},
                }
            del self.pods[pod_id]
            return 200, {"data": {"podTerminate": None}}

        return 400, {"errors": [{"message": f"Unhandled RunPod query: {query}"}]}

    def _next_seq(self) -> int:
        self._pod_seq += 1
        return self._pod_seq


class FakeVastTransport:
    """In-memory mock Vast.ai REST v0 HTTP transport."""

    def __init__(self) -> None:
        self.credit: float = 42.75
        self.user_id: int = 9001
        self.offers: list[dict[str, Any]] = [
            {
                "id": 60470413,
                "gpu_name": "RTX 4090",
                "num_gpus": 1,
                "gpu_ram": 24564,
                "cpu_cores": 64,
                "cpu_cores_effective": 16.0,
                "cpu_ram": 65536,
                "disk_space": 200.0,
                "dph_total": 0.34,
                "min_bid": 0.25,
                "reliability2": 0.985,
                "verification": "verified",
                "direct_port_count": 10,
                "geolocation": "Frankfurt, DE",
                "cuda_max_good": 12.8,
                "inet_down": 900.0,
                "inet_up": 850.0,
            },
            {
                "id": 63501220,
                "gpu_name": "RTX 4090",
                "num_gpus": 1,
                "gpu_ram": 24564,
                "cpu_cores": 128,
                "cpu_cores_effective": 32.0,
                "cpu_ram": 72503,
                "disk_space": 400.0,
                "dph_total": 0.37,
                "min_bid": 0.28,
                "reliability2": 0.991,
                "verification": "verified",
                "direct_port_count": 20,
                "geolocation": "California, US",
                "cuda_max_good": 13.0,
                "inet_down": 858.0,
                "inet_up": 420.0,
            },
            {
                "id": 70000001,
                "gpu_name": "RTX 5090",
                "num_gpus": 1,
                "gpu_ram": 32768,
                "cpu_cores": 64,
                "cpu_cores_effective": 24.0,
                "cpu_ram": 98304,
                "disk_space": 300.0,
                "dph_total": 0.49,
                "min_bid": 0.38,
                "reliability2": 0.992,
                "verification": "verified",
                "direct_port_count": 16,
                "geolocation": "Amsterdam, NL",
                "cuda_max_good": 13.0,
                "inet_down": 1200.0,
                "inet_up": 1000.0,
            },
        ]
        self.instances: dict[str, dict[str, Any]] = {}
        self.account_ssh_keys: list[str] = []
        self.instance_ssh_keys: dict[str, list[str]] = {}
        self.bundle_queries: list[dict[str, Any]] = []
        self.ask_calls: list[tuple[str, dict[str, Any]]] = []
        self.destroy_calls: list[str] = []
        self.ask_errors: dict[str, tuple[int, dict[str, Any]]] = {}
        self.ask_vcpu_override: dict[str, float] = {}
        self.destroy_error: Exception | None = None
        self.raise_with_secret: str | None = None
        self._seq = 880000

    async def request_json(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any] | None,
        timeout_s: float,
    ) -> tuple[int, Any]:
        if self.raise_with_secret:
            raise RuntimeError(f"vast fail bearer={self.raise_with_secret}")

        if "/api/v1/" in url:
            v1_path = url.split("/api/v1/", 1)[-1]
            if method == "GET" and v1_path.startswith("instances/"):
                return 200, {
                    "success": True,
                    "instances": [copy.deepcopy(v) for v in self.instances.values()],
                    "next_token": None,
                }
            return 404, {"success": False, "msg": "Not found"}

        path = url.split("/api/v0/", 1)[-1]
        if method == "GET" and path == "users/current/":
            return 200, {"id": self.user_id, "credit": self.credit}

        if method == "POST" and path == "bundles/":
            q = copy.deepcopy(payload or {})
            self.bundle_queries.append(q)
            matched = []
            gpu_filter = q.get("gpu_name") or {}
            min_vcpu = (q.get("cpu_cores_effective") or {}).get("gte", 0)
            min_ram = (q.get("cpu_ram") or {}).get("gte", 0)
            max_dph = (q.get("dph_total") or {}).get("lte")
            for o in self.offers:
                if o["cpu_cores_effective"] < min_vcpu or o["cpu_ram"] < min_ram:
                    continue
                if max_dph is not None and o["dph_total"] > max_dph:
                    continue
                if "eq" in gpu_filter and o["gpu_name"] != gpu_filter["eq"]:
                    continue
                if "in" in gpu_filter and o["gpu_name"] not in gpu_filter["in"]:
                    continue
                matched.append(copy.deepcopy(o))
            matched.sort(key=lambda item: item["dph_total"])
            return 200, {"offers": matched}

        if method == "PUT" and path.startswith("asks/"):
            offer_id = path.split("/")[1]
            self.ask_calls.append((offer_id, copy.deepcopy(payload or {})))
            if offer_id in self.ask_errors:
                return self.ask_errors[offer_id]
            self._seq += 1
            inst_id = str(self._seq)
            offer = next((o for o in self.offers if str(o["id"]) == offer_id), self.offers[0])
            vcpu = self.ask_vcpu_override.get(offer_id, offer["cpu_cores_effective"])
            self.instances[inst_id] = {
                "id": int(inst_id),
                "label": (payload or {}).get("label"),
                "actual_status": "running",
                "cur_state": "running",
                "gpu_name": offer["gpu_name"],
                "geolocation": offer["geolocation"],
                "cpu_cores_effective": vcpu,
                "cpu_ram": offer["cpu_ram"],
                "dph_total": offer["dph_total"],
                "public_ipaddr": "203.0.113.42",
                "ports": {"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "41234"}]},
                "ssh_host": "ssh5.vast.ai",
                "ssh_port": 19999,
            }
            return 200, {"success": True, "new_contract": int(inst_id), "instance_api_key": "DO_NOT_LEAK"}

        if method == "GET" and path == "instances/":
            return 400, {"error": "/api/v0/instances/ is deprecated. Use /api/v1/instances/ instead."}

        if method == "GET" and path.startswith("instances/") and path.count("/") == 2:
            inst_id = path.split("/")[1]
            inst = self.instances.get(inst_id)
            if inst is None:
                return 404, {"error": "no_such_instance"}
            return 200, {"instances": copy.deepcopy(inst)}

        if method == "DELETE" and path.startswith("instances/"):
            inst_id = path.split("/")[1]
            self.destroy_calls.append(inst_id)
            if self.destroy_error is not None:
                raise self.destroy_error
            if inst_id not in self.instances:
                return 404, {"error": "no_such_instance"}
            del self.instances[inst_id]
            return 200, {"success": True}

        if method == "GET" and path == "ssh/":
            return 200, [{"public_key": k} for k in self.account_ssh_keys]

        if method == "POST" and path == "ssh/":
            self.account_ssh_keys.append(str((payload or {}).get("ssh_key") or ""))
            return 200, {"success": True}

        if method == "POST" and path.startswith("instances/") and path.endswith("/ssh/"):
            inst_id = path.split("/")[1]
            self.instance_ssh_keys.setdefault(inst_id, []).append(
                str((payload or {}).get("ssh_key") or "")
            )
            return 200, {"success": True}

        return 400, {"error": f"Unhandled fake vast request: {method} {path}"}


class FakeSSHTransport:
    """In-memory mock SSH/SFTP server tracking uploaded files, archives, and commands."""

    def __init__(self) -> None:
        self.probe_attempts: int = 0
        self.probe_ready_after: int = 1
        self.remote_files: dict[str, bytes] = {}
        self.uploaded_archives: list[tuple[str, bytes]] = []
        self.commands: list[tuple[str, int, str, str, str | None]] = []
        self.exec_handler: Any = None

    async def probe(
        self, host: str, port: int, *, username: str = "root", timeout_s: float = 10.0
    ) -> bool:
        self.probe_attempts += 1
        return self.probe_attempts >= self.probe_ready_after

    async def exec_command(
        self,
        host: str,
        port: int,
        command: str,
        *,
        username: str = "root",
        cwd: str | None = None,
        timeout_s: float = 60.0,
    ) -> RemoteCommandResult:
        self.commands.append((host, port, username, command, cwd))
        if self.exec_handler is not None:
            return self.exec_handler(host, port, command, cwd, timeout_s)
        return RemoteCommandResult(exit_code=0, stdout="", stderr="", timed_out=False, duration_s=0.01)

    async def upload_files(
        self,
        host: str,
        port: int,
        files: list[dict[str, str]],
        *,
        username: str = "root",
        fix_crlf: bool = True,
    ) -> list[dict[str, Any]]:
        from tools.gpu_mcp.ssh import normalize_crlf_bytes, should_normalize_crlf

        out = []
        for item in files:
            local = Path(item["local"])
            remote = item["remote"].replace("\\", "/")
            data = local.read_bytes()
            changed = False
            if fix_crlf and should_normalize_crlf(local, data, sh_only=False):
                data, changed = normalize_crlf_bytes(data)
            self.remote_files[remote] = data
            out.append(
                {
                    "local": str(local),
                    "remote": remote,
                    "bytes": len(data),
                    "crlf_normalized": changed,
                }
            )
        return out

    async def download_files(
        self,
        host: str,
        port: int,
        files: list[dict[str, str]],
        *,
        username: str = "root",
    ) -> list[dict[str, Any]]:
        out = []
        for item in files:
            remote = item["remote"].replace("\\", "/")
            local = Path(item["local"])
            if remote not in self.remote_files:
                raise FileNotFoundError(f"Remote file not found: {remote}")
            local.parent.mkdir(parents=True, exist_ok=True)
            data = self.remote_files[remote]
            local.write_bytes(data)
            out.append({"remote": remote, "local": str(local), "bytes": len(data)})
        return out

    async def upload_archive(
        self,
        host: str,
        port: int,
        archive_bytes: bytes,
        remote_root: str,
        *,
        username: str = "root",
    ) -> RemoteCommandResult:
        self.uploaded_archives.append((remote_root, archive_bytes))
        return RemoteCommandResult(exit_code=0, stdout="extracted\n", stderr="", duration_s=0.02)


class FakeCloreProvider:
    """Minimal 3rd-party CloudProvider stub proving plugin extensibility (e.g. Clore.ai)."""

    name = "clore"
    display_name = "Clore.ai"
    public_offer_search = True

    def __init__(self) -> None:
        self.instances: dict[str, GPUInstance] = {}
        self.terminated: list[str] = []

    def is_configured(self) -> bool:
        return True

    def matches_pod_id_hint(self, pod_id: str) -> bool:
        return pod_id.startswith("clore-")

    async def account_status(self) -> ProviderAccountStatus:
        return ProviderAccountStatus(
            provider=self.name,
            configured=True,
            account_id="clore-user-1",
            balance=15.0,
            current_spend_per_hr=sum(i.cost_per_hr or 0.0 for i in self.instances.values()),
            active_pod_count=len(self.instances),
        )

    async def find_gpus(self, **kwargs: Any) -> list[GPUOffer]:
        return [
            GPUOffer(
                provider=self.name,
                offer_id="clore-offer-9",
                gpu_id="RTX 4090",
                display_name="RTX 4090",
                vram_gb=24.0,
                vcpu_count=16.0,
                price_hr=0.29,
                in_stock=True,
                region="DE",
            )
        ]

    async def list_pods(self) -> list[GPUInstance]:
        return list(self.instances.values())

    async def get_pod(self, pod_id: str) -> GPUInstance | None:
        return self.instances.get(pod_id)

    async def provision_pod(self, req: ProvisionRequest) -> ProvisionResult:
        inst = GPUInstance(
            provider=self.name,
            pod_id="clore-order-99",
            name=req.name,
            status="running",
            gpu="RTX 4090",
            region="DE",
            vcpu_count=16.0,
            memory_gb=64.0,
            cost_per_hr=0.29,
            ssh_host="198.51.100.9",
            ssh_port=30022,
            ssh_user="ubuntu",
        )
        self.instances[inst.pod_id] = inst
        return ProvisionResult(instance=inst)

    async def terminate_pod(self, pod_id: str) -> dict[str, Any]:
        self.terminated.append(pod_id)
        existed = self.instances.pop(pod_id, None) is not None
        return {"pod_id": pod_id, "terminated": True, "already_absent": not existed}


def _make_service(
    tmp_path: Path,
    *,
    clock: VirtualClock | None = None,
    runpod_tp: FakeRunPodTransport | None = None,
    vast_tp: FakeVastTransport | None = None,
    ssh: FakeSSHTransport | None = None,
    runpod_api_key: str = "rpa_secret_456",
    vast_api_key: str = "vast_secret_123",
    reaper_interval_s: float = 0.02,
    extra_providers: list[Any] | None = None,
) -> tuple[GPUService, FakeRunPodTransport, FakeVastTransport, FakeSSHTransport, VirtualClock]:
    repo_root = tmp_path / "repo"
    repo_root.mkdir(parents=True, exist_ok=True)
    pub_key = tmp_path / "test_key.pub"
    pub_key.write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey agudo2-test\n", encoding="utf-8")

    cfg = GPUConfig(
        repo_root=repo_root,
        state_path=tmp_path / "state.json",
        ssh_pubkey_path=pub_key,
        reaper_interval_s=reaper_interval_s,
        ssh_ready_timeout_s=5.0,
        ssh_poll_interval_s=0.0,
        launch_verify_delay_s=0.0,
    )
    clk = clock or VirtualClock()
    rp_tp = runpod_tp or FakeRunPodTransport()
    v_tp = vast_tp or FakeVastTransport()
    ssh_tp = ssh or FakeSSHTransport()

    registry = ProviderRegistry(default_provider="runpod")
    registry.register(
        RunPodProvider(
            config=cfg,
            client=RunPodClient(api_key_provider=lambda: runpod_api_key, transport=rp_tp),
            configured_check=lambda: True,
        )
    )
    registry.register(
        VastProvider(
            config=cfg,
            client=VastClient(api_key_provider=lambda: vast_api_key, transport=v_tp),
            configured_check=lambda: True,
        )
    )
    for prov in extra_providers or []:
        registry.register(prov)

    leases = LeaseStore(
        cfg.state_path,  # type: ignore[arg-type]
        default_grace_minutes=cfg.default_grace_minutes,
        default_lease_minutes=cfg.default_lease_minutes,
        max_lease_minutes=cfg.max_lease_minutes,
        clock=clk,
    )

    async def _noop_sleep(_: float) -> None:
        await anyio.lowlevel.checkpoint()

    svc = GPUService(
        config=cfg,
        providers=registry,
        leases=leases,
        ssh=ssh_tp,
        notifier=SessionNotifier(),
        sleep_fn=_noop_sleep,
    )
    return svc, rp_tp, v_tp, ssh_tp, clk


def test_credentials_gpu_normalization_and_secret_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rp_toml = tmp_path / "config.toml"
    rp_toml.write_text('apikey = "rp_from_toml"\n', encoding="utf-8")
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    assert load_runpod_api_key(rp_toml) == "rp_from_toml"
    monkeypatch.setenv("RUNPOD_API_KEY", "rp_from_env")
    assert load_runpod_api_key(rp_toml) == "rp_from_env"

    vast_key = tmp_path / "vast_api_key"
    vast_key.write_text("vast_from_file\n", encoding="utf-8")
    monkeypatch.delenv("VAST_API_KEY", raising=False)
    monkeypatch.delenv("VASTAI_API_KEY", raising=False)
    assert load_vast_api_key(vast_key) == "vast_from_file"
    monkeypatch.setenv("VAST_API_KEY", "vast_from_env")
    assert load_vast_api_key(vast_key) == "vast_from_env"

    pub = tmp_path / "id_test.pub"
    pub.write_text("ssh-ed25519 AAAA1111 test1\n# comment\nssh-ed25519 AAAA1111 test1\n", encoding="utf-8")
    assert load_ssh_public_keys(pub) == "ssh-ed25519 AAAA1111 test1"

    assert normalize_runpod_gpu_id("RTX 4090") == "NVIDIA GeForce RTX 4090"
    assert normalize_runpod_gpu_id("RTX PRO 4500") == "NVIDIA RTX PRO 4500 Blackwell"
    assert normalize_vast_gpu_name("NVIDIA GeForce RTX 4090") == "RTX 4090"
    assert normalize_vast_gpu_name("NVIDIA RTX PRO 4500 Blackwell") == "RTX PRO 4500"

    assert extract_vast_ssh_endpoint(
        {
            "public_ipaddr": "203.0.113.10",
            "ports": {"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "45555"}]},
            "ssh_host": "ssh3.vast.ai",
            "ssh_port": 18888,
        }
    ) == ("203.0.113.10", 45555)
    assert extract_vast_ssh_endpoint({"ssh_host": "ssh3.vast.ai", "ssh_port": 18888}) == (
        "ssh3.vast.ai",
        18888,
    )

    svc, rp_tp, v_tp, _, _ = _make_service(
        tmp_path,
        runpod_api_key="RP_SECRET_999",
        vast_api_key="VAST_SECRET_888",
    )
    rp_tp.raise_with_secret = "RP_SECRET_999"
    v_tp.raise_with_secret = "VAST_SECRET_888"

    async def _run() -> None:
        with pytest.raises(ProviderAPIError) as rp_exc:
            await svc.account_status(provider="runpod")
        assert "RP_SECRET_999" not in str(rp_exc.value)
        assert "[REDACTED]" in str(rp_exc.value)

        with pytest.raises(ProviderAPIError) as v_exc:
            await svc.account_status(provider="vast")
        assert "VAST_SECRET_888" not in str(v_exc.value)
        assert "[REDACTED]" in str(v_exc.value)

    anyio.run(_run)


def test_runpod_provision_fallback_and_min_vcpu_refusal(tmp_path: Path) -> None:
    svc, rp_tp, _, ssh_tp, _ = _make_service(tmp_path)
    rp_tp.ssh_port_delay_polls = 2
    ssh_tp.probe_ready_after = 2
    rp_tp.deploy_plan = {
        "NVIDIA GeForce RTX 4090": [{"error": "No instances available"}],
        "NVIDIA GeForce RTX 5090": [
            {"id": "rp-too-small", "vcpuCount": 8, "gpuDisplayName": "RTX 5090"}
        ],
        "NVIDIA RTX PRO 4500 Blackwell": [
            {
                "id": "rp-good-24vcpu",
                "vcpuCount": 24,
                "memoryInGb": 64,
                "costPerHr": 0.72,
                "gpuDisplayName": "RTX PRO 4500",
            }
        ],
    }

    async def _run() -> None:
        res = await svc.provision_pod(
            name="agudo2-rp",
            provider="runpod",
            gpu_prefs=["RTX 4090", "RTX 5090", "RTX PRO 4500"],
            min_vcpu=16,
            lease_minutes=20,
        )
        assert res["provider"] == "runpod"
        assert res["pod_id"] == "rp-good-24vcpu"
        assert res["pod_ref"] == "runpod:rp-good-24vcpu"
        assert res["vcpu_count"] == 24.0
        assert res["ssh_host"] == "194.68.245.55"
        assert res["ssh_port"] == 22444
        assert res["ssh_ready"] is True
        assert "rp-too-small" in rp_tp.terminate_calls
        assert "rp-too-small" not in rp_tp.pods
        assert all(call["minVcpuCount"] == 16 for call in rp_tp.deploy_calls)
        pub_envs = [e for e in rp_tp.deploy_calls[-1]["env"] if e["key"] == "PUBLIC_KEY"]
        assert len(pub_envs) == 1 and "ssh-ed25519" in pub_envs[0]["value"]

    anyio.run(_run)


def test_vast_find_gpus_and_cross_provider_price_sort(tmp_path: Path) -> None:
    svc, _, v_tp, _, _ = _make_service(tmp_path)

    async def _run() -> None:
        vast_eu = await svc.find_gpus(
            provider="vast",
            min_vcpu=16,
            min_ram_gb=40,
            region="EU",
            gpu_prefs=["NVIDIA GeForce RTX 4090", "RTX 5090"],
        )
        assert vast_eu["provider"] == "vast"
        assert vast_eu["count"] == 2
        assert vast_eu["offers"][0]["offer_id"] == "60470413"
        assert vast_eu["offers"][0]["price_hr"] == 0.34
        assert vast_eu["offers"][0]["region"] == "Frankfurt, DE"
        assert v_tp.bundle_queries[-1]["cpu_ram"] == {"gte": 40 * 1024}

        all_offers = await svc.find_gpus(provider="all", min_vcpu=16, min_ram_gb=40)
        assert set(all_offers["queried_providers"]) == {"runpod", "vast"}
        prices = [o["price_hr"] for o in all_offers["offers"]]
        assert prices == sorted(prices)
        assert all_offers["offers"][0]["provider"] == "vast"

    anyio.run(_run)


def test_vast_provision_fallback_ssh_keys_and_autorouting(tmp_path: Path) -> None:
    svc, _, v_tp, ssh_tp, _ = _make_service(tmp_path)
    v_tp.ask_errors["60470413"] = (400, {"success": False, "msg": "no_such_ask"})
    v_tp.ask_vcpu_override["63501220"] = 8.0

    async def _run() -> None:
        prov = await svc.provision_pod(
            name="agudo2-vast-train",
            provider="vast",
            gpu_prefs=["RTX 4090", "RTX 5090"],
            min_vcpu=16,
            min_ram_gb=40,
            lease_minutes=30,
        )
        assert prov["provider"] == "vast"
        assert prov["gpu"] == "RTX 5090"
        assert prov["vcpu_count"] == 24.0
        assert prov["ssh_host"] == "203.0.113.42"
        assert prov["ssh_port"] == 41234
        assert prov["ssh_ready"] is True
        assert "instance_api_key" not in prov
        assert len(v_tp.destroy_calls) == 1
        assert len(v_tp.account_ssh_keys) == 1
        assert len(v_tp.instance_ssh_keys[prov["pod_id"]]) == 1

        # Subsequent commands auto-route by bare pod_id
        pod_id = prov["pod_id"]
        res = await svc.run_remote(pod_id, "nvidia-smi")
        assert res["provider"] == "vast"
        assert ssh_tp.commands[-1][:2] == ("203.0.113.42", 41234)

        # Explicit offer_id provisioning via provider alias 'vast.ai'
        v_tp.ask_errors.clear()
        explicit = await svc.provision_pod(
            name="vast-explicit",
            provider="vast.ai",
            offer_id="60470413",
            lease_minutes=15,
            wait_for_ssh=False,
        )
        assert explicit["provider"] == "vast"
        assert v_tp.ask_calls[-1][0] == "60470413"

        # Delete via prefixed pod_ref
        del_res = await svc.delete_pod(f"vast:{pod_id}")
        assert del_res["provider"] == "vast"
        assert del_res["verified_deleted"] is True
        assert svc.leases.find_lease(pod_id, provider="vast") is None

    anyio.run(_run)


def test_multiprovider_lease_lifecycle_restart_retry_and_collision_safety(tmp_path: Path) -> None:
    clk = VirtualClock()
    rp_tp = FakeRunPodTransport()
    v_tp = FakeVastTransport()
    svc1, _, _, _, _ = _make_service(tmp_path, clock=clk, runpod_tp=rp_tp, vast_tp=v_tp)
    events: list[tuple[str, str]] = []

    async def _capture(level: str, msg: str) -> None:
        events.append((level, msg))

    svc1.notifier.add_listener(_capture)

    async def _run() -> None:
        rp_pod = await svc1.provision_pod(
            name="rp-1",
            provider="runpod",
            gpu_prefs=["RTX PRO 4500"],
            lease_minutes=20,
            wait_for_ssh=False,
        )
        vast_pod = await svc1.provision_pod(
            name="vast-1",
            provider="vast",
            offer_id="60470413",
            lease_minutes=10,
            wait_for_ssh=False,
        )

        # Extend RunPod lease (+10m via add_minutes), reset Vast lease (10m)
        clk.advance(5 * 60)
        ext = await svc1.renew_lease(rp_pod["pod_id"], add_minutes=10)
        assert ext["lease_remaining_s"] == pytest.approx(25 * 60)
        ren = await svc1.renew_lease(vast_pod["pod_id"], lease_minutes=10)
        assert ren["lease_remaining_s"] == pytest.approx(10 * 60)

        # Simulate restart into fresh GPUService reading same state.json
        svc2, _, _, _, _ = _make_service(tmp_path, clock=clk, runpod_tp=rp_tp, vast_tp=v_tp)
        svc2.notifier.add_listener(_capture)
        assert (await svc2.list_leases())["count"] == 2

        # Advance 11m -> Vast enters grace, RunPod still active (14m remaining)
        clk.advance(11 * 60)
        r1 = await svc2.reap_once()
        assert r1.grace_warned == [vast_pod["pod_ref"]]
        assert r1.terminated == []
        assert any("[vast]" in m and "BORROWED TIME" in m for _, m in events)

        # Second tick inside grace must not duplicate notification
        clk.advance(60)
        assert (await svc2.reap_once()).grace_warned == []

        # Advance past Vast grace while injecting transient Vast destroy failure -> retries next tick
        clk.advance(5 * 60)
        v_tp.destroy_error = RuntimeError("transient 503")
        r_err = await svc2.reap_once()
        assert vast_pod["pod_ref"] in r_err.errors
        assert svc2.leases.find_lease(vast_pod["pod_id"], provider="vast") is not None

        v_tp.destroy_error = None
        r_ok = await svc2.reap_once()
        assert r_ok.terminated == [vast_pod["pod_ref"]]
        assert vast_pod["pod_id"] in v_tp.destroy_calls
        assert rp_pod["pod_id"] in rp_tp.pods

        # Advance past RunPod lease + grace -> RunPod auto-terminated
        clk.advance(20 * 60)
        r_rp = await svc2.reap_once()
        assert r_rp.terminated == [rp_pod["pod_ref"]]
        assert rp_pod["pod_id"] in rp_tp.terminate_calls
        assert (await svc2.list_pods())["count"] == 0

        # Verify collision-free keying when two providers share identical pod_id
        store = svc2.leases
        store.create_lease("runpod", "shared-id", lease_minutes=10)
        store.create_lease("vast", "shared-id", lease_minutes=10)
        assert store.find_lease("shared-id", provider="runpod") is not None
        assert store.find_lease("shared-id", provider="vast") is not None
        with pytest.raises(ValueError, match="multiple providers"):
            store.find_lease("shared-id")

    anyio.run(_run)


def test_third_provider_extensibility_clore(tmp_path: Path) -> None:
    clore = FakeCloreProvider()
    svc, _, _, ssh_tp, clk = _make_service(tmp_path, extra_providers=[clore])

    async def _run() -> None:
        provs = svc.list_providers()
        assert {p["name"] for p in provs["providers"]} == {"runpod", "vast", "clore"}

        # Cheapest offer across all 3 providers is Clore at $0.29/hr
        offers = await svc.find_gpus(provider="all", min_vcpu=16)
        assert offers["offers"][0]["provider"] == "clore"
        assert offers["offers"][0]["price_hr"] == 0.29

        pod = await svc.provision_pod(name="clore-job", provider="clore", lease_minutes=10)
        assert pod["provider"] == "clore"
        assert pod["ssh_user"] == "ubuntu"

        # SSH uses provider's custom ssh_user='ubuntu'
        await svc.run_remote(pod["pod_id"], "whoami")
        assert ssh_tp.commands[-1][:3] == ("198.51.100.9", 30022, "ubuntu")

        # Reaper auto-terminates Clore instance after lease + grace
        clk.advance(16 * 60)
        reaped = await svc.reap_once()
        assert reaped.terminated == ["clore:clore-order-99"]
        assert clore.terminated == ["clore-order-99"]

    anyio.run(_run)


def test_sftp_upload_download_crlf_sync_and_remote_jobs(tmp_path: Path) -> None:
    svc, rp_tp, _, ssh_tp, _ = _make_service(tmp_path)
    rp_tp.add_pod(pod_id="rp-io", ssh_host="10.0.0.2", ssh_port=22022)
    repo = svc.config.repo_root

    (repo / "scripts" / "runpod").mkdir(parents=True)
    sh_file = repo / "scripts" / "runpod" / "bootstrap_pod.sh"
    sh_file.write_bytes(b"#!/usr/bin/env bash\r\necho hi\r\n")
    (repo / "rl").mkdir()
    (repo / "rl" / "model.py").write_bytes(b"def f():\r\n    return 1\r\n")
    (repo / ".git").mkdir()
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo / ".venv" / "Scripts").mkdir(parents=True)
    (repo / ".venv" / "Scripts" / "python.exe").write_bytes(b"exe")
    (repo / "runs" / "exp1").mkdir(parents=True)
    (repo / "runs" / "exp1" / "train.log").write_text("log\n", encoding="utf-8")
    (repo / "rl" / "__pycache__").mkdir()
    (repo / "rl" / "__pycache__" / "model.cpython-312.pyc").write_bytes(b"pyc")
    (repo / "dashboard" / "frontend" / "node_modules" / "pkg").mkdir(parents=True)
    (repo / "dashboard" / "frontend" / "node_modules" / "pkg" / "x.js").write_text("x", encoding="utf-8")
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")

    ckpt = tmp_path / "weights.pt"
    ckpt_bytes = b"PK\x00\x01\r\nBINARY\r\n\x00END"
    ckpt.write_bytes(ckpt_bytes)

    with pytest.raises(ValueError, match="escapes"):
        build_workspace_tar_gz(repo, ["../outside.txt"])

    def _exec_handler(host: str, port: int, command: str, cwd: str | None, timeout_s: float) -> RemoteCommandResult:
        if "setsid bash -c" in command:
            return RemoteCommandResult(exit_code=0, stdout="4321\n", stderr="")
        if "echo __ALIVE__=1" in command:
            return RemoteCommandResult(
                exit_code=0,
                stdout="__ALIVE__=1\n__PS__\n4321 python3 train.py\n__LOG__\nstep=100 sps=85000\n",
                stderr="",
            )
        if "__AGUDO_PID__" in command:
            return RemoteCommandResult(
                exit_code=0,
                stdout=(
                    "__AGUDO_PID__\nALIVE\n4321 python3 train.py\n"
                    "__AGUDO_PS__\n"
                    "4321 1 Ss 01:12 98.2 3.0 python3 -u scripts/train.py\n"
                    "9999 12 S 00:00 0.0 0.1 ps -eo pid=,ppid=,stat=,etime=,%cpu=,%mem=,args=\n"
                    "__AGUDO_LOG__\n__BYTES__=42\nstep=500 sps=92000\n"
                    "__AGUDO_GPU__\n0, NVIDIA GeForce RTX 4090, 88, 3420, 24564, 62, 245.10\n"
                ),
                stderr="",
            )
        return RemoteCommandResult(exit_code=0, stdout="hello-pod\n", stderr="")

    ssh_tp.exec_handler = _exec_handler

    async def _run() -> None:
        up = await svc.upload_files(
            "rp-io",
            [
                {"local": str(sh_file), "remote": "/workspace/agudo2/scripts/runpod/bootstrap_pod.sh"},
                {"local": str(ckpt), "remote": "/workspace/checkpoints/weights.pt"},
            ],
            fix_crlf=True,
        )
        assert up["count"] == 2
        assert ssh_tp.remote_files["/workspace/agudo2/scripts/runpod/bootstrap_pod.sh"] == b"#!/usr/bin/env bash\necho hi\n"
        assert ssh_tp.remote_files["/workspace/checkpoints/weights.pt"] == ckpt_bytes

        dl_target = tmp_path / "downloads" / "nested" / "weights.pt"
        await svc.download_files("rp-io", [{"remote": "/workspace/checkpoints/weights.pt", "local": str(dl_target)}])
        assert dl_target.read_bytes() == ckpt_bytes

        sync_res = await svc.sync_workspace("rp-io", paths=["."], remote_root="/workspace/agudo2")
        synced = set(sync_res["file_paths"])
        assert "scripts/runpod/bootstrap_pod.sh" in synced
        assert "rl/model.py" in synced
        assert all(not p.startswith((".git/", ".venv/", "runs/", "dashboard/frontend/node_modules/")) for p in synced)
        assert not any("__pycache__" in p or p == ".env" for p in synced)

        _, archive_bytes = ssh_tp.uploaded_archives[-1]
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tf:
            sh_member = tf.getmember("scripts/runpod/bootstrap_pod.sh")
            assert sh_member.mode & 0o777 == 0o755
            assert b"\r\n" not in tf.extractfile(sh_member).read()  # type: ignore[union-attr]

        assert (await svc.run_remote("rp-io", "echo hello-pod"))["stdout"] == "hello-pod\n"
        with pytest.raises(ValueError, match="Invalid environment variable"):
            await svc.launch_job("rp-io", "python3 train.py", "/workspace/runs/t.log", env={"1BAD": "x"})

        job = await svc.launch_job("rp-io", "python3 -u scripts/train.py", "/workspace/runs/t.log")
        assert job["pid"] == 4321 and job["alive"] is True

        st = await svc.job_status(
            "rp-io", pid=4321, process_pattern="scripts/train.py", log_path="/workspace/runs/t.log"
        )
        assert st["alive"] is True and st["log_bytes"] == 42 and len(st["matches"]) == 1
        assert st["gpus"][0]["name"] == "NVIDIA GeForce RTX 4090"

    anyio.run(_run)


def test_sync_workspace_defaults_gitignore_and_custom_exclude(tmp_path: Path) -> None:
    svc, rp_tp, _, ssh_tp, _ = _make_service(tmp_path)
    rp_tp.add_pod(pod_id="rp-ign", ssh_host="10.0.0.5", ssh_port=22025)
    repo = svc.config.repo_root

    # Root .gitignore + .gpuignore + nested .gitignore
    (repo / ".gitignore").write_text(
        "# comments ignored\n"
        "data/\n"
        "!player/vis/data/\n"
        "/root_only.txt\n"
        "*.generated\n"
        "*.py[cod]\n",
        encoding="utf-8",
    )
    (repo / ".gpuignore").write_text("heavy_assets/\n", encoding="utf-8")

    # sim_core source + Windows/Rust/C++ build artifacts
    (repo / "sim_core" / "src").mkdir(parents=True)
    (repo / "sim_core" / "src" / "lib.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")
    (repo / "sim_core" / "build" / "CMakeFiles").mkdir(parents=True)
    (repo / "sim_core" / "build" / "sim.lib").write_bytes(b"lib")
    (repo / "sim_core" / "build" / "sim.exp").write_bytes(b"exp")
    (repo / "sim_core" / "build" / "sim.exe.manifest").write_text("m", encoding="utf-8")
    (repo / "sim_core" / "v3" / "src").mkdir(parents=True)
    (repo / "sim_core" / "v3" / "src" / "lib.rs").write_text("pub fn f() {}\n", encoding="utf-8")
    (repo / "sim_core" / "v3" / "target" / "release").mkdir(parents=True)
    (repo / "sim_core" / "v3" / "target" / "release" / "crate.rlib").write_bytes(b"rlib")
    (repo / "sim_core" / "_sim_core_v3.pyd").write_bytes(b"pyd")
    (repo / "sim_core" / "_sim_core_v3.pyd.old").write_bytes(b"oldpyd")
    (repo / "sim_core" / "native.o").write_bytes(b"o")
    (repo / "sim_core" / "native.pdb").write_bytes(b"pdb")
    (repo / "sim_core" / "tests").mkdir(parents=True)
    (repo / "sim_core" / "tests" / "test_sim.cpp").write_text("// test\n", encoding="utf-8")

    # Root + nested gitignore & negation cases
    (repo / "root_only.txt").write_text("ignored at root\n", encoding="utf-8")
    (repo / "sub").mkdir()
    (repo / "sub" / "root_only.txt").write_text("kept in subdir\n", encoding="utf-8")
    (repo / "sub" / ".gitignore").write_text("/local_out/\n*.tmp\n", encoding="utf-8")
    (repo / "sub" / "local_out").mkdir()
    (repo / "sub" / "local_out" / "dump.txt").write_text("dump\n", encoding="utf-8")
    (repo / "sub" / "scratch.tmp").write_text("tmp\n", encoding="utf-8")
    (repo / "sub" / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "sub" / "auto.generated").write_text("gen\n", encoding="utf-8")
    (repo / "data").mkdir()
    (repo / "data" / "big.bin").write_bytes(b"0" * 1024)
    (repo / "player" / "vis" / "data").mkdir(parents=True)
    (repo / "player" / "vis" / "data" / "meta.json").write_text("{}\n", encoding="utf-8")
    (repo / "heavy_assets").mkdir()
    (repo / "heavy_assets" / "mesh.dat").write_bytes(b"mesh")
    (repo / "extra.bin").write_bytes(b"bin")
    (repo / "pkg.egg-info").mkdir()
    (repo / "pkg.egg-info" / "PKG-INFO").write_text("info\n", encoding="utf-8")

    # 1) Default sync with .gitignore + .gpuignore enabled
    _, meta_default = build_workspace_tar_gz(repo, ["."])
    synced = set(meta_default["file_paths"])
    assert "sim_core/src/lib.cpp" in synced
    assert "sim_core/v3/src/lib.rs" in synced
    assert "sim_core/tests/test_sim.cpp" in synced
    assert "sub/root_only.txt" in synced
    assert "sub/keep.py" in synced
    assert "player/vis/data/meta.json" in synced

    assert "root_only.txt" not in synced
    assert "sub/scratch.tmp" not in synced
    assert "sub/auto.generated" not in synced
    assert "sub/local_out/dump.txt" not in synced
    assert "data/big.bin" not in synced
    assert "heavy_assets/mesh.dat" not in synced
    assert "pkg.egg-info/PKG-INFO" not in synced
    assert not any(
        p.startswith(("sim_core/build/", "sim_core/v3/target/"))
        or p.endswith((".pyd", ".pyd.old", ".lib", ".exp", ".o", ".pdb", ".rlib", ".manifest"))
        for p in synced
    )
    assert "sim_core/build" in meta_default["excluded_dirs"]
    assert "sim_core/v3/target" in meta_default["excluded_dirs"]
    assert "data" in meta_default["excluded_dirs"]
    assert "heavy_assets" in meta_default["excluded_dirs"]

    # 2) Custom exclude patterns (including Windows backslashes, ** globs, and !negation override)
    _, meta_custom = build_workspace_tar_gz(
        repo,
        ["."],
        exclude=[r"sim_core\tests", "*.bin", "!sub/auto.generated"],
    )
    synced_custom = set(meta_custom["file_paths"])
    assert "sim_core/tests/test_sim.cpp" not in synced_custom
    assert "extra.bin" not in synced_custom
    assert "sub/auto.generated" in synced_custom
    assert "sim_core/src/lib.cpp" in synced_custom

    # 3) use_gitignore=False includes gitignored files while still excluding built-in build artifacts
    _, meta_no_gi = build_workspace_tar_gz(repo, ["."], use_gitignore=False)
    synced_no_gi = set(meta_no_gi["file_paths"])
    assert "data/big.bin" in synced_no_gi
    assert "root_only.txt" in synced_no_gi
    assert "heavy_assets/mesh.dat" in synced_no_gi
    assert "sim_core/v3/target/release/crate.rlib" not in synced_no_gi
    assert "sim_core/_sim_core_v3.pyd" not in synced_no_gi

    # 4) Service-level sync_workspace passes exclude & use_gitignore through cleanly
    async def _run() -> None:
        res = await svc.sync_workspace(
            "rp-ign",
            paths=["sim_core"],
            exclude=["sim_core/tests/**"],
            use_gitignore=True,
        )
        assert set(res["file_paths"]) == {"sim_core/src/lib.cpp", "sim_core/v3/src/lib.rs"}
        assert res["use_gitignore"] is True
        assert res["exclude_patterns"] == ["sim_core/tests/**"]
        assert "sim_core/build" in res["excluded_dirs"]
        assert "sim_core/v3/target" in res["excluded_dirs"]
        assert len(ssh_tp.uploaded_archives) == 1

    anyio.run(_run)


def test_lease_countdown_warnings_15_10_5_renew_short_and_coalesce(tmp_path: Path) -> None:
    clk = VirtualClock()
    svc, _, _, _, _ = _make_service(tmp_path, clock=clk)
    notices: list[tuple[str, str]] = []

    async def _capture(level: str, msg: str) -> None:
        notices.append((level, msg))

    svc.notifier.add_listener(_capture)

    async def _run() -> None:
        # 20m lease -> should notify at 15m, 10m, 5m remaining (never before 15m, never twice)
        pod = await svc.provision_pod(
            name="countdown-20m",
            provider="vast",
            offer_id="60470413",
            lease_minutes=20,
            wait_for_ssh=False,
        )
        pod_ref = pod["pod_ref"]

        # At t=0 (20m left) and t=4m (16m left): no warnings
        assert (await svc.reap_once()).expiry_warned == []
        clk.advance(4 * 60)
        assert (await svc.reap_once()).expiry_warned == []

        # At t=5m (15m left): 15m warning fires once
        clk.advance(60)
        r15 = await svc.reap_once()
        assert r15.expiry_warned == [(pod_ref, 15)]
        assert (await svc.reap_once()).expiry_warned == []
        assert "15m warning" in notices[-1][1] and "will be collected" in notices[-1][1]

        # At t=10m (10m left): 10m warning fires once
        clk.advance(5 * 60)
        r10 = await svc.reap_once()
        assert r10.expiry_warned == [(pod_ref, 10)]
        assert (await svc.reap_once()).expiry_warned == []
        assert "10m warning" in notices[-1][1]

        # Renew back to 20m -> resets notified warnings so 15m/10m/5m fire again!
        await svc.renew_lease(pod_ref, lease_minutes=20)
        clk.advance(5 * 60)
        assert (await svc.reap_once()).expiry_warned == [(pod_ref, 15)]
        clk.advance(5 * 60)
        assert (await svc.reap_once()).expiry_warned == [(pod_ref, 10)]
        clk.advance(5 * 60)
        assert (await svc.reap_once()).expiry_warned == [(pod_ref, 5)]
        assert "5m warning" in notices[-1][1]

        # Reload store across restart: 15, 10, 5 must stay marked so no duplicate on restart
        reloaded = LeaseStore(svc.config.state_path, clock=clk)  # type: ignore[arg-type]
        rec = reloaded.find_lease(pod["pod_id"], provider="vast")
        assert rec is not None and rec.notified_warning_minutes == [15, 10, 5]

        # Short 10m lease: stays silent at t=0 (10m left), only fires at 5m left
        short_pod = await svc.provision_pod(
            name="short-10m",
            provider="vast",
            offer_id="63501220",
            lease_minutes=10,
            wait_for_ssh=False,
        )
        short_ref = short_pod["pod_ref"]
        assert (await svc.reap_once()).expiry_warned == []
        clk.advance(5 * 60)
        r_short = await svc.reap_once()
        assert (short_ref, 5) in r_short.expiry_warned

        # Jump past multiple thresholds at once -> emits one coalesced warning for most urgent (5m)
        jump_pod = await svc.provision_pod(
            name="jump-20m",
            provider="vast",
            offer_id="70000001",
            lease_minutes=20,
            wait_for_ssh=False,
        )
        jump_ref = jump_pod["pod_ref"]
        clk.advance(16 * 60)
        r_jump = await svc.reap_once()
        assert (jump_ref, 5) in r_jump.expiry_warned
        assert (await svc.reap_once()).expiry_warned == []

    anyio.run(_run)


def test_mcp_protocol_multiprovider_tools_and_notifications(tmp_path: Path) -> None:
    clk = VirtualClock()
    svc, rp_tp, v_tp, _, _ = _make_service(tmp_path, clock=clk, reaper_interval_s=0.01)
    mcp, _ = build_mcp_server(service=svc)

    received_logs: list[tuple[str, str]] = []
    got_15m = anyio.Event()
    got_10m = anyio.Event()
    got_5m = anyio.Event()
    got_vast_grace = anyio.Event()
    got_vast_term = anyio.Event()

    async def _on_log(params: Any) -> None:
        msg = str(params.data)
        received_logs.append((str(params.level), msg))
        if "[vast]" in msg and "15m warning" in msg:
            got_15m.set()
        if "[vast]" in msg and "10m warning" in msg:
            got_10m.set()
        if "[vast]" in msg and "5m warning" in msg:
            got_5m.set()
        if "[vast]" in msg and "BORROWED TIME" in msg:
            got_vast_grace.set()
        if "[vast]" in msg and "AUTO-TERMINATED" in msg:
            got_vast_term.set()

    async def _run() -> None:
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            async with anyio.create_task_group() as tg:
                tg.start_soon(
                    mcp._lowlevel_server.run,  # noqa: SLF001
                    server_streams[0],
                    server_streams[1],
                    mcp._lowlevel_server.create_initialization_options(),  # noqa: SLF001
                )
                async with ClientSession(
                    client_streams[0],
                    client_streams[1],
                    logging_callback=_on_log,
                ) as session:
                    await session.initialize()
                    tools_res = await session.list_tools()
                    expected = {
                        "list_providers",
                        "account_status",
                        "find_gpus",
                        "provision_pod",
                        "list_pods",
                        "list_leases",
                        "renew_lease",
                        "attach_lease",
                        "set_grace_minutes",
                        "delete_pod",
                        "upload_files",
                        "download_files",
                        "sync_workspace",
                        "run_remote",
                        "launch_job",
                        "job_status",
                    }
                    assert expected == {t.name for t in tools_res.tools}

                    provs = json.loads((await session.call_tool("list_providers", {})).content[0].text)  # type: ignore[union-attr]
                    assert {p["name"] for p in provs["providers"]} == {"runpod", "vast"}

                    gpus = json.loads((await session.call_tool("find_gpus", {"provider": "all"})).content[0].text)  # type: ignore[union-attr]
                    assert gpus["offers"][0]["provider"] == "vast"

                    prov = await session.call_tool(
                        "provision_pod",
                        {
                            "name": "vast-mcp-e2e",
                            "provider": "vast",
                            "offer_id": "60470413",
                            "lease_minutes": 20,
                            "wait_for_ssh": False,
                        },
                    )
                    assert not prov.is_error
                    pod_id = json.loads(prov.content[0].text)["pod_id"]  # type: ignore[union-attr]

                    acct = json.loads((await session.call_tool("account_status", {})).content[0].text)  # type: ignore[union-attr]
                    assert acct["total_active_pods"] == 1
                    assert acct["providers"]["vast"]["active_pod_count"] == 1

                    # Advance through 15m -> 10m -> 5m -> grace -> auto-terminate live MCP notifications
                    clk.advance(5 * 60)
                    with anyio.fail_after(3.0):
                        await got_15m.wait()

                    clk.advance(5 * 60)
                    with anyio.fail_after(3.0):
                        await got_10m.wait()

                    clk.advance(5 * 60)
                    with anyio.fail_after(3.0):
                        await got_5m.wait()

                    clk.advance(6 * 60)
                    with anyio.fail_after(3.0):
                        await got_vast_grace.wait()

                    clk.advance(5 * 60)
                    with anyio.fail_after(3.0):
                        await got_vast_term.wait()

                    assert pod_id in v_tp.destroy_calls
                    pods_after = json.loads((await session.call_tool("list_pods", {})).content[0].text)  # type: ignore[union-attr]
                    assert pods_after["count"] == 0

                    # Attach + delete RunPod pod over MCP
                    rp_tp.add_pod(pod_id="rp-manual-1")
                    assert not (await session.call_tool("attach_lease", {"pod_id": "rp-manual-1", "provider": "runpod"})).is_error

                    # Exercise sync_workspace over MCP with exclude + use_gitignore params
                    (svc.config.repo_root / "sim_core" / "v3" / "src").mkdir(parents=True)
                    (svc.config.repo_root / "sim_core" / "v3" / "src" / "lib.rs").write_text("fn main() {}\n", encoding="utf-8")
                    (svc.config.repo_root / "sim_core" / "v3" / "target").mkdir(parents=True)
                    (svc.config.repo_root / "sim_core" / "v3" / "target" / "huge.rlib").write_bytes(b"huge")
                    (svc.config.repo_root / "sim_core" / "notes.tmp").write_text("tmp\n", encoding="utf-8")
                    sync_tool = await session.call_tool(
                        "sync_workspace",
                        {
                            "pod_id": "rp-manual-1",
                            "paths": ["sim_core"],
                            "exclude": ["*.tmp"],
                            "use_gitignore": True,
                        },
                    )
                    assert not sync_tool.is_error
                    sync_payload = json.loads(sync_tool.content[0].text)  # type: ignore[union-attr]
                    assert sync_payload["file_paths"] == ["sim_core/v3/src/lib.rs"]
                    assert "sim_core/v3/target" in sync_payload["excluded_dirs"]

                    del_res = json.loads((await session.call_tool("delete_pod", {"pod_id": "rp-manual-1"})).content[0].text)  # type: ignore[union-attr]
                    assert del_res["provider"] == "runpod" and del_res["verified_deleted"] is True

                    tg.cancel_scope.cancel()

        assert any(level == "warning" and "[vast]" in msg and "15m warning" in msg for level, msg in received_logs)
        assert any(level == "warning" and "[vast]" in msg and "10m warning" in msg for level, msg in received_logs)
        assert any(level == "warning" and "[vast]" in msg and "5m warning" in msg for level, msg in received_logs)
        assert any(level == "warning" and "[vast]" in msg and "BORROWED TIME" in msg for level, msg in received_logs)
        assert any(level == "warning" and "[vast]" in msg and "AUTO-TERMINATED" in msg for level, msg in received_logs)

    anyio.run(_run)


def test_paramiko_pkey_loads_ed25519_and_rsa(tmp_path: Path) -> None:
    import paramiko
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519

    ed_priv = ed25519.Ed25519PrivateKey.generate()
    ed_path = tmp_path / "id_ed25519_test"
    ed_path.write_bytes(
        ed_priv.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.OpenSSH,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    rsa_path = tmp_path / "id_rsa_test"
    paramiko.RSAKey.generate(2048).write_private_key_file(str(rsa_path))

    loaded = _load_candidate_pkeys([ed_path, rsa_path])
    assert [k.get_name() for k in loaded] == ["ssh-ed25519", "ssh-rsa"]


def test_stdio_subprocess_boots_and_lists_tools(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    state_file = tmp_path / "stdio_state.json"

    async def _run() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "tools.gpu_mcp"],
            cwd=str(repo_root),
            env={
                "PYTHONPATH": str(repo_root),
                "AGUDO2_REPO_ROOT": str(repo_root),
                "GPU_MCP_STATE_PATH": str(state_file),
                "PYTHONUNBUFFERED": "1",
            },
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                init_res = await session.initialize()
                assert init_res.server_info.name == "agudo2-gpu"
                tools_res = await session.list_tools()
                names = [t.name for t in tools_res.tools]
                assert len(names) == 16
                assert "list_providers" in names
                assert "provision_pod" in names
                assert "renew_lease" in names
                assert "delete_pod" in names

    anyio.run(_run)
