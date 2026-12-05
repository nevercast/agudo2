"""Unit and MCP integration tests for tools/runpod_mcp (mocked RunPod GraphQL & SSH)."""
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

from tools.runpod_mcp.config import RunPodConfig, load_api_key, load_ssh_public_keys
from tools.runpod_mcp.graphql import RunPodAPIError, RunPodClient
from tools.runpod_mcp.leases import LeaseStore
from tools.runpod_mcp.server import build_mcp_server
from tools.runpod_mcp.service import RunPodService, SessionNotifier
from tools.runpod_mcp.ssh import RemoteCommandResult, _load_candidate_pkeys, build_workspace_tar_gz


class VirtualClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now_ts = start

    def __call__(self) -> float:
        return self.now_ts

    def advance(self, seconds: float) -> float:
        self.now_ts += seconds
        return self.now_ts


class FakeRunPodTransport:
    """In-memory fake RunPod GraphQL server simulating account, GPUs, deploy, and terminate."""

    def __init__(self) -> None:
        self.balance = 25.50
        self.pods: dict[str, dict[str, Any]] = {}
        self.deploy_calls: list[dict[str, Any]] = []
        self.terminate_calls: list[str] = []
        self.get_pod_polls: dict[str, int] = {}
        self.deploy_plan: dict[str, list[dict[str, Any]]] = {}
        self.terminate_error: Exception | None = None
        self.ssh_port_delay_polls: int = 0
        self.raise_transport_with_secret: str | None = None
        self._pod_seq = 0

    def add_pod(
        self,
        *,
        pod_id: str,
        name: str = "existing-pod",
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

    async def post_json(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float,
    ) -> tuple[int, dict[str, Any]]:
        if self.raise_transport_with_secret:
            raise RuntimeError(f"boom auth={self.raise_transport_with_secret}")

        query = payload.get("query", "")
        variables = payload.get("variables") or {}

        if "myself" in query:
            spend = round(sum(float(p.get("costPerHr") or 0.0) for p in self.pods.values()), 4)
            return 200, {
                "data": {
                    "myself": {
                        "id": "user_test_123",
                        "clientBalance": self.balance,
                        "currentSpendPerHr": spend,
                        "pods": [copy.deepcopy(p) for p in self.pods.values()],
                    }
                }
            }

        if "gpuTypes" in query:
            assert "$gpuCount: Int!" in query
            min_vcpu = int(variables.get("minVcpu") or 1)
            gpu_types = [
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
            return 200, {"data": {"gpuTypes": gpu_types}}

        if "podFindAndDeployOnDemand" in query:
            inp = copy.deepcopy(variables["input"])
            self.deploy_calls.append(inp)
            gpu_id = inp["gpuTypeId"]
            plan = self.deploy_plan.get(gpu_id)
            if plan:
                step = plan.pop(0)
                if "error" in step:
                    return 200, {"errors": [{"message": step["error"]}]}
                pod_id = step.get("id") or f"pod-{self._next_seq()}"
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
                return 200, {"errors": [{"message": "There are no instances currently available"}]}

            pod_id = f"pod-{self._next_seq()}"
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

        return 400, {"errors": [{"message": f"Unhandled mock query: {query}"}]}

    def _next_seq(self) -> int:
        self._pod_seq += 1
        return self._pod_seq


class FakeSSHTransport:
    """In-memory mock SSH/SFTP server tracking uploaded files, archives, and commands."""

    def __init__(self) -> None:
        self.probe_attempts: int = 0
        self.probe_ready_after: int = 1
        self.remote_files: dict[str, bytes] = {}
        self.uploaded_archives: list[tuple[str, bytes]] = []
        self.commands: list[tuple[str, int, str, str | None]] = []
        self.exec_handler: Any = None

    async def probe(self, host: str, port: int, *, timeout_s: float = 10.0) -> bool:
        self.probe_attempts += 1
        return self.probe_attempts >= self.probe_ready_after

    async def exec_command(
        self,
        host: str,
        port: int,
        command: str,
        *,
        cwd: str | None = None,
        timeout_s: float = 60.0,
    ) -> RemoteCommandResult:
        self.commands.append((host, port, command, cwd))
        if self.exec_handler is not None:
            return self.exec_handler(host, port, command, cwd, timeout_s)
        return RemoteCommandResult(exit_code=0, stdout="", stderr="", timed_out=False, duration_s=0.01)

    async def upload_files(
        self,
        host: str,
        port: int,
        files: list[dict[str, str]],
        *,
        fix_crlf: bool = True,
    ) -> list[dict[str, Any]]:
        from tools.runpod_mcp.ssh import normalize_crlf_bytes, should_normalize_crlf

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
    ) -> RemoteCommandResult:
        self.uploaded_archives.append((remote_root, archive_bytes))
        return RemoteCommandResult(exit_code=0, stdout="extracted\n", stderr="", duration_s=0.02)


def _make_test_service(
    tmp_path: Path,
    *,
    clock: VirtualClock | None = None,
    transport: FakeRunPodTransport | None = None,
    ssh: FakeSSHTransport | None = None,
    reaper_interval_s: float = 0.05,
    api_key: str = "rpa_test_secret_value",
) -> tuple[RunPodService, FakeRunPodTransport, FakeSSHTransport, VirtualClock]:
    repo_root = tmp_path / "repo"
    repo_root.mkdir(parents=True, exist_ok=True)
    pub_key = tmp_path / "test_key.pub"
    pub_key.write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey agudo2-test\n", encoding="utf-8")

    cfg = RunPodConfig(
        repo_root=repo_root,
        state_path=tmp_path / "state.json",
        ssh_pubkey_path=pub_key,
        reaper_interval_s=reaper_interval_s,
        ssh_ready_timeout_s=5.0,
        ssh_poll_interval_s=0.0,
        launch_verify_delay_s=0.0,
    )
    clk = clock or VirtualClock()
    tp = transport or FakeRunPodTransport()
    ssh_tp = ssh or FakeSSHTransport()
    client = RunPodClient(api_key_provider=lambda: api_key, transport=tp)
    leases = LeaseStore(
        cfg.state_path,  # type: ignore[arg-type]
        default_grace_minutes=cfg.default_grace_minutes,
        default_lease_minutes=cfg.default_lease_minutes,
        max_lease_minutes=cfg.max_lease_minutes,
        clock=clk,
    )

    async def _noop_sleep(_: float) -> None:
        await anyio.lowlevel.checkpoint()

    svc = RunPodService(
        config=cfg,
        client=client,
        leases=leases,
        ssh=ssh_tp,
        notifier=SessionNotifier(),
        sleep_fn=_noop_sleep,
    )
    return svc, tp, ssh_tp, clk


def test_api_key_loading_and_secret_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_toml = tmp_path / "config.toml"
    cfg_toml.write_text('apikey = "secret_from_toml_123"\n', encoding="utf-8")

    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    assert load_api_key(cfg_toml) == "secret_from_toml_123"

    monkeypatch.setenv("RUNPOD_API_KEY", "secret_from_env_456")
    assert load_api_key(cfg_toml) == "secret_from_env_456"

    pub = tmp_path / "id_test.pub"
    pub.write_text("ssh-ed25519 AAAA1111 test1\n# comment\nssh-ed25519 AAAA1111 test1\n", encoding="utf-8")
    assert load_ssh_public_keys(pub) == "ssh-ed25519 AAAA1111 test1"

    svc, tp, _, _ = _make_test_service(tmp_path, api_key="SUPER_SECRET_API_KEY_999")
    tp.raise_transport_with_secret = "SUPER_SECRET_API_KEY_999"

    async def _run() -> None:
        with pytest.raises(RunPodAPIError) as exc_info:
            await svc.account_status()
        assert "SUPER_SECRET_API_KEY_999" not in str(exc_info.value)
        assert "[REDACTED]" in str(exc_info.value)

    anyio.run(_run)


def test_provision_pod_fallback_and_min_vcpu_refusal(tmp_path: Path) -> None:
    svc, tp, ssh_tp, _ = _make_test_service(tmp_path)
    tp.ssh_port_delay_polls = 2
    ssh_tp.probe_ready_after = 2
    tp.deploy_plan = {
        # Candidate 1 fails with stock error
        "NVIDIA GeForce RTX 4090": [{"error": "No instances available"}],
        # Candidate 2 returns under-spec pod (8 vCPU < 16) -> must be terminated and skipped!
        "NVIDIA GeForce RTX 5090": [
            {"id": "pod-too-small", "vcpuCount": 8, "gpuDisplayName": "RTX 5090"}
        ],
        # Candidate 3 succeeds with 24 vCPU
        "NVIDIA RTX PRO 4500 Blackwell": [
            {
                "id": "pod-good-24vcpu",
                "vcpuCount": 24,
                "memoryInGb": 64,
                "costPerHr": 0.72,
                "gpuDisplayName": "RTX PRO 4500",
            }
        ],
    }

    async def _run() -> None:
        res = await svc.provision_pod(name="agudo2-test", min_vcpu=16, lease_minutes=20)
        assert res["pod_id"] == "pod-good-24vcpu"
        assert res["vcpu_count"] == 24
        assert res["ssh_host"] == "194.68.245.55"
        assert res["ssh_port"] == 22444
        assert res["ssh_ready"] is True
        assert res["lease_minutes"] == 20
        assert res["grace_minutes"] == 5

        # Under-spec pod was automatically terminated and never kept
        assert "pod-too-small" in tp.terminate_calls
        assert "pod-too-small" not in tp.pods
        assert "pod-good-24vcpu" in tp.pods
        assert len(res["attempts"]) == 2
        assert all(call["minVcpuCount"] == 16 for call in tp.deploy_calls)
        # PUBLIC_KEY and default RunPod telemetry secrets injected
        env_map = {e["key"]: e["value"] for e in tp.deploy_calls[-1]["env"]}
        assert "ssh-ed25519" in env_map["PUBLIC_KEY"]
        assert env_map["AGUDO_TELEMETRY_URL"] == "{{ RUNPOD_SECRET_AGUDO_TELEMETRY_URL }}"
        assert env_map["AGUDO_INGEST_TOKEN"] == "{{ RUNPOD_SECRET_AGUDO_INGEST_TOKEN }}"

    anyio.run(_run)


def test_lease_lifecycle_renew_grace_notify_and_auto_reap(tmp_path: Path) -> None:
    svc, tp, _, clk = _make_test_service(tmp_path)
    events: list[tuple[str, str]] = []

    async def _capture(level: str, msg: str) -> None:
        events.append((level, msg))

    svc.notifier.add_listener(_capture)

    async def _run() -> None:
        pod = await svc.provision_pod(
            name="lease-test",
            gpu_prefs=["NVIDIA RTX PRO 4500 Blackwell"],
            lease_minutes=20,
            wait_for_ssh=False,
        )
        pod_id = pod["pod_id"]

        # 15 minutes pass -> 5 min remaining, not in grace
        clk.advance(15 * 60)
        reap_1 = await svc.reap_once()
        assert reap_1.grace_warned == []
        assert reap_1.terminated == []

        # Renew with lease_minutes=20 -> resets lock to t + 20m
        renewed = await svc.renew_lease(pod_id, lease_minutes=20)
        assert renewed["lease_remaining_s"] == pytest.approx(20 * 60)
        assert renewed["in_grace"] is False
        assert renewed["grace_notified"] is False

        # Extend with add_minutes=10 -> t + 30m
        extended = await svc.renew_lease(pod_id, add_minutes=10)
        assert extended["lease_remaining_s"] == pytest.approx(30 * 60)

        # Advance 31 minutes -> enters 5-min grace period ("borrowed time")
        clk.advance(31 * 60)
        reap_2 = await svc.reap_once()
        assert reap_2.grace_warned == [pod_id]
        assert reap_2.terminated == []
        assert pod_id in tp.pods
        assert len(events) == 1
        assert events[0][0] == "warning"
        assert "BORROWED TIME" in events[0][1]

        # Another tick inside grace must NOT spam duplicate notifications
        clk.advance(60)
        reap_3 = await svc.reap_once()
        assert reap_3.grace_warned == []
        assert reap_3.terminated == []
        assert len(events) == 1

        pods_view = await svc.list_pods()
        assert pods_view["pods"][0]["in_grace"] is True
        assert pods_view["pods"][0]["grace_notified"] is True
        assert pods_view["pods"][0]["grace_remaining_s"] == pytest.approx(3 * 60)

        # Advance past grace_expires_at -> unconditional podTerminate + cleanup
        clk.advance(4 * 60)
        reap_4 = await svc.reap_once()
        assert reap_4.terminated == [pod_id]
        assert pod_id not in tp.pods
        assert svc.leases.get_lease(pod_id) is None
        assert len(events) == 2
        assert "AUTO-TERMINATED" in events[1][1]

    anyio.run(_run)


def test_lease_persists_across_restart_and_retries_on_terminate_error(tmp_path: Path) -> None:
    clk = VirtualClock()
    tp = FakeRunPodTransport()
    svc1, _, _, _ = _make_test_service(tmp_path, clock=clk, transport=tp)

    async def _run() -> None:
        pod = await svc1.provision_pod(
            name="restart-test",
            gpu_prefs=["NVIDIA RTX PRO 4500 Blackwell"],
            lease_minutes=10,
            wait_for_ssh=False,
        )
        pod_id = pod["pod_id"]

        # Simulate server restart after lease + grace have already expired
        clk.advance(16 * 60)
        svc2, _, _, _ = _make_test_service(tmp_path, clock=clk, transport=tp)
        loaded = await svc2.list_leases()
        assert loaded["count"] == 1
        assert loaded["leases"][0]["pod_id"] == pod_id
        assert loaded["leases"][0]["grace_expired"] is True

        # Transient API failure during reap must preserve lease so next tick retries
        tp.terminate_error = RuntimeError("temporary 503")
        reap_err = await svc2.reap_once()
        assert pod_id in reap_err.errors
        assert svc2.leases.get_lease(pod_id) is not None
        assert svc2.leases.get_lease(pod_id).last_error is not None  # type: ignore[union-attr]

        # Recovery on next tick deletes pod & cleans up state.json
        tp.terminate_error = None
        reap_ok = await svc2.reap_once()
        assert reap_ok.terminated == [pod_id]
        assert pod_id not in tp.pods
        assert svc2.leases.get_lease(pod_id) is None

    anyio.run(_run)


def test_attach_lease_set_grace_and_delete_pod(tmp_path: Path) -> None:
    svc, tp, _, clk = _make_test_service(tmp_path)
    tp.add_pod(pod_id="preexisting-pod-1", name="manual-pod")

    async def _run() -> None:
        attached = await svc.attach_lease("preexisting-pod-1", lease_minutes=15)
        assert attached["pod_id"] == "preexisting-pod-1"
        assert attached["lease_remaining_s"] == pytest.approx(15 * 60)

        updated = await svc.set_grace_minutes(2)
        assert updated["grace_minutes"] == 2
        assert updated["leases"][0]["grace_remaining_s"] == pytest.approx(17 * 60)

        clk.advance(18 * 60)
        summary = await svc.reap_once()
        assert summary.terminated == ["preexisting-pod-1"]

        # Explicit delete_pod on an already-absent pod verifies active_pod_count == 0
        tp.add_pod(pod_id="explicit-del", name="del-me")
        await svc.attach_lease("explicit-del", lease_minutes=10)
        del_res = await svc.delete_pod("explicit-del")
        assert del_res["terminated"] is True
        assert del_res["verified_deleted"] is True
        assert del_res["active_pod_count"] == 0
        assert svc.leases.get_lease("explicit-del") is None

    anyio.run(_run)


def test_sftp_upload_download_crlf_and_workspace_sync(tmp_path: Path) -> None:
    svc, tp, ssh_tp, _ = _make_test_service(tmp_path)
    tp.add_pod(pod_id="pod-io", ssh_host="10.0.0.2", ssh_port=22022)
    repo = svc.config.repo_root

    # Populate sample repo files + excluded artifacts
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

    # Binary file containing CRLF bytes + NUL must NOT be altered on upload_files
    ckpt = tmp_path / "weights.pt"
    ckpt_bytes = b"PK\x00\x01\r\nBINARY\r\n\x00END"
    ckpt.write_bytes(ckpt_bytes)

    # Path traversal must be rejected
    with pytest.raises(ValueError, match="escapes"):
        build_workspace_tar_gz(repo, ["../outside.txt"])

    async def _run() -> None:
        up_res = await svc.upload_files(
            "pod-io",
            [
                {"local": str(sh_file), "remote": "/workspace/agudo2/scripts/runpod/bootstrap_pod.sh"},
                {"local": str(ckpt), "remote": "/workspace/checkpoints/weights.pt"},
            ],
            fix_crlf=True,
        )
        assert up_res["count"] == 2
        assert ssh_tp.remote_files["/workspace/agudo2/scripts/runpod/bootstrap_pod.sh"] == b"#!/usr/bin/env bash\necho hi\n"
        assert ssh_tp.remote_files["/workspace/checkpoints/weights.pt"] == ckpt_bytes

        dl_target = tmp_path / "downloads" / "nested" / "weights.pt"
        dl_res = await svc.download_files(
            "pod-io",
            [{"remote": "/workspace/checkpoints/weights.pt", "local": str(dl_target)}],
        )
        assert dl_res["count"] == 1
        assert dl_target.read_bytes() == ckpt_bytes

        sync_res = await svc.sync_workspace("pod-io", paths=["."], remote_root="/workspace/agudo2")
        synced = set(sync_res["file_paths"])
        assert "scripts/runpod/bootstrap_pod.sh" in synced
        assert "rl/model.py" in synced
        assert "scripts/runpod/bootstrap_pod.sh" in sync_res["crlf_normalized_files"]
        assert all(not p.startswith((".git/", ".venv/", "runs/", "dashboard/frontend/node_modules/")) for p in synced)
        assert not any("__pycache__" in p or p == ".env" for p in synced)

        # Inspect generated tar archive directly
        _, archive_bytes = ssh_tp.uploaded_archives[-1]
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tf:
            sh_member = tf.getmember("scripts/runpod/bootstrap_pod.sh")
            assert sh_member.mode & 0o777 == 0o755
            sh_content = tf.extractfile(sh_member).read()  # type: ignore[union-attr]
            assert b"\r\n" not in sh_content

    anyio.run(_run)


def test_run_remote_launch_job_and_job_status(tmp_path: Path) -> None:
    svc, tp, ssh_tp, _ = _make_test_service(tmp_path)
    tp.add_pod(pod_id="pod-job", ssh_host="10.0.0.3", ssh_port=22033)

    def _exec_handler(host: str, port: int, command: str, cwd: str | None, timeout_s: float) -> RemoteCommandResult:
        if "setsid bash -c" in command:
            return RemoteCommandResult(exit_code=0, stdout="4321\n", stderr="")
        if "echo __ALIVE__=1" in command:
            return RemoteCommandResult(
                exit_code=0,
                stdout="__ALIVE__=1\n__PS__\n 4321 1 Ss 00:03 95.0 2.1 python3 -u scripts/train.py\n__LOG__\nstep=100 sps=85000\n",
                stderr="",
            )
        if "__AGUDO_PID__" in command:
            return RemoteCommandResult(
                exit_code=0,
                stdout=(
                    "__AGUDO_PID__\nALIVE\n4321 1 Ss 01:12 98.2 3.0 python3 -u scripts/train.py\n"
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
        r = await svc.run_remote("pod-job", "echo hello-pod", cwd="/workspace/agudo2")
        assert r["exit_code"] == 0
        assert r["stdout"] == "hello-pod\n"

        with pytest.raises(ValueError, match="Invalid environment variable"):
            await svc.launch_job("pod-job", "python3 train.py", "/workspace/runs/t.log", env={"1BAD": "x"})

        job = await svc.launch_job(
            "pod-job",
            "python3 -u scripts/train.py",
            "/workspace/runs/t.log",
            env={"CUDA_VISIBLE_DEVICES": "0"},
        )
        assert job["pid"] == 4321
        assert job["alive"] is True
        assert "sps=85000" in job["initial_log"]

        status = await svc.job_status(
            "pod-job",
            pid=4321,
            process_pattern="scripts/train.py",
            log_path="/workspace/runs/t.log",
            tail_lines=20,
        )
        assert status["alive"] is True
        assert status["log_bytes"] == 42
        assert "sps=92000" in (status["log_tail"] or "")
        assert len(status["matches"]) == 1
        assert status["gpus"][0]["name"] == "NVIDIA GeForce RTX 4090"

    anyio.run(_run)


def test_mcp_protocol_tools_and_background_grace_notifications(tmp_path: Path) -> None:
    clk = VirtualClock()
    tp = FakeRunPodTransport()
    svc, _, _, _ = _make_test_service(tmp_path, clock=clk, transport=tp, reaper_interval_s=0.01)
    mcp, _ = build_mcp_server(service=svc)

    received_logs: list[tuple[str, str]] = []
    got_grace = anyio.Event()
    got_terminated = anyio.Event()

    async def _on_log(params: Any) -> None:
        msg = str(params.data)
        received_logs.append((str(params.level), msg))
        if "BORROWED TIME" in msg:
            got_grace.set()
        if "AUTO-TERMINATED" in msg:
            got_terminated.set()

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
                    tool_names = {t.name for t in tools_res.tools}
                    expected = {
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
                    assert expected.issubset(tool_names)

                    prov = await session.call_tool(
                        "provision_pod",
                        {
                            "name": "mcp-e2e-pod",
                            "gpu_prefs": ["NVIDIA RTX PRO 4500 Blackwell"],
                            "lease_minutes": 10,
                            "wait_for_ssh": False,
                        },
                    )
                    assert not prov.is_error
                    payload = json.loads(prov.content[0].text)  # type: ignore[union-attr]
                    pod_id = payload["pod_id"]

                    # Exercise read/write/SSH/lease tools over MCP protocol
                    acct = await session.call_tool("account_status", {})
                    assert not acct.is_error
                    assert json.loads(acct.content[0].text)["active_pod_count"] == 1  # type: ignore[union-attr]

                    gpus = await session.call_tool("find_gpus", {"min_vcpu": 16, "data_center": "EU-RO-1"})
                    assert not gpus.is_error
                    assert json.loads(gpus.content[0].text)["count"] >= 1  # type: ignore[union-attr]

                    renewed = await session.call_tool("renew_lease", {"pod_id": pod_id, "lease_minutes": 10})
                    assert not renewed.is_error
                    assert json.loads(renewed.content[0].text)["lease_minutes"] == 10  # type: ignore[union-attr]

                    leases_res = await session.call_tool("list_leases", {})
                    assert not leases_res.is_error
                    assert json.loads(leases_res.content[0].text)["count"] == 1  # type: ignore[union-attr]

                    grace_res = await session.call_tool("set_grace_minutes", {"grace_minutes": 5})
                    assert not grace_res.is_error

                    # Populate SSH endpoint so remote tools succeed over MCP
                    tp.pods[pod_id]["runtime"] = {
                        "uptimeInSeconds": 30,
                        "ports": [
                            {"ip": "10.0.0.9", "isIpPublic": True, "privatePort": 22, "publicPort": 22999, "type": "tcp"}
                        ],
                    }
                    sample_local = tmp_path / "sample.sh"
                    sample_local.write_bytes(b"#!/usr/bin/env bash\r\necho ok\r\n")
                    up_call = await session.call_tool(
                        "upload_files",
                        {
                            "pod_id": pod_id,
                            "files": [{"local": str(sample_local), "remote": "/workspace/sample.sh"}],
                        },
                    )
                    assert not up_call.is_error
                    dl_local = tmp_path / "dl" / "sample.sh"
                    dl_call = await session.call_tool(
                        "download_files",
                        {
                            "pod_id": pod_id,
                            "files": [{"remote": "/workspace/sample.sh", "local": str(dl_local)}],
                        },
                    )
                    assert not dl_call.is_error
                    assert dl_local.read_bytes() == b"#!/usr/bin/env bash\necho ok\n"

                    (svc.config.repo_root / "README.md").write_text("hi\n", encoding="utf-8")
                    sync_call = await session.call_tool("sync_workspace", {"pod_id": pod_id, "paths": ["README.md"]})
                    assert not sync_call.is_error
                    assert json.loads(sync_call.content[0].text)["files_synced"] == 1  # type: ignore[union-attr]

                    run_call = await session.call_tool("run_remote", {"pod_id": pod_id, "command": "echo hi"})
                    assert not run_call.is_error

                    # Configure SSH mock for launch_job / job_status over MCP
                    def _mcp_exec_handler(
                        host: str, port: int, command: str, cwd: str | None, timeout_s: float
                    ) -> RemoteCommandResult:
                        if "setsid bash -c" in command:
                            return RemoteCommandResult(exit_code=0, stdout="555\n", stderr="")
                        if "echo __ALIVE__=1" in command:
                            return RemoteCommandResult(
                                exit_code=0, stdout="__ALIVE__=1\n__PS__\n555\n__LOG__\nstarted\n", stderr=""
                            )
                        if "__AGUDO_PID__" in command:
                            return RemoteCommandResult(
                                exit_code=0,
                                stdout="__AGUDO_PID__\nALIVE\n555\n__AGUDO_LOG__\n__BYTES__=8\nstarted\n__AGUDO_GPU__\n",
                                stderr="",
                            )
                        return RemoteCommandResult(exit_code=0, stdout="ok\n", stderr="")

                    svc.ssh.exec_handler = _mcp_exec_handler  # type: ignore[attr-defined]
                    lj_call = await session.call_tool(
                        "launch_job",
                        {"pod_id": pod_id, "command": "python3 train.py", "log_path": "/workspace/runs/t.log"},
                    )
                    assert not lj_call.is_error
                    assert json.loads(lj_call.content[0].text)["pid"] == 555  # type: ignore[union-attr]

                    js_call = await session.call_tool(
                        "job_status",
                        {"pod_id": pod_id, "pid": 555, "log_path": "/workspace/runs/t.log"},
                    )
                    assert not js_call.is_error
                    assert json.loads(js_call.content[0].text)["alive"] is True  # type: ignore[union-attr]

                    # Advance past 10m lease into 5m grace -> background reaper emits MCP notification
                    clk.advance(11 * 60)
                    with anyio.fail_after(3.0):
                        await got_grace.wait()

                    # Advance past grace_expires_at -> background reaper terminates pod & notifies
                    clk.advance(5 * 60)
                    with anyio.fail_after(3.0):
                        await got_terminated.wait()

                    pods_after = await session.call_tool("list_pods", {})
                    pods_payload = json.loads(pods_after.content[0].text)  # type: ignore[union-attr]
                    assert pods_payload["count"] == 0
                    assert pod_id in tp.terminate_calls

                    # Test attach_lease + delete_pod over MCP
                    tp.add_pod(pod_id="pod-attach-del")
                    att_call = await session.call_tool("attach_lease", {"pod_id": "pod-attach-del", "lease_minutes": 5})
                    assert not att_call.is_error
                    del_call = await session.call_tool("delete_pod", {"pod_id": "pod-attach-del"})
                    assert not del_call.is_error
                    assert json.loads(del_call.content[0].text)["active_pod_count"] == 0  # type: ignore[union-attr]

                    tg.cancel_scope.cancel()

        assert any(level == "warning" and "BORROWED TIME" in msg for level, msg in received_logs)
        assert any(level == "warning" and "AUTO-TERMINATED" in msg for level, msg in received_logs)

    anyio.run(_run)


def test_paramiko_pkey_from_path_loads_ed25519_and_rsa(tmp_path: Path) -> None:
    import paramiko
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519

    ed_priv = ed25519.Ed25519PrivateKey.generate()
    ed_pem = ed_priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.OpenSSH,
        encryption_algorithm=serialization.NoEncryption(),
    )
    ed_path = tmp_path / "id_ed25519_test"
    ed_path.write_bytes(ed_pem)

    rsa_key = paramiko.RSAKey.generate(2048)
    rsa_path = tmp_path / "id_rsa_test"
    rsa_key.write_private_key_file(str(rsa_path))

    loaded = _load_candidate_pkeys([ed_path, rsa_path])
    assert [k.get_name() for k in loaded] == ["ssh-ed25519", "ssh-rsa"]


def test_stdio_subprocess_boots_and_lists_tools(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    state_file = tmp_path / "stdio_state.json"

    async def _run() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "tools.runpod_mcp"],
            cwd=str(repo_root),
            env={
                "PYTHONPATH": str(repo_root),
                "AGUDO2_REPO_ROOT": str(repo_root),
                "RUNPOD_MCP_STATE_PATH": str(state_file),
                "PYTHONUNBUFFERED": "1",
            },
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                init_res = await session.initialize()
                assert init_res.server_info.name == "agudo2-runpod"
                tools_res = await session.list_tools()
                names = [t.name for t in tools_res.tools]
                assert len(names) == 15
                assert "provision_pod" in names
                assert "renew_lease" in names
                assert "delete_pod" in names

    anyio.run(_run)
