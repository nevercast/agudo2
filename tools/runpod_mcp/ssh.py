"""Pure-Python Paramiko SSH/SFTP transport and tar.gz workspace archiver."""
from __future__ import annotations

import io
import os
import posixpath
import shlex
import tarfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import anyio
import paramiko

from tools.runpod_mcp.config import discover_private_keys

EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "runs",
        "__pycache__",
        "node_modules",
        ".pytest_cache",
        ".ruff_cache",
        "wandb",
        "checkpoints",
        "bin",
        "build",
    }
)

EXCLUDED_REL_PREFIXES: tuple[str, ...] = (
    "sim_core/build",
    "dashboard/frontend/node_modules",
    "dashboard/frontend/dist",
)

EXCLUDED_FILE_SUFFIXES: frozenset[str] = frozenset(
    {".pyc", ".pyo", ".pyd", ".so", ".dll", ".exe", ".obj", ".o", ".a", ".lib", ".exp"}
)

EXCLUDED_FILENAMES: frozenset[str] = frozenset({"agudo-main.zip", ".DS_Store", "Thumbs.db"})

TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".sh",
        ".bash",
        ".py",
        ".yaml",
        ".yml",
        ".toml",
        ".json",
        ".md",
        ".txt",
        ".cfg",
        ".ini",
        ".cmake",
        ".cpp",
        ".cc",
        ".cxx",
        ".c",
        ".h",
        ".hpp",
        ".ps1",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".css",
        ".html",
        ".sql",
    }
)

TEXT_FILENAMES: frozenset[str] = frozenset({"CMakeLists.txt", "Dockerfile", "Makefile", ".gitignore", ".env.example"})

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pt",
        ".pth",
        ".ckpt",
        ".safetensors",
        ".onnx",
        ".bin",
        ".npy",
        ".npz",
        ".so",
        ".pyd",
        ".dll",
        ".exe",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".zst",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".mp4",
        ".wav",
        ".sqlite",
        ".db",
        ".replay",
        ".pdf",
        ".whl",
    }
)


class SSHError(RuntimeError):
    """Raised when SSH/SFTP connectivity or transfer fails."""


@dataclass(slots=True)
class RemoteCommandResult:
    """Result from executing a remote command over SSH."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "duration_s": round(self.duration_s, 3),
        }


def normalize_crlf_bytes(data: bytes) -> tuple[bytes, bool]:
    """Convert CRLF line endings to LF and return (bytes, changed)."""
    if b"\r\n" not in data:
        return data, False
    return data.replace(b"\r\n", b"\n"), True


def should_normalize_crlf(path: Path, data: bytes, *, sh_only: bool = False) -> bool:
    """Safely detect whether a file should undergo CRLF -> LF conversion."""
    if b"\x00" in data:
        return False
    suffix = path.suffix.lower()
    if sh_only:
        return suffix == ".sh"
    if suffix in BINARY_EXTENSIONS:
        return False
    if suffix in TEXT_EXTENSIONS or path.name in TEXT_FILENAMES:
        return True
    if suffix == "":
        try:
            data.decode("utf-8")
            return True
        except UnicodeDecodeError:
            return False
    return False


def _is_excluded_rel_path(rel_posix: str, is_dir: bool) -> bool:
    parts = [p for p in rel_posix.split("/") if p and p != "."]
    if not parts:
        return False
    dir_parts = parts if is_dir else parts[:-1]
    if any(part in EXCLUDED_DIR_NAMES for part in dir_parts):
        return True
    for prefix in EXCLUDED_REL_PREFIXES:
        if rel_posix == prefix or rel_posix.startswith(prefix + "/"):
            return True
    if is_dir:
        return parts[-1] in EXCLUDED_DIR_NAMES
    filename = parts[-1]
    if filename in EXCLUDED_FILENAMES:
        return True
    if filename == ".env" or (filename.startswith(".env.") and filename != ".env.example"):
        return True
    if rel_posix.startswith("tools/runpod_mcp/") and (
        filename == "state.json" or filename.startswith("state.json.") or filename.endswith(".state.json")
    ):
        return True
    if Path(filename).suffix.lower() in EXCLUDED_FILE_SUFFIXES:
        return True
    return False


def build_workspace_tar_gz(
    repo_root: Path,
    paths: list[str],
    *,
    fix_crlf: bool = True,
) -> tuple[bytes, dict[str, Any]]:
    """Build an in-memory .tar.gz archive of selected repo files/dirs for Linux upload."""
    root = repo_root.resolve()
    if not paths:
        raise ValueError("paths must contain at least one relative file or directory path.")

    collected: list[tuple[Path, str]] = []
    seen: set[str] = set()

    for raw_entry in paths:
        rel_input = Path(raw_entry)
        if rel_input.is_absolute():
            raise ValueError(f"Workspace path must be relative to repo_root: {raw_entry!r}")
        target = (root / rel_input).resolve()
        try:
            rel_base = target.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Path escapes repository root: {raw_entry!r}") from exc
        if not target.exists():
            raise FileNotFoundError(f"Workspace path does not exist: {raw_entry!r}")

        if target.is_file():
            rel_posix = rel_base.as_posix()
            if not _is_excluded_rel_path(rel_posix, is_dir=False) and rel_posix not in seen:
                seen.add(rel_posix)
                collected.append((target, rel_posix))
            continue

        for dirpath, dirnames, filenames in os.walk(target):
            cur_dir = Path(dirpath)
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                d_rel = (cur_dir / dname).resolve().relative_to(root).as_posix()
                if not _is_excluded_rel_path(d_rel, is_dir=True):
                    kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                fpath = cur_dir / fname
                if not fpath.is_file():
                    continue
                f_rel = fpath.resolve().relative_to(root).as_posix()
                if _is_excluded_rel_path(f_rel, is_dir=False) or f_rel in seen:
                    continue
                seen.add(f_rel)
                collected.append((fpath, f_rel))

    buf = io.BytesIO()
    crlf_normalized: list[str] = []
    total_raw_bytes = 0
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT) as tf:
        for file_path, rel_posix in collected:
            data = file_path.read_bytes()
            total_raw_bytes += len(data)
            is_sh = file_path.suffix.lower() == ".sh"
            if fix_crlf and should_normalize_crlf(file_path, data, sh_only=True):
                data, changed = normalize_crlf_bytes(data)
                if changed:
                    crlf_normalized.append(rel_posix)

            info = tarfile.TarInfo(name=rel_posix)
            info.size = len(data)
            info.mtime = int(file_path.stat().st_mtime)
            info.mode = 0o755 if is_sh else 0o644
            tf.addfile(info, io.BytesIO(data))

    archive_bytes = buf.getvalue()
    meta = {
        "files_synced": len(collected),
        "file_paths": [rel for _, rel in collected],
        "crlf_normalized_files": crlf_normalized,
        "raw_bytes": total_raw_bytes,
        "archive_bytes": len(archive_bytes),
    }
    return archive_bytes, meta


class SSHTransport(Protocol):
    """Async SSH + SFTP transport interface."""

    async def probe(self, host: str, port: int, *, timeout_s: float = 10.0) -> bool: ...

    async def exec_command(
        self,
        host: str,
        port: int,
        command: str,
        *,
        cwd: str | None = None,
        timeout_s: float = 60.0,
    ) -> RemoteCommandResult: ...

    async def upload_files(
        self,
        host: str,
        port: int,
        files: list[dict[str, str]],
        *,
        fix_crlf: bool = True,
    ) -> list[dict[str, Any]]: ...

    async def download_files(
        self,
        host: str,
        port: int,
        files: list[dict[str, str]],
    ) -> list[dict[str, Any]]: ...

    async def upload_archive(
        self,
        host: str,
        port: int,
        archive_bytes: bytes,
        remote_root: str,
    ) -> RemoteCommandResult: ...


def _load_candidate_pkeys(key_paths: list[Path]) -> list[paramiko.PKey]:
    loaded: list[paramiko.PKey] = []
    errors: list[str] = []
    for path in key_paths:
        try:
            loaded.append(paramiko.PKey.from_path(str(path)))
        except Exception as exc:
            errors.append(f"{path.name}: {type(exc).__name__}")
    if not loaded:
        detail = "; ".join(errors) if errors else "no key files found"
        raise SSHError(f"No usable SSH private key could be loaded ({detail}).")
    return loaded


def _connect_paramiko(
    host: str,
    port: int,
    *,
    username: str,
    explicit_key_path: Path | None,
    timeout_s: float,
) -> paramiko.SSHClient:
    key_paths = discover_private_keys(explicit_key_path)
    pkeys = _load_candidate_pkeys(key_paths)

    last_exc: Exception | None = None
    for pkey in pkeys:
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            client.connect(
                hostname=host,
                port=port,
                username=username,
                pkey=pkey,
                timeout=timeout_s,
                banner_timeout=timeout_s,
                auth_timeout=timeout_s,
                allow_agent=False,
                look_for_keys=False,
            )
            return client
        except Exception as exc:
            client.close()
            last_exc = exc

    raise SSHError(f"SSH connection/auth failed to {username}@{host}:{port}: {last_exc}") from last_exc


def _exec_channel(
    client: paramiko.SSHClient,
    command: str,
    *,
    cwd: str | None,
    timeout_s: float,
) -> RemoteCommandResult:
    full_cmd = f"cd {shlex.quote(cwd)} && {command}" if cwd else command
    wrapped = f"bash -c {shlex.quote(full_cmd)}"

    transport = client.get_transport()
    if transport is None or not transport.is_active():
        raise SSHError("SSH transport is not active.")
    channel = transport.open_session(timeout=timeout_s)
    t0 = time.monotonic()
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    timed_out = False
    try:
        channel.exec_command(wrapped)
        deadline = t0 + max(0.1, float(timeout_s))
        while True:
            did_work = False
            while channel.recv_ready():
                chunk = channel.recv(65536)
                if chunk:
                    stdout_chunks.append(chunk)
                    did_work = True
                else:
                    break
            while channel.recv_stderr_ready():
                chunk = channel.recv_stderr(65536)
                if chunk:
                    stderr_chunks.append(chunk)
                    did_work = True
                else:
                    break
            if (
                channel.exit_status_ready()
                and not channel.recv_ready()
                and not channel.recv_stderr_ready()
            ):
                break
            if time.monotonic() >= deadline:
                timed_out = True
                break
            if not did_work:
                time.sleep(0.03)

        if timed_out:
            exit_code = -1
        else:
            exit_code = channel.recv_exit_status()
            while channel.recv_ready():
                chunk = channel.recv(65536)
                if not chunk:
                    break
                stdout_chunks.append(chunk)
            while channel.recv_stderr_ready():
                chunk = channel.recv_stderr(65536)
                if not chunk:
                    break
                stderr_chunks.append(chunk)
    finally:
        channel.close()

    return RemoteCommandResult(
        exit_code=exit_code,
        stdout=b"".join(stdout_chunks).decode("utf-8", errors="replace"),
        stderr=b"".join(stderr_chunks).decode("utf-8", errors="replace"),
        timed_out=timed_out,
        duration_s=time.monotonic() - t0,
    )


def _sftp_mkdir_p(sftp: paramiko.SFTPClient, remote_dir: str) -> None:
    if not remote_dir or remote_dir == "/":
        return
    parts = [p for p in remote_dir.split("/") if p]
    cur = "/" if remote_dir.startswith("/") else ""
    for part in parts:
        cur = f"{cur}/{part}" if cur and cur != "/" else (f"/{part}" if cur == "/" else part)
        try:
            sftp.stat(cur)
        except OSError:
            try:
                sftp.mkdir(cur)
            except OSError:
                # Re-stat in case a parallel step created it
                sftp.stat(cur)


class ParamikoSSHTransport:
    """In-process Paramiko SSH/SFTP transport executed on worker threads."""

    def __init__(
        self,
        *,
        username: str = "root",
        explicit_key_path: Path | None = None,
        connect_timeout_s: float = 15.0,
    ) -> None:
        self.username = username
        self.explicit_key_path = explicit_key_path
        self.connect_timeout_s = connect_timeout_s

    def _connect(self, host: str, port: int, *, timeout_s: float | None = None) -> paramiko.SSHClient:
        return _connect_paramiko(
            host,
            port,
            username=self.username,
            explicit_key_path=self.explicit_key_path,
            timeout_s=timeout_s if timeout_s is not None else self.connect_timeout_s,
        )

    async def probe(self, host: str, port: int, *, timeout_s: float = 10.0) -> bool:
        def _run() -> bool:
            try:
                client = self._connect(host, port, timeout_s=timeout_s)
            except Exception:
                return False
            try:
                res = _exec_channel(client, "echo ready", cwd=None, timeout_s=timeout_s)
                return res.exit_code == 0 and "ready" in res.stdout
            except Exception:
                return False
            finally:
                client.close()

        return await anyio.to_thread.run_sync(_run)

    async def exec_command(
        self,
        host: str,
        port: int,
        command: str,
        *,
        cwd: str | None = None,
        timeout_s: float = 60.0,
    ) -> RemoteCommandResult:
        def _run() -> RemoteCommandResult:
            client = self._connect(host, port)
            try:
                return _exec_channel(client, command, cwd=cwd, timeout_s=timeout_s)
            finally:
                client.close()

        return await anyio.to_thread.run_sync(_run)

    async def upload_files(
        self,
        host: str,
        port: int,
        files: list[dict[str, str]],
        *,
        fix_crlf: bool = True,
    ) -> list[dict[str, Any]]:
        def _run() -> list[dict[str, Any]]:
            client = self._connect(host, port)
            results: list[dict[str, Any]] = []
            try:
                sftp = client.open_sftp()
                try:
                    for item in files:
                        local_path = Path(item["local"]).expanduser()
                        remote_path = str(item["remote"]).replace("\\", "/")
                        if not local_path.is_file():
                            raise FileNotFoundError(f"Local file does not exist: {local_path}")
                        data = local_path.read_bytes()
                        crlf_fixed = False
                        if fix_crlf and should_normalize_crlf(local_path, data, sh_only=False):
                            data, crlf_fixed = normalize_crlf_bytes(data)

                        remote_parent = posixpath.dirname(remote_path)
                        if remote_parent:
                            _sftp_mkdir_p(sftp, remote_parent)

                        with sftp.open(remote_path, "wb") as rf:
                            rf.write(data)
                        if local_path.suffix.lower() == ".sh":
                            sftp.chmod(remote_path, 0o755)
                        results.append(
                            {
                                "local": str(local_path),
                                "remote": remote_path,
                                "bytes": len(data),
                                "crlf_normalized": crlf_fixed,
                            }
                        )
                finally:
                    sftp.close()
            finally:
                client.close()
            return results

        return await anyio.to_thread.run_sync(_run)

    async def download_files(
        self,
        host: str,
        port: int,
        files: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        def _run() -> list[dict[str, Any]]:
            client = self._connect(host, port)
            results: list[dict[str, Any]] = []
            try:
                sftp = client.open_sftp()
                try:
                    for item in files:
                        remote_path = str(item["remote"]).replace("\\", "/")
                        local_path = Path(item["local"]).expanduser()
                        local_path.parent.mkdir(parents=True, exist_ok=True)
                        sftp.get(remote_path, str(local_path))
                        results.append(
                            {
                                "remote": remote_path,
                                "local": str(local_path),
                                "bytes": local_path.stat().st_size,
                            }
                        )
                finally:
                    sftp.close()
            finally:
                client.close()
            return results

        return await anyio.to_thread.run_sync(_run)

    async def upload_archive(
        self,
        host: str,
        port: int,
        archive_bytes: bytes,
        remote_root: str,
    ) -> RemoteCommandResult:
        def _run() -> RemoteCommandResult:
            remote_root_posix = remote_root.replace("\\", "/").rstrip("/") or "/"
            remote_tmp = f"/tmp/agudo2-sync-{uuid.uuid4().hex}.tar.gz"
            client = self._connect(host, port)
            try:
                sftp = client.open_sftp()
                try:
                    sftp.putfo(io.BytesIO(archive_bytes), remote_tmp)
                finally:
                    sftp.close()

                extract_cmd = (
                    f"mkdir -p {shlex.quote(remote_root_posix)} && "
                    f"tar -xzf {shlex.quote(remote_tmp)} -C {shlex.quote(remote_root_posix)} && "
                    f"rm -f {shlex.quote(remote_tmp)}"
                )
                return _exec_channel(client, extract_cmd, cwd=None, timeout_s=120.0)
            finally:
                client.close()

        return await anyio.to_thread.run_sync(_run)
