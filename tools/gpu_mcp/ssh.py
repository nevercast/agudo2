"""Pure-Python Paramiko SSH/SFTP transport and tar.gz workspace archiver."""
from __future__ import annotations

import io
import os
import posixpath
import re
import shlex
import tarfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import anyio
import paramiko

from tools.gpu_mcp.config import discover_private_keys

EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "runs",
        "__pycache__",
        "node_modules",
        ".pytest_cache",
        ".pytest-tmp",
        ".ruff_cache",
        ".mypy_cache",
        "wandb",
        "checkpoints",
        "bin",
        "build",
        "target",
        "CMakeFiles",
        ".vs",
        ".vscode",
        ".idea",
    }
)

EXCLUDED_REL_PREFIXES: tuple[str, ...] = (
    "sim_core/build",
    "sim_core/v3/target",
    "dashboard/frontend/node_modules",
    "dashboard/frontend/dist",
)

EXCLUDED_FILE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".pyd",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".obj",
        ".o",
        ".a",
        ".lib",
        ".exp",
        ".pdb",
        ".ilk",
        ".rlib",
        ".rmeta",
    }
)

EXCLUDED_BACKUP_WRAPPERS: frozenset[str] = frozenset({".old", ".bak", ".manifest"})

EXCLUDED_FILENAMES: frozenset[str] = frozenset({"agudo-main.zip", ".DS_Store", "Thumbs.db"})

TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".sh", ".bash", ".py", ".yaml", ".yml", ".toml", ".json", ".md", ".txt",
        ".cfg", ".ini", ".cmake", ".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".rs",
        ".ps1", ".ts", ".tsx", ".js", ".jsx", ".css", ".html", ".sql",
    }
)

TEXT_FILENAMES: frozenset[str] = frozenset(
    {"CMakeLists.txt", "Dockerfile", "Makefile", ".gitignore", ".gpuignore", ".env.example"}
)

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".bin", ".npy", ".npz",
        ".so", ".pyd", ".dll", ".exe", ".zip", ".tar", ".gz", ".bz2", ".xz", ".zst",
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".wav", ".sqlite", ".db",
        ".replay", ".pdf", ".whl",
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


def _is_default_excluded_rel_path(rel_posix: str, is_dir: bool) -> bool:
    parts = [p for p in rel_posix.split("/") if p and p != "."]
    if not parts:
        return False
    dir_parts = parts if is_dir else parts[:-1]
    if any(
        part in EXCLUDED_DIR_NAMES
        or part.endswith(".egg-info")
        or part.startswith("cmake-build-")
        for part in dir_parts
    ):
        return True
    for prefix in EXCLUDED_REL_PREFIXES:
        if rel_posix == prefix or rel_posix.startswith(prefix + "/"):
            return True
    if is_dir:
        return False
    filename = parts[-1]
    if filename in EXCLUDED_FILENAMES:
        return True
    if filename == ".env" or (filename.startswith(".env.") and filename != ".env.example"):
        return True
    if rel_posix.startswith("tools/gpu_mcp/") and (
        filename == "state.json" or filename.startswith("state.json.") or filename.endswith(".state.json")
    ):
        return True
    suffixes = [s.lower() for s in Path(filename).suffixes]
    if not suffixes:
        return False
    if suffixes[-1] in EXCLUDED_FILE_SUFFIXES:
        return True
    if len(suffixes) >= 2 and suffixes[-1] in EXCLUDED_BACKUP_WRAPPERS and suffixes[-2] in EXCLUDED_FILE_SUFFIXES:
        return True
    return False


def _gitignore_glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a gitignore-style glob pattern to a compiled anchored regex."""
    i = 0
    n = len(pattern)
    out: list[str] = ["^"]
    while i < n:
        ch = pattern[i]
        if ch == "\\" and i + 1 < n:
            out.append(re.escape(pattern[i + 1]))
            i += 2
        elif ch == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                # Handle ** segments: **/, /**, /**/, or bare **
                if i + 2 < n and pattern[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                elif i > 0 and pattern[i - 1] == "/" and i + 2 == n:
                    out.append(".*")
                    i += 2
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "[":
            j = i + 1
            if j < n and pattern[j] in ("!", "^"):
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                if pattern[j] == "\\" and j + 1 < n:
                    j += 2
                else:
                    j += 1
            if j >= n:
                out.append(r"\[")
                i += 1
            else:
                inner = pattern[i + 1 : j]
                if inner.startswith("!"):
                    inner = "^" + inner[1:]
                out.append("[" + inner + "]")
                i = j + 1
        else:
            out.append(re.escape(ch))
            i += 1
    out.append("$")
    return re.compile("".join(out))


@dataclass(frozen=True, slots=True)
class IgnoreRule:
    """Single compiled gitignore/exclude rule scoped to `base_dir` (POSIX rel path or '')."""

    raw: str
    base_dir: str
    regex: re.Pattern[str]
    negated: bool
    dir_only: bool
    anchored: bool

    def matches(self, rel_posix: str, *, is_dir: bool) -> bool:
        if self.dir_only and not is_dir:
            return False
        if self.base_dir:
            prefix = self.base_dir + "/"
            if not rel_posix.startswith(prefix):
                return False
            sub_path = rel_posix[len(prefix) :]
        else:
            sub_path = rel_posix
        if not sub_path:
            return False
        if self.anchored:
            return self.regex.match(sub_path) is not None
        basename = sub_path.rsplit("/", 1)[-1]
        return self.regex.match(basename) is not None


def _parse_ignore_line(
    raw_line: str,
    *,
    base_dir: str = "",
    normalize_backslashes: bool = False,
) -> IgnoreRule | None:
    line = raw_line.rstrip("\r\n")
    if normalize_backslashes:
        line = line.replace("\\", "/")
    else:
        line = re.sub(r"(?<!\\)[ \t]+$", "", line)
    if normalize_backslashes:
        line = line.strip()
    if not line or line.startswith("#"):
        return None

    negated = False
    if line.startswith("!"):
        negated = True
        line = line[1:]
    elif line.startswith(r"\#") or line.startswith(r"\!"):
        line = line[1:]

    if not line:
        return None

    dir_only = line.endswith("/")
    if dir_only:
        line = line.rstrip("/")
    if not line:
        return None

    anchored = line.startswith("/")
    if anchored:
        line = line.lstrip("/")
    if not line:
        return None
    if "/" in line:
        anchored = True

    return IgnoreRule(
        raw=raw_line.strip(),
        base_dir=base_dir,
        regex=_gitignore_glob_to_regex(line),
        negated=negated,
        dir_only=dir_only,
        anchored=anchored,
    )


class WorkspaceIgnoreMatcher:
    """Combines built-in build-artifact defaults, .gitignore/.gpuignore files, and caller excludes."""

    def __init__(
        self,
        repo_root: Path,
        *,
        use_gitignore: bool = True,
        exclude: list[str] | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.use_gitignore = use_gitignore
        self._dir_rules_cache: dict[str, list[IgnoreRule]] = {}
        self._custom_rules: list[IgnoreRule] = []
        for pat in exclude or []:
            rule = _parse_ignore_line(str(pat), base_dir="", normalize_backslashes=True)
            if rule is not None:
                self._custom_rules.append(rule)

    def _load_dir_rules(self, dir_rel: str) -> list[IgnoreRule]:
        cached = self._dir_rules_cache.get(dir_rel)
        if cached is not None:
            return cached
        rules: list[IgnoreRule] = []
        if self.use_gitignore:
            dir_path = self.repo_root if not dir_rel else (self.repo_root / dir_rel)
            for ignore_name in (".gitignore", ".gpuignore"):
                ignore_file = dir_path / ignore_name
                try:
                    if ignore_file.is_file():
                        for raw_line in ignore_file.read_text(encoding="utf-8", errors="replace").splitlines():
                            rule = _parse_ignore_line(raw_line, base_dir=dir_rel)
                            if rule is not None:
                                rules.append(rule)
                except OSError:
                    pass
        self._dir_rules_cache[dir_rel] = rules
        return rules

    def _ancestor_dirs(self, rel_posix: str) -> list[str]:
        parts = [p for p in rel_posix.split("/") if p and p != "."]
        dirs = [""]
        for idx in range(1, len(parts)):
            dirs.append("/".join(parts[:idx]))
        return dirs

    def _matches_ignore_files(self, rel_posix: str, *, is_dir: bool) -> bool:
        if not self.use_gitignore:
            return False
        ignored = False
        for dir_rel in self._ancestor_dirs(rel_posix):
            for rule in self._load_dir_rules(dir_rel):
                if rule.matches(rel_posix, is_dir=is_dir):
                    ignored = not rule.negated
        return ignored

    def is_excluded(self, rel_posix: str, *, is_dir: bool, check_ancestors: bool = False) -> bool:
        if _is_default_excluded_rel_path(rel_posix, is_dir=is_dir):
            return True
        if check_ancestors:
            parts = [p for p in rel_posix.split("/") if p and p != "."]
            for idx in range(1, len(parts)):
                anc = "/".join(parts[:idx])
                if self.is_excluded(anc, is_dir=True, check_ancestors=False):
                    return True
        ignored = self._matches_ignore_files(rel_posix, is_dir=is_dir)
        for rule in self._custom_rules:
            if rule.matches(rel_posix, is_dir=is_dir):
                ignored = not rule.negated
        return ignored


def build_workspace_tar_gz(
    repo_root: Path,
    paths: list[str],
    *,
    fix_crlf: bool = True,
    exclude: list[str] | None = None,
    use_gitignore: bool = True,
) -> tuple[bytes, dict[str, Any]]:
    """Build an in-memory .tar.gz archive of selected repo files/dirs for Linux upload."""
    root = repo_root.resolve()
    if not paths:
        raise ValueError("paths must contain at least one relative file or directory path.")

    matcher = WorkspaceIgnoreMatcher(root, use_gitignore=use_gitignore, exclude=exclude)
    collected: list[tuple[Path, str]] = []
    seen: set[str] = set()
    excluded_dirs: list[str] = []
    excluded_file_count = 0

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
            if matcher.is_excluded(rel_posix, is_dir=False, check_ancestors=True):
                excluded_file_count += 1
            elif rel_posix not in seen:
                seen.add(rel_posix)
                collected.append((target, rel_posix))
            continue

        rel_base_posix = rel_base.as_posix()
        if rel_base_posix != "." and matcher.is_excluded(rel_base_posix, is_dir=True, check_ancestors=True):
            excluded_dirs.append(rel_base_posix)
            continue

        for dirpath, dirnames, filenames in os.walk(target):
            cur_dir = Path(dirpath)
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                d_rel = (cur_dir / dname).resolve().relative_to(root).as_posix()
                if matcher.is_excluded(d_rel, is_dir=True):
                    excluded_dirs.append(d_rel)
                else:
                    kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                fpath = cur_dir / fname
                if not fpath.is_file():
                    continue
                f_rel = fpath.resolve().relative_to(root).as_posix()
                if matcher.is_excluded(f_rel, is_dir=False):
                    excluded_file_count += 1
                    continue
                if f_rel in seen:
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
        "use_gitignore": use_gitignore,
        "exclude_patterns": list(exclude or []),
        "excluded_dir_count": len(excluded_dirs),
        "excluded_dirs": excluded_dirs[:50],
        "excluded_file_count": excluded_file_count,
    }
    return archive_bytes, meta


class SSHTransport(Protocol):
    """Async SSH + SFTP transport interface."""

    async def probe(self, host: str, port: int, *, username: str = "root", timeout_s: float = 10.0) -> bool: ...

    async def exec_command(
        self,
        host: str,
        port: int,
        command: str,
        *,
        username: str = "root",
        cwd: str | None = None,
        timeout_s: float = 60.0,
    ) -> RemoteCommandResult: ...

    async def upload_files(
        self,
        host: str,
        port: int,
        files: list[dict[str, str]],
        *,
        username: str = "root",
        fix_crlf: bool = True,
    ) -> list[dict[str, Any]]: ...

    async def download_files(
        self,
        host: str,
        port: int,
        files: list[dict[str, str]],
        *,
        username: str = "root",
    ) -> list[dict[str, Any]]: ...

    async def upload_archive(
        self,
        host: str,
        port: int,
        archive_bytes: bytes,
        remote_root: str,
        *,
        username: str = "root",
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
                sftp.stat(cur)


class ParamikoSSHTransport:
    """In-process Paramiko SSH/SFTP transport executed on worker threads."""

    def __init__(
        self,
        *,
        explicit_key_path: Path | None = None,
        connect_timeout_s: float = 15.0,
    ) -> None:
        self.explicit_key_path = explicit_key_path
        self.connect_timeout_s = connect_timeout_s

    def _connect(
        self,
        host: str,
        port: int,
        *,
        username: str = "root",
        timeout_s: float | None = None,
    ) -> paramiko.SSHClient:
        return _connect_paramiko(
            host,
            port,
            username=username,
            explicit_key_path=self.explicit_key_path,
            timeout_s=timeout_s if timeout_s is not None else self.connect_timeout_s,
        )

    async def probe(
        self,
        host: str,
        port: int,
        *,
        username: str = "root",
        timeout_s: float = 10.0,
    ) -> bool:
        def _run() -> bool:
            try:
                client = self._connect(host, port, username=username, timeout_s=timeout_s)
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
        username: str = "root",
        cwd: str | None = None,
        timeout_s: float = 60.0,
    ) -> RemoteCommandResult:
        def _run() -> RemoteCommandResult:
            client = self._connect(host, port, username=username)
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
        username: str = "root",
        fix_crlf: bool = True,
    ) -> list[dict[str, Any]]:
        def _run() -> list[dict[str, Any]]:
            client = self._connect(host, port, username=username)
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
        *,
        username: str = "root",
    ) -> list[dict[str, Any]]:
        def _run() -> list[dict[str, Any]]:
            client = self._connect(host, port, username=username)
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
        *,
        username: str = "root",
    ) -> RemoteCommandResult:
        def _run() -> RemoteCommandResult:
            remote_root_posix = remote_root.replace("\\", "/").rstrip("/") or "/"
            remote_tmp = f"/tmp/agudo2-sync-{uuid.uuid4().hex}.tar.gz"
            client = self._connect(host, port, username=username)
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
