"""Configuration, provider credential loading, and SSH key discovery for agudo2 GPU MCP."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_GPU_PREFS: tuple[str, ...] = (
    "RTX 4090",
    "RTX 5090",
    "RTX PRO 4500",
    "RTX PRO 4000",
)

DEFAULT_WARNING_MINUTES: tuple[int, ...] = (15, 10, 5)


def _parse_warning_minutes(raw: str | None) -> tuple[int, ...]:
    if raw is None:
        return DEFAULT_WARNING_MINUTES
    values: list[int] = []
    for part in raw.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        val = int(stripped)
        if val > 0:
            values.append(val)
    return tuple(sorted(set(values), reverse=True))


def _default_repo_root() -> Path:
    env_root = os.environ.get("AGUDO2_REPO_ROOT") or os.environ.get("GPU_MCP_REPO_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


@dataclass(slots=True)
class GPUConfig:
    """Runtime settings for multi-provider GPU orchestration, SSH/SFTP, and timed leases."""

    repo_root: Path = field(default_factory=_default_repo_root)
    state_path: Path | None = None
    default_provider: str = "runpod"

    # RunPod settings
    runpod_config_path: Path = field(default_factory=lambda: Path.home() / ".runpod" / "config.toml")
    runpod_graphql_url: str = "https://api.runpod.io/graphql"
    runpod_data_center: str = "EU-RO-1"
    runpod_network_volume_id: str | None = "xhyw9g8dbn"
    runpod_cloud_type: str = "SECURE"
    runpod_image: str = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
    runpod_ports: str = "8888/http,6006/http,22/tcp"

    # Vast.ai settings
    vast_api_url: str = "https://console.vast.ai/api/v0"
    vast_api_key_path: Path | None = None
    vast_image: str = "vastai/pytorch"
    vast_min_reliability: float = 0.95
    vast_verified_only: bool = True

    # Shared defaults
    default_gpu_prefs: tuple[str, ...] = DEFAULT_GPU_PREFS
    default_min_vcpu: int = 16
    default_min_ram_gb: int = 40
    default_disk_gb: int = 30

    # Lease & reaper settings
    default_lease_minutes: int = 20
    max_lease_minutes: int = 240
    default_grace_minutes: int = 5
    warning_minutes: tuple[int, ...] = DEFAULT_WARNING_MINUTES
    reaper_interval_s: float = 12.0

    # SSH settings
    ssh_ready_timeout_s: float = 180.0
    ssh_poll_interval_s: float = 3.0
    launch_verify_delay_s: float = 3.0
    ssh_key_path: Path | None = None
    ssh_pubkey_path: Path | None = None

    def __post_init__(self) -> None:
        self.repo_root = Path(self.repo_root).expanduser().resolve()
        if self.state_path is None:
            env_state = os.environ.get("GPU_MCP_STATE_PATH")
            if env_state:
                self.state_path = Path(env_state).expanduser().resolve()
            else:
                self.state_path = self.repo_root / "tools" / "gpu_mcp" / "state.json"
        else:
            self.state_path = Path(self.state_path).expanduser().resolve()

    @classmethod
    def from_env(cls, *, repo_root: Path | None = None) -> GPUConfig:
        root = Path(repo_root).expanduser().resolve() if repo_root else _default_repo_root()
        state_env = os.environ.get("GPU_MCP_STATE_PATH")
        runpod_cfg_env = os.environ.get("RUNPOD_CONFIG_PATH")
        vast_key_env = os.environ.get("VAST_API_KEY_PATH")
        ssh_key_env = os.environ.get("GPU_SSH_KEY_PATH")
        ssh_pub_env = os.environ.get("GPU_SSH_PUBKEY_PATH")

        return cls(
            repo_root=root,
            state_path=Path(state_env).expanduser().resolve() if state_env else None,
            default_provider=os.environ.get("GPU_MCP_DEFAULT_PROVIDER", "runpod").strip().lower(),
            runpod_config_path=(
                Path(runpod_cfg_env).expanduser()
                if runpod_cfg_env
                else Path.home() / ".runpod" / "config.toml"
            ),
            runpod_graphql_url=os.environ.get("RUNPOD_GRAPHQL_URL", "https://api.runpod.io/graphql"),
            runpod_data_center=os.environ.get("RUNPOD_DEFAULT_DATA_CENTER", "EU-RO-1"),
            runpod_network_volume_id=os.environ.get("RUNPOD_DEFAULT_NETWORK_VOLUME_ID", "xhyw9g8dbn"),
            runpod_cloud_type=os.environ.get("RUNPOD_DEFAULT_CLOUD_TYPE", "SECURE"),
            runpod_image=os.environ.get(
                "RUNPOD_DEFAULT_IMAGE",
                "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404",
            ),
            vast_api_url=os.environ.get("VAST_API_URL", "https://console.vast.ai/api/v0").rstrip("/"),
            vast_api_key_path=Path(vast_key_env).expanduser() if vast_key_env else None,
            vast_image=os.environ.get("VAST_DEFAULT_IMAGE", "vastai/pytorch"),
            vast_min_reliability=float(os.environ.get("VAST_MIN_RELIABILITY", "0.95")),
            vast_verified_only=os.environ.get("VAST_VERIFIED_ONLY", "true").strip().lower()
            not in ("0", "false", "no"),
            default_min_vcpu=int(os.environ.get("GPU_MCP_DEFAULT_MIN_VCPU", "16")),
            default_min_ram_gb=int(os.environ.get("GPU_MCP_DEFAULT_MIN_RAM_GB", "40")),
            default_disk_gb=int(os.environ.get("GPU_MCP_DEFAULT_DISK_GB", "30")),
            default_lease_minutes=int(os.environ.get("GPU_MCP_DEFAULT_LEASE_MINUTES", "20")),
            max_lease_minutes=int(os.environ.get("GPU_MCP_MAX_LEASE_MINUTES", "240")),
            default_grace_minutes=int(os.environ.get("GPU_MCP_GRACE_MINUTES", "5")),
            warning_minutes=_parse_warning_minutes(os.environ.get("GPU_MCP_WARNING_MINUTES")),
            reaper_interval_s=float(os.environ.get("GPU_MCP_REAPER_INTERVAL_S", "12.0")),
            ssh_ready_timeout_s=float(os.environ.get("GPU_MCP_SSH_TIMEOUT_S", "180.0")),
            ssh_key_path=Path(ssh_key_env).expanduser() if ssh_key_env else None,
            ssh_pubkey_path=Path(ssh_pub_env).expanduser() if ssh_pub_env else None,
        )


def load_runpod_api_key(config_path: Path | None = None) -> str:
    """Resolve the RunPod API key from RUNPOD_API_KEY or ~/.runpod/config.toml."""
    env_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if env_key:
        return env_key

    cfg_path = config_path or (Path.home() / ".runpod" / "config.toml")
    if not _safe_is_file(cfg_path):
        raise RuntimeError(
            f"RunPod API key not configured: set RUNPOD_API_KEY or create {cfg_path}."
        )

    try:
        data = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Failed to parse RunPod config file {cfg_path}: {type(exc).__name__}") from exc

    for key_name in ("apikey", "api_key", "key"):
        val = data.get(key_name)
        if isinstance(val, str) and val.strip():
            return val.strip()

    for section in ("default", "runpod"):
        sub = data.get(section)
        if isinstance(sub, dict):
            for key_name in ("apikey", "api_key", "key"):
                val = sub.get(key_name)
                if isinstance(val, str) and val.strip():
                    return val.strip()

    raise RuntimeError(f"No API key found in {cfg_path} (expected 'apikey' or 'api_key').")


def has_runpod_api_key(config_path: Path | None = None) -> bool:
    try:
        return bool(load_runpod_api_key(config_path))
    except Exception:
        return False


def load_vast_api_key(key_path: Path | None = None) -> str:
    """Resolve the Vast.ai API key from VAST_API_KEY / ~/.config/vastai/vast_api_key."""
    for env_var in ("VAST_API_KEY", "VASTAI_API_KEY"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val

    candidates: list[Path] = []
    if key_path is not None:
        candidates.append(key_path.expanduser())
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME")
        if xdg:
            candidates.append(Path(xdg).expanduser() / "vastai" / "vast_api_key")
        home = Path.home()
        candidates.extend(
            [
                home / ".config" / "vastai" / "vast_api_key",
                home / ".vast_api_key",
                home / ".vast" / "api_key",
            ]
        )

    for path in candidates:
        if _safe_is_file(path):
            try:
                token = path.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if token:
                return token

    checked = ", ".join(str(p) for p in candidates)
    raise RuntimeError(
        "Vast.ai API key not configured: set VAST_API_KEY or save your key to "
        f"~/.config/vastai/vast_api_key (checked: {checked})."
    )


def has_vast_api_key(key_path: Path | None = None) -> bool:
    try:
        return bool(load_vast_api_key(key_path))
    except Exception:
        return False


def discover_private_keys(explicit_path: Path | None = None) -> list[Path]:
    """Return existing SSH private key files ordered by preference."""
    if explicit_path is not None:
        exp = explicit_path.expanduser()
        return [exp] if _safe_is_file(exp) else []

    home = Path.home()
    candidates: list[Path] = []
    env_path = os.environ.get("GPU_SSH_KEY_PATH")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.extend(
        [
            home / ".ssh" / "id_ed25519_runpod_step_editx",
            home / ".runpod" / "ssh" / "runpodctl-ssh-key",
            home / ".ssh" / "id_ed25519",
            home / ".ssh" / "id_rsa",
        ]
    )
    seen: set[Path] = set()
    found: list[Path] = []
    for candidate in candidates:
        if not _safe_is_file(candidate):
            continue
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved not in seen:
            seen.add(resolved)
            found.append(candidate)
    return found


def load_ssh_public_keys(explicit_path: Path | None = None) -> str:
    """Load local SSH public key(s) to authorize on newly provisioned GPU instances."""

    def _collect(paths: list[Path]) -> list[str]:
        keys: list[str] = []
        seen: set[str] = set()
        for path in paths:
            if _safe_is_file(path):
                for line in path.read_text(encoding="utf-8").splitlines():
                    stripped = line.strip()
                    if stripped and not stripped.startswith("#") and stripped not in seen:
                        seen.add(stripped)
                        keys.append(stripped)
        return keys

    if explicit_path is not None:
        keys = _collect([explicit_path.expanduser()])
        if not keys:
            raise RuntimeError(f"SSH public key not found or empty at {explicit_path}.")
        return "\n".join(keys)

    home = Path.home()
    primary: list[Path] = []
    env_pub = os.environ.get("GPU_SSH_PUBKEY_PATH")
    if env_pub:
        primary.append(Path(env_pub).expanduser())
    primary.extend(
        [
            home / ".ssh" / "id_ed25519_runpod_step_editx.pub",
            home / ".runpod" / "ssh" / "runpodctl-ssh-key.pub",
        ]
    )
    fallback = [home / ".ssh" / "id_ed25519.pub", home / ".ssh" / "id_rsa.pub"]

    keys = _collect(primary) or _collect(fallback)
    if not keys:
        raise RuntimeError(
            "No local SSH public key found. Checked ~/.ssh/id_ed25519_runpod_step_editx.pub, "
            "~/.runpod/ssh/runpodctl-ssh-key.pub, ~/.ssh/id_ed25519.pub, and ~/.ssh/id_rsa.pub."
        )
    return "\n".join(keys)


def redact_secret(text: str, secret: str | None) -> str:
    """Replace any accidental occurrence of a secret token in error strings."""
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text
