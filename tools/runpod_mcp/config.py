"""Configuration, secret loading, and SSH key discovery for the local RunPod MCP server."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_GPU_PREFS: tuple[str, ...] = (
    "NVIDIA GeForce RTX 4090",
    "NVIDIA GeForce RTX 5090",
    "NVIDIA RTX PRO 4500 Blackwell",
    "NVIDIA RTX PRO 4000 Blackwell",
)


def _default_repo_root() -> Path:
    env_root = os.environ.get("AGUDO2_REPO_ROOT") or os.environ.get("RUNPOD_MCP_REPO_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


@dataclass(slots=True)
class RunPodConfig:
    """Runtime settings for RunPod GraphQL, SSH/SFTP, and timed lease enforcement."""

    repo_root: Path = field(default_factory=_default_repo_root)
    state_path: Path | None = None
    runpod_config_path: Path = field(default_factory=lambda: Path.home() / ".runpod" / "config.toml")
    graphql_url: str = "https://api.runpod.io/graphql"

    default_data_center: str = "EU-RO-1"
    default_network_volume_id: str | None = "xhyw9g8dbn"
    default_cloud_type: str = "SECURE"
    default_image_name: str = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
    default_gpu_prefs: tuple[str, ...] = DEFAULT_GPU_PREFS
    default_min_vcpu: int = 16
    default_min_ram_gb: int = 40
    default_container_disk_gb: int = 30
    default_ports: str = "8888/http,6006/http,22/tcp"

    default_lease_minutes: int = 20
    max_lease_minutes: int = 240
    default_grace_minutes: int = 5
    reaper_interval_s: float = 12.0

    ssh_ready_timeout_s: float = 180.0
    ssh_poll_interval_s: float = 3.0
    launch_verify_delay_s: float = 3.0

    ssh_key_path: Path | None = None
    ssh_pubkey_path: Path | None = None

    def __post_init__(self) -> None:
        self.repo_root = Path(self.repo_root).expanduser().resolve()
        if self.state_path is None:
            env_state = os.environ.get("RUNPOD_MCP_STATE_PATH")
            if env_state:
                self.state_path = Path(env_state).expanduser().resolve()
            else:
                self.state_path = self.repo_root / "tools" / "runpod_mcp" / "state.json"
        else:
            self.state_path = Path(self.state_path).expanduser().resolve()

    @classmethod
    def from_env(cls, *, repo_root: Path | None = None) -> RunPodConfig:
        """Build configuration from environment variables with agudo2 defaults."""
        root = Path(repo_root).expanduser().resolve() if repo_root else _default_repo_root()
        max_lease = int(os.environ.get("RUNPOD_MCP_MAX_LEASE_MINUTES", "240"))
        default_lease = int(os.environ.get("RUNPOD_MCP_DEFAULT_LEASE_MINUTES", "20"))
        grace = int(os.environ.get("RUNPOD_MCP_GRACE_MINUTES", "5"))
        reaper_interval = float(os.environ.get("RUNPOD_MCP_REAPER_INTERVAL_S", "12.0"))
        ssh_timeout = float(os.environ.get("RUNPOD_MCP_SSH_TIMEOUT_S", "180.0"))
        ssh_key_env = os.environ.get("RUNPOD_SSH_KEY_PATH")
        ssh_pub_env = os.environ.get("RUNPOD_SSH_PUBKEY_PATH")
        state_env = os.environ.get("RUNPOD_MCP_STATE_PATH")
        runpod_cfg_env = os.environ.get("RUNPOD_CONFIG_PATH")

        return cls(
            repo_root=root,
            state_path=Path(state_env).expanduser().resolve() if state_env else None,
            runpod_config_path=(
                Path(runpod_cfg_env).expanduser()
                if runpod_cfg_env
                else Path.home() / ".runpod" / "config.toml"
            ),
            graphql_url=os.environ.get("RUNPOD_GRAPHQL_URL", "https://api.runpod.io/graphql"),
            default_data_center=os.environ.get("RUNPOD_DEFAULT_DATA_CENTER", "EU-RO-1"),
            default_network_volume_id=os.environ.get("RUNPOD_DEFAULT_NETWORK_VOLUME_ID", "xhyw9g8dbn"),
            default_cloud_type=os.environ.get("RUNPOD_DEFAULT_CLOUD_TYPE", "SECURE"),
            default_image_name=os.environ.get(
                "RUNPOD_DEFAULT_IMAGE",
                "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404",
            ),
            default_min_vcpu=int(os.environ.get("RUNPOD_DEFAULT_MIN_VCPU", "16")),
            default_min_ram_gb=int(os.environ.get("RUNPOD_DEFAULT_MIN_RAM_GB", "40")),
            default_container_disk_gb=int(os.environ.get("RUNPOD_DEFAULT_CONTAINER_DISK_GB", "30")),
            default_lease_minutes=default_lease,
            max_lease_minutes=max_lease,
            default_grace_minutes=grace,
            reaper_interval_s=reaper_interval,
            ssh_ready_timeout_s=ssh_timeout,
            ssh_key_path=Path(ssh_key_env).expanduser() if ssh_key_env else None,
            ssh_pubkey_path=Path(ssh_pub_env).expanduser() if ssh_pub_env else None,
        )


def load_api_key(config_path: Path | None = None) -> str:
    """Resolve the RunPod API key from RUNPOD_API_KEY or ~/.runpod/config.toml."""
    env_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if env_key:
        return env_key

    cfg_path = config_path or (Path.home() / ".runpod" / "config.toml")
    if not cfg_path.is_file():
        raise RuntimeError(
            "RunPod API key not configured: set RUNPOD_API_KEY or run `runpodctl doctor` "
            f"to create {cfg_path}."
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


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def discover_private_keys(explicit_path: Path | None = None) -> list[Path]:
    """Return existing SSH private key files ordered by RunPod preference."""
    if explicit_path is not None:
        exp = explicit_path.expanduser()
        return [exp] if _safe_is_file(exp) else []

    home = Path.home()
    candidates: list[Path] = []
    env_path = os.environ.get("RUNPOD_SSH_KEY_PATH")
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
    """Load local SSH public key(s) to inject into provisioned RunPod pods."""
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
    primary_candidates: list[Path] = []
    env_pub = os.environ.get("RUNPOD_SSH_PUBKEY_PATH")
    if env_pub:
        primary_candidates.append(Path(env_pub).expanduser())
    primary_candidates.extend(
        [
            home / ".ssh" / "id_ed25519_runpod_step_editx.pub",
            home / ".runpod" / "ssh" / "runpodctl-ssh-key.pub",
        ]
    )

    fallback_candidates = [
        home / ".ssh" / "id_ed25519.pub",
        home / ".ssh" / "id_rsa.pub",
    ]

    keys = _collect(primary_candidates)
    if not keys:
        keys = _collect(fallback_candidates)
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
