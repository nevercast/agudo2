from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from rl.config import ModelConfig
from rl.models import ActorCriticEntityTx

BUNDLE_SCHEMA_VERSION = 1
OBS_SCHEMA_VERSION_V2_24 = "EntityObs-42x24-v2"
OBS_SCHEMA_VERSION_V2_26 = "EntityObs-42x26-v2"
OBS_SCHEMA_VERSION = OBS_SCHEMA_VERSION_V2_26
ALLOWED_OBS_SCHEMAS = {OBS_SCHEMA_VERSION_V2_24, OBS_SCHEMA_VERSION_V2_26}
ACTION_SCHEMA_90V2 = "DefaultAction90V2"
ACTION_SCHEMA_FACTORED8 = "Factored8-35555222"
ACTION_SCHEMA_VERSION = ACTION_SCHEMA_90V2
ALLOWED_ACTION_SCHEMAS = {ACTION_SCHEMA_90V2, ACTION_SCHEMA_FACTORED8}
ARCH_NAME = "ActorCriticEntityTx-v2"


@dataclass(frozen=True)
class BundleMeta:
    bundle_schema: int
    obs_schema: str
    action_schema: str
    arch_name: str
    model_config: dict[str, Any]
    step: int
    iteration: int
    run_name: str
    policy_hash: str
    parent_policy_hash: str | None = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sync_dir(path: Path) -> None:
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _clone_to_cpu(obj: Any) -> Any:
    """Recursively detach and copy tensors to CPU so background I/O never touches live GPU state."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _clone_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_to_cpu(v) for v in obj)
    return obj


def snapshot_checkpoint_payload(
    model: ActorCriticEntityTx,
    *,
    step: int,
    iteration: int,
    run_name: str,
    actor_optimizer: torch.optim.Optimizer | None = None,
    critic_optimizer: torch.optim.Optimizer | None = None,
    extra_state: dict[str, Any] | None = None,
    parent_policy_hash: str | None = None,
) -> dict[str, Any]:
    """Snapshot model weights and optional optimizer states into detached CPU tensors.

    Safe to call synchronously on the trainer thread (~5-15 ms) before handing the payload
    to a background I/O thread running `write_checkpoint_payload`.
    """
    state_cpu = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
    train_state: dict[str, Any] | None = None
    if actor_optimizer is not None or critic_optimizer is not None or extra_state is not None:
        train_state = {
            "step": int(step),
            "iteration": int(iteration),
            "actor_optimizer": _clone_to_cpu(actor_optimizer.state_dict()) if actor_optimizer else None,
            "critic_optimizer": _clone_to_cpu(critic_optimizer.state_dict()) if critic_optimizer else None,
            "extra": extra_state or {},
        }
    return {
        "state_cpu": state_cpu,
        "train_state": train_state,
        "model_cfg": asdict(model.cfg),
        "entity_dim": int(model.cfg.entity_dim),
        "action_space": str(getattr(model.cfg, "action_space", "discrete90")),
        "step": int(step),
        "iteration": int(iteration),
        "run_name": str(run_name),
        "parent_policy_hash": parent_policy_hash,
    }


def write_checkpoint_payload(
    target_dir: str | Path,
    payload: dict[str, Any],
) -> BundleMeta:
    """Atomically serialize a CPU checkpoint payload to `<target_dir>` (thread-safe, zero CUDA)."""
    dst = Path(target_dir).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f".tmp-{dst.name}-", dir=str(dst.parent)))
    try:
        weights_path = tmp_dir / "weights.pt"
        torch.save(payload["state_cpu"], weights_path)

        policy_hash = _sha256_file(weights_path)
        entity_dim = int(payload["entity_dim"])
        obs_schema = (
            OBS_SCHEMA_VERSION_V2_26
            if entity_dim == 26
            else f"EntityObs-42x{entity_dim}-v2"
        )
        act_schema = (
            ACTION_SCHEMA_FACTORED8
            if payload["action_space"] == "factored8"
            else ACTION_SCHEMA_90V2
        )
        meta = BundleMeta(
            bundle_schema=BUNDLE_SCHEMA_VERSION,
            obs_schema=obs_schema,
            action_schema=act_schema,
            arch_name=ARCH_NAME,
            model_config=payload["model_cfg"],
            step=int(payload["step"]),
            iteration=int(payload["iteration"]),
            run_name=str(payload["run_name"]),
            policy_hash=policy_hash,
            parent_policy_hash=payload.get("parent_policy_hash"),
        )
        meta_path = tmp_dir / "meta.json"
        meta_path.write_text(
            json.dumps(asdict(meta), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        if payload["train_state"] is not None:
            torch.save(payload["train_state"], tmp_dir / "train_state.pt")

        if dst.exists():
            backup = dst.parent / f".old-{dst.name}-{os.getpid()}"
            if backup.exists():
                shutil.rmtree(backup)
            os.replace(dst, backup)
            try:
                os.replace(tmp_dir, dst)
            finally:
                shutil.rmtree(backup, ignore_errors=True)
        else:
            os.replace(tmp_dir, dst)
        _sync_dir(dst.parent)
        return meta
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def save_checkpoint_bundle(
    target_dir: str | Path,
    model: ActorCriticEntityTx,
    *,
    step: int,
    iteration: int,
    run_name: str,
    actor_optimizer: torch.optim.Optimizer | None = None,
    critic_optimizer: torch.optim.Optimizer | None = None,
    extra_state: dict[str, Any] | None = None,
    parent_policy_hash: str | None = None,
) -> BundleMeta:
    """Atomically write a self-contained schema-versioned checkpoint bundle.

    Layout inside `<target_dir>`:
      - `weights.pt`: pure model state_dict (actor + critic, portable across Zoo/Gauntlet)
      - `meta.json`:  schema versions, ModelConfig, step/iteration, SHA-256 policy_hash
      - `train_state.pt` (optional): optimizer states & counters for exact training resume
    """
    payload = snapshot_checkpoint_payload(
        model,
        step=step,
        iteration=iteration,
        run_name=run_name,
        actor_optimizer=actor_optimizer,
        critic_optimizer=critic_optimizer,
        extra_state=extra_state,
        parent_policy_hash=parent_policy_hash,
    )
    return write_checkpoint_payload(target_dir, payload)


def load_checkpoint_bundle(
    bundle_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
    load_train_state: bool = False,
) -> tuple[ActorCriticEntityTx, BundleMeta, dict[str, Any] | None]:
    """Load and verify a self-contained checkpoint bundle."""
    src = Path(bundle_dir).resolve()
    meta_path = src / "meta.json"
    weights_path = src / "weights.pt"
    if not meta_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Incomplete checkpoint bundle at {src}")

    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if raw_meta.get("bundle_schema") != BUNDLE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported bundle_schema: {raw_meta.get('bundle_schema')}")
    if raw_meta.get("obs_schema") not in ALLOWED_OBS_SCHEMAS:
        raise ValueError(f"Incompatible obs_schema: {raw_meta.get('obs_schema')}")
    if raw_meta.get("action_schema") not in ALLOWED_ACTION_SCHEMAS:
        raise ValueError(f"Incompatible action_schema: {raw_meta.get('action_schema')}")

    actual_hash = _sha256_file(weights_path)
    if raw_meta.get("policy_hash") != actual_hash:
        raise ValueError(
            f"Bundle checksum mismatch at {src}: expected {raw_meta.get('policy_hash')}, got {actual_hash}"
        )

    meta = BundleMeta(**{k: raw_meta[k] for k in BundleMeta.__dataclass_fields__ if k in raw_meta})
    mc_raw = dict(meta.model_config)
    # Gen-1 bundles lacked `action_space` -> default to discrete90
    if "action_space" not in mc_raw:
        mc_raw["action_space"] = (
            "factored8" if meta.action_schema == ACTION_SCHEMA_FACTORED8 else "discrete90"
        )
    valid_fields = set(ModelConfig.__dataclass_fields__.keys())
    model_cfg = ModelConfig(**{k: v for k, v in mc_raw.items() if k in valid_fields})
    model = ActorCriticEntityTx(model_cfg)
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)

    train_state: dict[str, Any] | None = None
    if load_train_state:
        ts_path = src / "train_state.pt"
        if ts_path.is_file():
            train_state = torch.load(ts_path, map_location="cpu", weights_only=False)

    return model, meta, train_state


def find_latest_bundle(checkpoints_dir: str | Path) -> Path | None:
    root = Path(checkpoints_dir)
    if not root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for child in root.iterdir():
        if not child.is_dir() or child.name.startswith("."):
            continue
        meta_path = child / "meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            candidates.append((int(meta.get("step", -1)), child))
        except Exception:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]
