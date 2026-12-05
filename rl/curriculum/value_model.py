"""Offline supervised next-goal value network Phi_replay(s) in [-1, 1].

Trained strictly on state-only ArenaSnapshot trajectories with symmetry augmentation
(left-right mirror + team swap) to predict E[gamma^tau * y_next_goal | s].
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rl.config import ModelConfig
from rl.curriculum.dataset import StateTrajectory
from rl.models.entity_tx import EntityTxTrunk
from sim_core import (
    ENTITY_COUNT,
    ENTITY_DIM,
    ArenaSnapshot,
    fill_obs_from_snapshot,
    mirror_snapshot,
    swap_snapshot_teams,
)


@dataclass
class ReplayValueTrainConfig:
    gamma: float = 0.995
    epochs: int = 10
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-4
    val_fraction: float = 0.15
    augment_mirror: bool = True
    augment_team_swap: bool = True
    seed: int = 20260905


class ReplayValueNet(nn.Module):
    """State-only next-goal value predictor Phi_replay(s) in [-1, 1] using EntityTx v2 trunk."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.trunk = EntityTxTrunk(cfg)
        self.head = nn.Linear(cfg.d_model, 1)

    def forward(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feat = self.trunk(entities, entity_mask, pads=pads)
        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            return torch.tanh(self.head(feat.float()).squeeze(-1))


def batch_obs_from_snapshots(
    snapshots: list[ArenaSnapshot],
    ego_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build batched EntityObs tensors ([N, 42, 24] f32, [N, 42] u8) using C++ sim_core."""
    n = len(snapshots)
    entities = torch.empty((n, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    mask = torch.empty((n, ENTITY_COUNT), dtype=torch.uint8)
    e_stride = ENTITY_COUNT * ENTITY_DIM * 4
    m_stride = ENTITY_COUNT
    e_base = entities.data_ptr()
    m_base = mask.data_ptr()
    for i, snap in enumerate(snapshots):
        fill_obs_from_snapshot(snap, ego_idx, e_base + i * e_stride, m_base + i * m_stride)
    return entities, mask


@torch.no_grad()
def score_snapshots_zero_sum(
    model: nn.Module,
    snapshots: list[ArenaSnapshot],
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 1024,
) -> torch.Tensor:
    """Evaluate zero-sum Blue-perspective value V(s) = 0.5 * (V(s) - V(swap(s))) in [-1, 1].

    Accepts either a `ReplayValueNet` or a live `ActorCriticEntityTx` (using its `V_sparse` head).
    """
    if not snapshots:
        return torch.empty((0,), dtype=torch.float32)
    dev = torch.device(device)
    model.eval()

    swapped = [swap_snapshot_teams(s) for s in snapshots]
    e_blue, m_blue = batch_obs_from_snapshots(snapshots, ego_idx=0)
    e_orng, m_orng = batch_obs_from_snapshots(swapped, ego_idx=0)

    def _eval_batch(e: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        outs: list[torch.Tensor] = []
        for start in range(0, e.shape[0], batch_size):
            end = min(start + batch_size, e.shape[0])
            eb = e[start:end].to(dev)
            mb = m[start:end].to(dev)
            if hasattr(model, "critic_values"):
                vs, _ = model.critic_values(eb, mb)  # type: ignore[operator]
                outs.append(vs.float().cpu())
            else:
                outs.append(model(eb, mb).float().cpu())
        return torch.cat(outs, dim=0)

    v_blue = _eval_batch(e_blue, m_blue)
    v_orng = _eval_batch(e_orng, m_orng)
    return 0.5 * (v_blue - v_orng)


def _build_supervised_tensors(
    trajectories: list[StateTrajectory],
    *,
    gamma: float,
    augment_mirror: bool,
    augment_team_swap: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    snaps: list[ArenaSnapshot] = []
    targets: list[float] = []

    for traj in trajectories:
        n = len(traj.snapshots)
        outcome = float(traj.goal_outcome)
        for idx, snap in enumerate(traj.snapshots):
            steps_remaining = (n - 1) - idx
            y = outcome * (gamma**steps_remaining) if outcome != 0.0 else 0.0
            snaps.append(snap)
            targets.append(y)
            if augment_mirror:
                snaps.append(mirror_snapshot(snap))
                targets.append(y)
            if augment_team_swap:
                sw = swap_snapshot_teams(snap)
                snaps.append(sw)
                targets.append(-y)
                if augment_mirror:
                    snaps.append(mirror_snapshot(sw))
                    targets.append(-y)

    if not snaps:
        return (
            torch.empty((0, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32),
            torch.empty((0, ENTITY_COUNT), dtype=torch.uint8),
            torch.empty((0,), dtype=torch.float32),
        )
    ent, mask = batch_obs_from_snapshots(snaps, ego_idx=0)
    tgt = torch.tensor(targets, dtype=torch.float32)
    return ent, mask, tgt


def train_replay_value_model(
    trajectories: list[StateTrajectory],
    model_cfg: ModelConfig,
    train_cfg: ReplayValueTrainConfig,
    *,
    device: str | torch.device = "cpu",
) -> tuple[ReplayValueNet, dict[str, float]]:
    """Train offline Phi_replay(s) on state-only trajectories with segment-level train/val split."""
    if not trajectories:
        raise ValueError("train_replay_value_model requires at least one StateTrajectory")

    dev = torch.device(device)
    torch.manual_seed(train_cfg.seed)

    # Split by trajectory segment (prevents temporal frame leakage across train/val)
    n_seg = len(trajectories)
    perm_seg = torch.randperm(n_seg).tolist()
    n_val = max(1, int(round(n_seg * train_cfg.val_fraction))) if n_seg >= 2 else 0
    val_trajs = [trajectories[i] for i in perm_seg[:n_val]]
    train_trajs = [trajectories[i] for i in perm_seg[n_val:]] or trajectories

    tr_e, tr_m, tr_y = _build_supervised_tensors(
        train_trajs,
        gamma=train_cfg.gamma,
        augment_mirror=train_cfg.augment_mirror,
        augment_team_swap=train_cfg.augment_team_swap,
    )
    va_e, va_m, va_y = _build_supervised_tensors(
        val_trajs,
        gamma=train_cfg.gamma,
        augment_mirror=False,
        augment_team_swap=True,
    )

    model = ReplayValueNet(model_cfg).to(dev)
    opt = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
    )

    n_train = tr_e.shape[0]
    bs = min(train_cfg.batch_size, max(n_train, 1))
    last_train_loss = 0.0

    for _epoch in range(train_cfg.epochs):
        model.train()
        order = torch.randperm(n_train)
        ep_loss = 0.0
        steps = 0
        for start in range(0, n_train, bs):
            idx = order[start : start + bs]
            eb = tr_e[idx].to(dev)
            mb = tr_m[idx].to(dev)
            yb = tr_y[idx].to(dev)

            opt.zero_grad(set_to_none=True)
            pred = model(eb, mb)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            ep_loss += float(loss.item())
            steps += 1
        last_train_loss = ep_loss / max(steps, 1)

    val_mse = last_train_loss
    val_sign_acc = 0.0
    if va_e.shape[0] > 0:
        model.eval()
        with torch.no_grad():
            preds_list: list[torch.Tensor] = []
            for start in range(0, va_e.shape[0], bs):
                end = min(start + bs, va_e.shape[0])
                preds_list.append(model(va_e[start:end].to(dev), va_m[start:end].to(dev)).cpu())
            preds = torch.cat(preds_list, dim=0)
            val_mse = float(F.mse_loss(preds, va_y).item())
            nonzero = va_y.abs() > 0.05
            if nonzero.any():
                val_sign_acc = float(
                    ((preds[nonzero] > 0) == (va_y[nonzero] > 0)).float().mean().item()
                )

    metrics = {
        "train_mse": last_train_loss,
        "val_mse": val_mse,
        "val_sign_acc": val_sign_acc,
        "train_samples": float(n_train),
        "val_samples": float(va_e.shape[0]),
    }
    return model, metrics


def save_replay_value_model(
    path: str | Path,
    model: ReplayValueNet,
    metadata: dict[str, Any] | None = None,
) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_config": asdict(model.cfg),
        "state_dict": {k: v.detach().cpu().float() for k, v in model.state_dict().items()},
        "metadata": metadata or {},
    }
    torch.save(payload, dst)


def load_replay_value_model(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[ReplayValueNet, dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = ModelConfig(**payload["model_config"])
    model = ReplayValueNet(cfg)
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, dict(payload.get("metadata", {}))
