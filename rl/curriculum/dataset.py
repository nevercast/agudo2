"""Binary serialization for state-only ArenaSnapshot trajectories and mined subgame banks."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sim_core import SNAPSHOT_BYTES, ArenaSnapshot

TRAJ_MAGIC = b"AG2TRAJ1"
BANK_MAGIC = b"AG2BANK1"


@dataclass
class StateTrajectory:
    """One contiguous state-only segment ending in a goal (+1 Blue, -1 Orange) or timeout (0)."""

    snapshots: list[ArenaSnapshot]
    goal_outcome: int  # +1 = Blue scored, -1 = Orange scored, 0 = no goal
    sample_dt: float = 8.0 / 120.0
    source_id: str = ""

    def __len__(self) -> int:
        return len(self.snapshots)


def save_trajectories(path: str | Path, trajectories: list[StateTrajectory]) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    header_meta = {
        "snapshot_bytes": SNAPSHOT_BYTES,
        "num_trajectories": len(trajectories),
        "segments": [
            {
                "length": len(t.snapshots),
                "goal_outcome": int(t.goal_outcome),
                "sample_dt": float(t.sample_dt),
                "source_id": str(t.source_id),
            }
            for t in trajectories
        ],
    }
    meta_bytes = json.dumps(header_meta, separators=(",", ":")).encode("utf-8")
    with dst.open("wb") as f:
        f.write(TRAJ_MAGIC)
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        for traj in trajectories:
            for snap in traj.snapshots:
                f.write(snap.to_bytes())


def load_trajectories(path: str | Path) -> list[StateTrajectory]:
    src = Path(path)
    with src.open("rb") as f:
        magic = f.read(len(TRAJ_MAGIC))
        if magic != TRAJ_MAGIC:
            raise ValueError(f"Invalid trajectory file magic in {src}")
        (meta_len,) = struct.unpack("<I", f.read(4))
        meta = json.loads(f.read(meta_len).decode("utf-8"))
        snap_size = int(meta["snapshot_bytes"])
        if snap_size != SNAPSHOT_BYTES:
            raise ValueError(
                f"Snapshot POD size mismatch: file={snap_size}, runtime={SNAPSHOT_BYTES}"
            )
        trajectories: list[StateTrajectory] = []
        for seg in meta["segments"]:
            length = int(seg["length"])
            snaps = [ArenaSnapshot.from_bytes(f.read(snap_size)) for _ in range(length)]
            trajectories.append(
                StateTrajectory(
                    snapshots=snaps,
                    goal_outcome=int(seg["goal_outcome"]),
                    sample_dt=float(seg["sample_dt"]),
                    source_id=str(seg.get("source_id", "")),
                )
            )
        return trajectories


def save_snapshot_bank(
    path: str | Path,
    snapshots: list[ArenaSnapshot],
    metadata: dict[str, Any] | None = None,
) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "snapshot_bytes": SNAPSHOT_BYTES,
        "count": len(snapshots),
        "metadata": metadata or {},
    }
    meta_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with dst.open("wb") as f:
        f.write(BANK_MAGIC)
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        for snap in snapshots:
            f.write(snap.to_bytes())


def load_snapshot_bank(path: str | Path) -> tuple[list[ArenaSnapshot], dict[str, Any]]:
    src = Path(path)
    with src.open("rb") as f:
        magic = f.read(len(BANK_MAGIC))
        if magic != BANK_MAGIC:
            raise ValueError(f"Invalid snapshot bank magic in {src}")
        (meta_len,) = struct.unpack("<I", f.read(4))
        header = json.loads(f.read(meta_len).decode("utf-8"))
        snap_size = int(header["snapshot_bytes"])
        if snap_size != SNAPSHOT_BYTES:
            raise ValueError(
                f"Snapshot POD size mismatch: file={snap_size}, runtime={SNAPSHOT_BYTES}"
            )
        count = int(header["count"])
        snaps = [ArenaSnapshot.from_bytes(f.read(snap_size)) for _ in range(count)]
        return snaps, dict(header.get("metadata", {}))
