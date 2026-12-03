"""Phase 3 Versioned Policy Zoo & Prioritized Fictitious Self-Play (PFSP) matchmaker."""
from __future__ import annotations

import json
import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rl.zoo.bundle import BundleMeta, load_checkpoint_bundle


@dataclass
class ZooEntry:
    entry_id: str
    bundle_path: str
    kind: str = "historical"        # historical | exploiter | seed
    step: int = 0
    added_iter: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    goals_for: int = 0
    goals_against: int = 0
    ema_winrate: float = 0.5        # Main Agent's EMA winrate against this opponent


class PolicyZoo:
    """Atomic JSON-backed Policy Zoo with PFSP sampling and live win-rate tracking."""

    def __init__(
        self,
        zoo_dir: str | Path,
        *,
        max_size: int = 64,
        ema_alpha: float = 0.05,
    ) -> None:
        self.zoo_dir = Path(zoo_dir).resolve()
        self.zoo_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.zoo_dir / "zoo_index.json"
        self.max_size = max(1, int(max_size))
        self.ema_alpha = float(ema_alpha)
        self.entries: dict[str, ZooEntry] = {}
        self._load()

    def _load(self) -> None:
        if not self.index_path.is_file():
            return
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        for item in raw.get("entries", []):
            e = ZooEntry(**item)
            if Path(e.bundle_path).is_dir():
                self.entries[e.entry_id] = e

    def save(self) -> None:
        payload = {
            "entries": [asdict(e) for e in self.entries.values()],
        }
        tmp_fd, tmp_name = tempfile.mkstemp(dir=self.zoo_dir, prefix="zoo_", suffix=".tmp")
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, self.index_path)
        finally:
            if Path(tmp_name).exists():
                Path(tmp_name).unlink(missing_ok=True)

    def __len__(self) -> int:
        return len(self.entries)

    def register_bundle(
        self,
        bundle_dir: str | Path,
        *,
        kind: str = "historical",
        added_iter: int = 0,
    ) -> ZooEntry:
        bdir = Path(bundle_dir).resolve()
        meta_path = bdir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Checkpoint bundle missing meta.json: {bdir}")
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta = BundleMeta(**{k: raw_meta[k] for k in BundleMeta.__dataclass_fields__ if k in raw_meta})
        entry_id = f"{kind}_{meta.run_name}_s{meta.step}_{meta.policy_hash[:10]}"
        if entry_id in self.entries:
            return self.entries[entry_id]

        entry = ZooEntry(
            entry_id=entry_id,
            bundle_path=str(bdir),
            kind=kind,
            step=int(meta.step),
            added_iter=int(added_iter),
            ema_winrate=0.5,
        )
        self.entries[entry_id] = entry
        self._prune()
        self.save()
        return entry

    def _prune(self) -> None:
        if len(self.entries) <= self.max_size:
            return
        # Never prune seed/exploiter entries first; prune oldest/easiest historical snapshots
        historical = [e for e in self.entries.values() if e.kind == "historical"]
        historical.sort(key=lambda e: (e.added_iter, e.step))
        while len(self.entries) > self.max_size and historical:
            victim = historical.pop(0)
            self.entries.pop(victim.entry_id, None)

    def pfsp_weights(self, *, mode: str = "hard", power: float = 2.0) -> dict[str, float]:
        if not self.entries:
            return {}
        raw: dict[str, float] = {}
        for eid, e in self.entries.items():
            w = max(0.0, min(1.0, float(e.ema_winrate)))
            if mode == "hard":
                # Focus on opponents that beat or challenge the Main Agent
                raw[eid] = ((1.0 - w) + 0.05) ** power
            elif mode == "variance":
                # Focus on ~50/50 matchups with maximum win-rate variance
                raw[eid] = (w * (1.0 - w) + 0.05) ** power
            elif mode == "uniform":
                raw[eid] = 1.0
            else:
                raise ValueError(f"Unknown PFSP mode '{mode}' (expected hard|variance|uniform)")
        total = sum(raw.values())
        return {eid: val / total for eid, val in raw.items()}

    def sample_pfsp(
        self,
        k: int,
        *,
        mode: str = "hard",
        power: float = 2.0,
        rng: random.Random | None = None,
    ) -> list[ZooEntry]:
        if not self.entries or k <= 0:
            return []
        r = rng or random
        weights_map = self.pfsp_weights(mode=mode, power=power)
        ids = list(weights_map.keys())
        probs = [weights_map[i] for i in ids]
        # Sample without replacement up to available unique entries
        chosen: list[ZooEntry] = []
        pool_ids = list(ids)
        pool_probs = list(probs)
        n_pick = min(k, len(pool_ids))
        for _ in range(n_pick):
            tot = sum(pool_probs)
            u = r.random() * tot
            acc = 0.0
            sel_idx = len(pool_ids) - 1
            for idx, p in enumerate(pool_probs):
                acc += p
                if u <= acc:
                    sel_idx = idx
                    break
            eid = pool_ids.pop(sel_idx)
            pool_probs.pop(sel_idx)
            chosen.append(self.entries[eid])
        return chosen

    def record_goal_event(self, entry_id: str, main_scored: bool) -> None:
        """Update live PFSP winrate from an observed goal scored/conceded against `entry_id`."""
        entry = self.entries.get(entry_id)
        if entry is None:
            return
        if main_scored:
            entry.goals_for += 1
            entry.wins += 1
            obs = 1.0
        else:
            entry.goals_against += 1
            entry.losses += 1
            obs = 0.0
        entry.ema_winrate = (1.0 - self.ema_alpha) * entry.ema_winrate + self.ema_alpha * obs

    def summary(self) -> dict[str, Any]:
        if not self.entries:
            return {"zoo_size": 0, "mean_winrate": 0.5, "worst_winrate": 0.5}
        wrs = [e.ema_winrate for e in self.entries.values()]
        return {
            "zoo_size": len(self.entries),
            "mean_winrate": sum(wrs) / len(wrs),
            "worst_winrate": min(wrs),
        }
