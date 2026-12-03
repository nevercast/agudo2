"""Phase 3 Versioned Policy Zoo & Prioritized Fictitious Self-Play (PFSP) matchmaker."""
from __future__ import annotations

import json
import os
import random
import shutil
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
        protected_ids: set[str] | None = None,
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
        self._prune(protected_ids=protected_ids)
        self.save()
        return entry

    def _prune(
        self,
        *,
        protected_ids: set[str] | None = None,
        min_eval_goals: int = 10,
        easy_winrate_threshold: float = 0.80,
    ) -> list[str]:
        """Evict excess historical snapshots, preferring easiest/dominated ones first.

        Never prunes non-historical entries (seed/exploiter/milestone) or currently
        protected IDs. Deletes evicted snapshot directories only if they reside inside
        `self.zoo_dir` so external seed bundles are never touched.
        """
        if len(self.entries) <= self.max_size:
            return []
        prot = protected_ids or set()
        evictable = [
            e
            for e in self.entries.values()
            if e.kind == "historical" and e.entry_id not in prot
        ]
        # Priority 0: evaluated & dominated (highest ema_winrate first, then oldest)
        # Priority 1: remaining historical snapshots (oldest first)
        def _evict_key(e: ZooEntry) -> tuple[int, float, int, int]:
            total_goals = int(e.goals_for) + int(e.goals_against)
            is_dominated = total_goals >= min_eval_goals and float(e.ema_winrate) >= easy_winrate_threshold
            if is_dominated:
                return (0, -float(e.ema_winrate), int(e.added_iter), int(e.step))
            return (1, 0.0, int(e.added_iter), int(e.step))

        evictable.sort(key=_evict_key)
        evicted: list[str] = []
        while len(self.entries) > self.max_size and evictable:
            victim = evictable.pop(0)
            self.entries.pop(victim.entry_id, None)
            evicted.append(victim.entry_id)
            vpath = Path(victim.bundle_path).resolve()
            if vpath.is_dir() and vpath != self.zoo_dir and vpath.is_relative_to(self.zoo_dir):
                shutil.rmtree(vpath, ignore_errors=True)
        return evicted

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
