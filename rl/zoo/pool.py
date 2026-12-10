"""Phase 3 Versioned Policy Zoo & Prioritized Fictitious Self-Play (PFSP) matchmaker."""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rl.zoo.bundle import BundleMeta, load_checkpoint_bundle


EXTERNAL_BOT_DEFAULT_TEMPS: dict[str, float] = {
    "chronos": 0.15,
    "london": 0.0,
    "element": 0.0,
    "nexto": 0.0,
    "necto": 0.0,
}
SUPPORTED_EXTERNAL_BOTS: frozenset[str] = frozenset(EXTERNAL_BOT_DEFAULT_TEMPS.keys())
MULTIMODE_EXTERNAL_BOTS: frozenset[str] = frozenset({"necto", "nexto", "chronos"})


def parse_external_spec_modes(spec: str) -> tuple[str, float, str, str, list[int] | None]:
    """Parse an external League opponent spec into `(bot_name, temperature, entry_id, bundle_path, modes)`.

    Accepts bare names (`"chronos"`, `"external://chronos"`), temperature-tiered specs
    (`"chronos@t0.70"`, `"external://chronos@t0.5"`, `"london@t0.0"`), and optional trailing mode
    filters (`"chronos@t0.70[2,3]"`, `"chronos@t0.70#2,3"`, `"london@t0.0[1]"`).
    Explicitly rejects `ripple`, which is permanently held-out per AGENTS.md.
    """
    raw = str(spec).strip().lower()
    if raw.startswith("external://"):
        raw = raw[len("external://") :]
    if not raw:
        raise ValueError("Empty external opponent spec")

    explicit_modes: list[int] | None = None
    mode_tag: str | None = None
    if raw.endswith("]") and "[" in raw:
        raw, mode_tag = raw[:-1].rsplit("[", 1)
    elif "#" in raw:
        raw, mode_tag = raw.rsplit("#", 1)
    raw = raw.strip()
    if mode_tag is not None:
        parts = [p.strip() for p in mode_tag.split(",") if p.strip()]
        if not parts or not all(p.isdigit() for p in parts):
            raise ValueError(
                f"Invalid mode filter in external opponent spec {spec!r}; "
                "expected e.g. 'chronos@t0.70[2,3]' or 'chronos@t0.70#2,3'"
            )
        parsed = sorted({int(p) for p in parts})
        if any(m not in (1, 2, 3) for m in parsed):
            raise ValueError(f"External opponent modes must be in {{1, 2, 3}}, got {parsed} in {spec!r}")
        explicit_modes = parsed

    temp_explicit: float | None = None
    if "@" in raw:
        base_name, tag = raw.split("@", 1)
        base_name = base_name.strip()
        tag = tag.strip()
        if tag.startswith("t"):
            tag = tag[1:]
        try:
            temp_explicit = float(tag)
        except ValueError as exc:
            raise ValueError(
                f"Invalid temperature suffix in external opponent spec {spec!r}; "
                "expected e.g. 'chronos@t0.5'"
            ) from exc
        if temp_explicit < 0.0 or not math.isfinite(temp_explicit):
            raise ValueError(f"External opponent temperature must be finite and >= 0, got {temp_explicit}")
    else:
        base_name = raw

    if base_name == "ripple":
        raise ValueError(
            "Ripple (1468 Elo) is permanently held-out per AGENTS.md and cannot be registered in PolicyZoo."
        )
    if base_name not in SUPPORTED_EXTERNAL_BOTS:
        raise ValueError(
            f"Unsupported external League opponent {spec!r}; supported: {sorted(SUPPORTED_EXTERNAL_BOTS)}"
        )

    native_modes = {1, 2, 3} if base_name in MULTIMODE_EXTERNAL_BOTS else {1}
    if explicit_modes is not None and not set(explicit_modes).issubset(native_modes):
        raise ValueError(
            f"External bot {base_name!r} only supports modes {sorted(native_modes)}, "
            f"cannot restrict to {explicit_modes} in {spec!r}"
        )

    if temp_explicit is None:
        temp = float(EXTERNAL_BOT_DEFAULT_TEMPS[base_name])
        return base_name, temp, f"external_{base_name}", f"external://{base_name}", explicit_modes

    t_tag = f"{temp_explicit:.4f}".rstrip("0").rstrip(".")
    if t_tag == "" or t_tag == "-0":
        t_tag = "0"
    return (
        base_name,
        float(temp_explicit),
        f"external_{base_name}_t{t_tag}",
        f"external://{base_name}@t{t_tag}",
        explicit_modes,
    )


def parse_external_spec(spec: str) -> tuple[str, float, str, str]:
    """Parse an external League opponent spec into `(bot_name, temperature, entry_id, bundle_path)`."""
    base_name, temp, entry_id, bundle_path, _modes = parse_external_spec_modes(spec)
    return base_name, temp, entry_id, bundle_path


def parse_bundle_mode_spec(spec: str | Path) -> tuple[str, list[int] | None]:
    """Parse optional '@1' or '@1,2,3' mode tag suffix from a seed bundle path."""
    s = str(spec)
    if "@" in s:
        base, tag = s.rsplit("@", 1)
        parts = [p.strip() for p in tag.split(",") if p.strip()]
        if parts and all(p.isdigit() for p in parts):
            modes = sorted({int(p) for p in parts if int(p) in (1, 2, 3)})
            if modes:
                return base, modes
    return s, None


def _new_mode_stat(ema_winrate: float = 0.5) -> dict[str, float | int]:
    return {
        "games": 0,
        "wins": 0,
        "losses": 0,
        "goals_for": 0,
        "goals_against": 0,
        "ko_goals_for": 0,
        "ko_goals_against": 0,
        "op_goals_for": 0,
        "op_goals_against": 0,
        "ema_winrate": float(ema_winrate),
    }


def _normalize_mode_stat(
    raw: dict[str, Any] | None, *, default_ema_winrate: float = 0.5
) -> dict[str, float | int]:
    stat = _new_mode_stat(default_ema_winrate)
    if not isinstance(raw, dict):
        return stat
    for k in (
        "games",
        "wins",
        "losses",
        "goals_for",
        "goals_against",
        "ko_goals_for",
        "ko_goals_against",
        "op_goals_for",
        "op_goals_against",
    ):
        if k in raw:
            stat[k] = int(raw[k])
    if "ema_winrate" in raw:
        stat["ema_winrate"] = float(raw["ema_winrate"])
    if stat["games"] == 0 and (stat["wins"] > 0 or stat["losses"] > 0):
        stat["games"] = int(stat["wins"]) + int(stat["losses"])
    return stat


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
    ko_goals_for: int = 0
    ko_goals_against: int = 0
    op_goals_for: int = 0
    op_goals_against: int = 0
    ema_winrate: float = 0.5        # Main Agent's EMA winrate against this opponent
    supported_modes: list[int] = field(default_factory=lambda: [1, 2, 3])
    mode_stats: dict[int, dict[str, float | int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.supported_modes = sorted({int(m) for m in (self.supported_modes or [1, 2, 3])})
        if self.mode_stats:
            self.mode_stats = {
                int(k): _normalize_mode_stat(v, default_ema_winrate=self.ema_winrate)
                for k, v in self.mode_stats.items()
            }
        else:
            # Backward-compatible initialization from legacy top-level fields.
            self.mode_stats = {}
            legacy_games = int(self.wins) + int(self.losses) + int(self.draws)
            for m in self.supported_modes:
                ms = _new_mode_stat(self.ema_winrate)
                if len(self.supported_modes) == 1 and legacy_games > 0:
                    ms["games"] = legacy_games
                    ms["wins"] = int(self.wins)
                    ms["losses"] = int(self.losses)
                    ms["goals_for"] = int(self.goals_for)
                    ms["goals_against"] = int(self.goals_against)
                    ms["ko_goals_for"] = int(self.ko_goals_for)
                    ms["ko_goals_against"] = int(self.ko_goals_against)
                    ms["op_goals_for"] = int(self.op_goals_for)
                    ms["op_goals_against"] = int(self.op_goals_against)
                self.mode_stats[m] = ms


class PolicyZoo:
    """Atomic JSON-backed Policy Zoo with PFSP sampling and live win-rate tracking."""

    def __init__(
        self,
        zoo_dir: str | Path,
        *,
        max_size: int = 64,
        ema_alpha: float = 0.05,
        ko_ema_weight: float = 0.25,
    ) -> None:
        self.zoo_dir = Path(zoo_dir).resolve()
        self.zoo_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.zoo_dir / "zoo_index.json"
        self.max_size = max(1, int(max_size))
        self.ema_alpha = float(ema_alpha)
        self.ko_ema_weight = max(0.0, min(1.0, float(ko_ema_weight)))
        self.entries: dict[str, ZooEntry] = {}
        self._load()

    def _load(self) -> None:
        if not self.index_path.is_file():
            return
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        valid_fields = set(ZooEntry.__dataclass_fields__.keys())
        for item in raw.get("entries", []):
            filtered = {k: v for k, v in item.items() if k in valid_fields}
            e = ZooEntry(**filtered)
            if e.kind == "external" or Path(e.bundle_path).is_dir():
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
        supported_modes: list[int] | None = None,
    ) -> ZooEntry:
        raw_path, parsed_modes = parse_bundle_mode_spec(bundle_dir)
        bdir = Path(raw_path).resolve()
        meta_path = bdir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Checkpoint bundle missing meta.json: {bdir}")
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta = BundleMeta(**{k: raw_meta[k] for k in BundleMeta.__dataclass_fields__ if k in raw_meta})
        modes = (
            sorted({int(m) for m in supported_modes})
            if supported_modes is not None
            else (
                parsed_modes
                if parsed_modes is not None
                else (
                    sorted({int(m) for m in raw_meta["supported_modes"]})
                    if isinstance(raw_meta.get("supported_modes"), list) and raw_meta["supported_modes"]
                    else [1, 2, 3]
                )
            )
        )
        entry_id = f"{kind}_{meta.run_name}_s{meta.step}_{meta.policy_hash[:10]}"
        if entry_id in self.entries:
            if supported_modes is not None or parsed_modes is not None:
                existing = self.entries[entry_id]
                existing.supported_modes = modes
                for m in modes:
                    existing.mode_stats.setdefault(m, _new_mode_stat(existing.ema_winrate))
                self.save()
            return self.entries[entry_id]

        entry = ZooEntry(
            entry_id=entry_id,
            bundle_path=str(bdir),
            kind=kind,
            step=int(meta.step),
            added_iter=int(added_iter),
            ema_winrate=0.5,
            supported_modes=modes,
        )
        self.entries[entry_id] = entry
        self._prune(protected_ids=protected_ids)
        self.save()
        return entry

    def register_external(
        self,
        bot_name: str,
        *,
        initial_winrate: float = 0.25,
    ) -> ZooEntry:
        """Register an external RLBot anchor (`element|necto|nexto|london|chronos`, optional `@t<temp>` & `[modes]`)."""
        base_name, _temp, entry_id, bundle_path, explicit_modes = parse_external_spec_modes(bot_name)
        modes = (
            explicit_modes
            if explicit_modes is not None
            else ([1, 2, 3] if base_name in MULTIMODE_EXTERNAL_BOTS else [1])
        )
        if entry_id in self.entries:
            existing = self.entries[entry_id]
            if explicit_modes is not None and existing.supported_modes != modes:
                existing.supported_modes = modes
                for m in modes:
                    existing.mode_stats.setdefault(m, _new_mode_stat(existing.ema_winrate))
                self.save()
            return existing
        entry = ZooEntry(
            entry_id=entry_id,
            bundle_path=bundle_path,
            kind="external",
            step=0,
            added_iter=0,
            ema_winrate=float(initial_winrate),
            supported_modes=modes,
        )
        self.entries[entry_id] = entry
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

    def pfsp_weights(
        self,
        *,
        mode: str = "hard",
        power: float = 2.0,
        target_winrate: float = 0.40,
        sigma: float = 0.22,
        floor: float = 0.03,
        kind_filter: set[str] | None = None,
        team_size: int | None = None,
    ) -> dict[str, float]:
        pool = {
            eid: e
            for eid, e in self.entries.items()
            if (kind_filter is None or e.kind in kind_filter)
            and (team_size is None or int(team_size) in e.supported_modes)
        }
        if not pool:
            return {}
        raw: dict[str, float] = {}
        sig2 = max(float(sigma) ** 2, 1e-6)
        for eid, e in pool.items():
            if team_size is not None:
                ms = e.mode_stats.get(int(team_size))
                if ms is not None and int(ms.get("games", 0)) > 0:
                    w = max(0.0, min(1.0, float(ms["ema_winrate"])))
                    total_goals = int(ms.get("goals_for", 0)) + int(ms.get("goals_against", 0))
                else:
                    w = max(0.0, min(1.0, float(e.ema_winrate)))
                    total_goals = int(e.goals_for) + int(e.goals_against)
            else:
                w = max(0.0, min(1.0, float(e.ema_winrate)))
                total_goals = int(e.goals_for) + int(e.goals_against)
            if e.kind == "cheese" and total_goals >= 20 and w >= 0.98:
                raw[eid] = 0.0
                continue
            if mode == "hard":
                # Focus on opponents that beat or challenge the Main Agent
                raw[eid] = ((1.0 - w) + 0.05) ** power
            elif mode == "variance":
                # Focus on ~50/50 matchups with maximum win-rate variance
                raw[eid] = (w * (1.0 - w) + 0.05) ** power
            elif mode == "matchmaking":
                # Gaussian skill-band centered at target_winrate (~0.40) + permanent non-zero floor
                raw[eid] = float(floor) + math.exp(-((w - float(target_winrate)) ** 2) / (2.0 * sig2))
            elif mode == "uniform":
                raw[eid] = 1.0
            else:
                raise ValueError(
                    f"Unknown PFSP mode '{mode}' (expected hard|variance|matchmaking|uniform)"
                )
        total = sum(raw.values())
        if total <= 0.0:
            n = len(pool)
            return {eid: 1.0 / n for eid in pool}
        return {eid: val / total for eid, val in raw.items()}

    def sample_pfsp(
        self,
        k: int,
        *,
        mode: str = "hard",
        power: float = 2.0,
        target_winrate: float = 0.40,
        sigma: float = 0.22,
        floor: float = 0.03,
        kind_filter: set[str] | None = None,
        team_size: int | None = None,
        min_seed_fraction: float = 0.0,
        min_exploiter_fraction: float = 0.0,
        rng: random.Random | None = None,
    ) -> list[ZooEntry]:
        if not self.entries or k <= 0:
            return []
        r = rng or random
        weights_map = self.pfsp_weights(
            mode=mode,
            power=power,
            target_winrate=target_winrate,
            sigma=sigma,
            floor=floor,
            kind_filter=kind_filter,
            team_size=team_size,
        )
        if not weights_map:
            return []

        def _draw_without_replacement(
            pool_ids: list[str], pool_probs: list[float], n_pick: int
        ) -> list[ZooEntry]:
            out: list[ZooEntry] = []
            pids = list(pool_ids)
            pprobs = list(pool_probs)
            for _ in range(min(n_pick, len(pids))):
                tot = sum(pprobs)
                u = r.random() * tot
                acc = 0.0
                sel_idx = len(pids) - 1
                for idx, p in enumerate(pprobs):
                    acc += p
                    if u <= acc:
                        sel_idx = idx
                        break
                eid = pids.pop(sel_idx)
                pprobs.pop(sel_idx)
                out.append(self.entries[eid])
            return out

        chosen: list[ZooEntry] = []
        chosen_ids: set[str] = set()

        # AlphaStar Main Exploiter slot reservation: sample kind=='exploiter' entries
        # via hard PFSP ((1 - w) + 0.05)^p so unbroken exploiters that beat Main get
        # immediate priority, while solved exploiters naturally decay toward zero.
        exp_frac = max(0.0, min(1.0, float(min_exploiter_fraction)))
        if exp_frac > 0.0:
            exp_ids = [i for i in weights_map if self.entries[i].kind == "exploiter"]
            if exp_ids:
                n_exp = min(len(exp_ids), k, int(math.ceil(k * exp_frac)))
                hard_exp_weights = self.pfsp_weights(
                    mode="hard",
                    power=power,
                    kind_filter={"exploiter"},
                    team_size=team_size,
                )
                exp_probs = [hard_exp_weights.get(i, weights_map[i]) for i in exp_ids]
                picked_exps = _draw_without_replacement(exp_ids, exp_probs, n_exp)
                chosen.extend(picked_exps)
                chosen_ids.update(e.entry_id for e in picked_exps)

        seed_frac = max(0.0, min(1.0, float(min_seed_fraction)))
        if seed_frac > 0.0 and len(chosen) < k:
            seed_ids = [
                i for i in weights_map
                if self.entries[i].kind == "seed" and i not in chosen_ids
            ]
            if seed_ids:
                n_seeds = min(len(seed_ids), k - len(chosen), int(math.ceil(k * seed_frac)))
                seed_probs = [weights_map[i] for i in seed_ids]
                picked_seeds = _draw_without_replacement(seed_ids, seed_probs, n_seeds)
                chosen.extend(picked_seeds)
                chosen_ids.update(e.entry_id for e in picked_seeds)

        rem_k = k - len(chosen)
        if rem_k > 0:
            rem_ids = [i for i in weights_map if i not in chosen_ids]
            rem_probs = [weights_map[i] for i in rem_ids]
            chosen.extend(_draw_without_replacement(rem_ids, rem_probs, rem_k))
        return chosen

    def record_goal_event(
        self,
        entry_id: str,
        main_scored: bool,
        *,
        team_size: int | None = None,
        is_kickoff: bool | None = None,
    ) -> None:
        """Update live PFSP winrate from an observed goal scored/conceded against `entry_id`.

        When `team_size` is provided, updates isolated `entry.mode_stats[team_size]` alongside
        top-level aggregate counters. When `is_kickoff=True`, records kickoff-specific counters
        and downweights the EMA update (`ko_ema_weight * ema_alpha`, default `0.25 * alpha`)
        so short kickoff streaks cannot mask 0% open-play winrate.
        """
        entry = self.entries.get(entry_id)
        if entry is None:
            return
        prev_top_wr = float(entry.ema_winrate)
        eff_alpha = self.ema_alpha * self.ko_ema_weight if is_kickoff is True else self.ema_alpha
        if main_scored:
            entry.goals_for += 1
            entry.wins += 1
            if is_kickoff is True:
                entry.ko_goals_for += 1
            elif is_kickoff is False:
                entry.op_goals_for += 1
            obs = 1.0
        else:
            entry.goals_against += 1
            entry.losses += 1
            if is_kickoff is True:
                entry.ko_goals_against += 1
            elif is_kickoff is False:
                entry.op_goals_against += 1
            obs = 0.0
        entry.ema_winrate = (1.0 - eff_alpha) * prev_top_wr + eff_alpha * obs

        if team_size is not None:
            ts = int(team_size)
            ms = entry.mode_stats.get(ts)
            if ms is None:
                ms = _new_mode_stat(prev_top_wr)
                entry.mode_stats[ts] = ms
            ms["games"] = int(ms["games"]) + 1
            if main_scored:
                ms["goals_for"] = int(ms["goals_for"]) + 1
                ms["wins"] = int(ms["wins"]) + 1
                if is_kickoff is True:
                    ms["ko_goals_for"] = int(ms["ko_goals_for"]) + 1
                elif is_kickoff is False:
                    ms["op_goals_for"] = int(ms["op_goals_for"]) + 1
            else:
                ms["goals_against"] = int(ms["goals_against"]) + 1
                ms["losses"] = int(ms["losses"]) + 1
                if is_kickoff is True:
                    ms["ko_goals_against"] = int(ms["ko_goals_against"]) + 1
                elif is_kickoff is False:
                    ms["op_goals_against"] = int(ms["op_goals_against"]) + 1
            ms["ema_winrate"] = (1.0 - eff_alpha) * float(ms["ema_winrate"]) + eff_alpha * obs

    def summary(self) -> dict[str, Any]:
        if not self.entries:
            return {"zoo_size": 0, "mean_winrate": 0.5, "worst_winrate": 0.5}
        wrs = [e.ema_winrate for e in self.entries.values()]
        return {
            "zoo_size": len(self.entries),
            "mean_winrate": sum(wrs) / len(wrs),
            "worst_winrate": min(wrs),
        }
