"""Discover and instantiate Agudo2, external neural, and scripted bots strictly on CPU."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rl.eval.bots import (
    ATBAGoalShooterBot,
    ChronosBot,
    DelayedKickoffBot,
    DemoChaserBot,
    ElementBot,
    EntityTxPolicy,
    EvalPolicy,
    GalactusBot,
    GoalLineCamperBot,
    LondonBot,
    NectoBot,
    NextoBot,
    TensorBot,
    policy_act_controls,
)
from rl.eval.ripple import RippleActionMode, RippleBot

REPO_ROOT = Path(__file__).resolve().parents[1]
PLAYER_DISPLAY_NAMES_PATH = Path(__file__).resolve().parent / "vis" / "player_model_names.json"


def load_display_name_overrides(path: str | Path | None = None) -> dict[str, str]:
    """Load player-only bot display name overrides `{bot_id: custom_name}` (never affects training/eval)."""
    p = Path(path) if path is not None else PLAYER_DISPLAY_NAMES_PATH
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in raw.items():
        ks = str(k).strip()
        vs = str(v).strip()
        if ks and vs:
            out[ks] = vs
    return out


def save_display_name_overrides(overrides: dict[str, str], path: str | Path | None = None) -> Path:
    """Persist player-only bot display name overrides atomically (blank values revert to default)."""
    p = Path(path) if path is not None else PLAYER_DISPLAY_NAMES_PATH
    clean = {str(k).strip(): str(v).strip() for k, v in overrides.items() if str(k).strip() and str(v).strip()}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(clean, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p


@dataclass(frozen=True)
class BotSpec:
    """Metadata describing a selectable bot in the Match Setup UI."""

    bot_id: str
    display_name: str
    category: str  # "Agudo2" | "External Neural" | "Scripted" | "Agudo2 Ablations" | "Agudo2 Zoo & Exploiters" | "Custom"
    description: str
    path: str | None = None
    supports_multicar_native: bool = True
    elo: float | None = None
    elo_se: float | None = None
    elo_games: int = 0
    cumulative_steps: int | None = None
    is_flagship: bool = True
    is_trunk: bool = False
    policy_hash: str | None = None
    lineage_summary: str = ""


class _NearestOpponent1v1Adapter:
    """Adapts 1v1-only MLP bots (London / Element) so they can safely play in 2v2 / 2v3 / 3v3."""

    def __init__(self, inner: EvalPolicy) -> None:
        self._inner = inner
        self.name = getattr(inner, "name", "1v1_bot")
        self.native_tick_skip = getattr(inner, "native_tick_skip", 8)
        self.native_action_delay = getattr(inner, "native_action_delay", 7)

    def reset(self) -> None:
        self._inner.reset()

    def _project_1v1(self, arena_state: dict[str, Any], player_idx: int) -> tuple[dict[str, Any], int]:
        cars = arena_state["cars"]
        if len(cars) == 2:
            return arena_state, player_idx
        ego = cars[player_idx]
        ego_team = int(ego["team"])
        ex, ey, ez = ego["pos"]
        opps = [c for i, c in enumerate(cars) if i != player_idx and int(c["team"]) != ego_team]
        if not opps:
            opps = [c for i, c in enumerate(cars) if i != player_idx]
        if not opps:
            # Degenerate solo-car arena: synthesize a far-away dummy opponent
            dummy = dict(ego)
            dummy["team"] = 1 - ego_team
            dummy["pos"] = (0.0, 4800.0 if ego_team == 0 else -4800.0, 17.0)
            dummy["vel"] = (0.0, 0.0, 0.0)
            opp = dummy
        else:
            def _dist2(c: dict[str, Any]) -> float:
                cx, cy, cz = c["pos"]
                # Prefer non-demoed opponents closest to the ball/ego
                pen = 1e12 if c.get("is_demoed") else 0.0
                return pen + (cx - ex) ** 2 + (cy - ey) ** 2 + (cz - ez) ** 2

            opp = min(opps, key=_dist2)
        projected = {
            "tick_count": arena_state["tick_count"],
            "ball": arena_state["ball"],
            "boost_pads": arena_state["boost_pads"],
            "cars": [ego, opp],
        }
        return projected, 0

    def act_controls(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> np.ndarray:
        proj, pidx = self._project_1v1(arena_state, player_idx)
        return policy_act_controls(self._inner, proj, pidx, entity_obs, entity_mask, action_mask)

    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        proj, pidx = self._project_1v1(arena_state, player_idx)
        return self._inner.act(proj, pidx, entity_obs, entity_mask, action_mask)


class _SharedEntityTxView:
    """Lightweight per-slot wrapper around a shared read-only EntityTxPolicy on CPU."""

    def __init__(self, shared: EntityTxPolicy, deterministic: bool, temperature: float | None = None) -> None:
        self._shared = shared
        if temperature is None:
            self.temperature = 0.0 if deterministic else 1.0
        else:
            self.temperature = max(0.0, float(temperature))
        self.deterministic = bool(self.temperature <= 0.0)
        self.name = shared.name
        self.is_factored = shared.is_factored
        self.native_tick_skip = getattr(shared, "native_tick_skip", 8)
        self.native_action_delay = getattr(shared, "native_action_delay", 7)

    def reset(self) -> None:
        pass

    def act_controls(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> np.ndarray:
        prev_d = self._shared.deterministic
        prev_t = getattr(self._shared, "temperature", 0.0 if prev_d else 1.0)
        self._shared.deterministic = self.deterministic
        self._shared.temperature = self.temperature
        try:
            return self._shared.act_controls(arena_state, player_idx, entity_obs, entity_mask, action_mask)
        finally:
            self._shared.deterministic = prev_d
            self._shared.temperature = prev_t

    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        prev_d = self._shared.deterministic
        prev_t = getattr(self._shared, "temperature", 0.0 if prev_d else 1.0)
        self._shared.deterministic = self.deterministic
        self._shared.temperature = self.temperature
        try:
            return self._shared.act(arena_state, player_idx, entity_obs, entity_mask, action_mask)
        finally:
            self._shared.deterministic = prev_d
            self._shared.temperature = prev_t


def _format_step(step: Any) -> str:
    try:
        n = int(step)
    except (TypeError, ValueError):
        return ""
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.0f}M"
    if n >= 1_000:
        return f"{n / 1e3:.0f}k"
    return str(n)


def _is_entity_tx_meta(meta: dict[str, Any]) -> bool:
    """Return True iff `meta.json` describes a CPU-loadable EntityTx checkpoint (excludes Pico/MLP models)."""
    arch_name = str(meta.get("arch_name") or "")
    if "EntityTx" in arch_name:
        return True
    # Explicitly reject non-EntityTx architectures (e.g. runs/pico/* looped_tx, res_mlp, baseline_mlp)
    if meta.get("arch") and not arch_name:
        return False
    mcfg = meta.get("model_config")
    return isinstance(mcfg, dict) and ("d_model" in mcfg or "entity_dim" in mcfg)


@dataclass(frozen=True)
class _LedgerSnapshot:
    by_hash: dict[str, tuple[float, float | None, int]]  # policy_hash -> (elo_1v1, se, games)
    by_name: dict[str, tuple[float, float | None, int]]  # candidate name -> (elo_1v1, se, games)
    by_run_step: dict[str, tuple[float, float | None, int]]  # run@step -> (elo_1v1, se, games)
    nexto_elo_1v1: float


_LEDGER_SNAPSHOT_CACHE: dict[str, tuple[tuple[tuple[str, int, int], ...], _LedgerSnapshot]] = {}


def _ordered_ledger_paths(repo_root: Path) -> list[Path]:
    runs_dir = repo_root / "runs"
    if not runs_dir.is_dir():
        return []
    preferred = [
        runs_dir / "gauntlet_8anchor_5b_ledger" / "ledger.sqlite",
        runs_dir / "phase_c_eval" / "gauntlet_fixed_nexto_ledger" / "ledger.sqlite",
        runs_dir / "gauntlet_6anchor_ledger" / "ledger.sqlite",
    ]
    seen: set[Path] = set()
    ordered: list[Path] = []
    for p in preferred:
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                ordered.append(rp)
    for p in sorted(runs_dir.rglob("ledger.sqlite")):
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            ordered.append(rp)
    return ordered


def _load_ledger_snapshot(repo_root: Path) -> _LedgerSnapshot:
    """Load canonical 8-anchor 1v1 Gauntlet ratings keyed by `policy_hash`, `name`, and `run@step`.

    Automatically invalidates whenever any `ledger.sqlite` file's `(mtime_ns, size)` changes.
    """
    import sqlite3

    root_key = str(repo_root.resolve())
    ordered = _ordered_ledger_paths(repo_root)
    sig_list: list[tuple[str, int, int]] = []
    for p in ordered:
        try:
            st = p.stat()
            sig_list.append((str(p), int(st.st_mtime_ns), int(st.st_size)))
        except OSError:
            continue
    sig = tuple(sig_list)
    cached = _LEDGER_SNAPSHOT_CACHE.get(root_key)
    if cached is not None and cached[0] == sig:
        return cached[1]

    by_hash: dict[str, tuple[float, float | None, int]] = {}
    by_name: dict[str, tuple[float, float | None, int]] = {}
    by_run_step: dict[str, tuple[float, float | None, int]] = {}
    anchor_1v1 = _RLGYM_NEXTO_ELO["1v1"]

    for db_path in ordered:
        try:
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cur = con.cursor()
            cands = {
                str(r[0]): (str(r[1]), int(r[2] or 0), str(r[3] or ""))
                for r in cur.execute("SELECT policy_hash, name, step, source_run_id FROM candidates")
            }
            row = cur.execute("SELECT body FROM ratings ORDER BY rowid DESC LIMIT 1").fetchone()
            game_counts: dict[str, int] = {}
            try:
                for lh, rh in cur.execute("SELECT left_policy_hash, right_policy_hash FROM games"):
                    game_counts[str(lh)] = game_counts.get(str(lh), 0) + 1
                    game_counts[str(rh)] = game_counts.get(str(rh), 0) + 1
            except Exception:
                pass
            con.close()
            if not row or not row[0]:
                continue
            rats = json.loads(row[0])
            nexto_raw: float | None = None
            for h, info in rats.items():
                if cands.get(h, ("", 0, ""))[0] == "external_nexto":
                    nexto_raw = float(info.get("elo", 0.0))
                    break
            if nexto_raw is None:
                continue
            shift = anchor_1v1 - nexto_raw
            for h, info in rats.items():
                nm, stp, run_id = cands.get(h, ("", 0, ""))
                val = float(info.get("elo", 0.0)) + shift
                if not math.isfinite(val) or val < -1000.0 or val > 4000.0:
                    continue
                se_raw = info.get("standard_error")
                se_val = float(se_raw) if (se_raw is not None and math.isfinite(float(se_raw))) else None
                ng = int(game_counts.get(h, 0))
                entry = (val, se_val, ng)
                if h not in by_hash:
                    by_hash[h] = entry
                if nm and nm not in by_name:
                    by_name[nm] = entry
                if run_id and stp > 0:
                    rk = f"{run_id}@step{stp}"
                    if rk not in by_run_step:
                        by_run_step[rk] = entry
        except Exception:
            continue

    snap = _LedgerSnapshot(
        by_hash=by_hash,
        by_name=by_name,
        by_run_step=by_run_step,
        nexto_elo_1v1=anchor_1v1,
    )
    _LEDGER_SNAPSHOT_CACHE[root_key] = (sig, snap)
    return snap


def _compute_dag_cumulative_steps(
    nodes_by_hash: dict[str, dict[str, Any]],
) -> tuple[dict[str, int], dict[str, list[str]]]:
    """Walk `policy_hash -> parent_policy_hash` DAG across all discovered checkpoints for exact cumulative steps."""
    memo_steps: dict[str, int] = {}
    memo_chain: dict[str, list[str]] = {}

    def _walk(ph: str, visiting: set[str]) -> tuple[int, list[str]]:
        if ph in memo_steps:
            return memo_steps[ph], memo_chain[ph]
        if not ph or ph not in nodes_by_hash or ph in visiting:
            return 0, []
        visiting.add(ph)
        node = nodes_by_hash[ph]
        meta = node["meta"]
        step = int(meta.get("step", 0) or 0)
        folder = node["folder"]
        pph = str(meta.get("parent_policy_hash") or "").strip()
        if not pph or pph not in nodes_by_hash:
            res_s = step
            res_c = [f"{folder} ({_format_step(step) or '0'})"]
        else:
            p_step, p_chain = _walk(pph, visiting)
            p_meta = nodes_by_hash[pph]["meta"]
            if p_step < 50_000_000:
                # Ignore tiny <50M critic-warmup roots so milestone steps reflect actual RL training
                res_s = step
                res_c = [f"{folder} ({_format_step(step) or '0'})"]
            elif meta.get("run_name") and meta.get("run_name") == p_meta.get("run_name") and step >= int(p_meta.get("step", 0) or 0):
                # Same run resumed with continuous step counter: do not double-count
                res_s = step
                res_c = [f"{folder} ({_format_step(step) or '0'})"]
            else:
                res_s = p_step + step
                res_c = p_chain + [f"{folder} (+{_format_step(step) or '0'})"]
        visiting.discard(ph)
        memo_steps[ph] = res_s
        memo_chain[ph] = res_c
        return res_s, res_c

    for h in nodes_by_hash:
        _walk(h, set())
    return memo_steps, memo_chain


def _detect_gen_tag(rel: str, folder: str, run_name: str, chain: list[str]) -> str:
    hay = f"{rel} {folder} {run_name} {' '.join(chain)}".lower()
    if "gen5" in hay or rel.startswith("tier2_ablations/") or rel.startswith("phase4_core/") or rel.startswith("phase3_ablations/"):
        return "Gen5"
    if "gen4" in hay:
        return "Gen4"
    if "gen3" in hay:
        return "Gen3"
    if "gen2" in hay:
        return "Gen2"
    return ""


def _discover_checkpoint_specs(repo_root: Path, snap: _LedgerSnapshot) -> list[BotSpec]:
    runs_dir = repo_root / "runs"
    if not runs_dir.is_dir():
        return []

    raw_items: list[dict[str, Any]] = []
    for meta_path in sorted(runs_dir.rglob("meta.json")):
        bundle_dir = meta_path.parent
        if not any((bundle_dir / fn).is_file() for fn in ("weights.pt", "actor.pt", "model.pt")):
            continue
        meta: dict[str, Any] = {}
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not _is_entity_tx_meta(meta):
            continue
        rel = bundle_dir.relative_to(runs_dir).as_posix()
        raw_items.append(
            {
                "rel": rel,
                "folder": bundle_dir.name,
                "bundle_dir": bundle_dir,
                "meta": meta,
                "policy_hash": str(meta.get("policy_hash") or "").strip(),
            }
        )

    if not raw_items:
        return []

    # Deduplicate identical `policy_hash` bundles (prefer canonical `checkpoints/` over `latest_resume`)
    def _path_rank(rel: str) -> tuple[int, int, str]:
        is_resume = 1 if ("latest_resume" in rel or "/resume" in rel) else 0
        is_ckpt = 0 if "/checkpoints/" in rel or rel.startswith("checkpoints/") else 1
        return (is_resume, is_ckpt, rel)

    by_hash_item: dict[str, dict[str, Any]] = {}
    deduped: list[dict[str, Any]] = []
    for item in raw_items:
        ph = item["policy_hash"]
        if not ph:
            deduped.append(item)
            continue
        prev = by_hash_item.get(ph)
        if prev is None or _path_rank(item["rel"]) < _path_rank(prev["rel"]):
            by_hash_item[ph] = item
    deduped.extend(by_hash_item.values())

    # Build Merkle DAG node map & exact cumulative steps
    cum_steps_map, chain_map = _compute_dag_cumulative_steps(by_hash_item)

    # Resolve Elo + cumulative steps per bundle
    for item in deduped:
        ph = item["policy_hash"]
        meta = item["meta"]
        branch_step = int(meta.get("step", 0) or 0)
        cum_step = cum_steps_map.get(ph, branch_step) if ph else branch_step
        item["cum_step"] = cum_step
        item["branch_step"] = branch_step
        item["chain"] = chain_map.get(ph, [f"{item['folder']} ({_format_step(branch_step) or '0'})"]) if ph else []

        elo_entry = snap.by_hash.get(ph) if ph else None
        if elo_entry is None:
            run_name = str(meta.get("run_name") or "")
            if run_name and branch_step > 0:
                elo_entry = snap.by_run_step.get(f"{run_name}@step{branch_step}")
        if elo_entry is not None:
            item["elo"], item["elo_se"], item["elo_games"] = elo_entry
        else:
            item["elo"], item["elo_se"], item["elo_games"] = None, None, 0

    # Auto-detect the Promoted Gen-5 Trunk by finding the deepest (highest cumulative-step bucket,
    # tie-broken by highest Elo) Gen-5 checkpoint and walking its `parent_policy_hash` spine to root!
    gen5_pool = [
        it
        for it in deduped
        if it["rel"].startswith("tier2_ablations/checkpoints/") or it["rel"].startswith("phase4_core/checkpoints/")
    ]
    trunk_hashes: set[str] = set()
    if gen5_pool:
        trunk_head = max(
            gen5_pool,
            key=lambda it: (
                int(round(it["cum_step"] / 5e8)),  # 0.5B step buckets keep latest 12B trunk ahead of 11B Elo noise
                it["elo"] if it["elo"] is not None else -1e9,
                it["cum_step"],
            ),
        )
        cur_h = trunk_head["policy_hash"]
        guard: set[str] = set()
        while cur_h and cur_h in by_hash_item and cur_h not in guard:
            guard.add(cur_h)
            node = by_hash_item[cur_h]
            if node["cum_step"] >= 50_000_000:
                trunk_hashes.add(cur_h)
            cur_h = str(node["meta"].get("parent_policy_hash") or "").strip()

    # Select top Gen-4 milestone(s) for historical comparison in Flagship list
    gen4_flagship_rels = {
        "checkpoints/gen4_634b_colab_exit",
        "checkpoints/gen4_5b_exit_final",
    }
    if not gen5_pool:
        # If no Gen-5 runs exist (e.g. minimal checkout), promote legacy `checkpoints/` as flagship
        for it in deduped:
            if it["rel"].startswith("checkpoints/"):
                gen4_flagship_rels.add(it["rel"])

    specs_with_sort: list[tuple[Any, BotSpec]] = []
    for item in deduped:
        rel = item["rel"]
        folder = item["folder"]
        meta = item["meta"]
        ph = item["policy_hash"]
        cum_step = int(item["cum_step"])
        branch_step = int(item["branch_step"])
        elo = item["elo"]
        elo_se = item["elo_se"]
        elo_games = int(item["elo_games"])
        chain = item["chain"]
        run_name = str(meta.get("run_name") or "")
        mcfg = meta.get("model_config") if isinstance(meta.get("model_config"), dict) else {}
        action_space = str(mcfg.get("action_space") or meta.get("action_space") or "discrete90")

        is_trunk = bool(ph and ph in trunk_hashes)
        is_gen4_flagship = rel in gen4_flagship_rels
        is_zoo_or_exp = rel.startswith("zoo_seeds/") or "/exploiters/" in rel or rel.startswith("tier2_ablations/exploiters/")

        if is_trunk or is_gen4_flagship:
            category = "Agudo2"
            is_flagship = True
        elif is_zoo_or_exp:
            category = "Agudo2 Zoo & Exploiters"
            is_flagship = False
        else:
            category = "Agudo2 Ablations"
            is_flagship = False

        step_str = _format_step(cum_step)
        elo_tag = f" ({int(round(elo))} Elo)" if elo is not None else " (unrated)" if category == "Agudo2" else ""
        gen_tag = _detect_gen_tag(rel, folder, run_name, chain)

        if category == "Agudo2":
            head = f"Agudo2 {gen_tag}".strip()
            step_part = f" {step_str}" if step_str and step_str != "0" else ""
            label = f"{head}{step_part} · {folder}{elo_tag}"
        elif category == "Agudo2 Ablations":
            step_part = f" {step_str}" if step_str and step_str != "0" else ""
            elo_part = f" ({int(round(elo))} Elo)" if elo is not None else ""
            label = f"Agudo2{step_part} · {folder}{elo_part}"
        elif "/exploiters/" in rel:
            step_part = f" ({step_str})" if step_str and step_str != "0" else ""
            label = f"Exploiter: {folder}{step_part}"
        else:
            elo_part = f" ({int(round(elo))} Elo)" if elo is not None else ""
            label = f"Zoo: {folder}{elo_part}"

        # Rich tooltip description with exact Elo ± SE, games, branch step, and lineage
        desc_parts = [f"EntityTx CPU ({action_space})"]
        if elo is not None:
            se_txt = f" ± {elo_se:.0f}" if elo_se is not None else ""
            g_txt = f", {elo_games}g" if elo_games > 0 else ""
            desc_parts.append(f"1v1 Gauntlet: {elo:.1f}{se_txt} Elo{g_txt}")
        if cum_step > 0:
            if branch_step > 0 and branch_step != cum_step:
                desc_parts.append(f"Steps: {_format_step(cum_step)} cumulative ({_format_step(branch_step)} branch)")
            else:
                desc_parts.append(f"Steps: {_format_step(cum_step)}")
        if is_trunk:
            desc_parts.append("Promoted Gen-5 Trunk")
        desc_parts.append(rel)
        lineage_str = " → ".join(chain) if len(chain) > 1 else ""
        if lineage_str:
            desc_parts.append(f"Lineage: {lineage_str}")
        desc = " | ".join(desc_parts)

        # Sorting:
        # 0 = Gen-5 Promoted Trunk (deepest cumulative step first, then Elo desc — pins 12B flagship #1!)
        # 1 = Gen-4 Flagships (cumulative step desc, Elo desc)
        # 2 = Agudo2 Ablations (Elo desc, cumulative step desc)
        # 3 = Agudo2 Zoo & Exploiters (Elo desc, folder)
        if is_trunk:
            sort_key = (0, -int(round(cum_step / 1e8)), -(elo if elo is not None else -1e9), folder)
        elif is_gen4_flagship:
            sort_key = (1, -cum_step, -(elo if elo is not None else -1e9), folder)
        elif category == "Agudo2 Ablations":
            sort_key = (2, 0 if elo is not None else 1, -(elo if elo is not None else -1e9), -cum_step, folder)
        else:
            sort_key = (3, 0 if elo is not None else 1, -(elo if elo is not None else -1e9), folder)

        specs_with_sort.append(
            (
                sort_key,
                BotSpec(
                    bot_id=f"ckpt:{rel}",
                    display_name=label,
                    category=category,
                    description=desc,
                    path=str(item["bundle_dir"]),
                    supports_multicar_native=True,
                    elo=round(elo, 1) if elo is not None else None,
                    elo_se=round(elo_se, 1) if elo_se is not None else None,
                    elo_games=elo_games,
                    cumulative_steps=cum_step if cum_step > 0 else None,
                    is_flagship=is_flagship,
                    is_trunk=is_trunk,
                    policy_hash=ph or None,
                    lineage_summary=lineage_str,
                ),
            )
        )

    specs_with_sort.sort(key=lambda pair: pair[0])
    return [pair[1] for pair in specs_with_sort]


def discover_bots(
    repo_root: str | Path | None = None,
    *,
    apply_overrides: bool = True,
    overrides_path: str | Path | None = None,
) -> list[BotSpec]:
    """Return all available CPU-runnable bots (Agudo2 checkpoints, external neural bots, scripted).

    Automatically resolves exact Merkle-DAG cumulative steps and 1v1 Gauntlet Elo from local
    `ledger.sqlite` (zero manual maintenance). When `apply_overrides` is True (default), optional
    player-only custom nicknames from `player_model_names.json` override `BotSpec.display_name`.
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    snap = _load_ledger_snapshot(root)
    ckpt_specs = _discover_checkpoint_specs(root, snap)

    # Split flagship Agudo2 vs non-flagship ablations/zoo so default order puts:
    # 1) Flagship/Trunk Agudo2 -> 2) External Neural (by Elo desc) -> 3) Scripted -> 4) Ablations & Zoo
    flagship_ckpts = [s for s in ckpt_specs if s.is_flagship]
    other_ckpts = [s for s in ckpt_specs if not s.is_flagship]

    def _ext_spec(
        bot_id: str,
        base_name: str,
        desc: str,
        path: str,
        supports_multicar_native: bool = True,
    ) -> BotSpec:
        lname = _EXT_BOT_TO_LEDGER_NAME.get(bot_id, "")
        entry = snap.by_name.get(lname) if lname else None
        if entry is None and bot_id == "ext:nexto":
            entry = (snap.nexto_elo_1v1, None, 0)
        elo = round(entry[0], 1) if entry is not None else None
        se = round(entry[1], 1) if (entry is not None and entry[1] is not None) else None
        ng = int(entry[2]) if entry is not None else 0
        disp = f"{base_name} ({int(round(elo))} Elo)" if elo is not None else base_name
        full_desc = f"{desc} | 1v1 Gauntlet: {elo:.1f} Elo ({ng}g)" if (elo is not None and ng > 0) else desc
        return BotSpec(
            bot_id=bot_id,
            display_name=disp,
            category="External Neural",
            description=full_desc,
            path=path,
            supports_multicar_native=supports_multicar_native,
            elo=elo,
            elo_se=se,
            elo_games=ng,
            is_flagship=True,
        )

    ext_specs: list[BotSpec] = []
    tp = root / "third_party_bots"
    if (tp / "galactus" / "SHARED_HEAD.lt").is_file() and (tp / "galactus" / "POLICY.lt").is_file():
        ext_specs.append(
            _ext_spec(
                "ext:galactus",
                "Galactus v2 (201B)",
                "SoldierDoge's GalactusV2 201.35B GigaLearn MLP (CPU, native 1v1–3v3)",
                str(tp / "galactus"),
            )
        )
    if (tp / "chronos" / "shared_head.lt").is_file() and (tp / "chronos" / "policy.lt").is_file():
        ext_specs.append(
            _ext_spec(
                "ext:chronos",
                "Chronos v2.1 (125B)",
                "KingJake's Chronos v2.1 125B GigaLearn MLP (CPU, native 1v1–3v3)",
                str(tp / "chronos"),
            )
        )
    if (tp / "ripple" / "ripple-v1.1.onnx").is_file():
        has_bcm = (tp / "ripple" / "ripple-v1.1-bcm.onnx").is_file()
        ext_specs.append(
            _ext_spec(
                "ext:ripple",
                "Ripple v1.1" if has_bcm else "Ripple v1.1 (30Hz)",
                (
                    "Rolv-Arild's Ripple v1.1 ONNX bot (CPU, KL+BCM mode, stochastic kickoffs, native 30Hz, 1v1–3v3)"
                    if has_bcm
                    else "Rolv-Arild's Ripple v1.1 ONNX bot (CPU, native 30Hz cadence, 1v1–3v3)"
                ),
                str(tp / "ripple" / "ripple-v1.1.onnx"),
            )
        )
    if (tp / "nexto" / "nexto-model.pt").is_file():
        ext_specs.append(
            _ext_spec(
                "ext:nexto",
                "Nexto v2",
                "Nexto v2 TorchScript transformer (CPU, official RLBot scripted + stochastic kickoffs, 1v1–3v3)",
                str(tp / "nexto" / "nexto-model.pt"),
            )
        )
    if (tp / "necto" / "necto-model.pt").is_file():
        ext_specs.append(
            _ext_spec(
                "ext:necto",
                "Necto",
                "Necto TorchScript transformer (CPU, 1v1–3v3 & uneven)",
                str(tp / "necto" / "necto-model.pt"),
            )
        )
    if (tp / "redd" / "shared_head.lt").is_file() and (tp / "redd" / "policy.lt").is_file():
        ext_specs.append(
            _ext_spec(
                "ext:london",
                "London / Redd (1v1)",
                "Redd's London 1v1 MLP (CPU; tracks nearest opponent in multi-car games)",
                str(tp / "redd"),
                supports_multicar_native=False,
            )
        )
    if (tp / "element" / "model.p").is_file():
        ext_specs.append(
            _ext_spec(
                "ext:element",
                "Element (1v1)",
                "Element 1v1 MLP (CPU; tracks nearest opponent in multi-car games)",
                str(tp / "element" / "model.p"),
                supports_multicar_native=False,
            )
        )
    if (tp / "tensorbot" / "blueTorchModel.pt").is_file():
        ext_specs.append(
            _ext_spec(
                "ext:tensorbot",
                "TensorBot v5",
                "TensorBot v5 TorchScript bot (CPU)",
                str(tp / "tensorbot"),
            )
        )
    # Sort External Neural bots by highest Elo first (unrated external models after rated ones)
    ext_specs.sort(key=lambda s: (0 if s.elo is not None else 1, -(s.elo if s.elo is not None else -1e9), s.display_name))

    scripted_specs = [
        BotSpec(
            bot_id="script:atba",
            display_name="ATBA Goal Shooter (Scripted)",
            category="Scripted",
            description="Fast scripted striker that aligns behind the ball and shoots on goal",
            is_flagship=True,
        ),
        BotSpec(
            bot_id="script:delayed_kickoff",
            display_name="Delayed Kickoff (Scripted)",
            category="Scripted",
            description="Waits on kickoff then charges the ball",
            is_flagship=True,
        ),
        BotSpec(
            bot_id="script:goal_camper",
            display_name="Goal Line Camper (Scripted)",
            category="Scripted",
            description="Defends the goal line and clears incoming shots",
            is_flagship=True,
        ),
        BotSpec(
            bot_id="script:demo_chaser",
            display_name="Demo Chaser (Scripted)",
            category="Scripted",
            description="Hunts opposing cars for bumps and demolitions",
            is_flagship=True,
        ),
    ]

    specs: list[BotSpec] = flagship_ckpts + ext_specs + scripted_specs + other_ckpts

    if apply_overrides:
        overrides = load_display_name_overrides(overrides_path)
        if overrides:
            specs = [
                replace(s, display_name=overrides[s.bot_id]) if s.bot_id in overrides else s
                for s in specs
            ]

    return specs


def make_custom_checkpoint_spec(
    bundle_dir: str | Path,
    *,
    apply_overrides: bool = True,
    overrides_path: str | Path | None = None,
) -> BotSpec:
    """Create a BotSpec for a user-browsed EntityTx checkpoint directory."""
    p = Path(bundle_dir).resolve()
    if not p.is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {p}")
    if not any((p / fn).is_file() for fn in ("weights.pt", "actor.pt", "model.pt")):
        raise ValueError(f"No weights.pt, actor.pt, or model.pt found in {p}")
    bot_id = f"custom:{p}"
    disp = f"Custom: {p.name}"
    if apply_overrides:
        overrides = load_display_name_overrides(overrides_path)
        if bot_id in overrides:
            disp = overrides[bot_id]
    return BotSpec(
        bot_id=bot_id,
        display_name=disp,
        category="Custom",
        description=f"Custom EntityTx checkpoint at {p}",
        path=str(p),
        supports_multicar_native=True,
    )


def instantiate_bot(
    spec_or_id: BotSpec | str,
    *,
    deterministic: bool = True,
    temperature: float | None = None,
    seed: int = 0,
    repo_root: str | Path | None = None,
    shared_cache: dict[str, Any] | None = None,
) -> EvalPolicy:
    """Instantiate a CPU-only EvalPolicy for a single player slot.

    Pass a per-match `shared_cache` dict so multiple slots using the same heavy EntityTx checkpoint
    share read-only weights in memory while keeping mutable bot states completely isolated.
    """
    eff_temp = (0.0 if deterministic else 1.0) if temperature is None else max(0.0, float(temperature))
    is_det = bool(eff_temp <= 0.0)
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    if isinstance(spec_or_id, str):
        if spec_or_id.startswith("custom:"):
            spec = make_custom_checkpoint_spec(spec_or_id[len("custom:") :])
        else:
            all_specs = {s.bot_id: s for s in discover_bots(root)}
            if spec_or_id not in all_specs:
                raise KeyError(f"Unknown bot_id: {spec_or_id!r}")
            spec = all_specs[spec_or_id]
    else:
        spec = spec_or_id

    bid = spec.bot_id
    cache = shared_cache if shared_cache is not None else {}

    if bid.startswith("ckpt:") or bid.startswith("custom:"):
        assert spec.path is not None
        cache_key = f"entity_tx::{Path(spec.path).resolve()}"
        shared = cache.get(cache_key)
        if shared is None:
            shared = EntityTxPolicy(spec.path, device="cpu", deterministic=is_det, temperature=eff_temp)
            cache[cache_key] = shared
        return _SharedEntityTxView(shared, deterministic=is_det, temperature=eff_temp)

    if bid == "ext:galactus":
        assert spec.path is not None
        return GalactusBot(
            spec.path,
            device="cpu",
            temperature=eff_temp,
            collision_meshes_dir=root / "assets",
            seed=int(seed),
        )

    if bid == "ext:chronos":
        assert spec.path is not None
        return ChronosBot(spec.path, device="cpu", temperature=eff_temp)

    if bid == "ext:ripple":
        assert spec.path is not None
        bcm_path = Path(spec.path).with_name("ripple-v1.1-bcm.onnx")
        if bcm_path.is_file():
            # Match official RLBot Ripple: BCM-guided KL action selection + stochastic kickoffs
            mode = RippleActionMode.KL
            base_arg: Path | None = bcm_path
        else:
            mode = RippleActionMode.DETERMINISTIC if is_det else RippleActionMode.STOCHASTIC
            base_arg = None
        return RippleBot(
            model_path=spec.path,
            base_path=base_arg,
            mode=mode,
            temperature=eff_temp,
            stochastic_kickoffs=True,
            seed=int(seed),
            collision_meshes_dir=root / "assets",
        )

    if bid == "ext:nexto":
        assert spec.path is not None
        return NextoBot(
            spec.path,
            device="cpu",
            temperature=eff_temp,
            hardcoded_kickoffs=True,
            stochastic_kickoffs=True,
            seed=int(seed),
        )

    if bid == "ext:necto":
        assert spec.path is not None
        return NectoBot(spec.path, device="cpu", temperature=eff_temp)

    if bid == "ext:london":
        assert spec.path is not None
        return _NearestOpponent1v1Adapter(LondonBot(spec.path, device="cpu", temperature=eff_temp))

    if bid == "ext:element":
        assert spec.path is not None
        return _NearestOpponent1v1Adapter(ElementBot(spec.path, device="cpu", temperature=eff_temp))

    if bid == "ext:tensorbot":
        assert spec.path is not None
        return TensorBot(spec.path, device="cpu")

    if bid == "script:atba":
        return ATBAGoalShooterBot()
    if bid == "script:delayed_kickoff":
        return DelayedKickoffBot()
    if bid == "script:goal_camper":
        return GoalLineCamperBot()
    if bid == "script:demo_chaser":
        return DemoChaserBot()

    raise ValueError(f"Unsupported bot spec: {spec!r}")


def default_bot_id(specs: list[BotSpec], prefer: tuple[str, ...] = ()) -> str:
    """Pick the best default bot from `specs` (explicit `prefer` list first, else #1 flagship Agudo2)."""
    by_id = {s.bot_id for s in specs}
    for candidate in prefer:
        if candidate in by_id:
            return candidate
    for s in specs:
        if s.category == "Agudo2" and s.is_flagship:
            return s.bot_id
    return specs[0].bot_id if specs else "script:atba"


def default_external_bot_id(specs: list[BotSpec]) -> str:
    """Pick the highest-Elo External Neural bot (falling back to any external or scripted bot)."""
    externals = [s for s in specs if s.category == "External Neural"]
    if externals:
        best = max(externals, key=lambda s: (s.elo is not None, s.elo if s.elo is not None else -1e9))
        return best.bot_id
    return default_bot_id(specs)


_RLGYM_NEXTO_ELO: dict[str, float] = {
    "1v1": 1102.0,
    "2v2": 1596.0,
    "3v3": 1512.0,
}
_EXT_BOT_TO_LEDGER_NAME: dict[str, str] = {
    "ext:galactus": "external_galactus",
    "ext:chronos": "external_chronos",
    "ext:ripple": "external_ripple",
    "ext:nexto": "external_nexto",
    "ext:necto": "external_necto",
    "ext:london": "external_london",
    "ext:element": "external_element",
    "ext:tensorbot": "external_tensorbot",
}
_LEDGER_ELO_CACHE: dict[tuple[str, str], dict[str, float]] = {}


def _load_gauntlet_elo_table(repo_root: Path, mode: str) -> dict[str, float]:
    """Load re-anchored Gauntlet Elo ratings (anchored to external_nexto for `mode`) from runs/**/ledger.sqlite."""
    snap = _load_ledger_snapshot(repo_root)
    anchor_elo = _RLGYM_NEXTO_ELO.get(mode, 1596.0)
    shift = anchor_elo - snap.nexto_elo_1v1
    elo_map: dict[str, float] = {}
    for h, (val, _se, _ng) in snap.by_hash.items():
        elo_map[h] = val + shift
    for nm, (val, _se, _ng) in snap.by_name.items():
        elo_map[nm] = val + shift
    for rk, (val, _se, _ng) in snap.by_run_step.items():
        elo_map[rk] = val + shift
    return elo_map


def resolve_bot_telemetry(
    bot_id: str,
    spec: BotSpec | None,
    *,
    repo_root: str | Path | None = None,
    mode: str = "2v2",
) -> tuple[int | None, float | None, str]:
    """Return `(cumulative_steps, estimated_elo, category)` for a bot slot (omitting unavailable fields as None)."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    category = spec.category if spec is not None else (
        "Agudo2" if (bot_id.startswith("ckpt:") or bot_id.startswith("custom:")) else
        "External Neural" if bot_id.startswith("ext:") else "Scripted"
    )
    steps: int | None = spec.cumulative_steps if (spec is not None and spec.cumulative_steps) else None
    elo: float | None = None
    run_name = ""
    policy_hash = spec.policy_hash if (spec is not None and spec.policy_hash) else ""
    branch_steps: int | None = None

    if spec is not None and spec.path and (bot_id.startswith("ckpt:") or bot_id.startswith("custom:")):
        meta_path = Path(spec.path) / "meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                st = int(meta.get("step", 0) or 0)
                if st > 0:
                    branch_steps = st
                    if steps is None:
                        steps = st
                run_name = str(meta.get("run_name", "") or "")
                if not policy_hash:
                    policy_hash = str(meta.get("policy_hash", "") or "")
                for ek in ("elo", "gauntlet_elo", "estimated_elo"):
                    if meta.get(ek) is not None:
                        ev = float(meta[ek])
                        if math.isfinite(ev):
                            elo = ev
                            break
            except Exception:
                pass

    # If `spec` wasn't passed or lacked cumulative DAG steps, resolve from discovered catalog
    if steps is None and bot_id.startswith("ckpt:"):
        for s in discover_bots(root, apply_overrides=False):
            if s.bot_id == bot_id:
                steps = s.cumulative_steps
                if not policy_hash and s.policy_hash:
                    policy_hash = s.policy_hash
                break

    if elo is None:
        elo_table = _load_gauntlet_elo_table(root, mode)
        if policy_hash and policy_hash in elo_table:
            elo = elo_table[policy_hash]
        elif bot_id in _EXT_BOT_TO_LEDGER_NAME:
            lname = _EXT_BOT_TO_LEDGER_NAME[bot_id]
            if lname in elo_table:
                elo = elo_table[lname]
            elif bot_id == "ext:nexto":
                elo = _RLGYM_NEXTO_ELO.get(mode, 1596.0)
        elif run_name and (branch_steps or steps):
            ref_step = branch_steps or steps or 0
            exact_key = f"{run_name}@step{ref_step}"
            if exact_key in elo_table:
                elo = elo_table[exact_key]
            else:
                prefix = f"{run_name}@step"
                best_diff = float("inf")
                best_val: float | None = None
                for k, v in elo_table.items():
                    if k.startswith(prefix):
                        try:
                            ks = int(k[len(prefix):])
                        except ValueError:
                            continue
                        diff = abs(ks - ref_step)
                        if diff <= max(500_000, int(0.02 * ref_step)) and diff < best_diff:
                            best_diff = diff
                            best_val = v
                if best_val is not None:
                    elo = best_val

    if elo is not None:
        elo = round(float(elo), 1)
    return steps, elo, category
