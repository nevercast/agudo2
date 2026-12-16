"""Checkpoint discovery, lineage linking, and Gauntlet/behavioral telemetry joining."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

BEHAVIORAL_KEYS: tuple[str, ...] = (
    "air_time_pct",
    "high_air_pct",
    "aerial_touch_pct",
    "ko_first_touch_pct",
    "mean_boost",
    "demos_for_per_game",
    "slow_roller_goals_conceded",
)

COMMON_BEHAVIORAL_ANCHORS: tuple[str, ...] = (
    "external_chronos",
    "external_ripple",
)

CHECKPOINT_ALIASES: dict[str, str] = {
    "gen5_t2_sprint_17b3_to_18b": "gen5_18b",
    "gen5_t2_sprint_17b3_to_19b": "gen5_19b",
    "gen5_t2_sprint_17b3_to_20b": "gen5_20b",
    "gen5_t2_contrast_burnin_300m": "t2_contrast_burnin_300m",
}

SPRINT_CHECKPOINT_NAMES: frozenset[str] = frozenset(
    {
        "gs_inoc_contrast",
        "t2_contrast_burnin_300m",
        "gen5_18b",
        "gen5_19b",
        "gen5_20b",
    }
)

TRACKED_OPPONENT_SUFFIXES: dict[str, str] = {
    "external_chronos": "chronos",
    "external_ripple": "ripple",
    "external_galactus": "galactus",
    "external_nexto": "nexto",
}


@dataclass
class CheckpointRecord:
    """Discovered EntityTx checkpoint bundle with lineage and evaluation telemetry."""

    name: str
    path: Path
    run_name: str
    step: int
    cumulative_step: int
    iteration: int
    action_schema: str
    obs_schema: str
    policy_hash: str
    parent_policy_hash: str | None
    parent_name: str | None
    category: str
    model_config: dict[str, Any]
    elo_1v1: float | None = None
    elo_1v1_se: float | None = None
    elo_2v2: float | None = None
    elo_3v3: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)


def _normalize_ckpt_name(raw_name: str, known_names: set[str] | None = None) -> str:
    base = str(raw_name).split("@", 1)[0].strip().replace("-", "_")
    if base in CHECKPOINT_ALIASES:
        return CHECKPOINT_ALIASES[base]
    if known_names is not None and base in known_names:
        return base
    if base.startswith("gen5_") and not base.startswith(("gen5_core", "gen5_sl")):
        stripped = base[len("gen5_") :]
        if known_names is None or stripped in known_names:
            return stripped
    return base


def _classify_checkpoint(name: str, rel_path: str, action_schema: str) -> str:
    if action_schema != "DefaultAction90V2":
        return "factored8"
    if name in SPRINT_CHECKPOINT_NAMES:
        return "t2_sprint"
    if name.startswith(("distil_", "challenger_")):
        return "distill"
    if name.startswith("gen5_sl_"):
        return "sl_init"
    if name.startswith("gen5_core_"):
        return "core_trunk"
    if name.startswith("p3_"):
        return "p3_ablation"
    if "/exploiters/" in rel_path or "_exp_" in name or name == "cycle_1":
        return "stage1_exploiter"
    if name.endswith("_inoc"):
        return "t2_inoc"
    if name.endswith("_ctrl"):
        return "t2_ctrl"
    if name.startswith("t2_"):
        return "t2_ablation"
    return "other"


def _compute_cumulative_steps(records: list[CheckpointRecord]) -> None:
    by_hash = {r.policy_hash: r for r in records}
    memo: dict[str, int] = {}

    def _resolve(h: str, visiting: set[str]) -> int:
        if h in memo:
            return memo[h]
        rec = by_hash.get(h)
        if rec is None or h in visiting:
            return 0
        visiting.add(h)
        total = int(rec.step)
        if rec.parent_policy_hash and rec.parent_policy_hash in by_hash:
            total += _resolve(rec.parent_policy_hash, visiting)
        memo[h] = total
        return total

    for rec in records:
        rec.cumulative_step = _resolve(rec.policy_hash, set())


def _load_ledger_ratings(ledger_path: Path) -> dict[str, tuple[float, float]]:
    if not ledger_path.is_file():
        return {}
    con = sqlite3.connect(ledger_path)
    try:
        row = con.execute(
            "SELECT body FROM ratings ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
    finally:
        con.close()
    if row is None:
        return {}
    body = json.loads(row[0])
    out: dict[str, tuple[float, float]] = {}
    for phash, info in body.items():
        if isinstance(info, dict) and "elo" in info:
            out[str(phash)] = (
                float(info["elo"]),
                float(info.get("standard_error", 0.0)),
            )
    return out


def _ingest_eval_file(
    path: Path,
    by_name: dict[str, CheckpointRecord],
    by_hash: dict[str, CheckpointRecord],
    accum: dict[str, dict[str, list[float]]],
    beh_accum: dict[str, dict[str, dict[str, list[float]]]],
) -> None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return
    if not isinstance(payload, dict):
        return

    known_names = set(by_name.keys())

    def _match_record(raw_name: str, phash: str | None = None) -> CheckpointRecord | None:
        if phash and phash in by_hash:
            return by_hash[phash]
        return by_name.get(_normalize_ckpt_name(raw_name, known_names))

    # 1) Joint Elo list from frontier / gauntlet files
    cand_info = payload.get("candidate")
    if isinstance(cand_info, dict) and isinstance(payload.get("joint_elo"), list):
        for entry in payload["joint_elo"]:
            if not isinstance(entry, dict):
                continue
            rec = _match_record(entry.get("name", ""), entry.get("policy_hash"))
            if rec is not None and "elo" in entry:
                accum.setdefault(rec.name, {}).setdefault("joint_elo", []).append(
                    float(entry["elo"])
                )
                if "se" in entry:
                    accum[rec.name].setdefault("joint_elo_se", []).append(
                        float(entry["se"])
                    )

    # 2) Gauntlet single-candidate matchup dict (`gauntlet_*.json` / `.md`)
    if isinstance(cand_info, dict) and isinstance(payload.get("matchups"), dict):
        rec = _match_record(cand_info.get("name", ""), cand_info.get("policy_hash"))
        if rec is not None:
            for mkey, mval in payload["matchups"].items():
                if not isinstance(mval, dict) or " vs " not in mkey:
                    continue
                opp = mkey.split(" vs ", 1)[1].strip()
                opp_short = TRACKED_OPPONENT_SUFFIXES.get(opp)
                if opp_short and "winrate" in mval:
                    accum.setdefault(rec.name, {}).setdefault(
                        f"1v1_{opp_short}_wr", []
                    ).append(float(mval["winrate"]))
                beh = mval.get("behavioral", {}).get("cand")
                if isinstance(beh, dict) and opp in COMMON_BEHAVIORAL_ANCHORS:
                    for bkey in BEHAVIORAL_KEYS:
                        if bkey in beh:
                            beh_accum.setdefault(rec.name, {}).setdefault(
                                opp, {}
                            ).setdefault(bkey, []).append(float(beh[bkey]))

    # 2b) Uneven handicap evals (`eval_uneven_*.json`)
    if isinstance(payload.get("bundle"), str) and isinstance(payload.get("matchups"), dict):
        bundle_name = Path(payload["bundle"]).name
        rec = _match_record(bundle_name)
        if rec is not None:
            for mkey, mval in payload["matchups"].items():
                if not isinstance(mval, dict) or "winrate" not in mval:
                    continue
                if mkey in ("1v3_vs_nexto", "1v3_vs_london", "1v2_vs_ripple", "1v2_vs_nexto", "1v2_vs_london"):
                    metric_name = f"{mkey.replace('_vs_', '_')}_wr"
                    accum.setdefault(rec.name, {}).setdefault(metric_name, []).append(
                        float(mval["winrate"])
                    )

    # 3) Multi-mode eval JSONs (`by_mode`)
    if isinstance(payload.get("by_mode"), dict):
        for mode, mv in payload["by_mode"].items():
            if not isinstance(mv, dict):
                continue
            bt_elos = mv.get("bt_elos", {})
            if isinstance(bt_elos, dict):
                for cname, binfo in bt_elos.items():
                    if cname.startswith("external_") or not isinstance(binfo, dict):
                        continue
                    rec = _match_record(cname)
                    if rec is not None and "elo" in binfo and mode in ("2v2", "3v3"):
                        accum.setdefault(rec.name, {}).setdefault(
                            f"{mode}_elo", []
                        ).append(float(binfo["elo"]))

            matchups = mv.get("matchups", {})
            if isinstance(matchups, dict):
                for mkey, mval in matchups.items():
                    if not isinstance(mval, dict) or " vs " not in mkey:
                        continue
                    c_raw, opp = mkey.split(" vs ", 1)
                    rec = _match_record(c_raw)
                    if rec is None:
                        continue
                    opp = opp.strip()
                    opp_short = TRACKED_OPPONENT_SUFFIXES.get(opp)
                    if opp_short and "winrate" in mval and mode in ("1v1", "2v2", "3v3"):
                        accum.setdefault(rec.name, {}).setdefault(
                            f"{mode}_{opp_short}_wr", []
                        ).append(float(mval["winrate"]))
                    if mode == "1v1":
                        beh = mval.get("behavioral", {}).get("cand")
                        if isinstance(beh, dict) and opp in COMMON_BEHAVIORAL_ANCHORS:
                            for bkey in BEHAVIORAL_KEYS:
                                if bkey in beh:
                                    beh_accum.setdefault(rec.name, {}).setdefault(
                                        opp, {}
                                    ).setdefault(bkey, []).append(float(beh[bkey]))


def discover_checkpoints(
    repo_root: str | Path = ".",
    *,
    action_schemas: Sequence[str] = ("DefaultAction90V2",),
    include_distill: bool = True,
    include_phase3: bool = True,
) -> list[CheckpointRecord]:
    """Discover compatible EntityTx checkpoint bundles and join lineage, Elo, and behavioral metrics."""
    root = Path(repo_root).resolve()
    search_bases = [
        root / "runs" / "tier2_ablations" / "checkpoints",
        root / "runs" / "tier2_ablations" / "exploiters",
        root / "runs" / "phase4_core" / "checkpoints",
    ]
    if include_phase3:
        search_bases.append(root / "runs" / "phase3_ablations" / "checkpoints")
    if include_distill:
        search_bases.append(root / "runs" / "zoo_seeds")
    if any(s != "DefaultAction90V2" for s in action_schemas):
        search_bases.append(root / "runs" / "checkpoints")

    allowed = set(action_schemas)
    seen_hashes: dict[str, CheckpointRecord] = {}

    for base in search_bases:
        if not base.is_dir():
            continue
        for meta_path in sorted(base.glob("**/meta.json")):
            bundle_dir = meta_path.parent
            weights_path = bundle_dir / "weights.pt"
            if not weights_path.is_file():
                continue
            try:
                raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            action_schema = str(raw_meta.get("action_schema", ""))
            if action_schema not in allowed:
                continue
            phash = str(raw_meta.get("policy_hash", ""))
            if not phash or phash in seen_hashes:
                continue

            rel_path = str(bundle_dir.relative_to(root)).replace("\\", "/")
            name = bundle_dir.name
            rec = CheckpointRecord(
                name=name,
                path=bundle_dir,
                run_name=str(raw_meta.get("run_name", name)),
                step=int(raw_meta.get("step", 0)),
                cumulative_step=int(raw_meta.get("step", 0)),
                iteration=int(raw_meta.get("iteration", 0)),
                action_schema=action_schema,
                obs_schema=str(raw_meta.get("obs_schema", "")),
                policy_hash=phash,
                parent_policy_hash=raw_meta.get("parent_policy_hash"),
                parent_name=None,
                category=_classify_checkpoint(name, rel_path, action_schema),
                model_config=dict(raw_meta.get("model_config", {})),
            )
            seen_hashes[phash] = rec

    records = list(seen_hashes.values())
    by_hash = {r.policy_hash: r for r in records}
    for rec in records:
        if rec.parent_policy_hash and rec.parent_policy_hash in by_hash:
            rec.parent_name = by_hash[rec.parent_policy_hash].name

    _compute_cumulative_steps(records)

    # Join joint 1v1 Gauntlet BT Elo from SQLite ledger
    ledger_elos = _load_ledger_ratings(
        root / "runs" / "gauntlet_8anchor_5b_ledger" / "ledger.sqlite"
    )
    for rec in records:
        if rec.policy_hash in ledger_elos:
            rec.elo_1v1, rec.elo_1v1_se = ledger_elos[rec.policy_hash]

    # Join behavioral, mode Elo, and anchor winrate metrics from eval artifacts
    by_name = {r.name: r for r in records}
    accum: dict[str, dict[str, list[float]]] = {}
    beh_accum: dict[str, dict[str, dict[str, list[float]]]] = {}

    eval_dirs = [
        root / "runs" / "tier2_ablations" / "evals",
        root / "runs" / "tier2_ablations",
        root / "runs" / "phase4_core" / "gauntlet",
    ]
    for edir in eval_dirs:
        if not edir.is_dir():
            continue
        for fpath in sorted(list(edir.glob("*.json")) + list(edir.glob("*.md"))):
            _ingest_eval_file(fpath, by_name, by_hash, accum, beh_accum)

    for rec in records:
        vals = accum.get(rec.name, {})
        if rec.elo_1v1 is None and "joint_elo" in vals:
            rec.elo_1v1 = float(np.mean(vals["joint_elo"]))
            if "joint_elo_se" in vals:
                rec.elo_1v1_se = float(np.mean(vals["joint_elo_se"]))
        if "2v2_elo" in vals:
            rec.elo_2v2 = float(np.mean(vals["2v2_elo"]))
        if "3v3_elo" in vals:
            rec.elo_3v3 = float(np.mean(vals["3v3_elo"]))
        if rec.elo_1v1 is not None:
            rec.metrics["1v1_elo"] = float(rec.elo_1v1)
        if rec.elo_2v2 is not None:
            rec.metrics["2v2_elo"] = float(rec.elo_2v2)
        if rec.elo_3v3 is not None:
            rec.metrics["3v3_elo"] = float(rec.elo_3v3)
        for wr_key, wr_list in vals.items():
            if wr_key.endswith("_wr") and wr_list:
                rec.metrics[wr_key] = float(np.mean(wr_list))
        # Composite 1v3 mean winrate when both nexto and london exist (or whichever is present)
        u13 = [rec.metrics[k] for k in ("1v3_nexto_wr", "1v3_london_wr") if k in rec.metrics]
        if u13:
            rec.metrics["1v3_mean_wr"] = float(np.mean(u13))

        # Average behavioral metrics equally over available common 1v1 anchors (chronos, ripple)
        per_opp = beh_accum.get(rec.name, {})
        if per_opp:
            for bkey in BEHAVIORAL_KEYS:
                opp_means = [
                    float(np.mean(per_opp[opp][bkey]))
                    for opp in COMMON_BEHAVIORAL_ANCHORS
                    if opp in per_opp and bkey in per_opp[opp]
                ]
                if opp_means:
                    rec.metrics[bkey] = float(np.mean(opp_means))

    records.sort(key=lambda r: (r.cumulative_step, r.category, r.name))
    return records


def extract_shared_keys(
    records: Sequence[CheckpointRecord],
    *,
    prefixes: Sequence[str] = ("actor_trunk.", "actor_head."),
) -> tuple[list[str], dict[str, tuple[int, ...]]]:
    """Return sorted parameter keys (with matching shapes) present in every checkpoint."""
    if not records:
        return [], {}

    common: dict[str, tuple[int, ...]] | None = None
    for rec in records:
        sd = torch.load(rec.path / "weights.pt", map_location="cpu", weights_only=True)
        filtered = {
            k: tuple(v.shape)
            for k, v in sd.items()
            if not prefixes or any(k.startswith(p) for p in prefixes)
        }
        if common is None:
            common = filtered
        else:
            common = {
                k: shp for k, shp in common.items() if filtered.get(k) == shp
            }

    assert common is not None
    keys = sorted(common.keys())
    return keys, {k: common[k] for k in keys}


def load_parameter_matrix(
    records: Sequence[CheckpointRecord],
    shared_keys: Sequence[str],
    *,
    dtype: np.dtype[Any] = np.dtype(np.float64),
) -> tuple[np.ndarray, list[tuple[str, slice, tuple[int, ...]]]]:
    """Load flattened shared parameters `[N, D]` and exact `(key, slice, shape)` metadata."""
    if not records or not shared_keys:
        return np.zeros((len(records), 0), dtype=dtype), []

    rows: list[np.ndarray] = []
    key_slices: list[tuple[str, slice, tuple[int, ...]]] = []

    for idx, rec in enumerate(records):
        sd = torch.load(rec.path / "weights.pt", map_location="cpu", weights_only=True)
        parts: list[np.ndarray] = []
        offset = 0
        for key in shared_keys:
            arr = sd[key].detach().cpu().numpy().astype(dtype, copy=False)
            if idx == 0:
                end = offset + arr.size
                key_slices.append((key, slice(offset, end), tuple(arr.shape)))
                offset = end
            parts.append(arr.reshape(-1))
        rows.append(np.concatenate(parts, axis=0))

    return np.stack(rows, axis=0), key_slices
