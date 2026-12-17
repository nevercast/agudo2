"""Shared telemetry query, diagnostics, and alert CRUD service for UI and MCP routes."""
from __future__ import annotations

import json
import re
import secrets
import statistics
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException

from dashboard.backend.alerts import VALID_CONDITIONS, VALID_SCOPES, _fmt_duration
from dashboard.backend.auth import DEVICE_KEY_PREFIX, hash_device_key
from dashboard.backend.config import ServerConfig
from dashboard.backend.db import TelemetryDB, utc_now_iso
from dashboard.backend.elo import (
    DEFAULT_ELO_ANCHOR_NAME,
    compute_elo_delta,
    compute_winrate_ci,
    fit_regularized_bt_elo,
    get_anchor_elo_for_mode,
)

PLAST_KEYS = (
    "plasticity/actor_dormant_frac",
    "plasticity/actor_effective_rank",
    "plasticity/critic_dormant_frac",
    "plasticity/critic_effective_rank",
)

HW_KEYS = (
    "hw/gpu_util_pct",
    "hw/gpu_power_w",
    "hw/gpu_power_limit_w",
    "hw/gpu_power_pct",
    "hw/gpu_clock_mhz",
    "hw/gpu_temp_c",
    "hw/gpu_mem_used_gb",
    "hw/gpu_mem_total_gb",
    "hw/cpu_util_pct",
    "hw/cpu_cores",
    "hw/cpu_cores_active",
    "hw/ram_used_gb",
    "hw/ram_total_gb",
)

EXIT_AUX_KEYS = (
    "exit/ppo_aux_kl_loss",
    "exit/ppo_aux_kl_lambda",
    "exit/buffer_size",
    "exit/buffer_mean_age_steps",
)


class _BoundedLRU:
    """Thread-safe bounded LRU cache with strict entry cap (zero OOM risk on 1 GB RAM)."""

    def __init__(self, maxsize: int) -> None:
        self._maxsize = max(1, int(maxsize))
        self._lock = threading.Lock()
        self._store: OrderedDict[Any, Any] = OrderedDict()

    def get(self, key: Any) -> Any | None:
        with self._lock:
            val = self._store.get(key)
            if val is not None:
                self._store.move_to_end(key)
            return val

    def put(self, key: Any, value: Any) -> None:
        with self._lock:
            self._store[key] = value
            self._store.move_to_end(key)
            while len(self._store) > self._maxsize:
                self._store.popitem(last=False)


# Strictly bounded read caches (total RAM ceiling < 8 MB even at full occupancy)
_ELO_CACHE = _BoundedLRU(maxsize=16)
_COMPARE_RUN_CACHE = _BoundedLRU(maxsize=10)
_LEAGUE_RUN_CACHE = _BoundedLRU(maxsize=16)


def _db_cache_key(db: TelemetryDB) -> str:
    try:
        return str(db.db_path.resolve())
    except OSError:
        return str(db.db_path)


def _get_cached_bt_elo(
    db: TelemetryDB,
    conn: Any,
    *,
    mode: str,
    suite_id: str | None,
    anchor_hash: str | None,
    anchor_elo: float,
    preloaded_matches: list[dict[str, Any]] | None = None,
) -> dict[str, dict[str, float]]:
    """Memoize MAP Bradley-Terry Elo by exact eval_matches fingerprint (zero stale reads)."""
    if suite_id:
        fp = conn.execute(
            """
            SELECT COUNT(*) AS c, COALESCE(MAX(id), 0) AS mx,
                   COALESCE(SUM(games), 0) AS sg, COALESCE(SUM(a_points), 0.0) AS sp
            FROM eval_matches WHERE mode = ? AND suite_id = ?
            """,
            (mode, suite_id),
        ).fetchone()
    else:
        fp = conn.execute(
            """
            SELECT COUNT(*) AS c, COALESCE(MAX(id), 0) AS mx,
                   COALESCE(SUM(games), 0) AS sg, COALESCE(SUM(a_points), 0.0) AS sp
            FROM eval_matches WHERE mode = ?
            """,
            (mode,),
        ).fetchone()
    cnt = int(fp["c"] or 0) if fp else 0
    if cnt == 0:
        return {}
    cache_key = (
        _db_cache_key(db),
        mode,
        suite_id or "",
        anchor_hash or "",
        round(float(anchor_elo), 4),
        cnt,
        int(fp["mx"] or 0),
        int(fp["sg"] or 0),
        round(float(fp["sp"] or 0.0), 4),
    )
    hit = _ELO_CACHE.get(cache_key)
    if hit is not None:
        return hit

    if preloaded_matches is not None:
        matches = preloaded_matches
    elif suite_id:
        matches = [
            dict(m)
            for m in conn.execute(
                "SELECT policy_a_hash, policy_b_hash, games, a_points FROM eval_matches WHERE mode = ? AND suite_id = ?",
                (mode, suite_id),
            ).fetchall()
        ]
    else:
        matches = [
            dict(m)
            for m in conn.execute(
                "SELECT policy_a_hash, policy_b_hash, games, a_points FROM eval_matches WHERE mode = ?",
                (mode,),
            ).fetchall()
        ]
    ratings = fit_regularized_bt_elo(matches, anchor_hash=anchor_hash, anchor_elo=anchor_elo) if matches else {}
    _ELO_CACHE.put(cache_key, ratings)
    return ratings


def parse_iso_ts(iso: str | None) -> float:
    if not iso:
        return 0.0
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def downsample_indices(n: int, max_points: int) -> list[int]:
    if max_points <= 0 or n <= max_points:
        return list(range(n))
    if max_points <= 2:
        return [0, n - 1]
    step = (n - 1) / float(max_points - 1)
    seen: set[int] = set()
    out: list[int] = []
    for i in range(max_points):
        idx = round(i * step)
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    if out[-1] != n - 1:
        out[-1] = n - 1
    return out


def flatten_config(cfg: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in cfg.items():
        path = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten_config(v, path))
        else:
            out[path] = v
    return out


def compute_config_diff(configs_by_run: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    run_ids = list(configs_by_run.keys())
    if len(run_ids) < 2:
        return []
    flat = {rid: flatten_config(cfg) for rid, cfg in configs_by_run.items()}
    all_keys = sorted({k for d in flat.values() for k in d.keys()})
    diffs: list[dict[str, Any]] = []
    for k in all_keys:
        if k in {"run_name", "output_dir"}:
            continue
        vals = {rid: flat[rid].get(k) for rid in run_ids}
        serialized = {json.dumps(v, sort_keys=True) for v in vals.values()}
        if len(serialized) > 1:
            diffs.append({"key": k, "values": vals})
    return diffs


def compute_run_status(row: dict[str, Any], stale_seconds: int) -> tuple[str, float | None]:
    raw_status = str(row.get("status") or "running")
    hb_ts = parse_iso_ts(row.get("last_heartbeat_at"))
    age_s = max(0.0, datetime.now(timezone.utc).timestamp() - hb_ts) if hb_ts > 0 else None
    if raw_status == "running" and age_s is not None and age_s > stale_seconds:
        return "stale", age_s
    return raw_status, age_s


def _parse_metric_row(mr: Any) -> dict[str, Any]:
    try:
        obj = json.loads(mr["metrics_json"])
    except json.JSONDecodeError:
        obj = {}
    obj["iteration"] = int(mr["iteration"])
    obj["timesteps"] = float(mr["timesteps"])
    obj["wall_s"] = float(mr["wall_s"])
    return obj


def compute_run_summary_from_rows(
    run: dict[str, Any],
    rows: list[dict[str, Any]],
    stale_seconds: int,
    *,
    total_count: int | None = None,
    extra_sparse_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    eff_status, hb_age = compute_run_status(run, stale_seconds)
    target_ts = run.get("total_timesteps")
    max_wall = run.get("max_wall_seconds")
    count = total_count if total_count is not None else len(rows)

    if not rows:
        return {
            "count": 0,
            "iteration": 0,
            "timesteps": 0.0,
            "target_timesteps": target_ts,
            "max_wall_seconds": max_wall,
            "progress_pct": 0.0 if (target_ts or max_wall) else None,
            "progress_basis": "wall" if (max_wall and not target_ts) else ("steps" if target_ts else None),
            "wall_s": 0.0,
            "steady_sps": None,
            "eta_seconds": None,
            "effective_status": eff_status,
            "heartbeat_age_s": hb_age,
            "latest": {},
            "plasticity": {},
            "hardware": {},
        }

    latest = rows[-1]
    timesteps = float(latest.get("timesteps", 0.0) or 0.0)
    iteration = int(latest.get("iteration", count) or count)
    wall_s = float(latest.get("wall_s", 0.0) or 0.0)

    window = rows[1:] if len(rows) > 1 else rows
    recent_sps = [
        float(r["perf/overall_sps"])
        for r in window[-12:]
        if isinstance(r.get("perf/overall_sps"), (int, float)) and r["perf/overall_sps"] > 0
    ]
    steady_sps = statistics.median(recent_sps) if recent_sps else None

    step_eta = (
        max(0.0, (float(target_ts) - timesteps) / steady_sps)
        if (target_ts and steady_sps and steady_sps > 0)
        else None
    )
    wall_eta = max(0.0, float(max_wall) - wall_s) if max_wall else None

    if eff_status != "running":
        eta_seconds = 0.0 if eff_status == "completed" else None
    elif wall_eta is not None and (step_eta is None or wall_eta <= step_eta):
        eta_seconds = wall_eta
    else:
        eta_seconds = step_eta

    if max_wall and (not target_ts or (wall_eta is not None and step_eta is not None and wall_eta < step_eta)):
        progress_pct = max(0.0, min(100.0, (wall_s / float(max_wall)) * 100.0))
        progress_basis = "wall"
    elif target_ts and float(target_ts) > 0:
        progress_pct = max(0.0, min(100.0, (timesteps / float(target_ts)) * 100.0))
        progress_basis = "steps"
    else:
        progress_pct = None
        progress_basis = None

    sparse_scan = extra_sparse_rows if extra_sparse_rows is not None else rows

    plasticity: dict[str, float] = {}
    for row in reversed(sparse_scan):
        for k in PLAST_KEYS:
            if k not in plasticity and isinstance(row.get(k), (int, float)):
                plasticity[k] = float(row[k])
        if len(plasticity) == len(PLAST_KEYS):
            break

    hardware: dict[str, float] = {}
    for row in reversed(sparse_scan):
        for k in HW_KEYS:
            if k not in hardware and isinstance(row.get(k), (int, float)):
                hardware[k] = float(row[k])
        if len(hardware) == len(HW_KEYS):
            break

    return {
        "count": count,
        "iteration": iteration,
        "timesteps": timesteps,
        "target_timesteps": target_ts,
        "max_wall_seconds": max_wall,
        "progress_pct": progress_pct,
        "progress_basis": progress_basis,
        "wall_s": wall_s,
        "steady_sps": steady_sps,
        "eta_seconds": eta_seconds,
        "effective_status": eff_status,
        "heartbeat_age_s": hb_age,
        "latest": latest,
        "plasticity": plasticity,
        "hardware": hardware,
    }


def list_runs_data(
    db: TelemetryDB,
    cfg: ServerConfig,
    *,
    include_scratch: bool = False,
    include_archived: bool = False,
) -> dict[str, Any]:
    with db.read_conn() as conn:
        clauses = []
        if not include_scratch:
            clauses.append("r.is_scratch = 0")
        if not include_archived:
            clauses.append("r.archived = 0")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        rows = conn.execute(
            f"""
            SELECT r.*
            FROM runs r
            {where_sql}
            ORDER BY r.last_heartbeat_at DESC
            """
        ).fetchall()

        cp_counts = {
            str(r["run_id"]): int(r["c"])
            for r in conn.execute(
                "SELECT run_id, COUNT(*) AS c FROM checkpoints WHERE run_id IS NOT NULL GROUP BY run_id"
            ).fetchall()
        }
        unread_counts = {
            str(r["run_id"]): int(r["c"])
            for r in conn.execute(
                "SELECT run_id, COUNT(*) AS c FROM alert_events WHERE acknowledged = 0 GROUP BY run_id"
            ).fetchall()
        }
        zoo_runs = {
            str(r["run_id"])
            for r in conn.execute("SELECT DISTINCT run_id FROM zoo_snapshots").fetchall()
        }

        latest_by_run: dict[str, dict[str, Any]] = {}
        for r in rows:
            lr = conn.execute(
                """
                SELECT run_id, iteration, timesteps, wall_s,
                       overall_sps, ev_sparse, zoo_winrate,
                       approx_kl, entropy, goals_per_min
                FROM metric_points
                WHERE run_id = ?
                ORDER BY iteration DESC
                LIMIT 1
                """,
                (r["run_id"],),
            ).fetchone()
            if lr is not None:
                latest_by_run[r["run_id"]] = dict(lr)

        latest_cp: dict[str, dict[str, Any]] = {}
        cp_rows = conn.execute(
            """
            SELECT run_id, policy_hash, step, name, kind
            FROM checkpoints
            WHERE run_id IS NOT NULL
            ORDER BY step DESC, created_at DESC
            """
        ).fetchall()
        for cp in cp_rows:
            if cp["run_id"] not in latest_cp:
                latest_cp[cp["run_id"]] = dict(cp)

        scratch_count = int(
            conn.execute("SELECT COUNT(*) AS c FROM runs WHERE is_scratch = 1 AND archived = 0").fetchone()["c"]
        )

    out_runs: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        rid = d["run_id"]
        eff_status, hb_age = compute_run_status(d, cfg.stale_seconds)
        lm = latest_by_run.get(rid, {})
        lcp = latest_cp.get(rid)
        try:
            tags = json.loads(d.get("tags_json") or "[]")
        except json.JSONDecodeError:
            tags = []

        out_runs.append(
            {
                "run_id": rid,
                "display_name": d["display_name"],
                "experiment_group": d["experiment_group"],
                "tags": tags,
                "is_scratch": bool(d["is_scratch"]),
                "archived": bool(d["archived"]),
                "status": d["status"],
                "effective_status": eff_status,
                "finish_reason": d.get("finish_reason") or "",
                "heartbeat_age_s": hb_age,
                "started_at": d["started_at"],
                "last_heartbeat_at": d["last_heartbeat_at"],
                "finished_at": d["finished_at"],
                "total_timesteps": d["total_timesteps"],
                "max_wall_seconds": d["max_wall_seconds"],
                "git_sha": d["git_sha"],
                "gpu_name": d["gpu_name"],
                "parent_policy_hash": d["parent_policy_hash"],
                "parent_run_id": d["parent_run_id"],
                "parent_relation": d["parent_relation"],
                "checkpoint_count": cp_counts.get(rid, 0),
                "latest_checkpoint": lcp,
                "unread_alerts": unread_counts.get(rid, 0),
                "has_zoo": rid in zoo_runs,
                "latest_metrics": {
                    "iteration": lm.get("iteration", 0),
                    "timesteps": lm.get("timesteps", 0.0),
                    "wall_s": lm.get("wall_s", 0.0),
                    "overall_sps": lm.get("overall_sps"),
                    "ev_sparse": lm.get("ev_sparse"),
                    "zoo_winrate": lm.get("zoo_winrate"),
                    "approx_kl": lm.get("approx_kl"),
                    "entropy": lm.get("entropy"),
                    "goals_per_min": lm.get("goals_per_min"),
                },
            }
        )

    status_rank = {"running": 0, "stale": 1, "failed": 2, "completed": 3, "stopped": 3}
    out_runs.sort(
        key=lambda x: (
            status_rank.get(x["effective_status"], 4),
            -(parse_iso_ts(x["last_heartbeat_at"])),
        )
    )

    return {
        "synced_at": utc_now_iso(),
        "scratch_hidden_count": scratch_count if not include_scratch else 0,
        "runs": out_runs,
    }


def get_fleet_status_data(
    db: TelemetryDB,
    cfg: ServerConfig,
    *,
    include_scratch: bool = False,
    include_archived: bool = False,
) -> dict[str, Any]:
    """Enriched operational fleet view for MCP agents (includes steady SPS, ETA, hardware, failure reason)."""
    base = list_runs_data(
        db, cfg, include_scratch=include_scratch, include_archived=include_archived
    )
    runs = base["runs"]

    with db.read_conn() as conn:
        for r in runs:
            rid = r["run_id"]
            # Bounded 13-row tail for steady SPS + latest hardware snapshot
            tail = conn.execute(
                """
                SELECT iteration, timesteps, wall_s, overall_sps, metrics_json
                FROM metric_points
                WHERE run_id = ?
                ORDER BY iteration DESC
                LIMIT 13
                """,
                (rid,),
            ).fetchall()
            sps_vals = [
                float(t["overall_sps"])
                for t in reversed(tail)
                if t["overall_sps"] is not None and float(t["overall_sps"]) > 0
            ]
            if len(sps_vals) > 1:
                sps_vals = sps_vals[1:]
            steady_sps = statistics.median(sps_vals[-12:]) if sps_vals else r["latest_metrics"].get("overall_sps")

            lm = r["latest_metrics"]
            timesteps = float(lm.get("timesteps") or 0.0)
            wall_s = float(lm.get("wall_s") or 0.0)
            target_ts = r.get("total_timesteps")
            max_wall = r.get("max_wall_seconds")

            step_eta = (
                max(0.0, (float(target_ts) - timesteps) / float(steady_sps))
                if (target_ts and steady_sps and float(steady_sps) > 0)
                else None
            )
            wall_eta = max(0.0, float(max_wall) - wall_s) if max_wall else None
            eff = r["effective_status"]
            if eff != "running":
                eta_s = 0.0 if eff == "completed" else None
            elif wall_eta is not None and (step_eta is None or wall_eta <= step_eta):
                eta_s = wall_eta
            else:
                eta_s = step_eta

            if max_wall and (not target_ts or (wall_eta is not None and step_eta is not None and wall_eta < step_eta)):
                prog_pct = max(0.0, min(100.0, (wall_s / float(max_wall)) * 100.0))
                prog_basis = "wall"
            elif target_ts and float(target_ts) > 0:
                prog_pct = max(0.0, min(100.0, (timesteps / float(target_ts)) * 100.0))
                prog_basis = "steps"
            else:
                prog_pct = None
                prog_basis = None

            hw: dict[str, float] = {}
            for t in tail:
                raw_j = t["metrics_json"] or ""
                if '"hw/' not in raw_j:
                    continue
                try:
                    m = json.loads(raw_j)
                except json.JSONDecodeError:
                    continue
                for k in HW_KEYS:
                    if k not in hw and isinstance(m.get(k), (int, float)):
                        hw[k] = float(m[k])
                if len(hw) == len(HW_KEYS):
                    break

            r["steady_sps"] = round(float(steady_sps), 1) if steady_sps is not None else None
            r["eta_seconds"] = round(float(eta_s), 1) if eta_s is not None else None
            r["eta_human"] = _fmt_duration(eta_s) if (eta_s is not None and eta_s > 0) else ("done" if eff == "completed" else None)
            r["progress_pct"] = round(prog_pct, 2) if prog_pct is not None else None
            r["progress_basis"] = prog_basis
            r["heartbeat_age_human"] = (
                _fmt_duration(r["heartbeat_age_s"]) if r["heartbeat_age_s"] is not None else None
            )
            r["hardware"] = hw or None

        unread_total = int(
            conn.execute("SELECT COUNT(*) AS c FROM alert_events WHERE acknowledged = 0").fetchone()["c"]
        )

    counts_by_status: dict[str, int] = {}
    for r in runs:
        st = r["effective_status"]
        counts_by_status[st] = counts_by_status.get(st, 0) + 1

    return {
        "synced_at": base["synced_at"],
        "stale_threshold_seconds": cfg.stale_seconds,
        "unread_alerts_total": unread_total,
        "counts_by_status": counts_by_status,
        "runs": runs,
    }


def update_run_meta_data(db: TelemetryDB, run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    with db.write_conn() as conn:
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Run not found")
        d = dict(row)
        display_name = str(payload.get("display_name", d["display_name"])).strip() or d["display_name"]
        exp_group = str(payload.get("experiment_group", d["experiment_group"])).strip()
        is_scratch = 1 if payload.get("is_scratch", bool(d["is_scratch"])) else 0
        archived = 1 if payload.get("archived", bool(d["archived"])) else 0
        tags = payload.get("tags")
        tags_json = json.dumps(tags) if isinstance(tags, list) else d["tags_json"]
        conn.execute(
            """
            UPDATE runs
            SET display_name = ?, experiment_group = ?, is_scratch = ?, archived = ?, tags_json = ?
            WHERE run_id = ?
            """,
            (display_name, exp_group, is_scratch, archived, tags_json, run_id),
        )
    return {
        "ok": True,
        "run_id": run_id,
        "display_name": display_name,
        "experiment_group": exp_group,
        "is_scratch": bool(is_scratch),
        "archived": bool(archived),
    }


def _parse_cp_meta(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _is_zero_step_synthesis_cp(cp: dict[str, Any], parent_cp: dict[str, Any] | None = None) -> bool:
    """Return True for weight-space synthesis/transform checkpoints that add 0 new PPO steps."""
    meta = _parse_cp_meta(cp.get("metadata_json"))
    if meta.get("zero_step") is True:
        return True
    if meta.get("added_steps") is not None:
        try:
            return int(meta["added_steps"]) == 0
        except (TypeError, ValueError):
            pass
    kind = str(cp.get("kind") or "").strip().lower()
    if kind in {"synthesis", "merge", "transform"}:
        return True
    # Standalone derived checkpoint with exact parent step (e.g. weight-space copy/contrast)
    if not cp.get("run_id") and kind == "checkpoint" and parent_cp is not None:
        cp_step = int(cp.get("step") or 0)
        p_step = int(parent_cp.get("step") or 0)
        if cp_step > 0 and p_step > 0 and cp_step == p_step:
            return True
    return False


def _cp_added_steps(cp: dict[str, Any], parent_cp: dict[str, Any] | None = None) -> float:
    meta = _parse_cp_meta(cp.get("metadata_json"))
    if meta.get("added_steps") is not None:
        try:
            return max(0.0, float(meta["added_steps"]))
        except (TypeError, ValueError):
            pass
    if _is_zero_step_synthesis_cp(cp, parent_cp):
        return 0.0
    return max(0.0, float(cp.get("step") or 0.0))


def _resolve_cp_cumulative_step(
    conn: Any,
    policy_hash: str,
    *,
    run_cache: dict[str, tuple[float, float]],
    cp_cache: dict[str, float],
    visiting_runs: set[str],
    visiting_cps: set[str],
) -> float:
    if policy_hash in cp_cache:
        return cp_cache[policy_hash]
    if policy_hash in visiting_cps:
        return 0.0
    visiting_cps.add(policy_hash)
    row = conn.execute(
        "SELECT policy_hash, run_id, step, kind, parent_policy_hash, metadata_json FROM checkpoints WHERE policy_hash = ? LIMIT 1",
        (policy_hash,),
    ).fetchone()
    if not row:
        cp_cache[policy_hash] = 0.0
        return 0.0
    cp_dict = dict(row)
    local_step = max(0.0, float(cp_dict.get("step") or 0.0))
    cp_run_id = cp_dict.get("run_id")
    if cp_run_id:
        r_exists = conn.execute("SELECT 1 FROM runs WHERE run_id = ? LIMIT 1", (cp_run_id,)).fetchone()
        if r_exists:
            base_steps, _ = _resolve_run_lineage_offsets(
                conn,
                cp_run_id,
                run_cache=run_cache,
                cp_cache=cp_cache,
                visiting_runs=visiting_runs,
                visiting_cps=visiting_cps,
            )
            total = base_steps + local_step
            cp_cache[policy_hash] = total
            return total
    parent_ph = cp_dict.get("parent_policy_hash")
    if parent_ph and parent_ph != policy_hash:
        prow = conn.execute(
            "SELECT policy_hash, run_id, step, kind, parent_policy_hash, metadata_json FROM checkpoints WHERE policy_hash = ? LIMIT 1",
            (parent_ph,),
        ).fetchone()
        parent_dict = dict(prow) if prow else None
        parent_cum = _resolve_cp_cumulative_step(
            conn,
            parent_ph,
            run_cache=run_cache,
            cp_cache=cp_cache,
            visiting_runs=visiting_runs,
            visiting_cps=visiting_cps,
        )
        added = _cp_added_steps(cp_dict, parent_dict)
        total = parent_cum + added
        cp_cache[policy_hash] = total
        return total
    cp_cache[policy_hash] = local_step
    return local_step


def _resolve_run_lineage_offsets(
    conn: Any,
    run_id: str,
    *,
    run_cache: dict[str, tuple[float, float]],
    cp_cache: dict[str, float],
    visiting_runs: set[str],
    visiting_cps: set[str],
) -> tuple[float, float]:
    """Return cumulative (step_offset, wall_offset) accrued by a run's full ancestor chain."""
    if run_id in run_cache:
        return run_cache[run_id]
    if run_id in visiting_runs:
        return (0.0, 0.0)
    visiting_runs.add(run_id)

    row = conn.execute(
        "SELECT run_id, parent_run_id, parent_policy_hash FROM runs WHERE run_id = ? LIMIT 1",
        (run_id,),
    ).fetchone()
    if not row:
        run_cache[run_id] = (0.0, 0.0)
        return (0.0, 0.0)

    pcp = None
    if row["parent_policy_hash"]:
        pcp = conn.execute(
            "SELECT policy_hash, run_id, step, parent_policy_hash FROM checkpoints WHERE policy_hash = ? LIMIT 1",
            (row["parent_policy_hash"],),
        ).fetchone()

    parent_run_id = row["parent_run_id"]
    if not parent_run_id and pcp is not None and pcp["run_id"]:
        parent_run_id = pcp["run_id"]

    if parent_run_id and parent_run_id != run_id:
        pr_exists = conn.execute("SELECT 1 FROM runs WHERE run_id = ? LIMIT 1", (parent_run_id,)).fetchone()
        if pr_exists:
            parent_step_base, parent_wall_base = _resolve_run_lineage_offsets(
                conn,
                parent_run_id,
                run_cache=run_cache,
                cp_cache=cp_cache,
                visiting_runs=visiting_runs,
                visiting_cps=visiting_cps,
            )
            if pcp is not None:
                branch_step = max(0.0, float(pcp["step"] or 0.0))
            else:
                mr = conn.execute(
                    "SELECT MAX(timesteps) AS ts FROM metric_points WHERE run_id = ?",
                    (parent_run_id,),
                ).fetchone()
                branch_step = max(0.0, float((mr["ts"] if mr else 0.0) or 0.0))

            branch_wall = 0.0
            if branch_step > 0.0:
                wr = conn.execute(
                    """
                    SELECT wall_s FROM metric_points
                    WHERE run_id = ? AND timesteps <= ?
                    ORDER BY timesteps DESC
                    LIMIT 1
                    """,
                    (parent_run_id, branch_step * 1.001),
                ).fetchone()
                if wr and wr["wall_s"] is not None:
                    branch_wall = max(0.0, float(wr["wall_s"]))
            if branch_wall == 0.0:
                wr_max = conn.execute(
                    "SELECT MAX(wall_s) AS ws FROM metric_points WHERE run_id = ?",
                    (parent_run_id,),
                ).fetchone()
                branch_wall = max(0.0, float((wr_max["ws"] if wr_max else 0.0) or 0.0))

            res = (parent_step_base + branch_step, parent_wall_base + branch_wall)
            run_cache[run_id] = res
            return res

    if pcp is not None:
        cp_cum = _resolve_cp_cumulative_step(
            conn,
            pcp["policy_hash"],
            run_cache=run_cache,
            cp_cache=cp_cache,
            visiting_runs=visiting_runs,
            visiting_cps=visiting_cps,
        )
        res = (cp_cum, 0.0)
        run_cache[run_id] = res
        return res

    run_cache[run_id] = (0.0, 0.0)
    return (0.0, 0.0)


def compare_runs_data(
    db: TelemetryDB,
    cfg: ServerConfig,
    run_ids: list[str],
    *,
    max_points: int = 1000,
    metrics_filter: list[str] | None = None,
    start_step: float | None = None,
    end_step: float | None = None,
    last_n: int | None = None,
) -> dict[str, Any]:
    ids = [r.strip() for r in run_ids if r and r.strip()][:6]
    if not ids:
        raise HTTPException(status_code=422, detail="At least one run_id is required")

    keep_keys = set(metrics_filter) if metrics_filter else None
    keep_keys_key = tuple(sorted(keep_keys)) if keep_keys is not None else None
    db_key = _db_cache_key(db)
    series_by_run: dict[str, dict[str, Any]] = {}
    configs_by_run: dict[str, dict[str, Any]] = {}
    lineage_run_cache: dict[str, tuple[float, float]] = {}
    lineage_cp_cache: dict[str, float] = {}

    with db.read_conn() as conn:
        for rid in ids:
            rrow = conn.execute("SELECT * FROM runs WHERE run_id = ?", (rid,)).fetchone()
            if not rrow:
                continue
            run = dict(rrow)
            try:
                cfg_obj = json.loads(run.get("config_json") or "{}")
            except json.JSONDecodeError:
                cfg_obj = {}
            configs_by_run[rid] = cfg_obj

            # O(log N) fingerprint probe via PK (run_id, iteration) + alert_events index
            last_mp = conn.execute(
                """
                SELECT iteration, timesteps, wall_s
                FROM metric_points
                WHERE run_id = ?
                ORDER BY iteration DESC
                LIMIT 1
                """,
                (rid,),
            ).fetchone()
            max_iter = int(last_mp["iteration"]) if last_mp is not None else None
            max_ts = float(last_mp["timesteps"]) if last_mp is not None else None
            max_wall = float(last_mp["wall_s"]) if last_mp is not None else None

            ae_fp = conn.execute(
                """
                SELECT COUNT(*) AS c, COALESCE(MAX(id), 0) AS mx,
                       COALESCE(SUM(acknowledged), 0) AS acks
                FROM alert_events
                WHERE run_id = ?
                """,
                (rid,),
            ).fetchone()
            ae_cnt = int(ae_fp["c"] or 0) if ae_fp else 0
            ae_mx = int(ae_fp["mx"] or 0) if ae_fp else 0
            ae_acks = int(ae_fp["acks"] or 0) if ae_fp else 0

            run_cache_key = (
                db_key,
                rid,
                int(max_points),
                keep_keys_key,
                start_step,
                end_step,
                last_n,
                max_iter,
                max_ts,
                max_wall,
                ae_cnt,
                ae_mx,
                ae_acks,
                run.get("status"),
                run.get("finish_reason") or "",
                run.get("display_name"),
                run.get("experiment_group"),
                run.get("total_timesteps"),
                run.get("max_wall_seconds"),
                run.get("parent_policy_hash"),
                run.get("parent_run_id"),
                run.get("parent_relation"),
                run.get("config_json") or "{}",
            )
            cached_entry = _COMPARE_RUN_CACHE.get(run_cache_key)
            if cached_entry is not None:
                eff_status, hb_age = compute_run_status(run, cfg.stale_seconds)
                entry_copy = dict(cached_entry)
                summary_copy = dict(cached_entry["summary"])
                summary_copy["effective_status"] = eff_status
                summary_copy["heartbeat_age_s"] = hb_age
                if eff_status != "running":
                    summary_copy["eta_seconds"] = 0.0 if eff_status == "completed" else None
                entry_copy["summary"] = summary_copy
                entry_copy["last_heartbeat_at"] = run.get("last_heartbeat_at")
                entry_copy["finished_at"] = run.get("finished_at")
                entry_copy["rows"] = list(cached_entry["rows"])
                series_by_run[rid] = entry_copy
                continue

            # Cold read: avoid scanning full metric_points table when unfiltered
            first_mp = (
                conn.execute(
                    """
                    SELECT iteration, timesteps, wall_s
                    FROM metric_points
                    WHERE run_id = ?
                    ORDER BY iteration ASC
                    LIMIT 1
                    """,
                    (rid,),
                ).fetchone()
                if last_mp is not None
                else None
            )

            clauses = ["run_id = ?"]
            qparams: list[Any] = [rid]
            if start_step is not None:
                clauses.append("timesteps >= ?")
                qparams.append(float(start_step))
            if end_step is not None:
                clauses.append("timesteps <= ?")
                qparams.append(float(end_step))
            where_mp = " AND ".join(clauses)

            iter_rows = conn.execute(
                f"""
                SELECT iteration
                FROM metric_points
                WHERE {where_mp}
                ORDER BY iteration ASC
                """,
                qparams,
            ).fetchall()
            filtered_iters = [int(r["iteration"]) for r in iter_rows]
            if start_step is None and end_step is None:
                total_rows = len(filtered_iters)
            else:
                cnt_row = conn.execute(
                    "SELECT COUNT(*) AS c FROM metric_points WHERE run_id = ?",
                    (rid,),
                ).fetchone()
                total_rows = int(cnt_row["c"] or 0) if cnt_row else 0

            step_range = (
                [float(first_mp["timesteps"]), float(last_mp["timesteps"])]
                if (first_mp is not None and last_mp is not None)
                else None
            )
            wall_range = (
                [float(first_mp["wall_s"]), float(last_mp["wall_s"])]
                if (first_mp is not None and last_mp is not None)
                else None
            )

            if last_n is not None and last_n > 0 and len(filtered_iters) > last_n:
                filtered_iters = filtered_iters[-int(last_n) :]
            filtered_count = len(filtered_iters)

            tail_iter_rows = conn.execute(
                """
                SELECT iteration
                FROM metric_points
                WHERE run_id = ?
                ORDER BY iteration DESC
                LIMIT 13
                """,
                (rid,),
            ).fetchall()
            tail_sps_iters = [int(r["iteration"]) for r in reversed(tail_iter_rows)]

            sampled: list[dict[str, Any]] = []
            tail_rows: list[dict[str, Any]] = []
            sparse_rows: list[dict[str, Any]] = []
            exit_phases: list[dict[str, Any]] = []
            exit_aux: dict[str, float] = {}

            if total_rows > 0:
                exit_raw = conn.execute(
                    """
                    SELECT iteration, timesteps, wall_s, metrics_json
                    FROM metric_points
                    WHERE run_id = ? AND is_exit_phase = 1
                    ORDER BY iteration ASC
                    """,
                    (rid,),
                ).fetchall()
                exit_iters: list[int] = []
                for er in exit_raw:
                    parsed_exit = _parse_metric_row(er)
                    exit_iters.append(int(er["iteration"]))
                    exit_phases.append(
                        {
                            "iteration": parsed_exit["iteration"],
                            "timesteps": parsed_exit["timesteps"],
                            "wall_s": parsed_exit["wall_s"],
                            **{k: v for k, v in parsed_exit.items() if k.startswith("exit/")},
                        }
                    )

                sampled_idx = downsample_indices(filtered_count, max_points)
                filtered_set = set(filtered_iters)
                pinned_exits = {it for it in exit_iters if it in filtered_set} if (start_step is not None or end_step is not None or last_n is not None) else set(exit_iters)
                sampled_iters = sorted({filtered_iters[i] for i in sampled_idx} | pinned_exits)
                needed_iters = sorted(set(sampled_iters) | set(tail_sps_iters))

                by_iter: dict[int, dict[str, Any]] = {}
                chunk_size = 800
                for start in range(0, len(needed_iters), chunk_size):
                    chunk = needed_iters[start : start + chunk_size]
                    placeholders = ",".join("?" for _ in chunk)
                    mrows = conn.execute(
                        f"""
                        SELECT iteration, timesteps, wall_s, metrics_json
                        FROM metric_points
                        WHERE run_id = ? AND iteration IN ({placeholders})
                        """,
                        (rid, *chunk),
                    ).fetchall()
                    for mr in mrows:
                        it = int(mr["iteration"])
                        by_iter[it] = _parse_metric_row(mr)

                sampled = [by_iter[it] for it in sampled_iters if it in by_iter]
                tail_rows = [by_iter[it] for it in tail_sps_iters if it in by_iter]

                # Two-stage sparse tail probe: check last 24 rows first (10x fewer disk reads),
                # only widen to 250 if hardware or plasticity keys are still missing.
                def _extract_sparse(raw_rows: list[Any]) -> tuple[list[dict[str, Any]], bool]:
                    found: list[dict[str, Any]] = []
                    seen_hw: set[str] = set()
                    seen_pl: set[str] = set()
                    for tr in reversed(raw_rows):
                        raw_json = tr["metrics_json"] or ""
                        if (
                            '"hw/' in raw_json
                            or '"plasticity/' in raw_json
                            or '"exit/ppo_aux_' in raw_json
                            or '"exit/buffer_' in raw_json
                        ):
                            parsed = _parse_metric_row(tr)
                            found.append(parsed)
                            for k in HW_KEYS:
                                if k in parsed:
                                    seen_hw.add(k)
                            for k in PLAST_KEYS:
                                if k in parsed:
                                    seen_pl.add(k)
                    return found, (len(seen_hw) > 0 and len(seen_pl) > 0)

                tail_24 = conn.execute(
                    """
                    SELECT iteration, timesteps, wall_s, metrics_json
                    FROM metric_points
                    WHERE run_id = ?
                    ORDER BY iteration DESC
                    LIMIT 24
                    """,
                    (rid,),
                ).fetchall()
                sparse_rows, have_both = _extract_sparse(tail_24)
                if not have_both and len(tail_24) == 24:
                    tail_250 = conn.execute(
                        """
                        SELECT iteration, timesteps, wall_s, metrics_json
                        FROM metric_points
                        WHERE run_id = ?
                        ORDER BY iteration DESC
                        LIMIT 250
                        """,
                        (rid,),
                    ).fetchall()
                    sparse_rows, _ = _extract_sparse(tail_250)

                for prow in reversed(sparse_rows):
                    for ak in EXIT_AUX_KEYS:
                        if ak not in exit_aux and isinstance(prow.get(ak), (int, float)):
                            exit_aux[ak] = float(prow[ak])
                    if len(exit_aux) == len(EXIT_AUX_KEYS):
                        break

            summary = compute_run_summary_from_rows(
                run,
                tail_rows,
                cfg.stale_seconds,
                total_count=total_rows,
                extra_sparse_rows=sparse_rows if sparse_rows else tail_rows,
            )
            if exit_phases or exit_aux:
                acc_cnt = sum(1 for p in exit_phases if float(p.get("exit/accepted", 0.0) or 0.0) >= 0.5)
                rb_cnt = sum(1 for p in exit_phases if float(p.get("exit/rolled_back", 0.0) or 0.0) >= 0.5)
                summary["exit"] = {
                    "rounds": len(exit_phases),
                    "accepted": acc_cnt,
                    "rolled_back": rb_cnt,
                    "latest": exit_phases[-1] if exit_phases else {},
                    "aux": exit_aux,
                }
            else:
                summary["exit"] = None

            if keep_keys is not None:
                filtered_sampled = []
                for row in sampled:
                    slim = {
                        "iteration": row["iteration"],
                        "timesteps": row["timesteps"],
                        "wall_s": row["wall_s"],
                    }
                    for k in keep_keys:
                        if k in row:
                            slim[k] = row[k]
                    filtered_sampled.append(slim)
                sampled = filtered_sampled

            ev_rows = conn.execute(
                """
                SELECT ae.id, ae.rule_id, ar.name AS rule_name, ae.metric_key,
                       ae.triggered_at, ae.iteration, ae.timesteps, ae.wall_s,
                       ae.observed_value, ae.message, ae.acknowledged
                FROM alert_events ae
                JOIN alert_rules ar ON ar.id = ae.rule_id
                WHERE ae.run_id = ?
                ORDER BY ae.iteration ASC
                """,
                (rid,),
            ).fetchall()

            parent_step: float | None = None
            resolved_parent_run_id = run["parent_run_id"]
            if run.get("parent_policy_hash"):
                pcp = conn.execute(
                    "SELECT step, run_id FROM checkpoints WHERE policy_hash = ? LIMIT 1",
                    (run["parent_policy_hash"],),
                ).fetchone()
                if pcp:
                    parent_step = float(pcp["step"] or 0)
                    if not resolved_parent_run_id and pcp["run_id"]:
                        resolved_parent_run_id = pcp["run_id"]

            lineage_step_offset, lineage_wall_offset = _resolve_run_lineage_offsets(
                conn,
                rid,
                run_cache=lineage_run_cache,
                cp_cache=lineage_cp_cache,
                visiting_runs=set(),
                visiting_cps=set(),
            )

            built_entry = {
                "run_id": rid,
                "display_name": run["display_name"],
                "experiment_group": run["experiment_group"],
                "gpu_name": run["gpu_name"],
                "git_sha": run["git_sha"],
                "finish_reason": run.get("finish_reason") or "",
                "started_at": run.get("started_at"),
                "last_heartbeat_at": run.get("last_heartbeat_at"),
                "finished_at": run.get("finished_at"),
                "parent_run_id": resolved_parent_run_id,
                "parent_policy_hash": run["parent_policy_hash"],
                "parent_relation": run["parent_relation"],
                "parent_step": parent_step,
                "lineage_step_offset": lineage_step_offset,
                "lineage_wall_offset": lineage_wall_offset,
                "total_rows": total_rows,
                "filtered_rows": filtered_count,
                "returned_rows": len(sampled),
                "step_range": step_range,
                "wall_range": wall_range,
                "summary": summary,
                "config": cfg_obj,
                "rows": sampled,
                "exit_phases": exit_phases,
                "alert_markers": [
                    {**dict(e), "acknowledged": bool(e["acknowledged"])} for e in ev_rows
                ],
            }
            _COMPARE_RUN_CACHE.put(run_cache_key, built_entry)
            entry_out = dict(built_entry)
            entry_out["summary"] = dict(summary)
            entry_out["rows"] = list(sampled)
            series_by_run[rid] = entry_out

    return {
        "synced_at": utc_now_iso(),
        "run_ids": [rid for rid in ids if rid in series_by_run],
        "runs": series_by_run,
        "config_diff": compute_config_diff(configs_by_run),
    }


def inspect_run_dossier(
    db: TelemetryDB,
    cfg: ServerConfig,
    run_id: str,
    *,
    include_config: bool = True,
) -> dict[str, Any]:
    """Deep single-run diagnostic report for MCP agents."""
    cmp = compare_runs_data(db, cfg, [run_id], max_points=50)
    entry = cmp["runs"].get(run_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")

    s = entry["summary"]
    eff = s["effective_status"]
    hb_age = s.get("heartbeat_age_s")
    steady_sps = s.get("steady_sps")
    target_ts = s.get("target_timesteps")
    max_wall = s.get("max_wall_seconds")
    timesteps = float(s.get("timesteps") or 0.0)
    wall_s = float(s.get("wall_s") or 0.0)
    eta_s = s.get("eta_seconds")
    hw = s.get("hardware") or {}
    plast = s.get("plasticity") or {}
    lat = s.get("latest") or {}
    reason = str(entry.get("finish_reason") or "").strip()

    step_eta = (
        max(0.0, (float(target_ts) - timesteps) / float(steady_sps))
        if (target_ts and steady_sps and float(steady_sps) > 0)
        else None
    )
    wall_eta = max(0.0, float(max_wall) - wall_s) if max_wall else None

    recent_alerts = list_alert_events_data(db, run_id=run_id, limit=15)["events"]
    unread_alerts = [a for a in recent_alerts if not a["acknowledged"]]

    # Synthesize deterministic operational diagnosis
    findings: list[str] = []
    health = "healthy"
    if eff == "failed":
        health = "critical"
        findings.append(f"Run failed{f': {reason}' if reason else ' (no exception string recorded; inspect recent alerts and last metrics)'}")
    elif eff == "stale":
        health = "critical"
        age_str = _fmt_duration(hb_age) if hb_age is not None else "unknown"
        findings.append(f"Heartbeat stale ({age_str} since last check-in; threshold {_fmt_duration(cfg.stale_seconds)}). Pod may have crashed, OOM-killed, or lost network.")
    elif eff == "stopped":
        health = "stopped"
        findings.append(f"Run stopped manually{f' ({reason})' if reason else ''}.")
    elif eff == "completed":
        health = "completed"
        findings.append("Run completed normally.")
    else:
        if eta_s is not None and 0 < eta_s < 300:
            findings.append(f"Completing soon: ETA {_fmt_duration(eta_s)} ({s.get('progress_basis')} budget).")

    if hw.get("hw/gpu_power_pct") is not None and hw["hw/gpu_power_pct"] >= 96.0:
        findings.append(
            f"GPU is power-capped at {hw.get('hw/gpu_power_w', 0):.0f}W / {hw.get('hw/gpu_power_limit_w', 0):.0f}W ({hw['hw/gpu_power_pct']:.0f}% TDP, {hw.get('hw/gpu_clock_mhz', 0):.0f} MHz)."
        )
    if hw.get("hw/gpu_temp_c") is not None and hw["hw/gpu_temp_c"] >= 82.0:
        health = "warning" if health == "healthy" else health
        findings.append(f"Elevated GPU temperature: {hw['hw/gpu_temp_c']:.0f}°C.")
    if plast.get("plasticity/critic_dormant_frac") is not None and plast["plasticity/critic_dormant_frac"] > 0.65:
        health = "warning" if health == "healthy" else health
        findings.append(f"High critic dormancy: {plast['plasticity/critic_dormant_frac']:.3f}.")
    if plast.get("plasticity/critic_effective_rank") is not None and plast["plasticity/critic_effective_rank"] < 25.0:
        health = "warning" if health == "healthy" else health
        findings.append(f"Low critic effective rank: {plast['plasticity/critic_effective_rank']:.1f}.")
    if unread_alerts:
        if health == "healthy":
            health = "warning"
        findings.append(f"{len(unread_alerts)} unread alert(s) on this run (latest: {unread_alerts[0]['message']}).")
    if not findings:
        findings.append("Running smoothly with fresh heartbeats and no active anomalies.")

    out: dict[str, Any] = {
        "synced_at": cmp["synced_at"],
        "run_id": entry["run_id"],
        "display_name": entry["display_name"],
        "experiment_group": entry["experiment_group"],
        "gpu_name": entry["gpu_name"],
        "git_sha": entry["git_sha"],
        "effective_status": eff,
        "finish_reason": reason,
        "started_at": entry["started_at"],
        "last_heartbeat_at": entry["last_heartbeat_at"],
        "finished_at": entry["finished_at"],
        "heartbeat_age_s": round(hb_age, 1) if hb_age is not None else None,
        "heartbeat_age_human": _fmt_duration(hb_age) if hb_age is not None else None,
        "total_rows": entry["total_rows"],
        "progress": {
            "iteration": s["iteration"],
            "timesteps": timesteps,
            "target_timesteps": target_ts,
            "wall_s": wall_s,
            "max_wall_seconds": max_wall,
            "progress_pct": round(s["progress_pct"], 2) if s["progress_pct"] is not None else None,
            "progress_basis": s["progress_basis"],
            "steady_sps": round(float(steady_sps), 1) if steady_sps is not None else None,
            "eta_seconds": round(float(eta_s), 1) if eta_s is not None else None,
            "eta_human": _fmt_duration(eta_s) if (eta_s is not None and eta_s > 0) else ("done" if eff == "completed" else None),
            "step_eta_seconds": round(step_eta, 1) if step_eta is not None else None,
            "wall_eta_seconds": round(wall_eta, 1) if wall_eta is not None else None,
        },
        "diagnosis": {
            "health": health,
            "findings": findings,
        },
        "latest_metrics": {
            k: lat.get(k)
            for k in (
                "perf/overall_sps",
                "perf/collect_sps",
                "perf/consume_sps",
                "ppo/ev_sparse",
                "ppo/ev_shape",
                "ppo/goals_per_min",
                "ppo/entropy",
                "ppo/approx_kl",
                "ppo/clip_fraction",
                "ppo/ent_coef",
                "league/main_winrate_vs_zoo",
                "league/zoo_size",
            )
            if k in lat
        },
        "hardware": hw,
        "plasticity": plast,
        "exit": s.get("exit"),
        "exit_phases": entry.get("exit_phases", []),
        "recent_alerts": recent_alerts,
        "parent": {
            "parent_run_id": entry["parent_run_id"],
            "parent_policy_hash": entry["parent_policy_hash"],
            "parent_relation": entry["parent_relation"],
            "parent_step": entry["parent_step"],
        },
    }
    if include_config:
        out["config"] = entry["config"]
    return out


# --- League ---
def _load_run_league_conn(conn: Any, run_id: str, *, db_key: str = "") -> dict[str, Any] | None:
    rrow = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if not rrow:
        return None
    run = dict(rrow)
    max_row = conn.execute(
        "SELECT MAX(iteration) AS mi FROM zoo_snapshots WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    latest_iter = max_row["mi"] if max_row else None

    cache_key = (db_key, run_id, latest_iter, run["display_name"], run.get("config_json") or "{}")
    if db_key:
        hit = _LEAGUE_RUN_CACHE.get(cache_key)
        if hit is not None:
            out = dict(hit)
            out["synced_at"] = utc_now_iso()
            out["entries"] = [dict(e) for e in hit["entries"]]
            out["summary"] = dict(hit["summary"])
            out["pfsp"] = dict(hit["pfsp"])
            return out

    try:
        cfg_obj = json.loads(run.get("config_json") or "{}")
        league_cfg = cfg_obj.get("league") if isinstance(cfg_obj, dict) else {}
    except json.JSONDecodeError:
        league_cfg = {}

    entries: list[dict[str, Any]] = []
    if latest_iter is not None:
        zrows = conn.execute(
            """
            SELECT entry_id, step, wall_s, recorded_at, kind,
                   opponent_policy_hash, games, wins, losses, draws,
                   goals_for, goals_against, ema_winrate, pfsp_weight, status
            FROM zoo_snapshots
            WHERE run_id = ? AND iteration = ?
            ORDER BY pfsp_weight DESC, entry_id ASC
            """,
            (run_id, latest_iter),
        ).fetchall()
        for z in zrows:
            d = dict(z)
            d["goal_diff"] = int(d["goals_for"]) - int(d["goals_against"])
            if d["status"] == "untested" or int(d["games"]) == 0:
                d["ema_winrate"] = None
            entries.append(d)

    snap_count = int(
        conn.execute(
            "SELECT COUNT(DISTINCT iteration) AS c FROM zoo_snapshots WHERE run_id = ?",
            (run_id,),
        ).fetchone()["c"]
    )

    tested_wrs = [e["ema_winrate"] for e in entries if e["ema_winrate"] is not None]
    mean_wr = sum(tested_wrs) / len(tested_wrs) if tested_wrs else None

    result = {
        "synced_at": utc_now_iso(),
        "run_id": run_id,
        "display_name": run["display_name"],
        "latest_iteration": latest_iter,
        "snapshot_count": snap_count,
        "pfsp": {
            "mode": str((league_cfg or {}).get("pfsp_mode", "matchmaking")),
            "target_winrate": float((league_cfg or {}).get("pfsp_target_winrate", 0.40)),
            "floor": float((league_cfg or {}).get("pfsp_floor", 0.03)),
        },
        "summary": {
            "zoo_size": len(entries),
            "mean_winrate": mean_wr,
            "total_games": sum(int(e["games"]) for e in entries),
            "total_goals_for": sum(int(e["goals_for"]) for e in entries),
            "total_goals_against": sum(int(e["goals_against"]) for e in entries),
        },
        "entries": entries,
    }
    if db_key:
        _LEAGUE_RUN_CACHE.put(cache_key, result)
        out = dict(result)
        out["entries"] = [dict(e) for e in result["entries"]]
        out["summary"] = dict(result["summary"])
        out["pfsp"] = dict(result["pfsp"])
        return out
    return result


def _load_league_history_points_conn(conn: Any, run_id: str, entry_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT zs.iteration,
               COALESCE(
                   mp.timesteps,
                   (
                       SELECT mp2.timesteps
                       FROM metric_points mp2
                       WHERE mp2.run_id = zs.run_id AND mp2.iteration <= zs.iteration
                       ORDER BY mp2.iteration DESC
                       LIMIT 1
                   ),
                   0.0
               ) AS run_timesteps,
               zs.wall_s, zs.recorded_at, zs.games, zs.wins, zs.losses,
               zs.draws, zs.goals_for, zs.goals_against,
               zs.ema_winrate, zs.pfsp_weight, zs.status
        FROM zoo_snapshots zs
        LEFT JOIN metric_points mp
          ON mp.run_id = zs.run_id AND mp.iteration = zs.iteration
        WHERE zs.run_id = ? AND zs.entry_id = ?
        ORDER BY zs.iteration ASC
        """,
        (run_id, entry_id),
    ).fetchall()

    points: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        if d["status"] == "untested" or int(d["games"]) == 0:
            d["ema_winrate"] = None
        d["goal_diff"] = int(d["goals_for"]) - int(d["goals_against"])
        points.append(d)
    return points


def get_run_league_data(db: TelemetryDB, run_id: str) -> dict[str, Any]:
    db_key = _db_cache_key(db)
    with db.read_conn() as conn:
        res = _load_run_league_conn(conn, run_id, db_key=db_key)
        if res is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return res


def get_run_league_history_data(db: TelemetryDB, run_id: str, entry_id: str) -> dict[str, Any]:
    with db.read_conn() as conn:
        points = _load_league_history_points_conn(conn, run_id, entry_id)
    return {
        "synced_at": utc_now_iso(),
        "run_id": run_id,
        "entry_id": entry_id,
        "points": points,
    }


def get_league_compare_data(db: TelemetryDB, run_ids: list[str]) -> dict[str, Any]:
    ids = [r.strip() for r in run_ids if r and r.strip()][:6]
    if not ids:
        raise HTTPException(status_code=422, detail="At least one run_id is required")

    runs_out: dict[str, dict[str, Any]] = {}
    opponents_map: dict[str, dict[str, Any]] = {}

    db_key = _db_cache_key(db)
    with db.read_conn() as conn:
        for rid in ids:
            ldata = _load_run_league_conn(conn, rid, db_key=db_key)
            if ldata is None:
                continue
            runs_out[rid] = ldata
            for e in ldata["entries"]:
                eid = e["entry_id"]
                agg = opponents_map.setdefault(
                    eid,
                    {
                        "entry_id": eid,
                        "kind": e["kind"],
                        "step": int(e["step"] or 0),
                        "opponent_policy_hash": e.get("opponent_policy_hash"),
                        "by_run": {},
                    },
                )
                if not agg["step"] and e.get("step"):
                    agg["step"] = int(e["step"])
                agg["by_run"][rid] = {
                    "ema_winrate": e["ema_winrate"],
                    "pfsp_weight": e["pfsp_weight"],
                    "games": int(e["games"]),
                    "wins": int(e["wins"]),
                    "losses": int(e["losses"]),
                    "draws": int(e["draws"]),
                    "goals_for": int(e["goals_for"]),
                    "goals_against": int(e["goals_against"]),
                    "goal_diff": int(e["goal_diff"]),
                    "status": e["status"],
                }

    opponents: list[dict[str, Any]] = []
    for agg in opponents_map.values():
        by_run = agg["by_run"]
        tested_wrs = [v["ema_winrate"] for v in by_run.values() if v["ema_winrate"] is not None]
        agg["shared_count"] = len(by_run)
        agg["tested_runs"] = len(tested_wrs)
        agg["mean_winrate"] = sum(tested_wrs) / len(tested_wrs) if tested_wrs else None
        agg["total_games"] = sum(v["games"] for v in by_run.values())
        opponents.append(agg)

    opponents.sort(
        key=lambda o: (
            -o["shared_count"],
            1 if o["mean_winrate"] is None else 0,
            o["mean_winrate"] if o["mean_winrate"] is not None else 1.0,
            -o["total_games"],
            o["entry_id"],
        )
    )

    return {
        "synced_at": utc_now_iso(),
        "run_ids": [rid for rid in ids if rid in runs_out],
        "runs": runs_out,
        "opponents": opponents,
    }


def get_league_history_compare_data(
    db: TelemetryDB, run_ids: list[str], entry_id: str
) -> dict[str, Any]:
    ids = [r.strip() for r in run_ids if r and r.strip()][:6]
    if not ids:
        raise HTTPException(status_code=422, detail="At least one run_id is required")

    series: dict[str, list[dict[str, Any]]] = {}
    with db.read_conn() as conn:
        for rid in ids:
            pts = _load_league_history_points_conn(conn, rid, entry_id)
            if pts:
                series[rid] = pts

    return {
        "synced_at": utc_now_iso(),
        "run_ids": ids,
        "entry_id": entry_id,
        "series": series,
    }


# --- Lineage ---
def get_lineage_data(
    db: TelemetryDB,
    cfg: ServerConfig,
    *,
    include_scratch: bool = False,
    mode: str = "1v1",
) -> dict[str, Any]:
    with db.read_conn() as conn:
        where_run = "" if include_scratch else "WHERE is_scratch = 0 AND archived = 0"
        run_rows = [dict(r) for r in conn.execute(f"SELECT * FROM runs {where_run}").fetchall()]
        run_ids_visible = {r["run_id"] for r in run_rows}
        cp_rows = [
            dict(c)
            for c in conn.execute(
                "SELECT * FROM checkpoints WHERE kind NOT IN ('anchor', 'external') ORDER BY created_at ASC, step ASC"
            ).fetchall()
        ]
        anchor_pref = db.get_setting("elo_anchor_name", DEFAULT_ELO_ANCHOR_NAME) or DEFAULT_ELO_ANCHOR_NAME
        anchor_ref = conn.execute(
            "SELECT policy_hash FROM checkpoints WHERE name = ? LIMIT 1",
            (anchor_pref,),
        ).fetchone()
        ref_hash = anchor_ref["policy_hash"] if anchor_ref else None
        anchor_elo = get_anchor_elo_for_mode(mode)
        ratings = _get_cached_bt_elo(
            db,
            conn,
            mode=mode,
            suite_id=None,
            anchor_hash=ref_hash,
            anchor_elo=anchor_elo,
        )
        latest_metrics: dict[str, dict[str, Any]] = {}
        for r in run_rows:
            lr = conn.execute(
                """
                SELECT run_id, timesteps, wall_s, ev_sparse, zoo_winrate, overall_sps
                FROM metric_points
                WHERE run_id = ?
                ORDER BY iteration DESC
                LIMIT 1
                """,
                (r["run_id"],),
            ).fetchone()
            if lr is not None:
                latest_metrics[r["run_id"]] = dict(lr)

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    cp_by_hash = {c["policy_hash"]: c for c in cp_rows}
    best_elo_by_run: dict[str, tuple[float, str]] = {}

    for cp in cp_rows:
        ph = cp["policy_hash"]
        rid = cp.get("run_id")
        if ph in ratings and rid:
            elo = ratings[ph]["elo"]
            prev = best_elo_by_run.get(rid)
            if prev is None or elo > prev[0]:
                best_elo_by_run[rid] = (elo, ph)

    node_ids: set[str] = set()
    cp_parent_refs = {r.get("parent_policy_hash") for r in run_rows}
    for cp in cp_rows:
        if cp.get("run_id") in run_ids_visible:
            continue
        if cp["kind"] in {"sl_warmstart", "warmup", "seed", "synthesis", "merge"} or cp["policy_hash"] in cp_parent_refs:
            nid = f"cp:{cp['policy_hash']}"
            if nid in node_ids:
                continue
            node_ids.add(nid)
            elo_info = ratings.get(cp["policy_hash"])
            meta = _parse_cp_meta(cp.get("metadata_json"))
            pph = cp.get("parent_policy_hash")
            pcp = cp_by_hash.get(pph) if pph else None

            cp_parent_node_id: str | None = None
            cp_parent_step: int | None = None
            if pcp is not None:
                if pcp.get("run_id") and pcp["run_id"] in run_ids_visible:
                    cp_parent_node_id = f"run:{pcp['run_id']}"
                    cp_parent_step = int(pcp.get("step", 0) or 0)
                else:
                    cp_parent_node_id = f"cp:{pph}"
                    cp_parent_step = int(_cp_added_steps(pcp, cp_by_hash.get(pcp.get("parent_policy_hash") or "")))

            is_zero_step = _is_zero_step_synthesis_cp(cp, pcp)
            local_added_step = int(_cp_added_steps(cp, pcp))

            # Resolve optional secondary/extra parent references for synthesis/merge checkpoints
            resolved_extra_parents: list[dict[str, Any]] = []
            for ep in meta.get("extra_parents") or []:
                if not isinstance(ep, dict):
                    continue
                eph = str(ep.get("policy_hash") or "").strip()
                erid = str(ep.get("run_id") or "").strip()
                erole = str(ep.get("role") or ep.get("relation") or "ref").strip() or "ref"
                ep_node_id: str | None = None
                ep_step: int | None = None
                ep_cp = cp_by_hash.get(eph) if eph else None
                if erid and erid in run_ids_visible:
                    ep_node_id = f"run:{erid}"
                    ep_step = int(ep_cp.get("step", 0) or 0) if ep_cp else None
                elif ep_cp is not None:
                    if ep_cp.get("run_id") and ep_cp["run_id"] in run_ids_visible:
                        ep_node_id = f"run:{ep_cp['run_id']}"
                        ep_step = int(ep_cp.get("step", 0) or 0)
                    else:
                        ep_node_id = f"cp:{eph}"
                        ep_step = int(ep_cp.get("step", 0) or 0)
                if ep_node_id and ep_node_id != nid and ep_node_id != cp_parent_node_id:
                    resolved_extra_parents.append(
                        {
                            "node_id": ep_node_id,
                            "policy_hash": eph or None,
                            "role": erole,
                            "step": ep_step,
                        }
                    )

            cp_rel = str(meta.get("parent_relation") or ("synthesis" if is_zero_step else "branch"))
            cp_annotation = str(meta.get("annotation") or "").strip()
            nodes.append(
                {
                    "id": nid,
                    "node_type": "checkpoint",
                    "label": cp["name"],
                    "kind": cp["kind"],
                    "run_id": cp.get("run_id"),
                    "policy_hash": cp["policy_hash"],
                    "step": local_added_step,
                    "raw_step": int(cp.get("step", 0) or 0),
                    "is_zero_step": is_zero_step,
                    "created_at": cp.get("created_at"),
                    "experiment_group": "",
                    "status": "completed",
                    "elo": elo_info["elo"] if elo_info else None,
                    "ev_sparse": None,
                    "zoo_winrate": None,
                    "parent_node_id": cp_parent_node_id,
                    "parent_relation": cp_rel,
                    "parent_step": cp_parent_step,
                    "annotation": cp_annotation,
                    "extra_parents": resolved_extra_parents,
                }
            )

    for r in run_rows:
        rid = r["run_id"]
        nid = f"run:{rid}"
        node_ids.add(nid)
        eff_status, _ = compute_run_status(r, cfg.stale_seconds)
        lm = latest_metrics.get(rid, {})
        best_elo, best_ph = best_elo_by_run.get(rid, (None, None))
        if not best_ph:
            run_cps = [c for c in cp_rows if c.get("run_id") == rid]
            if run_cps:
                run_cps.sort(key=lambda c: (c["step"], c["created_at"]), reverse=True)
                best_ph = run_cps[0]["policy_hash"]

        parent_node_id: str | None = None
        parent_step: int | None = None
        pcp = cp_by_hash.get(r["parent_policy_hash"]) if r.get("parent_policy_hash") else None
        if r.get("parent_run_id") and r["parent_run_id"] in run_ids_visible:
            parent_node_id = f"run:{r['parent_run_id']}"
            if pcp is not None:
                parent_step = int(pcp.get("step", 0) or 0)
        elif pcp is not None:
            if pcp.get("run_id") and pcp["run_id"] in run_ids_visible:
                parent_node_id = f"run:{pcp['run_id']}"
                parent_step = int(pcp.get("step", 0) or 0)
            elif f"cp:{r['parent_policy_hash']}" in node_ids:
                parent_node_id = f"cp:{r['parent_policy_hash']}"
                pcp_parent = cp_by_hash.get(pcp.get("parent_policy_hash") or "")
                parent_step = int(_cp_added_steps(pcp, pcp_parent))

        nodes.append(
            {
                "id": nid,
                "node_type": "run",
                "label": r["display_name"],
                "kind": "warmup" if "warmup" in rid.lower() else "run",
                "run_id": rid,
                "policy_hash": best_ph,
                "step": int(lm.get("timesteps", 0) or 0),
                "created_at": r.get("started_at") or r.get("last_heartbeat_at"),
                "experiment_group": r["experiment_group"],
                "status": eff_status,
                "elo": best_elo,
                "ev_sparse": lm.get("ev_sparse"),
                "zoo_winrate": lm.get("zoo_winrate"),
                "parent_node_id": parent_node_id,
                "parent_relation": r.get("parent_relation") or "",
                "parent_step": parent_step,
                "annotation": "",
                "extra_parents": [],
            }
        )

    node_by_id = {n["id"]: n for n in nodes}
    base_steps_cache: dict[str, int] = {}

    def _node_base_steps(nid: str, visiting: set[str] | None = None) -> int:
        if nid in base_steps_cache:
            return base_steps_cache[nid]
        n = node_by_id.get(nid)
        if not n:
            return 0
        pid = n.get("parent_node_id")
        if not pid or pid == nid or pid not in node_by_id:
            base_steps_cache[nid] = 0
            return 0
        seen = set() if visiting is None else visiting
        if nid in seen:
            return 0
        seen.add(nid)
        parent_base = _node_base_steps(pid, seen)
        parent_node = node_by_id[pid]
        raw_ps = n.get("parent_step")
        branch_local = int(raw_ps) if raw_ps is not None else int(parent_node.get("step", 0) or 0)
        res = parent_base + max(0, branch_local)
        base_steps_cache[nid] = res
        return res

    for n in nodes:
        base_s = _node_base_steps(n["id"])
        local_s = max(0, int(n.get("step", 0) or 0))
        n["cumulative_base_steps"] = base_s
        n["cumulative_step"] = base_s + local_s

    for n in nodes:
        pid = n.get("parent_node_id")
        if pid and pid in node_ids and pid != n["id"]:
            raw_branch = n.get("parent_step")
            parent_base = base_steps_cache.get(pid, 0)
            cum_branch = (parent_base + max(0, int(raw_branch))) if raw_branch is not None else None
            edges.append(
                {
                    "source": pid,
                    "target": n["id"],
                    "relation": n.get("parent_relation") or "branch",
                    "branch_step": raw_branch,
                    "cumulative_branch_step": cum_branch,
                    "secondary": False,
                }
            )
        for ep in n.get("extra_parents") or []:
            epid = ep.get("node_id")
            if epid and epid in node_ids and epid != n["id"]:
                ep_base = base_steps_cache.get(epid, 0)
                ep_step = ep.get("step")
                ep_cum = (ep_base + max(0, int(ep_step))) if ep_step is not None else None
                edges.append(
                    {
                        "source": epid,
                        "target": n["id"],
                        "relation": ep.get("role") or "ref",
                        "branch_step": ep_step,
                        "cumulative_branch_step": ep_cum,
                        "secondary": True,
                    }
                )

    return {
        "synced_at": utc_now_iso(),
        "mode": mode,
        "nodes": nodes,
        "edges": edges,
    }


# --- Benchmarks ---
def get_benchmarks_data(
    db: TelemetryDB,
    *,
    mode: str = "1v1",
    suite_id: str | None = None,
    run_ids: list[str] | None = None,
    policy_hashes: list[str] | None = None,
) -> dict[str, Any]:
    filter_runs = {r.strip() for r in (run_ids or []) if r and r.strip()}
    filter_hashes = {h.strip() for h in (policy_hashes or []) if h and h.strip()}

    with db.read_conn() as conn:
        modes = [
            r["mode"]
            for r in conn.execute(
                "SELECT DISTINCT mode FROM eval_matches UNION SELECT DISTINCT mode FROM diag_probes ORDER BY 1"
            ).fetchall()
        ]
        if not modes:
            modes = ["1v1"]

        suites = [
            r["suite_id"]
            for r in conn.execute(
                "SELECT DISTINCT suite_id FROM eval_matches WHERE mode = ? AND suite_id != '' ORDER BY suite_id",
                (mode,),
            ).fetchall()
        ]

        cps = {
            c["policy_hash"]: dict(c)
            for c in conn.execute("SELECT * FROM checkpoints").fetchall()
        }

        if filter_runs:
            for ph, c in cps.items():
                if c.get("run_id") in filter_runs:
                    filter_hashes.add(ph)

        match_query = "SELECT * FROM eval_matches WHERE mode = ?"
        params: list[Any] = [mode]
        if suite_id:
            match_query += " AND suite_id = ?"
            params.append(suite_id)
        match_query += " ORDER BY created_at DESC, id DESC"
        all_matches = [dict(m) for m in conn.execute(match_query, params).fetchall()]

        diag_rows = [
            dict(d)
            for d in conn.execute(
                "SELECT * FROM diag_probes WHERE mode = ? ORDER BY created_at DESC, id DESC",
                (mode,),
            ).fetchall()
        ]

        anchor_pref = db.get_setting("elo_anchor_name", DEFAULT_ELO_ANCHOR_NAME) or DEFAULT_ELO_ANCHOR_NAME
        anchor_elo = get_anchor_elo_for_mode(mode)
        ref_hash = next(
            (ph for ph, c in cps.items() if c["name"] == anchor_pref),
            None,
        )
        ratings = (
            _get_cached_bt_elo(
                db,
                conn,
                mode=mode,
                suite_id=suite_id,
                anchor_hash=ref_hash,
                anchor_elo=anchor_elo,
                preloaded_matches=all_matches,
            )
            if all_matches
            else {}
        )

    anchor_hashes = {ph for ph, c in cps.items() if c["kind"] in {"anchor", "external"}}
    anchors_meta = [
        {
            "policy_hash": ph,
            "name": cps[ph]["name"],
            "kind": cps[ph]["kind"],
            "elo": ratings[ph]["elo"] if ph in ratings else None,
        }
        for ph in anchor_hashes
        if ph in ratings or any(m["policy_b_hash"] == ph or m["policy_a_hash"] == ph for m in all_matches)
    ]
    anchors_meta.sort(key=lambda a: -(a["elo"] if a["elo"] is not None else -1e9))

    per_policy_anchor: dict[str, dict[str, dict[str, Any]]] = {}
    per_policy_totals: dict[str, dict[str, Any]] = {}

    def _add_side(
        p_hash: str,
        opp_hash: str,
        games: int,
        pts: float,
        gf: int,
        ga: int,
        ko_f: int | None,
        op_f: int | None,
        ko_a: int | None,
        op_a: int | None,
    ) -> None:
        tot = per_policy_totals.setdefault(
            p_hash,
            {"games": 0, "points": 0.0, "goals_for": 0, "goals_against": 0},
        )
        tot["games"] += games
        tot["points"] += pts
        tot["goals_for"] += gf
        tot["goals_against"] += ga

        if opp_hash in anchor_hashes:
            cell = per_policy_anchor.setdefault(p_hash, {}).setdefault(
                opp_hash,
                {
                    "games": 0,
                    "points": 0.0,
                    "goals_for": 0,
                    "goals_against": 0,
                    "ko_for": 0,
                    "open_for": 0,
                    "ko_against": 0,
                    "open_against": 0,
                    "has_ko_split": False,
                },
            )
            cell["games"] += games
            cell["points"] += pts
            cell["goals_for"] += gf
            cell["goals_against"] += ga
            if ko_f is not None or op_f is not None:
                cell["has_ko_split"] = True
                cell["ko_for"] += int(ko_f or 0)
                cell["open_for"] += int(op_f or 0)
                cell["ko_against"] += int(ko_a or 0)
                cell["open_against"] += int(op_a or 0)

    for m in all_matches:
        g = int(m["games"])
        _add_side(
            m["policy_a_hash"],
            m["policy_b_hash"],
            g,
            float(m["a_points"]),
            int(m["a_goals"]),
            int(m["b_goals"]),
            m.get("a_ko_goals"),
            m.get("a_open_goals"),
            m.get("b_ko_goals"),
            m.get("b_open_goals"),
        )
        _add_side(
            m["policy_b_hash"],
            m["policy_a_hash"],
            g,
            float(m["b_points"]),
            int(m["b_goals"]),
            int(m["a_goals"]),
            m.get("b_ko_goals"),
            m.get("b_open_goals"),
            m.get("a_ko_goals"),
            m.get("a_open_goals"),
        )

    leaderboard: list[dict[str, Any]] = []
    for ph in set(ratings.keys()) | set(per_policy_totals.keys()):
        c = cps.get(ph, {"name": ph[:12], "kind": "checkpoint", "step": 0, "run_id": None})
        is_anchor = ph in anchor_hashes
        if filter_hashes and (not is_anchor) and (ph not in filter_hashes):
            continue
        rinfo = ratings.get(ph, {})
        tinfo = per_policy_totals.get(ph, {"games": 0, "points": 0.0, "goals_for": 0, "goals_against": 0})
        awrs: dict[str, Any] = {}
        wr_values: list[float] = []
        for a_hash, cell in per_policy_anchor.get(ph, {}).items():
            wr = cell["points"] / cell["games"] if cell["games"] > 0 else None
            if wr is not None:
                wr_values.append(wr)
            awrs[a_hash] = {
                "anchor_name": cps.get(a_hash, {}).get("name", a_hash[:12]),
                "winrate": wr,
                "games": cell["games"],
                "goals_for": cell["goals_for"],
                "goals_against": cell["goals_against"],
                "ko_for": cell["ko_for"] if cell["has_ko_split"] else None,
                "open_for": cell["open_for"] if cell["has_ko_split"] else None,
                "ko_against": cell["ko_against"] if cell["has_ko_split"] else None,
                "open_against": cell["open_against"] if cell["has_ko_split"] else None,
            }
        leaderboard.append(
            {
                "policy_hash": ph,
                "name": c["name"],
                "run_id": c.get("run_id"),
                "step": int(c.get("step", 0) or 0),
                "kind": c.get("kind", "checkpoint"),
                "is_anchor": is_anchor,
                "elo": rinfo.get("elo"),
                "lower_95": rinfo.get("lower_95"),
                "upper_95": rinfo.get("upper_95"),
                "standard_error": rinfo.get("standard_error"),
                "games": tinfo["games"],
                "goals_for": tinfo["goals_for"],
                "goals_against": tinfo["goals_against"],
                "mean_anchor_winrate": (sum(wr_values) / len(wr_values)) if wr_values else None,
                "worst_anchor_winrate": min(wr_values) if wr_values else None,
                "anchor_winrates": awrs,
            }
        )
    leaderboard.sort(key=lambda x: -(x["elo"] if x["elo"] is not None else -1e9))

    h2h_list: list[dict[str, Any]] = []
    for m in all_matches:
        is_h2h = m["eval_kind"] == "h2h" or (
            m["policy_a_hash"] not in anchor_hashes and m["policy_b_hash"] not in anchor_hashes
        )
        if not is_h2h:
            continue
        if filter_hashes and (
            m["policy_a_hash"] not in filter_hashes and m["policy_b_hash"] not in filter_hashes
        ):
            continue
        g = int(m["games"])
        wr = float(m["a_points"]) / g if g > 0 else 0.5
        se, ci95 = compute_winrate_ci(wr, g)
        h2h_list.append(
            {
                "id": m["id"],
                "policy_a_hash": m["policy_a_hash"],
                "policy_b_hash": m["policy_b_hash"],
                "a": cps.get(m["policy_a_hash"], {}).get("name", m["policy_a_hash"][:12]),
                "b": cps.get(m["policy_b_hash"], {}).get("name", m["policy_b_hash"][:12]),
                "a_run_id": cps.get(m["policy_a_hash"], {}).get("run_id"),
                "b_run_id": cps.get(m["policy_b_hash"], {}).get("run_id"),
                "mode": m["mode"],
                "ruleset": m["ruleset"],
                "games": g,
                "a_points": float(m["a_points"]),
                "b_points": float(m["b_points"]),
                "a_winrate": wr,
                "se": se,
                "ci95": ci95,
                "elo_diff_a_minus_b": compute_elo_delta(wr, g),
                "a_goals": int(m["a_goals"]),
                "b_goals": int(m["b_goals"]),
                "a_ko_goals": m.get("a_ko_goals"),
                "a_open_goals": m.get("a_open_goals"),
                "b_ko_goals": m.get("b_ko_goals"),
                "b_open_goals": m.get("b_open_goals"),
                "created_at": m["created_at"],
            }
        )

    seen_probe_keys: set[tuple[str, bool | None, str]] = set()
    diag_probes_out: list[dict[str, Any]] = []
    for d in diag_rows:
        if filter_hashes and d["policy_hash"] not in filter_hashes:
            continue
        det_val = None if d["deterministic"] is None else bool(d["deterministic"])
        pkey = (str(d["policy_hash"]), det_val, str(d["opponent"]))
        if pkey in seen_probe_keys:
            continue
        seen_probe_keys.add(pkey)
        diag_probes_out.append(
            {
                **d,
                "deterministic": det_val,
                "checkpoint_name": cps.get(d["policy_hash"], {}).get("name", d["policy_hash"][:12]),
                "step": int(cps.get(d["policy_hash"], {}).get("step", 0) or 0),
            }
        )

    grouped_diag: dict[tuple[str, bool | None], list[dict[str, Any]]] = {}
    for p in diag_probes_out:
        grouped_diag.setdefault((p["policy_hash"], p["deterministic"]), []).append(p)

    diag_summaries: list[dict[str, Any]] = []
    for (ph, det), items in grouped_diag.items():
        def _avg(k: str) -> float | None:
            vals = [float(x[k]) for x in items if isinstance(x.get(k), (int, float))]
            return sum(vals) / len(vals) if vals else None

        def _tot(k: str) -> int | None:
            vals = [int(x[k]) for x in items if isinstance(x.get(k), (int, float))]
            return sum(vals) if vals else None

        sim_items = [x for x in items if isinstance(x.get("action_exact8_pct"), (int, float))]
        closest = (
            max(sim_items, key=lambda x: (float(x["action_exact8_pct"]), float(x.get("action_l1_sim_pct") or 0.0)))
            if sim_items
            else None
        )
        c = cps.get(ph, {"name": ph[:12], "step": 0, "run_id": None})
        diag_summaries.append(
            {
                "policy_hash": ph,
                "checkpoint_name": c["name"],
                "run_id": c.get("run_id"),
                "step": int(c.get("step", 0) or 0),
                "deterministic": det,
                "probe_count": len(items),
                "mean_speed": _avg("mean_speed"),
                "sup_pct": _avg("sup_pct"),
                "bst_pct": _avg("bst_pct"),
                "air_pct": _avg("air_pct"),
                "high_air_pct": _avg("high_air_pct"),
                "aerial_touches_z250": _tot("aerial_touches_z250"),
                "mean_touch_dv": _avg("mean_touch_dv"),
                "closest_bot": (
                    str(closest["opponent"]).replace("external_", "") if closest is not None else None
                ),
                "closest_exact8_pct": (
                    float(closest["action_exact8_pct"]) if closest is not None else None
                ),
                "closest_l1_sim_pct": (
                    float(closest["action_l1_sim_pct"])
                    if (closest is not None and isinstance(closest.get("action_l1_sim_pct"), (int, float)))
                    else None
                ),
                "goals_for": _tot("goals_for"),
                "goals_against": _tot("goals_against"),
            }
        )
    diag_summaries.sort(key=lambda d: (d["step"], d["checkpoint_name"]), reverse=True)

    return {
        "synced_at": utc_now_iso(),
        "mode": mode,
        "modes": modes,
        "suite_id": suite_id or "",
        "suites": suites,
        "elo_anchor": anchor_pref,
        "elo_anchor_rating": anchor_elo,
        "anchors": anchors_meta,
        "leaderboard": leaderboard,
        "h2h": h2h_list,
        "diag_summaries": diag_summaries,
        "diag_probes": diag_probes_out,
    }


# --- Alerts CRUD ---
def list_alert_rules_data(db: TelemetryDB) -> dict[str, Any]:
    with db.read_conn() as conn:
        rows = [
            dict(r)
            for r in conn.execute("SELECT * FROM alert_rules ORDER BY id DESC").fetchall()
        ]
    for r in rows:
        r["enabled"] = bool(r["enabled"])
    return {"rules": rows}


def create_alert_rule_data(db: TelemetryDB, payload: dict[str, Any]) -> dict[str, Any]:
    name = str(payload.get("name") or "").strip()
    cond = str(payload.get("condition_type") or "gt").strip()
    metric_key = str(payload.get("metric_key") or ("run/status" if cond == "state_change" else "")).strip()
    scope_type = str(payload.get("scope_type") or "all").strip()
    if not name or not metric_key:
        raise HTTPException(status_code=422, detail="name and metric_key are required")
    if cond not in VALID_CONDITIONS:
        raise HTTPException(status_code=422, detail=f"Invalid condition_type: {cond}")
    if scope_type not in VALID_SCOPES:
        raise HTTPException(status_code=422, detail=f"Invalid scope_type: {scope_type}")
    threshold = float(payload.get("threshold", 0.0))
    now = utc_now_iso()

    def _num(key: str, default: float) -> float:
        v = payload.get(key)
        return float(v) if v is not None else default

    with db.write_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO alert_rules (
                name, enabled, scope_type, scope_value, metric_key,
                condition_type, threshold, window_seconds, min_elapsed_seconds,
                min_steps, consecutive_hits, cooldown_seconds, webhook_url,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name,
                1 if payload.get("enabled", True) else 0,
                scope_type,
                str(payload.get("scope_value") or "").strip(),
                metric_key,
                cond,
                threshold,
                max(10.0, _num("window_seconds", 300.0)),
                max(0.0, _num("min_elapsed_seconds", 0.0 if cond == "state_change" else 60.0)),
                max(0.0, _num("min_steps", 0.0)),
                max(1, int(_num("consecutive_hits", 1.0))),
                max(0.0, _num("cooldown_seconds", 0.0 if cond == "state_change" else 300.0)),
                str(payload.get("webhook_url") or "").strip(),
                now,
                now,
            ),
        )
        rid = int(cur.lastrowid)
        row = dict(conn.execute("SELECT * FROM alert_rules WHERE id = ?", (rid,)).fetchone())
    row["enabled"] = bool(row["enabled"])
    return row


def update_alert_rule_data(db: TelemetryDB, rule_id: int, payload: dict[str, Any]) -> dict[str, Any]:
    with db.write_conn() as conn:
        existing = conn.execute("SELECT * FROM alert_rules WHERE id = ?", (rule_id,)).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Alert rule not found")
        e = dict(existing)
        cond = str(payload.get("condition_type", e["condition_type"])).strip()
        scope_type = str(payload.get("scope_type", e["scope_type"])).strip()
        if cond not in VALID_CONDITIONS:
            raise HTTPException(status_code=422, detail=f"Invalid condition_type: {cond}")
        if scope_type not in VALID_SCOPES:
            raise HTTPException(status_code=422, detail=f"Invalid scope_type: {scope_type}")
        now = utc_now_iso()
        conn.execute(
            """
            UPDATE alert_rules SET
                name = ?, enabled = ?, scope_type = ?, scope_value = ?,
                metric_key = ?, condition_type = ?, threshold = ?,
                window_seconds = ?, min_elapsed_seconds = ?, min_steps = ?,
                consecutive_hits = ?, cooldown_seconds = ?, webhook_url = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                str(payload.get("name", e["name"])).strip() or e["name"],
                1 if payload.get("enabled", bool(e["enabled"])) else 0,
                scope_type,
                str(payload.get("scope_value", e["scope_value"])).strip(),
                str(payload.get("metric_key", e["metric_key"])).strip() or e["metric_key"],
                cond,
                float(payload["threshold"]) if payload.get("threshold") is not None else float(e["threshold"]),
                max(10.0, float(payload["window_seconds"]) if payload.get("window_seconds") is not None else float(e["window_seconds"])),
                max(0.0, float(payload["min_elapsed_seconds"]) if payload.get("min_elapsed_seconds") is not None else float(e["min_elapsed_seconds"])),
                max(0.0, float(payload["min_steps"]) if payload.get("min_steps") is not None else float(e["min_steps"])),
                max(1, int(payload["consecutive_hits"]) if payload.get("consecutive_hits") is not None else int(e["consecutive_hits"])),
                max(0.0, float(payload["cooldown_seconds"]) if payload.get("cooldown_seconds") is not None else float(e["cooldown_seconds"])),
                str(payload.get("webhook_url", e["webhook_url"])).strip(),
                now,
                rule_id,
            ),
        )
        row = dict(conn.execute("SELECT * FROM alert_rules WHERE id = ?", (rule_id,)).fetchone())
    row["enabled"] = bool(row["enabled"])
    return row


def delete_alert_rule_data(db: TelemetryDB, rule_id: int) -> dict[str, Any]:
    with db.write_conn() as conn:
        conn.execute("DELETE FROM alert_rules WHERE id = ?", (rule_id,))
    return {"ok": True, "deleted_rule_id": rule_id}


def list_alert_events_data(
    db: TelemetryDB,
    *,
    unacknowledged_only: bool = False,
    run_id: str | None = None,
    rule_id: int | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    clauses = []
    params: list[Any] = []
    if unacknowledged_only:
        clauses.append("ae.acknowledged = 0")
    if run_id:
        clauses.append("ae.run_id = ?")
        params.append(run_id)
    if rule_id is not None:
        clauses.append("ae.rule_id = ?")
        params.append(int(rule_id))
    if since:
        clauses.append("ae.triggered_at >= ?")
        params.append(since)
    if until:
        clauses.append("ae.triggered_at <= ?")
        params.append(until)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    safe_limit = max(1, min(500, int(limit)))
    safe_offset = max(0, int(offset))

    with db.read_conn() as conn:
        meta = conn.execute(
            f"""
            SELECT COUNT(*) AS c, MIN(ae.triggered_at) AS min_t, MAX(ae.triggered_at) AS max_t
            FROM alert_events ae
            {where_sql}
            """,
            params,
        ).fetchone()
        total_matching = int(meta["c"] or 0) if meta else 0
        time_range = (
            [meta["min_t"], meta["max_t"]]
            if (meta and meta["min_t"] is not None and meta["max_t"] is not None)
            else None
        )
        rows = conn.execute(
            f"""
            SELECT ae.*, ar.name AS rule_name, ar.condition_type, ar.threshold,
                   r.display_name AS run_display_name
            FROM alert_events ae
            JOIN alert_rules ar ON ar.id = ae.rule_id
            LEFT JOIN runs r ON r.run_id = ae.run_id
            {where_sql}
            ORDER BY ae.id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, safe_limit, safe_offset],
        ).fetchall()
        unread = int(
            conn.execute("SELECT COUNT(*) AS c FROM alert_events WHERE acknowledged = 0").fetchone()["c"]
        )

    events = []
    for r in rows:
        d = dict(r)
        d["acknowledged"] = bool(d["acknowledged"])
        events.append(d)
    return {
        "unread_count": unread,
        "total_count": total_matching,
        "time_range": time_range,
        "events": events,
    }


def ack_alert_event_data(db: TelemetryDB, event_id: int) -> dict[str, Any]:
    with db.write_conn() as conn:
        conn.execute("UPDATE alert_events SET acknowledged = 1 WHERE id = ?", (event_id,))
    return {"ok": True, "event_id": event_id}


def ack_all_alerts_data(db: TelemetryDB) -> dict[str, Any]:
    with db.write_conn() as conn:
        conn.execute("UPDATE alert_events SET acknowledged = 1 WHERE acknowledged = 0")
    return {"ok": True}


# --- Cross-Device Provisioning & Topic Message Board ---
_TOPIC_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_topic(raw: str) -> str:
    topic = _TOPIC_WHITESPACE_RE.sub("-", str(raw or "").strip())
    if not topic:
        raise HTTPException(status_code=422, detail="topic must be a non-empty string")
    if topic == "*":
        raise HTTPException(status_code=422, detail="'*' is reserved for the UI all-topics view")
    if len(topic) > 120:
        raise HTTPException(status_code=422, detail="topic must be <= 120 characters")
    return topic


def _normalize_device_name(raw: str) -> str:
    name = str(raw or "").strip()
    if not name:
        raise HTTPException(status_code=422, detail="device_name is required")
    if len(name) > 64:
        raise HTTPException(status_code=422, detail="device_name must be <= 64 characters")
    return name


def list_device_keys_data(db: TelemetryDB, *, include_revoked: bool = True) -> dict[str, Any]:
    where = "" if include_revoked else "WHERE revoked_at IS NULL"
    with db.read_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT device_id, device_name, key_prefix, created_at, last_used_at, revoked_at
            FROM device_keys
            {where}
            ORDER BY CASE WHEN revoked_at IS NULL THEN 0 ELSE 1 END, created_at DESC
            """
        ).fetchall()
    devices = []
    for r in rows:
        d = dict(r)
        d["status"] = "revoked" if d["revoked_at"] else "active"
        devices.append(d)
    return {
        "synced_at": utc_now_iso(),
        "active_count": sum(1 for d in devices if d["status"] == "active"),
        "devices": devices,
    }


def provision_device_key_data(db: TelemetryDB, device_name: str) -> dict[str, Any]:
    clean_name = _normalize_device_name(device_name)
    device_id = f"dev_{secrets.token_hex(6)}"
    raw_key = f"{DEVICE_KEY_PREFIX}{secrets.token_urlsafe(32)}"
    key_prefix = raw_key[:14]
    key_hash = hash_device_key(raw_key)
    now = utc_now_iso()
    with db.write_conn() as conn:
        conn.execute(
            """
            INSERT INTO device_keys (
                device_id, device_name, key_prefix, key_hash, created_at, last_used_at, revoked_at
            ) VALUES (?, ?, ?, ?, ?, NULL, NULL)
            """,
            (device_id, clean_name, key_prefix, key_hash, now),
        )
    return {
        "ok": True,
        "api_key": raw_key,
        "device": {
            "device_id": device_id,
            "device_name": clean_name,
            "key_prefix": key_prefix,
            "created_at": now,
            "last_used_at": None,
            "revoked_at": None,
            "status": "active",
        },
    }


def revoke_device_key_data(db: TelemetryDB, device_id: str) -> dict[str, Any]:
    did = str(device_id or "").strip()
    if not did:
        raise HTTPException(status_code=422, detail="device_id is required")
    now = utc_now_iso()
    with db.write_conn() as conn:
        existing = conn.execute(
            "SELECT device_id, device_name, revoked_at FROM device_keys WHERE device_id = ? LIMIT 1",
            (did,),
        ).fetchone()
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Unknown device_id: {did}")
        rev_at = existing["revoked_at"] or now
        if existing["revoked_at"] is None:
            conn.execute(
                "UPDATE device_keys SET revoked_at = ? WHERE device_id = ?",
                (rev_at, did),
            )
    return {
        "ok": True,
        "device_id": did,
        "device_name": existing["device_name"],
        "revoked_at": rev_at,
    }


def list_board_topics_data(
    db: TelemetryDB,
    *,
    search: str | None = None,
    limit: int = 25,
    offset: int = 0,
) -> dict[str, Any]:
    safe_limit = max(1, min(100, int(limit)))
    safe_offset = max(0, int(offset))
    q = str(search or "").strip().lower()

    with db.read_conn() as conn:
        rows = conn.execute(
            """
            SELECT topic,
                   COUNT(*) AS message_count,
                   MAX(seq) AS latest_seq,
                   MAX(created_at) AS latest_at
            FROM board_messages
            GROUP BY topic
            ORDER BY latest_at DESC, topic ASC
            """
        ).fetchall()
        part_rows = conn.execute(
            """
            SELECT DISTINCT topic, device_name
            FROM board_messages
            ORDER BY topic ASC, device_name ASC
            """
        ).fetchall()

    participants_by_topic: dict[str, list[str]] = {}
    for pr in part_rows:
        participants_by_topic.setdefault(str(pr["topic"]), []).append(str(pr["device_name"]))

    all_topics: list[dict[str, Any]] = []
    for r in rows:
        tname = str(r["topic"])
        if q and q not in tname.lower():
            continue
        all_topics.append(
            {
                "topic": tname,
                "message_count": int(r["message_count"] or 0),
                "latest_seq": int(r["latest_seq"] or 0),
                "latest_at": r["latest_at"],
                "participants": participants_by_topic.get(tname, []),
            }
        )

    total = len(all_topics)
    page = all_topics[safe_offset : safe_offset + safe_limit]
    has_more = (safe_offset + len(page)) < total
    return {
        "synced_at": utc_now_iso(),
        "container": {
            "total_count": total,
            "returned_count": len(page),
            "offset": safe_offset,
            "limit": safe_limit,
            "has_more": has_more,
            "next_offset": (safe_offset + len(page)) if has_more else None,
        },
        "topics": page,
    }


def post_board_message_data(
    db: TelemetryDB,
    *,
    topic: str,
    message: str,
    device_id: str,
    device_name: str,
    reply_to_id: int | None = None,
    metadata: dict[str, Any] | None = None,
    on_message: Any | None = None,
) -> dict[str, Any]:
    clean_topic = _normalize_topic(topic)
    body = str(message or "").strip()
    if not body:
        raise HTTPException(status_code=422, detail="message must be a non-empty string")
    if len(body) > 16_000:
        raise HTTPException(status_code=422, detail="message must be <= 16000 characters")
    if metadata is not None and not isinstance(metadata, dict):
        raise HTTPException(status_code=422, detail="metadata must be a JSON object")
    meta_dict = metadata if isinstance(metadata, dict) else {}
    meta_json = json.dumps(meta_dict, ensure_ascii=False, separators=(",", ":"))
    if len(meta_json) > 8_000:
        raise HTTPException(status_code=422, detail="metadata must be <= 8000 bytes")

    reply_id = int(reply_to_id) if reply_to_id is not None else None
    now = utc_now_iso()
    parent_preview: dict[str, Any] | None = None

    with db.write_conn() as conn:
        if reply_id is not None:
            parent_row = conn.execute(
                """
                SELECT id, seq, topic, device_name, message, created_at
                FROM board_messages
                WHERE id = ? AND topic = ?
                LIMIT 1
                """,
                (reply_id, clean_topic),
            ).fetchone()
            if parent_row is None:
                raise HTTPException(
                    status_code=422,
                    detail=f"reply_to_id {reply_id} not found in topic '{clean_topic}'",
                )
            parent_preview = {
                "id": int(parent_row["id"]),
                "seq": int(parent_row["seq"]),
                "topic": str(parent_row["topic"]),
                "device_name": str(parent_row["device_name"]),
                "message": str(parent_row["message"]),
                "created_at": str(parent_row["created_at"]),
            }
        row_seq = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) AS mx FROM board_messages WHERE topic = ?",
            (clean_topic,),
        ).fetchone()
        next_seq = int(row_seq["mx"] or 0) + 1
        cur = conn.execute(
            """
            INSERT INTO board_messages (
                topic, seq, device_id, device_name, message, reply_to_id, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (clean_topic, next_seq, device_id, device_name, body, reply_id, meta_json, now),
        )
        msg_id = int(cur.lastrowid)

    msg_out: dict[str, Any] = {
        "id": msg_id,
        "topic": clean_topic,
        "seq": next_seq,
        "device_id": device_id,
        "device_name": device_name,
        "message": body,
        "created_at": now,
    }
    if reply_id is not None:
        msg_out["reply_to_id"] = reply_id
    if meta_dict:
        msg_out["metadata"] = meta_dict

    if on_message is not None:
        bus_event = dict(msg_out)
        if parent_preview is not None:
            bus_event["reply_to"] = parent_preview
        try:
            on_message(bus_event)
        except Exception:
            pass

    return {"ok": True, "message": msg_out}


def read_board_messages_data(
    db: TelemetryDB,
    *,
    topic: str,
    after_seq: int | None = None,
    before_seq: int | None = None,
    cursor: int | None = None,
    offset: int = 0,
    limit: int = 20,
    order: str | None = None,
    include_reply_preview: bool = False,
) -> dict[str, Any]:
    clean_topic = _normalize_topic(topic)
    safe_limit = max(1, min(100, int(limit)))
    safe_offset = max(0, int(offset))

    eff_order = str(order or "").strip().lower()
    if eff_order not in {"asc", "desc"}:
        eff_order = "asc" if after_seq is not None else "desc"

    eff_after = int(after_seq) if after_seq is not None else None
    eff_before = int(before_seq) if before_seq is not None else None
    if cursor is not None:
        c_val = int(cursor)
        if eff_order == "asc" and eff_after is None:
            eff_after = c_val
        elif eff_order == "desc" and eff_before is None:
            eff_before = c_val

    clauses = ["m.topic = ?"]
    params: list[Any] = [clean_topic]
    if eff_after is not None:
        clauses.append("m.seq > ?")
        params.append(eff_after)
    if eff_before is not None:
        clauses.append("m.seq < ?")
        params.append(eff_before)
    where_sql = "WHERE " + " AND ".join(clauses)
    order_sql = "ASC" if eff_order == "asc" else "DESC"

    with db.read_conn() as conn:
        topic_stats = conn.execute(
            "SELECT COUNT(*) AS c, MIN(seq) AS mn, MAX(seq) AS mx FROM board_messages WHERE topic = ?",
            (clean_topic,),
        ).fetchone()
        filt_stats = conn.execute(
            f"SELECT COUNT(*) AS c FROM board_messages m {where_sql}",
            params,
        ).fetchone()
        if include_reply_preview:
            rows = conn.execute(
                f"""
                SELECT m.id, m.topic, m.seq, m.device_id, m.device_name, m.message,
                       m.reply_to_id, m.metadata_json, m.created_at,
                       p.seq AS parent_seq, p.topic AS parent_topic,
                       p.device_name AS parent_device_name, p.message AS parent_message,
                       p.created_at AS parent_created_at
                FROM board_messages m
                LEFT JOIN board_messages p ON p.id = m.reply_to_id
                {where_sql}
                ORDER BY m.seq {order_sql}
                LIMIT ? OFFSET ?
                """,
                [*params, safe_limit, safe_offset],
            ).fetchall()
        else:
            rows = conn.execute(
                f"""
                SELECT m.id, m.topic, m.seq, m.device_id, m.device_name, m.message,
                       m.reply_to_id, m.metadata_json, m.created_at
                FROM board_messages m
                {where_sql}
                ORDER BY m.seq {order_sql}
                LIMIT ? OFFSET ?
                """,
                [*params, safe_limit, safe_offset],
            ).fetchall()

    total_topic = int(topic_stats["c"] or 0) if topic_stats else 0
    topic_min_seq = int(topic_stats["mn"]) if (topic_stats and topic_stats["mn"] is not None) else None
    topic_max_seq = int(topic_stats["mx"]) if (topic_stats and topic_stats["mx"] is not None) else None
    total_filtered = int(filt_stats["c"] or 0) if filt_stats else 0

    messages: list[dict[str, Any]] = []
    for r in rows:
        item: dict[str, Any] = {
            "id": int(r["id"]),
            "topic": str(r["topic"]),
            "seq": int(r["seq"]),
            "device_id": str(r["device_id"]),
            "device_name": str(r["device_name"]),
            "message": str(r["message"]),
            "created_at": str(r["created_at"]),
        }
        if r["reply_to_id"] is not None:
            item["reply_to_id"] = int(r["reply_to_id"])
            if include_reply_preview and r["parent_seq"] is not None:
                item["reply_to"] = {
                    "id": int(r["reply_to_id"]),
                    "seq": int(r["parent_seq"]),
                    "topic": str(r["parent_topic"]),
                    "device_name": str(r["parent_device_name"]),
                    "message": str(r["parent_message"]),
                    "created_at": str(r["parent_created_at"]),
                }
        if r["metadata_json"] and r["metadata_json"] != "{}":
            try:
                parsed_m = json.loads(r["metadata_json"])
                if isinstance(parsed_m, dict) and parsed_m:
                    item["metadata"] = parsed_m
            except json.JSONDecodeError:
                pass
        messages.append(item)

    seqs = [m["seq"] for m in messages]
    min_seq = min(seqs) if seqs else None
    max_seq = max(seqs) if seqs else None
    has_more = (safe_offset + len(messages)) < total_filtered
    next_cursor: int | None = None
    if has_more and messages:
        next_cursor = messages[-1]["seq"]

    return {
        "synced_at": utc_now_iso(),
        "topic": clean_topic,
        "container": {
            "topic": clean_topic,
            "total_count": total_topic,
            "filtered_count": total_filtered,
            "returned_count": len(messages),
            "offset": safe_offset,
            "limit": safe_limit,
            "order": eff_order,
            "min_seq": min_seq,
            "max_seq": max_seq,
            "topic_min_seq": topic_min_seq,
            "topic_max_seq": topic_max_seq,
            "has_more": has_more,
            "next_cursor": next_cursor,
        },
        "messages": messages,
    }


def read_all_board_messages_data(
    db: TelemetryDB,
    *,
    after_id: int | None = None,
    before_id: int | None = None,
    limit: int = 25,
    order: str | None = None,
) -> dict[str, Any]:
    """Web UI-only unified firehose across all topics ('#*') with parent reply previews attached."""
    safe_limit = max(1, min(100, int(limit)))
    eff_order = str(order or "").strip().lower()
    if eff_order not in {"asc", "desc"}:
        eff_order = "asc" if after_id is not None else "desc"

    clauses: list[str] = []
    params: list[Any] = []
    if after_id is not None:
        clauses.append("m.id > ?")
        params.append(int(after_id))
    if before_id is not None:
        clauses.append("m.id < ?")
        params.append(int(before_id))
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    order_sql = "ASC" if eff_order == "asc" else "DESC"

    with db.read_conn() as conn:
        all_stats = conn.execute(
            "SELECT COUNT(*) AS c, MIN(id) AS mn, MAX(id) AS mx FROM board_messages"
        ).fetchone()
        filt_stats = conn.execute(
            f"SELECT COUNT(*) AS c FROM board_messages m {where_sql}",
            params,
        ).fetchone()
        rows = conn.execute(
            f"""
            SELECT m.id, m.topic, m.seq, m.device_id, m.device_name, m.message,
                   m.reply_to_id, m.metadata_json, m.created_at,
                   p.seq AS parent_seq, p.topic AS parent_topic,
                   p.device_name AS parent_device_name, p.message AS parent_message,
                   p.created_at AS parent_created_at
            FROM board_messages m
            LEFT JOIN board_messages p ON p.id = m.reply_to_id
            {where_sql}
            ORDER BY m.id {order_sql}
            LIMIT ?
            """,
            [*params, safe_limit],
        ).fetchall()

    total_all = int(all_stats["c"] or 0) if all_stats else 0
    topic_min_id = int(all_stats["mn"]) if (all_stats and all_stats["mn"] is not None) else None
    topic_max_id = int(all_stats["mx"]) if (all_stats and all_stats["mx"] is not None) else None
    total_filtered = int(filt_stats["c"] or 0) if filt_stats else 0

    messages: list[dict[str, Any]] = []
    for r in rows:
        item: dict[str, Any] = {
            "id": int(r["id"]),
            "topic": str(r["topic"]),
            "seq": int(r["seq"]),
            "device_id": str(r["device_id"]),
            "device_name": str(r["device_name"]),
            "message": str(r["message"]),
            "created_at": str(r["created_at"]),
        }
        if r["reply_to_id"] is not None:
            item["reply_to_id"] = int(r["reply_to_id"])
            if r["parent_seq"] is not None:
                item["reply_to"] = {
                    "id": int(r["reply_to_id"]),
                    "seq": int(r["parent_seq"]),
                    "topic": str(r["parent_topic"]),
                    "device_name": str(r["parent_device_name"]),
                    "message": str(r["parent_message"]),
                    "created_at": str(r["parent_created_at"]),
                }
        if r["metadata_json"] and r["metadata_json"] != "{}":
            try:
                parsed_m = json.loads(r["metadata_json"])
                if isinstance(parsed_m, dict) and parsed_m:
                    item["metadata"] = parsed_m
            except json.JSONDecodeError:
                pass
        messages.append(item)

    ids = [m["id"] for m in messages]
    has_more = len(messages) < total_filtered
    next_cursor = messages[-1]["id"] if (has_more and messages) else None

    return {
        "synced_at": utc_now_iso(),
        "topic": "*",
        "container": {
            "topic": "*",
            "total_count": total_all,
            "filtered_count": total_filtered,
            "returned_count": len(messages),
            "offset": 0,
            "limit": safe_limit,
            "order": eff_order,
            "min_seq": min(ids) if ids else None,
            "max_seq": max(ids) if ids else None,
            "topic_min_seq": topic_min_id,
            "topic_max_seq": topic_max_id,
            "has_more": has_more,
            "next_cursor": next_cursor,
        },
        "messages": messages,
    }
