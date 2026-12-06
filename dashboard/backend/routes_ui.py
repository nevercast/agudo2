"""UI read/CRUD API routes for Agudo Telemetry Dashboard v2."""
from __future__ import annotations

import json
import os
import statistics
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse

from dashboard.backend.alerts import VALID_CONDITIONS, VALID_SCOPES, send_webhook_sync
from dashboard.backend.auth import (
    check_ui_passphrase,
    clear_session_cookie,
    is_ui_authenticated,
    set_session_cookie,
    verify_ui_request,
)
from dashboard.backend.config import ServerConfig
from dashboard.backend.db import TelemetryDB, utc_now_iso
from dashboard.backend.elo import (
    DEFAULT_ELO_ANCHOR_NAME,
    compute_elo_delta,
    compute_winrate_ci,
    fit_regularized_bt_elo,
    get_anchor_elo_for_mode,
)


def _parse_iso_ts(iso: str | None) -> float:
    if not iso:
        return 0.0
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _downsample_indices(n: int, max_points: int) -> list[int]:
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


def _downsample(rows: list[dict[str, Any]], max_points: int) -> list[dict[str, Any]]:
    if max_points <= 0 or len(rows) <= max_points:
        return rows
    return [rows[i] for i in _downsample_indices(len(rows), max_points)]


def _flatten_config(cfg: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in cfg.items():
        path = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_config(v, path))
        else:
            out[path] = v
    return out


def _compute_config_diff(configs_by_run: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    run_ids = list(configs_by_run.keys())
    if len(run_ids) < 2:
        return []
    flat = {rid: _flatten_config(cfg) for rid, cfg in configs_by_run.items()}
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


def _compute_run_status(row: dict[str, Any], stale_seconds: int) -> tuple[str, float | None]:
    raw_status = str(row.get("status") or "running")
    hb_ts = _parse_iso_ts(row.get("last_heartbeat_at"))
    age_s = max(0.0, datetime.now(timezone.utc).timestamp() - hb_ts) if hb_ts > 0 else None
    if raw_status == "running" and age_s is not None and age_s > stale_seconds:
        return "stale", age_s
    return raw_status, age_s


def _compute_run_summary_from_rows(
    run: dict[str, Any],
    rows: list[dict[str, Any]],
    stale_seconds: int,
    *,
    total_count: int | None = None,
    extra_sparse_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    eff_status, hb_age = _compute_run_status(run, stale_seconds)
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

    # Compute progress and ETA honoring BOTH max_wall_seconds and total_timesteps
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
    plast_keys = (
        "plasticity/actor_dormant_frac",
        "plasticity/actor_effective_rank",
        "plasticity/critic_dormant_frac",
        "plasticity/critic_effective_rank",
    )
    for row in reversed(sparse_scan):
        for k in plast_keys:
            if k not in plasticity and isinstance(row.get(k), (int, float)):
                plasticity[k] = float(row[k])
        if len(plasticity) == len(plast_keys):
            break

    hardware: dict[str, float] = {}
    hw_keys = (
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
    for row in reversed(sparse_scan):
        for k in hw_keys:
            if k not in hardware and isinstance(row.get(k), (int, float)):
                hardware[k] = float(row[k])
        if len(hardware) == len(hw_keys):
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


def build_ui_router(db: TelemetryDB, cfg: ServerConfig) -> APIRouter:
    router = APIRouter(prefix="/api/v1", tags=["ui"])

    def _ui_auth(request: Request) -> None:
        verify_ui_request(request, cfg)

    # --- Auth ---
    @router.get("/auth/status")
    def auth_status(request: Request) -> dict[str, Any]:
        return {
            "ui_auth_enabled": cfg.ui_auth_enabled,
            "ingest_auth_enabled": cfg.ingest_auth_enabled,
            "authenticated": is_ui_authenticated(request, cfg),
        }

    @router.post("/auth/login")
    def auth_login(payload: dict[str, Any], request: Request, response: Response) -> dict[str, Any]:
        passphrase = str(payload.get("passphrase") or "")
        if not check_ui_passphrase(passphrase, cfg):
            raise HTTPException(status_code=401, detail="Invalid passphrase")
        is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
        set_session_cookie(response, cfg, secure=is_https)
        return {"ok": True, "authenticated": True}

    @router.post("/auth/logout")
    def auth_logout(response: Response) -> dict[str, Any]:
        clear_session_cookie(response)
        return {"ok": True}

    # --- Health ---
    @router.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "app": "Agudo",
            "version": "2.0",
            "counts": db.table_counts(),
        }

    # --- Runs ---
    @router.get("/runs", dependencies=[Depends(_ui_auth)])
    def list_runs(
        include_scratch: bool = Query(default=False),
        include_archived: bool = Query(default=False),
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
                SELECT r.*,
                       (SELECT COUNT(*) FROM checkpoints c WHERE c.run_id = r.run_id) AS checkpoint_count,
                       (SELECT COUNT(*) FROM alert_events ae WHERE ae.run_id = r.run_id AND ae.acknowledged = 0) AS unread_alerts,
                       (SELECT COUNT(*) FROM zoo_snapshots zs WHERE zs.run_id = r.run_id) AS zoo_rows
                FROM runs r
                {where_sql}
                ORDER BY r.last_heartbeat_at DESC
                """
            ).fetchall()

            latest_by_run: dict[str, dict[str, Any]] = {}
            latest_rows = conn.execute(
                """
                SELECT mp.run_id, mp.iteration, mp.timesteps, mp.wall_s,
                       mp.overall_sps, mp.ev_sparse, mp.zoo_winrate,
                       mp.approx_kl, mp.entropy, mp.goals_per_min
                FROM metric_points mp
                INNER JOIN (
                    SELECT run_id, MAX(iteration) AS max_iter
                    FROM metric_points
                    GROUP BY run_id
                ) m ON mp.run_id = m.run_id AND mp.iteration = m.max_iter
                """
            ).fetchall()
            for lr in latest_rows:
                latest_by_run[lr["run_id"]] = dict(lr)

            # Checkpoints per run (latest policy_hash)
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
            eff_status, hb_age = _compute_run_status(d, cfg.stale_seconds)
            lm = latest_by_run.get(d["run_id"], {})
            lcp = latest_cp.get(d["run_id"])
            try:
                tags = json.loads(d.get("tags_json") or "[]")
            except json.JSONDecodeError:
                tags = []

            out_runs.append(
                {
                    "run_id": d["run_id"],
                    "display_name": d["display_name"],
                    "experiment_group": d["experiment_group"],
                    "tags": tags,
                    "is_scratch": bool(d["is_scratch"]),
                    "archived": bool(d["archived"]),
                    "status": d["status"],
                    "effective_status": eff_status,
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
                    "checkpoint_count": int(d["checkpoint_count"] or 0),
                    "latest_checkpoint": lcp,
                    "unread_alerts": int(d["unread_alerts"] or 0),
                    "has_zoo": int(d["zoo_rows"] or 0) > 0,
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

        # Sort: running first, then stale, then completed/failed, each by last_heartbeat_at desc
        status_rank = {"running": 0, "stale": 1, "completed": 2, "stopped": 2, "failed": 3}
        out_runs.sort(
            key=lambda x: (
                status_rank.get(x["effective_status"], 4),
                -(_parse_iso_ts(x["last_heartbeat_at"])),
            )
        )

        return {
            "synced_at": utc_now_iso(),
            "scratch_hidden_count": scratch_count if not include_scratch else 0,
            "runs": out_runs,
        }

    @router.patch("/runs/{run_id}", dependencies=[Depends(_ui_auth)])
    def update_run_meta(run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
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
        return {"ok": True, "run_id": run_id}

    @router.get("/runs/compare", dependencies=[Depends(_ui_auth)])
    def compare_runs(
        run_ids: str = Query(..., description="Comma-separated run IDs (1 to 6)"),
        max_points: int = Query(default=1000, ge=50, le=10000),
    ) -> dict[str, Any]:
        ids = [r.strip() for r in run_ids.split(",") if r.strip()][:6]
        if not ids:
            raise HTTPException(status_code=422, detail="At least one run_id is required")

        series_by_run: dict[str, dict[str, Any]] = {}
        configs_by_run: dict[str, dict[str, Any]] = {}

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

                iter_rows = conn.execute(
                    """
                    SELECT iteration
                    FROM metric_points
                    WHERE run_id = ?
                    ORDER BY iteration ASC
                    """,
                    (rid,),
                ).fetchall()
                all_iters = [int(r["iteration"]) for r in iter_rows]
                total_rows = len(all_iters)

                def _parse_metric_row(mr: Any) -> dict[str, Any]:
                    try:
                        obj = json.loads(mr["metrics_json"])
                    except json.JSONDecodeError:
                        obj = {}
                    obj["iteration"] = int(mr["iteration"])
                    obj["timesteps"] = float(mr["timesteps"])
                    obj["wall_s"] = float(mr["wall_s"])
                    return obj

                sampled: list[dict[str, Any]] = []
                tail_rows: list[dict[str, Any]] = []
                sparse_rows: list[dict[str, Any]] = []
                exit_phases: list[dict[str, Any]] = []
                exit_aux: dict[str, float] = {}

                if total_rows > 0:
                    # Fetch all ExIt refinement phases via indexed is_exit_phase column (<0.1ms)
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

                    sampled_idx = _downsample_indices(total_rows, max_points)
                    sampled_iters = sorted({all_iters[i] for i in sampled_idx} | set(exit_iters))
                    tail_sps_iters = all_iters[-13:]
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

                    # Bounded tail scan (<= 250 rows) for sparse plasticity/*, hw/*, and exit/ppo_aux_* summaries
                    tail_raw = conn.execute(
                        """
                        SELECT iteration, timesteps, wall_s, metrics_json
                        FROM metric_points
                        WHERE run_id = ?
                        ORDER BY iteration DESC
                        LIMIT 250
                        """,
                        (rid,),
                    ).fetchall()
                    aux_keys = (
                        "exit/ppo_aux_kl_loss",
                        "exit/ppo_aux_kl_lambda",
                        "exit/buffer_size",
                        "exit/buffer_mean_age_steps",
                    )
                    for tr in reversed(tail_raw):
                        raw_json = tr["metrics_json"] or ""
                        if '"hw/' in raw_json or '"plasticity/' in raw_json or '"exit/ppo_aux_' in raw_json or '"exit/buffer_' in raw_json:
                            prow = _parse_metric_row(tr)
                            sparse_rows.append(prow)
                    for prow in reversed(sparse_rows):
                        for ak in aux_keys:
                            if ak not in exit_aux and isinstance(prow.get(ak), (int, float)):
                                exit_aux[ak] = float(prow[ak])
                        if len(exit_aux) == len(aux_keys):
                            break

                summary = _compute_run_summary_from_rows(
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

                series_by_run[rid] = {
                    "run_id": rid,
                    "display_name": run["display_name"],
                    "experiment_group": run["experiment_group"],
                    "gpu_name": run["gpu_name"],
                    "git_sha": run["git_sha"],
                    "parent_run_id": resolved_parent_run_id,
                    "parent_policy_hash": run["parent_policy_hash"],
                    "parent_relation": run["parent_relation"],
                    "parent_step": parent_step,
                    "total_rows": total_rows,
                    "returned_rows": len(sampled),
                    "summary": summary,
                    "config": cfg_obj,
                    "rows": sampled,
                    "exit_phases": exit_phases,
                    "alert_markers": [
                        {**dict(e), "acknowledged": bool(e["acknowledged"])} for e in ev_rows
                    ],
                }

        return {
            "synced_at": utc_now_iso(),
            "run_ids": [rid for rid in ids if rid in series_by_run],
            "runs": series_by_run,
            "config_diff": _compute_config_diff(configs_by_run),
        }

    # --- League ---
    def _load_run_league(conn: Any, run_id: str) -> dict[str, Any] | None:
        rrow = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not rrow:
            return None
        run = dict(rrow)
        try:
            cfg_obj = json.loads(run.get("config_json") or "{}")
            league_cfg = cfg_obj.get("league") if isinstance(cfg_obj, dict) else {}
        except json.JSONDecodeError:
            league_cfg = {}

        max_row = conn.execute(
            "SELECT MAX(iteration) AS mi FROM zoo_snapshots WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        latest_iter = max_row["mi"] if max_row else None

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

        return {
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

    def _load_league_history_points(conn: Any, run_id: str, entry_id: str) -> list[dict[str, Any]]:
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

    @router.get("/runs/{run_id}/league", dependencies=[Depends(_ui_auth)])
    def get_run_league(run_id: str) -> dict[str, Any]:
        with db.read_conn() as conn:
            res = _load_run_league(conn, run_id)
            if res is None:
                raise HTTPException(status_code=404, detail="Run not found")
            return res

    @router.get("/runs/{run_id}/league/history", dependencies=[Depends(_ui_auth)])
    def get_run_league_history(
        run_id: str,
        entry_id: str = Query(...),
    ) -> dict[str, Any]:
        with db.read_conn() as conn:
            points = _load_league_history_points(conn, run_id, entry_id)
        return {
            "synced_at": utc_now_iso(),
            "run_id": run_id,
            "entry_id": entry_id,
            "points": points,
        }

    @router.get("/league/compare", dependencies=[Depends(_ui_auth)])
    def compare_league(
        run_ids: str = Query(..., description="Comma-separated run IDs (1 to 6)"),
    ) -> dict[str, Any]:
        ids = [r.strip() for r in run_ids.split(",") if r.strip()][:6]
        if not ids:
            raise HTTPException(status_code=422, detail="At least one run_id is required")

        runs_out: dict[str, dict[str, Any]] = {}
        opponents_map: dict[str, dict[str, Any]] = {}

        with db.read_conn() as conn:
            for rid in ids:
                ldata = _load_run_league(conn, rid)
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
            tested_wrs = [
                v["ema_winrate"]
                for v in by_run.values()
                if v["ema_winrate"] is not None
            ]
            agg["shared_count"] = len(by_run)
            agg["tested_runs"] = len(tested_wrs)
            agg["mean_winrate"] = (
                sum(tested_wrs) / len(tested_wrs) if tested_wrs else None
            )
            agg["total_games"] = sum(v["games"] for v in by_run.values())
            opponents.append(agg)

        # Shared opponents first, then hardest opponents (lowest mean winrate), untested last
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

    @router.get("/league/history/compare", dependencies=[Depends(_ui_auth)])
    def compare_league_history(
        run_ids: str = Query(..., description="Comma-separated run IDs (1 to 6)"),
        entry_id: str = Query(...),
    ) -> dict[str, Any]:
        ids = [r.strip() for r in run_ids.split(",") if r.strip()][:6]
        if not ids:
            raise HTTPException(status_code=422, detail="At least one run_id is required")

        series: dict[str, list[dict[str, Any]]] = {}
        with db.read_conn() as conn:
            for rid in ids:
                pts = _load_league_history_points(conn, rid, entry_id)
                if pts:
                    series[rid] = pts

        return {
            "synced_at": utc_now_iso(),
            "run_ids": ids,
            "entry_id": entry_id,
            "series": series,
        }

    # --- Lineage Family Tree ---
    @router.get("/lineage", dependencies=[Depends(_ui_auth)])
    def get_lineage(
        include_scratch: bool = Query(default=False),
        mode: str = Query(default="1v1"),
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
            match_rows = [
                dict(m)
                for m in conn.execute(
                    "SELECT policy_a_hash, policy_b_hash, games, a_points FROM eval_matches WHERE mode = ?",
                    (mode,),
                ).fetchall()
            ]
            anchor_pref = db.get_setting("elo_anchor_name", DEFAULT_ELO_ANCHOR_NAME) or DEFAULT_ELO_ANCHOR_NAME
            anchor_ref = conn.execute(
                "SELECT policy_hash FROM checkpoints WHERE name = ? LIMIT 1",
                (anchor_pref,),
            ).fetchone()
            latest_metrics = {
                lr["run_id"]: dict(lr)
                for lr in conn.execute(
                    """
                    SELECT mp.run_id, mp.timesteps, mp.wall_s, mp.ev_sparse, mp.zoo_winrate, mp.overall_sps
                    FROM metric_points mp
                    INNER JOIN (SELECT run_id, MAX(iteration) AS mi FROM metric_points GROUP BY run_id) m
                      ON mp.run_id = m.run_id AND mp.iteration = m.mi
                    """
                ).fetchall()
            }

        ref_hash = anchor_ref["policy_hash"] if anchor_ref else None
        anchor_elo = get_anchor_elo_for_mode(mode)
        ratings = (
            fit_regularized_bt_elo(match_rows, anchor_hash=ref_hash, anchor_elo=anchor_elo)
            if match_rows
            else {}
        )

        # Build unified run/checkpoint family tree nodes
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

        # Standalone root checkpoints (e.g. SL warmstarts with no run_id)
        node_ids: set[str] = set()
        for cp in cp_rows:
            if cp.get("run_id") in run_ids_visible:
                continue
            if cp["kind"] in {"sl_warmstart", "warmup", "seed"} or cp["policy_hash"] in {
                r.get("parent_policy_hash") for r in run_rows
            }:
                nid = f"cp:{cp['policy_hash']}"
                if nid in node_ids:
                    continue
                node_ids.add(nid)
                elo_info = ratings.get(cp["policy_hash"])
                nodes.append(
                    {
                        "id": nid,
                        "node_type": "checkpoint",
                        "label": cp["name"],
                        "kind": cp["kind"],
                        "run_id": cp.get("run_id"),
                        "policy_hash": cp["policy_hash"],
                        "step": cp["step"],
                        "experiment_group": "",
                        "status": "completed",
                        "elo": elo_info["elo"] if elo_info else None,
                        "ev_sparse": None,
                        "zoo_winrate": None,
                        "parent_node_id": f"cp:{cp['parent_policy_hash']}"
                        if cp.get("parent_policy_hash") in cp_by_hash
                        else None,
                    }
                )

        # Run nodes
        for r in run_rows:
            rid = r["run_id"]
            nid = f"run:{rid}"
            node_ids.add(nid)
            eff_status, _ = _compute_run_status(r, cfg.stale_seconds)
            lm = latest_metrics.get(rid, {})
            best_elo, best_ph = best_elo_by_run.get(rid, (None, None))
            # Pick latest checkpoint hash for run if no evaluated one
            if not best_ph:
                run_cps = [c for c in cp_rows if c.get("run_id") == rid]
                if run_cps:
                    run_cps.sort(key=lambda c: (c["step"], c["created_at"]), reverse=True)
                    best_ph = run_cps[0]["policy_hash"]

            parent_node_id: str | None = None
            parent_step: int | None = None
            pcp = cp_by_hash.get(r["parent_policy_hash"]) if r.get("parent_policy_hash") else None
            if pcp is not None:
                parent_step = int(pcp.get("step", 0) or 0)
            if r.get("parent_run_id") and r["parent_run_id"] in run_ids_visible:
                parent_node_id = f"run:{r['parent_run_id']}"
            elif pcp is not None:
                if pcp.get("run_id") and pcp["run_id"] in run_ids_visible:
                    parent_node_id = f"run:{pcp['run_id']}"
                elif f"cp:{r['parent_policy_hash']}" in node_ids:
                    parent_node_id = f"cp:{r['parent_policy_hash']}"

            nodes.append(
                {
                    "id": nid,
                    "node_type": "run",
                    "label": r["display_name"],
                    "kind": "warmup" if "warmup" in rid.lower() else "run",
                    "run_id": rid,
                    "policy_hash": best_ph,
                    "step": int(lm.get("timesteps", 0) or 0),
                    "experiment_group": r["experiment_group"],
                    "status": eff_status,
                    "elo": best_elo,
                    "ev_sparse": lm.get("ev_sparse"),
                    "zoo_winrate": lm.get("zoo_winrate"),
                    "parent_node_id": parent_node_id,
                    "parent_relation": r.get("parent_relation") or "",
                    "parent_step": parent_step,
                }
            )

        for n in nodes:
            pid = n.get("parent_node_id")
            if pid and pid in node_ids and pid != n["id"]:
                edges.append(
                    {
                        "source": pid,
                        "target": n["id"],
                        "relation": n.get("parent_relation") or "branch",
                        "branch_step": n.get("parent_step"),
                    }
                )

        return {
            "synced_at": utc_now_iso(),
            "mode": mode,
            "nodes": nodes,
            "edges": edges,
        }

    # --- Benchmarks & Unified Leaderboard ---
    @router.get("/benchmarks", dependencies=[Depends(_ui_auth)])
    def get_benchmarks(
        mode: str = Query(default="1v1"),
        suite_id: str | None = Query(default=None),
        run_ids: str | None = Query(default=None),
        policy_hashes: str | None = Query(default=None),
    ) -> dict[str, Any]:
        filter_runs = {r.strip() for r in (run_ids or "").split(",") if r.strip()}
        filter_hashes = {h.strip() for h in (policy_hashes or "").split(",") if h.strip()}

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

        # Regularized MAP B-T Elo across all matches in this mode (or suite)
        anchor_pref = db.get_setting("elo_anchor_name", DEFAULT_ELO_ANCHOR_NAME) or DEFAULT_ELO_ANCHOR_NAME
        anchor_elo = get_anchor_elo_for_mode(mode)
        ref_hash = next(
            (ph for ph, c in cps.items() if c["name"] == anchor_pref),
            None,
        )
        ratings = (
            fit_regularized_bt_elo(all_matches, anchor_hash=ref_hash, anchor_elo=anchor_elo)
            if all_matches
            else {}
        )

        # Identify anchors (kind in anchor/external)
        anchor_hashes = {
            ph for ph, c in cps.items() if c["kind"] in {"anchor", "external"}
        }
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

        # Per-policy aggregate stats & per-anchor winrate matrix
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

        # Build leaderboard (all evaluated policies; filter if requested)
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

        # Direct H2H matches (non-anchor vs non-anchor or explicit h2h eval_kind)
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

        # Mechanics diagnostics (keep latest row per checkpoint+eval_mode+opponent so re-probes stay clean)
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

            sim_items = [
                x for x in items if isinstance(x.get("action_exact8_pct"), (int, float))
            ]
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

    # --- Alerts ---
    @router.get("/alerts/rules", dependencies=[Depends(_ui_auth)])
    def list_alert_rules() -> dict[str, Any]:
        with db.read_conn() as conn:
            rows = [
                dict(r)
                for r in conn.execute("SELECT * FROM alert_rules ORDER BY id DESC").fetchall()
            ]
        for r in rows:
            r["enabled"] = bool(r["enabled"])
        return {"rules": rows}

    @router.post("/alerts/rules", dependencies=[Depends(_ui_auth)])
    def create_alert_rule(payload: dict[str, Any]) -> dict[str, Any]:
        name = str(payload.get("name") or "").strip()
        metric_key = str(payload.get("metric_key") or "").strip()
        cond = str(payload.get("condition_type") or "gt").strip()
        scope_type = str(payload.get("scope_type") or "all").strip()
        if not name or not metric_key:
            raise HTTPException(status_code=422, detail="name and metric_key are required")
        if cond not in VALID_CONDITIONS:
            raise HTTPException(status_code=422, detail=f"Invalid condition_type: {cond}")
        if scope_type not in VALID_SCOPES:
            raise HTTPException(status_code=422, detail=f"Invalid scope_type: {scope_type}")
        threshold = float(payload.get("threshold", 0.0))
        now = utc_now_iso()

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
                    max(10.0, float(payload.get("window_seconds", 300.0) or 300.0)),
                    max(0.0, float(payload.get("min_elapsed_seconds", 60.0) or 0.0)),
                    max(0.0, float(payload.get("min_steps", 0.0) or 0.0)),
                    max(1, int(payload.get("consecutive_hits", 1) or 1)),
                    max(0.0, float(payload.get("cooldown_seconds", 300.0) or 0.0)),
                    str(payload.get("webhook_url") or "").strip(),
                    now,
                    now,
                ),
            )
            rid = int(cur.lastrowid)
            row = dict(conn.execute("SELECT * FROM alert_rules WHERE id = ?", (rid,)).fetchone())
        row["enabled"] = bool(row["enabled"])
        return row

    @router.put("/alerts/rules/{rule_id}", dependencies=[Depends(_ui_auth)])
    def update_alert_rule(rule_id: int, payload: dict[str, Any]) -> dict[str, Any]:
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
                    float(payload.get("threshold", e["threshold"])),
                    max(10.0, float(payload.get("window_seconds", e["window_seconds"]))),
                    max(0.0, float(payload.get("min_elapsed_seconds", e["min_elapsed_seconds"]))),
                    max(0.0, float(payload.get("min_steps", e["min_steps"]))),
                    max(1, int(payload.get("consecutive_hits", e["consecutive_hits"]))),
                    max(0.0, float(payload.get("cooldown_seconds", e["cooldown_seconds"]))),
                    str(payload.get("webhook_url", e["webhook_url"])).strip(),
                    now,
                    rule_id,
                ),
            )
            row = dict(conn.execute("SELECT * FROM alert_rules WHERE id = ?", (rule_id,)).fetchone())
        row["enabled"] = bool(row["enabled"])
        return row

    @router.delete("/alerts/rules/{rule_id}", dependencies=[Depends(_ui_auth)])
    def delete_alert_rule(rule_id: int) -> dict[str, Any]:
        with db.write_conn() as conn:
            conn.execute("DELETE FROM alert_rules WHERE id = ?", (rule_id,))
        return {"ok": True}

    @router.get("/alerts/events", dependencies=[Depends(_ui_auth)])
    def list_alert_events(
        unacknowledged_only: bool = Query(default=False),
        run_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        clauses = []
        params: list[Any] = []
        if unacknowledged_only:
            clauses.append("ae.acknowledged = 0")
        if run_id:
            clauses.append("ae.run_id = ?")
            params.append(run_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)

        with db.read_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT ae.*, ar.name AS rule_name, ar.condition_type, ar.threshold,
                       r.display_name AS run_display_name
                FROM alert_events ae
                JOIN alert_rules ar ON ar.id = ae.rule_id
                LEFT JOIN runs r ON r.run_id = ae.run_id
                {where_sql}
                ORDER BY ae.id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            unread = int(
                conn.execute("SELECT COUNT(*) AS c FROM alert_events WHERE acknowledged = 0").fetchone()["c"]
            )

        events = []
        for r in rows:
            d = dict(r)
            d["acknowledged"] = bool(d["acknowledged"])
            events.append(d)
        return {"unread_count": unread, "events": events}

    @router.post("/alerts/events/{event_id}/ack", dependencies=[Depends(_ui_auth)])
    def ack_alert_event(event_id: int) -> dict[str, Any]:
        with db.write_conn() as conn:
            conn.execute("UPDATE alert_events SET acknowledged = 1 WHERE id = ?", (event_id,))
        return {"ok": True}

    @router.post("/alerts/events/ack-all", dependencies=[Depends(_ui_auth)])
    def ack_all_alert_events() -> dict[str, Any]:
        with db.write_conn() as conn:
            conn.execute("UPDATE alert_events SET acknowledged = 1 WHERE acknowledged = 0")
        return {"ok": True}

    @router.post("/alerts/test-webhook", dependencies=[Depends(_ui_auth)])
    def test_webhook(payload: dict[str, Any]) -> dict[str, Any]:
        url = str(payload.get("webhook_url") or "").strip() or db.get_setting(
            "default_webhook_url", cfg.default_webhook_url
        )
        return send_webhook_sync(
            url,
            title="Agudo Alert Test",
            message="Test notification from Agudo Telemetry Dashboard v2.",
            payload={"test": True, "timestamp": utc_now_iso()},
        )

    # --- Settings & Backup ---
    @router.get("/settings", dependencies=[Depends(_ui_auth)])
    def get_settings() -> dict[str, Any]:
        return {
            "ingest_auth_enabled": cfg.ingest_auth_enabled,
            "ui_auth_enabled": cfg.ui_auth_enabled,
            "stale_seconds": cfg.stale_seconds,
            "default_webhook_url": db.get_setting("default_webhook_url", cfg.default_webhook_url),
            "elo_anchor_name": db.get_setting("elo_anchor_name", DEFAULT_ELO_ANCHOR_NAME),
            "db_path": str(db.db_path),
            "counts": db.table_counts(),
        }

    @router.post("/settings", dependencies=[Depends(_ui_auth)])
    def save_settings(payload: dict[str, Any]) -> dict[str, Any]:
        if "default_webhook_url" in payload:
            db.set_setting("default_webhook_url", str(payload["default_webhook_url"] or "").strip())
        if "elo_anchor_name" in payload:
            val = str(payload["elo_anchor_name"] or "").strip() or DEFAULT_ELO_ANCHOR_NAME
            db.set_setting("elo_anchor_name", val)
        return get_settings()

    @router.get("/backup", dependencies=[Depends(_ui_auth)])
    def ui_backup(background_tasks: BackgroundTasks) -> FileResponse:
        snap = db.create_online_backup()
        background_tasks.add_task(lambda p=snap: os.unlink(p) if p.exists() else None)
        return FileResponse(
            str(snap),
            media_type="application/x-sqlite3",
            filename="agudo_telemetry_backup.sqlite",
        )

    return router
