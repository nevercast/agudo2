"""Authenticated ingest & admin endpoints for RunPod learners and eval workers."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from dashboard.backend.alerts import evaluate_alerts_for_run, evaluate_run_state_alerts
from dashboard.backend.auth import verify_ingest_request
from dashboard.backend.config import ServerConfig
from dashboard.backend.db import TelemetryDB, utc_now_iso
from dashboard.backend.event_bus import AlertEventBus, SyncEventBus


def infer_experiment_group(run_id: str) -> str:
    clean = run_id.strip().lower()
    if clean.startswith("agudo2-"):
        clean = clean[len("agudo2-") :]
    # Strip trailing _arm_a / -arm-b / _s50m style suffixes to group experiment arms
    m = re.match(r"^(.+?)[-_](?:arm[-_]?[a-z0-9]+|trial[-_]?[a-z0-9]+|seed[-_]?[0-9]+)$", clean)
    if m:
        return m.group(1)
    parts = re.split(r"[-_]+", clean)
    if len(parts) >= 2:
        return "_".join(parts[:2])
    return clean


def infer_is_scratch(run_id: str, tags: list[str]) -> bool:
    low = run_id.strip().lower()
    if low.startswith("_tmp") or "smoke" in low or low.startswith("tmp_"):
        return True
    return any(str(t).lower() in {"scratch", "tmp", "smoke"} for t in tags)


def _compute_pfsp_weights(entries: list[dict[str, Any]], league_cfg: dict[str, Any] | None) -> list[dict[str, Any]]:
    cfg = league_cfg or {}
    mode = str(cfg.get("pfsp_mode", "matchmaking")).lower()
    power = float(cfg.get("pfsp_power", 2.0))
    target_wr = float(cfg.get("pfsp_target_winrate", 0.40))
    sigma = float(cfg.get("pfsp_sigma", 0.22))
    floor = float(cfg.get("pfsp_floor", 0.03))
    sig2 = max(sigma ** 2, 1e-6)

    raw_w: list[float] = []
    out: list[dict[str, Any]] = []
    for item in entries:
        wins = int(item.get("wins", 0) or 0)
        losses = int(item.get("losses", 0) or 0)
        draws = int(item.get("draws", 0) or 0)
        gf = int(item.get("goals_for", 0) or 0)
        ga = int(item.get("goals_against", 0) or 0)
        games = int(item.get("games", wins + losses + draws) or 0)
        total_goals = gf + ga
        kind = str(item.get("kind", "historical"))
        raw_wr = item.get("ema_winrate")
        prior_w = max(0.0, min(1.0, float(raw_wr if raw_wr is not None else 0.5)))

        retired = kind == "cheese" and total_goals >= 20 and prior_w >= 0.98
        if retired:
            rw = 0.0
            status = "retired"
        else:
            if mode == "hard":
                rw = ((1.0 - prior_w) + 0.05) ** power
            elif mode == "variance":
                rw = (prior_w * (1.0 - prior_w) + 0.05) ** power
            elif mode == "uniform":
                rw = 1.0
            else:
                rw = floor + math.exp(-((prior_w - target_wr) ** 2) / (2.0 * sig2))
            if games == 0 and total_goals == 0:
                status = "untested"
            elif total_goals >= 10 and prior_w >= 0.80:
                status = "dominated"
            else:
                status = "active"

        raw_w.append(rw)
        out.append(
            {
                "entry_id": str(item.get("entry_id", "")),
                "step": int(item.get("step", 0) or 0),
                "kind": kind,
                "opponent_policy_hash": item.get("opponent_policy_hash") or item.get("policy_hash"),
                "games": games,
                "wins": wins,
                "losses": losses,
                "draws": draws,
                "goals_for": gf,
                "goals_against": ga,
                "ema_winrate": None if status == "untested" else prior_w,
                "pfsp_weight": float(item.get("pfsp_weight", 0.0) or 0.0),
                "status": status,
                "_has_explicit_weight": item.get("pfsp_weight") is not None,
            }
        )

    if out and not all(e["_has_explicit_weight"] for e in out):
        tot = sum(raw_w)
        if tot > 0:
            for e, rw in zip(out, raw_w):
                e["pfsp_weight"] = rw / tot
        else:
            u = 1.0 / len(out)
            for e in out:
                e["pfsp_weight"] = u
    for e in out:
        e.pop("_has_explicit_weight", None)
    return out


def _ensure_checkpoint(conn: Any, payload: dict[str, Any], now: str) -> str:
    ph = str(payload.get("policy_hash") or "").strip()
    explicit_name = str(payload.get("name") or "").strip()
    insert_name = explicit_name or ph[:12] or "unknown"
    if not ph:
        ph = hashlib.sha256(f"anchor:{insert_name}".encode("utf-8")).hexdigest()
    explicit_kind = str(payload.get("kind") or "").strip()
    insert_kind = explicit_kind or "checkpoint"
    run_id = payload.get("run_id") or payload.get("source_run_id") or None
    if run_id:
        # Ensure FK integrity: only attach run_id if it exists in runs table
        exists = conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not exists:
            run_id = None

    # Merge structured provenance metadata (annotation, extra_parents, added_steps/zero_step, etc.)
    incoming_meta: dict[str, Any] = {}
    if isinstance(payload.get("metadata"), dict):
        incoming_meta.update(payload["metadata"])
    if isinstance(payload.get("metadata_json"), str) and payload["metadata_json"].strip():
        try:
            parsed_m = json.loads(payload["metadata_json"])
            if isinstance(parsed_m, dict):
                incoming_meta.update(parsed_m)
        except json.JSONDecodeError:
            pass
    if isinstance(payload.get("annotation"), str) and payload["annotation"].strip():
        incoming_meta["annotation"] = payload["annotation"].strip()
    extra_p = payload.get("extra_parents") or payload.get("secondary_parents")
    if isinstance(extra_p, list):
        incoming_meta["extra_parents"] = extra_p
    if payload.get("added_steps") is not None:
        incoming_meta["added_steps"] = int(payload["added_steps"])
    if payload.get("zero_step") is not None:
        incoming_meta["zero_step"] = bool(payload["zero_step"])
    if isinstance(payload.get("parent_relation"), str) and payload["parent_relation"].strip():
        incoming_meta["parent_relation"] = payload["parent_relation"].strip()

    merged_meta_json = "{}"
    existing_cp = conn.execute(
        "SELECT metadata_json FROM checkpoints WHERE policy_hash = ? LIMIT 1",
        (ph,),
    ).fetchone()
    base_meta: dict[str, Any] = {}
    if existing_cp and existing_cp["metadata_json"]:
        try:
            parsed_existing = json.loads(existing_cp["metadata_json"])
            if isinstance(parsed_existing, dict):
                base_meta.update(parsed_existing)
        except json.JSONDecodeError:
            pass
    if incoming_meta:
        base_meta.update(incoming_meta)
    if base_meta:
        merged_meta_json = json.dumps(base_meta, ensure_ascii=False, separators=(",", ":"))

    conn.execute(
        """
        INSERT INTO checkpoints (
            policy_hash, run_id, step, iteration, name, kind,
            parent_policy_hash, obs_schema, action_schema, bundle_uri, metadata_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(policy_hash) DO UPDATE SET
            run_id = COALESCE(excluded.run_id, checkpoints.run_id),
            step = CASE WHEN excluded.step > 0 THEN excluded.step ELSE checkpoints.step END,
            iteration = CASE WHEN excluded.iteration > 0 THEN excluded.iteration ELSE checkpoints.iteration END,
            name = CASE WHEN ? != '' THEN ? ELSE checkpoints.name END,
            kind = CASE WHEN ? != '' AND ? != 'checkpoint' THEN ? ELSE checkpoints.kind END,
            parent_policy_hash = COALESCE(excluded.parent_policy_hash, checkpoints.parent_policy_hash),
            obs_schema = CASE WHEN excluded.obs_schema != '' THEN excluded.obs_schema ELSE checkpoints.obs_schema END,
            action_schema = CASE WHEN excluded.action_schema != '' THEN excluded.action_schema ELSE checkpoints.action_schema END,
            bundle_uri = CASE WHEN excluded.bundle_uri != '' THEN excluded.bundle_uri ELSE checkpoints.bundle_uri END,
            metadata_json = CASE WHEN excluded.metadata_json != '{}' THEN excluded.metadata_json ELSE checkpoints.metadata_json END
        """,
        (
            ph,
            run_id,
            int(payload.get("step", 0) or 0),
            int(payload.get("iteration", 0) or 0),
            insert_name,
            insert_kind,
            payload.get("parent_policy_hash") or None,
            str(payload.get("obs_schema") or ""),
            str(payload.get("action_schema") or ""),
            str(payload.get("bundle_uri") or ""),
            merged_meta_json,
            str(payload.get("created_at") or now),
            explicit_name,
            explicit_name,
            explicit_kind,
            explicit_kind,
            explicit_kind,
        ),
    )
    return ph


def build_ingest_router(
    db: TelemetryDB,
    cfg: ServerConfig,
    alert_bus: AlertEventBus | None = None,
    sync_bus: SyncEventBus | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1", tags=["ingest"])
    on_event = alert_bus.publish if alert_bus is not None else None

    def _bump(scope: str, *, run_id: str | None = None) -> None:
        if sync_bus is not None:
            sync_bus.bump(scope, run_id=run_id)

    def _auth(request: Request) -> None:
        verify_ingest_request(request, cfg)

    @router.post("/ingest/runs/start", dependencies=[Depends(_auth)])
    def ingest_run_start(payload: dict[str, Any]) -> dict[str, Any]:
        run_id = str(payload.get("run_id") or "").strip()
        if not run_id:
            raise HTTPException(status_code=422, detail="run_id is required")

        now = str(payload.get("started_at") or utc_now_iso())
        display_name = str(payload.get("display_name") or run_id).strip()
        tags = payload.get("tags") if isinstance(payload.get("tags"), list) else []
        exp_group = str(payload.get("experiment_group") or "").strip() or infer_experiment_group(run_id)
        is_scratch = (
            bool(payload["is_scratch"])
            if "is_scratch" in payload
            else infer_is_scratch(run_id, tags)
        )
        config_obj = payload.get("config") if isinstance(payload.get("config"), dict) else {}
        total_ts = payload.get("total_timesteps")
        if total_ts is None and isinstance(config_obj.get("total_timesteps"), (int, float)):
            total_ts = float(config_obj["total_timesteps"])
        max_wall = payload.get("max_wall_seconds")
        if max_wall is None and isinstance(config_obj.get("max_wall_seconds"), (int, float)):
            max_wall = float(config_obj["max_wall_seconds"])
        if max_wall is not None and float(max_wall) <= 0:
            max_wall = None

        parent_ph = payload.get("parent_policy_hash") or None
        parent_run_id = payload.get("parent_run_id") or None
        parent_rel = str(payload.get("parent_relation") or "")

        with db.write_conn() as conn:
            # Resolve parent_run_id from checkpoints if parent_policy_hash is known
            if parent_ph and not parent_run_id:
                prow = conn.execute(
                    "SELECT run_id FROM checkpoints WHERE policy_hash = ?", (parent_ph,)
                ).fetchone()
                if prow and prow["run_id"]:
                    parent_run_id = prow["run_id"]

            conn.execute(
                """
                INSERT INTO runs (
                    run_id, display_name, experiment_group, tags_json, is_scratch,
                    archived, status, started_at, last_heartbeat_at, finished_at,
                    total_timesteps, max_wall_seconds, git_sha, gpu_name,
                    parent_policy_hash, parent_run_id, parent_relation, config_json
                ) VALUES (?, ?, ?, ?, ?, 0, 'running', ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    experiment_group = CASE WHEN excluded.experiment_group != '' THEN excluded.experiment_group ELSE runs.experiment_group END,
                    tags_json = excluded.tags_json,
                    status = 'running',
                    last_heartbeat_at = excluded.last_heartbeat_at,
                    finished_at = NULL,
                    finish_reason = '',
                    total_timesteps = COALESCE(excluded.total_timesteps, runs.total_timesteps),
                    max_wall_seconds = COALESCE(excluded.max_wall_seconds, runs.max_wall_seconds),
                    git_sha = CASE WHEN excluded.git_sha != '' THEN excluded.git_sha ELSE runs.git_sha END,
                    gpu_name = CASE WHEN excluded.gpu_name != '' THEN excluded.gpu_name ELSE runs.gpu_name END,
                    parent_policy_hash = COALESCE(excluded.parent_policy_hash, runs.parent_policy_hash),
                    parent_run_id = COALESCE(excluded.parent_run_id, runs.parent_run_id),
                    parent_relation = CASE WHEN excluded.parent_relation != '' THEN excluded.parent_relation ELSE runs.parent_relation END,
                    config_json = CASE WHEN excluded.config_json != '{}' THEN excluded.config_json ELSE runs.config_json END
                """,
                (
                    run_id,
                    display_name,
                    exp_group,
                    json.dumps(tags),
                    1 if is_scratch else 0,
                    now,
                    utc_now_iso(),
                    total_ts,
                    max_wall,
                    str(payload.get("git_sha") or ""),
                    str(payload.get("gpu_name") or ""),
                    parent_ph,
                    parent_run_id,
                    parent_rel,
                    json.dumps(config_obj),
                ),
            )
            if isinstance(payload.get("initial_checkpoint"), dict):
                cp = dict(payload["initial_checkpoint"])
                cp.setdefault("run_id", run_id)
                _ensure_checkpoint(conn, cp, now)

        state_alerts = evaluate_run_state_alerts(
            db,
            cfg.stale_seconds,
            cfg.default_webhook_url,
            run_id=run_id,
            dispatch_webhooks=bool(payload.get("dispatch_webhooks", True)),
            on_event=on_event,
        )
        _bump("runs", run_id=run_id)
        _bump("lineage", run_id=run_id)
        if state_alerts:
            _bump("alerts", run_id=run_id)
        return {
            "ok": True,
            "run_id": run_id,
            "experiment_group": exp_group,
            "alerts_triggered": len(state_alerts),
        }

    @router.post("/ingest/runs/{run_id}/metrics", dependencies=[Depends(_auth)])
    def ingest_metrics(run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        raw_rows = payload.get("rows")
        if raw_rows is None and isinstance(payload.get("row"), dict):
            raw_rows = [payload["row"]]
        if not isinstance(raw_rows, list) or not raw_rows:
            raise HTTPException(status_code=422, detail="rows list is required")

        now = utc_now_iso()
        inserted = 0

        with db.write_conn() as conn:
            # Auto-create minimal run row if pod sent metrics before /start
            exists = conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if not exists:
                conn.execute(
                    """
                    INSERT INTO runs (
                        run_id, display_name, experiment_group, is_scratch,
                        status, started_at, last_heartbeat_at
                    ) VALUES (?, ?, ?, ?, 'running', ?, ?)
                    """,
                    (
                        run_id,
                        run_id,
                        infer_experiment_group(run_id),
                        1 if infer_is_scratch(run_id, []) else 0,
                        now,
                        now,
                    ),
                )

            valid_rows = [r for r in raw_rows if isinstance(r, dict)]
            if not valid_rows:
                return {"ok": True, "ingested": 0, "alerts_triggered": 0}

            incoming_iters = sorted(
                {int(round(float(r.get("iteration", 0) or 0))) for r in valid_rows}
            )
            existing_by_iter: dict[int, tuple[float, float, str, int, dict[str, Any]]] = {}
            chunk_size = 800
            for start in range(0, len(incoming_iters), chunk_size):
                chunk = incoming_iters[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                for er in conn.execute(
                    f"""
                    SELECT iteration, timesteps, wall_s, recorded_at, is_exit_phase, metrics_json
                    FROM metric_points
                    WHERE run_id = ? AND iteration IN ({placeholders})
                    """,
                    (run_id, *chunk),
                ).fetchall():
                    try:
                        prev_obj = json.loads(er["metrics_json"])
                        if not isinstance(prev_obj, dict):
                            prev_obj = {}
                    except json.JSONDecodeError:
                        prev_obj = {}
                    existing_by_iter[int(er["iteration"])] = (
                        float(er["timesteps"] or 0.0),
                        float(er["wall_s"] or 0.0),
                        str(er["recorded_at"] or now),
                        int(er["is_exit_phase"] or 0),
                        prev_obj,
                    )

            merged_order: list[int] = []
            merged_state: dict[int, tuple[float, float, str, int, dict[str, Any]]] = {}

            for row in valid_rows:
                it = int(round(float(row.get("iteration", 0) or 0)))
                ts = float(row.get("timesteps", 0.0) or 0.0)
                wall_s = float(row.get("wall_s", 0.0) or 0.0)
                rec_at = str(row.get("recorded_at") or now)

                if it in merged_state:
                    prev_ts, prev_wall, prev_rec, prev_exit, merged_obj = merged_state[it]
                elif it in existing_by_iter:
                    prev_ts, prev_wall, prev_rec, prev_exit, prev_obj = existing_by_iter[it]
                    merged_obj = dict(prev_obj)
                    merged_order.append(it)
                else:
                    prev_ts, prev_wall, prev_rec, prev_exit = 0.0, 0.0, rec_at, 0
                    merged_obj = {}
                    merged_order.append(it)

                for k, v in row.items():
                    if v is None:
                        continue
                    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                        continue
                    merged_obj[k] = v

                new_ts = max(prev_ts, ts) if prev_ts > 0.0 else ts
                new_wall = max(prev_wall, wall_s) if prev_wall > 0.0 else wall_s
                is_exit = (
                    1
                    if (
                        prev_exit
                        or merged_obj.get("event") == "exit_phase"
                        or "exit/round" in merged_obj
                    )
                    else 0
                )
                merged_state[it] = (new_ts, new_wall, rec_at or prev_rec, is_exit, merged_obj)

            def _f_from(obj: dict[str, Any], key: str) -> float | None:
                v = obj.get(key)
                if isinstance(v, (int, float)) and not math.isnan(float(v)) and not math.isinf(float(v)):
                    return float(v)
                return None

            batch: list[tuple[Any, ...]] = []
            for it in merged_order:
                ts, wall_s, rec_at, is_exit, merged_obj = merged_state[it]
                batch.append(
                    (
                        run_id,
                        it,
                        ts,
                        wall_s,
                        rec_at,
                        _f_from(merged_obj, "perf/overall_sps"),
                        _f_from(merged_obj, "ppo/ev_sparse"),
                        _f_from(merged_obj, "league/main_winrate_vs_zoo"),
                        _f_from(merged_obj, "ppo/approx_kl"),
                        _f_from(merged_obj, "ppo/entropy"),
                        _f_from(merged_obj, "ppo/goals_per_min"),
                        is_exit,
                        json.dumps(merged_obj, separators=(",", ":")),
                    )
                )

            conn.executemany(
                """
                INSERT INTO metric_points (
                    run_id, iteration, timesteps, wall_s, recorded_at,
                    overall_sps, ev_sparse, zoo_winrate, approx_kl, entropy, goals_per_min,
                    is_exit_phase, metrics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, iteration) DO UPDATE SET
                    timesteps = MAX(metric_points.timesteps, excluded.timesteps),
                    wall_s = MAX(metric_points.wall_s, excluded.wall_s),
                    recorded_at = excluded.recorded_at,
                    overall_sps = COALESCE(excluded.overall_sps, metric_points.overall_sps),
                    ev_sparse = COALESCE(excluded.ev_sparse, metric_points.ev_sparse),
                    zoo_winrate = COALESCE(excluded.zoo_winrate, metric_points.zoo_winrate),
                    approx_kl = COALESCE(excluded.approx_kl, metric_points.approx_kl),
                    entropy = COALESCE(excluded.entropy, metric_points.entropy),
                    goals_per_min = COALESCE(excluded.goals_per_min, metric_points.goals_per_min),
                    is_exit_phase = MAX(metric_points.is_exit_phase, excluded.is_exit_phase),
                    metrics_json = excluded.metrics_json
                """,
                batch,
            )
            inserted = len(valid_rows)
            conn.execute(
                """
                UPDATE runs
                SET last_heartbeat_at = ?,
                    status = CASE WHEN status = 'stale' THEN 'running' ELSE status END
                WHERE run_id = ?
                """,
                (now, run_id),
            )

        dispatch_wh = bool(payload.get("dispatch_webhooks", True))
        state_alerts = evaluate_run_state_alerts(
            db,
            cfg.stale_seconds,
            cfg.default_webhook_url,
            run_id=run_id,
            dispatch_webhooks=dispatch_wh,
            on_event=on_event,
        )
        alerts = evaluate_alerts_for_run(
            db,
            run_id,
            default_webhook_url=cfg.default_webhook_url,
            stale_seconds=cfg.stale_seconds,
            dispatch_webhooks=dispatch_wh,
            on_event=on_event,
        )
        _bump("metrics", run_id=run_id)
        if alerts or state_alerts:
            _bump("alerts", run_id=run_id)
        return {"ok": True, "ingested": inserted, "alerts_triggered": len(alerts) + len(state_alerts)}

    @router.post("/ingest/runs/{run_id}/zoo", dependencies=[Depends(_auth)])
    def ingest_zoo(run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        entries = payload.get("entries")
        if not isinstance(entries, list):
            raise HTTPException(status_code=422, detail="entries list is required")

        iteration = int(payload.get("iteration", 0) or 0)
        wall_s = float(payload.get("wall_s", 0.0) or 0.0)
        now = str(payload.get("recorded_at") or utc_now_iso())

        with db.read_conn() as conn:
            rrow = conn.execute(
                "SELECT config_json FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            league_cfg = None
            if rrow and rrow["config_json"]:
                try:
                    cobj = json.loads(rrow["config_json"])
                    league_cfg = cobj.get("league") if isinstance(cobj, dict) else None
                except json.JSONDecodeError:
                    league_cfg = None

        computed = _compute_pfsp_weights(entries, league_cfg)

        with db.write_conn() as conn:
            exists = conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if not exists:
                conn.execute(
                    """
                    INSERT INTO runs (
                        run_id, display_name, experiment_group, is_scratch,
                        status, started_at, last_heartbeat_at
                    ) VALUES (?, ?, ?, ?, 'running', ?, ?)
                    """,
                    (
                        run_id,
                        run_id,
                        infer_experiment_group(run_id),
                        1 if infer_is_scratch(run_id, []) else 0,
                        now,
                        now,
                    ),
                )
            conn.executemany(
                """
                INSERT INTO zoo_snapshots (
                    run_id, iteration, entry_id, step, wall_s, recorded_at,
                    kind, opponent_policy_hash, games, wins, losses, draws,
                    goals_for, goals_against, ema_winrate, pfsp_weight, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, iteration, entry_id) DO UPDATE SET
                    step = excluded.step,
                    wall_s = excluded.wall_s,
                    recorded_at = excluded.recorded_at,
                    kind = excluded.kind,
                    opponent_policy_hash = excluded.opponent_policy_hash,
                    games = excluded.games,
                    wins = excluded.wins,
                    losses = excluded.losses,
                    draws = excluded.draws,
                    goals_for = excluded.goals_for,
                    goals_against = excluded.goals_against,
                    ema_winrate = excluded.ema_winrate,
                    pfsp_weight = excluded.pfsp_weight,
                    status = excluded.status
                """,
                [
                    (
                        run_id,
                        iteration,
                        e["entry_id"],
                        e["step"],
                        wall_s,
                        now,
                        e["kind"],
                        e["opponent_policy_hash"],
                        e["games"],
                        e["wins"],
                        e["losses"],
                        e["draws"],
                        e["goals_for"],
                        e["goals_against"],
                        e["ema_winrate"],
                        e["pfsp_weight"],
                        e["status"],
                    )
                    for e in computed
                ],
            )
            conn.execute(
                "UPDATE runs SET last_heartbeat_at = ? WHERE run_id = ?", (now, run_id)
            )

        state_alerts = evaluate_run_state_alerts(
            db,
            cfg.stale_seconds,
            cfg.default_webhook_url,
            run_id=run_id,
            dispatch_webhooks=bool(payload.get("dispatch_webhooks", True)),
            on_event=on_event,
        )
        _bump("league", run_id=run_id)
        if state_alerts:
            _bump("alerts", run_id=run_id)
        return {"ok": True, "entries": len(computed), "iteration": iteration}

    @router.post("/ingest/runs/{run_id}/finish", dependencies=[Depends(_auth)])
    def ingest_run_finish(run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        status = str(payload.get("status") or "completed").strip().lower()
        if status not in {"completed", "failed", "stopped"}:
            status = "completed"
        reason = str(payload.get("reason") or payload.get("error") or "").strip()[:1000]
        now = str(payload.get("finished_at") or utc_now_iso())
        with db.write_conn() as conn:
            conn.execute(
                """
                UPDATE runs
                SET status = ?, finished_at = ?, last_heartbeat_at = ?,
                    finish_reason = CASE WHEN ? != '' THEN ? ELSE finish_reason END
                WHERE run_id = ?
                """,
                (status, now, now, reason, reason, run_id),
            )
        state_alerts = evaluate_run_state_alerts(
            db,
            cfg.stale_seconds,
            cfg.default_webhook_url,
            run_id=run_id,
            dispatch_webhooks=bool(payload.get("dispatch_webhooks", True)),
            on_event=on_event,
        )
        _bump("runs", run_id=run_id)
        _bump("lineage", run_id=run_id)
        if state_alerts:
            _bump("alerts", run_id=run_id)
        return {
            "ok": True,
            "run_id": run_id,
            "status": status,
            "alerts_triggered": len(state_alerts),
        }

    @router.post("/ingest/checkpoints", dependencies=[Depends(_auth)])
    def ingest_checkpoints(payload: dict[str, Any]) -> dict[str, Any]:
        items = payload.get("checkpoints")
        if items is None:
            items = [payload]
        now = utc_now_iso()
        hashes: list[str] = []
        with db.write_conn() as conn:
            for item in items:
                if isinstance(item, dict):
                    hashes.append(_ensure_checkpoint(conn, item, now))
        if hashes:
            _bump("benchmarks")
            _bump("lineage")
            _bump("runs")
        return {"ok": True, "count": len(hashes), "policy_hashes": hashes}

    @router.post("/ingest/evals/matches", dependencies=[Depends(_auth)])
    def ingest_eval_matches(payload: dict[str, Any]) -> dict[str, Any]:
        matches = payload.get("matches")
        if matches is None:
            matches = [payload]
        if not isinstance(matches, list) or not matches:
            raise HTTPException(status_code=422, detail="matches list is required")

        now = utc_now_iso()
        ingested = 0

        with db.write_conn() as conn:
            # Optional pre-registered checkpoint metadata array
            for cp in payload.get("checkpoints") or []:
                if isinstance(cp, dict):
                    _ensure_checkpoint(conn, cp, now)

            for m in matches:
                if not isinstance(m, dict):
                    continue
                if isinstance(m.get("policy_a"), dict):
                    pa_hash = _ensure_checkpoint(conn, m["policy_a"], now)
                else:
                    pa_hash = _ensure_checkpoint(
                        conn,
                        {
                            "policy_hash": m.get("policy_a_hash"),
                            "name": m.get("policy_a_name") or "",
                            "run_id": m.get("policy_a_run_id"),
                            "step": m.get("policy_a_step", 0),
                            "kind": m.get("policy_a_kind") or "",
                        },
                        now,
                    )

                if isinstance(m.get("policy_b"), dict):
                    pb_hash = _ensure_checkpoint(conn, m["policy_b"], now)
                else:
                    pb_hash = _ensure_checkpoint(
                        conn,
                        {
                            "policy_hash": m.get("policy_b_hash"),
                            "name": m.get("policy_b_name") or "",
                            "run_id": m.get("policy_b_run_id"),
                            "step": m.get("policy_b_step", 0),
                            "kind": m.get("policy_b_kind") or "",
                        },
                        now,
                    )

                games = int(m.get("games", 0) or 0)
                if games <= 0:
                    continue
                a_pts = float(m.get("a_points", 0.0) or 0.0)
                b_pts = float(m.get("b_points", max(0.0, games - a_pts)) or 0.0)
                mode = str(m.get("mode") or "1v1")
                ruleset = str(m.get("ruleset") or "regulation_300s")
                suite_id = str(m.get("suite_id") or "")
                eval_kind = str(m.get("eval_kind") or "gauntlet")
                created_at = str(m.get("created_at") or now)
                dedup_key = m.get("dedup_key")
                if not dedup_key:
                    dedup_key = hashlib.sha256(
                        f"{pa_hash}|{pb_hash}|{mode}|{ruleset}|{suite_id}|{eval_kind}|{created_at}|{games}|{a_pts}".encode(
                            "utf-8"
                        )
                    ).hexdigest()[:32]

                conn.execute(
                    """
                    INSERT INTO eval_matches (
                        dedup_key, policy_a_hash, policy_b_hash, mode, ruleset,
                        suite_id, eval_kind, games, a_points, b_points,
                        a_goals, b_goals, a_ko_goals, a_open_goals,
                        b_ko_goals, b_open_goals, wall_seconds, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(dedup_key) DO UPDATE SET
                        games = excluded.games,
                        a_points = excluded.a_points,
                        b_points = excluded.b_points,
                        a_goals = excluded.a_goals,
                        b_goals = excluded.b_goals,
                        a_ko_goals = excluded.a_ko_goals,
                        a_open_goals = excluded.a_open_goals,
                        b_ko_goals = excluded.b_ko_goals,
                        b_open_goals = excluded.b_open_goals,
                        wall_seconds = excluded.wall_seconds,
                        created_at = excluded.created_at
                    """,
                    (
                        str(dedup_key),
                        pa_hash,
                        pb_hash,
                        mode,
                        ruleset,
                        suite_id,
                        eval_kind,
                        games,
                        a_pts,
                        b_pts,
                        int(m.get("a_goals", 0) or 0),
                        int(m.get("b_goals", 0) or 0),
                        m.get("a_ko_goals"),
                        m.get("a_open_goals"),
                        m.get("b_ko_goals"),
                        m.get("b_open_goals"),
                        m.get("wall_seconds"),
                        created_at,
                    ),
                )
                ingested += 1

        if ingested:
            _bump("benchmarks")
            _bump("lineage")
        return {"ok": True, "ingested": ingested}

    @router.post("/ingest/evals/diag", dependencies=[Depends(_auth)])
    def ingest_eval_diag(payload: dict[str, Any]) -> dict[str, Any]:
        probes = payload.get("probes")
        if probes is None:
            probes = [payload]
        if not isinstance(probes, list) or not probes:
            raise HTTPException(status_code=422, detail="probes list is required")

        now = utc_now_iso()
        ingested = 0

        with db.write_conn() as conn:
            top_cp = payload.get("checkpoint")
            default_ph = (
                _ensure_checkpoint(conn, top_cp, now)
                if isinstance(top_cp, dict)
                else None
            )
            default_run = payload.get("run_id") or (
                top_cp.get("run_id") if isinstance(top_cp, dict) else None
            )
            default_det = payload.get("deterministic")
            default_mode = str(payload.get("mode") or "1v1")

            for p in probes:
                if not isinstance(p, dict):
                    continue
                if isinstance(p.get("checkpoint"), dict):
                    ph = _ensure_checkpoint(conn, p["checkpoint"], now)
                elif p.get("policy_hash"):
                    ph = _ensure_checkpoint(
                        conn,
                        {
                            "policy_hash": p["policy_hash"],
                            "name": p.get("checkpoint_name") or "",
                            "run_id": p.get("run_id") or default_run,
                            "step": p.get("step", 0),
                        },
                        now,
                    )
                elif default_ph:
                    ph = default_ph
                else:
                    continue

                opp = str(p.get("opponent") or "unknown")
                det = p.get("deterministic", default_det)
                det_int = None if det is None else (1 if bool(det) else 0)
                mode = str(p.get("mode") or default_mode)
                created_at = str(p.get("created_at") or now)
                dedup_key = p.get("dedup_key") or hashlib.sha256(
                    f"{ph}|{mode}|{det_int}|{opp}|{created_at}".encode("utf-8")
                ).hexdigest()[:32]

                conn.execute(
                    """
                    INSERT INTO diag_probes (
                        dedup_key, policy_hash, run_id, mode, deterministic, opponent,
                        seconds, goals_for, goals_against, mean_speed, sup_pct, bst_pct,
                        jump_pct, hb_pct, air_pct, high_air_pct, wall_or_high_pct,
                        has_flipped_pct, aerial_touches_z250, approx_touches,
                        mean_touch_dv, action_exact8_pct, action_axis_pct, action_l1_sim_pct,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(dedup_key) DO UPDATE SET
                        mean_speed = excluded.mean_speed,
                        sup_pct = excluded.sup_pct,
                        bst_pct = excluded.bst_pct,
                        air_pct = excluded.air_pct,
                        high_air_pct = excluded.high_air_pct,
                        aerial_touches_z250 = excluded.aerial_touches_z250,
                        mean_touch_dv = excluded.mean_touch_dv,
                        action_exact8_pct = COALESCE(excluded.action_exact8_pct, diag_probes.action_exact8_pct),
                        action_axis_pct = COALESCE(excluded.action_axis_pct, diag_probes.action_axis_pct),
                        action_l1_sim_pct = COALESCE(excluded.action_l1_sim_pct, diag_probes.action_l1_sim_pct),
                        goals_for = excluded.goals_for,
                        goals_against = excluded.goals_against
                    """,
                    (
                        str(dedup_key),
                        ph,
                        p.get("run_id") or default_run,
                        mode,
                        det_int,
                        opp,
                        p.get("seconds"),
                        p.get("goals_for"),
                        p.get("goals_against"),
                        p.get("mean_speed"),
                        p.get("sup_pct", p.get("supersonic_pct")),
                        p.get("bst_pct", p.get("boost_act_pct")),
                        p.get("jump_pct", p.get("jump_act_pct")),
                        p.get("hb_pct", p.get("hb_act_pct")),
                        p.get("air_pct"),
                        p.get("high_air_pct"),
                        p.get("wall_or_high_pct"),
                        p.get("has_flipped_pct"),
                        p.get("aerial_touches_z250"),
                        p.get("approx_touches"),
                        p.get("mean_touch_dv"),
                        p.get("action_exact8_pct"),
                        p.get("action_axis_pct"),
                        p.get("action_l1_sim_pct"),
                        created_at,
                    ),
                )
                ingested += 1

        if ingested:
            _bump("benchmarks")
        return {"ok": True, "ingested": ingested}

    @router.get("/admin/backup", dependencies=[Depends(_auth)])
    def admin_backup(background_tasks: BackgroundTasks) -> FileResponse:
        snap = db.create_online_backup()
        background_tasks.add_task(lambda p=snap: os.unlink(p) if p.exists() else None)
        return FileResponse(
            str(snap),
            media_type="application/x-sqlite3",
            filename="agudo_telemetry_backup.sqlite",
        )

    return router
