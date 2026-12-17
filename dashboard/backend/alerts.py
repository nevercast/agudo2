"""Server-side metric alert engine (threshold & per-minute rate-of-change) + webhooks."""
from __future__ import annotations

import json
import statistics
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from dashboard.backend.db import TelemetryDB, utc_now_iso

VALID_CONDITIONS = {"gt", "lt", "rate_gt", "rate_lt", "abs_rate_gt", "state_change"}
VALID_SCOPES = {"all", "group", "run"}

_STATUS_CODES: dict[str, float] = {
    "running": 1.0,
    "stale": 2.0,
    "completed": 3.0,
    "stopped": 4.0,
    "failed": 5.0,
}


def _fmt_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, rem_s = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m {rem_s:02d}s" if rem_s else f"{mins}m"
    hrs, rem_m = divmod(mins, 60)
    return f"{hrs}h {rem_m:02d}m"


def _compute_effective_status(
    run: dict[str, Any], stale_seconds: int, now_ts: float
) -> tuple[str, float | None]:
    raw_status = str(run.get("status") or "running")
    hb_ts = _parse_iso(run.get("last_heartbeat_at"))
    age_s = max(0.0, now_ts - hb_ts) if hb_ts > 0 else None
    if raw_status == "running" and age_s is not None and age_s > stale_seconds:
        return "stale", age_s
    return raw_status, age_s


def ensure_default_lifecycle_rules(db: TelemetryDB) -> None:
    """Seed built-in default run-state and ETA<5m rules once (respecting user edits/deletions)."""
    if db.get_setting("default_lifecycle_rules_seeded", "") == "1":
        return
    now = utc_now_iso()
    with db.write_conn() as conn:
        existing = [
            dict(r)
            for r in conn.execute("SELECT metric_key, condition_type FROM alert_rules").fetchall()
        ]
        has_state = any(r["condition_type"] == "state_change" for r in existing)
        has_eta = any(r["metric_key"] == "run/eta_seconds" for r in existing)

        if not has_state:
            conn.execute(
                """
                INSERT INTO alert_rules (
                    name, enabled, scope_type, scope_value, metric_key,
                    condition_type, threshold, window_seconds, min_elapsed_seconds,
                    min_steps, consecutive_hits, cooldown_seconds, webhook_url,
                    created_at, updated_at
                ) VALUES (?, 1, 'all', '', 'run/status', 'state_change', 0.0, 300.0, 0.0, 0.0, 1, 0.0, '', ?, ?)
                """,
                ("Run State Changed", now, now),
            )
        if not has_eta:
            conn.execute(
                """
                INSERT INTO alert_rules (
                    name, enabled, scope_type, scope_value, metric_key,
                    condition_type, threshold, window_seconds, min_elapsed_seconds,
                    min_steps, consecutive_hits, cooldown_seconds, webhook_url,
                    created_at, updated_at
                ) VALUES (?, 1, 'all', '', 'run/eta_seconds', 'lt', 300.0, 300.0, 120.0, 0.0, 2, 1800.0, '', ?, ?)
                """,
                ("Run Completing Soon (< 5m)", now, now),
            )
    db.set_setting("default_lifecycle_rules_seeded", "1")


def _parse_iso(ts: str | None) -> float:
    if not ts:
        return 0.0
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _extract_metric(row: dict[str, Any], key: str) -> float | None:
    metrics = row.get("metrics") or {}
    val = metrics.get(key)
    if val is None and key in row:
        val = row[key]
    if isinstance(val, (int, float)):
        fval = float(val)
        if fval == fval and fval not in (float("inf"), float("-inf")):
            return fval
    return None


def _rule_matches_run(rule: dict[str, Any], run: dict[str, Any]) -> bool:
    st = rule["scope_type"]
    sv = (rule["scope_value"] or "").strip()
    if st == "all" or not sv:
        return True
    if st == "run":
        return run["run_id"] == sv
    if st == "group":
        return (run.get("experiment_group") or "") == sv
    return False


def format_webhook_request(
    url: str,
    *,
    title: str,
    message: str,
    payload: dict[str, Any],
) -> tuple[bytes, dict[str, str]]:
    low = url.lower()
    if "discord.com/api/webhooks" in low or "discordapp.com/api/webhooks" in low:
        body = json.dumps({"content": f"**{title}**\n{message}"}).encode("utf-8")
        return body, {"Content-Type": "application/json", "User-Agent": "Agudo-Telemetry/2.0"}
    if "ntfy.sh/" in low or "/ntfy/" in low:
        return message.encode("utf-8"), {
            "Title": title,
            "Tags": "warning",
            "User-Agent": "Agudo-Telemetry/2.0",
        }
    body = json.dumps({"title": title, "message": message, **payload}).encode("utf-8")
    return body, {"Content-Type": "application/json", "User-Agent": "Agudo-Telemetry/2.0"}


def send_webhook_sync(
    url: str,
    *,
    title: str,
    message: str,
    payload: dict[str, Any],
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    if not url or not url.startswith(("http://", "https://")):
        return {"ok": False, "status_code": None, "error": "Invalid webhook URL"}
    body, headers = format_webhook_request(url, title=title, message=message, payload=payload)
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return {"ok": 200 <= resp.status < 300, "status_code": resp.status, "error": None}
    except urllib.error.HTTPError as exc:
        return {"ok": False, "status_code": exc.code, "error": str(exc)}
    except Exception as exc:
        return {"ok": False, "status_code": None, "error": str(exc)}


def _dispatch_webhook_async(
    db: TelemetryDB,
    event_id: int,
    url: str,
    title: str,
    message: str,
    payload: dict[str, Any],
) -> None:
    def _worker() -> None:
        res = send_webhook_sync(url, title=title, message=message, payload=payload)
        status = f"ok:{res['status_code']}" if res["ok"] else f"err:{res['error'] or res['status_code']}"
        try:
            with db.write_conn() as conn:
                conn.execute(
                    "UPDATE alert_events SET webhook_status = ? WHERE id = ?",
                    (status[:160], event_id),
                )
        except Exception:
            pass

    t = threading.Thread(target=_worker, daemon=True, name=f"agudo-webhook-{event_id}")
    t.start()


def evaluate_run_state_alerts(
    db: TelemetryDB,
    stale_seconds: int = 300,
    default_webhook_url: str = "",
    *,
    run_id: str | None = None,
    dispatch_webhooks: bool = True,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Detect effective status transitions (running/stale/completed/stopped/failed) and fire state_change rules."""
    now_ts = datetime.now(timezone.utc).timestamp()
    with db.read_conn() as conn:
        if run_id is not None:
            run_rows = conn.execute(
                "SELECT * FROM runs WHERE run_id = ? AND is_scratch = 0 AND archived = 0",
                (run_id,),
            ).fetchall()
        else:
            run_rows = conn.execute(
                "SELECT * FROM runs WHERE is_scratch = 0 AND archived = 0"
            ).fetchall()
        if not run_rows:
            return []
        rules = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM alert_rules WHERE enabled = 1 AND condition_type = 'state_change'"
            ).fetchall()
        ]

    # Pre-filter candidate runs whose effective status differs from last_notified_status
    candidates: list[tuple[dict[str, Any], str | None, str, float | None]] = []
    for rr in run_rows:
        run = dict(rr)
        eff_status, hb_age = _compute_effective_status(run, stale_seconds, now_ts)
        prev_status = run.get("last_notified_status")
        if prev_status != eff_status:
            candidates.append((run, prev_status, eff_status, hb_age))

    if not candidates:
        return []

    global_wh = db.get_setting("default_webhook_url", default_webhook_url) or default_webhook_url
    triggered_events: list[dict[str, Any]] = []

    for run, _prev_hint, eff_status, hb_age in candidates:
        rid_str = run["run_id"]
        matching_rules = [r for r in rules if _rule_matches_run(r, run)]

        # Atomically claim the transition under the write lock so concurrent requests never double-fire
        with db.write_conn() as conn:
            fresh = conn.execute(
                "SELECT status, last_heartbeat_at, last_notified_status, display_name, finish_reason FROM runs WHERE run_id = ?",
                (rid_str,),
            ).fetchone()
            if not fresh:
                continue
            prev_status = fresh["last_notified_status"]
            fresh_eff, fresh_hb_age = _compute_effective_status(
                dict(fresh), stale_seconds, datetime.now(timezone.utc).timestamp()
            )
            if prev_status == fresh_eff:
                continue
            conn.execute(
                "UPDATE runs SET last_notified_status = ? WHERE run_id = ?",
                (fresh_eff, rid_str),
            )
            if not matching_rules:
                continue

            mp = conn.execute(
                """
                SELECT iteration, timesteps, wall_s
                FROM metric_points
                WHERE run_id = ?
                ORDER BY iteration DESC
                LIMIT 1
                """,
                (rid_str,),
            ).fetchone()
            latest_iter = int(mp["iteration"]) if mp else 0
            latest_ts = float(mp["timesteps"]) if mp else 0.0
            latest_wall = float(mp["wall_s"]) if mp else 0.0

            disp = fresh["display_name"] or rid_str
            reason_txt = str(fresh["finish_reason"] or "").strip()
            now_iso = utc_now_iso()
            obs_code = _STATUS_CODES.get(fresh_eff, 0.0)
            step_suffix = f" at {latest_ts / 1e6:.2f}M steps" if latest_ts > 0 else ""
            reason_suffix = f" ({reason_txt})" if (reason_txt and fresh_eff in {"failed", "stopped"}) else ""
            severity = (
                "error"
                if fresh_eff in {"failed", "stale"}
                else ("warning" if fresh_eff == "stopped" else "info")
            )

            for rule in matching_rules:
                rule_id = int(rule["id"])
                if prev_status is None:
                    msg = f"{rule['name']}: {disp} entered {fresh_eff}{step_suffix}"
                elif fresh_eff == "stale":
                    age_txt = _fmt_duration(fresh_hb_age) if fresh_hb_age is not None else "unknown"
                    msg = f"{rule['name']}: {disp} transitioned {prev_status} -> stale (no heartbeat for {age_txt}){step_suffix}"
                elif prev_status == "stale" and fresh_eff == "running":
                    msg = f"{rule['name']}: {disp} recovered stale -> running{step_suffix}"
                else:
                    msg = f"{rule['name']}: {disp} transitioned {prev_status} -> {fresh_eff}{step_suffix}{reason_suffix}"

                wh_url = (rule.get("webhook_url") or "").strip() or global_wh
                cur = conn.execute(
                    """
                    INSERT INTO alert_events (
                        rule_id, run_id, metric_key, triggered_at, iteration,
                        timesteps, wall_s, observed_value, baseline_value,
                        message, acknowledged, webhook_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        rule_id,
                        rid_str,
                        rule["metric_key"] or "run/status",
                        now_iso,
                        latest_iter,
                        latest_ts,
                        latest_wall,
                        obs_code,
                        _STATUS_CODES.get(prev_status, 0.0) if prev_status else None,
                        msg,
                        "pending" if (wh_url and dispatch_webhooks) else "",
                    ),
                )
                ev_id = int(cur.lastrowid)
                ev_dict = {
                    "id": ev_id,
                    "rule_id": rule_id,
                    "rule_name": rule["name"],
                    "condition_type": "state_change",
                    "threshold": 0.0,
                    "run_id": rid_str,
                    "run_display_name": disp,
                    "metric_key": rule["metric_key"] or "run/status",
                    "triggered_at": now_iso,
                    "iteration": latest_iter,
                    "timesteps": latest_ts,
                    "wall_s": latest_wall,
                    "observed_value": obs_code,
                    "baseline_value": _STATUS_CODES.get(prev_status, 0.0) if prev_status else None,
                    "prev_status": prev_status,
                    "new_status": fresh_eff,
                    "finish_reason": reason_txt,
                    "severity": severity,
                    "message": msg,
                    "acknowledged": False,
                }
                triggered_events.append(ev_dict)
                if on_event is not None:
                    try:
                        on_event(ev_dict)
                    except Exception:
                        pass
                if wh_url and dispatch_webhooks:
                    _dispatch_webhook_async(
                        db,
                        ev_id,
                        wh_url,
                        title=f"Agudo Run State · {disp}",
                        message=msg,
                        payload=ev_dict,
                    )

    return triggered_events


def _populate_synthetic_eta(
    recent: list[dict[str, Any]],
    run: dict[str, Any],
) -> None:
    """Attach computed `run/eta_seconds` to each point in `recent` for active runs with a budget."""
    target_ts = run.get("total_timesteps")
    max_wall = run.get("max_wall_seconds")
    if (not target_ts or float(target_ts) <= 0) and (not max_wall or float(max_wall) <= 0):
        return

    sps_vals: list[float | None] = [
        _extract_metric(pt, "perf/overall_sps") for pt in recent
    ]
    for i, pt in enumerate(recent):
        # Match routes_ui.py steady_sps: median of trailing 12 positive SPS values skipping iter 0 if > 1 row
        start_i = max(1 if i > 0 else 0, i - 11)
        win = [s for s in sps_vals[start_i : i + 1] if s is not None and s > 0]
        steady_sps = statistics.median(win) if win else None

        step_eta: float | None = None
        if target_ts and float(target_ts) > 0 and steady_sps and steady_sps > 0:
            rem_steps = float(target_ts) - float(pt["timesteps"])
            step_eta = max(0.0, rem_steps / steady_sps)

        wall_eta: float | None = None
        if max_wall and float(max_wall) > 0:
            wall_eta = max(0.0, float(max_wall) - float(pt["wall_s"]))

        candidates = [e for e in (step_eta, wall_eta) if e is not None]
        if not candidates:
            continue
        eta = min(candidates)
        # Only report positive remaining ETA (completion itself is handled by state_change)
        if eta > 0.0:
            pt["metrics"]["run/eta_seconds"] = eta


def evaluate_alerts_for_run(
    db: TelemetryDB,
    run_id: str,
    default_webhook_url: str = "",
    *,
    stale_seconds: int = 300,
    dispatch_webhooks: bool = True,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate all enabled metric rules (including dynamic `run/eta_seconds`) against `run_id`."""
    with db.read_conn() as conn:
        run_row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not run_row:
            return []
        run = dict(run_row)
        rules = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM alert_rules WHERE enabled = 1 AND condition_type != 'state_change'"
            ).fetchall()
        ]
        if not rules:
            return []
        matching_rules = [r for r in rules if _rule_matches_run(r, run)]
        if not matching_rules:
            return []

        max_window = max(float(r["window_seconds"] or 0.0) for r in matching_rules)
        max_hits = max(int(r["consecutive_hits"] or 1) for r in matching_rules)

        # Fetch recent metric history sufficient for window + consecutive hits
        recent_rows_raw = conn.execute(
            """
            SELECT iteration, timesteps, wall_s, recorded_at, metrics_json
            FROM metric_points
            WHERE run_id = ?
            ORDER BY iteration DESC
            LIMIT 600
            """,
            (run_id,),
        ).fetchall()
        if not recent_rows_raw:
            return []

        recent = []
        for rr in reversed(recent_rows_raw):
            try:
                m = json.loads(rr["metrics_json"])
            except json.JSONDecodeError:
                m = {}
            recent.append(
                {
                    "iteration": int(rr["iteration"]),
                    "timesteps": float(rr["timesteps"]),
                    "wall_s": float(rr["wall_s"]),
                    "recorded_at": rr["recorded_at"],
                    "metrics": m,
                }
            )

        # Latest event per rule for cooldown enforcement
        last_events: dict[int, tuple[float, int]] = {}
        ev_rows = conn.execute(
            """
            SELECT rule_id, triggered_at, iteration
            FROM alert_events
            WHERE run_id = ?
            ORDER BY id DESC
            """,
            (run_id,),
        ).fetchall()
        for ev in ev_rows:
            rid = int(ev["rule_id"])
            if rid not in last_events:
                last_events[rid] = (_parse_iso(ev["triggered_at"]), int(ev["iteration"]))

    now_ts = datetime.now(timezone.utc).timestamp()
    eff_status, _ = _compute_effective_status(run, stale_seconds, now_ts)
    needs_eta = any(r["metric_key"] == "run/eta_seconds" for r in matching_rules)
    if needs_eta and eff_status == "running" and not run.get("is_scratch") and not run.get("archived"):
        _populate_synthetic_eta(recent, run)

    global_wh = db.get_setting("default_webhook_url", default_webhook_url) or default_webhook_url

    triggered_events: list[dict[str, Any]] = []

    def _compute_point_value(
        series: list[dict[str, Any]], idx: int, rule: dict[str, Any]
    ) -> tuple[float | None, float | None]:
        pt = series[idx]
        mkey = rule["metric_key"]
        val = _extract_metric(pt, mkey)
        if val is None:
            return None, None
        cond = rule["condition_type"]
        if cond in {"gt", "lt"}:
            return val, None

        # Rate of change strictly in Δvalue / minute over window_seconds
        win_s = max(10.0, float(rule["window_seconds"] or 300.0))
        target_wall = pt["wall_s"] - win_s
        min_span_s = max(10.0, win_s * 0.5)
        base_pt = None
        for cand in series[:idx]:
            if cand["wall_s"] <= target_wall:
                base_pt = cand
            else:
                if base_pt is None and (pt["wall_s"] - cand["wall_s"]) >= min_span_s:
                    base_pt = cand
                break
        if base_pt is None:
            return None, None
        dt_s = pt["wall_s"] - base_pt["wall_s"]
        if dt_s < min_span_s:
            return None, None
        base_val = _extract_metric(base_pt, mkey)
        if base_val is None:
            return None, None
        rate_per_min = (val - base_val) / (dt_s / 60.0)
        return rate_per_min, base_val

    def _matches_cond(observed: float, cond: str, threshold: float) -> bool:
        if cond in {"gt", "rate_gt"}:
            return observed > threshold
        if cond in {"lt", "rate_lt"}:
            return observed < threshold
        if cond == "abs_rate_gt":
            return abs(observed) > threshold
        return False

    for rule in matching_rules:
        rid = int(rule["id"])
        mkey = rule["metric_key"]
        series = [
            pt
            for pt in recent
            if _extract_metric(pt, mkey) is not None
            and not (
                mkey == "ppo/entropy"
                and (_extract_metric(pt, "ppo/actor_frozen") or 0.0) >= 0.5
            )
        ]
        if not series:
            continue
        metric_latest = series[-1]

        min_wall = float(rule["min_elapsed_seconds"] or 0.0)
        min_steps = float(rule["min_steps"] or 0.0)
        if metric_latest["wall_s"] < min_wall or metric_latest["timesteps"] < min_steps:
            continue

        cooldown = float(rule["cooldown_seconds"] or 0.0)
        if rid in last_events:
            last_ts, last_iter = last_events[rid]
            if last_iter >= metric_latest["iteration"]:
                continue
            if cooldown > 0 and (now_ts - last_ts) < cooldown:
                continue

        needed_hits = max(1, min(max_hits, int(rule["consecutive_hits"] or 1)))
        if len(series) < needed_hits:
            continue

        cond = rule["condition_type"]
        threshold = float(rule["threshold"])
        all_hit = True
        latest_obs: float | None = None
        latest_base: float | None = None

        for offset in range(needed_hits):
            idx = len(series) - 1 - offset
            if series[idx]["wall_s"] < min_wall or series[idx]["timesteps"] < min_steps:
                all_hit = False
                break
            obs, base = _compute_point_value(series, idx, rule)
            if obs is None or not _matches_cond(obs, cond, threshold):
                all_hit = False
                break
            if offset == 0:
                latest_obs = obs
                latest_base = base

        if not all_hit or latest_obs is None:
            continue

        is_rate = cond in {"rate_gt", "rate_lt", "abs_rate_gt"}
        unit = "/min" if is_rate else ""
        op_label = {
            "gt": ">",
            "lt": "<",
            "rate_gt": "rate >",
            "rate_lt": "rate <",
            "abs_rate_gt": "|rate| >",
        }.get(cond, cond)
        if rule["metric_key"] == "run/eta_seconds" and not is_rate:
            msg = (
                f"{rule['name']}: {run['display_name']} ETA {_fmt_duration(latest_obs)} "
                f"({op_label} {_fmt_duration(threshold)}) at "
                f"{metric_latest['timesteps'] / 1e6:.2f}M steps"
            )
        else:
            msg = (
                f"{rule['name']}: {rule['metric_key']} {op_label} {threshold:g}{unit} "
                f"(observed {latest_obs:.4g}{unit} at iter {metric_latest['iteration']}, "
                f"{metric_latest['timesteps'] / 1e6:.2f}M steps)"
            )
        now_iso = utc_now_iso()
        wh_url = (rule.get("webhook_url") or "").strip() or global_wh

        with db.write_conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO alert_events (
                    rule_id, run_id, metric_key, triggered_at, iteration,
                    timesteps, wall_s, observed_value, baseline_value,
                    message, acknowledged, webhook_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    rid,
                    run_id,
                    rule["metric_key"],
                    now_iso,
                    metric_latest["iteration"],
                    metric_latest["timesteps"],
                    metric_latest["wall_s"],
                    latest_obs,
                    latest_base,
                    msg,
                    "pending" if (wh_url and dispatch_webhooks) else "",
                ),
            )
            ev_id = int(cur.lastrowid)

        ev_dict = {
            "id": ev_id,
            "rule_id": rid,
            "rule_name": rule["name"],
            "condition_type": cond,
            "threshold": threshold,
            "run_id": run_id,
            "run_display_name": run["display_name"],
            "metric_key": rule["metric_key"],
            "triggered_at": now_iso,
            "iteration": metric_latest["iteration"],
            "timesteps": metric_latest["timesteps"],
            "wall_s": metric_latest["wall_s"],
            "observed_value": latest_obs,
            "baseline_value": latest_base,
            "severity": "info" if rule["metric_key"] == "run/eta_seconds" else "warning",
            "message": msg,
            "acknowledged": False,
        }
        triggered_events.append(ev_dict)
        if on_event is not None:
            try:
                on_event(ev_dict)
            except Exception:
                pass

        if wh_url and dispatch_webhooks:
            _dispatch_webhook_async(
                db,
                ev_id,
                wh_url,
                title=f"Agudo Alert · {run['display_name']}",
                message=msg,
                payload=ev_dict,
            )

    return triggered_events
