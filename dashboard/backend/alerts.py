"""Server-side metric alert engine (threshold & per-minute rate-of-change) + webhooks."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any

from dashboard.backend.db import TelemetryDB, utc_now_iso

VALID_CONDITIONS = {"gt", "lt", "rate_gt", "rate_lt", "abs_rate_gt"}
VALID_SCOPES = {"all", "group", "run"}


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


def evaluate_alerts_for_run(
    db: TelemetryDB,
    run_id: str,
    default_webhook_url: str = "",
    *,
    dispatch_webhooks: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate all enabled rules against the latest points of `run_id`."""
    with db.read_conn() as conn:
        run_row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not run_row:
            return []
        run = dict(run_row)
        rules = [
            dict(r)
            for r in conn.execute("SELECT * FROM alert_rules WHERE enabled = 1").fetchall()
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
        series = [pt for pt in recent if _extract_metric(pt, mkey) is not None]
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
            "run_id": run_id,
            "metric_key": rule["metric_key"],
            "triggered_at": now_iso,
            "iteration": metric_latest["iteration"],
            "timesteps": metric_latest["timesteps"],
            "wall_s": metric_latest["wall_s"],
            "observed_value": latest_obs,
            "baseline_value": latest_base,
            "message": msg,
            "acknowledged": False,
        }
        triggered_events.append(ev_dict)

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
