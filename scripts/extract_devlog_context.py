#!/usr/bin/env python3
"""Time-windowed causal context extractor for `docs/devlog/YYYY-MM-DD.md`.

Strictly slices git commits, local Antigravity conversation transcripts, and
contemporary eval artifacts inside `[YYYY-MM-DD 00:00:00, YYYY-MM-DD 23:59:59]`
in the target timezone so historical devlog entries cannot leak future outcomes.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
from pathlib import Path
from typing import Any

DEFAULT_BRAIN_DIR = Path.home() / ".gemini" / "antigravity" / "brain"

KNOWN_THREAD_ROLES: dict[str, str] = {
    "61a3ec4e": "Research Director / Coordinator",
    "7ffbd6ed": "Gen-5 RL Builder",
    "d0968f6c": "Agudo Live Dashboard",
    "18a4db44": "Discord Integration & MCP Builder",
    "f2ff8f7a": "RocketSim v3 Port",
    "222f52f9": "Cloud GPU Timed-Lease MCP",
    "bf6656d8": "Python Replay Player",
    "5f35b9be": "Manifold & Interp Builder",
    "6f5fd6d3": "Probes & Extrapolation Builder",
    "88672410": "Eval Perf Optimizer",
    "80567715": "Laptop RL & Storage Auditor",
    "070ee60b": "Gen-5 Librarian",
    "ed4f2b0e": "Stage-1 Audit",
    "93f3a2d0": "Senior RL Research Advisor",
    "e852e1f7": "Offline Search-Augmented Distillation",
    "f79f1ee4": "24k RLBot Challenge",
    "8cd63e4c": "Learner Pipeline Speedup",
    "dd4feff7": "ActorGameState & RLBot v5 Obs",
    "4c211e42": "RunPod Training Setup",
}

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r'("director_token"\s*:\s*")[^"]*(")', re.IGNORECASE), r"\1[REDACTED]\2"),
    (re.compile(r'(director_token\s*[=:]\s*)["\']?[^\s,"\'\}]+["\']?', re.IGNORECASE), r"\1[REDACTED]"),
    (
        re.compile(
            r'(["\']?(?:R2_SECRET_ACCESS_KEY|R2_ACCESS_KEY_ID|AGUDO_INGEST_TOKEN|AGUDO_UI_TOKEN|AGUDO_MCP_TOKEN|RUNPOD_API_KEY|VAST_API_KEY|DISCORD_TOKEN)["\']?\s*[=:]\s*["\']?)[^\s,"\'\}\]]+(["\']?)',
            re.IGNORECASE,
        ),
        r"\1[REDACTED]\2",
    ),
)


def scrub_secrets(text: str) -> str:
    """Redact credentials and director tokens from extracted log snippets."""
    out = text
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def day_bounds_utc(date_str: str, tz_hours: float = 13.0) -> tuple[dt.datetime, dt.datetime]:
    """Return `(start_utc, end_utc)` for `YYYY-MM-DD` in fixed offset timezone."""
    day = dt.date.fromisoformat(date_str)
    tz = dt.timezone(dt.timedelta(hours=tz_hours))
    start_local = dt.datetime.combine(day, dt.time.min, tzinfo=tz)
    end_local = dt.datetime.combine(day, dt.time(23, 59, 59, 999999), tzinfo=tz)
    return start_local.astimezone(dt.timezone.utc), end_local.astimezone(dt.timezone.utc)


def parse_iso_utc(raw: str | None) -> dt.datetime | None:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime."""
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(s)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def _clip(text: str, limit: int) -> str:
    cleaned = " ".join(text.strip().split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)] + "..."


def _strip_user_metadata(text: str) -> str:
    text = re.sub(r"<ADDITIONAL_METADATA>.*?</ADDITIONAL_METADATA>", "", text, flags=re.DOTALL)
    text = re.sub(r"</?USER_REQUEST>", "", text)
    text = re.sub(r"<CONTEXT_SUMMARY>.*?</CONTEXT_SUMMARY>", "[PRIOR CONTEXT COMPACTED]", text, flags=re.DOTALL)
    return text.strip()


def extract_git_window(
    repo_root: Path,
    start_utc: dt.datetime,
    end_utc: dt.datetime,
) -> dict[str, Any]:
    """Extract commits inside `[start_utc, end_utc]` and the cutoff HEAD SHA."""
    cutoff_sha = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-list", "-n", "1", f"--before={end_utc.isoformat()}", "HEAD"],
        text=True,
    ).strip()

    log_raw = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo_root),
            "log",
            f"--since={start_utc.isoformat()}",
            f"--until={end_utc.isoformat()}",
            "--reverse",
            "--date=iso",
            "--format=__COMMIT__%H|%ad|%s",
            "--name-only",
        ],
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    commits: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in log_raw.splitlines():
        if line.startswith("__COMMIT__"):
            if cur is not None:
                commits.append(cur)
            sha, date_s, msg = line[len("__COMMIT__") :].split("|", 2)
            cur = {"sha": sha[:7], "full_sha": sha, "date": date_s, "subject": scrub_secrets(msg), "files": []}
        elif cur is not None and line.strip():
            cur["files"].append(line.strip())
    if cur is not None:
        commits.append(cur)

    return {"cutoff_sha": cutoff_sha[:12] if cutoff_sha else "", "commits": commits}


def _load_full_lines(full_path: Path, target_steps: set[int]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    if not target_steps or not full_path.is_file():
        return out
    with full_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            idx = rec.get("step_index")
            if isinstance(idx, int) and idx in target_steps:
                out[idx] = rec
    return out


def _extract_comm_text(rec: dict[str, Any]) -> list[str]:
    """Pull readable outbound messages (`director_reply`, `post_to_topic`, `send_message`) safely."""
    msgs: list[str] = []
    for tc in rec.get("tool_calls") or []:
        name = str(tc.get("name") or "")
        args_raw = tc.get("args")
        if isinstance(args_raw, str):
            try:
                args = json.loads(args_raw)
            except json.JSONDecodeError:
                args = {}
        elif isinstance(args_raw, dict):
            args = args_raw
        else:
            args = {}

        if name == "call_mcp_tool" and args.get("ToolName") in ("director_reply", "post_to_topic"):
            inner = args.get("Arguments") or {}
            txt = str(inner.get("message") or inner.get("content") or "").strip()
            if txt:
                msgs.append(f"[{args.get('ToolName')}] {scrub_secrets(txt)}")
        elif name == "send_message":
            recp = str(args.get("Recipient") or "")[:8]
            txt = str(args.get("Message") or "").strip()
            if txt:
                msgs.append(f"[send_message->{KNOWN_THREAD_ROLES.get(recp, recp)}] {scrub_secrets(txt)}")
    return msgs


def extract_transcript_window(
    brain_dir: Path,
    start_utc: dt.datetime,
    end_utc: dt.datetime,
    *,
    max_entries_per_conv: int = 35,
) -> list[dict[str, Any]]:
    """Extract strictly time-bounded `USER_INPUT` and key `PLANNER_RESPONSE` items."""
    if not brain_dir.is_dir():
        return []

    threads: list[dict[str, Any]] = []
    for t_path in sorted(brain_dir.glob("*/.system_generated/logs/transcript.jsonl")):
        conv_id = t_path.parents[2].name
        short_id = conv_id[:8]
        role = KNOWN_THREAD_ROLES.get(short_id, f"thread_{short_id}")
        full_path = t_path.with_name("transcript_full.jsonl")

        selected: list[dict[str, Any]] = []
        trunc_steps: set[int] = set()

        with t_path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                if not raw.strip():
                    continue
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                ts = parse_iso_utc(rec.get("created_at"))
                if ts is None or ts < start_utc or ts > end_utc:
                    continue
                rtype = rec.get("type")
                if rtype not in ("USER_INPUT", "PLANNER_RESPONSE", "SYSTEM_MESSAGE"):
                    continue
                if rtype == "SYSTEM_MESSAGE":
                    txt = str(rec.get("content") or "")
                    if "sender=" not in txt or "task-" in txt[:120]:
                        continue
                selected.append(rec)
                if rec.get("truncated_fields") and isinstance(rec.get("step_index"), int):
                    trunc_steps.add(rec["step_index"])

        if not selected:
            continue

        full_map = _load_full_lines(full_path, trunc_steps)
        items: list[dict[str, str]] = []
        for rec in selected:
            idx = rec.get("step_index")
            if isinstance(idx, int) and idx in full_map:
                # Re-verify timestamp on hydrated record before accepting any field.
                fts = parse_iso_utc(full_map[idx].get("created_at"))
                if fts is None or fts < start_utc or fts > end_utc:
                    continue
                rec = full_map[idx]

            ts_s = str(rec.get("created_at") or "")
            rtype = rec.get("type")
            if rtype == "USER_INPUT":
                txt = scrub_secrets(_strip_user_metadata(str(rec.get("content") or "")))
                if txt:
                    items.append({"ts": ts_s, "kind": "USER", "text": _clip(txt, 700)})
            elif rtype == "SYSTEM_MESSAGE":
                txt = scrub_secrets(str(rec.get("content") or ""))
                m = re.search(r"sender=([^\s]+).*?content=(.*)$", txt, re.DOTALL)
                if m:
                    sender = KNOWN_THREAD_ROLES.get(m.group(1)[:8], m.group(1)[:16])
                    body = _clip(m.group(2).replace("</SYSTEM_MESSAGE>", ""), 700)
                    items.append({"ts": ts_s, "kind": f"MSG({sender})", "text": body})
            elif rtype == "PLANNER_RESPONSE":
                comms = _extract_comm_text(rec)
                for c in comms:
                    items.append({"ts": ts_s, "kind": "OUTBOUND", "text": _clip(c, 700)})
                body = scrub_secrets(str(rec.get("content") or "").strip())
                if len(body) >= 40:
                    items.append({"ts": ts_s, "kind": "AGENT", "text": _clip(body, 650)})

        if not items:
            continue
        if len(items) > max_entries_per_conv:
            half = max_entries_per_conv // 2
            omitted = len(items) - max_entries_per_conv
            items = (
                items[:half]
                + [{"ts": "-", "kind": "OMITTED", "text": f"... {omitted} mid-day entries omitted for brevity ..."}]
                + items[-(max_entries_per_conv - half) :]
            )
        threads.append({"conv_id": short_id, "role": role, "items": items})
    return threads


def _summarize_eval_payload(data: dict[str, Any]) -> str:
    """Create a concise one-line metric summary from an eval/gauntlet JSON."""
    parts: list[str] = []
    if "by_mode" in data and isinstance(data["by_mode"], dict):
        for m, blk in sorted(data["by_mode"].items()):
            elos = blk.get("bt_elos") or {}
            top = [
                f"{k}={v.get('elo')}±{v.get('se')}"
                for k, v in elos.items()
                if not str(k).startswith("external_") and isinstance(v, dict)
            ]
            if top:
                parts.append(f"{m}: {', '.join(top[:3])}")
    elif "cand" in data and "winrate" in data:
        parts.append(
            f"{data.get('cand')} vs {data.get('ref')} WR={data.get('winrate'):.3f} "
            f"({data.get('wins')}-{data.get('draws')}-{data.get('losses')})"
        )
    elif "bt_elos" in data and isinstance(data["bt_elos"], dict):
        cands = [
            f"{k}={v.get('elo')}"
            for k, v in list(data["bt_elos"].items())[:4]
            if isinstance(v, dict)
        ]
        if cands:
            parts.append(", ".join(cands))
    elif "candidate_names" in data or "summary" in data:
        parts.append(str(data.get("summary") or data.get("candidate_names"))[:180])
    return "; ".join(parts) if parts else f"keys={list(data.keys())[:6]}"


def extract_eval_window(
    repo_root: Path,
    start_utc: dt.datetime,
    end_utc: dt.datetime,
) -> list[dict[str, str]]:
    """Return eval/report JSON files whose mtime lies strictly within `[start_utc, end_utc]`."""
    search_roots = (
        repo_root / "runs" / "tier2_ablations" / "evals",
        repo_root / "runs" / "gauntlet_8anchor_5b_ledger",
        repo_root / "interp" / "outputs",
    )
    out: list[dict[str, str]] = []
    for sroot in search_roots:
        if not sroot.is_dir():
            continue
        for p in sorted(sroot.glob("*.json")):
            mtime_utc = dt.datetime.fromtimestamp(p.stat().st_mtime, tz=dt.timezone.utc)
            if mtime_utc < start_utc or mtime_utc > end_utc:
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            rel = p.relative_to(repo_root).as_posix()
            summary = _summarize_eval_payload(data) if isinstance(data, dict) else "list payload"
            out.append({"path": rel, "mtime_utc": mtime_utc.strftime("%Y-%m-%dT%H:%MZ"), "summary": summary})
    return out


def build_devlog_bundle(
    date_str: str,
    *,
    repo_root: Path = Path("."),
    brain_dir: Path = DEFAULT_BRAIN_DIR,
    tz_hours: float = 13.0,
) -> str:
    """Build a strictly causal Markdown evidence bundle for `date_str`."""
    repo_root = repo_root.resolve()
    start_utc, end_utc = day_bounds_utc(date_str, tz_hours=tz_hours)
    git_info = extract_git_window(repo_root, start_utc, end_utc)
    threads = extract_transcript_window(brain_dir, start_utc, end_utc)
    evals = extract_eval_window(repo_root, start_utc, end_utc)

    lines: list[str] = [
        f"# Causal Devlog Context Bundle — {date_str}",
        f"- **Strict Cutoff Window (UTC):** `{start_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}` .. `{end_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}` (NZDT `YYYY-MM-DD 00:00..23:59`)",
        f"- **Cutoff Git Commit (last <= cutoff):** `{git_info['cutoff_sha'] or 'none'}`",
        "",
        f"## A. Git Commits ({len(git_info['commits'])})",
    ]
    if not git_info["commits"]:
        lines.append("- *(No commits on this date.)*")
    for c in git_info["commits"]:
        files_s = ", ".join(c["files"][:6]) + (" ..." if len(c["files"]) > 6 else "")
        lines.append(f"- `{c['sha']}` ({c['date']}): {c['subject']} | files: {files_s}")

    lines.append("")
    lines.append(f"## B. Contemporary Eval Artifacts ({len(evals)})")
    if not evals:
        lines.append("- *(No dated eval JSON artifacts matched `[start, end]`.)*")
    for ev in evals:
        lines.append(f"- `{ev['path']}` (`{ev['mtime_utc']}`): {ev['summary']}")

    lines.append("")
    lines.append(f"## C. Quarantined Agent & Director Transcripts ({len(threads)} threads)")
    if not threads:
        lines.append("- *(No conversation messages recorded on this date.)*")
    for th in threads:
        lines.append(f"### {th['role']} (`{th['conv_id']}`)")
        for it in th["items"]:
            lines.append(f"- `{it['ts']}` **{it['kind']}**: {it['text']}")

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract strictly causal daily evidence bundle for gen5-devlog.")
    ap.add_argument("--date", required=True, help="Target date YYYY-MM-DD")
    ap.add_argument("--tz-hours", type=float, default=13.0, help="Timezone offset in hours (default +13.0 NZDT)")
    ap.add_argument("--repo-root", type=Path, default=Path("."), help="Repository root")
    ap.add_argument("--brain-dir", type=Path, default=DEFAULT_BRAIN_DIR, help="Antigravity brain logs directory")
    ap.add_argument("--out", type=Path, default=None, help="Optional output markdown file path")
    args = ap.parse_args()

    md = build_devlog_bundle(
        args.date,
        repo_root=args.repo_root,
        brain_dir=args.brain_dir,
        tz_hours=args.tz_hours,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
        print(f"Wrote {len(md)} bytes -> {args.out}")
    else:
        print(md)


if __name__ == "__main__":
    main()
