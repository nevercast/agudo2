"""Tests for strict causal quarantine and secret scrubbing in extract_devlog_context."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from scripts.extract_devlog_context import build_devlog_bundle, scrub_secrets


def _init_temp_git(repo: Path) -> None:
    subprocess.run(["git", "init"], cwd=repo, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "test@agudo.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)

    f = repo / "a.txt"
    f.write_text("day1\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True)
    env1 = {**os.environ, "GIT_AUTHOR_DATE": "2026-12-10T12:00:00+13:00", "GIT_COMMITTER_DATE": "2026-12-10T12:00:00+13:00"}
    subprocess.run(["git", "commit", "-m", "Day10 commit"], cwd=repo, env=env1, check=True, stdout=subprocess.DEVNULL)

    f.write_text("day2\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True)
    env2 = {**os.environ, "GIT_AUTHOR_DATE": "2026-12-12T12:00:00+13:00", "GIT_COMMITTER_DATE": "2026-12-12T12:00:00+13:00"}
    subprocess.run(["git", "commit", "-m", "Day12 future spoiler commit"], cwd=repo, env=env2, check=True, stdout=subprocess.DEVNULL)


def test_causal_quarantine_blocks_future_git_transcript_and_evals(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_temp_git(repo)

    # Create mock brain directory with messages on Dec 10 and future spoiler on Dec 11
    brain = tmp_path / "brain"
    conv = brain / "61a3ec4e-0000-0000-0000-000000000000" / ".system_generated" / "logs"
    conv.mkdir(parents=True)
    records = [
        {
            "step_index": 1,
            "type": "USER_INPUT",
            "created_at": "2026-12-10T01:00:00Z",  # 2026-12-10 14:00 +13:00
            "content": "<USER_REQUEST>Should we test SFL on Dec 10? director_token=SUPERSECRET</USER_REQUEST>",
        },
        {
            "step_index": 2,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-10T01:05:00Z",
            "content": "Running SFL baseline check on Dec 10 before touching anything else.",
            "tool_calls": [
                {
                    "name": "call_mcp_tool",
                    "args": json.dumps(
                        {
                            "ToolName": "director_reply",
                            "Arguments": {"director_token": "TOPSECRET_TOK", "message": "SFL looks promising today."},
                        }
                    ),
                }
            ],
        },
        {
            "step_index": 3,
            "type": "USER_INPUT",
            "created_at": "2026-12-11T05:00:00Z",  # 2026-12-11 18:00 +13:00 (FUTURE)
            "content": "FUTURE SPOILER: Exp 2.7 reached 2161 Elo!",
        },
    ]
    (conv / "transcript.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    # Contemporary eval on Dec 10 vs future eval on Dec 12
    eval_dir = repo / "runs" / "tier2_ablations" / "evals"
    eval_dir.mkdir(parents=True)
    p_dec10 = eval_dir / "eval_dec10.json"
    p_dec10.write_text(json.dumps({"cand": "m10", "ref": "ctrl", "winrate": 0.55, "wins": 11, "draws": 0, "losses": 9}), encoding="utf-8")
    p_dec12 = eval_dir / "eval_dec12_future.json"
    p_dec12.write_text(json.dumps({"cand": "future20b", "ref": "ctrl", "winrate": 0.99, "wins": 20, "draws": 0, "losses": 0}), encoding="utf-8")

    import datetime as dt

    ts_10 = dt.datetime(2026, 12, 10, 18, 0, tzinfo=dt.timezone(dt.timedelta(hours=13))).timestamp()
    ts_12 = dt.datetime(2026, 12, 12, 18, 0, tzinfo=dt.timezone(dt.timedelta(hours=13))).timestamp()
    os.utime(p_dec10, (ts_10, ts_10))
    os.utime(p_dec12, (ts_12, ts_12))

    bundle = build_devlog_bundle("2026-12-10", repo_root=repo, brain_dir=brain, tz_hours=13.0)

    assert "Day10 commit" in bundle
    assert "eval_dec10.json" in bundle
    assert "Should we test SFL on Dec 10?" in bundle
    assert "SFL looks promising today." in bundle

    # Strict quarantine assertions: ZERO future leaks and ZERO secrets
    assert "Day12 future spoiler commit" not in bundle
    assert "FUTURE SPOILER" not in bundle
    assert "eval_dec12_future.json" not in bundle
    assert "SUPERSECRET" not in bundle
    assert "TOPSECRET_TOK" not in bundle


def test_scrub_secrets_redacts_tokens() -> None:
    raw = '{"director_token": "abc-123", "R2_SECRET_ACCESS_KEY": "xyz987"}'
    scrubbed = scrub_secrets(raw)
    assert "abc-123" not in scrubbed
    assert "xyz987" not in scrubbed
    assert "[REDACTED]" in scrubbed
