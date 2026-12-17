"""Comprehensive tests for Agudo Telemetry Dashboard v2 (SQLite + Ingest + Elo + Alerts)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from dashboard.backend.alerts import evaluate_run_state_alerts, format_webhook_request
from dashboard.backend.app import create_app
from dashboard.backend.config import ServerConfig
from dashboard.backend.elo import fit_regularized_bt_elo


def _make_client(
    tmp_path: Path,
    *,
    ingest_token: str = "secret-ingest",
    ui_token: str = "",
    seed_default_rules: bool = False,
    stale_seconds: int = 180,
) -> TestClient:
    cfg = ServerConfig(
        db_path=tmp_path / "telemetry.sqlite",
        ingest_token=ingest_token,
        ui_token=ui_token,
        cookie_secret="test-cookie-secret",
        default_webhook_url="",
        stale_seconds=stale_seconds,
    )
    app = create_app(
        config=cfg,
        seed_default_rules=seed_default_rules,
        start_monitor=False,
    )
    return TestClient(app)


def _ingest_headers(token: str = "secret-ingest") -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_ingest_and_ui_auth(tmp_path: Path) -> None:
    client = _make_client(tmp_path, ingest_token="tok-in", ui_token="pass-ui")

    # Health is always public
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["version"] == "2.0"

    # Ingest rejects missing or wrong token
    assert client.post("/api/v1/ingest/runs/start", json={"run_id": "r1"}).status_code == 401
    assert (
        client.post(
            "/api/v1/ingest/runs/start",
            json={"run_id": "r1"},
            headers=_ingest_headers("wrong"),
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/v1/ingest/runs/start",
            json={"run_id": "r1"},
            headers=_ingest_headers("tok-in"),
        ).status_code
        == 200
    )

    # UI auth blocks reads until passphrase login
    st = client.get("/api/v1/auth/status").json()
    assert st["ui_auth_enabled"] is True
    assert st["authenticated"] is False
    assert client.get("/api/v1/runs").status_code == 401

    assert client.post("/api/v1/auth/login", json={"passphrase": "bad"}).status_code == 401
    r_login = client.post("/api/v1/auth/login", json={"passphrase": "pass-ui"})
    assert r_login.status_code == 200
    assert "agudo_session" in r_login.cookies

    assert client.get("/api/v1/auth/status").json()["authenticated"] is True
    r_runs = client.get("/api/v1/runs")
    assert r_runs.status_code == 200
    assert len(r_runs.json()["runs"]) == 1

    # Logout clears session
    assert client.post("/api/v1/auth/logout").status_code == 200
    assert client.get("/api/v1/runs").status_code == 401


def test_runs_scratch_budget_and_compare_config_diff(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    hdr = _ingest_headers()

    # Two sibling experiment arms + one scratch run
    base_cfg = {
        "total_timesteps": 100_000_000,
        "max_wall_seconds": 3600,
        "ppo": {"actor_lr": 3e-4, "epochs": 2, "critic_epochs": 2},
    }
    arm_b_cfg = {
        "total_timesteps": 100_000_000,
        "max_wall_seconds": 3600,
        "ppo": {"actor_lr": 3e-4, "epochs": 3, "critic_epochs": 4},
    }

    r1 = client.post(
        "/api/v1/ingest/runs/start",
        headers=hdr,
        json={"run_id": "gen4_phasec_arm_a", "gpu_name": "RTX 4090", "config": base_cfg},
    )
    assert r1.status_code == 200
    assert r1.json()["experiment_group"] == "gen4_phasec"

    r2 = client.post(
        "/api/v1/ingest/runs/start",
        headers=hdr,
        json={"run_id": "gen4_phasec_arm_b", "gpu_name": "RTX 4090", "config": arm_b_cfg},
    )
    assert r2.status_code == 200
    assert r2.json()["experiment_group"] == "gen4_phasec"

    client.post(
        "/api/v1/ingest/runs/start",
        headers=hdr,
        json={"run_id": "_tmp_smoke_test", "config": {"total_timesteps": 50_000}},
    )

    # Scratch hidden by default
    listed = client.get("/api/v1/runs").json()
    assert [r["run_id"] for r in listed["runs"]] == ["gen4_phasec_arm_b", "gen4_phasec_arm_a"] or set(
        r["run_id"] for r in listed["runs"]
    ) == {"gen4_phasec_arm_a", "gen4_phasec_arm_b"}
    assert listed["scratch_hidden_count"] == 1

    listed_all = client.get("/api/v1/runs?include_scratch=true").json()
    assert len(listed_all["runs"]) == 3

    # Ingest metrics on both arms
    for rid, sps in [("gen4_phasec_arm_a", 4000.0), ("gen4_phasec_arm_b", 4200.0)]:
        rows = [
            {
                "iteration": i,
                "timesteps": float(i * 100_000),
                "wall_s": float(i * 600),
                "perf/overall_sps": sps,
                "ppo/ev_sparse": 0.4 + 0.05 * i,
                "ppo/approx_kl": 0.015,
                "ppo/entropy": 1.2 - 0.02 * i,
                "league/main_winrate_vs_zoo": 0.55 + 0.03 * i,
            }
            for i in range(1, 5)
        ]
        res = client.post(
            f"/api/v1/ingest/runs/{rid}/metrics",
            headers=hdr,
            json={"rows": rows, "dispatch_webhooks": False},
        )
        assert res.status_code == 200
        assert res.json()["ingested"] == 4

    # Compare returns both series + automatic config diff
    cmp = client.get("/api/v1/runs/compare?run_ids=gen4_phasec_arm_a,gen4_phasec_arm_b").json()
    assert cmp["run_ids"] == ["gen4_phasec_arm_a", "gen4_phasec_arm_b"]
    diff_keys = {d["key"]: d["values"] for d in cmp["config_diff"]}
    assert "ppo.epochs" in diff_keys
    assert diff_keys["ppo.epochs"]["gen4_phasec_arm_a"] == 2
    assert diff_keys["ppo.epochs"]["gen4_phasec_arm_b"] == 3
    assert "ppo.critic_epochs" in diff_keys
    assert "ppo.actor_lr" not in diff_keys

    # Wall budget (3600s) is binding over step budget (100M steps at 4200 sps = ~23800s)
    summary_b = cmp["runs"]["gen4_phasec_arm_b"]["summary"]
    assert summary_b["progress_basis"] == "wall"
    assert abs(summary_b["progress_pct"] - (2400.0 / 3600.0 * 100.0)) < 0.5
    assert abs(summary_b["eta_seconds"] - 1200.0) < 1.0

    # Patch run metadata
    patch_r = client.patch(
        "/api/v1/runs/gen4_phasec_arm_b",
        json={"display_name": "Arm B (3ep)", "tags": ["gen4", "winner"]},
    )
    assert patch_r.status_code == 200
    after = {r["run_id"]: r for r in client.get("/api/v1/runs").json()["runs"]}
    assert after["gen4_phasec_arm_b"]["display_name"] == "Arm B (3ep)"
    assert after["gen4_phasec_arm_b"]["tags"] == ["gen4", "winner"]


def test_league_untested_and_opponent_history(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    hdr = _ingest_headers()

    client.post(
        "/api/v1/ingest/runs/start",
        headers=hdr,
        json={
            "run_id": "gen4_arm_b",
            "config": {"league": {"pfsp_mode": "matchmaking", "pfsp_target_winrate": 0.40}},
        },
    )
    client.post(
        "/api/v1/ingest/runs/gen4_arm_b/metrics",
        headers=hdr,
        json={
            "rows": [
                {"iteration": 10, "timesteps": 5_000_000, "wall_s": 1000},
                {"iteration": 20, "timesteps": 10_000_000, "wall_s": 2000},
            ],
            "dispatch_webhooks": False,
        },
    )

    # Snapshot at iter 10 & iter 20 with an untested opponent
    for it, wr_necto, games_necto in [(10, 0.42, 40), (20, 0.58, 90)]:
        r = client.post(
            "/api/v1/ingest/runs/gen4_arm_b/zoo",
            headers=hdr,
            json={
                "iteration": it,
                "wall_s": float(it * 100),
                "entries": [
                    {
                        "entry_id": "seed_necto",
                        "step": 0,
                        "kind": "seed",
                        "games": games_necto,
                        "wins": int(games_necto * wr_necto),
                        "losses": games_necto - int(games_necto * wr_necto),
                        "goals_for": games_necto * 2,
                        "goals_against": games_necto,
                        "ema_winrate": wr_necto,
                    },
                    {
                        "entry_id": "untested_opp",
                        "step": 0,
                        "kind": "external",
                        "games": 0,
                        "wins": 0,
                        "losses": 0,
                        "goals_for": 0,
                        "goals_against": 0,
                        "ema_winrate": 0.5,
                    },
                ],
            },
        )
        assert r.status_code == 200

    league = client.get("/api/v1/runs/gen4_arm_b/league").json()
    assert league["snapshot_count"] == 2
    by_id = {e["entry_id"]: e for e in league["entries"]}
    assert by_id["untested_opp"]["status"] == "untested"
    assert by_id["untested_opp"]["ema_winrate"] is None
    # Mean winrate must exclude untested entry (so exactly 0.58, not (0.58+0.5)/2)
    assert abs(league["summary"]["mean_winrate"] - 0.58) < 1e-6
    # PFSP weights normalized to 1.0
    assert abs(sum(e["pfsp_weight"] for e in league["entries"]) - 1.0) < 1e-6

    # Opponent winrate history over time
    hist = client.get("/api/v1/runs/gen4_arm_b/league/history?entry_id=seed_necto").json()
    assert len(hist["points"]) == 2
    assert hist["points"][0]["run_timesteps"] == 5_000_000
    assert abs(hist["points"][0]["ema_winrate"] - 0.42) < 1e-6
    assert hist["points"][1]["run_timesteps"] == 10_000_000
    assert abs(hist["points"][1]["ema_winrate"] - 0.58) < 1e-6

    # Multi-run League compare + overlaid opponent history
    client.post("/api/v1/ingest/runs/start", headers=hdr, json={"run_id": "gen4_arm_a"})
    client.post(
        "/api/v1/ingest/runs/gen4_arm_a/metrics",
        headers=hdr,
        json={
            "rows": [
                {"iteration": 10, "timesteps": 4_000_000, "wall_s": 1000},
                {"iteration": 20, "timesteps": 8_000_000, "wall_s": 2000},
            ],
            "dispatch_webhooks": False,
        },
    )
    client.post(
        "/api/v1/ingest/runs/gen4_arm_a/zoo",
        headers=hdr,
        json={
            "iteration": 20,
            "wall_s": 2000.0,
            "entries": [
                {
                    "entry_id": "seed_necto",
                    "step": 0,
                    "kind": "seed",
                    "games": 60,
                    "wins": 24,
                    "losses": 36,
                    "goals_for": 80,
                    "goals_against": 110,
                    "ema_winrate": 0.38,
                },
                {
                    "entry_id": "hist_arm_a_only",
                    "step": 2_000_000,
                    "kind": "historical",
                    "games": 30,
                    "wins": 21,
                    "losses": 9,
                    "goals_for": 60,
                    "goals_against": 35,
                    "ema_winrate": 0.70,
                },
            ],
        },
    )

    lcmp = client.get("/api/v1/league/compare?run_ids=gen4_arm_b,gen4_arm_a").json()
    assert lcmp["run_ids"] == ["gen4_arm_b", "gen4_arm_a"]
    # Shared opponent `seed_necto` comes first with mean_winrate = (0.58 + 0.38) / 2 = 0.48
    assert lcmp["opponents"][0]["entry_id"] == "seed_necto"
    assert lcmp["opponents"][0]["shared_count"] == 2
    assert abs(lcmp["opponents"][0]["mean_winrate"] - 0.48) < 1e-6
    untested_row = next(o for o in lcmp["opponents"] if o["entry_id"] == "untested_opp")
    assert untested_row["mean_winrate"] is None
    assert untested_row["by_run"]["gen4_arm_b"]["ema_winrate"] is None

    hcmp = client.get(
        "/api/v1/league/history/compare?run_ids=gen4_arm_b,gen4_arm_a&entry_id=seed_necto"
    ).json()
    assert len(hcmp["series"]["gen4_arm_b"]) == 2
    assert len(hcmp["series"]["gen4_arm_a"]) == 1
    assert hcmp["series"]["gen4_arm_a"][0]["run_timesteps"] == 8_000_000


def test_lineage_multi_root_dag(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    hdr = _ingest_headers()

    sl_hash = "aa" * 32
    warmup_hash = "bb" * 32
    arm_a_hash = "cc" * 32
    island_hash = "dd" * 32

    client.post(
        "/api/v1/ingest/checkpoints",
        headers=hdr,
        json={"policy_hash": sl_hash, "name": "gen4_sl_base@0m", "kind": "sl_warmstart", "step": 0},
    )
    client.post(
        "/api/v1/ingest/runs/start",
        headers=hdr,
        json={
            "run_id": "gen4_warmup",
            "parent_policy_hash": sl_hash,
            "parent_relation": "init_actor",
        },
    )
    client.post(
        "/api/v1/ingest/checkpoints",
        headers=hdr,
        json={
            "policy_hash": warmup_hash,
            "run_id": "gen4_warmup",
            "name": "gen4_warmup@6m",
            "step": 6_000_000,
            "parent_policy_hash": sl_hash,
        },
    )
    client.post(
        "/api/v1/ingest/runs/start",
        headers=hdr,
        json={
            "run_id": "gen4_arm_a",
            "parent_policy_hash": warmup_hash,
            "parent_relation": "resume",
        },
    )
    client.post(
        "/api/v1/ingest/checkpoints",
        headers=hdr,
        json={
            "policy_hash": arm_a_hash,
            "run_id": "gen4_arm_a",
            "name": "gen4_arm_a@50m",
            "step": 50_000_000,
        },
    )
    client.post(
        "/api/v1/ingest/runs/start",
        headers=hdr,
        json={"run_id": "gen2_island"},
    )
    client.post(
        "/api/v1/ingest/checkpoints",
        headers=hdr,
        json={"policy_hash": island_hash, "run_id": "gen2_island", "name": "gen2@750m", "step": 750_000_000},
    )

    dag = client.get("/api/v1/lineage").json()
    node_ids = {n["id"] for n in dag["nodes"]}
    assert f"cp:{sl_hash}" in node_ids
    assert "run:gen4_warmup" in node_ids
    assert "run:gen4_arm_a" in node_ids
    assert "run:gen2_island" in node_ids

    edges = {(e["source"], e["target"]) for e in dag["edges"]}
    assert (f"cp:{sl_hash}", "run:gen4_warmup") in edges
    assert ("run:gen4_warmup", "run:gen4_arm_a") in edges

    island_node = next(n for n in dag["nodes"] if n["id"] == "run:gen2_island")
    assert island_node["parent_node_id"] is None


def test_regularized_bt_elo_and_benchmarks(tmp_path: Path) -> None:
    # Direct unit test: 100% sweep and 0% loss stay finite with well-behaved CIs
    matches = [
        {"policy_a_hash": "cand", "policy_b_hash": "weak_anchor", "games": 16, "a_points": 16.0},
        {"policy_a_hash": "cand", "policy_b_hash": "mid_anchor", "games": 16, "a_points": 10.0},
        {"policy_a_hash": "cand", "policy_b_hash": "strong_anchor", "games": 16, "a_points": 0.0},
        {"policy_a_hash": "mid_anchor", "policy_b_hash": "weak_anchor", "games": 16, "a_points": 14.0},
        {"policy_a_hash": "strong_anchor", "policy_b_hash": "mid_anchor", "games": 16, "a_points": 15.0},
    ]
    res = fit_regularized_bt_elo(matches, anchor_hash="weak_anchor", anchor_elo=1000.0)
    assert abs(res["weak_anchor"]["elo"] - 1000.0) < 1e-6
    assert res["weak_anchor"]["elo"] < res["mid_anchor"]["elo"] < res["cand"]["elo"] < res["strong_anchor"]["elo"]
    for p, info in res.items():
        assert 500.0 < info["elo"] < 3000.0
        assert info["standard_error"] < 300.0
        assert info["lower_95"] <= info["elo"] <= info["upper_95"]

    # End-to-end benchmarks API
    client = _make_client(tmp_path)
    hdr = _ingest_headers()

    client.post("/api/v1/ingest/runs/start", headers=hdr, json={"run_id": "run_x"})
    client.post(
        "/api/v1/ingest/evals/matches",
        headers=hdr,
        json={
            "checkpoints": [
                {"policy_hash": "p_x50", "run_id": "run_x", "name": "run_x@50M", "step": 50_000_000, "kind": "checkpoint"},
                {"policy_hash": "p_y50", "name": "baseline@50M", "step": 50_000_000, "kind": "checkpoint"},
                {"policy_hash": "a_nexto", "name": "external_nexto", "kind": "external"},
                {"policy_hash": "a_necto", "name": "external_necto", "kind": "external"},
            ],
            "matches": [
                {
                    "dedup_key": "m1",
                    "policy_a_hash": "p_x50",
                    "policy_b_hash": "a_nexto",
                    "mode": "1v1",
                    "suite_id": "gauntlet_4anchor_v1",
                    "eval_kind": "gauntlet",
                    "games": 16,
                    "a_points": 15.0,
                    "b_points": 1.0,
                    "a_goals": 45,
                    "b_goals": 10,
                    "a_ko_goals": 12,
                    "a_open_goals": 33,
                    "b_ko_goals": 3,
                    "b_open_goals": 7,
                },
                {
                    "dedup_key": "m2",
                    "policy_a_hash": "p_x50",
                    "policy_b_hash": "a_necto",
                    "mode": "1v1",
                    "suite_id": "gauntlet_4anchor_v1",
                    "eval_kind": "gauntlet",
                    "games": 16,
                    "a_points": 10.0,
                    "b_points": 6.0,
                    "a_goals": 30,
                    "b_goals": 22,
                    "a_ko_goals": 8,
                    "a_open_goals": 22,
                    "b_ko_goals": 5,
                    "b_open_goals": 17,
                },
                {
                    "dedup_key": "m3",
                    "policy_a_hash": "p_x50",
                    "policy_b_hash": "p_y50",
                    "mode": "1v1",
                    "suite_id": "h2h_v1",
                    "eval_kind": "h2h",
                    "games": 32,
                    "a_points": 22.0,
                    "b_points": 10.0,
                    "a_goals": 64,
                    "b_goals": 40,
                },
                {
                    "dedup_key": "m2v2",
                    "policy_a_hash": "p_x50",
                    "policy_b_hash": "a_nexto",
                    "mode": "2v2",
                    "suite_id": "gauntlet_4anchor_v1",
                    "eval_kind": "gauntlet",
                    "games": 16,
                    "a_points": 10.0,
                    "b_points": 6.0,
                    "a_goals": 32,
                    "b_goals": 20,
                },
            ],
        },
    )
    client.post(
        "/api/v1/ingest/evals/diag",
        headers=hdr,
        json={
            "checkpoint": {"policy_hash": "p_x50", "run_id": "run_x", "name": "run_x@50M", "step": 50_000_000},
            "mode": "1v1",
            "deterministic": True,
            "probes": [
                {
                    "dedup_key": "d1",
                    "opponent": "necto",
                    "mean_speed": 1410.0,
                    "sup_pct": 21.5,
                    "bst_pct": 44.0,
                    "air_pct": 14.0,
                    "high_air_pct": 3.5,
                    "aerial_touches_z250": 5,
                    "mean_touch_dv": 660.0,
                    "goals_for": 3,
                    "goals_against": 2,
                }
            ],
        },
    )

    bm = client.get("/api/v1/benchmarks?mode=1v1").json()
    names = {row["name"] for row in bm["leaderboard"]}
    assert "run_x@50M" in names
    assert "external_nexto" in names
    assert bm["elo_anchor"] == "external_nexto"
    assert abs(bm["elo_anchor_rating"] - 1102.0) < 1e-6
    nexto_row = next(r for r in bm["leaderboard"] if r["name"] == "external_nexto")
    assert abs(nexto_row["elo"] - 1102.0) < 1e-6

    bm_2v2 = client.get("/api/v1/benchmarks?mode=2v2").json()
    assert abs(bm_2v2["elo_anchor_rating"] - 1596.0) < 1e-6
    nexto_2v2 = next(r for r in bm_2v2["leaderboard"] if r["name"] == "external_nexto")
    assert abs(nexto_2v2["elo"] - 1596.0) < 1e-6

    rx = next(r for r in bm["leaderboard"] if r["name"] == "run_x@50M")
    assert rx["anchor_winrates"]["a_nexto"]["ko_for"] == 12
    assert rx["anchor_winrates"]["a_nexto"]["open_for"] == 33
    assert len(bm["h2h"]) == 1
    assert bm["h2h"][0]["a"] == "run_x@50M"
    assert bm["h2h"][0]["elo_diff_a_minus_b"] > 0
    assert len(bm["diag_summaries"]) == 1
    assert bm["diag_summaries"][0]["mean_speed"] == 1410.0

    # Filter by run_ids keeps anchors + run_x checkpoints, excludes baseline@50M
    bm_f = client.get("/api/v1/benchmarks?mode=1v1&run_ids=run_x").json()
    f_names = {r["name"] for r in bm_f["leaderboard"]}
    assert "run_x@50M" in f_names
    assert "baseline@50M" not in f_names
    assert "external_necto" in f_names


def test_alerts_threshold_rate_grace_cooldown_and_webhooks(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    hdr = _ingest_headers()

    client.post("/api/v1/ingest/runs/start", headers=hdr, json={"run_id": "run_alert"})

    # Rule 1: Threshold KL > 0.05 with 120s grace, 2 consecutive hits, 600s cooldown
    r_rule1 = client.post(
        "/api/v1/alerts/rules",
        json={
            "name": "KL Spike",
            "metric_key": "ppo/approx_kl",
            "condition_type": "gt",
            "threshold": 0.05,
            "min_elapsed_seconds": 120,
            "consecutive_hits": 2,
            "cooldown_seconds": 600,
        },
    )
    assert r_rule1.status_code == 200

    # Rule 2: Per-minute rate drop in EV: rate_lt -0.05/min over 120s window
    r_rule2 = client.post(
        "/api/v1/alerts/rules",
        json={
            "name": "EV Collapse Rate",
            "metric_key": "ppo/ev_sparse",
            "condition_type": "rate_lt",
            "threshold": -0.05,
            "window_seconds": 120,
            "min_elapsed_seconds": 60,
            "consecutive_hits": 1,
            "cooldown_seconds": 600,
        },
    )
    assert r_rule2.status_code == 200

    # Step 1: inside grace period (wall_s = 60) with high KL -> must NOT fire KL rule
    res1 = client.post(
        "/api/v1/ingest/runs/run_alert/metrics",
        headers=hdr,
        json={
            "dispatch_webhooks": False,
            "rows": [
                {"iteration": 1, "timesteps": 100_000, "wall_s": 30, "ppo/approx_kl": 0.08, "ppo/ev_sparse": 0.70},
                {"iteration": 2, "timesteps": 200_000, "wall_s": 60, "ppo/approx_kl": 0.09, "ppo/ev_sparse": 0.70},
            ],
        },
    ).json()
    assert res1["alerts_triggered"] == 0

    # Step 2: past grace (wall_s=150), only 1 hit past grace -> still 0 for KL (needs 2 consecutive past grace)
    res2 = client.post(
        "/api/v1/ingest/runs/run_alert/metrics",
        headers=hdr,
        json={
            "dispatch_webhooks": False,
            "rows": [
                {"iteration": 3, "timesteps": 300_000, "wall_s": 150, "ppo/approx_kl": 0.08, "ppo/ev_sparse": 0.69},
            ],
        },
    ).json()
    assert res2["alerts_triggered"] == 0

    # Step 3: 2nd consecutive KL hit past grace AND sharp EV drop (-0.25 over 2.0 min = -0.125/min < -0.05/min)
    res3 = client.post(
        "/api/v1/ingest/runs/run_alert/metrics",
        headers=hdr,
        json={
            "dispatch_webhooks": False,
            "rows": [
                {"iteration": 4, "timesteps": 400_000, "wall_s": 180, "ppo/approx_kl": 0.09, "ppo/ev_sparse": 0.45},
            ],
        },
    ).json()
    assert res3["alerts_triggered"] == 2

    # Step 4: immediate next iteration should be suppressed by cooldown
    res4 = client.post(
        "/api/v1/ingest/runs/run_alert/metrics",
        headers=hdr,
        json={
            "dispatch_webhooks": False,
            "rows": [
                {"iteration": 5, "timesteps": 500_000, "wall_s": 210, "ppo/approx_kl": 0.11, "ppo/ev_sparse": 0.30},
            ],
        },
    ).json()
    assert res4["alerts_triggered"] == 0

    evs = client.get("/api/v1/alerts/events").json()
    assert evs["unread_count"] == 2
    assert any("/min" in e["message"] for e in evs["events"])

    # Alert markers appear in /runs/compare
    cmp = client.get("/api/v1/runs/compare?run_ids=run_alert").json()
    assert len(cmp["runs"]["run_alert"]["alert_markers"]) == 2

    # Ack one then ack-all
    ev_id = evs["events"][0]["id"]
    client.post(f"/api/v1/alerts/events/{ev_id}/ack")
    assert client.get("/api/v1/alerts/events").json()["unread_count"] == 1
    client.post("/api/v1/alerts/events/ack-all")
    assert client.get("/api/v1/alerts/events").json()["unread_count"] == 0

    # Webhook payload formatting checks
    d_body, d_hdrs = format_webhook_request(
        "https://discord.com/api/webhooks/123/abc",
        title="Agudo Alert",
        message="KL spiked",
        payload={"run_id": "r1"},
    )
    assert "content" in json.loads(d_body.decode("utf-8"))
    assert d_hdrs["Content-Type"] == "application/json"

    n_body, n_hdrs = format_webhook_request(
        "https://ntfy.sh/agudo-alerts",
        title="Agudo Alert",
        message="KL spiked",
        payload={"run_id": "r1"},
    )
    assert n_body == b"KL spiked"
    assert n_hdrs["Title"] == "Agudo Alert"


def test_settings_and_online_sqlite_backup(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    hdr = _ingest_headers()

    client.post("/api/v1/ingest/runs/start", headers=hdr, json={"run_id": "backup_run"})
    saved = client.post(
        "/api/v1/settings",
        json={"default_webhook_url": "https://ntfy.sh/agudo-test", "elo_anchor_name": "necto"},
    ).json()
    assert saved["default_webhook_url"] == "https://ntfy.sh/agudo-test"
    assert saved["elo_anchor_name"] == "necto"

    # Admin backup (Bearer auth) and UI backup both produce valid SQLite files containing backup_run
    for url, extra_hdr in [
        ("/api/v1/admin/backup", hdr),
        ("/api/v1/backup", {}),
    ]:
        r = client.get(url, headers=extra_hdr)
        assert r.status_code == 200
        assert r.content[:16] == b"SQLite format 3\x00"
        snap_path = tmp_path / f"check_{url.split('/')[-2]}.sqlite"
        snap_path.write_bytes(r.content)
        conn = sqlite3.connect(str(snap_path))
        try:
            row = conn.execute("SELECT run_id FROM runs WHERE run_id = 'backup_run'").fetchone()
            assert row is not None and row[0] == "backup_run"
        finally:
            conn.close()


def test_diag_probes_action_similarity_and_closest_bot(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    hdr = _ingest_headers()

    payload = {
        "checkpoint": {
            "policy_hash": "hash_sim_2b",
            "name": "agudo@2B",
            "run_id": "run_sim",
            "step": 2_000_000_000,
        },
        "mode": "1v1",
        "deterministic": True,
        "probes": [
            {
                "opponent": "external_nexto",
                "seconds": 120.0,
                "goals_for": 4,
                "goals_against": 5,
                "mean_speed": 1400.0,
                "supersonic_pct": 7.5,
                "boost_act_pct": 21.0,
                "air_pct": 29.0,
                "high_air_pct": 2.5,
                "aerial_touches_z250": 3,
                "mean_touch_dv": 1950.0,
                "action_exact8_pct": 34.5,
                "action_axis_pct": 78.4,
                "action_l1_sim_pct": 88.3,
            },
            {
                "opponent": "external_necto",
                "seconds": 120.0,
                "goals_for": 6,
                "goals_against": 2,
                "mean_speed": 1360.0,
                "supersonic_pct": 6.0,
                "boost_act_pct": 19.5,
                "air_pct": 28.0,
                "high_air_pct": 2.0,
                "aerial_touches_z250": 2,
                "mean_touch_dv": 1910.0,
                "action_exact8_pct": 36.2,
                "action_axis_pct": 79.1,
                "action_l1_sim_pct": 88.1,
            },
        ],
    }
    res = client.post("/api/v1/ingest/evals/diag", headers=hdr, json=payload)
    assert res.status_code == 200 and res.json()["ingested"] == 2

    bm = client.get("/api/v1/benchmarks?mode=1v1").json()
    assert len(bm["diag_summaries"]) == 1
    s = bm["diag_summaries"][0]
    assert s["closest_bot"] == "necto"
    assert abs(s["closest_exact8_pct"] - 36.2) < 1e-6
    assert abs(s["closest_l1_sim_pct"] - 88.1) < 1e-6
    by_opp = {p["opponent"]: p for p in bm["diag_probes"]}
    assert abs(by_opp["external_nexto"]["action_exact8_pct"] - 34.5) < 1e-6
    assert abs(by_opp["external_nexto"]["action_l1_sim_pct"] - 88.3) < 1e-6


def test_compare_extracts_latest_hardware_summary_and_alerts(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    hdr = _ingest_headers()

    client.post(
        "/api/v1/ingest/runs/start",
        headers=hdr,
        json={"run_id": "hw_run_1", "gpu_name": "NVIDIA GeForce RTX 5090"},
    )
    # Create an alert rule on hw/gpu_temp_c
    rule_r = client.post(
        "/api/v1/alerts/rules",
        json={
            "name": "GPU Thermal High",
            "metric_key": "hw/gpu_temp_c",
            "condition_type": "gt",
            "threshold": 80.0,
            "min_elapsed_seconds": 0,
            "min_steps": 0,
            "consecutive_hits": 1,
            "cooldown_seconds": 60,
        },
    )
    assert rule_r.status_code == 200

    # Row 1 & 2 carry sparse hw/* snapshots; row 3 has only RL metrics
    rows = [
        {
            "iteration": 1,
            "timesteps": 100_000,
            "wall_s": 5.0,
            "perf/overall_sps": 320_000.0,
            "hw/gpu_util_pct": 82.0,
            "hw/gpu_power_w": 410.0,
            "hw/gpu_power_limit_w": 575.0,
            "hw/gpu_power_pct": 71.3,
            "hw/gpu_clock_mhz": 2820.0,
            "hw/gpu_temp_c": 65.0,
            "hw/cpu_util_pct": 94.0,
            "hw/cpu_cores": 16.0,
            "hw/cpu_cores_active": 15.0,
        },
        {
            "iteration": 2,
            "timesteps": 200_000,
            "wall_s": 10.0,
            "perf/overall_sps": 315_000.0,
            "hw/gpu_util_pct": 86.0,
            "hw/gpu_power_w": 445.0,
            "hw/gpu_power_limit_w": 575.0,
            "hw/gpu_power_pct": 77.4,
            "hw/gpu_clock_mhz": 2865.0,
            "hw/gpu_temp_c": 83.0,
            "hw/cpu_util_pct": 96.5,
            "hw/cpu_cores": 16.0,
            "hw/cpu_cores_active": 15.4,
        },
        {
            "iteration": 3,
            "timesteps": 300_000,
            "wall_s": 12.0,
            "perf/overall_sps": 318_000.0,
        },
    ]
    res = client.post(
        "/api/v1/ingest/runs/hw_run_1/metrics",
        headers=hdr,
        json={"rows": rows, "dispatch_webhooks": False},
    )
    assert res.status_code == 200
    assert res.json()["alerts_triggered"] == 1

    cmp = client.get("/api/v1/runs/compare?run_ids=hw_run_1").json()
    hw = cmp["runs"]["hw_run_1"]["summary"]["hardware"]
    assert hw["hw/gpu_power_w"] == 445.0
    assert hw["hw/gpu_clock_mhz"] == 2865.0
    assert hw["hw/gpu_temp_c"] == 83.0
    assert hw["hw/cpu_util_pct"] == 96.5
    assert hw["hw/cpu_cores_active"] == 15.4


def test_exit_phase_merges_without_clobbering_ppo_and_pins_on_downsample(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    hdr = _ingest_headers()

    client.post(
        "/api/v1/ingest/runs/start",
        headers=hdr,
        json={
            "run_id": "exit_merge_run",
            "config": {"exit": {"enabled": True, "max_phases": 4, "min_accept_winrate": 0.45}},
        },
    )

    # Ingest 80 PPO rows; iter 20 gets exit_phase in the SAME batch, iter 60 gets exit_phase in a SECOND request
    batch1 = []
    for i in range(1, 81):
        batch1.append(
            {
                "iteration": i,
                "timesteps": float(i * 100_000),
                "wall_s": float(i * 2.0),
                "perf/overall_sps": 190_000.0,
                "ppo/ev_sparse": 0.80,
                "ppo/entropy": 2.40,
            }
        )
        if i == 20:
            batch1.append(
                {
                    "event": "exit_phase",
                    "iteration": 20,
                    "timesteps": 2_000_000.0,
                    "wall_s": 85.0,
                    "exit/round": 1.0,
                    "exit/step": 2_000_000.0,
                    "exit/accepted": 1.0,
                    "exit/rolled_back": 0.0,
                    "exit/h2h_win_rate": 0.57,
                    "exit/h2h_games": 30.0,
                    "exit/search_mean_q_gain": 0.032,
                    "exit/roots_collected": 8192.0,
                    "exit/roots_kept": 6144.0,
                    "exit/keep_rate": 0.75,
                    "exit/refine_kl_anchor_end": 0.018,
                    "exit/time_total_s": 45.0,
                }
            )
    r1 = client.post(
        "/api/v1/ingest/runs/exit_merge_run/metrics",
        headers=hdr,
        json={"rows": batch1, "dispatch_webhooks": False},
    )
    assert r1.status_code == 200

    # Separate HTTP request with exit_phase colliding on existing PPO iter 60
    r2 = client.post(
        "/api/v1/ingest/runs/exit_merge_run/metrics",
        headers=hdr,
        json={
            "rows": [
                {
                    "event": "exit_phase",
                    "iteration": 60,
                    "timesteps": 6_000_000.0,
                    "wall_s": 165.0,
                    "exit/round": 2.0,
                    "exit/step": 6_000_000.0,
                    "exit/accepted": 0.0,
                    "exit/rolled_back": 1.0,
                    "exit/h2h_win_rate": 0.42,
                    "exit/h2h_games": 30.0,
                    "exit/search_mean_q_gain": 0.015,
                    "exit/roots_collected": 8192.0,
                    "exit/roots_kept": 5000.0,
                    "exit/keep_rate": 0.61,
                    "exit/refine_kl_anchor_end": 0.025,
                    "exit/time_total_s": 48.0,
                }
            ],
            "dispatch_webhooks": False,
        },
    )
    assert r2.status_code == 200

    # Downsample aggressively (max_points=50 < 80) and confirm BOTH ExIt rounds are pinned and PPO fields survived!
    cmp = client.get("/api/v1/runs/compare?run_ids=exit_merge_run&max_points=50").json()
    entry = cmp["runs"]["exit_merge_run"]
    assert entry["total_rows"] == 80
    assert len(entry["exit_phases"]) == 2
    assert [int(p["exit/round"]) for p in entry["exit_phases"]] == [1, 2]

    ex_sum = entry["summary"]["exit"]
    assert ex_sum["rounds"] == 2
    assert ex_sum["accepted"] == 1
    assert ex_sum["rolled_back"] == 1
    assert ex_sum["latest"]["exit/h2h_win_rate"] == 0.42

    # Verify PPO metrics on collided iters 20 and 60 were NOT wiped by exit_phase rows
    by_iter = {r["iteration"]: r for r in entry["rows"]}
    assert 20 in by_iter and 60 in by_iter
    assert by_iter[20]["ppo/ev_sparse"] == 0.80
    assert by_iter[20]["perf/overall_sps"] == 190_000.0
    assert by_iter[20]["exit/h2h_win_rate"] == 0.57
    assert by_iter[60]["ppo/ev_sparse"] == 0.80
    assert by_iter[60]["perf/overall_sps"] == 190_000.0
    assert by_iter[60]["exit/h2h_win_rate"] == 0.42


def test_default_lifecycle_alerts_state_changes_and_eta_under_5m(tmp_path: Path) -> None:
    client = _make_client(tmp_path, seed_default_rules=True, stale_seconds=60)
    hdr = _ingest_headers()

    # 1) Default lifecycle rules seeded automatically
    rules = client.get("/api/v1/alerts/rules").json()["rules"]
    assert len(rules) == 2
    by_cond = {r["condition_type"]: r for r in rules}
    assert "state_change" in by_cond and by_cond["state_change"]["metric_key"] == "run/status"
    assert "lt" in by_cond and by_cond["lt"]["metric_key"] == "run/eta_seconds"
    assert by_cond["lt"]["threshold"] == 300.0

    # 2) Scratch run does NOT trigger lifecycle alerts
    r_scratch = client.post(
        "/api/v1/ingest/runs/start",
        headers=hdr,
        json={"run_id": "_tmp_smoke_check", "total_timesteps": 100_000, "dispatch_webhooks": False},
    )
    assert r_scratch.status_code == 200
    assert r_scratch.json()["alerts_triggered"] == 0

    # 3) Real run entering `running` fires state_change alert once
    r_start = client.post(
        "/api/v1/ingest/runs/start",
        headers=hdr,
        json={"run_id": "gen5_live_run", "total_timesteps": 100_000_000, "dispatch_webhooks": False},
    )
    assert r_start.status_code == 200
    assert r_start.json()["alerts_triggered"] == 1
    evs = client.get("/api/v1/alerts/events").json()["events"]
    assert "entered running" in evs[0]["message"]

    # 4) Early metrics (ETA >> 5m: 90M remaining at 100k SPS = 900s) -> 0 alerts
    r_m1 = client.post(
        "/api/v1/ingest/runs/gen5_live_run/metrics",
        headers=hdr,
        json={
            "dispatch_webhooks": False,
            "rows": [
                {"iteration": 1, "timesteps": 5_000_000, "wall_s": 50.0, "perf/overall_sps": 100_000.0},
                {"iteration": 2, "timesteps": 10_000_000, "wall_s": 130.0, "perf/overall_sps": 100_000.0},
            ],
        },
    ).json()
    assert r_m1["alerts_triggered"] == 0

    # 5) Simulate heartbeat going stale (> 60s old) -> watchdog detects running -> stale once
    db = client.app.state.db
    with db.write_conn() as conn:
        conn.execute(
            "UPDATE runs SET last_heartbeat_at = '2020-01-01T00:00:00+00:00' WHERE run_id = ?",
            ("gen5_live_run",),
        )
    stale_evs = evaluate_run_state_alerts(db, stale_seconds=60, dispatch_webhooks=False)
    assert len(stale_evs) == 1
    assert "running -> stale" in stale_evs[0]["message"]
    # Second watchdog tick must NOT double-fire
    assert evaluate_run_state_alerts(db, stale_seconds=60, dispatch_webhooks=False) == []

    # 6) New metric heartbeat recovers stale -> running (1 state alert) AND first ETA<5m hit (needs 2 hits, so 0 ETA yet)
    # 75M / 100M at 100k SPS => 250s ETA (< 300s), past 120s grace
    r_rec = client.post(
        "/api/v1/ingest/runs/gen5_live_run/metrics",
        headers=hdr,
        json={
            "dispatch_webhooks": False,
            "rows": [
                {"iteration": 3, "timesteps": 75_000_000, "wall_s": 200.0, "perf/overall_sps": 100_000.0},
            ],
        },
    ).json()
    assert r_rec["alerts_triggered"] == 1
    evs = client.get("/api/v1/alerts/events").json()["events"]
    assert "stale -> running" in evs[0]["message"]

    # 7) Second consecutive ETA<5m hit (76M / 100M => 240s ETA) -> fires Run Completing Soon (< 5m)
    r_eta = client.post(
        "/api/v1/ingest/runs/gen5_live_run/metrics",
        headers=hdr,
        json={
            "dispatch_webhooks": False,
            "rows": [
                {"iteration": 4, "timesteps": 76_000_000, "wall_s": 210.0, "perf/overall_sps": 100_000.0},
            ],
        },
    ).json()
    assert r_eta["alerts_triggered"] == 1
    evs = client.get("/api/v1/alerts/events").json()["events"]
    assert evs[0]["metric_key"] == "run/eta_seconds"
    assert "ETA 4m" in evs[0]["message"]

    # 8) Next iteration still <5m -> suppressed by 1800s cooldown
    r_eta2 = client.post(
        "/api/v1/ingest/runs/gen5_live_run/metrics",
        headers=hdr,
        json={
            "dispatch_webhooks": False,
            "rows": [
                {"iteration": 5, "timesteps": 80_000_000, "wall_s": 250.0, "perf/overall_sps": 100_000.0},
            ],
        },
    ).json()
    assert r_eta2["alerts_triggered"] == 0

    # 9) Finishing the run fires running -> completed
    r_fin = client.post(
        "/api/v1/ingest/runs/gen5_live_run/finish",
        headers=hdr,
        json={"status": "completed", "dispatch_webhooks": False},
    ).json()
    assert r_fin["alerts_triggered"] == 1
    evs = client.get("/api/v1/alerts/events").json()["events"]
    assert "running -> completed" in evs[0]["message"]

    # 10) Deleting a seeded rule persists across app restarts (never respawns)
    state_rule_id = by_cond["state_change"]["id"]
    assert client.delete(f"/api/v1/alerts/rules/{state_rule_id}").status_code == 200
    client2 = _make_client(tmp_path, seed_default_rules=True, stale_seconds=60)
    rules_after = client2.get("/api/v1/alerts/rules").json()["rules"]
    assert len(rules_after) == 1
    assert rules_after[0]["metric_key"] == "run/eta_seconds"


def test_entropy_alerts_suppressed_while_actor_frozen(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    hdr = _ingest_headers()

    client.post("/api/v1/ingest/runs/start", headers=hdr, json={"run_id": "run_warmup"})
    r_rule = client.post(
        "/api/v1/alerts/rules",
        json={
            "name": "Entropy Collapse",
            "metric_key": "ppo/entropy",
            "condition_type": "lt",
            "threshold": 1.0,
            "min_elapsed_seconds": 300,
            "consecutive_hits": 2,
            "cooldown_seconds": 900,
        },
    )
    assert r_rule.status_code == 200

    # Frozen actor past min_elapsed_seconds must NOT fire Entropy Collapse even if entropy < 1.0
    res_frozen = client.post(
        "/api/v1/ingest/runs/run_warmup/metrics",
        headers=hdr,
        json={
            "dispatch_webhooks": False,
            "rows": [
                {"iteration": 1, "timesteps": 1_000_000, "wall_s": 320, "ppo/entropy": 0.0, "ppo/actor_frozen": 1.0},
                {"iteration": 2, "timesteps": 2_000_000, "wall_s": 360, "ppo/entropy": 0.0, "ppo/actor_frozen": 1.0},
            ],
        },
    ).json()
    assert res_frozen["alerts_triggered"] == 0

    # Once actor unfreezes (ppo/actor_frozen == 0.0), 1 hit is insufficient (needs consecutive_hits=2)
    res_unfrozen_1 = client.post(
        "/api/v1/ingest/runs/run_warmup/metrics",
        headers=hdr,
        json={
            "dispatch_webhooks": False,
            "rows": [
                {"iteration": 3, "timesteps": 3_000_000, "wall_s": 400, "ppo/entropy": 0.8, "ppo/actor_frozen": 0.0},
            ],
        },
    ).json()
    assert res_unfrozen_1["alerts_triggered"] == 0

    # 2nd active-actor hit triggers Entropy Collapse legitimately
    res_unfrozen_2 = client.post(
        "/api/v1/ingest/runs/run_warmup/metrics",
        headers=hdr,
        json={
            "dispatch_webhooks": False,
            "rows": [
                {"iteration": 4, "timesteps": 4_000_000, "wall_s": 440, "ppo/entropy": 0.7, "ppo/actor_frozen": 0.0},
            ],
        },
    ).json()
    assert res_unfrozen_2["alerts_triggered"] == 1
