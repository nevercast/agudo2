"""Populate a local SQLite database with synthetic Gen4 telemetry for UI verification."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dashboard.backend.app import create_app
from dashboard.backend.config import load_server_config
from dashboard.backend.db import TelemetryDB


def seed_database(db_path: Path) -> None:
    if db_path.exists():
        db_path.unlink()
    cfg = load_server_config(db_path=db_path, ingest_token="", ui_token="")
    db = TelemetryDB(db_path)
    app = create_app(config=cfg, db=db, dist_dir=REPO_ROOT / "dashboard" / "frontend" / "dist")
    client = TestClient(app)

    # 1. Alert rules
    client.post(
        "/api/v1/alerts/rules",
        json={
            "name": "High Sparse EV",
            "metric_key": "ppo/ev_sparse",
            "condition_type": "gt",
            "threshold": 0.88,
            "min_elapsed_seconds": 120,
            "consecutive_hits": 2,
            "cooldown_seconds": 600,
            "scope_type": "all",
        },
    )
    client.post(
        "/api/v1/alerts/rules",
        json={
            "name": "Entropy Drop Rate",
            "metric_key": "ppo/entropy",
            "condition_type": "rate_lt",
            "threshold": -0.04,
            "window_seconds": 180,
            "min_elapsed_seconds": 60,
            "consecutive_hits": 1,
            "cooldown_seconds": 600,
            "scope_type": "group",
            "scope_value": "gen4_phasec",
        },
    )

    # 2. Root SL warmstart checkpoint + Gen4 warmup run -> 3 Phase C arms + separate Gen2 island
    sl_hash = "1111aaaa" * 8
    warmup_hash = "2222bbbb" * 8
    arm_a_hash = "3333cccc" * 8
    arm_b_hash = "4444dddd" * 8
    arm_c_hash = "5555eeee" * 8
    gen2_hash = "6666ffff" * 8

    client.post(
        "/api/v1/ingest/checkpoints",
        json={
            "checkpoints": [
                {"policy_hash": sl_hash, "name": "gen4_sl_base@0m", "kind": "sl_warmstart", "step": 0},
                {"policy_hash": "a_elem", "name": "external_element", "kind": "external", "step": 0},
                {"policy_hash": "a_nexto", "name": "external_nexto", "kind": "external", "step": 0},
                {"policy_hash": "a_necto", "name": "external_necto", "kind": "external", "step": 0},
                {"policy_hash": "a_london", "name": "external_london", "kind": "external", "step": 0},
            ]
        },
    )

    # Separate island: Gen2 750m
    client.post(
        "/api/v1/ingest/runs/start",
        json={
            "run_id": "gen2_phase2_750m",
            "display_name": "gen2_phase2_750m",
            "experiment_group": "gen2_phase2",
            "gpu_name": "NVIDIA GeForce RTX 4090",
            "total_timesteps": 750_000_000,
            "config": {"run_name": "gen2_phase2_750m", "ppo": {"epochs": 2, "critic_epochs": 2, "actor_lr": 3e-5}},
        },
    )
    client.post(
        "/api/v1/ingest/runs/gen2_phase2_750m/metrics",
        json={
            "dispatch_webhooks": False,
            "rows": [
                {
                    "iteration": i,
                    "timesteps": i * 15_000_000,
                    "wall_s": i * 180.0,
                    "perf/overall_sps": 85000 + (i % 4) * 1200,
                    "perf/collect_sps": 140000,
                    "perf/consume_sps": 110000,
                    "ppo/ev_sparse": 0.65 + 0.20 * (1 - math.exp(-i / 15.0)),
                    "ppo/ev_shape": 0.0,
                    "ppo/goals_per_min": 0.95 + 0.01 * i,
                    "ppo/approx_kl": 0.008,
                    "ppo/entropy": 2.3 - 0.008 * i,
                    "ppo/clip_fraction": 0.06,
                    "ppo/ent_coef": 0.002,
                    "league/main_winrate_vs_zoo": 0.48 + 0.004 * i,
                    "league/zoo_size": 24,
                    "league/zoo_goals_for": 14,
                    "league/zoo_goals_against": 11,
                }
                for i in range(1, 51)
            ],
        },
    )
    client.post(
        "/api/v1/ingest/checkpoints",
        json={"policy_hash": gen2_hash, "run_id": "gen2_phase2_750m", "step": 750_000_000, "name": "gen2_750m"},
    )
    client.post("/api/v1/ingest/runs/gen2_phase2_750m/finish", json={"status": "completed"})

    # Warmup run branched from SL warmstart
    client.post(
        "/api/v1/ingest/runs/start",
        json={
            "run_id": "gen4_critic_warmup_6m",
            "display_name": "gen4_critic_warmup_6m",
            "experiment_group": "gen4_phasec",
            "gpu_name": "NVIDIA GeForce RTX 5090",
            "total_timesteps": 6_000_000,
            "parent_policy_hash": sl_hash,
            "parent_relation": "sl_warmstart",
            "config": {"run_name": "gen4_critic_warmup_6m", "ppo": {"critic_warmup_steps": 6_000_000, "critic_lr": 3e-4}},
        },
    )
    client.post(
        "/api/v1/ingest/runs/gen4_critic_warmup_6m/metrics",
        json={
            "dispatch_webhooks": False,
            "rows": [
                {
                    "iteration": i,
                    "timesteps": i * 300_000,
                    "wall_s": i * 4.5,
                    "perf/overall_sps": 310000,
                    "perf/collect_sps": 380000,
                    "perf/consume_sps": 360000,
                    "ppo/ev_sparse": 0.10 + 0.65 * (1 - math.exp(-i / 6.0)),
                    "ppo/goals_per_min": 0.85,
                    "ppo/approx_kl": 0.0,
                    "ppo/entropy": 2.05,
                    "ppo/clip_fraction": 0.0,
                    "ppo/ent_coef": 0.002,
                    "league/main_winrate_vs_zoo": 0.25,
                    "league/zoo_size": 5,
                }
                for i in range(1, 21)
            ],
        },
    )
    client.post(
        "/api/v1/ingest/checkpoints",
        json={
            "policy_hash": warmup_hash,
            "run_id": "gen4_critic_warmup_6m",
            "parent_policy_hash": sl_hash,
            "step": 6_000_000,
            "name": "gen4_warm_critic@6m",
            "kind": "warmup",
        },
    )
    client.post("/api/v1/ingest/runs/gen4_critic_warmup_6m/finish", json={"status": "completed"})

    # Three Gen4 Phase C arms branched from warmup
    arms = [
        ("gen4_phasec_arm_a", arm_a_hash, 2, 2, 238000, 0.84, 0.34, 1.85, "completed", 60),
        ("gen4_phasec_arm_b", arm_b_hash, 2, 1, 290000, 0.91, 0.56, 1.72, "running", 75),
        ("gen4_phasec_arm_c", arm_c_hash, 1, 1, 362000, 0.80, 0.44, 1.81, "completed", 50),
    ]
    for rid, cph, ep, cep, sps, max_ev, max_wr, end_ent, final_status, n_pts in arms:
        client.post(
            "/api/v1/ingest/runs/start",
            json={
                "run_id": rid,
                "display_name": rid,
                "experiment_group": "gen4_phasec",
                "gpu_name": "NVIDIA GeForce RTX 5090",
                "total_timesteps": 2_000_000_000,
                "max_wall_seconds": 1800,
                "parent_policy_hash": warmup_hash,
                "parent_run_id": "gen4_critic_warmup_6m",
                "parent_relation": "init_from_bundle",
                "config": {
                    "run_name": rid,
                    "total_timesteps": 2_000_000_000,
                    "max_wall_seconds": 1800,
                    "ppo": {
                        "epochs": ep,
                        "critic_epochs": cep,
                        "actor_lr": 3e-5,
                        "critic_lr": 3e-4,
                        "ent_coef": 0.002,
                        "target_kl": 0.025,
                    },
                    "league": {"pfsp_mode": "matchmaking", "pfsp_target_winrate": 0.40, "pfsp_floor": 0.03},
                },
            },
        )
        rows = []
        for i in range(1, n_pts + 1):
            frac = i / float(n_pts)
            wall_s = i * 24.0
            ts = wall_s * sps
            ev = 0.72 + (max_ev - 0.72) * (1 - math.exp(-frac * 3.5)) + 0.005 * math.sin(i * 0.7)
            wr = 0.22 + (max_wr - 0.22) * frac + 0.025 * math.sin(i * 0.5)
            ent = 2.05 - (2.05 - end_ent) * frac
            rows.append(
                {
                    "iteration": i * 25,
                    "timesteps": ts,
                    "wall_s": wall_s,
                    "perf/overall_sps": sps + 5000 * math.sin(i * 0.4),
                    "perf/collect_sps": sps * 1.28,
                    "perf/consume_sps": sps * 1.18,
                    "ppo/ev_sparse": ev,
                    "ppo/ev_shape": 0.0,
                    "ppo/goals_per_min": 1.15 + 0.45 * frac + 0.08 * math.cos(i),
                    "ppo/approx_kl": 0.004 + 0.002 * math.sin(i * 0.3) + (0.003 if ep == 2 else 0.0),
                    "ppo/entropy": ent,
                    "ppo/clip_fraction": 0.05 if ep == 2 else 0.02,
                    "ppo/ent_coef": 0.002,
                    "league/main_winrate_vs_zoo": max(0.05, min(0.95, wr)),
                    "league/zoo_size": 6,
                    "league/zoo_goals_for": int(10 + 14 * frac),
                    "league/zoo_goals_against": int(18 - 6 * frac),
                }
            )
        client.post(f"/api/v1/ingest/runs/{rid}/metrics", json={"dispatch_webhooks": False, "rows": rows})
        client.post(
            "/api/v1/ingest/checkpoints",
            json={
                "policy_hash": cph,
                "run_id": rid,
                "parent_policy_hash": warmup_hash,
                "step": int(rows[-1]["timesteps"]),
                "name": f"{rid}@latest",
            },
        )
        # Periodic zoo snapshots across all 3 arms so multi-run League comparison & overlaid curves render richly
        arm_zoo_profiles = {
            "gen4_phasec_arm_a": {"n_snaps": 10, "step_iter": 150, "wall_step": 144.0, "gain": 0.62},
            "gen4_phasec_arm_b": {"n_snaps": 12, "step_iter": 150, "wall_step": 145.0, "gain": 1.00},
            "gen4_phasec_arm_c": {"n_snaps": 8, "step_iter": 150, "wall_step": 148.0, "gain": 0.80},
        }
        prof = arm_zoo_profiles.get(rid)
        if prof:
            n_snaps = int(prof["n_snaps"])
            gain = float(prof["gain"])
            for snap_idx in range(1, n_snaps + 1):
                it = snap_idx * int(prof["step_iter"])
                wall_s = snap_idx * float(prof["wall_step"])
                f = snap_idx / float(n_snaps)
                entries = [
                    {
                        "entry_id": "seed_agudo2-gen2-phase2-750m_s750000000_6666ffff00",
                        "kind": "seed",
                        "step": 750_000_000,
                        "wins": int(40 * snap_idx * (0.30 + 0.34 * f * gain)),
                        "losses": int(40 * snap_idx * (0.70 - 0.34 * f * gain)),
                        "goals_for": int(40 * snap_idx * (0.30 + 0.34 * f * gain)),
                        "goals_against": int(40 * snap_idx * (0.70 - 0.34 * f * gain)),
                        "ema_winrate": 0.30 + 0.34 * f * gain,
                    },
                    {
                        "entry_id": "seed_distil-nexto-softkl-r3_s3_e5281e6ff3",
                        "kind": "seed",
                        "step": 3,
                        "wins": int(35 * snap_idx * (0.24 + 0.30 * f * gain)),
                        "losses": int(35 * snap_idx * (0.76 - 0.30 * f * gain)),
                        "goals_for": int(35 * snap_idx * (0.24 + 0.30 * f * gain)),
                        "goals_against": int(35 * snap_idx * (0.76 - 0.30 * f * gain)),
                        "ema_winrate": 0.24 + 0.30 * f * gain,
                    },
                    {
                        "entry_id": "seed_distil-element-softkl-r3_s3_1d1103d01e",
                        "kind": "seed",
                        "step": 3,
                        "wins": int(30 * snap_idx * (0.48 + 0.30 * f * gain)),
                        "losses": int(30 * snap_idx * (0.52 - 0.30 * f * gain)),
                        "goals_for": int(30 * snap_idx * (0.48 + 0.30 * f * gain)),
                        "goals_against": int(30 * snap_idx * (0.52 - 0.30 * f * gain)),
                        "ema_winrate": 0.48 + 0.30 * f * gain,
                    },
                    {
                        "entry_id": "seed_distil-london-softkl-r3_s3_7861d2c385",
                        "kind": "seed",
                        "step": 3,
                        "wins": int(25 * snap_idx * (0.08 + 0.17 * f * gain)),
                        "losses": int(25 * snap_idx * (0.92 - 0.17 * f * gain)),
                        "goals_for": int(25 * snap_idx * (0.08 + 0.17 * f * gain)),
                        "goals_against": int(25 * snap_idx * (0.92 - 0.17 * f * gain)),
                        "ema_winrate": 0.08 + 0.17 * f * gain,
                    },
                    {
                        "entry_id": "external_ripple_preview",
                        "kind": "external",
                        "step": 0,
                        "wins": 0,
                        "losses": 0,
                        "goals_for": 0,
                        "goals_against": 0,
                        "ema_winrate": 0.25,
                    },
                ]
                if rid == "gen4_phasec_arm_b" and snap_idx >= 5:
                    entries.append(
                        {
                            "entry_id": "hist_gen4_phasec_arm_b_s200000000",
                            "kind": "historical",
                            "step": 200_000_000,
                            "wins": int(18 * (snap_idx - 4) * (0.55 + 0.18 * f)),
                            "losses": int(18 * (snap_idx - 4) * (0.45 - 0.18 * f)),
                            "goals_for": int(18 * (snap_idx - 4) * (0.55 + 0.18 * f)),
                            "goals_against": int(18 * (snap_idx - 4) * (0.45 - 0.18 * f)),
                            "ema_winrate": 0.54 + 0.18 * f,
                        }
                    )
                client.post(
                    f"/api/v1/ingest/runs/{rid}/zoo",
                    json={
                        "iteration": it,
                        "wall_s": wall_s,
                        "entries": entries,
                    },
                )
        if final_status != "running":
            client.post(f"/api/v1/ingest/runs/{rid}/finish", json={"status": final_status})

    # Scratch run (hidden by default)
    client.post(
        "/api/v1/ingest/runs/start",
        json={"run_id": "_tmp_kl_probe_test", "display_name": "_tmp_kl_probe_test"},
    )
    client.post("/api/v1/ingest/runs/_tmp_kl_probe_test/finish", json={"status": "completed"})

    # 3. Decoupled Eval Worker pushes (4-Anchor neural Gauntlet + H2H + Mechanics; external_nexto pinned at 1102 in 1v1)
    eval_matches = [
        # Anchor cross-play
        {"policy_a_hash": "a_london", "policy_b_hash": "a_necto", "games": 16, "a_points": 15.0, "a_goals": 92, "b_goals": 18, "suite_id": "4anchor-v1", "eval_kind": "gauntlet"},
        {"policy_a_hash": "a_necto", "policy_b_hash": "a_nexto", "games": 16, "a_points": 9.5, "a_goals": 54, "b_goals": 49, "suite_id": "4anchor-v1", "eval_kind": "gauntlet"},
        {"policy_a_hash": "a_nexto", "policy_b_hash": "a_elem", "games": 16, "a_points": 11.5, "a_goals": 68, "b_goals": 41, "suite_id": "4anchor-v1", "eval_kind": "gauntlet"},
        # gen2_750m gauntlet
        {"policy_a_hash": gen2_hash, "policy_b_hash": "a_london", "games": 16, "a_points": 0.0, "a_goals": 2, "b_goals": 240, "a_ko_goals": 0, "a_open_goals": 2, "b_ko_goals": 180, "b_open_goals": 60, "suite_id": "4anchor-v1", "eval_kind": "gauntlet"},
        {"policy_a_hash": gen2_hash, "policy_b_hash": "a_necto", "games": 16, "a_points": 4.5, "a_goals": 39, "b_goals": 72, "a_ko_goals": 20, "a_open_goals": 19, "b_ko_goals": 1, "b_open_goals": 71, "suite_id": "4anchor-v1", "eval_kind": "gauntlet"},
        {"policy_a_hash": gen2_hash, "policy_b_hash": "a_nexto", "games": 16, "a_points": 8.0, "a_goals": 36, "b_goals": 34, "a_ko_goals": 13, "a_open_goals": 23, "b_ko_goals": 0, "b_open_goals": 34, "suite_id": "4anchor-v1", "eval_kind": "gauntlet"},
        {"policy_a_hash": gen2_hash, "policy_b_hash": "a_elem", "games": 16, "a_points": 12.0, "a_goals": 80, "b_goals": 55, "a_ko_goals": 34, "a_open_goals": 46, "b_ko_goals": 0, "b_open_goals": 55, "suite_id": "4anchor-v1", "eval_kind": "gauntlet"},
        # arm_b gauntlet
        {"policy_a_hash": arm_b_hash, "policy_b_hash": "a_london", "games": 16, "a_points": 2.0, "a_goals": 19, "b_goals": 112, "a_ko_goals": 6, "a_open_goals": 13, "b_ko_goals": 48, "b_open_goals": 64, "suite_id": "4anchor-v1", "eval_kind": "gauntlet"},
        {"policy_a_hash": arm_b_hash, "policy_b_hash": "a_necto", "games": 16, "a_points": 8.5, "a_goals": 58, "b_goals": 52, "a_ko_goals": 16, "a_open_goals": 42, "b_ko_goals": 4, "b_open_goals": 48, "suite_id": "4anchor-v1", "eval_kind": "gauntlet"},
        {"policy_a_hash": arm_b_hash, "policy_b_hash": "a_nexto", "games": 16, "a_points": 10.5, "a_goals": 64, "b_goals": 43, "a_ko_goals": 14, "a_open_goals": 50, "b_ko_goals": 2, "b_open_goals": 41, "suite_id": "4anchor-v1", "eval_kind": "gauntlet"},
        {"policy_a_hash": arm_b_hash, "policy_b_hash": "a_elem", "games": 16, "a_points": 14.0, "a_goals": 96, "b_goals": 32, "a_ko_goals": 22, "a_open_goals": 74, "b_ko_goals": 0, "b_open_goals": 32, "suite_id": "4anchor-v1", "eval_kind": "gauntlet"},
        # Direct H2H matches
        {"policy_a_hash": arm_b_hash, "policy_b_hash": arm_a_hash, "games": 30, "a_points": 21.5, "a_goals": 102, "b_goals": 64, "a_ko_goals": 18, "a_open_goals": 84, "b_ko_goals": 11, "b_open_goals": 53, "eval_kind": "h2h", "ruleset": "regulation_180s"},
        {"policy_a_hash": arm_b_hash, "policy_b_hash": gen2_hash, "games": 30, "a_points": 20.0, "a_goals": 94, "b_goals": 68, "a_ko_goals": 14, "a_open_goals": 80, "b_ko_goals": 22, "b_open_goals": 46, "eval_kind": "h2h", "ruleset": "regulation_180s"},
        {"policy_a_hash": arm_c_hash, "policy_b_hash": arm_a_hash, "games": 30, "a_points": 17.5, "a_goals": 81, "b_goals": 72, "a_ko_goals": 12, "a_open_goals": 69, "b_ko_goals": 10, "b_open_goals": 62, "eval_kind": "h2h", "ruleset": "regulation_180s"},
    ]
    client.post("/api/v1/ingest/evals/matches", json={"matches": eval_matches})

    client.post(
        "/api/v1/ingest/evals/diag",
        json={
            "mode": "1v1",
            "deterministic": True,
            "probes": [
                {"policy_hash": arm_b_hash, "run_id": "gen4_phasec_arm_b", "opponent": "external_nexto", "mean_speed": 1385, "sup_pct": 8.4, "bst_pct": 21.2, "air_pct": 34.1, "high_air_pct": 2.9, "aerial_touches_z250": 5, "mean_touch_dv": 2140, "goals_for": 5, "goals_against": 2},
                {"policy_hash": arm_b_hash, "run_id": "gen4_phasec_arm_b", "opponent": "external_element", "mean_speed": 1362, "sup_pct": 7.9, "bst_pct": 19.8, "air_pct": 31.6, "high_air_pct": 2.4, "aerial_touches_z250": 4, "mean_touch_dv": 2080, "goals_for": 7, "goals_against": 1},
                {"policy_hash": gen2_hash, "run_id": "gen2_phase2_750m", "opponent": "external_nexto", "mean_speed": 1261, "sup_pct": 4.8, "bst_pct": 17.5, "air_pct": 27.9, "high_air_pct": 0.72, "aerial_touches_z250": 0, "mean_touch_dv": 1953, "goals_for": 3, "goals_against": 3},
            ],
        },
    )
    print(f"Seeded demo telemetry database at {db_path} ({db.table_counts()})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="dashboard/data/demo.sqlite")
    args = p.parse_args()
    seed_database(Path(args.db))
