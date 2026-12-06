"""Phase B tests: rl/telemetry.py shipper, L2-prior Bradley-Terry Elo, and bundle lineage."""
from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from dashboard.backend.app import create_app
from dashboard.backend.config import ServerConfig
from dashboard.backend.db import TelemetryDB
from rl.eval.domain import (
    Candidate,
    anchor_elo_for_mode,
    anchor_policy_hash,
    fit_bradley_terry,
)
from rl.telemetry import (
    HardwareMonitor,
    TelemetryClient,
    _parse_nvidia_smi_line,
    checkpoint_dict_from_bundle,
    push_diag_probes,
    push_eval_matches,
    resolve_telemetry_config,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_bt_l2_prior_bounds_sweeps_and_rlgym_mode_anchors() -> None:
    assert anchor_elo_for_mode("1v1") == 1102.0
    assert anchor_elo_for_mode("2v2") == 1596.0
    assert anchor_elo_for_mode("3v3") == 1512.0

    c_nexto = Candidate(anchor_policy_hash("external_nexto"), "external_nexto", 0, "anchor", "external", True)
    c_elem = Candidate(anchor_policy_hash("external_element"), "external_element", 0, "anchor", "external", True)
    c_london = Candidate(anchor_policy_hash("external_london"), "external_london", 0, "anchor", "external", True)
    c_cand = Candidate("cand_hash", "agudo@100M", 100_000_000, "run_1", "checkpoint", False)

    # Complete 16-0 sweep vs element and 0-16 loss vs london, 10-6 vs nexto
    results = [
        {"left_policy_hash": c_cand.policy_hash, "right_policy_hash": c_elem.policy_hash, "left_score": 1.0, "count": 16},
        {"left_policy_hash": c_cand.policy_hash, "right_policy_hash": c_nexto.policy_hash, "left_score": 1.0, "count": 10},
        {"left_policy_hash": c_cand.policy_hash, "right_policy_hash": c_nexto.policy_hash, "left_score": 0.0, "count": 6},
        {"left_policy_hash": c_cand.policy_hash, "right_policy_hash": c_london.policy_hash, "left_score": 0.0, "count": 16},
    ]

    for mode, expected_pin in [("1v1", 1102.0), ("2v2", 1596.0), ("3v3", 1512.0)]:
        ratings = fit_bradley_terry(
            [c_nexto, c_elem, c_london, c_cand],
            results,
            anchor_hash=c_nexto.policy_hash,
            anchor_elo=anchor_elo_for_mode(mode),
        )
        assert ratings[c_nexto.policy_hash]["elo"] == pytest.approx(expected_pin)
        assert ratings[c_elem.policy_hash]["elo"] < ratings[c_nexto.policy_hash]["elo"]
        assert ratings[c_nexto.policy_hash]["elo"] < ratings[c_cand.policy_hash]["elo"]
        assert ratings[c_cand.policy_hash]["elo"] < ratings[c_london.policy_hash]["elo"]
        # Real L2 prior prevents +4000 Elo drift on 100%-0% sweeps
        for h, r in ratings.items():
            assert abs(r["elo"] - expected_pin) < 1200.0, f"{h} drifted to {r['elo']}"
            assert r["standard_error"] < 400.0
            assert r["lower_95"] <= r["elo"] <= r["upper_95"]


def test_resolve_telemetry_config_guards_pytest_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("AGUDO_TELEMETRY_URL", raising=False)
    monkeypatch.delenv("AGUDO_INGEST_TOKEN", raising=False)
    monkeypatch.delenv("AGUDO_TELEMETRY_ENV_FILE", raising=False)
    # Inside pytest, dashboard/.env.local must NOT be auto-loaded
    url, tok = resolve_telemetry_config()
    assert url == "" and tok == ""

    # RunPod /etc/rp_environment `export KEY="VAL"` syntax must parse cleanly
    rp_env = tmp_path / "rp_environment"
    rp_env.write_text(
        'export AGUDO_TELEMETRY_URL="https://agudo-telemetry.fly.dev/"\n'
        "export AGUDO_INGEST_TOKEN='tok_from_rp_env'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AGUDO_TELEMETRY_ENV_FILE", str(rp_env))
    url2, tok2 = resolve_telemetry_config()
    assert url2 == "https://agudo-telemetry.fly.dev"
    assert tok2 == "tok_from_rp_env"

    # Explicit env file works even inside pytest
    ef = tmp_path / ".telemetry.env"
    ef.write_text("AGUDO_TELEMETRY_URL=https://example.invalid\nAGUDO_INGEST_TOKEN=tok123\n", encoding="utf-8")
    monkeypatch.setenv("AGUDO_TELEMETRY_ENV_FILE", str(ef))
    url2, tok2 = resolve_telemetry_config()
    assert url2 == "https://example.invalid"
    assert tok2 == "tok123"


def test_telemetry_client_end_to_end_live_http(tmp_path: Path) -> None:
    db_path = tmp_path / "telemetry.sqlite"
    cfg = ServerConfig(
        db_path=db_path,
        ingest_token="phaseb-secret",
        ui_token="",
        cookie_secret="test-secret",
        default_webhook_url="",
        stale_seconds=180,
    )
    db = TelemetryDB(db_path)
    app = create_app(config=cfg, db=db)

    port = _find_free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    try:
        # Wait briefly for server socket
        deadline = time.monotonic() + 5.0
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started

        base_url = f"http://127.0.0.1:{port}"
        client = TelemetryClient(
            "gen4_phaseb_test",
            url=base_url,
            token="phaseb-secret",
            flush_interval_s=0.25,
            max_batch_rows=3,
        )
        parent_hash = "aa" * 32
        client.register_checkpoint(
            {"policy_hash": parent_hash, "name": "sl_root@0m", "kind": "sl_warmstart", "step": 0}
        )
        client.start_run(
            display_name="gen4_phaseb_test",
            total_timesteps=50_000_000,
            max_wall_seconds=1800.0,
            parent_policy_hash=parent_hash,
            parent_relation="init_from_bundle",
            config={"ppo": {"epochs": 2}},
        )
        for i in range(1, 5):
            client.log_metrics(
                {
                    "iteration": i,
                    "timesteps": i * 250_000,
                    "wall_s": i * 10.0,
                    "perf/overall_sps": 280_000.0,
                    "ppo/ev_sparse": 0.7 + 0.02 * i,
                    "ppo/nan_field": float("nan"),  # must be stripped safely
                }
            )
        client.push_zoo(
            iteration=4,
            wall_s=40.0,
            entries=[
                {
                    "entry_id": "seed_nexto",
                    "step": 0,
                    "kind": "seed",
                    "games": 20,
                    "wins": 12,
                    "losses": 8,
                    "goals_for": 30,
                    "goals_against": 20,
                    "ema_winrate": 0.60,
                }
            ],
        )
        client.finish_run("completed", flush_timeout_s=5.0)

        # Also test one-shot eval & diag push helpers
        bundle_dir = tmp_path / "bundle_1"
        bundle_dir.mkdir()
        (bundle_dir / "meta.json").write_text(
            json.dumps(
                {
                    "policy_hash": "bb" * 32,
                    "run_name": "gen4_phaseb_test",
                    "step": 1_000_000,
                    "iteration": 4,
                    "parent_policy_hash": parent_hash,
                    "obs_schema": "EntityObs-42x26-v2",
                    "action_schema": "Factored8-35555222",
                }
            ),
            encoding="utf-8",
        )
        cp = checkpoint_dict_from_bundle(bundle_dir)
        assert cp is not None and cp["name"] == "gen4_phaseb_test@1.0M"

        ok_m = push_eval_matches(
            [
                {
                    "policy_a_hash": cp["policy_hash"],
                    "policy_b_hash": anchor_policy_hash("external_nexto"),
                    "mode": "1v1",
                    "eval_kind": "gauntlet",
                    "games": 16,
                    "a_points": 10.0,
                    "a_goals": 40,
                    "b_goals": 30,
                }
            ],
            checkpoints=[
                cp,
                {
                    "policy_hash": anchor_policy_hash("external_nexto"),
                    "name": "external_nexto",
                    "kind": "external",
                    "step": 0,
                },
            ],
            url=base_url,
            token="phaseb-secret",
        )
        assert ok_m is True

        ok_d = push_diag_probes(
            [
                {
                    "opponent": "external_nexto",
                    "mean_speed": 1390.0,
                    "supersonic_pct": 9.1,
                    "boost_act_pct": 22.0,
                    "aerial_touches_z250": 4,
                }
            ],
            checkpoint=cp,
            mode="1v1",
            deterministic=True,
            url=base_url,
            token="phaseb-secret",
        )
        assert ok_d is True

        counts = db.table_counts()
        assert counts["runs"] == 1
        assert counts["metric_points"] == 4
        assert counts["zoo_snapshots"] == 1
        assert counts["eval_matches"] == 1
        assert counts["diag_probes"] == 1
        assert counts["checkpoints"] >= 3
    finally:
        server.should_exit = True
        t.join(timeout=3.0)


def test_hardware_monitor_parsing_and_throttling(monkeypatch: pytest.MonkeyPatch) -> None:
    parsed = _parse_nvidia_smi_line("84, 412.5, 575.0, 2840, 64, 4301, 32607")
    assert parsed["hw/gpu_util_pct"] == 84.0
    assert parsed["hw/gpu_power_w"] == 412.5
    assert parsed["hw/gpu_power_limit_w"] == 575.0
    assert parsed["hw/gpu_power_pct"] == pytest.approx(71.7, abs=0.1)
    assert parsed["hw/gpu_clock_mhz"] == 2840.0
    assert parsed["hw/gpu_temp_c"] == 64.0
    assert parsed["hw/gpu_mem_used_gb"] == pytest.approx(4301 / 1024.0, abs=0.02)
    assert parsed["hw/gpu_mem_total_gb"] == pytest.approx(32607 / 1024.0, abs=0.02)

    # Handles [N/A] power limits gracefully without crashing
    partial = _parse_nvidia_smi_line("50, [N/A], [N/A], 1800, 52, 2048, 24576")
    assert partial["hw/gpu_util_pct"] == 50.0
    assert "hw/gpu_power_w" not in partial
    assert partial["hw/gpu_clock_mhz"] == 1800.0

    # Verify throttling and cgroup-style CPU calculation
    fake_clock = [100.0]
    monkeypatch.setattr("rl.telemetry.time.monotonic", lambda: fake_clock[0])
    mon = HardwareMonitor(sample_interval_s=5.0)
    mon._cpu_cores = 16.0
    mon._use_cgroup_cpu = True
    mon._prev_cpu_s = 10.0
    mon._prev_cpu_wall = 100.0
    monkeypatch.setattr("rl.telemetry._read_cgroup_cpu_usage_s", lambda: 80.0)
    monkeypatch.setattr("rl.telemetry._read_ram_gb", lambda: (18.5, 64.0))
    monkeypatch.setattr(mon, "_sample_gpu", lambda: dict(parsed))

    fake_clock[0] = 105.0  # +5s wall, +70s CPU => 14.0 active cores => 87.5% of 16 vCPUs
    first = mon.sample_if_due()
    assert first["hw/cpu_cores"] == 16.0
    assert first["hw/cpu_cores_active"] == pytest.approx(14.0, abs=0.05)
    assert first["hw/cpu_util_pct"] == pytest.approx(87.5, abs=0.1)
    assert first["hw/ram_used_gb"] == 18.5
    assert first["hw/gpu_power_w"] == 412.5

    # Within interval -> throttled (returns empty dict)
    fake_clock[0] = 107.0
    assert mon.sample_if_due() == {}

    # Past interval -> samples again
    fake_clock[0] = 110.5
    second = mon.sample_if_due()
    assert second["hw/gpu_clock_mhz"] == 2840.0
