"""Unit tests for the periodic in-training Gauntlet + H2H telemetry eval hook."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

from rl.config import TrainConfig, load_train_config
from rl.eval.periodic_hook import (
    PeriodicEvalEarlyStopTracker,
    build_periodic_eval_command,
    parse_periodic_eval_report,
    resolve_periodic_eval_device,
    run_periodic_eval_subprocess,
)


def test_train_config_periodic_eval_defaults_inert(tmp_path: Path) -> None:
    cfg = TrainConfig()
    assert cfg.periodic_eval_interval_steps == 0
    assert cfg.periodic_eval_display_step_offset == 0
    assert cfg.periodic_eval_h2h_bundle is None
    assert cfg.periodic_eval_seed_pairs == 8
    assert cfg.periodic_eval_h2h_pairs == 15
    assert cfg.periodic_eval_min_h2h_wr == 0.0
    assert cfg.periodic_eval_early_stop_patience == 0

    yaml_p = tmp_path / "cfg.yaml"
    yaml_p.write_text(
        yaml.safe_dump(
            {
                "run_name": "test-periodic",
                "periodic_eval_interval_steps": 500_000_000,
                "periodic_eval_display_step_offset": 17_300_000_000,
                "periodic_eval_min_h2h_wr": 0.40,
                "periodic_eval_early_stop_patience": 2,
            }
        ),
        encoding="utf-8",
    )
    loaded = load_train_config(yaml_p)
    assert loaded.periodic_eval_interval_steps == 500_000_000
    assert loaded.periodic_eval_display_step_offset == 17_300_000_000
    assert loaded.periodic_eval_min_h2h_wr == pytest.approx(0.40)
    assert loaded.periodic_eval_early_stop_patience == 2


def test_resolve_periodic_eval_device() -> None:
    assert resolve_periodic_eval_device("auto", runner_is_cuda=True) == "cuda"
    assert resolve_periodic_eval_device("auto", runner_is_cuda=False) == "cpu"
    assert resolve_periodic_eval_device("CUDA", runner_is_cuda=False) == "cuda"
    assert resolve_periodic_eval_device("cpu", runner_is_cuda=True) == "cpu"
    with pytest.raises(ValueError):
        resolve_periodic_eval_device("tpu", runner_is_cuda=True)


def test_build_periodic_eval_command_flags(tmp_path: Path) -> None:
    cmd = build_periodic_eval_command(
        repo_root=tmp_path,
        bundle_dir=tmp_path / "ckpt_500m",
        report_out=tmp_path / "report.json",
        ledger_dir="runs/gauntlet_8anchor_5b_ledger",
        display_step=17_800_000_000,
        h2h_bundle=tmp_path / "ref_trunk",
        seed_pairs=8,
        h2h_pairs=15,
        regulation_seconds=180.0,
        workers=16,
        device="cuda",
        snapshot_out=tmp_path / "ledger_snap",
        push_telemetry=True,
        python_exe="/usr/bin/python3",
    )
    assert cmd[0] == "/usr/bin/python3"
    assert str(tmp_path / "scripts" / "eval_gauntlet_8anchor.py") in cmd
    assert "--display-step" in cmd
    assert cmd[cmd.index("--display-step") + 1] == "17800000000"
    assert "--h2h-bundle" in cmd
    assert cmd[cmd.index("--h2h-pairs") + 1] == "15"
    assert "--snapshot-out" in cmd
    assert "--push-telemetry" in cmd

    # Without H2H bundle or telemetry
    cmd_min = build_periodic_eval_command(
        repo_root=tmp_path,
        bundle_dir=tmp_path / "ckpt_500m",
        report_out=tmp_path / "report.json",
        ledger_dir="runs/gauntlet_8anchor_5b_ledger",
        display_step=500_000_000,
        h2h_bundle=None,
        push_telemetry=False,
    )
    assert "--h2h-bundle" not in cmd_min
    assert "--push-telemetry" not in cmd_min


def test_parse_periodic_eval_report_exact_schema(tmp_path: Path) -> None:
    sample = {
        "candidate": {
            "name": "gen5-sprint@step500000000",
            "policy_hash": "abcdef123456",
            "step": 500000000,
            "cumulative_step": 17800000000,
        },
        "wall_seconds": 94.5,
        "joint_elo": [
            {"name": "external_galactus", "policy_hash": "111", "elo": 2400.0, "se": 80.0},
            {"name": "gen5-sprint@step500000000", "policy_hash": "abcdef123456", "elo": 1932.4, "se": 61.2},
        ],
        "matchups": {
            "gen5-sprint@step500000000 vs external_ripple": {"games": 16, "winrate": 0.9375, "se": 0.06},
            "gen5-sprint@step500000000 vs external_chronos": {"games": 16, "winrate": 0.375, "se": 0.12},
            "gen5-sprint@step500000000 vs external_galactus": {"games": 16, "winrate": 0.0625, "se": 0.06},
            "gen5-sprint@step500000000 vs gen5-trunk@step0": {"games": 30, "winrate": 0.6333, "se": 0.08},
        },
    }
    rp = tmp_path / "eval_500m.json"
    rp.write_text(json.dumps(sample), encoding="utf-8")

    m = parse_periodic_eval_report(rp)
    assert m["eval/display_step"] == pytest.approx(17_800_000_000.0)
    assert m["eval/wall_s"] == pytest.approx(94.5)
    assert m["eval/1v1_bt_elo"] == pytest.approx(1932.4)
    assert m["eval/1v1_bt_se"] == pytest.approx(61.2)
    assert m["eval/1v1_ripple_wr"] == pytest.approx(0.9375)
    assert m["eval/1v1_chronos_wr"] == pytest.approx(0.375)
    assert m["eval/1v1_galactus_wr"] == pytest.approx(0.0625)
    assert m["eval/1v1_h2h_wr"] == pytest.approx(0.6333)
    assert m["eval/1v1_h2h_se"] == pytest.approx(0.08)


def test_early_stop_tracker_alert_and_patience() -> None:
    # Alert-only mode (patience=0) never stops
    alert_only = PeriodicEvalEarlyStopTracker(min_h2h_wr=0.45, patience=0)
    d1 = alert_only.update({"eval/1v1_h2h_wr": 0.30})
    assert d1.alert and not d1.should_stop and d1.streak == 1

    # Patience=2 stops on second consecutive regression and resets on recovery
    stopper = PeriodicEvalEarlyStopTracker(min_h2h_wr=0.45, min_bt_elo=1700.0, patience=2)
    r1 = stopper.update({"eval/1v1_h2h_wr": 0.40, "eval/1v1_bt_elo": 1800.0})
    assert r1.alert and not r1.should_stop and r1.streak == 1

    # Recovery resets streak
    r2 = stopper.update({"eval/1v1_h2h_wr": 0.55, "eval/1v1_bt_elo": 1820.0})
    assert not r2.alert and not r2.should_stop and r2.streak == 0

    # Two consecutive failures stop cleanly
    r3 = stopper.update({"eval/1v1_h2h_wr": 0.50, "eval/1v1_bt_elo": 1650.0})
    assert r3.alert and not r3.should_stop and r3.streak == 1
    r4 = stopper.update({"eval/1v1_h2h_wr": 0.35, "eval/1v1_bt_elo": 1620.0})
    assert r4.alert and r4.should_stop and r4.streak == 2
    assert "1v1_h2h_wr" in r4.reason and "1v1_bt_elo" in r4.reason


def test_run_periodic_eval_subprocess_mock_script(tmp_path: Path) -> None:
    report_p = tmp_path / "out" / "report.json"
    log_p = tmp_path / "out" / "eval.log"
    fake_script = tmp_path / "fake_eval.py"
    fake_script.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "rp = Path(sys.argv[1])\n"
        "rp.write_text(json.dumps({\n"
        "  'candidate': {'name': 'cand', 'policy_hash': 'h1', 'cumulative_step': 500000000},\n"
        "  'wall_seconds': 1.2,\n"
        "  'joint_elo': [{'name': 'cand', 'policy_hash': 'h1', 'elo': 1888.0, 'se': 55.0}],\n"
        "  'matchups': {'cand vs external_ripple': {'winrate': 1.0}, 'cand vs ref': {'winrate': 0.7}},\n"
        "}), encoding='utf-8')\n"
        "print('FAKE_EVAL_OK')\n",
        encoding="utf-8",
    )
    ok, metrics, err = run_periodic_eval_subprocess(
        [sys.executable, str(fake_script), str(report_p)],
        cwd=tmp_path,
        log_path=log_p,
        report_path=report_p,
        timeout_s=30.0,
    )
    assert ok, err
    assert metrics["eval/1v1_bt_elo"] == pytest.approx(1888.0)
    assert metrics["eval/1v1_ripple_wr"] == pytest.approx(1.0)
    assert metrics["eval/1v1_h2h_wr"] == pytest.approx(0.7)
    assert "FAKE_EVAL_OK" in log_p.read_text(encoding="utf-8")
