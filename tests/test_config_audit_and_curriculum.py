"""Tests for group_procedural_weights, config_audit, audit_config CLI, and Stage 3.4 draft config."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rl.config import (
    CurriculumConfig,
    LeagueConfig,
    ModelConfig,
    PPOConfig,
    SimConfig,
    TrainConfig,
    load_train_config,
)
from rl.config_audit import format_config_audit_banner, summarize_config_audit
from rl.curriculum.dataset import save_snapshot_bank
from rl.ppo.runner import AsyncPPORunner, _resolve_curriculum_for_group
from sim_core import build_snapshot_from_state

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets"
STAGE33_CFG = REPO_ROOT / "configs" / "gen5_t3_stage33.yaml"
STAGE34_DRAFT_CFG = REPO_ROOT / "configs" / "gen5_t3_stage34_draft.yaml"


def _make_dummy_1v1_snapshot():
    cars = [
        {
            "team": 0,
            "pos": (0.0, -2000.0, 17.0),
            "vel": (0.0, 500.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": 1.5707963,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 50.0,
            "is_on_ground": True,
            "has_jumped": False,
            "has_double_jumped": False,
            "has_flipped": False,
            "is_demoed": False,
            "demo_respawn_timer": 0.0,
        },
        {
            "team": 1,
            "pos": (0.0, 2000.0, 17.0),
            "vel": (0.0, -500.0, 0.0),
            "ang_vel": (0.0, 0.0, 0.0),
            "yaw": -1.5707963,
            "pitch": 0.0,
            "roll": 0.0,
            "boost": 50.0,
            "is_on_ground": True,
            "has_jumped": False,
            "has_double_jumped": False,
            "has_flipped": False,
            "is_demoed": False,
            "demo_respawn_timer": 0.0,
        },
    ]
    return build_snapshot_from_state(1, 1, 0, (0.0, 0.0, 93.15), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), cars)


def test_model_seam_fields_inert_by_default_and_group_proc_validation() -> None:
    mc = ModelConfig()
    assert mc.smooth_x_mirror_seam is False
    assert mc.x_mirror_seam_uu == pytest.approx(50.0)

    cc = CurriculumConfig()
    assert cc.group_procedural_weights is None

    with pytest.raises(ValueError, match="group_procedural_weights length"):
        TrainConfig(
            sim=SimConfig(num_groups=3, group_team_sizes=[1, 2, 3]),
            curriculum=CurriculumConfig(group_procedural_weights=[0.0, 0.3]),
        )


def test_resolve_curriculum_group_procedural_override_and_backcompat(tmp_path: Path) -> None:
    bank = tmp_path / "snaps_1v1.bin"
    save_snapshot_bank(bank, [_make_dummy_1v1_snapshot() for _ in range(4)], metadata={"mode": "1v1"})

    cfg = TrainConfig(
        curriculum=CurriculumConfig(
            kickoff_weight=0.45,
            procedural_weight=0.30,
            snapshot_weight=0.25,
            min_kickoff_floor=0.10,
        )
    )

    # 1) Backwards-compatible when procedural_weight_override is None
    w_legacy, snaps_legacy, _ = _resolve_curriculum_for_group(
        cfg, team_size=1, bank_path=str(bank), kickoff_weight_override=0.45
    )
    assert len(snaps_legacy) == 4
    assert w_legacy == pytest.approx([0.45, 0.30, 0.25])

    # 2) Override to 0.0 restores full 55% snapshot share even with global procedural_weight=0.30
    w_fixed, _, _ = _resolve_curriculum_for_group(
        cfg,
        team_size=1,
        bank_path=str(bank),
        kickoff_weight_override=0.45,
        procedural_weight_override=0.0,
    )
    assert w_fixed == pytest.approx([0.45, 0.0, 0.55])

    # 3) Group without snapshots normalizes wk + wp cleanly
    w_nosnap, snaps_none, _ = _resolve_curriculum_for_group(
        cfg,
        team_size=1,
        orange_team_size=3,
        bank_path=None,
        kickoff_weight_override=0.70,
        procedural_weight_override=0.10,
    )
    assert snaps_none == []
    assert w_nosnap == pytest.approx([0.875, 0.125, 0.0])


def test_runner_group_procedural_weights_and_startup_audit_metrics(tmp_path: Path, capsys) -> None:
    bank = tmp_path / "snaps_1v1.bin"
    save_snapshot_bank(bank, [_make_dummy_1v1_snapshot() for _ in range(4)], metadata={"mode": "1v1"})

    out_dir = tmp_path / "run_audit"
    cfg = TrainConfig(
        run_name="test-group-proc-audit",
        output_dir=str(out_dir),
        total_timesteps=64,
        log_interval_iters=0,
        checkpoint_interval_iters=0,
        resume=False,
        sim=SimConfig(
            num_groups=2,
            group_team_sizes=[1, 1],
            group_orange_team_sizes=[1, 2],
            group_num_arenas=[2, 2],
            num_threads_per_group=1,
            collision_meshes_dir=str(ASSETS_DIR),
        ),
        model=ModelConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False),
        ppo=PPOConfig(
            steps_per_rollout=4,
            minibatch_size=8,
            microbatch_size=8,
            epochs=1,
            use_bf16=False,
            compile_learner=False,
            use_learner_cuda_graph=False,
            use_cuda_graph=False,
            async_learner=False,
            plasticity_log_interval=0,
            min_steady_sps=100.0,
        ),
        curriculum=CurriculumConfig(
            group_snapshot_banks=[str(bank), None],
            group_kickoff_weights=[0.45, 0.70],
            group_procedural_weights=[0.0, 0.30],
            procedural_weight=0.30,
            min_kickoff_floor=0.10,
        ),
        league=LeagueConfig(enabled=False),
    )

    runner = AsyncPPORunner(cfg, device_override="cpu")
    assert runner.curriculum_weights == pytest.approx([0.45, 0.0, 0.55])
    assert (out_dir / "config_audit.json").is_file()

    hist = runner.run(max_iterations=1)
    captured = capsys.readouterr().out
    assert "=== CONFIG & TECHNIQUE AUDIT | test-group-proc-audit" in captured
    assert "Toolbox:" in captured
    assert len(hist) == 1
    assert hist[0]["audit/min_sym_snapshot_share"] == pytest.approx(0.55)
    assert hist[0]["audit/total_arenas"] == pytest.approx(4.0)


def test_audit_catches_stage33_starvation_and_passes_stage34_draft() -> None:
    cfg33 = load_train_config(STAGE33_CFG)
    rep33 = summarize_config_audit(cfg33)
    codes33 = {w["code"] for w in rep33["warnings"]}
    assert "LOW_SNAPSHOT_SHARE" in codes33
    assert "LOW_1V1_PLAYER_SHARE" in codes33
    assert rep33["groups"][0]["snapshot_share"] == pytest.approx(0.25)
    assert rep33["groups"][0]["per_drill_est"] == pytest.approx(0.011, abs=1e-4)
    assert rep33["warning_counts"]["critical"] >= 2

    cfg34 = load_train_config(STAGE34_DRAFT_CFG)
    rep34 = summarize_config_audit(cfg34)
    assert rep34["warning_counts"]["critical"] == 0, rep34["warnings"]
    assert rep34["warning_counts"]["warn"] == 0, rep34["warnings"]
    assert rep34["groups"][0]["snapshot_share"] == pytest.approx(0.55)
    assert rep34["groups"][1]["snapshot_share"] == pytest.approx(0.60)
    assert rep34["groups"][2]["snapshot_share"] == pytest.approx(0.65)
    assert rep34["groups"][3]["snapshot_share"] == pytest.approx(0.30)
    assert rep34["groups"][4]["procedural_share"] == pytest.approx(0.30)
    assert rep34["groups"][5]["procedural_share"] == pytest.approx(0.30)
    assert rep34["modes"]["1v1"]["player_share"] >= 0.30
    assert rep34["baseline_loaded"] is True
    assert len(rep34["baseline_diffs"]) > 0

    tb = {item["key"]: item for item in rep34["toolbox"]}
    assert len(tb) == 11
    assert tb["equivariant_x_mirror_seam"]["active"] is True
    assert "seam=ON(50uu)" in tb["equivariant_x_mirror_seam"]["summary"]
    assert tb["spatial_physics_actor_aux"]["active"] is True
    assert tb["multi_teacher_kickstart"]["active"] is True
    assert tb["pfsp_exploiters"]["active"] is False
    assert tb["gpu_external_zpd"]["active"] is False

    banner = format_config_audit_banner(rep34)
    banner_lines = banner.splitlines()
    assert 20 <= len(banner_lines) <= 35

    # Verify all referenced Stage 3.4 snapshot/drill .bin files exist locally
    for grp_buckets in cfg34.curriculum.group_snapshot_buckets or []:
        for p_str in grp_buckets:
            assert (REPO_ROOT / p_str).is_file(), f"Missing bucket file: {p_str}"


def test_audit_drift_warnings_cover_all_guardrails() -> None:
    cfg = TrainConfig(
        sim=SimConfig(num_groups=1, group_team_sizes=[1], group_num_arenas=[64]),
        model=ModelConfig(equivariant_x_mirror=True, smooth_x_mirror_seam=False),
        ppo=PPOConfig(
            epochs=2,
            gamma_shape=0.98,
            min_steady_sps=0.0,
        ),
        league=LeagueConfig(
            enabled=True,
            mirror_fraction=0.75,
            external_opponents=["ripple"],
        ),
    )
    rep = summarize_config_audit(cfg, baseline_name="")
    codes = {w["code"]: w["severity"] for w in rep["warnings"]}
    assert codes["LOW_STEADY_SPS_WATCHDOG_DISABLED"] == "CRITICAL"
    assert codes["PBRS_GAMMA_MISMATCH"] == "CRITICAL"
    assert codes["HELD_OUT_RIPPLE_CONTAMINATION"] == "CRITICAL"
    assert codes["MIRROR_FRACTION_DRIFT"] == "WARN"
    assert codes["PPO_EPOCHS_NOT_ONE"] == "WARN"
    assert codes["DORMANT_X_MIRROR_SEAM"] == "INFO"


def test_audit_config_cli_strict_and_json() -> None:
    script = str(REPO_ROOT / "scripts" / "audit_config.py")

    res33 = subprocess.run(
        [sys.executable, script, "--config", str(STAGE33_CFG), "--strict"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res33.returncode == 1
    assert "LOW_SNAPSHOT_SHARE" in res33.stdout

    res34 = subprocess.run(
        [sys.executable, script, "--config", str(STAGE34_DRAFT_CFG), "--strict"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res34.returncode == 0, res34.stdout + res34.stderr
    assert "CRITICAL=0" in res34.stdout

    res_json = subprocess.run(
        [sys.executable, script, "--config", str(STAGE34_DRAFT_CFG), "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(res_json.stdout)
    assert parsed["warning_counts"]["critical"] == 0
    assert parsed["run_name"] == "gen5-t3-stage34-draft"
