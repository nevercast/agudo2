from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from rl.config import (
    CurriculumConfig,
    ModelConfig,
    PPOConfig,
    SimConfig,
    TrainConfig,
    load_train_config,
)
from rl.curriculum import (
    MinerConfig,
    ReplayValueTrainConfig,
    StateTrajectory,
    extract_from_json_replay,
    load_replay_value_model,
    load_snapshot_bank,
    load_trajectories,
    mine_inflection_subgames,
    record_rocketsim_trajectories,
    save_replay_value_model,
    save_snapshot_bank,
    save_trajectories,
    score_snapshots_zero_sum,
    train_replay_value_model,
)
from rl.eval.bots import DelayedKickoffBot, GoalLineCamperBot
from rl.models import ActorCriticEntityTx
from rl.ppo import AsyncPPORunner
from sim_core import (
    ENTITY_COUNT,
    ENTITY_DIM,
    build_snapshot_from_state,
    mirror_snapshot,
    obs_from_snapshot,
    snapshot_summary,
    swap_snapshot_teams,
)


def _make_sample_snapshot(
    ball_pos: tuple[float, float, float] = (500.0, 1200.0, 220.0),
    ball_vel: tuple[float, float, float] = (300.0, 900.0, 50.0),
    blue_pos: tuple[float, float, float] = (-600.0, -1400.0, 17.0),
    orange_pos: tuple[float, float, float] = (700.0, 2200.0, 17.0),
    tick: int = 16,
):
    return build_snapshot_from_state(
        num_blue=1,
        num_orange=1,
        tick_count=tick,
        ball_pos=ball_pos,
        ball_vel=ball_vel,
        ball_ang_vel=(0.5, -0.25, 1.0),
        cars=[
            {
                "team": 0,
                "pos": blue_pos,
                "vel": (150.0, 800.0, 0.0),
                "ang_vel": (0.0, 0.0, 0.2),
                "yaw": 1.1,
                "pitch": 0.0,
                "roll": 0.0,
                "boost": 65.0,
                "is_on_ground": True,
            },
            {
                "team": 1,
                "pos": orange_pos,
                "vel": (-200.0, -750.0, 0.0),
                "ang_vel": (0.0, 0.0, -0.3),
                "yaw": -1.4,
                "pitch": 0.0,
                "roll": 0.0,
                "boost": 40.0,
                "is_on_ground": True,
            },
        ],
    )


def test_snapshot_symmetry_and_obs_helpers() -> None:
    snap = _make_sample_snapshot()
    info = snapshot_summary(snap)
    assert info["num_blue"] == 1
    assert info["num_orange"] == 1

    mir = mirror_snapshot(snap)
    mir_info = snapshot_summary(mir)
    assert math.isclose(mir_info["ball_pos"][0], -info["ball_pos"][0], abs_tol=1e-3)
    assert math.isclose(mir_info["ball_pos"][1], info["ball_pos"][1], abs_tol=1e-3)
    assert math.isclose(mir_info["ball_pos"][2], info["ball_pos"][2], abs_tol=1e-3)

    # Double mirror is an involution on ball/car coordinates
    mir2 = snapshot_summary(mirror_snapshot(mir))
    for a, b in zip(mir2["ball_pos"], info["ball_pos"], strict=True):
        assert math.isclose(a, b, abs_tol=1e-3)

    sw = swap_snapshot_teams(snap)
    sw_info = snapshot_summary(sw)
    assert math.isclose(sw_info["ball_pos"][0], -info["ball_pos"][0], abs_tol=1e-3)
    assert math.isclose(sw_info["ball_pos"][1], -info["ball_pos"][1], abs_tol=1e-3)
    # Swapped Blue car comes from original Orange car rotated 180 deg in XY
    assert math.isclose(sw_info["car_pos"][0][0], -info["car_pos"][1][0], abs_tol=1e-3)
    assert math.isclose(sw_info["car_pos"][0][1], -info["car_pos"][1][1], abs_tol=1e-3)

    ent, mask = obs_from_snapshot(snap, ego_idx=0)
    assert ent.shape == (ENTITY_COUNT, ENTITY_DIM)
    assert mask.shape == (ENTITY_COUNT,)
    assert torch.isfinite(ent).all()
    assert int(mask.sum().item()) == 1 + 1 + 1 + 1 + 34  # ego + ball + 1 opp + global + 34 pads


def test_dataset_binary_roundtrip(tmp_path: Path) -> None:
    snaps = [
        _make_sample_snapshot(ball_pos=(100.0 * i, 200.0 * i, 150.0), tick=i * 8)
        for i in range(5)
    ]
    trajs = [
        StateTrajectory(snapshots=snaps[:3], goal_outcome=1, sample_dt=8.0 / 120.0, source_id="a"),
        StateTrajectory(snapshots=snaps[2:], goal_outcome=-1, sample_dt=8.0 / 120.0, source_id="b"),
    ]
    traj_file = tmp_path / "trajs.bin"
    save_trajectories(traj_file, trajs)
    loaded = load_trajectories(traj_file)
    assert len(loaded) == 2
    assert loaded[0].goal_outcome == 1
    assert loaded[1].goal_outcome == -1
    assert loaded[0].source_id == "a"
    assert loaded[0].snapshots[1].to_bytes() == snaps[1].to_bytes()

    bank_file = tmp_path / "bank.bin"
    save_snapshot_bank(bank_file, snaps, metadata={"tag": "p2-test"})
    loaded_bank, meta = load_snapshot_bank(bank_file)
    assert len(loaded_bank) == len(snaps)
    assert meta["tag"] == "p2-test"
    assert loaded_bank[0].to_bytes() == snaps[0].to_bytes()


def test_extract_from_json_replay_and_rocketsim_recording(tmp_path: Path) -> None:
    frames = []
    for i in range(18):
        frames.append(
            {
                "tick_count": i * 8,
                "ball": {"pos": [0.0, -500.0 + i * 250.0, 120.0], "vel": [0.0, 1000.0, 0.0]},
                "cars": [
                    {"team": 0, "pos": [0.0, -1500.0 + i * 150.0, 17.0], "vel": [0.0, 800.0, 0.0]},
                    {"team": 1, "pos": [200.0, 2000.0 - i * 80.0, 17.0], "vel": [0.0, -400.0, 0.0]},
                ],
            }
        )
    replay_json = tmp_path / "sample.json"
    replay_json.write_text(
        json.dumps({"source_id": "test_replay", "segments": [{"goal_outcome": 1, "frames": frames}]}),
        encoding="utf-8",
    )
    extracted = extract_from_json_replay(replay_json, min_segment_steps=10)
    assert len(extracted) == 1
    assert len(extracted[0]) == 18
    assert extracted[0].goal_outcome == 1

    # Native lossless RocketSim recording with fast scripted bots
    recorded = record_rocketsim_trajectories(
        DelayedKickoffBot(),
        GoalLineCamperBot(),
        num_matches=1,
        regulation_seconds=4.0,
        base_seed=123,
        collision_meshes_dir="assets",
        min_segment_steps=5,
    )
    assert len(recorded) >= 1
    assert sum(len(t) for t in recorded) >= 30


def test_replay_value_model_and_zero_sum_scoring(tmp_path: Path) -> None:
    # Construct two clear contrasting trajectories: Blue attacking (+1) vs Orange attacking (-1)
    blue_snaps = [
        _make_sample_snapshot(
            ball_pos=(0.0, 1500.0 + i * 150.0, 120.0),
            ball_vel=(0.0, 1400.0, 0.0),
            blue_pos=(0.0, 1000.0 + i * 150.0, 17.0),
            orange_pos=(1500.0, -500.0, 17.0),
            tick=i * 8,
        )
        for i in range(16)
    ]
    orange_snaps = [swap_snapshot_teams(s) for s in blue_snaps]
    trajs = [
        StateTrajectory(snapshots=blue_snaps, goal_outcome=1, source_id="blue_win_1"),
        StateTrajectory(snapshots=orange_snaps, goal_outcome=-1, source_id="orange_win_1"),
        StateTrajectory(snapshots=blue_snaps, goal_outcome=1, source_id="blue_win_2"),
        StateTrajectory(snapshots=orange_snaps, goal_outcome=-1, source_id="orange_win_2"),
    ]
    m_cfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False)
    t_cfg = ReplayValueTrainConfig(epochs=8, batch_size=32, lr=5e-3, seed=42)
    model, metrics = train_replay_value_model(trajs, m_cfg, t_cfg, device="cpu")
    assert metrics["train_samples"] > 0
    assert metrics["val_mse"] < 0.25
    assert metrics["val_sign_acc"] >= 0.85

    # Exact zero-sum anti-symmetry: score(swap(s)) == -score(s)
    scores = score_snapshots_zero_sum(model, blue_snaps[:4], device="cpu")
    sw_scores = score_snapshots_zero_sum(model, [swap_snapshot_teams(s) for s in blue_snaps[:4]], device="cpu")
    assert torch.all(scores.abs() <= 1.0 + 1e-6)
    assert torch.allclose(scores, -sw_scores, atol=1e-5)
    assert float(scores.mean().item()) > 0.2

    # Save / load round-trip
    val_path = tmp_path / "phi_replay.pt"
    save_replay_value_model(val_path, model, metadata={"unit": "ok"})
    reloaded, meta = load_replay_value_model(val_path, device="cpu")
    assert meta["unit"] == "ok"
    reloaded_scores = score_snapshots_zero_sum(reloaded, blue_snaps[:4], device="cpu")
    assert torch.allclose(scores, reloaded_scores, atol=1e-5)

    # Also works seamlessly with live ActorCriticEntityTx (using its V_sparse head)
    live_ac = ActorCriticEntityTx(m_cfg)
    live_scores = score_snapshots_zero_sum(live_ac, blue_snaps[:4], device="cpu")
    live_sw = score_snapshots_zero_sum(live_ac, [swap_snapshot_teams(s) for s in blue_snaps[:4]], device="cpu")
    assert torch.allclose(live_scores, -live_sw, atol=1e-5)


class _BallYLinearValueModel(nn.Module):
    """Deterministic test scorer: V(s) = tanh(ball_y_norm * 2.5)."""

    def forward(self, entities: torch.Tensor, entity_mask: torch.Tensor) -> torch.Tensor:
        # Ball token is SLOT_BALL = 1; feature 1 is canonical ball_pos.y / 5120
        ball_y = entities[:, 1, 1]
        return torch.tanh(ball_y * 2.5)


def test_mine_inflection_subgames_filters_rewinds_and_mirrors() -> None:
    # Build a 60-step trajectory (4.0s at dt=1/15s):
    # - steps 0..24: contested midfield (ball near y=0 => |V| < 0.35)
    # - steps 25..45: sharp breakaway toward Orange net (y jumps 0 -> +4500 => large |Delta V|)
    # - steps 46..59: already lopsided (|V| >> 0.35, must be filtered out)
    snaps = []
    for t in range(60):
        if t < 25:
            by = 20.0 * math.sin(t * 0.2)
            bx = 100.0
        else:
            by = min(4600.0, (t - 24) * 260.0)
            bx = 100.0 + (t - 24) * 30.0
        snaps.append(
            _make_sample_snapshot(
                ball_pos=(bx, by, 120.0),
                ball_vel=(0.0, 1200.0 if t >= 24 else 50.0, 0.0),
                blue_pos=(0.0, -500.0, 17.0),
                orange_pos=(0.0, 500.0, 17.0),
                tick=t * 8,
            )
        )
    traj = StateTrajectory(snapshots=snaps, goal_outcome=1, sample_dt=8.0 / 120.0, source_id="synth")

    miner_cfg = MinerConfig(
        max_abs_v=0.35,
        min_delta_v=0.20,
        horizon_min_s=1.0,
        horizon_max_s=1.5,
        rewind_s=1.0,
        nms_s=2.0,
        max_unique_states=10,
        max_per_zone=4,
        pair_mirror=True,
        pair_team_swap=True,
    )
    bank, stats = mine_inflection_subgames([traj], _BallYLinearValueModel(), miner_cfg, device="cpu")
    assert stats["unique_selected_states"] >= 1
    assert stats["mean_abs_inflection_v"] < 0.35
    assert stats["mean_delta_v"] >= 0.20
    # 4-way Klein-group symmetry expansion (base + mirror + swap + mirror(swap))
    assert stats["final_bank_size"] == 4 * stats["unique_selected_states"]
    assert len(bank) == stats["final_bank_size"]
    # First 4 entries are exact symmetry twins of the same rewinded spawn state
    assert bank[1].to_bytes() == mirror_snapshot(bank[0]).to_bytes()
    assert bank[2].to_bytes() == swap_snapshot_teams(bank[0]).to_bytes()
    assert bank[3].to_bytes() == mirror_snapshot(swap_snapshot_teams(bank[0])).to_bytes()


def test_p2_config_and_runner_mixed_curriculum_and_annealing(tmp_path: Path) -> None:
    # Verify configs/archive/p2_train_1v1.yaml loads cleanly
    p2_cfg = load_train_config("configs/archive/p2_train_1v1.yaml")
    assert p2_cfg.curriculum.kickoff_weight == pytest.approx(0.35)
    assert p2_cfg.curriculum.snapshot_weight == pytest.approx(0.50)
    assert p2_cfg.ppo.shape_lambda_end == pytest.approx(0.0)
    assert p2_cfg.ppo.gamma_sparse_start == pytest.approx(0.990)
    assert p2_cfg.ppo.gamma_sparse_end == pytest.approx(0.995)

    # Create a small valid snapshot bank
    bank_path = tmp_path / "mini_bank.bin"
    snaps = [
        _make_sample_snapshot(ball_pos=(400.0, 600.0, 250.0)),
        mirror_snapshot(_make_sample_snapshot(ball_pos=(400.0, 600.0, 250.0))),
    ]
    save_snapshot_bank(bank_path, snaps, metadata={"test": True})

    # Fail-closed check: mixed curriculum with kickoff_weight < 0.20 MUST raise ValueError
    bad_cfg = TrainConfig(
        output_dir=str(tmp_path / "bad_run"),
        resume=False,
        sim=SimConfig(num_arenas_per_group=2, num_groups=1, num_threads_per_group=1),
        model=ModelConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False),
        ppo=PPOConfig(
            steps_per_rollout=4,
            minibatch_size=8,
            epochs=1,
            use_bf16=False,
            compile_learner=False,
            use_cuda_graph=False,
            async_learner=False,
        ),
        curriculum=CurriculumConfig(
            snapshot_bank_path=str(bank_path),
            kickoff_weight=0.10,
            procedural_weight=0.10,
            snapshot_weight=0.80,
        ),
    )
    with pytest.raises(ValueError, match="kickoff floor"):
        AsyncPPORunner(bad_cfg, device_override="cpu")

    # Valid Phase 2 run with mixed setter + lambda(1->0) + gamma_sparse(0.99->0.995) annealing
    good_cfg = TrainConfig(
        output_dir=str(tmp_path / "good_run"),
        resume=False,
        total_timesteps=256,
        checkpoint_interval_iters=0,
        log_interval_iters=0,
        sim=SimConfig(num_arenas_per_group=4, num_groups=2, num_threads_per_group=1),
        model=ModelConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False),
        ppo=PPOConfig(
            steps_per_rollout=4,
            minibatch_size=16,
            epochs=1,
            gamma_sparse=0.995,
            gamma_sparse_start=0.990,
            gamma_sparse_end=0.995,
            gamma_sparse_anneal_steps=192,
            gamma_shape=0.99,
            shape_lambda_start=1.0,
            shape_lambda_end=0.0,
            shape_lambda_anneal_steps=192,
            use_bf16=False,
            compile_learner=False,
            use_cuda_graph=False,
            async_learner=True,
            plasticity_log_interval=0,
        ),
        curriculum=CurriculumConfig(
            snapshot_bank_path=str(bank_path),
            kickoff_weight=0.35,
            procedural_weight=0.15,
            snapshot_weight=0.50,
            subgame_max_episode_seconds=12.0,
        ),
    )
    runner = AsyncPPORunner(good_cfg, device_override="cpu")
    assert runner.curriculum_snapshot_count == 2
    assert runner.curriculum_weights == pytest.approx([0.35, 0.15, 0.50])

    hist = runner.run(max_iterations=4)
    assert len(hist) == 4
    # Verify shape_lambda annealed monotonically downward and hit 0.0 by step >= 192
    assert hist[0]["ppo/shape_lambda"] > hist[-1]["ppo/shape_lambda"]
    assert hist[-1]["ppo/shape_lambda"] == pytest.approx(0.0)
    # Verify gamma_sparse annealed monotonically upward from 0.990 -> 0.995
    assert hist[0]["ppo/gamma_sparse"] < hist[-1]["ppo/gamma_sparse"]
    assert hist[-1]["ppo/gamma_sparse"] == pytest.approx(0.995)
