from __future__ import annotations

import json
import math
import struct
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
from rl.curriculum.extractor import _extract_boxcars_dict
from rl.eval.bots import DelayedKickoffBot, GoalLineCamperBot
from rl.models import ActorCriticEntityTx
from rl.ppo import AsyncPPORunner
from scripts.fix_snapshot_angvel import (
    BALL_ANG_VEL_OFFSET,
    CAR_ANG_VEL_REL_OFFSET,
    CAR_STRIDE,
    CARS_BASE_OFFSET,
    inspect_file_stats,
    migrate_file,
)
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


def _unpack_ang_vels(snap) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    raw = snap.to_bytes()
    ball = struct.unpack_from("<3f", raw, BALL_ANG_VEL_OFFSET)
    car0 = struct.unpack_from("<3f", raw, CARS_BASE_OFFSET + 0 * CAR_STRIDE + CAR_ANG_VEL_REL_OFFSET)
    car1 = struct.unpack_from("<3f", raw, CARS_BASE_OFFSET + 1 * CAR_STRIDE + CAR_ANG_VEL_REL_OFFSET)
    return ball, car0, car1


def test_boxcars_extractor_divides_ue3_angular_velocity_by_100() -> None:
    """Synthetic rrrocket/boxcars JSON fixture must divide UE3 angular_velocity by 100.0 & clamp."""
    objects = [
        "TAGame.Team_Soccar_TA:Team0",              # 0
        "TAGame.Team_Soccar_TA:Team1",              # 1
        "Archetypes.Ball.Ball_Default",             # 2
        "Archetypes.Car.Car_Default",               # 3
        "Engine.PlayerReplicationInfo:Team",        # 4
        "Engine.Pawn:PlayerReplicationInfo",        # 5
        "TAGame.RBActor_TA:ReplicatedRBState",      # 6
    ]
    frames = []
    for f_idx in range(20):
        new_actors = []
        updated_actors = []
        if f_idx == 0:
            new_actors = [
                {"actor_id": 1, "object_id": 0},   # Team0 (Blue)
                {"actor_id": 2, "object_id": 1},   # Team1 (Orange)
                {"actor_id": 10, "object_id": 2},  # Ball
                {"actor_id": 20, "object_id": 3},  # Car Blue
                {"actor_id": 21, "object_id": 3},  # Car Orange
            ]
            updated_actors.extend(
                [
                    {"actor_id": 100, "object_id": 4, "attribute": {"ActiveActor": {"actor": 1}}},
                    {"actor_id": 101, "object_id": 4, "attribute": {"ActiveActor": {"actor": 2}}},
                    {"actor_id": 20, "object_id": 5, "attribute": {"ActiveActor": {"actor": 100}}},
                    {"actor_id": 21, "object_id": 5, "attribute": {"ActiveActor": {"actor": 101}}},
                ]
            )

        if f_idx < 10:
            # In-bounds UE3 fixed-point values (100x rad/s)
            ball_ang = {"x": 240.0, "y": -180.0, "z": 300.0}
            c0_ang = {"x": 150.0, "y": -200.0, "z": 100.0}
            c1_ang = {"x": -100.0, "y": 50.0, "z": -300.0}
        else:
            # Exceeds RocketSim caps even after /100.0 -> must clamp Euclidean norm to 6.0 / 5.5
            ball_ang = {"x": 900.0, "y": 0.0, "z": 0.0}
            c0_ang = {"x": 0.0, "y": 800.0, "z": 0.0}
            c1_ang = {"x": 0.0, "y": 0.0, "z": -700.0}

        updated_actors.extend(
            [
                {
                    "actor_id": 10,
                    "object_id": 6,
                    "attribute": {
                        "RigidBody": {
                            "location": {"x": 100.0, "y": 200.0, "z": 120.0},
                            "linear_velocity": {"x": 50.0, "y": 400.0, "z": 0.0},
                            "angular_velocity": ball_ang,
                        }
                    },
                },
                {
                    "actor_id": 20,
                    "object_id": 6,
                    "attribute": {
                        "RigidBody": {
                            "location": {"x": -400.0, "y": -1000.0, "z": 17.0},
                            "linear_velocity": {"x": 0.0, "y": 800.0, "z": 0.0},
                            "angular_velocity": c0_ang,
                            "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                        }
                    },
                },
                {
                    "actor_id": 21,
                    "object_id": 6,
                    "attribute": {
                        "RigidBody": {
                            "location": {"x": 400.0, "y": 1000.0, "z": 17.0},
                            "linear_velocity": {"x": 0.0, "y": -800.0, "z": 0.0},
                            "angular_velocity": c1_ang,
                            "rotation": {"x": 0.0, "y": 0.0, "z": 1.0, "w": 0.0},
                        }
                    },
                },
            ]
        )
        frames.append(
            {
                "time": f_idx * (8.0 / 120.0),
                "new_actors": new_actors,
                "deleted_actors": [],
                "updated_actors": updated_actors,
            }
        )

    parsed = {
        "properties": {"Goals": [{"frame": 19, "PlayerTeam": 0}]},
        "objects": objects,
        "network_frames": {"frames": frames},
    }
    trajs = _extract_boxcars_dict(parsed, source_id="synth_ue3", min_segment_steps=5)
    assert len(trajs) == 1
    snaps = trajs[0].snapshots
    assert len(snaps) == 20

    # Normal in-bounds frame: exact /100.0
    ball_w, c0_w, c1_w = _unpack_ang_vels(snaps[0])
    assert ball_w == pytest.approx((2.4, -1.8, 3.0), abs=1e-4)
    assert c0_w == pytest.approx((1.5, -2.0, 1.0), abs=1e-4)
    assert c1_w == pytest.approx((-1.0, 0.5, -3.0), abs=1e-4)

    # Clamped frame: norm capped at 6.0 (ball) and 5.5 (cars)
    ball_w2, c0_w2, c1_w2 = _unpack_ang_vels(snaps[15])
    assert ball_w2 == pytest.approx((6.0, 0.0, 0.0), abs=1e-4)
    assert c0_w2 == pytest.approx((0.0, 5.5, 0.0), abs=1e-4)
    assert c1_w2 == pytest.approx((0.0, 0.0, -5.5), abs=1e-4)

    # Step-0 obs_entity ang_vel channels stay strictly within [-1, 1]
    ent, _ = obs_from_snapshot(snaps[15], ego_idx=0)
    assert float(ent[1, 12:15].abs().max().item()) <= 1.001
    assert float(ent[0, 15:18].abs().max().item()) <= 1.001


def test_fix_snapshot_angvel_bank_and_traj_idempotent(tmp_path: Path) -> None:
    """fix_snapshot_angvel.py must migrate both AG2BANK1 & AG2TRAJ1 and be strictly idempotent."""
    corrupt_snaps = [
        build_snapshot_from_state(
            num_blue=1,
            num_orange=1,
            tick_count=8,
            ball_pos=(250.0, -500.0, 180.0),
            ball_vel=(100.0, 600.0, 20.0),
            ball_ang_vel=(300.0, -400.0, 0.0),  # -> (3.0, -4.0, 0.0)
            cars=[
                {
                    "team": 0,
                    "pos": (-500.0, -1200.0, 17.0),
                    "vel": (0.0, 700.0, 0.0),
                    "ang_vel": (200.0, 100.0, -200.0),  # -> (2.0, 1.0, -2.0)
                    "yaw": 0.5,
                    "pitch": 0.0,
                    "roll": 0.0,
                    "boost": 50.0,
                    "is_on_ground": True,
                },
                {
                    "team": 1,
                    "pos": (600.0, 1400.0, 17.0),
                    "vel": (0.0, -700.0, 0.0),
                    "ang_vel": (-150.0, 250.0, 50.0),  # -> (-1.5, 2.5, 0.5)
                    "yaw": -1.2,
                    "pitch": 0.0,
                    "roll": 0.0,
                    "boost": 40.0,
                    "is_on_ground": True,
                },
            ],
        ),
        build_snapshot_from_state(
            num_blue=1,
            num_orange=1,
            tick_count=16,
            ball_pos=(-100.0, 300.0, 200.0),
            ball_vel=(-200.0, 300.0, 50.0),
            ball_ang_vel=(800.0, 600.0, 0.0),  # norm=1000 -> /100=10 -> clamp norm 6.0 -> (4.8, 3.6, 0.0)
            cars=[
                {
                    "team": 0,
                    "pos": (-300.0, -900.0, 17.0),
                    "vel": (100.0, 500.0, 0.0),
                    "ang_vel": (0.0, 0.0, -700.0),  # -> clamp norm 5.5 -> (0.0, 0.0, -5.5)
                    "yaw": 0.2,
                    "pitch": 0.0,
                    "roll": 0.0,
                    "boost": 70.0,
                    "is_on_ground": True,
                },
                {
                    "team": 1,
                    "pos": (300.0, 900.0, 17.0),
                    "vel": (-100.0, -500.0, 0.0),
                    "ang_vel": (0.0, 0.0, 0.0),
                    "yaw": -2.0,
                    "pitch": 0.0,
                    "roll": 0.0,
                    "boost": 20.0,
                    "is_on_ground": True,
                },
            ],
        ),
    ]

    # --- 1) AG2BANK1 ---
    bank_path = tmp_path / "corrupt_bank.bin"
    save_snapshot_bank(bank_path, corrupt_snaps, metadata={"tag": "unit-bank"})

    res1 = migrate_file(bank_path, chunk_mb=1)
    assert res1.status == "migrated"
    assert res1.before is not None and res1.after is not None
    assert res1.before["ball_pct_gt_6_01"] == pytest.approx(100.0)
    assert res1.before["ego_pct_gt_5_51"] == pytest.approx(100.0)
    assert res1.after["ball_pct_gt_6_01"] == 0.0
    assert res1.after["ego_pct_gt_5_51"] == 0.0
    assert res1.after["all_cars_pct_gt_5_51"] == 0.0

    fixed_snaps, meta = load_snapshot_bank(bank_path)
    assert meta["tag"] == "unit-bank"
    assert meta["ang_vel_fixed"] is True
    assert len(fixed_snaps) == 2

    b0, c00, c01 = _unpack_ang_vels(fixed_snaps[0])
    assert b0 == pytest.approx((3.0, -4.0, 0.0), abs=1e-4)
    assert c00 == pytest.approx((2.0, 1.0, -2.0), abs=1e-4)
    assert c01 == pytest.approx((-1.5, 2.5, 0.5), abs=1e-4)

    b1, c10, c11 = _unpack_ang_vels(fixed_snaps[1])
    assert b1 == pytest.approx((4.8, 3.6, 0.0), abs=1e-4)
    assert c10 == pytest.approx((0.0, 0.0, -5.5), abs=1e-4)
    assert c11 == pytest.approx((0.0, 0.0, 0.0), abs=1e-4)

    # Non-ang_vel fields preserved intact
    assert snapshot_summary(fixed_snaps[0])["ball_pos"] == pytest.approx(
        snapshot_summary(corrupt_snaps[0])["ball_pos"], abs=1e-4
    )

    # Second run MUST be a strict byte-identical no-op
    bytes_after_first = bank_path.read_bytes()
    res2 = migrate_file(bank_path, chunk_mb=1)
    assert res2.status == "skipped"
    assert bank_path.read_bytes() == bytes_after_first

    # --- 2) AG2TRAJ1 ---
    traj_path = tmp_path / "corrupt_traj.bin"
    save_trajectories(
        traj_path,
        [StateTrajectory(snapshots=corrupt_snaps, goal_outcome=1, source_id="traj-unit")],
    )

    tres1 = migrate_file(traj_path, chunk_mb=1)
    assert tres1.status == "migrated"
    assert tres1.before is not None and tres1.after is not None
    assert tres1.before["ball_pct_gt_6_01"] == pytest.approx(100.0)
    assert tres1.after["ball_pct_gt_6_01"] == 0.0
    assert tres1.after["ego_pct_gt_5_51"] == 0.0

    # Verify top-level header flag and full trajectory reload
    with traj_path.open("rb") as f:
        assert f.read(8) == b"AG2TRAJ1"
        (mlen,) = struct.unpack("<I", f.read(4))
        thdr = json.loads(f.read(mlen).decode("utf-8"))
        assert thdr["ang_vel_fixed"] is True

    reloaded_trajs = load_trajectories(traj_path)
    assert len(reloaded_trajs) == 1
    assert reloaded_trajs[0].goal_outcome == 1
    assert reloaded_trajs[0].source_id == "traj-unit"
    tb1, tc10, _ = _unpack_ang_vels(reloaded_trajs[0].snapshots[1])
    assert tb1 == pytest.approx((4.8, 3.6, 0.0), abs=1e-4)
    assert tc10 == pytest.approx((0.0, 0.0, -5.5), abs=1e-4)

    # Second run MUST be a strict byte-identical no-op
    traj_bytes_after_first = traj_path.read_bytes()
    tres2 = migrate_file(traj_path, chunk_mb=1)
    assert tres2.status == "skipped"
    assert traj_path.read_bytes() == traj_bytes_after_first


def test_local_migrated_snapshot_banks_angvel_and_step0_obs() -> None:
    """All local migrated subgames_*.bin & bucket_*.bin must have 0.0% OOB ang_vel & clean Step-0 obs."""
    bank_files = sorted(
        [
            *Path("data/kaggle_replays").glob("subgames_*.bin"),
            *Path("data/kaggle_replays_v2").glob("subgames_*.bin"),
            *Path("data/kaggle_replays_v2").glob("bucket_*.bin"),
        ]
    )
    if not bank_files:
        pytest.skip("No local replay snapshot banks present")

    for bank_path in bank_files:
        res = inspect_file_stats(bank_path)
        assert res.status == "checked_fixed", f"{bank_path} missing ang_vel_fixed flag"
        assert res.after is not None
        assert res.after["ball_pct_gt_6_01"] == 0.0, f"{bank_path}: {res.after}"
        assert res.after["ego_pct_gt_5_51"] == 0.0, f"{bank_path}: {res.after}"
        assert res.after["all_cars_pct_gt_5_51"] == 0.0, f"{bank_path}: {res.after}"
        assert res.after["ball_max_norm"] <= 6.01, f"{bank_path}: {res.after}"
        assert res.after["all_cars_max_norm"] <= 5.51, f"{bank_path}: {res.after}"

        snaps, meta = load_snapshot_bank(bank_path)
        assert meta.get("ang_vel_fixed") is True
        step = max(1, len(snaps) // 128)
        for snap in snaps[::step]:
            ent, mask = obs_from_snapshot(snap, ego_idx=0)
            assert torch.isfinite(ent).all()
            # Ball and car ang_vel obs channels are strictly bounded to [-1, 1]
            assert float(ent[1, 12:15].abs().max().item()) <= 1.005
            for slot in (0, 2, 3, 4, 5, 6):
                if int(mask[slot].item()) != 0:
                    assert float(ent[slot, 15:18].abs().max().item()) <= 1.005
            # Car/ball tokens < 5.0; full 42-token obs < 6.0 (zero ±100.0 spikes; tilted wall pads reach ~5.35)
            assert float(ent[:7].abs().max().item()) < 5.0
            assert float(ent.abs().max().item()) < 6.0


def test_group_subgame_max_episode_seconds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-group subgame_max_episode_seconds must reach make_sim_group per group and reject bad shapes."""
    import rl.ppo.runner as runner_mod

    bank_1 = tmp_path / "b1.bin"
    bank_2 = tmp_path / "b2.bin"
    bank_3 = tmp_path / "b3.bin"
    for p, ts in ((bank_1, 1), (bank_2, 2), (bank_3, 3)):
        cars = []
        for t in (0, 1):
            for idx in range(ts):
                y_sign = -1.0 if t == 0 else 1.0
                cars.append(
                    {
                        "team": t,
                        "pos": (-400.0 + idx * 350.0, y_sign * (1200.0 + idx * 200.0), 17.0),
                        "vel": (0.0, -y_sign * 400.0, 0.0),
                        "ang_vel": (0.0, 0.0, 0.1),
                        "yaw": 1.1 if t == 0 else -1.1,
                        "pitch": 0.0,
                        "roll": 0.0,
                        "boost": 50.0,
                        "is_on_ground": True,
                    }
                )
        snap = build_snapshot_from_state(
            num_blue=ts,
            num_orange=ts,
            tick_count=16,
            ball_pos=(200.0, 300.0, 220.0),
            ball_vel=(100.0, 200.0, 50.0),
            ball_ang_vel=(0.2, -0.1, 0.3),
            cars=cars,
        )
        save_snapshot_bank(p, [snap], metadata={"ang_vel_fixed": True})

    seen_caps: list[float] = []
    orig_make = runner_mod.make_sim_group

    def _spy_make_sim_group(*args, **kwargs):
        seen_caps.append(float(kwargs.get("subgame_max_episode_seconds", -1.0)))
        return orig_make(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "make_sim_group", _spy_make_sim_group)

    cfg = TrainConfig(
        run_name="test-group-subgame-caps",
        output_dir=str(tmp_path / "out"),
        total_timesteps=256,
        sim=SimConfig(
            num_groups=3,
            group_team_sizes=[1, 2, 3],
            group_num_arenas=[2, 2, 2],
            num_threads_per_group=1,
        ),
        model=ModelConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False),
        ppo=PPOConfig(
            steps_per_rollout=4,
            minibatch_size=8,
            microbatch_size=8,
            use_bf16=False,
            compile_learner=False,
            use_learner_cuda_graph=False,
            use_cuda_graph=False,
            async_learner=False,
        ),
        curriculum=CurriculumConfig(
            group_snapshot_banks=[str(bank_1), str(bank_2), str(bank_3)],
            kickoff_weight=0.4,
            snapshot_weight=0.6,
            subgame_max_episode_seconds=25.0,
            group_subgame_max_episode_seconds=[25.0, 40.0, 45.0],
        ),
    )

    runner = AsyncPPORunner(cfg)
    assert seen_caps == [25.0, 40.0, 45.0]
    assert runner.group_subgame_max_episode_seconds == [25.0, 40.0, 45.0]

    # Length mismatch must raise ValueError
    cfg_bad = TrainConfig(
        run_name="test-group-subgame-caps-bad",
        output_dir=str(tmp_path / "out_bad"),
        sim=SimConfig(num_groups=3, group_team_sizes=[1, 2, 3], group_num_arenas=[2, 2, 2], num_threads_per_group=1),
        model=ModelConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False),
        ppo=PPOConfig(steps_per_rollout=4, minibatch_size=8, microbatch_size=8, use_bf16=False, compile_learner=False, use_learner_cuda_graph=False, use_cuda_graph=False, async_learner=False),
        curriculum=CurriculumConfig(
            group_snapshot_banks=[str(bank_1), str(bank_2), str(bank_3)],
            kickoff_weight=0.4,
            snapshot_weight=0.6,
            group_subgame_max_episode_seconds=[25.0, 40.0],
        ),
    )
    with pytest.raises(ValueError, match="group_subgame_max_episode_seconds"):
        AsyncPPORunner(cfg_bad)

