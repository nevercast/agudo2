from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest
import torch

from rl.config import (
    CurriculumConfig,
    LeagueConfig,
    ModelConfig,
    PPOConfig,
    SimConfig,
    TrainConfig,
    load_train_config,
)
from rl.curriculum import ReplayValueNet, save_replay_value_model
from rl.curriculum.extractor import _extract_boxcars_dict
from rl.models import ActorCriticEntityTx
from rl.ppo import AsyncPPORunner
from rl.zoo import ArenaPolicyRouter, PolicyZoo, save_checkpoint_bundle
from scripts.ingest_kaggle_replays import select_top_replays_from_metadata


def test_ent_coef_decay_goals_per_min_and_phi_replay_pbrs(tmp_path: Path) -> None:
    m_cfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False)
    phi_net = ReplayValueNet(m_cfg)
    phi_path = tmp_path / "phi_replay.pt"
    save_replay_value_model(phi_path, phi_net, metadata={"test": True})

    cfg = TrainConfig(
        output_dir=str(tmp_path / "pbrs_run"),
        resume=False,
        total_timesteps=256,
        checkpoint_interval_iters=0,
        log_interval_iters=0,
        sim=SimConfig(num_arenas_per_group=4, num_groups=2, num_threads_per_group=1),
        model=m_cfg,
        ppo=PPOConfig(
            steps_per_rollout=4,
            minibatch_size=16,
            epochs=1,
            ent_coef=0.008,
            ent_coef_start=0.008,
            ent_coef_end=0.002,
            ent_coef_anneal_steps=192,
            use_bf16=False,
            compile_learner=False,
            use_cuda_graph=False,
            async_learner=True,
            plasticity_log_interval=0,
        ),
        curriculum=CurriculumConfig(
            phi_replay_pbrs_path=str(phi_path),
            phi_replay_pbrs_weight=0.5,
        ),
    )
    runner = AsyncPPORunner(cfg, device_override="cpu")
    hist = runner.run(max_iterations=4)
    assert len(hist) == 4
    assert hist[0]["ppo/ent_coef"] > hist[-1]["ppo/ent_coef"]
    assert hist[-1]["ppo/ent_coef"] == pytest.approx(0.002)
    assert all(row["ppo/goals_per_min"] >= 0.0 for row in hist)
    assert all("ppo/phi_replay_mean" in row and math.isfinite(row["ppo/phi_replay_mean"]) for row in hist)
    assert all("ppo/phi_replay_pbrs_std" in row and row["ppo/phi_replay_pbrs_std"] >= 0.0 for row in hist)


def test_boxcars_parser_pri_team_boost_quaternion_and_kaggle_selector(tmp_path: Path) -> None:
    # Build a synthetic boxcars `-n` JSON dict for a 2v2 segment with real PRI/Team/Boost/Quat links
    objects = [
        "Archetypes.Teams.Team0",                      # 0
        "Archetypes.Teams.Team1",                      # 1
        "Archetypes.Ball.Ball_Default",                # 2
        "Archetypes.Car.Car_Default",                  # 3
        "TAGame.PRI_TA",                               # 4
        "TAGame.CarComponent_Boost_TA",                # 5
        "Engine.PlayerReplicationInfo:Team",           # 6
        "Engine.Pawn:PlayerReplicationInfo",           # 7
        "TAGame.CarComponent_TA:Vehicle",              # 8
        "TAGame.CarComponent_Boost_TA:ReplicatedBoostAmount",  # 9
        "TAGame.RBActor_TA:ReplicatedRBState",         # 10
    ]
    frames = []
    # Frame 0: spawn teams, 4 PRIs, 4 cars, 1 ball, 1 boost component
    frames.append(
        {
            "time": 0.0,
            "new_actors": [
                {"actor_id": 10, "object_id": 0},
                {"actor_id": 11, "object_id": 1},
                {"actor_id": 20, "object_id": 2},
                {"actor_id": 30, "object_id": 4},
                {"actor_id": 31, "object_id": 4},
                {"actor_id": 32, "object_id": 4},
                {"actor_id": 33, "object_id": 4},
                {"actor_id": 40, "object_id": 3},
                {"actor_id": 41, "object_id": 3},
                {"actor_id": 42, "object_id": 3},
                {"actor_id": 43, "object_id": 3},
                {"actor_id": 50, "object_id": 5},
            ],
            "deleted_actors": [],
            "updated_actors": [
                {"actor_id": 30, "object_id": 6, "attribute": {"ActiveActor": {"actor": 10}}},
                {"actor_id": 31, "object_id": 6, "attribute": {"ActiveActor": {"actor": 10}}},
                {"actor_id": 32, "object_id": 6, "attribute": {"ActiveActor": {"actor": 11}}},
                {"actor_id": 33, "object_id": 6, "attribute": {"ActiveActor": {"actor": 11}}},
                {"actor_id": 40, "object_id": 7, "attribute": {"ActiveActor": {"actor": 30}}},
                {"actor_id": 41, "object_id": 7, "attribute": {"ActiveActor": {"actor": 31}}},
                {"actor_id": 42, "object_id": 7, "attribute": {"ActiveActor": {"actor": 32}}},
                {"actor_id": 43, "object_id": 7, "attribute": {"ActiveActor": {"actor": 33}}},
                {"actor_id": 50, "object_id": 8, "attribute": {"ActiveActor": {"actor": 40}}},
                {"actor_id": 50, "object_id": 9, "attribute": {"Byte": 255}},
            ],
        }
    )
    for f in range(1, 30):
        frames.append(
            {
                "time": f * (1.0 / 15.0),
                "new_actors": [],
                "deleted_actors": [],
                "updated_actors": [
                    {
                        "actor_id": 20,
                        "object_id": 10,
                        "attribute": {
                            "RigidBody": {
                                "location": {"x": 0.0, "y": f * 80.0, "z": 120.0},
                                "linear_velocity": {"x": 0.0, "y": 1200.0, "z": 0.0},
                                "angular_velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
                            }
                        },
                    },
                    {
                        "actor_id": 40,
                        "object_id": 10,
                        "attribute": {
                            "RigidBody": {
                                "location": {"x": -500.0, "y": -1000.0 + f * 50.0, "z": 17.0},
                                "linear_velocity": {"x": 0.0, "y": 800.0, "z": 0.0},
                                "rotation": {"x": 0.0, "y": 0.0, "z": 0.7071, "w": 0.7071},
                            }
                        },
                    },
                ],
            }
        )

    parsed = {
        "properties": {"Goals": [{"frame": 25, "PlayerTeam": 0}]},
        "objects": objects,
        "network_frames": {"frames": frames},
    }
    trajs = _extract_boxcars_dict(parsed, source_id="ssl_2v2", min_segment_steps=10, expected_team_size=2)
    assert len(trajs) == 1
    assert trajs[0].goal_outcome == 1
    assert trajs[0].snapshots[0].num_blue == 2
    assert trajs[0].snapshots[0].num_orange == 2

    # Test Kaggle metadata.json ranking & duration filtering
    meta_file = tmp_path / "metadata.json"
    lines = [
        json.dumps({"id": "short_forfeit", "duration": 90, "skill_score": 2200}),
        json.dumps({"id": "low_mmr", "duration": 300, "skill_score": 1400}),
        json.dumps({"id": "ssl_top", "duration": 310, "skill_score": 2150}),
        json.dumps({"id": "gc3_mid", "duration": 305, "skill_score": 1850}),
    ]
    meta_file.write_text("\n".join(lines), encoding="utf-8")
    selected = select_top_replays_from_metadata(meta_file, max_replays=2, min_duration_s=240.0)
    assert selected == ["ssl_top", "gc3_mid"]


def test_policy_zoo_pfsp_sampling_and_persistence(tmp_path: Path) -> None:
    m_cfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False)
    b_easy = tmp_path / "b_easy"
    b_hard = tmp_path / "b_hard"
    b_even = tmp_path / "b_even"
    save_checkpoint_bundle(b_easy, ActorCriticEntityTx(m_cfg), step=100, iteration=1, run_name="easy")
    save_checkpoint_bundle(b_hard, ActorCriticEntityTx(m_cfg), step=200, iteration=2, run_name="hard")
    save_checkpoint_bundle(b_even, ActorCriticEntityTx(m_cfg), step=300, iteration=3, run_name="even")

    zoo_dir = tmp_path / "zoo"
    zoo = PolicyZoo(zoo_dir, max_size=10, ema_alpha=0.25)
    e_easy = zoo.register_bundle(b_easy, kind="seed", added_iter=0)
    e_hard = zoo.register_bundle(b_hard, kind="historical", added_iter=1)
    e_even = zoo.register_bundle(b_even, kind="historical", added_iter=2)

    for _ in range(15):
        zoo.record_goal_event(e_easy.entry_id, main_scored=True)   # winrate -> ~1.0
        zoo.record_goal_event(e_hard.entry_id, main_scored=False)  # winrate -> ~0.0
    zoo.record_goal_event(e_even.entry_id, main_scored=True)
    zoo.record_goal_event(e_even.entry_id, main_scored=False)
    zoo.save()

    w_hard = zoo.pfsp_weights(mode="hard", power=2.0)
    assert w_hard[e_hard.entry_id] > w_hard[e_even.entry_id] > w_hard[e_easy.entry_id]

    w_var = zoo.pfsp_weights(mode="variance", power=2.0)
    assert w_var[e_even.entry_id] > w_var[e_hard.entry_id]
    assert w_var[e_even.entry_id] > w_var[e_easy.entry_id]

    # Reload from atomic JSON index
    zoo2 = PolicyZoo(zoo_dir)
    assert len(zoo2) == 3
    assert zoo2.entries[e_hard.entry_id].losses == 15
    picks = zoo2.sample_pfsp(2, mode="hard", rng=random.Random(7))
    assert len(picks) == 2 and picks[0].entry_id != picks[1].entry_id


@pytest.mark.parametrize("team_size", [1, 2])
def test_phase3_league_router_and_runner_end_to_end(tmp_path: Path, team_size: int) -> None:
    p3_cfg = load_train_config("configs/archive/p3_league_1v1.yaml")
    assert p3_cfg.league.enabled is True
    assert p3_cfg.league.mirror_fraction == pytest.approx(0.65)

    m_cfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False)
    seed_bundle = tmp_path / "seed_opp"
    save_checkpoint_bundle(
        seed_bundle, ActorCriticEntityTx(m_cfg), step=100, iteration=1, run_name="seed_opp"
    )

    cfg = TrainConfig(
        run_name=f"p3-smoke-{team_size}v{team_size}",
        output_dir=str(tmp_path / f"run_{team_size}v{team_size}"),
        resume=False,
        total_timesteps=512 * team_size,
        checkpoint_interval_iters=0,
        log_interval_iters=0,
        sim=SimConfig(
            num_arenas_per_group=4,
            num_groups=2,
            team_size=team_size,
            num_threads_per_group=1,
        ),
        model=m_cfg,
        ppo=PPOConfig(
            steps_per_rollout=4,
            minibatch_size=16,
            epochs=1,
            use_bf16=False,
            compile_learner=False,
            use_cuda_graph=False,
            async_learner=True,
            plasticity_log_interval=0,
        ),
        league=LeagueConfig(
            enabled=True,
            mirror_fraction=0.50,
            pfsp_mode="hard",
            max_active_opponents=2,
            snapshot_add_interval_iters=2,
            opponent_refresh_iters=2,
            seed_bundles=[str(seed_bundle)],
        ),
    )

    runner = AsyncPPORunner(cfg, device_override="cpu")
    assert runner.zoo is not None and runner.router is not None
    assert len(runner.zoo) == 1
    assert runner.router.has_active_opponents

    # Exactly 50% mirror (all players train) + 50% Zoo (half of players train) => 75% total train!
    expected_train_players = int(round(runner.total_players * 0.75))
    assert int(runner.router.train_player_mask.sum().item()) == expected_train_players

    hist = runner.run(max_iterations=4)
    assert len(hist) == 4
    # Snapshot promoted every 2 iters -> initial seed (1) + iter 2 + iter 4 = 3 entries in Zoo!
    assert len(runner.zoo) == 3
    assert hist[-1]["league/zoo_size"] >= 2.0
    assert hist[-1]["league/active_opponents"] >= 1.0


def test_low_sps_watchdog_trips_after_warmup(tmp_path: Path) -> None:
    m_cfg = ModelConfig(d_model=16, n_heads=2, n_layers=1, ffn_dim=32, use_bf16=False)
    cfg = TrainConfig(
        output_dir=str(tmp_path / "watchdog_run"),
        resume=False,
        total_timesteps=2048,
        checkpoint_interval_iters=0,
        log_interval_iters=0,
        sim=SimConfig(num_arenas_per_group=2, num_groups=2, num_threads_per_group=1),
        model=m_cfg,
        ppo=PPOConfig(
            steps_per_rollout=2,
            minibatch_size=8,
            epochs=1,
            use_bf16=False,
            compile_learner=False,
            use_cuda_graph=False,
            async_learner=True,
            plasticity_log_interval=0,
            min_steady_sps=1e9,
        ),
    )
    runner = AsyncPPORunner(cfg, device_override="cpu")
    with pytest.raises(RuntimeError, match="Low-SPS watchdog tripped"):
        runner.run(max_iterations=12)


def test_policy_zoo_winrate_aware_eviction_and_disk_cleanup(tmp_path: Path) -> None:
    m_cfg = ModelConfig(d_model=16, n_heads=2, n_layers=1, ffn_dim=32, use_bf16=False)
    zoo_dir = tmp_path / "zoo"
    zoo = PolicyZoo(zoo_dir, max_size=3, ema_alpha=0.5)

    # External seed bundle (must never be evicted or deleted)
    ext_seed = tmp_path / "external_seed"
    save_checkpoint_bundle(ext_seed, ActorCriticEntityTx(m_cfg), step=10, iteration=1, run_name="seed")
    e_seed = zoo.register_bundle(ext_seed, kind="seed", added_iter=0)

    # Hard older historical snapshot (inside zoo_dir)
    hard_dir = zoo_dir / "snap_hard"
    save_checkpoint_bundle(hard_dir, ActorCriticEntityTx(m_cfg), step=100, iteration=10, run_name="run")
    e_hard = zoo.register_bundle(hard_dir, kind="historical", added_iter=10)
    for _ in range(12):
        zoo.record_goal_event(e_hard.entry_id, main_scored=False)  # hard: main loses

    # Easy newer historical snapshot (inside zoo_dir) -> should be evicted BEFORE hard older one!
    easy_dir = zoo_dir / "snap_easy"
    save_checkpoint_bundle(easy_dir, ActorCriticEntityTx(m_cfg), step=200, iteration=20, run_name="run")
    e_easy = zoo.register_bundle(easy_dir, kind="historical", added_iter=20)
    for _ in range(12):
        zoo.record_goal_event(e_easy.entry_id, main_scored=True)  # dominated: main wins ~100%

    # Adding 4th entry exceeds max_size=3 -> must evict e_easy and delete easy_dir on disk
    new_dir = zoo_dir / "snap_new"
    save_checkpoint_bundle(new_dir, ActorCriticEntityTx(m_cfg), step=300, iteration=30, run_name="run")
    e_new = zoo.register_bundle(new_dir, kind="historical", added_iter=30)

    assert len(zoo) == 3
    assert e_seed.entry_id in zoo.entries and ext_seed.is_dir()
    assert e_hard.entry_id in zoo.entries and hard_dir.is_dir()
    assert e_new.entry_id in zoo.entries and new_dir.is_dir()
    assert e_easy.entry_id not in zoo.entries
    assert not easy_dir.exists()


def test_soften_action_logits_scales_resumed_head_and_infer_actor(tmp_path: Path) -> None:
    m_cfg = ModelConfig(d_model=16, n_heads=2, n_layers=1, ffn_dim=32, use_bf16=False)
    out_dir = tmp_path / "soften_run"
    model = ActorCriticEntityTx(m_cfg)
    with torch.no_grad():
        model.actor_head.logits.weight.fill_(2.0)
        model.actor_head.logits.bias.fill_(-4.0)
    save_checkpoint_bundle(
        out_dir / "checkpoints" / "step_000000001000",
        model,
        step=1000,
        iteration=5,
        run_name="soften-test",
    )

    cfg = TrainConfig(
        output_dir=str(out_dir),
        resume=True,
        total_timesteps=2000,
        checkpoint_interval_iters=0,
        log_interval_iters=0,
        sim=SimConfig(num_arenas_per_group=2, num_groups=2, num_threads_per_group=1),
        model=m_cfg,
        ppo=PPOConfig(
            steps_per_rollout=2,
            minibatch_size=8,
            epochs=1,
            use_bf16=False,
            compile_learner=False,
            use_cuda_graph=False,
            async_learner=True,
            plasticity_log_interval=0,
            soften_action_logits=2.0,
            jump_logit_bias_boost=6.0,
        ),
    )
    runner = AsyncPPORunner(cfg, device_override="cpu")
    assert torch.allclose(runner.learner.model.actor_head.logits.weight, torch.full_like(model.actor_head.logits.weight, 1.0))
    assert torch.allclose(runner.infer_actor.actor_head.logits.weight, torch.full_like(model.actor_head.logits.weight, 1.0))
    # Bias started at -4.0 -> /2.0 = -2.0 -> +6.0 on exactly 18 jump actions = +4.0, rest remain -2.0
    b_lrn = runner.learner.model.actor_head.logits.bias
    b_inf = runner.infer_actor.actor_head.logits.bias
    assert torch.allclose(b_lrn, b_inf)
    assert int((b_lrn > 0.0).sum().item()) == 18
    assert torch.allclose(b_lrn[b_lrn > 0.0], torch.full((18,), 4.0))
    assert torch.allclose(b_lrn[b_lrn <= 0.0], torch.full((72,), -2.0))
