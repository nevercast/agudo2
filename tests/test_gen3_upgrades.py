from __future__ import annotations

from pathlib import Path

import torch

from rl.config import (
    CurriculumConfig,
    LeagueConfig,
    ModelConfig,
    PPOConfig,
    SimConfig,
    TrainConfig,
)
from rl.models import ActorCriticEntityTx
from rl.ppo.runner import AsyncPPORunner
from rl.zoo.bundle import save_checkpoint_bundle
from rl.zoo.pool import PolicyZoo, parse_bundle_mode_spec
from rl.zoo.router import ArenaPolicyRouter


def _make_dummy_bundle(
    path: Path,
    *,
    run_name: str,
    step: int,
    d_model: int = 32,
    n_layers: int = 1,
    ffn_dim: int = 64,
    action_space: str = "factored8",
    seed: int = 1,
) -> Path:
    torch.manual_seed(seed)
    cfg = ModelConfig(
        d_model=d_model,
        n_heads=4,
        n_layers=n_layers,
        ffn_dim=ffn_dim,
        action_space=action_space,
        use_bf16=False,
    )
    model = ActorCriticEntityTx(cfg)
    save_checkpoint_bundle(path, model, step=step, iteration=step, run_name=run_name)
    return path


def test_parse_bundle_mode_spec_and_zoo_mode_filtering(tmp_path: Path) -> None:
    p_base, modes = parse_bundle_mode_spec("/workspace/runs/zoo_seeds/distil_london@1")
    assert p_base == "/workspace/runs/zoo_seeds/distil_london"
    assert modes == [1]

    p_mm, modes_mm = parse_bundle_mode_spec("/workspace/runs/zoo_seeds/distil_nexto@1,2,3")
    assert p_mm == "/workspace/runs/zoo_seeds/distil_nexto"
    assert modes_mm == [1, 2, 3]

    p_plain, modes_none = parse_bundle_mode_spec("/workspace/runs/zoo_seeds/plain")
    assert p_plain == "/workspace/runs/zoo_seeds/plain"
    assert modes_none is None

    b_1v1 = _make_dummy_bundle(tmp_path / "london", run_name="distil-london", step=3, seed=11)
    b_mm = _make_dummy_bundle(tmp_path / "nexto", run_name="distil-nexto", step=3, seed=22)

    zoo = PolicyZoo(tmp_path / "zoo", max_size=8)
    e1 = zoo.register_bundle(f"{b_1v1}@1", kind="seed")
    e_mm = zoo.register_bundle(f"{b_mm}@1,2,3", kind="seed")
    assert e1.supported_modes == [1]
    assert e_mm.supported_modes == [1, 2, 3]

    # Reload from disk and verify persistence
    zoo2 = PolicyZoo(tmp_path / "zoo", max_size=8)
    assert zoo2.entries[e1.entry_id].supported_modes == [1]
    assert zoo2.entries[e_mm.entry_id].supported_modes == [1, 2, 3]

    # 1v1 sees both; 2v2 and 3v3 ONLY see multi-mode entry
    w1 = zoo2.pfsp_weights(mode="uniform", team_size=1)
    w2 = zoo2.pfsp_weights(mode="uniform", team_size=2)
    w3 = zoo2.pfsp_weights(mode="uniform", team_size=3)
    assert set(w1.keys()) == {e1.entry_id, e_mm.entry_id}
    assert set(w2.keys()) == {e_mm.entry_id}
    assert set(w3.keys()) == {e_mm.entry_id}


def test_router_weight_cache_slot_reuse_temperature_and_eviction(tmp_path: Path) -> None:
    b_seed = _make_dummy_bundle(tmp_path / "seed_mm", run_name="distil-necto", step=3, seed=101)
    b_hist1 = _make_dummy_bundle(tmp_path / "hist1", run_name="gen3", step=100, seed=102)
    b_hist2 = _make_dummy_bundle(tmp_path / "hist2", run_name="gen3", step=200, seed=103)

    zoo = PolicyZoo(tmp_path / "zoo", max_size=3)
    e_seed = zoo.register_bundle(f"{b_seed}@1,2,3", kind="seed")
    e_h1 = zoo.register_bundle(b_hist1, kind="historical", added_iter=1, supported_modes=[1, 2, 3])
    e_h2 = zoo.register_bundle(b_hist2, kind="historical", added_iter=2, supported_modes=[1, 2, 3])

    router = ArenaPolicyRouter(
        num_groups=3,
        arenas_per_group=4,
        team_size=1,
        group_team_sizes=[1, 2, 3],
        group_arenas=[4, 4, 4],
        mirror_fraction=0.5,
        max_active_opponents=2,
        device=torch.device("cpu"),
        use_bf16=False,
        use_cuda_graph=False,
        use_direct_controls=True,
        seed_temperature=0.3,
        historical_temperature=1.0,
        vram_cache_max_entries=16,
        cache_device="auto",
        seed=42,
    )

    # First refresh populates weight cache (misses) and creates persistent slots
    n_act = router.refresh_opponents(zoo, pfsp_mode="uniform")
    assert n_act >= 1
    initial_misses = router.cache_misses
    assert initial_misses >= 1
    assert router.cache_hits == 0
    assert router.total_players == 4 * 2 + 4 * 4 + 4 * 6  # 8 + 16 + 24 = 48

    # Verify temperature buffer reflects seed (0.3) vs historical (1.0)
    for g_ops in router.group_active_opponents:
        for op in g_ops:
            expected_t = 0.3 if op.entry.kind == "seed" else 1.0
            assert abs(op.temperature - expected_t) < 1e-6
            assert abs(float(op.slot.inv_temp_buf.item()) - (1.0 / expected_t)) < 1e-4

    # Capture persistent slot model object IDs before second refresh
    slot_model_ids = {k: id(v.model) for k, v in router._persistent_slots.items()}

    # Refresh 5 more times: must hit cache and reuse persistent slot models in-place (zero realloc!)
    for _ in range(5):
        router.refresh_opponents(zoo, pfsp_mode="uniform")
    assert router.cache_hits > 0
    assert router.graph_reuses > 0
    for k, old_id in slot_model_ids.items():
        assert id(router._persistent_slots[k].model) == old_id

    # Verify prune eviction: remove e_h1 from zoo and refresh -> evicted from _weight_cache
    zoo.entries.pop(e_h1.entry_id, None)
    router.refresh_opponents(zoo, pfsp_mode="uniform")
    assert e_h1.entry_id not in router._weight_cache
    assert e_seed.entry_id in zoo.entries and e_h2.entry_id in zoo.entries


def test_multimode_123_trainer_actor_branch_and_critic_reset(tmp_path: Path) -> None:
    # 1) Create a pretrained 1v1 source bundle (simulating Gen-2 750M) and two seeds (1v1-only + multi-mode)
    src_bundle = _make_dummy_bundle(tmp_path / "gen2_750m", run_name="gen2-750m", step=750_000_000, seed=777)
    seed_1v1 = _make_dummy_bundle(tmp_path / "london_1v1", run_name="distil-london", step=3, seed=888)
    seed_mm = _make_dummy_bundle(tmp_path / "nexto_mm", run_name="distil-nexto", step=3, seed=999)

    cfg = TrainConfig(
        run_name="gen3-mm-smoke",
        output_dir=str(tmp_path / "gen3_run"),
        seed=1234,
        total_timesteps=2000,
        log_interval_iters=1,
        checkpoint_interval_iters=2,
        keep_last_checkpoints=2,
        resume=True,
        sim=SimConfig(
            group_team_sizes=[1, 2, 3],
            group_num_arenas=[2, 2, 2],  # 4 + 8 + 12 = 24 players total
            num_threads_per_group=1,
            max_episode_seconds=20.0,
        ),
        model=ModelConfig(
            d_model=32,
            n_heads=4,
            n_layers=1,
            ffn_dim=64,
            action_space="factored8",
            use_bf16=False,
        ),
        ppo=PPOConfig(
            steps_per_rollout=8,  # 8 * 24 = 192 steps/iter
            minibatch_size=64,
            epochs=1,
            use_bf16=False,
            compile_learner=False,
            use_cuda_graph=False,
            async_learner=False,
            init_actor_from_bundle=str(src_bundle),
            critic_warmup_steps=200,  # Frozen on iter 1 (step 0), active on iter 2+ (step 192->384)
            actor_lr_warmup_steps=400,
        ),
        curriculum=CurriculumConfig(kickoff_weight=1.0, procedural_weight=0.0, snapshot_weight=0.0),
        league=LeagueConfig(
            enabled=True,
            mirror_fraction=0.5,
            pfsp_mode="matchmaking",
            max_active_opponents=2,
            snapshot_add_interval_iters=2,
            opponent_refresh_iters=1,
            seed_temperature=0.3,
            historical_temperature=1.0,
            vram_cache_max_entries=16,
            seed_bundles=[f"{seed_1v1}@1", f"{seed_mm}@1,2,3"],
            external_arena_fraction=0.0,
        ),
    )

    trainer = AsyncPPORunner(cfg, device_override="cpu")
    assert trainer.group_team_sizes == [1, 2, 3]
    assert trainer.total_players == 24
    assert trainer.timesteps == 0

    # Verify actor matches src_bundle exactly, while critic was freshly initialized!
    src_actor_w = torch.load(src_bundle / "weights.pt", map_location="cpu", weights_only=True)
    cur_w = trainer.learner.model.state_dict()
    assert torch.allclose(cur_w["actor_head.logits.weight"], src_actor_w["actor_head.logits.weight"])
    assert not torch.allclose(cur_w["critic_head.v_sparse.weight"], src_actor_w["critic_head.v_sparse.weight"])

    # Verify 1v1-only seed NEVER appears in 2v2 (group 1) or 3v3 (group 2) active opponents
    assert trainer.router is not None
    for g in (1, 2):
        for op in trainer.router.group_active_opponents[g]:
            assert "london" not in op.entry.entry_id

    # Run 3 training iterations (covers warmup frozen iter, unfreeze, Zoo promotion + refresh)
    cfg.total_timesteps = 3 * trainer.timesteps_per_iter
    history = trainer.run()
    assert len(history) == 3
    assert int(history[-1]["timesteps"]) == 3 * trainer.timesteps_per_iter
    assert history[0]["ppo/actor_frozen"] == 1.0
    assert history[2]["ppo/actor_frozen"] == 0.0
    assert trainer.router.cache_hits > 0

    # Verify reset_critic_on_resume sets warmup_origin_step = resumed_step cleanly
    cfg.ppo.reset_critic_on_resume = True
    cfg.ppo.critic_warmup_steps = 500
    trainer2 = AsyncPPORunner(cfg, device_override="cpu")
    assert trainer2.timesteps > 0
    assert trainer2.learner.warmup_origin_step == trainer2.timesteps


def test_gen3_multimode_config_loads_cleanly() -> None:
    from rl.config import load_train_config

    cfg = load_train_config("configs/archive/gen3_multimode_trial_30m.yaml")
    assert cfg.sim.group_team_sizes == [1, 2, 3]
    assert cfg.sim.group_num_arenas == [192, 96, 64]
    assert cfg.league.seed_temperature == 0.3
    assert cfg.league.vram_cache_max_entries == 48
    assert cfg.league.opponent_refresh_iters == 25
    assert cfg.ppo.init_actor_from_bundle == "/workspace/runs/zoo_seeds/gen2_750m"
    assert cfg.ppo.min_steady_sps >= 35000.0
    assert cfg.ppo.appo_rho_clip == 1.0


def test_appo_1lag_trust_region_rebase(tmp_path: Path) -> None:
    """APPO/V-trace 1-lag rebase reports behavior_kl & capped rho and eliminates stale-ratio pg_loss bias."""
    def _run(rho_clip: float) -> list[dict[str, float]]:
        cfg = TrainConfig(
            run_name=f"appo-test-{rho_clip}",
            output_dir=str(tmp_path / f"run_{rho_clip}"),
            seed=1234,
            total_timesteps=999_999,
            log_interval_iters=0,
            checkpoint_interval_iters=0,
            resume=False,
            sim=SimConfig(
                num_groups=1,
                group_team_sizes=[1],
                group_num_arenas=[4],
                num_threads_per_group=1,
                max_episode_seconds=20.0,
            ),
            model=ModelConfig(
                d_model=32,
                n_heads=2,
                n_layers=1,
                ffn_dim=64,
                action_space="factored8",
                use_bf16=False,
            ),
            ppo=PPOConfig(
                steps_per_rollout=16,
                minibatch_size=32,
                epochs=2,
                actor_lr=1.5e-3,
                critic_lr=1e-3,
                use_bf16=False,
                compile_learner=False,
                use_cuda_graph=False,
                async_learner=True,
                appo_rho_clip=rho_clip,
            ),
            curriculum=CurriculumConfig(kickoff_weight=1.0, procedural_weight=0.0, snapshot_weight=0.0),
            league=LeagueConfig(enabled=False),
        )
        runner = AsyncPPORunner(cfg, device_override="cpu")
        return runner.run(max_iterations=10)

    hist_off = _run(0.0)
    hist_on = _run(1.0)
    assert len(hist_on) == 10
    # Iter 1 is 0-lag (init_lp == old_lp -> behavior_kl ~ 0, rho_mean ~ 1.0)
    assert hist_on[0]["ppo/behavior_kl"] < 1e-6
    assert abs(hist_on[0]["ppo/behavior_rho_mean"] - 1.0) < 1e-5
    # Later iters have real 1-lag behavior_kl > 0 and strictly capped rho_mean <= 1.0
    assert any(r["ppo/behavior_kl"] > 1e-4 for r in hist_on[1:])
    assert all(0.0 < r["ppo/behavior_rho_mean"] <= 1.0 + 1e-6 for r in hist_on[1:])
    # Rebased APPO keeps mean approx_kl lower than raw stale-ratio 1-lag PPO
    mean_kl_off = sum(r["ppo/approx_kl"] for r in hist_off[1:]) / 9.0
    mean_kl_on = sum(r["ppo/approx_kl"] for r in hist_on[1:]) / 9.0
    assert mean_kl_on < mean_kl_off
