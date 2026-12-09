from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from rl.config import LeagueConfig, ModelConfig, PPOConfig, SimConfig, TrainConfig, load_train_config
from rl.eval.bots import ACTION_TABLE_90, ElementBot, EntityTxPolicy
from rl.eval.runner import run_match_1v1
from rl.models import (
    ACTION90_JUMP_PROBE_IDX,
    ActorCriticEntityTx,
    controls_to_factored_bins,
    evaluate_factored_actions,
    factored_active_axis_mask,
    factored_bins_to_controls,
    sample_factored_gumbel_max,
)
from rl.ppo import AsyncPPORunner
from rl.zoo import ArenaPolicyRouter, PolicyZoo, load_checkpoint_bundle, save_checkpoint_bundle
from scripts.sl_warmstart import _collect_matchup_worker, train_sl_warmstart
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, TERMINAL_NORMAL

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets"


def test_factored_head_masking_roundtrip_and_controls() -> None:
    assert ENTITY_DIM == 26
    assert ACTION_TABLE_90[ACTION90_JUMP_PROBE_IDX, 5] == pytest.approx(1.0)
    assert ACTION_TABLE_90[ACTION90_JUMP_PROBE_IDX, 6] == pytest.approx(0.0)

    # Exact 5-bin roundtrip on steer/pitch/yaw/roll + 3-bin throttle + 2-bin jump/boost/hb
    ctrls = torch.tensor(
        [
            [-1.0, -0.5, 0.5, -1.0, 1.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, -0.5, 0.5, 0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0, -0.5, 1.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    bins = controls_to_factored_bins(ctrls)
    rt = factored_bins_to_controls(bins)
    assert torch.allclose(ctrls, rt)

    # Physics masking: row 0 has boost=0 & jump illegal; row 1 has boost=0.5 & jump legal (airborne)
    cfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, action_space="factored8", use_bf16=False)
    model = ActorCriticEntityTx(cfg)
    ent = torch.zeros((2, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    em = torch.ones((2, ENTITY_COUNT), dtype=torch.uint8)
    am = torch.zeros((2, NUM_ACTIONS), dtype=torch.uint8)

    ent[0, 0, 18] = 0.0   # boost = 0
    ent[0, 0, 19] = 1.0   # on_ground = True
    am[0, ACTION90_JUMP_PROBE_IDX] = 0  # jump illegal

    ent[1, 0, 18] = 0.5   # boost = 50
    ent[1, 0, 19] = 0.0   # airborne
    am[1, ACTION90_JUMP_PROBE_IDX] = 1  # flip legal

    logits = model.actor_logits(ent, em, am)
    assert logits.shape == (2, 29)
    assert logits[0, 24].item() < -1e8  # jump=1 masked
    assert logits[0, 26].item() < -1e8  # boost=1 masked
    assert logits[1, 24].item() > -1e4  # jump=1 legal
    assert logits[1, 26].item() > -1e4  # boost=1 legal

    act_m = factored_active_axis_mask(ent, am)
    # Row 0 (ground, no boost, no jump): throttle(0), steer(1), handbrake(7) active; air/jump/boost inactive
    assert act_m[0].tolist() == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    # Row 1 (air, boost, jump): throttle(0), pitch(2), yaw(3), roll(4), jump(5), boost(6) active
    assert act_m[1].tolist() == [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]

    sampled_bins, sampled_ctrl, lp = sample_factored_gumbel_max(logits, act_m)
    assert sampled_bins[0, 5].item() == 0  # jump=0 enforced
    assert sampled_bins[0, 6].item() == 0  # boost=0 enforced
    lp2, ent_v, kl_v = evaluate_factored_actions(logits, sampled_bins, act_m, prior_logits29=logits)
    assert torch.allclose(lp, lp2, atol=1e-5)
    assert torch.allclose(kl_v, torch.zeros_like(kl_v), atol=1e-5)
    assert (ent_v > 0.0).all()

    # Forward KL(pi_prior || pi) mass-covering check: dropping a 4% jump probability toward 0
    # must incur a large penalty (preventing rare mechanics collapse).
    prior_l = torch.zeros((1, 29), dtype=torch.float32)
    prior_l[0, 23] = 3.2   # jump=0 (~96%)
    prior_l[0, 24] = 0.0   # jump=1 (~4%)
    cur_l = prior_l.clone()
    cur_l[0, 24] = -10.0   # jump=1 collapsed toward ~0%
    one_act = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    _, _, fwd_kl = evaluate_factored_actions(cur_l, torch.zeros((1, 8), dtype=torch.long), one_act, prior_logits29=prior_l)
    assert fwd_kl.item() > 0.25  # Forward KL >> Reverse KL (~0.04) when dropping a 4% mode!


def test_matchmaking_pfsp_curve_and_cheese_retirement(tmp_path: Path) -> None:
    zoo = PolicyZoo(tmp_path / "zoo", max_size=10, ema_alpha=0.5)
    m_cfg = ModelConfig(d_model=16, n_heads=2, n_layers=1, ffn_dim=32, use_bf16=False)

    e_hard = zoo.register_external("london", initial_winrate=0.0)
    e_sweet = zoo.register_external("element", initial_winrate=0.40)
    e_easy = zoo.register_external("necto", initial_winrate=0.95)

    cheese_dir = tmp_path / "cheese_atba"
    save_checkpoint_bundle(cheese_dir, ActorCriticEntityTx(m_cfg), step=1, iteration=1, run_name="atba")
    e_cheese = zoo.register_bundle(cheese_dir, kind="cheese", added_iter=0)
    for _ in range(25):
        zoo.record_goal_event(e_cheese.entry_id, main_scored=True)  # ema -> ~1.0, >=20 goals -> retired!

    w = zoo.pfsp_weights(mode="matchmaking", target_winrate=0.40, sigma=0.22, floor=0.03)
    assert w[e_cheese.entry_id] == pytest.approx(0.0)
    assert w[e_sweet.entry_id] > w[e_hard.entry_id] > 0.0
    assert w[e_sweet.entry_id] > w[e_easy.entry_id] > 0.0


def test_gen1_24dim_seed_and_external_bot_in_gen2_factored_league_with_crossover(tmp_path: Path) -> None:
    gen2_yaml = load_train_config("configs/archive/gen2_factored_1v1.yaml")
    assert gen2_yaml.model.entity_dim == 26
    assert gen2_yaml.model.action_space == "factored8"
    assert gen2_yaml.league.pfsp_mode == "matchmaking"

    # 1) Create a Gen-1 (24-dim, discrete90) seed checkpoint
    gen1_cfg = ModelConfig(
        entity_dim=24, d_model=32, n_heads=2, n_layers=1, ffn_dim=64,
        action_space="discrete90", use_bf16=False,
    )
    gen1_seed = tmp_path / "gen1_seed_600m"
    save_checkpoint_bundle(gen1_seed, ActorCriticEntityTx(gen1_cfg), step=600, iteration=6, run_name="gen1-600m")

    # 2) Create a Gen-2 (26-dim, factored8) SL prior checkpoint & copy it as initial checkpoint
    gen2_cfg = ModelConfig(
        entity_dim=26, d_model=32, n_heads=2, n_layers=1, ffn_dim=64,
        action_space="factored8", use_bf16=False,
    )
    sl_model = ActorCriticEntityTx(gen2_cfg)
    sl_prior_dir = tmp_path / "sl_prior"
    save_checkpoint_bundle(sl_prior_dir, sl_model, step=0, iteration=0, run_name="gen2-sl")

    out_dir = tmp_path / "gen2_run"
    save_checkpoint_bundle(out_dir / "checkpoints" / "step_000000000000", sl_model, step=0, iteration=0, run_name="gen2-sl")
    init_actor_w = sl_model.actor_head.logits.weight.detach().clone()

    # timesteps_per_iter = 2 groups * 4 arenas * 2 players * 4 steps = 64
    cfg = TrainConfig(
        run_name="gen2-smoke",
        output_dir=str(out_dir),
        resume=True,
        total_timesteps=256,
        checkpoint_interval_iters=0,
        log_interval_iters=0,
        sim=SimConfig(num_arenas_per_group=4, num_groups=2, team_size=1, num_threads_per_group=1),
        model=gen2_cfg,
        ppo=PPOConfig(
            steps_per_rollout=4,
            minibatch_size=16,
            epochs=1,
            shape_lambda_start=0.0,
            shape_lambda_end=0.0,
            use_bf16=False,
            compile_learner=False,
            use_cuda_graph=False,
            async_learner=True,
            plasticity_log_interval=0,
            critic_warmup_steps=128,      # iter 1 (ts=64) frozen; iter 2 (ts=128) unfreezes!
            kl_prior_bundle=str(sl_prior_dir),
            kl_prior_coef_start=0.05,
            kl_prior_coef_end=0.0,
            kl_prior_anneal_steps=64,     # iter 2 has kl_p=0.05; iter 3 (ts=192) decays to 0.0!
        ),
        league=LeagueConfig(
            enabled=True,
            mirror_fraction=0.50,
            pfsp_mode="matchmaking",
            max_active_opponents=1,
            max_active_external=1,
            external_opponents=["element"],
            external_arena_fraction=0.25,
            snapshot_add_interval_iters=10,
            opponent_refresh_iters=2,
            seed_bundles=[str(gen1_seed)],
        ),
    )

    runner = AsyncPPORunner(cfg, device_override="cpu")
    assert runner.is_factored is True
    assert runner.router is not None
    assert len(runner.router.active_opponents) == 1  # Gen-1 24-dim seed!
    assert len(runner.router.active_external) == 1   # Real ElementBot!

    # Run 1 iter (ts=64 < 128) -> actor must stay frozen while critic trains
    h1 = runner.run(max_iterations=1)
    assert h1[0]["ppo/actor_frozen"] == pytest.approx(1.0)
    assert torch.allclose(runner.learner.model.actor_head.logits.weight, init_actor_w)

    # Run 2 more iters (ts=128 -> kl_prior_coef=0.05; ts=192 -> kl_prior_coef=0.0)
    h2 = runner.run(max_iterations=2)
    assert h2[0]["ppo/actor_frozen"] == pytest.approx(0.0)
    assert h2[0]["ppo/kl_prior_coef"] == pytest.approx(0.05)
    assert h2[1]["ppo/kl_prior_coef"] == pytest.approx(0.0)
    assert not torch.allclose(runner.learner.model.actor_head.logits.weight, init_actor_w)


def test_sl_warmstart_pipeline_and_factored_gauntlet_match(tmp_path: Path) -> None:
    shard_path = tmp_path / "shard_00.pt"
    st = _collect_matchup_worker(
        {
            "repo_root": str(REPO_ROOT),
            "collect_device": "cpu",
            "blue_spec": "element",
            "orange_spec": "london",
            "target_frames": 128,
            "num_arenas": 2,
            "seed": 123,
            "snapshot_bank": None,
            "kickoff_weight": 1.0,
            "subgame_seconds": 12.0,
            "out_shard": str(shard_path),
        }
    )
    assert st["frames"] == 128
    assert shard_path.is_file()

    out_bundle = tmp_path / "sl_bundle"
    m_cfg = ModelConfig(
        entity_dim=26, d_model=32, n_heads=2, n_layers=1, ffn_dim=64,
        action_space="factored8", use_bf16=False,
    )
    res = train_sl_warmstart(
        [shard_path],
        out_bundle,
        run_name="sl-smoke",
        epochs=2,
        batch_size=32,
        lr=1e-3,
        device_str="cpu",
        model_cfg=m_cfg,
    )
    assert res["total_frames"] == 128
    model, meta, _ = load_checkpoint_bundle(out_bundle, device="cpu")
    assert model.is_factored is True
    assert meta.obs_schema == "EntityObs-42x26-v2"
    assert meta.action_schema == "Factored8-35555222"

    # Run a real 1v1 Gauntlet match with the Gen-2 factored bundle vs ElementBot!
    pol = EntityTxPolicy(out_bundle, device="cpu", deterministic=True)
    opp = ElementBot(REPO_ROOT / "third_party_bots" / "element" / "model.p", device="cpu")
    match = run_match_1v1(pol, opp, seed=42, regulation_seconds=3.0, collision_meshes_dir=ASSETS_DIR)
    assert match["blue_goals"] >= 0 and match["orange_goals"] >= 0


def test_policy_zoo_mode_isolated_ko_separated_pfsp_and_legacy_json(tmp_path: Path) -> None:
    """Verify per-(entry, team_size) EMA isolation, KO downweighting vs OP, router setter_modes, and legacy JSON."""
    m_cfg = ModelConfig(
        d_model=32, n_heads=2, n_layers=1, ffn_dim=64, action_space="discrete90", use_bf16=False
    )
    b_a = tmp_path / "opp_a"
    b_b = tmp_path / "opp_b"
    save_checkpoint_bundle(b_a, ActorCriticEntityTx(m_cfg), step=10, iteration=1, run_name="opp-a")
    save_checkpoint_bundle(b_b, ActorCriticEntityTx(m_cfg), step=20, iteration=2, run_name="opp-b")

    zoo_dir = tmp_path / "zoo_pfsp"
    zoo = PolicyZoo(zoo_dir, max_size=8, ema_alpha=0.10, ko_ema_weight=0.25)
    ea = zoo.register_bundle(f"{b_a}@1,2,3", kind="seed")
    eb = zoo.register_bundle(f"{b_b}@1,2,3", kind="seed")

    # 1) Mode isolation: crush opp_a in 1v1, get crushed by opp_a in 2v2; opposite for opp_b.
    for _ in range(30):
        zoo.record_goal_event(ea.entry_id, main_scored=True, team_size=1, is_kickoff=False)
        zoo.record_goal_event(ea.entry_id, main_scored=False, team_size=2, is_kickoff=False)
        zoo.record_goal_event(eb.entry_id, main_scored=False, team_size=1, is_kickoff=False)
        zoo.record_goal_event(eb.entry_id, main_scored=True, team_size=2, is_kickoff=False)

    assert ea.mode_stats[1]["ema_winrate"] > 0.90
    assert ea.mode_stats[2]["ema_winrate"] < 0.10
    assert ea.mode_stats[3]["games"] == 0  # 3v3 completely untouched!

    # Under hard PFSP: 1v1 must focus on opp_b (where Main loses), while 2v2 must focus on opp_a!
    w_1v1 = zoo.pfsp_weights(mode="hard", team_size=1)
    w_2v2 = zoo.pfsp_weights(mode="hard", team_size=2)
    assert w_1v1[eb.entry_id] > 5.0 * w_1v1[ea.entry_id]
    assert w_2v2[ea.entry_id] > 5.0 * w_2v2[eb.entry_id]

    # 2) KO vs OP separation: 50 KO wins + 50 OP losses (0% OP WR!) must stay well below 0.30,
    #    never masked at 0.50 by kickoff streaks.
    b_ko = tmp_path / "opp_ko"
    save_checkpoint_bundle(b_ko, ActorCriticEntityTx(m_cfg), step=30, iteration=3, run_name="opp-ko")
    eko = zoo.register_bundle(f"{b_ko}@1,2", kind="seed")
    for _ in range(50):
        zoo.record_goal_event(eko.entry_id, main_scored=True, team_size=1, is_kickoff=True)
        zoo.record_goal_event(eko.entry_id, main_scored=False, team_size=1, is_kickoff=False)
    ms1 = eko.mode_stats[1]
    assert ms1["ko_goals_for"] == 50 and ms1["ko_goals_against"] == 0
    assert ms1["op_goals_for"] == 0 and ms1["op_goals_against"] == 50
    assert float(ms1["ema_winrate"]) < 0.25  # equilibrium ~0.20 instead of 0.50!

    # 3) Save & reload roundtrip preserves int mode keys and KO/OP stats
    zoo.save()
    zoo_reloaded = PolicyZoo(zoo_dir, max_size=8, ema_alpha=0.10)
    re_eko = zoo_reloaded.entries[eko.entry_id]
    assert set(re_eko.mode_stats.keys()) == {1, 2}
    assert re_eko.mode_stats[1]["ko_goals_for"] == 50
    assert re_eko.mode_stats[1]["op_goals_against"] == 50
    assert re_eko.mode_stats[1]["ema_winrate"] == pytest.approx(ms1["ema_winrate"])

    # 4) Router record_step_goals with group_setter_modes routes team_size & KO/OP cleanly
    router = ArenaPolicyRouter(
        num_groups=2,
        arenas_per_group=4,
        team_size=1,
        group_team_sizes=[1, 2],
        group_arenas=[4, 4],
        mirror_fraction=0.5,
        max_active_opponents=1,
        device=torch.device("cpu"),
        use_bf16=False,
        use_cuda_graph=False,
        use_direct_controls=False,
        seed=11,
    )
    zoo_r = PolicyZoo(tmp_path / "zoo_router_ko", max_size=4, ema_alpha=0.10)
    er = zoo_r.register_bundle(f"{b_a}@1,2", kind="seed")
    assert router.refresh_opponents(zoo_r, pfsp_mode="uniform") == 1

    # Group 0 (1v1, 4 arenas, arenas 2 & 3 are Zoo): arena 2 = KO (0) goal FOR, arena 3 = Snapshot (2) goal AGAINST
    sm_g0 = torch.tensor([0, 0, 0, 2], dtype=torch.uint8)
    sm_g1 = torch.tensor([0, 0, 1, 1], dtype=torch.uint8)
    rew_g0 = torch.zeros((4 * 2, 2), dtype=torch.float32)
    term_g0 = torch.zeros((4 * 2,), dtype=torch.uint8)
    probes_g0 = router.group_active_opponents[0][0].main_probe_indices.tolist()
    assert len(probes_g0) == 2
    for p in probes_g0:
        a = p // 2
        term_g0[p] = TERMINAL_NORMAL
        rew_g0[p, 0] = 1.0 if a == 2 else -1.0
    gf, ga = router.record_step_goals(0, rew_g0, term_g0, zoo_r, group_setter_modes=[sm_g0, sm_g1])
    assert (gf, ga) == (1, 1)
    assert er.mode_stats[1]["ko_goals_for"] == 1
    assert er.mode_stats[1]["op_goals_against"] == 1
    assert er.mode_stats[2]["games"] == 0

    # Group 1 (2v2, 4 arenas, arenas 2 & 3 are Zoo, both procedural=1): goal FOR in arena 2
    rew_g1 = torch.zeros((4 * 4, 2), dtype=torch.float32)
    term_g1 = torch.zeros((4 * 4,), dtype=torch.uint8)
    p2_first = int(router.group_active_opponents[1][0].main_probe_indices[0].item())
    term_g1[p2_first] = TERMINAL_NORMAL
    rew_g1[p2_first, 0] = 1.0
    gf2, ga2 = router.record_step_goals(1, rew_g1, term_g1, zoo_r, group_setter_modes=[sm_g0, sm_g1])
    assert (gf2, ga2) == (1, 0)
    assert er.mode_stats[2]["op_goals_for"] == 1
    assert er.mode_stats[2]["ko_goals_for"] == 0

    # 5) Legacy zoo_index.json (without mode_stats / ko_goals_* / op_goals_*) loads cleanly
    legacy_dir = tmp_path / "zoo_legacy"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    legacy_payload = {
        "entries": [
            {
                "entry_id": "seed_legacy_1v1",
                "bundle_path": str(b_a.resolve()),
                "kind": "seed",
                "step": 10,
                "added_iter": 0,
                "wins": 4,
                "losses": 16,
                "draws": 0,
                "goals_for": 4,
                "goals_against": 16,
                "ema_winrate": 0.22,
                "supported_modes": [1],
            },
            {
                "entry_id": "seed_legacy_mm",
                "bundle_path": str(b_b.resolve()),
                "kind": "seed",
                "step": 20,
                "added_iter": 0,
                "wins": 10,
                "losses": 10,
                "draws": 0,
                "goals_for": 10,
                "goals_against": 10,
                "ema_winrate": 0.65,
                "supported_modes": [1, 2, 3],
            },
        ]
    }
    (legacy_dir / "zoo_index.json").write_text(json.dumps(legacy_payload), encoding="utf-8")
    legacy_zoo = PolicyZoo(legacy_dir, max_size=8)
    assert len(legacy_zoo) == 2
    e_leg1 = legacy_zoo.entries["seed_legacy_1v1"]
    assert e_leg1.mode_stats[1]["ema_winrate"] == pytest.approx(0.22)
    assert e_leg1.mode_stats[1]["games"] == 20
    e_leg_mm = legacy_zoo.entries["seed_legacy_mm"]
    assert set(e_leg_mm.mode_stats.keys()) == {1, 2, 3}
    assert e_leg_mm.mode_stats[2]["ema_winrate"] == pytest.approx(0.65)
    assert e_leg_mm.mode_stats[2]["games"] == 0
    w_leg = legacy_zoo.pfsp_weights(mode="hard", team_size=1)
    assert w_leg["seed_legacy_1v1"] > w_leg["seed_legacy_mm"]
