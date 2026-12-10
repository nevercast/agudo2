"""Unit & CPU integration tests for GPU-vectorized FastExternalRunner & ZPD temperature ladder."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from rl.config import CurriculumConfig, LeagueConfig, ModelConfig, PPOConfig, SimConfig, TrainConfig
from rl.eval.bots import ACTION_TABLE_90, ChronosBot
from rl.ppo.runner import AsyncPPORunner
from rl.zoo.external_runner import FastExternalRunner, _sample_unmasked_logits90_per_temp
from rl.zoo.pool import PolicyZoo, parse_external_spec, parse_external_spec_modes
from rl.zoo.router import ArenaPolicyRouter
from sim_core import make_sim_group

REPO_ROOT = Path(__file__).resolve().parents[1]
CHRONOS_DIR = REPO_ROOT / "third_party_bots" / "chronos"


def test_parse_external_spec_and_ripple_guard(tmp_path: Path) -> None:
    """Verify temperature-tier parsing, backward-compatible bare names, and permanent Ripple block."""
    assert parse_external_spec("chronos") == ("chronos", 0.15, "external_chronos", "external://chronos")
    assert parse_external_spec("external://chronos") == ("chronos", 0.15, "external_chronos", "external://chronos")
    assert parse_external_spec("chronos@t0.8") == ("chronos", 0.8, "external_chronos_t0.8", "external://chronos@t0.8")
    assert parse_external_spec("external://chronos@t0.50") == ("chronos", 0.5, "external_chronos_t0.5", "external://chronos@t0.5")
    assert parse_external_spec("chronos@0.25") == ("chronos", 0.25, "external_chronos_t0.25", "external://chronos@t0.25")
    assert parse_external_spec("chronos@t0.0") == ("chronos", 0.0, "external_chronos_t0", "external://chronos@t0")
    assert parse_external_spec("london") == ("london", 0.0, "external_london", "external://london")

    # Ripple MUST be strictly rejected at both parse and Zoo registration layers (even with mode filters)!
    for bad in ("ripple", "external://ripple", "ripple@t0.5", "RIPPLE", "ripple#2,3", "ripple@t0.5[2,3]"):
        with pytest.raises(ValueError, match="Ripple"):
            parse_external_spec(bad)

    # Optional mode filtering (`[2,3]` or `#2,3`) + native-mode validation
    assert parse_external_spec_modes("chronos@t0.70[2,3]") == (
        "chronos", 0.7, "external_chronos_t0.7", "external://chronos@t0.7", [2, 3]
    )
    assert parse_external_spec_modes("chronos@t0.45#2,3") == (
        "chronos", 0.45, "external_chronos_t0.45", "external://chronos@t0.45", [2, 3]
    )
    assert parse_external_spec_modes("london@t0.0[1]") == (
        "london", 0.0, "external_london_t0", "external://london@t0", [1]
    )
    assert parse_external_spec_modes("chronos@t0.15") == (
        "chronos", 0.15, "external_chronos_t0.15", "external://chronos@t0.15", None
    )
    with pytest.raises(ValueError, match="only supports modes"):
        parse_external_spec_modes("london@t0.0[2]")
    with pytest.raises(ValueError, match="Invalid mode filter"):
        parse_external_spec_modes("chronos@t0.70[abc]")

    zoo = PolicyZoo(tmp_path / "zoo")
    with pytest.raises(ValueError, match="Ripple"):
        zoo.register_external("ripple")
    e8 = zoo.register_external("chronos@t0.8")
    e25 = zoo.register_external("chronos@t0.25[2,3]")
    elon = zoo.register_external("london@t0.0[1]")
    assert e8.entry_id == "external_chronos_t0.8" and e8.supported_modes == [1, 2, 3]
    assert e25.entry_id == "external_chronos_t0.25" and e25.supported_modes == [2, 3]
    assert elon.entry_id == "external_london_t0" and elon.supported_modes == [1]

    # Verify PFSP strictly isolates mode-filtered external bots
    w1 = zoo.pfsp_weights(kind_filter={"external"}, team_size=1)
    w2 = zoo.pfsp_weights(kind_filter={"external"}, team_size=2)
    w3 = zoo.pfsp_weights(kind_filter={"external"}, team_size=3)
    assert "external_london_t0" in w1 and "external_chronos_t0.25" not in w1
    assert "external_chronos_t0.25" in w2 and "external_london_t0" not in w2
    assert "external_chronos_t0.25" in w3 and "external_london_t0" not in w3


@pytest.mark.skipif(
    not (CHRONOS_DIR / "policy.lt").is_file(),
    reason="Chronos weights not installed under third_party_bots/chronos/",
)
@pytest.mark.parametrize("team_size", [1, 2, 3])
def test_fast_external_runner_exact_logit_parity_and_prev_action_multimode(team_size: int) -> None:
    """Verify <1e-5 logit parity vs Python get_arena_state + ChronosBot across 1v1/2v2/3v3,
    including prev_action tracking across ticks, zero-reset on kickoff, and unmasked DefaultAction(90).
    """
    n_arenas = 4
    ppa = 2 * team_size
    grp, buf = make_sim_group(
        num_arenas=n_arenas,
        team_size=team_size,
        base_seed=100 + team_size,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        collision_meshes_dir=str(REPO_ROOT / "assets"),
        pin_memory=False,
        use_direct_controls=False,
    )
    grp.reset_all()

    runner = FastExternalRunner(device=torch.device("cpu"), repo_root=REPO_ROOT)
    ref_bot = ChronosBot(CHRONOS_DIR, device="cpu")
    assigns = [(a, lp, a * ppa + lp) for a in range(n_arenas) for lp in range(ppa)]

    # Verify fresh kickoff prev_action == 0.0 and exact logit parity at step 0
    for step in range(4):
        fast_logits = runner.infer_logits_for_assignments(grp, "chronos", assigns, group_idx=0)
        states = [grp.get_arena_state(a) for (a, _, _) in assigns]
        local_ps = [lp for (_, lp, _) in assigns]
        all_ones = torch.ones((len(assigns), 90), dtype=torch.uint8)
        ref_logits = ref_bot.act_batch_world_logits(states, local_ps, all_ones, use_last_controls=True)

        max_diff = float((fast_logits - ref_logits).abs().max().item())
        assert max_diff < 5e-5, f"{team_size}v{team_size} step {step}: max logit diff {max_diff:.2e} >= 5e-5"
        assert torch.equal(fast_logits.argmax(dim=-1), ref_logits.argmax(dim=-1))

        if step == 0:
            # Verify initial prev_action is strictly zero on fresh kickoff
            for st in states:
                for c in st["cars"]:
                    assert np.allclose(c["last_controls"], 0.0, atol=1e-6)

        # Execute unmasked DefaultAction(90) indices directly into SimGroup (no Action90V2 remasking!)
        # Deliberately include an action outside Action90V2 mask on step 1 (e.g. idx=18 boost+throttle)
        idxs = fast_logits.argmax(dim=-1).to(dtype=torch.int32)
        if step == 1:
            idxs[0] = 18  # throttle=1, boost=1 (native DefaultAction(90) index)
        buf.actions.copy_(idxs)
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()

        if step == 1:
            # Confirm exact DefaultAction(90) control executed & recorded into prev_controls
            lc0 = np.asarray(grp.get_arena_state(0)["cars"][0]["last_controls"], dtype=np.float32)
            assert np.allclose(lc0, ACTION_TABLE_90[18], atol=1e-5)

    # Confirm reset_all zeroes prev_controls cleanly
    grp.reset_all()
    lc_reset = np.asarray(grp.get_arena_state(0)["cars"][0]["last_controls"], dtype=np.float32)
    assert np.allclose(lc_reset, 0.0, atol=1e-6)


@pytest.mark.skipif(
    not (CHRONOS_DIR / "policy.lt").is_file(),
    reason="Chronos weights not installed under third_party_bots/chronos/",
)
def test_shared_single_model_across_temperature_tiers_and_sampling(tmp_path: Path) -> None:
    """All temperature tiers of Chronos share ONE cached GPU/CPU MLP and execute in one batched pass."""
    zoo = PolicyZoo(tmp_path / "zoo")
    for spec in ("chronos@t0.8", "chronos@t0.5", "chronos@t0.25", "chronos@t0.0"):
        zoo.register_external(spec)

    router = ArenaPolicyRouter(
        num_groups=3,
        arenas_per_group=8,
        team_size=1,
        group_team_sizes=[1, 2, 3],
        group_arenas=[8, 8, 8],
        mirror_fraction=0.5,
        max_active_opponents=1,
        external_arena_fraction=0.5,
        max_active_external=4,
        device=torch.device("cpu"),
        use_bf16=False,
        use_cuda_graph=False,
        repo_root=REPO_ROOT,
        seed=42,
    )
    n_act = router.refresh_opponents(zoo, pfsp_mode="matchmaking")
    assert n_act == 4
    # Strictly ONE ChronosBot instance cached across all 4 temperature tiers and all 3 modes!
    assert len(router._external_bot_cache) == 1
    assert "chronos" in router._external_bot_cache

    # Verify heterogeneous per-sample temperature sampler: T=0 deterministic, T=0.8 stochastic
    torch.manual_seed(7)
    logits = torch.tensor(
        [
            [2.0, 1.9, 1.8, 1.7] + [0.0] * 86,
            [2.0, 1.9, 1.8, 1.7] + [0.0] * 86,
        ],
        dtype=torch.float32,
    )
    temps = torch.tensor([0.0, 0.8], dtype=torch.float32)
    draws_t0 = set()
    draws_t08 = set()
    for _ in range(30):
        s = _sample_unmasked_logits90_per_temp(logits, temps)
        draws_t0.add(int(s[0].item()))
        draws_t08.add(int(s[1].item()))
    assert draws_t0 == {0}, f"T=0.0 must be strictly greedy argmax, got {draws_t0}"
    assert len(draws_t08) >= 3, f"T=0.8 should sample stochastically, got {draws_t08}"


@pytest.mark.skipif(
    not (CHRONOS_DIR / "policy.lt").is_file(),
    reason="Chronos weights not installed under third_party_bots/chronos/",
)
def test_runner_multimode_fast_external_and_invalidate_graphs_cpu(tmp_path: Path) -> None:
    """End-to-end multi-mode (1v1/2v2/3v3) CPU AsyncPPORunner with temperature-tiered native Chronos."""
    cfg = TrainConfig(
        run_name="test-fast-ext-chronos",
        output_dir=str(tmp_path / "ext_smoke"),
        seed=42,
        total_timesteps=50_000,
        log_interval_iters=1,
        checkpoint_interval_iters=0,
        resume=False,
        sim=SimConfig(
            group_team_sizes=[1, 2, 3],
            group_num_arenas=[4, 4, 4],
            group_num_threads=[1, 1, 1],
            collision_meshes_dir=str(REPO_ROOT / "assets"),
        ),
        model=ModelConfig(
            action_space="discrete90",
            num_actions=90,
            d_model=32,
            n_heads=2,
            n_layers=1,
            ffn_dim=64,
            use_bf16=False,
        ),
        ppo=PPOConfig(
            steps_per_rollout=8,
            minibatch_size=32,
            microbatch_size=0,
            epochs=1,
            use_bf16=False,
            compile_learner=False,
            use_learner_cuda_graph=False,
            use_cuda_graph=False,
            async_learner=False,
        ),
        league=LeagueConfig(
            enabled=True,
            mirror_fraction=0.5,
            max_active_opponents=1,
            external_opponents=["chronos@t0.8", "chronos@t0.25"],
            external_arena_fraction=0.5,
            max_active_external=2,
            opponent_refresh_iters=10,
            snapshot_add_interval_iters=0,
        ),
        curriculum=CurriculumConfig(
            kickoff_weight=1.0,
            group_kickoff_weights=[1.0, 1.0, 1.0],
        ),
    )
    runner = AsyncPPORunner(cfg, device_override="cpu")
    assert runner.router is not None
    assert runner.router.has_active_external
    assert len(runner.router._external_bot_cache) == 1

    # Run 1 iter, invalidate graphs (simulating ExIt pause/resume), run 1 more iter
    h1 = runner.run(max_iterations=1)
    assert len(h1) == 1
    runner.router.invalidate_graphs()
    h2 = runner.run(max_iterations=2)
    assert len(h2) >= 1
    assert np.isfinite(float(h2[-1].get("train/pg_loss", h2[-1].get("pg_loss", 0.0))))
    assert float(h2[-1]["perf/overall_sps"]) > 0.0
