"""Unit and 1-iter CPU AsyncPPORunner smoke tests for asymmetric (1v2/1v3/2v3) team training."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rl.config import TrainConfig, load_train_config
from rl.zoo.bundle import find_latest_bundle, load_checkpoint_bundle
from rl.zoo.pool import PolicyZoo
from rl.zoo.router import ArenaPolicyRouter
from sim_core import ENTITY_COUNT, ENTITY_DIM, make_sim_group

REPO_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_16B = REPO_ROOT / "runs" / "tier2_ablations" / "checkpoints" / "t2_26_inoc"
BURNIN_CFG = REPO_ROOT / "configs" / "gen5_t2_uneven_burnin_50m.yaml"


@pytest.mark.parametrize("num_blue,num_orange", [(1, 2), (1, 3), (2, 3), (2, 1), (3, 1)])
def test_sim_group_asymmetric_obs_masks_and_stepping(num_blue: int, num_orange: int) -> None:
    n_arenas = 4
    grp, buf = make_sim_group(
        num_arenas=n_arenas,
        blue_team_size=num_blue,
        orange_team_size=num_orange,
        base_seed=1234,
        num_threads=1,
        collision_meshes_dir=REPO_ROOT / "assets",
        pin_memory=False,
    )
    assert grp.blue_team_size == num_blue
    assert grp.orange_team_size == num_orange
    assert grp.players_per_arena == num_blue + num_orange
    assert grp.num_players == n_arenas * (num_blue + num_orange)

    # Test both kickoff (100% KO) and procedural (50/50 KO+proc) resets
    grp.set_setter_weights([0.5, 0.5, 0.0])
    grp.reset_all()

    ppa = num_blue + num_orange
    assert buf.entities.shape == (n_arenas * ppa, ENTITY_COUNT, ENTITY_DIM)
    assert torch.isfinite(buf.entities).all()

    for a in range(n_arenas):
        base = a * ppa
        # Check EntityObs-42x26 teammate/opponent mask counts for Blue cars
        for b in range(num_blue):
            m = buf.entity_mask[base + b]
            assert int(m[0].item()) == 1  # ego
            assert int(m[1].item()) == 1  # ball
            assert int(m[2:4].sum().item()) == (num_blue - 1)
            assert int(m[4:7].sum().item()) == num_orange
            assert int(m[7].item()) == 1  # context
            assert int(m[8:42].sum().item()) == 34  # boost pads
        # Check EntityObs-42x26 teammate/opponent mask counts for Orange cars
        for o in range(num_orange):
            m = buf.entity_mask[base + num_blue + o]
            assert int(m[0].item()) == 1
            assert int(m[1].item()) == 1
            assert int(m[2:4].sum().item()) == (num_orange - 1)
            assert int(m[4:7].sum().item()) == num_blue

    # Step 5 iterations with valid masked actions
    for _ in range(5):
        buf.actions.zero_()
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()
        assert torch.isfinite(buf.entities).all()
        assert torch.isfinite(buf.rewards).all()


@pytest.mark.skipif(not CANONICAL_16B.exists(), reason="Canonical 16B checkpoint not present locally")
def test_router_asymmetric_learner_mask_and_opponent_routing(tmp_path: Path) -> None:
    zoo = PolicyZoo(tmp_path / "zoo", max_size=8)
    zoo.register_bundle(f"{CANONICAL_16B}@1,2,3", kind="seed", added_iter=0)

    router = ArenaPolicyRouter(
        num_groups=6,
        arenas_per_group=4,
        team_size=1,
        group_team_sizes=[1, 2, 3, 1, 1, 2],
        group_orange_team_sizes=[1, 2, 3, 2, 3, 3],
        group_arenas=[4, 2, 2, 2, 2, 2],
        mirror_fraction=0.5,
        max_active_opponents=2,
        device=torch.device("cpu"),
        use_bf16=False,
        use_cuda_graph=False,
        use_direct_controls=False,
        external_arena_fraction=0.0,
        cache_device="cpu",
        repo_root=REPO_ROOT,
        seed=999,
    )
    # Symmetric groups keep mirror_fraction=0.5; asymmetric groups force n_mirror=0
    assert router.group_is_asymmetric == [False, False, False, True, True, True]
    assert router.group_n_mirror == [2, 1, 1, 0, 0, 0]
    assert router.group_n_zoo == [2, 1, 1, 2, 2, 2]

    n_act = router.refresh_opponents(zoo, pfsp_mode="matchmaking")
    assert n_act >= 1

    mask = router.train_player_mask
    # For every asymmetric group g in (3, 4, 5), Blue (0..nb) MUST be True and Orange (nb..nb+no) MUST be False
    for g in (3, 4, 5):
        nb = router.group_team_sizes[g]
        ppa = router.group_players_per_arena[g]
        g_off = router.group_offsets[g]
        for a in range(router.group_arenas[g]):
            a_off = g_off + a * ppa
            assert bool(mask[a_off : a_off + nb].all().item()), f"Blue learner unmasked in group {g} arena {a}"
            assert not bool(mask[a_off + nb : a_off + ppa].any().item()), f"Orange opp leaked into learner mask in group {g} arena {a}"


def test_uneven_burnin_config_guardrails_and_zero_ripple() -> None:
    cfg = load_train_config(BURNIN_CFG)
    raw = BURNIN_CFG.read_text(encoding="utf-8").lower()
    assert "ripple" not in raw.replace("strictly zero held-out ripple contact", "")
    assert (cfg.model.d_model, cfg.model.n_heads, cfg.model.n_layers, cfg.model.ffn_dim) == (
        256,
        4,
        3,
        768,
    )
    assert cfg.sim.group_team_sizes == [1, 2, 3, 1, 1, 2]
    assert cfg.sim.group_orange_team_sizes == [1, 2, 3, 2, 3, 3]
    total_arenas = sum(cfg.sim.group_num_arenas)
    uneven_arenas = sum(cfg.sim.group_num_arenas[3:])
    uneven_share = uneven_arenas / total_arenas
    assert 0.05 <= uneven_share <= 0.10, f"Expected 5-10% uneven arena share, got {uneven_share:.3f}"
    assert cfg.ppo.min_steady_sps >= 120000.0
    assert cfg.ppo.init_from_bundle == "runs/tier2_ablations/checkpoints/t2_26_inoc"
    assert cfg.total_timesteps == 50_000_000


@pytest.mark.skipif(not CANONICAL_16B.exists(), reason="Canonical 16B checkpoint not present locally")
def test_async_ppo_runner_uneven_1v2_1v3_2v3_cpu_smoke_and_checkpoint(tmp_path: Path) -> None:
    from rl.ppo import AsyncPPORunner

    cfg: TrainConfig = load_train_config(BURNIN_CFG)
    cfg.output_dir = str(tmp_path / "uneven_smoke")
    cfg.sim.group_num_arenas = [2, 2, 2, 2, 2, 2]
    cfg.sim.num_arenas_per_group = 2
    cfg.sim.num_threads_per_group = 1
    cfg.ppo.steps_per_rollout = 4
    cfg.ppo.minibatch_size = 32
    cfg.ppo.microbatch_size = 32
    cfg.ppo.use_bf16 = False
    cfg.model.use_bf16 = False
    cfg.ppo.compile_learner = False
    cfg.ppo.use_learner_cuda_graph = False
    cfg.ppo.use_cuda_graph = False
    cfg.ppo.async_learner = False
    cfg.ppo.min_steady_sps = 0.0
    cfg.total_timesteps = 128
    cfg.checkpoint_interval_iters = 1
    cfg.log_interval_iters = 1
    cfg.curriculum.group_snapshot_buckets = None
    cfg.curriculum.group_kickoff_weights = [1.0, 1.0, 1.0, 0.7, 0.7, 0.7]
    cfg.curriculum.kickoff_weight = 1.0
    cfg.curriculum.procedural_weight = 0.0
    cfg.curriculum.snapshot_weight = 0.0
    cfg.curriculum.sfl_enabled = False
    cfg.league.cache_device = "cpu"
    cfg.league.seed_bundles = [f"{CANONICAL_16B}@1,2,3"]
    cfg.league.historical_bundles = []
    cfg.league.external_opponents = []
    cfg.league.external_arena_fraction = 0.0

    runner = AsyncPPORunner(cfg, device_override="cpu")
    runner.run(max_iterations=1)
    assert runner.timesteps > 0
    # Verify checkpoint saved and reloads cleanly
    latest = find_latest_bundle(tmp_path / "uneven_smoke" / "checkpoints")
    assert latest is not None
    reloaded, meta, _ = load_checkpoint_bundle(latest, device=torch.device("cpu"), load_train_state=False)
    assert meta.iteration >= 1
    for p in reloaded.parameters():
        assert torch.isfinite(p).all()
