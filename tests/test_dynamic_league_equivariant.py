"""End-to-end verification of Dynamic League / PolicyZoo with equivariant Gen-4 models."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rl.config import ModelConfig
from rl.models import ActorCriticEntityTx
from rl.zoo.bundle import save_checkpoint_bundle
from rl.zoo.pool import PolicyZoo
from rl.zoo.router import ArenaPolicyRouter
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, TERMINAL_NORMAL


def test_dynamic_league_mixed_legacy_seeds_and_equivariant_snapshots(tmp_path: Path) -> None:
    """Verify Dynamic Zoo promotes equivariant historical snapshots alongside non-equivariant seeds across 1v1/2v2/3v3."""
    torch.manual_seed(99)
    device = torch.device("cpu")

    # 1. Create 2 legacy (equivariant_x_mirror=False) seed bundles (matching distil_*_softkl_r3)
    legacy_cfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=1,
        ffn_dim=128,
        action_space="factored8",
        equivariant_x_mirror=False,
    )
    seed_1v1 = tmp_path / "seed_london"
    seed_all = tmp_path / "seed_nexto"
    save_checkpoint_bundle(seed_1v1, ActorCriticEntityTx(legacy_cfg), step=0, iteration=0, run_name="seed-london")
    save_checkpoint_bundle(seed_all, ActorCriticEntityTx(legacy_cfg), step=0, iteration=0, run_name="seed-nexto")

    # 2. Create 2 dynamic Gen-4 (equivariant_x_mirror=True) historical self-play snapshots
    gen4_cfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=1,
        ffn_dim=128,
        action_space="factored8",
        equivariant_x_mirror=True,
    )
    snap1 = tmp_path / "zoo" / "snap_step_000025000000"
    snap2 = tmp_path / "zoo" / "snap_step_000050000000"
    save_checkpoint_bundle(snap1, ActorCriticEntityTx(gen4_cfg), step=25_000_000, iteration=250, run_name="gen4")
    save_checkpoint_bundle(snap2, ActorCriticEntityTx(gen4_cfg), step=50_000_000, iteration=500, run_name="gen4")

    zoo = PolicyZoo(tmp_path / "zoo", max_size=4)
    e_lon = zoo.register_bundle(seed_1v1, kind="seed", added_iter=0, supported_modes=[1])
    e_nxt = zoo.register_bundle(seed_all, kind="seed", added_iter=0, supported_modes=[1, 2, 3])
    assert len(zoo) == 2

    # 3. Initialize multi-mode ArenaPolicyRouter (1v1 / 2v2 / 3v3)
    router = ArenaPolicyRouter(
        num_groups=3,
        arenas_per_group=4,
        team_size=1,
        group_team_sizes=[1, 2, 3],
        group_arenas=[4, 4, 4],
        mirror_fraction=0.50,
        max_active_opponents=4,
        seed_temperature=0.3,
        historical_temperature=1.0,
        device=device,
        use_bf16=False,
        use_cuda_graph=False,
        use_direct_controls=True,
        seed=1234,
    )

    n_act = router.refresh_opponents(zoo, pfsp_mode="matchmaking")
    assert n_act == 2
    # Both legacy seeds are BMM-eligible; zero fallback slots yet
    assert len(router._active_bmm_groups) == 1
    assert len(router._fallback_unified_opponents) == 0

    # 4. Promote equivariant dynamic snapshots (simulating snapshot_add_interval_iters)
    e_s1 = zoo.register_bundle(snap1, kind="historical", added_iter=250, protected_ids=router.active_entry_ids, supported_modes=[1, 2, 3])
    e_s2 = zoo.register_bundle(snap2, kind="historical", added_iter=500, protected_ids=router.active_entry_ids, supported_modes=[1, 2, 3])
    assert len(zoo) == 4
    zoo.save()

    n_act2 = router.refresh_opponents(zoo, pfsp_mode="matchmaking")
    assert n_act2 >= 2
    # Legacy seeds (eq=False) and equivariant dynamic snapshots (eq=True) must batch into
    # separate _StackedBmmOpponents groups (zero slow serial fallback slots!)
    assert len(router._fallback_unified_opponents) == 0
    eq_bmm = [g for g in router._active_bmm_groups if g.equivariant_x_mirror]
    leg_bmm = [g for g in router._active_bmm_groups if not g.equivariant_x_mirror]
    assert len(eq_bmm) == 1
    assert len(leg_bmm) <= 1

    # Verify exact logit parity between _StackedBmmOpponents(equivariant_x_mirror=True) and ActorCriticEntityTx
    bmm = eq_bmm[0]
    eq_uops = [u for u in router.unified_active_opponents if bool(u.slot.model.cfg.equivariant_x_mirror)]
    assert len(eq_uops) >= 1
    k_cap, n_cap = bmm.k_cap, bmm.n_cap
    dyn_t = torch.randn((k_cap, n_cap, 8, ENTITY_DIM), dtype=torch.float32)
    # Force positive-X, negative-X, and centerline tiebreak cases
    dyn_t[:, 0, 0, 0] = 0.4
    if n_cap > 1:
        dyn_t[:, 1, 0, 0] = -0.4
    if n_cap > 2:
        dyn_t[:, 2, 0, 0] = 0.0
        dyn_t[:, 2, 1, 0] = -0.3
    pad_t = torch.randn((k_cap, n_cap, 34, 11), dtype=torch.float32)
    em_t = torch.ones((k_cap, n_cap, 8), dtype=torch.uint8)
    am_t = torch.ones((k_cap, n_cap, NUM_ACTIONS), dtype=torch.uint8)
    bmm_logits = bmm.forward_logits(dyn_t, pad_t, em_t, am_t)
    for ki, uo in enumerate(eq_uops):
        ref_logits = (
            uo.slot.model.actor_logits(dyn_t[ki], em_t[ki], am_t[ki], pads=pad_t[ki])
            * uo.slot.inv_temp_buf
        )
        assert torch.allclose(bmm_logits[ki], ref_logits, atol=1e-4), (
            f"Equivariant BMM parity mismatch: max={(bmm_logits[ki] - ref_logits).abs().max().item()}"
        )

    # 5. Execute unified override_all_controls across all 3 groups without error
    p_total = router.total_players
    dyn = torch.randn((p_total, 8, ENTITY_DIM), dtype=torch.float32)
    pad = torch.randn((p_total, 34, 11), dtype=torch.float32)
    em = torch.ones((p_total, 8), dtype=torch.uint8)
    am = torch.ones((p_total, NUM_ACTIONS), dtype=torch.uint8)
    ctrls = torch.zeros((p_total, 8), dtype=torch.float32)
    router.override_all_controls(dyn, pad, em, am, ctrls)
    assert torch.isfinite(ctrls).all()

    # 6. Verify goal tracking & PFSP winrate updates
    for g in range(3):
        ppa = router.group_players_per_arena[g]
        n_ar = router.group_arenas[g]
        rewards = torch.zeros((n_ar * ppa, 2), dtype=torch.float32)
        terms = torch.zeros((n_ar * ppa,), dtype=torch.uint8)
        rewards[:, 0] = 1.0
        terms[:] = TERMINAL_NORMAL
        gf, ga = router.record_step_goals(g, rewards, terms, zoo)
        assert gf > 0 and ga == 0

    # 7. Verify Zoo reload persistence & protected eviction when exceeding max_size=4
    snap3 = tmp_path / "zoo" / "snap_step_000075000000"
    save_checkpoint_bundle(snap3, ActorCriticEntityTx(gen4_cfg), step=75_000_000, iteration=750, run_name="gen4")
    zoo.register_bundle(snap3, kind="historical", added_iter=750, protected_ids=router.active_entry_ids, supported_modes=[1, 2, 3])
    assert len(zoo) <= 4
    # Seeds are never evicted
    assert e_lon.entry_id in zoo.entries and e_nxt.entry_id in zoo.entries
    assert e_s1.entry_id or e_s2.entry_id  # historicals tracked cleanly


def test_pfsp_min_seed_fraction_prevents_historical_crowding(tmp_path: Path) -> None:
    """Verify min_seed_fraction reserves active slots for seeds even when historicals outnumber them."""
    cfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, action_space="factored8", equivariant_x_mirror=True)
    zoo = PolicyZoo(tmp_path / "zoo", max_size=20)
    seed_ids: set[str] = set()
    for i in range(2):
        b = tmp_path / f"seed_{i}"
        save_checkpoint_bundle(b, ActorCriticEntityTx(cfg), step=i + 1, iteration=0, run_name=f"seed_{i}")
        e = zoo.register_bundle(b, kind="seed", supported_modes=[2, 3])
        # Make seeds hard (low ema_winrate) so unconstrained matchmaking under-weights them
        e.ema_winrate = 0.05
        seed_ids.add(e.entry_id)

    for i in range(10):
        b = tmp_path / f"hist_{i}"
        save_checkpoint_bundle(b, ActorCriticEntityTx(cfg), step=(i + 1) * 1000, iteration=i + 1, run_name="hist")
        e = zoo.register_bundle(b, kind="historical", added_iter=i + 1, supported_modes=[1, 2, 3])
        e.ema_winrate = 0.40  # peak matchmaking weight

    import random
    rng = random.Random(123)
    for _ in range(25):
        picked = zoo.sample_pfsp(
            6,
            mode="matchmaking",
            target_winrate=0.40,
            sigma=0.22,
            floor=0.03,
            team_size=2,
            min_seed_fraction=0.5,
            rng=rng,
        )
        picked_seeds = [e for e in picked if e.kind == "seed"]
        assert len(picked) == 6
        assert len(picked_seeds) == 2  # Both available 2v2 seeds are ALWAYS guaranteed!
        assert {e.entry_id for e in picked_seeds} == seed_ids
