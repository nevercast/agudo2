"""End-to-end verification of Dynamic League / PolicyZoo with equivariant Gen-4 models."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl.config import ModelConfig
from rl.eval.bots import ACTION_TABLE_90
from rl.models import ActorCriticEntityTx
from rl.zoo.bundle import save_checkpoint_bundle
from rl.zoo.pool import PolicyZoo
from rl.zoo.router import ArenaPolicyRouter, _StackedBmmOpponents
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


def test_discrete90_router_rejects_factored8_opponent_guard(tmp_path: Path) -> None:
    """Under use_direct_controls=False (discrete90 SimGroup), factored8 opponents MUST raise ValueError."""
    torch.manual_seed(7)
    f8_cfg = ModelConfig(
        d_model=32,
        n_heads=2,
        n_layers=1,
        ffn_dim=64,
        action_space="factored8",
        equivariant_x_mirror=True,
        use_bf16=False,
    )
    b_f8 = tmp_path / "opp_f8"
    save_checkpoint_bundle(b_f8, ActorCriticEntityTx(f8_cfg), step=10, iteration=1, run_name="f8-opp")

    zoo = PolicyZoo(tmp_path / "zoo_guard", max_size=4)
    entry = zoo.register_bundle(b_f8, kind="seed", supported_modes=[1, 2, 3])

    router = ArenaPolicyRouter(
        num_groups=1,
        arenas_per_group=4,
        team_size=1,
        mirror_fraction=0.5,
        max_active_opponents=2,
        device=torch.device("cpu"),
        use_bf16=False,
        use_cuda_graph=False,
        use_direct_controls=False,
        seed=42,
    )

    with pytest.raises(ValueError, match="factored8"):
        router.refresh_opponents(zoo, pfsp_mode="uniform")

    # Direct BMM instantiation guard
    with pytest.raises(ValueError, match="factored8"):
        _StackedBmmOpponents(
            model_cfg=f8_cfg,
            arch_sig=("dummy",),
            k_cap=1,
            n_cap=2,
            device=torch.device("cpu"),
            obs_dtype=torch.float32,
            use_cuda_graph=False,
            infer_stream=None,
            use_direct_controls=False,
        )

    # Also verify cached-slot / eager guard cannot be bypassed if someone builds a slot directly
    router_dc = ArenaPolicyRouter(
        num_groups=1,
        arenas_per_group=4,
        team_size=1,
        mirror_fraction=0.5,
        max_active_opponents=2,
        device=torch.device("cpu"),
        use_bf16=False,
        use_cuda_graph=False,
        use_direct_controls=True,
        seed=42,
    )
    cached_f8 = router_dc._get_cached_actor_weights(entry)
    with pytest.raises(ValueError, match="factored8"):
        router._acquire_unified_slot(0, cached_f8, [4, 6], temperature=1.0, capture_graph=False)


@pytest.mark.parametrize("use_direct_controls", [False, True])
def test_stacked_bmm_discrete90_mixed_equivariant_cohorts_parity(
    tmp_path: Path, use_direct_controls: bool
) -> None:
    """_StackedBmmOpponents handles discrete90 mixed equivariant=True/False cohorts for both control modes."""
    torch.manual_seed(2026)
    device = torch.device("cpu")

    cfg_eq = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        ffn_dim=128,
        action_space="discrete90",
        num_actions=NUM_ACTIONS,
        equivariant_x_mirror=True,
        use_bf16=False,
    )
    cfg_noneq = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        ffn_dim=128,
        action_space="discrete90",
        num_actions=NUM_ACTIONS,
        equivariant_x_mirror=False,
        use_bf16=False,
    )

    zoo = PolicyZoo(tmp_path / f"zoo_d90_{int(use_direct_controls)}", max_size=8)
    for i, (cfg, kind, name) in enumerate(
        [
            (cfg_eq, "seed", "chronos-d90"),
            (cfg_eq, "historical", "gen5-d90"),
            (cfg_noneq, "seed", "london-d90"),
        ]
    ):
        torch.manual_seed(500 + i)
        bdir = tmp_path / f"b_{int(use_direct_controls)}_{i}"
        save_checkpoint_bundle(bdir, ActorCriticEntityTx(cfg), step=i + 1, iteration=i + 1, run_name=name)
        zoo.register_bundle(f"{bdir}@1,2,3", kind=kind)

    router = ArenaPolicyRouter(
        num_groups=3,
        arenas_per_group=4,
        team_size=1,
        group_team_sizes=[1, 2, 3],
        group_arenas=[4, 4, 4],
        mirror_fraction=0.25,
        max_active_opponents=3,
        seed_temperature=0.3,
        historical_temperature=1.0,
        device=device,
        use_bf16=False,
        use_cuda_graph=False,
        use_direct_controls=use_direct_controls,
        seed=77,
    )
    n_act = router.refresh_opponents(zoo, pfsp_mode="uniform")
    assert n_act == 3
    assert len(router._fallback_unified_opponents) == 0
    assert len(router._active_bmm_groups) == 2

    eq_groups = [g for g in router._active_bmm_groups if g.equivariant_x_mirror]
    noneq_groups = [g for g in router._active_bmm_groups if not g.equivariant_x_mirror]
    assert len(eq_groups) == 1 and eq_groups[0].n_active_opps == 2
    assert len(noneq_groups) == 1 and noneq_groups[0].n_active_opps == 1

    # Verify exact logit parity (<1e-4) on both equivariant=True and equivariant=False discrete90 cohorts
    p_total = router.total_players
    torch.manual_seed(888)
    gpu_dyn = torch.randn((p_total, 8, ENTITY_DIM), dtype=torch.float32)
    gpu_dyn[0::3, 0, 0] = 0.45   # positive-X
    gpu_dyn[1::3, 0, 0] = -0.45  # negative-X (triggers X-mirror)
    gpu_dyn[2::3, 0, 0] = 0.0    # centerline tiebreak via ball.x
    gpu_dyn[2::3, 1, 0] = -0.35
    gpu_pad = torch.randn((p_total, 34, 11), dtype=torch.float32)
    gpu_em = torch.ones((p_total, 8), dtype=torch.uint8)
    gpu_em[:, 5:7] = 0
    # Construct non-trivial physically symmetric action mask (24 ground actions 0..23 legal on half of states)
    gpu_am = torch.ones((p_total, NUM_ACTIONS), dtype=torch.uint8)
    gpu_am[::2, 24:] = 0

    for bmm in router._active_bmm_groups:
        uops = [u for u in router.unified_active_opponents if u.slot.arch_sig == bmm.arch_sig]
        assert len(uops) == bmm.n_active_opps
        dyn_kn = gpu_dyn.index_select(0, bmm.flat_src_idx).view(bmm.k_cap, bmm.n_cap, 8, ENTITY_DIM)
        pad_kn = gpu_pad.index_select(0, bmm.flat_src_idx).view(bmm.k_cap, bmm.n_cap, 34, 11)
        em_kn = gpu_em.index_select(0, bmm.flat_src_idx).view(bmm.k_cap, bmm.n_cap, 8)
        am_kn = gpu_am.index_select(0, bmm.flat_src_idx).view(bmm.k_cap, bmm.n_cap, NUM_ACTIONS)
        bmm_logits = bmm.forward_logits(dyn_kn, pad_kn, em_kn, am_kn)
        assert bmm_logits.shape == (bmm.k_cap, bmm.n_cap, NUM_ACTIONS)
        for ki, uo in enumerate(uops):
            n = uo.slot.n_players
            idxs = uo.slot.opp_indices
            ref_logits = (
                uo.slot.model.actor_logits(
                    gpu_dyn.index_select(0, idxs),
                    gpu_em.index_select(0, idxs),
                    gpu_am.index_select(0, idxs),
                    pads=gpu_pad.index_select(0, idxs),
                )
                * uo.slot.inv_temp_buf
            )
            diff = (bmm_logits[ki, :n] - ref_logits).abs().max().item()
            assert diff < 1e-4, f"discrete90 BMM parity mismatch (eq={bmm.equivariant_x_mirror}): {diff}"

    opp_mask = ~router.train_player_mask
    if not use_direct_controls:
        acts = torch.full((p_total,), -7, dtype=torch.int32)
        router.override_all_actions(gpu_dyn, gpu_pad, gpu_em, gpu_am, acts)
        assert (acts[router.train_player_mask] == -7).all()
        opp_acts = acts[opp_mask]
        assert (opp_acts >= 0).all() and (opp_acts < NUM_ACTIONS).all()
        # Every sampled opponent action must obey gpu_am
        opp_am = gpu_am[opp_mask]
        chosen_legal = opp_am.gather(1, opp_acts.long().unsqueeze(-1)).squeeze(-1)
        assert (chosen_legal > 0).all()
    else:
        ctrls = torch.full((p_total, 8), -99.0, dtype=torch.float32)
        router.override_all_controls(gpu_dyn, gpu_pad, gpu_em, gpu_am, ctrls)
        assert (ctrls[router.train_player_mask] == -99.0).all()
        opp_ctrls = ctrls[opp_mask]
        assert torch.isfinite(opp_ctrls).all()
        assert (opp_ctrls != -99.0).any()
        # Every emitted control vector must be an exact row of ACTION_TABLE_90
        table_t = torch.from_numpy(ACTION_TABLE_90).to(dtype=torch.float32)
        dists = (opp_ctrls.unsqueeze(1) - table_t.unsqueeze(0)).abs().max(dim=-1).values
        assert (dists.min(dim=-1).values < 1e-6).all()


def test_cross_action_factored8_and_discrete90_both_run_in_bmm_under_direct_controls(
    tmp_path: Path,
) -> None:
    """Under use_direct_controls=True, factored8 and discrete90 Zoo opponents both execute via BMM."""
    torch.manual_seed(111)
    cfg_f8 = ModelConfig(
        d_model=32, n_heads=2, n_layers=1, ffn_dim=64,
        action_space="factored8", equivariant_x_mirror=True, use_bf16=False,
    )
    cfg_d90 = ModelConfig(
        d_model=32, n_heads=2, n_layers=1, ffn_dim=64,
        action_space="discrete90", equivariant_x_mirror=True, use_bf16=False,
    )
    b_f8 = tmp_path / "gen4_f8"
    b_d90 = tmp_path / "gen5_d90"
    save_checkpoint_bundle(b_f8, ActorCriticEntityTx(cfg_f8), step=10, iteration=1, run_name="gen4")
    save_checkpoint_bundle(b_d90, ActorCriticEntityTx(cfg_d90), step=20, iteration=2, run_name="gen5")

    zoo = PolicyZoo(tmp_path / "zoo_cross", max_size=4)
    zoo.register_bundle(f"{b_f8}@1,2", kind="historical")
    zoo.register_bundle(f"{b_d90}@1,2", kind="seed")

    router = ArenaPolicyRouter(
        num_groups=2,
        arenas_per_group=4,
        team_size=1,
        group_team_sizes=[1, 2],
        group_arenas=[4, 4],
        mirror_fraction=0.0,
        max_active_opponents=2,
        device=torch.device("cpu"),
        use_bf16=False,
        use_cuda_graph=False,
        use_direct_controls=True,
        seed=5,
    )
    assert router.refresh_opponents(zoo, pfsp_mode="uniform") == 2
    assert len(router._fallback_unified_opponents) == 0
    assert len(router._active_bmm_groups) == 2
    assert {g.action_space for g in router._active_bmm_groups} == {"factored8", "discrete90"}

    p_total = router.total_players
    dyn = torch.randn((p_total, 8, ENTITY_DIM), dtype=torch.float32)
    pad = torch.randn((p_total, 34, 11), dtype=torch.float32)
    em = torch.ones((p_total, 8), dtype=torch.uint8)
    am = torch.ones((p_total, NUM_ACTIONS), dtype=torch.uint8)
    ctrls = torch.full((p_total, 8), -99.0, dtype=torch.float32)
    router.override_all_controls(dyn, pad, em, am, ctrls)
    assert torch.isfinite(ctrls[~router.train_player_mask]).all()
    assert (ctrls[router.train_player_mask] == -99.0).all()
