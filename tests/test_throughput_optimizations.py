from __future__ import annotations

import copy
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
)
from rl.models import (
    ActorCriticEntityTx,
    FACTORED_DIMS,
    FACTORED_OFFSETS,
    evaluate_factored_actions,
    factored_active_axis_mask,
    factored_bins_to_controls,
    greedy_factored_controls,
    sample_factored_gumbel_max,
)
from rl.models.entity_tx import NUM_DYNAMIC_TOKENS, PAD_FEATURE_DIM
from rl.ppo.buffer import RolloutSlot
from rl.ppo.learner import PPOLearner
from rl.ppo.runner import AsyncPPORunner, _resolve_group_threads
from rl.zoo.bundle import load_checkpoint_bundle, save_checkpoint_bundle
from rl.zoo.pool import PolicyZoo
from rl.zoo.router import ArenaPolicyRouter
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, TERMINAL_NORMAL


def _loop_eval_factored_reference(
    masked_logits29: torch.Tensor,
    actions_bins8: torch.Tensor,
    active_mask8: torch.Tensor,
    prior_logits29: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch.nn.functional as F

    bsz = masked_logits29.shape[0]
    dev = masked_logits29.device
    lp_total = torch.zeros((bsz,), dtype=torch.float32, device=dev)
    ent_total = torch.zeros((bsz,), dtype=torch.float32, device=dev)
    kl_total = torch.zeros((bsz,), dtype=torch.float32, device=dev)
    for k in range(8):
        s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        lp_k = F.log_softmax(masked_logits29[:, s:e], dim=-1)
        p_k = lp_k.exp()
        a_k = actions_bins8[:, k].long().unsqueeze(-1)
        sel_lp = lp_k.gather(1, a_k).squeeze(-1)
        ent_k = -(p_k * lp_k.clamp_min(-100.0)).sum(dim=-1)
        act_k = active_mask8[:, k]
        lp_total = lp_total + act_k * sel_lp
        ent_total = ent_total + act_k * ent_k
        if prior_logits29 is not None:
            prior_lp_k = F.log_softmax(prior_logits29[:, s:e], dim=-1)
            prior_p_k = prior_lp_k.exp()
            kl_k = (prior_p_k * (prior_lp_k - lp_k).clamp(-100.0, 100.0)).sum(dim=-1)
            kl_total = kl_total + act_k * kl_k
    return lp_total, ent_total, kl_total


def test_vectorized_factored_head_exact_forward_and_backward_parity() -> None:
    torch.manual_seed(123)
    bsz = 128
    logits_vec = torch.randn((bsz, 29), dtype=torch.float32, requires_grad=True)
    logits_ref = logits_vec.detach().clone().requires_grad_(True)
    prior_logits = torch.randn((bsz, 29), dtype=torch.float32)

    # Mask jump=1 and boost=1 on subsets
    mask = torch.zeros((bsz, 29), dtype=torch.float32)
    mask[:40, 24] = -1e9
    mask[20:60, 26] = -1e9
    masked_vec = logits_vec + mask
    masked_ref = logits_ref + mask
    prior_masked = prior_logits + mask

    bins = torch.stack([torch.randint(0, d, (bsz,), dtype=torch.int32) for d in FACTORED_DIMS], dim=-1)
    bins[:40, 5] = 0
    bins[20:60, 6] = 0
    act_m = (torch.rand((bsz, 8)) > 0.3).float()
    act_m[:, 0] = 1.0

    lp_v, ent_v, kl_v = evaluate_factored_actions(masked_vec, bins, act_m, prior_logits29=prior_masked)
    lp_r, ent_r, kl_r = _loop_eval_factored_reference(masked_ref, bins, act_m, prior_logits29=prior_masked)

    assert torch.allclose(lp_v, lp_r, atol=1e-6)
    assert torch.allclose(ent_v, ent_r, atol=1e-6)
    assert torch.allclose(kl_v, kl_r, atol=1e-6)

    (lp_v.mean() - 0.01 * ent_v.mean() + 0.05 * kl_v.mean()).backward()
    (lp_r.mean() - 0.01 * ent_r.mean() + 0.05 * kl_r.mean()).backward()
    assert logits_vec.grad is not None and logits_ref.grad is not None
    assert torch.allclose(logits_vec.grad, logits_ref.grad, atol=1e-6)

    # Greedy & sampling validity
    g_bins, g_ctrls = greedy_factored_controls(masked_vec.detach())
    assert g_bins.shape == (bsz, 8) and g_ctrls.shape == (bsz, 8)
    assert (g_bins[:40, 5] == 0).all()
    assert (g_bins[20:60, 6] == 0).all()
    assert torch.allclose(g_ctrls, factored_bins_to_controls(g_bins))

    s_bins, s_ctrls, s_lp = sample_factored_gumbel_max(masked_vec.detach(), act_m)
    assert (s_bins[:40, 5] == 0).all()
    assert (s_bins[20:60, 6] == 0).all()
    s_lp_eval, _, _ = evaluate_factored_actions(masked_vec.detach(), s_bins, act_m)
    assert torch.allclose(s_lp, s_lp_eval, atol=1e-5)


def test_compact_obs_entity_tx_exact_forward_and_backward_parity() -> None:
    torch.manual_seed(77)
    cfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        ffn_dim=128,
        action_space="factored8",
        use_bf16=False,
    )
    m_full = ActorCriticEntityTx(cfg)
    m_compact = copy.deepcopy(m_full)

    bsz = 32
    full_ent = torch.randn((bsz, ENTITY_COUNT, ENTITY_DIM))
    full_ent[:, NUM_DYNAMIC_TOKENS:, PAD_FEATURE_DIM:] = 0.0
    full_em = torch.ones((bsz, ENTITY_COUNT), dtype=torch.uint8)
    full_em[:, [2, 3, 5, 6]] = 0
    amask = torch.ones((bsz, NUM_ACTIONS), dtype=torch.uint8)
    amask[:10, 32] = 0

    dyn = full_ent[:, :NUM_DYNAMIC_TOKENS, :].contiguous()
    pad = full_ent[:, NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM].contiguous()
    em8 = full_em[:, :NUM_DYNAMIC_TOKENS].contiguous()

    logits_f = m_full.actor_logits(full_ent, full_em, amask)
    logits_c = m_compact.actor_logits(dyn, em8, amask, pads=pad)
    vs_f, vh_f = m_full.critic_values(full_ent, full_em)
    vs_c, vh_c = m_compact.critic_values(dyn, em8, pads=pad)

    assert torch.allclose(logits_f, logits_c, atol=1e-6)
    assert torch.allclose(vs_f, vs_c, atol=1e-6)
    assert torch.allclose(vh_f, vh_c, atol=1e-6)

    (logits_f.sum() + vs_f.sum() + vh_f.sum()).backward()
    (logits_c.sum() + vs_c.sum() + vh_c.sum()).backward()
    for p_f, p_c in zip(m_full.parameters(), m_compact.parameters(), strict=True):
        assert p_f.grad is not None and p_c.grad is not None
        assert torch.allclose(p_f.grad, p_c.grad, atol=1e-5)


def test_compact_prefiltered_rollout_slot_matches_full_slot_update() -> None:
    """Compact pre-filtered RolloutSlot must yield identical PPO updates to full RolloutSlot + train_player_mask."""
    torch.manual_seed(999)
    device = torch.device("cpu")
    cfg = ModelConfig(
        d_model=32,
        n_heads=2,
        n_layers=1,
        ffn_dim=64,
        action_space="factored8",
        use_bf16=False,
    )
    base_model = ActorCriticEntityTx(cfg)
    ppo_cfg = PPOConfig(
        steps_per_rollout=6,
        minibatch_size=10,  # Forces non-divisible remainder batch (36 % 10 = 6)!
        epochs=2,
        use_bf16=False,
        compile_learner=False,
        async_learner=True,
        appo_rho_clip=1.0,
        target_kl=0.0,
    )

    t_len, p_total = 6, 8
    train_mask = torch.tensor([True, True, False, True, True, False, True, True], dtype=torch.bool)
    train_idx = train_mask.nonzero(as_tuple=False).squeeze(-1)
    p_train = int(train_idx.numel())  # 6 -> n_train = 36

    full_slot = RolloutSlot(t_len, p_total, device, use_bf16_obs=False, action_dim=8, compact_obs=False)
    comp_slot = RolloutSlot(t_len, p_total, device, use_bf16_obs=False, action_dim=8, compact_obs=True)
    comp_slot.reset(active_players=p_train)

    ent = torch.randn((t_len, p_total, ENTITY_COUNT, ENTITY_DIM))
    ent[..., NUM_DYNAMIC_TOKENS:, PAD_FEATURE_DIM:] = 0.0
    emask = torch.ones((t_len, p_total, ENTITY_COUNT), dtype=torch.uint8)
    amask = torch.ones((t_len, p_total, NUM_ACTIONS), dtype=torch.uint8)
    acts = torch.stack([torch.randint(0, d, (t_len, p_total), dtype=torch.int32) for d in FACTORED_DIMS], dim=-1)
    lps = torch.randn((t_len, p_total))
    rews = torch.randn((t_len, p_total, 2))
    terms = torch.zeros((t_len, p_total), dtype=torch.int8)
    terms[2, 1] = 1  # NORMAL
    terms[4, 3] = 2  # TRUNCATED (trained player -> mapped idx 2)
    terms[3, 2] = 2  # TRUNCATED (opponent player -> should be dropped!)

    hor_e = torch.randn((p_total, ENTITY_COUNT, ENTITY_DIM))
    hor_e[..., NUM_DYNAMIC_TOKENS:, PAD_FEATURE_DIM:] = 0.0
    hor_m = torch.ones((p_total, ENTITY_COUNT), dtype=torch.uint8)

    boot_e_raw = torch.randn((2, ENTITY_COUNT, ENTITY_DIM))
    boot_e_raw[..., NUM_DYNAMIC_TOKENS:, PAD_FEATURE_DIM:] = 0.0
    boot_m_raw = torch.ones((2, ENTITY_COUNT), dtype=torch.uint8)

    # Populate full slot
    full_slot.entities.copy_(ent)
    full_slot.entity_mask.copy_(emask)
    full_slot.action_mask.copy_(amask)
    full_slot.actions.copy_(acts)
    full_slot.log_probs.copy_(lps)
    full_slot.rewards.copy_(rews)
    full_slot.terminals.copy_(terms)
    full_slot.horizon_entities.copy_(hor_e)
    full_slot.horizon_entity_mask.copy_(hor_m)
    full_slot.boot_count = 2
    full_slot.boot_t[:2] = torch.tensor([4, 3])
    full_slot.boot_p[:2] = torch.tensor([3, 2])
    full_slot.boot_entities[:2].copy_(boot_e_raw)
    full_slot.boot_entity_mask[:2].copy_(boot_m_raw)

    # Populate pre-filtered compact slot
    p_to_train = torch.full((p_total,), -1, dtype=torch.long)
    p_to_train[train_idx] = torch.arange(p_train, dtype=torch.long)
    for t in range(t_len):
        comp_slot.write_obs_and_action_compact(
            t,
            ent[t, :, :NUM_DYNAMIC_TOKENS, :],
            ent[t, :, NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM],
            emask[t, :, :NUM_DYNAMIC_TOKENS],
            amask[t],
            acts[t],
            lps[t],
            train_indices_gpu=train_idx,
        )
        # Only step t=4 has a trained truncation (p=3), t=3 has opponent truncation (p=2)
        if t == 4:
            comp_slot.write_step_result(
                t, 0, p_total, rews[t], terms[t], 1,
                torch.tensor([3], dtype=torch.int32), boot_e_raw[0:1], boot_m_raw[0:1],
                train_dst_start=0, train_dst_end=p_train,
                train_local_indices_cpu=train_idx, player_to_train_slot_cpu=p_to_train,
            )
        elif t == 3:
            comp_slot.write_step_result(
                t, 0, p_total, rews[t], terms[t], 1,
                torch.tensor([2], dtype=torch.int32), boot_e_raw[1:2], boot_m_raw[1:2],
                train_dst_start=0, train_dst_end=p_train,
                train_local_indices_cpu=train_idx, player_to_train_slot_cpu=p_to_train,
            )
        else:
            comp_slot.write_step_result(
                t, 0, p_total, rews[t], terms[t], 0,
                torch.empty((0,), dtype=torch.int32), boot_e_raw[:0], boot_m_raw[:0],
                train_dst_start=0, train_dst_end=p_train,
                train_local_indices_cpu=train_idx, player_to_train_slot_cpu=p_to_train,
            )
    comp_slot.write_horizon(
        0, p_total, hor_e, hor_m,
        train_dst_start=0, train_dst_end=p_train, train_local_indices_cpu=train_idx,
    )
    assert comp_slot.boot_count == 1  # Opponent truncation dropped!
    assert comp_slot.vram_bytes() < full_slot.vram_bytes() * 0.65

    l_full = PPOLearner(copy.deepcopy(base_model), ppo_cfg, device)
    l_comp = PPOLearner(copy.deepcopy(base_model), ppo_cfg, device)

    torch.manual_seed(42)
    m_full = l_full.update(full_slot, train_player_mask=train_mask)
    torch.manual_seed(42)
    m_comp = l_comp.update(comp_slot, train_player_mask=None)

    for key in (
        "ppo/policy_loss",
        "ppo/entropy",
        "ppo/approx_kl",
        "ppo/behavior_kl",
        "ppo/v_sparse_loss",
        "ppo/ev_sparse",
        "ppo/boot_count",
    ):
        assert m_full[key] == pytest.approx(m_comp[key], abs=1e-6), f"mismatch on {key}"
    for pf, pc in zip(l_full.model.parameters(), l_comp.model.parameters(), strict=True):
        assert torch.allclose(pf, pc, atol=1e-6)


def test_group_thread_allocation_and_unified_router_dedup_and_async_ckpt(tmp_path: Path, monkeypatch) -> None:
    # 1) Verify asymmetric thread allocation on 16 vCPU for [192x1v1, 96x2v2, 64x3v3]
    monkeypatch.setattr("rl.ppo.runner._detect_cgroup_cpus", lambda: 16)
    cfg = TrainConfig()
    alloc16 = _resolve_group_threads(cfg, [1, 2, 3], [192, 96, 64])
    assert sum(alloc16) == 16
    assert alloc16[0] >= alloc16[1] >= alloc16[2] >= 4

    alloc_unif = _resolve_group_threads(cfg, [1, 1], [256, 256])
    assert alloc_unif == [8, 8]

    # 2) Verify unified cross-group opponent deduplication (1 graph/policy across 3 modes!)
    m_cfg = ModelConfig(d_model=32, n_heads=4, n_layers=1, ffn_dim=64, action_space="factored8", use_bf16=False)
    b1 = tmp_path / "seed1"
    b2 = tmp_path / "seed2"
    save_checkpoint_bundle(b1, ActorCriticEntityTx(m_cfg), step=1, iteration=1, run_name="s1")
    save_checkpoint_bundle(b2, ActorCriticEntityTx(m_cfg), step=2, iteration=2, run_name="s2")
    zoo = PolicyZoo(tmp_path / "zoo")
    zoo.register_bundle(f"{b1}@1,2,3", kind="seed")
    zoo.register_bundle(f"{b2}@1,2,3", kind="seed")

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
        seed=7,
    )
    router.refresh_opponents(zoo, pfsp_mode="uniform")
    per_group_count = sum(len(g_ops) for g_ops in router.group_active_opponents)
    assert per_group_count == 6  # 2 per group * 3 groups
    assert len(router.unified_active_opponents) == 2  # Deduplicated to 2 unified slots!

    # Verify record_step_goals early-out + accuracy
    rew_z = torch.zeros((8, 2), dtype=torch.float32)
    term_z = torch.zeros((8,), dtype=torch.int8)
    assert router.record_step_goals(0, rew_z, term_z, zoo) == (0, 0)
    probe0 = int(router.group_active_opponents[0][0].main_probe_indices[0].item())
    term_z[probe0] = TERMINAL_NORMAL
    rew_z[probe0, 0] = 1.0
    assert router.record_step_goals(0, rew_z, term_z, zoo) == (1, 0)

    # 3) Verify async background checkpointing produces valid checksum-verified bundle
    run_cfg = TrainConfig(
        run_name="async-ckpt-test",
        output_dir=str(tmp_path / "async_run"),
        total_timesteps=200,
        log_interval_iters=0,
        checkpoint_interval_iters=1,
        keep_last_checkpoints=2,
        resume=False,
        sim=SimConfig(group_team_sizes=[1, 2], group_num_arenas=[2, 2], num_threads_per_group=1),
        model=m_cfg,
        ppo=PPOConfig(
            steps_per_rollout=4,
            minibatch_size=16,
            epochs=1,
            use_bf16=False,
            compile_learner=False,
            use_cuda_graph=False,
            async_learner=True,
        ),
        curriculum=CurriculumConfig(kickoff_weight=1.0),
        league=LeagueConfig(enabled=False),
    )
    runner = AsyncPPORunner(run_cfg, device_override="cpu")
    runner.run(max_iterations=3)
    ckpts = sorted((Path(run_cfg.output_dir) / "checkpoints").glob("step_*"))
    assert len(ckpts) >= 1
    _, meta, ts = load_checkpoint_bundle(ckpts[-1], load_train_state=True)
    assert meta.step == runner.timesteps
    assert ts is not None and ts["actor_optimizer"] is not None


def test_stacked_bmm_opponents_exact_logits_parity(tmp_path: Path) -> None:
    """Verify Rank 2 `_StackedBmmOpponents` produces exact logits parity vs per-model forward."""
    m_cfg = ModelConfig(
        entity_count=42,
        entity_dim=26,
        num_actions=90,
        action_space="factored8",
        d_model=64,
        n_heads=4,
        n_layers=2,
        ffn_dim=128,
        use_bf16=False,
    )
    zoo = PolicyZoo(tmp_path / "zoo_bmm", max_size=8)
    for idx, kind in enumerate(("seed", "historical", "seed")):
        torch.manual_seed(200 + idx)
        p = tmp_path / f"bmm_opp_{idx}"
        save_checkpoint_bundle(p, ActorCriticEntityTx(m_cfg), step=idx + 1, iteration=idx + 1, run_name=f"opp{idx}")
        zoo.register_bundle(f"{p}@1,2,3", kind=kind)

    router = ArenaPolicyRouter(
        num_groups=3,
        arenas_per_group=4,
        team_size=1,
        group_team_sizes=[1, 2, 3],
        group_arenas=[4, 4, 4],
        mirror_fraction=0.25,
        max_active_opponents=3,
        device=torch.device("cpu"),
        use_bf16=False,
        use_cuda_graph=False,
        use_direct_controls=True,
        seed_temperature=0.3,
        historical_temperature=1.0,
        seed=123,
    )
    n_act = router.refresh_opponents(zoo, pfsp_mode="uniform")
    assert n_act == 3
    assert len(router._active_bmm_groups) == 1
    assert len(router._fallback_unified_opponents) == 0

    bmm_grp = router._active_bmm_groups[0]
    torch.manual_seed(999)
    total_p = router.total_players
    gpu_dyn = torch.randn(total_p, 8, 26, dtype=torch.float32)
    gpu_pad = torch.randn(total_p, 34, 11, dtype=torch.float32)
    gpu_em = torch.ones(total_p, 8, dtype=torch.uint8)
    gpu_em[:, 5:7] = 0  # Exercise masked teammate/opponent slots
    gpu_am = torch.ones(total_p, 90, dtype=torch.uint8)
    gpu_am[::3, 32] = 0  # Exercise jump mask
    gpu_dyn[::2, 0, 18] = 0.0  # Exercise zero-boost mask

    kn = bmm_grp.k_cap * bmm_grp.n_cap
    dyn_kn = gpu_dyn.index_select(0, bmm_grp.flat_src_idx).view(bmm_grp.k_cap, bmm_grp.n_cap, 8, 26)
    pad_kn = gpu_pad.index_select(0, bmm_grp.flat_src_idx).view(bmm_grp.k_cap, bmm_grp.n_cap, 34, 11)
    em_kn = gpu_em.index_select(0, bmm_grp.flat_src_idx).view(bmm_grp.k_cap, bmm_grp.n_cap, 8)
    am_kn = gpu_am.index_select(0, bmm_grp.flat_src_idx).view(bmm_grp.k_cap, bmm_grp.n_cap, 90)
    stacked_logits = bmm_grp.forward_logits(dyn_kn, pad_kn, em_kn, am_kn)

    for k_idx, opp in enumerate(router.unified_active_opponents):
        idxs = opp.slot.opp_indices
        n = opp.slot.n_players
        ref_logits = (
            opp.slot.model.actor_logits(
                gpu_dyn.index_select(0, idxs),
                gpu_em.index_select(0, idxs),
                gpu_am.index_select(0, idxs),
                pads=gpu_pad.index_select(0, idxs),
            )
            * opp.slot.inv_temp_buf
        )
        got_logits = stacked_logits[k_idx, :n]
        diff = (got_logits - ref_logits).abs().max().item()
        assert diff < 1e-4, f"Stacked BMM opponent {k_idx} logits mismatch: {diff}"

    # Verify execute() writes finite valid controls strictly to opponent slots
    ctrls = torch.full((total_p, 8), -99.0, dtype=torch.float32)
    router.override_all_controls(gpu_dyn, gpu_pad, gpu_em, gpu_am, ctrls)
    opp_mask = ~router.train_player_mask
    assert torch.isfinite(ctrls[opp_mask]).all()
    assert (ctrls[opp_mask] != -99.0).any()
    assert (ctrls[router.train_player_mask] == -99.0).all()


def test_micro_scaled_dot_product_attention_parity() -> None:
    """Verify Rank 6b `micro_scaled_dot_product_attention` matches reference SDPA fwd + bwd."""
    import torch.nn.functional as F
    from rl.models.micro_attn import micro_scaled_dot_product_attention

    torch.manual_seed(321)
    for b, h, q_len, k_len, d, use_mask in [
        (16, 4, 8, 8, 64, True),
        (16, 4, 8, 34, 64, False),
    ]:
        q = torch.randn(b, h, q_len, d, requires_grad=True)
        k = torch.randn(b, h, k_len, d, requires_grad=True)
        v = torch.randn(b, h, k_len, d, requires_grad=True)
        do = torch.randn(b, h, q_len, d)

        kv = None
        bias = None
        if use_mask:
            kv = torch.ones(b, k_len, dtype=torch.uint8)
            kv[:8, 2:4] = 0
            kv[:8, 5:7] = 0
            bias = torch.where(kv.bool(), torch.zeros(()), torch.full((), -1e4))[:, None, None, :]

        o_ref = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        o_ref.backward(do)
        gq_ref, gk_ref, gv_ref = q.grad.clone(), k.grad.clone(), v.grad.clone()

        q2 = q.detach().clone().requires_grad_(True)
        k2 = k.detach().clone().requires_grad_(True)
        v2 = v.detach().clone().requires_grad_(True)
        o2 = micro_scaled_dot_product_attention(q2, k2, v2, kv, prefer_efficient_fallback=True)
        o2.backward(do)

        assert (o2 - o_ref).abs().max().item() < 1e-5
        assert (q2.grad - gq_ref).abs().max().item() < 1e-5
        assert (k2.grad - gk_ref).abs().max().item() < 1e-5
        assert (v2.grad - gv_ref).abs().max().item() < 1e-5


def test_microbatch_grad_accum_exact_parity() -> None:
    """Verify L2-resident microbatch grad-accum matches 1x full-minibatch PPO update identically."""
    dev = torch.device("cpu")
    m_cfg = ModelConfig(
        entity_count=42,
        entity_dim=26,
        num_actions=90,
        action_space="factored8",
        d_model=32,
        n_heads=4,
        n_layers=1,
        ffn_dim=64,
        use_bf16=False,
    )
    torch.manual_seed(777)
    base_model = ActorCriticEntityTx(m_cfg)
    prior_model = ActorCriticEntityTx(m_cfg)

    m_full = ActorCriticEntityTx(m_cfg)
    m_full.load_state_dict(base_model.state_dict())
    m_micro = ActorCriticEntityTx(m_cfg)
    m_micro.load_state_dict(base_model.state_dict())

    cfg_full = PPOConfig(
        steps_per_rollout=10,
        minibatch_size=64,
        microbatch_size=0,
        epochs=2,
        use_bf16=False,
        compile_learner=False,
        use_learner_cuda_graph=False,
        async_learner=True,
        appo_rho_clip=1.0,
        kl_prior_coef_start=0.05,
        kl_prior_coef_end=0.05,
        target_kl=0.0,
    )
    cfg_micro = PPOConfig(
        steps_per_rollout=10,
        minibatch_size=64,
        microbatch_size=16,
        epochs=2,
        use_bf16=False,
        compile_learner=False,
        use_learner_cuda_graph=False,
        async_learner=True,
        appo_rho_clip=1.0,
        kl_prior_coef_start=0.05,
        kl_prior_coef_end=0.05,
        target_kl=0.0,
    )
    l_full = PPOLearner(m_full, cfg_full, dev, kl_prior_model=prior_model)
    l_micro = PPOLearner(m_micro, cfg_micro, dev, kl_prior_model=prior_model)

    # Check divisor & eval_bs resolvers across common production shapes
    l_check = PPOLearner(
        ActorCriticEntityTx(m_cfg),
        PPOConfig(microbatch_size=4320, use_bf16=False, compile_learner=False),
        dev,
    )
    assert l_check._resolve_microbatch_size(8640) == 4320
    assert l_check._resolve_eval_batch_size(8640, 4320) == 4320
    assert l_check._resolve_microbatch_size(8192) == 4096
    assert l_check._resolve_eval_batch_size(8192, 4096) == 4096
    assert l_check._resolve_microbatch_size(512) == 512
    assert l_check._resolve_microbatch_size(17) == 17
    assert l_check._resolve_eval_batch_size(8640, 2160) == 4320

    # Build a compact RolloutSlot with n_train = 10 * 10 = 100 (1 full 64 mb + 1 tail 36 mb)
    t_len, p_len = 10, 10
    slot = RolloutSlot(t_len, p_len, dev, use_bf16_obs=False, action_dim=8, compact_obs=True)
    slot.reset(active_players=p_len)
    torch.manual_seed(888)
    slot.dyn_entities.normal_()
    slot.pad_entities.normal_()
    slot.entity_mask.fill_(1)
    slot.entity_mask[:, :, 6:] = 0
    slot.action_mask.fill_(1)
    slot.actions[..., :5] = torch.randint(0, 3, (t_len, p_len, 5), dtype=torch.int32)
    slot.actions[..., 5:] = torch.randint(0, 2, (t_len, p_len, 3), dtype=torch.int32)
    slot.log_probs.normal_(-3.0, 0.5)
    slot.rewards.normal_(0.0, 0.2)
    slot.terminals.zero_()
    slot.horizon_dyn.normal_()
    slot.horizon_pad.normal_()
    slot.horizon_entity_mask.fill_(1)

    torch.manual_seed(999)
    met_full = l_full.update(slot, timesteps=1000)
    torch.manual_seed(999)
    met_micro = l_micro.update(slot, timesteps=1000)

    for key in (
        "ppo/policy_loss",
        "ppo/entropy",
        "ppo/approx_kl",
        "ppo/kl_prior",
        "ppo/v_sparse_loss",
        "ppo/v_shape_loss",
    ):
        assert met_full[key] == pytest.approx(met_micro[key], abs=1e-5), f"mismatch on {key}"
    for p1, p2 in zip(l_full.model.parameters(), l_micro.model.parameters(), strict=True):
        assert torch.allclose(p1, p2, atol=1e-5)
