"""Comprehensive unit & end-to-end tests for rl/distill (3-stage search-augmented distillation)."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from rl.config import ModelConfig
from rl.distill.convert_to_zoo import main as convert_main
from rl.distill.losses import (
    HLGaussCritic,
    build_completed_q_target,
    compute_anchor_kl_per_sample,
    compute_denoised_kl_discrete90,
    compute_denoised_kl_factored8,
    hl_gauss_loss,
    hl_gauss_targets,
    solve_entropy_capped_temperature,
    solve_entropy_capped_temperature_factored,
    sync_hl_gauss_to_student_critic,
)
from rl.distill.search_labeler import (
    SearchConfig,
    SequentialHalvingSearcher,
    compute_frame_gate_mask_and_scores,
    propose_gumbel_candidates,
)
from rl.distill.teachers import DistillTeacher
from rl.models import ActorCriticEntityTx, FACTORED_OFFSETS, factored_active_axis_mask
from rl.zoo.bundle import load_checkpoint_bundle
from rl.zoo.pool import PolicyZoo
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, make_sim_group

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sim_group_restore_snapshots_deterministic():
    """Verify SimGroup.restore_snapshots restores exact per-arena physics & obs without random flips."""
    grp_src, buf_src = make_sim_group(
        num_arenas=2,
        team_size=1,
        base_seed=4242,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        collision_meshes_dir=REPO_ROOT / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    grp_src.reset_all()
    # Advance a few steps with non-zero controls to get non-trivial states
    buf_src.controls.copy_(torch.tensor([[1.0, 0.5, 0, 0, 0, 0, 1, 0], [1.0, -0.5, 0, 0, 0, 1, 0, 0], [0.5, 1.0, 0, 0, 0, 0, 1, 0], [1.0, 0.0, 0, 0, 0, 0, 1, 0]], dtype=torch.float32))
    for _ in range(5):
        grp_src.step_first_half_async()
        grp_src.sync()
        grp_src.step_second_half_async()
        grp_src.sync()

    snap0 = grp_src.capture_snapshot(0)
    snap1 = grp_src.capture_snapshot(1)
    expected_e0 = buf_src.entities[0:2].clone()
    expected_e1 = buf_src.entities[2:4].clone()

    # Restore [snap0, snap0, snap1, snap1] into a 4-arena SimGroup
    grp_dst, buf_dst = make_sim_group(
        num_arenas=4,
        team_size=1,
        base_seed=9999,
        num_threads=2,
        tick_skip=8,
        action_delay=7,
        collision_meshes_dir=REPO_ROOT / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    grp_dst.reset_all()
    grp_dst.restore_snapshots([snap0, snap0, snap1, snap1])

    assert torch.allclose(buf_dst.entities[0:2], expected_e0, atol=1e-5)
    assert torch.allclose(buf_dst.entities[2:4], expected_e0, atol=1e-5)
    assert torch.allclose(buf_dst.entities[4:6], expected_e1, atol=1e-5)
    assert torch.allclose(buf_dst.entities[6:8], expected_e1, atol=1e-5)


def test_entropy_capped_temperature_solver_categorical_and_factored():
    """High-entropy states sharpen cleanly to H_max; confident states stay at T=1.0."""
    torch.manual_seed(0)
    # Row 0: noisy high-entropy (H > 2.5); Row 1: confident low-entropy (H < 0.2); Row 2: uniform tie
    z_noisy = torch.randn(1, 90) * 0.4
    z_conf = torch.zeros(1, 90)
    z_conf[0, 7] = 8.0
    z_tie = torch.zeros(1, 90)
    z = torch.cat([z_noisy, z_conf, z_tie], dim=0)
    legal = torch.ones((3, 90), dtype=torch.bool)
    legal[:, 80:] = False

    probs, temps, ent_b, ent_a = solve_entropy_capped_temperature(z, legal, h_max=0.75, t_min=0.02)
    assert torch.isfinite(probs).all()
    assert (probs[:, 80:] == 0.0).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5)

    # Row 0 sharpened from >2.5 nats down to ~0.75 nats
    assert ent_b[0].item() > 2.5
    assert abs(ent_a[0].item() - 0.75) < 0.03
    assert 0.02 <= temps[0].item() < 1.0

    # Row 1 stayed untouched at T=1.0 (no one-hot collapse)
    assert temps[1].item() == pytest.approx(1.0, abs=1e-5)
    assert ent_a[1].item() == pytest.approx(ent_b[1].item(), abs=1e-4)

    # Row 2 (exact tie) converges to t_min floor without NaN
    assert temps[2].item() == pytest.approx(0.02, abs=5e-4)

    # Factored8 solver check
    z29 = torch.randn(4, 29) * 1.0
    active = torch.ones(4, 8)
    p29, t29, eb29, ea29 = solve_entropy_capped_temperature_factored(z29, active, h_max=0.80, t_min=0.02)
    assert torch.isfinite(p29).all()
    assert (eb29 > 3.0).all()
    assert torch.allclose(ea29, torch.full_like(ea29, 0.80), atol=0.02)
    assert (t29 < 1.0).all()


def test_denoised_kl_blend_stability_and_zero_at_match():
    """Mode-seeking Reverse/Forward KL blend is finite with zero-mass bins and zero at exact match."""
    torch.manual_seed(1)
    bsz = 8
    logits = torch.randn(bsz, 29, requires_grad=True)
    # Create target with exact zero mass on half-bins (-0.5, +0.5) as from 3-bin teachers
    p29 = torch.zeros(bsz, 29)
    for k in range(8):
        s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        d = e - s
        if d == 5:
            p29[:, s] = 0.2
            p29[:, s + 2] = 0.7
            p29[:, s + 4] = 0.1
        else:
            p29[:, s:e] = F.softmax(torch.randn(bsz, d), dim=-1)
    active = torch.ones(bsz, 8)
    loss, stats = compute_denoised_kl_factored8(logits, p29, active, reverse_weight=0.7)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert stats["fwd_kl"] >= 0.0 and stats["rev_kl"] >= 0.0

    # Discrete90 version
    z90 = torch.randn(bsz, 90, requires_grad=True)
    am90 = torch.ones(bsz, 90, dtype=torch.uint8)
    am90[:, 60:] = 0
    p90 = F.softmax(z90.detach().masked_fill(am90 == 0, -1e9), dim=-1)
    loss90, st90 = compute_denoised_kl_discrete90(z90, p90, am90, reverse_weight=0.7)
    assert loss90.item() < 1e-3
    assert st90["exact_acc"] == pytest.approx(1.0)


def test_completed_q_deadband_and_override():
    """Verify deadband keeps prior untouched inside delta_margin=0.02 and overrides on clear physics win."""
    z = torch.zeros(2, 90)
    z[:, 5] = 1.6   # Teacher argmax is action 5
    z[:, 12] = 0.8  # Runner-up is action 12
    legal = torch.ones(2, 90, dtype=torch.bool)
    legal[:, 75:] = False

    searched_actions = torch.tensor(
        [[5, 12, 3, 4, 6, 7, 8, 9], [5, 12, 3, 4, 6, 7, 8, 9]], dtype=torch.long
    )
    # Row 0: noise below deadband (|dQ| <= 0.015 < 0.02) -> sigma == 0, argmax stays 5!
    # Row 1: clear physics win on action 12 (+0.50 >> 0.02) -> overrides argmax to 12!
    searched_q = torch.tensor(
        [
            [0.10, 0.115, 0.09, 0.095, 0.10, 0.105, 0.092, 0.098],
            [0.10, 0.60, 0.08, 0.09, 0.10, 0.09, 0.095, 0.085],
        ],
        dtype=torch.float32,
    )
    root_v = torch.tensor([0.10, 0.10], dtype=torch.float32)

    pi_t, stats = build_completed_q_target(
        z,
        legal,
        searched_actions,
        searched_q,
        root_v,
        ref_q=searched_q[:, 0],
        h_max=0.75,
        delta_margin=0.02,
        tau_floor=0.02,
        beta=2.0,
    )
    assert torch.isfinite(pi_t).all()
    assert (pi_t[:, 75:] == 0.0).all()
    # Row 0: strictly anchored to teacher argmax (action 5)
    assert int(pi_t[0].argmax().item()) == 5
    # Row 1: physics win cleanly overrides to action 12
    assert int(pi_t[1].argmax().item()) == 12
    assert stats["override_rate"] == pytest.approx(0.5)
    assert stats["mean_q_gain"] > 0.2


def test_hl_gauss_critic_and_student_sync(tmp_path: Path):
    """Verify HL-Gauss targets, training convergence, save/load, and student critic sync."""
    y = torch.tensor([-0.8, 0.0, 0.6], dtype=torch.float32)
    probs = hl_gauss_targets(y, num_bins=51, v_min=-1.0, v_max=1.0, sigma_ratio=0.75)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5)
    centers = torch.linspace(-1.0 + 1.0 / 51, 1.0 - 1.0 / 51, 51)
    expected = (probs * centers).sum(dim=-1)
    assert torch.allclose(expected, y, atol=0.03)

    mcfg = ModelConfig(d_model=64, n_heads=4, n_layers=1, ffn_dim=128, action_space="factored8")
    critic = HLGaussCritic(mcfg, num_bins=51)
    ent = torch.randn(8, ENTITY_COUNT, ENTITY_DIM)
    em = torch.ones(8, ENTITY_COUNT, dtype=torch.uint8)
    tgt = torch.linspace(-0.8, 0.8, 8)
    logits = critic.forward_logits(ent, em)
    loss = hl_gauss_loss(logits, tgt)
    assert torch.isfinite(loss)
    loss.backward()

    ckpt = tmp_path / "hl_critic.pt"
    critic.save(ckpt, metadata={"test": 1})
    loaded, meta = HLGaussCritic.load(ckpt)
    assert meta["test"] == 1
    assert torch.allclose(critic.predict_value(ent, em), loaded.predict_value(ent, em), atol=1e-6)

    # Sync trunk + warm v_sparse into ActorCriticEntityTx without altering schema
    student = ActorCriticEntityTx(mcfg)
    sync_hl_gauss_to_student_critic(loaded, student)
    vs, vh = student.critic_values(ent, em)
    assert vs.shape == (8,) and torch.isfinite(vs).all()
    assert torch.allclose(vh, torch.zeros_like(vh))


def test_gumbel_candidate_proposal_and_frame_gating():
    """Verify Gumbel-Top-k puts argmax at slot 0 with distinct legal actions, and gate triggers cleanly."""
    z = torch.randn(4, 90)
    legal = torch.ones(4, 90, dtype=torch.bool)
    legal[:, 50:] = False
    z[0, 17] = 10.0

    cands = propose_gumbel_candidates(z, legal, num_candidates=32)
    assert cands.shape == (4, 32)
    assert int(cands[0, 0].item()) == 17
    for b in range(4):
        row = cands[b].tolist()
        assert len(set(row)) == 32
        assert all(0 <= a < 50 for a in row)

    # Frame gating checks
    ent = torch.zeros(3, ENTITY_COUNT, ENTITY_DIM)
    em = torch.ones(3, ENTITY_COUNT, dtype=torch.uint8)
    # Row 0: routine midfield, far from ball, low dV, low entropy -> NOT triggered
    ent[0, 0, 0:3] = torch.tensor([0.5, -0.5, 0.05])
    ent[0, 1, 0:3] = torch.tensor([-0.5, 0.5, 0.05])
    # Row 1: ego right next to ball -> triggered
    ent[1, 0, 0:3] = torch.tensor([0.0, 0.0, 0.05])
    ent[1, 1, 0:3] = torch.tensor([0.02, 0.02, 0.05])
    # Row 2: far from ball, high |Delta V| -> triggered
    ent[2, 0, 0:3] = torch.tensor([0.5, -0.5, 0.05])
    ent[2, 1, 0:3] = torch.tensor([-0.5, 0.5, 0.05])
    dv = torch.tensor([0.01, 0.01, 0.25])
    h = torch.tensor([0.5, 0.5, 0.5])
    cfg = SearchConfig(teacher="london", init_bundle="", out_dir="")
    trig, score = compute_frame_gate_mask_and_scores(ent, em, dv, h, cfg)
    assert trig.tolist() == [False, True, True]
    assert score[1].item() > score[0].item() and score[2].item() > score[0].item()


def test_search_crn_opponent_perturbation_identical_within_root(tmp_path: Path):
    """Verify Common Random Numbers: perturbed opponent actions are identical across candidates of the same root."""
    import numpy as np
    from rl.zoo.bundle import save_checkpoint_bundle

    mcfg = ModelConfig(d_model=64, n_heads=4, n_layers=1, ffn_dim=128, action_space="factored8")
    student = ActorCriticEntityTx(mcfg)
    student.eval()
    bundle = tmp_path / "dummy_stu"
    save_checkpoint_bundle(bundle, student, step=0, iteration=0, run_name="dummy")
    teacher = DistillTeacher(bundle, device="cpu", repo_root=REPO_ROOT)

    cfg = SearchConfig(
        teacher=str(bundle),
        init_bundle=str(bundle),
        out_dir=str(tmp_path),
        num_candidates=4,
        num_survivors=2,
        coarse_ticks=8,
        deep_ticks=0,
        search_batch_roots=1,
        opp_perturb_frac=1.0,
        opp_perturb_temp=1.0,
        sim_threads=1,
        device="cpu",
    )
    searcher = SequentialHalvingSearcher(
        team_size=1,
        student=student,
        critic=student,
        teacher=teacher,
        cfg=cfg,
        device=torch.device("cpu"),
    )
    snap = searcher.coarse_grp.capture_snapshot(0)
    searcher.coarse_grp.restore_snapshots([snap, snap, snap, snap])

    ego_lps = np.zeros(4, dtype=np.int64)
    opp_pert = np.ones(4, dtype=bool)
    root_ids = np.zeros(4, dtype=np.int64)
    root_opp_m = np.zeros(1, dtype=np.int64)

    ctrls = searcher._rollout_step_controls(
        searcher.coarse_grp,
        searcher.coarse_buf,
        4,
        ego_lps,
        opp_pert,
        root_ids,
        root_opp_m,
    )
    # Verify both opponent AND stochastic ego continuation controls are CRN-locked across all 4 arenas of root 0
    for opp_pol in ("student", "teacher", "zoo_mix"):
        cfg_p = SearchConfig(
            teacher=str(bundle),
            init_bundle=str(bundle),
            out_dir=str(tmp_path),
            num_candidates=4,
            num_survivors=2,
            coarse_ticks=8,
            deep_ticks=0,
            search_batch_roots=1,
            opp_perturb_frac=1.0,
            opp_perturb_temp=1.0,
            ego_rollout_policy="student",
            opp_rollout_policy=opp_pol,
            ego_rollout_temp=0.7,
            sim_threads=1,
            device="cpu",
        )
        sr = SequentialHalvingSearcher(
            team_size=1,
            student=student,
            critic=student,
            teacher=teacher,
            cfg=cfg_p,
            device=torch.device("cpu"),
        )
        sr.coarse_grp.restore_snapshots([snap, snap, snap, snap])
        root_opp_pert, root_opp_m = sr._draw_root_opp_schedule()
        ctrls_p = sr._rollout_step_controls(
            sr.coarse_grp,
            sr.coarse_buf,
            4,
            ego_lps,
            np.repeat(root_opp_pert, 4),
            root_ids,
            root_opp_m,
        )
        for a in range(1, 4):
            assert np.array_equal(ctrls_p[0], ctrls_p[a * 2])
            assert np.array_equal(ctrls_p[1], ctrls_p[a * 2 + 1])


def test_fast_raw_obs_parity_all_5_external_bots():
    """Verify RawStateBuffers + vectorized fast_obs match get_arena_state + reference Python builders to <1e-5."""
    import numpy as np
    from rl.distill.fast_obs import (
        RawStateBuffers,
        build_chronos_obs_batch,
        build_element_obs_batch,
        build_london_obs_batch,
        build_necto_obs_batch,
        build_nexto_obs_batch,
    )
    from rl.eval.bots import ChronosBot, ElementBot, LondonBot, NectoBot, NextoBot

    tp = REPO_ROOT / "third_party_bots"
    # Test multi-mode (1v1, 2v2, 3v3) for Chronos, Nexto, Necto + 1v1 for London, Element
    for ts in (1, 2, 3):
        n_arenas = 4
        grp, buf = make_sim_group(
            num_arenas=n_arenas,
            team_size=ts,
            base_seed=777 + ts,
            num_threads=2,
            tick_skip=8,
            action_delay=7,
            collision_meshes_dir=REPO_ROOT / "assets",
            pin_memory=False,
            use_direct_controls=True,
        )
        grp.reset_all()
        # Step with varied non-zero controls so cars move, turn, jump, boost, and hit pads
        rng = np.random.default_rng(100 + ts)
        for _ in range(12):
            c = np.zeros((n_arenas * 2 * ts, 8), dtype=np.float32)
            c[:, 0] = rng.choice([-1.0, 0.0, 1.0], size=c.shape[0])
            c[:, 1:5] = rng.choice([-1.0, 0.0, 1.0], size=(c.shape[0], 4))
            c[:, 5:8] = rng.choice([0.0, 1.0], size=(c.shape[0], 3))
            buf.controls.copy_(torch.from_numpy(c))
            grp.step_first_half_async()
            grp.sync()
            grp.step_second_half_async()
            grp.sync()

        raw_buf = RawStateBuffers(grp, pin_memory=False)
        raw_buf.capture(grp)
        ball, cars, pads_cmn = raw_buf.to_device(torch.device("cpu"))
        p_per = 2 * ts
        a_idx = torch.tensor([a for a in range(n_arenas) for _ in range(p_per)], dtype=torch.long)
        p_idx = torch.tensor([lp for _ in range(n_arenas) for lp in range(p_per)], dtype=torch.long)
        sts = [grp.get_arena_state(a) for a in range(n_arenas)]

        # 1) Chronos (1v1, 2v2, 3v3) + full DistillTeacher logits parity
        if (tp / "chronos" / "policy.lt").is_file():
            c_bot = ChronosBot(tp / "chronos", device="cpu")
            fast_obs, fast_mx = build_chronos_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
            ref_obs_l, ref_mx_l = [], []
            for a, lp in zip(a_idx.tolist(), p_idx.tolist()):
                pa = np.asarray(sts[a]["cars"][lp]["last_controls"], dtype=np.float32)
                o, mx = c_bot.build_obs_225(sts[a], lp, prev_action=pa)
                ref_obs_l.append(o)
                ref_mx_l.append(mx)
            ref_obs = torch.from_numpy(np.stack(ref_obs_l, axis=0))
            assert fast_mx.tolist() == ref_mx_l
            assert torch.allclose(fast_obs, ref_obs, atol=1e-5), f"Chronos {ts}v{ts} max diff: {(fast_obs - ref_obs).abs().max()}"

            tch = DistillTeacher("chronos", device="cpu", repo_root=REPO_ROOT)
            out_fast = tch.denoised_targets(
                entities=buf.entities, entity_mask=buf.entity_mask, action_mask=buf.action_mask,
                raw_states=(ball, cars, pads_cmn), arena_indices=a_idx, player_indices=p_idx, return_logits90=True
            )
            out_ref = tch.denoised_targets(
                entities=buf.entities, entity_mask=buf.entity_mask, action_mask=buf.action_mask,
                arena_states=[sts[a] for a in a_idx.tolist()], player_indices=p_idx.tolist(), return_logits90=True
            )
            assert torch.allclose(out_fast.logits90, out_ref.logits90, atol=1e-4)
            assert torch.allclose(out_fast.target_probs, out_ref.target_probs, atol=1e-4)

        # 2) Nexto (1v1, 2v2, 3v3)
        if (tp / "nexto" / "nexto-model.pt").is_file():
            nx_bot = NextoBot(tp / "nexto" / "nexto-model.pt", device="cpu")
            fq, fkv, fm = build_nexto_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
            rqs, rkvs, rms = [], [], []
            for a, lp in zip(a_idx.tolist(), p_idx.tolist()):
                pa = np.asarray(sts[a]["cars"][lp]["last_controls"], dtype=np.float32)
                q, kv, m = nx_bot.build_obs(sts[a], lp, prev_action=pa)
                rqs.append(q); rkvs.append(kv); rms.append(m)
            assert torch.allclose(fq, torch.cat(rqs, dim=0), atol=1e-5)
            assert torch.allclose(fkv, torch.cat(rkvs, dim=0), atol=1e-5)
            assert torch.allclose(fm, torch.cat(rms, dim=0), atol=1e-5)

        # 3) Necto (1v1, 2v2, 3v3)
        if (tp / "necto" / "necto-model.pt").is_file():
            nc_bot = NectoBot(tp / "necto" / "necto-model.pt", device="cpu")
            fq, fkv, fm = build_necto_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
            rqs, rkvs, rms = [], [], []
            for a, lp in zip(a_idx.tolist(), p_idx.tolist()):
                pa = np.asarray(sts[a]["cars"][lp]["last_controls"], dtype=np.float32)
                q, kv, m = nc_bot.build_obs(sts[a], lp, prev_action=pa)
                rqs.append(q); rkvs.append(kv); rms.append(m)
            assert torch.allclose(fq, torch.cat(rqs, dim=0), atol=1e-5)
            assert torch.allclose(fkv, torch.cat(rkvs, dim=0), atol=1e-5)
            assert torch.allclose(fm, torch.cat(rms, dim=0), atol=1e-5)

        if ts == 1:
            # 4) London (1v1)
            if (tp / "redd" / "policy.lt").is_file():
                l_bot = LondonBot(tp / "redd", device="cpu")
                f_obs = build_london_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
                r_obs = torch.from_numpy(np.stack([
                    l_bot.build_obs_109(sts[a], lp, prev_action=np.asarray(sts[a]["cars"][lp]["last_controls"], dtype=np.float32))
                    for a, lp in zip(a_idx.tolist(), p_idx.tolist())
                ], axis=0))
                assert torch.allclose(f_obs, r_obs, atol=1e-5)

            # 5) Element (1v1)
            if (tp / "element" / "model.p").is_file():
                e_bot = ElementBot(tp / "element" / "model.p", device="cpu")
                f_obs = build_element_obs_batch(ball, cars, pads_cmn, a_idx, p_idx)
                r_obs = torch.from_numpy(np.stack([
                    e_bot.build_obs_107(sts[a], lp, prev_action=np.asarray(sts[a]["cars"][lp]["last_controls"], dtype=np.float32))
                    for a, lp in zip(a_idx.tolist(), p_idx.tolist())
                ], axis=0))
                assert torch.allclose(f_obs, r_obs, atol=1e-5)


def test_anchor_kl_reverse_and_forward():
    """Verify Stage 3 Reverse-KL anchor is 0 when identical and >0 when shifted."""
    z_a = torch.randn(6, 29)
    z_s = z_a.clone().requires_grad_(True)
    active = torch.ones(6, 8)
    kl_same = compute_anchor_kl_per_sample(z_s, z_a, is_factored=True, active_mask8=active, direction="reverse")
    assert torch.allclose(kl_same, torch.zeros(6), atol=1e-5)

    torch.manual_seed(7)
    z_s2 = (z_a + torch.randn_like(z_a) * 1.5).detach().requires_grad_(True)
    kl_diff = compute_anchor_kl_per_sample(z_s2, z_a, is_factored=True, active_mask8=active, direction="reverse")
    assert (kl_diff > 0.01).all()
    kl_diff.mean().backward()
    assert z_s2.grad is not None and torch.isfinite(z_s2.grad).all()


def test_fp32_defaults_gate_entropy_and_last_controls_dropout(tmp_path: Path):
    """Regression checks for fp32 defaults, Chronos-safe gate entropy threshold, and last_controls dropout."""
    from rl.distill.dagger_runner import DaggerConfig, train_dagger_actor_round
    from rl.distill.kl_polish import KLPolishConfig

    # 1) Pure fp32 defaults across all 3 stages
    dcfg = DaggerConfig(teacher="chronos", out_dir=str(tmp_path))
    scfg = SearchConfig(teacher="chronos", init_bundle="", out_dir=str(tmp_path))
    kcfg = KLPolishConfig(teacher="chronos", init_bundle="", out_dir=str(tmp_path))
    assert dcfg.use_bf16 is False
    assert scfg.use_bf16 is False
    assert kcfg.use_bf16 is False
    assert dcfg.reverse_kl_weight == 0.0
    assert dcfg.last_controls_dropout_prob == pytest.approx(0.25)
    assert scfg.gate_entropy_thresh >= 2.5

    # 2) Routine Chronos entropy (2.4 nats) in midfield does NOT false-trigger frame gate
    ent = torch.zeros(2, ENTITY_COUNT, ENTITY_DIM)
    em = torch.ones(2, ENTITY_COUNT, dtype=torch.uint8)
    ent[:, 0, 0:3] = torch.tensor([0.5, -0.5, 0.05])
    ent[:, 1, 0:3] = torch.tensor([-0.5, 0.5, 0.05])
    dv = torch.tensor([0.01, 0.01])
    h = torch.tensor([2.4, 3.1])
    trig, _ = compute_frame_gate_mask_and_scores(ent, em, dv, h, scfg)
    assert trig.tolist() == [False, True]

    # 3) External teachers never carry a CUDA bf16 autocast toggle
    if (REPO_ROOT / "third_party_bots" / "chronos" / "policy.lt").is_file():
        tch = DistillTeacher("chronos", device="cpu", repo_root=REPO_ROOT)
        assert not hasattr(tch, "_use_bf16")

    # 4) Stage 1 actor training with last_controls_dropout_prob=1.0 & equivariant_x_mirror=True
    n = 32
    shard_ent = torch.randn(n, ENTITY_COUNT, ENTITY_DIM, dtype=torch.float32)
    shard_ent[:, 7, 18:26] = 1.0  # Non-zero last_controls
    shard_em = torch.ones(n, ENTITY_COUNT, dtype=torch.uint8)
    shard_am = torch.ones(n, NUM_ACTIONS, dtype=torch.uint8)
    shard_tp = torch.zeros(n, 29, dtype=torch.float32)
    for k in range(8):
        s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        shard_tp[:, s] = 1.0
    shard_path = tmp_path / "lc_shard.pt"
    torch.save(
        {
            "entities": shard_ent.to(torch.bfloat16),
            "entity_mask": shard_em,
            "action_mask": shard_am,
            "target_probs": shard_tp.to(torch.bfloat16),
            "goal_return": torch.zeros(n),
            "has_goal": torch.zeros(n, dtype=torch.uint8),
        },
        shard_path,
    )
    mcfg = ModelConfig(
        d_model=64, n_heads=4, n_layers=1, ffn_dim=128, action_space="factored8", equivariant_x_mirror=True
    )
    stu = ActorCriticEntityTx(mcfg)
    cfg_drop = DaggerConfig(
        teacher="chronos",
        out_dir=str(tmp_path),
        epochs=1,
        batch_size=16,
        last_controls_dropout_prob=1.0,
        reverse_kl_weight=0.0,
        device="cpu",
    )
    val_pack = {
        "1v1": {
            "entities": shard_ent.to(torch.bfloat16),
            "entity_mask": shard_em,
            "action_mask": shard_am,
            "target_probs": shard_tp.to(torch.bfloat16),
        }
    }
    res = train_dagger_actor_round(
        stu,
        [str(shard_path)],
        val_pack,
        out_bundle=tmp_path / "lc_bundle",
        run_name="test-lc-drop",
        round_idx=0,
        cfg=cfg_drop,
        lr=1e-3,
        device=torch.device("cpu"),
    )
    assert res["train_loss"] >= 0.0
    assert (tmp_path / "lc_bundle").is_dir()
    # Val tensor must remain unmutated
    assert torch.all(val_pack["1v1"]["entities"][:, 7, 18:26].float() == 1.0)


@pytest.mark.skipif(
    not (REPO_ROOT / "third_party_bots" / "redd" / "policy.lt").is_file(),
    reason="London teacher weights not present",
)
def test_end_to_end_3stage_convert_to_zoo_smoke_london(tmp_path: Path):
    """Run full Stages 1 -> 2 -> 3 -> Acceptance Gates -> Zoo Bundle smoke test on London (90-action teacher)."""
    out_dir = tmp_path / "distill_london_smoke"
    zoo_out = tmp_path / "zoo_seeds" / "distill_london"
    report = convert_main(
        [
            "--teacher", "london",
            "--out-dir", str(out_dir),
            "--zoo-out", str(zoo_out),
            "--stages", "1,2,3",
            "--device", "cpu",
            "--sim-threads", "2",
            "--force-export",
            "--smoke",
        ]
    )
    assert "stage1" in report["stages"]
    assert "stage2" in report["stages"]
    assert "stage3" in report["stages"]
    assert "acceptance_gates" in report
    assert report["acceptance_gates"]["gate3_zoo_throughput"]["passed"] is True
    assert Path(report["exported_zoo_bundle"]).is_dir()

    # Verify exported bundle loads cleanly into EntityTx & PolicyZoo
    model, meta, _ = load_checkpoint_bundle(zoo_out, device="cpu", load_train_state=False)
    assert model.is_factored is True
    assert meta.action_schema == "Factored8-35555222"

    zoo = PolicyZoo(tmp_path / "test_zoo")
    entry = zoo.register_bundle(zoo_out, kind="seed")
    assert entry.supported_modes == [1]


@pytest.mark.skipif(
    not (REPO_ROOT / "third_party_bots" / "element" / "model.p").is_file(),
    reason="Element teacher weights not present",
)
def test_end_to_end_stage1_and_stage3_smoke_element(tmp_path: Path):
    """Verify fast Stage 1 -> Stage 3 path on a factored external teacher (Element)."""
    out_dir = tmp_path / "distill_element_smoke"
    report = convert_main(
        [
            "--teacher", "element",
            "--out-dir", str(out_dir),
            "--stages", "1,3",
            "--device", "cpu",
            "--sim-threads", "2",
            "--skip-gates",
            "--smoke",
        ]
    )
    assert "stage1" in report["stages"]
    assert "stage2" not in report["stages"]
    assert "stage3" in report["stages"]
    assert Path(report["final_candidate_bundle"]).is_dir()
