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
    fixed_temperature_target,
    fixed_temperature_target_factored,
    gumbel_sigma,
    hl_gauss_loss,
    hl_gauss_targets,
    solve_entropy_capped_temperature,
    solve_entropy_capped_temperature_factored,
    sync_hl_gauss_to_student_critic,
)
from rl.distill.search_labeler import (
    GumbelMuZeroSearcher,
    SearchConfig,
    SequentialHalvingSearcher,
    compute_frame_gate_mask_and_scores,
    propose_gumbel_candidates,
)
from rl.distill.teachers import (
    DEFAULT_TEACHER_TEMP,
    DistillTeacher,
    M_90_TO_29,
    _embed_3_to_5,
    _probs29_to_pseudo_logits29,
    factored29_logits_to_action90_logits,
)
from rl.models import (
    ActorCriticEntityTx,
    FACTORED_OFFSETS,
    evaluate_factored_actions,
    factored_active_axis_mask,
)
from rl.models.heads import NEG_INF_MASK_VALUE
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


def test_gumbel_muzero_exact_math_and_theorem1():
    """Verify exact Danihelka et al. (ICLR 2022) Gumbel MuZero Completed-Q math and Theorem 1."""
    # 1) Linear monotonic sigma(q) = (c_visit + max_visit) * c_scale * q (Eq. 8)
    q_t = torch.tensor([[-0.5, 0.0, 0.75], [0.25, -0.25, 1.0]], dtype=torch.float32)
    s_scalar = gumbel_sigma(q_t, 10.0, c_visit=50.0, c_scale=0.5)
    assert torch.allclose(s_scalar, 30.0 * q_t, atol=1e-6)
    mv_1d = torch.tensor([10.0, 20.0], dtype=torch.float32)
    s_1d = gumbel_sigma(q_t, mv_1d, c_visit=50.0, c_scale=1.0)
    expected_1d = torch.tensor([[60.0], [70.0]]) * q_t
    assert torch.allclose(s_1d, expected_1d, atol=1e-6)
    assert torch.allclose(gumbel_sigma(q_t, mv_1d.unsqueeze(-1), c_visit=50.0, c_scale=1.0), expected_1d, atol=1e-6)

    # 2) Exact prior-weighted v_mix (Eq. 33) differs from unweighted mean when priors differ
    prior_logits = torch.tensor([[2.0, 0.0, -2.0, -2.0]], dtype=torch.float32)
    legal = torch.tensor([[True, True, True, False]])
    visits = torch.tensor([[3.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    q_vals = torch.tensor([[0.8, -0.8, float("nan"), float("inf")]], dtype=torch.float32)  # NaN/Inf in unvisited!
    root_v = torch.tensor([0.2], dtype=torch.float32)

    pi_t, stats = build_completed_q_target(
        prior_logits, legal, visits, q_vals, root_v, c_visit=50.0, c_scale=1.0
    )
    assert torch.isfinite(pi_t).all()
    assert pi_t[0, 3].item() == 0.0
    assert pi_t.sum().item() == pytest.approx(1.0, abs=1e-6)

    # Hand-compute exact Eq. 33 v_mix
    prior_p = F.softmax(prior_logits.masked_fill(~legal, NEG_INF_MASK_VALUE), dim=-1)
    p0, p1 = prior_p[0, 0].item(), prior_p[0, 1].item()
    weighted_q = (p0 * 0.8 + p1 * (-0.8)) / (p0 + p1)
    expected_vmix = (0.2 + 4.0 * weighted_q) / 5.0
    assert stats["v_mix_mean"] == pytest.approx(expected_vmix, abs=1e-5)
    assert stats["v_mix_mean"] > 0.4  # Strongly above unweighted mean (~0.04) due to prior weighting!
    assert stats["expected_q_gain"] == pytest.approx(stats["mean_q_gain"], abs=1e-9)
    assert stats["expected_q_gain"] > 0.0

    # 3) Zero unsearched-action boost on winning (+0.9) and losing (-0.9) equal-value states
    for const_v in (0.9, 0.0, -0.9):
        z_eq = torch.tensor([[1.5, 0.8, -0.2, -1.0, 0.0]], dtype=torch.float32)
        leg_eq = torch.tensor([[True, True, True, True, False]])
        vis_eq = torch.tensor([[4.0, 2.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        q_eq = torch.full((1, 5), const_v, dtype=torch.float32)
        rv_eq = torch.tensor([const_v], dtype=torch.float32)
        pi_eq, st_eq = build_completed_q_target(z_eq, leg_eq, vis_eq, q_eq, rv_eq)
        p_prior_eq = F.softmax(z_eq.masked_fill(~leg_eq, NEG_INF_MASK_VALUE), dim=-1)
        assert torch.allclose(pi_eq, p_prior_eq, atol=1e-6)
        assert st_eq["override_rate"] == pytest.approx(0.0)
        assert abs(st_eq["expected_q_gain"]) < 1e-6

    # 4) Clear physics win on runner-up overrides prior argmax
    z_ov = torch.zeros(2, 90)
    z_ov[:, 5] = 1.6
    z_ov[:, 12] = 0.8
    leg_ov = torch.ones(2, 90, dtype=torch.bool)
    leg_ov[:, 75:] = False
    vis_ov = torch.zeros(2, 90)
    vis_ov[:, 5] = 4.0
    vis_ov[:, 12] = 4.0
    q_ov = torch.zeros(2, 90)
    q_ov[0, 5] = 0.20
    q_ov[0, 12] = 0.20  # Tied -> stays at prior argmax 5
    q_ov[1, 5] = 0.10
    q_ov[1, 12] = 0.60  # Clear win -> overrides to 12
    rv_ov = torch.tensor([0.20, 0.10])
    pi_ov, st_ov = build_completed_q_target(z_ov, leg_ov, vis_ov, q_ov, rv_ov)
    assert (pi_ov[:, 75:] == 0.0).all()
    assert int(pi_ov[0].argmax().item()) == 5
    assert int(pi_ov[1].argmax().item()) == 12
    assert st_ov["override_rate"] == pytest.approx(0.5)
    assert st_ov["expected_q_gain"] > 0.15

    # 5) Theorem 1 strict monotonic policy improvement across 200 random + edge-case rows
    torch.manual_seed(1234)
    n_rows, n_act = 200, 90
    z_rand = torch.randn(n_rows, n_act) * 2.0
    leg_rand = torch.rand(n_rows, n_act) > 0.2
    leg_rand[:, 0] = True  # At least 1 legal action per row
    vis_rand = torch.where(
        (torch.rand(n_rows, n_act) < 0.25) & leg_rand,
        torch.randint(1, 15, (n_rows, n_act)).float(),
        torch.zeros(n_rows, n_act),
    )
    # Include edge cases: zero visits, single visited action, extreme logits
    vis_rand[0].zero_()
    vis_rand[1].zero_()
    vis_rand[1, 0] = 5.0
    z_rand[2, 0] = 30.0
    q_rand = (torch.rand(n_rows, n_act) * 2.0 - 1.0)
    rv_rand = (torch.rand(n_rows) * 2.0 - 1.0)

    for rescale in (False, True):
        pi_r, st_r = build_completed_q_target(
            z_rand, leg_rand, vis_rand, q_rand, rv_rand, rescale_values=rescale
        )
        assert torch.isfinite(pi_r).all()
        assert torch.allclose(pi_r.sum(dim=-1), torch.ones(n_rows), atol=1e-5)
        assert torch.all(pi_r[~leg_rand] == 0.0)
        # Recompute per-row E_{pi'}[completedQ] - E_{pi}[completedQ] >= 0
        p_prior = F.softmax(z_rand.masked_fill(~leg_rand, NEG_INF_MASK_VALUE), dim=-1)
        visited = (vis_rand > 0.0) & leg_rand
        sum_n = vis_rand.sum(dim=-1)
        pi_vis = torch.where(visited, p_prior, torch.zeros_like(p_prior)).sum(dim=-1)
        wq = torch.where(visited, p_prior * q_rand, torch.zeros_like(q_rand)).sum(dim=-1) / pi_vis.clamp_min(1e-8)
        unw = torch.where(visited, q_rand, torch.zeros_like(q_rand)).sum(dim=-1) / visited.float().sum(dim=-1).clamp_min(1.0)
        wq = torch.where(pi_vis > 1e-8, wq, torch.where(sum_n > 0.0, unw, rv_rand))
        vmix = (rv_rand + sum_n * wq) / (1.0 + sum_n)
        comp_q = torch.where(visited, q_rand, vmix.unsqueeze(-1))
        per_row_gain = torch.where(leg_rand, (pi_r - p_prior) * comp_q, torch.zeros_like(comp_q)).sum(dim=-1)
        assert torch.all(per_row_gain >= -1e-5), f"Theorem 1 violated! min gain={per_row_gain.min().item()}"
        assert st_r["expected_q_gain"] == pytest.approx(per_row_gain.mean().item(), abs=1e-5)
        assert st_r["expected_q_gain"] > 0.0

    # 6) factored29_logits_to_action90_logits exact joint log-likelihood parity
    from rl.distill.teachers import BINS_90_TO_8
    z29 = torch.randn(4, 29)
    am90 = torch.ones(4, 90, dtype=torch.uint8)
    am90[:, 70:] = 0
    act8 = torch.tensor(
        [[1, 1, 0, 0, 0, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 0, 0, 0, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]],
        dtype=torch.float32,
    )
    z90_fast = factored29_logits_to_action90_logits(z29, am90, active_mask8=act8)
    ref_z90 = torch.zeros(4, 90)
    for k in range(8):
        s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        lp_k = F.log_softmax(z29[:, s:e], dim=-1)
        ref_z90 = ref_z90 + act8[:, k : k + 1] * lp_k[:, BINS_90_TO_8[:, k]]
    ref_z90 = ref_z90.masked_fill(am90 == 0, NEG_INF_MASK_VALUE)
    assert torch.allclose(z90_fast, ref_z90, atol=1e-5)
    assert torch.all(z90_fast[:, 70:] <= -1e8)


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
    """Verify textbook Gumbel-Top-k without replacement (default) and optional force_argmax, plus frame gate."""
    torch.manual_seed(42)
    z = torch.randn(4, 90)
    legal = torch.ones(4, 90, dtype=torch.bool)
    legal[:, 50:] = False
    z[0, 17] = 10.0

    # Default force_argmax=False: exact Gumbel-Top-k without replacement matching topk(log_p + g)
    gen = torch.Generator().manual_seed(123)
    cands, g_noise = propose_gumbel_candidates(
        z, legal, num_candidates=32, return_gumbel=True, generator=gen
    )
    assert cands.shape == (4, 32)
    assert g_noise.shape == (4, 90)
    log_p = F.log_softmax(z.masked_fill(~legal, NEG_INF_MASK_VALUE), dim=-1)
    expected_top = torch.topk((log_p + g_noise).masked_fill(~legal, -1e9), k=32, dim=-1).indices
    assert torch.equal(cands, expected_top)
    assert 17 in cands[0].tolist()
    for b in range(4):
        row = cands[b].tolist()
        assert len(set(row)) == 32
        assert all(0 <= a < 50 for a in row)

    # Optional force_argmax=True pins argmax at slot 0 with distinct legal actions
    cands_pinned = propose_gumbel_candidates(z, legal, num_candidates=32, force_argmax=True)
    assert int(cands_pinned[0, 0].item()) == 17
    assert len(set(cands_pinned[0].tolist())) == 32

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
        num_simulations=8,
        num_candidates=4,
        edge_steps=1,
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
    snap = searcher.sim_grp.capture_snapshot(0)
    searcher.sim_grp.restore_snapshots([snap, snap, snap, snap])

    ego_lps = np.zeros(4, dtype=np.int64)
    opp_pert = np.ones(4, dtype=bool)
    root_ids = np.zeros(4, dtype=np.int64)
    root_opp_m = np.zeros(1, dtype=np.int64)
    depths = np.zeros(4, dtype=np.int64)
    crn_cache: dict = {}

    ctrls = searcher._rollout_step_controls(
        searcher.sim_grp,
        searcher.sim_buf,
        4,
        ego_lps,
        opp_pert,
        root_ids,
        root_opp_m,
        depths=depths,
        crn_cache=crn_cache,
    )
    for a in range(1, 4):
        assert np.array_equal(ctrls[1], ctrls[a * 2 + 1])

    # Verify both opponent AND stochastic ego continuation controls are CRN-locked across all 4 arenas
    # AND across separate waves sharing crn_cache for the same (root_id, depth)
    for opp_pol in ("student", "teacher", "zoo_mix"):
        cfg_p = SearchConfig(
            teacher=str(bundle),
            init_bundle=str(bundle),
            out_dir=str(tmp_path),
            num_simulations=8,
            num_candidates=4,
            edge_steps=1,
            search_batch_roots=1,
            opp_perturb_frac=1.0,
            opp_perturb_temp=1.0,
            ego_rollout_policy="student",
            opp_rollout_policy=opp_pol,
            ego_rollout_temp=0.7,
            sim_threads=1,
            device="cpu",
        )
        sr = GumbelMuZeroSearcher(
            team_size=1,
            student=student,
            critic=student,
            teacher=teacher,
            cfg=cfg_p,
            device=torch.device("cpu"),
        )
        sr.sim_grp.restore_snapshots([snap, snap, snap, snap])
        root_opp_pert, root_opp_m = sr._draw_root_opp_schedule(num_roots=1)
        wave_cache: dict = {}
        ctrls_p = sr._rollout_step_controls(
            sr.sim_grp,
            sr.sim_buf,
            4,
            ego_lps,
            np.repeat(root_opp_pert, 4),
            root_ids,
            root_opp_m,
            depths=depths,
            crn_cache=wave_cache,
        )
        ctrls_p2 = sr._rollout_step_controls(
            sr.sim_grp,
            sr.sim_buf,
            4,
            ego_lps,
            np.repeat(root_opp_pert, 4),
            root_ids,
            root_opp_m,
            depths=depths,
            crn_cache=wave_cache,
        )
        assert np.array_equal(ctrls_p, ctrls_p2)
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
    assert dcfg.last_controls_dropout_prob == 0.0
    assert dcfg.preserve_optimizer is True
    assert dcfg.epochs == 10
    assert dcfg.subgame_seconds == pytest.approx(15.0)
    assert dcfg.teacher_temp is None
    assert scfg.teacher_temp is None
    assert DEFAULT_TEACHER_TEMP["chronos"] == pytest.approx(0.15)
    assert DEFAULT_TEACHER_TEMP["london"] == pytest.approx(1.0)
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

    # Verify Stage 1 unbiased critic invariants
    s1_cm = report["stages"]["stage1"]["critic_metrics"]
    assert s1_cm["retained_fraction"] == pytest.approx(1.0)
    assert "val_bellman_mse" in s1_cm and "val_explained_var" in s1_cm

    # Verify Stage 2 multi-step Gumbel MuZero invariants
    s2_m = report["stages"]["stage2"]["mode_search_logs"]["1v1"]
    assert s2_m["searched_roots"] >= 1
    assert s2_m["max_tree_depth"] >= 2
    assert s2_m["expected_q_gain"] >= -1e-6

    # Verify Stage 3 critic warmup, explained_variance, and LR annealing invariants
    s3_hist = report["stages"]["stage3"]["history"]
    assert len(s3_hist) >= 2
    assert any(h["actor_frozen"] is True for h in s3_hist)
    assert any(h["actor_frozen"] is False for h in s3_hist)
    assert all("explained_variance" in h for h in s3_hist)
    assert s3_hist[-1]["actor_lr"] < s3_hist[0]["actor_lr"]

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
def test_end_to_end_3stage_convert_to_zoo_smoke_element(tmp_path: Path):
    """Run full 3-stage convert_to_zoo.py --smoke on factored external teacher (Element)."""
    out_dir = tmp_path / "distill_element_smoke"
    report = convert_main(
        [
            "--teacher", "element",
            "--out-dir", str(out_dir),
            "--stages", "1,2,3",
            "--device", "cpu",
            "--sim-threads", "2",
            "--skip-gates",
            "--smoke",
        ]
    )
    assert "stage1" in report["stages"]
    assert "stage2" in report["stages"]
    assert "stage3" in report["stages"]
    assert report["stages"]["stage1"]["critic_metrics"]["retained_fraction"] == pytest.approx(1.0)
    s2_m = report["stages"]["stage2"]["mode_search_logs"]["1v1"]
    assert s2_m["searched_roots"] >= 1
    assert s2_m["max_tree_depth"] >= 2
    assert s2_m["expected_q_gain"] >= -1e-6
    s3_hist = report["stages"]["stage3"]["history"]
    assert any(h["actor_frozen"] is True for h in s3_hist)
    assert any(h["actor_frozen"] is False for h in s3_hist)
    assert all("explained_variance" in h for h in s3_hist)
    assert Path(report["final_candidate_bundle"]).is_dir()


def test_fixed_temperature_target_confidence_monotonicity_and_parity():
    """Verify fixed_temperature_target is strictly confidence-monotonic and matches SoftKL parity."""
    # Construct 4 states with strictly increasing top-2 margin delta12 on identical legal mask
    margins = [0.05, 0.15, 0.45, 0.90]
    z = torch.full((len(margins), 90), -2.0, dtype=torch.float32)
    for i, d12 in enumerate(margins):
        z[i, 0] = 1.0 + d12
        z[i, 1] = 1.0
    legal = torch.ones((len(margins), 90), dtype=torch.bool)
    legal[:, 70:] = False

    temp = 0.15
    probs, temps, ent_b, ent_a = fixed_temperature_target(z, legal, temperature=temp)
    assert torch.allclose(temps, torch.full_like(temps, temp))
    assert torch.allclose(probs.sum(dim=-1), torch.ones(len(margins)), atol=1e-6)
    assert torch.all(probs[:, 70:] == 0.0)
    assert torch.all(ent_a <= ent_b + 1e-5)

    # Exact Bayes odds ratio: p_(1) / p_(2) == exp(delta12 / T)
    odds = probs[:, 0] / probs[:, 1]
    expected_odds = torch.exp(torch.tensor(margins) / temp)
    assert torch.allclose(odds, expected_odds, rtol=1e-5, atol=1e-5)

    # Strict confidence monotonicity: larger margin -> strictly larger p_(1) and strictly lower entropy
    assert torch.all(probs[1:, 0] > probs[:-1, 0])
    assert torch.all(ent_a[1:] < ent_a[:-1])

    # Exact marginal projection parity with dagger_softkl_suite.py: softmax(z / T) @ M_90_TO_29
    z_masked = z.masked_fill(~legal, -1e9)
    ref_p29 = F.softmax(z_masked / temp, dim=-1) @ M_90_TO_29
    got_p29 = probs @ M_90_TO_29
    assert torch.allclose(got_p29, ref_p29, atol=1e-6)

    # Factored fixed-temperature target: exact per-axis simplex and monotonicity
    zf = torch.randn(8, 29, dtype=torch.float32)
    active = torch.ones(8, 8, dtype=torch.float32)
    active[:, 2:5] = 0.0  # ground state: pitch/yaw/roll inactive
    pf, tf, hbf, haf = fixed_temperature_target_factored(zf, active, temperature=0.25)
    assert torch.allclose(tf, torch.full_like(tf, 0.25))
    for k in range(8):
        s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        assert torch.allclose(pf[:, s:e].sum(dim=-1), torch.ones(8), atol=1e-6)
    assert torch.all(haf <= hbf + 1e-5)


def test_stratified_stoch_arenas_invariants():
    """Verify stochastic arenas are stratified proportionally across vs-teacher and vs-student strata."""
    from rl.distill.dagger_runner import compute_stratified_stoch_arenas

    for num_arenas, n_vs_t, stoch_frac in [
        (128, 64, 0.25),
        (64, 32, 0.25),
        (16, 8, 0.25),
        (128, 0, 0.25),
        (128, 128, 0.25),
        (128, 64, 0.0),
    ]:
        stoch = compute_stratified_stoch_arenas(num_arenas, n_vs_t, stoch_frac)
        n_vs_s = num_arenas - n_vs_t
        t_hits = sum(1 for a in stoch if a < n_vs_t)
        s_hits = sum(1 for a in stoch if a >= n_vs_t)
        assert t_hits == int(round(n_vs_t * stoch_frac))
        assert s_hits == int(round(n_vs_s * stoch_frac))

        # Verify recorded player-slot stochastic fraction across 1v1, 2v2, 3v3
        for team_size in (1, 2, 3):
            total_rec_slots = n_vs_t * team_size + n_vs_s * (2 * team_size)
            stoch_rec_slots = t_hits * team_size + s_hits * (2 * team_size)
            if total_rec_slots > 0:
                assert stoch_rec_slots / total_rec_slots == pytest.approx(stoch_frac, abs=1e-9)


def test_completed_q_and_gumbel_with_fixed_teacher_temp():
    """Verify Stage 2 Gumbel proposal with teacher_temp and exact Gumbel MuZero Completed-Q."""
    z = torch.zeros(3, 90, dtype=torch.float32)
    z[:, 5] = 2.5
    z[:, 12] = 2.25  # Realistic Chronos margin delta12=0.25 -> prior log-odds = 0.25/0.15 = 1.67
    legal = torch.ones(3, 90, dtype=torch.bool)
    legal[:, 80:] = False

    cands = propose_gumbel_candidates(z, legal, num_candidates=16, teacher_temp=0.15, force_argmax=True)
    assert cands.shape == (3, 16)
    assert torch.all(cands[:, 0] == 5)
    assert torch.all(cands < 80)

    # Tempered prior logits passed into exact Danihelka Completed-Q
    z_temp = (z / 0.15).masked_fill(~legal, NEG_INF_MASK_VALUE)
    visits = torch.zeros(3, 90, dtype=torch.float32)
    visits[:, 5] = 4.0
    visits[:, 12] = 4.0
    visits[:, 0] = 2.0
    q_vals = torch.zeros(3, 90, dtype=torch.float32)
    # Row 0: tiny Q diff -> prior margin (1.67) dominates sigma -> keeps action 5
    q_vals[0, 5], q_vals[0, 12], q_vals[0, 0] = 0.50, 0.505, 0.10
    # Row 1: large Q gain (+0.40) -> sigma easily overcomes prior margin -> overrides to 12
    q_vals[1, 5], q_vals[1, 12], q_vals[1, 0] = 0.50, 0.90, 0.10
    # Row 2: tiny Q diff -> keeps action 5
    q_vals[2, 5], q_vals[2, 12], q_vals[2, 0] = 0.50, 0.501, 0.10
    root_v = torch.tensor([0.50, 0.50, 0.50])

    pi, stats = build_completed_q_target(
        z_temp,
        legal,
        visits,
        q_vals,
        root_v,
        c_visit=50.0,
        c_scale=1.0,
    )
    assert torch.allclose(pi.sum(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.all(pi[:, 80:] == 0.0)
    assert int(pi[0].argmax().item()) == 5
    assert int(pi[1].argmax().item()) == 12
    assert int(pi[2].argmax().item()) == 5
    assert stats["override_rate"] == pytest.approx(1.0 / 3.0, abs=1e-3)
    assert stats["expected_q_gain"] >= 0.0


def test_persistent_adamw_optimizer_and_warmup_cosine_schedule(tmp_path: Path):
    """Verify AdamW moments persist across DAgger rounds and LR warmup+cosine schedule is continuous."""
    from rl.distill.dagger_runner import DaggerConfig, _compute_round_lr, train_dagger_actor_round

    # 1) LR schedule continuity & bounds
    peak = 4.8e-4
    lr_start = _compute_round_lr(0, 200, peak, warmup_steps=50)
    lr_peak = _compute_round_lr(50, 200, peak, warmup_steps=50)
    lr_end = _compute_round_lr(200, 200, peak, warmup_steps=50)
    assert lr_start == pytest.approx(peak * 0.08, rel=1e-6)
    assert lr_peak == pytest.approx(peak, rel=1e-6)
    assert lr_end == pytest.approx(peak * 0.06, rel=1e-6)
    # Monotonic increase during warmup, monotonic decrease during cosine decay
    warm_lrs = [_compute_round_lr(s, 200, peak, warmup_steps=50) for s in range(51)]
    decay_lrs = [_compute_round_lr(s, 200, peak, warmup_steps=50) for s in range(50, 201)]
    assert all(b > a for a, b in zip(warm_lrs, warm_lrs[1:]))
    assert all(b <= a + 1e-12 for a, b in zip(decay_lrs, decay_lrs[1:]))

    # 2) Two consecutive DAgger rounds sharing one AdamW optimizer
    n = 64
    shard_ent = torch.randn(n, ENTITY_COUNT, ENTITY_DIM, dtype=torch.float32)
    shard_em = torch.ones(n, ENTITY_COUNT, dtype=torch.uint8)
    shard_am = torch.ones(n, NUM_ACTIONS, dtype=torch.uint8)
    shard_tp = torch.zeros(n, 29, dtype=torch.float32)
    for k in range(8):
        s, _ = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        shard_tp[:, s] = 1.0
    shard_path = tmp_path / "opt_shard.pt"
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
    mcfg = ModelConfig(d_model=64, n_heads=4, n_layers=1, ffn_dim=128, action_space="factored8")
    stu = ActorCriticEntityTx(mcfg)
    actor_params = list(stu.actor_trunk.parameters()) + list(stu.actor_head.parameters())
    opt = torch.optim.AdamW(actor_params, lr=6e-4, weight_decay=1e-4)
    val_pack = {
        "1v1": {
            "entities": shard_ent.to(torch.bfloat16),
            "entity_mask": shard_em,
            "action_mask": shard_am,
            "target_probs": shard_tp.to(torch.bfloat16),
        }
    }
    cfg = DaggerConfig(
        teacher="chronos",
        out_dir=str(tmp_path),
        epochs=2,
        batch_size=16,
        device="cpu",
    )

    res0 = train_dagger_actor_round(
        stu,
        [str(shard_path)],
        val_pack,
        out_bundle=tmp_path / "b0",
        run_name="opt-r0",
        round_idx=0,
        cfg=cfg,
        lr=6e-4,
        device=torch.device("cpu"),
        optimizer=opt,
        warmup_steps=0,
    )
    steps_after_r0 = [int(opt.state[p]["step"].item()) for p in actor_params if p in opt.state]
    assert len(steps_after_r0) == len(actor_params)
    assert all(s == 8 for s in steps_after_r0)  # 2 epochs * (64 / 16) = 8 steps

    res1 = train_dagger_actor_round(
        stu,
        [str(shard_path)],
        val_pack,
        out_bundle=tmp_path / "b1",
        run_name="opt-r1",
        round_idx=1,
        cfg=cfg,
        lr=4.8e-4,
        device=torch.device("cpu"),
        optimizer=opt,
        warmup_steps=2,
    )
    steps_after_r1 = [int(opt.state[p]["step"].item()) for p in actor_params if p in opt.state]
    assert all(s == 16 for s in steps_after_r1)
    assert all(torch.isfinite(opt.state[p]["exp_avg_sq"]).all() for p in actor_params)
    assert res0["train_loss"] >= 0.0 and res1["train_loss"] >= 0.0


@pytest.mark.skipif(
    not (REPO_ROOT / "third_party_bots" / "chronos" / "policy.lt").is_file(),
    reason="Chronos teacher weights not present",
)
def test_chronos_fixed_temp_matches_softkl_suite():
    """Verify Chronos DistillTeacher with default_teacher_temp=0.15 matches SoftKL T=0.15 bit-for-bit."""
    tch = DistillTeacher("chronos", device="cpu", repo_root=REPO_ROOT)
    assert tch.default_teacher_temp == pytest.approx(0.15)
    grp, buf = make_sim_group(
        num_arenas=2,
        team_size=1,
        base_seed=12345,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        collision_meshes_dir=REPO_ROOT / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    grp.reset_all()
    states = [grp.get_arena_state(a) for a in range(2) for _ in range(2)]
    lps = [0, 1, 0, 1]
    out = tch.denoised_targets(
        entities=buf.entities,
        entity_mask=buf.entity_mask,
        action_mask=buf.action_mask,
        arena_states=states,
        player_indices=lps,
        target_action_space="factored8",
        teacher_temp=tch.default_teacher_temp,
        return_logits90=True,
    )
    assert out.logits90 is not None
    assert torch.allclose(out.temps, torch.full_like(out.temps, 0.15))
    ref_p90 = F.softmax(out.logits90 / 0.15, dim=-1)
    ref_p29 = ref_p90 @ M_90_TO_29
    assert torch.allclose(out.target_probs, ref_p29, atol=1e-6)


def test_stage2_anti_forgetting_anchor_and_tightened_gate(tmp_path: Path):
    """Verify Stage 2 tightened 1v1 gate defaults, capped prox score, trigger components, and anchor-KL logging."""
    from rl.distill.search_labeler import run_stage2_search_distill
    from rl.zoo.bundle import save_checkpoint_bundle

    scfg = SearchConfig(teacher="chronos", init_bundle="", out_dir=str(tmp_path))
    assert scfg.epochs == 2
    assert scfg.lr == pytest.approx(1e-4)
    assert scfg.search_loss_weight == pytest.approx(0.15)
    assert scfg.anchor_kl_weight == pytest.approx(0.25)
    assert scfg.anchor_kl_direction == "forward"
    assert scfg.gate_dv_thresh == pytest.approx(0.15)
    assert scfg.gate_ball_prox_uu == pytest.approx(500.0)
    assert scfg.gate_5050_ego_uu == pytest.approx(850.0)

    # Mid-distance possession (ego 700 uu from ball, opp 2000 uu away, dV=0.10, H=2.4) should NOT trigger
    ent = torch.zeros(3, ENTITY_COUNT, ENTITY_DIM)
    em = torch.ones(3, ENTITY_COUNT, dtype=torch.uint8)
    em[:, 2:4] = 0  # 1v1: no teammates
    em[:, 5:7] = 0  # 1v1: only opponent slot 4 is valid
    scale = torch.tensor([4096.0, 5120.0, 2044.0])
    # Row 0: routine 700uu possession -> False
    ent[0, 0, 0:3] = torch.tensor([0.0, 0.0, 20.0]) / scale
    ent[0, 1, 0:3] = torch.tensor([700.0, 0.0, 100.0]) / scale
    ent[0, 4, 0:3] = torch.tensor([2700.0, 0.0, 20.0]) / scale
    # Row 1: tight 50/50 challenge (ego 700uu, opp 700uu) -> True via 5050
    ent[1, 0, 0:3] = torch.tensor([0.0, 0.0, 20.0]) / scale
    ent[1, 1, 0:3] = torch.tensor([700.0, 0.0, 100.0]) / scale
    ent[1, 4, 0:3] = torch.tensor([1400.0, 0.0, 20.0]) / scale
    # Row 2: close dribble (100uu) with zero dV -> prox score capped at 2.0 (doesn't drown out shots/dV)
    ent[2, 0, 0:3] = torch.tensor([0.0, 0.0, 20.0]) / scale
    ent[2, 1, 0:3] = torch.tensor([100.0, 0.0, 100.0]) / scale
    ent[2, 4, 0:3] = torch.tensor([2700.0, 0.0, 20.0]) / scale

    dv = torch.tensor([0.10, 0.01, 0.0])
    h = torch.tensor([2.4, 1.0, 0.0])
    trig, score, comps = compute_frame_gate_mask_and_scores(ent, em, dv, h, scfg, return_components=True)
    assert trig.tolist() == [False, True, True]
    assert comps["5050"].tolist() == [False, True, False]
    assert comps["prox"].tolist() == [False, False, True]
    assert score[2].item() <= 2.01  # Prox score strictly capped at 2.0

    # End-to-end Stage 2 tiny smoke with anchor_kl_weight > 0 logs anchor_kl & trigger_rates
    mcfg = ModelConfig(d_model=64, n_heads=4, n_layers=1, ffn_dim=128, action_space="factored8")
    stu = ActorCriticEntityTx(mcfg)
    stu.eval()
    init_b = tmp_path / "init_b"
    save_checkpoint_bundle(init_b, stu, step=0, iteration=0, run_name="init")
    cfg_run = SearchConfig(
        teacher=str(init_b),
        init_bundle=str(init_b),
        out_dir=str(tmp_path / "s2_out"),
        modes=[1],
        rollout_frames_per_mode=64,
        max_search_roots_per_mode=4,
        num_simulations=12,
        num_candidates=4,
        edge_steps=1,
        search_batch_roots=2,
        epochs=2,
        batch_size=32,
        anchor_kl_weight=0.25,
        collect_arenas=2,
        sim_threads=1,
        device="cpu",
    )
    summary = run_stage2_search_distill(cfg_run)
    assert "trigger_rates" in summary["mode_search_logs"]["1v1"]
    assert len(summary["train_epochs"]) == 2
    assert "anchor_kl" in summary["train_epochs"][0]
    assert summary["train_epochs"][0]["anchor_kl"] >= 0.0


def test_teacher_act_batch_controls_gpu_parity(tmp_path: Path):
    """Verify zero-sync act_batch_controls_gpu matches act_batch_controls bit-for-bit (external & bundle)."""
    from rl.distill.fast_obs import RawStateBuffers
    from rl.zoo.bundle import save_checkpoint_bundle

    grp, buf = make_sim_group(
        num_arenas=2,
        team_size=1,
        base_seed=2468,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        collision_meshes_dir=REPO_ROOT / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    grp.reset_all()

    # 1) External action90-native fast path (Chronos)
    if (REPO_ROOT / "third_party_bots" / "chronos" / "policy.lt").is_file():
        tch = DistillTeacher("chronos", device="cpu", repo_root=REPO_ROOT)
        raw_buf = RawStateBuffers(grp, pin_memory=False)
        raw_buf.capture(grp)
        raw_dev = raw_buf.to_device(torch.device("cpu"))
        a_idx = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        p_idx = torch.tensor([0, 1, 0, 1], dtype=torch.long)
        c_np = tch.act_batch_controls(
            entities=buf.entities,
            entity_mask=buf.entity_mask,
            action_mask=buf.action_mask,
            raw_states=raw_dev,
            arena_indices=a_idx,
            player_indices=p_idx,
            temperature=0.0,
        )
        c_gpu = tch.act_batch_controls_gpu(
            entities=buf.entities,
            entity_mask=buf.entity_mask,
            action_mask=buf.action_mask,
            raw_states=raw_dev,
            arena_indices=a_idx,
            player_indices=p_idx,
            temperature=0.0,
        )
        assert torch.allclose(c_gpu, torch.from_numpy(c_np), atol=1e-6)

    # 2) Native EntityTx bundle teacher
    mcfg = ModelConfig(d_model=64, n_heads=4, n_layers=1, ffn_dim=128, action_space="factored8")
    stu = ActorCriticEntityTx(mcfg)
    stu.eval()
    b_dir = tmp_path / "b_tch"
    save_checkpoint_bundle(b_dir, stu, step=0, iteration=0, run_name="b_tch")
    tch_b = DistillTeacher(b_dir, device="cpu", repo_root=REPO_ROOT)
    cb_np = tch_b.act_batch_controls(
        entities=buf.entities, entity_mask=buf.entity_mask, action_mask=buf.action_mask, temperature=0.0
    )
    cb_gpu = tch_b.act_batch_controls_gpu(
        entities=buf.entities, entity_mask=buf.entity_mask, action_mask=buf.action_mask, temperature=0.0
    )
    assert torch.allclose(cb_gpu, torch.from_numpy(cb_np), atol=1e-6)


def test_gumbel_muzero_mcts_multistep_tree_and_bellman(tmp_path: Path):
    """Prove multi-step Gumbel MuZero MCTS invariants: depth>=2, Danihelka ranking, interior visits, exact Bellman."""
    from rl.distill.search_labeler import _MCTSNode, _sequential_halving_schedule
    from rl.zoo.bundle import save_checkpoint_bundle

    # 1) Sequential Halving budget sum matches num_simulations exactly across varied (m, n_sim)
    for m, n_sim in [(1, 10), (4, 12), (8, 24), (16, 48), (16, 32), (6, 17)]:
        sched = _sequential_halving_schedule(m, n_sim)
        total = sum(k * n_full + extra for (k, n_full, extra) in sched)
        assert total == n_sim, f"Schedule mismatch for m={m}, n_sim={n_sim}: {sched}"

    # Setup dummy student + bundle
    torch.manual_seed(11)
    mcfg = ModelConfig(d_model=64, n_heads=4, n_layers=1, ffn_dim=128, action_space="factored8")
    stu = ActorCriticEntityTx(mcfg)
    stu.eval()
    bundle = tmp_path / "mcts_stu"
    save_checkpoint_bundle(bundle, stu, step=0, iteration=0, run_name="mcts_stu")
    teacher = DistillTeacher(bundle, device="cpu", repo_root=REPO_ROOT)

    # 2) Multi-step tree search on real sim_core snapshots: depth >= 2, interior visits > 0, exact total visits
    cfg = SearchConfig(
        teacher=str(bundle),
        init_bundle=str(bundle),
        out_dir=str(tmp_path),
        num_simulations=24,
        num_candidates=8,
        edge_steps=1,
        c_visit=50.0,
        c_scale=1.0,
        prior_source="student",
        search_batch_roots=2,
        sim_threads=1,
        device="cpu",
    )
    searcher = GumbelMuZeroSearcher(
        team_size=1,
        student=stu,
        critic=stu,
        teacher=teacher,
        cfg=cfg,
        device=torch.device("cpu"),
    )
    snaps = [searcher.sim_grp.capture_snapshot(0), searcher.sim_grp.capture_snapshot(1)]
    gen = torch.Generator().manual_seed(77)
    pi90, stats = searcher.search_roots(snaps, [0, 1], generator=gen)

    assert pi90.shape == (2, NUM_ACTIONS)
    assert torch.isfinite(pi90).all()
    assert torch.allclose(pi90.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert stats["max_tree_depth"] >= 2
    assert stats["mean_tree_depth"] >= 2.0
    assert stats["mean_interior_visits"] > 0.0
    assert stats["mean_max_visit"] >= 2.0
    assert stats["expected_q_gain"] >= -1e-6
    assert searcher.last_root_visit_counts is not None
    assert torch.allclose(searcher.last_root_visit_counts.sum(dim=-1), torch.full((2,), 24.0))

    # 3) Root Sequential Halving ranks by exact g + prior_logits + sigma(q), NOT raw q alone!
    cfg_rank = SearchConfig(
        teacher=str(bundle),
        init_bundle=str(bundle),
        out_dir=str(tmp_path),
        num_simulations=12,
        num_candidates=4,
        c_visit=10.0,
        c_scale=0.1,
        search_batch_roots=1,
        sim_threads=1,
        device="cpu",
    )
    sr_rank = GumbelMuZeroSearcher(
        team_size=1, student=stu, critic=stu, teacher=teacher, cfg=cfg_rank, device=torch.device("cpu")
    )
    root_node = _MCTSNode(
        snapshot=None,
        ego_lp=0,
        depth=0,
        is_terminal=False,
        prior_logits=torch.zeros(NUM_ACTIONS),
        legal_mask=torch.ones(NUM_ACTIONS, dtype=torch.bool),
        value=0.0,
    )
    root_node.prior_logits[0] = 4.0
    root_node.prior_logits[1] = -4.0
    root_node.visit_counts[0] = 2.0
    root_node.visit_counts[1] = 2.0
    # Action 1 has higher raw Q (0.21 > 0.20), but Action 0 has massive g + prior_logits advantage
    root_node.q_values[0] = 0.20
    root_node.q_values[1] = 0.21
    g_zero = torch.zeros(NUM_ACTIONS)
    kept = sr_rank._rank_and_halve_root_candidates(root_node, [0, 1], g_zero)
    assert kept == [0], "Sequential Halving must rank by g + prior + sigma(q), not raw q!"
    # Now add a large Gumbel draw g[1] = +10.0 so Action 1 legitimately overtakes Action 0
    g_boost = torch.zeros(NUM_ACTIONS)
    g_boost[1] = 10.0
    kept_g = sr_rank._rank_and_halve_root_candidates(root_node, [0, 1], g_boost)
    assert kept_g == [1], "Sequential Halving must include Gumbel noise g(a) in root ranking!"

    # 4) Exact Bellman backup consistency with a constant-value HLGaussCritic (V(s) == const_v everywhere)
    const_v = 0.6
    hl_const = HLGaussCritic(mcfg, num_bins=51)
    with torch.no_grad():
        for p in hl_const.parameters():
            p.zero_()
        # Point mass on bin closest to const_v
        target_bin = int(torch.argmin((hl_const.bin_centers - const_v).abs()).item())
        hl_const.head.bias.fill_(-50.0)
        hl_const.head.bias[target_bin] = 50.0
        exact_v = float(hl_const.bin_centers[target_bin].item())

    gamma_test = 0.99
    # Case A: 1 visit per candidate (4 sims, 4 cands) -> depth-1 non-terminal Q == gamma * exact_v
    cfg_b1 = SearchConfig(
        teacher=str(bundle),
        init_bundle=str(bundle),
        out_dir=str(tmp_path),
        num_simulations=4,
        num_candidates=4,
        edge_steps=1,
        search_gamma=gamma_test,
        search_batch_roots=1,
        sim_threads=1,
        device="cpu",
    )
    sr_b1 = GumbelMuZeroSearcher(
        team_size=1, student=stu, critic=hl_const, teacher=teacher, cfg=cfg_b1, device=torch.device("cpu")
    )
    snap_ko = sr_b1.sim_grp.capture_snapshot(0)
    _, st_b1 = sr_b1.search_roots([snap_ko], [0], generator=torch.Generator().manual_seed(5))
    assert sr_b1.last_root_visit_counts is not None and sr_b1.last_root_q_values is not None
    vis1 = sr_b1.last_root_visit_counts[0] > 0
    assert int(vis1.sum().item()) == 4
    expected_q1 = gamma_test * exact_v
    assert torch.allclose(
        sr_b1.last_root_q_values[0, vis1],
        torch.full((4,), expected_q1),
        atol=1e-5,
    )
    assert st_b1["max_tree_depth"] == 1

    # Case B: 4 sims, 2 cands -> each candidate gets 2 visits: depth-1 (gamma*V) and depth-2 (gamma^2*V)
    cfg_b2 = SearchConfig(
        teacher=str(bundle),
        init_bundle=str(bundle),
        out_dir=str(tmp_path),
        num_simulations=4,
        num_candidates=2,
        edge_steps=1,
        search_gamma=gamma_test,
        search_batch_roots=1,
        sim_threads=1,
        device="cpu",
    )
    sr_b2 = GumbelMuZeroSearcher(
        team_size=1, student=stu, critic=hl_const, teacher=teacher, cfg=cfg_b2, device=torch.device("cpu")
    )
    _, st_b2 = sr_b2.search_roots([snap_ko], [0], generator=torch.Generator().manual_seed(5))
    assert st_b2["max_tree_depth"] == 2
    assert sr_b2.last_root_visit_counts is not None and sr_b2.last_root_q_values is not None
    vis2 = sr_b2.last_root_visit_counts[0] > 0
    assert int(vis2.sum().item()) == 2
    expected_q2 = 0.5 * (gamma_test * exact_v + (gamma_test ** 2) * exact_v)
    assert torch.allclose(
        sr_b2.last_root_q_values[0, vis2],
        torch.full((2,), expected_q2),
        atol=1e-5,
    )


def test_stage1_unbiased_td_lambda_hl_gauss_critic(tmp_path: Path):
    """Prove Stage 1 TD(lambda) HL-Gauss critic retains 100% of trajectories, splits by arena, and calibrates V_sparse."""
    from rl.distill.dagger_runner import (
        DaggerConfig,
        _compute_block_td_targets,
        _split_arenas_train_val,
        calibrate_sparse_goal_critic,
    )
    from rl.zoo.bundle import save_checkpoint_bundle
    from sim_core import TERMINAL_NORMAL, TERMINAL_NOT_TERMINAL, TERMINAL_TRUNCATED

    # 1) Arena-level train/val split: strictly disjoint, complete partition, stratified
    tr_a, va_a = _split_arenas_train_val(num_arenas=20, n_vs_teacher=10, val_frac=0.20, seed=42)
    assert tr_a.isdisjoint(va_a)
    assert tr_a | va_a == set(range(20))
    assert len(va_a) == 4
    # Both vs-teacher [0..9] and vs-student [10..19] strata represented in val
    assert any(a < 10 for a in va_a) and any(a >= 10 for a in va_a)

    # 2) Exact 1-step Bellman parity for _compute_block_td_targets when gae_lambda == 0.0
    torch.manual_seed(9)
    mcfg = ModelConfig(d_model=64, n_heads=4, n_layers=1, ffn_dim=128, action_space="factored8")
    hl = HLGaussCritic(mcfg, num_bins=51)
    t_len, p_len = 5, 4
    ent_seq = torch.randn(t_len, p_len, ENTITY_COUNT, ENTITY_DIM)
    em_seq = torch.ones(t_len, p_len, ENTITY_COUNT, dtype=torch.uint8)
    rew = torch.zeros(t_len, p_len)
    rew[2, 0] = 1.0   # Goal at t=2, p=0
    rew[4, 2] = -1.0  # Goal at horizon t=4, p=2
    terms = torch.full((t_len, p_len), TERMINAL_NOT_TERMINAL, dtype=torch.int8)
    terms[2, 0] = TERMINAL_NORMAL
    terms[1, 1] = TERMINAL_TRUNCATED
    terms[4, 2] = TERMINAL_NORMAL
    terms[4, 3] = TERMINAL_TRUNCATED

    boot_e = torch.randn(2, ENTITY_COUNT, ENTITY_DIM)
    boot_m = torch.ones(2, ENTITY_COUNT, dtype=torch.uint8)
    hor_e = torch.randn(p_len, ENTITY_COUNT, ENTITY_DIM)
    hor_m = torch.ones(p_len, ENTITY_COUNT, dtype=torch.uint8)
    blk = {
        "T": t_len,
        "P": p_len,
        "num_arenas": 2,
        "n_vs_teacher": 0,
        "entities": ent_seq.to(torch.bfloat16),
        "entity_mask": em_seq,
        "rewards_sparse": rew,
        "terminals": terms,
        "horizon_entities": hor_e.to(torch.bfloat16),
        "horizon_entity_mask": hor_m,
        "boot_t": torch.tensor([1, 4], dtype=torch.long),
        "boot_p": torch.tensor([1, 3], dtype=torch.long),
        "boot_entities": boot_e.to(torch.bfloat16),
        "boot_entity_mask": boot_m,
        "player_arena_ids": torch.tensor([0, 0, 1, 1], dtype=torch.long),
    }
    gamma = 0.99
    td_out = _compute_block_td_targets(blk, hl, gamma=gamma, gae_lambda=0.0, device=torch.device("cpu"))
    # With lambda=0, targets == clamp(vals + bellman_td_err, -1, 1)
    expected_1step = (td_out["vals"] + td_out["bellman_td_err"]).clamp(-1.0, 1.0)
    assert torch.allclose(td_out["targets"], expected_1step, atol=1e-6)
    # Specifically check TERMINAL_NORMAL zeroes next_v (t=2, p=0 -> target == +1.0; t=4, p=2 -> target == -1.0)
    assert td_out["targets"][2, 0].item() == pytest.approx(1.0, abs=1e-5)
    assert td_out["targets"][4, 2].item() == pytest.approx(-1.0, abs=1e-5)
    # Specifically check TERMINAL_TRUNCATED at horizon (t=4, p=3) bootstraps boot_e[1], NOT hor_e[3]!
    v_boot_hor = hl.predict_value(boot_e[1:2].to(torch.bfloat16).float(), boot_m[1:2]).item()
    assert td_out["targets"][4, 3].item() == pytest.approx(gamma * v_boot_hor, abs=1e-5)

    # 3) Real sim_core on-policy rollouts with forced short timeouts -> ZERO dropped trajectories!
    stu = ActorCriticEntityTx(mcfg)
    stu.eval()
    b_dir = tmp_path / "s1_stu"
    save_checkpoint_bundle(b_dir, stu, step=0, iteration=0, run_name="s1_stu")
    teacher = DistillTeacher(b_dir, device="cpu", repo_root=REPO_ROOT)

    dcfg = DaggerConfig(
        teacher=str(b_dir),
        out_dir=str(tmp_path / "s1_out"),
        modes=[1],
        num_arenas=4,
        critic_td_iters=2,
        critic_epochs_per_iter=1,
        critic_rollout_frames_per_mode=256,
        critic_max_episode_seconds=1.5,
        critic_no_touch_seconds=1.0,
        critic_batch_size=64,
        sim_threads=1,
        device="cpu",
    )
    hl_real, metrics_real = calibrate_sparse_goal_critic(
        stu, mcfg, cfg=dcfg, device=torch.device("cpu"), teacher=teacher, modes=[1]
    )
    assert metrics_real["retained_fraction"] == pytest.approx(1.0)
    assert metrics_real["truncated_terminals"] > 0
    assert int(metrics_real["train_frames"] + metrics_real["val_frames"]) == int(metrics_real["total_frames"])
    assert metrics_real["train_arenas"] >= 1 and metrics_real["val_arenas"] >= 1
    assert torch.isfinite(torch.tensor(metrics_real["val_bellman_mse"]))
    assert torch.isfinite(torch.tensor(metrics_real["val_explained_var"]))
    assert "student_v_sparse_val_mse" in metrics_real

    # 4) Synthetic win/neutral/lose calibration proves unbiased HL-Gauss + student v_sparse sync
    n_ar = 12
    p_per_ar = 3
    p_syn = p_per_ar * n_ar
    t_syn = 8
    syn_ent = torch.zeros(t_syn, p_syn, ENTITY_COUNT, ENTITY_DIM)
    syn_em = torch.ones(t_syn, p_syn, ENTITY_COUNT, dtype=torch.uint8)
    syn_rew = torch.zeros(t_syn, p_syn)
    syn_term = torch.full((t_syn, p_syn), TERMINAL_NOT_TERMINAL, dtype=torch.int8)
    # Each arena has 3 disjoint trajectories: win (+1 at end), neutral (0, no goal), lose (-1 at end)
    # so every held-out validation arena has full win/neutral/lose variance.
    for a in range(n_ar):
        p_win = a * p_per_ar + 0
        syn_ent[:, p_win, 0, 0] = 1.0
        syn_rew[-1, p_win] = 1.0
        syn_term[-1, p_win] = TERMINAL_NORMAL

        p_neu = a * p_per_ar + 1
        syn_ent[:, p_neu, 0, 1] = 1.0  # Neutral (no goal ever!)

        p_los = a * p_per_ar + 2
        syn_ent[:, p_los, 0, 2] = 1.0
        syn_rew[-1, p_los] = -1.0
        syn_term[-1, p_los] = TERMINAL_NORMAL

    syn_blk = {
        "T": t_syn,
        "P": p_syn,
        "num_arenas": n_ar,
        "n_vs_teacher": 0,
        "entities": syn_ent.to(torch.bfloat16),
        "entity_mask": syn_em,
        "rewards_sparse": syn_rew,
        "terminals": syn_term,
        "horizon_entities": syn_ent[-1].to(torch.bfloat16),
        "horizon_entity_mask": syn_em[-1],
        "boot_t": torch.empty((0,), dtype=torch.long),
        "boot_p": torch.empty((0,), dtype=torch.long),
        "boot_entities": torch.empty((0, ENTITY_COUNT, ENTITY_DIM), dtype=torch.bfloat16),
        "boot_entity_mask": torch.empty((0, ENTITY_COUNT), dtype=torch.uint8),
        "player_arena_ids": torch.tensor([a for a in range(n_ar) for _ in range(p_per_ar)], dtype=torch.long),
    }
    stu_syn = ActorCriticEntityTx(mcfg)
    dcfg_syn = DaggerConfig(
        teacher=str(b_dir),
        out_dir=str(tmp_path / "s1_syn"),
        critic_td_iters=4,
        critic_epochs_per_iter=8,
        critic_batch_size=64,
        critic_lr=2e-3,
        critic_gamma=0.99,
        critic_gae_lambda=0.95,
        device="cpu",
    )
    hl_syn, m_syn = calibrate_sparse_goal_critic(
        stu_syn, mcfg, cfg=dcfg_syn, device=torch.device("cpu"), rollout_blocks=[syn_blk]
    )
    assert m_syn["retained_fraction"] == pytest.approx(1.0)
    assert m_syn["val_explained_var"] > 0.7

    probe_e = torch.zeros(3, ENTITY_COUNT, ENTITY_DIM)
    probe_e[0, 0, 0] = 1.0  # win
    probe_e[1, 0, 1] = 1.0  # neutral
    probe_e[2, 0, 2] = 1.0  # lose
    probe_m = torch.ones(3, ENTITY_COUNT, dtype=torch.uint8)
    with torch.no_grad():
        v_hl = hl_syn.predict_value(probe_e, probe_m)
        v_stu, v_shape = stu_syn.critic_values(probe_e, probe_m)
    assert v_hl[0].item() > 0.5 and abs(v_hl[1].item()) < 0.25 and v_hl[2].item() < -0.5
    assert v_stu[0].item() > 0.4 and abs(v_stu[1].item()) < 0.25 and v_stu[2].item() < -0.4
    assert torch.allclose(v_shape, torch.zeros_like(v_shape), atol=1e-6)


def test_stage3_critic_warmup_forward_kl_ev_lr_anneal_watchdog(tmp_path: Path):
    """Prove Stage 3 critic warmup freezes actor bit-for-bit, Forward KL parity, EV logging, LR anneal, & watchdog."""
    from rl.distill.kl_polish import KLPolishConfig, _resolve_min_steady_sps, run_stage3_kl_polish
    from rl.zoo.bundle import save_checkpoint_bundle

    # 1) Textbook defaults check
    kcfg_def = KLPolishConfig(teacher="chronos", init_bundle="", out_dir=str(tmp_path))
    assert kcfg_def.kl_direction == "forward"
    assert kcfg_def.critic_warmup_steps == 2_000_000
    assert kcfg_def.anneal_lr is True
    assert kcfg_def.min_steady_sps is None

    # 2) Forward KL exact parity between compute_anchor_kl_per_sample (default="forward") and rl/models/heads.py
    torch.manual_seed(21)
    z_stu = torch.randn(10, 29)
    z_anc = torch.randn(10, 29)
    act_m = torch.ones(10, 8)
    act_m[:5, 2:5] = 0.0  # Ground states
    bins8 = torch.zeros(10, 8, dtype=torch.int32)
    _, _, kl_heads = evaluate_factored_actions(z_stu, bins8, act_m, prior_logits29=z_anc)
    kl_distill = compute_anchor_kl_per_sample(z_stu, z_anc, is_factored=True, active_mask8=act_m)
    assert torch.allclose(kl_distill, kl_heads.clamp_min(0.0), atol=1e-5)

    # 3) Low-SPS watchdog auto-resolution (AGENTS.md performance guardrail)
    assert _resolve_min_steady_sps(None, device=torch.device("cuda"), total_steps=50_000_000) == 15_000.0
    assert _resolve_min_steady_sps(None, device=torch.device("cuda"), total_steps=512) == 0.0
    assert _resolve_min_steady_sps(None, device=torch.device("cpu"), total_steps=50_000_000) == 0.0
    assert _resolve_min_steady_sps(0.0, device=torch.device("cuda"), total_steps=50_000_000) == 0.0
    assert _resolve_min_steady_sps(8000.0, device=torch.device("cuda"), total_steps=512) == 8000.0

    # 4) Pure warmup run: actor weights MUST remain bit-identical while critic updates!
    mcfg = ModelConfig(d_model=64, n_heads=4, n_layers=1, ffn_dim=128, action_space="factored8")
    init_model = ActorCriticEntityTx(mcfg)
    init_bundle = tmp_path / "s3_init"
    save_checkpoint_bundle(init_bundle, init_model, step=0, iteration=0, run_name="s3_init")

    init_actor_sd = {
        k: v.detach().clone()
        for k, v in init_model.state_dict().items()
        if k.startswith("actor_trunk.") or k.startswith("actor_head.")
    }
    init_critic_sd = {
        k: v.detach().clone()
        for k, v in init_model.state_dict().items()
        if k.startswith("critic_trunk.") or k.startswith("critic_head.")
    }

    res_warm = run_stage3_kl_polish(
        KLPolishConfig(
            teacher=str(init_bundle),
            init_bundle=str(init_bundle),
            out_dir=str(tmp_path / "s3_warm"),
            modes=[1],
            total_steps=128,
            critic_warmup_steps=1024,  # Entire run is warmup!
            num_arenas_per_mode=2,
            steps_per_rollout=8,
            epochs=2,
            minibatch_size=32,
            sim_threads=1,
            device="cpu",
        )
    )
    warm_model, _, _ = load_checkpoint_bundle(res_warm["final_bundle"], device="cpu", load_train_state=False)
    for k, v0 in init_actor_sd.items():
        assert torch.equal(warm_model.state_dict()[k], v0), f"Actor weight {k} mutated during critic warmup!"
    critic_changed = any(not torch.equal(warm_model.state_dict()[k], v0) for k, v0 in init_critic_sd.items())
    assert critic_changed, "Critic weights did not train during critic warmup!"
    assert all(h["actor_frozen"] is True for h in res_warm["history"])
    assert all("explained_variance" in h for h in res_warm["history"])

    # 5) Mixed warmup -> active PPO run: actor unfreezes, LR anneals monotonically, kl_alpha decays post-warmup
    res_mix = run_stage3_kl_polish(
        KLPolishConfig(
            teacher=str(init_bundle),
            init_bundle=str(init_bundle),
            out_dir=str(tmp_path / "s3_mix"),
            modes=[1],
            total_steps=256,
            critic_warmup_steps=64,
            num_arenas_per_mode=2,
            steps_per_rollout=8,
            epochs=2,
            minibatch_size=32,
            kl_alpha_start=0.10,
            kl_alpha_end=0.005,
            anneal_lr=True,
            sim_threads=1,
            device="cpu",
        )
    )
    mix_model, _, _ = load_checkpoint_bundle(res_mix["final_bundle"], device="cpu", load_train_state=False)
    actor_changed = any(not torch.equal(mix_model.state_dict()[k], v0) for k, v0 in init_actor_sd.items())
    assert actor_changed, "Actor weights did not update after critic warmup ended!"
    hist = res_mix["history"]
    assert hist[0]["actor_frozen"] is True
    assert hist[-1]["actor_frozen"] is False
    assert all("explained_variance" in h for h in hist)
    # Monotonic LR annealing
    actor_lrs = [h["actor_lr"] for h in hist]
    critic_lrs = [h["critic_lr"] for h in hist]
    assert all(b < a for a, b in zip(actor_lrs, actor_lrs[1:]))
    assert all(b < a for a, b in zip(critic_lrs, critic_lrs[1:]))
    # KL alpha stays at start during warmup and decays afterward
    assert hist[0]["kl_alpha"] == pytest.approx(0.10, abs=1e-5)
    assert hist[-1]["kl_alpha"] < hist[0]["kl_alpha"]


def test_probs29_to_pseudo_logits29_zero_bin_masking():
    """Verify Necto/Element zero-bin masking keeps impossible half-bins at strictly 0 prob for any teacher_temp."""
    torch.manual_seed(33)
    bsz = 6
    p3 = F.softmax(torch.randn(bsz, 3), dim=-1)
    p2 = F.softmax(torch.randn(bsz, 2), dim=-1)
    # Embed 3-bin probs into 5-bin axes (steer, pitch, yaw, roll) -> half-bins (idx 1, 3) are exact 0.0
    raw_p29 = torch.cat(
        [p3, _embed_3_to_5(p3), _embed_3_to_5(p3), _embed_3_to_5(p3), _embed_3_to_5(p3), p2, p2, p2],
        dim=-1,
    )
    pseudo_z = _probs29_to_pseudo_logits29(raw_p29)

    half_bin_cols: list[int] = []
    for k in (1, 2, 3, 4):
        s = FACTORED_OFFSETS[k]
        half_bin_cols.extend([s + 1, s + 3])

    # Structurally zero half-bins must be masked to NEG_INF_MASK_VALUE
    assert torch.all(pseudo_z[:, half_bin_cols] == NEG_INF_MASK_VALUE)

    # Under ANY teacher_temp (including T > 1.0 where log(1e-6)/T used to leak mass!), half-bins stay strictly 0.0
    active = torch.ones(bsz, 8)
    for temp in (0.1, 0.5, 1.0, 2.0, 5.0):
        probs29, temps, _, _ = fixed_temperature_target_factored(pseudo_z, active, temperature=temp)
        assert torch.isfinite(probs29).all()
        assert torch.allclose(temps, torch.full((bsz,), temp))
        assert torch.all(probs29[:, half_bin_cols] == 0.0), f"Half-bin mass leaked at temp={temp}!"
        for k in range(8):
            s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
            assert torch.allclose(probs29[:, s:e].sum(dim=-1), torch.ones(bsz), atol=1e-6)

    # Also verify on real Element teacher if weights exist
    if (REPO_ROOT / "third_party_bots" / "element" / "model.p").is_file():
        tch = DistillTeacher("element", device="cpu", repo_root=REPO_ROOT)
        grp, buf = make_sim_group(
            num_arenas=1,
            team_size=1,
            base_seed=909,
            num_threads=1,
            tick_skip=8,
            action_delay=7,
            collision_meshes_dir=REPO_ROOT / "assets",
            pin_memory=False,
            use_direct_controls=True,
        )
        grp.reset_all()
        st = grp.get_arena_state(0)
        for temp in (0.2, 2.5):
            out = tch.denoised_targets(
                entities=buf.entities,
                entity_mask=buf.entity_mask,
                action_mask=buf.action_mask,
                arena_states=[st, st],
                player_indices=[0, 1],
                target_action_space="factored8",
                teacher_temp=temp,
            )
            assert torch.all(out.target_probs[:, half_bin_cols] == 0.0)




