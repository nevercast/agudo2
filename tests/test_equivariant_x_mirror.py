"""Exact physical X-reflection & equivariance tests for ModelConfig.equivariant_x_mirror."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl.config import ModelConfig
from rl.models import (
    FACTORED8_X_MIRROR_PERM,
    ActorCriticEntityTx,
    build_action90_x_mirror_perm,
    build_dyn_x_mirror_sign,
    build_pad_x_mirror_sign,
    compute_x_mirror_mask,
    greedy_factored_controls,
)
from rl.models.entity_tx import (
    NUM_DYNAMIC_TOKENS,
    PAD_FEATURE_DIM,
    compute_x_mirror_seam_weights,
)
from rl.zoo.bundle import load_checkpoint_bundle, save_checkpoint_bundle
from rl.zoo.router import _model_arch_sig
from sim_core import (
    ENTITY_COUNT,
    ENTITY_DIM,
    NUM_ACTIONS,
    build_snapshot_from_state,
    fill_obs_from_snapshot,
    make_sim_group,
    mirror_snapshot,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _collect_real_snapshot_pair(team_size: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Step RocketSim with lively asymmetric controls, then build exact original & X-mirrored EntityObs."""
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=team_size,
        base_seed=seed,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        no_touch_seconds=0.0,
        max_episode_seconds=30.0,
        collision_meshes_dir=REPO_ROOT / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    grp.reset_all()
    rng = np.random.default_rng(seed)
    n_players = 2 * team_size
    for _ in range(18):
        ctrls = np.zeros((n_players, 8), dtype=np.float32)
        ctrls[:, 0] = rng.choice([-1.0, 0.0, 1.0], size=n_players)
        ctrls[:, 1:5] = rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0], size=(n_players, 4))
        ctrls[:, 5] = rng.choice([0.0, 1.0], size=n_players, p=[0.75, 0.25])
        ctrls[:, 6] = rng.choice([0.0, 1.0], size=n_players, p=[0.3, 0.7])
        ctrls[:, 7] = rng.choice([0.0, 1.0], size=n_players, p=[0.7, 0.3])
        buf.controls.copy_(torch.from_numpy(ctrls))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()

    snap = grp.capture_snapshot(0)
    snap_mir = mirror_snapshot(snap)

    ent_orig = torch.zeros((n_players, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    mask_orig = torch.zeros((n_players, ENTITY_COUNT), dtype=torch.uint8)
    ent_mir = torch.zeros((n_players, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    mask_mir = torch.zeros((n_players, ENTITY_COUNT), dtype=torch.uint8)
    for p in range(n_players):
        fill_obs_from_snapshot(snap, p, ent_orig[p].data_ptr(), mask_orig[p].data_ptr())
        fill_obs_from_snapshot(snap_mir, p, ent_mir[p].data_ptr(), mask_mir[p].data_ptr())
    amask = buf.action_mask.clone()
    return ent_orig, mask_orig, ent_mir, mask_mir, amask


@pytest.mark.parametrize("team_size", [1, 2, 3])
def test_dyn_and_pad_sign_vectors_match_physical_rocketsim_mirror(team_size: int) -> None:
    """Verify build_dyn_x_mirror_sign & build_pad_x_mirror_sign match sim_core.mirror_snapshot to 1e-5."""
    ent_orig, mask_orig, ent_mir, mask_mir, _ = _collect_real_snapshot_pair(team_size, seed=100 + team_size)
    assert torch.equal(mask_orig, mask_mir)

    dyn_sign = build_dyn_x_mirror_sign(ENTITY_DIM)
    pad_sign = build_pad_x_mirror_sign(PAD_FEATURE_DIM)

    # All 8 dynamic slots (ego, ball, teammates, opponents, context) must match elementwise!
    dyn_predicted = ent_orig[:, :NUM_DYNAMIC_TOKENS, :] * dyn_sign
    dyn_actual = ent_mir[:, :NUM_DYNAMIC_TOKENS, :]
    max_dyn_err = float((dyn_predicted - dyn_actual).abs().max().item())
    assert max_dyn_err < 1e-5, f"Dynamic X-mirror mismatch in {team_size}v{team_size}: {max_dyn_err}"

    # All 34 boost pad tokens must match as a permutation-invariant multiset!
    pads_predicted = ent_orig[:, NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM] * pad_sign
    pads_actual = ent_mir[:, NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM]
    for p in range(ent_orig.shape[0]):
        # Pairwise L-inf distance between predicted pad i and actual pad j -> each row must have a 0-error match
        dists = (pads_predicted[p, :, None, :] - pads_actual[p, None, :, :]).abs().max(dim=-1).values
        assert float(dists.min(dim=-1).values.max().item()) < 1e-5


@pytest.mark.parametrize("action_space", ["factored8", "discrete90"])
@pytest.mark.parametrize("team_size", [1, 2, 3])
def test_actor_critic_exact_equivariance_full_and_compact(action_space: str, team_size: int) -> None:
    """Actor logits must be strictly equivariant and critic values strictly invariant under physical X-mirror."""
    torch.manual_seed(7)
    cfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        ffn_dim=128,
        action_space=action_space,
        equivariant_x_mirror=True,
    )
    model = ActorCriticEntityTx(cfg).eval()
    ent_orig, mask_orig, ent_mir, mask_mir, amask = _collect_real_snapshot_pair(team_size, seed=200 + team_size)
    perm = (
        torch.tensor(FACTORED8_X_MIRROR_PERM, dtype=torch.long)
        if action_space == "factored8"
        else build_action90_x_mirror_perm()
    )
    # Action90 mask is invariant under X-mirror; permute explicitly to be general.
    amask_mir = amask if action_space == "factored8" else amask.index_select(-1, perm)

    with torch.no_grad():
        lg_orig = model.actor_logits(ent_orig, mask_orig, amask)
        lg_mir = model.actor_logits(ent_mir, mask_mir, amask_mir)
        vs_orig, vsh_orig = model.critic_values(ent_orig, mask_orig)
        vs_mir, vsh_mir = model.critic_values(ent_mir, mask_mir)

        # Compact path (dyn [B, 8, 26] + separate pads [B, 34, 11]) must match full [B, 42, 26] exactly
        lg_compact = model.actor_logits(
            ent_orig[:, :NUM_DYNAMIC_TOKENS, :],
            mask_orig[:, :NUM_DYNAMIC_TOKENS],
            amask,
            pads=ent_orig[:, NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM],
        )
        vs_compact, vsh_compact = model.critic_values(
            ent_orig[:, :NUM_DYNAMIC_TOKENS, :],
            mask_orig[:, :NUM_DYNAMIC_TOKENS],
            pads=ent_orig[:, NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM],
        )

    assert float((lg_orig - lg_compact).abs().max().item()) < 1e-6
    assert float((vs_orig - vs_compact).abs().max().item()) < 1e-6
    assert float((vsh_orig - vsh_compact).abs().max().item()) < 1e-6

    # Equivariant policy logits & invariant values
    assert float((lg_mir - lg_orig.index_select(-1, perm)).abs().max().item()) < 1e-4
    assert float((vs_mir - vs_orig).abs().max().item()) < 1e-4
    assert float((vsh_mir - vsh_orig).abs().max().item()) < 1e-4

    if action_space == "factored8":
        _, ctrl_orig = greedy_factored_controls(lg_orig)
        _, ctrl_mir = greedy_factored_controls(lg_mir)
        ctrl_sign = torch.tensor([1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
        torch.testing.assert_close(ctrl_mir, ctrl_orig * ctrl_sign, atol=1e-6, rtol=0.0)


def test_centerline_tiebreak_equivariance_and_backward_pass() -> None:
    """Centerline tie-breaking (|ego.x| < 50 uu) must stay strictly equivariant and differentiable."""
    torch.manual_seed(11)
    cfg = ModelConfig(d_model=64, n_heads=4, n_layers=1, ffn_dim=128, action_space="factored8", equivariant_x_mirror=True)
    model = ActorCriticEntityTx(cfg)

    ent = torch.randn((4, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    mask = torch.ones((4, ENTITY_COUNT), dtype=torch.uint8)
    amask = torch.ones((4, NUM_ACTIONS), dtype=torch.uint8)
    # Place sample 0 & 1 inside |ego.x| < 50/4096 with opposite signs; sample 2 & 3 outside
    ent[0, 0, 0] = +10.0 / 4096.0
    ent[0, 1, 0] = -400.0 / 4096.0
    ent[1, 0, 0] = -10.0 / 4096.0
    ent[1, 1, 0] = +400.0 / 4096.0
    ent[2, 0, 0] = +800.0 / 4096.0
    ent[3, 0, 0] = -800.0 / 4096.0

    flip = compute_x_mirror_mask(ent)
    assert flip.tolist() == [True, False, False, True]

    # Verify gradient flow through mixed mirrored/unmirrored batch
    lg = model.actor_logits(ent, mask, amask)
    vs, vsh = model.critic_values(ent, mask)
    loss = lg.pow(2).mean() + vs.pow(2).mean() + vsh.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_bundle_roundtrip_legacy_compat_and_router_arch_sig(tmp_path: Path) -> None:
    """equivariant_x_mirror persists in meta.json, keeps weights.pt clean, and separates router slots."""
    torch.manual_seed(3)
    cfg_eq = ModelConfig(
        d_model=64, n_heads=4, n_layers=1, ffn_dim=128, action_space="factored8", equivariant_x_mirror=True
    )
    cfg_std = ModelConfig(
        d_model=64, n_heads=4, n_layers=1, ffn_dim=128, action_space="factored8", equivariant_x_mirror=False
    )
    assert _model_arch_sig(cfg_eq) != _model_arch_sig(cfg_std)

    m_eq = ActorCriticEntityTx(cfg_eq).eval()
    m_std = ActorCriticEntityTx(cfg_std).eval()
    # persistent=False buffers must NOT pollute weights.pt state_dict keys
    assert set(m_eq.state_dict().keys()) == set(m_std.state_dict().keys())

    # Round-trip equivariant bundle
    eq_dir = tmp_path / "eq_bundle"
    save_checkpoint_bundle(eq_dir, m_eq, step=100, iteration=1, run_name="test-eq")
    loaded_eq, meta_eq, _ = load_checkpoint_bundle(eq_dir, device="cpu")
    assert loaded_eq.cfg.equivariant_x_mirror is True
    assert meta_eq.model_config["equivariant_x_mirror"] is True

    ent = torch.randn((4, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    mask = torch.ones((4, ENTITY_COUNT), dtype=torch.uint8)
    amask = torch.ones((4, NUM_ACTIONS), dtype=torch.uint8)
    with torch.no_grad():
        torch.testing.assert_close(
            m_eq.actor_logits(ent, mask, amask),
            loaded_eq.actor_logits(ent, mask, amask),
            atol=0.0,
            rtol=0.0,
        )

    # Legacy bundle missing `equivariant_x_mirror` key in meta.json must load cleanly as False
    leg_dir = tmp_path / "legacy_bundle"
    save_checkpoint_bundle(leg_dir, m_std, step=100, iteration=1, run_name="test-leg")
    meta_path = leg_dir / "meta.json"
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    raw["model_config"].pop("equivariant_x_mirror", None)
    meta_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    loaded_leg, _, _ = load_checkpoint_bundle(leg_dir, device="cpu")
    assert loaded_leg.cfg.equivariant_x_mirror is False
    with torch.no_grad():
        torch.testing.assert_close(
            m_std.actor_logits(ent, mask, amask),
            loaded_leg.actor_logits(ent, mask, amask),
            atol=0.0,
            rtol=0.0,
        )


def test_smooth_seam_zero_ood_inputs_and_bundle_roundtrip(tmp_path: Path) -> None:
    """smooth_x_mirror_seam never feeds OOD x < -seam_norm into trunks and preserves state_dict keys."""
    torch.manual_seed(17)
    cfg_eq = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=1,
        ffn_dim=128,
        action_space="factored8",
        equivariant_x_mirror=True,
        smooth_x_mirror_seam=False,
    )
    cfg_sm = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=1,
        ffn_dim=128,
        action_space="factored8",
        equivariant_x_mirror=True,
        smooth_x_mirror_seam=True,
        x_mirror_seam_uu=50.0,
    )
    m_eq = ActorCriticEntityTx(cfg_eq).eval()
    m_sm = ActorCriticEntityTx(cfg_sm).eval()
    assert set(m_sm.state_dict().keys()) == set(m_eq.state_dict().keys())
    m_sm.load_state_dict(m_eq.state_dict())

    seam_norm = 50.0 / 4096.0
    observed_min_ego_x: list[float] = []

    def _capture_min_x(_mod: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        # Reverse linear projection is not needed; check entities right before in_proj by hooking trunk
        observed_min_ego_x.append(float(args[0][:, 0, 0].min().item()))

    # Verify canonical ego.x >= -seam_norm on both eager sparse and static torch.compile paths
    h_act = m_sm.actor_trunk.in_proj.register_forward_pre_hook(_capture_min_x)
    h_cri = m_sm.critic_trunk.in_proj.register_forward_pre_hook(_capture_min_x)
    # Wait: in_proj receives projected/input entities (`[B, 8, 26]`): dim 0 of slot 0 is raw canonical ego.x!
    ent = torch.randn((12, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    ent[:, 0, 0] = torch.tensor(
        [-2000.0, -400.0, -51.0, -49.0, -10.0, 0.0, 10.0, 49.0, 51.0, 400.0, 1500.0, -0.5]
    ) / 4096.0
    mask = torch.ones((12, ENTITY_COUNT), dtype=torch.uint8)
    amask = torch.ones((12, NUM_ACTIONS), dtype=torch.uint8)

    try:
        with torch.no_grad():
            _ = m_sm.actor_logits(ent, mask, amask)
            _ = m_sm.critic_values(ent, mask)
            fn_act = torch.compile(m_sm.actor_logits, backend="eager", fullgraph=True)
            fn_cri = torch.compile(m_sm.critic_values, backend="eager", fullgraph=True)
            _ = fn_act(ent, mask, amask)
            _ = fn_cri(ent, mask)
    finally:
        h_act.remove()
        h_cri.remove()

    assert len(observed_min_ego_x) >= 4
    assert min(observed_min_ego_x) >= -seam_norm - 1e-6

    # Check smooth_x_mirror_seam persists in checkpoint bundle and matches eager output bit-exact
    sm_dir = tmp_path / "sm_bundle"
    save_checkpoint_bundle(sm_dir, m_sm, step=200, iteration=2, run_name="test-sm")
    loaded_sm, meta_sm, _ = load_checkpoint_bundle(sm_dir, device="cpu")
    assert loaded_sm.cfg.smooth_x_mirror_seam is True
    assert loaded_sm.cfg.x_mirror_seam_uu == pytest.approx(50.0)
    assert meta_sm.model_config["smooth_x_mirror_seam"] is True
    with torch.no_grad():
        torch.testing.assert_close(
            m_sm.actor_logits(ent, mask, amask),
            loaded_sm.actor_logits(ent, mask, amask),
            atol=0.0,
            rtol=0.0,
        )


@pytest.mark.parametrize("action_space", ["factored8", "discrete90"])
def test_smooth_seam_continuity_equivariance_compile_and_backward(action_space: str) -> None:
    """Smooth seam removes ±50 uu jump, stays strictly X-equivariant, compiles fullgraph, and backprops cleanly."""
    torch.manual_seed(23)
    cfg_raw = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        ffn_dim=128,
        action_space=action_space,
        equivariant_x_mirror=True,
        smooth_x_mirror_seam=False,
    )
    cfg_sm = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        ffn_dim=128,
        action_space=action_space,
        equivariant_x_mirror=True,
        smooth_x_mirror_seam=True,
        x_mirror_seam_uu=50.0,
    )
    m_raw = ActorCriticEntityTx(cfg_raw).eval()
    m_sm = ActorCriticEntityTx(cfg_sm).eval()
    m_sm.load_state_dict(m_raw.state_dict())

    # 1) Sweep ego.x in [-100..+100] uu with ball.x = -400 uu (forces jump in raw at +50 uu)
    xs_uu = torch.linspace(-100.0, 100.0, 201)
    base = torch.randn((1, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    ent_sweep = base.repeat(201, 1, 1)
    ent_sweep[:, 0, 0] = xs_uu / 4096.0
    ent_sweep[:, 1, 0] = -400.0 / 4096.0
    emask_sweep = torch.ones((201, ENTITY_COUNT), dtype=torch.uint8)
    amask_sweep = torch.ones((201, NUM_ACTIONS), dtype=torch.uint8)
    if action_space == "discrete90":
        perm_90 = build_action90_x_mirror_perm()
        legal_half = torch.arange(NUM_ACTIONS) < 60
        sym_legal = legal_half & legal_half.index_select(0, perm_90)
        amask_sweep[:, ~sym_legal] = 0

    with torch.no_grad():
        lg_raw = m_raw.actor_logits(ent_sweep, emask_sweep, amask_sweep)
        lg_sm = m_sm.actor_logits(ent_sweep, emask_sweep, amask_sweep)
        vs_raw, vh_raw = m_raw.critic_values(ent_sweep, emask_sweep)
        vs_sm, vh_sm = m_sm.critic_values(ent_sweep, emask_sweep)

    # Raw has sharp discontinuity at +50 uu; smoothed eliminates it (>10x smaller max 1-uu step)
    raw_lg_jump = float((lg_raw[1:] - lg_raw[:-1]).abs().max().item())
    sm_lg_jump = float((lg_sm[1:] - lg_sm[:-1]).abs().max().item())
    raw_vs_jump = float((vs_raw[1:] - vs_raw[:-1]).abs().max().item())
    sm_vs_jump = float((vs_sm[1:] - vs_sm[:-1]).abs().max().item())
    assert sm_lg_jump < raw_lg_jump * 0.1, f"Expected >10x smoother actor seam: raw={raw_lg_jump}, sm={sm_lg_jump}"
    assert sm_vs_jump < raw_vs_jump * 0.1, f"Expected >10x smoother critic seam: raw={raw_vs_jump}, sm={sm_vs_jump}"

    # Outside |ego.x| >= 50 uu, smooth_x_mirror_seam matches raw canonical orientation bit-exact
    outside = xs_uu.abs() >= 50.0
    torch.testing.assert_close(lg_sm[outside], lg_raw[outside], atol=0.0, rtol=0.0)
    torch.testing.assert_close(vs_sm[outside], vs_raw[outside], atol=0.0, rtol=0.0)
    torch.testing.assert_close(vh_sm[outside], vh_raw[outside], atol=0.0, rtol=0.0)

    # 2) Exact X-equivariance across real RocketSim 2v2 snapshots + centerline states (full & compact)
    ent_orig, mask_orig, ent_mir, mask_mir, amask = _collect_real_snapshot_pair(2, seed=303)
    # Also construct centerline states at -60, -49, -10, 0, +10, +49, +60 uu and their exact mirrors
    center_xs = torch.tensor([-60.0, -49.0, -10.0, 0.0, 10.0, 49.0, 60.0]) / 4096.0
    c_orig = ent_orig[:1].repeat(len(center_xs), 1, 1)
    c_orig[:, 0, 0] = center_xs
    c_orig[:, 1, 0] = -300.0 / 4096.0
    dyn_sign = build_dyn_x_mirror_sign(ENTITY_DIM)
    pad_sign = build_pad_x_mirror_sign(PAD_FEATURE_DIM)
    c_mir = c_orig.clone()
    c_mir[:, :NUM_DYNAMIC_TOKENS, :] *= dyn_sign
    c_mir[:, NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM] *= pad_sign

    test_orig = torch.cat([ent_orig, c_orig], dim=0)
    test_mir = torch.cat([ent_mir, c_mir], dim=0)
    test_mask_orig = torch.cat([mask_orig, mask_orig[:1].repeat(len(center_xs), 1)], dim=0)
    test_mask_mir = torch.cat([mask_mir, mask_mir[:1].repeat(len(center_xs), 1)], dim=0)
    test_amask = torch.cat([amask, amask[:1].repeat(len(center_xs), 1)], dim=0)

    perm = (
        torch.tensor(FACTORED8_X_MIRROR_PERM, dtype=torch.long)
        if action_space == "factored8"
        else build_action90_x_mirror_perm()
    )
    test_amask_mir = test_amask if action_space == "factored8" else test_amask.index_select(-1, perm)

    fn_actor_compiled = torch.compile(m_sm.actor_logits, backend="eager", fullgraph=True)
    fn_critic_compiled = torch.compile(m_sm.critic_values, backend="eager", fullgraph=True)

    with torch.no_grad():
        lg_o = m_sm.actor_logits(test_orig, test_mask_orig, test_amask)
        lg_m = m_sm.actor_logits(test_mir, test_mask_mir, test_amask_mir)
        vs_o, vh_o = m_sm.critic_values(test_orig, test_mask_orig)
        vs_m, vh_m = m_sm.critic_values(test_mir, test_mask_mir)

        # Compact path matches full path
        lg_c = m_sm.actor_logits(
            test_orig[:, :NUM_DYNAMIC_TOKENS, :],
            test_mask_orig[:, :NUM_DYNAMIC_TOKENS],
            test_amask,
            pads=test_orig[:, NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM],
        )
        vs_c, vh_c = m_sm.critic_values(
            test_orig[:, :NUM_DYNAMIC_TOKENS, :],
            test_mask_orig[:, :NUM_DYNAMIC_TOKENS],
            pads=test_orig[:, NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM],
        )
        # Fullgraph compiled static path matches eager sparse path
        lg_comp = fn_actor_compiled(test_orig, test_mask_orig, test_amask)
        vs_comp, vh_comp = fn_critic_compiled(test_orig, test_mask_orig)

    assert float((lg_o - lg_c).abs().max().item()) < 1e-6
    assert float((vs_o - vs_c).abs().max().item()) < 1e-6
    assert float((vh_o - vh_c).abs().max().item()) < 1e-6
    assert float((lg_o - lg_comp).abs().max().item()) < 1e-5
    assert float((vs_o - vs_comp).abs().max().item()) < 1e-5
    assert float((vh_o - vh_comp).abs().max().item()) < 1e-5

    assert float((lg_m - lg_o.index_select(-1, perm)).abs().max().item()) < 1e-4
    assert float((vs_m - vs_o).abs().max().item()) < 1e-4
    assert float((vh_m - vh_o).abs().max().item()) < 1e-4

    # 3) Verify seam weights boundary & symmetry properties + finite gradients through both eager & compiled
    w_s, p_flip, in_seam = compute_x_mirror_seam_weights(c_orig, seam_norm=50.0 / 4096.0)
    assert p_flip.tolist() == [True, True, True, False, False, False, False]
    assert in_seam.tolist() == [False, True, True, True, True, True, False]
    assert w_s[3].item() == pytest.approx(0.5, abs=1e-6)
    assert w_s[0].item() == pytest.approx(1.0, abs=1e-6)
    assert w_s[-1].item() == pytest.approx(0.0, abs=1e-6)

    m_sm.train()
    lg_g = m_sm.actor_logits(test_orig, test_mask_orig, test_amask)
    vs_g, vh_g = m_sm.critic_values(test_orig, test_mask_orig)
    (lg_g.clamp_min(-100.0).pow(2).mean() + vs_g.pow(2).mean() + vh_g.pow(2).mean()).backward()
    grads = [p.grad for p in m_sm.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_smooth_seam_aux_and_hl_gauss_consistency() -> None:
    """Smooth seam works identically across PPG aux, spatial aux, and HL-Gauss multi-head critic."""
    torch.manual_seed(31)
    cfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=1,
        ffn_dim=128,
        action_space="factored8",
        equivariant_x_mirror=True,
        smooth_x_mirror_seam=True,
        x_mirror_seam_uu=50.0,
        critic_type="hl_gauss",
        aux_critic_enabled=True,
        ppg_aux_enabled=True,
        actor_spatial_aux_enabled=True,
    )
    model = ActorCriticEntityTx(cfg).eval()
    ent = torch.randn((6, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    ent[:, 0, 0] = torch.tensor([-80.0, -25.0, 0.0, 25.0, 80.0, -10.0]) / 4096.0
    emask = torch.ones((6, ENTITY_COUNT), dtype=torch.uint8)
    amask = torch.ones((6, NUM_ACTIONS), dtype=torch.uint8)

    dyn_sign = build_dyn_x_mirror_sign(ENTITY_DIM)
    pad_sign = build_pad_x_mirror_sign(PAD_FEATURE_DIM)
    ent_mir = ent.clone()
    ent_mir[:, :NUM_DYNAMIC_TOKENS, :] *= dyn_sign
    ent_mir[:, NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM] *= pad_sign
    perm = torch.tensor(FACTORED8_X_MIRROR_PERM, dtype=torch.long)

    with torch.no_grad():
        lg = model.actor_logits(ent, emask, amask)
        lg_ppg, aux_v_lg, aux_v = model.actor_logits_and_aux_value(ent, emask, amask)
        lg_sp, sp_pred = model.actor_logits_and_spatial_aux(ent, emask, amask, trunk_grad_scale=0.5)
        torch.testing.assert_close(lg, lg_ppg, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(lg, lg_sp, atol=1e-6, rtol=0.0)

        vs, vh = model.critic_values(ent, emask)
        c_lg, vs2, vh2 = model.critic_logits_and_values(ent, emask)
        vs3, vh3, vsh, vl = model.critic_values_multi(ent, emask)
        assert c_lg is not None
        torch.testing.assert_close(vs, vs2, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(vh, vh2, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(vs, vs3, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(vh, vh3, atol=1e-6, rtol=0.0)

        # Equivariance / invariance on mirrored batch
        lg_m, aux_v_lg_m, aux_v_m = model.actor_logits_and_aux_value(ent_mir, emask, amask)
        _, sp_pred_m = model.actor_logits_and_spatial_aux(ent_mir, emask, amask)
        c_lg_m, vs_m, vh_m = model.critic_logits_and_values(ent_mir, emask)
        _, _, vsh_m, vl_m = model.critic_values_multi(ent_mir, emask)
        assert c_lg_m is not None
        torch.testing.assert_close(lg_m, lg.index_select(-1, perm), atol=1e-4, rtol=0.0)
        torch.testing.assert_close(aux_v_lg_m, aux_v_lg, atol=1e-4, rtol=0.0)
        torch.testing.assert_close(aux_v_m, aux_v, atol=1e-4, rtol=0.0)
        torch.testing.assert_close(sp_pred_m, sp_pred, atol=1e-4, rtol=0.0)
        torch.testing.assert_close(c_lg_m, c_lg, atol=1e-4, rtol=0.0)
        torch.testing.assert_close(vs_m, vs, atol=1e-4, rtol=0.0)
        torch.testing.assert_close(vh_m, vh, atol=1e-4, rtol=0.0)
        torch.testing.assert_close(vsh_m, vsh, atol=1e-4, rtol=0.0)
        torch.testing.assert_close(vl_m, vl, atol=1e-4, rtol=0.0)
