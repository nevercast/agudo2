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
from rl.models.entity_tx import NUM_DYNAMIC_TOKENS, PAD_FEATURE_DIM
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
