"""Tests for MuZeroSearchFrontend (Sampled / Action90 Gumbel MuZero test-time wrapper) and H2H harness."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rl.config import ModelConfig
from rl.distill.search_frontend import (
    MuZeroFrontendConfig,
    MuZeroSearchFrontend,
    _propose_factored8_candidates,
)
from rl.models import (
    ActorCriticEntityTx,
    FACTORED_TOTAL_LOGITS,
    factored_active_axis_mask,
    greedy_factored_controls,
)
from rl.zoo.bundle import save_checkpoint_bundle
from scripts.eval_muzero_search_h2h import run_muzero_search_h2h
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, make_sim_group

REPO_ROOT = Path(__file__).resolve().parents[1]
GEN4_4B_BUNDLE = REPO_ROOT / "runs" / "checkpoints" / "gen4_4b_final"


def test_propose_factored8_candidates_preserves_half_bins_and_exact_joint_log_prior() -> None:
    torch.manual_seed(7)
    bsz = 4
    logits = torch.zeros((bsz, FACTORED_TOTAL_LOGITS), dtype=torch.float32)
    # Strongly prefer steer=+0.5 (head 1, bin 3 -> index 3+3=6) and throttle=+1 (head 0, bin 2 -> idx 2)
    logits[:, 2] = 4.0
    logits[:, 6] = 4.0
    logits[:, 24] = -1e9  # jump=1 masked illegal

    ent = torch.zeros((bsz, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    ent[:, 0, 19] = 1.0  # on_ground=True -> steer/throttle/hb active, pitch/yaw/roll inactive
    ent[:, 0, 18] = 0.5  # has_boost=True
    am = torch.ones((bsz, NUM_ACTIONS), dtype=torch.uint8)
    am[:, 32] = 0  # disallow jump

    act_m = factored_active_axis_mask(ent, am)
    ctrls, log_priors, valid = _propose_factored8_candidates(
        logits, act_m, num_candidates=8, proposal_temp=1.5
    )

    _, greedy_c = greedy_factored_controls(logits)
    assert ctrls.shape == (bsz, 8, 8)
    assert log_priors.shape == (bsz, 8)
    assert valid.shape == (bsz, 8)

    # Slot 0 is exact greedy action, preserving steer=+0.5 half-bin
    assert torch.allclose(ctrls[:, 0], greedy_c, atol=1e-6)
    assert torch.allclose(ctrls[:, 0, 1], torch.full((bsz,), 0.5))
    assert bool(valid[:, 0].all())
    # Jump is masked illegal -> every valid candidate has jump == 0
    assert torch.all(ctrls[valid][:, 5] == 0.0)
    # Distinctness on active axes
    for b in range(bsz):
        n_v = int(valid[b].sum().item())
        assert n_v >= 2
        uniq = {tuple(ctrls[b, k].tolist()) for k in range(n_v)}
        assert len(uniq) == n_v
        # Slot 0 has highest true log-prior among all sampled candidates
        assert float(log_priors[b, 0]) >= float(log_priors[b, :n_v].max()) - 1e-5


def test_muzero_frontend_reaches_2s_lookahead_and_monotonic_q_gain(tmp_path: Path) -> None:
    torch.manual_seed(11)
    mcfg = ModelConfig(d_model=64, n_heads=4, n_layers=1, ffn_dim=128, action_space="factored8")
    model = ActorCriticEntityTx(mcfg)
    bundle = tmp_path / "tiny_bundle"
    save_checkpoint_bundle(bundle, model, step=1, iteration=1, run_name="tiny-test")

    grp, buf = make_sim_group(
        num_arenas=2,
        team_size=1,
        base_seed=101,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        collision_meshes_dir=REPO_ROOT / "assets",
        use_direct_controls=True,
    )
    grp.reset_all()
    snaps = [grp.capture_snapshot(0), grp.capture_snapshot(1)]
    blue_idx = torch.tensor([0, 2], dtype=torch.long)

    for mode in ("sampled_factored8", "action90"):
        fcfg = MuZeroFrontendConfig(
            bundle_path=str(bundle),
            action_mode=mode,
            num_candidates=8,
            num_simulations=32,
            edge_steps=10,  # 0.667s/edge -> depth 3 = 2.00s
            proposal_temp=1.5,
            max_batch_roots=2,
            sim_threads=2,
            device="cpu",
            seed=42,
        )
        fe = MuZeroSearchFrontend(fcfg)
        ctrls, diag = fe.act_batch(
            snaps, [0, 0], buf.entities[blue_idx], buf.entity_mask[blue_idx], buf.action_mask[blue_idx]
        )
        assert ctrls.shape == (2, 8)
        assert torch.isfinite(ctrls).all()
        assert diag["expected_q_gain"] >= -1e-6
        if mode == "sampled_factored8":
            # K=8 slots with 11+ visits to winning root child guarantees depth >= 3 (2.00s) even on uniform random weights
            assert diag["max_tree_depth"] >= 3.0
            assert diag["max_lookahead_s"] >= 1.99
        else:
            # Uniform untrained action90 spreads 10 child visits across 36 legal actions (depth >= 2)
            assert diag["max_tree_depth"] >= 2.0
            assert diag["max_lookahead_s"] >= 1.30


def test_eval_muzero_search_h2h_smoke(tmp_path: Path) -> None:
    torch.manual_seed(19)
    mcfg = ModelConfig(d_model=64, n_heads=4, n_layers=1, ffn_dim=128, action_space="factored8")
    model = ActorCriticEntityTx(mcfg)
    bundle = tmp_path / "tiny_4b"
    save_checkpoint_bundle(bundle, model, step=1, iteration=1, run_name="tiny-4b")

    fcfg = MuZeroFrontendConfig(
        bundle_path=str(bundle),
        action_mode="sampled_factored8",
        num_candidates=4,
        num_simulations=8,
        edge_steps=2,
        proposal_temp=1.5,
        max_batch_roots=2,
        sim_threads=2,
        device="cpu",
        seed=7,
    )
    rep = run_muzero_search_h2h(
        bundle=str(bundle),
        opp_spec=str(bundle),
        frontend_cfg=fcfg,
        seed_pairs=1,
        regulation_seconds=2.0,
        progress_every_steps=0,
        sim_threads=2,
    )
    assert rep["games"] == 2
    assert rep["search_telemetry"]["search_steps"] == 30
    assert rep["search_telemetry"]["mean_tree_depth"] >= 2.0


@pytest.mark.skipif(not GEN4_4B_BUNDLE.is_dir(), reason="gen4_4b_final checkpoint not present locally")
def test_gen4_4b_muzero_frontend_2s_lookahead_single_step() -> None:
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=1,
        base_seed=42,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        collision_meshes_dir=REPO_ROOT / "assets",
        use_direct_controls=True,
    )
    grp.reset_all()
    fcfg = MuZeroFrontendConfig(
        bundle_path=str(GEN4_4B_BUNDLE),
        action_mode="sampled_factored8",
        num_candidates=8,
        num_simulations=32,
        edge_steps=10,
        search_gamma=0.9965,
        proposal_temp=1.5,
        max_batch_roots=1,
        sim_threads=4,
        device="cpu",
        seed=42,
    )
    fe = MuZeroSearchFrontend(fcfg)
    ctrls, diag = fe.act_batch(
        [grp.capture_snapshot(0)], [0], buf.entities[:1], buf.entity_mask[:1], buf.action_mask[:1]
    )
    assert ctrls.shape == (1, 8)
    assert torch.isfinite(ctrls).all()
    assert diag["expected_q_gain"] >= -1e-6
    assert diag["max_lookahead_s"] >= 1.99
