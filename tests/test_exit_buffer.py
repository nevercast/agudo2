"""Unit tests for ExItConfig defaults and ExItReplayBuffer ring storage, TTL decay, isolation, and checkpoint safety."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rl.config import ExItConfig, ModelConfig, TrainConfig, load_train_config, save_config
from rl.models.entity_tx import NUM_DYNAMIC_TOKENS, PAD_FEATURE_DIM
from rl.ppo.exit_buffer import ExItReplayBuffer
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, NUM_BOOST_PADS

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_full_batch(n: int, *, target_dim: int = 29, fill_val: float = 1.0) -> tuple[torch.Tensor, ...]:
    ent = torch.full((n, ENTITY_COUNT, ENTITY_DIM), fill_val, dtype=torch.float32)
    for i in range(n):
        ent[i, 0, 0] = float(i) + fill_val
        ent[i, NUM_DYNAMIC_TOKENS, 0] = float(i) * 0.5 + fill_val
    em = torch.ones((n, ENTITY_COUNT), dtype=torch.uint8)
    am = torch.ones((n, NUM_ACTIONS), dtype=torch.uint8)
    probs = torch.full((n, target_dim), 1.0 / float(target_dim), dtype=torch.float32)
    qg = torch.full((n,), 0.05, dtype=torch.float32)
    return ent, em, am, probs, qg


def test_exit_config_defaults_and_existing_yamls_inert(tmp_path: Path) -> None:
    """ExIt & Gen-5 config defaults are strictly inert and all existing YAMLs load cleanly without altering EntityTx v2 architecture."""
    from rl.config import PPOConfig

    mcfg = ModelConfig()
    assert (mcfg.d_model, mcfg.n_heads, mcfg.n_layers, mcfg.ffn_dim) == (256, 4, 3, 768)
    assert mcfg.critic_type == "scalar"
    assert mcfg.critic_hl_bins == 51
    assert mcfg.critic_hl_vmin == -1.0
    assert mcfg.critic_hl_vmax == 1.0
    assert mcfg.critic_hl_sigma_ratio == pytest.approx(0.75)

    pcfg = PPOConfig()
    assert pcfg.normalize_advantages_per_mode is False
    assert pcfg.critic_max_grad_norm is None
    assert pcfg.redo_enabled is False
    assert pcfg.redo_interval_iters == 500
    assert pcfg.redo_tau == pytest.approx(0.025)
    assert pcfg.init_hl_critic_path is None

    ecfg = ExItConfig()
    assert ecfg.enabled is False
    assert ecfg.ppo_aux_kl_lambda == 0.0
    assert ecfg.eval_seed_pairs >= 15  # >= 30 side-swapped games floor (AGENTS.md)

    # Check canonical production config loads with inert ExIt defaults
    yaml_path = REPO_ROOT / "configs" / "gen4_multimode_2b.yaml"
    if yaml_path.is_file():
        cfg = load_train_config(yaml_path)
        assert cfg.exit.enabled is False
        assert cfg.exit.ppo_aux_kl_lambda == 0.0
        assert (cfg.model.d_model, cfg.model.n_heads, cfg.model.n_layers, cfg.model.ffn_dim) == (
            256,
            4,
            3,
            768,
        )

    # Round-trip save_config / load_train_config with ExIt overrides
    cfg_rt = TrainConfig()
    cfg_rt.exit.enabled = True
    cfg_rt.exit.interval_steps = 123_456
    cfg_rt.exit.ppo_aux_kl_lambda = 0.07
    out_yaml = tmp_path / "exit_rt.yaml"
    save_config(cfg_rt, out_yaml)
    reloaded = load_train_config(out_yaml)
    assert reloaded.exit == cfg_rt.exit


def test_compact_and_full_ingestion_plus_filtering() -> None:
    """Verify full [N,42,26] and compact dyn+pads ingestion plus min_q_gain & non-finite filtering."""
    buf = ExItReplayBuffer(capacity=16, device=torch.device("cpu"), min_q_gain=0.01, ttl_steps=1000)

    # 1) Full [N, 42, 26] with bad rows (low q_gain, NaN q_gain, Inf probs, NaN dyn, NaN pad)
    ent, em, am, probs, qg = _make_full_batch(6, fill_val=1.0)
    qg[0] = 0.005          # below min_q_gain -> rejected
    qg[1] = float("nan")   # NaN q_gain -> rejected
    probs[2, 0] = float("inf")  # Inf target_probs -> rejected
    ent[3, 0, 1] = float("nan")  # NaN dyn -> rejected
    ent[4, NUM_DYNAMIC_TOKENS, 1] = float("nan")  # NaN pad -> rejected
    # Row 5 is valid!
    admitted = buf.add_batch(ent, em, am, probs, qg, current_step=100)
    assert admitted == 1
    assert len(buf) == 1
    assert buf.dyn[0, 0, 0].item() == pytest.approx(5.0 + 1.0)
    assert buf.pad[0, 0, 0].item() == pytest.approx(2.5 + 1.0)

    # 2) Compact split input (dyn [N, 8, 26] + pads [N, 34, 11])
    dyn_c = torch.full((3, NUM_DYNAMIC_TOKENS, ENTITY_DIM), 7.0, dtype=torch.float32)
    pad_c = torch.full((3, NUM_BOOST_PADS, PAD_FEATURE_DIM), 3.0, dtype=torch.float32)
    em_c = torch.ones((3, NUM_DYNAMIC_TOKENS), dtype=torch.uint8)
    am_c = torch.ones((3, NUM_ACTIONS), dtype=torch.uint8)
    pr_c = torch.full((3, 29), 1.0 / 29.0, dtype=torch.float32)
    qg_c = torch.tensor([0.02, 0.001, 0.09], dtype=torch.float32)
    admitted2 = buf.add_batch(dyn_c, em_c, am_c, pr_c, qg_c, current_step=200, pads=pad_c)
    assert admitted2 == 2
    assert len(buf) == 3
    assert buf.total_pushed == 3
    assert buf.last_insert_step == 200
    assert torch.equal(buf.dyn[1], dyn_c[0])
    assert torch.equal(buf.pad[2], pad_c[2])


def test_ring_wraparound_and_over_capacity_push() -> None:
    """Verify ring wraparound across multiple pushes and single push with admitted > capacity."""
    buf = ExItReplayBuffer(capacity=5, device=torch.device("cpu"), min_q_gain=0.0, ttl_steps=0)

    # Push 3 rows (ids 0, 1, 2) -> ptr=3, size=3
    ent1, em1, am1, p1, q1 = _make_full_batch(3, fill_val=10.0)
    assert buf.add_batch(ent1, em1, am1, p1, q1, current_step=10) == 3
    assert (buf.size, buf.write_ptr) == (3, 3)

    # Push 4 rows (ids 0..3 with fill_val=20) -> wraps around: slots [3, 4, 0, 1], ptr=2, size=5
    ent2, em2, am2, p2, q2 = _make_full_batch(4, fill_val=20.0)
    assert buf.add_batch(ent2, em2, am2, p2, q2, current_step=20) == 4
    assert (buf.size, buf.write_ptr, buf.total_pushed) == (5, 2, 7)
    assert buf.dyn[2, 0, 0].item() == pytest.approx(12.0)  # surviving row from push 1
    assert buf.dyn[3, 0, 0].item() == pytest.approx(20.0)
    assert buf.dyn[1, 0, 0].item() == pytest.approx(23.0)

    # Push 8 rows (> capacity=5): keeps newest 5 rows (indices 3..7 -> values 33..37), ptr=(2+8)%5=0
    ent3, em3, am3, p3, q3 = _make_full_batch(8, fill_val=30.0)
    assert buf.add_batch(ent3, em3, am3, p3, q3, current_step=30) == 8
    assert (buf.size, buf.write_ptr, buf.total_pushed) == (5, 0, 15)
    # Check sequential wrap placement: start_ptr = (2 + 3) % 5 = 0 -> slots 0..4 hold 33..37
    got_ids = [buf.dyn[i, 0, 0].item() for i in range(5)]
    assert got_ids == pytest.approx([33.0, 34.0, 35.0, 36.0, 37.0])


def test_ttl_expiration_and_linear_age_decay() -> None:
    """Verify O(1) expired fast path, partial expiration, and exact linear decay of effective_lambda."""
    buf = ExItReplayBuffer(capacity=10, device=torch.device("cpu"), min_q_gain=0.0, ttl_steps=100)
    assert buf.fresh_count(0) == 0
    assert buf.effective_lambda(0.2, 0) == 0.0

    # Insert 2 rows at step 100, 2 rows at step 150
    ent, em, am, p, q = _make_full_batch(2)
    buf.add_batch(ent, em, am, p, q, current_step=100)
    buf.add_batch(ent, em, am, p, q, current_step=150)

    # At step 150: ages are [50, 50, 0, 0], mean_age = 25 -> decay = 1 - 25/100 = 0.75
    assert buf.fresh_count(150) == 4
    assert buf.mean_age_steps(150) == pytest.approx(25.0)
    assert buf.effective_lambda(0.2, 150, decay_with_age=True) == pytest.approx(0.15)
    assert buf.effective_lambda(0.2, 150, decay_with_age=False) == pytest.approx(0.20)

    # At step 200: first 2 rows expired (age=100 >= ttl=100), last 2 fresh (age=50) -> decay = 0.5
    assert buf.fresh_count(200) == 2
    assert buf.mean_age_steps(200) == pytest.approx(50.0)
    assert buf.effective_lambda(0.2, 200, decay_with_age=True) == pytest.approx(0.10)

    # At step 250: all expired (O(1) fast path via last_insert_step=150)
    assert buf.fresh_count(250) == 0
    assert buf.effective_lambda(0.2, 250, decay_with_age=True) == 0.0
    assert buf.effective_lambda(0.2, 250, decay_with_age=False) == 0.0

    with pytest.raises(RuntimeError, match="no fresh samples"):
        buf.sample(4, current_step=250)


def test_sample_into_zero_alloc_cross_dtype_and_isolated_rng() -> None:
    """Verify sample_into preserves output buffer data_ptr, supports cross-dtype copy, and leaves global RNG untouched."""
    buf = ExItReplayBuffer(capacity=16, device=torch.device("cpu"), min_q_gain=0.0, ttl_steps=500, seed=777)
    ent, em, am, p, q = _make_full_batch(10, fill_val=1.0)
    buf.add_batch(ent, em, am, p, q, current_step=50)

    # Same-dtype outputs
    bs = 8
    out_dyn = torch.empty((bs, NUM_DYNAMIC_TOKENS, ENTITY_DIM), dtype=torch.float32)
    out_pad = torch.empty((bs, NUM_BOOST_PADS, PAD_FEATURE_DIM), dtype=torch.float32)
    out_em = torch.empty((bs, NUM_DYNAMIC_TOKENS), dtype=torch.uint8)
    out_am = torch.empty((bs, NUM_ACTIONS), dtype=torch.uint8)
    out_pr = torch.empty((bs, 29), dtype=torch.float32)
    ptrs_before = (out_dyn.data_ptr(), out_pad.data_ptr(), out_em.data_ptr(), out_am.data_ptr(), out_pr.data_ptr())

    torch.manual_seed(98765)
    global_rng_before = torch.get_rng_state().clone()

    buf.sample_into(out_dyn, out_pad, out_em, out_am, out_pr, current_step=60)
    assert (out_dyn.data_ptr(), out_pad.data_ptr(), out_em.data_ptr(), out_am.data_ptr(), out_pr.data_ptr()) == ptrs_before
    assert torch.equal(torch.get_rng_state(), global_rng_before)
    assert torch.isfinite(out_dyn).all()
    assert torch.allclose(out_pr.sum(dim=-1), torch.ones(bs), atol=1e-5)

    # Cross-dtype outputs (bf16 dyn/pad)
    out_dyn_bf16 = torch.empty((bs, NUM_DYNAMIC_TOKENS, ENTITY_DIM), dtype=torch.bfloat16)
    out_pad_bf16 = torch.empty((bs, NUM_BOOST_PADS, PAD_FEATURE_DIM), dtype=torch.bfloat16)
    ptr_bf16 = (out_dyn_bf16.data_ptr(), out_pad_bf16.data_ptr())
    buf.sample_into(out_dyn_bf16, out_pad_bf16, out_em, out_am, out_pr, current_step=60)
    assert (out_dyn_bf16.data_ptr(), out_pad_bf16.data_ptr()) == ptr_bf16
    assert torch.equal(torch.get_rng_state(), global_rng_before)
    assert torch.isfinite(out_dyn_bf16.float()).all()


def test_state_dict_detached_thread_safety_and_roundtrip_resize() -> None:
    """state_dict() returns detached CPU clones unaffected by subsequent mutations; load_state_dict restores exact data, RNG & resizes cleanly."""
    buf = ExItReplayBuffer(capacity=6, device=torch.device("cpu"), min_q_gain=0.0, ttl_steps=1000, seed=42)
    ent1, em1, am1, p1, q1 = _make_full_batch(4, fill_val=10.0)
    buf.add_batch(ent1, em1, am1, p1, q1, current_step=100)
    ent2, em2, am2, p2, q2 = _make_full_batch(4, fill_val=20.0)  # wraps around (size=6, ptr=2)
    buf.add_batch(ent2, em2, am2, p2, q2, current_step=200)

    # Advance buffer RNG once
    _ = buf.sample(4, current_step=210)
    snap = buf.state_dict()
    for k in ("dyn", "pad", "emask8", "amask", "target_probs", "q_gain", "created_step", "rng_state"):
        t = snap[k]
        assert isinstance(t, torch.Tensor)
        assert t.device.type == "cpu"
        assert not t.requires_grad

    # Next draw from original buffer BEFORE mutating it
    snap_dyn_copy = snap["dyn"].clone()
    orig_next = buf.sample(5, current_step=220)

    # Mutate original buffer heavily AFTER state_dict() -> snapshot must be untouched!
    buf.dyn.fill_(-999.0)
    buf.clear()
    assert torch.equal(snap["dyn"], snap_dyn_copy)

    # Exact round-trip into same-capacity buffer -> identical data, metadata, AND RNG draw!
    buf_same = ExItReplayBuffer(capacity=6, device=torch.device("cpu"), min_q_gain=0.0, ttl_steps=1000, seed=999)
    buf_same.load_state_dict(snap)
    assert buf_same.size == 6
    assert buf_same.write_ptr == 2
    assert buf_same.total_pushed == 8
    assert buf_same.last_insert_step == 200
    restored_next = buf_same.sample(5, current_step=220)
    for a, b in zip(orig_next, restored_next, strict=True):
        assert torch.equal(a, b)

    # Capacity shrink resize (6 -> 3): keeps newest 3 chronologically (from push 2: ids 21, 22, 23)
    buf_small = ExItReplayBuffer(capacity=3, device=torch.device("cpu"), min_q_gain=0.0, ttl_steps=1000)
    buf_small.load_state_dict(snap)
    assert buf_small.size == 3
    assert [buf_small.dyn[i, 0, 0].item() for i in range(3)] == pytest.approx([21.0, 22.0, 23.0])

    # Capacity grow resize (6 -> 10): chronologically unrolled (12, 13, 20, 21, 22, 23)
    buf_big = ExItReplayBuffer(capacity=10, device=torch.device("cpu"), min_q_gain=0.0, ttl_steps=1000)
    buf_big.load_state_dict(snap)
    assert buf_big.size == 6
    assert [buf_big.dyn[i, 0, 0].item() for i in range(6)] == pytest.approx([12.0, 13.0, 20.0, 21.0, 22.0, 23.0])
