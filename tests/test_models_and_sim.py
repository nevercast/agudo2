from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rl.config import ModelConfig
from rl.models import (
    ActorCriticEntityTx,
    dormant_neuron_fraction,
    effective_feature_rank,
    sample_masked_gumbel_max,
)
from sim_core import (
    ENTITY_COUNT,
    ENTITY_DIM,
    NUM_ACTIONS,
    TERMINAL_TRUNCATED,
    ArenaSnapshot,
    make_sim_group,
)

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"


def test_entity_tx_decoupled_and_variable_lineup() -> None:
    cfg = ModelConfig()
    model = ActorCriticEntityTx(cfg)
    counts = model.parameter_counts()
    assert 1_800_000 <= counts["actor"] <= 2_500_000, f"Unexpected EntityTx2M actor size: {counts}"
    assert counts["actor"] > 0 and counts["critic"] > 0
    # Verify actor and critic share zero parameters
    actor_ids = {id(p) for p in model.actor_trunk.parameters()}
    critic_ids = {id(p) for p in model.critic_trunk.parameters()}
    assert actor_ids.isdisjoint(critic_ids)

    batch = 8
    entities = torch.randn(batch, ENTITY_COUNT, ENTITY_DIM)
    action_mask = torch.zeros(batch, NUM_ACTIONS, dtype=torch.uint8)
    action_mask[:, [6, 8, 10, 14, 18, 22]] = 1

    # Test variable masks matching 1v1, 2v2, and 3v3
    for valid_cars in (2, 4, 6):
        entity_mask = torch.ones(batch, ENTITY_COUNT, dtype=torch.uint8)
        if valid_cars == 2:
            entity_mask[:, [2, 3, 5, 6]] = 0
        elif valid_cars == 4:
            entity_mask[:, [3, 6]] = 0

        logits = model.actor_logits(entities, entity_mask, action_mask)
        actions, log_probs = sample_masked_gumbel_max(logits)
        v_sparse, v_shape = model.critic_values(entities, entity_mask)

        assert logits.shape == (batch, NUM_ACTIONS)
        assert actions.shape == (batch,) and actions.dtype == torch.int32
        assert log_probs.shape == (batch,) and torch.isfinite(log_probs).all()
        assert v_sparse.shape == (batch,) and v_shape.shape == (batch,)
        # Every sampled action MUST be legal according to action_mask!
        gathered_legal = action_mask.gather(1, actions.long().unsqueeze(-1)).squeeze(-1)
        assert (gathered_legal == 1).all()

    e_mask = torch.ones(batch, ENTITY_COUNT, dtype=torch.uint8)
    # Verify boost-pad cross-attention responds to pad state changes while dynamic tokens stay fixed
    e_pad_alt = entities.clone()
    e_pad_alt[:, 8:, 7] = 1.0 - e_pad_alt[:, 8:, 7]  # flip boost pad active flags
    logits_base = model.actor_logits(entities, e_mask, action_mask)
    logits_alt = model.actor_logits(e_pad_alt, e_mask, action_mask)
    assert (logits_base - logits_alt).abs().max().item() > 1e-4

    # Verify BF16 trunk + FP32 head interoperability (used on RTX 4090 CUDA Graph path)
    model_bf16 = ActorCriticEntityTx(cfg)
    model_bf16.actor_trunk = model_bf16.actor_trunk.to(dtype=torch.bfloat16)
    model_bf16.critic_trunk = model_bf16.critic_trunk.to(dtype=torch.bfloat16)
    logits_bf16 = model_bf16.actor_logits(entities.to(torch.bfloat16), e_mask, action_mask)
    vs_bf16, vh_bf16 = model_bf16.critic_values(entities.to(torch.bfloat16), e_mask)
    assert logits_bf16.dtype == torch.float32 and torch.isfinite(logits_bf16).all()
    assert vs_bf16.dtype == torch.float32 and vh_bf16.dtype == torch.float32


def test_plasticity_diagnostics() -> None:
    # Full-rank random features should have high effective rank & low dormant fraction
    x = torch.randn(256, 64)
    erank = effective_feature_rank(x)
    dorm = dormant_neuron_fraction(x)
    assert erank > 30.0
    assert dorm < 0.05

    # Rank-1 collapsed features should have effective rank ~ 1
    u = torch.randn(256, 1)
    v = torch.randn(1, 64)
    erank_low = effective_feature_rank(u @ v)
    assert erank_low < 1.1

    # Zeroed half-channels should report ~0.5 dormant fraction
    x_half = torch.randn(256, 64)
    x_half[:, :32] = 0.0
    assert abs(dormant_neuron_fraction(x_half) - 0.5) < 0.05


@pytest.mark.parametrize("team_size", [1, 2, 3])
def test_sim_core_python_zero_copy_and_determinism(team_size: int) -> None:
    g1, b1 = make_sim_group(
        num_arenas=4,
        team_size=team_size,
        base_seed=1337,
        num_threads=1,
        collision_meshes_dir=ASSETS_DIR,
        pin_memory=False,
    )
    g2, b2 = make_sim_group(
        num_arenas=4,
        team_size=team_size,
        base_seed=1337,
        num_threads=2,
        collision_meshes_dir=ASSETS_DIR,
        pin_memory=False,
    )
    g1.reset_all()
    g2.reset_all()

    assert torch.equal(b1.entities, b2.entities)
    assert torch.equal(b1.entity_mask, b2.entity_mask)
    assert torch.equal(b1.action_mask, b2.action_mask)

    model = ActorCriticEntityTx(ModelConfig()).eval()
    for _ in range(5):
        with torch.no_grad():
            logits = model.actor_logits(b1.entities, b1.entity_mask, b1.action_mask)
            actions = logits.argmax(dim=-1).to(torch.int32)
        b1.actions.copy_(actions)
        b2.actions.copy_(actions)

        g1.step_first_half_async()
        g2.step_first_half_async()
        assert g1.sync() == 0 and g2.sync() == 0

        g1.step_second_half_async()
        g2.step_second_half_async()
        bc1 = g1.sync()
        bc2 = g2.sync()
        assert bc1 == bc2
        assert torch.equal(b1.entities, b2.entities)
        assert torch.equal(b1.rewards, b2.rewards)
        assert torch.equal(b1.terminals, b2.terminals)

    # Verify ArenaSnapshot Python bytes round-trip + push_snapshots hook
    snap = g1.capture_snapshot(0)
    raw = snap.to_bytes()
    restored = ArenaSnapshot.from_bytes(raw)
    assert restored.to_bytes() == raw
    g1.push_snapshots([restored])
    g1.set_setter_weights([0.0, 0.0, 1.0])
    g1.reset_all()


def test_sim_core_python_truncation_bootstrap() -> None:
    g, b = make_sim_group(
        num_arenas=4,
        team_size=1,
        base_seed=77,
        num_threads=2,
        no_touch_seconds=0.2,
        collision_meshes_dir=ASSETS_DIR,
        pin_memory=False,
    )
    g.reset_all()
    b.actions.fill_(0)  # reverse away from kickoff ball

    boot_count = 0
    for _ in range(5):
        g.step_first_half_async()
        g.sync()
        g.step_second_half_async()
        boot_count = g.sync()
        if boot_count > 0:
            break

    assert boot_count == g.num_players
    assert (b.terminals == TERMINAL_TRUNCATED).all()
    assert torch.equal(b.boot_indices[:boot_count], torch.arange(g.num_players, dtype=torch.int32))
    # Pre-reset car was moving (boot_entities), post-reset kickoff car is stationary (entities)
    assert b.boot_entities[:boot_count, 0, 7].abs().min().item() > 1e-3
    assert b.entities[:, 0, 7].abs().max().item() < 1e-4


def test_hl_gauss_two_head_critic_fp32_bounds_and_persistent_buffers() -> None:
    """HLGaussTwoHeadCritic runs strictly FP32 inside bf16 autocast, keeps E[V] in [v_min, v_max],
    and registers bin_edges/bin_centers as persistent=False buffers."""
    from rl.models.heads import HLGaussTwoHeadCritic

    cfg = ModelConfig(
        d_model=32,
        n_heads=2,
        n_layers=1,
        ffn_dim=64,
        critic_type="hl_gauss",
        critic_hl_bins=51,
        critic_hl_vmin=-1.0,
        critic_hl_vmax=1.0,
        critic_hl_sigma_ratio=0.75,
        use_bf16=False,
    )
    model = ActorCriticEntityTx(cfg)
    assert isinstance(model.critic_head, HLGaussTwoHeadCritic)

    # persistent=False buffers must not appear in state_dict
    sd = model.state_dict()
    assert "critic_head.bin_edges" not in sd
    assert "critic_head.bin_centers" not in sd

    batch = 8
    entities = torch.randn(batch, ENTITY_COUNT, ENTITY_DIM)
    emask = torch.ones(batch, ENTITY_COUNT, dtype=torch.uint8)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits_s, v_s, v_h = model.critic_logits_and_values(entities, emask)
        v_s2, v_h2 = model.critic_values(entities, emask)
        probs = model.critic_head.target_probs(torch.tensor([-2.5, -1.0, 0.0, 0.42, 1.0, 3.0]))

    assert logits_s is not None
    assert logits_s.shape == (batch, 51)
    assert logits_s.dtype == torch.float32
    assert v_s.dtype == torch.float32 and v_h.dtype == torch.float32
    assert torch.isfinite(logits_s).all() and torch.isfinite(v_s).all() and torch.isfinite(v_h).all()
    assert (v_s >= -1.0 - 1e-6).all() and (v_s <= 1.0 + 1e-6).all()
    assert torch.equal(v_s, v_s2) and torch.equal(v_h, v_h2)
    assert probs.dtype == torch.float32
    assert torch.allclose(probs.sum(dim=-1), torch.ones(6), atol=1e-5)

    # BF16 trunk + FP32 HL-Gauss head interoperability
    model.critic_trunk = model.critic_trunk.to(dtype=torch.bfloat16)
    logits_b, vs_b, vh_b = model.critic_logits_and_values(entities.to(torch.bfloat16), emask)
    assert logits_b is not None and logits_b.dtype == torch.float32
    assert vs_b.dtype == torch.float32 and vh_b.dtype == torch.float32
    assert torch.isfinite(vs_b).all()

    # Scalar critic returns logits_s=None
    scalar_model = ActorCriticEntityTx(ModelConfig(d_model=32, n_heads=2, n_layers=1, ffn_dim=64))
    s_logits, s_vs, s_vh = scalar_model.critic_logits_and_values(entities, emask)
    assert s_logits is None and s_vs.shape == (batch,) and s_vh.shape == (batch,)


def test_ffn_dormant_detection_and_redo_inplace_data_ptr_and_adam_zeroing() -> None:
    """FFN fc1->SiLU diagnostics detect synthetic dead neurons; ReDo mutates weights & AdamW
    moments strictly in-place (preserving data_ptr) and leaves surviving units untouched."""
    from rl.models.diagnostics import ffn_dormant_neuron_fraction, recycle_dormant_ffn_neurons

    torch.manual_seed(123)
    cfg = ModelConfig(d_model=32, n_heads=2, n_layers=2, ffn_dim=32, use_bf16=False)
    model = ActorCriticEntityTx(cfg)
    opt = torch.optim.AdamW(
        list(model.critic_trunk.parameters()) + list(model.critic_head.parameters()), lr=1e-3
    )

    entities = torch.randn(16, ENTITY_COUNT, ENTITY_DIM)
    emask = torch.ones(16, ENTITY_COUNT, dtype=torch.uint8)
    # Run 2 AdamW steps so exp_avg and exp_avg_sq are populated and nonzero
    for _ in range(2):
        opt.zero_grad()
        vs, vh = model.critic_values(entities, emask)
        (vs.pow(2).mean() + vh.pow(2).mean()).backward()
        opt.step()

    blk0 = model.critic_trunk.blocks[0]
    dead_idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    alive_idx = torch.arange(4, 32, dtype=torch.long)
    with torch.no_grad():
        blk0.fc1.weight.index_fill_(0, dead_idx, 0.0)
        # Ensure nonzero AdamW moments on both dead and alive indices before ReDo
        opt.state[blk0.fc1.weight]["exp_avg"].fill_(0.5)
        opt.state[blk0.fc1.weight]["exp_avg_sq"].fill_(0.25)
        opt.state[blk0.fc2.weight]["exp_avg"].fill_(0.5)
        opt.state[blk0.fc2.weight]["exp_avg_sq"].fill_(0.25)

    with torch.no_grad():
        _, ffn_acts = model.critic_trunk(entities, emask, collect_ffn_activations=True)
    assert len(ffn_acts) == 2
    drm_ffn = ffn_dormant_neuron_fraction(ffn_acts, tau=0.025)
    assert drm_ffn >= 4.0 / 64.0 - 1e-6

    fc1_ptr = blk0.fc1.weight.data_ptr()
    fc2_ptr = blk0.fc2.weight.data_ptr()
    m1_ptr = opt.state[blk0.fc1.weight]["exp_avg"].data_ptr()
    v1_ptr = opt.state[blk0.fc1.weight]["exp_avg_sq"].data_ptr()
    m2_ptr = opt.state[blk0.fc2.weight]["exp_avg"].data_ptr()
    v2_ptr = opt.state[blk0.fc2.weight]["exp_avg_sq"].data_ptr()

    alive_fc1_before = blk0.fc1.weight[alive_idx].detach().clone()
    alive_fc2_before = blk0.fc2.weight[:, alive_idx].detach().clone()

    stats = recycle_dormant_ffn_neurons(model.critic_trunk, opt, ffn_acts, tau=0.025)
    assert stats["recycled_neurons"] >= 4.0

    # Strict CUDA-graph safety: all tensor data_ptrs unchanged
    assert blk0.fc1.weight.data_ptr() == fc1_ptr
    assert blk0.fc2.weight.data_ptr() == fc2_ptr
    assert opt.state[blk0.fc1.weight]["exp_avg"].data_ptr() == m1_ptr
    assert opt.state[blk0.fc1.weight]["exp_avg_sq"].data_ptr() == v1_ptr
    assert opt.state[blk0.fc2.weight]["exp_avg"].data_ptr() == m2_ptr
    assert opt.state[blk0.fc2.weight]["exp_avg_sq"].data_ptr() == v2_ptr

    # Recycled units re-initialized in fc1, zeroed in fc2, and AdamW moments zeroed
    assert blk0.fc1.weight[dead_idx].abs().sum().item() > 0.0
    assert blk0.fc2.weight[:, dead_idx].abs().max().item() == 0.0
    assert opt.state[blk0.fc1.weight]["exp_avg"][dead_idx].abs().max().item() == 0.0
    assert opt.state[blk0.fc1.weight]["exp_avg_sq"][dead_idx].abs().max().item() == 0.0
    assert opt.state[blk0.fc2.weight]["exp_avg"][:, dead_idx].abs().max().item() == 0.0
    assert opt.state[blk0.fc2.weight]["exp_avg_sq"][:, dead_idx].abs().max().item() == 0.0

    # Non-dormant units untouched
    from rl.models.diagnostics import dormant_neuron_mask

    mask0 = dormant_neuron_mask(ffn_acts[0], tau=0.025)
    surv = (~mask0).nonzero(as_tuple=False).squeeze(-1)
    assert surv.numel() > 0
    assert opt.state[blk0.fc1.weight]["exp_avg"][surv].min().item() == pytest.approx(0.5)
    assert opt.state[blk0.fc2.weight]["exp_avg"][:, surv].min().item() == pytest.approx(0.5)
    # Check that originally-alive units that were not dormant kept exact weights
    surv_in_alive = [int(i) - 4 for i in surv.tolist() if int(i) >= 4]
    if surv_in_alive:
        idx_rel = torch.tensor(surv_in_alive, dtype=torch.long)
        idx_abs = idx_rel + 4
        assert torch.equal(blk0.fc1.weight[idx_abs], alive_fc1_before[idx_rel])
        assert torch.equal(blk0.fc2.weight[:, idx_abs], alive_fc2_before[:, idx_rel])
