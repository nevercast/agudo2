"""Unit tests for the safe eased-on actor spatial physics auxiliary head."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.config import ModelConfig, PPOConfig
from rl.models import ActorCriticEntityTx
from rl.models.heads import extract_spatial_physics_targets
from rl.ppo.learner import PPOLearner
from rl.zoo.bundle import load_checkpoint_bundle, save_checkpoint_bundle


def _fake_entities(batch_size: int, *, include_opp: bool = True, opp_demoed: bool = False) -> torch.Tensor:
    torch.manual_seed(1234)
    ent = torch.zeros((batch_size, 42, 26), dtype=torch.float32)
    # Alive ego at slot 0
    ent[:, 0, 0] = torch.linspace(-0.5, 0.5, batch_size)
    ent[:, 0, 1] = -0.3
    ent[:, 0, 2] = 0.05
    ent[:, 0, 21] = 0.0  # alive
    # Ball at slot 1
    ent[:, 1, 0] = torch.linspace(-0.8, 0.8, batch_size)
    ent[:, 1, 1] = torch.linspace(-0.9, 0.9, batch_size)
    ent[:, 1, 2] = torch.linspace(0.05, 0.85, batch_size)
    ent[:, 1, 7] = torch.linspace(-2.0, 2.0, batch_size)
    ent[:, 1, 21] = torch.linspace(0.1, 0.9, batch_size)
    ent[:, 1, 22] = torch.linspace(0.05, 0.7, batch_size)
    if include_opp:
        ent[:, 4, 0] = 0.25
        ent[:, 4, 1] = -0.25
        ent[:, 4, 2] = 0.10
        ent[:, 4, 21] = 1.0 if opp_demoed else 0.0
    return ent


def test_spatial_physics_targets_exact_and_demo_fallback() -> None:
    ent = torch.zeros((2, 42, 26), dtype=torch.float32)
    # Row 0: ball at (0, 0, 1022 -> 0.5) -> dist to own goal (0, -5120, 0) = sqrt(5120^2 + 1022^2) / 10240
    ent[0, 1, 2] = 0.5
    ent[0, 1, 7] = -2.6087  # vel_to_own = +1.0
    ent[0, 1, 21] = 0.6
    ent[0, 1, 22] = 0.25
    # Alive opponent at (0, 0, 1022 -> 0.5) -> opp_dist_to_ball == 0.0
    ent[0, 4, 2] = 0.5
    ent[0, 4, 21] = 0.0

    # Row 1: demoed opponent only -> fallback opp_dist_to_ball == 0.5
    ent[1, 1, 2] = 0.0
    ent[1, 4, 0] = 0.4
    ent[1, 4, 21] = 1.0

    tgt = extract_spatial_physics_targets(ent)
    expected_d_own = math.sqrt(5120.0**2 + 1022.0**2) / 10240.0
    assert tgt.shape == (2, 6)
    assert tgt[0, 0].item() == pytest.approx(0.5, abs=1e-5)
    assert tgt[0, 1].item() == pytest.approx(expected_d_own, abs=1e-4)
    assert tgt[0, 2].item() == pytest.approx(0.0, abs=1e-3)
    assert tgt[0, 3].item() == pytest.approx(0.25, abs=1e-5)
    assert tgt[0, 4].item() == pytest.approx(1.0, abs=1e-4)
    assert tgt[0, 5].item() == pytest.approx(0.6, abs=1e-5)
    assert tgt[1, 2].item() == pytest.approx(0.5, abs=1e-5)


def test_spatial_aux_default_is_completely_inert() -> None:
    mcfg = ModelConfig()
    pcfg = PPOConfig(spatial_aux_enabled=False, compile_learner=False, use_learner_cuda_graph=False)
    assert not mcfg.actor_spatial_aux_enabled
    assert not pcfg.spatial_aux_enabled
    model = ActorCriticEntityTx(mcfg)
    assert model.actor_aux_spatial_head is None
    learner = PPOLearner(model, pcfg, device=torch.device("cpu"))
    assert learner.spatial_aux_optimizer is None


def test_spatial_aux_zero_trunk_shock_warmup_and_smooth_ramp() -> None:
    mcfg = ModelConfig(
        d_model=64,
        n_heads=2,
        n_layers=1,
        ffn_dim=128,
        use_bf16=False,
        actor_spatial_aux_enabled=True,
        actor_spatial_aux_hidden_dim=32,
    )
    pcfg = PPOConfig(
        actor_lr=1e-4,
        critic_lr=1e-4,
        critic_warmup_steps=100,
        spatial_aux_enabled=True,
        spatial_aux_n_pi=2,
        spatial_aux_e_aux=2,
        spatial_aux_samples_per_iter=64,
        spatial_aux_minibatch_size=32,
        spatial_aux_head_warmup_steps=1000,
        spatial_aux_ramp_steps=1000,
        spatial_aux_coef=0.08,
        spatial_aux_beta_clone=1.5,
        compile_learner=False,
        use_learner_cuda_graph=False,
        use_bf16=False,
    )
    model = ActorCriticEntityTx(mcfg)
    assert model.actor_aux_spatial_head is not None
    learner = PPOLearner(model, pcfg, device=torch.device("cpu"))

    # Schedule boundary verification
    assert learner.spatial_aux_trunk_scale_at(100) == pytest.approx(0.0)
    assert learner.spatial_aux_trunk_scale_at(1099) == pytest.approx(0.0)
    assert learner.spatial_aux_trunk_scale_at(1600) == pytest.approx(0.5)
    assert learner.spatial_aux_trunk_scale_at(3000) == pytest.approx(1.0)

    ent = _fake_entities(64)
    emask = torch.ones((64, 42), dtype=torch.uint8)
    amask = torch.ones((64, 90), dtype=torch.uint8)

    # Record initial snapshots of actor trunk + actor head + spatial head
    trunk_before = {k: v.detach().clone() for k, v in model.actor_trunk.state_dict().items()}
    actor_head_before = {k: v.detach().clone() for k, v in model.actor_head.state_dict().items()}
    spatial_head_before = {
        k: v.detach().clone() for k, v in model.actor_aux_spatial_head.state_dict().items()
    }

    # Push sample into buffer and run phase DURING head warmup (timesteps=500 -> scale=0.0)
    learner._spatial_aux_buffer.append(
        learner._subsample_actor_aux_batch(
            train_entities=ent,
            train_pads=None,
            train_emask=emask,
            train_amask=amask,
            max_samples=64,
        )
    )
    m_warmup = learner._run_spatial_aux_phase(cur_actor_lr=1e-4, timesteps=500)
    assert m_warmup["spatial_aux/trunk_scale"] == pytest.approx(0.0)
    assert m_warmup["spatial_aux/clone_kl"] == pytest.approx(0.0)

    # Strictly ZERO weight change on actor_trunk & actor_head during warmup!
    for k, v in model.actor_trunk.state_dict().items():
        assert torch.equal(v, trunk_before[k]), f"actor_trunk.{k} mutated during head warmup!"
    for k, v in model.actor_head.state_dict().items():
        assert torch.equal(v, actor_head_before[k]), f"actor_head.{k} mutated during head warmup!"
    # Meanwhile spatial head weights MUST update
    assert any(
        not torch.equal(v, spatial_head_before[k])
        for k, v in model.actor_aux_spatial_head.state_dict().items()
    )

    # Now advance into ramp phase (timesteps=1600 -> trunk_scale=0.5)
    learner._spatial_aux_buffer.append(
        learner._subsample_actor_aux_batch(
            train_entities=ent,
            train_pads=None,
            train_emask=emask,
            train_amask=amask,
            max_samples=64,
        )
    )
    m_ramp = learner._run_spatial_aux_phase(cur_actor_lr=1e-4, timesteps=1600)
    assert m_ramp["spatial_aux/trunk_scale"] == pytest.approx(0.5)
    assert math.isfinite(m_ramp["spatial_aux/mse"])
    assert math.isfinite(m_ramp["spatial_aux/clone_kl"])
    assert math.isfinite(m_ramp["spatial_aux/r2"])
    assert m_ramp["spatial_aux/clone_kl"] < 0.05
    # Verify actor_trunk gently updated cleanly during ramp
    assert any(
        not torch.equal(v, trunk_before[k]) for k, v in model.actor_trunk.state_dict().items()
    )


def test_spatial_aux_bundle_roundtrip_and_non_spatial_branch(tmp_path: Path) -> None:
    # 1) Save bundle with spatial aux ON -> verify round-trip load
    mcfg_sp = ModelConfig(
        d_model=32, n_heads=2, n_layers=1, ffn_dim=64, use_bf16=False, actor_spatial_aux_enabled=True
    )
    m_sp = ActorCriticEntityTx(mcfg_sp)
    sp_dir = tmp_path / "sp_bundle"
    save_checkpoint_bundle(sp_dir, model=m_sp, step=10, iteration=1, run_name="sp_test")
    loaded_sp, meta_sp, _ = load_checkpoint_bundle(sp_dir, device="cpu")
    assert loaded_sp.actor_aux_spatial_head is not None
    assert meta_sp.model_config["actor_spatial_aux_enabled"] is True

    # 2) Verify YAML config parses cleanly via load_train_config
    from rl.config import load_train_config

    cfg = load_train_config(REPO_ROOT / "configs" / "gen5_t3_stage33.yaml")
    assert cfg.model.actor_spatial_aux_enabled is True
    assert cfg.ppo.spatial_aux_enabled is True
    assert cfg.ppo.kickstart_coef_end == pytest.approx(0.02)
    assert cfg.ppo.min_steady_sps >= 135000.0
    assert cfg.sim.group_num_arenas == [256, 288, 96, 24, 16, 16]
