"""Unit tests for Tier-3 mode-matched Multi-Teacher Function-Space Kickstarting."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from rl.config import ModelConfig, PPOConfig, TrainConfig, load_train_config
from rl.models import ActorCriticEntityTx
from rl.ppo.buffer import RolloutSlot
from rl.ppo.learner import PPOLearner
from rl.ppo.runner import load_kickstart_teachers
from rl.zoo.bundle import save_checkpoint_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_d90_slot(
    steps: int = 4,
    players: int = 4,
    *,
    blue_counts: list[int] | None = None,
    orange_counts: list[int] | None = None,
) -> RolloutSlot:
    slot = RolloutSlot(
        steps=steps,
        num_players=players,
        device=torch.device("cpu"),
        compact_obs=True,
        action_dim=1,
    )
    slot.reset(active_players=players)
    assert slot.dyn_entities is not None and slot.pad_entities is not None
    assert slot.horizon_dyn is not None and slot.horizon_pad is not None
    slot.dyn_entities.normal_(std=0.25)
    slot.pad_entities.normal_(std=0.25)
    slot.horizon_dyn.normal_(std=0.25)
    slot.horizon_pad.normal_(std=0.25)
    slot.entity_mask.zero_()
    slot.horizon_entity_mask.zero_()
    for p in range(players):
        nb = 1 if blue_counts is None else int(blue_counts[p])
        no = 1 if orange_counts is None else int(orange_counts[p])
        # Slot 0=Ego, 1=Ball, 2..3=Teammates, 4..6=Opponents, 7=Context
        slot.entity_mask[:, p, 0] = 1
        slot.entity_mask[:, p, 1] = 1
        slot.entity_mask[:, p, 7] = 1
        if nb > 1:
            slot.entity_mask[:, p, 2 : 2 + min(2, nb - 1)] = 1
        if no > 0:
            slot.entity_mask[:, p, 4 : 4 + min(3, no)] = 1
        slot.horizon_entity_mask[p] = slot.entity_mask[0, p]
    slot.action_mask.fill_(1)
    slot.actions.zero_()
    slot.log_probs.fill_(-4.5)
    slot.rewards.normal_(std=0.05)
    slot.terminals.zero_()
    return slot


def _small_d90_model(seed: int) -> ActorCriticEntityTx:
    torch.manual_seed(seed)
    return ActorCriticEntityTx(
        ModelConfig(
            d_model=64,
            n_heads=4,
            n_layers=1,
            ffn_dim=128,
            num_actions=90,
            action_space="discrete90",
            equivariant_x_mirror=True,
            critic_type="hl_gauss",
            aux_critic_enabled=True,
        )
    )


def test_load_kickstart_teachers_dedups_and_normalizes(tmp_path: Path) -> None:
    b1 = tmp_path / "t1"
    b2 = tmp_path / "t2"
    save_checkpoint_bundle(b1, _small_d90_model(1), step=10, iteration=1, run_name="test_ks")
    save_checkpoint_bundle(b2, _small_d90_model(2), step=20, iteration=2, run_name="test_ks")

    cfg = PPOConfig(
        kickstart_teachers={
            "1v1": [{"bundle": str(b1), "weight": 3.0}, {"bundle": str(b2), "weight": 1.0}],
            "2v2": [str(b1)],
        },
        kickstart_coef_start=0.06,
        kickstart_coef_end=0.0,
        kickstart_anneal_steps=1000,
    )
    models, mode_w = load_kickstart_teachers(cfg, torch.device("cpu"))
    assert len(models) == 2
    assert set(mode_w.keys()) == {"1v1", "2v2"}
    assert abs(mode_w["1v1"][0][1] - 0.75) < 1e-6
    assert abs(mode_w["1v1"][1][1] - 0.25) < 1e-6
    assert abs(mode_w["2v2"][0][1] - 1.0) < 1e-6

    off_cfg = PPOConfig(kickstart_teachers=cfg.kickstart_teachers, kickstart_coef_start=0.0)
    m_off, w_off = load_kickstart_teachers(off_cfg, torch.device("cpu"))
    assert m_off == {} and w_off == {}


def test_kickstart_forward_kl_routes_by_mode_and_anneals(tmp_path: Path) -> None:
    torch.manual_seed(10)
    student = _small_d90_model(10)
    magnet = _small_d90_model(10)
    t_1v1 = _small_d90_model(21)
    t_3v3 = _small_d90_model(33)

    # Make teachers produce distinct peaked distributions so mode routing and KL > 0 are clear.
    with torch.no_grad():
        t_1v1.actor_head.logits.bias.zero_()
        t_1v1.actor_head.logits.bias[5] = 4.0
        t_3v3.actor_head.logits.bias.zero_()
        t_3v3.actor_head.logits.bias[17] = 4.0

    b_1v1 = tmp_path / "t1v1"
    b_3v3 = tmp_path / "t3v3"
    save_checkpoint_bundle(b_1v1, t_1v1, step=10, iteration=1, run_name="test_ks")
    save_checkpoint_bundle(b_3v3, t_3v3, step=10, iteration=1, run_name="test_ks")

    ppo_cfg = PPOConfig(
        epochs=1,
        critic_epochs=1,
        minibatch_size=16,
        microbatch_size=8,
        target_kl=0.0,
        compile_learner=False,
        use_cuda_graph=False,
        async_learner=False,
        use_bf16=False,
        kl_prior_coef_start=0.03,
        kl_prior_coef_end=0.03,
        kl_prior_direction="reverse",
        kickstart_teachers={
            "1v1": [str(b_1v1)],
            "3v3": [str(b_3v3)],
        },
        kickstart_coef_start=0.08,
        kickstart_coef_end=0.0,
        kickstart_anneal_steps=100,
    )
    models, mode_w = load_kickstart_teachers(ppo_cfg, torch.device("cpu"))
    learner = PPOLearner(
        student,
        ppo_cfg,
        torch.device("cpu"),
        kl_prior_model=magnet,
        kickstart_models=models,
        kickstart_mode_weights=mode_w,
    )

    slot = _make_d90_slot(steps=4, players=4, blue_counts=[1, 1, 3, 3], orange_counts=[1, 1, 3, 3])

    # Verify inferred mode routing matches explicit mode ranges identically
    with torch.no_grad():
        assert slot.dyn_entities is not None
        p_explicit = learner._compute_kickstart_probs(
            slot.dyn_entities, slot.entity_mask, slot.action_mask, slot.pad_entities, 16, [("1v1", 0, 2), ("3v3", 2, 4)]
        )
        p_inferred = learner._compute_kickstart_probs(
            slot.dyn_entities, slot.entity_mask, slot.action_mask, slot.pad_entities, 16, None
        )
    assert torch.allclose(p_explicit, p_inferred, atol=1e-5)
    p_grid = p_explicit.view(4, 4, 90)
    assert p_grid[:, :2, 5].mean().item() > p_grid[:, :2, 17].mean().item()
    assert p_grid[:, 2:, 17].mean().item() > p_grid[:, 2:, 5].mean().item()

    # Check exact forward KL computation matches PyTorch F.kl_div reference
    dummy_logits = torch.randn(16, 90)
    legal = torch.ones(16, 90, dtype=torch.bool)
    w = torch.full((16,), 1.0 / 16.0)
    kl_val = learner._discrete_forward_kl_probs(F.log_softmax(dummy_logits, dim=-1), legal, p_explicit, w)
    ref_val = (p_explicit * (p_explicit.clamp_min(1e-8).log() - F.log_softmax(dummy_logits, dim=-1))).sum(-1).mean()
    assert torch.allclose(kl_val, ref_val, atol=1e-5)

    # Active kickstart update (step=0 -> coef=0.08) and annealed-out update (step=100 -> coef=0.0)
    m_start = learner.update(slot, timesteps=0, mode_player_ranges=[("1v1", 0, 2), ("3v3", 2, 4)])
    assert abs(m_start["ppo/kl_kickstart_coef"] - 0.08) < 1e-6
    assert m_start["ppo/kl_kickstart"] > 0.0
    assert m_start["ppo/kl_prior_coef"] == pytest.approx(0.03, abs=1e-6)

    m_end = learner.update(slot, timesteps=100, mode_player_ranges=[("1v1", 0, 2), ("3v3", 2, 4)])
    assert m_end["ppo/kl_kickstart_coef"] == 0.0
    assert m_end["ppo/kl_kickstart"] == 0.0


def test_tier3_configs_load_and_validate() -> None:
    for rel in ("configs/gen5_t3_kickstart_smoke_50m.yaml", "configs/gen5_t3_kickstart_stage1.yaml"):
        cfg: TrainConfig = load_train_config(REPO_ROOT / rel)
        assert cfg.model.d_model == 256
        assert cfg.model.n_heads == 4
        assert cfg.model.n_layers == 3
        assert cfg.model.ffn_dim == 768
        assert cfg.model.equivariant_x_mirror is True
        assert cfg.ppo.init_from_bundle == "runs/tier2_ablations/checkpoints/gen5_19b"
        assert cfg.ppo.init_load_train_state is True
        assert cfg.ppo.kickstart_teachers is not None
        assert set(cfg.ppo.kickstart_teachers.keys()) == {"1v1", "2v2", "3v3", "uneven"}
        assert cfg.ppo.min_steady_sps >= 135000.0
        assert cfg.league.external_arena_fraction == 0.0
        assert cfg.league.external_opponents == []
        # Strictly exclude held-out Ripple everywhere
        assert "ripple" not in str(cfg.league.seed_bundles).lower()
        assert "ripple" not in str(cfg.league.historical_bundles).lower()
        assert "ripple" not in str(cfg.ppo.kickstart_teachers).lower()
