from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rl.config import ModelConfig, PPOConfig, SimConfig, TrainConfig
from rl.models.entity_tx import (
    ActorCriticEntityTx,
    NUM_DYNAMIC_TOKENS,
    PAD_FEATURE_DIM,
    build_dyn_x_mirror_sign,
    build_pad_x_mirror_sign,
)
from rl.ppo.gae import TERMINAL_NORMAL, TERMINAL_TRUNCATED, compute_two_head_gae
from rl.ppo.learner import PPOLearner, compute_katago_aux_targets
from rl.ppo.runner import AsyncPPORunner
from rl.zoo.bundle import save_checkpoint_bundle


def _small_model_cfg(*, aux: bool = True, equivariant: bool = True) -> ModelConfig:
    return ModelConfig(
        entity_count=42,
        entity_dim=26,
        num_actions=90,
        action_space="discrete90",
        d_model=64,
        n_heads=4,
        n_layers=1,
        ffn_dim=128,
        use_bf16=False,
        equivariant_x_mirror=equivariant,
        critic_type="hl_gauss",
        critic_hl_bins=21,
        critic_hl_vmin=-1.0,
        critic_hl_vmax=1.0,
        critic_hl_sigma_ratio=0.75,
        aux_critic_enabled=aux,
    )


def test_aux_critic_inert_by_default() -> None:
    cfg_off = _small_model_cfg(aux=False)
    cfg_on = _small_model_cfg(aux=True)
    m_off = ActorCriticEntityTx(cfg_off)
    m_on = ActorCriticEntityTx(cfg_on)

    assert not hasattr(m_off.critic_head, "v_sparse_short")
    assert not hasattr(m_off.critic_head, "aux_ball")
    assert hasattr(m_on.critic_head, "v_sparse_short")
    assert hasattr(m_on.critic_head, "v_sparse_long")
    assert hasattr(m_on.critic_head, "aux_ball")
    assert hasattr(m_on.critic_head, "aux_boost")
    # Actor is 100% untouched
    assert m_off.parameter_counts()["actor"] == m_on.parameter_counts()["actor"]
    assert m_on.parameter_counts()["critic"] > m_off.parameter_counts()["critic"]


def test_x_mirror_equivariance_exact() -> None:
    torch.manual_seed(42)
    t_len, p_len, delta = 24, 6, 5
    ent = torch.randn((t_len, p_len, NUM_DYNAMIC_TOKENS, 26), dtype=torch.float32) * 0.5
    # Avoid exact centerline ambiguity so flip(M(s)) == ~flip(s) strictly
    ent[:, :, 0, 0] = torch.where(ent[:, :, 0, 0] >= 0, ent[:, :, 0, 0].abs() + 0.2, -(ent[:, :, 0, 0].abs() + 0.2))
    # Valid boost values in [0, 1]
    ent[:, :, :, 18] = torch.rand((t_len, p_len, NUM_DYNAMIC_TOKENS))
    pads = torch.randn((t_len, p_len, 34, PAD_FEATURE_DIM), dtype=torch.float32) * 0.5
    emask = torch.ones((t_len, p_len, NUM_DYNAMIC_TOKENS), dtype=torch.uint8)
    # Mix 1v1, 2v2, 3v3 masks across players
    emask[:, 0:2, (2, 3, 5, 6)] = 0
    emask[:, 2:4, (3, 6)] = 0
    terms = torch.zeros((t_len, p_len), dtype=torch.int8)
    terms[11, 1] = TERMINAL_NORMAL
    terms[14, 3] = TERMINAL_TRUNCATED

    dyn_sign = build_dyn_x_mirror_sign(26).view(1, 1, NUM_DYNAMIC_TOKENS, 26)
    pad_sign = build_pad_x_mirror_sign(PAD_FEATURE_DIM).view(1, 1, 1, PAD_FEATURE_DIM)
    ent_mir = ent * dyn_sign
    pads_mir = pads * pad_sign

    b1, bo1, m1 = compute_katago_aux_targets(ent, emask, terms, lookahead_steps=delta, equivariant_x_mirror=True)
    b2, bo2, m2 = compute_katago_aux_targets(ent_mir, emask, terms, lookahead_steps=delta, equivariant_x_mirror=True)

    assert torch.equal(m1, m2)
    assert (b1 - b2).abs().max().item() < 1e-5
    assert (bo1 - bo2).abs().max().item() < 1e-5

    # Verify full _raw_critic_loss_aux invariance under X-mirror
    cfg_m = _small_model_cfg(aux=True, equivariant=True)
    model = ActorCriticEntityTx(cfg_m).eval()
    learner = PPOLearner(model, PPOConfig(use_bf16=False, compile_learner=False), torch.device("cpu"))

    n = t_len * p_len
    tgt_s = torch.randn((n,)) * 0.3
    tgt_h = torch.randn((n,)) * 0.2
    tgt_sh = torch.randn((n,)) * 0.3
    tgt_lg = torch.randn((n,)) * 0.3
    mb_w = torch.full((n,), 1.0 / n)
    aux_w = m1.reshape(n) / m1.mean().clamp_min(1e-4)

    out1 = learner._raw_critic_loss_aux(
        ent.reshape(n, NUM_DYNAMIC_TOKENS, 26),
        emask.reshape(n, NUM_DYNAMIC_TOKENS),
        tgt_s,
        tgt_h,
        tgt_sh,
        tgt_lg,
        b1.reshape(n, 6),
        bo1.reshape(n),
        aux_w,
        mb_w,
        pads.reshape(n, 34, PAD_FEATURE_DIM),
    )
    out2 = learner._raw_critic_loss_aux(
        ent_mir.reshape(n, NUM_DYNAMIC_TOKENS, 26),
        emask.reshape(n, NUM_DYNAMIC_TOKENS),
        tgt_s,
        tgt_h,
        tgt_sh,
        tgt_lg,
        b2.reshape(n, 6),
        bo2.reshape(n),
        aux_w,
        mb_w,
        pads_mir.reshape(n, 34, PAD_FEATURE_DIM),
    )
    for t1, t2 in zip(out1, out2):
        assert abs(float(t1.item()) - float(t2.item())) < 1e-5


def test_right_censoring_zero_leakage() -> None:
    t_len, p_len, delta = 12, 2, 3
    ent = torch.zeros((t_len, p_len, NUM_DYNAMIC_TOKENS, 26), dtype=torch.float32)
    emask = torch.ones((t_len, p_len, NUM_DYNAMIC_TOKENS), dtype=torch.uint8)
    terms = torch.zeros((t_len, p_len), dtype=torch.int8)

    # Player 0: episode ends on transition 5 -> 6 (TERMINAL_NORMAL at t=5).
    # So s_5 is still in ep 1; s_6..11 are ep 2 (fill with huge garbage 999.0).
    terms[5, 0] = TERMINAL_NORMAL
    ent[6:, 0, 1, 0:9] = 999.0
    ent[6:, 0, :, 18] = 999.0
    ent[:6, 0, 1, 0:3] = 0.25
    ent[:6, 0, 1, 6:9] = -0.10

    # Player 1: truncated at every step -> 100% censored!
    terms[:, 1] = TERMINAL_TRUNCATED
    ent[:, 1, 1, 0:9] = 777.0

    tgt_ball, tgt_boost, valid = compute_katago_aux_targets(
        ent, emask, terms, lookahead_steps=delta, equivariant_x_mirror=False
    )

    # Player 0:
    # t=0 -> s_3 (done[0..2]==0) VALID
    # t=1 -> s_4 (done[1..3]==0) VALID
    # t=2 -> s_5 (done[2..4]==0) VALID (s_5 is last state before reset at 5->6!)
    # t=3 -> s_6 (done[5]==1) CENSORED
    # t=4 -> s_7 (done[5]==1) CENSORED
    # t=5 -> s_8 (done[5]==1) CENSORED
    # t=6 -> s_9 (done[6..8]==0) VALID
    # t=7,8 -> s_10,11 VALID
    # t=9,10,11 -> t+3 >= 12 CENSORED
    expected_p0 = [1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0]
    assert valid[:, 0].tolist() == [float(x) for x in expected_p0]
    assert valid[:, 1].sum().item() == 0.0
    # Censored targets must be exact 0.0 (zero leakage of 999.0 / 777.0)
    assert tgt_ball[3:6, 0].abs().max().item() == 0.0
    assert tgt_ball[:, 1].abs().max().item() == 0.0
    assert tgt_boost[:, 1].abs().max().item() == 0.0

    # Verify exact 0.0 loss and 0.0 gradient on aux_ball & aux_boost when all steps censored
    model = ActorCriticEntityTx(_small_model_cfg(aux=True))
    learner = PPOLearner(model, PPOConfig(use_bf16=False, compile_learner=False), torch.device("cpu"))
    n = t_len
    mb_w = torch.full((n,), 1.0 / n)
    zero_aux_w = torch.zeros((n,), dtype=torch.float32)
    total, _, _, _, _, l_ball, l_boost = learner._raw_critic_loss_aux(
        ent[:, 1],
        emask[:, 1],
        torch.zeros((n,)),
        torch.zeros((n,)),
        torch.zeros((n,)),
        torch.zeros((n,)),
        torch.full((n, 6), 999.0),
        torch.full((n,), 999.0),
        zero_aux_w,
        mb_w,
    )
    assert l_ball.item() == 0.0
    assert l_boost.item() == 0.0
    total.backward()
    assert model.critic_head.aux_ball.weight.grad.abs().max().item() == 0.0
    assert model.critic_head.aux_boost.weight.grad.abs().max().item() == 0.0


def test_multi_gamma_gae_exact_math() -> None:
    t_len, p_len = 5, 2
    r_sparse = torch.tensor(
        [[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0]], dtype=torch.float32
    )
    terms = torch.zeros((t_len, p_len), dtype=torch.int8)
    terms[1, 1] = TERMINAL_NORMAL
    terms[2, 0] = TERMINAL_TRUNCATED

    v_short = torch.full((t_len, p_len), 0.1, dtype=torch.float32)
    v_long = torch.full((t_len, p_len), 0.2, dtype=torch.float32)
    b_short = torch.full((t_len, p_len), 0.3, dtype=torch.float32)
    b_long = torch.full((t_len, p_len), 0.4, dtype=torch.float32)

    rew2 = r_sparse.unsqueeze(-1).expand(-1, -1, 2).contiguous()
    val2 = torch.stack([v_short, v_long], dim=-1)
    boot2 = torch.stack([b_short, b_long], dim=-1)

    adv_aux, tgt_aux = compute_two_head_gae(
        rew2, terms, val2, boot2, gamma_sparse=0.985, gamma_shape=0.999, gae_lambda=0.95
    )

    # Check player 1 at t=1 (TERMINAL_NORMAL, r=1.0): next_v=0, cont=0 -> target == 1.0 for BOTH gammas!
    assert abs(tgt_aux[1, 1, 0].item() - 1.0) < 1e-6
    assert abs(tgt_aux[1, 1, 1].item() - 1.0) < 1e-6
    # Check player 0 at t=2 (TERMINAL_TRUNCATED, r=0.0): target == gamma * boot_v!
    assert abs(tgt_aux[2, 0, 0].item() - (0.985 * 0.3)) < 1e-6
    assert abs(tgt_aux[2, 0, 1].item() - (0.999 * 0.4)) < 1e-6
    # Check player 0 at t=4 (horizon, r=1.0, not terminal): target == 1.0 + gamma * boot_v!
    assert abs(tgt_aux[4, 0, 0].item() - (1.0 + 0.985 * 0.3)) < 1e-5
    assert abs(tgt_aux[4, 0, 1].item() - (1.0 + 0.999 * 0.4)) < 1e-5
    assert adv_aux.shape == (t_len, p_len, 2)


def test_backward_compatible_8b_bundle_load(tmp_path: Path) -> None:
    # 1. Create & save a non-aux 8.0B-style HL-Gauss checkpoint with warm optimizer moments
    src_cfg = _small_model_cfg(aux=False, equivariant=True)
    src_model = ActorCriticEntityTx(src_cfg)
    src_learner = PPOLearner(src_model, PPOConfig(use_bf16=False, compile_learner=False), torch.device("cpu"))

    # Run 1 dummy backward+step on actor and critic so AdamW state dicts are populated
    ent = torch.randn((4, NUM_DYNAMIC_TOKENS, 26))
    emask = torch.ones((4, NUM_DYNAMIC_TOKENS), dtype=torch.uint8)
    amask = torch.ones((4, 90), dtype=torch.uint8)
    src_model.actor_logits(ent, emask, amask).sum().backward()
    src_learner.actor_optimizer.step()
    v_s, v_h = src_model.critic_values(ent, emask)
    (v_s.sum() + v_h.sum()).backward()
    src_learner.critic_optimizer.step()

    bundle_dir = tmp_path / "parent_8b"
    save_checkpoint_bundle(
        bundle_dir,
        src_model,
        step=8_000_000_000,
        iteration=8681,
        run_name="t2_21c_exp",
        actor_optimizer=src_learner.actor_optimizer,
        critic_optimizer=src_learner.critic_optimizer,
    )

    # 2. Initialize AsyncPPORunner with aux_critic_enabled=True + init_from_bundle + init_load_train_state
    train_cfg = TrainConfig(
        run_name="test-exp22-init",
        output_dir=str(tmp_path / "out_aux"),
        total_timesteps=2048,
        sim=SimConfig(num_arenas_per_group=2, num_groups=1, team_size=1, num_threads_per_group=1),
        model=_small_model_cfg(aux=True, equivariant=True),
        ppo=PPOConfig(
            steps_per_rollout=8,
            minibatch_size=16,
            epochs=1,
            use_bf16=False,
            compile_learner=False,
            use_cuda_graph=False,
            use_learner_cuda_graph=False,
            async_learner=False,
            init_from_bundle=str(bundle_dir),
            init_load_train_state=True,
        ),
    )
    runner = AsyncPPORunner(train_cfg, device_override="cpu")
    dst_model = runner.learner.model

    # Primary weights must match source 8.0B bundle identically
    assert torch.equal(dst_model.actor_head.logits.weight, src_model.actor_head.logits.weight)
    assert torch.equal(dst_model.critic_head.v_sparse.weight, src_model.critic_head.v_sparse.weight)
    assert torch.equal(dst_model.critic_head.v_shape.weight, src_model.critic_head.v_shape.weight)

    # Actor optimizer state & existing critic optimizer slots preserved; new aux slots zero-initialized
    dst_c_state = runner.learner.critic_optimizer.state_dict()["state"]
    src_c_state = src_learner.critic_optimizer.state_dict()["state"]
    n_old = len(src_learner.critic_params)
    n_new = len(runner.learner.critic_params)
    assert n_new == n_old + 8  # 4 new Linear heads x (weight, bias)
    assert len(src_c_state) > 0
    for i in range(n_old):
        if i in src_c_state:
            assert torch.allclose(dst_c_state[i]["exp_avg"], src_c_state[i]["exp_avg"])
    for i in range(n_old, n_new):
        assert dst_c_state[i]["exp_avg"].abs().max().item() == 0.0
        assert float(dst_c_state[i]["step"].item()) == 0.0


def test_async_ppo_runner_5iter_multimode_smoke(tmp_path: Path) -> None:
    train_cfg = TrainConfig(
        run_name="test-exp22-smoke",
        output_dir=str(tmp_path / "smoke_aux"),
        total_timesteps=4096,
        log_interval_iters=1,
        checkpoint_interval_iters=100,
        sim=SimConfig(
            num_arenas_per_group=2,
            num_groups=2,
            group_team_sizes=[1, 2],
            group_num_arenas=[2, 2],
            num_threads_per_group=1,
            max_episode_seconds=20.0,
        ),
        model=_small_model_cfg(aux=True, equivariant=True),
        ppo=PPOConfig(
            steps_per_rollout=24,
            minibatch_size=64,
            microbatch_size=32,
            epochs=1,
            use_bf16=False,
            compile_learner=False,
            use_cuda_graph=False,
            use_learner_cuda_graph=False,
            async_learner=False,
            aux_lookahead_steps=6,
            plasticity_log_interval=100,
        ),
    )
    runner = AsyncPPORunner(train_cfg, device_override="cpu")
    history = runner.run(max_iterations=5)
    assert len(history) == 5
    last_metrics = history[-1]

    for key in (
        "ppo/v_sparse_loss",
        "ppo/aux_v_short_loss",
        "ppo/aux_v_long_loss",
        "ppo/aux_ball_loss",
        "ppo/aux_boost_loss",
        "ppo/ev_short",
        "ppo/ev_long",
        "ppo/aux_valid_frac",
    ):
        assert key in last_metrics, f"Missing metric {key}"
        assert torch.isfinite(torch.tensor(last_metrics[key])), f"Non-finite {key}={last_metrics[key]}"
    assert last_metrics["ppo/aux_valid_frac"] > 0.0
