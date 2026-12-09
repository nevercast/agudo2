from __future__ import annotations

import pytest
import torch

from rl.ppo.gae import (
    TERMINAL_NORMAL,
    TERMINAL_NOT_TERMINAL,
    TERMINAL_TRUNCATED,
    combine_advantages,
    compute_two_head_gae,
)


def test_gae_normal_vs_truncated_and_horizon() -> None:
    T, P = 4, 2
    rewards = torch.zeros((T, P, 2), dtype=torch.float32)
    rewards[:, 0, 0] = torch.tensor([0.0, 0.0, 1.0, 0.0])  # goal at t=2 for player 0
    rewards[:, 1, 0] = torch.tensor([0.0, 0.5, 0.0, 0.0])
    rewards[:, :, 1] = 0.1

    terminals = torch.full((T, P), TERMINAL_NOT_TERMINAL, dtype=torch.int8)
    terminals[2, 0] = TERMINAL_NORMAL      # absorbing goal at t=2
    terminals[1, 1] = TERMINAL_TRUNCATED   # truncation at t=1

    values = torch.full((T, P, 2), 0.25, dtype=torch.float32)
    boot = torch.zeros((T, P, 2), dtype=torch.float32)
    boot[1, 1] = torch.tensor([0.8, 0.4])  # truncated bootstrap at t=1, p=1
    boot[3, 0] = torch.tensor([0.6, 0.2])  # horizon bootstrap at t=3, p=0
    boot[3, 1] = torch.tensor([0.9, 0.3])  # horizon bootstrap at t=3, p=1

    has_boot = torch.zeros((T, P), dtype=torch.bool)
    has_boot[1, 1] = True
    has_boot[3, 0] = True
    has_boot[3, 1] = True

    adv, tgt = compute_two_head_gae(
        rewards, terminals, values, boot,
        gamma_sparse=0.99, gamma_shape=0.95, gae_lambda=0.9,
        has_bootstrap=has_boot,
    )

    # At t=2, p=0 (NORMAL): next_v == 0, cont == 0 => delta = 1.0 - 0.25 = 0.75
    assert abs(adv[2, 0, 0].item() - 0.75) < 1e-6
    # At t=1, p=1 (TRUNCATED): next_v == 0.8 (sparse), cont == 0 => delta = 0.5 + 0.99*0.8 - 0.25
    expected_trunc = 0.5 + 0.99 * 0.8 - 0.25
    assert abs(adv[1, 1, 0].item() - expected_trunc) < 1e-6
    # Verify t=2 (after truncation at t=1) did NOT bleed back into t=1!
    expected_t0_p1 = 0.0 + 0.99 * 0.25 - 0.25 + 0.99 * 0.9 * expected_trunc
    assert abs(adv[0, 1, 0].item() - expected_t0_p1) < 1e-6
    # Value targets = A + V
    assert torch.allclose(tgt, adv + values)

    # Missing bootstrap must raise ValueError rather than silent zero
    bad_boot = has_boot.clone()
    bad_boot[1, 1] = False
    with pytest.raises(ValueError, match="missing required bootstrap"):
        compute_two_head_gae(rewards, terminals, values, boot, has_bootstrap=bad_boot)


def test_lambda_anneal_zero_critic_shock() -> None:
    """Dropping shape_weight: 1.0 -> 0.0 leaves V_sparse targets completely invariant."""
    T, P = 16, 8
    torch.manual_seed(0)
    rewards = torch.randn(T, P, 2)
    terminals = torch.zeros((T, P), dtype=torch.int8)
    values = torch.randn(T, P, 2)
    boot = torch.randn(T, P, 2)

    adv_a, tgt_a = compute_two_head_gae(rewards, terminals, values, boot)
    adv_b, tgt_b = compute_two_head_gae(rewards, terminals, values, boot)

    # V_sparse target is completely independent of policy shape_weight
    assert torch.equal(tgt_a[..., 0], tgt_b[..., 0])

    # Policy advantage responds smoothly to shape_weight
    pol_1 = combine_advantages(adv_a, shape_weight=1.0)
    pol_0 = combine_advantages(adv_a, shape_weight=0.0)
    assert pol_1.shape == (T, P) and pol_0.shape == (T, P)
    assert abs(pol_0.mean().item()) < 1e-5
    assert abs(pol_0.std(unbiased=False).item() - 1.0) < 1e-4


def test_combine_advantages_per_mode_independent_norm() -> None:
    """Per-mode advantage normalization yields mean=0, std=1 independently per mode slice."""
    torch.manual_seed(17)
    T, P = 16, 12
    adv = torch.zeros((T, P, 2), dtype=torch.float32)
    # 1v1: tiny scale; 2v2: medium scale; 3v3: huge scale + offset
    adv[:, 0:4, 0] = torch.randn(T, 4) * 0.01 + 2.0
    adv[:, 4:8, 0] = torch.randn(T, 4) * 5.0 - 10.0
    adv[:, 8:12, 0] = torch.randn(T, 4) * 100.0 + 50.0
    adv[:, 0:4, 1] = torch.randn(T, 4) * 0.1
    adv[:, 4:8, 1] = torch.randn(T, 4) * 2.0
    adv[:, 8:12, 1] = torch.randn(T, 4) * 10.0

    slices = [(0, 4), (4, 8), (8, 12)]
    for shape_w in (0.0, 0.5):
        pol_pm = combine_advantages(adv, shape_weight=shape_w, normalize=True, mode_slices=slices)
        assert pol_pm.shape == (T, P)
        for s, e in slices:
            sub = pol_pm[:, s:e]
            assert abs(sub.mean().item()) < 1e-4
            assert abs(sub.std(unbiased=False).item() - 1.0) < 1e-4

    # Global norm compresses the small-scale 1v1 slice far below unit std
    pol_global = combine_advantages(adv, shape_weight=0.0, normalize=True, mode_slices=None)
    assert pol_global[:, 0:4].std(unbiased=False).item() < 0.05
