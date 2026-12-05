"""Unit & integration tests for Ripple v1.1 shifted-logit-queue Soft-KL distillation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from rl.eval.ripple import (
    M_276_TO_29,
    RIPPLE_LOOKUP_TABLE,
    RIPPLE_QUEUE_STEPS,
    RIPPLE_TICK_SKIP,
    RippleActionMode,
    RippleBot,
    ripple_probs_276_to_29,
    ripple_target_probs_276,
)
from rl.models.heads import FACTORED_BIN_VALUES, FACTORED_OFFSETS, FACTORED_TOTAL_LOGITS
from scripts.dagger_ripple_softkl import (
    RippleProbQueue,
    parse_args,
    run_ripple_distillation,
    shadow_label_student_episode,
)
from sim_core import make_sim_group

REPO_ROOT = Path(__file__).resolve().parents[1]
RIPPLE_MODEL = REPO_ROOT / "third_party_bots" / "ripple" / "ripple-v1.1.onnx"
RIPPLE_BCM = REPO_ROOT / "third_party_bots" / "ripple" / "ripple-v1.1-bcm.onnx"
JUMP_PROBE_IDX = 32


def _make_ripple(mode: RippleActionMode = RippleActionMode.KL, seed: int = 0) -> RippleBot:
    return RippleBot(
        model_path=RIPPLE_MODEL,
        base_path=RIPPLE_BCM,
        mode=mode,
        load_base=True,
        stochastic_kickoffs=False,
        seed=seed,
        collision_meshes_dir=REPO_ROOT / "assets",
    )


def test_m276_to_29_barycentric_invariants() -> None:
    """M_276_TO_29 must be a valid non-negative stochastic projection preserving exact E[u]."""
    assert M_276_TO_29.shape == (276, FACTORED_TOTAL_LOGITS)
    assert M_276_TO_29.dtype == np.float32
    assert np.all(M_276_TO_29 >= 0.0)
    assert np.all(M_276_TO_29 <= 1.0)

    # Every row sums to 1.0 within each of the 8 factored heads and recovers exact E[u_k]
    for k, bins in enumerate(FACTORED_BIN_VALUES):
        s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        head_block = M_276_TO_29[:, s:e]
        row_sums = head_block.sum(axis=-1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)
        expected_u = head_block @ np.asarray(bins, dtype=np.float32)
        np.testing.assert_allclose(expected_u, RIPPLE_LOOKUP_TABLE[:, k], atol=1e-5)

    # Random 276-way distribution projects to valid per-head marginals with identical E[u]
    rng = np.random.default_rng(42)
    logits = rng.normal(size=(16, 276)).astype(np.float32)
    p276 = ripple_target_probs_276(logits, target_mode="rl")
    p29 = ripple_probs_276_to_29(p276)
    assert p29.shape == (16, 29)
    for k, bins in enumerate(FACTORED_BIN_VALUES):
        s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        np.testing.assert_allclose(p29[:, s:e].sum(axis=-1), 1.0, atol=1e-5)
        e_29 = p29[:, s:e] @ np.asarray(bins, dtype=np.float32)
        e_276 = p276 @ RIPPLE_LOOKUP_TABLE[:, k].astype(np.float32)
        np.testing.assert_allclose(e_29, e_276, atol=1e-5)


def test_ripple_target_probs_276_modes_and_kl_agreement() -> None:
    """All three target modes produce finite normalized distributions; kl_mix matches exact KL argmax."""
    rng = np.random.default_rng(7)
    logits_rl = rng.normal(scale=2.0, size=(32, 276)).astype(np.float32)
    logits_bcm = rng.normal(scale=2.0, size=(32, 276)).astype(np.float32)

    p_rl = ripple_target_probs_276(logits_rl, target_mode="rl")
    p_cfg = ripple_target_probs_276(logits_rl, logits_bcm, target_mode="cfg", cfg_alpha=0.5)
    p_mix = ripple_target_probs_276(logits_rl, logits_bcm, target_mode="kl_mix", kl_argmax_weight=0.5)

    for p in (p_rl, p_cfg, p_mix):
        assert p.shape == (32, 276)
        assert np.isfinite(p).all()
        assert np.all(p >= 0.0)
        np.testing.assert_allclose(p.sum(axis=-1), 1.0, atol=1e-5)

    # Exact mode=kl argmax must match kl_mix argmax 100% of the time
    log_p = logits_rl.astype(np.float64) - np.log(np.exp(logits_rl.astype(np.float64)).sum(axis=-1, keepdims=True))
    log_b = logits_bcm.astype(np.float64) - np.log(np.exp(logits_bcm.astype(np.float64)).sum(axis=-1, keepdims=True))
    kl_argmax = np.argmax(np.exp(log_p) * (log_p - log_b), axis=-1)
    assert np.array_equal(np.argmax(p_mix, axis=-1), kl_argmax)


@pytest.mark.skipif(not (RIPPLE_MODEL.is_file() and RIPPLE_BCM.is_file()), reason="Ripple ONNX weights missing")
def test_shifted_queue_exact_tick_alignment_and_idle_kickoff_skip() -> None:
    """Verify prob_queue[-3] at step k corresponds to the EXACT control executed at step k+2 (+8 ticks)
    and that kickoff idle steps k=0..3 are skipped cleanly."""
    bot = _make_ripple(RippleActionMode.KL, seed=123)
    pq = RippleProbQueue(n_ctrl=2)

    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=1,
        base_seed=123,
        num_threads=1,
        tick_skip=RIPPLE_TICK_SKIP,
        action_delay=0,
        no_touch_seconds=0.0,
        max_episode_seconds=30.0,
        collision_meshes_dir=REPO_ROOT / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    grp.reset_all()

    n_steps = 20
    recorded_valid: list[bool] = []
    recorded_valid_s2: list[bool] = []
    recorded_q3_ctrl: list[np.ndarray] = []
    recorded_q3_p29: list[np.ndarray] = []
    recorded_q2_p29: list[np.ndarray] = []
    executed_ctrls: list[np.ndarray] = []
    # Also record episode for exact equivalence test against shadow_label_student_episode!
    ep_states = []
    ep_ent = []
    ep_emask = []
    ep_aj = []

    for k in range(n_steps):
        valid_mask, aligned_p29 = pq.read_aligned_target(queue_blend="slot3")
        valid_s2, aligned_s2 = pq.read_aligned_target(queue_blend="slot2")
        recorded_valid.append(bool(valid_mask.all()))
        recorded_valid_s2.append(bool(valid_s2.all()))
        # action_queue[-3] before act_team_controls is the exact control scheduled for k+2 (+8 ticks)
        recorded_q3_ctrl.append(bot.action_queue[-3, :2, :].copy() if bot._initialized else np.zeros((2, 8)))
        recorded_q3_p29.append(aligned_p29.copy())
        recorded_q2_p29.append(aligned_s2.copy())

        st = grp.get_arena_state(0)
        ep_states.append(st)
        ep_ent.append(buf.entities[:2].to(torch.bfloat16).clone())
        ep_emask.append(buf.entity_mask[:2].clone())
        ep_aj.append(buf.action_mask[:2, JUMP_PROBE_IDX].clone())

        ctrls = bot.act_team_controls(st, [0, 1], elapsed_ticks=RIPPLE_TICK_SKIP)
        executed_ctrls.append(ctrls.copy())
        assert bot.last_logits is not None and bot.last_base_logits is not None
        p29_new = ripple_probs_276_to_29(
            ripple_target_probs_276(bot.last_logits, bot.last_base_logits, target_mode="cfg", cfg_alpha=0.5)
        )
        pq.push(p29_new, reset_fill=bot.last_reset_fill)

        buf.controls[:2].copy_(torch.from_numpy(ctrls))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()

    # Kickoff idle skipping: k=0,1,2,3 have invalid slot[-3]; k=4 is first valid (p_0 -> executes at k=6!)
    assert recorded_valid[:4] == [False, False, False, False]
    assert all(recorded_valid[4:])

    # Exact +8 tick alignment: action_queue[-3] at step k MUST equal executed_ctrls[k + 2]
    for k in range(4, n_steps - 2):
        np.testing.assert_allclose(recorded_q3_ctrl[k], executed_ctrls[k + 2], atol=1e-6)

    # Exact equivalence between online Round-0 prob_queue[-3] and offline DAgger shadow_label_student_episode!
    shadow_bot = _make_ripple(RippleActionMode.KL, seed=999)
    _, _, _, shadow_p29 = shadow_label_student_episode(
        shadow_bot,
        ep_states=ep_states,
        ep_ent=ep_ent,
        ep_emask=ep_emask,
        ep_aj=ep_aj,
        ep_ctrl=executed_ctrls,
        controlled_indices=[0, 1],
        sample_stride=1,
        target_mode="cfg",
        cfg_alpha=0.5,
        queue_blend="slot3",
    )
    assert len(shadow_p29) == n_steps - RIPPLE_QUEUE_STEPS
    for k, sp in enumerate(shadow_p29):
        k_obs = k + 4
        np.testing.assert_allclose(sp, recorded_q3_p29[k_obs], atol=1e-5)

    # Also verify 30 Hz slot2 (+4 ticks, k_obs = k + 5) online-vs-shadow equivalence!
    assert recorded_valid_s2[:5] == [False, False, False, False, False]
    assert all(recorded_valid_s2[5:])
    _, _, _, shadow_s2 = shadow_label_student_episode(
        shadow_bot,
        ep_states=ep_states,
        ep_ent=ep_ent,
        ep_emask=ep_emask,
        ep_aj=ep_aj,
        ep_ctrl=executed_ctrls,
        controlled_indices=[0, 1],
        sample_stride=1,
        target_mode="cfg",
        cfg_alpha=0.5,
        queue_blend="slot2",
    )
    assert len(shadow_s2) == n_steps - RIPPLE_QUEUE_STEPS
    for k, sp in enumerate(shadow_s2):
        np.testing.assert_allclose(sp, recorded_q2_p29[k + 5], atol=1e-5)


@pytest.mark.skipif(not (RIPPLE_MODEL.is_file() and RIPPLE_BCM.is_file()), reason="Ripple ONNX weights missing")
def test_ripple_dagger_end_to_end_cpu_dry_run(tmp_path: Path) -> None:
    """Tiny local CPU end-to-end verification across 1v1, 2v2, and 3v3 (R0 + R1 DAgger + eval)."""
    out_dir = tmp_path / "ripple_dry"
    work_dir = tmp_path / "ripple_shards"
    args = parse_args(
        [
            "--out-dir",
            str(out_dir),
            "--work-dir",
            str(work_dir),
            "--modes",
            "1",
            "2",
            "3",
            "--d-model",
            "64",
            "--n-layers",
            "1",
            "--ffn-dim",
            "128",
            "--r0-frames-per-mode",
            "96",
            "--dagger-frames-per-mode",
            "64",
            "--val-frames-per-mode",
            "48",
            "--rounds",
            "1",
            "--workers",
            "1",
            "--arenas-per-worker",
            "2",
            "--epochs",
            "2",
            "--batch-size",
            "48",
            "--eval-pairs",
            "1",
            "--regulation-seconds",
            "2.0",
            "--fixed-temp",
            "0.0",
            "--zoo-seeds-dir",
            "",
            "--ref-bundle",
            "",
            "--subgames-dir",
            str(tmp_path / "none"),
            "--tactical-1v1-bank",
            str(tmp_path / "none.bin"),
            "--device",
            "cpu",
        ]
    )
    res = run_ripple_distillation(args)
    assert res["teacher"] == "ripple_v1_1"
    assert res["modes"] == [1, 2, 3]
    assert len(res["rounds"]) == 2
    assert Path(res["final_bundle"]).is_dir()
    assert (out_dir / "softkl_ripple_summary.json").is_file()

    # Check finite KL across all 3 modes in both rounds
    for rd in res["rounds"]:
        for m in ("1v1", "2v2", "3v3"):
            assert np.isfinite(rd["val_by_mode"][m]["kl"])
            assert rd["val_by_mode"][m]["kl"] > 0.0

    # Verify native-cadence 120 Hz eval ran for 1v1, 2v2, 3v3 vs Ripple
    for m in ("1v1", "2v2", "3v3"):
        k = f"vs_ripple_greedy_{m}"
        assert k in res["evals"]
        assert res["evals"][k]["games"] == 2
