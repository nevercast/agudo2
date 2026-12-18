"""Parity & sanity tests for SoldierDoge's GalactusV2 RocketSim adapter."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from player.bot_registry import discover_bots, instantiate_bot
from rl.eval.bots import ATBAGoalShooterBot, GalactusBot, policy_act_controls
from rl.eval.runner import run_match_1v1
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, make_sim_group

GALACTUS_DIR = Path("third_party_bots/galactus")


@pytest.mark.skipif(
    not (GALACTUS_DIR / "SHARED_HEAD.lt").is_file() or not (GALACTUS_DIR / "POLICY.lt").is_file(),
    reason="GalactusV2 weights not installed under third_party_bots/galactus/",
)
def test_galactus_obs_258_symmetry_and_ball_pred():
    bot = GalactusBot(GALACTUS_DIR, device="cpu", seed=123)
    for team_size in (1, 2, 3):
        grp, buf = make_sim_group(
            num_arenas=1,
            team_size=team_size,
            base_seed=42,
            num_threads=1,
            tick_skip=8,
            action_delay=7,
            collision_meshes_dir="assets",
            pin_memory=False,
            use_direct_controls=True,
        )
        grp.reset_all()
        bot.reset()
        st = grp.get_arena_state(0)
        obs = bot.build_obs_258(st, 0)
        assert obs.shape == (258,)
        assert np.all(np.isfinite(obs))
        ctrl = bot.act_controls(st, 0, buf.entities[0], buf.entity_mask[0], buf.action_mask[0])
        assert ctrl.shape == (8,)
        assert np.all(np.isfinite(ctrl))

    # Moving ball produces non-identical ball prediction samples across the 5 horizons
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=1,
        base_seed=7,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        collision_meshes_dir="assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    grp.reset_all()
    bot.reset()
    st = grp.get_arena_state(0)
    st_moving = dict(st)
    st_moving["ball"] = dict(st["ball"], pos=(0.0, 0.0, 300.0), vel=(400.0, 1200.0, 200.0))
    obs_m = bot.build_obs_258(st_moving, 0)
    bp = obs_m[-30:].reshape(5, 6)
    # Ball should advance meaningfully in +Y between +0.25s and +1.0s
    assert bp[2, 1] > bp[0, 1] + 0.05


@pytest.mark.skipif(
    not (GALACTUS_DIR / "SHARED_HEAD.lt").is_file() or not (GALACTUS_DIR / "POLICY.lt").is_file(),
    reason="GalactusV2 weights not installed under third_party_bots/galactus/",
)
def test_galactus_player_registry_and_beats_atba():
    specs = {s.bot_id: s for s in discover_bots()}
    assert "ext:galactus" in specs
    assert specs["ext:galactus"].supports_multicar_native is True
    pol = instantiate_bot("ext:galactus", deterministic=True, seed=1)
    assert isinstance(pol, GalactusBot)

    # Sanity match: 60s 1v1 vs ATBA (a valid SSL adapter should crush ATBA without own-goaling)
    res = run_match_1v1(
        pol,
        ATBAGoalShooterBot(),
        seed=20261211,
        regulation_seconds=60.0,
        collision_meshes_dir="assets",
    )
    assert res["blue_goals"] >= 2 and res["blue_goals"] > res["orange_goals"], f"Unexpected ATBA sanity match: {res}"


@pytest.mark.skipif(
    not (GALACTUS_DIR / "SHARED_HEAD.lt").is_file() or not (GALACTUS_DIR / "POLICY.lt").is_file(),
    reason="GalactusV2 weights not installed under third_party_bots/galactus/",
)
def test_galactus_and_chronos_distill_teacher_multimode_parity():
    """Verify fast vectorized Galactus & Chronos DistillTeacher parity across 1v1/2v2/3v3."""
    from rl.distill.fast_obs import BatchedGalactusBallPredictor, RawStateBuffers, build_galactus_obs_batch
    from rl.distill.teachers import DEFAULT_TEACHER_TEMP, DistillTeacher

    assert DEFAULT_TEACHER_TEMP["galactus"] == pytest.approx(0.10, abs=1e-6)
    tg = DistillTeacher("galactus", device="cpu")
    tc = DistillTeacher("chronos", device="cpu")
    assert tg.supported_modes == [1, 2, 3] and tg.is_action90_native is True
    assert tc.supported_modes == [1, 2, 3] and tc.is_action90_native is True

    pred = BatchedGalactusBallPredictor("assets")
    for ts in (1, 2, 3):
        grp, buf = make_sim_group(
            num_arenas=4,
            team_size=ts,
            base_seed=100 + ts,
            num_threads=1,
            tick_skip=8,
            action_delay=7,
            collision_meshes_dir="assets",
            pin_memory=False,
            use_direct_controls=True,
        )
        grp.reset_all()
        # Step 4 ticks so cars/ball/pads move into diverse non-zero states
        buf.controls.zero_()
        buf.controls[:, 0] = 1.0
        for _ in range(4):
            grp.step_first_half_async()
            grp.sync()
            grp.step_second_half_async()
            grp.sync()

        raw_buf = RawStateBuffers(grp)
        raw_buf.capture(grp)
        ball, cars, pads_cmn = raw_buf.to_device(torch.device("cpu"))
        ppa = 2 * ts
        total_p = 4 * ppa
        a_idx = torch.arange(total_p, dtype=torch.long) // ppa
        p_idx = torch.arange(total_p, dtype=torch.long) % ppa

        # 1. Vectorized obs parity vs GalactusBot.build_obs_258(..., shuffle_slots=False)
        pred.reset()
        bp = pred.update(ball)
        x_fast = build_galactus_obs_batch(ball, cars, pads_cmn, bp, a_idx, p_idx).numpy()
        x_slow = []
        for a, p in zip(a_idx.tolist(), p_idx.tolist()):
            st = grp.get_arena_state(a)
            tg.bot._last_pred_tick = -10_000
            pa = np.asarray(st["cars"][p]["last_controls"], dtype=np.float32)
            x_slow.append(tg.bot.build_obs_258(st, p, prev_action=pa, shuffle_slots=False))
        x_slow_arr = np.stack(x_slow, axis=0)
        obs_diff = np.abs(x_fast - x_slow_arr)
        assert float(obs_diff[:, :228].max()) < 1e-5
        assert float(obs_diff.max()) < 1e-4

        # 2. Fast vs slow DistillTeacher("galactus") discrete90 targets
        tg.reset_caches()
        arena_states = [grp.get_arena_state(int(a)) for a in a_idx.tolist()]
        out_fast = tg.denoised_targets(
            entities=buf.entities,
            entity_mask=buf.entity_mask,
            action_mask=buf.action_mask,
            raw_states=(ball, cars, pads_cmn),
            arena_indices=a_idx,
            player_indices=p_idx,
            target_action_space="discrete90",
            teacher_temp=0.10,
            return_logits90=True,
        )
        out_slow = tg.denoised_targets(
            entities=buf.entities,
            entity_mask=buf.entity_mask,
            action_mask=buf.action_mask,
            arena_states=arena_states,
            player_indices=p_idx.tolist(),
            target_action_space="discrete90",
            teacher_temp=0.10,
            return_logits90=True,
        )
        assert out_fast.target_probs.shape == (total_p, NUM_ACTIONS)
        assert torch.isfinite(out_fast.target_probs).all()
        assert torch.allclose(out_fast.target_probs.sum(dim=-1), torch.ones(total_p), atol=1e-4)
        assert float((out_fast.target_probs - out_slow.target_probs).abs().max().item()) < 5e-4
        assert float(np.abs(out_fast.controls - out_slow.controls).max()) == 0.0

        # 3. Chronos multi-mode smoke
        out_c = tc.denoised_targets(
            entities=buf.entities,
            entity_mask=buf.entity_mask,
            action_mask=buf.action_mask,
            raw_states=(ball, cars, pads_cmn),
            arena_indices=a_idx,
            player_indices=p_idx,
            target_action_space="discrete90",
            teacher_temp=0.15,
            return_logits90=True,
        )
        assert out_c.target_probs.shape == (total_p, NUM_ACTIONS)
        assert torch.isfinite(out_c.target_probs).all()
        assert torch.allclose(out_c.target_probs.sum(dim=-1), torch.ones(total_p), atol=1e-4)

    # Regression guard: temperature scaling MUST occur BEFORE Action90V2 equivalence-class projection
    # so flat-logit teachers (Chronos T=0.15, Galactus T=0.10) never have airborne actions hijacked
    # onto ground-steer action 6 by |S_j|^(1/T) bucket-size amplification!
    grp, buf = make_sim_group(
        num_arenas=1, team_size=1, base_seed=99000, num_threads=1,
        tick_skip=8, action_delay=7, collision_meshes_dir="assets",
        pin_memory=False, use_direct_controls=True,
    )
    grp.reset_all()
    raw_buf = RawStateBuffers(grp)
    a_idx = torch.tensor([0, 0], dtype=torch.long)
    p_idx = torch.tensor([0, 1], dtype=torch.long)
    airborne_checked = 0
    airborne_matched = 0
    for _ in range(18):
        raw_buf.capture(grp)
        rs = raw_buf.to_device(torch.device("cpu"))
        out = tc.denoised_targets(
            entities=buf.entities, entity_mask=buf.entity_mask, action_mask=buf.action_mask,
            raw_states=rs, arena_indices=a_idx, player_indices=p_idx,
            target_action_space="discrete90", teacher_temp=0.15,
        )
        st = grp.get_arena_state(0)
        a_raw = int(
            tc.bot.act_batch_world_logits([st], [0], buf.action_mask[0:1], use_last_controls=True)
            .argmax(dim=-1)
            .item()
        )
        a_proj = int(out.target_probs[0].argmax().item())
        if not st["cars"][0]["is_on_ground"]:
            airborne_checked += 1
            assert a_proj != 6, "Airborne speedflip action was hijacked onto ground-steer action 6!"
            if a_proj == a_raw:
                airborne_matched += 1
        buf.controls[0] = torch.from_numpy(out.controls[0])
        buf.controls[1] = torch.from_numpy(out.controls[1])
        grp.step_first_half_async(); grp.sync()
        grp.step_second_half_async(); grp.sync()
    assert airborne_checked >= 6 and airborne_matched >= airborne_checked - 1, (
        f"Airborne speedflip projection mismatch: matched {airborne_matched}/{airborne_checked}"
    )


def test_jit_zip_state_dict_fallback_matches_torch_jit_load(monkeypatch) -> None:
    """Verify pure-zip TorchScript state_dict fallback matches torch.jit.load and fails clearly on traced bots."""
    from pathlib import Path
    import pytest
    from rl.eval.bots import (
        ChronosBot,
        GalactusBot,
        LondonBot,
        _extract_jit_state_dict_from_zip,
        _load_jit_module,
        _load_jit_state_dict,
    )

    lt_paths = [
        Path("third_party_bots/galactus/SHARED_HEAD.lt"),
        Path("third_party_bots/galactus/POLICY.lt"),
        Path("third_party_bots/chronos/shared_head.lt"),
        Path("third_party_bots/chronos/policy.lt"),
        Path("third_party_bots/redd/shared_head.lt"),
        Path("third_party_bots/redd/policy.lt"),
    ]
    for path in lt_paths:
        assert path.exists(), f"Missing bot weight archive: {path}"
        ref_sd = torch.jit.load(str(path), map_location="cpu").state_dict()
        zip_sd = _extract_jit_state_dict_from_zip(path)
        assert set(zip_sd.keys()) == set(ref_sd.keys()), f"Key mismatch on {path}"
        for k, ref_tensor in ref_sd.items():
            assert torch.equal(zip_sd[k], ref_tensor), f"Tensor mismatch for {path}:{k}"

    monkeypatch.setattr(torch.jit, "load", None, raising=False)
    for path in lt_paths[:2]:
        fallback_sd = _load_jit_state_dict(path)
        assert len(fallback_sd) > 0
    GalactusBot(Path("third_party_bots/galactus"), device="cpu")
    ChronosBot(Path("third_party_bots/chronos"), device="cpu")
    LondonBot(Path("third_party_bots/redd"), device="cpu")
    with pytest.raises(RuntimeError, match="torch.jit.load is unavailable"):
        _load_jit_module(lt_paths[0], "cpu")


def test_chronos_obs_fused_eager_fallback(monkeypatch) -> None:
    """Verify get_chronos_obs_fused_fn falls back cleanly when torch.jit.script is absent."""
    from rl.distill import fast_obs

    torch.manual_seed(0)
    ball = torch.randn(2, 9)
    cars_sel = torch.randn(3, 6, 32)
    cars_sel[:, 0, 0] = torch.tensor([0.0, 1.0, 0.0])
    pads_can = torch.randn(2, 34, 2)
    arena_idxs = torch.tensor([0, 1, 1], dtype=torch.long)
    slot_valid = torch.tensor(
        [
            [1, 0, 0, 1, 0, 0],
            [1, 1, 0, 1, 1, 0],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.float32,
    )
    cmn_to_canon = torch.arange(34, dtype=torch.long)
    pad_perm_4 = torch.arange(34, dtype=torch.long).unsqueeze(0).repeat(4, 1)
    pa_mx_sign = torch.tensor([[1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0]], dtype=torch.float32)

    fast_obs._CHRONOS_OBS_FUSED_SCRIPT = None
    jit_fn = fast_obs.get_chronos_obs_fused_fn()
    obs_jit, mx_jit = jit_fn(ball, cars_sel, pads_can, arena_idxs, slot_valid, cmn_to_canon, pad_perm_4, pa_mx_sign)

    monkeypatch.setattr(torch.jit, "script", None, raising=False)
    fast_obs._CHRONOS_OBS_FUSED_SCRIPT = None
    try:
        eager_fn = fast_obs.get_chronos_obs_fused_fn()
        assert eager_fn is fast_obs._chronos_obs_fused_impl
        obs_eager, mx_eager = eager_fn(
            ball, cars_sel, pads_can, arena_idxs, slot_valid, cmn_to_canon, pad_perm_4, pa_mx_sign
        )
        assert torch.allclose(obs_eager, obs_jit, atol=1e-6)
        assert torch.equal(mx_eager, mx_jit)
    finally:
        fast_obs._CHRONOS_OBS_FUSED_SCRIPT = None

