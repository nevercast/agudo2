"""Tests for the Stage 3.3 critic-surprise pre-blunder drill miner."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.config import ModelConfig, TrainConfig
from rl.curriculum.critic_surprise import (
    BLUNDER_CATEGORIES,
    CriticSurpriseConfig,
    _FrameRecord,
    _mine_segment_blunders,
    collect_critic_surprise_candidates,
    select_and_expand_blunders,
)
from rl.curriculum.dataset import load_snapshot_bank, save_snapshot_bank
from rl.eval.fast_batch import BatchedEvalContext
from rl.models import ActorCriticEntityTx
from rl.zoo.bundle import BundleMeta, save_checkpoint_bundle
from sim_core import ArenaSnapshot, build_snapshot_from_state


def _make_dummy_snap(
    *,
    ball_pos: tuple[float, float, float] = (0.0, 0.0, 93.0),
    ball_vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    blue_demoed: bool = False,
) -> ArenaSnapshot:
    return build_snapshot_from_state(
        num_blue=1,
        num_orange=1,
        tick_count=8,
        ball_pos=ball_pos,
        ball_vel=ball_vel,
        ball_ang_vel=(0.0, 0.0, 0.0),
        cars=[
            {
                "team": 0,
                "pos": (0.0, -2000.0, 17.0),
                "vel": (0.0, 400.0, 0.0),
                "ang_vel": (0.0, 0.0, 0.0),
                "yaw": 1.57,
                "pitch": 0.0,
                "roll": 0.0,
                "boost": 33.0,
                "is_on_ground": True,
                "has_jumped": False,
                "has_double_jumped": False,
                "has_flipped": False,
                "is_demoed": blue_demoed,
                "demo_respawn_timer": 2.5 if blue_demoed else 0.0,
                "is_supersonic": False,
            },
            {
                "team": 1,
                "pos": (0.0, 2000.0, 17.0),
                "vel": (0.0, -400.0, 0.0),
                "ang_vel": (0.0, 0.0, 0.0),
                "yaw": -1.57,
                "pitch": 0.0,
                "roll": 0.0,
                "boost": 50.0,
                "is_on_ground": True,
                "has_jumped": False,
                "has_double_jumped": False,
                "has_flipped": False,
                "is_demoed": False,
                "demo_respawn_timer": 0.0,
                "is_supersonic": False,
            },
        ],
    )


def _rec(
    step: int,
    v: float,
    *,
    bpos: tuple[float, float, float] = (0.0, -500.0, 93.0),
    bvel: tuple[float, float, float] = (0.0, -500.0, 0.0),
    ag_d: float = 1200.0,
    opp_d: float = 500.0,
    demoed: bool = False,
) -> _FrameRecord:
    return _FrameRecord(
        snapshot=_make_dummy_snap(ball_pos=bpos, ball_vel=bvel, blue_demoed=demoed),
        v_agudo=v,
        ball_pos=bpos,
        ball_vel=bvel,
        agudo_min_d_ball=ag_d,
        opp_min_d_ball=opp_d,
        agudo_any_demoed=demoed,
        steps_since_ko=step + 1,
    )


def test_critic_surprise_blunder_classification_and_rewind(tmp_path: Path) -> None:
    cfg = CriticSurpriseConfig(
        team_size=1,
        tick_skip=8,
        min_drop=0.25,
        min_pre_v=-0.40,
        rewind_s=1.5,
        nms_s=2.0,
        pair_mirror=True,
        pair_team_swap=True,
    )

    # Segment 1: Early KO beat at step 35 (V drops 0.05 -> -0.35), rewind 22 steps -> step 13
    ko_seg = [_rec(t, 0.05 if t < 35 else -0.35) for t in range(45)]
    ko_cands = _mine_segment_blunders(ko_seg, agudo_is_blue=True, cfg=cfg, source="ko")
    assert len(ko_cands) == 1
    assert ko_cands[0].category == "ko_beat"
    assert ko_cands[0].blunder_step == 35
    assert ko_cands[0].spawn_step == 13
    assert ko_cands[0].drop == pytest.approx(0.40, abs=1e-5)

    # Segment 2: Already hopeless pre-V (-0.80 -> -0.95) must NOT trigger
    hopeless_seg = [_rec(t + 100, -0.80) for t in range(40)]
    hopeless_seg[35].v_agudo = -0.95
    assert _mine_segment_blunders(hopeless_seg, agudo_is_blue=True, cfg=cfg, source="h") == []

    # Segment 3: Demo event at step 80 -> tagged demo_5s
    demo_seg = [
        _rec(80 + t, 0.15 if t < 25 else -0.30, demoed=(t == 25)) for t in range(35)
    ]
    demo_cands = _mine_segment_blunders(demo_seg, agudo_is_blue=True, cfg=cfg, source="demo")
    assert len(demo_cands) == 1
    assert demo_cands[0].category == "demo_5s"

    # Segment 4: Mid-field airborne ball -> aerial_beat
    air_seg = [
        _rec(
            120 + t,
            0.20 if t < 28 else -0.20,
            bpos=(0.0, -800.0, 520.0 if t >= 26 else 120.0),
        )
        for t in range(36)
    ]
    air_cands = _mine_segment_blunders(air_seg, agudo_is_blue=True, cfg=cfg, source="air")
    assert len(air_cands) == 1
    assert air_cands[0].category == "aerial_beat"

    # Segment 4b: Own backboard aerial (ball_z >= 500 near own goal / backboard)
    bb_seg = [
        _rec(
            140 + t,
            0.10 if t < 28 else -0.30,
            bpos=(-2600.0, -4500.0, 620.0 if t >= 26 else 150.0),
        )
        for t in range(36)
    ]
    bb_cands = _mine_segment_blunders(bb_seg, agudo_is_blue=True, cfg=cfg, source="bb")
    assert len(bb_cands) == 1
    assert bb_cands[0].category == "own_backboard_aerial"

    # Segment 4c: Very high aerial / ceiling play (ball_z >= 900)
    ceil_seg = [
        _rec(
            160 + t,
            0.15 if t < 28 else -0.25,
            bpos=(400.0, 300.0, 1050.0 if t >= 26 else 200.0),
        )
        for t in range(36)
    ]
    ceil_cands = _mine_segment_blunders(ceil_seg, agudo_is_blue=True, cfg=cfg, source="ceil")
    assert len(ceil_cands) == 1
    assert ceil_cands[0].category == "ceiling_high_aerial"

    # Segment 4d: Offensive whiff (v_pre >= 0.45 in attacking half without opp goal)
    whiff_seg = [
        _rec(
            180 + t,
            0.60 if t < 28 else 0.10,
            bpos=(150.0, 3600.0, 110.0),
            bvel=(200.0, 400.0, 0.0),
        )
        for t in range(36)
    ]
    whiff_cands = _mine_segment_blunders(whiff_seg, agudo_is_blue=True, cfg=cfg, source="whiff")
    assert len(whiff_cands) == 1
    assert whiff_cands[0].category == "offensive_whiff"

    # Segment 4e: Symmetric positive breakthrough (`surprise_up`: -0.15 -> +0.35)
    up_seg = [
        _rec(
            220 + t,
            -0.15 if t < 28 else 0.35,
            bpos=(-200.0, 2200.0, 140.0),
            bvel=(0.0, 1200.0, 0.0),
        )
        for t in range(36)
    ]
    up_cands = _mine_segment_blunders(up_seg, agudo_is_blue=True, cfg=cfg, source="up")
    assert len(up_cands) == 1
    assert up_cands[0].category == "surprise_up"
    assert up_cands[0].direction == "up"
    assert up_cands[0].drop == pytest.approx(0.50, abs=1e-5)

    # Segment 5: Slow roller in own defending half ending in conceded goal (terminal -1.0)
    slow_seg = [
        _rec(
            200 + t,
            -0.05,
            bpos=(150.0, -4300.0, 100.0),
            bvel=(0.0, -600.0, 0.0),  # ~21.6 kph toward blue goal
            ag_d=900.0,
            opp_d=400.0,
        )
        for t in range(30)
    ]
    slow_cands = _mine_segment_blunders(
        slow_seg,
        agudo_is_blue=True,
        cfg=cfg,
        source="slow",
        terminal_agudo_v=-1.0,
    )
    assert len(slow_cands) == 1
    assert slow_cands[0].category == "slow_roller"
    assert slow_cands[0].post_v == pytest.approx(-1.0)

    # Segment 6: General blunder (fast shot/clear miss in mid/own field, >= 90 kph)
    gen_seg = [
        _rec(
            260 + t,
            0.20 if t < 28 else -0.20,
            bpos=(0.0, -2500.0, 110.0),
            bvel=(0.0, -2500.0, 0.0),
        )
        for t in range(36)
    ]
    gen_cands = _mine_segment_blunders(gen_seg, agudo_is_blue=True, cfg=cfg, source="gen")
    assert len(gen_cands) == 1
    assert gen_cands[0].category == "general_blunder"

    # Expand 4-way and verify AG2BANK1 save/load round-trip
    all_cands = (
        ko_cands
        + demo_cands
        + air_cands
        + bb_cands
        + ceil_cands
        + whiff_cands
        + up_cands
        + slow_cands
        + gen_cands
    )
    bank, stats = select_and_expand_blunders(all_cands, cfg, frames_scanned=325)
    assert stats.selected_unique == len(BLUNDER_CATEGORIES)
    assert stats.final_bank_size == 4 * len(BLUNDER_CATEGORIES)
    assert stats.category_counts_selected == {cat: 1 for cat in BLUNDER_CATEGORIES}
    bank_path = tmp_path / "test_surprise.bin"
    save_snapshot_bank(bank_path, bank, metadata={"test": True})
    loaded_snaps, loaded_meta = load_snapshot_bank(bank_path)
    assert len(loaded_snaps) == 4 * len(BLUNDER_CATEGORIES)
    assert loaded_meta["test"] is True


def test_collect_critic_surprise_rocketsim_2v2_smoke(tmp_path: Path) -> None:
    mcfg = ModelConfig(d_model=64, n_heads=2, n_layers=1, ffn_dim=128, critic_type="hl_gauss", use_bf16=False)
    model = ActorCriticEntityTx(mcfg)
    # Give critic non-trivial outputs so V(s) varies naturally across states
    with torch.no_grad():
        torch.manual_seed(42)
        for p in model.critic_head.parameters():
            p.normal_(0.0, 0.25)

    bundle_a = tmp_path / "agent_a"
    bundle_b = tmp_path / "agent_b"
    save_checkpoint_bundle(bundle_a, model=model, step=100, iteration=1, run_name="test_a")
    save_checkpoint_bundle(bundle_b, model=model, step=100, iteration=1, run_name="test_b")

    ctx = BatchedEvalContext(repo_root=REPO_ROOT, device="cpu", sim_threads=2, use_bf16=False)
    cfg = CriticSurpriseConfig(
        team_size=2,
        num_arenas=2,
        regulation_seconds=4.0,
        min_drop=0.01,
        min_pre_v=-1.0,
        rewind_s=0.8,
        nms_s=0.5,
    )
    cands, frames = collect_critic_surprise_candidates(
        ctx,
        actor_bundle=bundle_a,
        critic_bundle=bundle_a,
        opp_spec=str(bundle_b),
        cfg=cfg,
    )
    assert frames == 2 * int(round(4.0 * 15.0))
    # All mined snapshots must have 2v2 players
    for c in cands:
        assert c.snapshot.num_blue == 2 and c.snapshot.num_orange == 2


def test_collect_critic_surprise_rocketsim_uneven_1v2_smoke(tmp_path: Path) -> None:
    mcfg = ModelConfig(d_model=64, n_heads=2, n_layers=1, ffn_dim=128, critic_type="hl_gauss", use_bf16=False)
    model = ActorCriticEntityTx(mcfg)
    with torch.no_grad():
        torch.manual_seed(99)
        for p in model.critic_head.parameters():
            p.normal_(0.0, 0.25)

    bundle_a = tmp_path / "agent_a"
    bundle_b = tmp_path / "agent_b"
    save_checkpoint_bundle(bundle_a, model=model, step=100, iteration=1, run_name="test_a")
    save_checkpoint_bundle(bundle_b, model=model, step=100, iteration=1, run_name="test_b")

    ctx = BatchedEvalContext(repo_root=REPO_ROOT, device="cpu", sim_threads=2, use_bf16=False)
    cfg = CriticSurpriseConfig(
        team_size=1,
        orange_team_size=2,
        num_arenas=2,
        regulation_seconds=4.0,
        min_drop=0.01,
        min_pre_v=-1.0,
        rewind_s=0.8,
        nms_s=0.5,
        pair_mirror=True,
        pair_team_swap=True,  # Must auto-suppress for 1v2 so num_blue==1, num_orange==2
    )
    cands, frames = collect_critic_surprise_candidates(
        ctx,
        actor_bundle=bundle_a,
        critic_bundle=bundle_a,
        opp_spec=str(bundle_b),
        cfg=cfg,
    )
    assert frames == 2 * int(round(4.0 * 15.0))
    bank, _ = select_and_expand_blunders(cands, cfg, frames_scanned=frames)
    for snap in bank:
        assert snap.num_blue == 1 and snap.num_orange == 2


def test_ko_beat_dedicated_zone_not_starved_by_center_field() -> None:
    cfg = CriticSurpriseConfig(
        team_size=1,
        tick_skip=8,
        min_drop=0.20,
        min_pre_v=-0.40,
        rewind_s=1.5,
        nms_s=2.0,
        max_per_zone=2,
        pair_mirror=False,
        pair_team_swap=False,
    )
    # 3 high-drop general blunders sitting in exact center ball zone (0,0,93)
    gen_cands = []
    for i in range(3):
        seg = [_rec(100 + t, 0.40 if t < 30 else -0.20, bpos=(0.0, 0.0, 93.0), bvel=(0.0, 0.0, 0.0)) for t in range(40)]
        gen_cands.extend(_mine_segment_blunders(seg, agudo_is_blue=True, cfg=cfg, source=f"gen_{i}"))
    # 2 early ko_beat blunders also near center ball (0,0,93) with lower drop than general
    ko_cands = []
    for i in range(2):
        seg = [_rec(t, 0.15 if t < 32 else -0.15, bpos=(0.0, 0.0, 93.0), bvel=(0.0, 0.0, 0.0)) for t in range(42)]
        ko_cands.extend(_mine_segment_blunders(seg, agudo_is_blue=True, cfg=cfg, source=f"ko_{i}"))

    _, stats = select_and_expand_blunders(gen_cands + ko_cands, cfg, frames_scanned=200)
    assert ko_cands[0].zone_key[0] == -1
    assert stats.category_counts_selected["general_blunder"] == 2
    assert stats.category_counts_selected["ko_beat"] == 2


def test_v2_category_zone_dedup_and_orange_perspective() -> None:
    cfg = CriticSurpriseConfig(
        team_size=2,
        tick_skip=8,
        min_drop=0.20,
        min_pre_v=-0.40,
        rewind_s=1.2,
        nms_s=2.0,
        max_per_zone=1,
        pair_mirror=False,
        pair_team_swap=False,
    )
    # Orange perspective: own goal is +5120, attacking half is y < 0
    bb_orange = [
        _rec(
            120 + t,
            0.10 if t < 28 else -0.25,
            bpos=(500.0, 4400.0, 620.0 if t >= 26 else 120.0),
        )
        for t in range(36)
    ]
    whiff_orange = [
        _rec(
            160 + t,
            0.55 if t < 28 else 0.05,
            bpos=(100.0, -3200.0, 110.0),
            bvel=(0.0, -500.0, 0.0),
        )
        for t in range(36)
    ]
    # Also test surprise_up on same ball zone as whiff_orange -> separate (category, zone_key) dedup!
    up_orange = [
        _rec(
            200 + t,
            -0.20 if t < 28 else 0.35,
            bpos=(100.0, -3200.0, 110.0),
            bvel=(0.0, -500.0, 0.0),
        )
        for t in range(36)
    ]
    c_bb = _mine_segment_blunders(bb_orange, agudo_is_blue=False, cfg=cfg, source="bb_o")
    c_wh = _mine_segment_blunders(whiff_orange, agudo_is_blue=False, cfg=cfg, source="wh_o")
    c_up = _mine_segment_blunders(up_orange, agudo_is_blue=False, cfg=cfg, source="up_o")
    c_wh_dup = _mine_segment_blunders(whiff_orange, agudo_is_blue=False, cfg=cfg, source="wh_o2")
    assert c_bb[0].category == "own_backboard_aerial"
    assert c_wh[0].category == "offensive_whiff"
    assert c_up[0].category == "surprise_up"

    _, stats = select_and_expand_blunders(c_bb + c_wh + c_wh_dup + c_up, cfg, frames_scanned=108)
    assert stats.category_counts_selected["own_backboard_aerial"] == 1
    assert stats.category_counts_selected["offensive_whiff"] == 1
    assert stats.category_counts_selected["surprise_up"] == 1
    assert stats.selected_unique == 3
