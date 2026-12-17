"""Critic-surprise v2 pre-blunder & breakthrough miner (1-2s lead-time drills for PPO).

Records live vectorized RocketSim matches (e.g. Agudo vs GalactusV2 / Nexto) and uses
a trained zero-sum / HL-Gauss critic V_sparse(s) to detect both sharp negative drops
(blunders) and symmetric positive breakthroughs (`surprise_up`):
    surprise_drop = V_agudo(s_{t - lead}) - V_agudo(s_t)
    surprise_up   = V_agudo(s_t) - V_agudo(s_{t - lead})

Each detected event is rewound by `rewind_s` (1.0-2.0s prior) so the resulting
ArenaSnapshot gives the policy actionable runway to act, tagged into tactical buckets:
  - `ko_beat`: lost or scuffed early kickoff (<= 3.5s after kickoff)
  - `slow_roller`: low, slow (<65 kph) ball in defending half / goal-line danger
  - `own_backboard_aerial`: airborne ball (>= 500 uu) near own goal / backboard
  - `ceiling_high_aerial`: very high aerial / ceiling plays (ball_z >= 900 uu)
  - `aerial_beat`: remaining mid-field aerial challenges (ball_z >= 350 uu)
  - `demo_5s`: Agudo player gets demolished right around the critic drop
  - `offensive_whiff`: high-value attacking-half breakdown (V_pre >= 0.45) without opp goal
  - `general_blunder`: other sharp negative value swings (e.g., missed clears/shots)
  - `surprise_up`: symmetric positive critic surprise (unexpected winning breakthroughs/goals)
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rl.curriculum.miner import _canonical_zone_key
from rl.eval.fast_batch import BatchedEvalContext, EXTERNAL_BOT_NAMES, _entity_tx_act_batch
from sim_core import (
    TERMINAL_NORMAL,
    ArenaSnapshot,
    make_sim_group,
    mirror_snapshot,
    snapshot_summary,
    swap_snapshot_teams,
)

GOAL_Y = 5120.0
UU_PER_SEC_TO_KPH = 0.036

BLUNDER_CATEGORIES: tuple[str, ...] = (
    "ko_beat",
    "slow_roller",
    "own_backboard_aerial",
    "ceiling_high_aerial",
    "aerial_beat",
    "demo_5s",
    "offensive_whiff",
    "general_blunder",
    "surprise_up",
)


@dataclass
class CriticSurpriseConfig:
    """Configuration for live RocketSim critic-surprise blunder mining."""

    team_size: int = 2
    orange_team_size: int | None = None
    num_arenas: int = 16
    regulation_seconds: float = 180.0
    tick_skip: int = 8
    action_delay: int = 7
    base_seed: int = 20261218
    action_temp: float = 0.0
    opp_temp: float = 0.0

    # Blunder trigger thresholds (on Agudo-perspective V_sparse in [-1, 1])
    min_drop: float = 0.18
    min_pre_v: float = -0.55
    drop_lookback_min_s: float = 0.5
    drop_lookback_max_s: float = 1.6
    rewind_s: float = 1.5
    nms_s: float = 2.5

    # Classification thresholds
    ko_window_s: float = 3.5
    slow_ball_max_z: float = 230.0
    slow_ball_max_kph: float = 65.0
    slow_ball_max_own_goal_dist: float = 4200.0
    own_backboard_min_z: float = 500.0
    own_backboard_max_goal_dist2d: float = 2200.0
    own_backboard_max_endwall_dist: float = 1300.0
    ceiling_aerial_min_z: float = 900.0
    aerial_min_z: float = 350.0
    offensive_whiff_min_pre_v: float = 0.45

    # Symmetric positive surprise (`surprise_up`)
    include_surprise_up: bool = True
    max_up_pre_v: float | None = None  # Defaults to -min_pre_v when None

    # Output caps & symmetry
    max_unique_states: int = 2000
    max_per_zone: int = 12
    max_per_category: int = 600
    pair_mirror: bool = True
    pair_team_swap: bool = True


@dataclass
class BlunderCandidate:
    """A single rewinded pre-blunder ArenaSnapshot candidate with diagnostics."""

    snapshot: ArenaSnapshot
    drop: float
    pre_v: float
    post_v: float
    category: str
    zone_key: tuple[int, ...]
    source: str
    team_size: int
    blunder_step: int
    spawn_step: int
    direction: str = "down"


@dataclass
class _FrameRecord:
    """Compact per-step telemetry kept for the active arena segment."""

    snapshot: ArenaSnapshot
    v_agudo: float
    ball_pos: tuple[float, float, float]
    ball_vel: tuple[float, float, float]
    agudo_min_d_ball: float
    opp_min_d_ball: float
    agudo_any_demoed: bool
    steps_since_ko: int


@dataclass
class BlunderMineStats:
    """Summary counts emitted alongside mined drill banks."""

    frames_scanned: int = 0
    raw_blunders: int = 0
    selected_unique: int = 0
    final_bank_size: int = 0
    category_counts_raw: dict[str, int] = field(default_factory=dict)
    category_counts_selected: dict[str, int] = field(default_factory=dict)
    mean_drop_selected: float = 0.0
    mean_pre_v_selected: float = 0.0


def _blunder_zone_key(
    snap: ArenaSnapshot, category: str, steps_since_ko: int
) -> tuple[int, ...]:
    """Return spatial dedup zone key, giving `ko_beat` dedicated kickoff-formation zones."""
    base = _canonical_zone_key(snap)
    if category != "ko_beat":
        return base
    info = snapshot_summary(snap)
    cars = info.get("car_pos") or []
    nb = int(info.get("num_blue", 0))
    blue_lead = min(cars[:nb], key=lambda p: abs(p[1])) if nb > 0 and cars[:nb] else (0.0, 0.0, 0.0)
    orng_cars = cars[nb:]
    orng_lead = min(orng_cars, key=lambda p: abs(p[1])) if orng_cars else (0.0, 0.0, 0.0)
    return (
        -1,
        int(abs(blue_lead[0]) // 350.0),
        int(abs(blue_lead[1]) // 500.0),
        int(abs(orng_lead[0]) // 350.0),
        int(abs(orng_lead[1]) // 500.0),
        int(max(0, steps_since_ko) // 8),
        *base,
    )


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    dz = float(a[2]) - float(b[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def classify_blunder_category(
    frames: list[_FrameRecord],
    *,
    spawn_idx: int,
    blunder_idx: int,
    agudo_is_blue: bool,
    cfg: CriticSurpriseConfig,
    hz: float,
    pre_idx: int | None = None,
    pre_v: float | None = None,
    is_surprise_up: bool = False,
    opponent_scored_at_end: bool = False,
) -> str:
    """Classify a detected critic-surprise window into an actionable Rocket League bucket."""
    if is_surprise_up:
        return "surprise_up"

    hi = min(len(frames) - 1, blunder_idx + max(1, int(round(0.75 * hz))))
    lo = max(0, min(spawn_idx, blunder_idx - max(1, int(round(0.75 * hz)))))

    # 1) Demo check: Agudo gets demoed cleanly around blunder
    baseline_demo = frames[max(0, spawn_idx)].agudo_any_demoed
    if not baseline_demo and any(frames[k].agudo_any_demoed for k in range(lo, hi + 1)):
        return "demo_5s"

    fr_err = frames[blunder_idx]
    ko_steps = max(1, int(round(cfg.ko_window_s * hz)))
    if fr_err.steps_since_ko <= ko_steps:
        return "ko_beat"

    # 2) Split aerial plays: own_backboard_aerial -> ceiling_high_aerial
    win_start = max(0, blunder_idx - max(1, int(round(0.6 * hz))))
    own_goal_y = -GOAL_Y if agudo_is_blue else GOAL_Y
    for k in range(win_start, hi + 1):
        bx, by, bz = frames[k].ball_pos
        d2_own = math.hypot(bx, by - own_goal_y)
        endwall_dist = (by - (-GOAL_Y)) if agudo_is_blue else (GOAL_Y - by)
        if bz >= cfg.own_backboard_min_z and (
            d2_own <= cfg.own_backboard_max_goal_dist2d
            or endwall_dist <= cfg.own_backboard_max_endwall_dist
        ):
            return "own_backboard_aerial"

    max_z = max(frames[k].ball_pos[2] for k in range(win_start, hi + 1))
    if max_z >= cfg.ceiling_aerial_min_z:
        return "ceiling_high_aerial"

    # 3) Offensive whiff: high-value attacking-half breakdown without opponent scoring
    eff_pre_v = (
        float(pre_v)
        if pre_v is not None
        else (
            frames[pre_idx].v_agudo
            if pre_idx is not None
            else frames[max(0, spawn_idx)].v_agudo
        )
    )
    ref_idx = pre_idx if pre_idx is not None else blunder_idx
    in_att_half = (
        (frames[ref_idx].ball_pos[1] > 0.0 or fr_err.ball_pos[1] > 0.0)
        if agudo_is_blue
        else (frames[ref_idx].ball_pos[1] < 0.0 or fr_err.ball_pos[1] < 0.0)
    )
    if (
        not opponent_scored_at_end
        and eff_pre_v >= cfg.offensive_whiff_min_pre_v
        and in_att_half
    ):
        return "offensive_whiff"

    # 4) Remaining mid-field aerial challenges
    if max_z >= cfg.aerial_min_z:
        return "aerial_beat"

    # 5) Slow roller danger: low slow ball inside own defensive half / goal approach
    own_goal = (0.0, own_goal_y, 0.0)
    for k in range(win_start, hi + 1):
        fk = frames[k]
        bpos = fk.ball_pos
        bvel = fk.ball_vel
        bspeed_kph = math.sqrt(bvel[0] ** 2 + bvel[1] ** 2 + bvel[2] ** 2) * UU_PER_SEC_TO_KPH
        d_own = _dist3(bpos, own_goal)
        v_to_own = -bvel[1] if agudo_is_blue else bvel[1]
        if (
            bpos[2] <= cfg.slow_ball_max_z
            and bspeed_kph <= cfg.slow_ball_max_kph
            and d_own <= cfg.slow_ball_max_own_goal_dist
            and (v_to_own > -150.0 or fk.opp_min_d_ball <= fk.agudo_min_d_ball + 400.0)
        ):
            return "slow_roller"

    return "general_blunder"


def _mine_segment_blunders(
    frames: list[_FrameRecord],
    *,
    agudo_is_blue: bool,
    cfg: CriticSurpriseConfig,
    source: str,
    terminal_agudo_v: float | None = None,
) -> list[BlunderCandidate]:
    """Scan one contiguous kickoff->goal/timeout segment for sharp V_agudo swings."""
    hz = 120.0 / float(max(1, cfg.tick_skip))
    k_min = max(1, int(round(cfg.drop_lookback_min_s * hz)))
    k_max = max(k_min, int(round(cfg.drop_lookback_max_s * hz)))
    k_rewind = max(1, int(round(cfg.rewind_s * hz)))
    k_nms = max(1, int(round(cfg.nms_s * hz)))

    n = len(frames)
    if n <= k_min + 2:
        return []

    eff_ots = int(cfg.orange_team_size) if cfg.orange_team_size is not None else int(cfg.team_size)
    need_swap = not agudo_is_blue and int(cfg.team_size) != eff_ots

    # Negative drops (blunders)
    raw_neg: list[tuple[float, int, float, float, int, bool]] = []
    for t in range(k_min, n):
        v_post = frames[t].v_agudo
        w_lo = max(0, t - k_max)
        w_hi = t - k_min
        pre_idx = max(range(w_lo, w_hi + 1), key=lambda k: frames[k].v_agudo)
        v_pre = frames[pre_idx].v_agudo
        if v_pre < cfg.min_pre_v:
            continue
        drop = v_pre - v_post
        if drop >= cfg.min_drop:
            raw_neg.append((drop, t, v_pre, v_post, pre_idx, False))

    # Also treat a conceded goal (ground-truth terminal -1.0) as a critic-surprise peak
    # at the final pre-goal frame whenever the critic still rated V_pre >= min_pre_v 1-2s earlier.
    if terminal_agudo_v is not None and terminal_agudo_v < 0.0:
        t_end = n - 1
        w_lo = max(0, n - k_max)
        w_hi = max(0, n - k_min)
        if w_hi >= w_lo:
            pre_idx = max(range(w_lo, w_hi + 1), key=lambda k: frames[k].v_agudo)
            v_pre = frames[pre_idx].v_agudo
            drop = v_pre - float(terminal_agudo_v)
            if v_pre >= cfg.min_pre_v and drop >= cfg.min_drop:
                raw_neg.append((drop, t_end, v_pre, float(terminal_agudo_v), pre_idx, True))

    # Symmetric positive surprises (`surprise_up`: unexpected winning breakthroughs/goals)
    raw_pos: list[tuple[float, int, float, float, int, bool]] = []
    if cfg.include_surprise_up:
        max_up_pre = (
            float(cfg.max_up_pre_v) if cfg.max_up_pre_v is not None else -float(cfg.min_pre_v)
        )
        for t in range(k_min, n):
            v_post = frames[t].v_agudo
            w_lo = max(0, t - k_max)
            w_hi = t - k_min
            pre_idx = min(range(w_lo, w_hi + 1), key=lambda k: frames[k].v_agudo)
            v_pre = frames[pre_idx].v_agudo
            if v_pre > max_up_pre:
                continue
            gain = v_post - v_pre
            if gain >= cfg.min_drop:
                raw_pos.append((gain, t, v_pre, v_post, pre_idx, False))

        if terminal_agudo_v is not None and terminal_agudo_v > 0.0:
            t_end = n - 1
            w_lo = max(0, n - k_max)
            w_hi = max(0, n - k_min)
            if w_hi >= w_lo:
                pre_idx = min(range(w_lo, w_hi + 1), key=lambda k: frames[k].v_agudo)
                v_pre = frames[pre_idx].v_agudo
                gain = float(terminal_agudo_v) - v_pre
                if v_pre <= max_up_pre and gain >= cfg.min_drop:
                    raw_pos.append((gain, t_end, v_pre, float(terminal_agudo_v), pre_idx, True))

    out: list[BlunderCandidate] = []
    for is_up, raw_peaks in ((False, raw_neg), (True, raw_pos)):
        raw_peaks.sort(key=lambda item: item[0], reverse=True)
        taken: list[int] = []
        for mag, t_err, v_pre, v_post, pre_idx, is_term in raw_peaks:
            if any(abs(t_err - prev) < k_nms for prev in taken):
                continue
            taken.append(t_err)
            spawn_idx = max(0, t_err - k_rewind)
            raw_snap = frames[spawn_idx].snapshot
            snap = swap_snapshot_teams(raw_snap) if need_swap else raw_snap
            opp_scored = bool(
                not is_up
                and is_term
                and terminal_agudo_v is not None
                and terminal_agudo_v < 0.0
            )
            cat = classify_blunder_category(
                frames,
                spawn_idx=spawn_idx,
                blunder_idx=t_err,
                agudo_is_blue=agudo_is_blue,
                cfg=cfg,
                hz=hz,
                pre_idx=pre_idx,
                pre_v=v_pre,
                is_surprise_up=is_up,
                opponent_scored_at_end=opp_scored,
            )
            out.append(
                BlunderCandidate(
                    snapshot=snap,
                    drop=float(mag),
                    pre_v=float(v_pre),
                    post_v=float(v_post),
                    category=cat,
                    zone_key=_blunder_zone_key(snap, cat, frames[spawn_idx].steps_since_ko),
                    source=source,
                    team_size=int(cfg.team_size),
                    blunder_step=int(t_err),
                    spawn_step=int(spawn_idx),
                    direction="up" if is_up else "down",
                )
            )
    return out


@torch.no_grad()
def _batch_critic_v_sparse(
    critic_model: torch.nn.Module,
    entities: torch.Tensor,
    entity_mask: torch.Tensor,
    *,
    device: torch.device,
    use_bf16: bool,
) -> np.ndarray:
    """Evaluate zero-mean-clipped critic V_sparse(s) for a batch of player entities."""
    eb = entities.to(device, non_blocking=False)
    mb = entity_mask.to(device, non_blocking=False)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
        vs, _ = critic_model.critic_values(eb, mb)  # type: ignore[operator]
    return vs.detach().float().cpu().numpy()


@torch.no_grad()
def collect_critic_surprise_candidates(
    ctx: BatchedEvalContext,
    *,
    actor_bundle: str | Path,
    critic_bundle: str | Path,
    opp_spec: str,
    cfg: CriticSurpriseConfig,
    source_label: str | None = None,
) -> tuple[list[BlunderCandidate], int]:
    """Run paired side-swapped RocketSim matches and mine pre-blunder candidates.

    Runs `num_arenas` total arenas split evenly between Agudo=Blue (`grp0`) and
    Agudo=Orange (`grp1`) to guarantee exact Blue/Orange symmetry on kickoffs.
    Returns `(candidates, total_frames_scanned)`.
    """
    ts = int(cfg.team_size)
    ots = int(cfg.orange_team_size) if cfg.orange_team_size is not None else ts
    p_per_arena = ts + ots
    n_pairs = max(1, (int(cfg.num_arenas) + 1) // 2)
    t_skip = max(1, int(cfg.tick_skip))
    hz = 120.0 / float(t_skip)
    reg_steps = max(2, int(round(float(cfg.regulation_seconds) * hz)))

    actor_model = ctx._get_entity_model(actor_bundle)
    critic_model = (
        actor_model
        if str(actor_bundle) == str(critic_bundle)
        else ctx._get_entity_model(critic_bundle)
    )
    was_train_a = bool(actor_model.training)
    was_train_c = bool(critic_model.training)
    actor_model.eval()
    critic_model.eval()

    opp_key = str(opp_spec).strip().lower()
    is_external = opp_key in EXTERNAL_BOT_NAMES
    opp_bot = ctx._get_external_bot(opp_key) if is_external else None
    opp_model = None if is_external else ctx._get_entity_model(opp_spec)
    if opp_model is not None:
        opp_model.eval()

    t_per_grp = max(1, min(n_pairs, max(1, ctx.sim_threads // 2)))
    base_sim_kwargs: dict[str, Any] = {
        "num_arenas": n_pairs,
        "base_seed": int(cfg.base_seed),
        "num_threads": t_per_grp,
        "tick_skip": t_skip,
        "action_delay": min(t_skip - 1, max(0, int(cfg.action_delay))),
        "no_touch_seconds": 0.0,
        "max_episode_seconds": 0.0,
        "collision_meshes_dir": ctx.repo_root / "assets",
        "pin_memory": ctx.device.type == "cuda",
        "use_direct_controls": True,
    }
    # grp0: Agudo = Blue (ts) vs Opponent = Orange (ots)
    # grp1: Opponent = Blue (ots) vs Agudo = Orange (ts)
    grp0, buf0 = make_sim_group(team_size=ts, orange_team_size=ots, **base_sim_kwargs)
    grp1, buf1 = make_sim_group(team_size=ots, orange_team_size=ts, **base_sim_kwargs)

    candidates: list[BlunderCandidate] = []
    frames_scanned = 0
    src_name = source_label or f"{Path(str(actor_bundle)).name}_vs_{opp_key}_{ts}v{ots}"

    try:
        grp0.reset_all()
        grp1.reset_all()

        agudo_idx_0 = torch.tensor(
            [a * p_per_arena + lp for a in range(n_pairs) for lp in range(ts)],
            dtype=torch.long,
        )
        agudo_idx_1 = torch.tensor(
            [a * p_per_arena + lp for a in range(n_pairs) for lp in range(ots, p_per_arena)],
            dtype=torch.long,
        )
        opp_idx_0 = torch.tensor(
            [a * p_per_arena + lp for a in range(n_pairs) for lp in range(ts, p_per_arena)],
            dtype=torch.long,
        )
        opp_idx_1 = torch.tensor(
            [a * p_per_arena + lp for a in range(n_pairs) for lp in range(ots)],
            dtype=torch.long,
        )
        n_ag_half = agudo_idx_0.numel()
        n_op_half = opp_idx_0.numel()
        opp_lps_0 = [lp for _a in range(n_pairs) for lp in range(ts, p_per_arena)]
        opp_lps_1 = [lp for _a in range(n_pairs) for lp in range(ots)]
        opp_lps_all = opp_lps_0 + opp_lps_1

        segs0: list[list[_FrameRecord]] = [[] for _ in range(n_pairs)]
        segs1: list[list[_FrameRecord]] = [[] for _ in range(n_pairs)]
        ko_steps0 = np.zeros(n_pairs, dtype=np.int64)
        ko_steps1 = np.zeros(n_pairs, dtype=np.int64)

        def _flush_segment(
            seg: list[_FrameRecord],
            *,
            agudo_is_blue: bool,
            tag: str,
            terminal_agudo_v: float | None = None,
        ) -> None:
            if seg:
                candidates.extend(
                    _mine_segment_blunders(
                        seg,
                        agudo_is_blue=agudo_is_blue,
                        cfg=cfg,
                        source=tag,
                        terminal_agudo_v=terminal_agudo_v,
                    )
                )
                seg.clear()

        for step_i in range(reg_steps):
            ent_a = torch.cat([buf0.entities[agudo_idx_0], buf1.entities[agudo_idx_1]], dim=0)
            em_a = torch.cat([buf0.entity_mask[agudo_idx_0], buf1.entity_mask[agudo_idx_1]], dim=0)
            am_a = torch.cat([buf0.action_mask[agudo_idx_0], buf1.action_mask[agudo_idx_1]], dim=0)

            # Capture arena states & snapshots BEFORE sim_group async step
            st0 = [grp0.get_arena_state(a) for a in range(n_pairs)]
            st1 = [grp1.get_arena_state(a) for a in range(n_pairs)]
            sn0 = [grp0.capture_snapshot(a) for a in range(n_pairs)]
            sn1 = [grp1.capture_snapshot(a) for a in range(n_pairs)]

            if is_external:
                ctrls_a = _entity_tx_act_batch(
                    actor_model,
                    ent_a,
                    em_a,
                    am_a,
                    device=ctx.device,
                    use_bf16=ctx.use_bf16,
                    temperature=float(cfg.action_temp),
                )
                buf0.controls[agudo_idx_0] = ctrls_a[:n_ag_half]
                buf1.controls[agudo_idx_1] = ctrls_a[n_ag_half:]

                assert opp_bot is not None
                opp_states = [s for s in st0 for _ in range(ots)] + [s for s in st1 for _ in range(ots)]
                opp_am = torch.cat([buf0.action_mask[opp_idx_0], buf1.action_mask[opp_idx_1]], dim=0)
                _, ctrls_b_np = opp_bot.act_batch_controls(
                    opp_states, opp_lps_all, opp_am, need_action90=False
                )
                ctrls_b = torch.from_numpy(np.ascontiguousarray(ctrls_b_np, dtype=np.float32))
                buf0.controls[opp_idx_0] = ctrls_b[:n_op_half]
                buf1.controls[opp_idx_1] = ctrls_b[n_op_half:]

                grp0.step_first_half_async()
                grp1.step_first_half_async()
            else:
                ent_b = torch.cat([buf0.entities[opp_idx_0], buf1.entities[opp_idx_1]], dim=0)
                em_b = torch.cat([buf0.entity_mask[opp_idx_0], buf1.entity_mask[opp_idx_1]], dim=0)
                am_b = torch.cat([buf0.action_mask[opp_idx_0], buf1.action_mask[opp_idx_1]], dim=0)
                grp0.step_first_half_async()
                grp1.step_first_half_async()
                ctrls_a = _entity_tx_act_batch(
                    actor_model,
                    ent_a,
                    em_a,
                    am_a,
                    device=ctx.device,
                    use_bf16=ctx.use_bf16,
                    temperature=float(cfg.action_temp),
                )
                assert opp_model is not None
                ctrls_b = _entity_tx_act_batch(
                    opp_model,
                    ent_b,
                    em_b,
                    am_b,
                    device=ctx.device,
                    use_bf16=ctx.use_bf16,
                    temperature=float(cfg.opp_temp),
                )
                buf0.controls[agudo_idx_0] = ctrls_a[:n_ag_half]
                buf1.controls[agudo_idx_1] = ctrls_a[n_ag_half:]
                buf0.controls[opp_idx_0] = ctrls_b[:n_op_half]
                buf1.controls[opp_idx_1] = ctrls_b[n_op_half:]

            # Score Agudo states with live HL-Gauss critic while sim_group steps in C++
            v_all = _batch_critic_v_sparse(
                critic_model,
                ent_a,
                em_a,
                device=ctx.device,
                use_bf16=ctx.use_bf16,
            ).reshape(2 * n_pairs, ts)
            v0 = v_all[:n_pairs].mean(axis=1)
            v1 = v_all[n_pairs:].mean(axis=1)

            grp0.sync()
            grp1.sync()
            grp0.step_second_half_async()
            grp1.step_second_half_async()
            grp0.sync()
            grp1.sync()

            ko_steps0 += 1
            ko_steps1 += 1
            frames_scanned += 2 * n_pairs

            for a in range(n_pairs):
                s0 = st0[a]
                bp0 = tuple(float(x) for x in s0["ball"]["pos"])
                bv0 = tuple(float(x) for x in s0["ball"]["vel"])
                cars0 = s0["cars"]
                ag_cars0 = [c for c in cars0 if int(c["team"]) == 0]
                op_cars0 = [c for c in cars0 if int(c["team"]) == 1]
                segs0[a].append(
                    _FrameRecord(
                        snapshot=sn0[a],
                        v_agudo=float(v0[a]),
                        ball_pos=(bp0[0], bp0[1], bp0[2]),
                        ball_vel=(bv0[0], bv0[1], bv0[2]),
                        agudo_min_d_ball=min(_dist3(tuple(c["pos"]), bp0) for c in ag_cars0),
                        opp_min_d_ball=min(_dist3(tuple(c["pos"]), bp0) for c in op_cars0),
                        agudo_any_demoed=any(bool(c.get("is_demoed", False)) for c in ag_cars0),
                        steps_since_ko=int(ko_steps0[a]),
                    )
                )

                s1 = st1[a]
                bp1 = tuple(float(x) for x in s1["ball"]["pos"])
                bv1 = tuple(float(x) for x in s1["ball"]["vel"])
                cars1 = s1["cars"]
                ag_cars1 = [c for c in cars1 if int(c["team"]) == 1]
                op_cars1 = [c for c in cars1 if int(c["team"]) == 0]
                segs1[a].append(
                    _FrameRecord(
                        snapshot=sn1[a],
                        v_agudo=float(v1[a]),
                        ball_pos=(bp1[0], bp1[1], bp1[2]),
                        ball_vel=(bv1[0], bv1[1], bv1[2]),
                        agudo_min_d_ball=min(_dist3(tuple(c["pos"]), bp1) for c in ag_cars1),
                        opp_min_d_ball=min(_dist3(tuple(c["pos"]), bp1) for c in op_cars1),
                        agudo_any_demoed=any(bool(c.get("is_demoed", False)) for c in ag_cars1),
                        steps_since_ko=int(ko_steps1[a]),
                    )
                )

            t0 = buf0.terminals[0::p_per_arena].numpy()
            if np.any(t0 == TERMINAL_NORMAL):
                r0 = buf0.rewards[0::p_per_arena, 0].numpy()
                for a in np.nonzero(t0 == TERMINAL_NORMAL)[0]:
                    ai = int(a)
                    # grp0: Agudo is Blue (slot 0)
                    term_v = 1.0 if r0[ai] > 0.0 else (-1.0 if r0[ai] < 0.0 else None)
                    _flush_segment(
                        segs0[ai],
                        agudo_is_blue=True,
                        tag=f"{src_name}_g0a{ai}_s{step_i}",
                        terminal_agudo_v=term_v,
                    )
                    ko_steps0[ai] = 0

            t1 = buf1.terminals[0::p_per_arena].numpy()
            if np.any(t1 == TERMINAL_NORMAL):
                r1 = buf1.rewards[0::p_per_arena, 0].numpy()
                for a in np.nonzero(t1 == TERMINAL_NORMAL)[0]:
                    ai = int(a)
                    # grp1: Opponent is Blue (slot 0), Agudo is Orange
                    term_v = -1.0 if r1[ai] > 0.0 else (1.0 if r1[ai] < 0.0 else None)
                    _flush_segment(
                        segs1[ai],
                        agudo_is_blue=False,
                        tag=f"{src_name}_g1a{ai}_s{step_i}",
                        terminal_agudo_v=term_v,
                    )
                    ko_steps1[ai] = 0

        for a in range(n_pairs):
            _flush_segment(segs0[a], agudo_is_blue=True, tag=f"{src_name}_g0a{a}_end")
            _flush_segment(segs1[a], agudo_is_blue=False, tag=f"{src_name}_g1a{a}_end")
    finally:
        del grp0, grp1, buf0, buf1
        if was_train_a:
            actor_model.train()
        if was_train_c:
            critic_model.train()

    return candidates, frames_scanned


def select_and_expand_blunders(
    candidates: list[BlunderCandidate],
    cfg: CriticSurpriseConfig,
    *,
    frames_scanned: int = 0,
) -> tuple[list[ArenaSnapshot], BlunderMineStats]:
    """Rank blunders by surprise magnitude, balance categories & zones, and expand 4-way."""
    raw_counts = Counter(c.category for c in candidates)
    ordered = sorted(candidates, key=lambda c: c.drop, reverse=True)

    zone_counts: dict[tuple[str, tuple[int, ...]], int] = {}
    cat_counts: dict[str, int] = {}
    selected: list[BlunderCandidate] = []

    for item in ordered:
        if len(selected) >= int(cfg.max_unique_states):
            break
        if cfg.max_per_category > 0 and cat_counts.get(item.category, 0) >= cfg.max_per_category:
            continue
        zk = (item.category, item.zone_key)
        cur_z = zone_counts.get(zk, 0)
        if cfg.max_per_zone > 0 and cur_z >= cfg.max_per_zone:
            continue
        zone_counts[zk] = cur_z + 1
        cat_counts[item.category] = cat_counts.get(item.category, 0) + 1
        selected.append(item)

    eff_ots = int(cfg.orange_team_size) if cfg.orange_team_size is not None else int(cfg.team_size)
    allow_team_swap = bool(cfg.pair_team_swap and int(cfg.team_size) == eff_ots)

    bank: list[ArenaSnapshot] = []
    for item in selected:
        base = item.snapshot
        bank.append(base)
        if cfg.pair_mirror:
            bank.append(mirror_snapshot(base))
        if allow_team_swap:
            sw = swap_snapshot_teams(base)
            bank.append(sw)
            if cfg.pair_mirror:
                bank.append(mirror_snapshot(sw))

    n_sel = len(selected)
    stats = BlunderMineStats(
        frames_scanned=int(frames_scanned),
        raw_blunders=len(candidates),
        selected_unique=n_sel,
        final_bank_size=len(bank),
        category_counts_raw={k: int(raw_counts.get(k, 0)) for k in BLUNDER_CATEGORIES},
        category_counts_selected={k: int(cat_counts.get(k, 0)) for k in BLUNDER_CATEGORIES},
        mean_drop_selected=(sum(s.drop for s in selected) / n_sel) if n_sel else 0.0,
        mean_pre_v_selected=(sum(s.pre_v for s in selected) / n_sel) if n_sel else 0.0,
    )
    return bank, stats
