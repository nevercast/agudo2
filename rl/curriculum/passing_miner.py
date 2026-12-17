"""Cross-Pitch Passing Reverse-Curriculum Miner (2v2 / 3v3).

Detects cross-pitch ground (`max_z < 250`) and air (`max_z >= 250`) passing plays from
both state-only `StateTrajectory` streams and live RocketSim rollouts:
  1. Teammate A ball touch -> Teammate B ball touch within `[0.4s, 2.5s]`
     (no opponent interception in between)
  2. Lateral pitch span `|ball_x(t_B) - ball_x(t_A)| >= 1800 uu`
  3. Followed within `2.5s` by a shot toward opponent net, `+Delta V >= 0.18`, or goal.

Generates configurable stepped reverse-curriculum rewind rungs (e.g., 6 points spaced
500ms apart `[0.5, 1.0, 1.5, 2.0, 2.5, 3.0]` before the receiver touch / shot), records
rung offsets in metadata, and preserves valid Klein symmetry (`num_blue == team_size`,
`num_orange == orange_team_size`).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from rl.curriculum.dataset import StateTrajectory
from rl.curriculum.miner import _canonical_zone_key
from rl.curriculum.sfl import compute_zero_sum_learnability
from rl.curriculum.value_model import score_snapshots_zero_sum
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
GRAVITY_Z = 650.0

PASS_CATEGORIES: tuple[str, ...] = ("ground_pass", "air_pass")

DEFAULT_REWIND_OFFSETS_S: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)

DEFAULT_SPACING_SCHEDULES: dict[str, tuple[float, ...]] = {
    "3x1000ms": (1.0, 2.0, 3.0),
    "4x500ms_tight": (0.5, 1.0, 1.5, 2.0),
    "5x500ms_capped": (0.5, 1.0, 1.5, 2.0, 2.5),
    "6x500ms": (0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
    "8x375ms": (0.375, 0.75, 1.125, 1.5, 1.875, 2.25, 2.625, 3.0),
}


@dataclass
class PassingMinerConfig:
    """Configuration for cross-pitch passing detection and reverse-curriculum generation."""

    team_size: int = 2
    orange_team_size: int | None = None
    sample_dt: float = 8.0 / 120.0

    # Ball touch detection from physics impulses + car proximity
    min_impulse_uu_s: float = 220.0
    max_touch_car_dist: float = 380.0
    same_car_merge_steps: int = 2

    # Cross-pitch pass pairing criteria
    pass_min_dt_s: float = 0.4
    pass_max_dt_s: float = 2.5
    min_lateral_span_x: float = 1800.0
    air_pass_min_z: float = 250.0

    # Follow-up confirmation within `followup_window_s` after receiver touch t_B
    followup_window_s: float = 2.5
    min_shot_speed_uu_s: float = 850.0
    shot_target_max_x: float = 1400.0
    shot_max_time_to_goal_s: float = 3.0
    min_delta_v: float = 0.18

    # Stepped reverse-curriculum rewind offsets (seconds before anchor)
    rewind_offsets_s: tuple[float, ...] = DEFAULT_REWIND_OFFSETS_S
    anchor_mode: str = "receiver_touch"  # "receiver_touch" or "shot"

    # Deduplication, capping & symmetry
    nms_s: float = 2.5
    max_unique_events: int = 600
    max_per_zone: int = 12
    max_per_category: int = 400
    pair_mirror: bool = True
    pair_team_swap: bool = True


@dataclass
class BallTouch:
    """Detected car-ball touch event in a trajectory segment."""

    step: int
    car_idx: int
    team: int  # 0 = Blue, 1 = Orange
    ball_pos: tuple[float, float, float]
    ball_vel: tuple[float, float, float]
    impulse: float


@dataclass
class PassFrame:
    """Per-frame kinematic + optional value summary used by the passing miner."""

    snapshot: ArenaSnapshot
    ball_pos: tuple[float, float, float]
    ball_vel: tuple[float, float, float]
    car_pos: list[tuple[float, float, float]]
    num_blue: int
    num_orange: int
    v_blue: float | None = None


@dataclass
class PassingPlayEvent:
    """A confirmed cross-pitch passing play with extracted reverse-curriculum rungs."""

    category: str  # "ground_pass" | "air_pass"
    team: int  # 0 = Blue, 1 = Orange
    passer_car_idx: int
    receiver_car_idx: int
    pass_step: int
    receive_step: int
    anchor_step: int
    shot_step: int | None
    lateral_span_x: float
    max_z: float
    delta_v: float
    goal_confirmed: bool
    score: float
    zone_key: tuple[int, ...]
    source: str
    num_blue: int
    num_orange: int
    rungs: dict[float, ArenaSnapshot] = field(default_factory=dict)


@dataclass
class PassingMineStats:
    """Summary metrics emitted alongside mined passing drill banks."""

    frames_scanned: int = 0
    touches_detected: int = 0
    raw_events: int = 0
    selected_events: int = 0
    final_bank_size: int = 0
    category_counts_raw: dict[str, int] = field(default_factory=dict)
    category_counts_selected: dict[str, int] = field(default_factory=dict)
    rung_counts: dict[str, int] = field(default_factory=dict)
    mean_lateral_span_x: float = 0.0
    mean_max_z: float = 0.0


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    dz = float(a[2]) - float(b[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _mid3(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        0.5 * (float(a[0]) + float(b[0])),
        0.5 * (float(a[1]) + float(b[1])),
        0.5 * (float(a[2]) + float(b[2])),
    )


def frames_from_trajectory(
    traj: StateTrajectory,
    *,
    v_blue_scores: Sequence[float] | None = None,
) -> list[PassFrame]:
    """Convert a state-only `StateTrajectory` into `PassFrame` records."""
    out: list[PassFrame] = []
    for idx, snap in enumerate(traj.snapshots):
        info = snapshot_summary(snap)
        bp = tuple(float(x) for x in info["ball_pos"])
        bv = tuple(float(x) for x in info["ball_vel"])
        cars = [tuple(float(x) for x in p) for p in info["car_pos"]]
        v_b = float(v_blue_scores[idx]) if v_blue_scores is not None else None
        out.append(
            PassFrame(
                snapshot=snap,
                ball_pos=(bp[0], bp[1], bp[2]),
                ball_vel=(bv[0], bv[1], bv[2]),
                car_pos=[(c[0], c[1], c[2]) for c in cars],
                num_blue=int(info["num_blue"]),
                num_orange=int(info["num_orange"]),
                v_blue=v_b,
            )
        )
    return out


def detect_ball_touches_from_frames(
    frames: Sequence[PassFrame],
    *,
    dt: float,
    cfg: PassingMinerConfig,
) -> list[BallTouch]:
    """Detect car-ball touches via gravity-adjusted ball velocity impulses + car proximity."""
    n = len(frames)
    if n < 2:
        return []

    touches: list[BallTouch] = []
    for t in range(1, n):
        prev = frames[t - 1]
        cur = frames[t]
        if len(prev.car_pos) != len(cur.car_pos) or not cur.car_pos:
            continue

        expected_vz = prev.ball_vel[2] - GRAVITY_Z * float(dt)
        dvx = cur.ball_vel[0] - prev.ball_vel[0]
        dvy = cur.ball_vel[1] - prev.ball_vel[1]
        dvz = cur.ball_vel[2] - expected_vz
        dv_mag = math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)
        if dv_mag < cfg.min_impulse_uu_s:
            continue

        b_mid = _mid3(prev.ball_pos, cur.ball_pos)
        best_c = -1
        best_d = float("inf")
        for c_idx in range(len(cur.car_pos)):
            d_prev = _dist3(prev.car_pos[c_idx], prev.ball_pos)
            d_cur = _dist3(cur.car_pos[c_idx], cur.ball_pos)
            d_mid = _dist3(_mid3(prev.car_pos[c_idx], cur.car_pos[c_idx]), b_mid)
            d_min = min(d_prev, d_cur, d_mid)
            if d_min < best_d:
                best_d = d_min
                best_c = c_idx

        if best_c < 0 or best_d > cfg.max_touch_car_dist:
            continue

        team = 0 if best_c < cur.num_blue else 1
        if (
            touches
            and touches[-1].car_idx == best_c
            and (t - touches[-1].step) <= cfg.same_car_merge_steps
        ):
            if dv_mag > touches[-1].impulse:
                touches[-1] = BallTouch(
                    step=t,
                    car_idx=best_c,
                    team=team,
                    ball_pos=cur.ball_pos,
                    ball_vel=cur.ball_vel,
                    impulse=dv_mag,
                )
            continue

        touches.append(
            BallTouch(
                step=t,
                car_idx=best_c,
                team=team,
                ball_pos=cur.ball_pos,
                ball_vel=cur.ball_vel,
                impulse=dv_mag,
            )
        )
    return touches


def is_shot_toward_goal(
    ball_pos: tuple[float, float, float],
    ball_vel: tuple[float, float, float],
    *,
    team: int,
    cfg: PassingMinerConfig,
) -> bool:
    """Return True if the ball is travelling toward `team`'s opponent net on a dangerous line."""
    goal_y = GOAL_Y if team == 0 else -GOAL_Y
    vy_to_goal = ball_vel[1] if team == 0 else -ball_vel[1]
    dy_to_goal = (goal_y - ball_pos[1]) if team == 0 else (ball_pos[1] - goal_y)
    if vy_to_goal < cfg.min_shot_speed_uu_s or dy_to_goal <= 0.0:
        return False
    t_to_goal = dy_to_goal / vy_to_goal
    if t_to_goal > cfg.shot_max_time_to_goal_s:
        return False
    x_at_goal = ball_pos[0] + ball_vel[0] * t_to_goal
    return abs(x_at_goal) <= cfg.shot_target_max_x


def mine_passing_events_from_frames(
    frames: Sequence[PassFrame],
    *,
    dt: float,
    cfg: PassingMinerConfig,
    source: str,
    goal_outcome: int = 0,
    extra_offsets_s: Sequence[float] | None = None,
) -> tuple[list[PassingPlayEvent], int]:
    """Scan one contiguous segment for confirmed cross-pitch passing plays and build rewind rungs.

    Returns `(events, touches_detected)`.
    """
    n = len(frames)
    if n < 4:
        return [], 0

    touches = detect_ball_touches_from_frames(frames, dt=dt, cfg=cfg)
    if len(touches) < 2:
        return [], len(touches)

    hz = 1.0 / max(1e-5, float(dt))
    k_min_pass = max(1, int(round(cfg.pass_min_dt_s * hz)))
    k_max_pass = max(k_min_pass, int(round(cfg.pass_max_dt_s * hz)))
    k_follow = max(1, int(round(cfg.followup_window_s * hz)))
    k_nms = max(1, int(round(cfg.nms_s * hz)))

    offsets: list[float] = sorted({float(o) for o in cfg.rewind_offsets_s if float(o) > 0.0})
    if extra_offsets_s:
        offsets = sorted(set(offsets) | {float(o) for o in extra_offsets_s if float(o) > 0.0})

    raw_events: list[PassingPlayEvent] = []

    for i, t_a in enumerate(touches):
        team = t_a.team
        team_count = frames[t_a.step].num_blue if team == 0 else frames[t_a.step].num_orange
        if team_count < 2:
            continue

        for j in range(i + 1, len(touches)):
            t_b = touches[j]
            step_diff = t_b.step - t_a.step
            if step_diff > k_max_pass:
                break
            if t_b.team != team:
                # Opponent touched the ball before teammate reception -> broken pass
                break
            if step_diff < k_min_pass:
                continue
            if t_b.car_idx == t_a.car_idx:
                # Same player kept possession past min pass window; later touch anchors fresher release
                break

            lat_span = abs(t_b.ball_pos[0] - t_a.ball_pos[0])
            if lat_span < cfg.min_lateral_span_x:
                continue

            f_end = min(n - 1, t_b.step + k_follow)

            # 1) Goal by passing team within follow-up window
            expected_goal = 1 if team == 0 else -1
            goal_confirmed = (goal_outcome == expected_goal) and ((n - 1 - t_b.step) <= k_follow)

            # 2) Shot toward opponent net before any opponent interception
            opp_stop = f_end + 1
            for tc in touches[j + 1 :]:
                if tc.team != team:
                    opp_stop = tc.step
                    break
            shot_hi = min(f_end, opp_stop - 1)
            shot_step: int | None = None
            for k in range(t_b.step, shot_hi + 1):
                if is_shot_toward_goal(frames[k].ball_pos, frames[k].ball_vel, team=team, cfg=cfg):
                    shot_step = k
                    break

            # 3) +Delta V >= min_delta_v from passing team's perspective within follow-up window
            delta_v = 0.0
            v_at_b = frames[t_b.step].v_blue
            if v_at_b is not None:
                sign = 1.0 if team == 0 else -1.0
                v_b_team = sign * v_at_b
                future_vs = [
                    sign * frames[k].v_blue
                    for k in range(t_b.step, f_end + 1)
                    if frames[k].v_blue is not None
                ]
                if future_vs:
                    delta_v = max(future_vs) - v_b_team

            if not (goal_confirmed or shot_step is not None or delta_v >= cfg.min_delta_v):
                continue

            max_z = max(frames[k].ball_pos[2] for k in range(t_a.step, t_b.step + 1))
            category = "air_pass" if max_z >= cfg.air_pass_min_z else "ground_pass"

            anchor_step = (
                shot_step if (cfg.anchor_mode == "shot" and shot_step is not None) else t_b.step
            )

            rungs: dict[float, ArenaSnapshot] = {}
            for off_s in offsets:
                k_off = max(1, int(round(off_s * hz)))
                sp_step = anchor_step - k_off
                if sp_step >= 0:
                    rungs[off_s] = frames[sp_step].snapshot

            if not rungs:
                continue

            score = (
                (1.0 if goal_confirmed else 0.0)
                + (0.6 if shot_step is not None else 0.0)
                + max(0.0, float(delta_v))
                + min(1.0, lat_span / 4000.0)
                + (0.3 if category == "air_pass" else 0.0)
            )
            snap_anchor = frames[anchor_step].snapshot
            raw_events.append(
                PassingPlayEvent(
                    category=category,
                    team=team,
                    passer_car_idx=t_a.car_idx,
                    receiver_car_idx=t_b.car_idx,
                    pass_step=t_a.step,
                    receive_step=t_b.step,
                    anchor_step=anchor_step,
                    shot_step=shot_step,
                    lateral_span_x=float(lat_span),
                    max_z=float(max_z),
                    delta_v=float(delta_v),
                    goal_confirmed=bool(goal_confirmed),
                    score=float(score),
                    zone_key=_canonical_zone_key(snap_anchor),
                    source=source,
                    num_blue=int(snap_anchor.num_blue),
                    num_orange=int(snap_anchor.num_orange),
                    rungs=rungs,
                )
            )
            break

    # Greedy NMS around receive_step so one play yields one clean multi-rung event
    raw_events.sort(key=lambda e: e.score, reverse=True)
    taken_steps: list[int] = []
    deduped: list[PassingPlayEvent] = []
    for ev in raw_events:
        if any(abs(ev.receive_step - prev) < k_nms for prev in taken_steps):
            continue
        taken_steps.append(ev.receive_step)
        deduped.append(ev)

    return deduped, len(touches)


def mine_passing_events_from_trajectories(
    trajectories: list[StateTrajectory],
    cfg: PassingMinerConfig,
    *,
    value_model: nn.Module | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 1024,
    extra_offsets_s: Sequence[float] | None = None,
) -> tuple[list[PassingPlayEvent], int, int]:
    """Mine cross-pitch passing events across a list of `StateTrajectory` streams.

    Returns `(events, total_frames_scanned, total_touches_detected)`.
    """
    events: list[PassingPlayEvent] = []
    total_frames = 0
    total_touches = 0

    for traj in trajectories:
        total_frames += len(traj.snapshots)
        if len(traj.snapshots) < 4:
            continue
        dt = float(traj.sample_dt) if traj.sample_dt > 1e-5 else float(cfg.sample_dt)
        v_scores: list[float] | None = None
        if value_model is not None:
            v_t = score_snapshots_zero_sum(
                value_model, traj.snapshots, device=device, batch_size=batch_size
            )
            v_scores = [float(x) for x in v_t.tolist()]
        frames = frames_from_trajectory(traj, v_blue_scores=v_scores)
        evs, n_t = mine_passing_events_from_frames(
            frames,
            dt=dt,
            cfg=cfg,
            source=traj.source_id or "traj",
            goal_outcome=int(traj.goal_outcome),
            extra_offsets_s=extra_offsets_s,
        )
        total_touches += n_t
        events.extend(evs)

    return events, total_frames, total_touches


@torch.no_grad()
def _batch_critic_v_sparse(
    critic_model: torch.nn.Module,
    entities: torch.Tensor,
    entity_mask: torch.Tensor,
    *,
    device: torch.device,
    use_bf16: bool,
) -> np.ndarray:
    eb = entities.to(device, non_blocking=False)
    mb = entity_mask.to(device, non_blocking=False)
    with torch.amp.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=(use_bf16 and device.type == "cuda"),
    ):
        vs, _ = critic_model.critic_values(eb, mb)  # type: ignore[operator]
    return vs.detach().float().cpu().numpy()


@torch.no_grad()
def collect_passing_events_live(
    ctx: BatchedEvalContext,
    *,
    actor_bundle: str | Path,
    opp_spec: str,
    cfg: PassingMinerConfig,
    critic_bundle: str | Path | None = None,
    num_arenas: int = 16,
    regulation_seconds: float = 180.0,
    tick_skip: int = 8,
    action_delay: int = 7,
    base_seed: int = 20261218,
    action_temp: float = 0.0,
    opp_temp: float = 0.0,
    extra_offsets_s: Sequence[float] | None = None,
    source_label: str | None = None,
) -> tuple[list[PassingPlayEvent], int, int]:
    """Run paired side-swapped RocketSim matches and mine cross-pitch passing events live.

    Returns `(events, total_frames_scanned, total_touches_detected)`.
    """
    ts = int(cfg.team_size)
    ots = int(cfg.orange_team_size) if cfg.orange_team_size is not None else ts
    p_per_arena = ts + ots
    n_pairs = max(1, (int(num_arenas) + 1) // 2)
    t_skip = max(1, int(tick_skip))
    hz = 120.0 / float(t_skip)
    dt = float(t_skip) / 120.0
    reg_steps = max(4, int(round(float(regulation_seconds) * hz)))

    actor_model = ctx._get_entity_model(actor_bundle)
    critic_model = (
        None
        if critic_bundle is None
        else (
            actor_model
            if str(actor_bundle) == str(critic_bundle)
            else ctx._get_entity_model(critic_bundle)
        )
    )
    was_train_a = bool(actor_model.training)
    was_train_c = bool(critic_model.training) if critic_model is not None else False
    actor_model.eval()
    if critic_model is not None:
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
        "base_seed": int(base_seed),
        "num_threads": t_per_grp,
        "tick_skip": t_skip,
        "action_delay": min(t_skip - 1, max(0, int(action_delay))),
        "no_touch_seconds": 0.0,
        "max_episode_seconds": 0.0,
        "collision_meshes_dir": ctx.repo_root / "assets",
        "pin_memory": ctx.device.type == "cuda",
        "use_direct_controls": True,
    }
    grp0, buf0 = make_sim_group(team_size=ts, orange_team_size=ots, **base_sim_kwargs)
    grp1, buf1 = make_sim_group(team_size=ots, orange_team_size=ts, **base_sim_kwargs)

    events: list[PassingPlayEvent] = []
    frames_scanned = 0
    touches_detected = 0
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

        segs0: list[list[PassFrame]] = [[] for _ in range(n_pairs)]
        segs1: list[list[PassFrame]] = [[] for _ in range(n_pairs)]

        def _flush(seg: list[PassFrame], *, tag: str, goal_outcome: int) -> None:
            nonlocal touches_detected
            if seg:
                evs, nt = mine_passing_events_from_frames(
                    seg,
                    dt=dt,
                    cfg=cfg,
                    source=tag,
                    goal_outcome=goal_outcome,
                    extra_offsets_s=extra_offsets_s,
                )
                touches_detected += nt
                events.extend(evs)
                seg.clear()

        for step_i in range(reg_steps):
            ent_a = torch.cat([buf0.entities[agudo_idx_0], buf1.entities[agudo_idx_1]], dim=0)
            em_a = torch.cat([buf0.entity_mask[agudo_idx_0], buf1.entity_mask[agudo_idx_1]], dim=0)
            am_a = torch.cat([buf0.action_mask[agudo_idx_0], buf1.action_mask[agudo_idx_1]], dim=0)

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
                    temperature=float(action_temp),
                )
                buf0.controls[agudo_idx_0] = ctrls_a[:n_ag_half]
                buf1.controls[agudo_idx_1] = ctrls_a[n_ag_half:]

                assert opp_bot is not None
                opp_states = [s for s in st0 for _ in range(ots)] + [
                    s for s in st1 for _ in range(ots)
                ]
                opp_am = torch.cat(
                    [buf0.action_mask[opp_idx_0], buf1.action_mask[opp_idx_1]], dim=0
                )
                _, ctrls_b_np = opp_bot.act_batch_controls(
                    opp_states, opp_lps_all, opp_am, need_action90=False
                )
                ctrls_b = torch.from_numpy(np.ascontiguousarray(ctrls_b_np, dtype=np.float32))
                buf0.controls[opp_idx_0] = ctrls_b[:n_op_half]
                buf1.controls[opp_idx_1] = ctrls_b[n_op_half:]

                grp0.step_first_half_async()
                grp1.step_first_half_async()
            else:
                ent_b = torch.cat(
                    [buf0.entities[opp_idx_0], buf1.entities[opp_idx_1]], dim=0
                )
                em_b = torch.cat(
                    [buf0.entity_mask[opp_idx_0], buf1.entity_mask[opp_idx_1]], dim=0
                )
                am_b = torch.cat(
                    [buf0.action_mask[opp_idx_0], buf1.action_mask[opp_idx_1]], dim=0
                )
                grp0.step_first_half_async()
                grp1.step_first_half_async()
                ctrls_a = _entity_tx_act_batch(
                    actor_model,
                    ent_a,
                    em_a,
                    am_a,
                    device=ctx.device,
                    use_bf16=ctx.use_bf16,
                    temperature=float(action_temp),
                )
                assert opp_model is not None
                ctrls_b = _entity_tx_act_batch(
                    opp_model,
                    ent_b,
                    em_b,
                    am_b,
                    device=ctx.device,
                    use_bf16=ctx.use_bf16,
                    temperature=float(opp_temp),
                )
                buf0.controls[agudo_idx_0] = ctrls_a[:n_ag_half]
                buf1.controls[agudo_idx_1] = ctrls_a[n_ag_half:]
                buf0.controls[opp_idx_0] = ctrls_b[:n_op_half]
                buf1.controls[opp_idx_1] = ctrls_b[n_op_half:]

            v0_blue: np.ndarray | None = None
            v1_blue: np.ndarray | None = None
            if critic_model is not None:
                v_all = _batch_critic_v_sparse(
                    critic_model,
                    ent_a,
                    em_a,
                    device=ctx.device,
                    use_bf16=ctx.use_bf16,
                ).reshape(2 * n_pairs, ts)
                v0_blue = v_all[:n_pairs].mean(axis=1)
                # grp1 has Agudo = Orange, so Blue perspective V_blue = -V_agudo
                v1_blue = -v_all[n_pairs:].mean(axis=1)

            grp0.sync()
            grp1.sync()
            grp0.step_second_half_async()
            grp1.step_second_half_async()
            grp0.sync()
            grp1.sync()

            frames_scanned += 2 * n_pairs

            for a in range(n_pairs):
                s0 = st0[a]
                bp0 = tuple(float(x) for x in s0["ball"]["pos"])
                bv0 = tuple(float(x) for x in s0["ball"]["vel"])
                cars0 = [tuple(float(x) for x in c["pos"]) for c in s0["cars"]]
                segs0[a].append(
                    PassFrame(
                        snapshot=sn0[a],
                        ball_pos=(bp0[0], bp0[1], bp0[2]),
                        ball_vel=(bv0[0], bv0[1], bv0[2]),
                        car_pos=[(c[0], c[1], c[2]) for c in cars0],
                        num_blue=ts,
                        num_orange=ots,
                        v_blue=float(v0_blue[a]) if v0_blue is not None else None,
                    )
                )

                s1 = st1[a]
                bp1 = tuple(float(x) for x in s1["ball"]["pos"])
                bv1 = tuple(float(x) for x in s1["ball"]["vel"])
                cars1 = [tuple(float(x) for x in c["pos"]) for c in s1["cars"]]
                segs1[a].append(
                    PassFrame(
                        snapshot=sn1[a],
                        ball_pos=(bp1[0], bp1[1], bp1[2]),
                        ball_vel=(bv1[0], bv1[1], bv1[2]),
                        car_pos=[(c[0], c[1], c[2]) for c in cars1],
                        num_blue=ots,
                        num_orange=ts,
                        v_blue=float(v1_blue[a]) if v1_blue is not None else None,
                    )
                )

            t0 = buf0.terminals[0::p_per_arena].numpy()
            if np.any(t0 == TERMINAL_NORMAL):
                r0 = buf0.rewards[0::p_per_arena, 0].numpy()
                for a in np.nonzero(t0 == TERMINAL_NORMAL)[0]:
                    ai = int(a)
                    g_out = 1 if r0[ai] > 0.0 else (-1 if r0[ai] < 0.0 else 0)
                    _flush(segs0[ai], tag=f"{src_name}_g0a{ai}_s{step_i}", goal_outcome=g_out)

            t1 = buf1.terminals[0::p_per_arena].numpy()
            if np.any(t1 == TERMINAL_NORMAL):
                r1 = buf1.rewards[0::p_per_arena, 0].numpy()
                for a in np.nonzero(t1 == TERMINAL_NORMAL)[0]:
                    ai = int(a)
                    g_out = 1 if r1[ai] > 0.0 else (-1 if r1[ai] < 0.0 else 0)
                    _flush(segs1[ai], tag=f"{src_name}_g1a{ai}_s{step_i}", goal_outcome=g_out)

        for a in range(n_pairs):
            _flush(segs0[a], tag=f"{src_name}_g0a{a}_end", goal_outcome=0)
            _flush(segs1[a], tag=f"{src_name}_g1a{a}_end", goal_outcome=0)
    finally:
        del grp0, grp1, buf0, buf1
        if was_train_a:
            actor_model.train()
        if was_train_c and critic_model is not None:
            critic_model.train()

    return events, frames_scanned, touches_detected


def select_and_expand_passing_rungs(
    events: Sequence[PassingPlayEvent],
    cfg: PassingMinerConfig,
    *,
    frames_scanned: int = 0,
    touches_detected: int = 0,
    offsets_override: Sequence[float] | None = None,
    canonicalize_passer_blue: bool = False,
) -> tuple[list[ArenaSnapshot], PassingMineStats, dict[str, Any]]:
    """Deduplicate passing events by `(category, zone_key)` and expand rewind rungs with symmetry.

    Preserves `num_blue == cfg.team_size` and `num_orange == effective_orange_team_size` on every
    emitted `ArenaSnapshot`, and returns `(bank, stats, bank_metadata)`.
    """
    ts = int(cfg.team_size)
    ots = int(cfg.orange_team_size) if cfg.orange_team_size is not None else ts
    allow_team_swap = bool(cfg.pair_team_swap and ts == ots)

    # Filter to events matching the target team sizes (or swappable to it when ts == ots)
    eligible: list[PassingPlayEvent] = []
    for ev in events:
        if ev.num_blue == ts and ev.num_orange == ots:
            eligible.append(ev)
        elif ts != ots and ev.num_blue == ots and ev.num_orange == ts:
            # Asymmetric live collector grp1 has Blue=ots, Orange=ts -> swap every rung to ts v ots
            swapped_rungs = {off: swap_snapshot_teams(s) for off, s in ev.rungs.items()}
            eligible.append(
                PassingPlayEvent(
                    category=ev.category,
                    team=1 - ev.team,
                    passer_car_idx=ev.passer_car_idx,
                    receiver_car_idx=ev.receiver_car_idx,
                    pass_step=ev.pass_step,
                    receive_step=ev.receive_step,
                    anchor_step=ev.anchor_step,
                    shot_step=ev.shot_step,
                    lateral_span_x=ev.lateral_span_x,
                    max_z=ev.max_z,
                    delta_v=ev.delta_v,
                    goal_confirmed=ev.goal_confirmed,
                    score=ev.score,
                    zone_key=ev.zone_key,
                    source=ev.source,
                    num_blue=ts,
                    num_orange=ots,
                    rungs=swapped_rungs,
                )
            )

    raw_counts = Counter(e.category for e in eligible)
    ordered = sorted(eligible, key=lambda e: e.score, reverse=True)

    zone_counts: dict[tuple[str, tuple[int, ...]], int] = {}
    cat_counts: dict[str, int] = {}
    selected: list[PassingPlayEvent] = []
    for ev in ordered:
        if len(selected) >= int(cfg.max_unique_events):
            break
        if cfg.max_per_category > 0 and cat_counts.get(ev.category, 0) >= cfg.max_per_category:
            continue
        zk = (ev.category, ev.zone_key)
        cur_z = zone_counts.get(zk, 0)
        if cfg.max_per_zone > 0 and cur_z >= cfg.max_per_zone:
            continue
        zone_counts[zk] = cur_z + 1
        cat_counts[ev.category] = cat_counts.get(ev.category, 0) + 1
        selected.append(ev)

    target_offsets = (
        sorted(float(o) for o in offsets_override)
        if offsets_override is not None
        else sorted(float(o) for o in cfg.rewind_offsets_s)
    )

    bank: list[ArenaSnapshot] = []
    snapshot_offsets: list[float] = []
    snapshot_categories: list[str] = []
    rung_counts: Counter[str] = Counter()

    for ev in selected:
        for off_s in target_offsets:
            if off_s not in ev.rungs:
                continue
            base = ev.rungs[off_s]
            if canonicalize_passer_blue and ts == ots and ev.team == 1:
                base = swap_snapshot_teams(base)

            variants = [base]
            if cfg.pair_mirror:
                variants.append(mirror_snapshot(base))
            if allow_team_swap:
                sw = swap_snapshot_teams(base)
                variants.append(sw)
                if cfg.pair_mirror:
                    variants.append(mirror_snapshot(sw))

            off_key = f"{off_s:g}"
            for v in variants:
                bank.append(v)
                snapshot_offsets.append(float(off_s))
                snapshot_categories.append(ev.category)
                rung_counts[off_key] += 1

    n_sel = len(selected)
    stats = PassingMineStats(
        frames_scanned=int(frames_scanned),
        touches_detected=int(touches_detected),
        raw_events=len(eligible),
        selected_events=n_sel,
        final_bank_size=len(bank),
        category_counts_raw={k: int(raw_counts.get(k, 0)) for k in PASS_CATEGORIES},
        category_counts_selected={k: int(cat_counts.get(k, 0)) for k in PASS_CATEGORIES},
        rung_counts=dict(sorted(rung_counts.items(), key=lambda kv: float(kv[0]))),
        mean_lateral_span_x=(sum(e.lateral_span_x for e in selected) / n_sel) if n_sel else 0.0,
        mean_max_z=(sum(e.max_z for e in selected) / n_sel) if n_sel else 0.0,
    )
    meta = {
        "kind": "cross_pitch_passing_reverse_curriculum",
        "is_drill": True,
        "team_size": ts,
        "orange_team_size": ots,
        "rewind_offsets_s": target_offsets,
        "rung_counts": stats.rung_counts,
        "category_counts_selected": stats.category_counts_selected,
        "snapshot_rung_offsets_s": snapshot_offsets,
        "snapshot_categories": snapshot_categories,
    }
    return bank, stats, meta


@torch.no_grad()
def benchmark_passing_spacings(
    ctx: BatchedEvalContext,
    events: Sequence[PassingPlayEvent],
    *,
    actor_bundle: str | Path,
    opp_spec: str,
    cfg: PassingMinerConfig,
    schedules: dict[str, tuple[float, ...]] | None = None,
    rollouts_per_candidate: int = 4,
    eval_max_seconds: float = 12.0,
    eval_temperature: float = 1.0,
    opponent_temperature: float = 0.15,
    tick_skip: int = 8,
    action_delay: int = 7,
    seed: int = 20261218,
) -> dict[str, Any]:
    """Empirically benchmark rewind spacing schedules using wave-synchronous SFL rollouts.

    Evaluates every `(selected_event, offset)` snapshot once in canonical passer=Blue
    orientation via `SimGroup.restore_snapshots()` with exact `R = rollouts_per_candidate`
    rollouts, then aggregates:
      - Rung-by-rung SFL learnability `L(s) = Var(r_main)`, nonzero-L %, decisive goal %,
        passer goal %, opponent counter goal %, and mean episode duration.
      - Schedule-level `mean_L`, `sfl_top50_L`, `decisive_pct`, `nonzero_L_pct`,
        `events_with_learnable_rung_pct`, and `mean_learnable_rungs_per_event`.
    """
    scheds = schedules or dict(DEFAULT_SPACING_SCHEDULES)
    all_offsets = sorted({float(o) for offs in scheds.values() for o in offs})
    ts = int(cfg.team_size)
    ots = int(cfg.orange_team_size) if cfg.orange_team_size is not None else ts
    p_per_arena = ts + ots

    # Select deduplicated events identically to production mining
    ordered = sorted(
        [e for e in events if (e.num_blue == ts and e.num_orange == ots)],
        key=lambda e: e.score,
        reverse=True,
    )
    zone_counts: dict[tuple[str, tuple[int, ...]], int] = {}
    cat_counts: dict[str, int] = {}
    selected: list[PassingPlayEvent] = []
    for ev in ordered:
        if len(selected) >= int(cfg.max_unique_events):
            break
        if cfg.max_per_category > 0 and cat_counts.get(ev.category, 0) >= cfg.max_per_category:
            continue
        zk = (ev.category, ev.zone_key)
        cur_z = zone_counts.get(zk, 0)
        if cfg.max_per_zone > 0 and cur_z >= cfg.max_per_zone:
            continue
        zone_counts[zk] = cur_z + 1
        cat_counts[ev.category] = cat_counts.get(ev.category, 0) + 1
        selected.append(ev)

    cand_snaps: list[ArenaSnapshot] = []
    cand_meta: list[tuple[int, float, str]] = []
    for ev_i, ev in enumerate(selected):
        for off_s in all_offsets:
            if off_s not in ev.rungs:
                continue
            snap = ev.rungs[off_s]
            if ts == ots and ev.team == 1:
                snap = swap_snapshot_teams(snap)
            cand_snaps.append(snap)
            cand_meta.append((ev_i, off_s, ev.category))

    if not cand_snaps:
        return {
            "num_events": 0,
            "num_rung_candidates": 0,
            "by_offset": {},
            "by_schedule": {},
        }

    actor_model = ctx._get_entity_model(actor_bundle)
    was_train_a = bool(actor_model.training)
    actor_model.eval()
    opp_key = str(opp_spec).strip().lower()
    is_external = opp_key in EXTERNAL_BOT_NAMES
    opp_bot = ctx._get_external_bot(opp_key) if is_external else None
    opp_model = None if is_external else ctx._get_entity_model(opp_spec)
    if opp_model is not None:
        opp_model.eval()

    r_per = max(2, int(rollouts_per_candidate))
    max_team = max(ts, ots)
    max_arenas_mode = 128 if max_team <= 2 else 96
    cands_per_wave = max(1, min(len(cand_snaps), max_arenas_mode // r_per))
    n_arenas = cands_per_wave * r_per
    t_skip = max(1, int(tick_skip))
    dt = float(t_skip) / 120.0
    max_steps = int(math.ceil(float(eval_max_seconds) * 120.0 / t_skip)) + 2

    grp, buf = make_sim_group(
        num_arenas=n_arenas,
        team_size=ts,
        orange_team_size=ots,
        base_seed=int(seed),
        num_threads=max(1, int(ctx.sim_threads)),
        tick_skip=t_skip,
        action_delay=min(t_skip - 1, max(0, int(action_delay))),
        no_touch_seconds=10.0,
        max_episode_seconds=float(eval_max_seconds),
        collision_meshes_dir=ctx.repo_root / "assets",
        pin_memory=ctx.device.type == "cuda",
        use_direct_controls=True,
        subgame_max_episode_seconds=float(eval_max_seconds),
    )

    blue_idx = torch.tensor(
        [a * p_per_arena + lp for a in range(n_arenas) for lp in range(ts)],
        dtype=torch.long,
    )
    orange_idx = torch.tensor(
        [a * p_per_arena + lp for a in range(n_arenas) for lp in range(ts, p_per_arena)],
        dtype=torch.long,
    )
    opp_lps = [lp for _a in range(n_arenas) for lp in range(ts, p_per_arena)]

    outcomes_by_cand: list[list[float]] = [[] for _ in cand_snaps]
    durations_by_cand: list[list[float]] = [[] for _ in cand_snaps]

    try:
        for wave_start in range(0, len(cand_snaps), cands_per_wave):
            wave_end = min(wave_start + cands_per_wave, len(cand_snaps))
            wave_cands = wave_end - wave_start
            wave_snaps: list[ArenaSnapshot] = []
            for ci in range(wave_start, wave_end):
                for _ in range(r_per):
                    wave_snaps.append(cand_snaps[ci])
            active_arenas = wave_cands * r_per
            while len(wave_snaps) < n_arenas:
                wave_snaps.append(cand_snaps[wave_start])

            grp.restore_snapshots(wave_snaps)
            done_mask = np.zeros((n_arenas,), dtype=np.bool_)
            done_mask[active_arenas:] = True
            wave_outcomes = np.zeros((active_arenas,), dtype=np.float32)
            wave_steps = np.full((active_arenas,), max_steps, dtype=np.int32)

            for step_i in range(max_steps):
                if bool(done_mask.all()):
                    break
                ent_b = buf.entities[blue_idx]
                em_b = buf.entity_mask[blue_idx]
                am_b = buf.action_mask[blue_idx]

                if is_external:
                    assert opp_bot is not None
                    states = [grp.get_arena_state(a) for a in range(n_arenas)]
                    opp_states = [s for s in states for _ in range(ots)]
                    opp_am = buf.action_mask[orange_idx]
                    _, ctrls_o_np = opp_bot.act_batch_controls(
                        opp_states, opp_lps, opp_am, need_action90=False
                    )
                    ctrls_b = _entity_tx_act_batch(
                        actor_model,
                        ent_b,
                        em_b,
                        am_b,
                        device=ctx.device,
                        use_bf16=ctx.use_bf16,
                        temperature=float(eval_temperature),
                    )
                    buf.controls[blue_idx] = ctrls_b
                    buf.controls[orange_idx] = torch.from_numpy(
                        np.ascontiguousarray(ctrls_o_np, dtype=np.float32)
                    )
                    grp.step_first_half_async()
                else:
                    assert opp_model is not None
                    ent_o = buf.entities[orange_idx]
                    em_o = buf.entity_mask[orange_idx]
                    am_o = buf.action_mask[orange_idx]
                    grp.step_first_half_async()
                    ctrls_b = _entity_tx_act_batch(
                        actor_model,
                        ent_b,
                        em_b,
                        am_b,
                        device=ctx.device,
                        use_bf16=ctx.use_bf16,
                        temperature=float(eval_temperature),
                    )
                    ctrls_o = _entity_tx_act_batch(
                        opp_model,
                        ent_o,
                        em_o,
                        am_o,
                        device=ctx.device,
                        use_bf16=ctx.use_bf16,
                        temperature=float(opponent_temperature),
                    )
                    buf.controls[blue_idx] = ctrls_b
                    buf.controls[orange_idx] = ctrls_o

                grp.sync()
                grp.step_second_half_async()
                grp.sync()

                terms = buf.terminals.numpy().reshape(n_arenas, p_per_arena)[:, 0]
                newly_done = np.flatnonzero((terms != 0) & (~done_mask))
                if len(newly_done) > 0:
                    sp_rews = buf.rewards.numpy().reshape(n_arenas, p_per_arena, 2)[:, 0, 0]
                    for a in newly_done:
                        ai = int(a)
                        done_mask[ai] = True
                        if int(terms[ai]) == TERMINAL_NORMAL:
                            r_main = (
                                1.0 if sp_rews[ai] > 0.0 else (-1.0 if sp_rews[ai] < 0.0 else 0.0)
                            )
                        else:
                            r_main = 0.0
                        wave_outcomes[ai] = r_main
                        wave_steps[ai] = step_i + 1

            for local_c in range(wave_cands):
                ci = wave_start + local_c
                a0 = local_c * r_per
                outcomes_by_cand[ci] = [float(x) for x in wave_outcomes[a0 : a0 + r_per]]
                durations_by_cand[ci] = [float(s * dt) for s in wave_steps[a0 : a0 + r_per]]
    finally:
        del grp, buf
        if was_train_a:
            actor_model.train()

    # Compute per-candidate metrics
    cand_L = [compute_zero_sum_learnability(outs) for outs in outcomes_by_cand]

    by_offset: dict[str, Any] = {}
    for off_s in all_offsets:
        idxs = [i for i, (_ev_i, off, _cat) in enumerate(cand_meta) if abs(off - off_s) < 1e-6]
        if not idxs:
            continue
        ls = [cand_L[i] for i in idxs]
        flat_r = [r for i in idxs for r in outcomes_by_cand[i]]
        flat_d = [d for i in idxs for d in durations_by_cand[i]]
        by_offset[f"{off_s:g}"] = {
            "offset_s": off_s,
            "n_rungs": len(idxs),
            "mean_L": round(float(np.mean(ls)), 4),
            "nonzero_L_pct": round(100.0 * float(np.mean([x > 0.0 for x in ls])), 2),
            "decisive_pct": round(100.0 * float(np.mean([r != 0.0 for r in flat_r])), 2),
            "passer_goal_pct": round(100.0 * float(np.mean([r > 0.0 for r in flat_r])), 2),
            "opp_goal_pct": round(100.0 * float(np.mean([r < 0.0 for r in flat_r])), 2),
            "mean_ep_s": round(float(np.mean(flat_d)), 2),
        }

    by_schedule: dict[str, Any] = {}
    for sname, offs in scheds.items():
        off_set = {float(o) for o in offs}
        idxs = [i for i, (_ev_i, off, _cat) in enumerate(cand_meta) if off in off_set]
        if not idxs:
            continue
        ls = sorted([cand_L[i] for i in idxs], reverse=True)
        top_half = ls[: max(1, len(ls) // 2)]
        flat_r = [r for i in idxs for r in outcomes_by_cand[i]]
        ev_learnable: dict[int, int] = {}
        for i in idxs:
            ev_i = cand_meta[i][0]
            ev_learnable[ev_i] = ev_learnable.get(ev_i, 0) + (1 if cand_L[i] > 0.0 else 0)
        n_evs = max(1, len(selected))
        by_schedule[sname] = {
            "offsets_s": list(offs),
            "total_rungs": len(idxs),
            "mean_L": round(float(np.mean(ls)), 4),
            "sfl_top50_L": round(float(np.mean(top_half)), 4),
            "nonzero_L_pct": round(100.0 * float(np.mean([x > 0.0 for x in ls])), 2),
            "decisive_pct": round(100.0 * float(np.mean([r != 0.0 for r in flat_r])), 2),
            "passer_goal_pct": round(100.0 * float(np.mean([r > 0.0 for r in flat_r])), 2),
            "opp_goal_pct": round(100.0 * float(np.mean([r < 0.0 for r in flat_r])), 2),
            "events_with_learnable_rung_pct": round(
                100.0 * sum(1 for c in ev_learnable.values() if c > 0) / n_evs, 2
            ),
            "mean_learnable_rungs_per_event": round(sum(ev_learnable.values()) / n_evs, 2),
        }

    return {
        "num_events": len(selected),
        "num_rung_candidates": len(cand_snaps),
        "rollouts_per_candidate": r_per,
        "eval_max_seconds": float(eval_max_seconds),
        "category_counts": dict(Counter(e.category for e in selected)),
        "by_offset": by_offset,
        "by_schedule": by_schedule,
    }
