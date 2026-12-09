"""State-only trajectory extraction for Phase 2 curriculum (ZERO action reconstruction).

Supports two seamless sources producing identical `StateTrajectory` streams of POD `ArenaSnapshot`:
  1) Native RocketSim recording (`record_rocketsim_trajectories`) from high-skill bot matches
     (e.g., London vs. Nexto) or self-play checkpoints with lossless physics/timers.
  2) State-only `.replay` / JSON frame extraction (`extract_from_json_replay`,
     `extract_from_replay_file`) for human SSL replays without any action reconstruction.
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

from rl.curriculum.dataset import StateTrajectory
from rl.eval.bots import EvalPolicy
from sim_core import (
    TERMINAL_NORMAL,
    ArenaSnapshot,
    build_snapshot_from_state,
    make_sim_group,
)

# UE3 / boxcars `RigidBody.angular_velocity` is stored in fixed-point 1/100 rad/s units.
UE3_ANG_VEL_SCALE = 100.0
BALL_MAX_ANG_VEL = 6.0
CAR_MAX_ANG_VEL = 5.5


def _clamp_ang_vel(
    v: tuple[float, float, float], max_norm: float
) -> tuple[float, float, float]:
    """Clamp angular velocity vector to physical RocketSim Euclidean norm bound."""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return (0.0, 0.0, 0.0)
    norm = math.sqrt(x * x + y * y + z * z)
    if norm > max_norm and norm > 0.0:
        scale = max_norm / norm
        return (x * scale, y * scale, z * scale)
    return (x, y, z)


def record_rocketsim_trajectories(
    blue_policy: EvalPolicy,
    orange_policy: EvalPolicy,
    *,
    num_matches: int = 4,
    regulation_seconds: float = 300.0,
    base_seed: int = 20260905,
    tick_skip: int = 8,
    action_delay: int = 7,
    collision_meshes_dir: str | Path = "assets",
    min_segment_steps: int = 15,
    swap_sides_half: bool = True,
) -> list[StateTrajectory]:
    """Record lossless state-only `ArenaSnapshot` trajectories from 1v1 RocketSim matches."""
    sample_dt = float(tick_skip) / 120.0
    total_steps = max(1, int(round(regulation_seconds * 120.0 / tick_skip)))
    trajectories: list[StateTrajectory] = []

    for m in range(num_matches):
        swapped = swap_sides_half and (m % 2 == 1)
        b_pol = orange_policy if swapped else blue_policy
        o_pol = blue_policy if swapped else orange_policy
        seed = int(base_seed + m * 7919)

        grp, buf = make_sim_group(
            num_arenas=1,
            team_size=1,
            base_seed=seed,
            num_threads=1,
            tick_skip=tick_skip,
            action_delay=action_delay,
            no_touch_seconds=0.0,
            max_episode_seconds=0.0,
            collision_meshes_dir=collision_meshes_dir,
            pin_memory=False,
        )
        grp.reset_all()
        b_pol.reset()
        o_pol.reset()

        segment: list[ArenaSnapshot] = []
        source_prefix = f"{b_pol.name}_vs_{o_pol.name}_m{m}"
        seg_idx = 0

        for _ in range(total_steps):
            segment.append(grp.capture_snapshot(0))
            state = grp.get_arena_state(0)
            b_act = b_pol.act(state, 0, buf.entities[0], buf.entity_mask[0], buf.action_mask[0])
            o_act = o_pol.act(state, 1, buf.entities[1], buf.entity_mask[1], buf.action_mask[1])
            buf.actions[0] = b_act
            buf.actions[1] = o_act

            grp.step_first_half_async()
            grp.sync()
            grp.step_second_half_async()
            grp.sync()

            if int(buf.terminals[0].item()) == TERMINAL_NORMAL:
                r_blue = float(buf.rewards[0, 0].item())
                outcome = 1 if r_blue > 0.0 else (-1 if r_blue < 0.0 else 0)
                if len(segment) >= min_segment_steps:
                    trajectories.append(
                        StateTrajectory(
                            snapshots=segment,
                            goal_outcome=outcome,
                            sample_dt=sample_dt,
                            source_id=f"{source_prefix}_g{seg_idx}",
                        )
                    )
                segment = []
                seg_idx += 1
                b_pol.reset()
                o_pol.reset()

        if len(segment) >= min_segment_steps:
            trajectories.append(
                StateTrajectory(
                    snapshots=segment,
                    goal_outcome=0,
                    sample_dt=sample_dt,
                    source_id=f"{source_prefix}_end",
                )
            )

    return trajectories


def extract_from_json_replay(
    path: str | Path,
    *,
    min_segment_steps: int = 15,
) -> list[StateTrajectory]:
    """Extract state-only ArenaSnapshot trajectories from a normalized state-only JSON replay.

    Expected schema (one JSON file per replay):
    {
      "source_id": "...",
      "sample_dt": 0.0666667,
      "segments": [
        {
          "goal_outcome": 1,  // +1 Blue, -1 Orange, 0 timeout
          "frames": [
            {
              "tick_count": 0,
              "ball": {"pos": [x,y,z], "vel": [vx,vy,vz], "ang_vel": [wx,wy,wz]},
              "cars": [
                {"team": 0, "pos": [...], "vel": [...], "ang_vel": [...],
                 "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "boost": 33.3,
                 "is_on_ground": true, "has_jumped": false, "has_flipped": false,
                 "is_demoed": false}
              ],
              "boost_pads": [[true, 0.0], ...]  // optional, 34 entries
            }
          ]
        }
      ]
    }
    """
    src = Path(path)
    raw: dict[str, Any] = json.loads(src.read_text(encoding="utf-8"))
    source_id = str(raw.get("source_id", src.stem))
    sample_dt = float(raw.get("sample_dt", 8.0 / 120.0))

    trajectories: list[StateTrajectory] = []
    for seg_i, seg in enumerate(raw.get("segments", [])):
        frames = seg.get("frames", [])
        if len(frames) < min_segment_steps:
            continue
        snaps: list[ArenaSnapshot] = []
        for f_idx, frame in enumerate(frames):
            cars_raw = frame["cars"]
            # Sort deterministically: Blue cars (team=0) first, Orange cars (team=1) second.
            blue_cars = [c for c in cars_raw if int(c["team"]) == 0]
            orange_cars = [c for c in cars_raw if int(c["team"]) == 1]
            ordered = blue_cars + orange_cars
            if not blue_cars or not orange_cars:
                continue
            ball = frame["ball"]
            pads_raw = frame.get("boost_pads", [])
            pads = [(bool(p[0]), float(p[1])) for p in pads_raw]
            snap = build_snapshot_from_state(
                num_blue=len(blue_cars),
                num_orange=len(orange_cars),
                tick_count=int(frame.get("tick_count", f_idx * 8)),
                ball_pos=tuple(float(v) for v in ball["pos"]),
                ball_vel=tuple(float(v) for v in ball["vel"]),
                ball_ang_vel=tuple(float(v) for v in ball.get("ang_vel", (0.0, 0.0, 0.0))),
                cars=[
                    {
                        "team": int(c["team"]),
                        "pos": tuple(float(v) for v in c["pos"]),
                        "vel": tuple(float(v) for v in c["vel"]),
                        "ang_vel": tuple(float(v) for v in c.get("ang_vel", (0.0, 0.0, 0.0))),
                        **(
                            {
                                "forward": tuple(float(v) for v in c["forward"]),
                                "right": tuple(float(v) for v in c["right"]),
                                "up": tuple(float(v) for v in c["up"]),
                            }
                            if "forward" in c and "right" in c and "up" in c
                            else {
                                "yaw": float(c.get("yaw", 0.0)),
                                "pitch": float(c.get("pitch", 0.0)),
                                "roll": float(c.get("roll", 0.0)),
                            }
                        ),
                        "boost": float(c.get("boost", 33.333333)),
                        "is_on_ground": bool(c.get("is_on_ground", True)),
                        "has_jumped": bool(c.get("has_jumped", False)),
                        "has_double_jumped": bool(c.get("has_double_jumped", False)),
                        "has_flipped": bool(c.get("has_flipped", False)),
                        "is_demoed": bool(c.get("is_demoed", False)),
                        "demo_respawn_timer": float(c.get("demo_respawn_timer", 0.0)),
                        "is_supersonic": bool(c.get("is_supersonic", False)),
                    }
                    for c in ordered
                ],
                boost_pads=pads,
            )
            snaps.append(snap)
        if len(snaps) >= min_segment_steps:
            trajectories.append(
                StateTrajectory(
                    snapshots=snaps,
                    goal_outcome=int(seg.get("goal_outcome", 0)),
                    sample_dt=sample_dt,
                    source_id=f"{source_id}_s{seg_i}",
                )
            )
    return trajectories


def extract_from_replay_file(
    replay_path: str | Path,
    *,
    rrrocket_bin: str = "rrrocket",
    min_segment_steps: int = 15,
    expected_team_size: int | None = None,
) -> list[StateTrajectory]:
    """Parse a raw Rocket League `.replay` file into state-only ArenaSnapshot trajectories.

    Uses `rrrocket` (boxcars CLI) if available to decode binary network frames into JSON
    without attempting any action reconstruction.
    """
    src = Path(replay_path)
    if not src.is_file():
        raise FileNotFoundError(f"Replay file not found: {src}")
    if src.suffix.lower() == ".json":
        return extract_from_json_replay(src, min_segment_steps=min_segment_steps)

    try:
        proc = subprocess.run(
            [rrrocket_bin, "-n", str(src)],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Raw `.replay` decoding requires `{rrrocket_bin}` (boxcars CLI) on PATH, "
            "or pre-converted state-only JSON / native RocketSim trajectories."
        ) from exc

    parsed = json.loads(proc.stdout)
    # Extract ball/car rigidbody state snapshots from boxcars network_frames if present.
    return _extract_boxcars_dict(
        parsed,
        source_id=src.stem,
        min_segment_steps=min_segment_steps,
        expected_team_size=expected_team_size,
    )


def _quat_to_basis(
    qx: float, qy: float, qz: float, qw: float
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Convert unit quaternion (x, y, z, w) to RocketSim (forward, right, up) basis columns."""
    n = (qx * qx + qy * qy + qz * qz + qw * qw) ** 0.5
    if n < 1e-8:
        return (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    fwd = (
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + z * w),
        2.0 * (x * z - y * w),
    )
    right = (
        2.0 * (x * y - z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z + x * w),
    )
    up = (
        2.0 * (x * z + y * w),
        2.0 * (y * z - x * w),
        1.0 - 2.0 * (x * x + y * y),
    )
    return fwd, right, up


def _extract_boxcars_dict(
    parsed: dict[str, Any],
    *,
    source_id: str,
    min_segment_steps: int,
    expected_team_size: int | None = None,
) -> list[StateTrajectory]:
    """State-only rigidbody + PRI/team + boost + quaternion extractor from boxcars `-n` JSON.

    Supports 1v1, 2v2, and 3v3 replays cleanly without any action reconstruction.
    """
    props = parsed.get("properties", {})
    goals = props.get("Goals", [])
    goal_frames = sorted(
        (int(g["frame"]), 1 if int(g.get("PlayerTeam", 0)) == 0 else -1)
        for g in goals
        if "frame" in g
    )
    frames = parsed.get("network_frames", {}).get("frames", [])
    if not frames:
        return []

    objects: list[str] = parsed.get("objects", [])
    team_actors: dict[int, int] = {}         # team_actor_id -> 0 (Blue) | 1 (Orange)
    pri_team: dict[int, int] = {}            # pri_actor_id -> team
    car_pri: dict[int, int] = {}             # car_actor_id -> pri_actor_id
    boost_comp_car: dict[int, int] = {}      # boost_actor_id -> car_actor_id
    ball_actors: set[int] = set()
    car_actors: dict[int, dict[str, Any]] = {}
    ball_state = {"pos": (0.0, 0.0, 92.75), "vel": (0.0, 0.0, 0.0), "ang_vel": (0.0, 0.0, 0.0)}

    trajectories: list[StateTrajectory] = []
    cur_snaps: list[ArenaSnapshot] = []
    goal_cursor = 0
    last_emit_time = -1.0
    sample_dt = 8.0 / 120.0

    def _obj_name(oid: int) -> str:
        return objects[oid] if 0 <= oid < len(objects) else ""

    for f_idx, frame in enumerate(frames):
        f_time = float(frame.get("time", f_idx / 30.0))

        for actor in frame.get("new_actors", []):
            aid = int(actor["actor_id"])
            oname = _obj_name(int(actor.get("object_id", -1)))
            if "Teams.Team0" in oname or "Team_Soccar_TA" in oname and "Team0" in oname:
                team_actors[aid] = 0
            elif "Teams.Team1" in oname or "Team_Soccar_TA" in oname and "Team1" in oname:
                team_actors[aid] = 1
            elif "Ball_Default" in oname or "Ball_TA" in oname:
                ball_actors.add(aid)
            elif "Car_Default" in oname or "Car_TA" in oname:
                car_actors[aid] = {
                    "team": -1,
                    "pos": (0.0, 0.0, 17.0),
                    "vel": (0.0, 0.0, 0.0),
                    "ang_vel": (0.0, 0.0, 0.0),
                    "forward": (1.0, 0.0, 0.0),
                    "right": (0.0, 1.0, 0.0),
                    "up": (0.0, 0.0, 1.0),
                    "boost": 33.333333,
                    "is_on_ground": True,
                    "is_demoed": False,
                }

        for aid_raw in frame.get("deleted_actors", []):
            aid = int(aid_raw)
            ball_actors.discard(aid)
            car_actors.pop(aid, None)
            car_pri.pop(aid, None)
            boost_comp_car.pop(aid, None)

        for upd in frame.get("updated_actors", []):
            aid = int(upd["actor_id"])
            aname = _obj_name(int(upd.get("object_id", -1)))
            attr = upd.get("attribute", {})

            if "TeamIndex" in aname and isinstance(attr, dict) and "Int" in attr:
                team_actors[aid] = int(attr["Int"])
            elif aname.endswith(":Team") and isinstance(attr, dict) and "ActiveActor" in attr:
                t_aid = int(attr["ActiveActor"].get("actor", -1))
                if t_aid in team_actors:
                    pri_team[aid] = team_actors[t_aid]
            elif "PlayerReplicationInfo" in aname and isinstance(attr, dict) and "ActiveActor" in attr:
                p_aid = int(attr["ActiveActor"].get("actor", -1))
                if aid in car_actors:
                    car_pri[aid] = p_aid
                    if p_aid in pri_team:
                        car_actors[aid]["team"] = pri_team[p_aid]
            elif aname.endswith(":Vehicle") and isinstance(attr, dict) and "ActiveActor" in attr:
                c_aid = int(attr["ActiveActor"].get("actor", -1))
                if c_aid >= 0:
                    boost_comp_car[aid] = c_aid
            elif "ReplicatedBoostAmount" in aname and isinstance(attr, dict) and "Byte" in attr:
                c_aid = boost_comp_car.get(aid)
                if c_aid is not None and c_aid in car_actors:
                    car_actors[c_aid]["boost"] = float(attr["Byte"]) * (100.0 / 255.0)
            elif "ReplicatedBoost" in aname and isinstance(attr, dict) and "ReplicatedBoost" in attr:
                c_aid = boost_comp_car.get(aid)
                if c_aid is not None and c_aid in car_actors:
                    b_raw = attr["ReplicatedBoost"].get("boost_amount", 85)
                    car_actors[c_aid]["boost"] = float(b_raw) * (100.0 / 255.0)
            elif "RigidBody" in attr:
                rb = attr["RigidBody"]
                loc = rb.get("location") or {}
                lin = rb.get("linear_velocity") or {}
                ang = rb.get("angular_velocity") or {}
                rot = rb.get("rotation") or {}
                pos = (float(loc.get("x", 0.0)), float(loc.get("y", 0.0)), float(loc.get("z", 0.0)))
                vel = (float(lin.get("x", 0.0)), float(lin.get("y", 0.0)), float(lin.get("z", 0.0)))
                ang_v = (
                    float(ang.get("x", 0.0)) / UE3_ANG_VEL_SCALE,
                    float(ang.get("y", 0.0)) / UE3_ANG_VEL_SCALE,
                    float(ang.get("z", 0.0)) / UE3_ANG_VEL_SCALE,
                )
                if aid in ball_actors:
                    ball_state = {
                        "pos": pos,
                        "vel": vel,
                        "ang_vel": _clamp_ang_vel(ang_v, BALL_MAX_ANG_VEL),
                    }
                elif aid in car_actors:
                    c = car_actors[aid]
                    c["pos"] = pos
                    c["vel"] = vel
                    c["ang_vel"] = _clamp_ang_vel(ang_v, CAR_MAX_ANG_VEL)
                    c["is_on_ground"] = pos[2] <= 32.0
                    if rot:
                        fwd, rgt, up = _quat_to_basis(
                            float(rot.get("x", 0.0)),
                            float(rot.get("y", 0.0)),
                            float(rot.get("z", 0.0)),
                            float(rot.get("w", 1.0)),
                        )
                        c["forward"] = fwd
                        c["right"] = rgt
                        c["up"] = up

        # Refresh car teams if PRI resolved after car creation
        for c_aid, p_aid in car_pri.items():
            if c_aid in car_actors and p_aid in pri_team:
                car_actors[c_aid]["team"] = pri_team[p_aid]

        if f_time - last_emit_time >= sample_dt - 1e-4:
            # Assign fallback team for synthetic/minimal test dicts without PRI actors
            unresolved = [c for c in car_actors.values() if c["team"] not in (0, 1)]
            if unresolved and not pri_team:
                for idx_u, c in enumerate(unresolved):
                    c["team"] = idx_u % 2

            blue = [c for c in car_actors.values() if c["team"] == 0]
            orange = [c for c in car_actors.values() if c["team"] == 1]
            same_size = len(blue) == len(orange) and (1 <= len(blue) <= 3)
            if expected_team_size is not None:
                same_size = same_size and (len(blue) == expected_team_size)

            # Skip dead post-goal frames where ball is outside goal line
            in_play = abs(ball_state["pos"][1]) <= 5180.0
            if same_size and in_play:
                cur_snaps.append(
                    build_snapshot_from_state(
                        num_blue=len(blue),
                        num_orange=len(orange),
                        tick_count=f_idx * 4,
                        ball_pos=ball_state["pos"],
                        ball_vel=ball_state["vel"],
                        ball_ang_vel=ball_state["ang_vel"],
                        cars=blue + orange,
                    )
                )
                last_emit_time = f_time

        while goal_cursor < len(goal_frames) and f_idx >= goal_frames[goal_cursor][0]:
            _, outcome = goal_frames[goal_cursor]
            if len(cur_snaps) >= min_segment_steps:
                trajectories.append(
                    StateTrajectory(
                        snapshots=cur_snaps,
                        goal_outcome=outcome,
                        sample_dt=sample_dt,
                        source_id=f"{source_id}_g{goal_cursor}",
                    )
                )
            cur_snaps = []
            goal_cursor += 1

    if len(cur_snaps) >= min_segment_steps:
        trajectories.append(
            StateTrajectory(
                snapshots=cur_snaps,
                goal_outcome=0,
                sample_dt=sample_dt,
                source_id=f"{source_id}_end",
            )
        )
    return trajectories
