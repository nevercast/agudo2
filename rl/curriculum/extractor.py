"""State-only trajectory extraction for Phase 2 curriculum (ZERO action reconstruction).

Supports two seamless sources producing identical `StateTrajectory` streams of POD `ArenaSnapshot`:
  1) Native RocketSim recording (`record_rocketsim_trajectories`) from high-skill bot matches
     (e.g., London vs. Nexto) or self-play checkpoints with lossless physics/timers.
  2) State-only `.replay` / JSON frame extraction (`extract_from_json_replay`,
     `extract_from_replay_file`) for human SSL replays without any action reconstruction.
"""
from __future__ import annotations

import json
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
    return _extract_boxcars_dict(parsed, source_id=src.stem, min_segment_steps=min_segment_steps)


def _extract_boxcars_dict(
    parsed: dict[str, Any],
    *,
    source_id: str,
    min_segment_steps: int,
) -> list[StateTrajectory]:
    """Minimal state-only rigidbody extractor from boxcars `-n` JSON output."""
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

    # Map actor_id -> latest ball/car kinematic state
    objects: list[str] = parsed.get("objects", [])
    ball_actors: set[int] = set()
    car_actors: dict[int, dict[str, Any]] = {}
    ball_state = {"pos": (0.0, 0.0, 92.75), "vel": (0.0, 0.0, 0.0), "ang_vel": (0.0, 0.0, 0.0)}

    trajectories: list[StateTrajectory] = []
    cur_snaps: list[ArenaSnapshot] = []
    goal_cursor = 0
    last_emit_time = -1.0
    sample_dt = 8.0 / 120.0

    for f_idx, frame in enumerate(frames):
        f_time = float(frame.get("time", f_idx / 30.0))
        for actor in frame.get("new_actors", []):
            aid = int(actor["actor_id"])
            obj_name = objects[int(actor["object_id"])] if int(actor["object_id"]) < len(objects) else ""
            if "Ball_Default" in obj_name or "Ball_TA" in obj_name:
                ball_actors.add(aid)
            elif "Car_Default" in obj_name or "Car_TA" in obj_name:
                car_actors[aid] = {
                    "team": len(car_actors) % 2,
                    "pos": (0.0, 0.0, 17.0),
                    "vel": (0.0, 0.0, 0.0),
                    "ang_vel": (0.0, 0.0, 0.0),
                    "boost": 33.333333,
                }
        for aid in frame.get("deleted_actors", []):
            ball_actors.discard(int(aid))
            car_actors.pop(int(aid), None)
        for upd in frame.get("updated_actors", []):
            aid = int(upd["actor_id"])
            attr = upd.get("attribute", {})
            if "RigidBody" in attr:
                rb = attr["RigidBody"]
                loc = rb.get("location", {})
                lin = rb.get("linear_velocity") or {}
                ang = rb.get("angular_velocity") or {}
                pos = (float(loc.get("x", 0.0)), float(loc.get("y", 0.0)), float(loc.get("z", 0.0)))
                vel = (float(lin.get("x", 0.0)), float(lin.get("y", 0.0)), float(lin.get("z", 0.0)))
                ang_v = (float(ang.get("x", 0.0)), float(ang.get("y", 0.0)), float(ang.get("z", 0.0)))
                if aid in ball_actors:
                    ball_state = {"pos": pos, "vel": vel, "ang_vel": ang_v}
                elif aid in car_actors:
                    car_actors[aid]["pos"] = pos
                    car_actors[aid]["vel"] = vel
                    car_actors[aid]["ang_vel"] = ang_v

        if f_time - last_emit_time >= sample_dt - 1e-4:
            blue = [c for c in car_actors.values() if c["team"] == 0]
            orange = [c for c in car_actors.values() if c["team"] == 1]
            if 1 <= len(blue) <= 3 and 1 <= len(orange) <= 3:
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
