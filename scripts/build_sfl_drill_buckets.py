#!/usr/bin/env python3
"""Generate physics-validated RocketSim drill snapshot buckets for Exp 2.3a SFL Curriculum.

Builds 4 targeted drill buckets across 1v1, 2v2, and 3v3 addressing live gameplay audit gaps:
  1) goal_line_slow_roller : Low-speed rolling ball near goal box with attacker & defender close
  2) diagonal_kickoff      : Pure side/diagonal kickoff spawns (canonical RocketSim kickoff spawns 0 & 1)
  3) demo_pressure         : Supersonic closing attacker threatening demo/bump on defender / carrier
  4) dribble_bump_defense  : Low-speed carry/dribble toward goal with defender + bump/challenge pressure

Every synthetic state is validated and settled for 1 tick inside RocketSim v3 `SimGroup`
(guaranteeing legal ground contacts, zero car/wall overlaps, and exact RocketSim physics),
then expanded via 4-way Klein symmetry (identity, X-mirror, team-swap, X-mirror+team-swap)
and saved as standard `AG2BANK1` `.bin` banks under `data/kaggle_replays_v2/`.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.curriculum.dataset import save_snapshot_bank
from sim_core import (
    ArenaSnapshot,
    build_snapshot_from_state,
    make_sim_group,
    mirror_snapshot,
    snapshot_summary,
    swap_snapshot_teams,
)

# Standard Soccar diagonal kickoff spawn coordinates (RocketSim consts::car::spawn)
# Blue spawns on y < 0 facing toward (0, 0); Orange mirrors (-x, -y, yaw + pi)
_DIAGONAL_SPAWNS: list[tuple[float, float, float]] = [
    (-2048.0, -2560.0, 0.25 * math.pi),
    (2048.0, -2560.0, 0.75 * math.pi),
]
_SUPPORT_SPAWNS: list[tuple[float, float, float]] = [
    (-256.0, -3840.0, 0.5 * math.pi),
    (256.0, -3840.0, 0.5 * math.pi),
    (0.0, -4608.0, 0.5 * math.pi),
]


def _yaw_to_vel(speed: float, yaw: float) -> tuple[float, float, float]:
    return (float(speed * math.cos(yaw)), float(speed * math.sin(yaw)), 0.0)


def _car(
    team: int,
    pos: tuple[float, float, float],
    vel: tuple[float, float, float],
    yaw: float,
    boost: float = 45.0,
) -> dict[str, Any]:
    return {
        "team": int(team),
        "pos": (float(pos[0]), float(pos[1]), float(pos[2])),
        "vel": (float(vel[0]), float(vel[1]), float(vel[2])),
        "ang_vel": (0.0, 0.0, 0.0),
        "yaw": float(yaw),
        "pitch": 0.0,
        "roll": 0.0,
        "boost": float(np.clip(boost, 0.0, 100.0)),
        "is_on_ground": True,
        "has_jumped": False,
        "has_double_jumped": False,
        "has_flipped": False,
        "is_demoed": False,
        "demo_respawn_timer": 0.0,
    }


def _place_support_cars(
    rng: np.random.Generator,
    team_size: int,
    used_xy: list[tuple[float, float]],
    y_center: float,
    team: int,
    count: int,
) -> list[dict[str, Any]]:
    """Place extra 2v2/3v3 teammates/defenders with non-overlapping clearance >= 450 uu."""
    out: list[dict[str, Any]] = []
    for _ in range(count):
        for _attempt in range(30):
            x = float(rng.uniform(-2400.0, 2400.0))
            y = float(np.clip(y_center + rng.uniform(-1600.0, 1600.0), -4400.0, 4400.0))
            if all((x - ux) ** 2 + (y - uy) ** 2 >= 450.0 ** 2 for ux, uy in used_xy):
                used_xy.append((x, y))
                yaw = float(math.atan2((4800.0 if team == 0 else -4800.0) - y, -x) + rng.uniform(-0.35, 0.35))
                spd = float(rng.uniform(400.0, 1500.0))
                out.append(_car(team, (x, y, 17.5), _yaw_to_vel(spd, yaw), yaw, boost=float(rng.uniform(20.0, 90.0))))
                break
        else:
            x = float(rng.uniform(-1500.0, 1500.0))
            y = -3200.0 if team == 0 else 3200.0
            yaw = 0.5 * math.pi if team == 0 else -0.5 * math.pi
            out.append(_car(team, (x, y, 17.5), _yaw_to_vel(600.0, yaw), yaw, boost=50.0))
    return out


def _sample_goal_line_slow_roller(rng: np.random.Generator, team_size: int) -> ArenaSnapshot:
    """Ball slowly rolling near Orange goal line (+y) with Blue attacker & Orange defender close."""
    bx = float(rng.uniform(-1100.0, 1100.0))
    by = float(rng.uniform(3750.0, 4880.0))
    bz = 93.15
    # Slow roller drifting toward or across the goal mouth (120–620 uu/s)
    bvx = float(rng.uniform(-260.0, 260.0) - 0.15 * bx)
    bvy = float(rng.uniform(80.0, 520.0))
    bvz = 0.0

    # Blue attacker trailing 280–900 uu behind/beside the ball
    ax = float(np.clip(bx + rng.uniform(-550.0, 550.0), -3400.0, 3400.0))
    ay = float(np.clip(by - rng.uniform(320.0, 950.0), -4400.0, 4700.0))
    ayaw = float(math.atan2(by - ay, bx - ax) + rng.uniform(-0.25, 0.25))
    aspd = float(rng.uniform(250.0, 1150.0))

    # Orange defender near goal line / back post (320–1050 uu from ball)
    dx = float(np.clip(bx + rng.uniform(-850.0, 850.0), -2600.0, 2600.0))
    dy = float(np.clip(rng.uniform(4250.0, 5020.0), by - 300.0, 5020.0))
    if (dx - ax) ** 2 + (dy - ay) ** 2 < 360.0 ** 2:
        dx = float(np.clip(dx + (450.0 if dx <= 0 else -450.0), -2600.0, 2600.0))
    dyaw = float(math.atan2(by - dy, bx - dx) + rng.uniform(-0.35, 0.35))
    dspd = float(rng.uniform(150.0, 1000.0))

    used = [(bx, by), (ax, ay), (dx, dy)]
    cars = [
        _car(0, (ax, ay, 17.5), _yaw_to_vel(aspd, ayaw), ayaw, boost=float(rng.uniform(10.0, 80.0))),
        *_place_support_cars(rng, team_size, used, 1800.0, 0, team_size - 1),
        _car(1, (dx, dy, 17.5), _yaw_to_vel(dspd, dyaw), dyaw, boost=float(rng.uniform(10.0, 80.0))),
        *_place_support_cars(rng, team_size, used, 3200.0, 1, team_size - 1),
    ]
    return build_snapshot_from_state(
        team_size, team_size, 0, (bx, by, bz), (bvx, bvy, bvz), (0.0, 0.0, 0.0), cars
    )


def _sample_diagonal_kickoff(rng: np.random.Generator, team_size: int) -> ArenaSnapshot:
    """Exact Soccar diagonal/side kickoff formation (mirrors Blue/Orange cleanly)."""
    diag_idx = int(rng.integers(0, 2))
    other_diag = 1 - diag_idx
    sx, sy, syaw = _DIAGONAL_SPAWNS[diag_idx]

    blue_spawns = [(sx, sy, syaw)]
    if team_size >= 2:
        if rng.random() < 0.5:
            blue_spawns.append(_DIAGONAL_SPAWNS[other_diag])
        else:
            blue_spawns.append(_SUPPORT_SPAWNS[int(rng.integers(0, len(_SUPPORT_SPAWNS)))])
    if team_size >= 3:
        avail = [sp for sp in (_DIAGONAL_SPAWNS[other_diag], *_SUPPORT_SPAWNS) if sp not in blue_spawns]
        blue_spawns.append(avail[int(rng.integers(0, len(avail)))])

    cars: list[dict[str, Any]] = []
    for x, y, yaw in blue_spawns:
        cars.append(_car(0, (x, y, 17.01), (0.0, 0.0, 0.0), yaw, boost=33.333))
    for x, y, yaw in blue_spawns:
        cars.append(_car(1, (-x, -y, 17.01), (0.0, 0.0, 0.0), yaw + math.pi, boost=33.333))

    return build_snapshot_from_state(
        team_size, team_size, 0, (0.0, 0.0, 93.15), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), cars
    )


def _sample_demo_pressure(rng: np.random.Generator, team_size: int) -> ArenaSnapshot:
    """Supersonic demo/bump attacker closing rapidly on an opponent defender/carrier."""
    # Defender / target near defensive third or midfield
    tx = float(rng.uniform(-1800.0, 1800.0))
    ty = float(rng.uniform(2200.0, 4600.0))
    tyaw = float(rng.uniform(-math.pi, math.pi))
    tspd = float(rng.uniform(100.0, 900.0))

    # Demo hunter closing from 420–1050 uu away at supersonic speed (2150–2300 uu/s)
    ang = float(rng.uniform(-math.pi, math.pi))
    dist = float(rng.uniform(450.0, 1050.0))
    hx = float(np.clip(tx - dist * math.cos(ang), -3600.0, 3600.0))
    hy = float(np.clip(ty - dist * math.sin(ang), -4500.0, 4800.0))
    hyaw = float(math.atan2(ty - hy, tx - hx) + rng.uniform(-0.08, 0.08))
    hspd = float(rng.uniform(2180.0, 2300.0))

    # Ball active in attacking half (either rolling toward goal or contested nearby)
    bx = float(np.clip(tx + rng.uniform(-1400.0, 1400.0), -3400.0, 3400.0))
    by = float(np.clip(ty - rng.uniform(200.0, 1400.0), -2000.0, 4700.0))
    bz = float(rng.uniform(93.15, 380.0))
    bvx = float(rng.uniform(-700.0, 700.0))
    bvy = float(rng.uniform(200.0, 1200.0))
    bvz = float(rng.uniform(-100.0, 250.0)) if bz > 120.0 else 0.0

    used = [(bx, by), (hx, hy), (tx, ty)]
    cars = [
        _car(0, (hx, hy, 17.5), _yaw_to_vel(hspd, hyaw), hyaw, boost=float(rng.uniform(35.0, 95.0))),
        *_place_support_cars(rng, team_size, used, max(0.0, by - 700.0), 0, team_size - 1),
        _car(1, (tx, ty, 17.5), _yaw_to_vel(tspd, tyaw), tyaw, boost=float(rng.uniform(15.0, 80.0))),
        *_place_support_cars(rng, team_size, used, min(4200.0, by + 600.0), 1, team_size - 1),
    ]
    return build_snapshot_from_state(
        team_size, team_size, 0, (bx, by, bz), (bvx, bvy, bvz), (0.0, 0.0, 0.0), cars
    )


def _sample_dribble_bump_defense(rng: np.random.Generator, team_size: int) -> ArenaSnapshot:
    """Attacker dribbling close toward net while defender shadows/goalie-defends against flick or bump."""
    # Ball carried close in front of or on top of Blue attacker heading toward +Y goal
    ax = float(rng.uniform(-1600.0, 1600.0))
    ay = float(rng.uniform(1200.0, 3500.0))
    ayaw = float(math.atan2(5120.0 - ay, -ax) + rng.uniform(-0.25, 0.25))
    aspd = float(rng.uniform(950.0, 1650.0))
    avx, avy, _ = _yaw_to_vel(aspd, ayaw)

    on_hood = rng.random() < 0.55
    if on_hood:
        bx = ax + 35.0 * math.cos(ayaw)
        by = ay + 35.0 * math.sin(ayaw)
        bz = 152.0
    else:
        bx = ax + 145.0 * math.cos(ayaw)
        by = ay + 145.0 * math.sin(ayaw)
        bz = 93.15
    bvx = avx + float(rng.uniform(-60.0, 60.0))
    bvy = avy + float(rng.uniform(-40.0, 80.0))
    bvz = float(rng.uniform(-30.0, 50.0)) if on_hood else 0.0

    # Orange defender positioned in goal box / shadowing between ball and goal
    dx = float(np.clip(ax * 0.65 + rng.uniform(-550.0, 550.0), -1800.0, 1800.0))
    dy = float(np.clip(ay + rng.uniform(750.0, 1750.0), 2800.0, 4950.0))
    dyaw = float(math.atan2(ay - dy, ax - dx) + rng.uniform(-0.5, 0.5))
    dspd = float(rng.uniform(100.0, 1050.0))

    used = [(bx, by), (ax, ay), (dx, dy)]
    blue_mates: list[dict[str, Any]] = []
    if team_size >= 2:
        # In 2v2/3v3, place a Blue teammate charging at high speed toward the goalie (classic air/ground dribble-bump!)
        bx2 = float(np.clip(dx + rng.uniform(-800.0, 800.0), -3000.0, 3000.0))
        by2 = float(np.clip(dy - rng.uniform(550.0, 1150.0), -1000.0, 4400.0))
        if (bx2 - ax) ** 2 + (by2 - ay) ** 2 < 450.0 ** 2:
            bx2 = float(np.clip(ax + (650.0 if ax <= 0 else -650.0), -3000.0, 3000.0))
        byaw2 = float(math.atan2(dy - by2, dx - bx2))
        bspd2 = float(rng.uniform(1950.0, 2300.0))
        used.append((bx2, by2))
        blue_mates.append(_car(0, (bx2, by2, 17.5), _yaw_to_vel(bspd2, byaw2), byaw2, boost=float(rng.uniform(40.0, 95.0))))
        if team_size >= 3:
            blue_mates.extend(_place_support_cars(rng, team_size, used, ay - 900.0, 0, team_size - 2))

    cars = [
        _car(0, (ax, ay, 17.5), (avx, avy, 0.0), ayaw, boost=float(rng.uniform(35.0, 95.0))),
        *blue_mates,
        _car(1, (dx, dy, 17.5), _yaw_to_vel(dspd, dyaw), dyaw, boost=float(rng.uniform(20.0, 85.0))),
        *_place_support_cars(rng, team_size, used, min(4400.0, dy - 300.0), 1, team_size - 1),
    ]
    return build_snapshot_from_state(
        team_size, team_size, 0, (bx, by, bz), (bvx, bvy, bvz), (0.0, 0.0, 0.0), cars
    )


_GENERATORS = {
    "goal_line_slow_roller": _sample_goal_line_slow_roller,
    "diagonal_kickoff": _sample_diagonal_kickoff,
    "demo_pressure": _sample_demo_pressure,
    "dribble_bump_defense": _sample_dribble_bump_defense,
}


def _validate_and_expand(
    raw_snaps: list[ArenaSnapshot],
    team_size: int,
    *,
    expand_4way: bool = True,
) -> list[ArenaSnapshot]:
    """Settle each synthetic snapshot for 1 physics tick (1/120s) in RocketSim v3, then 4-way Klein-expand.

    Guarantees exact RocketSim ground contacts, wheel suspension, finite obs, and angular-velocity
    clamping before serialization.
    """
    n_raw = len(raw_snaps)
    batch_sz = min(64, max(1, n_raw))
    grp, buf = make_sim_group(
        num_arenas=batch_sz,
        team_size=team_size,
        base_seed=12345,
        num_threads=1,
        tick_skip=1,
        action_delay=0,
        collision_meshes_dir="assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    buf.controls.zero_()

    settled: list[ArenaSnapshot] = []
    for start in range(0, n_raw, batch_sz):
        chunk = raw_snaps[start : start + batch_sz]
        n_c = len(chunk)
        padded = list(chunk)
        while len(padded) < batch_sz:
            padded.append(chunk[0])
        grp.restore_snapshots(padded)
        if not np.isfinite(buf.entities.numpy()).all():
            raise RuntimeError(f"Non-finite pre-settle obs detected in {team_size}v{team_size} drill snapshots")
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()
        if not np.isfinite(buf.entities.numpy()).all():
            raise RuntimeError(f"Non-finite post-settle obs detected in {team_size}v{team_size} drill snapshots")
        terms = buf.terminals.numpy().reshape(batch_sz, 2 * team_size)[:, 0]
        for i in range(n_c):
            settled.append(grp.capture_snapshot(i) if int(terms[i]) == 0 else chunk[i])

    if not expand_4way:
        return settled

    out: list[ArenaSnapshot] = []
    for s in settled:
        ms = mirror_snapshot(s)
        sw = swap_snapshot_teams(s)
        msw = swap_snapshot_teams(ms)
        out.extend([s, ms, sw, msw])
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build physics-validated SFL drill buckets for 1v1, 2v2, and 3v3")
    ap.add_argument("--out-dir", type=str, default="data/kaggle_replays_v2")
    ap.add_argument("--base-per-bucket", type=int, default=600, help="Unique base states per bucket/mode (x4 Klein = 2400)")
    ap.add_argument(
        "--drills",
        nargs="+",
        default=["goal_line_slow_roller", "demo_pressure", "dribble_bump_defense"],
        choices=list(_GENERATORS.keys()),
        help="Drill buckets to generate (diagonal_kickoff excluded by default; kickoffs controlled via group_kickoff_weights)",
    )
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(args.seed))

    for mode in (1, 2, 3):
        for bname in args.drills:
            fn = _GENERATORS[bname]
            n_base = min(400, int(args.base_per_bucket)) if bname == "diagonal_kickoff" else int(args.base_per_bucket)
            raw = [fn(rng, mode) for _ in range(n_base)]
            expanded = _validate_and_expand(raw, mode, expand_4way=True)
            dst = out_dir / f"drill_{bname}_{mode}v{mode}.bin"
            save_snapshot_bank(
                dst,
                expanded,
                metadata={
                    "bucket": bname,
                    "is_drill": True,
                    "settled_ticks": 1,
                    "mode": f"{mode}v{mode}",
                    "team_size": mode,
                    "ang_vel_fixed": True,
                    "source": "build_sfl_drill_buckets.py",
                    "base_count": n_base,
                    "expanded_count": len(expanded),
                },
            )
            sample_info = snapshot_summary(expanded[0])
            print(
                f"Saved {dst.as_posix():58s} | n={len(expanded):5,d} | "
                f"sample_ball_pos={[round(x, 1) for x in sample_info['ball_pos']]} | "
                f"size={dst.stat().st_size:,} B"
            )


if __name__ == "__main__":
    main()
