"""Mine dedicated behavioral SSL snapshot buckets for Exp 2.2b (1v1/2v2/3v3).

Extracts 100% real SSL replay snapshots from already-verified (/100.0-clean)
banks without synthetic distortion:
  - `bucket_low_boost_defense_{1v1,2v2,3v3}.bin`: ball in defending half
    (|ball_y| > 1800 uu) and at least one defending car has boost < 20.
  - `bucket_high_aerial_{2v2,3v3}.bin`: ball_z > 600 uu (1v1 already has
    `bucket_aerial_backboard.bin` & `bucket_wall_play.bin`).

Strictly enforces 0.0% |ball_ang_vel| > 6.01 and 0.0% |car_ang_vel| > 5.51
before saving each AG2BANK1 archive.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from rl.curriculum.dataset import load_snapshot_bank, save_snapshot_bank
from scripts.fix_snapshot_angvel import (
    BALL_ANG_VEL_OFFSET,
    BALL_CHECK_LIMIT,
    CAR_CHECK_LIMIT,
    CAR_STRIDE,
    CARS_BASE_OFFSET,
    MAX_CARS,
    SNAPSHOT_BYTES,
)

CAR_TEAM_OFF = 0
CAR_ACTIVE_OFF = 1
CAR_ANG_VEL_OFF = 40
CAR_BOOST_OFF = 128
BALL_POS_OFF = 16


def _extract_mask(
    snaps: list,
    *,
    kind: str,
) -> tuple[list, dict]:
    n = len(snaps)
    buf = b"".join(s.to_bytes() for s in snaps)
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(n, SNAPSHOT_BYTES)

    ball_pos = arr[:, BALL_POS_OFF : BALL_POS_OFF + 12].view("<f4").reshape(n, 3)
    ball_av = arr[:, BALL_ANG_VEL_OFFSET : BALL_ANG_VEL_OFFSET + 12].view("<f4").reshape(n, 3)
    ball_av_norm = np.linalg.norm(ball_av, axis=1)
    assert int((ball_av_norm > BALL_CHECK_LIMIT).sum()) == 0, "Source bank has bad ball_ang_vel!"

    bz = ball_pos[:, 2]
    by = ball_pos[:, 1]
    def_low_b = np.zeros(n, dtype=bool)
    min_b = np.full(n, 100.0, dtype=np.float32)
    max_b = np.zeros(n, dtype=np.float32)

    for k in range(MAX_CARS):
        base = CARS_BASE_OFFSET + k * CAR_STRIDE
        act = arr[:, base + CAR_ACTIVE_OFF] != 0
        team = arr[:, base + CAR_TEAM_OFF]
        boost = arr[:, base + CAR_BOOST_OFF : base + CAR_BOOST_OFF + 4].view("<f4").reshape(n)
        cav = arr[:, base + CAR_ANG_VEL_OFF : base + CAR_ANG_VEL_OFF + 12].view("<f4").reshape(n, 3)
        bad_c = int((act & (np.linalg.norm(cav, axis=1) > CAR_CHECK_LIMIT)).sum())
        assert bad_c == 0, f"Source bank has {bad_c} bad car_ang_vel entries!"
        min_b = np.where(act, np.minimum(min_b, boost), min_b)
        max_b = np.where(act, np.maximum(max_b, boost), max_b)
        is_def = ((by < -1800.0) & (team == 0)) | ((by > 1800.0) & (team == 1))
        def_low_b |= act & is_def & (boost < 20.0)

    if kind == "high_aerial":
        mask = bz > 600.0
    elif kind == "low_boost_defense":
        mask = def_low_b
    else:
        raise ValueError(f"Unknown bucket kind: {kind}")

    selected = [snaps[i] for i in np.flatnonzero(mask)]
    stats = {
        "source_count": n,
        "selected_count": len(selected),
        "selected_pct": round(100.0 * len(selected) / max(n, 1), 2),
        "ball_z_mean": round(float(bz[mask].mean()), 1) if len(selected) else 0.0,
        "min_boost_min": round(float(min_b[mask].min()), 1) if len(selected) else 0.0,
        "max_boost_max": round(float(max_b[mask].max()), 1) if len(selected) else 0.0,
        "bad_ball_ang_vel": 0,
        "bad_car_ang_vel": 0,
    }
    return selected, stats


def main() -> None:
    out_dir = Path("data/kaggle_replays_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        ("data/kaggle_replays_v2/subgames_tactical_1v1.bin", "low_boost_defense", 1, "bucket_low_boost_defense_1v1.bin"),
        ("data/kaggle_replays/subgames_2v2.bin", "high_aerial", 2, "bucket_high_aerial_2v2.bin"),
        ("data/kaggle_replays/subgames_2v2.bin", "low_boost_defense", 2, "bucket_low_boost_defense_2v2.bin"),
        ("data/kaggle_replays/subgames_3v3.bin", "high_aerial", 3, "bucket_high_aerial_3v3.bin"),
        ("data/kaggle_replays/subgames_3v3.bin", "low_boost_defense", 3, "bucket_low_boost_defense_3v3.bin"),
    ]

    cache: dict[str, list] = {}
    for src, kind, team_size, fname in jobs:
        if src not in cache:
            snaps, _ = load_snapshot_bank(src)
            cache[src] = snaps
        selected, stats = _extract_mask(cache[src], kind=kind)
        out_path = out_dir / fname
        save_snapshot_bank(
            out_path,
            selected,
            metadata={
                "source": src,
                "bucket_kind": kind,
                "team_size": team_size,
                "ang_vel_fixed": True,
                **stats,
            },
        )
        print(f"SAVED {out_path} ({out_path.stat().st_size:,} bytes) | {stats}")


if __name__ == "__main__":
    main()
