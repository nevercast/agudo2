"""Idempotent streaming migration tool for UE3 100x angular_velocity corruption.

Supports both agudo2 binary formats:
  - `AG2BANK1` (snapshot banks: `subgames_*.bin`, `bucket_*.bin`)
    Stamps `header["metadata"]["ang_vel_fixed"] = True`.
  - `AG2TRAJ1` (streamed trajectory archives: `trajectories_1v1_streamed.bin`)
    Stamps `header["ang_vel_fixed"] = True`.

Streams snapshots in fixed-size (~64 MB) chunks using a zero-copy NumPy structured
dtype over the exact C-ABI `ArenaSnapshot` byte offsets (`SNAPSHOT_BYTES = 2864`),
keeping peak RAM < 200 MB even on multi-gigabyte trajectory files. Writes atomically
to `<file>.tmp` in the same directory and swaps via `os.replace` once closed.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

TRAJ_MAGIC = b"AG2TRAJ1"
BANK_MAGIC = b"AG2BANK1"
MAGIC_LEN = 8

# Exact C-ABI layout verified by compile-time assertions in sim_core/v3/src/snapshot.rs
SNAPSHOT_BYTES = 2864
BALL_ANG_VEL_OFFSET = 40          # ArenaSnapshot.ball (16) + BallSnapshot.ang_vel (24)
CARS_BASE_OFFSET = 104            # ArenaSnapshot.cars (104)
CAR_STRIDE = 392                  # size_of::<CarSnapshot>()
MAX_CARS = 6
CAR_ACTIVE_REL_OFFSET = 1         # CarSnapshot.active (1)
CAR_ANG_VEL_REL_OFFSET = 40       # CarSnapshot.ang_vel (40) -> 144 + 392*k

UE3_ANG_VEL_SCALE = 100.0
BALL_MAX_ANG_VEL = 6.0
CAR_MAX_ANG_VEL = 5.5

# Validation tolerances (just above physical caps to account for f32 rounding)
BALL_CHECK_LIMIT = 6.01
CAR_CHECK_LIMIT = 5.51

SNAPSHOT_DTYPE = np.dtype(
    {
        "names": [
            "ball_ang_vel",
            *(f"car{k}_active" for k in range(MAX_CARS)),
            *(f"car{k}_ang_vel" for k in range(MAX_CARS)),
        ],
        "formats": [
            ("<f4", (3,)),
            *("u1" for _ in range(MAX_CARS)),
            *(("<f4", (3,)) for _ in range(MAX_CARS)),
        ],
        "offsets": [
            BALL_ANG_VEL_OFFSET,
            *(CARS_BASE_OFFSET + k * CAR_STRIDE + CAR_ACTIVE_REL_OFFSET for k in range(MAX_CARS)),
            *(CARS_BASE_OFFSET + k * CAR_STRIDE + CAR_ANG_VEL_REL_OFFSET for k in range(MAX_CARS)),
        ],
        "itemsize": SNAPSHOT_BYTES,
    }
)

DEFAULT_TARGET_DIRS = (
    Path("data/kaggle_replays"),
    Path("data/kaggle_replays_v2"),
)


@dataclass
class AngVelStats:
    num_snapshots: int = 0
    ball_count: int = 0
    ball_gt_limit: int = 0
    ball_max_norm: float = 0.0
    ball_max_abs_comp: float = 0.0
    ball_norm_sum: float = 0.0
    ego_count: int = 0
    ego_gt_limit: int = 0
    ego_max_norm: float = 0.0
    ego_max_abs_comp: float = 0.0
    ego_norm_sum: float = 0.0
    all_cars_count: int = 0
    all_cars_gt_limit: int = 0
    all_cars_max_norm: float = 0.0
    all_cars_max_abs_comp: float = 0.0
    all_cars_norm_sum: float = 0.0

    def to_summary(self) -> dict[str, Any]:
        return {
            "num_snapshots": self.num_snapshots,
            "ball_pct_gt_6_01": (100.0 * self.ball_gt_limit / self.ball_count) if self.ball_count else 0.0,
            "ball_max_norm": round(self.ball_max_norm, 4),
            "ball_max_abs_comp": round(self.ball_max_abs_comp, 4),
            "ball_mean_norm": round(self.ball_norm_sum / self.ball_count, 4) if self.ball_count else 0.0,
            "ego_pct_gt_5_51": (100.0 * self.ego_gt_limit / self.ego_count) if self.ego_count else 0.0,
            "ego_max_norm": round(self.ego_max_norm, 4),
            "ego_max_abs_comp": round(self.ego_max_abs_comp, 4),
            "ego_mean_norm": round(self.ego_norm_sum / self.ego_count, 4) if self.ego_count else 0.0,
            "all_cars_pct_gt_5_51": (
                100.0 * self.all_cars_gt_limit / self.all_cars_count
            ) if self.all_cars_count else 0.0,
            "all_cars_max_norm": round(self.all_cars_max_norm, 4),
            "all_cars_max_abs_comp": round(self.all_cars_max_abs_comp, 4),
            "all_cars_mean_norm": (
                round(self.all_cars_norm_sum / self.all_cars_count, 4) if self.all_cars_count else 0.0
            ),
        }


@dataclass
class MigrationResult:
    path: str
    magic: str
    status: str  # "migrated" | "skipped" | "dry_run" | "checked"
    num_snapshots: int
    elapsed_s: float
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None


def _accumulate_stats(stats: AngVelStats, arr: np.ndarray) -> None:
    n = int(arr.shape[0])
    if n == 0:
        return
    stats.num_snapshots += n

    # Ball stats
    b = arr["ball_ang_vel"].astype(np.float64, copy=False)
    b_abs = np.abs(b)
    b_norms = np.linalg.norm(b, axis=1)
    b_bad = (~np.isfinite(b_norms)) | (b_norms > BALL_CHECK_LIMIT) | (np.max(b_abs, axis=1) > BALL_CHECK_LIMIT)
    stats.ball_count += n
    stats.ball_gt_limit += int(np.count_nonzero(b_bad))
    finite_b = b_norms[np.isfinite(b_norms)]
    if finite_b.size:
        stats.ball_max_norm = max(stats.ball_max_norm, float(np.max(finite_b)))
        stats.ball_norm_sum += float(np.sum(finite_b))
    finite_b_abs = b_abs[np.isfinite(b_abs)]
    if finite_b_abs.size:
        stats.ball_max_abs_comp = max(stats.ball_max_abs_comp, float(np.max(finite_b_abs)))

    # Car stats (ego = car0 when active; all_cars = all active cars k=0..5)
    for k in range(MAX_CARS):
        active_mask = arr[f"car{k}_active"] != 0
        c_cnt = int(np.count_nonzero(active_mask))
        if c_cnt == 0:
            continue
        c = arr[f"car{k}_ang_vel"][active_mask].astype(np.float64, copy=False)
        c_abs = np.abs(c)
        c_norms = np.linalg.norm(c, axis=1)
        c_bad = (~np.isfinite(c_norms)) | (c_norms > CAR_CHECK_LIMIT) | (np.max(c_abs, axis=1) > CAR_CHECK_LIMIT)
        n_bad = int(np.count_nonzero(c_bad))
        finite_c = c_norms[np.isfinite(c_norms)]
        finite_c_abs = c_abs[np.isfinite(c_abs)]
        c_max_n = float(np.max(finite_c)) if finite_c.size else 0.0
        c_sum_n = float(np.sum(finite_c)) if finite_c.size else 0.0
        c_max_a = float(np.max(finite_c_abs)) if finite_c_abs.size else 0.0

        stats.all_cars_count += c_cnt
        stats.all_cars_gt_limit += n_bad
        stats.all_cars_max_norm = max(stats.all_cars_max_norm, c_max_n)
        stats.all_cars_max_abs_comp = max(stats.all_cars_max_abs_comp, c_max_a)
        stats.all_cars_norm_sum += c_sum_n

        if k == 0:
            stats.ego_count += c_cnt
            stats.ego_gt_limit += n_bad
            stats.ego_max_norm = max(stats.ego_max_norm, c_max_n)
            stats.ego_max_abs_comp = max(stats.ego_max_abs_comp, c_max_a)
            stats.ego_norm_sum += c_sum_n


def _scale_and_clamp_vec3_inplace(field: np.ndarray, max_norm: float) -> None:
    """Divide (N, 3) float32 ang_vel by 100.0 and clamp Euclidean norm & components in-place."""
    w = field.astype(np.float64) / UE3_ANG_VEL_SCALE
    non_finite = ~np.all(np.isfinite(w), axis=1)
    if np.any(non_finite):
        w[non_finite] = 0.0
    norms = np.linalg.norm(w, axis=1)
    over = norms > max_norm
    if np.any(over):
        w[over] *= (max_norm / norms[over])[:, None]
    w32 = w.astype(np.float32)
    np.clip(w32, -max_norm, max_norm, out=w32)
    field[:] = w32


def _fix_chunk_inplace(arr: np.ndarray) -> None:
    _scale_and_clamp_vec3_inplace(arr["ball_ang_vel"], BALL_MAX_ANG_VEL)
    for k in range(MAX_CARS):
        _scale_and_clamp_vec3_inplace(arr[f"car{k}_ang_vel"], CAR_MAX_ANG_VEL)


def _read_header(f: Any, src: Path) -> tuple[bytes, dict[str, Any], int, int]:
    """Read & validate binary header. Returns (magic, header_dict, expected_snaps, data_offset)."""
    magic = f.read(MAGIC_LEN)
    if magic not in (BANK_MAGIC, TRAJ_MAGIC):
        raise ValueError(f"Unsupported binary magic {magic!r} in {src}")
    len_bytes = f.read(4)
    if len(len_bytes) != 4:
        raise ValueError(f"Truncated header length in {src}")
    (meta_len,) = struct.unpack("<I", len_bytes)
    meta_raw = f.read(meta_len)
    if len(meta_raw) != meta_len:
        raise ValueError(f"Truncated header JSON in {src}")
    header = json.loads(meta_raw.decode("utf-8"))
    snap_size = int(header.get("snapshot_bytes", -1))
    if snap_size != SNAPSHOT_BYTES:
        raise ValueError(
            f"Snapshot byte size mismatch in {src}: file={snap_size}, expected={SNAPSHOT_BYTES}"
        )

    if magic == BANK_MAGIC:
        expected_snaps = int(header["count"])
    else:
        expected_snaps = sum(int(seg["length"]) for seg in header["segments"])

    data_offset = MAGIC_LEN + 4 + meta_len
    file_size = src.stat().st_size
    data_bytes = file_size - data_offset
    expected_bytes = expected_snaps * SNAPSHOT_BYTES
    if data_bytes != expected_bytes:
        raise ValueError(
            f"Payload size mismatch in {src}: got {data_bytes} bytes, "
            f"expected {expected_bytes} ({expected_snaps} * {SNAPSHOT_BYTES})"
        )
    return magic, header, expected_snaps, data_offset


def _is_already_fixed(magic: bytes, header: dict[str, Any]) -> bool:
    if magic == BANK_MAGIC:
        meta = header.get("metadata")
        return isinstance(meta, dict) and bool(meta.get("ang_vel_fixed", False))
    return bool(header.get("ang_vel_fixed", False))


def _stamp_fixed(magic: bytes, header: dict[str, Any]) -> bytes:
    if magic == BANK_MAGIC:
        meta = header.get("metadata")
        if not isinstance(meta, dict):
            meta = {}
            header["metadata"] = meta
        meta["ang_vel_fixed"] = True
        return json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    header["ang_vel_fixed"] = True
    return json.dumps(header, separators=(",", ":")).encode("utf-8")


def _read_exact_chunk(f: Any, buf: bytearray, target_bytes: int) -> int:
    """Read up to target_bytes into buf (handles short buffered reads)."""
    mv = memoryview(buf)[:target_bytes]
    total = 0
    while total < target_bytes:
        n = f.readinto(mv[total:])
        if not n:
            break
        total += n
    return total


def inspect_file_stats(path: str | Path, *, chunk_mb: int = 64) -> MigrationResult:
    """Stream-inspect angular velocity statistics without modifying the file."""
    src = Path(path)
    t0 = time.perf_counter()
    chunk_snaps = max(1, (max(1, chunk_mb) * 1024 * 1024) // SNAPSHOT_BYTES)
    chunk_bytes = chunk_snaps * SNAPSHOT_BYTES
    stats = AngVelStats()

    with src.open("rb") as f:
        magic, header, expected_snaps, _ = _read_header(f, src)
        buf = bytearray(min(chunk_bytes, max(SNAPSHOT_BYTES, expected_snaps * SNAPSHOT_BYTES)))
        remaining = expected_snaps
        while remaining > 0:
            to_read_snaps = min(remaining, chunk_snaps)
            to_read_bytes = to_read_snaps * SNAPSHOT_BYTES
            got = _read_exact_chunk(f, buf, to_read_bytes)
            if got != to_read_bytes:
                raise IOError(f"Unexpected EOF in {src}: expected {to_read_bytes}B, got {got}B")
            arr = np.frombuffer(memoryview(buf)[:got], dtype=SNAPSHOT_DTYPE)
            _accumulate_stats(stats, arr)
            remaining -= to_read_snaps

    fixed = _is_already_fixed(magic, header)
    return MigrationResult(
        path=str(src),
        magic=magic.decode("ascii"),
        status="checked_fixed" if fixed else "checked_unfixed",
        num_snapshots=expected_snaps,
        elapsed_s=round(time.perf_counter() - t0, 3),
        before=None if fixed else stats.to_summary(),
        after=stats.to_summary() if fixed else None,
    )


def migrate_file(
    path: str | Path,
    *,
    chunk_mb: int = 64,
    dry_run: bool = False,
) -> MigrationResult:
    """Migrate a single AG2BANK1 or AG2TRAJ1 file in streaming chunks (idempotent & atomic)."""
    src = Path(path)
    t0 = time.perf_counter()
    chunk_snaps = max(1, (max(1, chunk_mb) * 1024 * 1024) // SNAPSHOT_BYTES)
    chunk_bytes = chunk_snaps * SNAPSHOT_BYTES

    with src.open("rb") as f_in:
        magic, header, expected_snaps, _ = _read_header(f_in, src)
        if _is_already_fixed(magic, header):
            return MigrationResult(
                path=str(src),
                magic=magic.decode("ascii"),
                status="skipped",
                num_snapshots=expected_snaps,
                elapsed_s=round(time.perf_counter() - t0, 3),
            )

        before_stats = AngVelStats()
        after_stats = AngVelStats()
        buf_size = min(chunk_bytes, max(SNAPSHOT_BYTES, expected_snaps * SNAPSHOT_BYTES))
        buf = bytearray(buf_size)

        if dry_run:
            remaining = expected_snaps
            while remaining > 0:
                to_read_snaps = min(remaining, chunk_snaps)
                to_read_bytes = to_read_snaps * SNAPSHOT_BYTES
                got = _read_exact_chunk(f_in, buf, to_read_bytes)
                if got != to_read_bytes:
                    raise IOError(f"Unexpected EOF in {src}: expected {to_read_bytes}B, got {got}B")
                arr = np.frombuffer(memoryview(buf)[:got], dtype=SNAPSHOT_DTYPE)
                _accumulate_stats(before_stats, arr)
                _fix_chunk_inplace(arr)
                _accumulate_stats(after_stats, arr)
                remaining -= to_read_snaps
            return MigrationResult(
                path=str(src),
                magic=magic.decode("ascii"),
                status="dry_run",
                num_snapshots=expected_snaps,
                elapsed_s=round(time.perf_counter() - t0, 3),
                before=before_stats.to_summary(),
                after=after_stats.to_summary(),
            )

        new_meta_bytes = _stamp_fixed(magic, header)
        tmp_path = src.with_name(src.name + ".tmp")
        try:
            with tmp_path.open("wb") as f_out:
                f_out.write(magic)
                f_out.write(struct.pack("<I", len(new_meta_bytes)))
                f_out.write(new_meta_bytes)

                remaining = expected_snaps
                while remaining > 0:
                    to_read_snaps = min(remaining, chunk_snaps)
                    to_read_bytes = to_read_snaps * SNAPSHOT_BYTES
                    got = _read_exact_chunk(f_in, buf, to_read_bytes)
                    if got != to_read_bytes:
                        raise IOError(
                            f"Unexpected EOF in {src}: expected {to_read_bytes}B, got {got}B"
                        )
                    mv = memoryview(buf)[:got]
                    arr = np.frombuffer(mv, dtype=SNAPSHOT_DTYPE)
                    _accumulate_stats(before_stats, arr)
                    _fix_chunk_inplace(arr)
                    _accumulate_stats(after_stats, arr)
                    f_out.write(mv)
                    remaining -= to_read_snaps
                f_out.flush()
                os.fsync(f_out.fileno())
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    # Input handle is closed here -> safe atomic replace on Windows & POSIX.
    os.replace(tmp_path, src)
    return MigrationResult(
        path=str(src),
        magic=magic.decode("ascii"),
        status="migrated",
        num_snapshots=expected_snaps,
        elapsed_s=round(time.perf_counter() - t0, 3),
        before=before_stats.to_summary(),
        after=after_stats.to_summary(),
    )


def discover_targets(inputs: list[str]) -> list[Path]:
    paths: list[Path] = []
    if not inputs:
        for d in DEFAULT_TARGET_DIRS:
            if d.is_dir():
                paths.extend(sorted(d.glob("*.bin")))
        return paths

    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.bin")))
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"Target path not found: {p}")
    return paths


def _format_stats_line(label: str, s: dict[str, Any]) -> str:
    return (
        f"  {label}: "
        f"ball>6.01={s['ball_pct_gt_6_01']:.2f}% (max={s['ball_max_norm']:.3f}, mean={s['ball_mean_norm']:.3f}) | "
        f"ego>5.51={s['ego_pct_gt_5_51']:.2f}% (max={s['ego_max_norm']:.3f}, mean={s['ego_mean_norm']:.3f}) | "
        f"cars>5.51={s['all_cars_pct_gt_5_51']:.2f}% (max={s['all_cars_max_norm']:.3f})"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Idempotently divide UE3 100x ang_vel by 100.0 and clamp in AG2BANK1/AG2TRAJ1 files."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        help="Target .bin files or directories (default: data/kaggle_replays & data/kaggle_replays_v2).",
    )
    parser.add_argument(
        "--chunk-mb",
        type=int,
        default=64,
        help="Streaming chunk size in MiB (default: 64).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute before/after stats without writing any files.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Inspect current ang_vel stats and header flag without modifying files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON summary to stdout.",
    )
    args = parser.parse_args(argv)

    targets = discover_targets(args.targets)
    if not targets:
        print("No .bin files found.", file=sys.stderr)
        return 1

    results: list[MigrationResult] = []
    for path in targets:
        if args.check_only:
            res = inspect_file_stats(path, chunk_mb=args.chunk_mb)
        else:
            res = migrate_file(path, chunk_mb=args.chunk_mb, dry_run=args.dry_run)
        results.append(res)
        if not args.as_json:
            print(
                f"[{res.status.upper()}] {res.path} "
                f"({res.magic}, {res.num_snapshots:,} snaps, {res.elapsed_s:.2f}s)"
            )
            if res.before is not None:
                print(_format_stats_line("before", res.before))
            if res.after is not None:
                print(_format_stats_line("after ", res.after))

    if args.as_json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
