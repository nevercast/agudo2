#!/usr/bin/env python3
"""Sync canonical agudo2 assets between local disk and RunPod Network Volume via S3 API.

Treats the RunPod Network Volume as an ephemeral GPU scratch cache and local disk
as durable long-term storage. Supports:
  - `pull`: mirror canonical checkpoints, Soft-KL Zoo seeds, snapshot banks, and
            6-anchor Gauntlet ledger from RunPod S3 -> local workspace.
  - `push`: re-hydrate a fresh RunPod Network Volume from local workspace.

Credentials are loaded from environment (`RUNPOD_S3_ACCESS_KEY` / `RUNPOD_S3_SECRET_KEY`
or `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`) or gitignored `dashboard/.env.local`.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CANONICAL_FILES = [
    # Distilled Soft-KL R3 Zoo seeds (d=256, L=3) + multi-mode Necto small
    "runs/zoo_seeds/distil_element_softkl_r3/meta.json",
    "runs/zoo_seeds/distil_element_softkl_r3/weights.pt",
    "runs/zoo_seeds/distil_london_softkl_r3/meta.json",
    "runs/zoo_seeds/distil_london_softkl_r3/weights.pt",
    "runs/zoo_seeds/distil_necto_softkl_r3/meta.json",
    "runs/zoo_seeds/distil_necto_softkl_r3/weights.pt",
    "runs/zoo_seeds/distil_nexto_softkl_r3/meta.json",
    "runs/zoo_seeds/distil_nexto_softkl_r3/weights.pt",
    "runs/zoo_seeds/distil_ripple_softkl_r3/meta.json",
    "runs/zoo_seeds/distil_ripple_softkl_r3/weights.pt",
    "runs/zoo_seeds/distil_necto_multimode_kl_r3/meta.json",
    "runs/zoo_seeds/distil_necto_multimode_kl_r3/weights.pt",
    "runs/zoo_seeds/distil_london_med_aerial/meta.json",
    "runs/zoo_seeds/distil_london_med_aerial/weights.pt",
    # Mined SSL snapshot banks & auxiliary stats net
    "data/kaggle_replays/subgames_1v1.bin",
    "data/kaggle_replays/subgames_2v2.bin",
    "data/kaggle_replays/subgames_3v3.bin",
    "data/kaggle_replays_v2/subgames_tactical_1v1.bin",
    "data/kaggle_replays_v2/ssl_stats_net.pt",
    # Canonical 6-anchor Gauntlet Bradley-Terry ledger
    "runs/gauntlet_6anchor_ledger/ledger.sqlite",
]

# Also map local checkpoints -> remote zoo_seeds when pushing to hydrate a brand-new volume
CHECKPOINT_HYDRATE_MAP = [
    ("runs/checkpoints/gen2_750m/meta.json", "runs/zoo_seeds/gen2_750m/meta.json"),
    ("runs/checkpoints/gen2_750m/weights.pt", "runs/zoo_seeds/gen2_750m/weights.pt"),
    ("runs/checkpoints/gen2_300m/meta.json", "runs/zoo_seeds/gen2_300m/meta.json"),
    ("runs/checkpoints/gen2_300m/weights.pt", "runs/zoo_seeds/gen2_300m/weights.pt"),
    ("runs/checkpoints/gen2_100m/meta.json", "runs/zoo_seeds/gen2_100m/meta.json"),
    ("runs/checkpoints/gen2_100m/weights.pt", "runs/zoo_seeds/gen2_100m/weights.pt"),
]


def _load_env() -> None:
    for cand in (REPO_ROOT / "dashboard" / ".env.local", REPO_ROOT / ".env.local"):
        if not cand.is_file():
            continue
        for line in cand.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _make_s3(region: str, endpoint: str):
    import boto3
    from botocore.config import Config

    ak = os.environ.get("RUNPOD_S3_ACCESS_KEY") or os.environ.get("AWS_ACCESS_KEY_ID")
    sk = os.environ.get("RUNPOD_S3_SECRET_KEY") or os.environ.get("AWS_SECRET_ACCESS_KEY")
    if not ak or not sk:
        raise SystemExit(
            "Missing RunPod S3 credentials. Set RUNPOD_S3_ACCESS_KEY/RUNPOD_S3_SECRET_KEY "
            "or populate dashboard/.env.local."
        )
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=region,
        aws_access_key_id=ak,
        aws_secret_access_key=sk,
        config=Config(signature_version="s3v4"),
    )


def _remote_size(s3, bucket: str, key: str) -> int | None:
    from botocore.exceptions import ClientError

    try:
        head = s3.head_object(Bucket=bucket, Key=key)
        return int(head["ContentLength"])
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in ("404", "NoSuchKey", "NotFound"):
            return None
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description="Mirror canonical agudo2 assets between local disk and RunPod S3")
    ap.add_argument("action", choices=["pull", "push", "status"])
    ap.add_argument("--bucket", default=None, help="RunPod network volume ID (default: env or xhyw9g8dbn)")
    ap.add_argument("--region", default="EU-RO-1")
    ap.add_argument("--endpoint", default="https://s3api-eu-ro-1.runpod.io/")
    ap.add_argument("--force", action="store_true", help="Re-transfer even if file sizes match")
    args = ap.parse_args()

    _load_env()
    bucket = args.bucket or os.environ.get("RUNPOD_S3_VOLUME_ID") or "xhyw9g8dbn"
    s3 = _make_s3(args.region, args.endpoint)

    pairs = [(k, k) for k in CANONICAL_FILES]
    if args.action == "push":
        pairs.extend(CHECKPOINT_HYDRATE_MAP)

    transferred = 0
    skipped = 0
    missing = 0
    bytes_moved = 0

    for local_rel, remote_key in pairs:
        local_path = REPO_ROOT / local_rel
        r_size = _remote_size(s3, bucket, remote_key)
        l_size = local_path.stat().st_size if local_path.is_file() else None

        if args.action == "status":
            ls = f"{l_size/1e6:6.1f}M" if l_size is not None else "  MISS "
            rs = f"{r_size/1e6:6.1f}M" if r_size is not None else "  MISS "
            mark = "OK" if (l_size is not None and l_size == r_size) else "DIFF"
            print(f"  [{mark:4s}] local={ls}  remote={rs}  {remote_key}")
            continue

        if args.action == "pull":
            if r_size is None:
                print(f"  [SKIP-MISSING-REMOTE] {remote_key}")
                missing += 1
                continue
            if not args.force and l_size == r_size:
                skipped += 1
                continue
            local_path.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, remote_key, str(local_path))
            transferred += 1
            bytes_moved += r_size
            print(f"  [PULLED] {r_size/1e6:6.1f} MB -> {local_rel}", flush=True)

        elif args.action == "push":
            if l_size is None:
                print(f"  [SKIP-MISSING-LOCAL] {local_rel}")
                missing += 1
                continue
            if not args.force and r_size == l_size:
                skipped += 1
                continue
            s3.upload_file(str(local_path), bucket, remote_key)
            transferred += 1
            bytes_moved += l_size
            print(f"  [PUSHED] {l_size/1e6:6.1f} MB -> s3://{bucket}/{remote_key}", flush=True)

    if args.action != "status":
        print(
            f"\nS3 {args.action.upper()} COMPLETE: transferred={transferred} ({bytes_moved/1e6:.1f} MB), "
            f"up_to_date={skipped}, missing={missing}"
        )


if __name__ == "__main__":
    main()
