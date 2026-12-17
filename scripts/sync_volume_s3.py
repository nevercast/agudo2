#!/usr/bin/env python3
"""Sync canonical agudo2 checkpoints, Zoo seeds, and Gauntlet ledgers with S3-compatible object storage.

Primary backend: Cloudflare R2 (10 GB free tier; set `R2_ENDPOINT`, `R2_BUCKET`,
`R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` in environment or gitignored `dashboard/.env.local`).
Fallback backend: RunPod S3 (`RUNPOD_S3_*`) or standard `AWS_*` env vars.

Note: Large Kaggle replay / snapshot banks (`data/kaggle_replays*`, `~6.4 GB`) are stored
on local disk + Google Drive for Colab/pod reuse and excluded by default so the R2 free-tier
bucket stays under ~1 GB. Pass `--include-replays` to include the compact `subgames_*.bin` banks.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CANONICAL_FILES = [
    # Canonical Gauntlet Bradley-Terry ledgers & Phase-2 reports
    "runs/gauntlet_8anchor_5b_ledger/ledger.sqlite",
    "runs/gauntlet_8anchor_5b_ledger/gen4_1034b_gauntlet_report.json",
    "runs/gauntlet_8anchor_5b_ledger/gen5_sl_d90_0m_gauntlet_report.json",
    "runs/gauntlet_8anchor_5b_ledger/gen5_sl_f8_0m_gauntlet_report.json",
    "runs/gauntlet_6anchor_ledger/ledger.sqlite",
    "runs/gen5_sl_warmstart/summary.json",
    # Canonical discrete90 Zoo seeds
    "runs/zoo_seeds/challenger_chronos_d90_stage2_109m/meta.json",
    "runs/zoo_seeds/challenger_chronos_d90_stage2_109m/weights.pt",
    "runs/zoo_seeds/distil_chronos_d90_r5/meta.json",
    "runs/zoo_seeds/distil_chronos_d90_r5/weights.pt",
    "runs/zoo_seeds/distil_london_d90_v2_r1/meta.json",
    "runs/zoo_seeds/distil_london_d90_v2_r1/weights.pt",
    "runs/zoo_seeds/distil_nexto_d90/meta.json",
    "runs/zoo_seeds/distil_nexto_d90/weights.pt",
    "runs/zoo_seeds/distil_nexto_team_d90/meta.json",
    "runs/zoo_seeds/distil_nexto_team_d90/weights.pt",
    "runs/zoo_seeds/distil_necto_d90/meta.json",
    "runs/zoo_seeds/distil_necto_d90/weights.pt",
    "runs/zoo_seeds/distil_element_d90/meta.json",
    "runs/zoo_seeds/distil_element_d90/weights.pt",
    # Gen-5 matched 0M SL warmstarts + 6M on-policy critic warmups
    "runs/zoo_seeds/gen5_sl_d90_0m/meta.json",
    "runs/zoo_seeds/gen5_sl_d90_0m/weights.pt",
    "runs/zoo_seeds/gen5_sl_f8_0m/meta.json",
    "runs/zoo_seeds/gen5_sl_f8_0m/weights.pt",
    "runs/zoo_seeds/gen5_sl_d90_warm_scalar_0m/meta.json",
    "runs/zoo_seeds/gen5_sl_d90_warm_scalar_0m/weights.pt",
    "runs/zoo_seeds/gen5_sl_d90_warm_hlgauss_0m/meta.json",
    "runs/zoo_seeds/gen5_sl_d90_warm_hlgauss_0m/weights.pt",
    "runs/zoo_seeds/gen5_sl_f8_warm_scalar_0m/meta.json",
    "runs/zoo_seeds/gen5_sl_f8_warm_scalar_0m/weights.pt",
    # Key historical milestone weights (permanent Gauntlet/H2H benchmarks)
    "runs/gen4_vast_20b/checkpoints/probe_004000000000/meta.json",
    "runs/gen4_vast_20b/checkpoints/probe_004000000000/weights.pt",
    "runs/checkpoints/gen4_634b_colab_exit/meta.json",
    "runs/checkpoints/gen4_634b_colab_exit/weights.pt",
    "runs/checkpoints/gen4_5b_exit_final/meta.json",
    "runs/checkpoints/gen4_5b_exit_final/weights.pt",
    "runs/checkpoints/gen2_750m/meta.json",
    "runs/checkpoints/gen2_750m/weights.pt",
    # Canonical 1409-Elo Tier-2 teacher & Agudo Pico (<=24k) milestones
    "runs/tier2_ablations/checkpoints/t2_21a_mmd_003/meta.json",
    "runs/tier2_ablations/checkpoints/t2_21a_mmd_003/weights.pt",
    "runs/pico/shootout_v1/looped_tx/meta.json",
    "runs/pico/shootout_v1/looped_tx/weights.pt",
    "runs/pico/looped_tx_ppo_25b/step_500m/meta.json",
    "runs/pico/looped_tx_ppo_25b/step_500m/weights.pt",
    "runs/pico/exit_sl_sprint_16g/best/meta.json",
    "runs/pico/exit_sl_sprint_16g/best/weights.pt",
]

REPLAY_BANKS = [
    "data/kaggle_replays/subgames_1v1.bin",
    "data/kaggle_replays/subgames_2v2.bin",
    "data/kaggle_replays/subgames_3v3.bin",
    "data/kaggle_replays_v2/subgames_tactical_1v1.bin",
    "data/kaggle_replays_v2/bucket_aerial_backboard.bin",
    "data/kaggle_replays_v2/bucket_close_inflection.bin",
    "data/kaggle_replays_v2/bucket_reverse_ladder.bin",
    "data/kaggle_replays_v2/bucket_supersonic_transition.bin",
    "data/kaggle_replays_v2/bucket_wall_play.bin",
]

LEGACY_FACTORED8_SEEDS = [
    "runs/zoo_seeds/distil_element_softkl_r3/meta.json",
    "runs/zoo_seeds/distil_element_softkl_r3/weights.pt",
    "runs/zoo_seeds/distil_london_softkl_r3/meta.json",
    "runs/zoo_seeds/distil_london_softkl_r3/weights.pt",
    "runs/zoo_seeds/distil_necto_softkl_r3/meta.json",
    "runs/zoo_seeds/distil_necto_softkl_r3/weights.pt",
    "runs/zoo_seeds/distil_nexto_softkl_r3/meta.json",
    "runs/zoo_seeds/distil_nexto_softkl_r3/weights.pt",
    "runs/zoo_seeds/distil_nexto_team_softkl_r3/meta.json",
    "runs/zoo_seeds/distil_nexto_team_softkl_r3/weights.pt",
]


def _load_env() -> None:
    for cand in (REPO_ROOT / "dashboard" / ".env.local", REPO_ROOT / ".env.local", REPO_ROOT / ".env"):
        if not cand.is_file():
            continue
        for line in cand.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _resolve_backend(args: argparse.Namespace) -> tuple[str, str, str, str, str]:
    """Return (endpoint, region, bucket, access_key, secret_key)."""
    use_r2 = bool(os.environ.get("R2_ACCESS_KEY_ID") or os.environ.get("R2_ENDPOINT")) and not args.legacy_runpod
    if use_r2:
        endpoint = (args.endpoint or os.environ.get("R2_ENDPOINT") or "").strip().rstrip("/")
        region = (args.region or os.environ.get("R2_REGION") or "auto").strip()
        bucket = (args.bucket or os.environ.get("R2_BUCKET") or "agudo2").strip()
        if bucket and endpoint.endswith(f"/{bucket}"):
            endpoint = endpoint[: -(len(bucket) + 1)]
        ak = (os.environ.get("R2_ACCESS_KEY_ID") or "").strip()
        sk = (os.environ.get("R2_SECRET_ACCESS_KEY") or "").strip()
        if not endpoint or not ak or not sk:
            raise SystemExit(
                "Missing Cloudflare R2 credentials. Set R2_ENDPOINT, R2_BUCKET, "
                "R2_ACCESS_KEY_ID, and R2_SECRET_ACCESS_KEY in dashboard/.env.local or environment."
            )
        return endpoint, region, bucket, ak, sk

    endpoint = (args.endpoint or os.environ.get("RUNPOD_S3_ENDPOINT") or "https://s3api-eu-ro-1.runpod.io/").strip()
    region = (args.region or os.environ.get("RUNPOD_S3_REGION") or "EU-RO-1").strip()
    bucket = (args.bucket or os.environ.get("RUNPOD_S3_VOLUME_ID") or "xhyw9g8dbn").strip()
    ak = (os.environ.get("RUNPOD_S3_ACCESS_KEY") or os.environ.get("AWS_ACCESS_KEY_ID") or "").strip()
    sk = (os.environ.get("RUNPOD_S3_SECRET_KEY") or os.environ.get("AWS_SECRET_ACCESS_KEY") or "").strip()
    if not ak or not sk:
        raise SystemExit(
            "Missing S3 credentials. Set R2_* (preferred) or RUNPOD_S3_* / AWS_* "
            "in dashboard/.env.local or environment."
        )
    return endpoint, region, bucket, ak, sk


def _make_s3(endpoint: str, region: str, ak: str, sk: str):
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=region,
        aws_access_key_id=ak,
        aws_secret_access_key=sk,
        config=Config(signature_version="s3v4", max_pool_connections=16),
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


def _collect_config_assets(cfg_path: Path) -> list[str]:
    """Collect relative asset paths referenced by a training YAML config."""
    import yaml

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    out: list[str] = []

    def _add_bundle(spec: str | None) -> None:
        if not spec:
            return
        rel = str(spec).split("@", 1)[0].strip().lstrip("./")
        if rel:
            out.append(f"{rel}/meta.json")
            out.append(f"{rel}/weights.pt")

    ppo = raw.get("ppo") or {}
    _add_bundle(ppo.get("init_from_bundle"))
    _add_bundle(ppo.get("init_actor_from_bundle"))
    _add_bundle(ppo.get("init_hl_critic_path"))
    _add_bundle(ppo.get("kl_prior_bundle"))
    _add_bundle(raw.get("periodic_eval_h2h_bundle"))
    for teachers in (ppo.get("kickstart_teachers") or {}).values():
        for entry in teachers or []:
            _add_bundle(entry.get("bundle") if isinstance(entry, dict) else str(entry))

    league = raw.get("league") or {}
    for key in ("seed_bundles", "historical_bundles", "exploiter_bundles"):
        for b in league.get(key) or []:
            _add_bundle(b)

    cur = raw.get("curriculum") or {}
    if cur.get("snapshot_bank_path"):
        out.append(str(cur["snapshot_bank_path"]))
    for b in cur.get("group_snapshot_banks") or []:
        if b:
            out.append(str(b))
    for grp in cur.get("group_snapshot_buckets") or []:
        for b in grp or []:
            if b:
                out.append(str(b))
    if cur.get("phi_replay_pbrs_path"):
        out.append(str(cur["phi_replay_pbrs_path"]))
    if raw.get("periodic_eval_ledger_dir"):
        out.append(f"{str(raw['periodic_eval_ledger_dir']).rstrip('/')}/ledger.sqlite")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Mirror canonical agudo2 assets between local disk and Cloudflare R2 / S3")
    ap.add_argument("action", choices=["pull", "push", "status"])
    ap.add_argument("--bucket", default=None, help="S3/R2 bucket name (default: R2_BUCKET or RUNPOD_S3_VOLUME_ID)")
    ap.add_argument("--region", default=None, help="S3 region (default: 'auto' for R2)")
    ap.add_argument("--endpoint", default=None, help="S3 endpoint URL (default: R2_ENDPOINT)")
    ap.add_argument("--include-replays", action="store_true", help="Also sync subgames_*.bin / bucket_*.bin banks")
    ap.add_argument("--include-legacy-f8", action="store_true", help="Also sync legacy Gen-4 factored8 Zoo seeds")
    ap.add_argument("--config", default=None, help="Optional training YAML; pulls/pushes all bundles and drills it references")
    ap.add_argument("--legacy-runpod", action="store_true", help="Force legacy RunPod S3 credentials/endpoint")
    ap.add_argument("--workers", type=int, default=4, help="Parallel transfer threads")
    ap.add_argument("--force", action="store_true", help="Re-transfer even if file sizes match")
    args = ap.parse_args()

    _load_env()
    endpoint, region, bucket, ak, sk = _resolve_backend(args)
    s3 = _make_s3(endpoint, region, ak, sk)

    files = list(CANONICAL_FILES)
    if args.include_replays:
        files.extend(REPLAY_BANKS)
    if args.include_legacy_f8:
        files.extend(LEGACY_FACTORED8_SEEDS)
    if args.config:
        files.extend(_collect_config_assets(Path(args.config)))
    # Preserve order while deduplicating
    files = list(dict.fromkeys(files))

    def _handle_one(rel: str) -> tuple[str, int]:
        local_path = REPO_ROOT / rel
        r_size = _remote_size(s3, bucket, rel)
        l_size = local_path.stat().st_size if local_path.is_file() else None

        if args.action == "status":
            ls = f"{l_size/1e6:6.1f}M" if l_size is not None else "  MISS "
            rs = f"{r_size/1e6:6.1f}M" if r_size is not None else "  MISS "
            mark = "OK" if (l_size is not None and l_size == r_size) else "DIFF"
            print(f"  [{mark:4s}] local={ls}  remote={rs}  {rel}", flush=True)
            return "status", 0

        if args.action == "pull":
            if r_size is None:
                print(f"  [SKIP-MISSING-REMOTE] {rel}", flush=True)
                return "missing", 0
            if not args.force and l_size == r_size:
                return "skipped", 0
            local_path.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, rel, str(local_path))
            print(f"  [PULLED] {r_size/1e6:6.1f} MB -> {rel}", flush=True)
            return "transferred", r_size

        if l_size is None:
            print(f"  [SKIP-MISSING-LOCAL] {rel}", flush=True)
            return "missing", 0
        if not args.force and r_size == l_size:
            return "skipped", 0
        s3.upload_file(str(local_path), bucket, rel)
        print(f"  [PUSHED] {l_size/1e6:6.1f} MB -> s3://{bucket}/{rel}", flush=True)
        return "transferred", l_size

    transferred = skipped = missing = bytes_moved = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for status, nbytes in ex.map(_handle_one, files):
            if status == "transferred":
                transferred += 1
                bytes_moved += nbytes
            elif status == "skipped":
                skipped += 1
            elif status == "missing":
                missing += 1

    if args.action != "status":
        print(
            f"\nDone ({args.action} @ {bucket}): transferred={transferred} ({bytes_moved/1e6:.1f} MB), "
            f"skipped={skipped}, missing={missing}"
        )


if __name__ == "__main__":
    main()
