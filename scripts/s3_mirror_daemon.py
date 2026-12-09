#!/usr/bin/env python3
"""Periodic S3/R2 mirror daemon for remote GPU runs.

Mirrors logs, metrics, Zoo index, all `milestone_*` / `probe_*` bundles, and the latest
`step_*` checkpoint, while automatically pruning superseded remote `checkpoints/step_*`
directories (keeping only the latest `keep_steps` step checkpoints) to prevent storage leaks.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import boto3
from botocore.config import Config


def _load_env(env_paths: tuple[Path, ...]) -> None:
    for p in env_paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _make_client():
    if os.environ.get("R2_ACCESS_KEY_ID") and os.environ.get("R2_ENDPOINT"):
        endpoint = os.environ["R2_ENDPOINT"].strip().rstrip("/")
        region = os.environ.get("R2_REGION", "auto").strip()
        bucket = os.environ.get("R2_BUCKET", "agudo2").strip()
        if bucket and endpoint.endswith(f"/{bucket}"):
            endpoint = endpoint[: -(len(bucket) + 1)]
        ak = os.environ["R2_ACCESS_KEY_ID"].strip()
        sk = os.environ["R2_SECRET_ACCESS_KEY"].strip()
    else:
        endpoint = os.environ.get("RUNPOD_S3_ENDPOINT", "https://s3api-eu-ro-1.runpod.io/").strip()
        region = os.environ.get("RUNPOD_S3_REGION", "EU-RO-1").strip()
        bucket = os.environ.get("RUNPOD_S3_BUCKET", os.environ.get("RUNPOD_S3_VOLUME_ID", "xhyw9g8dbn")).strip()
        ak = os.environ["RUNPOD_S3_ACCESS_KEY"].strip()
        sk = os.environ["RUNPOD_S3_SECRET_KEY"].strip()
    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=region,
        aws_access_key_id=ak,
        aws_secret_access_key=sk,
        config=Config(signature_version="s3v4", max_pool_connections=16),
    )
    return s3, bucket


def _pid_running(pid: int) -> bool:
    stat_p = Path(f"/proc/{pid}/stat")
    if not stat_p.is_file():
        return False
    try:
        rest = stat_p.read_text(encoding="utf-8", errors="ignore").rsplit(")", 1)[-1].split()
        return bool(rest) and rest[0] not in ("Z", "X")
    except OSError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Periodic S3/R2 mirror daemon with remote step_* pruning")
    ap.add_argument("pid", type=int, help="Training process PID to watch")
    ap.add_argument("run_dir", type=Path, help="Local run directory")
    ap.add_argument("s3_prefix", type=str, help="Remote key prefix (e.g. runs/gen5_core)")
    ap.add_argument("--interval-s", type=int, default=300)
    ap.add_argument("--keep-remote-steps", type=int, default=2, help="Keep only latest N remote step_* dirs")
    args = ap.parse_args()

    _load_env((Path("/workspace/.env.vast"), Path("/workspace/.env.local"), Path("dashboard/.env.local")))
    s3, bucket = _make_client()
    run_dir = args.run_dir
    s3_prefix = args.s3_prefix.strip("/")
    log_f = run_dir / "s3_mirror.log"
    uploaded_sig: dict[str, tuple[int, int]] = {}

    def upload_if_changed(local_path: Path, rel_key: str) -> bool:
        if not local_path.is_file():
            return False
        st = local_path.stat()
        sig = (st.st_size, int(st.st_mtime))
        if uploaded_sig.get(rel_key) == sig:
            return False
        s3.upload_file(str(local_path), bucket, f"{s3_prefix}/{rel_key}")
        uploaded_sig[rel_key] = sig
        return True

    def prune_remote_steps() -> int:
        prefix = f"{s3_prefix}/checkpoints/step_"
        paginator = s3.get_paginator("list_objects_v2")
        by_step_dir: dict[str, list[str]] = {}
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                rel = key[len(f"{s3_prefix}/checkpoints/"):]
                step_name = rel.split("/", 1)[0]
                if step_name.startswith("step_"):
                    by_step_dir.setdefault(step_name, []).append(key)
        step_names = sorted(by_step_dir.keys())
        if len(step_names) <= args.keep_remote_steps:
            return 0
        to_prune = step_names[: len(step_names) - args.keep_remote_steps]
        deleted = 0
        for name in to_prune:
            keys = [{"Key": k} for k in by_step_dir[name]]
            for i in range(0, len(keys), 1000):
                s3.delete_objects(Bucket=bucket, Delete={"Objects": keys[i : i + 1000]})
                deleted += len(keys[i : i + 1000])
        return deleted

    def sync_once() -> tuple[int, int]:
        n = 0
        for fn in ("metrics.jsonl", "exit_grading.jsonl", "config.yaml", "train.log"):
            if upload_if_changed(run_dir / fn, fn):
                n += 1
        ckpt_dir = run_dir / "checkpoints"
        if ckpt_dir.is_dir():
            dirs = sorted(p for p in ckpt_dir.iterdir() if p.is_dir())
            targets = [d for d in dirs if d.name.startswith(("milestone_", "probe_"))]
            step_dirs = [d for d in dirs if d.name.startswith("step_")]
            if step_dirs:
                targets.append(step_dirs[-1])
            for d in targets:
                for fn in ("weights.pt", "meta.json", "train_state.pt"):
                    if upload_if_changed(d / fn, f"checkpoints/{d.name}/{fn}"):
                        n += 1
        for sub_name in ("zoo", "probes"):
            sub = run_dir / sub_name
            if sub.is_dir():
                for fp in sub.rglob("*"):
                    if fp.is_file():
                        rel = fp.relative_to(run_dir).as_posix()
                        if upload_if_changed(fp, rel):
                            n += 1
        pruned = prune_remote_steps()
        with log_f.open("a", encoding="utf-8") as lf:
            lf.write(
                f"[{time.strftime('%H:%M:%S')}] s3 mirror uploaded={n} pruned={pruned} -> s3://{bucket}/{s3_prefix}/\n"
            )
        return n, pruned

    while _pid_running(args.pid):
        try:
            sync_once()
        except Exception as exc:
            with log_f.open("a", encoding="utf-8") as lf:
                lf.write(f"[{time.strftime('%H:%M:%S')}] s3 mirror error: {exc}\n")
        time.sleep(args.interval_s)

    try:
        sync_once()
    except Exception:
        pass


if __name__ == "__main__":
    main()
