#!/usr/bin/env python3
"""Self-contained Phase-3 single-arm runner (Train -> Export -> 8-Anchor Gauntlet -> Diag Probe -> R2 Push).

Uses isolated per-arm ledger copies (`ledger_<arm_id>.sqlite`) so parallel GPU pods never race on
`runs/gauntlet_8anchor_5b_ledger/ledger.sqlite`, then uploads all arm outputs to Cloudflare R2
immediately on completion.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import boto3
import yaml
from botocore.config import Config

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_env() -> None:
    for cand in (Path("/workspace/.env.vast"), REPO_ROOT / "dashboard" / ".env.local", REPO_ROOT / ".env.local"):
        if not cand.is_file():
            continue
        for line in cand.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _make_r2_client() -> tuple[Any, str]:
    _load_env()
    bucket = os.environ["R2_BUCKET"].strip()
    ep = os.environ["R2_ENDPOINT"].strip().rstrip("/")
    if ep.endswith(f"/{bucket}"):
        ep = ep[: -(len(bucket) + 1)]
    s3 = boto3.client(
        "s3",
        endpoint_url=ep,
        region_name=os.environ.get("R2_REGION", "auto").strip() or "auto",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"].strip(),
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"].strip(),
        config=Config(signature_version="s3v4"),
    )
    return s3, bucket


def _apply_override(cfg: dict[str, Any], expr: str) -> None:
    if "=" not in expr:
        raise ValueError(f"Expected key=value override, got {expr!r}")
    k, raw_v = expr.split("=", 1)
    val = yaml.safe_load(raw_v)
    parts = k.strip().split(".")
    cur: Any = cfg
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = val


def _parse_train_metrics(log_path: Path) -> dict[str, Any]:
    sps_vals: list[float] = []
    col_vals: list[float] = []
    lrn_vals: list[float] = []
    last_ev_s = None
    last_plast: dict[str, float] = {}
    last_c_gn = None
    last_c_cf = None
    redo_total = 0

    re_sps = re.compile(r"sps=\s*([\d,]+)\s*\(col=\s*([\d,]+),\s*lrn=\s*([\d,]+)\)")
    re_ev = re.compile(r"ev_s=([+-]?\d+\.\d+)")
    re_cgn = re.compile(r"c_gn=([\d.]+)\(([\d.]+)\)")
    re_pl = re.compile(
        r"a_rk=([\d.]+)\s+a_drm=([\d.]+)\s+a_drm_ffn=([\d.]+)\s+c_rk=([\d.]+)\s+c_drm=([\d.]+)\s+c_drm_ffn=([\d.]+)"
    )
    re_redo = re.compile(r"redo=(\d+)")

    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "[iter " not in line:
            continue
        m = re_sps.search(line)
        if m:
            sps_vals.append(float(m.group(1).replace(",", "")))
            col_vals.append(float(m.group(2).replace(",", "")))
            lrn_vals.append(float(m.group(3).replace(",", "")))
        m_ev = re_ev.search(line)
        if m_ev:
            last_ev_s = float(m_ev.group(1))
        m_c = re_cgn.search(line)
        if m_c:
            last_c_gn = float(m_c.group(1))
            last_c_cf = float(m_c.group(2))
        m_p = re_pl.search(line)
        if m_p:
            last_plast = {
                "a_rk": float(m_p.group(1)),
                "a_drm": float(m_p.group(2)),
                "a_drm_ffn": float(m_p.group(3)),
                "c_rk": float(m_p.group(4)),
                "c_drm": float(m_p.group(5)),
                "c_drm_ffn": float(m_p.group(6)),
            }
        m_r = re_redo.search(line)
        if m_r:
            redo_total += int(m_r.group(1))

    steady = sps_vals[2:] if len(sps_vals) > 3 else sps_vals
    return {
        "n_log_rows": len(sps_vals),
        "steady_sps_mean": round(sum(steady) / len(steady), 1) if steady else 0.0,
        "steady_col_mean": round(sum(col_vals[2:]) / len(col_vals[2:]), 1) if len(col_vals) > 3 else 0.0,
        "steady_lrn_mean": round(sum(lrn_vals[2:]) / len(lrn_vals[2:]), 1) if len(lrn_vals) > 3 else 0.0,
        "last_ev_s": last_ev_s,
        "last_c_gn": last_c_gn,
        "last_c_clip_frac": last_c_cf,
        "last_plasticity": last_plast,
        "redo_recycled_total": redo_total,
    }


def _upload_to_r2(files: list[Path]) -> None:
    s3, bucket = _make_r2_client()
    for p in files:
        if not p.is_file():
            continue
        rel = p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        s3.upload_file(str(p), bucket, rel)
        print(f"  [R2 PUSHED] {p.stat().st_size/1e6:6.2f} MB -> s3://{bucket}/{rel}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run one Phase-3 ablation arm end-to-end")
    ap.add_argument("--arm-id", required=True, help="e.g. p3_ctrl_d90_scalar, p3_g2_11a_sub25")
    ap.add_argument("--base-config", default="configs/gen5_phase3_base.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[], help="dot.path=yaml_val")
    ap.add_argument("--gauntlet-workers", type=int, default=28)
    ap.add_argument("--gauntlet-seed-pairs", type=int, default=8)
    ap.add_argument("--probe-seconds", type=float, default=120.0)
    ap.add_argument("--push-telemetry", action="store_true")
    ap.add_argument("--skip-r2", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    py = sys.executable
    arm_id = args.arm_id
    p3_root = REPO_ROOT / "runs" / "phase3_ablations"
    ckpt_dst = p3_root / "checkpoints" / arm_id
    cfg_dst = p3_root / "configs" / f"{arm_id}.yaml"
    gauntlet_out = p3_root / "gauntlet" / f"{arm_id}_gauntlet.json"
    probe_out = p3_root / "probes" / f"{arm_id}_probe.json"
    summary_out = p3_root / "summaries" / f"{arm_id}_summary.json"
    work_run_dir = Path(f"/workspace/runs/{arm_id}")
    train_log = Path(f"/workspace/{arm_id}_train.log")

    for d in (ckpt_dst, cfg_dst.parent, gauntlet_out.parent, probe_out.parent, summary_out.parent):
        d.mkdir(parents=True, exist_ok=True)

    cfg = copy.deepcopy(yaml.safe_load((REPO_ROOT / args.base_config).read_text(encoding="utf-8")))
    cfg["run_name"] = f"gen5-{arm_id.replace('_', '-')}"
    cfg["output_dir"] = str(work_run_dir)
    for ov in args.overrides:
        _apply_override(cfg, ov)
    cfg_dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    print(f"========== PHASE 3 ARM: {arm_id} ==========", flush=True)
    print(f"Overrides: {args.overrides}", flush=True)

    # 1. Train 500M steps (with clean env, streaming log)
    if work_run_dir.exists():
        shutil.rmtree(work_run_dir, ignore_errors=True)
    t_tr0 = time.perf_counter()
    with train_log.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(
            [py, "-u", "scripts/train.py", "--config", str(cfg_dst)],
            cwd=str(REPO_ROOT),
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode != 0:
        print(f"ERROR: Training failed for {arm_id} with rc={proc.returncode}! Tail:", flush=True)
        print("\n".join(train_log.read_text(encoding="utf-8", errors="ignore").splitlines()[-40:]), flush=True)
        sys.exit(proc.returncode)
    train_wall_s = round(time.perf_counter() - t_tr0, 1)
    train_metrics = _parse_train_metrics(train_log)
    print(f"[1/4] Training complete in {train_wall_s/60:.1f}m | {train_metrics}", flush=True)

    # 2. Export final checkpoint bundle
    ckpts = sorted(
        (work_run_dir / "checkpoints").glob("step_*"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not ckpts:
        raise RuntimeError(f"No checkpoints produced in {work_run_dir / 'checkpoints'}")
    latest = ckpts[0]
    shutil.copy2(latest / "weights.pt", ckpt_dst / "weights.pt")
    shutil.copy2(latest / "meta.json", ckpt_dst / "meta.json")
    meta_d = json.loads((ckpt_dst / "meta.json").read_text(encoding="utf-8"))
    print(f"[2/4] Exported {latest.name} (step={meta_d.get('step')}) -> {ckpt_dst}", flush=True)

    # 3. 8-Anchor 1v1 Gauntlet (isolated copy of ledger.sqlite so parallel pods never collide!)
    iso_ledger_dir = Path(f"/workspace/tmp_ledger_{arm_id}")
    if iso_ledger_dir.exists():
        shutil.rmtree(iso_ledger_dir, ignore_errors=True)
    iso_ledger_dir.mkdir(parents=True, exist_ok=True)
    base_ledger = REPO_ROOT / "runs" / "gauntlet_8anchor_5b_ledger" / "ledger.sqlite"
    if base_ledger.is_file():
        shutil.copy2(base_ledger, iso_ledger_dir / "ledger.sqlite")

    env_eval = os.environ.copy()
    env_eval["OMP_NUM_THREADS"] = "1"
    env_eval["MKL_NUM_THREADS"] = "1"
    env_eval["OPENBLAS_NUM_THREADS"] = "1"
    g_cmd = [
        py, "-u", "scripts/eval_gauntlet_8anchor.py",
        "--bundle", str(ckpt_dst),
        "--ledger-dir", str(iso_ledger_dir),
        "--report-out", str(gauntlet_out),
        "--display-step", str(meta_d.get("step", 500000000)),
        "--seed-pairs", str(args.gauntlet_seed_pairs),
        "--workers", str(args.gauntlet_workers),
    ]
    if args.push_telemetry:
        g_cmd.append("--push-telemetry")
    subprocess.run(g_cmd, cwd=str(REPO_ROOT), env=env_eval, check=True)
    g_rep = json.loads(gauntlet_out.read_text(encoding="utf-8"))
    cand_info = g_rep.get("candidate", {})
    cand_name = cand_info.get("name", "") if isinstance(cand_info, dict) else str(cand_info)
    elo_rows = g_rep.get("joint_elo", g_rep.get("bt_ratings", []))
    bt_row = next((r for r in elo_rows if r.get("name") == cand_name), {})
    print(
        f"[3/4] 8-Anchor Gauntlet complete | Elo={bt_row.get('elo')} +- {bt_row.get('se')}",
        flush=True,
    )

    # 4. Mechanical Probe (Nexto, Element, Necto, London)
    p_cmd = [
        py, "-u", "scripts/diag_probe.py",
        "--bundle", str(ckpt_dst),
        "--seconds", str(args.probe_seconds),
        "--device", "cuda",
        "--include-strong",
        "--json-out", str(probe_out),
    ]
    subprocess.run(p_cmd, cwd=str(REPO_ROOT), env=env_eval, check=True)
    p_rep = json.loads(probe_out.read_text(encoding="utf-8"))
    print(f"[4/4] Mechanical Probe complete -> {probe_out}", flush=True)

    summary = {
        "arm_id": arm_id,
        "overrides": args.overrides,
        "step": meta_d.get("step"),
        "policy_hash": meta_d.get("policy_hash"),
        "train_wall_s": train_wall_s,
        "total_wall_s": round(time.perf_counter() - t0, 1),
        "train_metrics": train_metrics,
        "gauntlet_elo": bt_row.get("elo"),
        "gauntlet_se": bt_row.get("se"),
        "gauntlet_ci95": [bt_row.get("ci95_low"), bt_row.get("ci95_high")],
        "gauntlet_matchups": g_rep.get("matchups", []),
        "probe_summary": [
            {
                "opp": pr.get("opponent"),
                "aerial_touches_z250": pr.get("aerial_touches_z250"),
                "high_air_pct": pr.get("high_air_pct"),
                "supersonic_pct": pr.get("supersonic_pct"),
                "mean_touch_dv": pr.get("mean_touch_dv"),
            }
            for pr in p_rep.get("probes", [])
        ],
    }
    summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if not args.skip_r2:
        _upload_to_r2([
            ckpt_dst / "weights.pt",
            ckpt_dst / "meta.json",
            cfg_dst,
            gauntlet_out,
            probe_out,
            summary_out,
        ])

    # Free /workspace/runs/<arm_id> working checkpoints & tmp ledger to keep pod disk lean
    shutil.rmtree(work_run_dir, ignore_errors=True)
    shutil.rmtree(iso_ledger_dir, ignore_errors=True)
    print(f"=== PHASE3_ARM_COMPLETE ({arm_id}) in {summary['total_wall_s']/60:.1f}m ===", flush=True)


if __name__ == "__main__":
    main()
