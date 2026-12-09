#!/usr/bin/env python3
"""Phase-4 Gen-5 Core Stack Scaling Runner (0M -> 1B -> 2B -> 3B -> 4B).

Continuously trains using `resume: true` across 1B milestones (preserving exact AdamW
actor/critic optimizer state, PFSP Zoo pool + EMAs, and cumulative step counter), and
at each milestone executes:
  1. Clean milestone checkpoint export (`weights.pt`, `meta.json`, plus latest `train_state.pt` backup)
  2. 8-Anchor 1v1 Gauntlet (`--seed-pairs 8` = 16g/anchor, KO vs OP split) into canonical `ledger.sqlite`
  3. Mechanical Probe (`diag_probe.py --include-strong --seconds 120`)
  4. 90-Game 3-Mode H2Hs (`30g`/mode x `1v1/2v2/3v3`, `--seed-pairs 15`) against:
       - ALL prior Phase-4 milestones (N x N anti-cycling check)
       - `gen4_1034b` (`runs/gen4_vast_20b/checkpoints/probe_004000000000`)
       - `gen4_634b` (`runs/checkpoints/gen4_634b_colab_exit`)
       - `p3_g3_13a_hlgauss` (500M baseline, at the 1B milestone)
  5. Immediate Cloudflare R2 push of milestone checkpoint, reports, updated `ledger.sqlite`
     (after `PRAGMA wal_checkpoint(TRUNCATE)`), and latest `train_state.pt` + `zoo_index.json`
     for crash-resilient resumption on any host.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import sqlite3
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
    for cand in (
        Path("/workspace/.env.vast"),
        Path("/workspace/.telemetry.env"),
        REPO_ROOT / "dashboard" / ".env.local",
        REPO_ROOT / ".env.local",
    ):
        if not cand.is_file():
            continue
        for line in cand.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" in s:
                if s and not s.startswith("#") and "=" in s:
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
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )
    return s3, bucket


def _upload_to_r2(files: list[tuple[Path, str]]) -> None:
    s3, bucket = _make_r2_client()
    for lp, key in files:
        if not lp.is_file():
            continue
        s3.upload_file(str(lp), bucket, key)
        print(f"  [R2 PUSHED] {lp.stat().st_size/1e6:6.2f} MB -> s3://{bucket}/{key}", flush=True)


def _checkpoint_sqlite_wal(db_path: Path) -> None:
    if not db_path.is_file():
        return
    con = sqlite3.connect(db_path)
    try:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        con.commit()
    finally:
        con.close()


def _parse_train_metrics(log_path: Path) -> dict[str, Any]:
    sps_vals: list[float] = []
    col_vals: list[float] = []
    lrn_vals: list[float] = []
    last_ev_s = None
    last_plast: dict[str, float] = {}
    last_c_gn = None
    last_c_cf = None
    last_step = 0

    re_step = re.compile(r"steps\s+([\d,]+)")
    re_sps = re.compile(r"sps=\s*([\d,]+)(?:\s*\(col=\s*([\d,]+),\s*lrn=\s*([\d,]+)\))?")
    re_ev = re.compile(r"ev_s=([+-]?\d+\.\d+)")
    re_cgn = re.compile(r"c_gn=([\d.]+)\(([\d.]+)\)")
    re_pl = re.compile(
        r"a_rk=([\d.]+)\s+a_drm=([\d.]+)\s+a_drm_ffn=([\d.]+)\s+c_rk=([\d.]+)\s+c_drm=([\d.]+)\s+c_drm_ffn=([\d.]+)"
    )

    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "[iter " not in line:
            continue
        ms = re_step.search(line)
        if ms:
            last_step = int(ms.group(1).replace(",", ""))
        m = re_sps.search(line)
        if m:
            sps_vals.append(float(m.group(1).replace(",", "")))
            if m.group(2):
                col_vals.append(float(m.group(2).replace(",", "")))
            if m.group(3):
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

    steady = sps_vals[2:] if len(sps_vals) > 3 else sps_vals
    return {
        "n_log_rows": len(sps_vals),
        "last_step": last_step,
        "steady_sps_mean": round(sum(steady) / len(steady), 1) if steady else 0.0,
        "steady_col_mean": round(sum(col_vals[2:]) / len(col_vals[2:]), 1) if len(col_vals) > 3 else 0.0,
        "steady_lrn_mean": round(sum(lrn_vals[2:]) / len(lrn_vals[2:]), 1) if len(lrn_vals) > 3 else 0.0,
        "last_ev_s": last_ev_s,
        "last_c_gn": last_c_gn,
        "last_c_clip_frac": last_c_cf,
        "last_plasticity": last_plast,
    }


def _run_h2h(
    py: str,
    env_eval: dict[str, str],
    cand_name: str,
    cand_bundle: Path,
    ref_name: str,
    ref_bundle: Path,
    out_json: Path,
    workers: int,
) -> dict[str, Any]:
    if not ref_bundle.is_dir():
        print(f"  [H2H SKIP] Missing ref bundle: {ref_bundle}", flush=True)
        return {}
    cmd = [
        py, "-u", "scripts/eval_phase3_gate.py",
        "--cand-name", cand_name,
        "--cand-bundle", str(cand_bundle),
        "--ref-name", ref_name,
        "--ref-bundle", str(ref_bundle),
        "--modes", "1", "2", "3",
        "--seed-pairs", "15",
        "--workers", str(workers),
        "--json-out", str(out_json),
    ]
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env_eval, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Phase-4 Gen-5 Core 0M->4B scaling with 1B milestones")
    ap.add_argument("--base-config", default="configs/gen5_core_4b.yaml")
    ap.add_argument(
        "--milestones",
        nargs="+",
        type=int,
        default=[1000000000, 2000000000, 3000000000, 4000000000],
    )
    ap.add_argument("--work-dir", default="/workspace/runs/gen5_core_4b")
    ap.add_argument("--gauntlet-workers", type=int, default=28)
    ap.add_argument("--h2h-workers", type=int, default=16)
    ap.add_argument("--gauntlet-seed-pairs", type=int, default=8)
    ap.add_argument("--probe-seconds", type=float, default=120.0)
    ap.add_argument("--min-steady-sps", type=float, default=None)
    ap.add_argument("--push-telemetry", action="store_true")
    ap.add_argument("--skip-r2", action="store_true")
    args = ap.parse_args()

    _load_env()
    py = sys.executable
    work_run_dir = Path(args.work_dir)
    p4_root = REPO_ROOT / "runs" / "phase4_core"
    ledger_dir = REPO_ROOT / "runs" / "gauntlet_8anchor_5b_ledger"

    for sub in ("checkpoints", "configs", "gauntlet", "probes", "h2h", "summaries"):
        (p4_root / sub).mkdir(parents=True, exist_ok=True)

    base_cfg = yaml.safe_load((REPO_ROOT / args.base_config).read_text(encoding="utf-8"))
    if args.min_steady_sps is not None:
        base_cfg["ppo"]["min_steady_sps"] = float(args.min_steady_sps)

    env_eval = os.environ.copy()
    env_eval["OMP_NUM_THREADS"] = "1"
    env_eval["MKL_NUM_THREADS"] = "1"
    env_eval["OPENBLAS_NUM_THREADS"] = "1"

    completed_milestones: list[tuple[str, Path]] = []

    for idx, target_steps in enumerate(sorted(args.milestones)):
        m_tag = f"{target_steps // 1_000_000_000}b" if target_steps % 1_000_000_000 == 0 else f"{target_steps // 1_000_000}m"
        m_name = f"gen5_core_{m_tag}"
        ckpt_dst = p4_root / "checkpoints" / m_name
        cfg_dst = p4_root / "configs" / f"{m_name}.yaml"
        gauntlet_out = p4_root / "gauntlet" / f"{m_name}_gauntlet.json"
        probe_out = p4_root / "probes" / f"{m_name}_probe.json"
        summary_out = p4_root / "summaries" / f"{m_name}_summary.json"
        train_log = Path(f"/workspace/{m_name}_train.log")

        if summary_out.is_file() and (ckpt_dst / "weights.pt").is_file():
            print(f"========== [SKIP DONE] {m_name} ({target_steps:,} steps) ==========", flush=True)
            completed_milestones.append((m_name, ckpt_dst))
            continue

        t0 = time.perf_counter()
        cfg = copy.deepcopy(base_cfg)
        cfg["output_dir"] = str(work_run_dir)
        cfg["total_timesteps"] = int(target_steps)
        # First stage starts fresh unless checkpoints already exist in work_run_dir
        has_existing = (work_run_dir / "checkpoints").is_dir() and any((work_run_dir / "checkpoints").glob("step_*"))
        cfg["resume"] = bool(idx > 0 or has_existing)
        cfg_dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        print(
            f"\n========== PHASE 4 MILESTONE {m_name} (target={target_steps:,}, resume={cfg['resume']}) ==========",
            flush=True,
        )

        # 1. Train continuously to target_steps
        t_tr0 = time.perf_counter()
        with train_log.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(
                [py, "-u", "scripts/train.py", "--config", str(cfg_dst)],
                cwd=str(REPO_ROOT),
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
        if proc.returncode != 0:
            print(f"ERROR: Training failed at {m_name} with rc={proc.returncode}! Tail:", flush=True)
            print("\n".join(train_log.read_text(encoding="utf-8", errors="ignore").splitlines()[-50:]), flush=True)
            sys.exit(proc.returncode)
        train_wall_s = round(time.perf_counter() - t_tr0, 1)
        train_metrics = _parse_train_metrics(train_log)
        print(f"[1/4] Training to {m_tag} complete in {train_wall_s/60:.1f}m | {train_metrics}", flush=True)

        # 2. Export milestone checkpoint bundle
        ckpts = sorted(
            (work_run_dir / "checkpoints").glob("step_*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not ckpts:
            raise RuntimeError(f"No checkpoints produced in {work_run_dir / 'checkpoints'}")
        latest = ckpts[0]
        ckpt_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(latest / "weights.pt", ckpt_dst / "weights.pt")
        shutil.copy2(latest / "meta.json", ckpt_dst / "meta.json")
        meta_d = json.loads((ckpt_dst / "meta.json").read_text(encoding="utf-8"))
        actual_step = int(meta_d.get("step", target_steps))
        print(f"[2/4] Exported {latest.name} (step={actual_step:,}) -> {ckpt_dst}", flush=True)

        # 3. 8-Anchor 1v1 Gauntlet into canonical ledger.sqlite
        g_cmd = [
            py, "-u", "scripts/eval_gauntlet_8anchor.py",
            "--bundle", str(ckpt_dst),
            "--ledger-dir", str(ledger_dir),
            "--report-out", str(gauntlet_out),
            "--display-step", str(actual_step),
            "--seed-pairs", str(args.gauntlet_seed_pairs),
            "--workers", str(args.gauntlet_workers),
        ]
        if args.push_telemetry:
            g_cmd.append("--push-telemetry")
        subprocess.run(g_cmd, cwd=str(REPO_ROOT), env=env_eval, check=True)
        _checkpoint_sqlite_wal(ledger_dir / "ledger.sqlite")
        g_rep = json.loads(gauntlet_out.read_text(encoding="utf-8"))
        cand_info = g_rep.get("candidate", {})
        cand_hash = cand_info.get("policy_hash", meta_d.get("policy_hash"))
        bt_row = next((r for r in g_rep.get("joint_elo", []) if r.get("policy_hash") == cand_hash), {})
        print(
            f"[3/4] 8-Anchor Gauntlet complete | Elo={bt_row.get('elo')} +- {bt_row.get('se')} "
            f"[{bt_row.get('ci95_low')}, {bt_row.get('ci95_high')}]",
            flush=True,
        )

        # 4. Mechanical Probe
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

        # 5. 90-Game 3-Mode H2H suite (N x N anti-cycling + Gen-4 benchmarks)
        h2h_targets: list[tuple[str, Path]] = []
        # All prior Phase-4 milestones (anti-cycling!)
        for prev_name, prev_path in completed_milestones:
            h2h_targets.append((prev_name, prev_path))
        # At 1B, also compare vs 500M Phase 3 winner if available
        p3_500m = REPO_ROOT / "runs" / "phase3_ablations" / "checkpoints" / "p3_g3_13a_hlgauss"
        if not completed_milestones and p3_500m.is_dir():
            h2h_targets.append(("p3_g3_13a_hlgauss_500m", p3_500m))
        # Permanent Gen-4 benchmarks
        h2h_targets.append(("gen4_1034b", REPO_ROOT / "runs" / "gen4_vast_20b" / "checkpoints" / "probe_004000000000"))
        h2h_targets.append(("gen4_634b", REPO_ROOT / "runs" / "checkpoints" / "gen4_634b_colab_exit"))

        h2h_files: list[Path] = []
        h2h_summaries: dict[str, Any] = {}
        for ref_name, ref_path in h2h_targets:
            out_h2h = p4_root / "h2h" / f"{m_name}_vs_{ref_name}.json"
            res = _run_h2h(py, env_eval, m_name, ckpt_dst, ref_name, ref_path, out_h2h, args.h2h_workers)
            if res:
                h2h_files.append(out_h2h)
                h2h_summaries[ref_name] = {
                    "winrate": res.get("winrate"),
                    "se": res.get("se"),
                    "points": res.get("points"),
                    "games": res.get("games"),
                    "p_binom_two_sided": res.get("p_binom_two_sided"),
                    "open_for": res.get("open_for"),
                    "open_against": res.get("open_against"),
                    "pair_op_gd_mean": res.get("pair_op_gd_mean"),
                    "pair_op_gd_ci95": res.get("pair_op_gd_ci95"),
                    "go_verdict": res.get("go_verdict"),
                }

        summary = {
            "milestone": m_name,
            "target_steps": target_steps,
            "actual_step": actual_step,
            "policy_hash": cand_hash,
            "train_wall_s": train_wall_s,
            "stage_total_wall_s": round(time.perf_counter() - t0, 1),
            "train_metrics": train_metrics,
            "gauntlet_elo": bt_row.get("elo"),
            "gauntlet_se": bt_row.get("se"),
            "gauntlet_ci95": [bt_row.get("ci95_low"), bt_row.get("ci95_high")],
            "gauntlet_matchups": g_rep.get("matchups", {}),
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
            "h2h": h2h_summaries,
        }
        summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        # 6. Durable R2 push after EVERY milestone (plus latest train_state.pt for disaster recovery!)
        if not args.skip_r2:
            uploads: list[tuple[Path, str]] = [
                (ckpt_dst / "weights.pt", f"runs/phase4_core/checkpoints/{m_name}/weights.pt"),
                (ckpt_dst / "meta.json", f"runs/phase4_core/checkpoints/{m_name}/meta.json"),
                (cfg_dst, f"runs/phase4_core/configs/{m_name}.yaml"),
                (gauntlet_out, f"runs/phase4_core/gauntlet/{m_name}_gauntlet.json"),
                (probe_out, f"runs/phase4_core/probes/{m_name}_probe.json"),
                (summary_out, f"runs/phase4_core/summaries/{m_name}_summary.json"),
                (ledger_dir / "ledger.sqlite", "runs/gauntlet_8anchor_5b_ledger/ledger.sqlite"),
            ]
            for hf in h2h_files:
                uploads.append((hf, f"runs/phase4_core/h2h/{hf.name}"))
            # Overwrite single rolling disaster-recovery resume state (keeps R2 usage small!)
            if (latest / "train_state.pt").is_file():
                uploads.append((latest / "train_state.pt", "runs/phase4_core/latest_resume/train_state.pt"))
                uploads.append((latest / "weights.pt", "runs/phase4_core/latest_resume/weights.pt"))
                uploads.append((latest / "meta.json", "runs/phase4_core/latest_resume/meta.json"))
            zoo_idx = work_run_dir / "zoo" / "zoo_index.json"
            if zoo_idx.is_file():
                uploads.append((zoo_idx, "runs/phase4_core/latest_resume/zoo_index.json"))
            _upload_to_r2(uploads)

        completed_milestones.append((m_name, ckpt_dst))
        print(
            f"=== PHASE4_MILESTONE_COMPLETE ({m_name}) | Elo={bt_row.get('elo')} | "
            f"wall={summary['stage_total_wall_s']/60:.1f}m ===",
            flush=True,
        )

    print("\n=== PHASE4_CORE_4B_ALL_COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
