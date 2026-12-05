#!/usr/bin/env python3
"""Gen-4 0M Equivariant Multi-Mode (1v1 / 2v2 / 3v3) Soft-KL SL Warm-Start Builder.

Collects exact factored8 (29-logit) Soft-KL targets from our proven 15 Hz RocketSim-native
external teachers across all three game modes:
  - 1v1: London (50%), Nexto (30%), Element (20%) on subgames_tactical_1v1.bin + kickoffs
  - 2v2: Nexto (60%), Necto (40%) on subgames_2v2.bin + kickoffs
  - 3v3: Nexto (60%), Necto (40%) on subgames_3v3.bin + kickoffs

Trains a fresh `ActorCriticEntityTx` v2 (`d=256, n_heads=4, n_layers=3, ffn=768, factored8`)
with `equivariant_x_mirror=True`, saves the canonical `gen4_sl_0m` bundle, and runs a quick
multi-mode calibration eval against Element / Nexto / Necto (`1v1`, `2v2`, `3v3`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.config import ModelConfig
from rl.models import ActorCriticEntityTx
from rl.zoo import save_checkpoint_bundle
from scripts.dagger_softkl_suite import (
    collect_mode,
    eval_matchup,
    load_shards,
    train_round,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Gen-4 0M Equivariant Multi-Mode Soft-KL SL Warm-Start")
    ap.add_argument("--out-dir", type=str, default="/workspace/runs/gen4_sl_warmstart")
    ap.add_argument("--work-dir", type=str, default="/tmp/gen4_sl_shards")
    ap.add_argument("--zoo-seeds-dir", type=str, default="/workspace/runs/zoo_seeds")
    ap.add_argument("--seed-name", type=str, default="gen4_sl_0m")
    ap.add_argument("--subgames-dir", type=str, default="/workspace/data/kaggle_replays")
    ap.add_argument(
        "--tactical-1v1-bank",
        type=str,
        default="/workspace/data/kaggle_replays_v2/subgames_tactical_1v1.bin",
    )
    ap.add_argument("--frames-per-mode", type=int, default=800_000)
    ap.add_argument("--val-frames-per-mode", type=int, default=30_000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--arenas-per-worker", type=int, default=8)
    ap.add_argument("--equivariant-x-mirror", action="store_true", default=True)
    ap.add_argument("--no-equivariant-x-mirror", dest="equivariant_x_mirror", action="store_false")
    ap.add_argument("--eval-pairs", type=int, default=4)
    ap.add_argument("--regulation-seconds", type=float, default=180.0)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--device", type=str, default="cuda")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    sub_dir = Path(args.subgames_dir)
    tact_1v1 = Path(args.tactical_1v1_bank)
    snaps: dict[int, str | None] = {
        1: str(tact_1v1) if tact_1v1.is_file() else (str(sub_dir / "subgames_1v1.bin") if (sub_dir / "subgames_1v1.bin").is_file() else None),
        2: str(sub_dir / "subgames_2v2.bin") if (sub_dir / "subgames_2v2.bin").is_file() else None,
        3: str(sub_dir / "subgames_3v3.bin") if (sub_dir / "subgames_3v3.bin").is_file() else None,
    }

    # Mode -> list of (teacher, fraction, kickoff_weight)
    mixture: dict[int, list[tuple[str, float, float]]] = {
        1: [("london", 0.50, 0.35), ("nexto", 0.30, 0.35), ("element", 0.20, 0.35)],
        2: [("nexto", 0.60, 0.30), ("necto", 0.40, 0.30)],
        3: [("nexto", 0.60, 0.30), ("necto", 0.40, 0.30)],
    }

    print(
        f"\n============================================================\n"
        f"GEN-4 0M MULTI-MODE SOFT-KL SL WARM-START\n"
        f"equivariant_x_mirror={args.equivariant_x_mirror} | frames/mode={args.frames_per_mode:,} | "
        f"epochs={args.epochs} | device={device}\n"
        f"============================================================",
        flush=True,
    )

    ctx = multiprocessing.get_context("spawn")
    all_shards: list[str] = []
    val_by_mode: dict[str, dict[str, torch.Tensor]] = {}
    collect_summary: list[dict[str, Any]] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as pool:
        for ts, specs in mixture.items():
            mode = f"{ts}v{ts}"
            val_shards_mode: list[str] = []
            for ti, (teacher, frac, ko_w) in enumerate(specs):
                n_tr = int(round(args.frames_per_mode * frac))
                n_va = max(1024, int(round(args.val_frames_per_mode * frac)))

                v_stats = collect_mode(
                    pool,
                    teacher=teacher,
                    tag=f"val_{mode}_{teacher}",
                    team_size=ts,
                    total_frames=n_va,
                    work_dir=work_dir,
                    snap_path=snaps[ts],
                    kickoff_weight=ko_w,
                    subgame_seconds=15.0,
                    workers=args.workers,
                    arenas_per_worker=args.arenas_per_worker,
                    base_seed=91000 + ts * 10000 + ti * 1337,
                    student_bundle=None,
                    stoch_frac=0.0,
                )
                val_shards_mode.extend([s["shard"] for s in v_stats])

                tr_stats = collect_mode(
                    pool,
                    teacher=teacher,
                    tag=f"tr_{mode}_{teacher}",
                    team_size=ts,
                    total_frames=n_tr,
                    work_dir=work_dir,
                    snap_path=snaps[ts],
                    kickoff_weight=ko_w,
                    subgame_seconds=15.0,
                    workers=args.workers,
                    arenas_per_worker=args.arenas_per_worker,
                    base_seed=21000 + ts * 10000 + ti * 2777,
                    student_bundle=None,
                    stoch_frac=0.0,
                )
                all_shards.extend([s["shard"] for s in tr_stats])
                fps = sum(s["fps"] for s in tr_stats)
                frames = sum(s["frames"] for s in tr_stats)
                collect_summary.append({"mode": mode, "teacher": teacher, "frames": frames, "fps": round(fps, 1)})
                print(f"  [gen4-sl] Collect {mode} {teacher:8s}: {frames:,}f @ {fps:,.0f} fps", flush=True)

            val_by_mode[mode] = load_shards(val_shards_mode, cap=args.val_frames_per_mode)

        mcfg = ModelConfig(
            d_model=256,
            n_heads=4,
            n_layers=3,
            ffn_dim=768,
            action_space="factored8",
            equivariant_x_mirror=bool(args.equivariant_x_mirror),
        )
        model = ActorCriticEntityTx(mcfg).to(device)
        out_bundle = out_dir / "bundles" / args.seed_name
        tr_res = train_round(
            model,
            all_shards,
            val_by_mode,
            out_bundle=out_bundle,
            run_name=args.seed_name.replace("_", "-"),
            round_idx=0,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
        )
        print(
            f"  [gen4-sl] Train DONE: {tr_res['train_frames']:,}f ({tr_res['wall_s']}s) | "
            + " | ".join(
                f"{m}:KL={v['kl']:.4f}(ex8={v['exact8_acc']:.3f})" for m, v in tr_res["val_by_mode"].items()
            ),
            flush=True,
        )

        zoo_bundle = Path(args.zoo_seeds_dir) / args.seed_name if args.zoo_seeds_dir else None
        if zoo_bundle is not None:
            save_checkpoint_bundle(
                zoo_bundle,
                model,
                step=0,
                iteration=0,
                run_name=args.seed_name.replace("_", "-"),
            )
            print(f"  [gen4-sl] Saved canonical bundle -> {zoo_bundle}", flush=True)

        # Clean up /tmp shards immediately
        for p in work_dir.glob("*.pt"):
            try:
                p.unlink()
            except OSError:
                pass
        del val_by_mode
        gc.collect()

        evals: dict[str, Any] = {}
        if not args.skip_eval:
            for ts, opps in ((1, ("element", "nexto", "necto")), (2, ("nexto", "necto")), (3, ("nexto", "necto"))):
                for oi, opp in enumerate(opps):
                    k = f"vs_{opp}_t03_{ts}v{ts}"
                    ev = eval_matchup(
                        pool,
                        bundle=out_bundle,
                        opp_spec=opp,
                        team_size=ts,
                        temp=0.3,
                        seed_pairs=args.eval_pairs,
                        regulation_seconds=args.regulation_seconds,
                        base_seed=800000 + ts * 10000 + oi * 1000,
                    )
                    evals[k] = ev
                    print(
                        f"  [gen4-sl] {k:24s}: wr={ev['winrate']*100:5.1f}% ± {ev['se']*100:4.1f}% "
                        f"(pts={ev['points']:4.1f}/{ev['games']}, goals={ev['goals_for']}-{ev['goals_against']})",
                        flush=True,
                    )

    summary = {
        "seed_name": args.seed_name,
        "equivariant_x_mirror": bool(args.equivariant_x_mirror),
        "bundle": str(zoo_bundle or out_bundle),
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "collect": collect_summary,
        "train": tr_res,
        "evals": evals,
    }
    summary_path = out_dir / "gen4_sl_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Register SL warmstart root checkpoint & optional evals with central telemetry server
    from rl.eval.domain import anchor_policy_hash
    from rl.telemetry import checkpoint_dict_from_bundle, push_checkpoints, push_eval_matches

    sl_cp = checkpoint_dict_from_bundle(
        zoo_bundle or out_bundle,
        name=f"{args.seed_name}@0m",
        kind="sl_warmstart",
    )
    if sl_cp is not None:
        push_checkpoints([sl_cp])
        if evals:
            ext_cps: list[dict[str, Any]] = [sl_cp]
            seen_ext: set[str] = set()
            sl_matches: list[dict[str, Any]] = []
            for k, ev in evals.items():
                # k format: vs_<opp>_t03_<ts>v<ts>
                parts = k.split("_")
                opp = parts[1] if len(parts) >= 2 else "unknown"
                mode = parts[-1] if len(parts) >= 4 else "1v1"
                ext_name = f"external_{opp.lower()}"
                ext_hash = anchor_policy_hash(ext_name)
                if ext_hash not in seen_ext:
                    seen_ext.add(ext_hash)
                    ext_cps.append(
                        {"policy_hash": ext_hash, "name": ext_name, "kind": "external", "step": 0}
                    )
                g = int(ev["games"])
                pts = float(ev["points"])
                sl_matches.append(
                    {
                        "policy_a_hash": sl_cp["policy_hash"],
                        "policy_b_hash": ext_hash,
                        "mode": mode,
                        "ruleset": f"regulation_{int(round(args.regulation_seconds))}s",
                        "suite_id": "sl-warmstart-eval",
                        "eval_kind": "gauntlet",
                        "games": g,
                        "a_points": pts,
                        "b_points": float(g) - pts,
                        "a_goals": int(ev.get("goals_for", 0)),
                        "b_goals": int(ev.get("goals_against", 0)),
                    }
                )
            push_eval_matches(sl_matches, checkpoints=ext_cps)

    print(f"\nGEN-4 0M SL WARM-START COMPLETE -> {summary_path} (wall={summary['wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
