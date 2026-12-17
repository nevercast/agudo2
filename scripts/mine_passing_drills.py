"""CLI to mine 2v2/3v3 cross-pitch passing reverse-curriculum drills & benchmark spacings.

Examples:
  # Mine passing bank from live 2v2 RocketSim matches:
  python scripts/mine_passing_drills.py \
      --actor runs/t3_cmaes_stage32/bundles/cand_rank2_g6_i6 \
      --critic runs/t3_kickstart_stage1/checkpoints/milestone_002000000000 \
      --team-size 2 --opponents galactus nexto \
      --out data/kaggle_replays_v2/drill_cross_pitch_passing_2v2.bin

  # Empirical cadence experiment measuring SFL L(s) & decisive goal % across schedules:
  python scripts/mine_passing_drills.py \
      --actor runs/t3_cmaes_stage32/bundles/cand_rank2_g6_i6 \
      --critic runs/t3_kickstart_stage1/checkpoints/milestone_002000000000 \
      --team-size 2 --opponents galactus --benchmark-spacings \
      --num-arenas 16 --regulation-seconds 180
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.curriculum.dataset import load_trajectories, save_snapshot_bank
from rl.curriculum.passing_miner import (
    DEFAULT_REWIND_OFFSETS_S,
    DEFAULT_SPACING_SCHEDULES,
    PassingMinerConfig,
    benchmark_passing_spacings,
    collect_passing_events_live,
    mine_passing_events_from_trajectories,
    select_and_expand_passing_rungs,
)
from rl.curriculum.value_model import load_replay_value_model
from rl.eval.fast_batch import BatchedEvalContext


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Mine cross-pitch passing reverse-curriculum drills & benchmark rewind spacings."
    )
    p.add_argument("--trajectories-in", nargs="*", default=[], help="Optional AG2TRAJ1 .bin path(s)")
    p.add_argument("--value-model", default=None, help="Optional ReplayValueNet .pt for trajectory +Delta V")
    p.add_argument("--actor", default=None, help="Actor checkpoint bundle for live mining / SFL benchmark")
    p.add_argument("--critic", default=None, help="Optional HL-Gauss critic bundle for live +Delta V")
    p.add_argument(
        "--opponents",
        nargs="+",
        default=["galactus"],
        help="Opponent specs (galactus, nexto, chronos, or bundle path)",
    )
    p.add_argument("--team-size", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--orange-team-size", type=int, default=None, choices=[1, 2, 3])
    p.add_argument("--num-arenas", type=int, default=16)
    p.add_argument("--regulation-seconds", type=float, default=180.0)
    p.add_argument("--sim-threads", type=int, default=8)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--base-seed", type=int, default=20261218)
    p.add_argument("--action-temp", type=float, default=0.0)
    p.add_argument("--opp-temp", type=float, default=0.0)

    # Pass detection & rewind rung config
    p.add_argument("--min-lateral-span-x", type=float, default=1800.0)
    p.add_argument("--air-pass-min-z", type=float, default=250.0)
    p.add_argument("--min-delta-v", type=float, default=0.18)
    p.add_argument(
        "--rewind-offsets",
        type=float,
        nargs="+",
        default=list(DEFAULT_REWIND_OFFSETS_S),
        help="Rewind rung offsets (seconds before receiver touch / shot)",
    )
    p.add_argument("--anchor-mode", choices=["receiver_touch", "shot"], default="receiver_touch")
    p.add_argument("--max-unique-events", type=int, default=600)
    p.add_argument("--max-per-category", type=int, default=400)
    p.add_argument("--max-per-zone", type=int, default=12)
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--no-team-swap", action="store_true")

    # Empirical cadence experiment
    p.add_argument(
        "--benchmark-spacings",
        action="store_true",
        help="Run empirical SFL rollout learnability & decisive goal benchmark across rewind spacings",
    )
    p.add_argument("--bench-opponent", default=None, help="Opponent for SFL rollout benchmark (defaults to first --opponents)")
    p.add_argument("--bench-rollouts", type=int, default=4, help="SFL rollouts per candidate rung")
    p.add_argument("--bench-max-seconds", type=float, default=12.0)
    p.add_argument("--bench-eval-temp", type=float, default=1.0)
    p.add_argument("--bench-opp-temp", type=float, default=0.15)
    p.add_argument("--bench-max-events", type=int, default=48, help="Cap unique passing events evaluated in benchmark")

    p.add_argument("--out", default=None, help="Output AG2BANK1 .bin path")
    p.add_argument("--json-out", default=None, help="Optional summary/benchmark JSON path")
    return p.parse_args()


def _print_benchmark_report(bench: dict) -> None:
    print(
        f"\n=== EMPIRICAL PASSING CADENCE BENCHMARK "
        f"(events={bench['num_events']}, rung_cands={bench['num_rung_candidates']}, "
        f"R={bench['rollouts_per_candidate']}, max_s={bench['eval_max_seconds']}) ===",
        flush=True,
    )
    print(f"Categories: {bench.get('category_counts', {})}", flush=True)
    print("\n-- Rung-by-Rung Curve (Canonical Passer = Blue) --", flush=True)
    print(
        f"{'Offset(s)':>9} | {'N':>4} | {'Mean L(s)':>9} | {'L>0 %':>7} | "
        f"{'Decisive%':>9} | {'PassGoal%':>9} | {'OppGoal%':>8} | {'EpLen(s)':>8}",
        flush=True,
    )
    for _k, row in sorted(bench.get("by_offset", {}).items(), key=lambda kv: kv[1]["offset_s"]):
        print(
            f"{row['offset_s']:9.3f} | {row['n_rungs']:4d} | {row['mean_L']:9.4f} | "
            f"{row['nonzero_L_pct']:6.1f}% | {row['decisive_pct']:8.1f}% | "
            f"{row['passer_goal_pct']:8.1f}% | {row['opp_goal_pct']:7.1f}% | {row['mean_ep_s']:8.2f}",
            flush=True,
        )

    print("\n-- Candidate Spacing Schedules --", flush=True)
    print(
        f"{'Schedule':<16} | {'Rungs':>5} | {'Mean L(s)':>9} | {'Top50 L':>8} | "
        f"{'L>0 %':>7} | {'Decisive%':>9} | {'EvAnyL%':>7} | {'LRungs/Ev':>9}",
        flush=True,
    )
    for name, row in bench.get("by_schedule", {}).items():
        print(
            f"{name:<16} | {row['total_rungs']:5d} | {row['mean_L']:9.4f} | "
            f"{row['sfl_top50_L']:8.4f} | {row['nonzero_L_pct']:6.1f}% | "
            f"{row['decisive_pct']:8.1f}% | {row['events_with_learnable_rung_pct']:6.1f}% | "
            f"{row['mean_learnable_rungs_per_event']:9.2f}",
            flush=True,
        )


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    if not args.trajectories_in and not args.actor:
        raise ValueError("Provide --trajectories-in and/or --actor for live RocketSim mining.")
    if not args.out and not args.benchmark_spacings:
        raise ValueError("Provide --out and/or --benchmark-spacings.")

    ots = int(args.orange_team_size) if args.orange_team_size is not None else int(args.team_size)
    extra_offsets = (
        sorted({float(o) for offs in DEFAULT_SPACING_SCHEDULES.values() for o in offs})
        if args.benchmark_spacings
        else None
    )
    cfg = PassingMinerConfig(
        team_size=args.team_size,
        orange_team_size=ots,
        min_lateral_span_x=args.min_lateral_span_x,
        air_pass_min_z=args.air_pass_min_z,
        min_delta_v=args.min_delta_v,
        rewind_offsets_s=tuple(float(x) for x in args.rewind_offsets),
        anchor_mode=args.anchor_mode,
        max_unique_events=args.max_unique_events,
        max_per_category=args.max_per_category,
        max_per_zone=args.max_per_zone,
        pair_mirror=not args.no_mirror,
        pair_team_swap=not args.no_team_swap,
    )

    all_events = []
    total_frames = 0
    total_touches = 0

    if args.trajectories_in:
        val_model = None
        if args.value_model:
            val_model, _ = load_replay_value_model(args.value_model, device=args.device)
        trajs = []
        for tp in args.trajectories_in:
            p = Path(tp)
            if p.is_file():
                trajs.extend(load_trajectories(p))
        evs, fr, nt = mine_passing_events_from_trajectories(
            trajs,
            cfg,
            value_model=val_model,
            device=args.device,
            extra_offsets_s=extra_offsets,
        )
        all_events.extend(evs)
        total_frames += fr
        total_touches += nt
        print(
            f"[TRAJ] Mined {len(evs)} passing plays ({nt} touches) from {fr:,} frames",
            flush=True,
        )

    ctx: BatchedEvalContext | None = None
    if args.actor:
        ctx = BatchedEvalContext(
            repo_root=REPO_ROOT,
            device=args.device,
            sim_threads=args.sim_threads,
            nexto_hardcoded_kickoffs=True,
        )
        for idx, opp in enumerate(args.opponents):
            evs, fr, nt = collect_passing_events_live(
                ctx,
                actor_bundle=args.actor,
                critic_bundle=args.critic,
                opp_spec=opp,
                cfg=cfg,
                num_arenas=args.num_arenas,
                regulation_seconds=args.regulation_seconds,
                base_seed=int(args.base_seed + idx * 100003),
                action_temp=args.action_temp,
                opp_temp=args.opp_temp,
                extra_offsets_s=extra_offsets,
            )
            all_events.extend(evs)
            total_frames += fr
            total_touches += nt
            print(
                f"[LIVE] {args.team_size}v{ots} vs {opp}: {len(evs)} passing plays "
                f"({nt} touches) from {fr:,} frames",
                flush=True,
            )

    summary: dict = {
        "kind": "cross_pitch_passing_reverse_curriculum",
        "team_size": int(args.team_size),
        "orange_team_size": ots,
        "frames_scanned": total_frames,
        "touches_detected": total_touches,
        "raw_events": len(all_events),
    }

    if args.out:
        bank, stats, bank_meta = select_and_expand_passing_rungs(
            all_events,
            cfg,
            frames_scanned=total_frames,
            touches_detected=total_touches,
        )
        save_snapshot_bank(args.out, bank, metadata=bank_meta)
        summary["stats"] = asdict(stats)
        summary["out_path"] = str(args.out)
        print(
            f"[DONE] Saved {len(bank):,} passing snapshots ({stats.selected_events} events, "
            f"categories={stats.category_counts_selected}, rungs={stats.rung_counts}) -> {args.out}",
            flush=True,
        )

    if args.benchmark_spacings:
        if not args.actor:
            raise ValueError("--benchmark-spacings requires --actor for SFL rollout evaluation.")
        if ctx is None:
            ctx = BatchedEvalContext(
                repo_root=REPO_ROOT,
                device=args.device,
                sim_threads=args.sim_threads,
                nexto_hardcoded_kickoffs=True,
            )
        bench_cfg = PassingMinerConfig(**asdict(cfg))
        bench_cfg.max_unique_events = min(int(cfg.max_unique_events), int(args.bench_max_events))
        bench_opp = args.bench_opponent or args.opponents[0]
        bench = benchmark_passing_spacings(
            ctx,
            all_events,
            actor_bundle=args.actor,
            opp_spec=bench_opp,
            cfg=bench_cfg,
            rollouts_per_candidate=args.bench_rollouts,
            eval_max_seconds=args.bench_max_seconds,
            eval_temperature=args.bench_eval_temp,
            opponent_temperature=args.bench_opp_temp,
            seed=args.base_seed + 777,
        )
        summary["benchmark"] = bench
        _print_benchmark_report(bench)

    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
