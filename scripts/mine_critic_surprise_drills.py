"""CLI to mine Stage 3.3 critic-surprise pre-blunder drills (1-2s lead time).

Usage example:
  python scripts/mine_critic_surprise_drills.py \
      --actor runs/t3_cmaes_stage32/bundles/cand_rank2_g6_i6 \
      --critic runs/t3_kickstart_stage1/checkpoints/milestone_002000000000 \
      --team-size 2 \
      --opponents galactus nexto \
      --out data/kaggle_replays_v2/drill_critic_surprise_2v2.bin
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

from rl.curriculum.critic_surprise import (
    CriticSurpriseConfig,
    collect_critic_surprise_candidates,
    select_and_expand_blunders,
)
from rl.curriculum.dataset import save_snapshot_bank
from rl.eval.fast_batch import BatchedEvalContext


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mine 1-2s lead-time critic-surprise pre-blunder drills.")
    p.add_argument("--actor", required=True, help="Actor checkpoint bundle to roll out")
    p.add_argument("--critic", required=True, help="HL-Gauss critic checkpoint bundle (V_sparse)")
    p.add_argument(
        "--opponents",
        nargs="+",
        default=["galactus", "nexto"],
        help="Opponent specs (galactus, nexto, chronos, or bundle path)",
    )
    p.add_argument("--team-size", type=int, default=2, choices=[1, 2, 3])
    p.add_argument(
        "--orange-team-size",
        type=int,
        default=None,
        choices=[1, 2, 3],
        help="Opponent team size (defaults to --team-size; set e.g. 2 or 3 for 1v2/1v3/2v3)",
    )
    p.add_argument("--num-arenas", type=int, default=16)
    p.add_argument("--regulation-seconds", type=float, default=180.0)
    p.add_argument("--sim-threads", type=int, default=8)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--base-seed", type=int, default=20261218)
    p.add_argument("--min-drop", type=float, default=0.18)
    p.add_argument("--min-pre-v", type=float, default=-0.55)
    p.add_argument("--rewind-s", type=float, default=1.5)
    p.add_argument("--offensive-whiff-min-pre-v", type=float, default=0.45)
    p.add_argument("--own-backboard-min-z", type=float, default=500.0)
    p.add_argument("--ceiling-aerial-min-z", type=float, default=900.0)
    p.add_argument("--aerial-min-z", type=float, default=350.0)
    p.add_argument("--no-surprise-up", action="store_true", help="Disable positive surprise_up mining")
    p.add_argument("--max-unique-states", type=int, default=1500)
    p.add_argument("--max-per-category", type=int, default=450)
    p.add_argument("--max-per-zone", type=int, default=12)
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--no-team-swap", action="store_true")
    p.add_argument("--out", required=True, help="Output AG2BANK1 .bin path")
    p.add_argument("--json-out", default=None, help="Optional summary JSON output path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    ctx = BatchedEvalContext(
        repo_root=REPO_ROOT,
        device=args.device,
        sim_threads=args.sim_threads,
        nexto_hardcoded_kickoffs=True,
    )
    ots = int(args.orange_team_size) if args.orange_team_size is not None else int(args.team_size)
    cfg = CriticSurpriseConfig(
        team_size=args.team_size,
        orange_team_size=ots,
        num_arenas=args.num_arenas,
        regulation_seconds=args.regulation_seconds,
        base_seed=args.base_seed,
        min_drop=args.min_drop,
        min_pre_v=args.min_pre_v,
        rewind_s=args.rewind_s,
        own_backboard_min_z=args.own_backboard_min_z,
        ceiling_aerial_min_z=args.ceiling_aerial_min_z,
        aerial_min_z=args.aerial_min_z,
        offensive_whiff_min_pre_v=args.offensive_whiff_min_pre_v,
        include_surprise_up=not args.no_surprise_up,
        max_unique_states=args.max_unique_states,
        max_per_category=args.max_per_category,
        max_per_zone=args.max_per_zone,
        pair_mirror=not args.no_mirror,
        pair_team_swap=not args.no_team_swap,
    )

    all_cands = []
    total_frames = 0
    for idx, opp in enumerate(args.opponents):
        sub_cfg = CriticSurpriseConfig(**asdict(cfg))
        sub_cfg.base_seed = int(args.base_seed + idx * 100003)
        cands, frames = collect_critic_surprise_candidates(
            ctx,
            actor_bundle=args.actor,
            critic_bundle=args.critic,
            opp_spec=opp,
            cfg=sub_cfg,
        )
        all_cands.extend(cands)
        total_frames += frames
        print(
            f"[MINE] {args.team_size}v{ots} vs {opp}: {len(cands)} blunders from {frames:,} frames",
            flush=True,
        )

    bank, stats = select_and_expand_blunders(all_cands, cfg, frames_scanned=total_frames)
    meta = {
        "kind": "critic_surprise_v2",
        "actor": str(args.actor),
        "critic": str(args.critic),
        "opponents": list(args.opponents),
        "team_size": int(args.team_size),
        "orange_team_size": ots,
        "rewind_s": float(args.rewind_s),
        "include_surprise_up": bool(not args.no_surprise_up),
        "stats": asdict(stats),
    }
    save_snapshot_bank(args.out, bank, metadata=meta)

    elapsed = time.perf_counter() - t0
    summary = {**meta, "out_path": str(args.out), "elapsed_s": round(elapsed, 2)}
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[DONE] Saved {len(bank):,} snapshots ({stats.selected_unique} unique, "
        f"categories={stats.category_counts_selected}) -> {args.out} in {elapsed:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
