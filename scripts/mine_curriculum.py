#!/usr/bin/env python3
"""Phase 2 State-Only Replay Curriculum Mining CLI.

Workflow:
  1) Collect or load state-only ArenaSnapshot trajectories (zero action reconstruction):
     - `--source rocketsim`: record high-skill matches (e.g., London vs. Nexto, or checkpoints)
     - `--source replay`: extract state-only frames from `.json` or `.replay` files
     - `--source trajectories`: reuse an existing `trajectories.bin`
  2) Obtain a value scorer V(s) in [-1, 1]:
     - Train offline `ReplayValueNet` Phi_replay(s) on next-goal outcomes (default), OR
     - Load an existing `--value-model phi_replay.pt`, OR
     - Load a live `--live-checkpoint <bundle_dir>` to mine using live `V_sparse(s)`!
  3) Mine balanced, high-|Delta V|, rewinded, zone-deduplicated, 4-way mirrored subgames
     and save `subgames.bin` (`AG2BANK1`) ready for `configs/p2_train_1v1.yaml`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.config import ModelConfig
from rl.curriculum import (
    MinerConfig,
    ReplayValueTrainConfig,
    extract_from_replay_file,
    load_replay_value_model,
    load_trajectories,
    mine_inflection_subgames,
    record_rocketsim_trajectories,
    save_replay_value_model,
    save_snapshot_bank,
    save_trajectories,
    train_replay_value_model,
)
from rl.eval.bots import (
    ATBAGoalShooterBot,
    DelayedKickoffBot,
    DemoChaserBot,
    EntityTxPolicy,
    EvalPolicy,
    GoalLineCamperBot,
    LondonBot,
    NextoBot,
)
from rl.zoo.bundle import load_checkpoint_bundle


def _build_bot(spec: str, device: str) -> EvalPolicy:
    low = spec.lower()
    if low == "london":
        return LondonBot(REPO_ROOT / "third_party_bots" / "redd", device=device)
    if low == "nexto":
        return NextoBot(REPO_ROOT / "third_party_bots" / "nexto" / "nexto-model.pt", device=device)
    if low == "atba_shooter":
        return ATBAGoalShooterBot()
    if low == "delayed_kickoff":
        return DelayedKickoffBot()
    if low == "goal_camper":
        return GoalLineCamperBot()
    if low == "demo_chaser":
        return DemoChaserBot()
    p = Path(spec)
    if p.is_dir():
        return EntityTxPolicy(p, device=device, deterministic=False)
    raise ValueError(
        f"Unknown bot spec '{spec}'. Use london|nexto|delayed_kickoff|goal_camper|demo_chaser "
        "or a checkpoint bundle directory."
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="agudo2 Phase 2 State-Only |Delta V| Subgame Miner")
    p.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "runs" / "p2_curriculum"))
    p.add_argument(
        "--source",
        type=str,
        default="rocketsim",
        choices=["rocketsim", "replay", "trajectories"],
    )
    # Source: rocketsim
    p.add_argument("--blue-bot", type=str, default="london")
    p.add_argument("--orange-bot", type=str, default="nexto")
    p.add_argument("--num-matches", type=int, default=8)
    p.add_argument("--regulation-seconds", type=float, default=300.0)
    p.add_argument("--seed", type=int, default=20260905)
    p.add_argument("--assets-dir", type=str, default=str(REPO_ROOT / "assets"))
    # Source: replay
    p.add_argument("--replay-dir", type=str, default=None)
    p.add_argument("--rrrocket-bin", type=str, default="rrrocket")
    # Source: existing trajectories
    p.add_argument("--trajectories", type=str, default=None)

    # Value scorer options
    p.add_argument("--value-model", type=str, default=None, help="Existing phi_replay.pt path")
    p.add_argument(
        "--live-checkpoint",
        type=str,
        default=None,
        help="Optional live ActorCriticEntityTx checkpoint bundle dir (uses V_sparse head)",
    )
    p.add_argument("--val-epochs", type=int, default=12)
    p.add_argument("--val-batch-size", type=int, default=512)
    p.add_argument("--val-lr", type=float, default=3e-4)
    p.add_argument("--val-gamma", type=float, default=0.995)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--ffn-dim", type=int, default=512)

    # Miner options
    p.add_argument("--max-abs-v", type=float, default=0.35)
    p.add_argument("--min-delta-v", type=float, default=0.15)
    p.add_argument("--horizon-min-s", type=float, default=1.0)
    p.add_argument("--horizon-max-s", type=float, default=2.0)
    p.add_argument("--rewind-s", type=float, default=1.5)
    p.add_argument("--nms-s", type=float, default=2.0)
    p.add_argument("--max-unique-states", type=int, default=2000)
    p.add_argument("--max-per-zone", type=int, default=16)
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--no-team-swap", action="store_true")

    p.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()

    # 1) Load or collect state-only trajectories
    if args.source == "trajectories":
        if not args.trajectories:
            raise ValueError("--source trajectories requires --trajectories <path>")
        trajectories = load_trajectories(args.trajectories)
        print(f"Loaded {len(trajectories)} trajectories from {args.trajectories}")
    elif args.source == "replay":
        if not args.replay_dir:
            raise ValueError("--source replay requires --replay-dir <dir>")
        rdir = Path(args.replay_dir)
        files = sorted(
            [p for p in rdir.iterdir() if p.is_file() and p.suffix.lower() in {".json", ".replay"}]
        )
        if not files:
            raise ValueError(f"No .json or .replay files found in {rdir}")
        trajectories = []
        for f in files:
            trajectories.extend(extract_from_replay_file(f, rrrocket_bin=args.rrrocket_bin))
        traj_path = out_dir / "trajectories.bin"
        save_trajectories(traj_path, trajectories)
        print(f"Extracted {len(trajectories)} segments from {len(files)} files -> {traj_path}")
    else:
        blue = _build_bot(args.blue_bot, device=device)
        orange = _build_bot(args.orange_bot, device=device)
        trajectories = record_rocketsim_trajectories(
            blue,
            orange,
            num_matches=args.num_matches,
            regulation_seconds=args.regulation_seconds,
            base_seed=args.seed,
            collision_meshes_dir=args.assets_dir,
        )
        traj_path = out_dir / "trajectories.bin"
        save_trajectories(traj_path, trajectories)
        total_frames = sum(len(t) for t in trajectories)
        goals = sum(1 for t in trajectories if t.goal_outcome != 0)
        print(
            f"Recorded {len(trajectories)} segments ({goals} goal segments, {total_frames:,} frames) "
            f"from {args.blue_bot} vs {args.orange_bot} -> {traj_path}"
        )

    if not trajectories:
        raise RuntimeError("Zero trajectories available for Phase 2 curriculum mining.")

    # 2) Obtain value scorer Phi_replay(s) or live V_sparse(s)
    value_metrics: dict[str, float] = {}
    if args.live_checkpoint:
        value_model, meta, _ = load_checkpoint_bundle(
            args.live_checkpoint, device=device, load_train_state=False
        )
        value_source = f"live_v_sparse:{meta.policy_hash[:12]}"
        print(f"Loaded live V_sparse critic from {args.live_checkpoint} (step={meta.step:,})")
    elif args.value_model:
        value_model, v_meta = load_replay_value_model(args.value_model, device=device)
        value_source = f"phi_replay:{args.value_model}"
        value_metrics = {k: float(v) for k, v in v_meta.items() if isinstance(v, (int, float))}
        print(f"Loaded ReplayValueNet from {args.value_model}")
    else:
        m_cfg = ModelConfig(
            d_model=args.d_model,
            n_layers=args.n_layers,
            ffn_dim=args.ffn_dim,
            use_bf16=(device == "cuda"),
        )
        t_cfg = ReplayValueTrainConfig(
            gamma=args.val_gamma,
            epochs=args.val_epochs,
            batch_size=args.val_batch_size,
            lr=args.val_lr,
            seed=args.seed,
        )
        value_model, value_metrics = train_replay_value_model(
            trajectories, m_cfg, t_cfg, device=device
        )
        val_path = out_dir / "phi_replay.pt"
        save_replay_value_model(val_path, value_model, metadata=value_metrics)
        value_source = f"trained_phi_replay:{val_path.name}"
        print(
            f"Trained Phi_replay(s) | train_mse={value_metrics['train_mse']:.4f} "
            f"val_mse={value_metrics['val_mse']:.4f} "
            f"val_sign_acc={value_metrics['val_sign_acc']:.3f} -> {val_path}"
        )

    # 3) Mine balanced, mirrored |Delta V| inflection subgames
    miner_cfg = MinerConfig(
        max_abs_v=args.max_abs_v,
        min_delta_v=args.min_delta_v,
        horizon_min_s=args.horizon_min_s,
        horizon_max_s=args.horizon_max_s,
        rewind_s=args.rewind_s,
        nms_s=args.nms_s,
        max_unique_states=args.max_unique_states,
        max_per_zone=args.max_per_zone,
        pair_mirror=not args.no_mirror,
        pair_team_swap=not args.no_team_swap,
    )
    bank, mine_stats = mine_inflection_subgames(
        trajectories, value_model, miner_cfg, device=device
    )
    bank_meta = {
        "source": args.source,
        "value_source": value_source,
        "value_metrics": value_metrics,
        "miner_stats": mine_stats,
    }
    bank_path = out_dir / "subgames.bin"
    save_snapshot_bank(bank_path, bank, metadata=bank_meta)

    summary = {
        "elapsed_s": time.perf_counter() - t0,
        "bank_path": str(bank_path),
        **bank_meta,
    }
    summary_path = out_dir / "mine_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(
        f"Mined {mine_stats['unique_selected_states']} unique states "
        f"({mine_stats['unique_zones']} zones) -> {mine_stats['final_bank_size']} mirrored snapshots "
        f"(mean |Delta V|={mine_stats['mean_delta_v']:.3f}, "
        f"mean |V|={mine_stats['mean_abs_inflection_v']:.3f}) -> {bank_path}"
    )


if __name__ == "__main__":
    main()
