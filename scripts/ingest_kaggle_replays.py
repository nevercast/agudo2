#!/usr/bin/env python3
"""Selective Kaggle SSL Replay Ingestion, Unified Phi_replay(s) Training & Subgame Mining.

Dataset: https://www.kaggle.com/datasets/rolvarild/high-level-rocket-league-replay-dataset
Layout on Kaggle:
  1v1/metadata.json, 1v1/*.replay
  2v2/metadata.json, 2v2/*.replay
  3v3/metadata.json, 3v3/*.replay

Safety & Volume Hygiene:
  - Defaults `--data-dir` to `/workspace/data/kaggle_replays` (OUTSIDE `/workspace/agudo2`),
    so `runpod_helper.ps1 sync` never overwrites or touches persistent replay data.
  - NEVER downloads the full 180 GB dataset: downloads only `<mode>/metadata.json`, selects
    the top-MMR non-forfeit matches, and pulls only `--max-replays-per-mode` `.replay` files.
  - Optionally deletes raw `.replay` files after converting to compact `AG2TRAJ1` state snapshots.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.config import ModelConfig
from rl.curriculum import (
    MinerConfig,
    ReplayValueTrainConfig,
    StateTrajectory,
    extract_from_replay_file,
    load_trajectories,
    mine_inflection_subgames,
    save_replay_value_model,
    save_snapshot_bank,
    save_trajectories,
    train_replay_value_model,
)

from sim_core import ArenaSnapshot

KAGGLE_DATASET = "rolvarild/high-level-rocket-league-replay-dataset"
MODE_TO_TEAM_SIZE = {"1v1": 1, "2v2": 2, "3v3": 3}


def _score_metadata_entry(entry: dict[str, Any], min_duration_s: float) -> tuple[float, str] | None:
    """Rank a ballchasing metadata.json line by average player skill/MMR, returning (score, replay_id)."""
    rid = str(entry.get("id") or entry.get("replay_id") or "").strip()
    if not rid:
        return None
    duration = float(entry.get("duration") or entry.get("gameplay_duration") or 300.0)
    if duration < min_duration_s:
        return None

    # Gather rank tier or numeric MMR across blue & orange players if present
    rank_scores: list[float] = []
    for side in ("blue", "orange"):
        team = entry.get(side)
        if not isinstance(team, dict):
            continue
        for player in team.get("players", []) or []:
            if not isinstance(player, dict):
                continue
            rank = player.get("rank")
            if isinstance(rank, dict):
                tier = float(rank.get("tier") or 0.0)
                div = float(rank.get("division") or 0.0)
                rank_scores.append(tier * 10.0 + div)
            elif "mmr" in player and player["mmr"] is not None:
                rank_scores.append(float(player["mmr"]))

    if "skill_score" in entry and entry["skill_score"] is not None:
        score = float(entry["skill_score"])
    elif rank_scores:
        score = sum(rank_scores) / len(rank_scores)
    else:
        score = duration
    return score, rid


def select_top_replays_from_metadata(
    metadata_path: Path,
    *,
    max_replays: int,
    min_duration_s: float = 240.0,
) -> list[str]:
    """Read line-delimited (or JSON-list) metadata.json and return top-ranked replay IDs."""
    text = metadata_path.read_text(encoding="utf-8").strip()
    entries: list[dict[str, Any]] = []
    if text.startswith("["):
        parsed = json.loads(text)
        if isinstance(parsed, list):
            entries = [e for e in parsed if isinstance(e, dict)]
    else:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    entries.append(obj)
            except json.JSONDecodeError:
                continue

    scored: list[tuple[float, str]] = []
    for entry in entries:
        res = _score_metadata_entry(entry, min_duration_s=min_duration_s)
        if res is not None:
            scored.append(res)

    scored.sort(key=lambda item: item[0], reverse=True)
    return [rid for _, rid in scored[:max_replays]]


def _kaggle_download_file(dataset: str, remote_rel_path: str, dest_dir: Path) -> Path:
    """Download one individual file via Kaggle CLI (unwraps .zip if Kaggle wraps single files)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    fname = Path(remote_rel_path).name
    target = dest_dir / fname
    if target.is_file():
        return target

    cmd = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset,
        "-f",
        remote_rel_path,
        "-p",
        str(dest_dir),
        "--force",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)

    zipped = dest_dir / f"{fname}.zip"
    if zipped.is_file():
        with zipfile.ZipFile(zipped, "r") as zf:
            zf.extractall(dest_dir)
        zipped.unlink(missing_ok=True)
    return target


def _extract_worker(
    args_tuple: tuple[str, str, int, int | None],
) -> tuple[str, list[tuple[int, float, str, list[bytes]]], str | None]:
    path_str, rrrocket_bin, min_steps, expected_ts = args_tuple
    try:
        trajs = extract_from_replay_file(
            path_str,
            rrrocket_bin=rrrocket_bin,
            min_segment_steps=min_steps,
            expected_team_size=expected_ts,
        )
        raw = [
            (t.goal_outcome, t.sample_dt, t.source_id, [s.to_bytes() for s in t.snapshots])
            for t in trajs
        ]
        return path_str, raw, None
    except Exception as exc:
        return path_str, [], str(exc)


def parse_args() -> argparse.Namespace:
    default_data = (
        "/workspace/data/kaggle_replays"
        if Path("/workspace").is_dir()
        else str(REPO_ROOT / "runs" / "kaggle_replays")
    )
    p = argparse.ArgumentParser(
        description="Selective Kaggle SSL Replay Downloader, Extractor & Phi_replay Trainer"
    )
    p.add_argument("--data-dir", type=str, default=default_data)
    p.add_argument("--dataset", type=str, default=KAGGLE_DATASET)
    p.add_argument("--modes", type=str, nargs="+", default=["1v1"], choices=["1v1", "2v2", "3v3"])
    p.add_argument(
        "--download",
        action="store_true",
        help="Selectively download metadata.json + top-MMR .replay files via `kaggle` CLI",
    )
    p.add_argument("--max-replays-per-mode", type=int, default=300)
    p.add_argument("--min-duration-s", type=float, default=240.0)
    p.add_argument("--rrrocket-bin", type=str, default="rrrocket")
    p.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 4))))
    p.add_argument("--delete-raw-after-extract", action="store_true")
    p.add_argument(
        "--skip-extract",
        action="store_true",
        help="Reuse existing <data-dir>/<mode>/trajectories.bin files",
    )
    # Optional unified Phi_replay(s) training + per-mode subgame mining
    p.add_argument("--train-phi", action="store_true", help="Train unified multi-mode Phi_replay(s)")
    p.add_argument("--mine-subgames", action="store_true", help="Mine per-mode |Delta V| subgame banks")
    p.add_argument("--val-epochs", type=int, default=12)
    p.add_argument("--val-batch-size", type=int, default=1024)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=3)
    p.add_argument("--ffn-dim", type=int, default=768)
    p.add_argument("--max-unique-per-mode", type=int, default=2000)
    p.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_dir).resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    mode_trajectories: dict[str, list[StateTrajectory]] = {}

    for mode in args.modes:
        mode_dir = data_root / mode
        raw_dir = mode_dir / "raw"
        traj_path = mode_dir / "trajectories.bin"
        team_size = MODE_TO_TEAM_SIZE[mode]

        if args.download:
            print(f"[{mode}] Downloading {mode}/metadata.json from Kaggle ({args.dataset})...")
            meta_file = _kaggle_download_file(args.dataset, f"{mode}/metadata.json", mode_dir)
            replay_ids = select_top_replays_from_metadata(
                meta_file,
                max_replays=args.max_replays_per_mode,
                min_duration_s=args.min_duration_s,
            )
            print(
                f"[{mode}] Selected top {len(replay_ids)} high-skill replays -> downloading into {raw_dir}"
            )
            downloaded = 0
            for rid in replay_ids:
                fname = rid if rid.endswith(".replay") else f"{rid}.replay"
                try:
                    _kaggle_download_file(args.dataset, f"{mode}/{fname}", raw_dir)
                    downloaded += 1
                except subprocess.CalledProcessError as exc:
                    print(f"  [warn] skipped {mode}/{fname}: {exc.stderr.strip()[:120]}")
            print(f"[{mode}] Downloaded {downloaded}/{len(replay_ids)} replays.")

        if args.skip_extract and traj_path.is_file():
            trajs = load_trajectories(traj_path)
            print(f"[{mode}] Loaded {len(trajs)} cached segments from {traj_path}")
        else:
            raw_files = sorted(
                [
                    p
                    for p in (raw_dir.iterdir() if raw_dir.is_dir() else [])
                    if p.is_file() and p.suffix.lower() in {".replay", ".json"}
                ]
            )
            if not raw_files:
                print(f"[{mode}] No raw .replay/.json files found in {raw_dir}; skipping extraction.")
                continue

            print(f"[{mode}] Extracting {len(raw_files)} replays using {args.workers} workers...")
            jobs = [(str(p), args.rrrocket_bin, 15, team_size) for p in raw_files]
            trajs = []
            ok_files = 0
            err_files = 0
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                for p_str, raw_segs, err in pool.map(_extract_worker, jobs):
                    if err is not None:
                        err_files += 1
                    else:
                        ok_files += 1
                        for outcome, dt, sid, raw_snaps in raw_segs:
                            trajs.append(
                                StateTrajectory(
                                    snapshots=[ArenaSnapshot.from_bytes(b) for b in raw_snaps],
                                    goal_outcome=outcome,
                                    sample_dt=dt,
                                    source_id=sid,
                                )
                            )
                        if args.delete_raw_after_extract:
                            Path(p_str).unlink(missing_ok=True)
            save_trajectories(traj_path, trajs)
            frames = sum(len(t) for t in trajs)
            print(
                f"[{mode}] Extracted {len(trajs)} segments ({frames:,} frames) from "
                f"{ok_files} ok / {err_files} failed files -> {traj_path}"
            )

        mode_trajectories[mode] = trajs

    if not args.train_phi and not args.mine_subgames:
        return

    all_trajs = [t for segs in mode_trajectories.values() for t in segs]
    if not all_trajs:
        raise RuntimeError("No trajectories available to train Phi_replay(s) or mine subgames.")

    phi_path = data_root / "phi_replay_ssl.pt"
    if args.train_phi or not phi_path.is_file():
        m_cfg = ModelConfig(
            d_model=args.d_model,
            n_layers=args.n_layers,
            ffn_dim=args.ffn_dim,
            use_bf16=(device == "cuda"),
        )
        t_cfg = ReplayValueTrainConfig(
            gamma=0.995,
            epochs=args.val_epochs,
            batch_size=args.val_batch_size,
            lr=3e-4,
        )
        print(f"Training unified multi-mode Phi_replay(s) on {len(all_trajs)} segments ({device})...")
        phi_model, val_metrics = train_replay_value_model(all_trajs, m_cfg, t_cfg, device=device)
        save_replay_value_model(
            phi_path,
            phi_model,
            metadata={"modes": list(mode_trajectories.keys()), **val_metrics},
        )
        print(
            f"Saved {phi_path} | val_mse={val_metrics['val_mse']:.4f} "
            f"val_sign_acc={val_metrics['val_sign_acc']:.3f}"
        )
    else:
        from rl.curriculum import load_replay_value_model

        phi_model, val_metrics = load_replay_value_model(phi_path, device=device)
        print(f"Loaded existing {phi_path}")

    if args.mine_subgames:
        miner_cfg = MinerConfig(
            max_abs_v=0.35,
            min_delta_v=0.15,
            horizon_min_s=1.0,
            horizon_max_s=2.0,
            rewind_s=1.5,
            nms_s=2.0,
            max_unique_states=args.max_unique_per_mode,
            max_per_zone=16,
            pair_mirror=True,
            pair_team_swap=True,
        )
        for mode, segs in mode_trajectories.items():
            if not segs:
                continue
            bank, stats = mine_inflection_subgames(segs, phi_model, miner_cfg, device=device)
            bank_path = data_root / f"subgames_{mode}.bin"
            save_snapshot_bank(
                bank_path,
                bank,
                metadata={"mode": mode, "source": args.dataset, "miner_stats": stats},
            )
            print(
                f"[{mode}] Mined {stats['unique_selected_states']} unique states "
                f"({stats['unique_zones']} zones) -> {stats['final_bank_size']} mirrored snapshots "
                f"-> {bank_path}"
            )


if __name__ == "__main__":
    main()
