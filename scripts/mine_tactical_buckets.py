#!/usr/bin/env python3
"""Streaming Kaggle SSL Tactical Bucket Miner & Behavioral Statistics Predictor.

Mines high-leverage tactical subgame buckets directly from SSL replay trajectories
(either existing `trajectories.bin` or newly streamed Kaggle top-MMR replays where raw
`.replay` files are deleted immediately after each batch):

  1) bucket_aerial_backboard.bin     - High-ball / aerial / backboard plays (SSL car reaches z>380
                                       or ball z>450 within 2s, rewound 1.0-1.5s before takeoff!)
  2) bucket_wall_play.bin            - Sidewall / corner / backboard transitions
  3) bucket_supersonic_transition.bin - High-speed counter-attacks & recoveries (>=35% supersonic in next 2s)
  4) bucket_close_inflection.bin     - High-leverage shots/saves near goal box
  5) subgames_tactical_1v1.bin       - Balanced merged bank (4-way Klein symmetry mirrored)

Also trains a compact `SSLStatsNet` (`ssl_stats_net.pt`) predicting SSL future statistics from
current EntityObs:
  - future_max_car_z_2s (normalized by ceiling)
  - future_air_jump_1s  (binary prob that grounded SSL car goes airborne within 1s)
  - future_supersonic_2s (fraction of next 2s spent supersonic)
  - future_ball_pos_10f (ball xyz in +10 frames / ~0.67s, normalized)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.config import ModelConfig
from rl.curriculum import (
    StateTrajectory,
    load_trajectories,
    save_snapshot_bank,
    save_trajectories,
)
from rl.curriculum.value_model import batch_obs_from_snapshots
from rl.models.entity_tx import EntityTxTrunk
from scripts.ingest_kaggle_replays import (
    KAGGLE_DATASET,
    _extract_worker,
    _kaggle_download_file,
    select_top_replays_from_metadata,
)
from sim_core import (
    ENTITY_COUNT,
    ENTITY_DIM,
    ArenaSnapshot,
    mirror_snapshot,
    snapshot_summary,
    swap_snapshot_teams,
)


def _zone_key(snap: ArenaSnapshot) -> tuple[int, ...]:
    info = snapshot_summary(snap)
    bx, by, bz = info["ball_pos"]
    bvx, bvy, _ = info["ball_vel"]
    return (
        int(abs(bx) // 800.0),
        int(abs(by) // 800.0),
        int(max(0.0, bz) // 400.0),
        int(abs(bvx) // 1000.0),
        int(abs(bvy) // 1000.0),
    )


def _expand_4way(snaps: list[ArenaSnapshot]) -> list[ArenaSnapshot]:
    out: list[ArenaSnapshot] = []
    for s in snaps:
        ms = mirror_snapshot(s)
        sw = swap_snapshot_teams(s)
        msw = swap_snapshot_teams(ms)
        out.extend([s, ms, sw, msw])
    return out


class _AdaptiveRateLimiter:
    def __init__(self, min_interval_s: float = 0.30) -> None:
        self._lock = threading.Lock()
        self._min_interval = min_interval_s
        self._next_allowed = 0.0

    def wait(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                delay = self._next_allowed - now
                if delay <= 0.0:
                    self._next_allowed = now + self._min_interval
                    return
            time.sleep(min(delay, 2.0))

    def penalize(self, retry_after_s: float) -> None:
        with self._lock:
            self._min_interval = min(2.0, self._min_interval * 1.35)
            pause = max(retry_after_s, 10.0)
            self._next_allowed = max(self._next_allowed, time.monotonic() + pause)
            print(f"  [rate-limit 429] pausing {pause:.1f}s (spacing={self._min_interval:.2f}s/req)", flush=True)


def _kaggle_https_url(dataset: str, remote_path: str) -> str:
    enc = urllib.parse.quote(remote_path, safe="")
    return f"https://www.kaggle.com/api/v1/datasets/download/{dataset}/{enc}"


def _stream_select_replay_paths(
    dataset: str,
    mode: str,
    *,
    max_replays: int,
    min_duration_s: float,
    meta_scan_lines: int,
    headers: dict[str, str],
    limiter: _AdaptiveRateLimiter,
    cached_ids_path: Path | None = None,
) -> list[str]:
    if cached_ids_path is not None and cached_ids_path.is_file():
        cached = json.loads(cached_ids_path.read_text(encoding="utf-8"))
        if isinstance(cached, list) and len(cached) >= max_replays:
            print(f"[stream] Loaded {len(cached)} cached replay paths from {cached_ids_path}", flush=True)
            return [str(x) for x in cached[:max_replays]]

    remote = f"high_level/{mode}/metadata.json"
    url = _kaggle_https_url(dataset, remote)
    for attempt in range(6):
        limiter.wait()
        try:
            r = requests.get(url, headers=headers, stream=True, timeout=60)
            if r.status_code == 429:
                ra = float(r.headers.get("Retry-After", 15 * (attempt + 1)))
                r.close()
                limiter.penalize(ra)
                continue
            r.raise_for_status()
            scored: list[tuple[float, str]] = []
            seen: set[str] = set()
            lines_read = 0
            for raw_line in r.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                lines_read += 1
                try:
                    obj = json.loads(raw_line)
                    rid = str(obj.get("id", "")).strip()
                    dur = float(obj.get("gameplay_duration") or obj.get("duration") or 0.0)
                    sc = float(obj.get("score") or 0.0)
                    if rid and rid not in seen and dur >= min_duration_s:
                        seen.add(rid)
                        scored.append((sc, rid))
                except json.JSONDecodeError:
                    pass
                if lines_read >= meta_scan_lines:
                    break
            r.close()
            scored.sort(key=lambda x: x[0], reverse=True)
            selected = [f"high_level/{mode}/{rid}.replay" for _, rid in scored[:max_replays]]
            print(
                f"[stream] Scanned {lines_read} rows of {remote} ({len(scored)} >= {int(min_duration_s)}s) "
                f"-> selected top {len(selected)}",
                flush=True,
            )
            return selected
        except Exception as exc:
            print(f"  [warn] metadata stream attempt {attempt + 1}: {exc}", flush=True)
            time.sleep(5.0 * (attempt + 1))
    raise RuntimeError(f"Failed to stream {remote} from Kaggle")


def _https_download_replay(
    session: requests.Session,
    dataset: str,
    remote_path: str,
    dest_dir: Path,
    limiter: _AdaptiveRateLimiter,
) -> Path | None:
    fname = Path(remote_path).name
    target = dest_dir / fname
    if target.is_file() and target.stat().st_size > 10_000:
        return target
    url = _kaggle_https_url(dataset, remote_path)
    for attempt in range(5):
        limiter.wait()
        try:
            with session.get(url, stream=True, timeout=60) as r:
                if r.status_code == 429:
                    ra = float(r.headers.get("Retry-After", 15 * (attempt + 1)))
                    limiter.penalize(ra)
                    continue
                if r.status_code in (500, 502, 503, 504):
                    time.sleep(4.0 * (attempt + 1))
                    continue
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                with target.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
            if target.is_file() and target.stat().st_size > 10_000:
                return target
        except Exception:
            time.sleep(3.0 * (attempt + 1))
    return None


def stream_download_and_extract(
    data_dir: Path,
    *,
    dataset: str,
    mode: str,
    target_replays: int,
    skip_first: int,
    batch_size: int,
    min_duration_s: float,
    rrrocket_bin: str,
    workers: int,
) -> list[StateTrajectory]:
    """Stream-download top-MMR replays via direct HTTPS Bearer token in small batches, extract & delete raw."""
    tok = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("KAGGLE_API_TOKEN environment variable is required for --stream-kaggle")
    headers = {"Authorization": f"Bearer {tok}"}
    limiter = _AdaptiveRateLimiter(min_interval_s=0.30)

    mode_dir = data_dir / mode
    raw_dir = mode_dir / "raw_stream"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Reuse existing selected_ids.json if present and big enough, otherwise stream metadata.json
    cached_ids = Path("/workspace/data/kaggle_replays") / mode / "selected_ids.json"
    all_paths = _stream_select_replay_paths(
        dataset,
        mode,
        max_replays=skip_first + target_replays,
        min_duration_s=min_duration_s,
        meta_scan_lines=max(5000, (skip_first + target_replays) * 8),
        headers=headers,
        limiter=limiter,
        cached_ids_path=cached_ids if (skip_first + target_replays <= 500) else None,
    )
    selected = all_paths[skip_first : skip_first + target_replays]
    print(f"[stream] Streaming {len(selected)} replays (offset={skip_first}) in batches of {batch_size}", flush=True)

    team_size = {"1v1": 1, "2v2": 2, "3v3": 3}[mode]
    session = requests.Session()
    session.headers.update(headers)
    trajs: list[StateTrajectory] = []

    for b_start in range(0, len(selected), batch_size):
        batch_paths = selected[b_start : b_start + batch_size]
        files: list[Path] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as dl_ex:
            futs = [dl_ex.submit(_https_download_replay, session, dataset, rp, raw_dir, limiter) for rp in batch_paths]
            for fut in concurrent.futures.as_completed(futs):
                p = fut.result()
                if p is not None:
                    files.append(p)

        if not files:
            continue
        payloads = [(str(f), rrrocket_bin, 12, team_size) for f in files]
        ok_files = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
            for path_str, raw_list, err in ex.map(_extract_worker, payloads):
                if err is None and raw_list:
                    ok_files += 1
                    for goal_out, dt, src_id, snap_bytes_list in raw_list:
                        snaps = [ArenaSnapshot.from_bytes(b) for b in snap_bytes_list]
                        trajs.append(StateTrajectory(snapshots=snaps, goal_outcome=goal_out, sample_dt=dt, source_id=src_id))
        # Immediately delete raw .replay files so disk usage stays tiny!
        for f in files:
            f.unlink(missing_ok=True)
        print(
            f"  [stream batch {b_start // batch_size + 1}] extracted {ok_files}/{len(files)} replays "
            f"-> cumulative {len(trajs)} segments (raw deleted)",
            flush=True,
        )
    return trajs


class SSLStatsNet(nn.Module):
    """Predicts SSL behavioral statistics & short-horizon world state from EntityObs."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.trunk = EntityTxTrunk(cfg)
        # Outputs: [future_max_car_z_2s, logit_air_jump_1s, future_supersonic_2s, future_ball_xyz_10f (3)]
        self.head = nn.Linear(cfg.d_model, 6)

    def forward(self, entities: torch.Tensor, entity_mask: torch.Tensor) -> torch.Tensor:
        feat = self.trunk(entities, entity_mask)
        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            return self.head(feat.float())


def mine_buckets_and_stats_dataset(
    trajectories: list[StateTrajectory],
    *,
    max_per_bucket: int = 1000,
    max_per_zone: int = 12,
    collect_stats_samples: int = 250_000,
    seed: int = 20260905,
) -> tuple[dict[str, list[ArenaSnapshot]], dict[str, Any], dict[str, torch.Tensor]]:
    """Scan all SSL trajectories once, computing forward 2s physics labels and mining 4 tactical buckets."""
    rng = random.Random(seed)
    bucket_cands: dict[str, list[tuple[float, ArenaSnapshot]]] = {
        "aerial_backboard": [],
        "wall_play": [],
        "supersonic_transition": [],
        "close_inflection": [],
        "reverse_ladder": [],
    }
    stats_ent: list[torch.Tensor] = []
    stats_em: list[torch.Tensor] = []
    stats_y: list[torch.Tensor] = []
    stats_count = 0

    total_frames = 0
    air_frames = 0
    high_air_frames = 0
    sup_frames = 0

    for traj in trajectories:
        snaps = traj.snapshots
        n = len(snaps)
        if n < 12:
            continue
        dt = float(traj.sample_dt) if traj.sample_dt > 1e-4 else 0.1
        hz = 1.0 / dt
        k_1s = max(1, int(round(1.0 * hz)))
        k_2s = max(2, int(round(2.0 * hz)))
        k_10f = max(1, int(round(0.667 * hz)))  # ~10 frames at 15Hz (tick_skip=8)
        k_rewind = max(1, int(round(1.2 * hz)))
        k_nms = max(1, int(round(2.0 * hz)))

        # Vectorized C++ EntityObs extraction for both ego=0 and ego=1 (1v1)
        ent0, em0 = batch_obs_from_snapshots(snaps, ego_idx=0)
        # Key normalized features in EntityObs-42x26:
        # slot 0 (ego): [0..2]=pos/scale (x/4096, y/5120, z/2044), [19]=isOnGround, [23]=isSupersonic
        # slot 1 (ball): [0..2]=ball_pos/scale
        # slot 2..6 (other cars): in 1v1, slot 4 is first opponent? Let's read both ego=0 and ego=1 directly!
        n_players = int(snaps[0].num_blue) + int(snaps[0].num_orange)
        ent1 = batch_obs_from_snapshots(snaps, ego_idx=1)[0] if n_players >= 2 else ent0

        c0_x = ent0[:, 0, 0].numpy() * 4096.0
        c0_y = ent0[:, 0, 1].numpy() * 5120.0
        c0_z = ent0[:, 0, 2].numpy() * 2044.0
        c0_gnd = ent0[:, 0, 19].numpy() > 0.5
        c0_spd = np.linalg.norm(ent0[:, 0, 6:9].numpy(), axis=-1) * 2300.0
        c0_sup = (ent0[:, 0, 23].numpy() > 0.5) | (c0_spd >= 2200.0)

        c1_x = ent1[:, 0, 0].numpy() * 4096.0
        c1_y = ent1[:, 0, 1].numpy() * 5120.0
        c1_z = ent1[:, 0, 2].numpy() * 2044.0
        c1_gnd = ent1[:, 0, 19].numpy() > 0.5
        c1_spd = np.linalg.norm(ent1[:, 0, 6:9].numpy(), axis=-1) * 2300.0
        c1_sup = (ent1[:, 0, 23].numpy() > 0.5) | (c1_spd >= 2200.0)

        bx = ent0[:, 1, 0].numpy() * 4096.0
        by = ent0[:, 1, 1].numpy() * 5120.0
        bz = ent0[:, 1, 2].numpy() * 2044.0
        b_xyz_norm = ent0[:, 1, 0:3].numpy()

        max_car_z = np.maximum(c0_z, c1_z)
        any_air = (~c0_gnd) | (~c1_gnd)
        any_sup = c0_sup | c1_sup
        total_frames += n
        air_frames += int(any_air.sum())
        high_air_frames += int((any_air & (max_car_z > 300.0)).sum())
        sup_frames += int(any_sup.sum())

        # Sliding-window future labels
        last_taken = {k: -9999 for k in bucket_cands}
        for t in range(0, n - k_2s):
            t_end2 = min(n, t + k_2s + 1)
            t_end1 = min(n, t + k_1s + 1)

            fut_max_cz = float(max_car_z[t:t_end2].max())
            fut_max_bz = float(bz[t:t_end2].max())
            fut_sup_frac = float(any_sup[t:t_end2].mean())

            # 1) Aerial / backboard bucket: car flies > 380 uu AND ball goes > 450 uu within next 2s
            if (
                t - last_taken["aerial_backboard"] >= k_nms
                and fut_max_cz > 380.0
                and fut_max_bz > 450.0
            ):
                spawn_t = max(0, t - k_rewind)
                score = fut_max_cz * 0.001 + fut_max_bz * 0.001 + (0.5 if traj.goal_outcome != 0 else 0.0)
                bucket_cands["aerial_backboard"].append((score, snaps[spawn_t]))
                last_taken["aerial_backboard"] = t

            # 2) Wall play bucket: car + ball near sidewall/backwall elevated
            near_wall = (abs(bx[t]) > 3100.0 or abs(by[t]) > 4100.0) and bz[t] > 260.0 and max_car_z[t] > 200.0
            if t - last_taken["wall_play"] >= k_nms and near_wall:
                spawn_t = max(0, t - k_rewind)
                score = (bz[t] + max_car_z[t]) * 0.001 + (0.4 if traj.goal_outcome != 0 else 0.0)
                bucket_cands["wall_play"].append((score, snaps[spawn_t]))
                last_taken["wall_play"] = t

            # 3) Supersonic fast transition bucket: sustained supersonic play + goal threat
            if (
                t - last_taken["supersonic_transition"] >= k_nms
                and fut_sup_frac >= 0.40
                and abs(by[t]) > 1500.0
            ):
                spawn_t = max(0, t - max(1, k_rewind // 2))
                score = fut_sup_frac + (0.5 if traj.goal_outcome != 0 else 0.0)
                bucket_cands["supersonic_transition"].append((score, snaps[spawn_t]))
                last_taken["supersonic_transition"] = t

            # 4) Close high-leverage shot/save near either goal box in goal-scoring segments
            if (
                t - last_taken["close_inflection"] >= k_nms
                and traj.goal_outcome != 0
                and (n - 1 - t) <= int(round(5.0 * hz))
                and (n - 1 - t) >= int(round(1.5 * hz))
                and abs(by[t]) > 2200.0
            ):
                spawn_t = max(0, t - max(1, k_rewind // 2))
                score = 1.0 + (abs(by[t]) / 5120.0)
                bucket_cands["close_inflection"].append((score, snaps[spawn_t]))
                last_taken["close_inflection"] = t

        # 5) Reverse-Curriculum Ladder: 0.5s .. 5.0s (in 0.5s steps) back from the final
        # decisive touch/shot before an SSL goal (contestable at every horizon!).
        if traj.goal_outcome != 0 and n >= int(round(2.0 * hz)):
            bvel = ent0[:, 1, 6:9].numpy() * 2300.0
            bdv = np.linalg.norm(np.diff(bvel, axis=0), axis=-1)
            # Find last significant ball velocity impulse (>250 uu/s) in the final 4s before goal
            search_lo = max(1, n - int(round(4.0 * hz)))
            search_hi = max(search_lo + 1, n - max(1, int(round(0.3 * hz))))
            seg_dv = bdv[search_lo - 1 : search_hi - 1]
            if len(seg_dv) > 0 and float(seg_dv.max()) > 250.0:
                # Pick last frame with strong touch impulse
                hits = np.where(seg_dv > 250.0)[0]
                anchor_t = search_lo + int(hits[-1])
            else:
                anchor_t = max(1, n - int(round(1.0 * hz)))

            # Score event by aerial/speed richness of the play leading into anchor_t
            ev_lo = max(0, anchor_t - int(round(3.0 * hz)))
            ev_score = (
                float(bz[ev_lo : anchor_t + 1].max()) * 0.001
                + float(max_car_z[ev_lo : anchor_t + 1].max()) * 0.001
                + float(any_sup[ev_lo : anchor_t + 1].mean())
            )
            for h_s in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
                sp_t = anchor_t - int(round(h_s * hz))
                if sp_t >= 0 and abs(by[sp_t]) <= 4950.0:
                    bucket_cands["reverse_ladder"].append((ev_score, snaps[sp_t]))

        # Collect SSL statistics training samples (stride 3 to keep frames decorrelated)
        if stats_count < collect_stats_samples and n > k_2s + 2:
            idx_list = list(range(0, n - k_2s, 3))
            if idx_list:
                y_rows = []
                for t in idx_list:
                    fut_cz0 = float(c0_z[t : t + k_2s + 1].max()) / 2044.0
                    fut_air_jump0 = 1.0 if (c0_gnd[t] and (~c0_gnd[t + 1 : t + k_1s + 1]).any()) else 0.0
                    fut_sup0 = float(c0_sup[t : t + k_2s + 1].mean())
                    fb = b_xyz_norm[min(n - 1, t + k_10f)]
                    y_rows.append([fut_cz0, fut_air_jump0, fut_sup0, float(fb[0]), float(fb[1]), float(fb[2])])
                idx_t = torch.tensor(idx_list, dtype=torch.long)
                stats_ent.append(ent0[idx_t].to(torch.bfloat16))
                stats_em.append(em0[idx_t])
                stats_y.append(torch.tensor(y_rows, dtype=torch.float32))
                stats_count += len(idx_list)

    # Deduplicate each bucket by spatial zone and cap at max_per_bucket, then 4-way mirror!
    banks: dict[str, list[ArenaSnapshot]] = {}
    bucket_summary: dict[str, Any] = {
        "total_trajectories": len(trajectories),
        "total_frames": total_frames,
        "ssl_any_air_pct": round(100.0 * air_frames / max(total_frames, 1), 2),
        "ssl_high_air_z300_pct": round(100.0 * high_air_frames / max(total_frames, 1), 2),
        "ssl_any_supersonic_pct": round(100.0 * sup_frames / max(total_frames, 1), 2),
        "buckets": {},
    }
    merged_unique: list[ArenaSnapshot] = []
    for bname, cands in bucket_cands.items():
        cands.sort(key=lambda x: x[0], reverse=True)
        zone_counts: dict[tuple[int, ...], int] = {}
        selected: list[ArenaSnapshot] = []
        for _, snap in cands:
            zk = _zone_key(snap)
            if zone_counts.get(zk, 0) >= max_per_zone:
                continue
            zone_counts[zk] = zone_counts.get(zk, 0) + 1
            selected.append(snap)
            if len(selected) >= max_per_bucket:
                break
        expanded = _expand_4way(selected)
        banks[bname] = expanded
        merged_unique.extend(selected)
        bucket_summary["buckets"][bname] = {
            "raw_candidates": len(cands),
            "selected_unique": len(selected),
            "expanded_4way": len(expanded),
        }

    rng.shuffle(merged_unique)
    banks["merged_tactical"] = _expand_4way(merged_unique)
    bucket_summary["merged_tactical_expanded"] = len(banks["merged_tactical"])

    stats_ds: dict[str, torch.Tensor] = {}
    if stats_ent:
        stats_ds = {
            "entities": torch.cat(stats_ent, dim=0)[:collect_stats_samples],
            "entity_mask": torch.cat(stats_em, dim=0)[:collect_stats_samples],
            "targets": torch.cat(stats_y, dim=0)[:collect_stats_samples],
        }
    return banks, bucket_summary, stats_ds


def train_ssl_stats_net(
    stats_ds: dict[str, torch.Tensor],
    out_path: Path,
    *,
    device_str: str = "cuda",
    epochs: int = 6,
    batch_size: int = 2048,
    lr: float = 5e-4,
    seed: int = 20260905,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    device = torch.device(device_str)
    is_cuda = device.type == "cuda"
    cfg = ModelConfig(
        entity_count=ENTITY_COUNT,
        entity_dim=ENTITY_DIM,
        d_model=128,
        n_heads=4,
        n_layers=2,
        ffn_dim=384,
        activation="silu",
        use_bf16=is_cuda,
    )
    model = SSLStatsNet(cfg).to(device)

    ent = stats_ds["entities"]
    em = stats_ds["entity_mask"]
    y = stats_ds["targets"]
    n = ent.shape[0]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_val = max(1024, min(20_000, n // 10))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs * math.ceil(len(tr_idx) / batch_size)), eta_min=lr * 0.1
    )

    def _loss(eb, emb, yb):
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
            pred = model(eb.float(), emb)
        l_cz = F.mse_loss(torch.sigmoid(pred[:, 0]), yb[:, 0])
        l_jmp = F.binary_cross_entropy_with_logits(pred[:, 1], yb[:, 1])
        l_sup = F.mse_loss(torch.sigmoid(pred[:, 2]), yb[:, 2])
        l_ball = F.mse_loss(pred[:, 3:6], yb[:, 3:6])
        return l_cz + 0.5 * l_jmp + l_sup + 2.0 * l_ball, (l_cz, l_jmp, l_sup, l_ball), pred

    metrics = {}
    for ep in range(1, epochs + 1):
        model.train()
        ep_p = tr_idx[torch.randperm(len(tr_idx), generator=g)]
        for s in range(0, len(tr_idx), batch_size):
            idx = ep_p[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            loss, _, _ = _loss(ent[idx].to(device), em[idx].to(device), y[idx].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        model.eval()
        cz_mae = sup_mae = ball_err = jmp_acc = 0.0
        vc = 0
        with torch.no_grad():
            for s in range(0, len(val_idx), batch_size):
                idx = val_idx[s : s + batch_size]
                yb = y[idx].to(device)
                _, _, pred = _loss(ent[idx].to(device), em[idx].to(device), yb)
                cz_mae += float((torch.sigmoid(pred[:, 0]) - yb[:, 0]).abs().mean().item()) * 2044.0
                sup_mae += float((torch.sigmoid(pred[:, 2]) - yb[:, 2]).abs().mean().item())
                jmp_acc += float((((pred[:, 1] > 0.0).float() == yb[:, 1]).float().mean().item()))
                diff = pred[:, 3:6] - yb[:, 3:6]
                diff_uu = torch.stack([diff[:, 0] * 4096.0, diff[:, 1] * 5120.0, diff[:, 2] * 2044.0], dim=-1)
                ball_err += float(diff_uu.norm(dim=-1).mean().item())
                vc += 1
        metrics = {
            "epoch": ep,
            "val_max_car_z_mae_uu": round(cz_mae / max(vc, 1), 1),
            "val_air_jump_1s_acc": round(jmp_acc / max(vc, 1), 4),
            "val_supersonic_mae": round(sup_mae / max(vc, 1), 4),
            "val_ball_10f_pos_err_uu": round(ball_err / max(vc, 1), 1),
            "samples": n,
        }
        print(
            f"  [SSLStats ep {ep}/{epochs}] car_z_mae={metrics['val_max_car_z_mae_uu']}uu "
            f"jump1s_acc={metrics['val_air_jump_1s_acc']:.3f} sup_mae={metrics['val_supersonic_mae']:.3f} "
            f"ball+10f_err={metrics['val_ball_10f_pos_err_uu']}uu",
            flush=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "cfg": cfg.__dict__, "metrics": metrics}, out_path)
    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Streaming Kaggle SSL Tactical Bucket Miner & Stats Predictor")
    p.add_argument("--trajectories-in", nargs="*", default=[], help="Existing trajectories.bin file(s)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--stream-kaggle", action="store_true", help="Stream-download additional top-MMR Kaggle replays")
    p.add_argument("--dataset", default=KAGGLE_DATASET)
    p.add_argument("--mode", default="1v1", choices=["1v1", "2v2", "3v3"])
    p.add_argument("--stream-replays", type=int, default=200)
    p.add_argument("--stream-skip-first", type=int, default=300)
    p.add_argument("--stream-batch-size", type=int, default=40)
    p.add_argument("--rrrocket-bin", default="rrrocket")
    p.add_argument("--workers", type=int, default=max(1, min(16, os.cpu_count() or 4)))
    p.add_argument("--max-per-bucket", type=int, default=1000)
    p.add_argument("--max-per-zone", type=int, default=12)
    p.add_argument("--train-stats-net", action="store_true")
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--json-out", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    trajs: list[StateTrajectory] = []
    for tp in args.trajectories_in:
        p = Path(tp)
        if p.is_file():
            loaded = load_trajectories(p)
            print(f"[load] Loaded {len(loaded)} segments from {p}", flush=True)
            trajs.extend(loaded)

    if args.stream_kaggle:
        streamed = stream_download_and_extract(
            out_dir,
            dataset=args.dataset,
            mode=args.mode,
            target_replays=args.stream_replays,
            skip_first=args.stream_skip_first,
            batch_size=args.stream_batch_size,
            min_duration_s=240.0,
            rrrocket_bin=args.rrrocket_bin,
            workers=args.workers,
        )
        if streamed:
            save_trajectories(out_dir / f"trajectories_{args.mode}_streamed.bin", streamed)
            trajs.extend(streamed)

    if not trajs:
        raise RuntimeError("No SSL trajectories loaded or streamed.")

    print(f"\n=== Mining 4 Tactical Buckets across {len(trajs)} SSL trajectory segments ===", flush=True)
    banks, summary, stats_ds = mine_buckets_and_stats_dataset(
        trajs,
        max_per_bucket=args.max_per_bucket,
        max_per_zone=args.max_per_zone,
    )
    for bname, snaps in banks.items():
        fname = "subgames_tactical_1v1.bin" if bname == "merged_tactical" else f"bucket_{bname}.bin"
        save_snapshot_bank(out_dir / fname, snaps, metadata={"bucket": bname, "summary": summary})
        print(f"  saved {fname}: {len(snaps):,} snapshots", flush=True)

    if args.train_stats_net and stats_ds:
        print(f"\n=== Training SSL Behavioral Statistics Predictor ({stats_ds['entities'].shape[0]:,} frames) ===", flush=True)
        stats_metrics = train_ssl_stats_net(stats_ds, out_dir / "ssl_stats_net.pt", device_str=args.device)
        summary["ssl_stats_net"] = stats_metrics

    summary["wall_seconds"] = round(time.perf_counter() - t0, 1)
    txt = json.dumps(summary, indent=2)
    print("\n=== TACTICAL MINER SUMMARY ===", flush=True)
    print(txt, flush=True)
    if args.json_out:
        Path(args.json_out).write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
