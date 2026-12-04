#!/usr/bin/env python3
"""Controlled Multi-Mode (1v1 / 2v2 / 3v3) Necto Distillation & Transfer Experiment.

Answers three concrete questions to guide multi-mode Agudo training:
  1) Stability: Can one EntityTx cleanly play 1v1, 2v2, and 3v3 via dynamic entity_mask?
  2) Transfer vs Interference: At matched total frames, how does Mixed (1v1+2v2+3v3) perform
     vs 1v1-Only, 2v2-Only, and 3v3-Only specialists across all 3 modes (val loss + RocketSim H2H)?
  3) Replay State Setters in SL/Distil: Does 50% SSL subgames_{1v1,2v2,3v3}.bin + 50% kickoffs
     beat 100% kickoffs across 1v1, 2v2, and 3v3?
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.config import ModelConfig
from rl.curriculum.dataset import load_snapshot_bank
from rl.eval.bots import EntityTxPolicy, NectoBot, policy_act_controls
from rl.models import (
    ACTION90_JUMP_PROBE_IDX,
    FACTORED_OFFSETS,
    ActorCriticEntityTx,
    controls_to_factored_bins,
    factored_active_axis_mask,
    greedy_factored_controls,
)
from rl.zoo import save_checkpoint_bundle
from scripts.sl_warmstart import _reconstruct_amask_probe
from sim_core import ENTITY_COUNT, ENTITY_DIM, TERMINAL_NORMAL, make_sim_group


def _collect_necto_mode_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Collect Necto self-play frames in team_size in {1, 2, 3} with optional SSL replay setter."""
    torch.set_num_threads(1)
    repo_root = Path(payload["repo_root"])
    team_size = int(payload["team_size"])
    num_arenas = int(payload["num_arenas"])
    target_frames = int(payload["target_frames"])
    seed = int(payload["seed"])
    snap_path = payload["snapshot_bank"]
    kickoff_weight = float(payload["kickoff_weight"])
    subgame_seconds = float(payload["subgame_seconds"])
    out_shard = Path(payload["out_shard"])

    t0 = time.perf_counter()
    necto = NectoBot(repo_root / "third_party_bots" / "necto" / "necto-model.pt", device="cpu")

    grp, buf = make_sim_group(
        num_arenas=num_arenas,
        team_size=team_size,
        base_seed=seed,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        no_touch_seconds=10.0,
        max_episode_seconds=subgame_seconds if snap_path else 120.0,
        collision_meshes_dir=repo_root / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    if snap_path and Path(snap_path).is_file():
        snaps, _ = load_snapshot_bank(snap_path)
        grp.push_snapshots(snaps)
        grp.set_setter_weights([kickoff_weight, 0.0, 1.0 - kickoff_weight])
    grp.reset_all()

    p_per_arena = 2 * team_size
    total_players = num_arenas * p_per_arena
    n_steps = max(1, math.ceil(target_frames / total_players))
    total = n_steps * total_players

    ent_out = torch.empty((total, ENTITY_COUNT, ENTITY_DIM), dtype=torch.bfloat16)
    emask_out = torch.empty((total, ENTITY_COUNT), dtype=torch.uint8)
    allow_jump_out = torch.empty((total,), dtype=torch.uint8)
    bins_out = torch.empty((total, 8), dtype=torch.uint8)

    cursor = 0
    jump_cnt = 0
    air_cnt = 0
    arena_ids = list(range(num_arenas))

    for _ in range(n_steps):
        states = [grp.get_arena_state(a) for a in arena_ids]
        batch_states: list[dict[str, Any]] = []
        batch_local_p: list[int] = []
        for st in states:
            for lp in range(p_per_arena):
                batch_states.append(st)
                batch_local_p.append(lp)

        _, ctrls = necto.act_batch_controls(
            batch_states, batch_local_p, buf.action_mask, need_action90=False
        )
        c_t = torch.from_numpy(ctrls)
        b_t = controls_to_factored_bins(c_t).to(torch.uint8)

        end = cursor + total_players
        ent_out[cursor:end] = buf.entities.to(torch.bfloat16)
        emask_out[cursor:end] = buf.entity_mask
        allow_jump_out[cursor:end] = buf.action_mask[:, ACTION90_JUMP_PROBE_IDX]
        bins_out[cursor:end] = b_t
        jump_cnt += int((b_t[:, 5] == 1).sum().item())
        air_cnt += int((buf.entities[:, 0, 19] < 0.5).sum().item())
        cursor = end

        buf.controls.copy_(c_t)
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()

    out_shard.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "entities": ent_out[:cursor],
            "entity_mask": emask_out[:cursor],
            "allow_jump": allow_jump_out[:cursor],
            "bins": bins_out[:cursor],
            "team_size": team_size,
        },
        out_shard,
    )
    dt = time.perf_counter() - t0
    return {
        "shard": str(out_shard),
        "team_size": team_size,
        "frames": cursor,
        "wall_s": round(dt, 2),
        "fps": round(cursor / max(dt, 1e-6), 1),
        "jump_rate": round(jump_cnt / max(cursor, 1), 4),
        "air_rate": round(air_cnt / max(cursor, 1), 4),
    }


def _load_shards(paths: list[Path], max_frames: int | None = None, seed: int = 42) -> tuple[torch.Tensor, ...]:
    es, ems, ajs, bs = [], [], [], []
    for p in paths:
        d = torch.load(p, map_location="cpu", weights_only=True)
        es.append(d["entities"])
        ems.append(d["entity_mask"])
        ajs.append(d["allow_jump"])
        bs.append(d["bins"])
    e = torch.cat(es, 0)
    em = torch.cat(ems, 0)
    aj = torch.cat(ajs, 0)
    b = torch.cat(bs, 0)
    if max_frames is not None and e.shape[0] > max_frames:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(e.shape[0], generator=g)[:max_frames]
        e, em, aj, b = e[idx], em[idx], aj[idx], b[idx]
    return e, em, aj, b


def _eval_on_dataset(
    model: ActorCriticEntityTx,
    ent: torch.Tensor,
    em: torch.Tensor,
    aj: torch.Tensor,
    bins: torch.Tensor,
    device: torch.device,
    batch_size: int = 4096,
) -> dict[str, Any]:
    model.eval()
    is_cuda = device.type == "cuda"
    n = ent.shape[0]
    loss_sum = 0.0
    accs = np.zeros(8, dtype=np.float64)
    cnt = 0
    with torch.no_grad():
        for s in range(0, n, batch_size):
            eb = ent[s : s + batch_size].to(device, non_blocking=is_cuda).float()
            emb = em[s : s + batch_size].to(device, non_blocking=is_cuda)
            ajb = aj[s : s + batch_size].to(device, non_blocking=is_cuda)
            bb = bins[s : s + batch_size].to(device, non_blocking=is_cuda)
            amb = _reconstruct_amask_probe(ajb)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
                logits = model.actor_logits(eb, emb, amb)
            act_m = factored_active_axis_mask(eb, amb)
            loss = torch.zeros((), dtype=torch.float32, device=device)
            for k in range(8):
                lo, hi = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
                sub = logits[:, lo:hi]
                tgt = bb[:, k].long()
                ce = F.cross_entropy(sub, tgt, reduction="none")
                w = act_m[:, k]
                denom = w.sum().clamp_min(1.0)
                loss = loss + (ce * w).sum() / denom
                accs[k] += float((((sub.argmax(-1) == tgt).float() * w).sum() / denom).item())
            loss_sum += float(loss.item())
            cnt += 1
    accs /= max(cnt, 1)
    return {
        "val_loss": round(loss_sum / max(cnt, 1), 4),
        "mean_acc": round(float(accs.mean()), 4),
        "jump_acc": round(float(accs[5]), 4),
        "boost_acc": round(float(accs[6]), 4),
    }


def train_variant(
    name: str,
    train_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    val_sets: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    out_bundle: Path,
    *,
    model_cfg: ModelConfig,
    epochs: int = 5,
    batch_size: int = 4096,
    lr: float = 8e-4,
    device_str: str = "cuda",
    seed: int = 20260906,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    device = torch.device(device_str)
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")

    model = ActorCriticEntityTx(model_cfg).to(device)
    for p in model.critic_trunk.parameters():
        p.requires_grad_(False)
    for p in model.critic_head.parameters():
        p.requires_grad_(False)
    actor_params = list(model.actor_trunk.parameters()) + list(model.actor_head.parameters())

    ent, em, aj, bins = train_data
    n_train = ent.shape[0]
    g_cpu = torch.Generator().manual_seed(seed)

    opt_kw: dict[str, Any] = {"lr": lr, "weight_decay": 1e-4}
    if is_cuda:
        opt_kw["fused"] = True
    opt = torch.optim.AdamW(actor_params, **opt_kw)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs * math.ceil(n_train / batch_size)), eta_min=lr * 0.05
    )

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=g_cpu)
        tr_sum = 0.0
        nb = 0
        for s in range(0, n_train, batch_size):
            idx = perm[s : s + batch_size]
            eb = ent[idx].to(device, non_blocking=is_cuda).float()
            emb = em[idx].to(device, non_blocking=is_cuda)
            ajb = aj[idx].to(device, non_blocking=is_cuda)
            bb = bins[idx].to(device, non_blocking=is_cuda)
            amb = _reconstruct_amask_probe(ajb)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
                logits = model.actor_logits(eb, emb, amb)
            act_m = factored_active_axis_mask(eb, amb)
            loss = torch.zeros((), dtype=torch.float32, device=device)
            for k in range(8):
                lo, hi = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
                ce = F.cross_entropy(logits[:, lo:hi], bb[:, k].long(), reduction="none")
                w = act_m[:, k]
                loss = loss + (ce * w).sum() / w.sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            opt.step()
            sched.step()
            tr_sum += float(loss.item())
            nb += 1

    val_res = {m_key: _eval_on_dataset(model, *v_tup, device, batch_size) for m_key, v_tup in val_sets.items()}
    for p in model.parameters():
        p.requires_grad_(True)
    meta = save_checkpoint_bundle(out_bundle, model, step=0, iteration=0, run_name=name)
    print(
        f"  [{name}] frames={n_train:,} wall={time.perf_counter()-t0:.1f}s | "
        + " | ".join(f"{k}:{v['val_loss']:.3f}" for k, v in val_res.items()),
        flush=True,
    )
    return {
        "name": name,
        "bundle": str(out_bundle),
        "policy_hash": meta.policy_hash[:12],
        "train_frames": n_train,
        "val_by_mode": val_res,
    }


def run_match_nv(
    blue_spec: str,
    orange_spec: str,
    *,
    team_size: int,
    seed: int,
    regulation_seconds: float,
    device: str,
    repo_root: Path,
) -> dict[str, int]:
    """Run one deterministic NvN (1v1/2v2/3v3) regulation match."""
    def _mk(spec: str):
        if spec == "necto":
            return NectoBot(repo_root / "third_party_bots" / "necto" / "necto-model.pt", device="cpu")
        return EntityTxPolicy(spec, device=device, deterministic=True)

    b_pols = [_mk(blue_spec) for _ in range(team_size)]
    o_pols = [_mk(orange_spec) for _ in range(team_size)]

    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=team_size,
        base_seed=seed,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        no_touch_seconds=0.0,
        max_episode_seconds=0.0,
        collision_meshes_dir=repo_root / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    grp.reset_all()
    for bp in b_pols:
        bp.reset()
    for op in o_pols:
        op.reset()
    total_steps = max(1, int(round(regulation_seconds * 15.0)))
    bg = og = 0
    for _ in range(total_steps):
        st = grp.get_arena_state(0)
        for p in range(team_size):
            c = policy_act_controls(b_pols[p], st, p, buf.entities[p], buf.entity_mask[p], buf.action_mask[p])
            buf.controls[p].copy_(torch.from_numpy(c))
        for p in range(team_size, 2 * team_size):
            c = policy_act_controls(o_pols[p - team_size], st, p, buf.entities[p], buf.entity_mask[p], buf.action_mask[p])
            buf.controls[p].copy_(torch.from_numpy(c))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()
        if int(buf.terminals[0].item()) == TERMINAL_NORMAL:
            r0 = float(buf.rewards[0, 0].item())
            if r0 > 0:
                bg += 1
            elif r0 < 0:
                og += 1
            for bp in b_pols:
                bp.reset()
            for op in o_pols:
                op.reset()
    return {"blue_goals": bg, "orange_goals": og}


def _h2h_worker(payload: dict[str, Any]) -> list[dict[str, Any]]:
    torch.set_num_threads(1)
    out = []
    for seed, side in payload["jobs"]:
        if side == 0:
            r = run_match_nv(
                payload["a"], payload["b"],
                team_size=payload["team_size"], seed=seed,
                regulation_seconds=payload["regulation_seconds"],
                device=payload["device"], repo_root=Path(payload["repo_root"]),
            )
            ag, bg = r["blue_goals"], r["orange_goals"]
        else:
            r = run_match_nv(
                payload["b"], payload["a"],
                team_size=payload["team_size"], seed=seed,
                regulation_seconds=payload["regulation_seconds"],
                device=payload["device"], repo_root=Path(payload["repo_root"]),
            )
            ag, bg = r["orange_goals"], r["blue_goals"]
        out.append({"ag": ag, "bg": bg, "score": 0.5 if ag == bg else float(ag > bg)})
    return out


def eval_h2h_nv(
    a_spec: str,
    b_spec: str,
    *,
    team_size: int,
    seed_pairs: int = 8,
    regulation_seconds: float = 180.0,
    workers: int = 6,
    device: str = "cuda",
) -> dict[str, Any]:
    jobs = [(20260906 + i * 97, side) for i in range(seed_pairs) for side in (0, 1)]
    buckets: list[list[tuple[int, int]]] = [[] for _ in range(max(1, min(workers, len(jobs))))]
    for idx, j in enumerate(jobs):
        buckets[idx % len(buckets)].append(j)
    payloads = [
        {
            "a": a_spec, "b": b_spec, "team_size": team_size,
            "regulation_seconds": regulation_seconds, "device": device,
            "repo_root": str(REPO_ROOT), "jobs": b,
        }
        for b in buckets if b
    ]
    ctx = multiprocessing.get_context("spawn")
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(payloads), mp_context=ctx) as ex:
        for part in ex.map(_h2h_worker, payloads):
            rows.extend(part)
    n = len(rows)
    pts = sum(r["score"] for r in rows)
    wr = pts / max(n, 1)
    p_c = min(max(wr, 1e-4), 1.0 - 1e-4)
    se = math.sqrt(p_c * (1.0 - p_c) / max(n, 1))
    return {
        "mode": f"{team_size}v{team_size}",
        "games": n,
        "a_points": pts,
        "a_winrate": round(wr, 4),
        "se": round(se, 4),
        "a_goals": sum(r["ag"] for r in rows),
        "b_goals": sum(r["bg"] for r in rows),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Controlled Multi-Mode (1v1/2v2/3v3) Necto Distillation Experiment")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--work-dir", default="/tmp/multimode_necto_shards")
    p.add_argument("--subgames-dir", default="/workspace/data/kaggle_replays")
    p.add_argument("--frames-per-mode", type=int, default=1_200_000, help="Matched total training frames per model")
    p.add_argument("--val-frames-per-mode", type=int, default=60_000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--arenas-per-worker", type=int, default=8)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--ffn-dim", type=int, default=384)
    p.add_argument("--eval-pairs", type=int, default=8, help="8 pairs = 16 side-swapped games per matchup")
    p.add_argument("--regulation-seconds", type=float, default=180.0)
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--smoke", action="store_true", help="Fast tiny local smoke test")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    sub_dir = Path(args.subgames_dir)

    if args.smoke:
        args.frames_per_mode = 1200
        args.val_frames_per_mode = 300
        args.workers = 2
        args.arenas_per_worker = 2
        args.epochs = 1
        args.batch_size = 256
        args.eval_pairs = 1
        args.regulation_seconds = 3.0

    ctx = multiprocessing.get_context("spawn")

    # 1) Collect per-mode Necto datasets WITH SSL replay setters (50% ko + 50% subgames_{mode}.bin)
    #    PLUS kickoff-only datasets to test replay-setter merit!
    mode_shards: dict[str, list[Path]] = {}
    ko_shards: dict[str, list[Path]] = {}
    col_logs: dict[str, list[dict]] = {}

    for ts in (1, 2, 3):
        mkey = f"{ts}v{ts}"
        snap_file = sub_dir / f"subgames_{mkey}.bin"
        snap_arg = str(snap_file) if snap_file.is_file() else None
        total_needed = args.frames_per_mode + args.val_frames_per_mode
        per_w = max(256, math.ceil(total_needed / args.workers))
        print(f"\n=== Collecting {mkey} Necto data (~{per_w * args.workers:,}f, snap={snap_arg}) ===", flush=True)
        payloads = [
            {
                "repo_root": str(REPO_ROOT),
                "team_size": ts,
                "num_arenas": args.arenas_per_worker,
                "target_frames": per_w,
                "seed": 20260906 + ts * 1000 + w * 31,
                "snapshot_bank": snap_arg,
                "kickoff_weight": 0.50,
                "subgame_seconds": 12.0,
                "out_shard": str(work_dir / f"necto_{mkey}_setter_w{w:02d}.pt"),
            }
            for w in range(args.workers)
        ]
        shards, logs = [], []
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(payloads), mp_context=ctx) as ex:
            for st in ex.map(_collect_necto_mode_worker, payloads):
                shards.append(Path(st["shard"]))
                logs.append(st)
        mode_shards[mkey] = shards
        col_logs[f"{mkey}_setter"] = logs
        print(f"  {mkey}_setter: {sum(x['frames'] for x in logs):,}f @ {sum(x['fps'] for x in logs):,.0f} total fps", flush=True)

        # Kickoff-only slice (1/3 of frames_per_mode per mode -> 1.2M total for mixed_ko_only)
        ko_needed = max(256, math.ceil(args.frames_per_mode / 3.0))
        ko_per_w = max(256, math.ceil(ko_needed / args.workers))
        ko_payloads = [
            {
                "repo_root": str(REPO_ROOT),
                "team_size": ts,
                "num_arenas": args.arenas_per_worker,
                "target_frames": ko_per_w,
                "seed": 999900 + ts * 1000 + w * 31,
                "snapshot_bank": None,
                "kickoff_weight": 1.0,
                "subgame_seconds": 120.0,
                "out_shard": str(work_dir / f"necto_{mkey}_ko_w{w:02d}.pt"),
            }
            for w in range(args.workers)
        ]
        k_shards, k_logs = [], []
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(ko_payloads), mp_context=ctx) as ex:
            for st in ex.map(_collect_necto_mode_worker, ko_payloads):
                k_shards.append(Path(st["shard"]))
                k_logs.append(st)
        ko_shards[mkey] = k_shards
        col_logs[f"{mkey}_ko_only"] = k_logs

    # 2) Split clean held-out validation sets per mode (strictly disjoint from training!)
    # Save compact train-slice indices so we never duplicate 13GB+ tensors simultaneously in 31GB RAM.
    import gc

    val_sets: dict[str, tuple[torch.Tensor, ...]] = {}
    train_indices: dict[str, torch.Tensor] = {}
    for mkey in ("1v1", "2v2", "3v3"):
        e, em, aj, b = _load_shards(mode_shards[mkey])
        g = torch.Generator().manual_seed(777)
        perm = torch.randperm(e.shape[0], generator=g)
        nv = min(args.val_frames_per_mode, max(64, e.shape[0] // 10))
        vi = perm[:nv]
        ti = perm[nv : nv + args.frames_per_mode]
        val_sets[mkey] = (e[vi].clone(), em[vi].clone(), aj[vi].clone(), b[vi].clone())
        train_indices[mkey] = ti
        del e, em, aj, b
        gc.collect()

    def _load_mode_train(mkey: str, limit: int | None = None) -> tuple[torch.Tensor, ...]:
        e, em, aj, b = _load_shards(mode_shards[mkey])
        ti = train_indices[mkey][:limit] if limit is not None else train_indices[mkey]
        out = (e[ti].clone(), em[ti].clone(), aj[ti].clone(), b[ti].clone())
        del e, em, aj, b
        gc.collect()
        return out

    # 3) Train all 6 variants lazily (peak RAM <= ~14 GB even at 2M frames/mode!)
    m_cfg = ModelConfig(
        entity_count=ENTITY_COUNT,
        entity_dim=ENTITY_DIM,
        num_actions=90,
        action_space="factored8",
        d_model=args.d_model,
        n_heads=4,
        n_layers=args.n_layers,
        ffn_dim=args.ffn_dim,
        activation="silu",
        use_bf16=(args.device == "cuda"),
    )
    print("\n=== Training 6 Controlled Multi-Mode Variants (RAM-lean) ===", flush=True)
    third = args.frames_per_mode // 3
    train_results: dict[str, dict] = {}
    bundles: dict[str, str] = {}

    def _run_one(vname: str, vdata: tuple[torch.Tensor, ...]) -> None:
        bdir = out_dir / "bundles" / vname
        res = train_variant(
            vname, vdata, val_sets, bdir,
            model_cfg=m_cfg, epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, device_str=args.device,
        )
        train_results[vname] = res
        bundles[vname] = str(bdir)

    for mkey in ("1v1", "2v2", "3v3"):
        vd = _load_mode_train(mkey)
        _run_one(f"necto_{mkey}_only", vd)
        del vd
        gc.collect()

    # Matched-budget mixed (1/3 each mode = frames_per_mode total) with SSL replay setters
    parts = [_load_mode_train(m, limit=third) for m in ("1v1", "2v2", "3v3")]
    vd_mix = tuple(torch.cat([p[i] for p in parts], dim=0) for i in range(4))
    del parts
    gc.collect()
    _run_one("necto_mixed_123", vd_mix)
    del vd_mix
    gc.collect()

    # Matched-budget mixed (1/3 each mode = frames_per_mode total) kickoff-only (no replay setters)
    ko_parts = [_load_shards(ko_shards[m], max_frames=third, seed=888) for m in ("1v1", "2v2", "3v3")]
    vd_ko = tuple(torch.cat([p[i] for p in ko_parts], dim=0) for i in range(4))
    del ko_parts
    gc.collect()
    _run_one("necto_mixed_ko_only", vd_ko)
    del vd_ko
    gc.collect()

    # Full-union mixed (3x total frames = frames_per_mode per mode) — pure cross-mode transfer test
    full_parts = [_load_mode_train(m) for m in ("1v1", "2v2", "3v3")]
    vd_3x = tuple(torch.cat([p[i] for p in full_parts], dim=0) for i in range(4))
    del full_parts
    gc.collect()
    _run_one("necto_mixed_3x", vd_3x)
    del vd_3x
    gc.collect()

    # 4) RocketSim NvN Match Evaluation Matrix (1v1, 2v2, 3v3)!
    print("\n=== Running 1v1 / 2v2 / 3v3 RocketSim Match Matrix ===", flush=True)
    match_results: dict[str, Any] = {}
    matchups = [
        # Mixed (matched 1.2M) vs Specialist in each mode
        ("mixed_vs_1v1_only_in_1v1", bundles["necto_mixed_123"], bundles["necto_1v1_only"], 1),
        ("mixed_vs_2v2_only_in_2v2", bundles["necto_mixed_123"], bundles["necto_2v2_only"], 2),
        ("mixed_vs_3v3_only_in_3v3", bundles["necto_mixed_123"], bundles["necto_3v3_only"], 3),
        # Mixed (full 3.6M = 1.2M per mode) vs Specialist (1.2M) — pure positive-transfer check!
        ("mixed3x_vs_1v1_only_in_1v1", bundles["necto_mixed_3x"], bundles["necto_1v1_only"], 1),
        ("mixed3x_vs_2v2_only_in_2v2", bundles["necto_mixed_3x"], bundles["necto_2v2_only"], 2),
        ("mixed3x_vs_3v3_only_in_3v3", bundles["necto_mixed_3x"], bundles["necto_3v3_only"], 3),
        # Cross-mode generalization: 1v1-only vs Mixed in 2v2 & 3v3
        ("mixed_vs_1v1_only_in_2v2", bundles["necto_mixed_123"], bundles["necto_1v1_only"], 2),
        ("mixed_vs_1v1_only_in_3v3", bundles["necto_mixed_123"], bundles["necto_1v1_only"], 3),
        # Replay setter ablation: Mixed(SSL setters) vs Mixed(kickoffs only) across all 3 modes
        ("setter_vs_ko_in_1v1", bundles["necto_mixed_123"], bundles["necto_mixed_ko_only"], 1),
        ("setter_vs_ko_in_2v2", bundles["necto_mixed_123"], bundles["necto_mixed_ko_only"], 2),
        ("setter_vs_ko_in_3v3", bundles["necto_mixed_123"], bundles["necto_mixed_ko_only"], 3),
        # Ground-truth vs Real Necto in all 3 modes (Mixed & Specialist)
        ("mixed_vs_real_necto_1v1", bundles["necto_mixed_123"], "necto", 1),
        ("spec1v1_vs_real_necto_1v1", bundles["necto_1v1_only"], "necto", 1),
        ("mixed_vs_real_necto_2v2", bundles["necto_mixed_123"], "necto", 2),
        ("spec2v2_vs_real_necto_2v2", bundles["necto_2v2_only"], "necto", 2),
        ("mixed_vs_real_necto_3v3", bundles["necto_mixed_123"], "necto", 3),
        ("spec3v3_vs_real_necto_3v3", bundles["necto_3v3_only"], "necto", 3),
    ]
    for label, a_s, b_s, ts in matchups:
        r = eval_h2h_nv(
            a_s, b_s, team_size=ts,
            seed_pairs=args.eval_pairs,
            regulation_seconds=args.regulation_seconds,
            workers=args.workers,
            device=args.device,
        )
        match_results[label] = r
        print(
            f"  {label:28s} ({r['mode']}): wr={r['a_winrate']*100:5.1f}% ± {r['se']*100:4.1f}% "
            f"({r['a_points']:.1f}-{r['games']-r['a_points']:.1f}, goals {r['a_goals']}-{r['b_goals']})",
            flush=True,
        )

    summary = {
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "config": {
            "frames_per_mode": args.frames_per_mode,
            "d_model": args.d_model, "n_layers": args.n_layers, "ffn_dim": args.ffn_dim,
            "eval_pairs": args.eval_pairs, "regulation_seconds": args.regulation_seconds,
        },
        "collection": col_logs,
        "training": train_results,
        "matches": match_results,
    }
    out_json = out_dir / "multimode_necto_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nMULTI-MODE NECTO EXPERIMENT COMPLETE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
