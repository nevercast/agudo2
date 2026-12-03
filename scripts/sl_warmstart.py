#!/usr/bin/env python3
"""Multi-Teacher Supervised Learning (BC) Warm-Start for Gen-2 Factored EntityTx.

Collects balanced trajectories across diverse teachers (Element, Necto, Nexto, London,
and optional Agudo checkpoint) on mixed kickoffs + SSL subgames, then trains ONLY
`actor_trunk + actor_head` via active-axis cross-entropy (critic left untouched for
on-policy RL warmup).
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
from rl.eval.bots import (
    ACTION_TABLE_90,
    ElementBot,
    EntityTxPolicy,
    LondonBot,
    NectoBot,
    NextoBot,
)
from rl.models import (
    ACTION90_JUMP_PROBE_IDX,
    FACTORED_OFFSETS,
    ActorCriticEntityTx,
    controls_to_factored_bins,
    factored_active_axis_mask,
)
from rl.zoo import save_checkpoint_bundle
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, make_sim_group


def _build_teacher(spec: str, repo_root: Path, device: str) -> Any:
    low = spec.strip().lower()
    tp = repo_root / "third_party_bots"
    if low == "element":
        return ElementBot(tp / "element" / "model.p", device=device)
    if low == "necto":
        return NectoBot(tp / "necto" / "necto-model.pt", device="cpu")
    if low == "nexto":
        return NextoBot(tp / "nexto" / "nexto-model.pt", device="cpu")
    if low == "london":
        return LondonBot(tp / "redd", device=device)
    return EntityTxPolicy(spec, device=device, deterministic=True)


@torch.no_grad()
def _teacher_batch_controls(
    teacher: Any,
    sim_group: Any,
    buf: Any,
    arena_indices: list[int],
    side_idx: int,
) -> np.ndarray:
    """Return [len(arena_indices), 8] float32 RocketSim controls for one side across arenas."""
    flat_ps = [a * 2 + side_idx for a in arena_indices]
    if isinstance(teacher, EntityTxPolicy):
        e = buf.entities[flat_ps].to(teacher.device)
        em = buf.entity_mask[flat_ps].to(teacher.device)
        am = buf.action_mask[flat_ps].to(teacher.device)
        logits = teacher.model.actor_logits(e, em, am)
        if teacher.is_factored:
            from rl.models import greedy_factored_controls

            _, ctrls = greedy_factored_controls(logits)
            return ctrls.cpu().numpy().astype(np.float32, copy=False)
        idxs = logits.argmax(dim=-1).cpu().numpy()
        return ACTION_TABLE_90[idxs].copy()

    states = [sim_group.get_arena_state(a) for a in arena_indices]
    local_ps = [side_idx] * len(arena_indices)
    amasks = buf.action_mask[flat_ps]
    _, ctrls = teacher.act_batch_controls(states, local_ps, amasks)
    return ctrls


def _collect_matchup_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Collect `target_frames` player-steps from one (blue_teacher vs orange_teacher) matchup."""
    torch.set_num_threads(1)
    repo_root = Path(payload["repo_root"])
    device = str(payload["collect_device"])
    blue_spec = str(payload["blue_spec"])
    orange_spec = str(payload["orange_spec"])
    target_frames = int(payload["target_frames"])
    num_arenas = int(payload["num_arenas"])
    seed = int(payload["seed"])
    snap_path = payload["snapshot_bank"]
    kickoff_weight = float(payload["kickoff_weight"])
    subgame_seconds = float(payload["subgame_seconds"])
    out_shard = Path(payload["out_shard"])

    t0 = time.perf_counter()
    blue_t = _build_teacher(blue_spec, repo_root, device)
    orange_t = _build_teacher(orange_spec, repo_root, device)

    grp, buf = make_sim_group(
        num_arenas=num_arenas,
        team_size=1,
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

    players = num_arenas * 2
    n_steps = max(1, math.ceil(target_frames / players))
    total = n_steps * players

    # Store compact bf16 entities + uint8 masks + uint8 factored bins [N, 8]
    ent_out = torch.empty((total, ENTITY_COUNT, ENTITY_DIM), dtype=torch.bfloat16)
    emask_out = torch.empty((total, ENTITY_COUNT), dtype=torch.uint8)
    # Only need allow_jump bit (1 byte) instead of 90-byte mask! Store [total] uint8 allow_jump.
    allow_jump_out = torch.empty((total,), dtype=torch.uint8)
    bins_out = torch.empty((total, 8), dtype=torch.uint8)

    arena_ids = list(range(num_arenas))
    blue_ps = [a * 2 for a in arena_ids]
    orange_ps = [a * 2 + 1 for a in arena_ids]

    cursor = 0
    for _ in range(n_steps):
        c_blue = _teacher_batch_controls(blue_t, grp, buf, arena_ids, 0)
        c_orange = _teacher_batch_controls(orange_t, grp, buf, arena_ids, 1)
        buf.controls[blue_ps] = torch.from_numpy(c_blue)
        buf.controls[orange_ps] = torch.from_numpy(c_orange)

        # Record (s_t, teacher_action_t)
        sl = slice(cursor, cursor + players)
        ent_out[sl] = buf.entities.to(torch.bfloat16)
        emask_out[sl] = buf.entity_mask
        allow_jump_out[sl] = buf.action_mask[:, ACTION90_JUMP_PROBE_IDX]
        bins_out[sl] = controls_to_factored_bins(buf.controls).to(torch.uint8)
        cursor += players

        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()

    out_shard.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "entities": ent_out[:target_frames],
            "entity_mask": emask_out[:target_frames],
            "allow_jump": allow_jump_out[:target_frames],
            "bins": bins_out[:target_frames],
        },
        out_shard,
    )
    dt = time.perf_counter() - t0
    jump_rate = float((bins_out[:target_frames, 5] == 1).float().mean().item())
    air_rate = float((ent_out[:target_frames, 0, 19].float() < 0.5).float().mean().item())
    return {
        "matchup": f"{Path(blue_spec).name}_vs_{Path(orange_spec).name}",
        "frames": target_frames,
        "wall_s": dt,
        "fps": target_frames / max(dt, 1e-6),
        "jump_rate": jump_rate,
        "air_rate": air_rate,
        "shard": str(out_shard),
    }


def _reconstruct_amask_probe(allow_jump: torch.Tensor) -> torch.Tensor:
    """Create minimal [B, 90] uint8 mask with bit 32 populated for FactoredActionHead."""
    am = torch.zeros((allow_jump.shape[0], NUM_ACTIONS), dtype=torch.uint8, device=allow_jump.device)
    am[:, ACTION90_JUMP_PROBE_IDX] = allow_jump
    return am


def train_sl_warmstart(
    shard_paths: list[Path],
    out_bundle_dir: Path,
    *,
    run_name: str = "agudo2-gen2-sl",
    epochs: int = 3,
    batch_size: int = 4096,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    device_str: str = "cuda",
    model_cfg: ModelConfig | None = None,
    seed: int = 20260905,
) -> dict[str, Any]:
    """Train ONLY actor_trunk + factored actor_head via active-axis cross-entropy."""
    torch.manual_seed(seed)
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.set_float32_matmul_precision("high")

    m_cfg = model_cfg or ModelConfig(
        entity_count=ENTITY_COUNT,
        entity_dim=ENTITY_DIM,
        num_actions=NUM_ACTIONS,
        action_space="factored8",
        d_model=256,
        n_heads=4,
        n_layers=3,
        ffn_dim=768,
        activation="silu",
        use_bf16=is_cuda,
    )
    model = ActorCriticEntityTx(m_cfg).to(device)
    # Train ONLY actor parameters; critic stays fresh for on-policy RL warmup!
    for p in model.critic_trunk.parameters():
        p.requires_grad_(False)
    for p in model.critic_head.parameters():
        p.requires_grad_(False)
    actor_params = list(model.actor_trunk.parameters()) + list(model.actor_head.parameters())

    # Load all shards into CPU RAM
    ents_l, em_l, aj_l, bins_l = [], [], [], []
    for sp in shard_paths:
        d = torch.load(sp, map_location="cpu", weights_only=True)
        ents_l.append(d["entities"])
        em_l.append(d["entity_mask"])
        aj_l.append(d["allow_jump"])
        bins_l.append(d["bins"])
    all_ent = torch.cat(ents_l, dim=0)
    all_em = torch.cat(em_l, dim=0)
    all_aj = torch.cat(aj_l, dim=0)
    all_bins = torch.cat(bins_l, dim=0)
    n_total = all_ent.shape[0]

    # Deterministic 98% / 2% train/val split
    g_cpu = torch.Generator().manual_seed(seed)
    perm_all = torch.randperm(n_total, generator=g_cpu)
    n_val = max(min(50_000, n_total // 20), min(1024, n_total // 5))
    val_idx = perm_all[:n_val]
    tr_idx = perm_all[n_val:]
    n_train = tr_idx.shape[0]

    opt_kwargs: dict[str, Any] = {"lr": lr, "weight_decay": weight_decay}
    if is_cuda:
        opt_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(actor_params, **opt_kwargs)
    steps_per_epoch = max(1, math.ceil(n_train / batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * steps_per_epoch), eta_min=lr * 0.1
    )

    def _batch_loss(
        ent_b: torch.Tensor,
        em_b: torch.Tensor,
        aj_b: torch.Tensor,
        bins_b: torch.Tensor,
    ) -> tuple[torch.Tensor, list[float], float, float]:
        am_b = _reconstruct_amask_probe(aj_b)
        ent_f32 = ent_b.float()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
            logits = model.actor_logits(ent_f32, em_b, am_b)
        act_m = factored_active_axis_mask(ent_f32, am_b)
        loss = torch.zeros((), dtype=torch.float32, device=device)
        accs: list[float] = []
        for k in range(8):
            s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
            sub = logits[:, s:e]
            tgt = bins_b[:, k].long()
            ce = F.cross_entropy(sub, tgt, reduction="none")
            w = act_m[:, k]
            denom = w.sum().clamp_min(1.0)
            loss = loss + (ce * w).sum() / denom
            with torch.no_grad():
                correct = ((sub.argmax(dim=-1) == tgt).float() * w).sum() / denom
                accs.append(float(correct.item()))
        with torch.no_grad():
            p_jump = F.softmax(logits[:, 23:25], dim=-1)[:, 1]
            jump_w = act_m[:, 5]
            pred_j = float((p_jump * jump_w).sum().item() / max(float(jump_w.sum().item()), 1.0))
            true_j = float(((bins_b[:, 5] == 1).float() * jump_w).sum().item() / max(float(jump_w.sum().item()), 1.0))
        return loss, accs, pred_j, true_j

    t0 = time.perf_counter()
    epoch_logs: list[dict[str, Any]] = []
    for ep in range(1, epochs + 1):
        model.train()
        ep_perm = tr_idx[torch.randperm(n_train, generator=g_cpu)]
        tr_loss_sum = 0.0
        n_batches = 0
        for start in range(0, n_train, batch_size):
            idx = ep_perm[start : start + batch_size]
            eb = all_ent[idx].to(device, non_blocking=is_cuda)
            emb = all_em[idx].to(device, non_blocking=is_cuda)
            ajb = all_aj[idx].to(device, non_blocking=is_cuda)
            bb = all_bins[idx].to(device, non_blocking=is_cuda)

            optimizer.zero_grad(set_to_none=True)
            loss, _, _, _ = _batch_loss(eb, emb, ajb, bb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            optimizer.step()
            scheduler.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1

        # Validation pass
        model.eval()
        val_loss_sum = 0.0
        val_accs = np.zeros(8, dtype=np.float64)
        val_pj = 0.0
        val_tj = 0.0
        v_cnt = 0
        with torch.no_grad():
            for start in range(0, n_val, batch_size):
                idx = val_idx[start : start + batch_size]
                eb = all_ent[idx].to(device, non_blocking=is_cuda)
                emb = all_em[idx].to(device, non_blocking=is_cuda)
                ajb = all_aj[idx].to(device, non_blocking=is_cuda)
                bb = all_bins[idx].to(device, non_blocking=is_cuda)
                vloss, vaccs, pj, tj = _batch_loss(eb, emb, ajb, bb)
                val_loss_sum += float(vloss.item())
                val_accs += np.asarray(vaccs, dtype=np.float64)
                val_pj += pj
                val_tj += tj
                v_cnt += 1

        val_accs /= max(v_cnt, 1)
        row = {
            "epoch": ep,
            "train_loss": tr_loss_sum / max(n_batches, 1),
            "val_loss": val_loss_sum / max(v_cnt, 1),
            "val_acc_per_axis": {
                name: round(float(val_accs[i]), 4)
                for i, name in enumerate(
                    ["throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake"]
                )
            },
            "val_pred_jump_rate": val_pj / max(v_cnt, 1),
            "val_true_jump_rate": val_tj / max(v_cnt, 1),
            "lr": float(scheduler.get_last_lr()[0]),
        }
        epoch_logs.append(row)
        print(
            f"[SL ep {ep}/{epochs}] tr_loss={row['train_loss']:.4f} val_loss={row['val_loss']:.4f} | "
            f"acc(th={val_accs[0]:.2f}, st={val_accs[1]:.2f}, pi={val_accs[2]:.2f}, "
            f"ju={val_accs[5]:.3f}, bo={val_accs[6]:.2f}, hb={val_accs[7]:.2f}) | "
            f"P(jump) pred={100*row['val_pred_jump_rate']:.2f}% vs true={100*row['val_true_jump_rate']:.2f}%",
            flush=True,
        )

    # Restore requires_grad on critic before saving clean bundle
    for p in model.parameters():
        p.requires_grad_(True)
    meta = save_checkpoint_bundle(
        out_bundle_dir,
        model,
        step=0,
        iteration=0,
        run_name=run_name,
    )
    return {
        "bundle_dir": str(out_bundle_dir),
        "policy_hash": meta.policy_hash,
        "total_frames": int(n_total),
        "train_frames": int(n_train),
        "val_frames": int(n_val),
        "train_wall_s": time.perf_counter() - t0,
        "epochs": epoch_logs,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-Teacher SL Warm-Start for Gen-2 Factored EntityTx")
    p.add_argument("--out-bundle", required=True, help="Output checkpoint bundle directory")
    p.add_argument("--work-dir", default="runs/gen2_sl_work", help="Directory for temporary shard .pt files")
    p.add_argument("--run-name", default="agudo2-gen2-sl")
    p.add_argument("--agudo-teacher", default=None, help="Path to Gen-1 Agudo checkpoint (e.g. ep2_600m_unlock)")
    p.add_argument("--snapshot-bank", default=None, help="Path to mined SSL subgames_1v1.bin")
    p.add_argument("--kickoff-weight", type=float, default=0.50)
    p.add_argument("--subgame-seconds", type=float, default=12.0)
    p.add_argument("--frames-per-matchup", type=int, default=1_000_000, help="5 matchups x 1M = 5M total frames")
    p.add_argument("--arenas-per-worker", type=int, default=16)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--collect-device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--train-device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=20260905)
    p.add_argument("--keep-shards", action="store_true")
    p.add_argument("--json-out", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    # Balanced 5-teacher pairing (each teacher contributes exactly 20% of frames!)
    agudo_t = args.agudo_teacher
    if agudo_t:
        matchups = [
            ("london", "nexto"),
            ("nexto", "necto"),
            ("necto", "element"),
            ("element", agudo_t),
            ("london", agudo_t),
        ]
    else:
        matchups = [
            ("london", "nexto"),
            ("nexto", "necto"),
            ("necto", "element"),
            ("element", "london"),
        ]

    payloads = [
        {
            "repo_root": str(REPO_ROOT),
            "collect_device": args.collect_device,
            "blue_spec": b,
            "orange_spec": o,
            "target_frames": int(args.frames_per_matchup),
            "num_arenas": int(args.arenas_per_worker),
            "seed": int(args.seed + i * 10_007),
            "snapshot_bank": args.snapshot_bank,
            "kickoff_weight": float(args.kickoff_weight),
            "subgame_seconds": float(args.subgame_seconds),
            "out_shard": str(work_dir / f"shard_{i:02d}.pt"),
        }
        for i, (b, o) in enumerate(matchups)
    ]

    t0 = time.perf_counter()
    print(
        f"Collecting {len(payloads)} matchups x {args.frames_per_matchup:,} = "
        f"{len(payloads) * args.frames_per_matchup:,} frames (workers={min(args.workers, len(payloads))})...",
        flush=True,
    )
    ctx = multiprocessing.get_context("spawn")
    col_stats: list[dict[str, Any]] = []
    n_w = min(max(1, int(args.workers)), len(payloads))
    if n_w == 1:
        for pl in payloads:
            st = _collect_matchup_worker(pl)
            col_stats.append(st)
            print(f"  collected {st['matchup']}: {st['frames']:,} frames in {st['wall_s']:.1f}s ({st['fps']:,.0f} fps, jump={100*st['jump_rate']:.2f}%, air={100*st['air_rate']:.1f}%)", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_w, mp_context=ctx) as ex:
            for st in ex.map(_collect_matchup_worker, payloads):
                col_stats.append(st)
                print(f"  collected {st['matchup']}: {st['frames']:,} frames in {st['wall_s']:.1f}s ({st['fps']:,.0f} fps, jump={100*st['jump_rate']:.2f}%, air={100*st['air_rate']:.1f}%)", flush=True)

    shard_paths = [Path(s["shard"]) for s in col_stats]
    train_stats = train_sl_warmstart(
        shard_paths,
        Path(args.out_bundle),
        run_name=args.run_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_str=args.train_device,
        seed=args.seed,
    )
    if not args.keep_shards:
        for sp in shard_paths:
            sp.unlink(missing_ok=True)

    summary = {
        "total_wall_s": time.perf_counter() - t0,
        "collection": col_stats,
        "training": train_stats,
    }
    txt = json.dumps(summary, indent=2)
    print(txt)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
