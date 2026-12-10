#!/usr/bin/env python3
"""Unified GPU-resident Exact Action90 Soft-KL DAgger distiller for Gen-5 Zoo seeds.

Supports all native 15 Hz external teachers (`nexto`, `necto`, `element`, `london`, `chronos`, `galactus`)
across 1v1 / 2v2 / 3v3 modes using zero-dict GPU-vectorized `DistillTeacher.denoised_targets`
(`rl/distill/teachers.py`, exact 90-way Soft-KL for Nexto/London/Chronos/Galactus and exact masked
`probs29_to_action90_logits` joint log-likelihood projection for Necto/Element).

Note: `Ripple` (1468 Elo) is intentionally excluded and permanently held-out per AGENTS.md.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import multiprocessing
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from rl.config import ModelConfig
from rl.curriculum.dataset import load_snapshot_bank
from rl.distill.fast_obs import RawStateBuffers
from rl.distill.teachers import DEFAULT_TEACHER_TEMP, DistillTeacher
from rl.eval.bots import (
    ACTION_TABLE_90,
    ChronosBot,
    ElementBot,
    EntityTxPolicy,
    GalactusBot,
    LondonBot,
    NectoBot,
    NextoBot,
)
from rl.eval.runner import run_match_1v1
from rl.models import ActorCriticEntityTx
from rl.zoo import save_checkpoint_bundle
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, make_sim_group

DEFAULT_BANKS = {
    1: "data/kaggle_replays_v2/subgames_tactical_1v1.bin",
    2: "data/kaggle_replays/subgames_2v2.bin",
    3: "data/kaggle_replays/subgames_3v3.bin",
}


def _default_teacher_temp(teacher: str) -> float:
    return float(DEFAULT_TEACHER_TEMP.get(teacher, 1.0))


def _collect_mode_gpu(
    teacher: DistillTeacher,
    student: ActorCriticEntityTx | None,
    *,
    team_size: int,
    num_arenas: int,
    target_frames: int,
    seed: int,
    snap_path: Path | None,
    kickoff_weight: float,
    subgame_seconds: float,
    vs_teacher: bool,
    stoch_frac: float,
    student_stoch_temp: float,
    teacher_temp: float,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Single-process zero-dict GPU-batched collection (50k-100k+ fps on RTX 5080/5090!)."""
    snaps = None
    if kickoff_weight < 0.999 and snap_path is not None and snap_path.is_file():
        loaded, _ = load_snapshot_bank(str(snap_path))
        snaps = [s for s in loaded if s.num_blue == team_size and s.num_orange == team_size]
        if not snaps:
            snaps = None

    grp, buf = make_sim_group(
        num_arenas=num_arenas,
        team_size=team_size,
        base_seed=seed,
        num_threads=max(4, min(16, (os.cpu_count() or 8) // 2)),
        tick_skip=8,
        action_delay=7,
        no_touch_seconds=10.0,
        max_episode_seconds=60.0,
        subgame_max_episode_seconds=subgame_seconds,
        collision_meshes_dir=REPO_ROOT / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    if snaps is not None:
        grp.push_snapshots(snaps)
        grp.set_setter_weights((kickoff_weight, 0.0, 1.0 - kickoff_weight))
    grp.reset_all()
    teacher.reset_caches()
    raw_buf = RawStateBuffers(grp, pin_memory=(device.type == "cuda"))

    ppa = 2 * team_size
    total_p = num_arenas * ppa
    arena_idx_t = torch.arange(total_p, dtype=torch.long, device=device) // ppa
    player_idx_t = torch.arange(total_p, dtype=torch.long, device=device) % ppa
    rng = np.random.default_rng(seed)

    if student is None:
        stu_mask = np.zeros((total_p,), dtype=bool)
    elif vs_teacher:
        stu_mask = np.zeros((total_p,), dtype=bool)
        for a in range(num_arenas):
            off = a * ppa
            if a % 2 == 0:
                stu_mask[off : off + team_size] = True
            else:
                stu_mask[off + team_size : off + ppa] = True
    else:
        stu_mask = np.ones((total_p,), dtype=bool)

    stu_idxs_np = np.nonzero(stu_mask)[0]
    stu_idxs_t = torch.from_numpy(stu_idxs_np).long()
    rec_idxs_np = stu_idxs_np if (student is not None and vs_teacher) else np.arange(total_p, dtype=np.int64)
    rec_idxs_t = torch.from_numpy(rec_idxs_np).long()

    dyn_out = torch.empty((target_frames, 8, ENTITY_DIM), dtype=torch.float16)
    pad_out = torch.empty((target_frames, 34, 11), dtype=torch.float16)
    em_out = torch.empty((target_frames, 8), dtype=torch.uint8)
    am_out = torch.empty((target_frames, NUM_ACTIONS), dtype=torch.uint8)
    p90_out = torch.empty((target_frames, NUM_ACTIONS), dtype=torch.float16)
    collected = 0

    while collected < target_frames:
        raw_buf.capture(grp)
        raw_states = raw_buf.to_device(device)
        ent_cpu = buf.entities
        em_cpu = buf.entity_mask
        am_cpu = buf.action_mask

        t_out = teacher.denoised_targets(
            entities=ent_cpu,
            entity_mask=em_cpu,
            action_mask=am_cpu,
            raw_states=raw_states,
            arena_indices=arena_idx_t,
            player_indices=player_idx_t,
            target_action_space="discrete90",
            teacher_temp=teacher_temp,
            return_logits90=True,
        )
        t_probs = t_out.target_probs  # CPU [total_p, 90] fp32
        exec_ctrls = np.array(t_out.controls, dtype=np.float32, copy=True)

        if student is None:
            if stoch_frac > 0.0:
                stoch_sel = rng.random(total_p) < stoch_frac
                if stoch_sel.any():
                    z_sel = t_out.logits90[stoch_sel] if t_out.logits90 is not None else t_probs[stoch_sel].clamp_min(1e-8).log()
                    sp = torch.softmax(z_sel / max(teacher_temp, 0.5), dim=-1)
                    s_idx = torch.multinomial(sp, 1).squeeze(-1).numpy()
                    exec_ctrls[stoch_sel] = ACTION_TABLE_90[s_idx]
        elif stu_idxs_np.size > 0:
            with torch.no_grad():
                s_dyn = ent_cpu[stu_idxs_t, :8, :].to(device, dtype=torch.float32)
                s_pad = ent_cpu[stu_idxs_t, 8:42, :11].to(device, dtype=torch.float32)
                s_em = em_cpu[stu_idxs_t, :8].to(device)
                s_am = am_cpu[stu_idxs_t].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    s_logits = student.actor_logits(s_dyn, s_em, s_am, pads=s_pad).float().cpu()
                s_act = s_logits.argmax(dim=-1).numpy()
                if stoch_frac > 0.0 and student_stoch_temp > 0.0:
                    sel = rng.random(stu_idxs_np.size) < stoch_frac
                    if sel.any():
                        sp = torch.softmax(s_logits[sel] / student_stoch_temp, dim=-1)
                        s_act[sel] = torch.multinomial(sp, 1).squeeze(-1).numpy()
                exec_ctrls[stu_idxs_np] = ACTION_TABLE_90[s_act]

        # Filter out demolished ego frames with > 0.126s (>15 ticks) left on respawn timer
        # (matching `actor_alive_mask` in `rl/ppo/learner.py` so dead controls never pollute distillation).
        alive_rec = ~((ent_cpu[rec_idxs_t, 0, 21] > 0.5) & (ent_cpu[rec_idxs_t, 0, 22] > 0.042))
        live_rec_t = rec_idxs_t[alive_rec]
        take = min(int(live_rec_t.numel()), target_frames - collected)
        if take > 0:
            sel = live_rec_t[:take]
            dyn_out[collected : collected + take] = ent_cpu[sel, :8, :].to(torch.float16)
            pad_out[collected : collected + take] = ent_cpu[sel, 8:42, :11].to(torch.float16)
            em_out[collected : collected + take] = em_cpu[sel, :8]
            am_out[collected : collected + take] = am_cpu[sel]
            p90_out[collected : collected + take] = t_probs[sel].to(torch.float16)
            collected += take

        buf.controls.copy_(torch.from_numpy(exec_ctrls))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()

    return {"dyn": dyn_out, "pads": pad_out, "em": em_out, "am": am_out, "probs90": p90_out}


def _eval_one_1v1(args: tuple[Any, ...]) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    bundle_path, teacher_name, temp, seed, side, repo_root_s = args
    torch.set_num_threads(1)
    repo_root = Path(repo_root_s)
    tp = repo_root / "third_party_bots"
    stu = EntityTxPolicy(bundle_path, device="cpu", deterministic=(temp <= 0.0), temperature=temp)
    if teacher_name == "nexto":
        opp = NextoBot(tp / "nexto" / "nexto-model.pt", device="cpu")
    elif teacher_name == "necto":
        opp = NectoBot(tp / "necto" / "necto-model.pt", device="cpu")
    elif teacher_name == "element":
        opp = ElementBot(tp / "element" / "model.p", device="cpu")
    elif teacher_name == "london":
        opp = LondonBot(tp / "redd", device="cpu")
    elif teacher_name == "chronos":
        opp = ChronosBot(tp / "chronos", device="cpu")
    elif teacher_name == "galactus":
        opp = GalactusBot(tp / "galactus", device="cpu", collision_meshes_dir=repo_root / "assets")
    else:
        raise ValueError(f"Unsupported teacher: {teacher_name}")
    blue, orange = (stu, opp) if side == 0 else (opp, stu)
    r = run_match_1v1(
        blue, orange, seed=seed, regulation_seconds=180.0,
        tick_skip=8, action_delay=7, collision_meshes_dir=repo_root / "assets",
    )
    if side == 0:
        gf, ga = r["blue_goals"], r["orange_goals"]
        kof, koa = r["blue_kickoff_goals"], r["orange_kickoff_goals"]
        opf, opa = r["blue_open_play_goals"], r["orange_open_play_goals"]
    else:
        gf, ga = r["orange_goals"], r["blue_goals"]
        kof, koa = r["orange_kickoff_goals"], r["blue_kickoff_goals"]
        opf, opa = r["orange_open_play_goals"], r["blue_open_play_goals"]
    return {"score": 0.5 if gf == ga else float(gf > ga), "gf": gf, "ga": ga, "kof": kof, "koa": koa, "opf": opf, "opa": opa}


def _eval_h2h_1v1(bundle_path: str, teacher_name: str, *, temp: float, seed_pairs: int, workers: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    tasks = []
    for p in range(seed_pairs):
        sd = 99000 + p * 17
        tasks.append((bundle_path, teacher_name, temp, sd, 0, str(REPO_ROOT)))
        tasks.append((bundle_path, teacher_name, temp, sd, 1, str(REPO_ROOT)))
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=ctx) as ex:
        rows = list(ex.map(_eval_one_1v1, tasks))
    n = len(rows)
    wr = sum(r["score"] for r in rows) / max(n, 1)
    se = math.sqrt(sum((r["score"] - wr) ** 2 for r in rows) / max(n - 1, 1) / max(n, 1)) if n > 1 else 0.0
    return {
        "games": n,
        "wins": sum(1 for r in rows if r["score"] == 1.0),
        "draws": sum(1 for r in rows if r["score"] == 0.5),
        "losses": sum(1 for r in rows if r["score"] == 0.0),
        "winrate": round(wr, 4),
        "se": round(se, 4),
        "gf": sum(r["gf"] for r in rows),
        "ga": sum(r["ga"] for r in rows),
        "kof": sum(r["kof"] for r in rows),
        "koa": sum(r["koa"] for r in rows),
        "opf": sum(r["opf"] for r in rows),
        "opa": sum(r["opa"] for r in rows),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


@torch.no_grad()
def _eval_val_gpu(model: ActorCriticEntityTx, val_gpu: tuple[torch.Tensor, ...], bs: int = 4096) -> dict[str, float]:
    model.eval()
    vdyn, vpad, vem, vam, vp90 = val_gpu
    n = int(vdyn.shape[0])
    kl_s = t1_s = t3_s = se_s = te_s = 0.0
    for s in range(0, n, bs):
        e = min(s + bs, n)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(vdyn.device.type == "cuda")):
            logits = model.actor_logits(vdyn[s:e], vem[s:e], vam[s:e], pads=vpad[s:e])
        lf = logits.float()
        p = vp90[s:e].float()
        p = p / p.sum(-1, keepdim=True).clamp_min(1e-8)
        lq = F.log_softmax(lf, -1)
        q = lq.exp()
        lp = p.clamp_min(1e-8).log()
        kl_s += float((p * (lp - lq)).sum(-1).sum().item())
        se_s += float((-(q * lq.clamp_min(-100.0)).sum(-1)).sum().item())
        te_s += float((-(p * lp).sum(-1)).sum().item())
        tgt = p.argmax(-1)
        t1_s += float((lf.argmax(-1) == tgt).float().sum().item())
        t3_s += float((lf.topk(3, -1).indices == tgt.unsqueeze(-1)).any(-1).float().sum().item())
    return {
        "kl90": round(kl_s / n, 4),
        "top1_acc": round(t1_s / n, 4),
        "top3_acc": round(t3_s / n, 4),
        "student_ent": round(se_s / n, 4),
        "target_ent": round(te_s / n, 4),
    }


def _train_round_gpu(
    model: ActorCriticEntityTx,
    shards: list[dict[str, torch.Tensor]],
    val_gpu: tuple[torch.Tensor, ...],
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    ce_weight: float,
    max_gpu_frames: int,
    out_bundle: Path,
    run_name: str,
    round_idx: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    dyn_all = torch.cat([s["dyn"] for s in shards], 0)
    pad_all = torch.cat([s["pads"] for s in shards], 0)
    em_all = torch.cat([s["em"] for s in shards], 0)
    am_all = torch.cat([s["am"] for s in shards], 0)
    p90_all = torch.cat([s["probs90"] for s in shards], 0)

    n_total = int(dyn_all.shape[0])
    if n_total > max_gpu_frames:
        keep = torch.randperm(n_total)[:max_gpu_frames]
        dyn_all, pad_all, em_all, am_all, p90_all = dyn_all[keep], pad_all[keep], em_all[keep], am_all[keep], p90_all[keep]
    n = int(dyn_all.shape[0])

    dyn_gpu = dyn_all.to(device)
    pad_gpu = pad_all.to(device)
    em_gpu = em_all.to(device)
    am_gpu = am_all.to(device)
    p90_gpu = p90_all.to(device)
    del dyn_all, pad_all, em_all, am_all, p90_all
    gc.collect()

    for p in model.critic_trunk.parameters():
        p.requires_grad_(False)
    for p in model.critic_head.parameters():
        p.requires_grad_(False)
    actor_params = list(model.actor_trunk.parameters()) + list(model.actor_head.parameters())
    opt = torch.optim.AdamW(actor_params, lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * math.ceil(n / batch_size)), eta_min=lr * 0.04)

    best_kl = 1e9
    best_state = None
    best_val: dict[str, float] = {}
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        tr_loss = 0.0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model.actor_logits(dyn_gpu[idx], em_gpu[idx], am_gpu[idx], pads=pad_gpu[idx])
            lf = logits.float()
            p = p90_gpu[idx].float()
            p = p / p.sum(-1, keepdim=True).clamp_min(1e-8)
            lq = F.log_softmax(lf, -1)
            lp = p.clamp_min(1e-8).log()
            kl = (p * (lp - lq)).sum(-1).mean()
            loss = (1.0 - ce_weight) * kl + ce_weight * F.nll_loss(lq, p.argmax(-1)) if ce_weight > 0 else kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            opt.step()
            sched.step()
            tr_loss += float(loss.item()) * idx.numel()
        if ep in (1, max(1, epochs // 2), epochs) or (ep >= 4 and ep % 3 == 0):
            v = _eval_val_gpu(model, val_gpu)
            if ep >= max(1, epochs // 2) and v["kl90"] < best_kl:
                best_kl = v["kl90"]
                best_val = dict(v)
                best_state = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
            if ep in (1, max(1, epochs // 2), epochs):
                print(
                    f"    ep {ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) | tr_loss={tr_loss/n:.4f} | "
                    f"val_kl90={v['kl90']:.4f} top1={v['top1_acc']*100:.2f}% top3={v['top3_acc']*100:.2f}% "
                    f"ent={v['student_ent']:.2f}/{v['target_ent']:.2f}",
                    flush=True,
                )

    if best_state is not None:
        model.load_state_dict({k: val.to(device) for k, val in best_state.items()})
        del best_state
    meta = save_checkpoint_bundle(out_bundle, model, step=round_idx, iteration=round_idx, run_name=run_name)
    del dyn_gpu, pad_gpu, em_gpu, am_gpu, p90_gpu, opt, sched
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return {"round": round_idx, "frames": n, "wall_s": round(time.perf_counter() - t0, 1), "policy_hash": meta.policy_hash[:12], "val": best_val}


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified GPU-resident Exact Action90 Soft-KL DAgger distiller")
    ap.add_argument("--teacher", required=True, choices=["nexto", "necto", "element", "london", "chronos", "galactus"])
    ap.add_argument("--modes", nargs="+", type=int, default=[1], help="Team sizes to distill (e.g. 1, 2 3, or 1 2 3)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--export-seed-dir", default=None, help="Copy final bundle to runs/zoo_seeds/<name>")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--equivariant", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--base-frames", type=int, default=2000000, help="Round 0 total frames across modes")
    ap.add_argument("--dagger-frames", type=int, default=1000000, help="Frames per DAgger round across modes")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--epochs-r0", type=int, default=20)
    ap.add_argument("--epochs-dagger", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--teacher-temp", type=float, default=None)
    ap.add_argument("--ce-weight", type=float, default=0.0)
    ap.add_argument("--max-gpu-frames", type=int, default=8000000)
    ap.add_argument("--num-arenas", type=int, default=128)
    ap.add_argument("--eval-pairs", type=int, default=8, help="1v1 paired games vs native teacher (>=8 -> 16g)")
    ap.add_argument("--eval-workers", type=int, default=16)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    t_temp = float(args.teacher_temp) if args.teacher_temp is not None else _default_teacher_temp(args.teacher)
    run_name = args.run_name or f"distil-{args.teacher}-d90-m{''.join(str(m) for m in args.modes)}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.teacher in ("nexto", "necto"):
        # Nexto/Necto TorchScript runs on CPU: 16 threads gives ~4.1x faster collection (22k vs 5.5k fps)
        torch.set_num_threads(min(16, max(4, (os.cpu_count() or 8) // 2)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundles_dir = out_dir / "bundles"

    print(
        f"=== Unified Action90 Soft-KL DAgger: teacher={args.teacher} modes={args.modes} "
        f"equivariant={args.equivariant} T={t_temp} device={device} ===",
        flush=True,
    )
    teacher = DistillTeacher(args.teacher, device=device, repo_root=REPO_ROOT)

    mcfg = ModelConfig(
        entity_count=ENTITY_COUNT, entity_dim=ENTITY_DIM, num_actions=NUM_ACTIONS,
        action_space="discrete90", d_model=256, n_heads=4, n_layers=3, ffn_dim=768,
        activation="silu", use_bf16=True, equivariant_x_mirror=bool(args.equivariant),
    )
    model = ActorCriticEntityTx(mcfg).to(device)
    print("Model params:", model.parameter_counts(), flush=True)

    # Collect held-out val shard across active modes
    val_parts = []
    per_mode_val = max(8192, 65536 // len(args.modes))
    for ts in args.modes:
        vp = _collect_mode_gpu(
            teacher, None, team_size=ts, num_arenas=max(16, args.num_arenas // ts),
            target_frames=per_mode_val, seed=999000 + ts * 101,
            snap_path=REPO_ROOT / DEFAULT_BANKS[ts], kickoff_weight=0.35, subgame_seconds=20.0,
            vs_teacher=False, stoch_frac=0.0, student_stoch_temp=0.0, teacher_temp=t_temp, device=device,
        )
        val_parts.append(vp)
    val_gpu = tuple(torch.cat([p[k] for p in val_parts], 0).to(device) for k in ("dyn", "pads", "em", "am", "probs90"))
    del val_parts

    all_shards: list[dict[str, torch.Tensor]] = []
    summary: dict[str, Any] = {"config": vars(args), "teacher_temp": t_temp, "rounds": []}
    t_start = time.perf_counter()
    final_bundle: Path | None = None

    for r_idx in range(0, args.rounds + 1):
        print(f"\n=== ROUND {r_idx}/{args.rounds} (elapsed {(time.perf_counter()-t_start)/60:.1f}m) ===", flush=True)
        n_frames = args.base_frames if r_idx == 0 else args.dagger_frames
        per_mode = max(4096, n_frames // len(args.modes))
        t_c0 = time.perf_counter()
        added_f = 0
        for ts in args.modes:
            # 25% pure kickoff + 75% mixed (35% KO / 65% snapshot)
            ko_f = per_mode // 4
            mix_f = per_mode - ko_f
            n_ar = max(16, args.num_arenas // ts)
            stu_ref = None if r_idx == 0 else model
            s_ko = _collect_mode_gpu(
                teacher, stu_ref, team_size=ts, num_arenas=n_ar, target_frames=ko_f,
                seed=20267000 + r_idx * 1000 + ts * 10 + 1, snap_path=REPO_ROOT / DEFAULT_BANKS[ts],
                kickoff_weight=1.0, subgame_seconds=6.0, vs_teacher=(r_idx > 0),
                stoch_frac=0.12 if r_idx == 0 else 0.20, student_stoch_temp=0.35, teacher_temp=t_temp, device=device,
            )
            s_mx = _collect_mode_gpu(
                teacher, stu_ref, team_size=ts, num_arenas=n_ar, target_frames=mix_f,
                seed=20267000 + r_idx * 1000 + ts * 10 + 2, snap_path=REPO_ROOT / DEFAULT_BANKS[ts],
                kickoff_weight=0.35, subgame_seconds=20.0, vs_teacher=(r_idx > 0 and (r_idx % 2 == 1)),
                stoch_frac=0.12 if r_idx == 0 else 0.20, student_stoch_temp=0.35, teacher_temp=t_temp, device=device,
            )
            all_shards.extend([s_ko, s_mx])
            added_f += ko_f + mix_f
        dt_c = time.perf_counter() - t_c0
        print(f"  Collected {added_f:,} frames in {dt_c:.1f}s ({added_f/max(dt_c,1e-6):,.0f} fps)", flush=True)

        out_b = bundles_dir / f"{run_name}_r{r_idx}"
        epochs_r = args.epochs_r0 if r_idx == 0 else args.epochs_dagger
        lr_r = args.lr if r_idx == 0 else args.lr * (0.65 ** r_idx)
        tr_info = _train_round_gpu(
            model, all_shards, val_gpu, device=device, epochs=epochs_r,
            batch_size=args.batch_size, lr=lr_r, ce_weight=args.ce_weight,
            max_gpu_frames=args.max_gpu_frames, out_bundle=out_b, run_name=run_name, round_idx=r_idx,
        )
        final_bundle = out_b
        print(f"  Trained r{r_idx} ({tr_info['frames']:,}f) in {tr_info['wall_s']}s | val={tr_info['val']}", flush=True)

        if (not args.skip_eval) and (1 in args.modes) and (r_idx in (0, args.rounds)):
            ev = _eval_h2h_1v1(str(out_b), args.teacher, temp=0.0, seed_pairs=args.eval_pairs, workers=args.eval_workers)
            print(
                f"  [GRADE r{r_idx}] vs native {args.teacher} (T=0.0, {ev['games']}g, {ev['wall_s']}s): "
                f"{ev['winrate']*100:5.1f}% +- {ev['se']*100:4.1f}% ({ev['wins']}-{ev['draws']}-{ev['losses']}) "
                f"| g {ev['gf']}-{ev['ga']} (KO {ev['kof']}-{ev['koa']}, OP {ev['opf']}-{ev['opa']})",
                flush=True,
            )
            tr_info["vs_teacher_1v1_t0"] = ev

        summary["rounds"].append(tr_info)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.export_seed_dir and final_bundle is not None:
        export_p = Path(args.export_seed_dir)
        save_checkpoint_bundle(export_p, model, step=args.rounds, iteration=args.rounds, run_name=run_name)
        print(f"Exported final Zoo seed -> {export_p}", flush=True)

    print(f"=== DAGGER_D90_FAST_COMPLETE ({run_name}) in {(time.perf_counter()-t_start)/60:.1f}m ===", flush=True)


if __name__ == "__main__":
    main()
