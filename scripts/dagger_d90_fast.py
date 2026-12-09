#!/usr/bin/env python3
"""GPU-resident Exact 90-way Soft-KL DAgger distillation of REAL LondonBot (1297 Elo)
into EntityTx v2 (d=256, n_heads=4, L=3, ffn=768, action_space='discrete90', equivariant_x_mirror=True).

Eliminates the factored8 marginalization loss (M_90_TO_29) that caused the old distil_london_softkl_r3
to lag way behind real external_london, targeting >= 50% winrate parity vs REAL London (1297 Elo)!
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

REPO_ROOT = Path("/workspace/agudo2")
if not (REPO_ROOT / "rl").is_dir():
    REPO_ROOT = Path.cwd().resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from rl.config import ModelConfig
from rl.curriculum.dataset import load_snapshot_bank
from rl.eval.bots import (
    ACTION90_MIRROR_X_T,
    ACTION_TABLE_90,
    EntityTxPolicy,
    LondonBot,
    NextoBot,
)
from rl.eval.runner import run_match_1v1
from rl.models import ActorCriticEntityTx
from rl.models.entity_tx import build_action90_x_mirror_perm
from rl.zoo import load_checkpoint_bundle, save_checkpoint_bundle
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, TERMINAL_NORMAL, make_sim_group


def _collect_worker(payload: dict[str, Any]) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    repo_root = Path(payload["repo_root"])
    num_arenas = int(payload["num_arenas"])
    target_frames = int(payload["target_frames"])
    seed = int(payload["seed"])
    snap_path = payload["snapshot_bank"]
    kickoff_weight = float(payload["kickoff_weight"])
    subgame_seconds = float(payload["subgame_seconds"])
    out_shard = Path(payload["out_shard"])
    student_bundle = payload["student_bundle"]
    vs_teacher = bool(payload["vs_teacher"])
    stoch_frac = float(payload["stoch_frac"])
    student_stoch_temp = float(payload["student_stoch_temp"])
    teacher_temp = float(payload["teacher_temp"])
    use_cuda = bool(payload.get("use_cuda", False)) and torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")

    t0 = time.perf_counter()
    teacher = LondonBot(repo_root / "third_party_bots" / "redd", device=dev)
    student = None
    if student_bundle:
        student, _, _ = load_checkpoint_bundle(student_bundle, device=dev, load_train_state=False)
        student.eval()

    snaps = None
    if kickoff_weight < 0.999 and snap_path and Path(snap_path).is_file():
        loaded, _ = load_snapshot_bank(str(snap_path))
        snaps = [s for s in loaded if s.num_blue == 1 and s.num_orange == 1]
        if not snaps:
            snaps = None

    grp, buf = make_sim_group(
        num_arenas=num_arenas,
        team_size=1,
        base_seed=seed,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        no_touch_seconds=10.0,
        max_episode_seconds=subgame_seconds,
        collision_meshes_dir=repo_root / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    if snaps is not None:
        grp.push_snapshots(snaps)
        grp.set_setter_weights((kickoff_weight, 0.0, 1.0 - kickoff_weight))
    grp.reset_all()

    total_p = num_arenas * 2
    rng = np.random.default_rng(seed)

    if student is None:
        stu_mask = np.zeros((total_p,), dtype=bool)
    elif vs_teacher:
        stu_mask = np.zeros((total_p,), dtype=bool)
        for a in range(num_arenas):
            stu_mask[2 * a + (0 if a % 2 == 0 else 1)] = True
    else:
        stu_mask = np.ones((total_p,), dtype=bool)

    dyn_out = torch.empty((target_frames, 8, ENTITY_DIM), dtype=torch.float16)
    pad_out = torch.empty((target_frames, 34, 11), dtype=torch.float16)
    em_out = torch.empty((target_frames, 8), dtype=torch.uint8)
    am_out = torch.empty((target_frames, NUM_ACTIONS), dtype=torch.uint8)
    p90_out = torch.empty((target_frames, NUM_ACTIONS), dtype=torch.float16)
    collected = 0
    inv_t = 1.0 / max(1e-4, teacher_temp)

    while collected < target_frames:
        states = [grp.get_arena_state(a) for a in range(num_arenas)]
        arena_rep = [states[i // 2] for i in range(total_p)]
        local_idxs = [i % 2 for i in range(total_p)]
        am_cpu = buf.action_mask.clone()

        obs_list = [
            teacher.build_obs_109(
                st, pidx, prev_action=np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
            )
            for st, pidx in zip(arena_rep, local_idxs)
        ]
        with torch.no_grad():
            x = torch.from_numpy(np.stack(obs_list, 0)).to(dev)
            t_logits = teacher.policy(teacher.shared_head(x)).float()
            t_logits = t_logits.masked_fill(~am_cpu.to(dev).bool(), -1e9).cpu()
        t_probs = torch.softmax(t_logits * inv_t, dim=-1)
        t_argmax = t_logits.argmax(dim=-1).numpy()

        exec_idx = t_argmax.copy()
        if student is None:
            if stoch_frac > 0.0:
                stoch_sel = rng.random(total_p) < stoch_frac
                if stoch_sel.any():
                    s_probs = torch.softmax(t_logits[stoch_sel] / 0.5, dim=-1)
                    exec_idx[stoch_sel] = torch.multinomial(s_probs, 1).squeeze(-1).numpy()
        else:
            stu_idxs = np.nonzero(stu_mask)[0]
            if stu_idxs.size > 0:
                with torch.no_grad():
                    s_dyn = buf.entities[stu_idxs, :8, :].to(dev, dtype=torch.float32)
                    s_pad = buf.entities[stu_idxs, 8:42, :11].to(dev, dtype=torch.float32)
                    s_em = buf.entity_mask[stu_idxs, :8].to(dev)
                    s_am = am_cpu[stu_idxs].to(dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                        s_logits = student.actor_logits(s_dyn, s_em, s_am, pads=s_pad).float().cpu()
                    s_act = s_logits.argmax(dim=-1).numpy()
                    if stoch_frac > 0.0 and student_stoch_temp > 0.0:
                        sel = rng.random(stu_idxs.size) < stoch_frac
                        if sel.any():
                            sp = torch.softmax(s_logits[sel] / student_stoch_temp, dim=-1)
                            s_act[sel] = torch.multinomial(sp, 1).squeeze(-1).numpy()
                    exec_idx[stu_idxs] = s_act

        base_rec = stu_mask if (student is not None and vs_teacher) else np.ones((total_p,), dtype=bool)
        clean_mask = np.array([
            max(abs(v) for v in arena_rep[i]["ball"]["ang_vel"]) < 10.0
            and max(abs(v) for v in arena_rep[i]["cars"][local_idxs[i]]["ang_vel"]) < 10.0
            for i in range(total_p)
        ], dtype=bool)
        rec_idxs = np.nonzero(base_rec & clean_mask)[0]
        take = min(int(rec_idxs.size), target_frames - collected)
        if take > 0:
            sel = rec_idxs[:take]
            dyn_out[collected : collected + take] = buf.entities[sel, :8, :].to(torch.float16)
            pad_out[collected : collected + take] = buf.entities[sel, 8:42, :11].to(torch.float16)
            em_out[collected : collected + take] = buf.entity_mask[sel, :8]
            am_out[collected : collected + take] = am_cpu[sel]
            p90_out[collected : collected + take] = t_probs[sel].to(torch.float16)
            collected += take

        buf.controls.copy_(torch.from_numpy(ACTION_TABLE_90[exec_idx]))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()

    out_shard.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"dyn": dyn_out, "pads": pad_out, "em": em_out, "am": am_out, "probs90": p90_out}, out_shard)
    dt = time.perf_counter() - t0
    return {"shard": str(out_shard), "frames": collected, "wall_s": round(dt, 1), "fps": round(collected / max(dt, 1e-6), 1)}


def _eval_one(args: tuple[Any, ...]) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    bundle_path, opp_kind, temp, seed, side, repo_root_s = args
    torch.set_num_threads(1)
    repo_root = Path(repo_root_s)
    stu = EntityTxPolicy(bundle_path, device="cpu", deterministic=(temp <= 0.0), temperature=temp)
    if opp_kind == "london":
        opp = LondonBot(repo_root / "third_party_bots" / "redd", device="cpu")
    elif opp_kind == "nexto":
        opp = NextoBot(repo_root / "third_party_bots" / "nexto" / "nexto-model.pt", device="cpu")
    else:
        opp = EntityTxPolicy(opp_kind, device="cpu", deterministic=True)
    blue, orange = (stu, opp) if side == 0 else (opp, stu)
    r = run_match_1v1(
        blue, orange, seed=seed, regulation_seconds=180.0,
        tick_skip=8, action_delay=7, collision_meshes_dir=repo_root / "assets",
    )
    if side == 0:
        gf, ga, kof, koa, opf, opa = r["blue_goals"], r["orange_goals"], r["blue_kickoff_goals"], r["orange_kickoff_goals"], r["blue_open_play_goals"], r["orange_open_play_goals"]
    else:
        gf, ga, kof, koa, opf, opa = r["orange_goals"], r["blue_goals"], r["orange_kickoff_goals"], r["blue_kickoff_goals"], r["orange_open_play_goals"], r["blue_open_play_goals"]
    return {"score": 0.5 if gf == ga else float(gf > ga), "gf": gf, "ga": ga, "kof": kof, "koa": koa, "opf": opf, "opa": opa}


def _eval_h2h(bundle_path: str, opp_kind: str, *, temp: float = 0.0, seed_pairs: int = 8, workers: int = 16) -> dict[str, Any]:
    t0 = time.perf_counter()
    tasks = [(bundle_path, opp_kind, temp, 20266000 + s, side, str(REPO_ROOT)) for s in range(seed_pairs) for side in (0, 1)]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        rows = list(ex.map(_eval_one, tasks))
    n = len(rows)
    wr = sum(r["score"] for r in rows) / max(n, 1)
    se = math.sqrt(sum((r["score"] - wr) ** 2 for r in rows) / max(n - 1, 1) / max(n, 1))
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
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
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
    shards: list[Path],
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
    dyns, pads, ems, ams, p90s = [], [], [], [], []
    for sp in shards:
        d = torch.load(sp, map_location="cpu", weights_only=False)
        dyns.append(d["dyn"]); pads.append(d["pads"]); ems.append(d["em"]); ams.append(d["am"]); p90s.append(d["probs90"])
    dyn_all = torch.cat(dyns, 0); pad_all = torch.cat(pads, 0)
    em_all = torch.cat(ems, 0); am_all = torch.cat(ams, 0); p90_all = torch.cat(p90s, 0)
    del dyns, pads, ems, ams, p90s

    n_total = int(dyn_all.shape[0])
    if n_total > max_gpu_frames:
        keep = torch.randperm(n_total)[:max_gpu_frames]
        dyn_all = dyn_all[keep]; pad_all = pad_all[keep]
        em_all = em_all[keep]; am_all = am_all[keep]; p90_all = p90_all[keep]
    n = int(dyn_all.shape[0])

    dyn_gpu = dyn_all.to(device); pad_gpu = pad_all.to(device)
    em_gpu = em_all.to(device); am_gpu = am_all.to(device); p90_gpu = p90_all.to(device)
    del dyn_all, pad_all, em_all, am_all, p90_all
    gc.collect()

    for p in model.critic_trunk.parameters(): p.requires_grad_(False)
    for p in model.critic_head.parameters(): p.requires_grad_(False)
    actor_params = list(model.actor_trunk.parameters()) + list(model.actor_head.parameters())
    opt = torch.optim.AdamW(actor_params, lr=lr, weight_decay=1e-4, fused=True)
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
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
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
            opt.step(); sched.step()
            tr_loss += float(loss.item()) * idx.numel()
        if ep in (1, max(1, epochs // 2), epochs) or (ep >= 4 and ep % 3 == 0):
            v = _eval_val_gpu(model, val_gpu)
            if v["kl90"] < best_kl:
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
    torch.cuda.empty_cache(); gc.collect()
    return {"round": round_idx, "frames": n, "wall_s": round(time.perf_counter() - t0, 1), "policy_hash": meta.policy_hash[:12], "val": best_val}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/workspace/runs/distil_london_d90_v1")
    ap.add_argument("--run-name", default="distil-london-d90-v1")
    ap.add_argument("--base-frames", type=int, default=4000000)
    ap.add_argument("--dagger-frames", type=int, default=2000000)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--epochs-r0", type=int, default=26)
    ap.add_argument("--epochs-dagger", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--teacher-temp", type=float, default=0.15)
    ap.add_argument("--ce-weight", type=float, default=0.15)
    ap.add_argument("--max-gpu-frames", type=int, default=12000000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--arenas-per-worker", type=int, default=32)
    ap.add_argument("--eval-pairs", type=int, default=15)
    args = ap.parse_args()

    assert torch.equal(build_action90_x_mirror_perm(), ACTION90_MIRROR_X_T)
    print("=== GPU-Resident Exact Action90 Soft-KL DAgger (LondonBot 1297 Elo) ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    shards_dir = out_dir / "shards"
    bundles_dir = out_dir / "bundles"
    out_dir.mkdir(parents=True, exist_ok=True)
    bank_1v1 = "/workspace/data/kaggle_replays_v2/subgames_tactical_1v1.bin"

    mcfg = ModelConfig(
        entity_count=ENTITY_COUNT, entity_dim=ENTITY_DIM, num_actions=NUM_ACTIONS,
        action_space="discrete90", d_model=256, n_heads=4, n_layers=3, ffn_dim=768,
        activation="silu", use_bf16=True, equivariant_x_mirror=False,
    )
    model = ActorCriticEntityTx(mcfg).to(device)
    print("Model params:", model.parameter_counts(), flush=True)

    ctx = multiprocessing.get_context("spawn")
    val_path = shards_dir / "val_london_1v1.pt"
    if not val_path.is_file():
        print("Collecting 64k held-out London val shard...", flush=True)
        rv = _collect_worker({
            "repo_root": str(REPO_ROOT), "num_arenas": 32, "target_frames": 65536, "seed": 9999201,
            "snapshot_bank": bank_1v1, "kickoff_weight": 0.40, "subgame_seconds": 20.0,
            "out_shard": str(val_path), "student_bundle": None, "vs_teacher": False,
            "stoch_frac": 0.0, "student_stoch_temp": 0.0, "teacher_temp": args.teacher_temp, "use_cuda": True,
        })
        print(f"  val shard ready: {rv}", flush=True)
    vd = torch.load(val_path, map_location="cpu", weights_only=False)
    val_gpu = (vd["dyn"].to(device), vd["pads"].to(device), vd["em"].to(device), vd["am"].to(device), vd["probs90"].to(device))
    del vd

    all_shards: list[Path] = sorted(p for p in shards_dir.glob("r*_*.pt"))
    cur_bundle: str | None = None
    summary: dict[str, Any] = {"config": vars(args), "rounds": []}
    t_start = time.perf_counter()

    for r_idx in range(0, args.rounds + 1):
        print(f"\n=== ROUND {r_idx}/{args.rounds} (elapsed {(time.perf_counter()-t_start)/60:.1f}m) ===", flush=True)
        n_frames = args.base_frames if r_idx == 0 else args.dagger_frames
        per_w = max(1024, (n_frames + args.workers - 1) // args.workers)
        tasks = []
        for w in range(args.workers):
            sp = shards_dir / f"r{r_idx}_w{w:02d}.pt"
            if sp.is_file():
                continue
            is_ko = (w % 4 == 0)
            vs_t = (w % 2 == 0) if r_idx > 0 else False
            tasks.append({
                "repo_root": str(REPO_ROOT), "num_arenas": args.arenas_per_worker,
                "target_frames": per_w, "seed": 20266000 + r_idx * 1000 + w,
                "snapshot_bank": bank_1v1, "kickoff_weight": 1.0 if is_ko else 0.35,
                "subgame_seconds": 5.5 if is_ko else 20.0, "out_shard": str(sp),
                "student_bundle": cur_bundle if r_idx > 0 else None, "vs_teacher": vs_t,
                "stoch_frac": 0.12 if r_idx == 0 else 0.20, "student_stoch_temp": 0.35,
                "teacher_temp": args.teacher_temp, "use_cuda": True,
            })
        if tasks:
            t_c0 = time.perf_counter()
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
                c_res = list(ex.map(_collect_worker, tasks))
            tot_f = sum(x["frames"] for x in c_res)
            dt_c = time.perf_counter() - t_c0
            print(f"  Collected {tot_f:,} frames in {dt_c:.1f}s ({tot_f/max(dt_c,1e-6):,.0f} fps)", flush=True)
            all_shards = sorted(p for p in shards_dir.glob("r*_*.pt"))

        out_b = bundles_dir / f"distil_london_d90_r{r_idx}"
        epochs_r = args.epochs_r0 if r_idx == 0 else args.epochs_dagger
        lr_r = args.lr if r_idx == 0 else args.lr * (0.72 ** r_idx)
        tr_info = _train_round_gpu(
            model, all_shards, val_gpu, device=device, epochs=epochs_r,
            batch_size=args.batch_size, lr=lr_r, ce_weight=args.ce_weight,
            max_gpu_frames=args.max_gpu_frames, out_bundle=out_b,
            run_name=args.run_name, round_idx=r_idx,
        )
        cur_bundle = str(out_b)
        print(f"  Trained r{r_idx} ({tr_info['frames']:,} frames) in {tr_info['wall_s']}s | val={tr_info['val']}", flush=True)

        ev_l0 = _eval_h2h(cur_bundle, "london", temp=0.0, seed_pairs=args.eval_pairs, workers=24)
        print(
            f"  [GRADE r{r_idx}] vs REAL London (T=0.0, {ev_l0['games']}g, {ev_l0['wall_s']}s): "
            f"{ev_l0['winrate']*100:5.1f}% +- {ev_l0['se']*100:4.1f}% ({ev_l0['wins']}-{ev_l0['draws']}-{ev_l0['losses']}) "
            f"| g {ev_l0['gf']}-{ev_l0['ga']} (KO {ev_l0['kof']}-{ev_l0['koa']}, OP {ev_l0['opf']}-{ev_l0['opa']})",
            flush=True,
        )
        tr_info["vs_london_t0"] = ev_l0

        if r_idx == args.rounds:
            ev_l15 = _eval_h2h(cur_bundle, "london", temp=0.15, seed_pairs=args.eval_pairs, workers=24)
            ev_nex = _eval_h2h(cur_bundle, "nexto", temp=0.0, seed_pairs=8, workers=16)
            ev_634 = _eval_h2h(cur_bundle, "/workspace/runs/colab_exports/step_006336115200", temp=0.0, seed_pairs=8, workers=16)
            print(
                f"  [FINAL] vs London  (T=0.15, {ev_l15['games']}g): {ev_l15['winrate']*100:5.1f}% +- {ev_l15['se']*100:4.1f}% ({ev_l15['wins']}-{ev_l15['draws']}-{ev_l15['losses']}) g {ev_l15['gf']}-{ev_l15['ga']}\n"
                f"  [FINAL] vs Nexto   (T=0.0,  16g): {ev_nex['winrate']*100:5.1f}% ({ev_nex['wins']}-{ev_nex['draws']}-{ev_nex['losses']}) g {ev_nex['gf']}-{ev_nex['ga']}\n"
                f"  [FINAL] vs Ag 6.34B(T=0.0,  16g): {ev_634['winrate']*100:5.1f}% ({ev_634['wins']}-{ev_634['draws']}-{ev_634['losses']}) g {ev_634['gf']}-{ev_634['ga']}",
                flush=True,
            )
            tr_info["vs_london_t015"] = ev_l15
            tr_info["vs_nexto_t0"] = ev_nex
            tr_info["vs_agudo634b_t0"] = ev_634

        summary["rounds"].append(tr_info)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"=== DAGGER_LONDON_D90_COMPLETE in {(time.perf_counter()-t_start)/60:.1f}m ===", flush=True)


if __name__ == "__main__":
    main()
