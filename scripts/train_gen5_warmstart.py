#!/usr/bin/env python3
"""Matched Multi-Mode Gen-5 0M SL Warmstart Builder (discrete90 vs factored8).

Collects ONE shared `/100.0`-migrated multi-mode dataset across 1v1, 2v2, and 3v3:
  - 1v1: 60% Nexto / 40% Element
  - 2v2: 60% Nexto / 40% Necto
  - 3v3: 60% Nexto / 40% Necto
(London, Chronos, and permanently held-out Ripple are intentionally EXCLUDED!)

For every collected frame, records BOTH exact 90-way (`probs90`) AND exact 29-bin (`probs29`)
teacher targets on the exact same observations, then trains BOTH `gen5_sl_d90_0m` (discrete90,
equivariant=True) and `gen5_sl_f8_0m` (factored8, equivariant=True) with identical EntityTx v2
(256/4/3/768), epochs, batch size, and AdamW cosine schedule — eliminating all warmstart
confounders for Phase 3 Gate 1 (Exp 1.4).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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
from rl.distill.teachers import DistillTeacher, build_m90_to_29
from rl.eval.bots import ACTION_TABLE_90
from rl.models import (
    FACTORED_OFFSETS,
    FACTORED_TOTAL_LOGITS,
    ActorCriticEntityTx,
    factored_active_axis_mask,
)
from rl.zoo import save_checkpoint_bundle
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, make_sim_group

DEFAULT_BANKS = {
    1: "data/kaggle_replays_v2/subgames_tactical_1v1.bin",
    2: "data/kaggle_replays/subgames_2v2.bin",
    3: "data/kaggle_replays/subgames_3v3.bin",
}

MODE_TEACHER_MIX: dict[int, list[tuple[str, float]]] = {
    1: [("nexto", 0.60), ("element", 0.40)],
    2: [("nexto", 0.60), ("necto", 0.40)],
    3: [("nexto", 0.60), ("necto", 0.40)],
}


def _collect_dual_targets(
    teacher: DistillTeacher,
    *,
    team_size: int,
    num_arenas: int,
    target_frames: int,
    seed: int,
    snap_path: Path,
    kickoff_weight: float,
    subgame_seconds: float,
    stoch_frac: float,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Collect shared observations + BOTH exact probs90 AND probs29 targets on identical states."""
    loaded, _ = load_snapshot_bank(str(snap_path))
    snaps = [s for s in loaded if s.num_blue == team_size and s.num_orange == team_size]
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
    if snaps:
        grp.push_snapshots(snaps)
        grp.set_setter_weights((kickoff_weight, 0.0, 1.0 - kickoff_weight))
    grp.reset_all()
    raw_buf = RawStateBuffers(grp, pin_memory=(device.type == "cuda"))

    ppa = 2 * team_size
    total_p = num_arenas * ppa
    arena_idx_t = torch.arange(total_p, dtype=torch.long, device=device) // ppa
    player_idx_t = torch.arange(total_p, dtype=torch.long, device=device) % ppa
    m90_to_29 = build_m90_to_29().to(device)
    rng = np.random.default_rng(seed)

    dyn_out = torch.empty((target_frames, 8, ENTITY_DIM), dtype=torch.float16)
    pad_out = torch.empty((target_frames, 34, 11), dtype=torch.float16)
    em_out = torch.empty((target_frames, 8), dtype=torch.uint8)
    am_out = torch.empty((target_frames, NUM_ACTIONS), dtype=torch.uint8)
    p90_out = torch.empty((target_frames, NUM_ACTIONS), dtype=torch.float16)
    p29_out = torch.empty((target_frames, FACTORED_TOTAL_LOGITS), dtype=torch.float16)
    collected = 0

    while collected < target_frames:
        raw_buf.capture(grp)
        raw_states = raw_buf.to_device(device)
        ent_cpu, em_cpu, am_cpu = buf.entities, buf.entity_mask, buf.action_mask

        if teacher.is_action90_native:
            out90 = teacher.denoised_targets(
                entities=ent_cpu, entity_mask=em_cpu, action_mask=am_cpu,
                raw_states=raw_states, arena_indices=arena_idx_t, player_indices=player_idx_t,
                target_action_space="discrete90", teacher_temp=1.0, return_logits90=True,
            )
            p90 = out90.target_probs.to(device)
            p29 = (p90 @ m90_to_29).cpu()
            p90_cpu = p90.cpu()
            exec_ctrls = np.array(out90.controls, dtype=np.float32, copy=True)
            if stoch_frac > 0.0 and out90.logits90 is not None:
                sel = rng.random(total_p) < stoch_frac
                if sel.any():
                    sp = torch.softmax(out90.logits90[sel] / 0.5, dim=-1)
                    exec_ctrls[sel] = ACTION_TABLE_90[torch.multinomial(sp, 1).squeeze(-1).numpy()]
        else:
            out29 = teacher.denoised_targets(
                entities=ent_cpu, entity_mask=em_cpu, action_mask=am_cpu,
                raw_states=raw_states, arena_indices=arena_idx_t, player_indices=player_idx_t,
                target_action_space="factored8", teacher_temp=1.0, return_logits90=True,
            )
            p29 = out29.target_probs
            assert out29.logits90 is not None
            p90_cpu = torch.softmax(out29.logits90.float(), dim=-1)
            exec_ctrls = np.array(out29.controls, dtype=np.float32, copy=True)
            if stoch_frac > 0.0:
                sel = rng.random(total_p) < stoch_frac
                if sel.any():
                    sp = torch.softmax(out29.logits90[sel] / 0.5, dim=-1)
                    exec_ctrls[sel] = ACTION_TABLE_90[torch.multinomial(sp, 1).squeeze(-1).numpy()]

        take = min(total_p, target_frames - collected)
        dyn_out[collected : collected + take] = ent_cpu[:take, :8, :].to(torch.float16)
        pad_out[collected : collected + take] = ent_cpu[:take, 8:42, :11].to(torch.float16)
        em_out[collected : collected + take] = em_cpu[:take, :8]
        am_out[collected : collected + take] = am_cpu[:take]
        p90_out[collected : collected + take] = p90_cpu[:take].to(torch.float16)
        p29_out[collected : collected + take] = p29[:take].to(torch.float16)
        collected += take

        buf.controls.copy_(torch.from_numpy(exec_ctrls))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()

    return {
        "dyn": dyn_out, "pads": pad_out, "em": em_out, "am": am_out,
        "probs90": p90_out, "probs29": p29_out,
    }


def _train_model(
    action_space: str,
    dyn_gpu: torch.Tensor,
    pad_gpu: torch.Tensor,
    em_gpu: torch.Tensor,
    am_gpu: torch.Tensor,
    tgt_gpu: torch.Tensor,
    val_gpu: tuple[torch.Tensor, ...],
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    out_bundle: Path,
    run_name: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mcfg = ModelConfig(
        entity_count=ENTITY_COUNT, entity_dim=ENTITY_DIM, num_actions=NUM_ACTIONS,
        action_space=action_space, d_model=256, n_heads=4, n_layers=3, ffn_dim=768,
        activation="silu", use_bf16=True, equivariant_x_mirror=True,
    )
    model = ActorCriticEntityTx(mcfg).to(device)
    for p in model.critic_trunk.parameters():
        p.requires_grad_(False)
    for p in model.critic_head.parameters():
        p.requires_grad_(False)
    actor_params = list(model.actor_trunk.parameters()) + list(model.actor_head.parameters())
    n = int(dyn_gpu.shape[0])
    opt = torch.optim.AdamW(actor_params, lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * math.ceil(n / batch_size)), eta_min=lr * 0.04)

    vdyn, vpad, vem, vam, vtgt = val_gpu
    is_f8 = action_space == "factored8"

    def _batch_loss(logits: torch.Tensor, p_tgt: torch.Tensor, dyn_b: torch.Tensor, am_b: torch.Tensor) -> torch.Tensor:
        lf = logits.float()
        if not is_f8:
            p = p_tgt.float()
            p = p / p.sum(-1, keepdim=True).clamp_min(1e-8)
            lq = F.log_softmax(lf, -1)
            lp = p.clamp_min(1e-8).log()
            kl = (p * (lp - lq)).sum(-1).mean()
            return 0.90 * kl + 0.10 * F.nll_loss(lq, p.argmax(-1))
        act_m = factored_active_axis_mask(dyn_b.float(), am_b)
        tot = torch.zeros((), dtype=torch.float32, device=lf.device)
        for k in range(8):
            s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
            pk = p_tgt[:, s:e].float()
            pk = pk / pk.sum(-1, keepdim=True).clamp_min(1e-8)
            lqk = F.log_softmax(lf[:, s:e], -1)
            lpk = pk.clamp_min(1e-8).log()
            kl_k = (pk * (lpk - lqk)).sum(-1)
            w = act_m[:, k].float()
            tot = tot + (kl_k * w).sum() / w.sum().clamp_min(1.0)
        return tot

    @torch.no_grad()
    def _eval_val() -> float:
        model.eval()
        vn = int(vdyn.shape[0])
        loss_s = 0.0
        for s in range(0, vn, 4096):
            e = min(s + 4096, vn)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg = model.actor_logits(vdyn[s:e], vem[s:e], vam[s:e], pads=vpad[s:e])
            loss_s += float(_batch_loss(lg, vtgt[s:e], vdyn[s:e], vam[s:e]).item()) * (e - s)
        return round(loss_s / vn, 4)

    best_v = 1e9
    best_sd = None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        tr_s = 0.0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model.actor_logits(dyn_gpu[idx], em_gpu[idx], am_gpu[idx], pads=pad_gpu[idx])
            loss = _batch_loss(logits, tgt_gpu[idx], dyn_gpu[idx], am_gpu[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            opt.step()
            sched.step()
            tr_s += float(loss.item()) * idx.numel()
        if ep in (1, epochs // 2, epochs) or (ep % 4 == 0):
            vl = _eval_val()
            if vl < best_v:
                best_v = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep in (1, epochs // 2, epochs):
                print(f"  [{action_space:10s}] ep {ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) | tr={tr_s/n:.4f} val={vl:.4f}", flush=True)

    if best_sd is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    meta = save_checkpoint_bundle(out_bundle, model, step=0, iteration=0, run_name=run_name)
    del model, opt, sched, best_sd
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return {"action_space": action_space, "frames": n, "val_loss": best_v, "wall_s": round(time.perf_counter() - t0, 1), "policy_hash": meta.policy_hash[:12]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build matched multi-mode Gen-5 0M warmstarts (d90 & f8)")
    ap.add_argument("--out-d90", default="runs/zoo_seeds/gen5_sl_d90_0m")
    ap.add_argument("--out-f8", default="runs/zoo_seeds/gen5_sl_f8_0m")
    ap.add_argument("--summary-out", default="runs/gen5_sl_warmstart/summary.json")
    ap.add_argument("--frames-per-mode", type=int, default=1500000)
    ap.add_argument("--val-frames-per-mode", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--num-arenas", type=int, default=128)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Nexto/Necto TorchScript runs on CPU: 16 threads gives ~4.1x faster collection (22k vs 5.5k fps)
    torch.set_num_threads(min(16, max(4, (os.cpu_count() or 8) // 2)))
    print(f"=== Matched Gen-5 Multi-Mode 0M Warmstart Builder (device={device}, {args.frames_per_mode:,}/mode) ===", flush=True)
    teachers = {
        name: DistillTeacher(name, device=device, repo_root=REPO_ROOT)
        for name in ("nexto", "necto", "element")
    }

    t0 = time.perf_counter()
    tr_parts, va_parts = [], []
    for ts, mix in MODE_TEACHER_MIX.items():
        bank = REPO_ROOT / DEFAULT_BANKS[ts]
        n_ar = max(16, args.num_arenas // ts)
        for t_name, frac in mix:
            tf = int(round(args.frames_per_mode * frac))
            vf = int(round(args.val_frames_per_mode * frac))
            tc = time.perf_counter()
            tr_parts.append(
                _collect_dual_targets(
                    teachers[t_name], team_size=ts, num_arenas=n_ar, target_frames=tf,
                    seed=20268000 + ts * 100 + hash(t_name) % 97, snap_path=bank,
                    kickoff_weight=0.35, subgame_seconds=20.0, stoch_frac=0.12, device=device,
                )
            )
            va_parts.append(
                _collect_dual_targets(
                    teachers[t_name], team_size=ts, num_arenas=max(16, n_ar // 2), target_frames=vf,
                    seed=20269000 + ts * 100 + hash(t_name) % 97, snap_path=bank,
                    kickoff_weight=0.35, subgame_seconds=20.0, stoch_frac=0.0, device=device,
                )
            )
            print(f"  Collected {ts}v{ts} {t_name:7s}: {tf:,} tr + {vf:,} val in {time.perf_counter()-tc:.1f}s", flush=True)

    del teachers
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dyn_gpu = torch.cat([p["dyn"] for p in tr_parts], 0).to(device)
    pad_gpu = torch.cat([p["pads"] for p in tr_parts], 0).to(device)
    em_gpu = torch.cat([p["em"] for p in tr_parts], 0).to(device)
    am_gpu = torch.cat([p["am"] for p in tr_parts], 0).to(device)
    p90_gpu = torch.cat([p["probs90"] for p in tr_parts], 0).to(device)
    p29_cpu = torch.cat([p["probs29"] for p in tr_parts], 0)
    del tr_parts

    vdyn = torch.cat([p["dyn"] for p in va_parts], 0).to(device)
    vpad = torch.cat([p["pads"] for p in va_parts], 0).to(device)
    vem = torch.cat([p["em"] for p in va_parts], 0).to(device)
    vam = torch.cat([p["am"] for p in va_parts], 0).to(device)
    vp90 = torch.cat([p["probs90"] for p in va_parts], 0).to(device)
    vp29 = torch.cat([p["probs29"] for p in va_parts], 0).to(device)
    del va_parts
    gc.collect()

    print(f"Total matched dataset: {dyn_gpu.shape[0]:,} train + {vdyn.shape[0]:,} val frames (collected in {time.perf_counter()-t0:.1f}s)", flush=True)

    res_d90 = _train_model(
        "discrete90", dyn_gpu, pad_gpu, em_gpu, am_gpu, p90_gpu, (vdyn, vpad, vem, vam, vp90),
        device=device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        out_bundle=Path(args.out_d90), run_name="gen5-sl-d90-0m",
    )
    del p90_gpu, vp90
    if device.type == "cuda":
        torch.cuda.empty_cache()

    p29_gpu = p29_cpu.to(device)
    del p29_cpu
    res_f8 = _train_model(
        "factored8", dyn_gpu, pad_gpu, em_gpu, am_gpu, p29_gpu, (vdyn, vpad, vem, vam, vp29),
        device=device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        out_bundle=Path(args.out_f8), run_name="gen5-sl-f8-0m",
    )

    out_s = Path(args.summary_out)
    out_s.parent.mkdir(parents=True, exist_ok=True)
    out_s.write_text(json.dumps({"d90": res_d90, "f8": res_f8, "wall_s": round(time.perf_counter() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"=== GEN5_MATCHED_WARMSTARTS_COMPLETE ({out_s}) ===", flush=True)


if __name__ == "__main__":
    main()
