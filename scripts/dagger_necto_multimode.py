#!/usr/bin/env python3
"""3-Round Exact-Distribution (Soft-KL) Multi-Mode DAgger on necto_mixed_3x.

Warm-starts from /workspace/runs/multimode_necto/bundles/necto_mixed_3x (EntityTx-Small)
and runs 3 rounds of multi-mode (1v1 / 2v2 / 3v3) DAgger using Necto's exact native
5-head probability distribution (derived directly from Necto's raw logits -> analytical
factored-8 target marginals) via exact forward KL(p_necto || p_student).

Evaluates Round 0 baseline and DAgger R1/R2/R3 against Real Necto in 1v1, 2v2, and 3v3
under greedy (matching Real Necto's argmax), low-temp (T=0.3), and stochastic (T=1.0).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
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
    factored_active_axis_mask,
    factored_bins_to_controls,
    greedy_factored_controls,
)
from rl.zoo import load_checkpoint_bundle, save_checkpoint_bundle
from scripts.sl_warmstart import _reconstruct_amask_probe
from sim_core import ENTITY_COUNT, ENTITY_DIM, TERMINAL_NORMAL, make_sim_group


@torch.no_grad()
def necto_batch_dist_and_ctrls(
    necto: NectoBot,
    arena_states: list[dict[str, Any]],
    player_indices: list[int],
) -> tuple[torch.Tensor, np.ndarray]:
    """Return Necto's exact 12-float 5-head probabilities (3+3+2+2+2) and argmax controls8."""
    qs, kvs, ms = [], [], []
    for st, pidx in zip(arena_states, player_indices):
        pa = np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
        q, kv, m = necto.build_obs(st, pidx, prev_action=pa)
        qs.append(q)
        kvs.append(kv)
        ms.append(m)
    out, _ = necto.actor((torch.cat(qs, dim=0), torch.cat(kvs, dim=0), torch.cat(ms, dim=0)))
    bsz = len(arena_states)
    h0 = out[0].reshape(bsz, 3)
    h1 = out[1].reshape(bsz, 3)
    h2 = out[2].reshape(bsz, 2)
    h3 = out[3].reshape(bsz, 2)
    h4 = out[4].reshape(bsz, 2)

    p0 = torch.softmax(h0, dim=-1)
    p1 = torch.softmax(h1, dim=-1)
    p2 = torch.softmax(h2, dim=-1)
    p3 = torch.softmax(h3, dim=-1)
    p4 = torch.softmax(h4, dim=-1)
    probs12 = torch.cat([p0, p1, p2, p3, p4], dim=-1).cpu()

    a0 = h0.argmax(dim=-1).cpu().numpy()
    a1 = h1.argmax(dim=-1).cpu().numpy()
    a2 = h2.argmax(dim=-1).cpu().numpy()
    a3 = h3.argmax(dim=-1).cpu().numpy()
    a4 = h4.argmax(dim=-1).cpu().numpy()
    th = (a0 - 1).astype(np.float32)
    st_v = (a1 - 1).astype(np.float32)
    ju = a2.astype(np.float32)
    bo = a3.astype(np.float32)
    hb = a4.astype(np.float32)
    ctrls = np.stack([th, st_v, th, st_v * (1.0 - hb), st_v * hb, ju, bo, hb], axis=-1)
    return probs12, ctrls


def _embed_3_to_5(p3: torch.Tensor) -> torch.Tensor:
    """Embed 3-bin {-1, 0, +1} probabilities into factored8's 5-bin {-1, -0.5, 0, +0.5, +1}."""
    z = torch.zeros_like(p3[:, 0:1])
    return torch.cat([p3[:, 0:1], z, p3[:, 1:2], z, p3[:, 2:3]], dim=-1)


def expand_necto_probs12_to_factored8(probs12: torch.Tensor) -> list[torch.Tensor]:
    """Expand Necto's 5-head probabilities (3+3+2+2+2) into exact factored8 (3,5,5,5,5,2,2,2) marginals."""
    p0 = probs12[:, 0:3]
    p1 = probs12[:, 3:6]
    p2 = probs12[:, 6:8]
    p3 = probs12[:, 8:10]
    p4 = probs12[:, 10:12]
    p_hb0 = p4[:, 0:1]
    p_hb1 = p4[:, 1:2]

    p_yaw3 = torch.cat(
        [
            p_hb0 * p1[:, 0:1],
            p_hb1 + p_hb0 * p1[:, 1:2],
            p_hb0 * p1[:, 2:3],
        ],
        dim=-1,
    )
    p_rol3 = torch.cat(
        [
            p_hb1 * p1[:, 0:1],
            p_hb0 + p_hb1 * p1[:, 1:2],
            p_hb1 * p1[:, 2:3],
        ],
        dim=-1,
    )
    return [
        p0,
        _embed_3_to_5(p1),
        _embed_3_to_5(p0),
        _embed_3_to_5(p_yaw3),
        _embed_3_to_5(p_rol3),
        p2,
        p3,
        p4,
    ]


def _student_act_batch(
    student: ActorCriticEntityTx,
    ent: torch.Tensor,
    emask: torch.Tensor,
    amask: torch.Tensor,
    *,
    temperature: float = 0.0,
) -> np.ndarray:
    """Run student EntityTx on a batch of cars; temperature <= 0 => deterministic greedy."""
    with torch.no_grad():
        logits = student.actor_logits(ent, emask, amask)
        if temperature <= 0.0:
            _, ctrls = greedy_factored_controls(logits)
            return ctrls.cpu().numpy().astype(np.float32)

        bins_list = []
        for h_idx in range(8):
            s, e = FACTORED_OFFSETS[h_idx], FACTORED_OFFSETS[h_idx + 1]
            h_log = logits[:, s:e].float() / float(temperature)
            probs = torch.softmax(h_log, dim=-1)
            bins_list.append(torch.multinomial(probs, num_samples=1).squeeze(-1))
        bins = torch.stack(bins_list, dim=-1)
        return factored_bins_to_controls(bins).cpu().numpy().astype(np.float32)


def _collect_soft_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Collect either Round-0 Necto self-play OR DAgger (student drives, Necto labels exact probs12)."""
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
    student_bundle = payload["student_bundle"]  # None => Round 0 pure Necto self-play
    vs_teacher = bool(payload["vs_teacher"])  # True => Blue=Student, Orange=Real Necto; False => Student vs Student
    stoch_frac = float(payload["stoch_frac"])  # Fraction of arenas sampled with T=0.7 vs greedy

    t0 = time.perf_counter()
    necto = NectoBot(repo_root / "third_party_bots" / "necto" / "necto-model.pt", device="cpu")
    student = None
    if student_bundle:
        student, _, _ = load_checkpoint_bundle(student_bundle, device="cpu", load_train_state=False)
        student.eval()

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

    # Which local player indices are recorded (student cars in DAgger, all cars in R0/self-play)
    if student is not None and vs_teacher:
        rec_local = list(range(team_size))  # Blue team = Student
        opp_local = list(range(team_size, p_per_arena))  # Orange team = Real Necto
    else:
        rec_local = list(range(p_per_arena))
        opp_local = []

    rec_per_step = num_arenas * len(rec_local)
    n_steps = max(1, math.ceil(target_frames / rec_per_step))
    total = n_steps * rec_per_step

    ent_out = torch.empty((total, ENTITY_COUNT, ENTITY_DIM), dtype=torch.bfloat16)
    emask_out = torch.empty((total, ENTITY_COUNT), dtype=torch.uint8)
    allow_jump_out = torch.empty((total,), dtype=torch.uint8)
    probs12_out = torch.empty((total, 12), dtype=torch.bfloat16)

    # Precompute flat indices for recorded cars (and greedy vs stochastic subsets)
    rec_flat = [a * p_per_arena + lp for a in range(num_arenas) for lp in rec_local]
    rec_flat_t = torch.tensor(rec_flat, dtype=torch.long)
    n_stoch_arenas = int(round(num_arenas * stoch_frac))
    greedy_arenas = set(range(n_stoch_arenas, num_arenas))

    rec_greedy_idx = [i for i, a in enumerate(range(num_arenas)) for _ in rec_local if a in greedy_arenas]
    rec_stoch_idx = [i for i, a in enumerate(range(num_arenas)) for _ in rec_local if a not in greedy_arenas]
    # Note: above list comp is wrong index if len(rec_local) > 1; compute cleanly:
    rec_greedy_pos = [idx for idx, f in enumerate(rec_flat) if (f // p_per_arena) in greedy_arenas]
    rec_stoch_pos = [idx for idx, f in enumerate(rec_flat) if (f // p_per_arena) not in greedy_arenas]
    del rec_greedy_idx, rec_stoch_idx

    cursor = 0
    arena_ids = list(range(num_arenas))
    agree_hits = 0
    agree_total = 0

    for _ in range(n_steps):
        states = [grp.get_arena_state(a) for a in arena_ids]

        # Query Real Necto for teacher probabilities on recorded cars (and controls on opponent cars if vs_teacher)
        q_states: list[dict[str, Any]] = []
        q_lps: list[int] = []
        for a, st in enumerate(states):
            for lp in rec_local:
                q_states.append(st)
                q_lps.append(lp)
            for lp in opp_local:
                q_states.append(st)
                q_lps.append(lp)

        all_probs12, all_t_ctrls = necto_batch_dist_and_ctrls(necto, q_states, q_lps)

        # Split teacher outputs into recorded vs opponent slices
        rec_probs_list = []
        rec_t_ctrls_list = []
        opp_t_ctrls_list = []
        pos = 0
        for _a in range(num_arenas):
            nr = len(rec_local)
            no = len(opp_local)
            rec_probs_list.append(all_probs12[pos : pos + nr])
            rec_t_ctrls_list.append(all_t_ctrls[pos : pos + nr])
            pos += nr
            if no > 0:
                opp_t_ctrls_list.append(all_t_ctrls[pos : pos + no])
                pos += no

        rec_probs12 = torch.cat(rec_probs_list, dim=0)
        rec_t_ctrls = np.concatenate(rec_t_ctrls_list, axis=0)

        # Save observation + exact Necto probabilities BEFORE stepping
        end = cursor + rec_per_step
        ent_out[cursor:end] = buf.entities[rec_flat_t].to(torch.bfloat16)
        emask_out[cursor:end] = buf.entity_mask[rec_flat_t]
        allow_jump_out[cursor:end] = buf.action_mask[rec_flat_t, ACTION90_JUMP_PROBE_IDX]
        probs12_out[cursor:end] = rec_probs12.to(torch.bfloat16)
        cursor = end

        # Compute controls to execute in RocketSim
        exec_ctrls = np.zeros((total_players, 8), dtype=np.float32)
        if student is None:
            # Round 0: teacher drives all cars
            exec_ctrls[rec_flat] = rec_t_ctrls
        else:
            ent_r = buf.entities[rec_flat_t]
            em_r = buf.entity_mask[rec_flat_t]
            am_r = buf.action_mask[rec_flat_t]
            stu_ctrls = np.zeros((rec_per_step, 8), dtype=np.float32)
            if rec_greedy_pos:
                gp = torch.tensor(rec_greedy_pos, dtype=torch.long)
                stu_ctrls[rec_greedy_pos] = _student_act_batch(
                    student, ent_r[gp], em_r[gp], am_r[gp], temperature=0.0
                )
                # Track exact 8-axis greedy match vs Necto on greedy slice
                eq = np.all(np.abs(stu_ctrls[rec_greedy_pos] - rec_t_ctrls[rec_greedy_pos]) < 0.25, axis=-1)
                agree_hits += int(eq.sum())
                agree_total += int(eq.shape[0])
            if rec_stoch_pos:
                sp = torch.tensor(rec_stoch_pos, dtype=torch.long)
                stu_ctrls[rec_stoch_pos] = _student_act_batch(
                    student, ent_r[sp], em_r[sp], am_r[sp], temperature=0.7
                )
            exec_ctrls[rec_flat] = stu_ctrls

        if opp_local:
            opp_flat = [a * p_per_arena + lp for a in range(num_arenas) for lp in opp_local]
            exec_ctrls[opp_flat] = np.concatenate(opp_t_ctrls_list, axis=0)

        buf.controls.copy_(torch.from_numpy(exec_ctrls))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()

    out_shard.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "entities": ent_out,
            "entity_mask": emask_out,
            "allow_jump": allow_jump_out,
            "probs12": probs12_out,
        },
        out_shard,
    )
    wall_s = time.perf_counter() - t0
    return {
        "shard": str(out_shard),
        "team_size": team_size,
        "frames": total,
        "wall_s": round(wall_s, 2),
        "fps": round(total / max(wall_s, 1e-6), 1),
        "vs_teacher": vs_teacher,
        "exact8_agree": round(agree_hits / max(agree_total, 1), 4) if agree_total > 0 else None,
    }


def collect_mode_soft(
    pool: concurrent.futures.ProcessPoolExecutor,
    *,
    tag: str,
    team_size: int,
    total_frames: int,
    work_dir: Path,
    snap_path: str | None,
    kickoff_weight: float,
    subgame_seconds: float,
    workers: int,
    arenas_per_worker: int,
    base_seed: int,
    student_bundle: str | None,
    stoch_frac: float,
) -> list[dict[str, Any]]:
    per_w = max(1, math.ceil(total_frames / workers))
    payloads = []
    for wi in range(workers):
        # In DAgger, half the workers play Student vs Real Necto, half play Student vs Student
        vs_t = (student_bundle is not None) and (wi % 2 == 0)
        payloads.append(
            {
                "repo_root": str(REPO_ROOT),
                "team_size": team_size,
                "num_arenas": arenas_per_worker,
                "target_frames": per_w,
                "seed": base_seed + wi * 1009,
                "snapshot_bank": snap_path,
                "kickoff_weight": kickoff_weight,
                "subgame_seconds": subgame_seconds,
                "out_shard": str(work_dir / f"{tag}_w{wi:02d}.pt"),
                "student_bundle": student_bundle,
                "vs_teacher": vs_t,
                "stoch_frac": stoch_frac,
            }
        )
    futs = [pool.submit(_collect_soft_worker, p) for p in payloads]
    return [f.result() for f in futs]


def load_soft_shards(paths: list[str], cap: int | None = None) -> dict[str, torch.Tensor]:
    parts = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    out = {k: torch.cat([d[k] for d in parts], dim=0) for k in ("entities", "entity_mask", "allow_jump", "probs12")}
    if cap is not None and out["entities"].shape[0] > cap:
        n = out["entities"].shape[0]
        idx = torch.randperm(n)[:cap]
        out = {k: v[idx].contiguous() for k, v in out.items()}
    return out


def compute_soft_kl_loss(
    logits: torch.Tensor,
    probs12: torch.Tensor,
    ent: torch.Tensor,
    allow_jump: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact forward KL(p_necto || p_student) summed over active factored8 heads."""
    amask = _reconstruct_amask_probe(allow_jump)
    active = factored_active_axis_mask(ent, amask)  # (B, 8)
    targets = expand_necto_probs12_to_factored8(probs12.float())

    kl_sum = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32)
    ce_sum = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32)
    agree_all = torch.ones(logits.shape[0], device=logits.device, dtype=torch.bool)
    head_accs: list[float] = []

    for h_idx in range(8):
        s, e = FACTORED_OFFSETS[h_idx], FACTORED_OFFSETS[h_idx + 1]
        t_p = targets[h_idx].clamp_min(0.0)
        t_p = t_p / t_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        log_q = F.log_softmax(logits[:, s:e].float(), dim=-1).clamp_min(-100.0)
        log_p = torch.log(t_p.clamp_min(1e-8))
        pos = t_p > 1e-8
        m = active[:, h_idx]
        kl_h = torch.where(pos, t_p * (log_p - log_q), torch.zeros_like(t_p)).sum(dim=-1)
        ce_h = torch.where(pos, -t_p * log_q, torch.zeros_like(t_p)).sum(dim=-1)
        kl_sum = kl_sum + kl_h * m
        ce_sum = ce_sum + ce_h * m

        pred = logits[:, s:e].argmax(dim=-1)
        t_arg = t_p.argmax(dim=-1)
        hit = (pred == t_arg) | (m < 0.5)
        agree_all = agree_all & hit
        m_sum = m.sum().clamp_min(1.0)
        head_accs.append(float(((pred == t_arg).float() * m).sum().item() / m_sum.item()))

    loss = kl_sum.mean()
    stats = {
        "kl": float(loss.item()),
        "soft_ce": float(ce_sum.mean().item()),
        "mean_head_acc": float(np.mean(head_accs)),
        "exact8_acc": float(agree_all.float().mean().item()),
        "jump_acc": float(head_accs[5]),
        "boost_acc": float(head_accs[6]),
    }
    return loss, stats


@torch.no_grad()
def evaluate_soft_val(
    model: ActorCriticEntityTx,
    val_by_mode: dict[str, dict[str, torch.Tensor]],
    device: torch.device,
    batch_size: int = 4096,
) -> dict[str, dict[str, float]]:
    model.eval()
    out: dict[str, dict[str, float]] = {}
    for mode_name, vd in val_by_mode.items():
        n = vd["entities"].shape[0]
        kl_tot = 0.0
        ce_tot = 0.0
        mh_tot = 0.0
        ex_tot = 0.0
        j_tot = 0.0
        b_tot = 0.0
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            ent = vd["entities"][s:e].to(device=device, dtype=torch.float32)
            em = vd["entity_mask"][s:e].to(device=device)
            aj = vd["allow_jump"][s:e].to(device=device)
            am = _reconstruct_amask_probe(aj)
            p12 = vd["probs12"][s:e].to(device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model.actor_logits(ent, em, am)
            _, st = compute_soft_kl_loss(logits, p12, ent, aj)
            w = e - s
            kl_tot += st["kl"] * w
            ce_tot += st["soft_ce"] * w
            mh_tot += st["mean_head_acc"] * w
            ex_tot += st["exact8_acc"] * w
            j_tot += st["jump_acc"] * w
            b_tot += st["boost_acc"] * w
        out[mode_name] = {
            "kl": round(kl_tot / n, 4),
            "soft_ce": round(ce_tot / n, 4),
            "mean_head_acc": round(mh_tot / n, 4),
            "exact8_acc": round(ex_tot / n, 4),
            "jump_acc": round(j_tot / n, 4),
            "boost_acc": round(b_tot / n, 4),
        }
    return out


def train_soft_kl_round(
    model: ActorCriticEntityTx,
    shards: list[str],
    val_by_mode: dict[str, dict[str, torch.Tensor]],
    *,
    out_bundle: Path,
    round_idx: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    data = load_soft_shards(shards)
    n = data["entities"].shape[0]
    for p in model.critic_trunk.parameters():
        p.requires_grad_(False)
    for p in model.critic_head.parameters():
        p.requires_grad_(False)
    actor_params = list(model.actor_trunk.parameters()) + list(model.actor_head.parameters())
    opt_kw: dict[str, Any] = {"lr": lr, "weight_decay": 1e-4}
    if device.type == "cuda":
        opt_kw["fused"] = True
    opt = torch.optim.AdamW(actor_params, **opt_kw)
    total_steps = max(1, epochs * math.ceil(n / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.08)

    epoch_logs = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        tr_kl = 0.0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            ent = data["entities"][idx].to(device=device, dtype=torch.float32)
            em = data["entity_mask"][idx].to(device=device)
            aj = data["allow_jump"][idx].to(device=device)
            am = _reconstruct_amask_probe(aj)
            p12 = data["probs12"][idx].to(device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model.actor_logits(ent, em, am)
            loss, _ = compute_soft_kl_loss(logits, p12, ent, aj)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            opt.step()
            sched.step()
            tr_kl += float(loss.item()) * idx.numel()
        v = evaluate_soft_val(model, val_by_mode, device)
        epoch_logs.append({"epoch": ep, "train_kl": round(tr_kl / n, 4), "val": v})

    meta = save_checkpoint_bundle(
        out_bundle,
        model,
        step=round_idx,
        iteration=round_idx,
        run_name=f"necto-mixed-3x-dagger-kl-r{round_idx}",
    )
    wall_s = round(time.perf_counter() - t0, 1)
    del data
    gc.collect()
    return {
        "round": round_idx,
        "bundle": str(out_bundle),
        "policy_hash": meta.policy_hash[:12],
        "train_frames": n,
        "wall_s": wall_s,
        "val_by_mode": epoch_logs[-1]["val"],
        "epochs": epoch_logs,
    }


def _eval_game_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Run one side-swapped NvN match between Student (with temperature) and Real Necto."""
    torch.set_num_threads(1)
    repo_root = Path(payload["repo_root"])
    team_size = int(payload["team_size"])
    bundle_a = str(payload["bundle_a"])
    temp_a = float(payload["temp_a"])  # <=0 => deterministic greedy; >0 => stochastic with temperature
    seed = int(payload["seed"])
    swap = bool(payload["swap"])
    reg_s = float(payload["regulation_seconds"])

    stu_pol = EntityTxPolicy(bundle_a, device="cpu", deterministic=(temp_a <= 0.0))
    nectos = [NectoBot(repo_root / "third_party_bots" / "necto" / "necto-model.pt", device="cpu") for _ in range(team_size)]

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
    for nb in nectos:
        nb.reset()

    p_per_arena = 2 * team_size
    blue_is_stu = not swap
    reg_steps = max(1, int(round(reg_s * 15.0)))

    stu_goals = 0
    tea_goals = 0
    stu_ko_goals = 0
    tea_ko_goals = 0
    steps_since_ko = 0

    for _step in range(reg_steps):
        st = grp.get_arena_state(0)
        ctrls = np.zeros((p_per_arena, 8), dtype=np.float32)
        for lp in range(p_per_arena):
            is_blue = lp < team_size
            slot = lp if is_blue else (lp - team_size)
            is_stu_car = (is_blue and blue_is_stu) or ((not is_blue) and (not blue_is_stu))
            if is_stu_car:
                if temp_a <= 0.0:
                    ctrls[lp] = policy_act_controls(
                        stu_pol, st, lp, buf.entities[lp], buf.entity_mask[lp], buf.action_mask[lp]
                    )
                else:
                    c1 = _student_act_batch(
                        stu_pol.model,
                        buf.entities[lp : lp + 1],
                        buf.entity_mask[lp : lp + 1],
                        buf.action_mask[lp : lp + 1],
                        temperature=temp_a,
                    )
                    ctrls[lp] = c1[0]
            else:
                ctrls[lp] = nectos[slot].act_controls(
                    st, lp, buf.entities[lp], buf.entity_mask[lp], buf.action_mask[lp]
                )
        buf.controls.copy_(torch.from_numpy(ctrls))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()
        steps_since_ko += 1
        if int(buf.terminals[0].item()) == TERMINAL_NORMAL:
            r0 = float(buf.rewards[0, 0].item())
            is_ko = steps_since_ko <= 75  # <= 5.0s after kickoff
            if r0 > 0:
                if blue_is_stu:
                    stu_goals += 1
                    stu_ko_goals += int(is_ko)
                else:
                    tea_goals += 1
                    tea_ko_goals += int(is_ko)
            elif r0 < 0:
                if blue_is_stu:
                    tea_goals += 1
                    tea_ko_goals += int(is_ko)
                else:
                    stu_goals += 1
                    stu_ko_goals += int(is_ko)
            steps_since_ko = 0
            for nb in nectos:
                nb.reset()

    pts = 1.0 if stu_goals > tea_goals else (0.5 if stu_goals == tea_goals else 0.0)
    return {
        "pts": pts,
        "stu_goals": stu_goals,
        "tea_goals": tea_goals,
        "stu_ko_goals": stu_ko_goals,
        "tea_ko_goals": tea_ko_goals,
    }


def eval_vs_real_necto(
    pool: concurrent.futures.ProcessPoolExecutor,
    *,
    bundle: Path,
    team_size: int,
    temp: float,
    seed_pairs: int,
    regulation_seconds: float,
    base_seed: int,
) -> dict[str, Any]:
    payloads = []
    for p in range(seed_pairs):
        for sw in (False, True):
            payloads.append(
                {
                    "repo_root": str(REPO_ROOT),
                    "team_size": team_size,
                    "bundle_a": str(bundle),
                    "temp_a": float(temp),
                    "seed": base_seed + p * 7919,
                    "swap": sw,
                    "regulation_seconds": regulation_seconds,
                }
            )
    futs = [pool.submit(_eval_game_worker, pl) for pl in payloads]
    res = [f.result() for f in futs]
    n = len(res)
    pts = sum(r["pts"] for r in res)
    wr = pts / n
    se = math.sqrt(max(wr * (1.0 - wr), 1e-4) / n)
    sg = sum(r["stu_goals"] for r in res)
    tg = sum(r["tea_goals"] for r in res)
    sko = sum(r["stu_ko_goals"] for r in res)
    tko = sum(r["tea_ko_goals"] for r in res)
    return {
        "mode": f"{team_size}v{team_size}",
        "temp": temp,
        "games": n,
        "points": round(pts, 1),
        "winrate": round(wr, 4),
        "se": round(se, 4),
        "goals_for": sg,
        "goals_against": tg,
        "ko_for": sko,
        "open_for": sg - sko,
        "ko_against": tko,
        "open_against": tg - tko,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="3-round exact-distribution (Soft-KL) DAgger on necto_mixed_3x")
    ap.add_argument("--init-bundle", type=str, required=True, help="Starting necto_mixed_3x bundle directory")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--work-dir", type=str, default="/tmp/dagger_necto_3x_shards")
    ap.add_argument("--subgames-dir", type=str, default="/workspace/data/kaggle_replays")
    ap.add_argument("--base-frames-per-mode", type=int, default=600_000, help="Fresh R0 soft-dist frames per mode")
    ap.add_argument("--dagger-frames-per-mode", type=int, default=400_000, help="DAgger frames per mode per round")
    ap.add_argument("--val-frames-per-mode", type=int, default=50_000)
    ap.add_argument("--dagger-rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--arenas-per-worker", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--stoch-frac", type=float, default=0.25)
    ap.add_argument("--eval-pairs", type=int, default=8, help="8 pairs = 16 side-swapped games per mode")
    ap.add_argument("--regulation-seconds", type=float, default=180.0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.base_frames_per_mode = 2400
        args.dagger_frames_per_mode = 1600
        args.val_frames_per_mode = 600
        args.dagger_rounds = 2
        args.workers = 2
        args.arenas_per_worker = 2
        args.epochs = 2
        args.batch_size = 256
        args.eval_pairs = 1
        args.regulation_seconds = 10.0

    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    sub_dir = Path(args.subgames_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    snaps = {}
    for ts in (1, 2, 3):
        p = sub_dir / f"subgames_{ts}v{ts}.bin"
        snaps[ts] = str(p) if p.is_file() else None

    ctx = multiprocessing.get_context("spawn")
    summary: dict[str, Any] = {
        "init_bundle": args.init_bundle,
        "config": vars(args),
        "rounds": [],
        "evals_vs_real_necto": {},
    }

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        # 1) Collect held-out soft-dist validation sets + fresh R0 soft-dist base shards (1v1, 2v2, 3v3)
        print("\n=== Step 1: Collecting Exact-Distribution Soft Validation & R0 Base Shards ===", flush=True)
        val_by_mode: dict[str, dict[str, torch.Tensor]] = {}
        all_train_shards: list[str] = []

        for ts in (1, 2, 3):
            mode = f"{ts}v{ts}"
            v_stats = collect_mode_soft(
                pool,
                tag=f"val_{mode}",
                team_size=ts,
                total_frames=args.val_frames_per_mode,
                work_dir=work_dir,
                snap_path=snaps[ts],
                kickoff_weight=0.5,
                subgame_seconds=15.0,
                workers=args.workers,
                arenas_per_worker=args.arenas_per_worker,
                base_seed=90000 + ts * 10000,
                student_bundle=None,
                stoch_frac=0.0,
            )
            val_by_mode[mode] = load_soft_shards([s["shard"] for s in v_stats], cap=args.val_frames_per_mode)

            b_stats = collect_mode_soft(
                pool,
                tag=f"r0_base_{mode}",
                team_size=ts,
                total_frames=args.base_frames_per_mode,
                work_dir=work_dir,
                snap_path=snaps[ts],
                kickoff_weight=0.5,
                subgame_seconds=15.0,
                workers=args.workers,
                arenas_per_worker=args.arenas_per_worker,
                base_seed=10000 + ts * 10000,
                student_bundle=None,
                stoch_frac=0.0,
            )
            all_train_shards.extend([s["shard"] for s in b_stats])
            tot_f = sum(s["frames"] for s in b_stats)
            tot_fps = sum(s["fps"] for s in b_stats)
            print(f"  R0 soft base {mode}: {tot_f:,}f @ {tot_fps:,.0f} fps (snap={snaps[ts]})", flush=True)

        # 2) Load starting necto_mixed_3x model and evaluate R0 baseline (val KL + H2H vs Real Necto)
        model, init_meta, _ = load_checkpoint_bundle(args.init_bundle, device=device, load_train_state=False)
        r0_val = evaluate_soft_val(model, val_by_mode, device)
        print(
            f"\n=== Round 0 Baseline (necto_mixed_3x, hash={init_meta.policy_hash[:12]}) ===\n"
            f"  Val KL: 1v1={r0_val['1v1']['kl']:.4f} (ex8={r0_val['1v1']['exact8_acc']:.3f}) | "
            f"2v2={r0_val['2v2']['kl']:.4f} (ex8={r0_val['2v2']['exact8_acc']:.3f}) | "
            f"3v3={r0_val['3v3']['kl']:.4f} (ex8={r0_val['3v3']['exact8_acc']:.3f})",
            flush=True,
        )
        summary["r0_baseline_val"] = r0_val

        # Evaluate R0 baseline greedy vs Real Necto in 1v1, 2v2, 3v3
        for ts in (1, 2, 3):
            key = f"r0_greedy_{ts}v{ts}"
            ev = eval_vs_real_necto(
                pool,
                bundle=Path(args.init_bundle),
                team_size=ts,
                temp=0.0,
                seed_pairs=args.eval_pairs,
                regulation_seconds=args.regulation_seconds,
                base_seed=500000 + ts * 1000,
            )
            summary["evals_vs_real_necto"][key] = ev
            print(
                f"  {key:24s}: wr={ev['winrate']*100:5.1f}% ± {ev['se']*100:4.1f}% "
                f"(pts={ev['points']:4.1f}/{ev['games']}, goals={ev['goals_for']}-{ev['goals_against']}, "
                f"ko={ev['ko_for']}-{ev['ko_against']}, open={ev['open_for']}-{ev['open_against']})",
                flush=True,
            )

        current_bundle = Path(args.init_bundle)

        # 3) Run 3 Rounds of Soft-KL Multi-Mode DAgger
        for r in range(1, args.dagger_rounds + 1):
            print(f"\n=== DAgger Round {r}/{args.dagger_rounds} (Exact-Distribution Soft KL) ===", flush=True)
            col_logs: dict[str, Any] = {}
            for ts in (1, 2, 3):
                mode = f"{ts}v{ts}"
                d_stats = collect_mode_soft(
                    pool,
                    tag=f"dagger_r{r}_{mode}",
                    team_size=ts,
                    total_frames=args.dagger_frames_per_mode,
                    work_dir=work_dir,
                    snap_path=snaps[ts],
                    kickoff_weight=0.5,
                    subgame_seconds=15.0,
                    workers=args.workers,
                    arenas_per_worker=args.arenas_per_worker,
                    base_seed=100000 * r + ts * 10000,
                    student_bundle=str(current_bundle),
                    stoch_frac=args.stoch_frac,
                )
                all_train_shards.extend([s["shard"] for s in d_stats])
                col_logs[mode] = d_stats
                tot_f = sum(s["frames"] for s in d_stats)
                tot_fps = sum(s["fps"] for s in d_stats)
                agrees = [s["exact8_agree"] for s in d_stats if s["exact8_agree"] is not None]
                ag_str = f"{np.mean(agrees)*100:.1f}%" if agrees else "n/a"
                print(
                    f"  Collect R{r} {mode}: {tot_f:,}f @ {tot_fps:,.0f} fps | online exact8_agree={ag_str}",
                    flush=True,
                )

            round_bundle = out_dir / "bundles" / f"necto_mixed_3x_dagger_kl_r{r}"
            # Decay LR gently across DAgger rounds
            round_lr = args.lr * (0.8 ** (r - 1))
            tr = train_soft_kl_round(
                model,
                all_train_shards,
                val_by_mode,
                out_bundle=round_bundle,
                round_idx=r,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=round_lr,
                device=device,
            )
            tr["collection"] = col_logs
            summary["rounds"].append(tr)
            current_bundle = round_bundle

            v = tr["val_by_mode"]
            print(
                f"  Train R{r}: frames={tr['train_frames']:,} wall={tr['wall_s']}s | "
                f"KL 1v1={v['1v1']['kl']:.4f} (ex8={v['1v1']['exact8_acc']:.3f}) | "
                f"2v2={v['2v2']['kl']:.4f} (ex8={v['2v2']['exact8_acc']:.3f}) | "
                f"3v3={v['3v3']['kl']:.4f} (ex8={v['3v3']['exact8_acc']:.3f})",
                flush=True,
            )

            # Evaluate each round greedy vs Real Necto across 1v1/2v2/3v3
            for ts in (1, 2, 3):
                key = f"r{r}_greedy_{ts}v{ts}"
                ev = eval_vs_real_necto(
                    pool,
                    bundle=current_bundle,
                    team_size=ts,
                    temp=0.0,
                    seed_pairs=args.eval_pairs,
                    regulation_seconds=args.regulation_seconds,
                    base_seed=500000 + ts * 1000,
                )
                summary["evals_vs_real_necto"][key] = ev
                print(
                    f"  {key:24s}: wr={ev['winrate']*100:5.1f}% ± {ev['se']*100:4.1f}% "
                    f"(pts={ev['points']:4.1f}/{ev['games']}, goals={ev['goals_for']}-{ev['goals_against']}, "
                    f"ko={ev['ko_for']}-{ev['ko_against']}, open={ev['open_for']}-{ev['open_against']})",
                    flush=True,
                )

        # 4) Final Round: also test stochastic sampling (T=0.3 and T=1.0) vs Real Necto!
        print(f"\n=== Final Round {args.dagger_rounds} Temperature Sweep (T=0.3 and T=1.0 vs Real Necto) ===", flush=True)
        for temp_lbl, temp_val in (("t03", 0.3), ("t10", 1.0)):
            for ts in (1, 2, 3):
                key = f"r{args.dagger_rounds}_{temp_lbl}_{ts}v{ts}"
                ev = eval_vs_real_necto(
                    pool,
                    bundle=current_bundle,
                    team_size=ts,
                    temp=temp_val,
                    seed_pairs=args.eval_pairs,
                    regulation_seconds=args.regulation_seconds,
                    base_seed=500000 + ts * 1000,
                )
                summary["evals_vs_real_necto"][key] = ev
                print(
                    f"  {key:24s}: wr={ev['winrate']*100:5.1f}% ± {ev['se']*100:4.1f}% "
                    f"(pts={ev['points']:4.1f}/{ev['games']}, goals={ev['goals_for']}-{ev['goals_against']}, "
                    f"ko={ev['ko_for']}-{ev['ko_against']}, open={ev['open_for']}-{ev['open_against']})",
                    flush=True,
                )

    summary["wall_seconds"] = round(time.perf_counter() - t_start, 1)
    out_json = out_dir / "dagger_necto_3x_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDAGGER SOFT-KL EXPERIMENT COMPLETE -> {out_json} (wall={summary['wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
