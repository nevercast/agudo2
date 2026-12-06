#!/usr/bin/env python3
"""Unified 3-Round Exact-Distribution (Soft-KL) DAgger Suite for All External Bots.

Supports all four RocketSim-native external teachers with exact analytical projection
into EntityTx factored8 (3,5,5,5,5,2,2,2 = 29 bins):
  - necto   (native 1v1 / 2v2 / 3v3): 5-head logits -> exact factored8 marginals
  - nexto   (native 1v1 / 2v2 / 3v3): 90-action logits -> exact M_90_TO_29 marginals
  - element (native 1v1 only):        5x3 cat + 3x2 ber logits -> exact factored8 marginals
  - london  (native 1v1 only):        90-action logits -> exact M_90_TO_29 marginals

Runs Round-0 exact soft-dist collection + 3 rounds of DAgger (half Student vs Teacher,
half Student vs Student, 75% greedy + 25% T=0.7), then evaluates every final clone at
both greedy (T=0) and fixed low-temp (T=0.3) against:
  1) Its real external teacher across all supported modes (16 side-swapped games/mode)
  2) Optional reference checkpoint (e.g. gen2_750m) in 1v1 (16 side-swapped games)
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
from rl.eval.bots import (
    ACTION_TABLE_90,
    ChronosBot,
    ElementBot,
    EntityTxPolicy,
    LondonBot,
    NectoBot,
    NextoBot,
    policy_act_controls,
)
from rl.models import (
    ACTION90_JUMP_PROBE_IDX,
    FACTORED_OFFSETS,
    FACTORED_TOTAL_LOGITS,
    ActorCriticEntityTx,
    controls_to_factored_bins,
    factored_active_axis_mask,
    factored_bins_to_controls,
    greedy_factored_controls,
)
from rl.zoo import load_checkpoint_bundle, save_checkpoint_bundle
from scripts.sl_warmstart import _reconstruct_amask_probe
from sim_core import ENTITY_COUNT, ENTITY_DIM, TERMINAL_NORMAL, make_sim_group


def _build_m90_to_29() -> torch.Tensor:
    """Constant [90, 29] projection matrix mapping Action90 probs -> exact factored8 marginals."""
    bins90 = controls_to_factored_bins(torch.from_numpy(ACTION_TABLE_90.astype(np.float32)))  # (90, 8)
    m = torch.zeros((90, FACTORED_TOTAL_LOGITS), dtype=torch.float32)
    for a in range(90):
        for k in range(8):
            m[a, FACTORED_OFFSETS[k] + int(bins90[a, k].item())] = 1.0
    return m


M_90_TO_29 = _build_m90_to_29()


def _embed_3_to_5(p3: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(p3[:, 0:1])
    return torch.cat([p3[:, 0:1], z, p3[:, 1:2], z, p3[:, 2:3]], dim=-1)


def _make_teacher(teacher_name: str, repo_root: Path):
    if teacher_name == "necto":
        return NectoBot(repo_root / "third_party_bots" / "necto" / "necto-model.pt", device="cpu")
    if teacher_name == "nexto":
        return NextoBot(repo_root / "third_party_bots" / "nexto" / "nexto-model.pt", device="cpu")
    if teacher_name == "element":
        return ElementBot(repo_root / "third_party_bots" / "element" / "model.p", device="cpu")
    if teacher_name == "london":
        return LondonBot(repo_root / "third_party_bots" / "redd", device="cpu")
    if teacher_name == "chronos":
        return ChronosBot(repo_root / "third_party_bots" / "chronos", device="cpu")
    raise ValueError(f"Unsupported teacher: {teacher_name}")


@torch.no_grad()
def teacher_batch_probs29_and_ctrls(
    teacher_name: str,
    teacher: Any,
    arena_states: list[dict[str, Any]],
    player_indices: list[int],
    action_masks: torch.Tensor | None = None,
    *,
    teacher_temp: float = 1.0,
) -> tuple[torch.Tensor, np.ndarray]:
    """Return exact [B, 29] factored8 marginal probabilities and argmax controls [B, 8]."""
    bsz = len(arena_states)
    inv_t = 1.0 / max(1e-4, float(teacher_temp))

    if teacher_name == "necto":
        qs, kvs, ms = [], [], []
        for st, pidx in zip(arena_states, player_indices):
            pa = np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
            q, kv, m = teacher.build_obs(st, pidx, prev_action=pa)
            qs.append(q)
            kvs.append(kv)
            ms.append(m)
        out, _ = teacher.actor((torch.cat(qs, dim=0), torch.cat(kvs, dim=0), torch.cat(ms, dim=0)))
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
        p_hb0, p_hb1 = p4[:, 0:1], p4[:, 1:2]
        p_yaw3 = torch.cat([p_hb0 * p1[:, 0:1], p_hb1 + p_hb0 * p1[:, 1:2], p_hb0 * p1[:, 2:3]], dim=-1)
        p_rol3 = torch.cat([p_hb1 * p1[:, 0:1], p_hb0 + p_hb1 * p1[:, 1:2], p_hb1 * p1[:, 2:3]], dim=-1)
        probs29 = torch.cat(
            [p0, _embed_3_to_5(p1), _embed_3_to_5(p0), _embed_3_to_5(p_yaw3), _embed_3_to_5(p_rol3), p2, p3, p4],
            dim=-1,
        ).cpu()
        a0, a1, a2, a3, a4 = [h.argmax(dim=-1).cpu().numpy() for h in (h0, h1, h2, h3, h4)]
        th = (a0 - 1).astype(np.float32)
        st_v = (a1 - 1).astype(np.float32)
        hb = a4.astype(np.float32)
        ctrls = np.stack([th, st_v, th, st_v * (1.0 - hb), st_v * hb, a2.astype(np.float32), a3.astype(np.float32), hb], axis=-1)
        return probs29, ctrls

    if teacher_name == "nexto":
        qs, kvs, ms = [], [], []
        for st, pidx in zip(arena_states, player_indices):
            pa = np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
            q, kv, m = teacher.build_obs(st, pidx, prev_action=pa)
            qs.append(q)
            kvs.append(kv)
            ms.append(m)
        out, _ = teacher.actor((torch.cat(qs, dim=0), torch.cat(kvs, dim=0), torch.cat(ms, dim=0)))
        logits90 = out.reshape(bsz, 90).float().cpu()
        p90 = torch.softmax(logits90, dim=-1)
        probs29 = p90 @ M_90_TO_29
        idxs = logits90.argmax(dim=-1).numpy().astype(np.int32)
        return probs29, ACTION_TABLE_90[idxs].copy()

    if teacher_name == "london":
        obs_list = [
            teacher.build_obs_109(st, pidx, prev_action=np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32))
            for st, pidx in zip(arena_states, player_indices)
        ]
        x = torch.from_numpy(np.stack(obs_list, axis=0)).to(teacher.device)
        logits90 = teacher.policy(teacher.shared_head(x)).float().cpu()
        if action_masks is not None:
            logits90 = logits90.masked_fill(~action_masks.cpu().bool(), -1e9)
        p90 = torch.softmax(logits90, dim=-1)
        probs29 = p90 @ M_90_TO_29
        idxs = logits90.argmax(dim=-1).numpy().astype(np.int32)
        return probs29, ACTION_TABLE_90[idxs].copy()

    if teacher_name == "chronos":
        logits90 = teacher.act_batch_world_logits(arena_states, player_indices, action_masks)
        p90 = torch.softmax(logits90 * inv_t, dim=-1)
        probs29 = p90 @ M_90_TO_29
        idxs = logits90.argmax(dim=-1).numpy().astype(np.int32)
        return probs29, ACTION_TABLE_90[idxs].copy()

    if teacher_name == "element":
        obs_list = [
            teacher.build_obs_107(st, pidx, prev_action=np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32))
            for st, pidx in zip(arena_states, player_indices)
        ]
        x = torch.from_numpy(np.stack(obs_list, axis=0)).to(teacher.device)
        cat_logits, ber_logits = teacher.actor(x)
        p_cat = torch.softmax(cat_logits.float().cpu(), dim=-1)  # (B, 5, 3)
        p_ber = torch.softmax(ber_logits.float().cpu(), dim=-1)  # (B, 3, 2)
        # Element zeros yaw when jump=1 (bots.py:1139)
        p_j0, p_j1 = p_ber[:, 0, 0:1], p_ber[:, 0, 1:2]
        p_yaw3 = torch.cat(
            [p_j0 * p_cat[:, 3, 0:1], p_j1 + p_j0 * p_cat[:, 3, 1:2], p_j0 * p_cat[:, 3, 2:3]],
            dim=-1,
        )
        probs29 = torch.cat(
            [
                p_cat[:, 0, :],
                _embed_3_to_5(p_cat[:, 1, :]),
                _embed_3_to_5(p_cat[:, 2, :]),
                _embed_3_to_5(p_yaw3),
                _embed_3_to_5(p_cat[:, 4, :]),
                p_ber[:, 0, :],
                p_ber[:, 1, :],
                p_ber[:, 2, :],
            ],
            dim=-1,
        )
        a_cat = cat_logits.argmax(dim=2).cpu().numpy().astype(np.float32)
        a_ber = ber_logits.argmax(dim=2).cpu().numpy().astype(np.float32)
        ctrls = np.concatenate([a_cat, a_ber], axis=1) + teacher._ACTION_TRANS[None, :]
        ctrls[ctrls[:, 5] > 0.0, 3] = 0.0
        return probs29, ctrls.astype(np.float32)

    raise ValueError(f"Unsupported teacher: {teacher_name}")


def _student_act_batch(
    student: ActorCriticEntityTx,
    ent: torch.Tensor,
    emask: torch.Tensor,
    amask: torch.Tensor,
    *,
    temperature: float = 0.0,
) -> np.ndarray:
    with torch.no_grad():
        logits = student.actor_logits(ent, emask, amask)
        if temperature <= 0.0:
            _, ctrls = greedy_factored_controls(logits)
            return ctrls.cpu().numpy().astype(np.float32)
        bins_list = []
        for k in range(8):
            s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
            probs = torch.softmax(logits[:, s:e].float() / float(temperature), dim=-1)
            bins_list.append(torch.multinomial(probs, num_samples=1).squeeze(-1))
        return factored_bins_to_controls(torch.stack(bins_list, dim=-1)).cpu().numpy().astype(np.float32)


def _collect_worker(payload: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    repo_root = Path(payload["repo_root"])
    teacher_name = str(payload["teacher"])
    team_size = int(payload["team_size"])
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
    teacher_temp = float(payload.get("teacher_temp", 1.0))

    t0 = time.perf_counter()
    teacher = _make_teacher(teacher_name, repo_root)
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
    if student is not None and vs_teacher:
        rec_local = list(range(team_size))
        opp_local = list(range(team_size, p_per_arena))
    else:
        rec_local = list(range(p_per_arena))
        opp_local = []

    rec_per_step = num_arenas * len(rec_local)
    n_steps = max(1, math.ceil(target_frames / rec_per_step))
    total = n_steps * rec_per_step

    ent_out = torch.empty((total, ENTITY_COUNT, ENTITY_DIM), dtype=torch.bfloat16)
    emask_out = torch.empty((total, ENTITY_COUNT), dtype=torch.uint8)
    allow_jump_out = torch.empty((total,), dtype=torch.uint8)
    probs29_out = torch.empty((total, FACTORED_TOTAL_LOGITS), dtype=torch.bfloat16)

    rec_flat = [a * p_per_arena + lp for a in range(num_arenas) for lp in rec_local]
    rec_flat_t = torch.tensor(rec_flat, dtype=torch.long)
    n_stoch = int(round(num_arenas * stoch_frac))
    greedy_arenas = set(range(n_stoch, num_arenas))
    rec_greedy_pos = [idx for idx, f in enumerate(rec_flat) if (f // p_per_arena) in greedy_arenas]
    rec_stoch_pos = [idx for idx, f in enumerate(rec_flat) if (f // p_per_arena) not in greedy_arenas]

    cursor = 0
    arena_ids = list(range(num_arenas))
    agree_hits = 0
    agree_total = 0

    for _ in range(n_steps):
        states = [grp.get_arena_state(a) for a in arena_ids]
        q_states: list[dict[str, Any]] = []
        q_lps: list[int] = []
        q_flat: list[int] = []
        for a, st in enumerate(states):
            for lp in rec_local:
                q_states.append(st)
                q_lps.append(lp)
                q_flat.append(a * p_per_arena + lp)
            for lp in opp_local:
                q_states.append(st)
                q_lps.append(lp)
                q_flat.append(a * p_per_arena + lp)

        q_amask = buf.action_mask[torch.tensor(q_flat, dtype=torch.long)]
        all_p29, all_t_ctrls = teacher_batch_probs29_and_ctrls(
            teacher_name, teacher, q_states, q_lps, q_amask, teacher_temp=teacher_temp
        )

        rec_p_list, rec_tc_list, opp_tc_list = [], [], []
        pos = 0
        nr, no = len(rec_local), len(opp_local)
        for _a in range(num_arenas):
            rec_p_list.append(all_p29[pos : pos + nr])
            rec_tc_list.append(all_t_ctrls[pos : pos + nr])
            pos += nr
            if no > 0:
                opp_tc_list.append(all_t_ctrls[pos : pos + no])
                pos += no

        rec_p29 = torch.cat(rec_p_list, dim=0)
        rec_tc = np.concatenate(rec_tc_list, axis=0)

        end = cursor + rec_per_step
        ent_out[cursor:end] = buf.entities[rec_flat_t].to(torch.bfloat16)
        emask_out[cursor:end] = buf.entity_mask[rec_flat_t]
        allow_jump_out[cursor:end] = buf.action_mask[rec_flat_t, ACTION90_JUMP_PROBE_IDX]
        probs29_out[cursor:end] = rec_p29.to(torch.bfloat16)
        cursor = end

        exec_ctrls = np.zeros((total_players, 8), dtype=np.float32)
        if student is None:
            exec_ctrls[rec_flat] = rec_tc
        else:
            ent_r = buf.entities[rec_flat_t]
            em_r = buf.entity_mask[rec_flat_t]
            am_r = buf.action_mask[rec_flat_t]
            stu_c = np.zeros((rec_per_step, 8), dtype=np.float32)
            if rec_greedy_pos:
                gp = torch.tensor(rec_greedy_pos, dtype=torch.long)
                stu_c[rec_greedy_pos] = _student_act_batch(student, ent_r[gp], em_r[gp], am_r[gp], temperature=0.0)
                act_m_g = factored_active_axis_mask(ent_r[gp], am_r[gp]).numpy() > 0.5
                eq = np.all((np.abs(stu_c[rec_greedy_pos] - rec_tc[rec_greedy_pos]) < 0.25) | (~act_m_g), axis=-1)
                agree_hits += int(eq.sum())
                agree_total += int(eq.shape[0])
            if rec_stoch_pos:
                sp = torch.tensor(rec_stoch_pos, dtype=torch.long)
                stu_c[rec_stoch_pos] = _student_act_batch(student, ent_r[sp], em_r[sp], am_r[sp], temperature=0.7)
            exec_ctrls[rec_flat] = stu_c

        if opp_local:
            opp_flat = [a * p_per_arena + lp for a in range(num_arenas) for lp in opp_local]
            exec_ctrls[opp_flat] = np.concatenate(opp_tc_list, axis=0)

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
            "probs29": probs29_out,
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


def collect_mode(
    pool: concurrent.futures.ProcessPoolExecutor,
    *,
    teacher: str,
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
    teacher_temp: float = 1.0,
) -> list[dict[str, Any]]:
    per_w = max(1, math.ceil(total_frames / workers))
    payloads = []
    for wi in range(workers):
        vs_t = (student_bundle is not None) and (wi % 2 == 0)
        payloads.append(
            {
                "repo_root": str(REPO_ROOT),
                "teacher": teacher,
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
                "teacher_temp": float(teacher_temp),
            }
        )
    return [f.result() for f in [pool.submit(_collect_worker, p) for p in payloads]]


def load_shards(paths: list[str], cap: int | None = None) -> dict[str, torch.Tensor]:
    parts = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    out = {k: torch.cat([d[k] for d in parts], dim=0) for k in ("entities", "entity_mask", "allow_jump", "probs29")}
    if cap is not None and out["entities"].shape[0] > cap:
        idx = torch.randperm(out["entities"].shape[0])[:cap]
        out = {k: v[idx].contiguous() for k, v in out.items()}
    return out


def compute_soft_kl_29(
    logits: torch.Tensor,
    probs29: torch.Tensor,
    ent: torch.Tensor,
    allow_jump: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    amask = _reconstruct_amask_probe(allow_jump)
    active = factored_active_axis_mask(ent, amask)
    p29 = probs29.float()

    kl_sum = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32)
    agree_all = torch.ones(logits.shape[0], device=logits.device, dtype=torch.bool)
    head_accs: list[float] = []

    for k in range(8):
        s, e = FACTORED_OFFSETS[k], FACTORED_OFFSETS[k + 1]
        t_p = p29[:, s:e].clamp_min(0.0)
        t_p = t_p / t_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        log_q = F.log_softmax(logits[:, s:e].float(), dim=-1).clamp_min(-100.0)
        log_p = torch.log(t_p.clamp_min(1e-8))
        pos = t_p > 1e-8
        m = active[:, k]
        kl_h = torch.where(pos, t_p * (log_p - log_q), torch.zeros_like(t_p)).sum(dim=-1)
        kl_sum = kl_sum + kl_h * m

        pred = logits[:, s:e].argmax(dim=-1)
        t_arg = t_p.argmax(dim=-1)
        agree_all = agree_all & ((pred == t_arg) | (m < 0.5))
        head_accs.append(float(((pred == t_arg).float() * m).sum().item() / m.sum().clamp_min(1.0).item()))

    loss = kl_sum.mean()
    return loss, {
        "kl": float(loss.item()),
        "mean_head_acc": float(np.mean(head_accs)),
        "exact8_acc": float(agree_all.float().mean().item()),
        "jump_acc": float(head_accs[5]),
        "boost_acc": float(head_accs[6]),
    }


@torch.no_grad()
def evaluate_val(
    model: ActorCriticEntityTx,
    val_by_mode: dict[str, dict[str, torch.Tensor]],
    device: torch.device,
    batch_size: int = 4096,
) -> dict[str, dict[str, float]]:
    model.eval()
    out: dict[str, dict[str, float]] = {}
    for mode_name, vd in val_by_mode.items():
        n = vd["entities"].shape[0]
        sums = {"kl": 0.0, "mean_head_acc": 0.0, "exact8_acc": 0.0, "jump_acc": 0.0, "boost_acc": 0.0}
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            ent = vd["entities"][s:e].to(device=device, dtype=torch.float32)
            em = vd["entity_mask"][s:e].to(device=device)
            aj = vd["allow_jump"][s:e].to(device=device)
            am = _reconstruct_amask_probe(aj)
            p29 = vd["probs29"][s:e].to(device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model.actor_logits(ent, em, am)
            _, st = compute_soft_kl_29(logits, p29, ent, aj)
            w = e - s
            for k in sums:
                sums[k] += st[k] * w
        out[mode_name] = {k: round(v / n, 4) for k, v in sums.items()}
    return out


def train_round(
    model: ActorCriticEntityTx,
    shards: list[str],
    val_by_mode: dict[str, dict[str, torch.Tensor]],
    *,
    out_bundle: Path,
    run_name: str,
    round_idx: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    data = load_shards(shards)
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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs * math.ceil(n / batch_size)), eta_min=lr * 0.06
    )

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
            p29 = data["probs29"][idx].to(device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model.actor_logits(ent, em, am)
            loss, _ = compute_soft_kl_29(logits, p29, ent, aj)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            opt.step()
            sched.step()
            tr_kl += float(loss.item()) * idx.numel()
        v = evaluate_val(model, val_by_mode, device)
        epoch_logs.append({"epoch": ep, "train_kl": round(tr_kl / n, 4), "val": v})

    meta = save_checkpoint_bundle(out_bundle, model, step=round_idx, iteration=round_idx, run_name=run_name)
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
    }


def _eval_game_worker(payload: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    repo_root = Path(payload["repo_root"])
    team_size = int(payload["team_size"])
    bundle_a = str(payload["bundle_a"])
    temp_a = float(payload["temp_a"])
    opp_spec = str(payload["opp_spec"])  # external name or bundle path
    seed = int(payload["seed"])
    swap = bool(payload["swap"])
    reg_s = float(payload["regulation_seconds"])

    stu_pol = EntityTxPolicy(bundle_a, device="cpu", deterministic=(temp_a <= 0.0))
    if opp_spec in {"necto", "nexto", "element", "london", "chronos"}:
        opps = [_make_teacher(opp_spec, repo_root) for _ in range(team_size)]
    else:
        opps = [EntityTxPolicy(opp_spec, device="cpu", deterministic=True) for _ in range(team_size)]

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
    for op in opps:
        op.reset()

    p_per_arena = 2 * team_size
    blue_is_stu = not swap
    reg_steps = max(1, int(round(reg_s * 15.0)))
    sg = og = sko = oko = 0
    steps_since_ko = 0

    for _ in range(reg_steps):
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
                    ctrls[lp] = _student_act_batch(
                        stu_pol.model,
                        buf.entities[lp : lp + 1],
                        buf.entity_mask[lp : lp + 1],
                        buf.action_mask[lp : lp + 1],
                        temperature=temp_a,
                    )[0]
            else:
                ctrls[lp] = policy_act_controls(
                    opps[slot], st, lp, buf.entities[lp], buf.entity_mask[lp], buf.action_mask[lp]
                )
        buf.controls.copy_(torch.from_numpy(ctrls))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()
        steps_since_ko += 1
        if int(buf.terminals[0].item()) == TERMINAL_NORMAL:
            r0 = float(buf.rewards[0, 0].item())
            is_ko = steps_since_ko <= 75
            if r0 > 0:
                if blue_is_stu:
                    sg += 1
                    sko += int(is_ko)
                else:
                    og += 1
                    oko += int(is_ko)
            elif r0 < 0:
                if blue_is_stu:
                    og += 1
                    oko += int(is_ko)
                else:
                    sg += 1
                    sko += int(is_ko)
            steps_since_ko = 0
            for op in opps:
                op.reset()

    pts = 1.0 if sg > og else (0.5 if sg == og else 0.0)
    return {"pts": pts, "sg": sg, "og": og, "sko": sko, "oko": oko}


def eval_matchup(
    pool: concurrent.futures.ProcessPoolExecutor,
    *,
    bundle: Path,
    opp_spec: str,
    team_size: int,
    temp: float,
    seed_pairs: int,
    regulation_seconds: float,
    base_seed: int,
) -> dict[str, Any]:
    payloads = [
        {
            "repo_root": str(REPO_ROOT),
            "team_size": team_size,
            "bundle_a": str(bundle),
            "temp_a": float(temp),
            "opp_spec": opp_spec,
            "seed": base_seed + p * 7919,
            "swap": sw,
            "regulation_seconds": regulation_seconds,
        }
        for p in range(seed_pairs)
        for sw in (False, True)
    ]
    res = [f.result() for f in [pool.submit(_eval_game_worker, pl) for pl in payloads]]
    n = len(res)
    pts = sum(r["pts"] for r in res)
    wr = pts / n
    se = math.sqrt(max(wr * (1.0 - wr), 1e-4) / n)
    sg, og = sum(r["sg"] for r in res), sum(r["og"] for r in res)
    sko, oko = sum(r["sko"] for r in res), sum(r["oko"] for r in res)
    return {
        "mode": f"{team_size}v{team_size}",
        "temp": temp,
        "opp": opp_spec,
        "games": n,
        "points": round(pts, 1),
        "winrate": round(wr, 4),
        "se": round(se, 4),
        "goals_for": sg,
        "goals_against": og,
        "ko_for": sko,
        "open_for": sg - sko,
        "ko_against": oko,
        "open_against": og - oko,
    }


def run_one_teacher(
    pool: concurrent.futures.ProcessPoolExecutor,
    *,
    teacher: str,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    modes = [1, 2, 3] if teacher in {"necto", "nexto", "chronos"} else [1]
    out_dir = Path(args.out_dir) / teacher
    work_dir = Path(args.work_dir) / teacher
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot banks: tactical 24k bank for 1v1 (if available), else subgames_{1,2,3}v{1,2,3}.bin
    sub_dir = Path(args.subgames_dir)
    tact_1v1 = Path(args.tactical_1v1_bank)
    snaps: dict[int, str | None] = {}
    for ts in modes:
        if ts == 1 and teacher in {"london", "element", "chronos"} and tact_1v1.is_file():
            snaps[ts] = str(tact_1v1)
        else:
            p = sub_dir / f"subgames_{ts}v{ts}.bin"
            snaps[ts] = str(p) if p.is_file() else None

    base_per_mode = args.base_frames_multimode if len(modes) > 1 else args.base_frames_1v1
    dg_per_mode = args.dagger_frames_multimode if len(modes) > 1 else args.dagger_frames_1v1
    team_mult = float(getattr(args, "team_frame_mult", 1.0))

    print(
        f"\n============================================================\n"
        f"SOFT-KL 3x DAGGER: {teacher.upper()} | modes={modes} | d={args.d_model} L={args.n_layers} "
        f"| eq_x={bool(args.equivariant_x_mirror)} | team_mult={team_mult:.2f}\n"
        f"============================================================",
        flush=True,
    )

    val_by_mode: dict[str, dict[str, torch.Tensor]] = {}
    all_shards: list[str] = []

    for ts in modes:
        mode = f"{ts}v{ts}"
        m_scale = team_mult if ts >= 2 else 1.0
        v_stats = collect_mode(
            pool,
            teacher=teacher,
            tag=f"val_{mode}",
            team_size=ts,
            total_frames=args.val_frames_per_mode,
            work_dir=work_dir,
            snap_path=snaps[ts],
            kickoff_weight=0.5,
            subgame_seconds=15.0,
            workers=args.workers,
            arenas_per_worker=args.arenas_per_worker,
            base_seed=91000 + ts * 10000,
            student_bundle=None,
            stoch_frac=0.0,
            teacher_temp=float(args.teacher_temp),
        )
        val_by_mode[mode] = load_shards([s["shard"] for s in v_stats], cap=args.val_frames_per_mode)

        b_stats = collect_mode(
            pool,
            teacher=teacher,
            tag=f"r0_{mode}",
            team_size=ts,
            total_frames=int(round(base_per_mode * m_scale)),
            work_dir=work_dir,
            snap_path=snaps[ts],
            kickoff_weight=0.5,
            subgame_seconds=15.0,
            workers=args.workers,
            arenas_per_worker=args.arenas_per_worker,
            base_seed=11000 + ts * 10000,
            student_bundle=None,
            stoch_frac=0.0,
            teacher_temp=float(args.teacher_temp),
        )
        all_shards.extend([s["shard"] for s in b_stats])
        print(
            f"  [{teacher}] R0 base {mode}: {sum(s['frames'] for s in b_stats):,}f @ "
            f"{sum(s['fps'] for s in b_stats):,.0f} fps (snap={snaps[ts]})",
            flush=True,
        )

    mcfg = ModelConfig(
        d_model=args.d_model,
        n_heads=4,
        n_layers=args.n_layers,
        ffn_dim=args.ffn_dim,
        action_space="factored8",
        equivariant_x_mirror=bool(args.equivariant_x_mirror),
    )
    model = ActorCriticEntityTx(mcfg).to(device)
    rounds_log: list[dict[str, Any]] = []

    # Round 0: Soft-KL training on base shards
    r0_bundle = out_dir / "bundles" / f"distil_{teacher}_softkl_r0"
    tr0 = train_round(
        model,
        all_shards,
        val_by_mode,
        out_bundle=r0_bundle,
        run_name=f"distil-{teacher}-softkl-r0",
        round_idx=0,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
    )
    rounds_log.append(tr0)
    print(
        f"  [{teacher}] Train R0: {tr0['train_frames']:,}f ({tr0['wall_s']}s) | "
        + " | ".join(f"{m}:KL={v['kl']:.4f}(ex8={v['exact8_acc']:.3f})" for m, v in tr0["val_by_mode"].items()),
        flush=True,
    )
    cur_bundle = r0_bundle

    # Rounds 1..3: Soft-KL DAgger
    for r in range(1, args.dagger_rounds + 1):
        for ts in modes:
            mode = f"{ts}v{ts}"
            m_scale = team_mult if ts >= 2 else 1.0
            d_stats = collect_mode(
                pool,
                teacher=teacher,
                tag=f"r{r}_{mode}",
                team_size=ts,
                total_frames=int(round(dg_per_mode * m_scale)),
                work_dir=work_dir,
                snap_path=snaps[ts],
                kickoff_weight=0.5,
                subgame_seconds=15.0,
                workers=args.workers,
                arenas_per_worker=args.arenas_per_worker,
                base_seed=100000 * r + ts * 10000,
                student_bundle=str(cur_bundle),
                stoch_frac=args.stoch_frac,
                teacher_temp=float(args.teacher_temp),
            )
            all_shards.extend([s["shard"] for s in d_stats])
            ags = [s["exact8_agree"] for s in d_stats if s["exact8_agree"] is not None]
            ag_s = f"{np.mean(ags)*100:.1f}%" if ags else "n/a"
            print(
                f"  [{teacher}] Collect R{r} {mode}: {sum(s['frames'] for s in d_stats):,}f @ "
                f"{sum(s['fps'] for s in d_stats):,.0f} fps | online_ex8={ag_s}",
                flush=True,
            )

        rb = out_dir / "bundles" / f"distil_{teacher}_softkl_r{r}"
        tr = train_round(
            model,
            all_shards,
            val_by_mode,
            out_bundle=rb,
            run_name=f"distil-{teacher}-softkl-r{r}",
            round_idx=r,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr * (0.8 ** r),
            device=device,
        )
        rounds_log.append(tr)
        cur_bundle = rb
        print(
            f"  [{teacher}] Train R{r}: {tr['train_frames']:,}f ({tr['wall_s']}s) | "
            + " | ".join(f"{m}:KL={v['kl']:.4f}(ex8={v['exact8_acc']:.3f})" for m, v in tr["val_by_mode"].items()),
            flush=True,
        )

    # Persist final R3 bundle into zoo_seeds if requested
    final_seed_dir = Path(args.zoo_seeds_dir) / f"distil_{teacher}_softkl_r{args.dagger_rounds}"
    if args.zoo_seeds_dir:
        save_checkpoint_bundle(
            final_seed_dir,
            model,
            step=args.dagger_rounds,
            iteration=args.dagger_rounds,
            run_name=f"distil-{teacher}-softkl-r{args.dagger_rounds}",
        )

    # Free /tmp shards immediately so multi-teacher runs never fill 30GB container disk!
    for p in work_dir.glob("*.pt"):
        try:
            p.unlink()
        except OSError:
            pass
    del val_by_mode
    gc.collect()

    # Final Evaluations: Batched GPU/CPU Greedy (T=0.0) and Fixed Low-Temp (T=0.3) vs Real Teacher (+ ref)
    from rl.eval.fast_batch import BatchedEvalContext

    ev_ctx = BatchedEvalContext(device=str(device), sim_threads=int(args.workers))
    evals: dict[str, Any] = {}
    for temp_lbl, temp_val in (("greedy", 0.0), ("t03", float(args.fixed_temp))):
        for ts in modes:
            k = f"vs_teacher_{temp_lbl}_{ts}v{ts}"
            ev = ev_ctx.eval_matchup(
                bundle=cur_bundle,
                opp_spec=teacher,
                team_size=ts,
                temp=temp_val,
                seed_pairs=args.eval_pairs,
                regulation_seconds=args.regulation_seconds,
                base_seed=600000 + ts * 1000,
            )
            evals[k] = ev
            print(
                f"  [{teacher}] {k:26s}: wr={ev['winrate']*100:5.1f}% ± {ev['se']*100:4.1f}% "
                f"(pts={ev['points']:4.1f}/{ev['games']}, goals={ev['goals_for']}-{ev['goals_against']}, "
                f"ko={ev['ko_for']}-{ev['ko_against']}, open={ev['open_for']}-{ev['open_against']})",
                flush=True,
            )
        if args.ref_bundle and Path(args.ref_bundle).is_dir():
            k = f"vs_ref750m_{temp_lbl}_1v1"
            ev = ev_ctx.eval_matchup(
                bundle=cur_bundle,
                opp_spec=args.ref_bundle,
                team_size=1,
                temp=temp_val,
                seed_pairs=args.eval_pairs,
                regulation_seconds=args.regulation_seconds,
                base_seed=700000,
            )
            evals[k] = ev
            print(
                f"  [{teacher}] {k:26s}: wr={ev['winrate']*100:5.1f}% ± {ev['se']*100:4.1f}% "
                f"(pts={ev['points']:4.1f}/{ev['games']}, goals={ev['goals_for']}-{ev['goals_against']}, "
                f"ko={ev['ko_for']}-{ev['ko_against']}, open={ev['open_for']}-{ev['open_against']})",
                flush=True,
            )

    res = {
        "teacher": teacher,
        "modes": modes,
        "final_bundle": str(cur_bundle),
        "zoo_seed_bundle": str(final_seed_dir) if args.zoo_seeds_dir else None,
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "rounds": rounds_log,
        "evals": evals,
    }
    (out_dir / f"softkl_{teacher}_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Unified 3-Round Soft-KL DAgger Suite for All External Bots")
    ap.add_argument("--teachers", nargs="+", default=["nexto", "necto", "element", "london"])
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--work-dir", type=str, default="/tmp/softkl_suite_shards")
    ap.add_argument("--zoo-seeds-dir", type=str, default="/workspace/runs/zoo_seeds")
    ap.add_argument("--subgames-dir", type=str, default="/workspace/data/kaggle_replays")
    ap.add_argument("--tactical-1v1-bank", type=str, default="/workspace/data/kaggle_replays_v2/subgames_tactical_1v1.bin")
    ap.add_argument("--ref-bundle", type=str, default="/workspace/runs/zoo_seeds/gen2_750m")
    ap.add_argument("--base-frames-multimode", type=int, default=600_000)
    ap.add_argument("--dagger-frames-multimode", type=int, default=400_000)
    ap.add_argument("--team-frame-mult", type=float, default=1.0, help="Frame multiplier for 2v2/3v3 modes")
    ap.add_argument("--equivariant-x-mirror", action="store_true", default=False, help="Enable exact x>=0 equivariant mirror in student")
    ap.add_argument("--base-frames-1v1", type=int, default=1_200_000)
    ap.add_argument("--dagger-frames-1v1", type=int, default=600_000)
    ap.add_argument("--val-frames-per-mode", type=int, default=50_000)
    ap.add_argument("--dagger-rounds", type=int, default=3)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--ffn-dim", type=int, default=768)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--arenas-per-worker", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--stoch-frac", type=float, default=0.25)
    ap.add_argument("--teacher-temp", type=float, default=1.0, help="Softmax temperature for teacher logits before M_90_TO_29 projection")
    ap.add_argument("--fixed-temp", type=float, default=0.3)
    ap.add_argument("--eval-pairs", type=int, default=8)
    ap.add_argument("--regulation-seconds", type=float, default=180.0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.base_frames_multimode = 1200
        args.dagger_frames_multimode = 800
        args.base_frames_1v1 = 1200
        args.dagger_frames_1v1 = 800
        args.val_frames_per_mode = 400
        args.dagger_rounds = 1
        args.d_model = 64
        args.n_layers = 1
        args.ffn_dim = 128
        args.workers = 2
        args.arenas_per_worker = 2
        args.epochs = 1
        args.batch_size = 256
        args.eval_pairs = 1
        args.regulation_seconds = 6.0
        args.zoo_seeds_dir = ""

    t_all = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    ctx = multiprocessing.get_context("spawn")

    suite_summary: dict[str, Any] = {"config": vars(args), "teachers": {}}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        for teacher in args.teachers:
            suite_summary["teachers"][teacher] = run_one_teacher(pool, teacher=teacher, args=args, device=device)
            # Write incremental summary after EVERY teacher so progress is always persisted!
            suite_summary["wall_seconds"] = round(time.perf_counter() - t_all, 1)
            (out_dir / "softkl_suite_summary.json").write_text(json.dumps(suite_summary, indent=2), encoding="utf-8")

    print(f"\nSOFT-KL SUITE COMPLETE -> {out_dir / 'softkl_suite_summary.json'} (wall={suite_summary['wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
