#!/usr/bin/env python3
"""Multi-Round DAgger Distillation of External RLBot Teachers into Compact CUDA-Graph EntityTx-Small.

Distills external teachers (london, nexto, necto, element) into compact native EntityTx-Small
checkpoints (`d_model=128, n_heads=4, n_layers=2, ffn_dim=384, factored8`) that drop directly
into ArenaPolicyRouter CUDA Graphs at full ~75k SPS (eliminating the 2.5% external bot cap).

Pipeline:
  Round 0 (Expert BC):     Collect teacher frames vs diverse sparring partners -> train student.
  Rounds 1..R (DAgger):    Roll out current student vs diverse opponents, query exact real teacher
                           on every student-visited state, aggregate dataset, retrain student.
  Verification Gate:       Measure Clone vs Real Teacher telemetry (mean speed, supersonic%,
                           boost%, flip%, high-air%, aerial touches) + parallel side-swapped H2H.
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
from rl.eval.bots import EntityTxPolicy, policy_act_controls
from rl.eval.runner import run_match_1v1
from rl.models import (
    ACTION90_JUMP_PROBE_IDX,
    FACTORED_OFFSETS,
    ActorCriticEntityTx,
    controls_to_factored_bins,
    factored_active_axis_mask,
    greedy_factored_controls,
    sample_factored_gumbel_max,
)
from rl.zoo import load_checkpoint_bundle, save_checkpoint_bundle
from scripts.sl_warmstart import _build_teacher, _reconstruct_amask_probe, _teacher_batch_controls
from sim_core import ENTITY_COUNT, ENTITY_DIM, TERMINAL_NORMAL, make_sim_group


DEFAULT_PEERS: dict[str, list[str]] = {
    "london": ["nexto", "london", "element"],
    "nexto": ["london", "necto", "element"],
    "necto": ["nexto", "element", "necto"],
    "element": ["nexto", "necto", "element"],
}


def _collect_distil_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Collect BC (student_bundle=None) or DAgger (student_bundle!=None) frames for one worker."""
    torch.set_num_threads(1)
    repo_root = Path(payload["repo_root"])
    collect_device = str(payload["collect_device"])
    teacher_spec = str(payload["teacher_spec"])
    opp_spec = str(payload["opp_spec"])
    student_bundle = payload["student_bundle"]
    dagger_beta = float(payload["dagger_beta"])
    stochastic_student = bool(payload["stochastic_student"])
    target_frames = int(payload["target_frames"])
    num_arenas = int(payload["num_arenas"])
    seed = int(payload["seed"])
    snap_path = payload["snapshot_bank"]
    kickoff_weight = float(payload["kickoff_weight"])
    subgame_seconds = float(payload["subgame_seconds"])
    out_shard = Path(payload["out_shard"])
    mirror_both_sides = bool(payload["mirror_both_sides"])

    t0 = time.perf_counter()
    teacher = _build_teacher(teacher_spec, repo_root, collect_device)
    opp = teacher if opp_spec == teacher_spec else _build_teacher(opp_spec, repo_root, collect_device)

    student_model: ActorCriticEntityTx | None = None
    if student_bundle:
        student_model, _, _ = load_checkpoint_bundle(student_bundle, device=collect_device, load_train_state=False)
        student_model.eval()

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

    arena_ids = list(range(num_arenas))
    sides_recorded = [0, 1] if mirror_both_sides else [0]
    frames_per_step = num_arenas * len(sides_recorded)
    n_steps = max(1, math.ceil(target_frames / frames_per_step))
    total = n_steps * frames_per_step

    ent_out = torch.empty((total, ENTITY_COUNT, ENTITY_DIM), dtype=torch.bfloat16)
    emask_out = torch.empty((total, ENTITY_COUNT), dtype=torch.uint8)
    allow_jump_out = torch.empty((total,), dtype=torch.uint8)
    bins_out = torch.empty((total, 8), dtype=torch.uint8)

    rng = np.random.default_rng(seed + 1337)
    cursor = 0
    jump_cnt = 0
    air_cnt = 0

    for _ in range(n_steps):
        # Always query Teacher on recorded side(s) for exact expert labels!
        t_ctrls_by_side: dict[int, np.ndarray] = {}
        for side in sides_recorded:
            t_ctrls_by_side[side] = _teacher_batch_controls(teacher, grp, buf, arena_ids, side_idx=side)

        # Compute executed controls: in BC mode, Teacher drives; in DAgger mode, Student drives (with optional beta)!
        exec_ctrls = np.zeros((num_arenas * 2, 8), dtype=np.float32)

        for side in (0, 1):
            flat_ps = [a * 2 + side for a in arena_ids]
            if side in sides_recorded:
                if student_model is not None and (dagger_beta <= 0.0 or rng.random() >= dagger_beta):
                    with torch.no_grad():
                        e = buf.entities[flat_ps].to(collect_device)
                        em = buf.entity_mask[flat_ps].to(collect_device)
                        am = buf.action_mask[flat_ps].to(collect_device)
                        logits = student_model.actor_logits(e, em, am)
                        if stochastic_student:
                            act_m = factored_active_axis_mask(e, am)
                            _, s_ctrls, _ = sample_factored_gumbel_max(logits, act_m)
                        else:
                            _, s_ctrls = greedy_factored_controls(logits)
                        c_side = s_ctrls.cpu().numpy().astype(np.float32, copy=False)
                else:
                    c_side = t_ctrls_by_side[side]
            else:
                c_side = _teacher_batch_controls(opp, grp, buf, arena_ids, side_idx=side)
            exec_ctrls[flat_ps] = c_side

        # Record (obs, expert_teacher_bins) for all recorded slots
        for side in sides_recorded:
            flat_ps = [a * 2 + side for a in arena_ids]
            c_expert = torch.from_numpy(t_ctrls_by_side[side])
            b_expert = controls_to_factored_bins(c_expert).to(torch.uint8)
            end = cursor + num_arenas
            ent_out[cursor:end] = buf.entities[flat_ps].to(torch.bfloat16)
            emask_out[cursor:end] = buf.entity_mask[flat_ps]
            allow_jump_out[cursor:end] = buf.action_mask[flat_ps, ACTION90_JUMP_PROBE_IDX]
            bins_out[cursor:end] = b_expert
            jump_cnt += int((b_expert[:, 5] == 1).sum().item())
            air_cnt += int((buf.entities[flat_ps, 0, 19] < 0.5).sum().item())
            cursor = end

        buf.controls.copy_(torch.from_numpy(exec_ctrls))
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
            "teacher": teacher_spec,
            "opp": opp_spec,
            "is_dagger": student_bundle is not None,
        },
        out_shard,
    )
    dt = time.perf_counter() - t0
    return {
        "shard": str(out_shard),
        "opp": opp_spec,
        "frames": cursor,
        "wall_s": dt,
        "fps": cursor / max(dt, 1e-6),
        "jump_rate": jump_cnt / max(cursor, 1),
        "air_rate": air_cnt / max(cursor, 1),
    }


def train_student_on_shards(
    shard_paths: list[Path],
    out_bundle_dir: Path,
    *,
    run_name: str,
    model_cfg: ModelConfig,
    init_bundle: Path | None = None,
    epochs: int = 5,
    batch_size: int = 4096,
    lr: float = 8e-4,
    weight_decay: float = 1e-4,
    device_str: str = "cuda",
    seed: int = 20260905,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    device = torch.device(device_str)
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")

    if init_bundle is not None and init_bundle.is_dir():
        model, _, _ = load_checkpoint_bundle(init_bundle, device=device, load_train_state=False)
    else:
        model = ActorCriticEntityTx(model_cfg).to(device)

    for p in model.critic_trunk.parameters():
        p.requires_grad_(False)
    for p in model.critic_head.parameters():
        p.requires_grad_(False)
    actor_params = list(model.actor_trunk.parameters()) + list(model.actor_head.parameters())

    ents_l, ems_l, ajs_l, bins_l = [], [], [], []
    for sp in shard_paths:
        d = torch.load(sp, map_location="cpu", weights_only=True)
        ents_l.append(d["entities"])
        ems_l.append(d["entity_mask"])
        ajs_l.append(d["allow_jump"])
        bins_l.append(d["bins"])

    all_ent = torch.cat(ents_l, dim=0)
    all_em = torch.cat(ems_l, dim=0)
    all_aj = torch.cat(ajs_l, dim=0)
    all_bins = torch.cat(bins_l, dim=0)
    n_total = all_ent.shape[0]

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
        optimizer, T_max=max(1, epochs * steps_per_epoch), eta_min=lr * 0.05
    )

    def _batch_loss(ent_b, em_b, aj_b, bins_b):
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
                accs.append(float((((sub.argmax(dim=-1) == tgt).float() * w).sum() / denom).item()))
        return loss, accs

    t0 = time.perf_counter()
    epoch_logs = []
    for ep in range(1, epochs + 1):
        model.train()
        ep_perm = tr_idx[torch.randperm(n_train, generator=g_cpu)]
        tr_sum = 0.0
        nb = 0
        for start in range(0, n_train, batch_size):
            idx = ep_perm[start : start + batch_size]
            eb = all_ent[idx].to(device, non_blocking=is_cuda)
            emb = all_em[idx].to(device, non_blocking=is_cuda)
            ajb = all_aj[idx].to(device, non_blocking=is_cuda)
            bb = all_bins[idx].to(device, non_blocking=is_cuda)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = _batch_loss(eb, emb, ajb, bb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            optimizer.step()
            scheduler.step()
            tr_sum += float(loss.item())
            nb += 1

        model.eval()
        val_sum = 0.0
        val_accs = np.zeros(8, dtype=np.float64)
        vc = 0
        with torch.no_grad():
            for start in range(0, n_val, batch_size):
                idx = val_idx[start : start + batch_size]
                eb = all_ent[idx].to(device, non_blocking=is_cuda)
                emb = all_em[idx].to(device, non_blocking=is_cuda)
                ajb = all_aj[idx].to(device, non_blocking=is_cuda)
                bb = all_bins[idx].to(device, non_blocking=is_cuda)
                vl, va = _batch_loss(eb, emb, ajb, bb)
                val_sum += float(vl.item())
                val_accs += np.asarray(va, dtype=np.float64)
                vc += 1
        val_accs /= max(vc, 1)
        row = {
            "epoch": ep,
            "train_loss": tr_sum / max(nb, 1),
            "val_loss": val_sum / max(vc, 1),
            "val_acc": {
                k: round(float(val_accs[i]), 4)
                for i, k in enumerate(["thr", "str", "pit", "yaw", "rol", "jmp", "bst", "hbk"])
            },
        }
        epoch_logs.append(row)
        print(
            f"  [train ep {ep}/{epochs}] tr={row['train_loss']:.4f} val={row['val_loss']:.4f} "
            f"acc(th={val_accs[0]:.2f} st={val_accs[1]:.2f} pi={val_accs[2]:.2f} "
            f"ju={val_accs[5]:.3f} bo={val_accs[6]:.2f} hb={val_accs[7]:.2f})",
            flush=True,
        )

    for p in model.parameters():
        p.requires_grad_(True)
    meta = save_checkpoint_bundle(out_bundle_dir, model, step=0, iteration=0, run_name=run_name)
    return {
        "bundle_dir": str(out_bundle_dir),
        "policy_hash": meta.policy_hash,
        "total_frames": n_total,
        "actor_params": model.parameter_counts()["actor"],
        "train_wall_s": time.perf_counter() - t0,
        "epochs": epoch_logs,
    }


def _measure_telemetry(bot_a: Any, bot_b: Any, seconds: float = 120.0, seed: int = 2026) -> tuple[dict, dict]:
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=1,
        base_seed=seed,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        no_touch_seconds=0.0,
        max_episode_seconds=0.0,
        collision_meshes_dir=REPO_ROOT / "assets",
        pin_memory=False,
        use_direct_controls=True,
    )
    grp.reset_all()
    bot_a.reset()
    bot_b.reset()
    steps = int(round(seconds * 15.0))
    st_acc = [
        dict(spd=0.0, sup=0, bst=0, jmp=0, flp=0, hb=0, air=0, hi_air=0, wall=0, aer_tch=0, goals=0)
        for _ in range(2)
    ]
    prev_bvel = None
    for _ in range(steps):
        st = grp.get_arena_state(0)
        c0 = policy_act_controls(bot_a, st, 0, buf.entities[0], buf.entity_mask[0], buf.action_mask[0])
        c1 = policy_act_controls(bot_b, st, 1, buf.entities[1], buf.entity_mask[1], buf.action_mask[1])
        buf.controls[0].copy_(torch.from_numpy(c0))
        buf.controls[1].copy_(torch.from_numpy(c1))
        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()
        st2 = grp.get_arena_state(0)
        bpos = np.array(st2["ball"]["pos"], dtype=np.float64)
        bvel = np.array(st2["ball"]["vel"], dtype=np.float64)
        dv = float(np.linalg.norm(bvel - prev_bvel)) if prev_bvel is not None else 0.0
        prev_bvel = bvel
        if int(buf.terminals[0].item()) == TERMINAL_NORMAL:
            r0 = float(buf.rewards[0, 0].item())
            if r0 > 0:
                st_acc[0]["goals"] += 1
            elif r0 < 0:
                st_acc[1]["goals"] += 1
            bot_a.reset()
            bot_b.reset()
            prev_bvel = None
        for i in range(2):
            car = st2["cars"][i]
            s = st_acc[i]
            ctrl = car["last_controls"]
            spd = float(np.linalg.norm(car["vel"]))
            s["spd"] += spd
            if spd >= 2200.0:
                s["sup"] += 1
            if ctrl[6] > 0.5:
                s["bst"] += 1
            if ctrl[5] > 0.5:
                s["jmp"] += 1
            if car.get("has_flipped", False) or car.get("is_flipping", False):
                s["flp"] += 1
            if ctrl[7] > 0.5:
                s["hb"] += 1
            if not car["is_on_ground"]:
                s["air"] += 1
                if car["pos"][2] > 300.0:
                    s["hi_air"] += 1
            if car["pos"][2] > 250.0:
                s["wall"] += 1
            dist = float(np.linalg.norm(np.array(car["pos"]) - bpos))
            if dv > 250.0 and dist < 260.0 and not car["is_on_ground"] and car["pos"][2] > 250.0:
                s["aer_tch"] += 1

    out = []
    for s in st_acc:
        out.append({
            "goals": s["goals"],
            "mean_speed": round(s["spd"] / steps, 1),
            "sup_pct": round(100.0 * s["sup"] / steps, 2),
            "bst_pct": round(100.0 * s["bst"] / steps, 2),
            "jmp_pct": round(100.0 * s["jmp"] / steps, 2),
            "flp_pct": round(100.0 * s["flp"] / steps, 2),
            "hb_pct": round(100.0 * s["hb"] / steps, 2),
            "air_pct": round(100.0 * s["air"] / steps, 2),
            "high_air_pct": round(100.0 * s["hi_air"] / steps, 2),
            "wall_pct": round(100.0 * s["wall"] / steps, 2),
            "aer_tch_z250": s["aer_tch"],
        })
    return out[0], out[1]


def verify_clone(
    clone_bundle: Path,
    teacher_spec: str,
    verify_opp: str | None,
    *,
    device: str = "cuda",
    h2h_pairs: int = 8,
) -> dict[str, Any]:
    clone_pol = EntityTxPolicy(clone_bundle, device=device, deterministic=True)
    clone_stoch = EntityTxPolicy(clone_bundle, device=device, deterministic=False)
    teacher_pol = _build_teacher(teacher_spec, REPO_ROOT, device)

    # 1) 120s telemetry Clone vs Teacher directly (both deterministic argmax & live-Zoo stochastic!)
    c_tel, t_tel = _measure_telemetry(clone_pol, teacher_pol, seconds=120.0, seed=2026)
    c_tel_st, t_tel_st = _measure_telemetry(clone_stoch, teacher_pol, seconds=120.0, seed=2026)
    res: dict[str, Any] = {
        "clone_vs_teacher_120s": {"clone": c_tel, "teacher": t_tel},
        "clone_stoch_vs_teacher_120s": {"clone_stoch": c_tel_st, "teacher": t_tel_st},
    }

    # 2) Side-swapped H2H Clone vs verify_opp (e.g. gen2_100m) + Clone vs Teacher
    def _run_h2h(a_pol, b_pol, pairs: int) -> dict[str, Any]:
        pts_a = gf = ga = ko_f = op_f = ko_a = op_a = 0
        for i in range(pairs):
            seed = 20260905 + i * 97
            for side in (0, 1):
                if side == 0:
                    r = run_match_1v1(a_pol, b_pol, seed=seed, regulation_seconds=180.0, collision_meshes_dir=REPO_ROOT / "assets")
                    ag, bg, ako, bko, aop, bop = r["blue_goals"], r["orange_goals"], r["blue_kickoff_goals"], r["orange_kickoff_goals"], r["blue_open_play_goals"], r["orange_open_play_goals"]
                else:
                    r = run_match_1v1(b_pol, a_pol, seed=seed, regulation_seconds=180.0, collision_meshes_dir=REPO_ROOT / "assets")
                    ag, bg, ako, bko, aop, bop = r["orange_goals"], r["blue_goals"], r["orange_kickoff_goals"], r["blue_kickoff_goals"], r["orange_open_play_goals"], r["blue_open_play_goals"]
                pts_a += 0.5 if ag == bg else float(ag > bg)
                gf += ag; ga += bg; ko_f += ako; op_f += aop; ko_a += bko; op_a += bop
        n = pairs * 2
        return {
            "games": n,
            "a_points": pts_a,
            "a_winrate": round(pts_a / max(n, 1), 4),
            "goals_for": gf,
            "goals_against": ga,
            "ko_for": ko_f,
            "open_for": op_f,
            "ko_against": ko_a,
            "open_against": op_a,
        }

    res["h2h_clone_vs_teacher"] = _run_h2h(clone_pol, teacher_pol, max(2, h2h_pairs // 2))
    if verify_opp:
        opp_pol = _build_teacher(verify_opp, REPO_ROOT, device)
        res["h2h_clone_vs_opp"] = {"opponent": verify_opp, **_run_h2h(clone_pol, opp_pol, h2h_pairs)}
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-Round DAgger Distillation into EntityTx-Small")
    p.add_argument("--teacher", required=True, choices=["london", "nexto", "necto", "element"])
    p.add_argument("--out-bundle", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--peers", nargs="*", default=None, help="Sparring opponents during collection")
    p.add_argument("--agudo-sparring", default=None, help="Optional Agudo checkpoint added to sparring pool")
    p.add_argument("--snapshot-bank", default=None)
    p.add_argument("--kickoff-weight", type=float, default=0.50)
    p.add_argument("--subgame-seconds", type=float, default=12.0)
    p.add_argument("--bc-frames", type=int, default=1_200_000)
    p.add_argument("--dagger-rounds", type=int, default=2)
    p.add_argument("--dagger-frames", type=int, default=800_000)
    p.add_argument("--arenas-per-worker", type=int, default=16)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--collect-device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--train-device", default="cuda", choices=["cpu", "cuda"])
    # Compact EntityTx-Small architecture
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--ffn-dim", type=int, default=384)
    p.add_argument("--bc-epochs", type=int, default=5)
    p.add_argument("--dagger-epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--verify-vs", default=None, help="Optional checkpoint to H2H-verify clone against")
    p.add_argument("--verify-pairs", type=int, default=8)
    p.add_argument("--seed", type=int, default=20260905)
    p.add_argument("--json-out", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_bundle = Path(args.out_bundle).resolve()

    peers = list(args.peers) if args.peers else list(DEFAULT_PEERS[args.teacher])
    if args.agudo_sparring:
        peers.append(args.agudo_sparring)

    m_cfg = ModelConfig(
        entity_count=ENTITY_COUNT,
        entity_dim=ENTITY_DIM,
        num_actions=90,
        action_space="factored8",
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        ffn_dim=args.ffn_dim,
        activation="silu",
        use_bf16=(args.train_device == "cuda"),
    )

    ctx = multiprocessing.get_context("spawn")
    all_shards: list[Path] = []
    round_logs: list[dict[str, Any]] = []
    cur_bundle: Path | None = None

    total_rounds = 1 + max(0, args.dagger_rounds)
    for r in range(total_rounds):
        is_bc = r == 0
        r_name = "bc_r0" if is_bc else f"dagger_r{r}"
        r_frames = args.bc_frames if is_bc else args.dagger_frames
        per_worker = max(16_384, math.ceil(r_frames / max(1, args.workers)))
        print(
            f"\n=== [{args.teacher}] Round {r}/{total_rounds - 1} ({r_name}): "
            f"collecting ~{per_worker * args.workers:,} frames ({args.workers} workers) ===",
            flush=True,
        )
        payloads = []
        for w in range(args.workers):
            opp_spec = peers[w % len(peers)]
            sp = work_dir / f"{args.teacher}_{r_name}_w{w:02d}.pt"
            payloads.append({
                "repo_root": str(REPO_ROOT),
                "collect_device": args.collect_device,
                "teacher_spec": args.teacher,
                "opp_spec": opp_spec,
                "student_bundle": None if is_bc else str(cur_bundle),
                "dagger_beta": 0.0,
                "stochastic_student": (r == 1),  # R1 slightly exploratory; R2 crisp greedy distribution
                "target_frames": per_worker,
                "num_arenas": args.arenas_per_worker,
                "seed": args.seed + r * 10000 + w * 101,
                "snapshot_bank": args.snapshot_bank,
                "kickoff_weight": args.kickoff_weight,
                "subgame_seconds": args.subgame_seconds,
                "out_shard": str(sp),
                "mirror_both_sides": (is_bc and opp_spec == args.teacher),
            })

        col_stats = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(payloads), mp_context=ctx) as ex:
            for st in ex.map(_collect_distil_worker, payloads):
                col_stats.append(st)
                all_shards.append(Path(st["shard"]))
                print(
                    f"  worker vs {st['opp']}: {st['frames']:,}f @ {st['fps']:,.0f} fps "
                    f"(jmp={100*st['jump_rate']:.2f}%, air={100*st['air_rate']:.1f}%)",
                    flush=True,
                )

        train_epochs = args.bc_epochs if is_bc else args.dagger_epochs
        train_lr = args.lr if is_bc else args.lr * (0.65 ** r)
        print(
            f"=== [{args.teacher}] Round {r} training EntityTx-Small "
            f"(d={args.d_model}, L={args.n_layers}, shards={len(all_shards)}, ep={train_epochs}, lr={train_lr:.1e}) ===",
            flush=True,
        )
        tr_stats = train_student_on_shards(
            all_shards,
            out_bundle,
            run_name=f"distil-{args.teacher}-small",
            model_cfg=m_cfg,
            init_bundle=cur_bundle,
            epochs=train_epochs,
            batch_size=args.batch_size,
            lr=train_lr,
            device_str=args.train_device,
            seed=args.seed + r * 997,
        )
        cur_bundle = out_bundle
        round_logs.append({"round": r, "mode": r_name, "collection": col_stats, "training": tr_stats})

    print(f"\n=== [{args.teacher}] Verifying Distilled Clone Fidelity & Strength ===", flush=True)
    verify_res = verify_clone(
        out_bundle,
        args.teacher,
        args.verify_vs,
        device=args.train_device,
        h2h_pairs=args.verify_pairs,
    )
    summary = {
        "teacher": args.teacher,
        "out_bundle": str(out_bundle),
        "model_cfg": {"d_model": args.d_model, "n_heads": args.n_heads, "n_layers": args.n_layers, "ffn_dim": args.ffn_dim},
        "total_wall_s": time.perf_counter() - t0,
        "rounds": round_logs,
        "verification": verify_res,
    }
    txt = json.dumps(summary, indent=2)
    print("\n=== VERIFICATION SUMMARY ===", flush=True)
    print(json.dumps(verify_res, indent=2), flush=True)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
