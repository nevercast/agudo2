#!/usr/bin/env python3
"""End-to-End Offline Search-Augmented Distillation CLI & Zoo Admission Verifier.

Pipeline:
  Teacher (External or Legacy EntityTx)
    -> Stage 1: Fixed-Temp Forward-KL DAgger (Ross et al. 2011; Rusu et al. 2016)
                + Unbiased On-Policy Fitted TD(lambda) HL-Gauss Critic Calibration
                  (Farebrother et al., ICML 2024)
    -> Stage 2: Selective Batched Gumbel MuZero MCTS Search Distillation
                (Danihelka et al., ICLR 2022; Anthony et al., 2017; optional via --stages)
    -> Stage 3: Short KL-Anchored On-Policy PPO Polish with On-Policy Critic Warmup,
                Linear LR Annealing, & Forward-KL Kickstarting/AlphaStar Anchor
                (Schmitt et al., 2018; Vinyals et al., 2019)
    -> 3 Acceptance Gates (Skill Parity/Superiority, Anti-Cheese Consistency, Zoo Throughput)
    -> Zoo-Ready EntityTx Bundle

Examples:
  # Fast high-ROI path (Stages 1 + 3):
  python -m rl.distill.convert_to_zoo --teacher chronos --out-dir runs/distill_chronos --stages 1,3

  # Full 3-stage search-augmented pipeline:
  python -m rl.distill.convert_to_zoo --teacher nexto --out-dir runs/distill_nexto --stages 1,2,3

  # Fast local CPU smoke test:
  python -m rl.distill.convert_to_zoo --teacher element --out-dir runs/_tmp_distill_smoke --stages 1,2,3 --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.distill.dagger_runner import DaggerConfig, run_stage1_dagger
from rl.distill.kl_polish import KLPolishConfig, run_stage3_kl_polish
from rl.distill.search_labeler import SearchConfig, run_stage2_search_distill
from rl.distill.teachers import DistillTeacher
from rl.eval.bots import (
    ATBAGoalShooterBot,
    DelayedKickoffBot,
    DemoChaserBot,
    GoalLineCamperBot,
    policy_act_controls,
)
from rl.eval.fast_batch import BatchedEvalContext
from rl.models import (
    ActorCriticEntityTx,
    factored_active_axis_mask,
    greedy_factored_controls,
    sample_factored_gumbel_max,
    sample_masked_gumbel_max,
)
from rl.zoo.bundle import (
    ACTION_SCHEMA_FACTORED8,
    ACTION_SCHEMA_90V2,
    ALLOWED_OBS_SCHEMAS,
    load_checkpoint_bundle,
    save_checkpoint_bundle,
)
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, TERMINAL_NORMAL, make_sim_group

CHEESE_BOTS: dict[str, type] = {
    "cheese_atba": ATBAGoalShooterBot,
    "cheese_delayed_ko": DelayedKickoffBot,
    "cheese_goal_camper": GoalLineCamperBot,
    "cheese_demo_chaser": DemoChaserBot,
}


def _normal_one_sided_p_value(wins: float, n_games: int, p0: float = 0.5) -> float:
    """One-sided normal approximation p-value for H1: winrate > p0."""
    if n_games <= 0:
        return 1.0
    wr = wins / float(n_games)
    se0 = math.sqrt(p0 * (1.0 - p0) / float(n_games))
    z = (wr - p0) / max(se0, 1e-9)
    return 0.5 * math.erfc(z / math.sqrt(2.0))


@torch.no_grad()
def eval_pair_general(
    policy_a: DistillTeacher,
    policy_b: Any,
    *,
    team_size: int = 1,
    seed_pairs: int = 8,
    regulation_seconds: float = 180.0,
    base_seed: int = 880000,
    sim_threads: int = 4,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Paired side-swapped match evaluator supporting any DistillTeacher vs DistillTeacher/CheeseBot."""
    n_pairs = max(1, int(seed_pairs))
    ts = int(team_size)
    p_per = 2 * ts
    reg_steps = max(1, int(round(float(regulation_seconds) * 15.0)))
    t_per_grp = max(1, min(n_pairs, max(1, sim_threads // 2)))

    sim_kw: dict[str, Any] = {
        "num_arenas": n_pairs,
        "team_size": ts,
        "base_seed": int(base_seed),
        "num_threads": t_per_grp,
        "tick_skip": 8,
        "action_delay": 7,
        "no_touch_seconds": 0.0,
        "max_episode_seconds": 0.0,
        "collision_meshes_dir": repo_root / "assets",
        "pin_memory": False,
        "use_direct_controls": True,
    }
    grp0, buf0 = make_sim_group(**sim_kw)
    grp1, buf1 = make_sim_group(**sim_kw)
    grp0.reset_all()
    grp1.reset_all()

    blue_idx = torch.tensor([a * p_per + lp for a in range(n_pairs) for lp in range(ts)], dtype=torch.long)
    orange_idx = torch.tensor([a * p_per + lp for a in range(n_pairs) for lp in range(ts, p_per)], dtype=torch.long)
    n_half = blue_idx.numel()

    lps_a = [lp for _a in range(n_pairs) for lp in range(ts)] + [lp for _a in range(n_pairs) for lp in range(ts, p_per)]
    lps_b = [lp for _a in range(n_pairs) for lp in range(ts, p_per)] + [lp for _a in range(n_pairs) for lp in range(ts)]

    b_is_teacher = isinstance(policy_b, DistillTeacher)
    b_instances = None if b_is_teacher else [policy_b() for _ in range(2 * n_pairs * ts)]

    n_games = 2 * n_pairs
    ag = np.zeros(n_games, dtype=np.int64)
    og = np.zeros(n_games, dtype=np.int64)

    for _ in range(reg_steps):
        need_st = policy_a.needs_arena_state or (not b_is_teacher) or (b_is_teacher and policy_b.needs_arena_state)
        st0 = [grp0.get_arena_state(a) for a in range(n_pairs)] if need_st else None
        st1 = [grp1.get_arena_state(a) for a in range(n_pairs)] if need_st else None
        all_states = ([s for s in st0 for _ in range(ts)] + [s for s in st1 for _ in range(ts)]) if st0 and st1 else None

        # Side A controls
        ent_a = torch.cat([buf0.entities[blue_idx], buf1.entities[orange_idx]], dim=0)
        em_a = torch.cat([buf0.entity_mask[blue_idx], buf1.entity_mask[orange_idx]], dim=0)
        am_a = torch.cat([buf0.action_mask[blue_idx], buf1.action_mask[orange_idx]], dim=0)
        ctrls_a = policy_a.act_batch_controls(
            entities=ent_a,
            entity_mask=em_a,
            action_mask=am_a,
            arena_states=all_states if policy_a.needs_arena_state else None,
            player_indices=lps_a if policy_a.needs_arena_state else None,
            temperature=0.0,
        )
        ctrls_a_t = torch.from_numpy(ctrls_a)
        buf0.controls[blue_idx] = ctrls_a_t[:n_half]
        buf1.controls[orange_idx] = ctrls_a_t[n_half:]

        # Side B controls
        ent_b = torch.cat([buf0.entities[orange_idx], buf1.entities[blue_idx]], dim=0)
        em_b = torch.cat([buf0.entity_mask[orange_idx], buf1.entity_mask[blue_idx]], dim=0)
        am_b = torch.cat([buf0.action_mask[orange_idx], buf1.action_mask[blue_idx]], dim=0)
        if b_is_teacher:
            ctrls_b = policy_b.act_batch_controls(
                entities=ent_b,
                entity_mask=em_b,
                action_mask=am_b,
                arena_states=all_states if policy_b.needs_arena_state else None,
                player_indices=lps_b if policy_b.needs_arena_state else None,
                temperature=0.0,
            )
            ctrls_b_t = torch.from_numpy(ctrls_b)
        else:
            assert b_instances is not None and all_states is not None
            cb_list = [
                policy_act_controls(b_instances[i], all_states[i], lps_b[i], ent_b[i], em_b[i], am_b[i])
                for i in range(len(b_instances))
            ]
            ctrls_b_t = torch.from_numpy(np.stack(cb_list, axis=0).astype(np.float32))
        buf0.controls[orange_idx] = ctrls_b_t[:n_half]
        buf1.controls[blue_idx] = ctrls_b_t[n_half:]

        grp0.step_first_half_async()
        grp1.step_first_half_async()
        grp0.sync()
        grp1.sync()
        grp0.step_second_half_async()
        grp1.step_second_half_async()
        grp0.sync()
        grp1.sync()

        t0 = buf0.terminals[0::p_per].numpy()
        if np.any(t0 == TERMINAL_NORMAL):
            r0 = buf0.rewards[0::p_per, 0].numpy()
            for a in np.nonzero(t0 == TERMINAL_NORMAL)[0]:
                ai = int(a)
                if r0[ai] > 0.0:
                    ag[ai] += 1
                elif r0[ai] < 0.0:
                    og[ai] += 1
                if b_instances is not None:
                    for s_i in range(ts):
                        b_instances[ai * ts + s_i].reset()

        t1 = buf1.terminals[0::p_per].numpy()
        if np.any(t1 == TERMINAL_NORMAL):
            r1 = buf1.rewards[0::p_per, 0].numpy()
            for a in np.nonzero(t1 == TERMINAL_NORMAL)[0]:
                ai = int(a)
                gi = n_pairs + ai
                if r1[ai] > 0.0:
                    og[gi] += 1
                elif r1[ai] < 0.0:
                    ag[gi] += 1
                if b_instances is not None:
                    for s_i in range(ts):
                        b_instances[(n_pairs + ai) * ts + s_i].reset()

    pts = float(np.where(ag > og, 1.0, np.where(ag == og, 0.5, 0.0)).sum())
    wr = pts / n_games
    se = math.sqrt(max(wr * (1.0 - wr), 1e-4) / n_games)
    return {
        "mode": f"{ts}v{ts}",
        "games": n_games,
        "points": round(pts, 1),
        "winrate": round(wr, 4),
        "se": round(se, 4),
        "ci95": [round(max(0.0, wr - 1.96 * se), 4), round(min(1.0, wr + 1.96 * se), 4)],
        "goals_for": int(ag.sum()),
        "goals_against": int(og.sum()),
    }


@torch.no_grad()
def verify_zoo_throughput_gate(
    bundle_dir: str | Path,
    *,
    device: torch.device,
    batch_size: int = 512,
    bench_iters: int = 40,
    max_latency_ms_cuda: float = 5.0,
) -> dict[str, Any]:
    """Gate 3: Schema compliance, zero-search EntityTx inference, and batch latency on infer_stream."""
    model, meta, _ = load_checkpoint_bundle(bundle_dir, device=device, load_train_state=False)
    model.eval()
    schema_ok = (
        meta.obs_schema in ALLOWED_OBS_SCHEMAS
        and meta.action_schema in {ACTION_SCHEMA_FACTORED8, ACTION_SCHEMA_90V2}
    )

    ent = torch.randn((batch_size, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32, device=device)
    em = torch.ones((batch_size, ENTITY_COUNT), dtype=torch.uint8, device=device)
    am = torch.ones((batch_size, NUM_ACTIONS), dtype=torch.uint8, device=device)
    is_factored = bool(getattr(model, "is_factored", True))

    if device.type == "cuda":
        infer_stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(infer_stream):
            for _ in range(5):
                logits = model.actor_logits(ent, em, am)
                if is_factored:
                    act_m = factored_active_axis_mask(ent, am)
                    sample_factored_gumbel_max(logits, act_m)
                else:
                    sample_masked_gumbel_max(logits)
        infer_stream.synchronize()

        t0 = time.perf_counter()
        with torch.cuda.stream(infer_stream):
            for _ in range(bench_iters):
                logits = model.actor_logits(ent, em, am)
                if is_factored:
                    act_m = factored_active_axis_mask(ent, am)
                    sample_factored_gumbel_max(logits, act_m)
                else:
                    sample_masked_gumbel_max(logits)
        infer_stream.synchronize()
        ms_per_batch = ((time.perf_counter() - t0) / max(1, bench_iters)) * 1000.0
        latency_ok = ms_per_batch <= float(max_latency_ms_cuda)
    else:
        # CPU smoke benchmark (verify correctness and report latency; latency cap applies on CUDA)
        for _ in range(2):
            logits = model.actor_logits(ent[:32], em[:32], am[:32])
            if is_factored:
                greedy_factored_controls(logits)
        t0 = time.perf_counter()
        n_cpu_iters = max(3, min(10, bench_iters))
        for _ in range(n_cpu_iters):
            logits = model.actor_logits(ent[:32], em[:32], am[:32])
            if is_factored:
                greedy_factored_controls(logits)
        ms_per_batch = ((time.perf_counter() - t0) / n_cpu_iters) * 1000.0
        latency_ok = True

    return {
        "passed": bool(schema_ok and latency_ok),
        "schema_ok": schema_ok,
        "latency_ok": latency_ok,
        "obs_schema": meta.obs_schema,
        "action_schema": meta.action_schema,
        "arch_name": meta.arch_name,
        "policy_hash": meta.policy_hash,
        "device": str(device),
        "batch_size": batch_size if device.type == "cuda" else 32,
        "ms_per_batch": round(ms_per_batch, 3),
        "max_latency_ms_cuda": float(max_latency_ms_cuda),
    }


def run_acceptance_gates(
    *,
    student_bundle: Path,
    teacher_spec: str,
    modes: list[int],
    device: torch.device,
    sim_threads: int,
    gate_pairs: int,
    gauntlet_pairs: int,
    gauntlet_anchors: list[str],
    regulation_seconds: float,
    worst_case_tol: float,
    max_latency_ms_cuda: float,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run all 3 Zoo Admission Acceptance Gates from Section 5 of the proposal."""
    ev_ctx = BatchedEvalContext(device=str(device), sim_threads=sim_threads, repo_root=repo_root)

    # Gate 1: Skill Parity / Superiority against raw teacher
    gate1_modes: dict[str, Any] = {}
    gate1_passed = True
    for ts in modes:
        ev = ev_ctx.eval_matchup(
            bundle=student_bundle,
            opp_spec=teacher_spec,
            team_size=ts,
            temp=0.0,
            seed_pairs=gate_pairs,
            regulation_seconds=regulation_seconds,
            base_seed=600000 + ts * 1000,
        )
        wr = float(ev["winrate"])
        se = float(ev["se"])
        p_sup = _normal_one_sided_p_value(float(ev["points"]), int(ev["games"]), p0=0.5)
        passed_m = wr >= 0.50
        gate1_passed = gate1_passed and passed_m
        gate1_modes[f"{ts}v{ts}"] = {
            **ev,
            "ci95": [round(max(0.0, wr - 1.96 * se), 4), round(min(1.0, wr + 1.96 * se), 4)],
            "p_superiority": round(p_sup, 5),
            "superior_p05": bool(p_sup < 0.05 and wr > 0.50),
            "passed_parity": passed_m,
        }

    # Gate 2: Consistency / Anti-Cheese Gate (worst-case win rate vs Gauntlet anchors)
    gate2_anchors: dict[str, Any] = {}
    student_wrs: list[float] = []
    teacher_wrs: list[float] = []
    if gauntlet_anchors and gauntlet_pairs > 0:
        stu_wrap = DistillTeacher(student_bundle, device=device, repo_root=repo_root)
        tch_wrap = DistillTeacher(teacher_spec, device=device, repo_root=repo_root)
        for idx, anchor_name in enumerate(gauntlet_anchors):
            key = anchor_name.strip().lower()
            seed_a = 720000 + idx * 1000
            if key in CHEESE_BOTS:
                opp_obj: Any = CHEESE_BOTS[key]
            else:
                opp_obj = DistillTeacher(key, device=device, repo_root=repo_root)
            stu_ev = eval_pair_general(
                stu_wrap,
                opp_obj,
                team_size=1,
                seed_pairs=gauntlet_pairs,
                regulation_seconds=regulation_seconds,
                base_seed=seed_a,
                sim_threads=sim_threads,
                repo_root=repo_root,
            )
            tch_ev = eval_pair_general(
                tch_wrap,
                opp_obj,
                team_size=1,
                seed_pairs=gauntlet_pairs,
                regulation_seconds=regulation_seconds,
                base_seed=seed_a,
                sim_threads=sim_threads,
                repo_root=repo_root,
            )
            student_wrs.append(float(stu_ev["winrate"]))
            teacher_wrs.append(float(tch_ev["winrate"]))
            gate2_anchors[key] = {
                "student": stu_ev,
                "teacher": tch_ev,
                "delta_wr": round(float(stu_ev["winrate"]) - float(tch_ev["winrate"]), 4),
            }
        stu_worst = min(student_wrs)
        tch_worst = min(teacher_wrs)
        gate2_passed = stu_worst >= (tch_worst - float(worst_case_tol))
    else:
        stu_worst = 1.0
        tch_worst = 1.0
        gate2_passed = True

    # Gate 3: Zoo Throughput & Schema Gate
    gate3 = verify_zoo_throughput_gate(
        student_bundle,
        device=device,
        max_latency_ms_cuda=max_latency_ms_cuda,
    )

    all_passed = bool(gate1_passed and gate2_passed and gate3["passed"])
    return {
        "admitted": all_passed,
        "gate1_skill_parity": {
            "passed": gate1_passed,
            "modes": gate1_modes,
        },
        "gate2_anti_cheese_consistency": {
            "passed": gate2_passed,
            "student_worst_wr": round(stu_worst, 4),
            "teacher_worst_wr": round(tch_worst, 4),
            "tolerance": float(worst_case_tol),
            "anchors": gate2_anchors,
        },
        "gate3_zoo_throughput": gate3,
    }


def _parse_stages(spec: str) -> list[int]:
    stages = [int(x.strip()) for x in spec.split(",") if x.strip()]
    for s in stages:
        if s not in (1, 2, 3):
            raise ValueError(f"Invalid stage {s}; expected subset of 1,2,3")
    return stages


def _parse_snapshot_banks(items: list[str] | None) -> dict[int, str]:
    out: dict[int, str] = {}
    if not items:
        return out
    for it in items:
        if "=" not in it:
            raise ValueError(f"--snapshot-bank expects TEAM_SIZE=PATH (e.g. 1=data/subgames_1v1.bin), got {it!r}")
        k, v = it.split("=", 1)
        out[int(k.strip())] = v.strip()
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Offline Search-Augmented Distillation to EntityTx (Stages 1 -> 2 -> 3 -> Zoo Bundle)"
    )
    ap.add_argument("--teacher", type=str, required=True, help="External bot (nexto|necto|element|london|chronos) or EntityTx bundle path")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory for stage summaries, bundles, and admission report")
    ap.add_argument("--zoo-out", type=str, default="", help="Optional final Zoo seed destination directory (written only if admitted or --force-export)")
    ap.add_argument("--stages", type=str, default="1,2,3", help="Comma-separated stages to run (e.g. '1,3' or '1,2,3')")
    ap.add_argument("--init-bundle", type=str, default="", help="Existing EntityTx bundle to start from (required if stage 1 is skipped)")
    ap.add_argument("--critic-path", type=str, default="", help="Existing Stage 1 HLGaussCritic .pt path (optional when resuming at stage 2)")
    ap.add_argument("--modes", type=int, nargs="+", default=None, help="Modes to train/eval (e.g. 1 2 3); defaults to teacher's supported modes")
    ap.add_argument("--action-space", choices=["factored8", "discrete90"], default="factored8")
    ap.add_argument("--equivariant-x-mirror", action="store_true", default=False)
    ap.add_argument("--snapshot-bank", action="append", default=None, help="Repeatable TEAM_SIZE=PATH snapshot bank (e.g. --snapshot-bank 1=data/subgames_1v1.bin)")

    # Architecture (defaults preserve EntityTx v2 per AGENTS.md)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--ffn-dim", type=int, default=768)

    # Stage 1 knobs
    ap.add_argument(
        "--teacher-temp",
        type=float,
        default=None,
        help="Constant teacher softmax temperature (default: teacher-specific, e.g. 0.15 for Chronos; <=0 opts into legacy --h-max cap)",
    )
    ap.add_argument("--h-max", type=float, default=0.75, help="Legacy per-state teacher entropy cap in nats (used only when --teacher-temp <= 0)")
    ap.add_argument("--reverse-kl-weight", type=float, default=0.0, help="Weight on Reverse KL in Stage 1/2 blend (0.0 = pure Forward KL)")
    ap.add_argument("--s1-last-controls-dropout", type=float, default=0.0, help="Opt-in probability of zeroing entities[:, 7, 18:26] during Stage 1 actor training")
    ap.add_argument("--dagger-rounds", type=int, default=3)
    ap.add_argument("--base-frames", type=int, default=600_000)
    ap.add_argument("--dagger-frames", type=int, default=400_000)
    ap.add_argument("--val-frames", type=int, default=40_000)
    ap.add_argument("--s1-epochs", type=int, default=10)
    ap.add_argument("--s1-arenas", type=int, default=128, help="Concurrent SimGroup arenas for Stage 1 DAgger collection")
    ap.add_argument("--s1-batch-size", type=int, default=4096)
    ap.add_argument("--s1-lr", type=float, default=6e-4)
    ap.add_argument("--critic-epochs", type=int, default=6, help="Backward-compat fallback epochs when --critic-epochs-per-iter <= 0")
    ap.add_argument("--critic-td-iters", type=int, default=4, help="Outer Fitted TD(lambda) iterations for Stage 1 HL-Gauss critic")
    ap.add_argument("--critic-epochs-per-iter", type=int, default=2, help="HL-Gauss optimization epochs per Fitted TD(lambda) iteration")
    ap.add_argument("--critic-rollout-frames", type=int, default=200_000, help="On-policy student rollout frames per mode for Stage 1 critic calibration")
    ap.add_argument("--critic-gae-lambda", type=float, default=0.95, help="TD(lambda) trace parameter for Stage 1 HL-Gauss critic calibration")

    # Stage 2 knobs (Batched Gumbel MuZero MCTS, Danihelka et al., ICLR 2022)
    ap.add_argument("--s2-rollout-frames", type=int, default=100_000)
    ap.add_argument("--s2-gate-frac", type=float, default=0.125)
    ap.add_argument("--s2-gate-dv-thresh", type=float, default=0.15)
    ap.add_argument("--s2-gate-entropy-thresh", type=float, default=2.80)
    ap.add_argument("--s2-gate-ball-prox", type=float, default=500.0)
    ap.add_argument("--s2-max-roots", type=int, default=8_000)
    ap.add_argument("--s2-num-simulations", type=int, default=48, help="Total Gumbel MuZero MCTS simulations per root (>= --s2-candidates)")
    ap.add_argument("--s2-candidates", type=int, default=16, help="Initial Gumbel-Top-m root candidates (clamped to #legal)")
    ap.add_argument("--s2-edge-steps", type=int, default=1, help="Decision steps per MCTS tree edge (1 = tick_skip=8 ticks)")
    ap.add_argument("--s2-c-visit", type=float, default=50.0, help="Danihelka et al. (2022) Eq. 8 c_visit scale")
    ap.add_argument("--s2-c-scale", type=float, default=1.0, help="Danihelka et al. (2022) Eq. 8 c_scale multiplier")
    ap.add_argument("--s2-prior-source", choices=["student", "teacher"], default="student", help="Root prior policy source for Gumbel MuZero")
    ap.add_argument("--s2-rescale-values", action="store_true", default=False, help="Min-max rescale completed_q over legal actions (default False for [-1, 1] sparse goals)")
    ap.add_argument("--s2-batch-roots", type=int, default=8)
    ap.add_argument("--s2-opp-perturb-frac", type=float, default=0.35)
    ap.add_argument("--s2-opp-perturb-temp", type=float, default=1.0)
    ap.add_argument("--s2-ego-rollout-policy", choices=["student", "teacher"], default="student")
    ap.add_argument("--s2-opp-rollout-policy", choices=["student", "teacher", "zoo_mix"], default="student")
    ap.add_argument("--s2-ego-rollout-temp", type=float, default=0.0)
    ap.add_argument("--s2-epochs", type=int, default=2)
    ap.add_argument("--s2-lr", type=float, default=1e-4)
    ap.add_argument("--s2-search-weight", type=float, default=0.15)
    ap.add_argument("--s2-anchor-kl-weight", type=float, default=0.25)
    ap.add_argument("--s2-anchor-kl-dir", choices=["forward", "reverse", "blend"], default="forward")

    # Stage 3 knobs (KL-Anchored On-Policy PPO Polish)
    ap.add_argument("--s3-total-steps", type=int, default=50_000_000)
    ap.add_argument("--s3-arenas-per-mode", type=int, default=32)
    ap.add_argument("--s3-steps-per-rollout", type=int, default=64)
    ap.add_argument("--s3-teacher-frac", type=float, default=0.70)
    ap.add_argument("--s3-critic-warmup-steps", type=int, default=2_000_000, help="On-policy V_sparse warmup steps before unfreezing actor PPO updates")
    ap.add_argument("--s3-kl-alpha-start", type=float, default=0.10)
    ap.add_argument("--s3-kl-alpha-end", type=float, default=0.005)
    ap.add_argument("--s3-kl-direction", choices=["forward", "reverse", "blend"], default="forward", help="Anchor KL direction: forward (Kickstarting/AlphaStar) | reverse (RLHF/VPT) | blend")
    ap.add_argument("--s3-actor-lr", type=float, default=1e-4)
    ap.add_argument("--s3-critic-lr", type=float, default=2e-4)
    ap.add_argument("--s3-no-anneal-lr", action="store_true", default=False, help="Disable linear LR annealing (default anneals peak -> 0.1*peak over total_steps)")
    ap.add_argument("--s3-min-steady-sps", type=float, default=None, help="Low-SPS watchdog threshold (default None -> auto 15k on CUDA non-smoke, 0 on CPU/smoke; 0 disables)")
    ap.add_argument("--zoo-bundles", nargs="*", default=[], help="Optional Zoo bundles for Stage 2/3 opponent diversity")

    # Acceptance Gates
    ap.add_argument("--skip-gates", action="store_true", default=False)
    ap.add_argument("--gate-pairs", type=int, default=100, help="Paired seeds vs raw teacher (100 -> 200 games/mode)")
    ap.add_argument("--gauntlet-pairs", type=int, default=8, help="Paired seeds per Gauntlet/cheese anchor (8 -> 16 games)")
    ap.add_argument(
        "--gauntlet-anchors",
        nargs="*",
        default=["nexto", "london", "cheese_atba", "cheese_delayed_ko"],
        help="Benchmarks for Gate 2 worst-case consistency check",
    )
    ap.add_argument("--regulation-seconds", type=float, default=180.0)
    ap.add_argument("--worst-case-tol", type=float, default=0.05)
    ap.add_argument("--max-latency-ms-cuda", type=float, default=5.0)
    ap.add_argument("--force-export", action="store_true", default=False, help="Export to --zoo-out even if gates fail")

    # Runtime
    ap.add_argument("--sim-threads", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--use-bf16", action="store_true", default=False, help="Opt-in bf16 autocast for training updates (external teachers & rollout/eval stay fp32)")
    ap.add_argument("--seed", type=int, default=20260905)
    ap.add_argument("--smoke", action="store_true", default=False, help="Fast local CPU/GPU end-to-end smoke run")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.smoke:
        args.d_model = 64
        args.n_heads = 4
        args.n_layers = 1
        args.ffn_dim = 128
        args.dagger_rounds = 1
        args.base_frames = 256
        args.dagger_frames = 256
        args.val_frames = 128
        args.s1_epochs = 1
        args.s1_batch_size = 128
        args.critic_epochs = 1
        args.critic_td_iters = 2
        args.critic_epochs_per_iter = 1
        args.critic_rollout_frames = 256
        args.s2_rollout_frames = 128
        args.s2_gate_ball_prox = 4500.0
        args.s2_max_roots = 4
        args.s2_num_simulations = 12
        args.s2_candidates = 4
        args.s2_edge_steps = 1
        args.s2_batch_roots = 2
        args.s2_epochs = 1
        args.s3_total_steps = 512
        args.s3_critic_warmup_steps = 128
        args.s3_arenas_per_mode = 4
        args.s3_steps_per_rollout = 8
        args.s3_min_steady_sps = 0.0
        args.gate_pairs = 1
        args.gauntlet_pairs = 1
        args.gauntlet_anchors = ["cheese_atba"]
        args.regulation_seconds = 5.0
        if args.modes is None:
            args.modes = [1]

    t_all = time.perf_counter()
    stages = _parse_stages(args.stages)
    snap_banks = _parse_snapshot_banks(args.snapshot_bank)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        args.device if (args.device != "auto") else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    sim_threads = int(args.sim_threads) if args.sim_threads > 0 else max(1, os.cpu_count() or 4)

    cur_bundle = args.init_bundle or ""
    cur_critic = args.critic_path or ""
    report: dict[str, Any] = {
        "teacher": args.teacher,
        "stages_requested": stages,
        "stages": {},
    }

    # --- Stage 1: Fixed-Temp Forward-KL DAgger + On-Policy TD(lambda) HL-Gauss Critic ---
    if 1 in stages:
        s1_cfg = DaggerConfig(
            teacher=args.teacher,
            out_dir=str(out_dir / "stage1"),
            modes=args.modes,
            action_space=args.action_space,
            equivariant_x_mirror=args.equivariant_x_mirror,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            ffn_dim=args.ffn_dim,
            init_bundle=cur_bundle or None,
            teacher_temp=args.teacher_temp,
            h_max=args.h_max,
            reverse_kl_weight=args.reverse_kl_weight,
            dagger_rounds=args.dagger_rounds,
            base_frames_per_mode=args.base_frames,
            dagger_frames_per_mode=args.dagger_frames,
            val_frames_per_mode=args.val_frames,
            epochs=args.s1_epochs,
            batch_size=args.s1_batch_size,
            lr=args.s1_lr,
            last_controls_dropout_prob=args.s1_last_controls_dropout,
            critic_gae_lambda=args.critic_gae_lambda,
            critic_td_iters=args.critic_td_iters,
            critic_epochs_per_iter=args.critic_epochs_per_iter,
            critic_rollout_frames_per_mode=args.critic_rollout_frames,
            critic_epochs=args.critic_epochs,
            critic_batch_size=min(2048, args.s1_batch_size),
            num_arenas=4 if args.smoke else int(args.s1_arenas),
            sim_threads=sim_threads,
            snapshot_banks=snap_banks,
            device=str(device),
            use_bf16=bool(args.use_bf16),
            seed=args.seed,
        )
        s1_res = run_stage1_dagger(s1_cfg)
        report["stages"]["stage1"] = s1_res
        cur_bundle = s1_res["final_bundle"]
        cur_critic = s1_res.get("critic_path") or cur_critic
        modes = s1_res["modes"]
    else:
        if not cur_bundle or not Path(cur_bundle).is_dir():
            raise ValueError("Skipping Stage 1 requires --init-bundle pointing to an existing EntityTx bundle")
        tch_probe = DistillTeacher(args.teacher, device="cpu", repo_root=REPO_ROOT)
        modes = list(args.modes) if args.modes else list(tch_probe.supported_modes)

    # --- Stage 2: Selective Batched Gumbel MuZero MCTS Search Distillation ---
    if 2 in stages:
        s2_cfg = SearchConfig(
            teacher=args.teacher,
            init_bundle=cur_bundle,
            out_dir=str(out_dir / "stage2"),
            critic_path=cur_critic or None,
            modes=modes,
            rollout_frames_per_mode=args.s2_rollout_frames,
            target_gate_fraction=args.s2_gate_frac,
            gate_dv_thresh=args.s2_gate_dv_thresh,
            gate_entropy_thresh=args.s2_gate_entropy_thresh,
            gate_ball_prox_uu=args.s2_gate_ball_prox,
            max_search_roots_per_mode=args.s2_max_roots,
            num_simulations=args.s2_num_simulations,
            num_candidates=args.s2_candidates,
            edge_steps=args.s2_edge_steps,
            c_visit=args.s2_c_visit,
            c_scale=args.s2_c_scale,
            rescale_values=bool(args.s2_rescale_values),
            prior_source=args.s2_prior_source,
            search_batch_roots=args.s2_batch_roots,
            opp_perturb_frac=args.s2_opp_perturb_frac,
            opp_perturb_temp=args.s2_opp_perturb_temp,
            ego_rollout_policy=args.s2_ego_rollout_policy,
            opp_rollout_policy=args.s2_opp_rollout_policy,
            ego_rollout_temp=args.s2_ego_rollout_temp,
            zoo_opp_bundles=list(args.zoo_bundles),
            teacher_temp=args.teacher_temp,
            h_max=args.h_max,
            reverse_kl_weight=args.reverse_kl_weight,
            epochs=args.s2_epochs,
            lr=args.s2_lr,
            search_loss_weight=args.s2_search_weight,
            anchor_kl_weight=args.s2_anchor_kl_weight,
            anchor_kl_direction=args.s2_anchor_kl_dir,
            batch_size=min(2048, args.s1_batch_size),
            collect_arenas=4 if args.smoke else 16,
            sim_threads=sim_threads,
            snapshot_banks=snap_banks,
            use_bf16=bool(args.use_bf16),
            device=str(device),
            seed=args.seed + 2000,
        )
        s2_res = run_stage2_search_distill(s2_cfg)
        report["stages"]["stage2"] = s2_res
        cur_bundle = s2_res["final_bundle"]

    # --- Stage 3: Short KL-Anchored On-Policy PPO Polish (Kickstarting / AlphaStar) ---
    if 3 in stages:
        s3_cfg = KLPolishConfig(
            teacher=args.teacher,
            init_bundle=cur_bundle,
            anchor_bundle=cur_bundle,
            out_dir=str(out_dir / "stage3"),
            modes=modes,
            total_steps=args.s3_total_steps,
            num_arenas_per_mode=args.s3_arenas_per_mode,
            steps_per_rollout=args.s3_steps_per_rollout,
            sim_threads=sim_threads,
            teacher_arena_fraction=args.s3_teacher_frac,
            zoo_bundles=list(args.zoo_bundles),
            snapshot_banks=snap_banks,
            kl_alpha_start=args.s3_kl_alpha_start,
            kl_alpha_end=args.s3_kl_alpha_end,
            kl_direction=args.s3_kl_direction,
            critic_warmup_steps=args.s3_critic_warmup_steps,
            actor_lr=args.s3_actor_lr,
            critic_lr=args.s3_critic_lr,
            anneal_lr=not bool(args.s3_no_anneal_lr),
            minibatch_size=min(4096, max(64, args.s1_batch_size)),
            min_steady_sps=args.s3_min_steady_sps,
            checkpoint_interval_iters=2 if args.smoke else 10,
            use_bf16=bool(args.use_bf16),
            device=str(device),
            seed=args.seed + 3000,
        )
        s3_res = run_stage3_kl_polish(s3_cfg)
        report["stages"]["stage3"] = s3_res
        cur_bundle = s3_res["final_bundle"]

    report["final_candidate_bundle"] = cur_bundle

    # --- Acceptance Gates ---
    admitted = True
    if not args.skip_gates:
        gates = run_acceptance_gates(
            student_bundle=Path(cur_bundle),
            teacher_spec=args.teacher,
            modes=modes,
            device=device,
            sim_threads=sim_threads,
            gate_pairs=args.gate_pairs,
            gauntlet_pairs=args.gauntlet_pairs,
            gauntlet_anchors=list(args.gauntlet_anchors),
            regulation_seconds=args.regulation_seconds,
            worst_case_tol=args.worst_case_tol,
            max_latency_ms_cuda=args.max_latency_ms_cuda,
            repo_root=REPO_ROOT,
        )
        report["acceptance_gates"] = gates
        admitted = bool(gates["admitted"])
        print(
            f"[Gates] admitted={admitted} | "
            f"G1_parity={gates['gate1_skill_parity']['passed']} | "
            f"G2_consistency={gates['gate2_anti_cheese_consistency']['passed']} | "
            f"G3_throughput={gates['gate3_zoo_throughput']['passed']} "
            f"({gates['gate3_zoo_throughput']['ms_per_batch']} ms)",
            flush=True,
        )

    # --- Export Zoo-Ready EntityTx Bundle ---
    exported_path: str | None = None
    if args.zoo_out and (admitted or args.force_export):
        zoo_dst = Path(args.zoo_out)
        final_model, final_meta, _ = load_checkpoint_bundle(cur_bundle, device="cpu", load_train_state=False)
        save_checkpoint_bundle(
            zoo_dst,
            final_model,
            step=final_meta.step,
            iteration=final_meta.iteration,
            run_name=f"zoo-distill-{Path(args.teacher).name}",
            parent_policy_hash=final_meta.policy_hash,
        )
        # Annotate supported_modes inside meta.json while preserving BundleMeta compatibility
        meta_file = zoo_dst / "meta.json"
        meta_raw = json.loads(meta_file.read_text(encoding="utf-8"))
        meta_raw["supported_modes"] = modes
        meta_file.write_text(json.dumps(meta_raw, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        exported_path = str(zoo_dst)
        print(f"[Zoo Export] Saved Zoo-ready EntityTx bundle -> {zoo_dst} (modes={modes})", flush=True)

    report["admitted"] = admitted
    report["exported_zoo_bundle"] = exported_path
    report["wall_seconds"] = round(time.perf_counter() - t_all, 2)
    (out_dir / "conversion_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Done] Report written to {out_dir / 'conversion_report.json'} (wall={report['wall_seconds']}s)", flush=True)
    return report


if __name__ == "__main__":
    main()
