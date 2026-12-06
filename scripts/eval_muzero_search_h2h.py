#!/usr/bin/env python3
"""Paired Side-Swapped H2H Benchmark: EntityTx + MuZeroSearchFrontend vs Raw EntityTx (or External Bot).

Runs `2 * seed_pairs` side-swapped matches in lockstep across two paired RocketSim v3 SimGroups
(`grp0`: Search=Blue vs Opponent=Orange; `grp1`: Opponent=Blue vs Search=Orange) so all live
search roots execute in ONE batched GPU + SimGroup pass per game tick.

Example (30-game paired H2H of gen4_4b + 2-second lookahead MuZeroSearcher vs raw gen4_4b):
    python -u scripts/eval_muzero_search_h2h.py \
        --bundle runs/checkpoints/gen4_4b_final \
        --opp runs/checkpoints/gen4_4b_final \
        --seed-pairs 15 \
        --regulation-seconds 180 \
        --edge-steps 6 \
        --num-candidates 8 \
        --num-simulations 32 \
        --device cuda \
        --json-out runs/muzero_search_4b_h2h.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.curriculum.dataset import load_snapshot_bank
from rl.distill.fast_obs import RawStateBuffers
from rl.distill.search_frontend import MuZeroFrontendConfig, MuZeroSearchFrontend
from rl.distill.teachers import DistillTeacher, EXTERNAL_TEACHERS
from rl.eval.fast_batch import _entity_tx_act_batch
from rl.zoo.bundle import load_checkpoint_bundle
from sim_core import TERMINAL_NORMAL, make_sim_group

KICKOFF_GOAL_MAX_STEPS = 60  # 4.0 seconds at 15 Hz (matches rl/eval/fast_batch.py)


def _normal_one_sided_p(points: float, n_games: int, p0: float = 0.5) -> float:
    if n_games <= 0:
        return 1.0
    wr = points / float(n_games)
    se0 = math.sqrt(p0 * (1.0 - p0) / float(n_games))
    z = (wr - p0) / max(se0, 1e-9)
    return 0.5 * math.erfc(z / math.sqrt(2.0))


@torch.no_grad()
def run_muzero_search_h2h(
    *,
    bundle: str,
    opp_spec: str,
    frontend_cfg: MuZeroFrontendConfig,
    seed_pairs: int = 15,
    regulation_seconds: float = 180.0,
    base_seed: int = 880000,
    opp_temp: float = 0.0,
    search_every: int = 1,
    snapshot_bank: str | None = None,
    kickoff_weight: float = 1.0,
    progress_every_steps: int = 150,
    sim_threads: int = 0,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run paired side-swapped H2H matches of `bundle + MuZeroSearchFrontend` vs `opp_spec`."""
    t0 = time.perf_counter()
    n_pairs = max(1, int(seed_pairs))
    ts = int(frontend_cfg.team_size)
    p_per = 2 * ts
    tick_skip = int(frontend_cfg.tick_skip)
    hz = 120.0 / float(tick_skip)
    reg_steps = max(1, int(round(float(regulation_seconds) * hz)))
    stride = max(1, int(search_every))

    frontend = MuZeroSearchFrontend(frontend_cfg)
    device = frontend.device

    opp_key = str(opp_spec).strip().lower()
    opp_is_external = opp_key in EXTERNAL_TEACHERS
    opp_is_same_bundle = (not opp_is_external) and (Path(opp_spec).resolve() == Path(bundle).resolve())
    opp_entity: Any = None
    opp_teacher: DistillTeacher | None = None
    if opp_is_external:
        opp_teacher = DistillTeacher(opp_key, device=device, repo_root=repo_root)
    elif opp_is_same_bundle:
        opp_entity = frontend.model
    else:
        opp_entity, _, _ = load_checkpoint_bundle(opp_spec, device=device, load_train_state=False)
        opp_entity.eval()

    threads = int(sim_threads) if sim_threads > 0 else max(2, os.cpu_count() or 4)
    t_per_grp = max(1, min(n_pairs, max(1, threads // 2)))

    sim_kw: dict[str, Any] = {
        "num_arenas": n_pairs,
        "team_size": ts,
        "base_seed": int(base_seed),
        "num_threads": t_per_grp,
        "tick_skip": tick_skip,
        "action_delay": min(tick_skip - 1, 7),
        "no_touch_seconds": 0.0,
        "max_episode_seconds": 0.0,
        "collision_meshes_dir": repo_root / "assets",
        "pin_memory": (device.type == "cuda"),
        "use_direct_controls": True,
    }
    grp0, buf0 = make_sim_group(**sim_kw)
    grp1, buf1 = make_sim_group(**sim_kw)

    has_snaps = bool(snapshot_bank and Path(snapshot_bank).is_file())
    if has_snaps and snapshot_bank is not None:
        snaps, _ = load_snapshot_bank(snapshot_bank)
        snaps = [s for s in snaps if s.num_blue == ts and s.num_orange == ts]
        if snaps:
            kw = float(max(0.0, min(1.0, kickoff_weight)))
            grp0.push_snapshots(snaps)
            grp1.push_snapshots(snaps)
            grp0.set_setter_weights([kw, 0.0, 1.0 - kw])
            grp1.set_setter_weights([kw, 0.0, 1.0 - kw])

    grp0.reset_all()
    grp1.reset_all()

    raw0 = RawStateBuffers(grp0, pin_memory=(device.type == "cuda")) if (opp_teacher and opp_teacher.needs_arena_state) else None
    raw1 = RawStateBuffers(grp1, pin_memory=(device.type == "cuda")) if (opp_teacher and opp_teacher.needs_arena_state) else None

    blue_idx = torch.tensor([a * p_per + lp for a in range(n_pairs) for lp in range(ts)], dtype=torch.long)
    orange_idx = torch.tensor([a * p_per + lp for a in range(n_pairs) for lp in range(ts, p_per)], dtype=torch.long)
    n_half = int(blue_idx.numel())

    # Arena & local-player indices for search side (Blue in grp0, Orange in grp1)
    search_lps = [lp for _a in range(n_pairs) for lp in range(ts)] + [lp for _a in range(n_pairs) for lp in range(ts, p_per)]
    opp_arenas_t = torch.tensor([a for a in range(n_pairs) for _ in range(ts)], dtype=torch.long, device=device)
    opp_lps0_t = torch.tensor([lp for _a in range(n_pairs) for lp in range(ts, p_per)], dtype=torch.long, device=device)
    opp_lps1_t = torch.tensor([lp for _a in range(n_pairs) for lp in range(ts)], dtype=torch.long, device=device)

    n_games = 2 * n_pairs
    search_goals = np.zeros(n_games, dtype=np.int64)
    opp_goals = np.zeros(n_games, dtype=np.int64)
    ko_for = open_for = ko_against = open_against = 0
    steps_since_goal0 = np.zeros(n_pairs, dtype=np.int64)
    steps_since_goal1 = np.zeros(n_pairs, dtype=np.int64)

    # Search telemetry accumulators
    search_steps = 0
    override_sum = 0.0
    q_gain_sum = 0.0
    mean_depth_sum = 0.0
    max_depth_ever = 0.0
    mean_lookahead_sum = 0.0
    max_lookahead_ever = 0.0
    term_hits_total = 0.0
    search_wall_ms_total = 0.0

    print(
        f"[MuZero H2H] {Path(bundle).name} + MuZeroSearch({frontend.action_mode}, m={frontend.m_cands}, "
        f"sims={frontend.num_simulations}, edge={frontend.edge_steps} [{frontend.seconds_per_edge:.2f}s/edge], "
        f"gamma={frontend_cfg.search_gamma}, hold={frontend.action_hold_steps}, stride={stride}) "
        f"vs {opp_spec} | {n_games} paired games x {regulation_seconds:.0f}s ({reg_steps} steps) on {device}",
        flush=True,
    )

    for step in range(reg_steps):
        # 1) Search-wrapped side (Blue in grp0, Orange in grp1)
        ent_s = torch.cat([buf0.entities[blue_idx], buf1.entities[orange_idx]], dim=0)
        em_s = torch.cat([buf0.entity_mask[blue_idx], buf1.entity_mask[orange_idx]], dim=0)
        am_s = torch.cat([buf0.action_mask[blue_idx], buf1.action_mask[orange_idx]], dim=0)

        if step % stride == 0:
            snaps_s: list[Any] = []
            for a in range(n_pairs):
                s0 = grp0.capture_snapshot(a)
                for _ in range(ts):
                    snaps_s.append(s0)
            for a in range(n_pairs):
                s1 = grp1.capture_snapshot(a)
                for _ in range(ts):
                    snaps_s.append(s1)

            ctrls_s, s_diag = frontend.act_batch(snaps_s, search_lps, ent_s, em_s, am_s)
            search_steps += 1
            override_sum += float(s_diag.get("override_rate", 0.0))
            q_gain_sum += float(s_diag.get("expected_q_gain", 0.0))
            mean_depth_sum += float(s_diag.get("mean_tree_depth", 0.0))
            max_depth_ever = max(max_depth_ever, float(s_diag.get("max_tree_depth", 0.0)))
            mean_lookahead_sum += float(s_diag.get("mean_lookahead_s", 0.0))
            max_lookahead_ever = max(max_lookahead_ever, float(s_diag.get("max_lookahead_s", 0.0)))
            term_hits_total += float(s_diag.get("terminal_hits", 0.0))
            search_wall_ms_total += float(s_diag.get("wall_ms", 0.0))
        else:
            ctrls_s = _entity_tx_act_batch(
                frontend.model, ent_s, em_s, am_s, device=device, use_bf16=False, temperature=0.0
            )

        buf0.controls[blue_idx] = ctrls_s[:n_half]
        buf1.controls[orange_idx] = ctrls_s[n_half:]

        # 2) Raw opponent side (Orange in grp0, Blue in grp1)
        ent_o = torch.cat([buf0.entities[orange_idx], buf1.entities[blue_idx]], dim=0)
        em_o = torch.cat([buf0.entity_mask[orange_idx], buf1.entity_mask[blue_idx]], dim=0)
        am_o = torch.cat([buf0.action_mask[orange_idx], buf1.action_mask[blue_idx]], dim=0)

        if opp_teacher is not None:
            if raw0 is not None and raw1 is not None:
                raw0.capture(grp0)
                raw1.capture(grp1)
                c_o0 = opp_teacher.act_batch_controls(
                    entities=buf0.entities[orange_idx],
                    entity_mask=buf0.entity_mask[orange_idx],
                    action_mask=buf0.action_mask[orange_idx],
                    raw_states=raw0.to_device(device),
                    arena_indices=opp_arenas_t,
                    player_indices=opp_lps0_t,
                    temperature=opp_temp,
                )
                c_o1 = opp_teacher.act_batch_controls(
                    entities=buf1.entities[blue_idx],
                    entity_mask=buf1.entity_mask[blue_idx],
                    action_mask=buf1.action_mask[blue_idx],
                    raw_states=raw1.to_device(device),
                    arena_indices=opp_arenas_t,
                    player_indices=opp_lps1_t,
                    temperature=opp_temp,
                )
                buf0.controls[orange_idx] = torch.from_numpy(c_o0)
                buf1.controls[blue_idx] = torch.from_numpy(c_o1)
            else:
                st0 = [grp0.get_arena_state(a) for a in range(n_pairs) for _ in range(ts)]
                st1 = [grp1.get_arena_state(a) for a in range(n_pairs) for _ in range(ts)]
                c_o = opp_teacher.act_batch_controls(
                    entities=ent_o,
                    entity_mask=em_o,
                    action_mask=am_o,
                    arena_states=st0 + st1,
                    player_indices=opp_lps0_t.cpu().tolist() + opp_lps1_t.cpu().tolist(),
                    temperature=opp_temp,
                )
                c_o_t = torch.from_numpy(c_o)
                buf0.controls[orange_idx] = c_o_t[:n_half]
                buf1.controls[blue_idx] = c_o_t[n_half:]
        else:
            ctrls_o = _entity_tx_act_batch(
                opp_entity, ent_o, em_o, am_o, device=device, use_bf16=False, temperature=opp_temp
            )
            buf0.controls[orange_idx] = ctrls_o[:n_half]
            buf1.controls[blue_idx] = ctrls_o[n_half:]

        # 3) Step both paired SimGroups in parallel
        grp0.step_first_half_async()
        grp1.step_first_half_async()
        grp0.sync()
        grp1.sync()
        grp0.step_second_half_async()
        grp1.step_second_half_async()
        grp0.sync()
        grp1.sync()

        steps_since_goal0 += 1
        steps_since_goal1 += 1

        t0_a = buf0.terminals[0::p_per].numpy()
        if np.any(t0_a == TERMINAL_NORMAL):
            r0_a = buf0.rewards[0::p_per, 0].numpy()
            for a in np.nonzero(t0_a == TERMINAL_NORMAL)[0]:
                ai = int(a)
                is_ko = int(steps_since_goal0[ai]) <= KICKOFF_GOAL_MAX_STEPS
                if r0_a[ai] > 0.0:
                    search_goals[ai] += 1
                    if is_ko:
                        ko_for += 1
                    else:
                        open_for += 1
                elif r0_a[ai] < 0.0:
                    opp_goals[ai] += 1
                    if is_ko:
                        ko_against += 1
                    else:
                        open_against += 1
                steps_since_goal0[ai] = 0

        t1_a = buf1.terminals[0::p_per].numpy()
        if np.any(t1_a == TERMINAL_NORMAL):
            r1_a = buf1.rewards[0::p_per, 0].numpy()
            for a in np.nonzero(t1_a == TERMINAL_NORMAL)[0]:
                ai = int(a)
                gi = n_pairs + ai
                is_ko = int(steps_since_goal1[ai]) <= KICKOFF_GOAL_MAX_STEPS
                if r1_a[ai] > 0.0:
                    opp_goals[gi] += 1
                    if is_ko:
                        ko_against += 1
                    else:
                        open_against += 1
                elif r1_a[ai] < 0.0:
                    search_goals[gi] += 1
                    if is_ko:
                        ko_for += 1
                    else:
                        open_for += 1
                steps_since_goal1[ai] = 0

        if progress_every_steps > 0 and ((step + 1) % progress_every_steps == 0 or (step + 1) == reg_steps):
            elapsed = time.perf_counter() - t0
            eta = elapsed * (reg_steps - (step + 1)) / max(step + 1, 1)
            gf = int(search_goals.sum())
            ga = int(opp_goals.sum())
            w_now = int((search_goals > opp_goals).sum())
            d_now = int((search_goals == opp_goals).sum())
            l_now = int((search_goals < opp_goals).sum())
            ov = (override_sum / max(search_steps, 1)) * 100.0
            la = mean_lookahead_sum / max(search_steps, 1)
            print(
                f"  step {step + 1:4d}/{reg_steps} ({(step + 1) / hz:5.1f}s/{regulation_seconds:.0f}s) | "
                f"W-D-L={w_now}-{d_now}-{l_now} goals={gf}-{ga} (KO {ko_for}-{ko_against}, Open {open_for}-{open_against}) | "
                f"ovr={ov:.1f}% lookahead={la:.2f}s (max {max_lookahead_ever:.2f}s) terms={int(term_hits_total)} | "
                f"wall={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )

    wins = int((search_goals > opp_goals).sum())
    draws = int((search_goals == opp_goals).sum())
    losses = int((search_goals < opp_goals).sum())
    pts = float(wins) + 0.5 * float(draws)
    wr = pts / float(n_games)
    # Paired game-point standard error (conservative Bernoulli upper bound when draws present)
    se = math.sqrt(max(wr * (1.0 - wr), 1e-4) / float(n_games))
    ci95 = [round(max(0.0, wr - 1.96 * se), 4), round(min(1.0, wr + 1.96 * se), 4)]
    p_val = _normal_one_sided_p(pts, n_games, p0=0.5)
    wall_s = time.perf_counter() - t0

    report = {
        "bundle": str(bundle),
        "opponent": str(opp_spec),
        "mode": f"{ts}v{ts}",
        "games": n_games,
        "seed_pairs": n_pairs,
        "regulation_seconds": float(regulation_seconds),
        "search_every": stride,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "points": round(pts, 1),
        "winrate": round(wr, 4),
        "se": round(se, 4),
        "ci95": ci95,
        "p_value_one_sided": round(p_val, 6),
        "goals_for": int(search_goals.sum()),
        "goals_against": int(opp_goals.sum()),
        "ko_goals_for": int(ko_for),
        "ko_goals_against": int(ko_against),
        "open_goals_for": int(open_for),
        "open_goals_against": int(open_against),
        "per_game_scores": [[int(a), int(b)] for a, b in zip(search_goals.tolist(), opp_goals.tolist())],
        "search_telemetry": {
            "search_steps": search_steps,
            "override_rate": round(override_sum / max(search_steps, 1), 4),
            "mean_expected_q_gain": round(q_gain_sum / max(search_steps, 1), 6),
            "mean_tree_depth": round(mean_depth_sum / max(search_steps, 1), 3),
            "max_tree_depth": float(max_depth_ever),
            "mean_lookahead_s": round(mean_lookahead_sum / max(search_steps, 1), 3),
            "max_lookahead_s": round(max_lookahead_ever, 3),
            "terminal_hits_total": int(term_hits_total),
            "mean_ms_per_batch_step": round(search_wall_ms_total / max(search_steps, 1), 2),
        },
        "frontend_config": asdict(frontend_cfg),
        "wall_seconds": round(wall_s, 2),
    }
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Paired Side-Swapped H2H: EntityTx + MuZeroSearchFrontend vs Raw EntityTx / External Bot"
    )
    ap.add_argument("--bundle", type=str, default="runs/checkpoints/gen4_4b_final")
    ap.add_argument("--opp", type=str, default="runs/checkpoints/gen4_4b_final", help="Opponent bundle path or external bot name")
    ap.add_argument("--critic-path", type=str, default="", help="Optional standalone HLGaussCritic .pt path")
    ap.add_argument("--opp-tree-bundle", type=str, default="", help="Optional opponent model inside search tree (default: self)")
    ap.add_argument("--team-size", type=int, default=1)
    ap.add_argument("--seed-pairs", type=int, default=15, help="Paired side-swapped seeds (15 -> 30 games)")
    ap.add_argument("--regulation-seconds", type=float, default=180.0)
    ap.add_argument("--base-seed", type=int, default=880000)
    ap.add_argument("--opp-temp", type=float, default=0.0)
    ap.add_argument("--search-every", type=int, default=1, help="Run search every N decision steps (1 = every 15Hz step)")
    ap.add_argument("--snapshot-bank", type=str, default="", help="Optional snapshot bank for open-play starts")
    ap.add_argument("--kickoff-weight", type=float, default=1.0, help="Kickoff fraction when --snapshot-bank is set")

    # Search / 2-second lookahead hyperparameters
    ap.add_argument("--action-mode", choices=["sampled_factored8", "action90"], default="sampled_factored8")
    ap.add_argument("--num-candidates", type=int, default=8)
    ap.add_argument("--num-simulations", type=int, default=32)
    ap.add_argument("--edge-steps", type=int, default=10, help="15Hz steps per tree edge (10 -> 0.667s/edge, depth 3 -> 2.0s)")
    ap.add_argument("--action-hold-steps", type=int, default=1, help="Steps inside each edge holding candidate control")
    ap.add_argument("--search-gamma", type=float, default=0.9965)
    ap.add_argument("--proposal-temp", type=float, default=1.5, help="Proposal sampling temp for distinct factored8 candidates")
    ap.add_argument("--c-visit", type=float, default=50.0)
    ap.add_argument("--c-scale", type=float, default=1.0)
    ap.add_argument("--rescale-values", action="store_true", default=False)
    ap.add_argument("--stochastic-root", action="store_true", default=False, help="Use Sequential Halving winner instead of greedy pi'")
    ap.add_argument("--opp-perturb-frac", type=float, default=0.0)

    # Runtime & output
    ap.add_argument("--max-batch-roots", type=int, default=32)
    ap.add_argument("--sim-threads", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--compile-cuda", action="store_true", default=False)
    ap.add_argument("--progress-every", type=int, default=150)
    ap.add_argument("--json-out", type=str, default="")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    fcfg = MuZeroFrontendConfig(
        bundle_path=args.bundle,
        critic_path=args.critic_path or None,
        team_size=args.team_size,
        action_mode=args.action_mode,
        num_candidates=args.num_candidates,
        num_simulations=args.num_simulations,
        edge_steps=args.edge_steps,
        action_hold_steps=args.action_hold_steps,
        search_gamma=args.search_gamma,
        proposal_temp=args.proposal_temp,
        c_visit=args.c_visit,
        c_scale=args.c_scale,
        rescale_values=args.rescale_values,
        greedy_root_selection=(not args.stochastic_root),
        opp_perturb_frac=args.opp_perturb_frac,
        opp_bundle_path=args.opp_tree_bundle or None,
        max_batch_roots=args.max_batch_roots,
        sim_threads=args.sim_threads,
        device=args.device,
        seed=args.base_seed,
        compile_cuda=args.compile_cuda,
    )
    report = run_muzero_search_h2h(
        bundle=args.bundle,
        opp_spec=args.opp,
        frontend_cfg=fcfg,
        seed_pairs=args.seed_pairs,
        regulation_seconds=args.regulation_seconds,
        base_seed=args.base_seed,
        opp_temp=args.opp_temp,
        search_every=args.search_every,
        snapshot_bank=args.snapshot_bank or None,
        kickoff_weight=args.kickoff_weight,
        progress_every_steps=args.progress_every,
        sim_threads=args.sim_threads,
    )
    print(
        f"\n[RESULT] {Path(args.bundle).name}+MuZero vs {args.opp} ({report['games']}g): "
        f"WR={report['winrate']*100:.1f}% +/- {report['se']*100:.1f}% "
        f"(95% CI [{report['ci95'][0]*100:.1f}%, {report['ci95'][1]*100:.1f}%], p={report['p_value_one_sided']:.4f}) | "
        f"W-D-L={report['wins']}-{report['draws']}-{report['losses']} | "
        f"Goals={report['goals_for']}-{report['goals_against']} "
        f"(KO {report['ko_goals_for']}-{report['ko_goals_against']}, "
        f"Open {report['open_goals_for']}-{report['open_goals_against']}) | "
        f"Lookahead={report['search_telemetry']['mean_lookahead_s']:.2f}s "
        f"(max {report['search_telemetry']['max_lookahead_s']:.2f}s) | "
        f"Override={report['search_telemetry']['override_rate']*100:.1f}% | "
        f"Wall={report['wall_seconds']:.1f}s",
        flush=True,
    )
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[Saved] {out_p}", flush=True)
    return report


if __name__ == "__main__":
    main()
