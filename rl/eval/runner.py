"""Isolated deterministic RocketSim Gauntlet runner with paired seeds & side swap."""
from __future__ import annotations

import concurrent.futures
import math
import multiprocessing
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from rl.config import EvalConfig
from rl.eval.behavioral_metrics import BehavioralTracker
from rl.eval.bots import (
    EntityTxPolicy,
    EvalPolicy,
    build_default_gauntlet_anchors,
    policy_act_controls,
)
from rl.eval.domain import (
    RLGYM_ANCHOR_NAME,
    Candidate,
    anchor_elo_for_mode,
    anchor_policy_hash,
    fit_bradley_terry,
    paired_games,
    round_robin_pairs,
    tournament_id,
)
from rl.eval.ledger import GauntletLedger
from rl.telemetry import push_eval_matches
from sim_core import TERMINAL_NORMAL, make_sim_group


def policy_cadence(
    policy: EvalPolicy,
    *,
    default_tick_skip: int = 8,
    default_action_delay: int = 7,
) -> tuple[int, int]:
    """Return (tick_skip, action_delay) for an EvalPolicy on 120 Hz RocketSim physics."""
    skip = int(getattr(policy, "native_tick_skip", default_tick_skip))
    delay = int(getattr(policy, "native_action_delay", default_action_delay))
    if skip < 1:
        raise ValueError(f"policy tick_skip must be >= 1, got {skip}")
    if delay < 0 or delay >= skip:
        raise ValueError(f"policy action_delay must satisfy 0 <= delay < tick_skip, got delay={delay}, skip={skip}")
    return skip, delay


def run_match_1v1_native_cadence(
    blue_policy: EvalPolicy,
    orange_policy: EvalPolicy,
    *,
    seed: int,
    regulation_seconds: float = 300.0,
    default_tick_skip: int = 8,
    default_action_delay: int = 7,
    collision_meshes_dir: str | Path = "assets",
    kickoff_window_seconds: float = 10.0,
    open_play_snapshots: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Run one 1v1 match at 120 Hz RocketSim physics with per-agent native cadence & delay.

    Each agent is queried strictly at its own `native_tick_skip` (e.g. 4 ticks / 30 Hz for
    Ripple with its internal 200 ms action queue; 8 ticks / 15 Hz with action_delay=7 for
    London, Agudo, Nexto, Necto, Element). Supports both standard kickoff starts and pure
    open-play snapshot starts (`open_play_snapshots`).
    """
    b_skip, b_delay = policy_cadence(
        blue_policy, default_tick_skip=default_tick_skip, default_action_delay=default_action_delay
    )
    o_skip, o_delay = policy_cadence(
        orange_policy, default_tick_skip=default_tick_skip, default_action_delay=default_action_delay
    )

    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=1,
        base_seed=int(seed),
        num_threads=1,
        tick_skip=1,
        action_delay=0,
        no_touch_seconds=0.0,
        max_episode_seconds=0.0,
        collision_meshes_dir=collision_meshes_dir,
        pin_memory=False,
        use_direct_controls=True,
    )
    if open_play_snapshots:
        grp.push_snapshots(list(open_play_snapshots))
        grp.set_setter_weights([0.0, 0.0, 1.0])
    grp.reset_all()
    blue_policy.reset()
    orange_policy.reset()

    total_ticks = max(1, int(round(regulation_seconds * 120.0)))
    blue_goals = 0
    orange_goals = 0
    blue_kickoff_goals = 0
    orange_kickoff_goals = 0
    blue_open_play_goals = 0
    orange_open_play_goals = 0
    ticks_since_reset = 0

    zero_ctrl = np.zeros(8, dtype=np.float32)
    active_ctrl = [zero_ctrl.copy(), zero_ctrl.copy()]
    pending_ctrl: list[np.ndarray | None] = [None, None]
    apply_at_tick = [-1, -1]
    buf.controls.zero_()

    blue_decisions = 0
    orange_decisions = 0
    is_snapshot_mode = bool(open_play_snapshots)
    tracker = BehavioralTracker(team_size=1)

    for _ in range(total_ticks):
        need_b = (ticks_since_reset % b_skip) == 0
        need_o = (ticks_since_reset % o_skip) == 0
        need_obs = (ticks_since_reset % 8) == 0
        b_dirty = False
        o_dirty = False
        if need_b or need_o or need_obs:
            state = grp.get_arena_state(0)
            if need_obs:
                tracker.observe(state, 8.0 / 120.0)
            if need_b:
                c0 = policy_act_controls(
                    blue_policy, state, 0, buf.entities[0], buf.entity_mask[0], buf.action_mask[0]
                )
                blue_decisions += 1
                if b_delay == 0:
                    active_ctrl[0] = c0
                    b_dirty = True
                else:
                    pending_ctrl[0] = c0
                    apply_at_tick[0] = ticks_since_reset + b_delay
            if need_o:
                c1 = policy_act_controls(
                    orange_policy, state, 1, buf.entities[1], buf.entity_mask[1], buf.action_mask[1]
                )
                orange_decisions += 1
                if o_delay == 0:
                    active_ctrl[1] = c1
                    o_dirty = True
                else:
                    pending_ctrl[1] = c1
                    apply_at_tick[1] = ticks_since_reset + o_delay

        if pending_ctrl[0] is not None and ticks_since_reset >= apply_at_tick[0]:
            active_ctrl[0] = pending_ctrl[0]
            pending_ctrl[0] = None
            apply_at_tick[0] = -1
            b_dirty = True
        if pending_ctrl[1] is not None and ticks_since_reset >= apply_at_tick[1]:
            active_ctrl[1] = pending_ctrl[1]
            pending_ctrl[1] = None
            apply_at_tick[1] = -1
            o_dirty = True

        if b_dirty:
            buf.controls[0].copy_(torch.from_numpy(active_ctrl[0]))
        if o_dirty:
            buf.controls[1].copy_(torch.from_numpy(active_ctrl[1]))

        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()
        ticks_since_reset += 1

        if int(buf.terminals[0].item()) == TERMINAL_NORMAL:
            r_blue_sparse = float(buf.rewards[0, 0].item())
            is_kickoff_goal = (not is_snapshot_mode) and ((ticks_since_reset / 120.0) <= kickoff_window_seconds)
            if r_blue_sparse > 0.0:
                blue_goals += 1
                if is_kickoff_goal:
                    blue_kickoff_goals += 1
                else:
                    blue_open_play_goals += 1
                tracker.on_goal(0)
            elif r_blue_sparse < 0.0:
                orange_goals += 1
                if is_kickoff_goal:
                    orange_kickoff_goals += 1
                else:
                    orange_open_play_goals += 1
                tracker.on_goal(1)
            else:
                tracker.reset_kickoff()
            ticks_since_reset = 0
            active_ctrl[0] = zero_ctrl.copy()
            active_ctrl[1] = zero_ctrl.copy()
            buf.controls.zero_()
            pending_ctrl[0] = None
            pending_ctrl[1] = None
            apply_at_tick[0] = -1
            apply_at_tick[1] = -1
            blue_policy.reset()
            orange_policy.reset()

    return {
        "blue_goals": blue_goals,
        "orange_goals": orange_goals,
        "blue_kickoff_goals": blue_kickoff_goals,
        "orange_kickoff_goals": orange_kickoff_goals,
        "blue_open_play_goals": blue_open_play_goals,
        "orange_open_play_goals": orange_open_play_goals,
        "kickoff_window_seconds": float(kickoff_window_seconds),
        "duration_seconds": float(regulation_seconds),
        "blue_cadence": (b_skip, b_delay),
        "orange_cadence": (o_skip, o_delay),
        "blue_decisions": blue_decisions,
        "orange_decisions": orange_decisions,
        "start_mode": "open_play_snapshot" if is_snapshot_mode else "kickoff",
        "termination": "regulation",
        "behavioral_raw": tracker.export_raw(),
    }


def run_match_1v1(
    blue_policy: EvalPolicy,
    orange_policy: EvalPolicy,
    *,
    seed: int,
    regulation_seconds: float = 300.0,
    tick_skip: int = 8,
    action_delay: int = 7,
    collision_meshes_dir: str | Path = "assets",
    kickoff_window_seconds: float = 10.0,
) -> dict[str, Any]:
    """Run one deterministic 1v1 regulation match in RocketSim via sim_core."""
    b_cad = policy_cadence(blue_policy, default_tick_skip=tick_skip, default_action_delay=action_delay)
    o_cad = policy_cadence(orange_policy, default_tick_skip=tick_skip, default_action_delay=action_delay)
    if b_cad != (tick_skip, action_delay) or o_cad != (tick_skip, action_delay):
        return run_match_1v1_native_cadence(
            blue_policy,
            orange_policy,
            seed=seed,
            regulation_seconds=regulation_seconds,
            default_tick_skip=tick_skip,
            default_action_delay=action_delay,
            collision_meshes_dir=collision_meshes_dir,
            kickoff_window_seconds=kickoff_window_seconds,
        )
    use_direct = bool(
        getattr(blue_policy, "is_factored", False) or getattr(orange_policy, "is_factored", False)
    )
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=1,
        base_seed=int(seed),
        num_threads=1,
        tick_skip=tick_skip,
        action_delay=action_delay,
        no_touch_seconds=0.0,
        max_episode_seconds=0.0,
        collision_meshes_dir=collision_meshes_dir,
        pin_memory=False,
        use_direct_controls=use_direct,
    )
    grp.reset_all()
    blue_policy.reset()
    orange_policy.reset()

    total_steps = max(1, int(round(regulation_seconds * 120.0 / tick_skip)))
    step_dt = float(tick_skip) / 120.0
    blue_goals = 0
    orange_goals = 0
    blue_kickoff_goals = 0
    orange_kickoff_goals = 0
    blue_open_play_goals = 0
    orange_open_play_goals = 0
    steps_since_kickoff = 0
    tracker = BehavioralTracker(team_size=1)

    for _ in range(total_steps):
        state = grp.get_arena_state(0)
        tracker.observe(state, step_dt)
        if use_direct:
            c0 = policy_act_controls(blue_policy, state, 0, buf.entities[0], buf.entity_mask[0], buf.action_mask[0])
            c1 = policy_act_controls(orange_policy, state, 1, buf.entities[1], buf.entity_mask[1], buf.action_mask[1])
            buf.controls[0].copy_(torch.from_numpy(c0))
            buf.controls[1].copy_(torch.from_numpy(c1))
        else:
            b_act = blue_policy.act(state, 0, buf.entities[0], buf.entity_mask[0], buf.action_mask[0])
            o_act = orange_policy.act(state, 1, buf.entities[1], buf.entity_mask[1], buf.action_mask[1])
            buf.actions[0] = b_act
            buf.actions[1] = o_act

        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()
        steps_since_kickoff += 1

        if int(buf.terminals[0].item()) == TERMINAL_NORMAL:
            r_blue_sparse = float(buf.rewards[0, 0].item())
            is_kickoff_goal = (steps_since_kickoff * step_dt) <= kickoff_window_seconds
            if r_blue_sparse > 0.0:
                blue_goals += 1
                if is_kickoff_goal:
                    blue_kickoff_goals += 1
                else:
                    blue_open_play_goals += 1
                tracker.on_goal(0)
            elif r_blue_sparse < 0.0:
                orange_goals += 1
                if is_kickoff_goal:
                    orange_kickoff_goals += 1
                else:
                    orange_open_play_goals += 1
                tracker.on_goal(1)
            else:
                tracker.reset_kickoff()
            steps_since_kickoff = 0
            blue_policy.reset()
            orange_policy.reset()

    return {
        "blue_goals": blue_goals,
        "orange_goals": orange_goals,
        "blue_kickoff_goals": blue_kickoff_goals,
        "orange_kickoff_goals": orange_kickoff_goals,
        "blue_open_play_goals": blue_open_play_goals,
        "orange_open_play_goals": orange_open_play_goals,
        "kickoff_window_seconds": float(kickoff_window_seconds),
        "duration_seconds": float(regulation_seconds),
        "termination": "regulation",
        "behavioral_raw": tracker.export_raw(),
    }


def _run_fixtures_chunk(payload: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    """Worker entrypoint: execute an indexed slice of fixtures in an isolated process."""
    torch.set_num_threads(1)
    device = str(payload["device"])
    repo_root = Path(payload["repo_root"])
    include_external = bool(payload["include_external"])
    anchor_names = payload["anchor_names"]
    cand_bundle = payload["candidate_bundle_dir"]
    indexed_fixtures: list[tuple[int, dict[str, Any]]] = payload["indexed_fixtures"]

    all_anchors = build_default_gauntlet_anchors(
        repo_root=repo_root,
        include_external=include_external,
        device=device,
    )
    if anchor_names is not None:
        all_anchors = {k: v for k, v in all_anchors.items() if k in anchor_names}

    policies_by_hash: dict[str, EvalPolicy] = {}
    for name, (bot, _kind) in all_anchors.items():
        policies_by_hash[anchor_policy_hash(name)] = bot
    if cand_bundle is not None:
        cand_pol = EntityTxPolicy(cand_bundle, device=device, deterministic=True)
        policies_by_hash[cand_pol.meta.policy_hash] = cand_pol

    out: list[tuple[int, dict[str, Any]]] = []
    for idx, fx in indexed_fixtures:
        res = run_match_1v1(
            policies_by_hash[fx["blue_policy_hash"]],
            policies_by_hash[fx["orange_policy_hash"]],
            seed=fx["seed"],
            regulation_seconds=float(payload["regulation_seconds"]),
            tick_skip=int(payload["tick_skip"]),
            action_delay=int(payload["action_delay"]),
            collision_meshes_dir=payload["collision_meshes_dir"],
        )
        if fx["side"] == 0:
            left_goals, right_goals = res["blue_goals"], res["orange_goals"]
            left_ko, right_ko = res["blue_kickoff_goals"], res["orange_kickoff_goals"]
            left_op, right_op = res["blue_open_play_goals"], res["orange_open_play_goals"]
        else:
            left_goals, right_goals = res["orange_goals"], res["blue_goals"]
            left_ko, right_ko = res["orange_kickoff_goals"], res["blue_kickoff_goals"]
            left_op, right_op = res["orange_open_play_goals"], res["blue_open_play_goals"]
        left_score = 0.5 if left_goals == right_goals else float(left_goals > right_goals)
        out.append(
            (
                idx,
                {
                    **fx,
                    "left_goals": left_goals,
                    "right_goals": right_goals,
                    "left_kickoff_goals": left_ko,
                    "right_kickoff_goals": right_ko,
                    "left_open_play_goals": left_op,
                    "right_open_play_goals": right_op,
                    "left_score": left_score,
                    "draw": left_goals == right_goals,
                    "duration_seconds": res["duration_seconds"],
                    "termination": res["termination"],
                },
            )
        )
    return out


def _execute_fixtures(
    fixtures: list[dict[str, Any]],
    *,
    policies_by_hash: dict[str, EvalPolicy],
    cfg: EvalConfig,
    repo_root: str | Path,
    include_external: bool,
    anchor_names: list[str] | None,
    candidate_bundle_dir: str | Path | None,
) -> list[dict[str, Any]]:
    """Run all fixtures sequentially (max_workers <= 1) or across spawned worker processes."""
    n_workers = min(max(1, int(cfg.max_workers)), max(1, len(fixtures)))
    if n_workers <= 1:
        records: list[dict[str, Any]] = []
        for fx in fixtures:
            res = run_match_1v1(
                policies_by_hash[fx["blue_policy_hash"]],
                policies_by_hash[fx["orange_policy_hash"]],
                seed=fx["seed"],
                regulation_seconds=cfg.regulation_seconds,
                tick_skip=cfg.tick_skip,
                action_delay=cfg.action_delay,
                collision_meshes_dir=cfg.collision_meshes_dir,
            )
            if fx["side"] == 0:
                left_goals, right_goals = res["blue_goals"], res["orange_goals"]
                left_ko, right_ko = res["blue_kickoff_goals"], res["orange_kickoff_goals"]
                left_op, right_op = res["blue_open_play_goals"], res["orange_open_play_goals"]
            else:
                left_goals, right_goals = res["orange_goals"], res["blue_goals"]
                left_ko, right_ko = res["orange_kickoff_goals"], res["blue_kickoff_goals"]
                left_op, right_op = res["orange_open_play_goals"], res["blue_open_play_goals"]
            left_score = 0.5 if left_goals == right_goals else float(left_goals > right_goals)
            records.append(
                {
                    **fx,
                    "left_goals": left_goals,
                    "right_goals": right_goals,
                    "left_kickoff_goals": left_ko,
                    "right_kickoff_goals": right_ko,
                    "left_open_play_goals": left_op,
                    "right_open_play_goals": right_op,
                    "left_score": left_score,
                    "draw": left_goals == right_goals,
                    "duration_seconds": res["duration_seconds"],
                    "termination": res["termination"],
                }
            )
        return records

    # Round-robin sharding balances fast cheese matches and heavier external ML matches across workers.
    buckets: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(n_workers)]
    for idx, fx in enumerate(fixtures):
        buckets[idx % n_workers].append((idx, fx))

    payloads = [
        {
            "device": cfg.device,
            "repo_root": str(repo_root),
            "include_external": include_external,
            "anchor_names": list(anchor_names) if anchor_names is not None else None,
            "candidate_bundle_dir": str(candidate_bundle_dir) if candidate_bundle_dir is not None else None,
            "regulation_seconds": cfg.regulation_seconds,
            "tick_skip": cfg.tick_skip,
            "action_delay": cfg.action_delay,
            "collision_meshes_dir": str(cfg.collision_meshes_dir),
            "indexed_fixtures": bucket,
        }
        for bucket in buckets
        if bucket
    ]

    ctx = multiprocessing.get_context("spawn")
    ordered: list[dict[str, Any] | None] = [None] * len(fixtures)
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(payloads), mp_context=ctx) as ex:
        for chunk_res in ex.map(_run_fixtures_chunk, payloads):
            for idx, rec in chunk_res:
                ordered[idx] = rec
    return [r for r in ordered if r is not None]


def run_gauntlet(
    candidate_bundle_dir: str | Path,
    cfg: EvalConfig,
    *,
    repo_root: str | Path = ".",
    include_external: bool = True,
    anchor_names: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint bundle against the fixed Gauntlet with paired seeds + side swap.

    Persists games & Bradley-Terry Elo ratings transactionally to the SQLite ledger.
    """
    t0 = time.perf_counter()
    cand_policy = EntityTxPolicy(candidate_bundle_dir, device=cfg.device, deterministic=True)
    cand_meta = cand_policy.meta
    candidate = Candidate(
        policy_hash=cand_meta.policy_hash,
        name=cand_policy.name,
        step=cand_meta.step,
        source_run_id=cand_meta.run_name,
        kind="checkpoint",
        anchor=False,
    )

    all_anchors = build_default_gauntlet_anchors(
        repo_root=repo_root,
        include_external=include_external,
        device=cfg.device,
    )
    if anchor_names is not None:
        all_anchors = {k: v for k, v in all_anchors.items() if k in anchor_names}
    if not all_anchors:
        raise ValueError("No Gauntlet anchor bots selected")

    policies_by_hash: dict[str, EvalPolicy] = {candidate.policy_hash: cand_policy}
    anchor_candidates: list[Candidate] = []
    for name, (bot, kind) in sorted(all_anchors.items()):
        h = anchor_policy_hash(name)
        policies_by_hash[h] = bot
        anchor_candidates.append(
            Candidate(
                policy_hash=h,
                name=name,
                step=0,
                source_run_id="gauntlet-anchor",
                kind=kind,
                anchor=True,
            )
        )

    all_candidates = [candidate, *anchor_candidates]

    # Build paired-seed, side-swapped fixtures: candidate vs. every Gauntlet anchor.
    fixtures: list[dict[str, Any]] = []
    for opp in anchor_candidates:
        fixtures.extend(
            paired_games(
                candidate,
                opp,
                tournament_seed=cfg.tournament_seed,
                seed_pairs=cfg.seed_pairs,
            )
        )

    games_played = _execute_fixtures(
        fixtures,
        policies_by_hash=policies_by_hash,
        cfg=cfg,
        repo_root=repo_root,
        include_external=include_external,
        anchor_names=anchor_names,
        candidate_bundle_dir=candidate_bundle_dir,
    )
    per_opp_scores: dict[str, list[float]] = {opp.name: [] for opp in anchor_candidates}
    per_opp_goals: dict[str, dict[str, int]] = {
        opp.name: {
            "goals_for": 0,
            "goals_against": 0,
            "kickoff_goals_for": 0,
            "open_play_goals_for": 0,
            "kickoff_goals_against": 0,
            "open_play_goals_against": 0,
        }
        for opp in anchor_candidates
    }
    overall_goals = {
        "goals_for": 0,
        "goals_against": 0,
        "kickoff_goals_for": 0,
        "open_play_goals_for": 0,
        "kickoff_goals_against": 0,
        "open_play_goals_against": 0,
    }
    name_by_hash = {c.policy_hash: c.name for c in all_candidates}
    for record in games_played:
        opp_name = name_by_hash[record["right_policy_hash"]]
        per_opp_scores[opp_name].append(float(record["left_score"]))
        gf = int(record["left_goals"])
        ga = int(record["right_goals"])
        kof = int(record.get("left_kickoff_goals", 0))
        opf = int(record.get("left_open_play_goals", 0))
        koa = int(record.get("right_kickoff_goals", 0))
        opa = int(record.get("right_open_play_goals", 0))
        for bucket in (per_opp_goals[opp_name], overall_goals):
            bucket["goals_for"] += gf
            bucket["goals_against"] += ga
            bucket["kickoff_goals_for"] += kof
            bucket["open_play_goals_for"] += opf
            bucket["kickoff_goals_against"] += koa
            bucket["open_play_goals_against"] += opa

    wall_seconds = time.perf_counter() - t0

    # Pin Elo scale to external_nexto = 1102 (1v1) / 1596 (2v2) / 1512 (3v3) (RLGym leaderboard scale)
    anchor_hash = next(
        (c.policy_hash for c in anchor_candidates if c.name == RLGYM_ANCHOR_NAME),
        next(
            (c.policy_hash for c in anchor_candidates if c.name == "external_necto"),
            anchor_candidates[0].policy_hash,
        ),
    )
    anchor_elo = anchor_elo_for_mode("1v1")

    with GauntletLedger(cfg.ledger_dir, pool_id=cfg.pool_id) as ledger:
        ordinal = ledger.next_tournament_ordinal()
        t_id = tournament_id(cfg.pool_id, ordinal, all_candidates)
        # Fit Bradley-Terry across cumulative ledger evidence + current tournament
        prior_games = ledger.all_games()
        prior_cands = ledger.all_candidates()
        combined_cands_map = {c.policy_hash: c for c in [*prior_cands, *all_candidates]}
        combined_cands = list(combined_cands_map.values())
        ratings = fit_bradley_terry(
            combined_cands,
            [*prior_games, *games_played],
            anchor_hash=anchor_hash,
            anchor_elo=anchor_elo,
        )
        spec = {
            "pool_id": cfg.pool_id,
            "tournament_id": t_id,
            "regulation_seconds": cfg.regulation_seconds,
            "seed_pairs": cfg.seed_pairs,
            "tournament_seed": cfg.tournament_seed,
            "anchor_elo": anchor_elo,
            "candidate": candidate.to_dict(),
            "anchors": [c.to_dict() for c in anchor_candidates],
        }
        ledger.record_tournament(
            tournament_id=t_id,
            ordinal=ordinal,
            candidates=all_candidates,
            spec=spec,
            games=games_played,
            ratings=ratings,
            anchor_hash=anchor_hash,
            wall_seconds=wall_seconds,
        )

    # Push Gauntlet match aggregates to central telemetry server (no-op when unconfigured)
    cp_payloads = [
        {
            "policy_hash": c.policy_hash,
            "run_id": None if c.anchor else c.source_run_id,
            "step": c.step,
            "name": c.name,
            "kind": "external" if c.kind == "external" else ("anchor" if c.anchor else "checkpoint"),
        }
        for c in all_candidates
    ]
    match_payloads: list[dict[str, Any]] = []
    for opp in anchor_candidates:
        scores = per_opp_scores[opp.name]
        if not scores:
            continue
        gb = per_opp_goals[opp.name]
        a_pts = sum(scores)
        match_payloads.append(
            {
                "dedup_key": f"{t_id}:{candidate.policy_hash[:12]}:{opp.policy_hash[:12]}",
                "policy_a_hash": candidate.policy_hash,
                "policy_b_hash": opp.policy_hash,
                "mode": "1v1",
                "ruleset": f"regulation_{int(round(cfg.regulation_seconds))}s",
                "suite_id": cfg.pool_id,
                "eval_kind": "gauntlet",
                "games": len(scores),
                "a_points": a_pts,
                "b_points": float(len(scores)) - a_pts,
                "a_goals": gb["goals_for"],
                "b_goals": gb["goals_against"],
                "a_ko_goals": gb["kickoff_goals_for"],
                "a_open_goals": gb["open_play_goals_for"],
                "b_ko_goals": gb["kickoff_goals_against"],
                "b_open_goals": gb["open_play_goals_against"],
                "wall_seconds": wall_seconds,
            }
        )
    push_eval_matches(match_payloads, checkpoints=cp_payloads)

    winrates = {opp: sum(vals) / max(len(vals), 1) for opp, vals in per_opp_scores.items()}
    worst_case_wr = min(winrates.values()) if winrates else 0.0
    cand_rating = ratings[candidate.policy_hash]

    def _with_rates(bucket: dict[str, int]) -> dict[str, Any]:
        gf = bucket["goals_for"]
        ga = bucket["goals_against"]
        return {
            **bucket,
            "kickoff_goal_rate_for": (bucket["kickoff_goals_for"] / gf) if gf > 0 else 0.0,
            "kickoff_goal_rate_against": (bucket["kickoff_goals_against"] / ga) if ga > 0 else 0.0,
        }

    return {
        "tournament_id": t_id,
        "candidate": candidate.to_dict(),
        "elo": cand_rating["elo"],
        "elo_lower_95": cand_rating["lower_95"],
        "elo_upper_95": cand_rating["upper_95"],
        "worst_case_winrate": worst_case_wr,
        "per_opponent_winrate": winrates,
        "goal_breakdown": {
            "kickoff_window_seconds": 10.0,
            "overall": _with_rates(overall_goals),
            "per_opponent": {opp: _with_rates(b) for opp, b in per_opp_goals.items()},
        },
        "games_played": len(games_played),
        "wall_seconds": wall_seconds,
        "ratings": {
            combined_cands_map[h].name: r for h, r in ratings.items() if h in combined_cands_map
        },
    }


def calibrate_gauntlet_anchors(
    cfg: EvalConfig,
    *,
    repo_root: str | Path = ".",
    include_external: bool = True,
    anchor_names: list[str] | None = None,
) -> dict[str, Any]:
    """Run a round-robin calibration tournament among all Gauntlet anchors.

    Populates anchor-vs-anchor edges in the SQLite ledger so Bradley-Terry Elo ratings
    separate external benchmarks (Nexto, London) and cheese bots onto a connected scale
    before evaluating training checkpoints.
    """
    t0 = time.perf_counter()
    all_anchors = build_default_gauntlet_anchors(
        repo_root=repo_root,
        include_external=include_external,
        device=cfg.device,
    )
    if anchor_names is not None:
        all_anchors = {k: v for k, v in all_anchors.items() if k in anchor_names}
    if len(all_anchors) < 2:
        raise ValueError("Need at least 2 Gauntlet anchors to calibrate")

    policies_by_hash: dict[str, EvalPolicy] = {}
    anchor_candidates: list[Candidate] = []
    for name, (bot, kind) in sorted(all_anchors.items()):
        h = anchor_policy_hash(name)
        policies_by_hash[h] = bot
        anchor_candidates.append(
            Candidate(
                policy_hash=h,
                name=name,
                step=0,
                source_run_id="gauntlet-anchor",
                kind=kind,
                anchor=True,
            )
        )

    fixtures: list[dict[str, Any]] = []
    for left, right in round_robin_pairs(anchor_candidates):
        fixtures.extend(
            paired_games(
                left,
                right,
                tournament_seed=cfg.tournament_seed,
                seed_pairs=cfg.seed_pairs,
            )
        )

    games_played = _execute_fixtures(
        fixtures,
        policies_by_hash=policies_by_hash,
        cfg=cfg,
        repo_root=repo_root,
        include_external=include_external,
        anchor_names=anchor_names,
        candidate_bundle_dir=None,
    )

    wall_seconds = time.perf_counter() - t0
    anchor_hash = next(
        (c.policy_hash for c in anchor_candidates if c.name == RLGYM_ANCHOR_NAME),
        next(
            (c.policy_hash for c in anchor_candidates if c.name == "external_necto"),
            anchor_candidates[0].policy_hash,
        ),
    )
    anchor_elo = anchor_elo_for_mode("1v1")

    with GauntletLedger(cfg.ledger_dir, pool_id=cfg.pool_id) as ledger:
        ordinal = ledger.next_tournament_ordinal()
        t_id = tournament_id(cfg.pool_id, ordinal, anchor_candidates)
        prior_games = ledger.all_games()
        prior_cands = ledger.all_candidates()
        combined_map = {c.policy_hash: c for c in [*prior_cands, *anchor_candidates]}
        ratings = fit_bradley_terry(
            list(combined_map.values()),
            [*prior_games, *games_played],
            anchor_hash=anchor_hash,
            anchor_elo=anchor_elo,
        )
        spec = {
            "pool_id": cfg.pool_id,
            "tournament_id": t_id,
            "kind": "anchor_calibration",
            "regulation_seconds": cfg.regulation_seconds,
            "seed_pairs": cfg.seed_pairs,
            "tournament_seed": cfg.tournament_seed,
            "anchor_elo": anchor_elo,
            "anchors": [c.to_dict() for c in anchor_candidates],
        }
        ledger.record_tournament(
            tournament_id=t_id,
            ordinal=ordinal,
            candidates=anchor_candidates,
            spec=spec,
            games=games_played,
            ratings=ratings,
            anchor_hash=anchor_hash,
            wall_seconds=wall_seconds,
        )

    # Push anchor calibration pair aggregates to central telemetry server
    cal_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in games_played:
        k = (str(rec["left_policy_hash"]), str(rec["right_policy_hash"]))
        agg = cal_by_pair.setdefault(
            k,
            {
                "games": 0,
                "a_pts": 0.0,
                "a_g": 0,
                "b_g": 0,
                "a_ko": 0,
                "a_op": 0,
                "b_ko": 0,
                "b_op": 0,
            },
        )
        agg["games"] += 1
        agg["a_pts"] += float(rec["left_score"])
        agg["a_g"] += int(rec["left_goals"])
        agg["b_g"] += int(rec["right_goals"])
        agg["a_ko"] += int(rec.get("left_kickoff_goals", 0))
        agg["a_op"] += int(rec.get("left_open_play_goals", 0))
        agg["b_ko"] += int(rec.get("right_kickoff_goals", 0))
        agg["b_op"] += int(rec.get("right_open_play_goals", 0))

    push_eval_matches(
        [
            {
                "dedup_key": f"{t_id}:{pa[:12]}:{pb[:12]}",
                "policy_a_hash": pa,
                "policy_b_hash": pb,
                "mode": "1v1",
                "ruleset": f"regulation_{int(round(cfg.regulation_seconds))}s",
                "suite_id": cfg.pool_id,
                "eval_kind": "gauntlet",
                "games": agg["games"],
                "a_points": agg["a_pts"],
                "b_points": float(agg["games"]) - agg["a_pts"],
                "a_goals": agg["a_g"],
                "b_goals": agg["b_g"],
                "a_ko_goals": agg["a_ko"],
                "a_open_goals": agg["a_op"],
                "b_ko_goals": agg["b_ko"],
                "b_open_goals": agg["b_op"],
                "wall_seconds": wall_seconds,
            }
            for (pa, pb), agg in cal_by_pair.items()
        ],
        checkpoints=[
            {
                "policy_hash": c.policy_hash,
                "run_id": None,
                "step": 0,
                "name": c.name,
                "kind": "external" if c.kind == "external" else "anchor",
            }
            for c in anchor_candidates
        ],
    )

    return {
        "tournament_id": t_id,
        "kind": "anchor_calibration",
        "games_played": len(games_played),
        "wall_seconds": wall_seconds,
        "ratings": {combined_map[h].name: r for h, r in ratings.items() if h in combined_map},
    }
