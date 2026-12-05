#!/usr/bin/env python3
"""Behavioral, speed & aerial mechanics diagnostic probe for Gen-1 (discrete90) and Gen-2 (factored8) bundles."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.eval.bots import ElementBot, EntityTxPolicy, LondonBot, NectoBot, NextoBot, policy_act_controls
from rl.telemetry import checkpoint_dict_from_bundle, push_diag_probes
from sim_core import TERMINAL_NORMAL, make_sim_group


def _quantize_ctrl(c: np.ndarray) -> np.ndarray:
    """Quantize 8-axis controls into discrete bins for masked exact-8 / per-axis agreement."""
    out = np.zeros(8, dtype=np.int8)
    for i in range(5):
        v = float(c[i])
        out[i] = -1 if v < -0.33 else (1 if v > 0.33 else 0)
    for i in range(5, 8):
        out[i] = 1 if float(c[i]) > 0.5 else 0
    return out


def probe_against(
    cand: EntityTxPolicy,
    opp,
    *,
    shadow_opp=None,
    seconds: float = 180.0,
    seed: int = 2026,
    assets_dir: Path,
) -> dict:
    use_direct = bool(getattr(cand, "is_factored", False))
    grp, buf = make_sim_group(
        num_arenas=1,
        team_size=1,
        base_seed=seed,
        num_threads=1,
        tick_skip=8,
        action_delay=7,
        no_touch_seconds=0.0,
        max_episode_seconds=0.0,
        collision_meshes_dir=assets_dir,
        pin_memory=False,
        use_direct_controls=use_direct,
    )
    grp.reset_all()
    cand.reset()
    opp.reset()
    if shadow_opp is not None:
        shadow_opp.reset()

    total_steps = int(round(seconds * 15.0))
    step_dt = 8.0 / 120.0
    steps_since_ko = 0

    speed_sum = 0.0
    jump_steps = 0
    hb_steps = 0
    boost_steps = 0
    air_steps = 0
    high_air_steps = 0
    wall_steps = 0
    flip_steps = 0
    supersonic_steps = 0

    sim_frames = 0
    sim_exact8_hits = 0
    sim_axis_sum = 0.0
    sim_l1_sum = 0.0

    gf = ga = ko_f = op_f = ko_a = op_a = 0
    prev_ball_vel = None
    touch_dv_list: list[float] = []
    aerial_touch_cnt = 0
    aerial_touch_z250_cnt = 0

    for _ in range(total_steps):
        st = grp.get_arena_state(0)
        if use_direct:
            c0_act = policy_act_controls(cand, st, 0, buf.entities[0], buf.entity_mask[0], buf.action_mask[0])
            c1_act = policy_act_controls(opp, st, 1, buf.entities[1], buf.entity_mask[1], buf.action_mask[1])
            buf.controls[0].copy_(torch.from_numpy(c0_act))
            buf.controls[1].copy_(torch.from_numpy(c1_act))
        else:
            a0 = cand.act(st, 0, buf.entities[0], buf.entity_mask[0], buf.action_mask[0])
            a1 = opp.act(st, 1, buf.entities[1], buf.entity_mask[1], buf.action_mask[1])
            buf.actions[0] = a0
            buf.actions[1] = a1
            c0_act = np.asarray(st["cars"][0]["last_controls"], dtype=np.float32)

        if shadow_opp is not None:
            s0_act = policy_act_controls(
                shadow_opp, st, 0, buf.entities[0], buf.entity_mask[0], buf.action_mask[0]
            )
            qa = _quantize_ctrl(c0_act)
            qb = _quantize_ctrl(s0_act)
            on_g = bool(st["cars"][0]["is_on_ground"])
            eq = qa == qb
            diff = np.abs(c0_act - s0_act)
            if on_g:
                if bool(eq[0] and eq[1] and eq[5] and eq[6] and eq[7]):
                    sim_exact8_hits += 1
                sim_axis_sum += float(int(eq[0]) + int(eq[1]) + int(eq[5]) + int(eq[6]) + int(eq[7])) / 5.0
                sim_l1_sum += float(diff[0] + diff[1] + diff[5] + diff[6] + diff[7]) / 5.0
            else:
                if bool(eq[0] and eq[2] and eq[3] and eq[4] and eq[5] and eq[6]):
                    sim_exact8_hits += 1
                sim_axis_sum += (
                    float(int(eq[0]) + int(eq[2]) + int(eq[3]) + int(eq[4]) + int(eq[5]) + int(eq[6])) / 6.0
                )
                sim_l1_sum += float(diff[0] + diff[2] + diff[3] + diff[4] + diff[5] + diff[6]) / 6.0
            sim_frames += 1

        grp.step_first_half_async()
        grp.sync()
        grp.step_second_half_async()
        grp.sync()
        steps_since_ko += 1

        st2 = grp.get_arena_state(0)
        c0 = st2["cars"][0]
        ctrl = c0["last_controls"]
        if ctrl[5] > 0.5:
            jump_steps += 1
        if ctrl[7] > 0.5:
            hb_steps += 1
        if ctrl[6] > 0.5:
            boost_steps += 1
        if not c0["is_on_ground"]:
            air_steps += 1
            if c0["pos"][2] > 300.0:
                high_air_steps += 1
        if c0["pos"][2] > 250.0:
            wall_steps += 1
        if c0.get("has_flipped", False) or c0.get("is_flipping", False):
            flip_steps += 1
        spd = float(np.linalg.norm(c0["vel"]))
        speed_sum += spd
        if spd >= 2200.0:
            supersonic_steps += 1

        bvel = np.array(st2["ball"]["vel"], dtype=np.float64)
        bpos = np.array(st2["ball"]["pos"], dtype=np.float64)
        cpos = np.array(c0["pos"], dtype=np.float64)
        if prev_ball_vel is not None:
            dv = float(np.linalg.norm(bvel - prev_ball_vel))
            dist = float(np.linalg.norm(cpos - bpos))
            if dv > 250.0 and dist < 260.0:
                touch_dv_list.append(dv)
                if not c0["is_on_ground"]:
                    aerial_touch_cnt += 1
                    if cpos[2] > 250.0:
                        aerial_touch_z250_cnt += 1
        prev_ball_vel = bvel

        if int(buf.terminals[0].item()) == TERMINAL_NORMAL:
            r0 = float(buf.rewards[0, 0].item())
            is_ko = (steps_since_ko * step_dt) <= 10.0
            if r0 > 0.0:
                gf += 1
                if is_ko:
                    ko_f += 1
                else:
                    op_f += 1
            elif r0 < 0.0:
                ga += 1
                if is_ko:
                    ko_a += 1
                else:
                    op_a += 1
            cand.reset()
            opp.reset()
            if shadow_opp is not None:
                shadow_opp.reset()
            steps_since_ko = 0
            prev_ball_vel = None

    action_exact8_pct = (100.0 * sim_exact8_hits / sim_frames) if sim_frames > 0 else None
    action_axis_pct = (100.0 * sim_axis_sum / sim_frames) if sim_frames > 0 else None
    action_l1_sim_pct = (100.0 * (1.0 - (sim_l1_sum / sim_frames) / 2.0)) if sim_frames > 0 else None

    return {
        "opponent": opp.name,
        "seconds": seconds,
        "goals_for": gf,
        "goals_against": ga,
        "kickoff_goals_for": ko_f,
        "open_play_goals_for": op_f,
        "kickoff_goals_against": ko_a,
        "open_play_goals_against": op_a,
        "mean_speed": speed_sum / max(total_steps, 1),
        "jump_act_pct": 100.0 * jump_steps / max(total_steps, 1),
        "hb_act_pct": 100.0 * hb_steps / max(total_steps, 1),
        "boost_act_pct": 100.0 * boost_steps / max(total_steps, 1),
        "air_pct": 100.0 * air_steps / max(total_steps, 1),
        "high_air_pct": 100.0 * high_air_steps / max(total_steps, 1),
        "wall_or_high_pct": 100.0 * wall_steps / max(total_steps, 1),
        "has_flipped_pct": 100.0 * flip_steps / max(total_steps, 1),
        "supersonic_pct": 100.0 * supersonic_steps / max(total_steps, 1),
        "approx_touches": len(touch_dv_list),
        "approx_airborne_aerial_touches": aerial_touch_cnt,
        "aerial_touches_z250": aerial_touch_z250_cnt,
        "mean_touch_dv": float(np.mean(touch_dv_list)) if touch_dv_list else 0.0,
        "action_exact8_pct": action_exact8_pct,
        "action_axis_pct": action_axis_pct,
        "action_l1_sim_pct": action_l1_sim_pct,
    }


def _build_opp_pair(name: str, device: str):
    tp = REPO_ROOT / "third_party_bots"
    if name == "element":
        return (
            ElementBot(tp / "element" / "model.p", device=device),
            ElementBot(tp / "element" / "model.p", device=device),
        )
    if name == "nexto":
        return (
            NextoBot(tp / "nexto" / "nexto-model.pt", device=device),
            NextoBot(tp / "nexto" / "nexto-model.pt", device=device),
        )
    if name == "necto":
        return (
            NectoBot(tp / "necto" / "necto-model.pt", device=device),
            NectoBot(tp / "necto" / "necto-model.pt", device=device),
        )
    if name == "london":
        return (
            LondonBot(tp / "redd", device=device),
            LondonBot(tp / "redd", device=device),
        )
    raise ValueError(f"Unknown probe opponent: {name}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", required=True)
    p.add_argument("--seconds", type=float, default=180.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--include-strong", action="store_true", help="Also probe vs Necto & London")
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    assets_dir = REPO_ROOT / "assets"
    cand = EntityTxPolicy(args.bundle, device=args.device, deterministic=not args.stochastic)
    opp_names = ["element", "nexto"]
    if args.include_strong:
        opp_names.extend(["necto", "london"])
    opp_pairs = [_build_opp_pair(nm, args.device) for nm in opp_names]
    results = {
        "bundle": args.bundle,
        "step": cand.meta.step,
        "deterministic": not args.stochastic,
        "is_factored": cand.is_factored,
        "probes": [
            probe_against(
                cand,
                opp,
                shadow_opp=shadow_opp,
                seconds=args.seconds,
                seed=2026,
                assets_dir=assets_dir,
            )
            for opp, shadow_opp in opp_pairs
        ],
    }
    txt = json.dumps(results, indent=2)
    print(txt)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(txt + "\n", encoding="utf-8")

    push_diag_probes(
        results["probes"],
        checkpoint=checkpoint_dict_from_bundle(args.bundle),
        mode="1v1",
        deterministic=not args.stochastic,
    )


if __name__ == "__main__":
    main()
