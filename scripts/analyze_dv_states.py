"""$0 local CPU analysis of high-|ΔV| critic-surprise states: BEFORE (s_{t-8}) vs AT (s_t).

Runs gen4_4b_final across 1v1, 2v2, and 3v3 with matching snapshot banks, logs every
|V(t) - V(t-4)| >= 0.12 trigger with full Rocket League physics classification + 3s future
outcome, then runs matched MuZeroSearchFrontend search on paired (s_{t-8}, s_t) roots to
compare expected_q_gain and override_rate directly by event type.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, deque
from pathlib import Path

sys.path.insert(0, r"c:\Users\jneve\Desktop\Projects\agudo2")
import numpy as np
import torch

from rl.config import load_train_config
from rl.curriculum.dataset import load_snapshot_bank
from rl.distill.search_frontend import MuZeroFrontendConfig, MuZeroSearchFrontend
from rl.models.heads import factored_active_axis_mask, factored_bins_to_controls, _logits29_to_padded8x5
from rl.ppo.exit_phase import _extract_obs_from_snapshots, _is_kickoff_obs_batch, _make_pure_sparse_reward_cfg
from rl.zoo.bundle import load_checkpoint_bundle
from sim_core import TERMINAL_NORMAL, make_sim_group

REPO = Path(r"c:\Users\jneve\Desktop\Projects\agudo2")
CKPT = REPO / "runs/checkpoints/gen4_4b_final"
BANKS = {
    1: REPO / "data/kaggle_replays_v2/subgames_tactical_1v1.bin",
    2: REPO / "data/kaggle_replays/subgames_2v2.bin",
    3: REPO / "data/kaggle_replays/subgames_3v3.bin",
}
OUT_JSON = Path(
    r"C:\Users\jneve\.gemini\antigravity\brain\7ffbd6ed-fbab-4fc4-a389-22cbacc22b9a\scratch\dv_analysis.json"
)


def extract_ego_physics(ent_row: torch.Tensor) -> dict[str, float]:
    """Decode ego-frame ball & car physics from a single [42, 26] EntityObs row.

    In Agudo's ego-centric Blue-canonical observation:
      slot 0 = ego car, slot 1 = ball
      pos = [x/4096, y/5120, z/2048], vel = [vx/6000, vy/6000, vz/6000]
      +y = toward opponent's goal (+5120), -y = toward ego's own goal (-5120).
    """
    ego = ent_row[0].numpy()
    ball = ent_row[1].numpy()
    ex, ey, ez = float(ego[0] * 4096.0), float(ego[1] * 5120.0), float(ego[2] * 2048.0)
    bx, by, bz = float(ball[0] * 4096.0), float(ball[1] * 5120.0), float(ball[2] * 2048.0)
    bvx, bvy, bvz = float(ball[6] * 6000.0), float(ball[7] * 6000.0), float(ball[8] * 6000.0)
    dist_ego_ball = math.sqrt((ex - bx) ** 2 + (ey - by) ** 2 + (ez - bz) ** 2)
    ball_speed = math.sqrt(bvx * bvx + bvy * bvy + bvz * bvz)
    # Distance to own goal center (0, -5120) and opp goal center (0, +5120)
    d_own_goal = math.sqrt(bx * bx + (by + 5120.0) ** 2)
    d_opp_goal = math.sqrt(bx * bx + (by - 5120.0) ** 2)
    # Ball speed component toward own goal (-y) vs opp goal (+y)
    # Also check if ball trajectory is aimed near the goal mouth (|x_at_goal| < 1200)
    toward_own = -bvy
    toward_opp = bvy
    on_target_own = 0.0
    if bvy < -300.0 and by > -5120.0:
        t_hit = (by + 5120.0) / (-bvy)
        x_hit = bx + bvx * t_hit
        if t_hit <= 2.5 and abs(x_hit) <= 1300.0:
            on_target_own = 1.0
    on_target_opp = 0.0
    if bvy > 300.0 and by < 5120.0:
        t_hit = (5120.0 - by) / bvy
        x_hit = bx + bvx * t_hit
        if t_hit <= 2.5 and abs(x_hit) <= 1300.0:
            on_target_opp = 1.0
    return {
        "bx": bx, "by": by, "bz": bz,
        "bvx": bvx, "bvy": bvy, "bvz": bvz,
        "ball_speed": ball_speed,
        "dist_ego_ball": dist_ego_ball,
        "d_own_goal": d_own_goal,
        "d_opp_goal": d_opp_goal,
        "toward_own": toward_own,
        "toward_opp": toward_opp,
        "on_target_own": on_target_own,
        "on_target_opp": on_target_opp,
    }


def classify_event(dv_signed: float, v_prev: float, v_now: float, p_prev: dict[str, float], p_now: dict[str, float], outcome_3s: int) -> str:
    """Classify the Rocket League event causing a |ΔV| >= 0.12 swing."""
    dv_ball = math.sqrt(
        (p_now["bvx"] - p_prev["bvx"]) ** 2
        + (p_now["bvy"] - p_prev["bvy"]) ** 2
        + (p_now["bvz"] - p_prev["bvz"]) ** 2
    )
    ball_impulsed = dv_ball >= 600.0

    if dv_signed < 0.0:
        # Value just dropped sharply for ego!
        if p_now["on_target_own"] > 0.5 or (p_now["toward_own"] > 800.0 and p_now["by"] < -1500.0):
            return "neg_shot_boomed_at_own_net"
        if v_prev >= 0.15 and (p_prev["by"] > 2000.0 or p_now["by"] > 2000.0) and outcome_3s <= 0:
            if p_prev["on_target_opp"] > 0.5 or p_prev["toward_opp"] > 600.0:
                return "neg_missed_or_saved_opp_shot"
            return "neg_lost_attack_in_opp_third"
        if p_now["by"] < -2500.0:
            return "neg_defensive_danger_own_box"
        if ball_impulsed:
            return "neg_lost_challenge_or_clear"
        return "neg_positional_or_whiff_other"
    else:
        # Value just jumped sharply UP for ego!
        if p_now["on_target_opp"] > 0.5 or (p_now["toward_opp"] > 800.0 and p_now["by"] > 1500.0):
            return "pos_shot_boomed_at_opp_net"
        if v_prev <= -0.15 and (p_prev["by"] < -2000.0 or p_now["by"] < -2000.0) and outcome_3s >= 0:
            return "pos_save_or_defensive_clear"
        if ball_impulsed:
            return "pos_won_challenge_or_breakaway"
        return "pos_positional_or_other"


@torch.no_grad()
def act_and_value(model, entities, emask, amask, temp: float, rng_gen: torch.Generator):
    logits = model.actor_logits(entities, emask, amask).float()
    v_s, _ = model.critic_values(entities, emask)
    act_m = factored_active_axis_mask(entities, amask)
    padded = _logits29_to_padded8x5(logits)
    if temp <= 1e-4:
        bins = padded.argmax(dim=-1)
    else:
        probs = torch.softmax(padded / temp, dim=-1)
        B = probs.shape[0]
        bins = torch.multinomial(probs.reshape(B * 8, 5), 1, generator=rng_gen).reshape(B, 8)
    ctrls = factored_bins_to_controls(bins)
    return ctrls, v_s.numpy()


def main():
    t0 = time.perf_counter()
    cfg = load_train_config(REPO / "configs/gen4_multimode_2b.yaml")
    device = torch.device("cpu")
    model, _, _ = load_checkpoint_bundle(CKPT, device=device)
    model.eval()
    rng = np.random.default_rng(20261207)
    tgen = torch.Generator(device="cpu").manual_seed(20261207)

    dv_window = 4
    dv_threshold = 0.12
    dv_rewind_steps = 8
    future_horizon = 45  # 3.0s lookahead for actual outcome tracking

    records = []
    search_pairs = {1: [], 2: [], 3: []}  # (snap_before, snap_at, lp, rec_idx)

    for ts in (1, 2, 3):
        n_arenas = 12 if ts == 1 else (8 if ts == 2 else 6)
        p_per = 2 * ts
        max_steps = 360  # 24s per arena
        sim_grp, sim_buf = make_sim_group(
            num_arenas=n_arenas,
            team_size=ts,
            base_seed=99000 + ts * 100,
            num_threads=min(n_arenas, 8),
            tick_skip=8,
            action_delay=7,
            no_touch_seconds=float(cfg.sim.no_touch_seconds),
            max_episode_seconds=float(cfg.sim.max_episode_seconds),
            collision_meshes_dir=REPO / "assets",
            pin_memory=False,
            reward_cfg=_make_pure_sparse_reward_cfg(),
            use_direct_controls=True,
        )
        snaps_loaded, _ = load_snapshot_bank(str(BANKS[ts]))
        matching = [s for s in snaps_loaded if s.num_blue == ts and s.num_orange == ts]
        wk = 0.40 if ts == 1 else 0.35
        sim_grp.push_snapshots(matching)
        sim_grp.set_setter_weights([wk, 0.0, 1.0 - wk])
        sim_grp.reset_all()

        rings = [deque(maxlen=20) for _ in range(n_arenas)]  # (step, snap, entities_clone)
        v_hists = [deque(maxlen=dv_window + 1) for _ in range(n_arenas)]
        steps_since_reset = np.zeros(n_arenas, dtype=np.int64)
        last_dv_step = np.full(n_arenas, -1000, dtype=np.int64)
        is_ko = _is_kickoff_obs_batch(sim_buf.entities[0::p_per])
        pending_outcomes = [[] for _ in range(n_arenas)]  # (rec_idx, trigger_step, lp_is_blue)

        for step_i in range(max_steps):
            ctrls, v_flat = act_and_value(model, sim_buf.entities, sim_buf.entity_mask, sim_buf.action_mask, 0.3, tgen)
            v_arenas = v_flat.reshape(n_arenas, p_per)

            for a in range(n_arenas):
                st_a = int(steps_since_reset[a])
                v_hists[a].append(v_arenas[a].copy())
                snap_now = sim_grp.capture_snapshot(a)
                ent_a = sim_buf.entities[a * p_per : (a + 1) * p_per].clone()
                rings[a].append((st_a, snap_now, ent_a))

                if (
                    len(v_hists[a]) > dv_window
                    and (st_a - int(last_dv_step[a])) >= 8
                    and ((not bool(is_ko[a])) or st_a >= 45)
                ):
                    dv_vec = v_hists[a][-1] - v_hists[a][0]
                    dv_abs = np.abs(dv_vec)
                    max_lp = int(np.argmax(dv_abs))
                    dv_mag = float(dv_abs[max_lp])
                    if dv_mag >= dv_threshold:
                        # Find exact s_{t-4} (start of window) and s_{t-8} (rewind)
                        ring_list = list(rings[a])
                        prev4 = min(ring_list, key=lambda x: abs(x[0] - (st_a - dv_window)))
                        before8 = min(ring_list, key=lambda x: abs(x[0] - (st_a - dv_rewind_steps)))
                        actual_rewind = st_a - int(before8[0])
                        if actual_rewind < 4:
                            continue  # need a real pre-inflection state for clean paired comparison

                        p_prev4 = extract_ego_physics(prev4[2][max_lp])
                        p_before8 = extract_ego_physics(before8[2][max_lp])
                        p_now = extract_ego_physics(ent_a[max_lp])
                        rec_idx = len(records)
                        rec = {
                            "mode": f"{ts}v{ts}",
                            "ts": ts,
                            "step_since_reset": st_a,
                            "actual_rewind_steps": actual_rewind,
                            "v_prev4": float(v_hists[a][0][max_lp]),
                            "v_now": float(v_hists[a][-1][max_lp]),
                            "dv_signed": float(dv_vec[max_lp]),
                            "dv_abs": dv_mag,
                            "p_prev4": p_prev4,
                            "p_before8": p_before8,
                            "p_now": p_now,
                            "outcome_3s": 0,  # filled in below if goal within 3s
                        }
                        records.append(rec)
                        pending_outcomes[a].append((rec_idx, st_a, max_lp < ts))
                        if len(search_pairs[ts]) < 24:
                            search_pairs[ts].append((before8[1], snap_now, max_lp, rec_idx))
                        last_dv_step[a] = st_a

            sim_grp.step_first_half_async()
            sim_grp.sync()
            sim_buf.controls.copy_(ctrls)
            sim_grp.step_second_half_async()
            sim_grp.sync()

            terms = sim_buf.terminals[0::p_per].numpy()
            rews = sim_buf.rewards[0::p_per, 0].numpy()
            any_reset = False
            for a in range(n_arenas):
                t_val = int(terms[a])
                if t_val != 0:
                    st_a = int(steps_since_reset[a])
                    if t_val == TERMINAL_NORMAL:
                        blue_scored = float(rews[a]) > 0.0
                        for rec_idx, trig_st, lp_is_blue in pending_outcomes[a]:
                            if (st_a - trig_st) <= future_horizon:
                                ego_scored = (blue_scored == lp_is_blue)
                                records[rec_idx]["outcome_3s"] = 1 if ego_scored else -1
                    pending_outcomes[a].clear()
                    rings[a].clear()
                    v_hists[a].clear()
                    steps_since_reset[a] = 0
                    last_dv_step[a] = -1000
                    any_reset = True
                else:
                    steps_since_reset[a] += 1
                    # Drop expired pending outcomes
                    st_a = int(steps_since_reset[a])
                    pending_outcomes[a] = [x for x in pending_outcomes[a] if (st_a - x[1]) <= future_horizon]

            if any_reset:
                post_ko = _is_kickoff_obs_batch(sim_buf.entities[0::p_per])
                for a in range(n_arenas):
                    if int(terms[a]) != 0:
                        is_ko[a] = post_ko[a]

        del sim_grp, sim_buf

    # Classify every record
    for rec in records:
        rec["event"] = classify_event(
            rec["dv_signed"], rec["v_prev4"], rec["v_now"], rec["p_prev4"], rec["p_now"], rec["outcome_3s"]
        )

    print(f"Collected {len(records)} high-|dV| triggers in {time.perf_counter() - t0:.1f}s")

    # Run paired MuZero search on BEFORE (s_{t-8}) vs AT (s_t) for up to 24 triggers per mode (72 pairs = 144 roots)
    t_s0 = time.perf_counter()
    for ts in (1, 2, 3):
        pairs = search_pairs[ts]
        if not pairs:
            continue
        snaps_before = [p[0] for p in pairs]
        snaps_at = [p[1] for p in pairs]
        lps = [p[2] for p in pairs]
        rec_idxs = [p[3] for p in pairs]

        fe_cfg = MuZeroFrontendConfig(
            bundle_path="",
            repo_root=str(REPO),
            team_size=ts,
            action_mode="sampled_factored8",
            num_candidates=8,
            num_simulations=24,
            edge_steps=10,
            action_hold_steps=1,
            tick_skip=8,
            search_gamma=0.9965,
            proposal_temp=1.5,
            max_batch_roots=12,
            max_sim_arenas=24,
            sim_threads=8,
            device="cpu",
            seed=777 + ts,
            use_bf16=False,
        )
        fe = MuZeroSearchFrontend(fe_cfg, model=model)
        try:
            eb, emb, amb = _extract_obs_from_snapshots(fe.sim_grp, fe.sim_buf, fe.n_sim_arenas, 2 * ts, snaps_before, lps)
            _, qg_b, rv_b, vm_b, _ = fe.solve_batch(snaps_before, lps, eb, emb, amb)
            ea, ema, ama = _extract_obs_from_snapshots(fe.sim_grp, fe.sim_buf, fe.n_sim_arenas, 2 * ts, snaps_at, lps)
            _, qg_a, rv_a, vm_a, _ = fe.solve_batch(snaps_at, lps, ea, ema, ama)
        finally:
            fe.close()

        for i, ridx in enumerate(rec_idxs):
            records[ridx]["search_before"] = {
                "q_gain": float(qg_b[i]),
                "root_v": float(rv_b[i]),
                "v_mix": float(vm_b[i]),
                "v_lift": float(vm_b[i] - rv_b[i]),
            }
            records[ridx]["search_at"] = {
                "q_gain": float(qg_a[i]),
                "root_v": float(rv_a[i]),
                "v_mix": float(vm_a[i]),
                "v_lift": float(vm_a[i] - rv_a[i]),
            }

    print(f"Paired MuZero search on {sum(len(v) for v in search_pairs.values())} pairs finished in {time.perf_counter() - t_s0:.1f}s\n")

    # Print crisp summary tables
    ev_counts = Counter(r["event"] for r in records)
    n_tot = len(records)
    n_neg = sum(1 for r in records if r["dv_signed"] < 0)
    n_pos = n_tot - n_neg
    print(f"=== OVERALL ({n_tot} triggers: {n_neg} neg [{100*n_neg/max(1,n_tot):.1f}%], {n_pos} pos [{100*n_pos/max(1,n_tot):.1f}%]) ===")
    for ev, cnt in ev_counts.most_common():
        sub = [r for r in records if r["event"] == ev]
        scored = sum(1 for r in sub if r["outcome_3s"] == 1)
        conc = sum(1 for r in sub if r["outcome_3s"] == -1)
        d_b = np.mean([r["p_before8"]["dist_ego_ball"] for r in sub])
        d_a = np.mean([r["p_now"]["dist_ego_ball"] for r in sub])
        paired = [r for r in sub if "search_before" in r]
        if paired:
            qg_b_m = np.mean([r["search_before"]["q_gain"] for r in paired])
            qg_a_m = np.mean([r["search_at"]["q_gain"] for r in paired])
            b_wins = sum(1 for r in paired if r["search_before"]["q_gain"] > r["search_at"]["q_gain"])
            s_str = f"paired={len(paired):2d} q_gain(BEFORE={qg_b_m:.4f}, AT={qg_a_m:.4f}, BEFORE>AT={b_wins}/{len(paired)})"
        else:
            s_str = "paired=0"
        print(f"  {ev:32s}: n={cnt:3d} ({100*cnt/n_tot:4.1f}%) | 3s_goal(+/-)={scored:2d}/{conc:2d} | ego_ball_d(B/A)={d_b:4.0f}/{d_a:4.0f} | {s_str}")

    paired_all = [r for r in records if "search_before" in r]
    print("\n=== PAIRED MUZERO SEARCH SUMMARY (BEFORE s_{t-8} vs AT s_t) ===")
    for label, flt in [
        ("ALL paired", lambda r: True),
        ("dV < 0 (bad surprise)", lambda r: r["dv_signed"] < 0),
        ("dV > 0 (good surprise)", lambda r: r["dv_signed"] > 0),
        ("1v1", lambda r: r["ts"] == 1),
        ("2v2", lambda r: r["ts"] == 2),
        ("3v3", lambda r: r["ts"] == 3),
    ]:
        sub = [r for r in paired_all if flt(r)]
        if not sub:
            continue
        qb = np.array([r["search_before"]["q_gain"] for r in sub])
        qa = np.array([r["search_at"]["q_gain"] for r in sub])
        lb = np.array([r["search_before"]["v_lift"] for r in sub])
        la = np.array([r["search_at"]["v_lift"] for r in sub])
        wins_b = int(np.sum(qb > qa))
        print(
            f"  {label:24s} (n={len(sub):2d}): "
            f"q_gain BEFORE={qb.mean():.4f} (med {np.median(qb):.4f}) vs AT={qa.mean():.4f} (med {np.median(qa):.4f}) | "
            f"BEFORE>AT={wins_b}/{len(sub)} ({100*wins_b/len(sub):.0f}%) | "
            f"v_lift B={lb.mean():+.4f} A={la.mean():+.4f}"
        )

    OUT_JSON.write_text(json.dumps({"records": records}, indent=2), encoding="utf-8")
    print(f"\nSaved full dataset -> {OUT_JSON}")


if __name__ == "__main__":
    main()
