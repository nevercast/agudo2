"""Statistical verification & e_2 ridge sweep for `gs_inoc_contrast` (`+alpha * e_2`)."""
from __future__ import annotations

import argparse
import gc
import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from rl.eval.behavioral_metrics import aggregate_behavioral_records
from rl.eval.domain import Candidate, anchor_policy_hash, fit_bradley_terry
from rl.eval.fast_batch import BatchedEvalContext, _normal_one_sided_p
from rl.zoo.bundle import load_checkpoint_bundle

from interp.checkpoints import (
    discover_checkpoints,
    extract_shared_keys,
    load_parameter_matrix,
)
from interp.extrapolate import apply_actor_vector_to_model, eval_vs_external_with_behavior
from interp.gram_schmidt import (
    GS_STEP_MAGNITUDE,
    build_ordered_task_vectors,
    eval_vs_ripple_1v1,
    modified_gram_schmidt,
)
from interp.plots import _apply_style

E2_SWEEP_ALPHAS: tuple[float, ...] = (2.0, GS_STEP_MAGNITUDE, 6.0, 8.0)


def pool_external_evals(res_a: dict[str, Any], res_b: dict[str, Any]) -> dict[str, Any]:
    """Combine two disjoint paired-seed external eval dicts into exact pooled statistics."""
    wins = int(res_a["wins"]) + int(res_b["wins"])
    draws = int(res_a["draws"]) + int(res_b["draws"])
    losses = int(res_a["losses"]) + int(res_b["losses"])
    n_games = int(res_a["games"]) + int(res_b["games"])
    pts = float(wins) + 0.5 * float(draws)
    wr = pts / float(max(n_games, 1))
    se = math.sqrt(max(wr * (1.0 - wr), 1e-4) / float(max(n_games, 1)))

    tot_ag = int(res_a["goals_for"]) + int(res_b["goals_for"])
    tot_og = int(res_a["goals_against"]) + int(res_b["goals_against"])
    tot_ako = int(res_a["ko_for"]) + int(res_b["ko_for"])
    tot_oko = int(res_a["ko_against"]) + int(res_b["ko_against"])
    open_for = int(res_a["open_for"]) + int(res_b["open_for"])
    open_against = int(res_a["open_against"]) + int(res_b["open_against"])

    pair_list = list(res_a.get("pair_op_gd_list", [])) + list(res_b.get("pair_op_gd_list", []))
    pair_arr = np.asarray(pair_list, dtype=np.float64)
    p_gd_mean = float(pair_arr.mean()) if pair_arr.size else 0.0
    p_gd_se = float(pair_arr.std(ddof=1) / math.sqrt(pair_arr.size)) if pair_arr.size > 1 else 0.0

    raw_recs = list(res_a.get("behavioral_raw_records", [])) + list(res_b.get("behavioral_raw_records", []))
    cand_beh = aggregate_behavioral_records(raw_recs).get("cand", {}) if raw_recs else {}
    slow_r = (
        int(cand_beh["slow_roller_goals_conceded"])
        if "slow_roller_goals_conceded" in cand_beh
        else int(res_a["slow_roller_goals_conceded"]) + int(res_b["slow_roller_goals_conceded"])
    )

    return {
        "mode": res_a.get("mode", "1v1"),
        "opp": res_a["opp"],
        "games": n_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "winrate": round(wr, 4),
        "se": round(se, 4),
        "ci95": [round(max(0.0, wr - 1.96 * se), 4), round(min(1.0, wr + 1.96 * se), 4)],
        "p_value_one_sided": round(_normal_one_sided_p(pts, n_games, p0=0.5), 6),
        "goals_for": tot_ag,
        "goals_against": tot_og,
        "ko_for": tot_ako,
        "ko_against": tot_oko,
        "open_for": open_for,
        "open_against": open_against,
        "open_play_gd_per_game": round((open_for - open_against) / float(max(n_games, 1)), 4),
        "pair_op_gd_list": pair_list,
        "pair_op_gd_mean": round(p_gd_mean, 4),
        "pair_op_gd_se": round(p_gd_se, 4),
        "slow_roller_goals_conceded": slow_r,
        "behavioral_cand": cand_beh,
    }


def _strip_raw_behavioral(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k != "behavioral_raw_records"}


def compute_joint_bt_with_ledger(
    ledger_db_path: str | Path,
    *,
    cand_hash: str,
    cand_name: str,
    cand_step: int,
    matchups: Sequence[tuple[str, dict[str, Any]]],
    ctrl_hash: str,
    inoc_hash: str,
) -> dict[str, Any]:
    """Compute exact joint MAP Bradley-Terry Elo against read-only ledger games + new evidence."""
    db_path = Path(ledger_db_path).resolve()
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cand_rows = con.execute(
            "SELECT policy_hash, name, step, source_run_id, kind, anchor FROM candidates"
        ).fetchall()
        game_rows = con.execute(
            "SELECT left_policy_hash, right_policy_hash, left_score, COUNT(*) AS cnt "
            "FROM games GROUP BY left_policy_hash, right_policy_hash, left_score"
        ).fetchall()
    finally:
        con.close()

    candidates = [
        Candidate(
            policy_hash=str(r[0]),
            name=str(r[1]),
            step=int(r[2]),
            source_run_id=str(r[3]),
            kind=str(r[4]),
            anchor=bool(r[5]),
        )
        for r in cand_rows
    ]
    existing_hashes = {c.policy_hash for c in candidates}
    if cand_hash not in existing_hashes:
        candidates.append(
            Candidate(
                policy_hash=cand_hash,
                name=cand_name,
                step=int(cand_step),
                source_run_id="interp_gs_verify",
                kind="checkpoint",
                anchor=False,
            )
        )

    evidence: list[dict[str, Any]] = [
        {
            "left_policy_hash": str(r[0]),
            "right_policy_hash": str(r[1]),
            "left_score": float(r[2]),
            "count": int(r[3]),
        }
        for r in game_rows
    ]

    for opp_hash, mres in matchups:
        if opp_hash not in existing_hashes:
            raise KeyError(f"Opponent hash {opp_hash!r} missing from ledger candidates.")
        for score_val, key_name in ((1.0, "wins"), (0.5, "draws"), (0.0, "losses")):
            cnt = int(mres[key_name])
            if cnt > 0:
                evidence.append(
                    {
                        "left_policy_hash": cand_hash,
                        "right_policy_hash": opp_hash,
                        "left_score": score_val,
                        "count": cnt,
                    }
                )

    nexto_hash = anchor_policy_hash("external_nexto")
    ratings = fit_bradley_terry(
        candidates,
        evidence,
        anchor_hash=nexto_hash,
        anchor_elo=1102.0,
        prior_elo_std=600.0,
    )

    ref_hashes = {
        "external_nexto": anchor_policy_hash("external_nexto"),
        "external_london": anchor_policy_hash("external_london"),
        "external_ripple": anchor_policy_hash("external_ripple"),
        "external_chronos": anchor_policy_hash("external_chronos"),
        "external_galactus": anchor_policy_hash("external_galactus"),
        "t2_27_ctrl": ctrl_hash,
        "t2_27_inoc": inoc_hash,
        cand_name: cand_hash,
    }
    summary = {
        nm: {
            "elo": round(float(ratings[h]["elo"]), 2),
            "se": round(float(ratings[h]["standard_error"]), 2),
            "lower_95": round(float(ratings[h]["lower_95"]), 2),
            "upper_95": round(float(ratings[h]["upper_95"]), 2),
        }
        for nm, h in ref_hashes.items()
        if h in ratings
    }
    return {
        "anchor": "external_nexto=1102.0",
        "ledger_games": int(sum(int(r[3]) for r in game_rows)),
        "added_games": int(sum(int(m[1]["games"]) for m in matchups)),
        "ratings": summary,
    }


def plot_gs_inoc_verification(
    verification: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot 4-panel verification summary for `gs_inoc_contrast` & `e_2` ridge sweep."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(18.0, 10.6), dpi=220, constrained_layout=True)

    # Panel A (top-left): Multi-anchor 1v1 & 2v2 verification profile
    ax_a = axes[0, 0]
    m_specs = [
        ("1v1 Chronos\n(first 16g)", verification["evals_1v1"]["chronos_first_16g"], "#ff7f0e"),
        ("1v1 Chronos\n(fresh 16g)", verification["evals_1v1"]["chronos_fresh_16g"], "#ff9800"),
        ("1v1 Chronos\n(pooled 32g)", verification["evals_1v1"]["chronos_pooled_32g"], "#d62728"),
        ("1v1 Ripple\n(OOD 16g)", verification["evals_1v1"]["ripple_16g"], "#1f77b4"),
        ("1v1 Galactus\n(16g)", verification["evals_1v1"]["galactus_16g"], "#9467bd"),
        ("1v1 H2H vs\nt2_27_ctrl (30g)", verification["evals_1v1"]["h2h_vs_ctrl_30g"], "#2ca02c"),
        ("2v2 Chronos\n(16g)", verification["evals_2v2"]["chronos_16g"], "#17becf"),
        ("2v2 H2H vs\nt2_27_ctrl (30g)", verification["evals_2v2"]["h2h_vs_ctrl_30g"], "#2ca02c"),
    ]
    x_a = np.arange(len(m_specs))
    wrs_a = [100.0 * s[1]["winrate"] for s in m_specs]
    ses_a = [100.0 * s[1]["se"] for s in m_specs]
    cols_a = [s[2] for s in m_specs]
    bars_a = ax_a.bar(x_a, wrs_a, yerr=ses_a, capsize=3.5, color=cols_a, edgecolor="#1f2328", lw=0.6, zorder=3)
    ax_a.axhline(50.0, color="#24292f", ls="--", lw=1.0, alpha=0.75, label="50% parity")
    for b, wr_v, se_v, (_lbl, res, _col) in zip(bars_a, wrs_a, ses_a, m_specs):
        if "open_play_gd_per_game" in res:
            sub = f"OP {res['open_play_gd_per_game']:+.2f}/g"
        else:
            sub = f"OP {res['open_goals_a']}-{res['open_goals_b']}"
        ax_a.text(
            b.get_x() + b.get_width() / 2.0,
            wr_v + se_v + 1.8,
            f"{wr_v:.1f}%\n{res['wins']}W-{res['draws']}D-{res['losses']}L\n{sub}",
            ha="center",
            va="bottom",
            fontsize=7.0,
        )
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([s[0] for s in m_specs], rotation=18, ha="right", fontsize=7.8)
    ax_a.set_ylim(0.0, max(max(wrs_a[i] + ses_a[i] for i in range(len(m_specs))) + 20.0, 105.0))
    ax_a.set_ylabel("Winrate (%) ± 1 SE")
    ax_a.set_title("gs_inoc_contrast (+4.075·e₂) Multi-Anchor 1v1 & 2v2 Verification")
    ax_a.legend(loc="upper right", fontsize=8.2)
    ax_a.grid(True, axis="y")

    # Panel B (top-right): e_2 Ridge Magnitude Sweep vs 1v1:Chronos (16g)
    ax_b = axes[0, 1]
    sweep = verification["e2_sweep_1v1_chronos"]
    alphas_sorted = sorted(float(k) for k in sweep.keys())
    sw_wrs = [100.0 * sweep[str(a)]["winrate"] for a in alphas_sorted]
    sw_ses = [100.0 * sweep[str(a)]["se"] for a in alphas_sorted]
    ax_b.errorbar(
        alphas_sorted,
        sw_wrs,
        yerr=sw_ses,
        marker="o",
        markersize=7.5,
        lw=2.2,
        capsize=4,
        color="#d62728",
        label="e₂ step vs 1v1:Chronos (16g, ±1 SE)",
        zorder=4,
    )
    ctrl_wr = 100.0 * verification["baselines"]["t2_27_ctrl_1v1_chronos"]["winrate"]
    inoc_wr = 100.0 * verification["baselines"]["t2_27_inoc_1v1_chronos"]["winrate"]
    ax_b.axhline(ctrl_wr, color="#24292f", ls="--", lw=1.0, label=f"t2_27_ctrl ({ctrl_wr:.1f}%)")
    ax_b.axhline(inoc_wr, color="#7b3294", ls=":", lw=1.2, label=f"t2_27_inoc ({inoc_wr:.1f}%)")
    pooled_wr = 100.0 * verification["evals_1v1"]["chronos_pooled_32g"]["winrate"]
    pooled_se = 100.0 * verification["evals_1v1"]["chronos_pooled_32g"]["se"]
    ax_b.errorbar(
        [GS_STEP_MAGNITUDE],
        [pooled_wr],
        yerr=[pooled_se],
        marker="D",
        markersize=7.5,
        capsize=4,
        color="#1f77b4",
        label=f"+4.075 pooled 32g ({pooled_wr:.1f}%)",
        zorder=5,
    )
    offsets = {
        0.0: (16, 12, "left"),
        2.0: (0, 16, "center"),
        GS_STEP_MAGNITUDE: (22, 6, "left"),
        6.0: (0, 16, "center"),
        8.0: (-10, 16, "right"),
    }
    for a, wr_v, _se_v in zip(alphas_sorted, sw_wrs, sw_ses):
        r = sweep[str(a)]
        ox, oy, ha = offsets.get(a, (0, 16, "center"))
        ax_b.annotate(
            f"{wr_v:.1f}%\nOP {r['open_play_gd_per_game']:+.2f}/g\nslowR={r['slow_roller_goals_conceded']}",
            xy=(a, wr_v),
            xytext=(ox, oy),
            textcoords="offset points",
            ha=ha,
            fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#d0d7de", alpha=0.92),
        )
    ax_b.set_xlim(-0.4, max(alphas_sorted) + 0.9)
    ax_b.set_ylim(-5.0, max(max(sw_wrs) + 22.0, 72.0))
    ax_b.set_xlabel("Step Magnitude α along Orthogonalized inoc_vs_ctrl Axis (e₂)")
    ax_b.set_ylabel("1v1 Winrate vs Chronos (%)")
    ax_b.set_title("e₂ Magnitude Sweep (α ∈ {0.0, 2.0, 4.075, 6.0, 8.0}) vs 1v1:Chronos")
    ax_b.legend(loc="upper right", fontsize=8.0)
    ax_b.grid(True)

    # Panel C (bottom-left): Joint 1v1 MAP Bradley-Terry Elo Ladder
    ax_c = axes[1, 0]
    bt = verification["joint_bt_elo"]["ratings"]
    ladder_order = [
        ("external_nexto", "#6e7781"),
        ("external_ripple", "#1f77b4"),
        ("t2_27_ctrl", "#24292f"),
        ("t2_27_inoc", "#7b3294"),
        ("gs_inoc_contrast", "#d62728"),
        ("external_chronos", "#ff7f0e"),
        ("external_galactus", "#8c564b"),
    ]
    lad = [(nm, col, bt[nm]) for nm, col in ladder_order if nm in bt]
    y_c = np.arange(len(lad))
    elos_c = [it[2]["elo"] for it in lad]
    ci_c = [1.96 * it[2]["se"] for it in lad]
    cols_c = [it[1] for it in lad]
    ax_c.barh(y_c, elos_c, xerr=ci_c, capsize=3.5, color=cols_c, edgecolor="#1f2328", lw=0.6, height=0.6)
    for idx, (nm, _col, info) in enumerate(lad):
        ax_c.text(
            info["elo"] + 1.96 * info["se"] + 25.0,
            idx,
            f"{info['elo']:.1f} ± {info['se']:.1f}",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold" if nm == "gs_inoc_contrast" else "normal",
        )
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([it[0] for it in lad], fontsize=8.8)
    ax_c.invert_yaxis()
    ax_c.set_xlim(950.0, max(elos_c[i] + ci_c[i] for i in range(len(lad))) + 320.0)
    ax_c.set_xlabel("Joint 1v1 MAP Bradley-Terry Elo (± 95% CI, anchor: external_nexto=1102.0)")
    ax_c.set_title(
        f"Joint 1v1 BT Elo Position ({verification['joint_bt_elo']['ledger_games']} ledger + {verification['joint_bt_elo']['added_games']} new games)"
    )
    ax_c.grid(True, axis="x")

    # Panel D (bottom-right): Behavioral Profile Comparison vs Chronos (1v1)
    ax_d = axes[1, 1]
    b_ctrl = verification["baselines"]["t2_27_ctrl_1v1_chronos"]["behavioral_cand"]
    b_inoc = verification["baselines"]["t2_27_inoc_1v1_chronos"]["behavioral_cand"]
    b_gs = verification["evals_1v1"]["chronos_pooled_32g"]["behavioral_cand"]
    metrics_d = [
        ("Air Time (%)", "air_time_pct"),
        ("High Air (%)", "high_air_pct"),
        ("Aerial Touch (%)", "aerial_touch_pct"),
        ("Mean Boost", "mean_boost"),
        ("Shots On Target / g", "shots_on_target_per_game"),
        ("Demos For / g (×10)", "demos_for_per_game"),
        ("Slow-Rollers / 16g", "slow_roller_goals_conceded"),
    ]
    x_d = np.arange(len(metrics_d))
    w_d = 0.26

    def _extract_vals(b: dict[str, Any], games_scale: float) -> list[float]:
        out_v: list[float] = []
        for _lbl, k in metrics_d:
            v = float(b.get(k, 0.0))
            if k == "demos_for_per_game":
                v *= 10.0
            elif k == "slow_roller_goals_conceded":
                v *= games_scale
            out_v.append(v)
        return out_v

    v_ctrl = _extract_vals(b_ctrl, 1.0)
    v_inoc = _extract_vals(b_inoc, 1.0)
    v_gs = _extract_vals(b_gs, 16.0 / max(verification["evals_1v1"]["chronos_pooled_32g"]["games"], 1))
    ax_d.bar(x_d - w_d, v_ctrl, width=w_d, color="#24292f", edgecolor="#1f2328", lw=0.5, label="t2_27_ctrl (16g)")
    ax_d.bar(x_d, v_inoc, width=w_d, color="#7b3294", edgecolor="#1f2328", lw=0.5, label="t2_27_inoc (16g)")
    ax_d.bar(x_d + w_d, v_gs, width=w_d, color="#d62728", edgecolor="#1f2328", lw=0.5, label="gs_inoc_contrast (32g)")
    for xi, vc, vi, vg in zip(x_d, v_ctrl, v_inoc, v_gs):
        for off, val in ((-w_d, vc), (0.0, vi), (w_d, vg)):
            ax_d.text(xi + off, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([m[0] for m in metrics_d], rotation=20, ha="right", fontsize=8.0)
    ax_d.set_ylim(0.0, max(max(v_ctrl), max(v_inoc), max(v_gs)) + 14.0)
    ax_d.set_ylabel("Metric Value (per-game or %)")
    ax_d.set_title("1v1 vs Chronos Behavioral Profile: ctrl vs inoc vs gs_inoc_contrast")
    ax_d.legend(loc="upper right", fontsize=8.2)
    ax_d.grid(True, axis="y")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def run_gs_inoc_verification(
    repo_root: str | Path = ".",
    output_dir: str | Path = "interp/outputs",
    *,
    regulation_seconds: float = 180.0,
    ripple_workers: int = 4,
) -> dict[str, Any]:
    """Run full statistical & BT verification of `gs_inoc_contrast` + e_2 magnitude sweep."""
    t_start = time.perf_counter()
    torch.set_num_threads(1)

    root = Path(repo_root).resolve()
    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    gs_ckpt_dir = out_dir / "gs_ckpts"
    gs_ckpt_dir.mkdir(parents=True, exist_ok=True)

    records = discover_checkpoints(root)
    shared_keys, _ = extract_shared_keys(records, prefixes=("actor_trunk.", "actor_head."))
    param_mat, key_slices = load_parameter_matrix(records, shared_keys, dtype=np.dtype(np.float64))

    vecs, names, parents, children = build_ordered_task_vectors(param_mat, records)
    gs_res = modified_gram_schmidt(vecs, names, parent_names=parents, child_names=children)
    e2_vec = gs_res.basis[gs_res.names.index("inoc_vs_ctrl_17B")]

    idx_by_name = {r.name: i for i, r in enumerate(records)}
    ctrl_rec = records[idx_by_name["t2_27_ctrl"]]
    inoc_rec = records[idx_by_name["t2_27_inoc"]]
    th_ctrl = np.asarray(param_mat[idx_by_name["t2_27_ctrl"]], dtype=np.float64)

    alpha_bundles: dict[float, tuple[Path, Any]] = {}
    for alpha in E2_SWEEP_ALPHAS:
        if math.isclose(alpha, GS_STEP_MAGNITUDE, abs_tol=1e-6):
            bname = "gs_inoc_contrast"
        else:
            bname = f"gs_inoc_a{str(alpha).replace('.', '_')}"
        bdir = gs_ckpt_dir / bname
        mdl = apply_actor_vector_to_model(
            ctrl_rec.path, th_ctrl + float(alpha) * e2_vec, key_slices, save_dir=bdir, run_name=bname
        )
        alpha_bundles[alpha] = (bdir, mdl)

    del param_mat
    gc.collect()

    model_ctrl, _, _ = load_checkpoint_bundle(ctrl_rec.path, device="cpu", load_train_state=False)
    model_ctrl.eval()
    model_inoc, _, _ = load_checkpoint_bundle(inoc_rec.path, device="cpu", load_train_state=False)
    model_inoc.eval()

    gs_dir, gs_model = alpha_bundles[GS_STEP_MAGNITUDE]
    _, gs_meta, _ = load_checkpoint_bundle(gs_dir, device="cpu", load_train_state=False)

    ctx = BatchedEvalContext(device="cpu", sim_threads=4, repo_root=root)

    # Baselines for exact behavioral & plot parity
    ctrl_1v1_chronos = eval_vs_external_with_behavior(
        ctx, model_ctrl, opp_name="chronos", team_size=1, seed_pairs=8, regulation_seconds=regulation_seconds, base_seed=900000
    )
    inoc_1v1_chronos = eval_vs_external_with_behavior(
        ctx, model_inoc, opp_name="chronos", team_size=1, seed_pairs=8, regulation_seconds=regulation_seconds, base_seed=900000
    )
    print(
        f"[verify_gs_inoc] Baselines 1v1:Chronos | ctrl={ctrl_1v1_chronos['winrate']*100:.1f}% | inoc={inoc_1v1_chronos['winrate']*100:.1f}%",
        flush=True,
    )

    # 1. Full 1v1 & 2v2 verification of gs_inoc_contrast (+4.075 * e_2)
    chronos_first_16 = eval_vs_external_with_behavior(
        ctx, gs_model, opp_name="chronos", team_size=1, seed_pairs=8, regulation_seconds=regulation_seconds, base_seed=900000, include_raw_behavioral=True
    )
    chronos_fresh_16 = eval_vs_external_with_behavior(
        ctx, gs_model, opp_name="chronos", team_size=1, seed_pairs=8, regulation_seconds=regulation_seconds, base_seed=900008, include_raw_behavioral=True
    )
    chronos_pooled_32 = pool_external_evals(chronos_first_16, chronos_fresh_16)
    print(
        f"[verify_gs_inoc] 1v1:Chronos | first16={chronos_first_16['winrate']*100:.1f}% | fresh16={chronos_fresh_16['winrate']*100:.1f}% "
        f"| pooled32={chronos_pooled_32['winrate']*100:.1f}% ({chronos_pooled_32['wins']}W-{chronos_pooled_32['draws']}D-{chronos_pooled_32['losses']}L, OP_GD={chronos_pooled_32['open_play_gd_per_game']:+.2f}/g)",
        flush=True,
    )

    ripple_16 = eval_vs_ripple_1v1(
        gs_dir, repo_root=root, seed_pairs=8, regulation_seconds=regulation_seconds, base_seed=920000, max_workers=ripple_workers
    )
    print(
        f"[verify_gs_inoc] 1v1:Ripple | WR={ripple_16['winrate']*100:.1f}% ({ripple_16['wins']}W-{ripple_16['draws']}D-{ripple_16['losses']}L, OP_GD={ripple_16['open_play_gd_per_game']:+.2f}/g)",
        flush=True,
    )

    galactus_16 = eval_vs_external_with_behavior(
        ctx, gs_model, opp_name="galactus", team_size=1, seed_pairs=8, regulation_seconds=regulation_seconds, base_seed=950000
    )
    print(
        f"[verify_gs_inoc] 1v1:Galactus | WR={galactus_16['winrate']*100:.1f}% ({galactus_16['wins']}W-{galactus_16['draws']}D-{galactus_16['losses']}L, OP_GD={galactus_16['open_play_gd_per_game']:+.2f}/g)",
        flush=True,
    )

    h2h_1v1_30 = ctx.eval_models_h2h(
        model_a=gs_model, model_b=model_ctrl, team_size=1, seed_pairs=15, regulation_seconds=regulation_seconds, base_seed=960000, label_b="t2_27_ctrl"
    )
    print(
        f"[verify_gs_inoc] 1v1 H2H vs ctrl | WR={h2h_1v1_30['winrate']*100:.1f}% ({h2h_1v1_30['wins']}W-{h2h_1v1_30['draws']}D-{h2h_1v1_30['losses']}L, OP={h2h_1v1_30['open_goals_a']}-{h2h_1v1_30['open_goals_b']})",
        flush=True,
    )

    chronos_2v2_16 = eval_vs_external_with_behavior(
        ctx, gs_model, opp_name="chronos", team_size=2, seed_pairs=8, regulation_seconds=regulation_seconds, base_seed=930000
    )
    print(
        f"[verify_gs_inoc] 2v2:Chronos | WR={chronos_2v2_16['winrate']*100:.1f}% ({chronos_2v2_16['wins']}W-{chronos_2v2_16['draws']}D-{chronos_2v2_16['losses']}L, OP_GD={chronos_2v2_16['open_play_gd_per_game']:+.2f}/g)",
        flush=True,
    )

    h2h_2v2_30 = ctx.eval_models_h2h(
        model_a=gs_model, model_b=model_ctrl, team_size=2, seed_pairs=15, regulation_seconds=regulation_seconds, base_seed=970000, label_b="t2_27_ctrl"
    )
    print(
        f"[verify_gs_inoc] 2v2 H2H vs ctrl | WR={h2h_2v2_30['winrate']*100:.1f}% ({h2h_2v2_30['wins']}W-{h2h_2v2_30['draws']}D-{h2h_2v2_30['losses']}L, OP={h2h_2v2_30['open_goals_a']}-{h2h_2v2_30['open_goals_b']})",
        flush=True,
    )

    # Joint MAP Bradley-Terry Elo with ledger anchors
    joint_bt = compute_joint_bt_with_ledger(
        root / "runs" / "gauntlet_8anchor_5b_ledger" / "ledger.sqlite",
        cand_hash=gs_meta.policy_hash,
        cand_name="gs_inoc_contrast",
        cand_step=gs_meta.step,
        matchups=[
            (anchor_policy_hash("external_chronos"), chronos_pooled_32),
            (anchor_policy_hash("external_ripple"), ripple_16),
            (anchor_policy_hash("external_galactus"), galactus_16),
            (ctrl_rec.policy_hash, h2h_1v1_30),
        ],
        ctrl_hash=ctrl_rec.policy_hash,
        inoc_hash=inoc_rec.policy_hash,
    )
    gs_elo = joint_bt["ratings"]["gs_inoc_contrast"]
    print(f"[verify_gs_inoc] Joint 1v1 BT Elo: gs_inoc_contrast = {gs_elo['elo']:.2f} ± {gs_elo['se']:.2f}", flush=True)

    # 2. e_2 magnitude sweep (0.0, 2.0, 4.075, 6.0, 8.0) vs 1v1:Chronos (16g)
    sweep_results: dict[str, dict[str, Any]] = {"0.0": _strip_raw_behavioral(ctrl_1v1_chronos)}
    for alpha in E2_SWEEP_ALPHAS:
        if math.isclose(alpha, GS_STEP_MAGNITUDE, abs_tol=1e-6):
            sweep_results[str(alpha)] = _strip_raw_behavioral(chronos_first_16)
            continue
        _bdir, mdl = alpha_bundles[alpha]
        res = eval_vs_external_with_behavior(
            ctx, mdl, opp_name="chronos", team_size=1, seed_pairs=8, regulation_seconds=regulation_seconds, base_seed=900000
        )
        sweep_results[str(alpha)] = res
        print(
            f"[verify_gs_inoc] Sweep alpha={alpha:4.2f} vs 1v1:Chronos | WR={res['winrate']*100:.1f}% "
            f"({res['wins']}W-{res['draws']}D-{res['losses']}L, OP_GD={res['open_play_gd_per_game']:+.2f}/g, slowR={res['slow_roller_goals_conceded']})",
            flush=True,
        )

    sweep_ripple_6_0: dict[str, Any] | None = None
    if sweep_results["6.0"]["winrate"] > chronos_first_16["winrate"]:
        sweep_ripple_6_0 = eval_vs_ripple_1v1(
            alpha_bundles[6.0][0], repo_root=root, seed_pairs=8, regulation_seconds=regulation_seconds, base_seed=920000, max_workers=ripple_workers
        )
        print(
            f"[verify_gs_inoc] Sweep alpha=6.00 vs 1v1:Ripple | WR={sweep_ripple_6_0['winrate']*100:.1f}% "
            f"({sweep_ripple_6_0['wins']}W-{sweep_ripple_6_0['draws']}D-{sweep_ripple_6_0['losses']}L, OP_GD={sweep_ripple_6_0['open_play_gd_per_game']:+.2f}/g)",
            flush=True,
        )

    payload: dict[str, Any] = {
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "primary_alpha": GS_STEP_MAGNITUDE,
        "baselines": {
            "t2_27_ctrl_1v1_chronos": _strip_raw_behavioral(ctrl_1v1_chronos),
            "t2_27_inoc_1v1_chronos": _strip_raw_behavioral(inoc_1v1_chronos),
        },
        "evals_1v1": {
            "chronos_first_16g": _strip_raw_behavioral(chronos_first_16),
            "chronos_fresh_16g": _strip_raw_behavioral(chronos_fresh_16),
            "chronos_pooled_32g": chronos_pooled_32,
            "ripple_16g": ripple_16,
            "galactus_16g": galactus_16,
            "h2h_vs_ctrl_30g": h2h_1v1_30,
        },
        "evals_2v2": {
            "chronos_16g": chronos_2v2_16,
            "h2h_vs_ctrl_30g": h2h_2v2_30,
        },
        "joint_bt_elo": joint_bt,
        "e2_sweep_1v1_chronos": sweep_results,
        "e2_sweep_ripple_6_0": sweep_ripple_6_0,
    }

    plot_path = plot_gs_inoc_verification(payload, out_dir / "08_gs_inoc_verification.png")
    json_path = out_dir / "gs_inoc_verification.json"
    payload["outputs"] = {"plot": str(plot_path), "json": str(json_path)}
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify gs_inoc_contrast across 1v1, 2v2, and e2 sweep.")
    parser.add_argument("--repo-root", default=".", help="Repository root")
    parser.add_argument("--output-dir", default="interp/outputs", help="Output directory")
    parser.add_argument("--regulation-seconds", type=float, default=180.0, help="Match length (s)")
    parser.add_argument("--ripple-workers", type=int, default=4, help="Worker processes for Ripple 1v1")
    args = parser.parse_args()

    res = run_gs_inoc_verification(
        repo_root=args.repo_root,
        output_dir=args.output_dir,
        regulation_seconds=args.regulation_seconds,
        ripple_workers=args.ripple_workers,
    )
    print(f"[verify_gs_inoc] Done in {res['wall_seconds']}s | json={res['outputs']['json']}")


if __name__ == "__main__":
    main()
