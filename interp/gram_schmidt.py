"""Modified Gram-Schmidt orthogonal task-vector decomposition, lineage projection, and evals."""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import multiprocessing
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize

from rl.eval.behavioral_metrics import aggregate_behavioral_records
from rl.eval.bots import EntityTxPolicy
from rl.eval.fast_batch import BatchedEvalContext, _normal_one_sided_p
from rl.eval.ripple import RippleActionMode, RippleBot
from rl.eval.runner import run_match_1v1_native_cadence
from rl.zoo.bundle import load_checkpoint_bundle

from interp.checkpoints import (
    CheckpointRecord,
    discover_checkpoints,
    extract_shared_keys,
    load_parameter_matrix,
)
from interp.extrapolate import (
    apply_actor_vector_to_model,
    build_weight_variant_vectors,
    eval_vs_chronos_with_behavior,
)
from interp.manifold import WeightPCAResult, compute_weight_pca
from interp.plots import _apply_style, _place_labels_non_overlapping, _short_ckpt_label
from interp.run_initial_analysis import RL_LINEAGE_CATEGORIES
from interp.traits import DEFAULT_TRAITS, TraitMappingSummary, fit_trait_directions

GS_TASK_SPECS: tuple[tuple[str, str, str], ...] = (
    ("trunk_10B_to_17B", "t2_21d_ctrl", "t2_27_ctrl"),
    ("inoc_vs_ctrl_17B", "t2_27_ctrl", "t2_27_inoc"),
    ("exp_highair_boost_17B", "t2_26_inoc", "t2_27_exp_highair_boost_m123"),
    ("exp_delayed_ko_dunk_17B", "t2_26_inoc", "t2_27_exp_delayed_ko_dunk_m123"),
    ("exp_speedflip_16B", "t2_25_inoc", "t2_26_exp_speedflip_m123"),
    ("exp_demo_23v_15B", "t2_24b_ctrl", "t2_25_exp_demo_23v"),
    ("exit_14B", "t2_24b_ctrl", "t2_24b_exit"),
    ("ppg_13B", "t2_24a_ctrl", "t2_24a_ppg"),
)

GS_STEP_MAGNITUDE: float = 4.075


@dataclass
class GramSchmidtResult:
    """Orthonormal Modified Gram-Schmidt basis over ordered actor task vectors."""

    names: list[str]
    parent_names: list[str]
    child_names: list[str]
    raw_norms: np.ndarray        # [K]
    perp_norms: np.ndarray       # [K]
    retained_frac: np.ndarray    # [K] = perp_norms / raw_norms
    basis: np.ndarray            # [K, D] float64 orthonormal
    upper_tri_coeffs: np.ndarray  # [K, K]
    max_ortho_error: float       # max |E E^T - I|


def modified_gram_schmidt(
    vectors: np.ndarray,
    names: Sequence[str],
    *,
    parent_names: Sequence[str] | None = None,
    child_names: Sequence[str] | None = None,
    reorthogonalize: bool = True,
    tol: float = 1e-12,
) -> GramSchmidtResult:
    """Run (twice-iterated) Modified Gram-Schmidt on `[K, D]` float64 task vectors."""
    vecs = np.asarray(vectors, dtype=np.float64)
    k, d = vecs.shape
    if k != len(names):
        raise ValueError(f"Expected {k} names, got {len(names)}")

    basis = np.zeros((k, d), dtype=np.float64)
    raw_norms = np.linalg.norm(vecs, axis=1)
    perp_norms = np.zeros(k, dtype=np.float64)
    retained_frac = np.zeros(k, dtype=np.float64)
    upper = np.zeros((k, k), dtype=np.float64)

    passes = 2 if reorthogonalize else 1
    for i in range(k):
        w = vecs[i].copy()
        for _ in range(passes):
            for j in range(i):
                proj = float(np.dot(w, basis[j]))
                upper[i, j] += proj
                w -= proj * basis[j]
        pn = float(np.linalg.norm(w))
        if pn <= tol:
            raise ValueError(f"Task vector {names[i]!r} is linearly dependent (||v_perp||={pn:.3e}).")
        perp_norms[i] = pn
        retained_frac[i] = pn / max(float(raw_norms[i]), tol)
        upper[i, i] = pn
        basis[i] = w / pn

    gram = basis @ basis.T
    max_err = float(np.max(np.abs(gram - np.eye(k, dtype=np.float64))))
    if max_err > 1e-5:
        raise RuntimeError(f"Gram-Schmidt orthogonality check failed: max |E E^T - I| = {max_err:.3e}")

    return GramSchmidtResult(
        names=list(names),
        parent_names=list(parent_names) if parent_names is not None else [""] * k,
        child_names=list(child_names) if child_names is not None else list(names),
        raw_norms=raw_norms,
        perp_norms=perp_norms,
        retained_frac=retained_frac,
        basis=basis,
        upper_tri_coeffs=upper,
        max_ortho_error=max_err,
    )


def build_ordered_task_vectors(
    param_matrix: np.ndarray,
    records: Sequence[CheckpointRecord],
    specs: Sequence[tuple[str, str, str]] = GS_TASK_SPECS,
) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    """Extract ordered task vectors `theta_child - theta_parent` from `param_matrix`."""
    idx_by_name = {r.name: i for i, r in enumerate(records)}
    vecs: list[np.ndarray] = []
    names: list[str] = []
    parents: list[str] = []
    children: list[str] = []
    for axis_name, p_name, c_name in specs:
        if p_name not in idx_by_name or c_name not in idx_by_name:
            raise KeyError(f"Missing checkpoint for {axis_name!r}: {p_name!r} -> {c_name!r}")
        delta = np.asarray(
            param_matrix[idx_by_name[c_name]] - param_matrix[idx_by_name[p_name]],
            dtype=np.float64,
        )
        vecs.append(delta)
        names.append(axis_name)
        parents.append(p_name)
        children.append(c_name)
    return np.stack(vecs, axis=0), names, parents, children


def project_checkpoints_onto_basis(
    param_matrix: np.ndarray,
    records: Sequence[CheckpointRecord],
    gs_res: GramSchmidtResult,
    *,
    origin_name: str = "gen5_sl_d90_0m",
) -> np.ndarray:
    """Project checkpoints onto the orthonormal GS basis relative to `origin_name`."""
    names = [r.name for r in records]
    if origin_name in names:
        origin = np.asarray(param_matrix[names.index(origin_name)], dtype=np.float64)
    else:
        origin = np.asarray(param_matrix[0], dtype=np.float64)
    deltas = np.asarray(param_matrix, dtype=np.float64) - origin[None, :]
    return deltas @ gs_res.basis.T


def fit_gs_trait_regression(
    gs_coords: np.ndarray,
    gs_res: GramSchmidtResult,
    rl_records: Sequence[CheckpointRecord],
    *,
    trait_names: Sequence[str] = DEFAULT_TRAITS,
) -> TraitMappingSummary:
    """Reuse `fit_trait_directions` inside the orthonormal 8D GS skill basis."""
    k = gs_coords.shape[1]
    wrapper = WeightPCAResult(
        names=[r.name for r in rl_records],
        ref_name=rl_records[0].name if rl_records else "origin",
        normalized=False,
        n_params=int(gs_res.basis.shape[1]),
        n_components=k,
        explained_variance_ratio=np.full(k, 1.0 / max(k, 1), dtype=np.float64),
        singular_values=gs_res.perp_norms.copy(),
        coords=np.asarray(gs_coords, dtype=np.float64),
        components=gs_res.basis,
        mean_delta=np.zeros(gs_res.basis.shape[1], dtype=np.float64),
        dist_to_ref=np.linalg.norm(gs_coords, axis=1),
        dist_to_origin=np.linalg.norm(gs_coords, axis=1),
        off_manifold_residual_norm=np.zeros(len(rl_records), dtype=np.float64),
        off_manifold_frac=np.zeros(len(rl_records), dtype=np.float64),
    )
    return fit_trait_directions(
        wrapper, rl_records, trait_names=trait_names, k_components=k
    )


def _ripple_pair_worker(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Run one paired (Blue/Orange side-swapped) 1v1 match vs RippleBot in an isolated process."""
    torch.set_num_threads(1)
    root = Path(payload["repo_root"])
    cand_bundle = Path(payload["bundle_dir"])
    seed = int(payload["seed"])
    reg_s = float(payload["regulation_seconds"])
    ko_s = float(payload["kickoff_window_seconds"])

    cand_pol = EntityTxPolicy(cand_bundle, device="cpu", deterministic=True)
    ripple_bot = RippleBot(
        root / "third_party_bots" / "ripple" / "ripple-v1.1.onnx",
        base_path=root / "third_party_bots" / "ripple" / "ripple-v1.1-bcm.onnx",
        mode=RippleActionMode.DETERMINISTIC,
        stochastic_kickoffs=False,
        seed=seed,
        collision_meshes_dir=root / "assets",
    )

    out: list[dict[str, Any]] = []
    for side in (0, 1):
        cand_pol.reset()
        ripple_bot.reset()
        if side == 0:
            res = run_match_1v1_native_cadence(
                cand_pol,
                ripple_bot,
                seed=seed,
                regulation_seconds=reg_s,
                collision_meshes_dir=root / "assets",
                kickoff_window_seconds=ko_s,
            )
            ag, og = int(res["blue_goals"]), int(res["orange_goals"])
            ako, oko = int(res["blue_kickoff_goals"]), int(res["orange_kickoff_goals"])
            aop, oop = int(res["blue_open_play_goals"]), int(res["orange_open_play_goals"])
        else:
            res = run_match_1v1_native_cadence(
                ripple_bot,
                cand_pol,
                seed=seed,
                regulation_seconds=reg_s,
                collision_meshes_dir=root / "assets",
                kickoff_window_seconds=ko_s,
            )
            ag, og = int(res["orange_goals"]), int(res["blue_goals"])
            ako, oko = int(res["orange_kickoff_goals"]), int(res["blue_kickoff_goals"])
            aop, oop = int(res["orange_open_play_goals"]), int(res["blue_open_play_goals"])
        out.append(
            {
                "seed": seed,
                "side": side,
                "ag": ag,
                "og": og,
                "ako": ako,
                "oko": oko,
                "aop": aop,
                "oop": oop,
                "behavioral_raw": res["behavioral_raw"],
            }
        )
    return out


def eval_vs_ripple_1v1(
    bundle_dir: str | Path,
    *,
    repo_root: str | Path = ".",
    seed_pairs: int = 8,
    regulation_seconds: float = 180.0,
    kickoff_window_seconds: float = 5.0,
    base_seed: int = 920000,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Run paired side-swapped 1v1 matches against held-out OOD RippleBot."""
    root = Path(repo_root).resolve()
    n_pairs = max(1, int(seed_pairs))
    payloads = [
        {
            "repo_root": str(root),
            "bundle_dir": str(Path(bundle_dir).resolve()),
            "seed": int(base_seed + i),
            "regulation_seconds": float(regulation_seconds),
            "kickoff_window_seconds": float(kickoff_window_seconds),
        }
        for i in range(n_pairs)
    ]

    all_games: list[dict[str, Any]] = []
    pair_op_gd: list[int] = []
    if max_workers <= 1 or n_pairs == 1:
        for p in payloads:
            pair = _ripple_pair_worker(p)
            all_games.extend(pair)
            pair_op_gd.append((pair[0]["aop"] - pair[0]["oop"]) + (pair[1]["aop"] - pair[1]["oop"]))
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(max_workers, n_pairs), mp_context=mp_ctx
        ) as ex:
            for pair in ex.map(_ripple_pair_worker, payloads):
                all_games.extend(pair)
                pair_op_gd.append((pair[0]["aop"] - pair[0]["oop"]) + (pair[1]["aop"] - pair[1]["oop"]))

    n_games = len(all_games)
    wins = sum(1 for g in all_games if g["ag"] > g["og"])
    draws = sum(1 for g in all_games if g["ag"] == g["og"])
    losses = sum(1 for g in all_games if g["ag"] < g["og"])
    pts = float(wins) + 0.5 * float(draws)
    wr = pts / float(max(n_games, 1))
    se = math.sqrt(max(wr * (1.0 - wr), 1e-4) / float(max(n_games, 1)))

    tot_ag = sum(g["ag"] for g in all_games)
    tot_og = sum(g["og"] for g in all_games)
    tot_ako = sum(g["ako"] for g in all_games)
    tot_oko = sum(g["oko"] for g in all_games)
    open_for = sum(g["aop"] for g in all_games)
    open_against = sum(g["oop"] for g in all_games)

    gd_arr = np.asarray(pair_op_gd, dtype=np.float64)
    p_gd_mean = float(gd_arr.mean())
    p_gd_se = float(gd_arr.std(ddof=1) / math.sqrt(n_pairs)) if n_pairs > 1 else 0.0

    beh = aggregate_behavioral_records(all_games)
    cand_beh = beh.get("cand", {})
    return {
        "mode": "1v1",
        "opp": "external_ripple",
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
        "pair_op_gd_mean": round(p_gd_mean, 4),
        "pair_op_gd_se": round(p_gd_se, 4),
        "slow_roller_goals_conceded": int(cand_beh.get("slow_roller_goals_conceded", 0)),
        "behavioral_cand": cand_beh,
    }


def plot_gram_schmidt_analysis(
    gs_res: GramSchmidtResult,
    gs_coords: np.ndarray,
    rl_records: Sequence[CheckpointRecord],
    trait_summary: TraitMappingSummary,
    eval_summary: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot 4-panel Gram-Schmidt orthogonal decomposition, lineage progression, traits, and evals."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(18.0, 10.6), dpi=220, constrained_layout=True)

    # Panel A (top-left): MGS retained orthogonal fraction & raw norm
    ax_ret = axes[0, 0]
    k = len(gs_res.names)
    y_pos = np.arange(k)
    pct_ret = 100.0 * gs_res.retained_frac
    cols_ret = ["#1f77b4" if i == 0 else ("#2ca02c" if p >= 90.0 else "#ff7f0e") for i, p in enumerate(pct_ret)]
    bars = ax_ret.barh(y_pos, pct_ret, color=cols_ret, edgecolor="#1f2328", lw=0.6, height=0.64)
    ax_ret.axvline(100.0, color="#57606a", ls=":", lw=0.9)
    for b, pct, rn, pn in zip(bars, pct_ret, gs_res.raw_norms, gs_res.perp_norms):
        ax_ret.text(
            pct + 1.4,
            b.get_y() + b.get_height() / 2.0,
            f"{pct:.1f}%  (||v||={rn:.2f}, ||v⊥||={pn:.2f})",
            va="center",
            ha="left",
            fontsize=7.8,
        )
    ax_ret.set_yticks(y_pos)
    ax_ret.set_yticklabels([f"e{i+1}: {n}" for i, n in enumerate(gs_res.names)], fontsize=8.4)
    ax_ret.invert_yaxis()
    ax_ret.set_xlim(0.0, 152.0)
    ax_ret.set_xlabel("Orthogonal Residual Fraction Retained  100 * ||v_perp|| / ||v|| (%)")
    ax_ret.set_title(
        f"Modified Gram-Schmidt Skill Basis (K={k}, max |E Eᵀ - I| = {gs_res.max_ortho_error:.1e})"
    )
    ax_ret.grid(True, axis="x")

    # Panel B (top-right): 48 RL checkpoints projected onto (e1 trunk, e2 inoc_vs_ctrl)
    ax_proj = axes[0, 1]
    elos = [r.elo_1v1 for r in rl_records if r.elo_1v1 is not None]
    norm = Normalize(vmin=min(elos) if elos else 700.0, vmax=max(elos) if elos else 2050.0)
    cmap = plt.get_cmap("viridis")

    e1 = gs_coords[:, 0]
    e2 = gs_coords[:, 1]
    has_elo = [i for i, r in enumerate(rl_records) if r.elo_1v1 is not None]
    no_elo = [i for i, r in enumerate(rl_records) if r.elo_1v1 is None]
    if has_elo:
        sc = ax_proj.scatter(
            e1[has_elo],
            e2[has_elo],
            c=[float(rl_records[i].elo_1v1) for i in has_elo],  # type: ignore[arg-type]
            cmap=cmap,
            norm=norm,
            s=66,
            edgecolors="#1f2328",
            lw=0.7,
            zorder=4,
        )
        fig.colorbar(sc, ax=ax_proj, pad=0.02, shrink=0.88).set_label("Joint 1v1 BT Elo", fontsize=9)
    if no_elo:
        ax_proj.scatter(
            e1[no_elo],
            e2[no_elo],
            c="white",
            edgecolors="#d62728",
            marker="X",
            s=66,
            lw=1.3,
            label="Stage-1 Exploiter (no ledger Elo)",
            zorder=4,
        )

    xr = max(float(e1.max() - e1.min()), 1.0)
    yr = max(float(e2.max() - e2.min()), 1.0)
    ax_proj.set_xlim(float(e1.min() - 0.14 * xr), float(e1.max() + 0.14 * xr))
    ax_proj.set_ylim(float(e2.min() - 0.16 * yr), float(e2.max() + 0.16 * yr))

    milestones = {
        "gen5_sl_d90_0m",
        "gen5_core_1b",
        "gen5_core_4b",
        "t2_21d_ctrl",
        "t2_22b_cur",
        "t2_24a_ppg",
        "t2_24b_exit",
        "t2_25_inoc",
        "t2_26_inoc",
        "t2_27_ctrl",
        "t2_27_inoc",
        "t2_27_exp_highair_boost_m123",
        "t2_26_exp_speedflip_m123",
    }
    lx, ly, lt = [], [], []
    for i, r in enumerate(rl_records):
        if r.name in milestones:
            lx.append(float(e1[i]))
            ly.append(float(e2[i]))
            lt.append(_short_ckpt_label(r.name))
    _place_labels_non_overlapping(ax_proj, lx, ly, lt, fontsize=7.2)
    ax_proj.axhline(0.0, color="#8c959f", lw=0.7, ls="--")
    ax_proj.axvline(0.0, color="#8c959f", lw=0.7, ls="--")
    ax_proj.set_xlabel("e₁: trunk_10B_to_17B (L2 proj from 0B)")
    ax_proj.set_ylabel("e₂: inoc_vs_ctrl_17B (orthogonal L2 proj)")
    ax_proj.set_title(f"RL Lineage (n={len(rl_records)}, 0B->17B) in Orthonormal Skill Plane (e₁, e₂)")
    ax_proj.grid(True)

    # Panel C (bottom-left): GS 8-axis Ridge LOO-CV weights across key Elo & behavioral traits
    ax_tr = axes[1, 0]
    show_traits = [
        t
        for t in ("1v1_elo", "2v2_elo", "3v3_elo", "1v1_ripple_wr", "ko_first_touch_pct", "demos_for_per_game", "high_air_pct")
        if t in trait_summary.fits
    ]
    w_mat = np.zeros((len(show_traits), k), dtype=np.float64)
    y_lbls = []
    for r_i, tname in enumerate(show_traits):
        f = trait_summary.fits[tname]
        w_mat[r_i, : f.unit_dir_pca.size] = f.unit_dir_pca
        y_lbls.append(f"{tname}\n(R²_LOO={f.r2_loo_cv:.2f}, n={f.n_samples})")

    im = ax_tr.imshow(w_mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax_tr.set_xticks(range(k))
    ax_tr.set_xticklabels([f"e{i+1}\n{n.split('_')[0]}" for i, n in enumerate(gs_res.names)], fontsize=8.0)
    ax_tr.set_yticks(range(len(show_traits)))
    ax_tr.set_yticklabels(y_lbls, fontsize=8.0)
    for r_i in range(len(show_traits)):
        for c_i in range(k):
            val = float(w_mat[r_i, c_i])
            ax_tr.text(c_i, r_i, f"{val:+.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(val) > 0.52 else "#1f2328")
    fig.colorbar(im, ax=ax_tr, pad=0.02, shrink=0.88).set_label("Unit Ridge Weight on GS Axis e_j", fontsize=9)
    ax_tr.set_title("Skill-Basis Ridge Readout: Which Orthogonal Axes Drive Elo & Behavior")

    # Panel D (bottom-right): Generalization & orthogonal GS interventions
    ax_ev = axes[1, 1]
    ev_items: list[tuple[str, float, float, str, str]] = []
    j_evals = eval_summary.get("jump_6b_050_evals", {})
    c_evals = eval_summary.get("ctrl_baselines", {})
    if "1v1_ripple" in j_evals and "1v1_ripple" in c_evals:
        r_c, r_j = c_evals["1v1_ripple"], j_evals["1v1_ripple"]
        ev_items.append(("ctrl vs\n1v1:Ripple", 100.0 * r_c["winrate"], 100.0 * r_c["se"], "#57606a", f"OP {r_c['open_play_gd_per_game']:+.1f}/g"))
        ev_items.append(("jump_6b_050\nvs 1v1:Ripple", 100.0 * r_j["winrate"], 100.0 * r_j["se"], "#1f77b4", f"OP {r_j['open_play_gd_per_game']:+.1f}/g"))
    if "2v2_chronos" in j_evals and "2v2_chronos" in c_evals:
        r_c, r_j = c_evals["2v2_chronos"], j_evals["2v2_chronos"]
        ev_items.append(("ctrl vs\n2v2:Chronos", 100.0 * r_c["winrate"], 100.0 * r_c["se"], "#57606a", f"OP {r_c['open_play_gd_per_game']:+.1f}/g"))
        ev_items.append(("jump_6b_050\nvs 2v2:Chronos", 100.0 * r_j["winrate"], 100.0 * r_j["se"], "#1f77b4", f"OP {r_j['open_play_gd_per_game']:+.1f}/g"))
    if "2v2_h2h_vs_ctrl" in j_evals:
        r_h = j_evals["2v2_h2h_vs_ctrl"]
        ev_items.append(("jump_6b_050\n2v2 H2H (30g)", 100.0 * r_h["winrate"], 100.0 * r_h["se"], "#2ca02c", f"OP {r_h['open_goals_a']}-{r_h['open_goals_b']}"))
    for gname, gres in eval_summary.get("gs_1v1_chronos", {}).items():
        ev_items.append((f"{gname}\nvs 1v1:Chronos", 100.0 * gres["winrate"], 100.0 * gres["se"], "#ff7f0e", f"OP {gres['open_play_gd_per_game']:+.1f}/g\nslowR={gres['slow_roller_goals_conceded']}"))

    if ev_items:
        ex = np.arange(len(ev_items))
        ewrs = [it[1] for it in ev_items]
        eses = [it[2] for it in ev_items]
        ecols = [it[3] for it in ev_items]
        ebars = ax_ev.bar(ex, ewrs, yerr=eses, capsize=3.5, color=ecols, edgecolor="#1f2328", lw=0.6, zorder=3)
        ax_ev.axhline(50.0, color="#d62728", ls="--", lw=0.9, alpha=0.7, label="50% parity")
        for b, wr_v, se_v, it in zip(ebars, ewrs, eses, ev_items):
            ax_ev.text(
                b.get_x() + b.get_width() / 2.0,
                wr_v + se_v + 1.5,
                f"{wr_v:.1f}%\n{it[4]}",
                ha="center",
                va="bottom",
                fontsize=7.1,
            )
        ax_ev.set_xticks(ex)
        ax_ev.set_xticklabels([it[0] for it in ev_items], rotation=22, ha="right", fontsize=7.6)
        ax_ev.set_ylim(0.0, max(max(ewrs) + 22.0, 65.0))
        ax_ev.set_ylabel("Winrate (%) ± 1 SE")
        ax_ev.set_title("Generalization (jump_6b_050: Ripple & 2v2) + Orthogonal GS Steps (+4.075)")
        ax_ev.legend(loc="upper right", fontsize=8.0)
        ax_ev.grid(True, axis="y")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def run_gram_schmidt_pipeline(
    repo_root: str | Path = ".",
    output_dir: str | Path = "interp/outputs",
    *,
    external_seed_pairs: int = 8,
    h2h_seed_pairs: int = 15,
    regulation_seconds: float = 180.0,
    ripple_workers: int = 4,
) -> dict[str, Any]:
    """Run Modified Gram-Schmidt decomposition, 48-ckpt projections, Ridge traits, and evals."""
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
    print(
        f"[gram_schmidt] Built MGS basis (K={len(names)}, max_ortho_err={gs_res.max_ortho_error:.2e}) "
        f"in {time.perf_counter() - t_start:.1f}s",
        flush=True,
    )

    rl_idx = [i for i, r in enumerate(records) if r.category in RL_LINEAGE_CATEGORIES]
    rl_recs = [records[i] for i in rl_idx]
    gs_coords = project_checkpoints_onto_basis(param_mat[rl_idx], rl_recs, gs_res, origin_name="gen5_sl_d90_0m")
    trait_summary = fit_gs_trait_regression(gs_coords, gs_res, rl_recs)

    idx_by_name = {r.name: i for i, r in enumerate(records)}
    ctrl_rec = records[idx_by_name["t2_27_ctrl"]]
    th_ctrl = np.asarray(param_mat[idx_by_name["t2_27_ctrl"]], dtype=np.float64)

    # Ensure jump_6b_050 bundle exists under interp/outputs/extrap_ckpts/jump_6b_050
    jump_bundle_dir = out_dir / "extrap_ckpts" / "jump_6b_050"
    if not (jump_bundle_dir / "meta.json").is_file():
        pca_rl = compute_weight_pca(
            param_mat[rl_idx], [r.name for r in rl_recs], key_slices, ref_name="t2_27_ctrl", normalized=False, n_components=12
        )
        traits_pca = fit_trait_directions(pca_rl, records, k_components=6)
        wvars = build_weight_variant_vectors(param_mat, records, pca_rl, traits_pca)
        apply_actor_vector_to_model(
            ctrl_rec.path, wvars["jump_6b_050"][2], key_slices, save_dir=jump_bundle_dir, run_name="jump_6b_050"
        )

    # Construct 3 isolated orthogonal-axis interventions from t2_27_ctrl (+4.075 L2)
    axis_idx = {nm: i for i, nm in enumerate(gs_res.names)}
    gs_step_specs = (
        ("gs_highair", "exp_highair_boost_17B"),
        ("gs_speedflip", "exp_speedflip_16B"),
        ("gs_inoc_contrast", "inoc_vs_ctrl_17B"),
    )
    gs_models: dict[str, tuple[Path, Any]] = {}
    for vname, axis_name in gs_step_specs:
        e_vec = gs_res.basis[axis_idx[axis_name]]
        th_new = th_ctrl + GS_STEP_MAGNITUDE * e_vec
        bdir = gs_ckpt_dir / vname
        mdl = apply_actor_vector_to_model(
            ctrl_rec.path, th_new, key_slices, save_dir=bdir, run_name=vname
        )
        gs_models[vname] = (bdir, mdl)

    del param_mat
    gc.collect()

    model_ctrl, _, _ = load_checkpoint_bundle(ctrl_rec.path, device="cpu", load_train_state=False)
    model_ctrl.eval()
    model_jump, _, _ = load_checkpoint_bundle(jump_bundle_dir, device="cpu", load_train_state=False)
    model_jump.eval()

    ctx = BatchedEvalContext(device="cpu", sim_threads=4, repo_root=root)

    # 1. Generalization checks: jump_6b_050 vs t2_27_ctrl on 1v1:ripple, 2v2:chronos, and 2v2 H2H
    ctrl_ripple = eval_vs_ripple_1v1(
        ctrl_rec.path,
        repo_root=root,
        seed_pairs=external_seed_pairs,
        regulation_seconds=regulation_seconds,
        base_seed=920000,
        max_workers=ripple_workers,
    )
    print(f"[gram_schmidt] ctrl vs 1v1:Ripple | WR={ctrl_ripple['winrate']*100:.1f}% | OP_GD={ctrl_ripple['open_play_gd_per_game']:+.2f}/g", flush=True)

    jump_ripple = eval_vs_ripple_1v1(
        jump_bundle_dir,
        repo_root=root,
        seed_pairs=external_seed_pairs,
        regulation_seconds=regulation_seconds,
        base_seed=920000,
        max_workers=ripple_workers,
    )
    print(f"[gram_schmidt] jump_6b_050 vs 1v1:Ripple | WR={jump_ripple['winrate']*100:.1f}% | OP_GD={jump_ripple['open_play_gd_per_game']:+.2f}/g", flush=True)

    ctrl_2v2_chronos = eval_vs_chronos_with_behavior(
        ctx, model_ctrl, team_size=2, seed_pairs=external_seed_pairs, regulation_seconds=regulation_seconds, base_seed=930000
    )
    print(f"[gram_schmidt] ctrl vs 2v2:Chronos | WR={ctrl_2v2_chronos['winrate']*100:.1f}% | OP_GD={ctrl_2v2_chronos['open_play_gd_per_game']:+.2f}/g", flush=True)

    jump_2v2_chronos = eval_vs_chronos_with_behavior(
        ctx, model_jump, team_size=2, seed_pairs=external_seed_pairs, regulation_seconds=regulation_seconds, base_seed=930000
    )
    print(f"[gram_schmidt] jump_6b_050 vs 2v2:Chronos | WR={jump_2v2_chronos['winrate']*100:.1f}% | OP_GD={jump_2v2_chronos['open_play_gd_per_game']:+.2f}/g", flush=True)

    jump_2v2_h2h = ctx.eval_models_h2h(
        model_a=model_jump,
        model_b=model_ctrl,
        team_size=2,
        seed_pairs=h2h_seed_pairs,
        regulation_seconds=regulation_seconds,
        base_seed=940000,
        label_b="t2_27_ctrl",
    )
    print(
        f"[gram_schmidt] jump_6b_050 vs ctrl 2v2 H2H | WR={jump_2v2_h2h['winrate']*100:.1f}% "
        f"({jump_2v2_h2h['wins']}W-{jump_2v2_h2h['draws']}D-{jump_2v2_h2h['losses']}L) | OP={jump_2v2_h2h['open_goals_a']}-{jump_2v2_h2h['open_goals_b']}",
        flush=True,
    )

    # 2. Isolated orthogonal GS interventions (+4.075) vs 1v1:Chronos
    gs_1v1_chronos: dict[str, dict[str, Any]] = {}
    for vname, (_bdir, mdl) in gs_models.items():
        res = eval_vs_chronos_with_behavior(
            ctx, mdl, team_size=1, seed_pairs=external_seed_pairs, regulation_seconds=regulation_seconds, base_seed=900000
        )
        gs_1v1_chronos[vname] = res
        print(
            f"[gram_schmidt] {vname:18s} vs 1v1:Chronos | WR={res['winrate']*100:5.1f}% "
            f"| OP_GD={res['open_play_gd_per_game']:+.2f}/g | slowR={res['slow_roller_goals_conceded']}",
            flush=True,
        )

    eval_summary = {
        "ctrl_baselines": {"1v1_ripple": ctrl_ripple, "2v2_chronos": ctrl_2v2_chronos},
        "jump_6b_050_evals": {
            "1v1_ripple": jump_ripple,
            "2v2_chronos": jump_2v2_chronos,
            "2v2_h2h_vs_ctrl": jump_2v2_h2h,
        },
        "gs_1v1_chronos": gs_1v1_chronos,
    }

    plot_path = plot_gram_schmidt_analysis(
        gs_res,
        gs_coords,
        rl_recs,
        trait_summary,
        eval_summary,
        out_dir / "07_gram_schmidt_orthogonal_basis.png",
    )

    findings = {
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "step_magnitude_l2": GS_STEP_MAGNITUDE,
        "max_ortho_error": gs_res.max_ortho_error,
        "axes": [
            {
                "index": i + 1,
                "name": gs_res.names[i],
                "parent": gs_res.parent_names[i],
                "child": gs_res.child_names[i],
                "raw_norm": round(float(gs_res.raw_norms[i]), 6),
                "perp_norm": round(float(gs_res.perp_norms[i]), 6),
                "retained_frac": round(float(gs_res.retained_frac[i]), 6),
            }
            for i in range(len(gs_res.names))
        ],
        "rl_lineage_projections": {
            rl_recs[i].name: {
                "cumulative_step": int(rl_recs[i].cumulative_step),
                "elo_1v1": rl_recs[i].elo_1v1,
                "elo_2v2": rl_recs[i].elo_2v2,
                "coords": [round(float(v), 5) for v in gs_coords[i]],
            }
            for i in range(len(rl_recs))
        },
        "gs_basis_trait_ridge": {
            tname: {
                "n_samples": f.n_samples,
                "alpha": f.alpha,
                "r2_in_sample": round(f.r2_in_sample, 6),
                "r2_loo_cv": round(f.r2_loo_cv, 6),
                "pearson_r_loo": round(f.pearson_r_loo, 6),
                "unit_weights": [round(float(w), 6) for w in f.unit_dir_pca],
            }
            for tname, f in trait_summary.fits.items()
        },
        "evaluations": eval_summary,
        "outputs": {
            "plot": str(plot_path),
            "gs_ckpts_dir": str(gs_ckpt_dir),
        },
    }
    json_path = out_dir / "gram_schmidt_findings.json"
    json_path.write_text(json.dumps(findings, indent=2) + "\n", encoding="utf-8")
    findings["outputs"]["json"] = str(json_path)
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Modified Gram-Schmidt decomposition and evals.")
    parser.add_argument("--repo-root", default=".", help="Repository root")
    parser.add_argument("--output-dir", default="interp/outputs", help="Output directory")
    parser.add_argument("--external-seed-pairs", type=int, default=8, help="Paired seeds vs Ripple/Chronos")
    parser.add_argument("--h2h-seed-pairs", type=int, default=15, help="Paired seeds for 2v2 H2H")
    parser.add_argument("--regulation-seconds", type=float, default=180.0, help="Match length (s)")
    parser.add_argument("--ripple-workers", type=int, default=4, help="Worker processes for Ripple 1v1")
    args = parser.parse_args()

    res = run_gram_schmidt_pipeline(
        repo_root=args.repo_root,
        output_dir=args.output_dir,
        external_seed_pairs=args.external_seed_pairs,
        h2h_seed_pairs=args.h2h_seed_pairs,
        regulation_seconds=args.regulation_seconds,
        ripple_workers=args.ripple_workers,
    )
    print(f"[gram_schmidt] Done in {res['wall_seconds']}s | json={res['outputs']['json']}")


if __name__ == "__main__":
    main()
