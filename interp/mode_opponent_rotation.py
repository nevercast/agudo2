"""Sprint trajectory geometry (16B -> 20B) and target-oriented subspace rotation."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch

from rl.zoo.bundle import load_checkpoint_bundle, save_checkpoint_bundle

from interp.checkpoints import (
    CheckpointRecord,
    discover_checkpoints,
    extract_shared_keys,
    load_parameter_matrix,
)
from interp.conflict import cosine_similarity_matrix
from interp.manifold import WeightPCAResult, compute_weight_pca
from interp.plots import CATEGORY_STYLES, _apply_style, _place_labels_non_overlapping, _short_ckpt_label
from interp.traits import fit_single_trait

SPRINT_CHAIN_NAMES: tuple[str, ...] = (
    "t2_26_inoc",
    "t2_27_ctrl",
    "gs_inoc_contrast",
    "t2_contrast_burnin_300m",
    "gen5_18b",
    "gen5_19b",
    "gen5_20b",
)

RL_CATEGORIES: tuple[str, ...] = (
    "sl_init",
    "core_trunk",
    "t2_ctrl",
    "t2_ablation",
    "t2_inoc",
    "t2_sprint",
    "stage1_exploiter",
)

INDIVIDUAL_TARGET_SPECS: tuple[tuple[str, str], ...] = (
    ("1v1:Chronos", "1v1_chronos_wr"),
    ("1v1:Ripple", "1v1_ripple_wr"),
    ("1v1:Galactus", "1v1_galactus_wr"),
    ("2v2:Chronos", "2v2_chronos_wr"),
    ("2v2:Ripple", "2v2_ripple_wr"),
    ("2v2:Galactus", "2v2_galactus_wr"),
    ("3v3:Chronos", "3v3_chronos_wr"),
    ("3v3:Ripple", "3v3_ripple_wr"),
    ("3v3:Galactus", "3v3_galactus_wr"),
    ("1v1_Elo", "1v1_elo"),
    ("2v2_Elo", "2v2_elo"),
    ("3v3_Elo", "3v3_elo"),
    ("1v3:Nexto", "1v3_nexto_wr"),
    ("1v3:London", "1v3_london_wr"),
)


@dataclass
class TargetVectorSpec:
    """Estimated directional target vector in top-k Weight PCA subspace."""

    label: str
    method: str          # "ridge_loo_cv", "low_n_ridge", or "finite_difference"
    n_samples: int
    r2_loo_cv: float | None
    pearson_r_loo: float | None
    alpha: float | None
    unit_dir_pca: np.ndarray  # [k]


def _safe_cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def gram_schmidt_orthonormal(vectors: Sequence[np.ndarray]) -> np.ndarray:
    """Orthonormalize `[m, k]` ordered basis vectors via modified Gram-Schmidt."""
    basis: list[np.ndarray] = []
    for raw in vectors:
        v = np.asarray(raw, dtype=np.float64).copy()
        for q in basis:
            v -= float(np.dot(v, q)) * q
        norm = float(np.linalg.norm(v))
        if norm < 1e-12:
            raise ValueError("Linearly dependent vector encountered during Gram-Schmidt.")
        basis.append(v / norm)
    return np.stack(basis, axis=0)


def compute_sprint_trajectory_geometry(
    records: Sequence[CheckpointRecord],
    param_matrix: np.ndarray,
    pca_result: WeightPCAResult,
    *,
    chain_names: Sequence[str] = SPRINT_CHAIN_NAMES,
) -> dict[str, Any]:
    """Compute exact step lengths, turning angles, and PC1..3 shifts along the sprint chain."""
    rec_idx = {r.name: i for i, r in enumerate(records)}
    pca_idx = {n: i for i, n in enumerate(pca_result.names)}

    present = [nm for nm in chain_names if nm in rec_idx and nm in pca_idx]
    steps: list[dict[str, Any]] = []
    full_deltas: list[np.ndarray] = []
    pc3_deltas: list[np.ndarray] = []

    trunk_ray_full: np.ndarray | None = None
    if "t2_21d_ctrl" in rec_idx and "t2_27_inoc" in rec_idx:
        trunk_ray_full = (
            param_matrix[rec_idx["t2_27_inoc"]].astype(np.float64)
            - param_matrix[rec_idx["t2_21d_ctrl"]].astype(np.float64)
        )

    for i in range(1, len(present)):
        a_name, b_name = present[i - 1], present[i]
        da_full = (
            param_matrix[rec_idx[b_name]].astype(np.float64)
            - param_matrix[rec_idx[a_name]].astype(np.float64)
        )
        da_pc = pca_result.coords[pca_idx[b_name]] - pca_result.coords[pca_idx[a_name]]
        da_pc3 = da_pc[:3]

        full_norm = float(np.linalg.norm(da_full))
        pc3_norm = float(np.linalg.norm(da_pc3))
        turn_full = _safe_cos(da_full, full_deltas[-1]) if full_deltas else None
        turn_pc3 = _safe_cos(da_pc3, pc3_deltas[-1]) if pc3_deltas else None
        cos_trunk = _safe_cos(da_full, trunk_ray_full) if trunk_ray_full is not None else None

        full_deltas.append(da_full)
        pc3_deltas.append(da_pc3)

        steps.append(
            {
                "from": a_name,
                "to": b_name,
                "l2_full": round(full_norm, 6),
                "l2_pc3": round(pc3_norm, 6),
                "pc3_frac_of_full": round(pc3_norm / max(full_norm, 1e-12), 6),
                "delta_pc1": round(float(da_pc[0]), 6),
                "delta_pc2": round(float(da_pc[1]), 6),
                "delta_pc3": round(float(da_pc[2]), 6),
                "step_turn_cos_full": round(turn_full, 6) if turn_full is not None else None,
                "step_turn_cos_pc3": round(turn_pc3, 6) if turn_pc3 is not None else None,
                "cos_with_10B_to_17B": round(cos_trunk, 6) if cos_trunk is not None else None,
            }
        )

    # Direct 19B -> 20B diagnostic against 17.3B -> 19B and 18B -> 19B
    diagnosis: dict[str, Any] = {}
    if all(k in rec_idx for k in ("t2_contrast_burnin_300m", "gen5_18b", "gen5_19b", "gen5_20b")):
        v_173_19 = (
            param_matrix[rec_idx["gen5_19b"]].astype(np.float64)
            - param_matrix[rec_idx["t2_contrast_burnin_300m"]].astype(np.float64)
        )
        v_18_19 = (
            param_matrix[rec_idx["gen5_19b"]].astype(np.float64)
            - param_matrix[rec_idx["gen5_18b"]].astype(np.float64)
        )
        v_19_20 = (
            param_matrix[rec_idx["gen5_20b"]].astype(np.float64)
            - param_matrix[rec_idx["gen5_19b"]].astype(np.float64)
        )
        pc_173_19 = pca_result.coords[pca_idx["gen5_19b"], :3] - pca_result.coords[pca_idx["t2_contrast_burnin_300m"], :3]
        pc_18_19 = pca_result.coords[pca_idx["gen5_19b"], :3] - pca_result.coords[pca_idx["gen5_18b"], :3]
        pc_19_20 = pca_result.coords[pca_idx["gen5_20b"], :3] - pca_result.coords[pca_idx["gen5_19b"], :3]

        cos_20_vs_173_19_full = _safe_cos(v_19_20, v_173_19)
        cos_20_vs_18_19_full = _safe_cos(v_19_20, v_18_19)
        cos_20_vs_173_19_pc3 = _safe_cos(pc_19_20, pc_173_19)
        cos_20_vs_18_19_pc3 = _safe_cos(pc_19_20, pc_18_19)
        # Classify sideways rotation vs reversal vs continuation
        if cos_20_vs_173_19_pc3 < -0.25 and pc_19_20[0] < 0.0:
            verdict = "doubled_back"
        elif abs(cos_20_vs_173_19_pc3) < 0.45 or np.hypot(pc_19_20[1], pc_19_20[2]) > abs(pc_19_20[0]):
            verdict = "rotated_sideways"
        else:
            verdict = "continued_forward"

        diagnosis = {
            "cos_19b_20b_vs_17b3_19b_full": round(cos_20_vs_173_19_full, 6),
            "cos_19b_20b_vs_18b_19b_full": round(cos_20_vs_18_19_full, 6),
            "cos_19b_20b_vs_17b3_19b_pc3": round(cos_20_vs_173_19_pc3, 6),
            "cos_19b_20b_vs_18b_19b_pc3": round(cos_20_vs_18_19_pc3, 6),
            "delta_19b_20b_pc1_pc2_pc3": [round(float(x), 6) for x in pc_19_20],
            "l2_19b_20b_full": round(float(np.linalg.norm(v_19_20)), 6),
            "verdict": verdict,
        }

    # Checkpoint coords along sprint chain (+ t2_27_inoc for reference)
    coords_table: dict[str, dict[str, Any]] = {}
    for nm in list(present) + (["t2_27_inoc"] if "t2_27_inoc" in pca_idx and "t2_27_inoc" not in present else []):
        c = pca_result.coords[pca_idx[nm]]
        rec = records[rec_idx[nm]]
        coords_table[nm] = {
            "pc1": round(float(c[0]), 4),
            "pc2": round(float(c[1]), 4),
            "pc3": round(float(c[2]), 4),
            "elo_1v1": rec.elo_1v1,
            "elo_2v2": rec.elo_2v2,
            "elo_3v3": rec.elo_3v3,
        }

    return {
        "chain": present,
        "steps": steps,
        "diagnosis_19b_to_20b": diagnosis,
        "coords": coords_table,
    }


def _fit_composite_zscore_ridge(
    pca_result: WeightPCAResult,
    records: Sequence[CheckpointRecord],
    metric_keys: Sequence[str],
    label: str,
    *,
    k_components: int,
    min_samples_ridge: int = 10,
) -> TargetVectorSpec:
    """Fit Ridge in top-k PCA subspace onto z-scored composite mean of `metric_keys`."""
    rec_by_name = {r.name: r for r in records}
    pca_idx = {n: i for i, n in enumerate(pca_result.names)}

    valid_names: list[str] = []
    raw_cols: dict[str, list[float]] = {mk: [] for mk in metric_keys}
    for nm in pca_result.names:
        rec = rec_by_name.get(nm)
        if rec is None:
            continue
        if all(mk in rec.metrics and np.isfinite(rec.metrics[mk]) for mk in metric_keys):
            valid_names.append(nm)
            for mk in metric_keys:
                raw_cols[mk].append(float(rec.metrics[mk]))

    n = len(valid_names)
    if n < 3:
        raise ValueError(f"Insufficient samples (n={n}) for composite target {label!r}")

    z_cols = []
    for mk in metric_keys:
        arr = np.asarray(raw_cols[mk], dtype=np.float64)
        std = max(float(arr.std()), 1e-8)
        z_cols.append((arr - float(arr.mean())) / std)
    y = np.mean(np.stack(z_cols, axis=0), axis=0)

    k = min(int(k_components), pca_result.n_components, max(2, n - 2))
    z_mat = np.stack([pca_result.coords[pca_idx[nm], :k] for nm in valid_names], axis=0)
    fit = fit_single_trait(z_mat, y, pca_result.components[:k], label, valid_names)

    unit = np.zeros(k_components, dtype=np.float64)
    unit[:k] = fit.unit_dir_pca
    method = "ridge_loo_cv" if n >= min_samples_ridge else "low_n_ridge"
    return TargetVectorSpec(
        label=label,
        method=method,
        n_samples=n,
        r2_loo_cv=round(fit.r2_loo_cv, 6),
        pearson_r_loo=round(fit.pearson_r_loo, 6),
        alpha=fit.alpha,
        unit_dir_pca=unit,
    )


def _finite_diff_pca_target(
    pca_result: WeightPCAResult,
    pos_names: Sequence[str],
    neg_names: Sequence[str],
    label: str,
    *,
    k_components: int,
) -> TargetVectorSpec | None:
    """Compute low-N finite-difference unit vector `mean(pos) - mean(neg)` in top-k PCA."""
    pca_idx = {n: i for i, n in enumerate(pca_result.names)}
    pos_vecs = [pca_result.coords[pca_idx[nm], :k_components] for nm in pos_names if nm in pca_idx]
    neg_vecs = [pca_result.coords[pca_idx[nm], :k_components] for nm in neg_names if nm in pca_idx]
    if not pos_vecs or not neg_vecs:
        return None
    diff = np.mean(pos_vecs, axis=0) - np.mean(neg_vecs, axis=0)
    norm = float(np.linalg.norm(diff))
    if norm < 1e-12:
        return None
    return TargetVectorSpec(
        label=label,
        method="finite_difference",
        n_samples=len(pos_vecs) + len(neg_vecs),
        r2_loo_cv=None,
        pearson_r_loo=None,
        alpha=None,
        unit_dir_pca=diff / norm,
    )


def build_rotated_subspace_and_targets(
    pca_result: WeightPCAResult,
    records: Sequence[CheckpointRecord],
    *,
    k_components: int = 8,
    min_samples_ridge: int = 10,
) -> dict[str, Any]:
    """Fit individual opponent/mode targets and build Gram-Schmidt `(u_1, u_2, u_3, u_4)` basis."""
    k = min(int(k_components), pca_result.n_components)

    # 1. Individual opponent / mode / handicap targets (rigorously tagged by method & N)
    target_specs: list[TargetVectorSpec] = []
    for label, metric_key in INDIVIDUAL_TARGET_SPECS:
        rec_cnt = sum(
            1 for r in records
            if r.name in pca_result.names and metric_key in r.metrics and np.isfinite(r.metrics[metric_key])
        )
        if rec_cnt >= 5:
            target_specs.append(
                _fit_composite_zscore_ridge(
                    pca_result,
                    records,
                    (metric_key,),
                    label,
                    k_components=k,
                    min_samples_ridge=min_samples_ridge,
                )
            )

    # 1v3:Nexto low-N finite difference (20B @ 21.9% vs 17.3B/18B/19B mean 7.3%)
    fd_1v3_nexto = _finite_diff_pca_target(
        pca_result,
        pos_names=("gen5_20b",),
        neg_names=("t2_contrast_burnin_300m", "gen5_18b", "gen5_19b"),
        label="1v3:Nexto (FD)",
        k_components=k,
    )
    if fd_1v3_nexto is not None:
        target_specs.append(fd_1v3_nexto)

    # 2. Orthogonalized NeverCast Basis (u_1, u_2, u_3, u_4)
    # u_1: Shared Transitive Multi-Mode Elo ("rising tide")
    v_u1 = _fit_composite_zscore_ridge(
        pca_result,
        records,
        ("1v1_elo", "2v2_elo", "3v3_elo"),
        "u1_raw_rising_tide",
        k_components=k,
        min_samples_ridge=min_samples_ridge,
    )
    # u_2: 1v1 sharpness ⊥ u_1
    v_u2 = _fit_composite_zscore_ridge(
        pca_result,
        records,
        ("1v1_elo",),
        "u2_raw_1v1_sharpness",
        k_components=k,
        min_samples_ridge=min_samples_ridge,
    )
    # u_3: 2v2/3v3 team & opponent skill ⊥ u_1, u_2 (include 2v2/3v3 Chronos wr so u3 is not an algebraic combo of u1 & u2)
    team_keys = ("2v2_elo", "3v3_elo", "2v2_chronos_wr", "3v3_chronos_wr")
    v_u3 = _fit_composite_zscore_ridge(
        pca_result,
        records,
        team_keys,
        "u3_raw_team_skill",
        k_components=k,
        min_samples_ridge=min_samples_ridge,
    )
    # u_4: 1v3 Handicap Delta (20B vs 17.3B/18B/19B if available, else 20B vs 16B/17B) ⊥ u_1, u_2, u_3
    v_u4 = _finite_diff_pca_target(
        pca_result,
        pos_names=("gen5_20b",),
        neg_names=("t2_contrast_burnin_300m", "gen5_18b", "gen5_19b"),
        label="u4_raw_1v3_handicap_fd",
        k_components=k,
    )
    if v_u4 is None:
        v_u4 = fd_1v3_nexto
    assert v_u4 is not None

    basis = gram_schmidt_orthonormal(
        [v_u1.unit_dir_pca, v_u2.unit_dir_pca, v_u3.unit_dir_pca, v_u4.unit_dir_pca]
    )
    basis_names = [
        "u1_rising_tide",
        "u2_1v1_sharpness_orth",
        "u3_team_skill_orth",
        "u4_1v3_handicap_orth",
    ]

    # Project all PCA checkpoints onto (u_1, u_2, u_3, u_4)
    z_all = pca_result.coords[:, :k]
    proj = z_all @ basis.T  # [M, 4]

    # Pairwise cosines among individual target vectors
    t_mat = np.stack([t.unit_dir_pca for t in target_specs], axis=0)
    t_cos = cosine_similarity_matrix(t_mat)

    # Full 2.4M weight-space unit vectors for each u_i (useful for directional synthesis)
    comp_k = pca_result.components[:k]
    u_weight_dirs = basis @ comp_k
    u_weight_dirs /= np.maximum(np.linalg.norm(u_weight_dirs, axis=1, keepdims=True), 1e-12)

    return {
        "k_components": k,
        "basis_names": basis_names,
        "basis_pca": basis,
        "basis_weight": u_weight_dirs,
        "basis_sources": [
            {
                "axis": basis_names[i],
                "source_label": src.label,
                "method": src.method,
                "n_samples": src.n_samples,
                "r2_loo_cv": src.r2_loo_cv,
                "pearson_r_loo": src.pearson_r_loo,
                "keys_used": list(team_keys) if i == 2 else None,
            }
            for i, src in enumerate((v_u1, v_u2, v_u3, v_u4))
        ],
        "projections": {
            pca_result.names[i]: {
                basis_names[j]: round(float(proj[i, j]), 4) for j in range(4)
            }
            for i in range(len(pca_result.names))
        },
        "target_specs": target_specs,
        "target_cosine_matrix": t_cos,
    }


def synthesize_candidate_blends(
    records: Sequence[CheckpointRecord],
    rot_res: dict[str, Any],
    shared_keys: Sequence[str],
    key_slices: Sequence[tuple[str, slice, tuple[int, ...]]],
    out_root: str | Path = "interp/outputs/candidates",
    *,
    alpha_u3_frac: float = 0.5,
) -> list[dict[str, Any]]:
    """Synthesize candidate weight-space soups and orthogonal u_3-repaired checkpoints on disk."""
    by_name = {r.name: r for r in records}
    out_base = Path(out_root).resolve()
    out_base.mkdir(parents=True, exist_ok=True)
    synthesized: list[dict[str, Any]] = []

    def _save_multi_soup(weights: dict[str, float], out_name: str) -> None:
        if any(nm not in by_name for nm in weights):
            return
        names_list = list(weights.keys())
        base_mdl, base_meta, _ = load_checkpoint_bundle(by_name[names_list[0]].path, device="cpu")
        loaded_sds = [base_mdl.state_dict()]
        for nm in names_list[1:]:
            mdl_i, _, _ = load_checkpoint_bundle(by_name[nm].path, device="cpu")
            loaded_sds.append(mdl_i.state_dict())
        blended = {}
        for k, v0 in loaded_sds[0].items():
            if v0.is_floating_point() and all(
                k in sd and sd[k].shape == v0.shape for sd in loaded_sds[1:]
            ):
                acc = weights[names_list[0]] * v0.float()
                for nm, sd in zip(names_list[1:], loaded_sds[1:]):
                    acc = acc + weights[nm] * sd[k].float()
                blended[k] = acc.to(dtype=v0.dtype)
            else:
                blended[k] = v0
        base_mdl.load_state_dict(blended)
        dst = out_base / out_name
        meta = save_checkpoint_bundle(
            dst,
            base_mdl,
            step=base_meta.step,
            iteration=base_meta.iteration,
            run_name=out_name,
            parent_policy_hash=base_meta.policy_hash,
        )
        synthesized.append(
            {
                "name": out_name,
                "path": str(dst),
                "kind": "weight_soup",
                "components": dict(weights),
                "policy_hash": meta.policy_hash,
            }
        )

    _save_multi_soup({"gen5_19b": 0.5, "gen5_20b": 0.5}, "soup_19b_20b_50")
    _save_multi_soup({"gen5_18b": 0.5, "gen5_19b": 0.5}, "soup_18b_19b_50")
    _save_multi_soup(
        {"gen5_18b": 1.0 / 3.0, "gen5_19b": 1.0 / 3.0, "gen5_20b": 1.0 / 3.0},
        "soup_18b_19b_20b",
    )

    # Orthogonal repair: 19B + alpha * u_3 (team skill perp u_1, u_2)
    if "gen5_19b" in by_name and "gen5_20b" in by_name:
        mdl_19, meta_19, _ = load_checkpoint_bundle(by_name["gen5_19b"].path, device="cpu")
        mdl_20, _m20, _ = load_checkpoint_bundle(by_name["gen5_20b"].path, device="cpu")
        sd_19 = mdl_19.state_dict()
        sd_20 = mdl_20.state_dict()

        # Calibrate perturbation norm to observed 19B -> 20B actor displacement
        step_sq = sum(
            float(torch.sum((sd_20[k].float() - sd_19[k].float()) ** 2).item())
            for k in shared_keys
        )
        step_norm = float(np.sqrt(max(step_sq, 1e-12)))
        alpha = float(alpha_u3_frac) * step_norm

        u3_w = rot_res["basis_weight"][2]  # unit vector in shared actor param order
        for key, slc, shape in key_slices:
            delta_t = torch.from_numpy((alpha * u3_w[slc]).reshape(shape)).to(dtype=sd_19[key].dtype)
            sd_19[key] = sd_19[key] + delta_t
        mdl_19.load_state_dict(sd_19)
        out_name = f"gen5_19b_plus_u3_orth_{int(round(alpha_u3_frac * 100))}"
        dst = out_base / out_name
        meta = save_checkpoint_bundle(
            dst,
            mdl_19,
            step=meta_19.step,
            iteration=meta_19.iteration,
            run_name=out_name,
            parent_policy_hash=meta_19.policy_hash,
        )
        synthesized.append(
            {
                "name": out_name,
                "path": str(dst),
                "kind": "orthogonal_u3_repair",
                "base": "gen5_19b",
                "alpha_l2": round(alpha, 6),
                "alpha_frac_of_19b_20b": alpha_u3_frac,
                "policy_hash": meta.policy_hash,
            }
        )

    return synthesized


def plot_sprint_trajectory_geometry(
    pca_result: WeightPCAResult,
    records: Sequence[CheckpointRecord],
    geom: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Figure 5: Sprint trajectory (16B -> 20B) in (PC1,PC2), (PC2,PC3), and step turning angles."""
    _apply_style()
    pca_idx = {n: i for i, n in enumerate(pca_result.names)}
    rec_by_name = {r.name: r for r in records}

    # Focus view on Tier-2/Sprint from 14B onward so 16B->20B steps are crystal clear
    bg_names = [
        r.name for r in records
        if r.name in pca_idx and r.category in ("t2_ctrl", "t2_ablation", "t2_inoc", "t2_sprint")
    ]
    chain = geom["chain"]
    chain_plus = list(chain) + (["t2_27_inoc"] if "t2_27_inoc" in pca_idx else [])

    fig = plt.figure(figsize=(17.5, 6.8), dpi=220, constrained_layout=True)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.15, 1.0], figure=fig)

    for panel_idx, (c_x, c_y, xl, yl) in enumerate(
        [
            (0, 1, f"PC1 ({pca_result.explained_variance_ratio[0]*100:.1f}%)", f"PC2 ({pca_result.explained_variance_ratio[1]*100:.1f}%)"),
            (1, 2, f"PC2 ({pca_result.explained_variance_ratio[1]*100:.1f}%)", f"PC3 ({pca_result.explained_variance_ratio[2]*100:.1f}%)"),
        ]
    ):
        ax = fig.add_subplot(gs[0, panel_idx])
        bx = [float(pca_result.coords[pca_idx[n], c_x]) for n in bg_names if n not in chain_plus]
        by = [float(pca_result.coords[pca_idx[n], c_y]) for n in bg_names if n not in chain_plus]
        ax.scatter(bx, by, c="#cfd8dc", s=42, edgecolors="#90a4ae", linewidths=0.5, label="Earlier Tier-2", zorder=2)

        # Draw directed arrows along sprint chain
        for i in range(1, len(chain)):
            p0 = pca_result.coords[pca_idx[chain[i - 1]]]
            p1 = pca_result.coords[pca_idx[chain[i]]]
            ax.annotate(
                "",
                xy=(float(p1[c_x]), float(p1[c_y])),
                xytext=(float(p0[c_x]), float(p0[c_y])),
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color="#0072b2", lw=1.8, shrinkA=5, shrinkB=5),
                zorder=4,
            )

        # Also show t2_26_inoc -> t2_27_inoc side branch
        if "t2_26_inoc" in pca_idx and "t2_27_inoc" in pca_idx:
            p0 = pca_result.coords[pca_idx["t2_26_inoc"]]
            p1 = pca_result.coords[pca_idx["t2_27_inoc"]]
            ax.annotate(
                "",
                xy=(float(p1[c_x]), float(p1[c_y])),
                xytext=(float(p0[c_x]), float(p0[c_y])),
                arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.2", color="#7b3294", lw=1.3, ls="--", shrinkA=5, shrinkB=5),
                zorder=3,
            )

        cx_pts = [float(pca_result.coords[pca_idx[n], c_x]) for n in chain_plus]
        cy_pts = [float(pca_result.coords[pca_idx[n], c_y]) for n in chain_plus]
        for n in chain_plus:
            pt = pca_result.coords[pca_idx[n]]
            cat = rec_by_name[n].category
            col, mk, _ = CATEGORY_STYLES.get(cat, ("#0072b2", "o", cat))
            ax.scatter(float(pt[c_x]), float(pt[c_y]), c=col, marker=mk, s=105, edgecolors="#1f2328", linewidths=0.8, zorder=5)

        xr = max(max(cx_pts) - min(cx_pts), 1.0)
        yr = max(max(cy_pts) - min(cy_pts), 1.0)
        ax.set_xlim(min(cx_pts) - 0.30 * xr, max(cx_pts) + 0.30 * xr)
        ax.set_ylim(min(cy_pts) - 0.30 * yr, max(cy_pts) + 0.30 * yr)
        lbls = [_short_ckpt_label(n).replace("contrast_burnin_300m", "17.3B_burnin") for n in chain_plus]
        _place_labels_non_overlapping(ax, cx_pts, cy_pts, lbls, fontsize=7.6, fontweight="bold")

        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(True)
        if panel_idx == 0:
            ax.set_title("Sprint Trajectory in Weight (PC1, PC2)")
            ax.legend(loc="lower right", fontsize=8.0)
        else:
            diag = geom.get("diagnosis_19b_to_20b", {})
            verdict = diag.get("verdict", "")
            c_turn = diag.get("cos_19b_20b_vs_17b3_19b_pc3", 0.0)
            ax.set_title(f"Sprint Trajectory in (PC2, PC3)\n19B->20B vs 17.3B->19B PC3 cos={c_turn:+.3f} ({verdict})")

    # Panel C: Step lengths & step-to-step cosine turning angles
    ax_bar = fig.add_subplot(gs[0, 2])
    steps = geom["steps"]
    s_lbls = [
        f"{_short_ckpt_label(s['from']).replace('contrast_burnin_300m','17.3B')}\n-> {_short_ckpt_label(s['to']).replace('contrast_burnin_300m','17.3B')}"
        for s in steps
    ]
    l2_vals = [s["l2_full"] for s in steps]
    cos_vals = [s["step_turn_cos_full"] if s["step_turn_cos_full"] is not None else 0.0 for s in steps]
    y_pos = np.arange(len(steps))

    ax_bar.barh(y_pos + 0.18, l2_vals, height=0.34, color="#1f77b4", edgecolor="#1f2328", lw=0.5, label="Step L2 norm (full 2.4M)")
    ax_top = ax_bar.twiny()
    ax_top.barh(y_pos - 0.18, cos_vals, height=0.34, color="#ff7f0e", edgecolor="#1f2328", lw=0.5, label="Turn cos(Δ_t, Δ_{t-1})")
    ax_top.axvline(0.0, color="#24292f", lw=0.8, ls=":")
    ax_top.set_xlim(-0.5, 0.75)
    ax_top.set_xlabel("Step-to-Step Turning Cosine (full 2.4M)", color="#b35900", fontsize=9.0)

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(s_lbls, fontsize=7.6)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Full Weight-Space Step Norm ||Δ_t||_2", color="#1f77b4", fontsize=9.0)
    ax_bar.set_title("Sprint Step Magnitudes & Turning Angles")
    ax_bar.grid(True, axis="x")

    for i, (lv, cv) in enumerate(zip(l2_vals, cos_vals)):
        ax_bar.text(lv + 0.15, i + 0.18, f"{lv:.2f}", va="center", fontsize=7.0, color="#1f77b4")
        if steps[i]["step_turn_cos_full"] is not None:
            ax_top.text(cv + (0.02 if cv >= 0 else -0.02), i - 0.18, f"{cv:+.3f}", va="center", ha="left" if cv >= 0 else "right", fontsize=7.0, color="#b35900")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_rotated_subspace_and_targets(
    rot_res: dict[str, Any],
    records: Sequence[CheckpointRecord],
    out_path: str | Path,
) -> Path:
    """Figure 6: Opponent/mode target cosine heatmap + rotated (u1,u2) and (u3,u4) projections."""
    _apply_style()
    specs: list[TargetVectorSpec] = rot_res["target_specs"]
    t_cos = rot_res["target_cosine_matrix"]
    t_cnt = len(specs)

    fig = plt.figure(figsize=(18.5, 7.6), dpi=220, constrained_layout=True)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.35, 1.0, 1.0], figure=fig)

    # Panel A: Target-vector cosine matrix
    ax_hm = fig.add_subplot(gs[0, 0])
    im = ax_hm.imshow(t_cos, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    y_lbls = []
    for sp in specs:
        if sp.method == "finite_difference":
            y_lbls.append(f"{sp.label} [FD n={sp.n_samples}]")
        else:
            tag = "R²" if sp.method == "ridge_loo_cv" else "lowN R²"
            y_lbls.append(f"{sp.label} (n={sp.n_samples}, {tag}={sp.r2_loo_cv:.2f})")

    ax_hm.set_xticks(range(t_cnt))
    ax_hm.set_yticks(range(t_cnt))
    ax_hm.set_xticklabels([sp.label for sp in specs], rotation=45, ha="right", fontsize=7.6)
    ax_hm.set_yticklabels(y_lbls, fontsize=7.6)
    for i, sp in enumerate(specs):
        if sp.method == "ridge_loo_cv" and (sp.r2_loo_cv or 0.0) >= 0.35:
            ax_hm.get_yticklabels()[i].set_fontweight("bold")
        elif sp.method != "ridge_loo_cv":
            ax_hm.get_yticklabels()[i].set_color("#8c564b")

    for i in range(t_cnt):
        for j in range(t_cnt):
            val = float(t_cos[i, j])
            ax_hm.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=6.5, color="white" if abs(val) > 0.55 else "#1f2328")

    cbar = fig.colorbar(im, ax=ax_hm, shrink=0.82, pad=0.02)
    cbar.set_label("Subspace Target Cosine", fontsize=9.0)
    ax_hm.set_title(f"Individual Opponent/Mode Target Cosines (k={rot_res['k_components']})\nBold: Ridge N>=10, R²>=0.35 | Brown: Low-N / Finite-Diff")

    # Helper for Panels B & C
    projs = rot_res["projections"]
    rec_by_name = {r.name: r for r in records}
    bnames = rot_res["basis_names"]
    sprint_highlights = set(SPRINT_CHAIN_NAMES) | {"t2_27_inoc", "t2_24b_exit", "t2_25_ctrl", "t2_22b_cur", "gen5_core_4b"}

    for panel_idx, (ax_x_idx, ax_y_idx, xl, yl, title) in enumerate(
        [
            (0, 1, "u1: Shared Multi-Mode Elo (Rising Tide)", "u2: 1v1 Sharpness ⊥ u1", "Rotated Frame: u1 (Rising Tide) vs u2 (1v1 ⊥ u1)"),
            (2, 3, "u3: 2v2/3v3 Team Skill ⊥ u1,u2", "u4: 1v3 Handicap Delta (FD) ⊥ u1..u3", "Orthogonal Frame: u3 (Team) vs u4 (1v3 FD)"),
        ],
        start=1,
    ):
        ax = fig.add_subplot(gs[0, panel_idx])
        bx_name, by_name = bnames[ax_x_idx], bnames[ax_y_idx]
        seen_cats: set[str] = set()
        for nm, coords in projs.items():
            rec = rec_by_name.get(nm)
            cat = rec.category if rec else "other"
            col, mk, lbl = CATEGORY_STYLES.get(cat, ("#555555", "o", cat))
            show_lbl = lbl if cat not in seen_cats else None
            seen_cats.add(cat)
            ax.scatter(coords[bx_name], coords[by_name], c=col, marker=mk, s=64 if cat != "t2_sprint" else 110, edgecolors="#1f2328", linewidths=0.65, label=show_lbl, zorder=4)

        # Draw sprint chain arrows
        present_chain = [n for n in SPRINT_CHAIN_NAMES if n in projs]
        for i in range(1, len(present_chain)):
            a, b = present_chain[i - 1], present_chain[i]
            ax.annotate(
                "",
                xy=(projs[b][bx_name], projs[b][by_name]),
                xytext=(projs[a][bx_name], projs[a][by_name]),
                arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.2", color="#0072b2", lw=1.5, shrinkA=4, shrinkB=4),
                zorder=5,
            )

        xs_all = [c[bx_name] for c in projs.values()]
        ys_all = [c[by_name] for c in projs.values()]
        xr = max(max(xs_all) - min(xs_all), 1.0)
        yr = max(max(ys_all) - min(ys_all), 1.0)
        ax.set_xlim(min(xs_all) - 0.16 * xr, max(xs_all) + 0.16 * xr)
        ax.set_ylim(min(ys_all) - 0.16 * yr, max(ys_all) + 0.16 * yr)

        lx, ly, lt = [], [], []
        for nm in projs:
            if nm in sprint_highlights:
                lx.append(projs[nm][bx_name])
                ly.append(projs[nm][by_name])
                lt.append(_short_ckpt_label(nm).replace("contrast_burnin_300m", "17.3B_burnin"))
        _place_labels_non_overlapping(ax, lx, ly, lt, fontsize=7.2)
        ax.axvline(0.0, color="#6e7781", lw=0.7, ls=":")
        ax.axhline(0.0, color="#6e7781", lw=0.7, ls=":")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title)
        ax.grid(True)
        if panel_idx == 1:
            ax.legend(loc="lower right", fontsize=7.2)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def run_mode_opponent_rotation(
    repo_root: str | Path = ".",
    output_dir: str | Path = "interp/outputs",
    *,
    k_components: int = 8,
    synthesize_blends: bool = False,
    blend_output_dir: str | Path = "interp/outputs/candidates",
) -> dict[str, Any]:
    """Run sprint trajectory geometry, target-oriented Gram-Schmidt rotation, and optional blends."""
    t0 = time.perf_counter()
    root = Path(repo_root).resolve()
    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    records = discover_checkpoints(root)
    rl_recs = [r for r in records if r.category in RL_CATEGORIES]
    shared_keys, _ = extract_shared_keys(rl_recs, prefixes=("actor_trunk.", "actor_head."))
    param_mat, key_slices = load_parameter_matrix(rl_recs, shared_keys, dtype=np.dtype(np.float32))

    pca_rl = compute_weight_pca(
        param_mat,
        [r.name for r in rl_recs],
        key_slices,
        ref_name="t2_27_ctrl",
        normalized=False,
        n_components=max(12, k_components),
    )

    geom = compute_sprint_trajectory_geometry(rl_recs, param_mat, pca_rl)
    rot = build_rotated_subspace_and_targets(pca_rl, rl_recs, k_components=k_components)

    p5 = plot_sprint_trajectory_geometry(
        pca_rl, rl_recs, geom, out_dir / "09_sprint_trajectory_geometry.png"
    )
    p6 = plot_rotated_subspace_and_targets(
        rot, rl_recs, out_dir / "10_rotated_subspace_and_targets.png"
    )

    blends: list[dict[str, Any]] = []
    if synthesize_blends:
        b_dir = Path(blend_output_dir)
        if not b_dir.is_absolute():
            b_dir = root / b_dir
        blends = synthesize_candidate_blends(
            rl_recs, rot, shared_keys, key_slices, out_root=b_dir
        )

    summary = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "n_rl_checkpoints": len(rl_recs),
        "pca_evr_top8": [round(float(x), 6) for x in pca_rl.explained_variance_ratio[:8]],
        "sprint_geometry": geom,
        "rotated_basis": {
            "k_components": rot["k_components"],
            "basis_sources": rot["basis_sources"],
            "orthogonality_max_err": float(
                np.max(np.abs(rot["basis_pca"] @ rot["basis_pca"].T - np.eye(4)))
            ),
            "target_vectors": [
                {
                    "label": sp.label,
                    "method": sp.method,
                    "n_samples": sp.n_samples,
                    "r2_loo_cv": sp.r2_loo_cv,
                    "pearson_r_loo": sp.pearson_r_loo,
                    "alpha": sp.alpha,
                }
                for sp in rot["target_specs"]
            ],
            "target_cosine_matrix": [
                [round(float(x), 6) for x in row] for row in rot["target_cosine_matrix"]
            ],
            "projections": rot["projections"],
        },
        "synthesized_blends": blends,
        "outputs": {
            "plots": [str(p5), str(p6)],
        },
    }

    json_path = out_dir / "mode_opponent_rotation.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["outputs"]["json"] = str(json_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze 16B->20B sprint trajectory and target-oriented mode/opponent rotation."
    )
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output-dir", default="interp/outputs")
    parser.add_argument("--k-components", type=int, default=8)
    parser.add_argument(
        "--synthesize-blends",
        action="store_true",
        help="Synthesize candidate weight soups and u3-repaired checkpoints under interp/outputs/candidates/",
    )
    parser.add_argument("--blend-output-dir", default="interp/outputs/candidates")
    args = parser.parse_args()

    res = run_mode_opponent_rotation(
        repo_root=args.repo_root,
        output_dir=args.output_dir,
        k_components=args.k_components,
        synthesize_blends=args.synthesize_blends,
        blend_output_dir=args.blend_output_dir,
    )
    diag = res["sprint_geometry"].get("diagnosis_19b_to_20b", {})
    print(
        f"Done in {res['wall_seconds']}s | rl_ckpts={res['n_rl_checkpoints']} | "
        f"19B->20B verdict={diag.get('verdict')} (pc3_cos={diag.get('cos_19b_20b_vs_17b3_19b_pc3')})"
    )


if __name__ == "__main__":
    main()
