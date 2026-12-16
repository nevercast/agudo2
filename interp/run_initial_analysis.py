"""End-to-end prospective interpretability runner for agudo2 EntityTx checkpoints."""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from interp.checkpoints import (
    CheckpointRecord,
    discover_checkpoints,
    extract_shared_keys,
    load_parameter_matrix,
)
from interp.conflict import build_task_vectors, compute_conflict_analysis
from interp.manifold import (
    compute_functional_manifold,
    compute_weight_pca,
    sample_probe_states,
)
from interp.plots import (
    plot_lineage_trajectory_pca,
    plot_task_vector_conflicts,
    plot_trait_directions_and_metrics,
    plot_weight_vs_functional_pca,
)
from interp.traits import fit_trait_directions

RL_LINEAGE_CATEGORIES: tuple[str, ...] = (
    "sl_init",
    "core_trunk",
    "t2_ctrl",
    "t2_ablation",
    "t2_inoc",
    "t2_sprint",
    "stage1_exploiter",
)
TIER2_CATEGORIES: tuple[str, ...] = (
    "t2_ctrl",
    "t2_ablation",
    "t2_inoc",
    "stage1_exploiter",
)


def _round_list(arr: np.ndarray, ndigits: int = 6) -> list[float]:
    return [round(float(x), ndigits) for x in arr]


def run_initial_analysis(
    repo_root: str | Path = ".",
    output_dir: str | Path = "interp/outputs",
    *,
    n_1v1_probes: int = 256,
    n_2v2_probes: int = 256,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run full weight-space PCA, functional manifold, conflict, and trait mapping pipeline."""
    t_start = time.perf_counter()
    root = Path(repo_root).resolve()
    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    records = discover_checkpoints(root)
    shared_keys, key_shapes = extract_shared_keys(
        records, prefixes=("actor_trunk.", "actor_head.")
    )
    param_mat, key_slices = load_parameter_matrix(
        records, shared_keys, dtype=np.dtype(np.float32)
    )
    print(f"[interp] Discovered {len(records)} bundles; loaded {param_mat.shape} in {time.perf_counter()-t_start:.1f}s", flush=True)

    rl_idx = [i for i, r in enumerate(records) if r.category in RL_LINEAGE_CATEGORIES]
    rl_recs = [records[i] for i in rl_idx]
    t2_idx = [i for i, r in enumerate(records) if r.category in TIER2_CATEGORIES]
    t2_recs = [records[i] for i in t2_idx]

    # 1. Weight-Space Trajectory PCA (Raw + Filter-Normalized)
    pca_all_raw = compute_weight_pca(
        param_mat, [r.name for r in records], key_slices, ref_name="t2_27_ctrl", normalized=False
    )
    pca_rl_raw = compute_weight_pca(
        param_mat[rl_idx], [r.name for r in rl_recs], key_slices, ref_name="t2_27_ctrl", normalized=False
    )
    pca_rl_norm = compute_weight_pca(
        param_mat[rl_idx], [r.name for r in rl_recs], key_slices, ref_name="t2_27_ctrl", normalized=True
    )
    pca_t2_raw = compute_weight_pca(
        param_mat[t2_idx], [r.name for r in t2_recs], key_slices, ref_name="t2_27_ctrl", normalized=False
    )
    pca_t2_norm = compute_weight_pca(
        param_mat[t2_idx], [r.name for r in t2_recs], key_slices, ref_name="t2_27_ctrl", normalized=True
    )
    print(f"[interp] Weight PCAs complete at {time.perf_counter()-t_start:.1f}s", flush=True)

    # 2. Task-Vector Conflict & Component Breakdown
    task_vectors, trunk_rays = build_task_vectors(
        records, param_mat, include_categories=TIER2_CATEGORIES
    )
    trunk_ray_name = "trunk_10B_to_17B"
    conflict_res = compute_conflict_analysis(
        task_vectors,
        key_slices,
        records=records,
        trunk_ray=trunk_rays.get(trunk_ray_name),
        trunk_ray_name=trunk_ray_name,
    )
    print(f"[interp] Conflict analysis ({len(task_vectors)} task vectors) at {time.perf_counter()-t_start:.1f}s", flush=True)

    # Free parameter matrix before CPU model evaluation
    del param_mat
    gc.collect()

    # 3. Trait Mapping in top-6 Weight PCA subspace (RL lineage + Tier-2 subset)
    traits_rl = fit_trait_directions(pca_rl_raw, records, k_components=6)
    traits_t2 = fit_trait_directions(pca_t2_raw, records, k_components=6)

    # 4. Functional Policy Manifold on 512 real RocketSim states (1v1 + 2v2)
    by_name: dict[str, CheckpointRecord] = {r.name: r for r in records}
    probe_sources = [
        by_name[nm].path for nm in ("t2_27_ctrl", "t2_26_inoc") if nm in by_name
    ]
    if not probe_sources:
        probe_sources = [rl_recs[-1].path]
    probes = sample_probe_states(
        probe_sources,
        n_1v1=n_1v1_probes,
        n_2v2=n_2v2_probes,
        seed=seed,
        repo_root=root,
    )
    print(f"[interp] Sampled {probes.entities.shape[0]} RocketSim probe states at {time.perf_counter()-t_start:.1f}s", flush=True)
    func_res = compute_functional_manifold(
        rl_recs, probes, device="cpu", batch_size=512, n_components=10
    )
    print(f"[interp] Functional manifold ({len(rl_recs)} ckpts) complete at {time.perf_counter()-t_start:.1f}s", flush=True)

    # 5. Plots
    p1 = plot_lineage_trajectory_pca(
        pca_rl_raw, pca_rl_norm, rl_recs, out_dir / "01_lineage_trajectory_pca.png"
    )
    p2 = plot_weight_vs_functional_pca(
        pca_rl_raw, func_res, rl_recs, out_dir / "02_weight_vs_functional_pca.png"
    )
    p3 = plot_task_vector_conflicts(
        conflict_res, out_dir / "03_task_vector_conflict_matrix.png"
    )
    p4 = plot_trait_directions_and_metrics(
        traits_rl, rl_recs, out_dir / "04_trait_directions_and_metrics.png"
    )
    print(f"[interp] Plots saved at {time.perf_counter()-t_start:.1f}s", flush=True)

    # 6. Structured JSON summary with exact numbers
    i27_rl = func_res.names.index("t2_27_ctrl") if "t2_27_ctrl" in func_res.names else len(func_res.names) - 1
    jsd_to_27_ctrl = [
        {
            "name": func_res.names[j],
            "jsd_bits": round(float(func_res.jsd_matrix[i27_rl, j]), 6),
            "sym_kl_nats": round(float(func_res.sym_kl_matrix[i27_rl, j]), 6),
            "top1_agreement": round(float(func_res.top1_agreement[i27_rl, j]), 6),
        }
        for j in range(len(func_res.names))
    ]
    jsd_to_27_ctrl.sort(key=lambda item: item["jsd_bits"])

    # Component-wise summary stats for task vectors (mean/min/max off-diagonal cosine)
    comp_stats: dict[str, dict[str, float]] = {}
    for cname, cmat in conflict_res.component_cosines.items():
        if cmat.shape[0] > 1:
            off = cmat[~np.eye(cmat.shape[0], dtype=bool)]
            comp_stats[cname] = {
                "mean_off_diag": round(float(off.mean()), 6),
                "min_off_diag": round(float(off.min()), 6),
                "max_off_diag": round(float(off.max()), 6),
                "frac_negative": round(float(np.mean(off < 0.0)), 6),
            }

    # Notable pairwise cosines for specific Tier-2 branches
    tv_idx_by_child = {tv.child_name: idx for idx, tv in enumerate(task_vectors)}
    branch_pairs_of_interest = [
        ("t2_27_inoc", "t2_26_inoc"),
        ("t2_27_inoc", "t2_27_ctrl"),
        ("t2_26_inoc", "t2_26_ctrl"),
        ("t2_25_inoc", "t2_25_ctrl"),
        ("t2_24b_exit", "t2_24b_ctrl"),
        ("t2_24a_ppg", "t2_24a_ctrl"),
        ("t2_23d_zpd", "t2_23d_ctrl"),
        ("t2_22b_cur", "t2_22b_ctrl"),
        ("t2_21a_mmd_001", "t2_21a_mmd_003"),
        ("t2_26_exp_speedflip_m123", "t2_26_exp_highair_boost_m123"),
        ("t2_27_exp_highair_boost_m123", "t2_27_exp_delayed_ko_dunk_m123"),
    ]
    notable_branch_cosines: list[dict[str, Any]] = []
    for a, b in branch_pairs_of_interest:
        if a in tv_idx_by_child and b in tv_idx_by_child:
            ia, ib = tv_idx_by_child[a], tv_idx_by_child[b]
            notable_branch_cosines.append(
                {
                    "a": a,
                    "b": b,
                    "cosine": round(float(conflict_res.cosine_matrix[ia, ib]), 6),
                }
            )

    cat_counts: dict[str, int] = {}
    for r in records:
        cat_counts[r.category] = cat_counts.get(r.category, 0) + 1

    findings: dict[str, Any] = {
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "checkpoints": {
            "total_discovered": len(records),
            "rl_lineage_count": len(rl_recs),
            "tier2_count": len(t2_recs),
            "categories": cat_counts,
            "shared_actor_keys": len(shared_keys),
            "shared_actor_params": int(sum(int(np.prod(s)) for s in key_shapes.values())),
        },
        "weight_pca": {
            "all_65_raw_evr_top6": _round_list(pca_all_raw.explained_variance_ratio[:6]),
            "rl_48_raw_evr_top6": _round_list(pca_rl_raw.explained_variance_ratio[:6]),
            "rl_48_norm_evr_top6": _round_list(pca_rl_norm.explained_variance_ratio[:6]),
            "tier2_raw_evr_top6": _round_list(pca_t2_raw.explained_variance_ratio[:6]),
            "tier2_norm_evr_top6": _round_list(pca_t2_norm.explained_variance_ratio[:6]),
            "rl_48_raw_coords_pc1_pc2": {
                pca_rl_raw.names[i]: {
                    "pc1": round(float(pca_rl_raw.coords[i, 0]), 4),
                    "pc2": round(float(pca_rl_raw.coords[i, 1]), 4),
                    "dist_to_t2_27_ctrl": round(float(pca_rl_raw.dist_to_ref[i]), 4),
                    "off_manifold_frac_k12": round(float(pca_rl_raw.off_manifold_frac[i]), 4),
                    "elo_1v1": by_name[pca_rl_raw.names[i]].elo_1v1,
                }
                for i in range(len(pca_rl_raw.names))
            },
        },
        "functional_manifold": {
            "n_probe_states": func_res.n_states,
            "n_1v1": int(sum(1 for m in probes.mode_labels if m == "1v1")),
            "n_2v2": int(sum(1 for m in probes.mode_labels if m == "2v2")),
            "probe_sources": probes.sources,
            "action_pca_evr_top6": _round_list(func_res.action_pca_evr[:6]),
            "value_pca_evr_top6": _round_list(func_res.value_pca_evr[:6]),
            "distance_from_t2_27_ctrl": jsd_to_27_ctrl,
        },
        "task_vector_conflicts": {
            "num_task_vectors": len(task_vectors),
            "trunk_ray_name": trunk_ray_name,
            "num_aligned_gt_020": len(conflict_res.aligned_pairs),
            "num_conflicting_lt_0": len(conflict_res.conflicting_pairs),
            "num_orthogonal_abs_le_005": len(conflict_res.orthogonal_pairs),
            "top_aligned_pairs": [
                {"a": a, "b": b, "cosine": round(c, 6)}
                for a, b, c in conflict_res.aligned_pairs[:15]
            ],
            "top_conflicting_pairs": [
                {"a": a, "b": b, "cosine": round(c, 6)}
                for a, b, c in conflict_res.conflicting_pairs[:15]
            ],
            "notable_branch_cosines": notable_branch_cosines,
            "trunk_10B_to_17B_cosines": {
                k: round(v, 6)
                for k, v in sorted(
                    conflict_res.trunk_cosines.items(), key=lambda item: -item[1]
                )
            },
            "component_off_diag_summary": comp_stats,
        },
        "trait_mapping": {
            "rl_subspace_k6": {
                tname: {
                    "n_samples": f.n_samples,
                    "alpha": f.alpha,
                    "r2_in_sample": round(f.r2_in_sample, 6),
                    "r2_loo_cv": round(f.r2_loo_cv, 6),
                    "pearson_r_loo": round(f.pearson_r_loo, 6),
                }
                for tname, f in traits_rl.fits.items()
            },
            "tier2_subspace_k6": {
                tname: {
                    "n_samples": f.n_samples,
                    "alpha": f.alpha,
                    "r2_in_sample": round(f.r2_in_sample, 6),
                    "r2_loo_cv": round(f.r2_loo_cv, 6),
                    "pearson_r_loo": round(f.pearson_r_loo, 6),
                }
                for tname, f in traits_t2.fits.items()
            },
            "rl_trait_names": traits_rl.trait_names,
            "rl_trait_cosine_matrix": [
                _round_list(row) for row in traits_rl.cosine_matrix
            ],
            "rl_raw_metric_corr_matrix": [
                [None if np.isnan(x) else round(float(x), 6) for x in row]
                for row in traits_rl.metric_corr_matrix
            ],
        },
        "outputs": {
            "plots": [str(p1), str(p2), str(p3), str(p4)],
        },
    }

    json_path = out_dir / "initial_findings.json"
    json_path.write_text(json.dumps(findings, indent=2) + "\n", encoding="utf-8")
    findings["outputs"]["json"] = str(json_path)
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description="Run initial agudo2 interpretability analysis.")
    parser.add_argument("--repo-root", default=".", help="Repository root path")
    parser.add_argument("--output-dir", default="interp/outputs", help="Output directory")
    parser.add_argument("--n-1v1", type=int, default=256, help="1v1 RocketSim probe states")
    parser.add_argument("--n-2v2", type=int, default=256, help="2v2 RocketSim probe states")
    parser.add_argument("--seed", type=int, default=2026, help="RNG seed for probe sampling")
    args = parser.parse_args()

    findings = run_initial_analysis(
        repo_root=args.repo_root,
        output_dir=args.output_dir,
        n_1v1_probes=args.n_1v1,
        n_2v2_probes=args.n_2v2,
        seed=args.seed,
    )
    print(
        f"Done in {findings['wall_seconds']}s | checkpoints={findings['checkpoints']['total_discovered']} "
        f"| json={findings['outputs']['json']}"
    )


if __name__ == "__main__":
    main()
