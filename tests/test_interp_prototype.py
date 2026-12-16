"""Unit tests for the `interp` mechanistic interpretability prototype."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl.config import ModelConfig
from rl.models import ActorCriticEntityTx
from rl.zoo.bundle import load_checkpoint_bundle, save_checkpoint_bundle

from interp.checkpoints import (
    CheckpointRecord,
    extract_shared_keys,
    load_parameter_matrix,
)
from interp.conflict import (
    build_task_vectors,
    compute_conflict_analysis,
    cosine_similarity_matrix,
)
from interp.extrapolate import (
    LogitEnsemblePolicy,
    apply_actor_vector_to_model,
    build_weight_variant_vectors,
    plot_extrapolation_sweeps,
)
from interp.gram_schmidt import (
    build_ordered_task_vectors,
    fit_gs_trait_regression,
    modified_gram_schmidt,
    plot_gram_schmidt_analysis,
    project_checkpoints_onto_basis,
)
from interp.manifold import (
    FunctionalManifoldResult,
    ProbeStateSet,
    WeightPCAResult,
    compute_filter_scales,
    compute_functional_manifold,
    compute_pairwise_divergences,
    compute_weight_pca,
)
from interp.plots import (
    plot_lineage_trajectory_pca,
    plot_task_vector_conflicts,
    plot_trait_directions_and_metrics,
    plot_weight_vs_functional_pca,
)
from interp.probes import (
    BINARY_TARGETS,
    LAYER_SPECS,
    REGRESSION_TARGETS,
    ConceptProbeReport,
    ProbeScore,
    extract_arena_labels,
    extract_trunk_activations,
    fit_cv_ridge_all_targets,
    fit_cv_ridge_binary,
    fit_cv_ridge_regression,
    plot_actor_vs_critic_probes,
)
from interp.traits import fit_trait_directions
from interp.mode_opponent_rotation import (
    build_rotated_subspace_and_targets,
    compute_sprint_trajectory_geometry,
    gram_schmidt_orthonormal,
    plot_rotated_subspace_and_targets,
    plot_sprint_trajectory_geometry,
)
from interp.verify_gs_inoc import (
    compute_joint_bt_with_ledger,
    plot_gs_inoc_verification,
    pool_external_evals,
)


def _make_tiny_bundle(
    target_dir: Path,
    *,
    seed: int,
    step: int,
    run_name: str,
    ppg_aux: bool = False,
    aux_critic: bool = False,
    parent_hash: str | None = None,
) -> tuple[CheckpointRecord, str]:
    torch.manual_seed(seed)
    cfg = ModelConfig(
        entity_dim=26,
        d_model=16,
        n_heads=2,
        n_layers=2,
        ffn_dim=32,
        num_actions=90,
        action_space="discrete90",
        critic_type="hl_gauss",
        aux_critic_enabled=aux_critic,
        ppg_aux_enabled=ppg_aux,
        equivariant_x_mirror=False,
    )
    model = ActorCriticEntityTx(cfg)
    meta = save_checkpoint_bundle(
        target_dir,
        model,
        step=step,
        iteration=1,
        run_name=run_name,
        parent_policy_hash=parent_hash,
    )
    rec = CheckpointRecord(
        name=target_dir.name,
        path=target_dir,
        run_name=run_name,
        step=step,
        cumulative_step=step,
        iteration=1,
        action_schema=meta.action_schema,
        obs_schema=meta.obs_schema,
        policy_hash=meta.policy_hash,
        parent_policy_hash=parent_hash,
        parent_name=None,
        category="t2_ablation",
        model_config=dict(meta.model_config),
    )
    return rec, meta.policy_hash


def test_shared_key_extraction_handles_extra_heads(tmp_path: Path) -> None:
    r_base, h_base = _make_tiny_bundle(tmp_path / "base", seed=1, step=100, run_name="base")
    r_ppg, _ = _make_tiny_bundle(
        tmp_path / "ppg", seed=2, step=200, run_name="ppg", ppg_aux=True, parent_hash=h_base
    )
    r_aux, _ = _make_tiny_bundle(
        tmp_path / "aux", seed=3, step=300, run_name="aux", aux_critic=True, parent_hash=h_base
    )

    actor_keys, shapes = extract_shared_keys(
        [r_base, r_ppg, r_aux], prefixes=("actor_trunk.", "actor_head.")
    )
    assert len(actor_keys) > 0
    assert all(k.startswith(("actor_trunk.", "actor_head.")) for k in actor_keys)
    assert not any("actor_aux_value_head" in k for k in actor_keys)
    assert all(shapes[k] == shapes[k] for k in actor_keys)

    mat, key_slices = load_parameter_matrix([r_base, r_ppg, r_aux], actor_keys)
    assert mat.shape[0] == 3
    assert mat.shape[1] == sum(int(np.prod(shapes[k])) for k in actor_keys)
    assert sum(slc.stop - slc.start for _, slc, _ in key_slices) == mat.shape[1]


def test_weight_pca_raw_and_filter_normalized() -> None:
    rng = np.random.default_rng(7)
    # Block 0: 4x10 matrix with large norm; Block 1: 4-dim vector with tiny norm
    key_slices = [
        ("actor_trunk.blocks.0.fc1.weight", slice(0, 40), (4, 10)),
        ("actor_head.logits.bias", slice(40, 44), (4,)),
    ]
    base = np.zeros(44, dtype=np.float64)
    base[:40] = 10.0
    base[40:] = 0.01

    n_samples = 12
    t1 = np.linspace(-1.0, 1.0, n_samples)
    t2 = np.sin(np.linspace(0.0, np.pi * 2.0, n_samples))

    mat = np.tile(base, (n_samples, 1))
    # Vary large block along t1 and small block along t2 with large relative perturbation
    mat[:, :40] += t1[:, None] * rng.normal(0.0, 0.5, size=(1, 40))
    mat[:, 40:] += t2[:, None] * 0.02

    names = [f"ckpt_{i}" for i in range(n_samples)]
    names[0] = "t2_27_ctrl"

    raw = compute_weight_pca(mat, names, key_slices, ref_name="t2_27_ctrl", normalized=False, n_components=4)
    norm = compute_weight_pca(mat, names, key_slices, ref_name="t2_27_ctrl", normalized=True, n_components=4)

    assert raw.explained_variance_ratio.sum() <= 1.0 + 1e-9
    assert norm.explained_variance_ratio.sum() <= 1.0 + 1e-9
    assert raw.dist_to_ref[0] == pytest.approx(0.0, abs=1e-12)
    assert norm.dist_to_ref[0] == pytest.approx(0.0, abs=1e-12)

    # Exact rank-2 signal -> residual beyond top-2 components must be ~0
    raw_k2 = compute_weight_pca(mat, names, key_slices, ref_name="t2_27_ctrl", normalized=False, n_components=2)
    assert np.allclose(raw_k2.off_manifold_residual_norm, 0.0, atol=1e-6)

    # Filter normalization rescales tiny-norm bias changes to compete with large weights
    scales = compute_filter_scales(mat[0], key_slices)
    assert scales[:40].mean() > scales[40:].mean() * 10.0
    # In raw PCA, PC1 is dominated by large block (~100% var); in norm PCA, bias variation takes PC1
    assert norm.explained_variance_ratio[0] > 0.5
    assert abs(np.dot(norm.components[0, 40:], norm.components[0, 40:])) > abs(
        np.dot(raw.components[0, 40:], raw.components[0, 40:])
    )


def test_functional_divergences_and_manifold(tmp_path: Path) -> None:
    p = np.array(
        [
            [[0.8, 0.2, 0.0], [0.5, 0.5, 0.0]],
            [[0.8, 0.2, 0.0], [0.5, 0.5, 0.0]],
            [[0.1, 0.9, 0.0], [0.2, 0.8, 0.0]],
        ],
        dtype=np.float64,
    )
    acts = p.argmax(axis=-1)
    mask = np.array([[1, 1, 0], [1, 1, 0]], dtype=np.float64)
    jsd, skl, agree = compute_pairwise_divergences(p, acts, action_mask=mask)

    assert np.allclose(jsd, jsd.T)
    assert np.allclose(skl, skl.T)
    assert np.allclose(agree, agree.T)
    assert np.allclose(np.diag(jsd), 0.0, atol=1e-12)
    assert jsd[0, 1] == pytest.approx(0.0, abs=1e-10)
    assert 0.0 < jsd[0, 2] <= 1.0
    assert agree[0, 1] == pytest.approx(1.0)
    assert agree[0, 2] == pytest.approx(0.0)

    r1, _ = _make_tiny_bundle(tmp_path / "m1", seed=10, step=100, run_name="m1")
    r2, _ = _make_tiny_bundle(tmp_path / "m2", seed=11, step=200, run_name="m2")
    r3, _ = _make_tiny_bundle(tmp_path / "m3", seed=12, step=300, run_name="m3")

    torch.manual_seed(99)
    entities = torch.randn(16, 42, 26, dtype=torch.float32) * 0.2
    entity_mask = torch.ones(16, 42, dtype=torch.uint8)
    action_mask = torch.ones(16, 90, dtype=torch.uint8)
    action_mask[:, -5:] = 0
    probes = ProbeStateSet(
        entities=entities,
        entity_mask=entity_mask,
        action_mask=action_mask,
        mode_labels=["1v1"] * 16,
        sources=["synthetic"],
    )
    fm = compute_functional_manifold([r1, r2, r3], probes, device="cpu", batch_size=8, n_components=2)
    assert fm.probs.shape == (3, 16, 90)
    assert np.allclose(fm.probs.sum(axis=-1), 1.0, atol=1e-6)
    assert np.allclose(fm.probs[:, :, -5:], 0.0, atol=1e-9)
    assert fm.jsd_matrix.shape == (3, 3)
    assert np.allclose(fm.jsd_matrix, fm.jsd_matrix.T)
    assert fm.action_pca_coords.shape == (3, 2)


def test_task_vector_parent_matching_and_conflict_symmetry() -> None:
    def _rec(name: str, h: str, ph: str | None, cat: str) -> CheckpointRecord:
        return CheckpointRecord(
            name=name,
            path=Path("."),
            run_name=name,
            step=100,
            cumulative_step=100,
            iteration=1,
            action_schema="DefaultAction90V2",
            obs_schema="EntityObs-42x26-v2",
            policy_hash=h,
            parent_policy_hash=ph,
            parent_name=None,
            category=cat,
            model_config={},
        )

    records = [
        _rec("t2_21d_ctrl", "h_p", None, "t2_ctrl"),
        _rec("t2_child_a", "h_a", "h_p", "t2_ablation"),
        _rec("t2_child_b", "h_b", "h_p", "t2_ablation"),
        _rec("t2_child_c", "h_c", "h_p", "t2_inoc"),
        _rec("t2_27_inoc", "h_end", "h_p", "t2_inoc"),
    ]
    # 4-dim vectors: a=[1,0,0,0], b=[0.8,0.6,0,0] (aligned), c=[-1,0,0,0] (conflicting), end=[0,1,0,0] (ortho to a)
    mat = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.8, 0.6, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    key_slices = [
        ("actor_trunk.blocks.0.fc1.weight", slice(0, 2), (2,)),
        ("actor_head.logits.weight", slice(2, 4), (2,)),
    ]
    tvs, rays = build_task_vectors(records, mat)
    assert len(tvs) == 4
    assert "trunk_10B_to_17B" in rays

    res = compute_conflict_analysis(
        tvs, key_slices, records=None, trunk_ray=rays["trunk_10B_to_17B"]
    )
    assert res.cosine_matrix.shape == (4, 4)
    assert np.allclose(res.cosine_matrix, res.cosine_matrix.T)
    assert np.allclose(np.diag(res.cosine_matrix), 1.0)
    # a vs b = +0.8 (aligned), a vs c = -1.0 (conflicting), a vs end = 0.0 (orthogonal)
    assert res.cosine_matrix[0, 1] == pytest.approx(0.8)
    assert res.cosine_matrix[0, 2] == pytest.approx(-1.0)
    assert res.cosine_matrix[0, 3] == pytest.approx(0.0)
    assert any(a == "t2_child_a" and b == "t2_child_b" for a, b, _ in res.aligned_pairs)
    assert any(a == "t2_child_a" and b == "t2_child_c" for a, b, _ in res.conflicting_pairs)
    assert any(a == "t2_child_a" and b == "t2_27_inoc" for a, b, _ in res.orthogonal_pairs)


def test_ridge_trait_projection_and_loo_cv() -> None:
    rng = np.random.default_rng(123)
    n = 20
    k = 4
    coords = rng.normal(0.0, 1.0, size=(n, k))
    components = np.eye(k, 8, dtype=np.float64)
    pca = WeightPCAResult(
        names=[f"c_{i}" for i in range(n)],
        ref_name="c_0",
        normalized=False,
        n_params=8,
        n_components=k,
        explained_variance_ratio=np.array([0.4, 0.3, 0.2, 0.1]),
        singular_values=np.array([4.0, 3.0, 2.0, 1.0]),
        coords=coords,
        components=components,
        mean_delta=np.zeros(8),
        dist_to_ref=np.linalg.norm(coords, axis=1),
        dist_to_origin=np.linalg.norm(coords, axis=1),
        off_manifold_residual_norm=np.zeros(n),
        off_manifold_frac=np.zeros(n),
    )

    records: list[CheckpointRecord] = []
    for i in range(n):
        t_a = 3.0 * coords[i, 0] + 1.5 * coords[i, 1] + rng.normal(0.0, 0.05)
        t_b = 2.0 * coords[i, 0] + 1.0 * coords[i, 1] + rng.normal(0.0, 0.05)
        t_noise = rng.normal(0.0, 1.0)
        records.append(
            CheckpointRecord(
                name=f"c_{i}",
                path=Path("."),
                run_name=f"c_{i}",
                step=100,
                cumulative_step=100,
                iteration=1,
                action_schema="DefaultAction90V2",
                obs_schema="EntityObs-42x26-v2",
                policy_hash=f"h_{i}",
                parent_policy_hash=None,
                parent_name=None,
                category="t2_ctrl",
                model_config={},
                metrics={"high_air_pct": t_a, "1v1_elo": t_b, "mean_boost": t_noise},
            )
        )

    summary = fit_trait_directions(
        pca,
        records,
        trait_names=("high_air_pct", "1v1_elo", "mean_boost"),
        k_components=k,
    )
    f_air = summary.fits["high_air_pct"]
    f_elo = summary.fits["1v1_elo"]
    f_noise = summary.fits["mean_boost"]

    assert f_air.r2_loo_cv > 0.90
    assert f_elo.r2_loo_cv > 0.90
    assert f_noise.r2_loo_cv < 0.25
    assert np.linalg.norm(f_air.unit_dir_pca) == pytest.approx(1.0, abs=1e-9)
    assert np.linalg.norm(f_air.unit_dir_weight) == pytest.approx(1.0, abs=1e-9)
    # Parallel ground-truth directions -> trait cosine close to +1.0
    assert summary.cosine_matrix[0, 1] > 0.95


def test_plot_generators_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 8
    names = ["gen5_core_4b", "t2_24b_ctrl", "t2_25_inoc", "t2_26_inoc", "t2_27_ctrl", "t2_27_inoc", "t2_26_exp_speedflip_m123", "t2_24a_ppg"]
    cats = ["core_trunk", "t2_ctrl", "t2_inoc", "t2_inoc", "t2_ctrl", "t2_inoc", "stage1_exploiter", "t2_ablation"]
    parents = [None, "gen5_core_4b", "t2_24b_ctrl", "t2_25_inoc", "t2_26_inoc", "t2_26_inoc", "t2_25_inoc", "t2_24b_ctrl"]
    records: list[CheckpointRecord] = []
    for i, nm in enumerate(names):
        elo1 = 1300.0 + 100.0 * i if cats[i] != "stage1_exploiter" else None
        elo2 = 1900.0 + 50.0 * i if cats[i] != "stage1_exploiter" else None
        records.append(
            CheckpointRecord(
                name=nm,
                path=tmp_path,
                run_name=nm,
                step=100,
                cumulative_step=100 * (i + 1),
                iteration=1,
                action_schema="DefaultAction90V2",
                obs_schema="EntityObs-42x26-v2",
                policy_hash=f"h_{i}",
                parent_policy_hash=f"h_{names.index(parents[i])}" if parents[i] else None,
                parent_name=parents[i],
                category=cats[i],
                model_config={},
                elo_1v1=elo1,
                elo_2v2=elo2,
                elo_3v3=elo2,
                metrics={"1v1_elo": elo1, "2v2_elo": elo2, "high_air_pct": 2.0 + 0.3 * i} if elo1 else {},
            )
        )

    coords = rng.normal(0.0, 1.0, size=(n, 4))
    pca = WeightPCAResult(
        names=names,
        ref_name="t2_27_ctrl",
        normalized=False,
        n_params=16,
        n_components=4,
        explained_variance_ratio=np.array([0.5, 0.25, 0.15, 0.10]),
        singular_values=np.array([4.0, 3.0, 2.0, 1.0]),
        coords=coords,
        components=np.eye(4, 16),
        mean_delta=np.zeros(16),
        dist_to_ref=np.linalg.norm(coords, axis=1),
        dist_to_origin=np.linalg.norm(coords, axis=1),
        off_manifold_residual_norm=np.zeros(n),
        off_manifold_frac=np.zeros(n),
    )
    func = FunctionalManifoldResult(
        names=names,
        n_states=16,
        n_actions=90,
        probs=np.full((n, 16, 90), 1.0 / 90.0),
        greedy_actions=np.zeros((n, 16), dtype=np.int64),
        v_sparse=np.zeros((n, 16)),
        action_pca_coords=coords,
        action_pca_evr=np.array([0.4, 0.3, 0.2, 0.1]),
        value_pca_coords=coords,
        value_pca_evr=np.array([0.7, 0.2, 0.05, 0.05]),
        jsd_matrix=np.abs(coords[:, :1] - coords[:, :1].T) * 0.05,
        sym_kl_matrix=np.zeros((n, n)),
        top1_agreement=np.ones((n, n)),
    )
    mat = rng.normal(0.0, 1.0, size=(n, 16))
    tvs, rays = build_task_vectors(records, mat)
    ca = compute_conflict_analysis(tvs, [("actor_head.logits.weight", slice(0, 16), (16,))], trunk_ray=rays.get("trunk_16B_to_17B"))
    traits = fit_trait_directions(pca, records, trait_names=("1v1_elo", "2v2_elo", "high_air_pct"), k_components=3, min_samples=4)

    p1 = plot_lineage_trajectory_pca(pca, pca, records, tmp_path / "p1.png")
    p2 = plot_weight_vs_functional_pca(pca, func, records, tmp_path / "p2.png")
    p3 = plot_task_vector_conflicts(ca, tmp_path / "p3.png")
    p4 = plot_trait_directions_and_metrics(traits, records, tmp_path / "p4.png")
    for p in (p1, p2, p3, p4):
        assert p.is_file() and p.stat().st_size > 10000


def test_gram_schmidt_and_sprint_rotation_geometry(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    raw = rng.normal(0.0, 1.0, size=(4, 6))
    u = gram_schmidt_orthonormal(raw)
    assert u.shape == (4, 6)
    assert np.allclose(u @ u.T, np.eye(4), atol=1e-12)
    with pytest.raises(ValueError, match="Linearly dependent"):
        gram_schmidt_orthonormal([u[0], u[1], u[0] + u[1]])

    # Synthetic sprint trajectory where 19B -> 20B turns sideways (+PC2) after +PC1 drift
    names = [
        "t2_21d_ctrl",
        "t2_26_inoc",
        "t2_27_ctrl",
        "t2_27_inoc",
        "gs_inoc_contrast",
        "t2_contrast_burnin_300m",
        "gen5_18b",
        "gen5_19b",
        "gen5_20b",
    ]
    # Add extra dummy Tier-2 checkpoints so N >= 12 for Ridge targets
    extra = [f"t2_extra_{i}" for i in range(6)]
    all_names = names + extra
    m = len(all_names)
    d = 12
    mat = np.zeros((m, d), dtype=np.float64)
    # Build 4D independent variation across checkpoints
    for i in range(m):
        mat[i, 0] = float(i)
        mat[i, 1] = float(rng.normal(0.0, 1.0))
        mat[i, 2] = float(rng.normal(0.0, 1.0))
        mat[i, 3] = 2.5 if all_names[i] == "gen5_20b" else float(rng.normal(0.0, 0.3))
    # Make 19B -> 20B step strongly sideways along dim 1 & 2 instead of dim 0
    idx_19 = all_names.index("gen5_19b")
    idx_20 = all_names.index("gen5_20b")
    mat[idx_20, 0] = mat[idx_19, 0] + 0.05
    mat[idx_20, 1] = mat[idx_19, 1] + 5.0
    mat[idx_20, 2] = mat[idx_19, 2] + 3.0

    # Add tiny orthogonal jitter so SVD has rank >= 6
    mat += rng.normal(0.0, 0.05, size=(m, d))
    key_slices = [("actor_trunk.fc1.weight", slice(0, d), (d,))]
    pca = compute_weight_pca(mat, all_names, key_slices, ref_name="t2_27_ctrl", n_components=6)

    records: list[CheckpointRecord] = []
    for i, nm in enumerate(all_names):
        cat = "t2_sprint" if nm in ("gs_inoc_contrast", "t2_contrast_burnin_300m", "gen5_18b", "gen5_19b", "gen5_20b") else "t2_ctrl"
        elo1 = 1500.0 + 40.0 * mat[i, 0] + 50.0 * mat[i, 1] + float(rng.normal(0.0, 2.0))
        elo2 = 2000.0 + 35.0 * mat[i, 0] - 45.0 * mat[i, 2] + float(rng.normal(0.0, 2.0))
        elo3 = 2050.0 + 30.0 * mat[i, 0] - 40.0 * mat[i, 2] + 25.0 * mat[i, 3] + float(rng.normal(0.0, 2.0))
        metrics = {
            "1v1_elo": elo1,
            "2v2_elo": elo2,
            "3v3_elo": elo3,
            "1v1_chronos_wr": float(np.clip(0.3 + 0.03 * i, 0.0, 1.0)),
            "1v1_ripple_wr": float(np.clip(0.5 + 0.02 * i, 0.0, 1.0)),
            "2v2_chronos_wr": float(np.clip(0.5 + 0.12 * mat[i, 2], 0.05, 0.95)),
            "3v3_chronos_wr": float(np.clip(0.5 - 0.12 * mat[i, 1] + 0.12 * mat[i, 2], 0.05, 0.95)),
        }
        records.append(
            CheckpointRecord(
                name=nm,
                path=tmp_path,
                run_name=nm,
                step=100,
                cumulative_step=100 * (i + 1),
                iteration=1,
                action_schema="DefaultAction90V2",
                obs_schema="EntityObs-42x26-v2",
                policy_hash=f"h_{i}",
                parent_policy_hash=None,
                parent_name=None,
                category=cat,
                model_config={},
                elo_1v1=elo1,
                elo_2v2=elo2,
                elo_3v3=elo3,
                metrics=metrics,
            )
        )

    geom = compute_sprint_trajectory_geometry(records, mat, pca)
    assert len(geom["steps"]) == 6
    assert geom["diagnosis_19b_to_20b"]["verdict"] == "rotated_sideways"

    rot = build_rotated_subspace_and_targets(pca, records, k_components=6, min_samples_ridge=10)
    assert np.allclose(rot["basis_pca"] @ rot["basis_pca"].T, np.eye(4), atol=1e-10)
    assert any(s["method"] == "ridge_loo_cv" for s in rot["basis_sources"])
    assert any(s["method"] == "finite_difference" for s in rot["basis_sources"])

    p5 = plot_sprint_trajectory_geometry(pca, records, geom, tmp_path / "p5.png")
    p6 = plot_rotated_subspace_and_targets(rot, records, tmp_path / "p6.png")
    assert p5.is_file() and p5.stat().st_size > 10000
    assert p6.is_file() and p6.stat().st_size > 10000


def test_extract_arena_labels_physics_and_symmetry() -> None:
    state = {
        "ball": {"pos": (0.0, -4000.0, 120.0), "vel": (0.0, -600.0, 0.0)},
        "cars": [
            {
                "team": 0,
                "pos": (0.0, -4500.0, 17.0),
                "vel": (0.0, 500.0, 0.0),
                "boost": 60.0,
                "is_on_ground": True,
                "is_demoed": False,
            },
            {
                "team": 1,
                "pos": (0.0, -3000.0, 220.0),
                "vel": (0.0, -2300.0, 0.0),
                "boost": 20.0,
                "is_on_ground": False,
                "is_demoed": False,
            },
        ],
    }
    res_blue = extract_arena_labels(state, 0)
    assert res_blue is not None
    reg_b, bin_b = res_blue
    assert reg_b["ball_height_z"] == pytest.approx(120.0)
    assert reg_b["ball_speed"] == pytest.approx(600.0)
    assert reg_b["ego_boost"] == pytest.approx(60.0)
    assert reg_b["boost_diff"] == pytest.approx(40.0)
    assert reg_b["ego_dist_to_ball"] < reg_b["opp_dist_to_ball"]
    assert reg_b["ball_dist_to_own_goal"] == pytest.approx(np.hypot(1120.0, 120.0))
    assert bin_b["first_to_ball"] == 1
    assert bin_b["aerial_ball"] == 0
    assert bin_b["ego_airborne"] == 0
    assert bin_b["ball_moving_to_own_goal"] == 1
    assert bin_b["slow_roller_danger"] == 1
    assert bin_b["demo_risk"] == 1

    res_orange = extract_arena_labels(state, 1)
    assert res_orange is not None
    reg_o, bin_o = res_orange
    assert reg_o["boost_diff"] == pytest.approx(-40.0)
    assert bin_o["first_to_ball"] == 0
    assert bin_o["ego_airborne"] == 1
    assert bin_o["ball_moving_to_own_goal"] == 0

    state["cars"][0]["is_demoed"] = True
    assert extract_arena_labels(state, 0) is None


def test_trunk_activation_hooks_and_cv_probes(tmp_path: Path) -> None:
    rec, _ = _make_tiny_bundle(tmp_path / "m", seed=5, step=100, run_name="m")
    mdl, _, _ = load_checkpoint_bundle(rec.path, device="cpu")
    torch.manual_seed(11)
    n_s = 24
    probes = ProbeStateSet(
        entities=torch.randn(n_s, 42, 26, dtype=torch.float32) * 0.3,
        entity_mask=torch.ones(n_s, 42, dtype=torch.uint8),
        action_mask=torch.ones(n_s, 90, dtype=torch.uint8),
        mode_labels=["1v1"] * n_s,
        sources=["synthetic"],
    )
    acts = extract_trunk_activations(mdl, probes, batch_size=8, device="cpu")
    # Tiny model has n_layers=2, d_model=16; check blocks.0, blocks.1, and pool_norm
    assert acts["actor_trunk.blocks.0"].shape == (n_s, 64)
    assert acts["critic_trunk.blocks.1"].shape == (n_s, 64)
    assert acts["actor_trunk.pool_norm"].shape == (n_s, 16)
    assert acts["critic_trunk.pool_norm"].shape == (n_s, 16)
    for mod in mdl.modules():
        assert len(mod._forward_hooks) == 0

    rng = np.random.default_rng(77)
    x = rng.normal(0.0, 1.0, size=(120, 16))
    y_reg = 2.5 * x[:, 0] - 1.5 * x[:, 1] + rng.normal(0.0, 0.05, size=120)
    y_noise = rng.normal(0.0, 1.0, size=120)
    y_bin = ((x[:, 2] + 0.8 * x[:, 3]) > 0.6).astype(np.int64)

    r_sig = fit_cv_ridge_regression(x, y_reg, alphas=(1.0, 10.0), seed=7)
    r_noi = fit_cv_ridge_regression(x, y_noise, alphas=(1.0, 10.0), seed=7)
    b_sig = fit_cv_ridge_binary(x, y_bin, alphas=(1.0, 10.0), seed=7)
    reg_all, bin_all = fit_cv_ridge_all_targets(
        x, {"sig": y_reg, "noi": y_noise}, {"cls": y_bin}, alphas=(1.0, 10.0), seed=7
    )
    assert r_sig["r2_cv"] > 0.90
    assert r_noi["r2_cv"] < 0.15
    assert b_sig["auroc"] > 0.90
    assert b_sig["balanced_acc"] > 0.80
    assert reg_all["sig"]["r2_cv"] > 0.90
    assert bin_all["cls"]["auroc"] > 0.90

    # Plot smoke test
    scores = []
    for ly, _, _ in LAYER_SPECS:
        for br in ("actor", "critic"):
            for c in REGRESSION_TARGETS:
                scores.append(ProbeScore("t2_27_ctrl", ly, br, c, "regression", 10.0, r2_cv=0.8 if br == "critic" else 0.6, pearson_r=0.85))
            for c in BINARY_TARGETS:
                scores.append(ProbeScore("t2_27_ctrl", ly, br, c, "binary", 10.0, balanced_acc=0.8, auroc=0.85, accuracy=0.82, pos_rate=0.25))
    rep = ConceptProbeReport(["t2_27_ctrl"], 100, 50, 50, {c: 0.25 for c in BINARY_TARGETS}, scores)
    p5 = plot_actor_vs_critic_probes(rep, tmp_path / "p5.png")
    assert p5.is_file() and p5.stat().st_size > 10000


def test_extrapolation_vectors_ensemble_and_plot(tmp_path: Path) -> None:
    r_22b, h0 = _make_tiny_bundle(tmp_path / "t2_22b_cur", seed=1, step=100, run_name="t2_22b_cur")
    r_26, h1 = _make_tiny_bundle(tmp_path / "t2_26_inoc", seed=2, step=200, run_name="t2_26_inoc", parent_hash=h0)
    r_ctrl, _ = _make_tiny_bundle(tmp_path / "t2_27_ctrl", seed=3, step=300, run_name="t2_27_ctrl", parent_hash=h1)
    r_inoc, _ = _make_tiny_bundle(tmp_path / "t2_27_inoc", seed=4, step=300, run_name="t2_27_inoc", parent_hash=h1)
    r_extra, _ = _make_tiny_bundle(tmp_path / "t2_24b_exit", seed=5, step=250, run_name="t2_24b_exit", parent_hash=h0)

    recs = [r_22b, r_26, r_ctrl, r_inoc, r_extra]
    for idx, r in enumerate(recs):
        r.metrics = {"1v1_elo": 1400.0 + 120.0 * idx, "2v2_elo": 1800.0 + 80.0 * idx, "3v3_elo": 1850.0 + 75.0 * idx}
    keys, _ = extract_shared_keys(recs, prefixes=("actor_trunk.", "actor_head."))
    mat, ks = load_parameter_matrix(recs, keys, dtype=np.dtype(np.float64))
    pca = compute_weight_pca(mat, [r.name for r in recs], ks, ref_name="t2_27_ctrl", n_components=4)
    traits = fit_trait_directions(pca, recs, trait_names=("1v1_elo", "2v2_elo", "3v3_elo"), k_components=3, min_samples=4)

    variants = build_weight_variant_vectors(mat, recs, pca, traits, scale_1b=8.15)
    th_ctrl = mat[2]
    th_inoc = mat[3]

    assert np.allclose(variants["soup50"][2], 0.5 * (th_ctrl + th_inoc))
    assert np.linalg.norm(variants["jump_6b_025"][2] - th_ctrl) == pytest.approx(0.25 * 8.15, rel=1e-6)
    assert np.linalg.norm(variants["jump_6b_050"][2] - th_ctrl) == pytest.approx(0.50 * 8.15, rel=1e-6)
    assert np.linalg.norm(variants["jump_6b_100"][2] - th_ctrl) == pytest.approx(1.00 * 8.15, rel=1e-6)
    assert np.linalg.norm(variants["jump_1b_050"][2] - th_ctrl) == pytest.approx(0.50 * 8.15, rel=1e-6)
    assert np.linalg.norm(variants["jump_1b_100"][2] - th_ctrl) == pytest.approx(1.00 * 8.15, rel=1e-6)
    assert np.linalg.norm(variants["pc_elo_step_1v1"][2] - th_ctrl) == pytest.approx(6.0, rel=1e-6)
    assert np.linalg.norm(variants["pc_elo_step_team"][2] - th_ctrl) == pytest.approx(6.0, rel=1e-6)

    # pc_denoise_k6 lies strictly inside the span of pca.components around centroid
    th_cent = th_ctrl + pca.mean_delta
    res_denoise = variants["pc_denoise_k6"][2] - th_cent
    proj_back = (res_denoise @ pca.components.T) @ pca.components
    assert np.allclose(res_denoise, proj_back, atol=1e-6)

    # Applying actor weights preserves critic weights and writes a valid loadable bundle
    saved_dir = tmp_path / "extrap_ckpts" / "jump_6b_025"
    mdl_mod = apply_actor_vector_to_model(r_ctrl.path, variants["jump_6b_025"][2], ks, save_dir=saved_dir, run_name="jump_6b_025")
    mdl_orig, _, _ = load_checkpoint_bundle(r_ctrl.path, device="cpu")
    mdl_reloaded, _, _ = load_checkpoint_bundle(saved_dir, device="cpu")
    for k in mdl_orig.state_dict():
        if k.startswith("critic_"):
            assert torch.allclose(mdl_mod.state_dict()[k], mdl_orig.state_dict()[k])
        assert torch.allclose(mdl_mod.state_dict()[k], mdl_reloaded.state_dict()[k])

    # LogitEnsemblePolicy produces exact weighted average of logits
    mdl_inoc, _, _ = load_checkpoint_bundle(r_inoc.path, device="cpu")
    ens = LogitEnsemblePolicy(mdl_orig, mdl_inoc, weight_a=0.5)
    assert ens.is_factored == mdl_orig.is_factored
    e = torch.randn(4, 42, 26)
    em = torch.ones(4, 42, dtype=torch.uint8)
    am = torch.ones(4, 90, dtype=torch.uint8)
    with torch.inference_mode():
        expected = 0.5 * mdl_orig.actor_logits(e, em, am) + 0.5 * mdl_inoc.actor_logits(e, em, am)
        got = ens.actor_logits(e, em, am)
    assert torch.allclose(got, expected, atol=1e-6)

    # Plot smoke test
    c_res = {
        nm: {"winrate": 0.25, "se": 0.1, "open_play_gd_per_game": -1.5, "slow_roller_goals_conceded": 1}
        for nm in ("t2_27_ctrl", "t2_27_inoc", "soup50", "logit_ens_ctrl_inoc", "pc_denoise_k6", "jump_6b_025")
    }
    h_res = {
        "jump_6b_025": {"winrate": 0.55, "se": 0.09, "wins": 16, "draws": 1, "losses": 13, "open_goals_a": 40, "open_goals_b": 35}
    }
    v_meta = {nm: {"family": "baseline"} for nm in c_res}
    p6 = plot_extrapolation_sweeps(c_res, h_res, v_meta, tmp_path / "p6.png")
    assert p6.is_file() and p6.stat().st_size > 10000


def test_modified_gram_schmidt_orthonormality_and_projection(tmp_path: Path) -> None:
    rng = np.random.default_rng(2027)
    d = 64
    k = 8
    raw = rng.normal(0.0, 1.0, size=(k, d))
    # Inject strong overlap on vector 1 & vector 2 to test residual extraction
    raw[1] = 2.0 * raw[0] + 0.5 * raw[1]
    raw[2] = -1.5 * raw[0] + 0.3 * raw[2]
    axis_names = [f"ax_{i}" for i in range(k)]

    gs = modified_gram_schmidt(raw, axis_names)
    assert gs.basis.shape == (k, d)
    assert gs.max_ortho_error < 1e-12
    assert np.allclose(gs.basis @ gs.basis.T, np.eye(k), atol=1e-12)
    assert gs.retained_frac[0] == pytest.approx(1.0, abs=1e-12)
    assert 0.0 < gs.retained_frac[1] < 0.6
    # Verify exact upper-triangular reconstruction: U @ E == raw
    assert np.allclose(gs.upper_tri_coeffs @ gs.basis, raw, atol=1e-11)

    # Test build_ordered_task_vectors, projection, Ridge regression, and plot smoke
    n_recs = 12
    recs: list[CheckpointRecord] = []
    mat = np.zeros((n_recs, d), dtype=np.float64)
    for i in range(n_recs):
        nm = "gen5_sl_d90_0m" if i == 0 else f"ckpt_{i}"
        mat[i] = (i * 1.2) * gs.basis[0] + ((i % 3) - 1.0) * 0.8 * gs.basis[1] + rng.normal(0.0, 0.05, size=d)
        recs.append(
            CheckpointRecord(
                name=nm,
                path=tmp_path,
                run_name=nm,
                step=100 * i,
                cumulative_step=100 * i,
                iteration=i,
                action_schema="DefaultAction90V2",
                obs_schema="EntityObs-42x26-v2",
                policy_hash=f"h_{i}",
                parent_policy_hash=None,
                parent_name=None,
                category="t2_ctrl",
                model_config={},
                elo_1v1=1000.0 + 80.0 * i,
                elo_2v2=1800.0 + 40.0 * i,
                metrics={
                    "1v1_elo": 1000.0 + 80.0 * i,
                    "2v2_elo": 1800.0 + 40.0 * i,
                    "high_air_pct": 2.0 + 0.5 * ((i % 3) - 1.0),
                },
            )
        )

    specs = tuple((f"s_{i}", "gen5_sl_d90_0m", f"ckpt_{i}") for i in range(1, 9))
    ord_vecs, ord_names, _, _ = build_ordered_task_vectors(mat, recs, specs=specs)
    assert ord_vecs.shape == (8, d)
    gs_ord = modified_gram_schmidt(ord_vecs, ord_names)
    assert gs_ord.max_ortho_error < 1e-10

    coords = project_checkpoints_onto_basis(mat, recs, gs_ord, origin_name="gen5_sl_d90_0m")
    assert coords.shape == (n_recs, 8)
    assert np.allclose(coords[0], 0.0, atol=1e-12)

    tr_sum = fit_gs_trait_regression(coords, gs_ord, recs, trait_names=("1v1_elo", "2v2_elo", "high_air_pct"))
    assert tr_sum.fits["1v1_elo"].r2_loo_cv > 0.85

    ev_sum = {
        "ctrl_baselines": {
            "1v1_ripple": {"winrate": 0.25, "se": 0.1, "open_play_gd_per_game": -2.0},
            "2v2_chronos": {"winrate": 0.30, "se": 0.1, "open_play_gd_per_game": -1.5},
        },
        "jump_6b_050_evals": {
            "1v1_ripple": {"winrate": 0.35, "se": 0.1, "open_play_gd_per_game": -1.0},
            "2v2_chronos": {"winrate": 0.45, "se": 0.1, "open_play_gd_per_game": -0.5},
            "2v2_h2h_vs_ctrl": {"winrate": 0.65, "se": 0.08, "open_goals_a": 50, "open_goals_b": 35},
        },
        "gs_1v1_chronos": {
            "gs_highair": {"winrate": 0.20, "se": 0.1, "open_play_gd_per_game": -3.0, "slow_roller_goals_conceded": 3},
        },
    }
    p7 = plot_gram_schmidt_analysis(gs_ord, coords, recs, tr_sum, ev_sum, tmp_path / "p7.png")
    assert p7.is_file() and p7.stat().st_size > 10000


def test_pool_external_evals_bt_and_plot(tmp_path: Path) -> None:
    import sqlite3
    from rl.eval.domain import Candidate, anchor_policy_hash
    from rl.eval.ledger import GauntletLedger

    r1 = {
        "mode": "1v1",
        "opp": "external_chronos",
        "games": 16,
        "wins": 8,
        "draws": 1,
        "losses": 7,
        "goals_for": 75,
        "goals_against": 76,
        "ko_for": 0,
        "ko_against": 0,
        "open_for": 75,
        "open_against": 76,
        "pair_op_gd_list": [1, -1, 0, 2, -2, 1, 0, -2],
        "slow_roller_goals_conceded": 10,
    }
    r2 = {
        "mode": "1v1",
        "opp": "external_chronos",
        "games": 16,
        "wins": 9,
        "draws": 0,
        "losses": 7,
        "goals_for": 80,
        "goals_against": 70,
        "ko_for": 1,
        "ko_against": 0,
        "open_for": 79,
        "open_against": 70,
        "pair_op_gd_list": [2, 1, -1, 3, 0, 2, 1, 1],
        "slow_roller_goals_conceded": 4,
    }
    pooled = pool_external_evals(r1, r2)
    assert pooled["games"] == 32
    assert pooled["wins"] == 17
    assert pooled["draws"] == 1
    assert pooled["losses"] == 14
    assert pooled["winrate"] == pytest.approx(17.5 / 32.0, abs=1e-4)
    assert pooled["open_play_gd_per_game"] == pytest.approx((154 - 146) / 32.0, abs=1e-4)
    assert pooled["slow_roller_goals_conceded"] == 14

    # Synthetic read-only ledger BT check
    led_dir = tmp_path / "led"
    nexto_h = anchor_policy_hash("external_nexto")
    chronos_h = anchor_policy_hash("external_chronos")
    ripple_h = anchor_policy_hash("external_ripple")
    galactus_h = anchor_policy_hash("external_galactus")
    ctrl_h = "c" * 64
    inoc_h = "i" * 64
    cand_h = "g" * 64
    with GauntletLedger(led_dir) as lg:
        for h, nm, anc in (
            (nexto_h, "external_nexto", True),
            (chronos_h, "external_chronos", True),
            (ripple_h, "external_ripple", True),
            (galactus_h, "external_galactus", True),
            (ctrl_h, "t2_27_ctrl", False),
            (inoc_h, "t2_27_inoc", False),
        ):
            lg.upsert_candidate(Candidate(h, nm, 100, "test", "external" if anc else "checkpoint", anc))
        lg.db.execute("INSERT INTO tournaments VALUES ('t1', 1, '{}', 1.0)")
        games_seed = [
            (ctrl_h, nexto_h, 1.0),
            (ctrl_h, chronos_h, 0.0),
            (chronos_h, ripple_h, 1.0),
            (galactus_h, chronos_h, 1.0),
            (inoc_h, ctrl_h, 1.0),
        ]
        for idx, (l, r, sc) in enumerate(games_seed):
            lg.db.execute(
                "INSERT INTO games VALUES ('t1', ?, ?, ?, ?, ?, ?, 0, 5, 2, ?, 180.0)",
                (idx, l, r, l, r, idx, sc),
            )
        lg.db.commit()

    bt = compute_joint_bt_with_ledger(
        led_dir / "ledger.sqlite",
        cand_hash=cand_h,
        cand_name="gs_inoc_contrast",
        cand_step=200,
        matchups=[(chronos_h, pooled), (ctrl_h, {"games": 30, "wins": 18, "draws": 2, "losses": 10})],
        ctrl_hash=ctrl_h,
        inoc_hash=inoc_h,
    )
    assert bt["ratings"]["external_nexto"]["elo"] == pytest.approx(1102.0)
    assert bt["ratings"]["gs_inoc_contrast"]["elo"] > bt["ratings"]["t2_27_ctrl"]["elo"]

    beh_stub = {
        "air_time_pct": 10.0,
        "high_air_pct": 3.0,
        "aerial_touch_pct": 12.0,
        "mean_boost": 42.0,
        "shots_on_target_per_game": 9.0,
        "demos_for_per_game": 1.2,
        "slow_roller_goals_conceded": 4,
    }
    m_stub = {
        "games": 16,
        "wins": 8,
        "draws": 1,
        "losses": 7,
        "winrate": 0.5312,
        "se": 0.12,
        "open_play_gd_per_game": -0.1,
        "slow_roller_goals_conceded": 4,
        "behavioral_cand": beh_stub,
    }
    h_stub = {"games": 30, "wins": 18, "draws": 2, "losses": 10, "winrate": 0.6333, "se": 0.088, "open_goals_a": 70, "open_goals_b": 55}
    payload = {
        "baselines": {"t2_27_ctrl_1v1_chronos": m_stub, "t2_27_inoc_1v1_chronos": m_stub},
        "evals_1v1": {
            "chronos_first_16g": m_stub,
            "chronos_fresh_16g": m_stub,
            "chronos_pooled_32g": {**m_stub, "games": 32},
            "ripple_16g": m_stub,
            "galactus_16g": m_stub,
            "h2h_vs_ctrl_30g": h_stub,
        },
        "evals_2v2": {"chronos_16g": m_stub, "h2h_vs_ctrl_30g": h_stub},
        "joint_bt_elo": bt,
        "e2_sweep_1v1_chronos": {"0.0": m_stub, "2.0": m_stub, "4.075": m_stub, "6.0": m_stub, "8.0": m_stub},
    }
    p8 = plot_gs_inoc_verification(payload, tmp_path / "p8.png")
    assert p8.is_file() and p8.stat().st_size > 10000
