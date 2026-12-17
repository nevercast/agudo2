"""Functional block partitioning and Ripple-free subspace basis construction for EntityTx v2."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from interp.checkpoints import (
    CheckpointRecord,
    discover_checkpoints,
    extract_shared_keys,
    load_parameter_matrix,
)
from interp.manifold import WeightPCAResult, compute_weight_pca
from interp.traits import fit_single_trait

# Exhaustive, disjoint 10-block decomposition of EntityTx v2 actor parameters (2,398,810 params).
BLOCK_GROUPS_10: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("in_embed", ("actor_trunk.in_proj.", "actor_trunk.type_emb.")),
    ("pad_cross", ("actor_trunk.pad_cross_attn.",)),
    ("block0_attn", ("actor_trunk.blocks.0.norm1.", "actor_trunk.blocks.0.qkv.", "actor_trunk.blocks.0.proj.")),
    ("block0_mlp", ("actor_trunk.blocks.0.norm2.", "actor_trunk.blocks.0.fc1.", "actor_trunk.blocks.0.fc2.")),
    ("block1_attn", ("actor_trunk.blocks.1.norm1.", "actor_trunk.blocks.1.qkv.", "actor_trunk.blocks.1.proj.")),
    ("block1_mlp", ("actor_trunk.blocks.1.norm2.", "actor_trunk.blocks.1.fc1.", "actor_trunk.blocks.1.fc2.")),
    ("block2_attn", ("actor_trunk.blocks.2.norm1.", "actor_trunk.blocks.2.qkv.", "actor_trunk.blocks.2.proj.")),
    ("block2_mlp", ("actor_trunk.blocks.2.norm2.", "actor_trunk.blocks.2.fc1.", "actor_trunk.blocks.2.fc2.")),
    ("pool_norm", ("actor_trunk.final_norm.", "actor_trunk.pool_proj.", "actor_trunk.pool_norm.")),
    ("actor_head", ("actor_head.",)),
)

# Coarsened 5-macro-group partitioning for lower-dimensional CMA-ES search / ablations.
BLOCK_GROUPS_5: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("embed_pads", ("actor_trunk.in_proj.", "actor_trunk.type_emb.", "actor_trunk.pad_cross_attn.")),
    ("block0", ("actor_trunk.blocks.0.",)),
    ("block1", ("actor_trunk.blocks.1.",)),
    ("block2", ("actor_trunk.blocks.2.",)),
    ("readout_head", ("actor_trunk.final_norm.", "actor_trunk.pool_proj.", "actor_trunk.pool_norm.", "actor_head.")),
)

PARTITION_PRESETS: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "10block": BLOCK_GROUPS_10,
    "5group": BLOCK_GROUPS_5,
}

RL_MANIFOLD_CATEGORIES: tuple[str, ...] = (
    "sl_init",
    "core_trunk",
    "t2_ctrl",
    "t2_ablation",
    "t2_inoc",
    "t2_sprint",
    "stage1_exploiter",
)


@dataclass(frozen=True)
class BlockSpec:
    """One functional parameter group mapped to flat indices in `[0, D)`."""

    name: str
    prefixes: tuple[str, ...]
    indices: np.ndarray  # int64 indices into flat actor vector
    keys: tuple[str, ...]

    @property
    def num_params(self) -> int:
        return int(self.indices.size)


@dataclass(frozen=True)
class BlockPartition:
    """Validated disjoint, exhaustive partition of shared actor parameters."""

    preset: str
    total_dim: int
    blocks: tuple[BlockSpec, ...]

    @property
    def block_names(self) -> tuple[str, ...]:
        return tuple(b.name for b in self.blocks)

    @property
    def num_blocks(self) -> int:
        return len(self.blocks)


def partition_actor_keys(
    key_slices: Sequence[tuple[str, slice, tuple[int, ...]]],
    *,
    preset: str = "10block",
) -> BlockPartition:
    """Partition `key_slices` into disjoint functional blocks and verify 100% coverage."""
    if preset not in PARTITION_PRESETS:
        raise ValueError(f"Unknown partition preset {preset!r}; expected one of {sorted(PARTITION_PRESETS)}")
    if not key_slices:
        raise ValueError("key_slices must be non-empty")

    total_dim = max(slc.stop for _, slc, _ in key_slices)
    group_defs = PARTITION_PRESETS[preset]

    assigned = np.zeros(total_dim, dtype=np.int32)
    blocks: list[BlockSpec] = []

    for g_name, prefixes in group_defs:
        idx_chunks: list[np.ndarray] = []
        matched_keys: list[str] = []
        for key, slc, _ in key_slices:
            if any(key.startswith(p) for p in prefixes):
                idx_chunks.append(np.arange(slc.start, slc.stop, dtype=np.int64))
                matched_keys.append(key)
        if not idx_chunks:
            # Handle tiny test models with fewer transformer blocks cleanly by skipping absent layers
            # only if there are no keys at all; wait - for 2-layer tiny test nets, blocks.2 may not exist.
            continue
        idx_arr = np.concatenate(idx_chunks, axis=0)
        assigned[idx_arr] += 1
        blocks.append(
            BlockSpec(
                name=g_name,
                prefixes=prefixes,
                indices=idx_arr,
                keys=tuple(matched_keys),
            )
        )

    if np.any(assigned != 1):
        uncovered = [k for k, slc, _ in key_slices if np.any(assigned[slc] == 0)]
        overlapped = [k for k, slc, _ in key_slices if np.any(assigned[slc] > 1)]
        raise ValueError(
            f"Block partition {preset!r} failed exact coverage: uncovered={uncovered}, overlapped={overlapped}"
        )

    return BlockPartition(preset=preset, total_dim=total_dim, blocks=tuple(blocks))


def strip_ripple_metrics(records: Sequence[CheckpointRecord]) -> list[CheckpointRecord]:
    """Return deep copies of `records` with ALL Ripple and joint-BT Elo metrics purged.

    Joint BT Elos (`1v1_elo`, `2v2_elo`, `3v3_elo`) are computed over tournaments that include
    `external_ripple`; stripping both `*ripple*` and `*elo*` guarantees zero indirect Ripple leakage.
    """
    cleaned: list[CheckpointRecord] = []
    for rec in records:
        cp = copy.copy(rec)
        cp.elo_1v1 = None
        cp.elo_1v1_se = None
        cp.elo_2v2 = None
        cp.elo_3v3 = None
        cp.metrics = {
            k: float(v)
            for k, v in rec.metrics.items()
            if "ripple" not in k.lower() and "elo" not in k.lower()
        }
        cleaned.append(cp)
    return cleaned


def _gram_schmidt_orthonormal(vectors: Sequence[np.ndarray]) -> np.ndarray:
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


def _fit_composite_zscore_ridge_no_ripple(
    pca_result: WeightPCAResult,
    records: Sequence[CheckpointRecord],
    metric_keys: Sequence[str],
    label: str,
    *,
    k_components: int,
) -> np.ndarray:
    for mk in metric_keys:
        if "ripple" in mk.lower() or "elo" in mk.lower():
            raise ValueError(f"Forbidden metric {mk!r} in Ripple-free subspace builder")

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
        raise ValueError(f"Insufficient Ripple-free samples (n={n}) for {label!r}")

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
    return unit


def build_ripple_free_subspace_vectors(
    records: Sequence[CheckpointRecord],
    param_matrix: np.ndarray,
    key_slices: Sequence[tuple[str, slice, tuple[int, ...]]],
    *,
    k_components: int = 8,
    ref_name: str = "t2_27_ctrl",
    step_scale_l2: float = 8.065079,
) -> dict[str, np.ndarray]:
    """Construct Ripple-free orthogonal skill vectors `(u1_noripple, u2_noripple, u3_noripple, u4_1v3_fd)`.

    Uses ONLY non-Ripple, non-BT-Elo metrics (`1v1_chronos_wr`, `2v2_chronos_wr`, `3v3_chronos_wr`)
    and finite differences (`gen5_20b - mean(17.3B, 18B, 19B)`), scaled to `step_scale_l2`.
    """
    clean_recs = strip_ripple_metrics(records)
    names = [r.name for r in clean_recs]
    eff_ref = ref_name if ref_name in names else names[0]

    pca_rl = compute_weight_pca(
        param_matrix,
        names,
        key_slices,
        ref_name=eff_ref,
        normalized=False,
        n_components=max(12, int(k_components)),
    )
    k = min(int(k_components), pca_rl.n_components)

    v1 = _fit_composite_zscore_ridge_no_ripple(
        pca_rl, clean_recs, ("1v1_chronos_wr", "2v2_chronos_wr", "3v3_chronos_wr"), "u1_noripple_rising", k_components=k
    )
    v2 = _fit_composite_zscore_ridge_no_ripple(
        pca_rl, clean_recs, ("1v1_chronos_wr",), "u2_noripple_1v1", k_components=k
    )
    v3 = _fit_composite_zscore_ridge_no_ripple(
        pca_rl, clean_recs, ("2v2_chronos_wr", "3v3_chronos_wr"), "u3_noripple_team", k_components=k
    )
    # Guard against exact algebraic collinearity when sample sets and Ridge alphas match (small-N synthetic sets)
    try:
        _gram_schmidt_orthonormal([v1, v2, v3])
    except ValueError:
        v3 = _fit_composite_zscore_ridge_no_ripple(
            pca_rl, clean_recs, ("3v3_chronos_wr",), "u3_noripple_3v3", k_components=k
        )

    pca_idx = {n: i for i, n in enumerate(pca_rl.names)}
    neg_names = [nm for nm in ("t2_contrast_burnin_300m", "gen5_18b", "gen5_19b") if nm in pca_idx]
    vecs_to_orth = [v1, v2, v3]
    axis_names = ["u1_noripple", "u2_noripple", "u3_noripple"]
    if "gen5_20b" in pca_idx and neg_names:
        v4_raw = pca_rl.coords[pca_idx["gen5_20b"], :k] - np.mean(
            [pca_rl.coords[pca_idx[nm], :k] for nm in neg_names], axis=0
        )
        if float(np.linalg.norm(v4_raw)) > 1e-12:
            vecs_to_orth.append(v4_raw / float(np.linalg.norm(v4_raw)))
            axis_names.append("u4_1v3_fd")

    basis_pca = _gram_schmidt_orthonormal(vecs_to_orth)
    comp_k = pca_rl.components[:k]
    w_dirs = basis_pca @ comp_k
    w_dirs /= np.maximum(np.linalg.norm(w_dirs, axis=1, keepdims=True), 1e-12)
    w_dirs *= float(step_scale_l2)

    return {axis_names[i]: w_dirs[i] for i in range(len(axis_names))}


@dataclass
class TaskVectorCatalog:
    """In-memory catalog of base checkpoint, task vectors, and block partition."""

    base_name: str
    base_path: Any
    base_vector: np.ndarray              # [D] float64
    task_names: tuple[str, ...]
    task_vectors: np.ndarray             # [T, D] float64
    shared_keys: tuple[str, ...]
    key_slices: tuple[tuple[str, slice, tuple[int, ...]], ...]
    partition: BlockPartition

    @property
    def num_tasks(self) -> int:
        return int(self.task_vectors.shape[0])

    @property
    def total_dim(self) -> int:
        return int(self.base_vector.shape[0])


def build_sprint_task_catalog(
    repo_root: str = ".",
    *,
    base_name: str = "t2_contrast_burnin_300m",
    anchor_names: Sequence[str] = ("gen5_18b", "gen5_19b", "gen5_20b"),
    include_u3_noripple: bool = True,
    extra_leaf_pairs: Sequence[tuple[str, str, str]] = (),
    partition_preset: str = "10block",
) -> TaskVectorCatalog:
    """Load sprint checkpoints & construct Ripple-free task vectors relative to `base_name`.

    `extra_leaf_pairs` is a sequence of `(task_label, parent_ckpt_name, child_ckpt_name)`
    for adding Tier-2 specialist deltas (e.g. `("ko_dunk", "t2_26_inoc", "t2_27_exp_delayed_ko_dunk_m123")`).
    """
    all_recs = strip_ripple_metrics(discover_checkpoints(repo_root))
    rl_recs = [r for r in all_recs if r.category in RL_MANIFOLD_CATEGORIES]
    by_name = {r.name: r for r in rl_recs}

    if base_name not in by_name:
        raise KeyError(f"Base checkpoint {base_name!r} not found in RL manifold catalog")
    for nm in anchor_names:
        if nm not in by_name:
            raise KeyError(f"Anchor checkpoint {nm!r} not found")
    for lbl, p_nm, c_nm in extra_leaf_pairs:
        if p_nm not in by_name or c_nm not in by_name:
            raise KeyError(f"Extra leaf pair {lbl!r} missing {p_nm!r} or {c_nm!r}")

    shared_keys, _ = extract_shared_keys(rl_recs, prefixes=("actor_trunk.", "actor_head."))
    param_mat, key_slices = load_parameter_matrix(rl_recs, shared_keys, dtype=np.dtype(np.float64))
    idx_by_name = {r.name: i for i, r in enumerate(rl_recs)}

    base_vec = param_mat[idx_by_name[base_name]].copy()
    task_names: list[str] = []
    task_vecs: list[np.ndarray] = []

    for nm in anchor_names:
        task_names.append(nm)
        task_vecs.append(param_mat[idx_by_name[nm]] - base_vec)

    if include_u3_noripple:
        if "gen5_19b" in idx_by_name and "gen5_20b" in idx_by_name:
            step_l2 = float(np.linalg.norm(param_mat[idx_by_name["gen5_20b"]] - param_mat[idx_by_name["gen5_19b"]]))
        else:
            step_l2 = 8.065079
        sub_vecs = build_ripple_free_subspace_vectors(
            rl_recs, param_mat, key_slices, step_scale_l2=step_l2
        )
        task_names.append("u3_noripple")
        task_vecs.append(sub_vecs["u3_noripple"])

    for lbl, p_nm, c_nm in extra_leaf_pairs:
        task_names.append(lbl)
        task_vecs.append(param_mat[idx_by_name[c_nm]] - param_mat[idx_by_name[p_nm]])

    partition = partition_actor_keys(key_slices, preset=partition_preset)
    return TaskVectorCatalog(
        base_name=base_name,
        base_path=by_name[base_name].path,
        base_vector=base_vec,
        task_names=tuple(task_names),
        task_vectors=np.stack(task_vecs, axis=0),
        shared_keys=tuple(shared_keys),
        key_slices=tuple(key_slices),
        partition=partition,
    )


def _bundle_record_from_dir(label: str, bundle_dir: str | Path) -> CheckpointRecord:
    from pathlib import Path
    import json

    b_dir = Path(bundle_dir).resolve()
    meta_p = b_dir / "meta.json"
    weights_p = b_dir / "weights.pt"
    if not weights_p.is_file():
        raise FileNotFoundError(f"Checkpoint bundle {label!r} missing weights.pt at {b_dir}")
    raw_meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
    return CheckpointRecord(
        name=label,
        path=b_dir,
        run_name=str(raw_meta.get("run_name", label)),
        step=int(raw_meta.get("step", 0)),
        cumulative_step=int(raw_meta.get("step", 0)),
        iteration=int(raw_meta.get("iteration", 0)),
        action_schema=str(raw_meta.get("action_schema", "DefaultAction90V2")),
        obs_schema=str(raw_meta.get("obs_schema", "")),
        policy_hash=str(raw_meta.get("policy_hash", "")),
        parent_policy_hash=raw_meta.get("parent_policy_hash"),
        parent_name=None,
        category="custom_bundle",
        model_config=dict(raw_meta.get("model_config", {})),
    )


def build_bundle_task_catalog(
    base_bundle: str | Path,
    task_bundles: Sequence[tuple[str, str | Path]],
    *,
    base_label: str = "base",
    partition_preset: str = "10block",
) -> TaskVectorCatalog:
    """Build a Ripple-excluded `TaskVectorCatalog` directly from explicit bundle paths."""
    if not task_bundles:
        raise ValueError("task_bundles must be non-empty")
    for text in (base_label, str(base_bundle), *[t for pair in task_bundles for t in (pair[0], str(pair[1]))]):
        if "ripple" in str(text).lower():
            raise ValueError(f"Ripple reference strictly excluded from merge catalog: {text!r}")

    base_rec = _bundle_record_from_dir(base_label, base_bundle)
    task_recs = [_bundle_record_from_dir(lbl, p) for lbl, p in task_bundles]
    all_recs = [base_rec, *task_recs]
    shared_keys, _ = extract_shared_keys(all_recs, prefixes=("actor_trunk.", "actor_head."))
    param_mat, key_slices = load_parameter_matrix(all_recs, shared_keys, dtype=np.dtype(np.float64))

    base_vec = param_mat[0].copy()
    task_names = tuple(r.name for r in task_recs)
    task_vecs = np.stack([param_mat[i + 1] - base_vec for i in range(len(task_recs))], axis=0)
    partition = partition_actor_keys(key_slices, preset=partition_preset)
    return TaskVectorCatalog(
        base_name=base_label,
        base_path=base_rec.path,
        base_vector=base_vec,
        task_names=task_names,
        task_vectors=task_vecs,
        shared_keys=tuple(shared_keys),
        key_slices=tuple(key_slices),
        partition=partition,
    )
