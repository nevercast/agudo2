"""Task-vector extraction, component-wise cosine similarity, and conflict detection."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from interp.checkpoints import (
    CheckpointRecord,
    extract_shared_keys,
    load_parameter_matrix,
)

COMPONENT_PREFIXES: dict[str, tuple[str, ...]] = {
    "blocks.0": ("actor_trunk.blocks.0.",),
    "blocks.1": ("actor_trunk.blocks.1.",),
    "blocks.2": ("actor_trunk.blocks.2.",),
    "actor_head": ("actor_head.",),
}


@dataclass
class TaskVector:
    """Directed parameter displacement `tau = theta_child - theta_parent`."""

    label: str
    child_name: str
    parent_name: str
    child_hash: str
    parent_hash: str
    category: str
    delta: np.ndarray  # [D] float64
    norm: float


@dataclass
class ConflictAnalysisResult:
    """Pairwise task-vector cosine similarity, component breakdown, and trunk alignment."""

    labels: list[str]
    categories: list[str]
    norms: np.ndarray
    cosine_matrix: np.ndarray                  # [K, K]
    component_cosines: dict[str, np.ndarray]   # component_name -> [K, K]
    trunk_ray_name: str
    trunk_cosines: dict[str, float]            # task label -> cos(tau, trunk_ray)
    aligned_pairs: list[tuple[str, str, float]]
    orthogonal_pairs: list[tuple[str, str, float]]
    conflicting_pairs: list[tuple[str, str, float]]


def cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """Compute exact symmetric `[K, K]` cosine similarity matrix with unit diagonal."""
    x = np.ascontiguousarray(vectors, dtype=np.float64)
    if x.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float64)
    xt = torch.from_numpy(x)
    gram = (xt @ xt.T).numpy()
    gram = 0.5 * (gram + gram.T)
    diag = np.maximum(np.diag(gram), 0.0)
    norms = np.sqrt(diag)
    denom = np.outer(np.maximum(norms, 1e-12), np.maximum(norms, 1e-12))
    cos = gram / denom
    cos = np.clip(cos, -1.0, 1.0)
    nonzero = norms > 1e-12
    cos[~nonzero, :] = 0.0
    cos[:, ~nonzero] = 0.0
    np.fill_diagonal(cos, np.where(nonzero, 1.0, 0.0))
    return cos


def _short_task_label(child: CheckpointRecord, parent: CheckpointRecord) -> str:
    return f"{child.name} <- {parent.name}"


def build_task_vectors(
    records: Sequence[CheckpointRecord],
    param_matrix: np.ndarray,
    *,
    include_categories: Sequence[str] = (
        "t2_ctrl",
        "t2_ablation",
        "t2_inoc",
        "stage1_exploiter",
    ),
) -> tuple[list[TaskVector], dict[str, np.ndarray]]:
    """Construct exact parent->child task vectors from `parent_policy_hash` links."""
    by_hash_idx = {rec.policy_hash: i for i, rec in enumerate(records)}
    by_name_idx = {rec.name: i for i, rec in enumerate(records)}
    allowed = set(include_categories)

    task_vectors: list[TaskVector] = []
    for idx, child in enumerate(records):
        if allowed and child.category not in allowed:
            continue
        p_hash = child.parent_policy_hash
        if not p_hash or p_hash not in by_hash_idx:
            continue
        p_idx = by_hash_idx[p_hash]
        parent = records[p_idx]
        delta = np.asarray(param_matrix[idx] - param_matrix[p_idx], dtype=np.float64)
        task_vectors.append(
            TaskVector(
                label=_short_task_label(child, parent),
                child_name=child.name,
                parent_name=parent.name,
                child_hash=child.policy_hash,
                parent_hash=parent.policy_hash,
                category=child.category,
                delta=delta,
                norm=float(np.linalg.norm(delta)),
            )
        )

    trunk_rays: dict[str, np.ndarray] = {}
    ray_specs = [
        ("trunk_10B_to_17B", "t2_21d_ctrl", "t2_27_inoc"),
        ("trunk_10B_to_17B_ctrl", "t2_21d_ctrl", "t2_27_ctrl"),
        ("trunk_4B_to_17B", "gen5_core_4b", "t2_27_inoc"),
        ("trunk_16B_to_17B", "t2_26_inoc", "t2_27_inoc"),
    ]
    for ray_name, start_name, end_name in ray_specs:
        if start_name in by_name_idx and end_name in by_name_idx:
            s_i, e_i = by_name_idx[start_name], by_name_idx[end_name]
            trunk_rays[ray_name] = np.asarray(
                param_matrix[e_i] - param_matrix[s_i], dtype=np.float64
            )

    return task_vectors, trunk_rays


def _component_mask(
    key_slices: Sequence[tuple[str, slice, tuple[int, ...]]],
    prefixes: Sequence[str],
    total_dim: int,
) -> np.ndarray:
    mask = np.zeros(total_dim, dtype=bool)
    for key, slc, _ in key_slices:
        if any(key.startswith(p) for p in prefixes):
            mask[slc] = True
    return mask


def compute_conflict_analysis(
    task_vectors: Sequence[TaskVector],
    key_slices: Sequence[tuple[str, slice, tuple[int, ...]]],
    *,
    records: Sequence[CheckpointRecord] | None = None,
    trunk_ray: np.ndarray | None = None,
    trunk_ray_name: str = "trunk_10B_to_17B",
    align_threshold: float = 0.20,
    ortho_threshold: float = 0.05,
) -> ConflictAnalysisResult:
    """Compute pairwise cosines, per-block breakdowns, critic-trunk cosines, and conflict flags."""
    if not task_vectors:
        return ConflictAnalysisResult(
            labels=[],
            categories=[],
            norms=np.zeros((0,), dtype=np.float64),
            cosine_matrix=np.zeros((0, 0), dtype=np.float64),
            component_cosines={},
            trunk_ray_name=trunk_ray_name,
            trunk_cosines={},
            aligned_pairs=[],
            orthogonal_pairs=[],
            conflicting_pairs=[],
        )

    deltas = np.stack([tv.delta for tv in task_vectors], axis=0)
    labels = [tv.label for tv in task_vectors]
    categories = [tv.category for tv in task_vectors]
    norms = np.asarray([tv.norm for tv in task_vectors], dtype=np.float64)
    total_dim = deltas.shape[1]

    full_cos = cosine_similarity_matrix(deltas)
    comp_cos: dict[str, np.ndarray] = {}
    for comp_name, prefixes in COMPONENT_PREFIXES.items():
        mask = _component_mask(key_slices, prefixes, total_dim)
        if mask.any():
            comp_cos[comp_name] = cosine_similarity_matrix(deltas[:, mask])

    # Optional critic_trunk comparison when checkpoint records share critic_trunk.* keys
    if records is not None:
        rec_by_hash = {r.policy_hash: r for r in records}
        involved_recs: list[CheckpointRecord] = []
        seen_h: set[str] = set()
        for tv in task_vectors:
            for h in (tv.parent_hash, tv.child_hash):
                if h in rec_by_hash and h not in seen_h:
                    seen_h.add(h)
                    involved_recs.append(rec_by_hash[h])
        critic_keys, _ = extract_shared_keys(involved_recs, prefixes=("critic_trunk.",))
        if critic_keys:
            cmat, _ = load_parameter_matrix(
                involved_recs, critic_keys, dtype=np.dtype(np.float32)
            )
            c_idx = {r.policy_hash: i for i, r in enumerate(involved_recs)}
            c_deltas = np.stack(
                [
                    (cmat[c_idx[tv.child_hash]] - cmat[c_idx[tv.parent_hash]]).astype(
                        np.float64
                    )
                    for tv in task_vectors
                ],
                axis=0,
            )
            del cmat
            comp_cos["critic_trunk"] = cosine_similarity_matrix(c_deltas)
            del c_deltas

    trunk_cosines: dict[str, float] = {}
    if trunk_ray is not None:
        t_norm = float(np.linalg.norm(trunk_ray))
        if t_norm > 1e-12:
            t_unit = trunk_ray / t_norm
            for tv in task_vectors:
                c = float(np.dot(tv.delta, t_unit) / max(tv.norm, 1e-12)) if tv.norm > 1e-12 else 0.0
                trunk_cosines[tv.label] = float(np.clip(c, -1.0, 1.0))

    aligned: list[tuple[str, str, float]] = []
    orthogonal: list[tuple[str, str, float]] = []
    conflicting: list[tuple[str, str, float]] = []

    k = len(task_vectors)
    for i in range(k):
        for j in range(i + 1, k):
            c = float(full_cos[i, j])
            a_lbl = task_vectors[i].child_name
            b_lbl = task_vectors[j].child_name
            if c > align_threshold:
                aligned.append((a_lbl, b_lbl, c))
            elif c < 0.0:
                conflicting.append((a_lbl, b_lbl, c))
            if abs(c) <= ortho_threshold:
                orthogonal.append((a_lbl, b_lbl, c))

    aligned.sort(key=lambda item: -item[2])
    conflicting.sort(key=lambda item: item[2])
    orthogonal.sort(key=lambda item: abs(item[2]))

    return ConflictAnalysisResult(
        labels=labels,
        categories=categories,
        norms=norms,
        cosine_matrix=full_cos,
        component_cosines=comp_cos,
        trunk_ray_name=trunk_ray_name,
        trunk_cosines=trunk_cosines,
        aligned_pairs=aligned,
        orthogonal_pairs=orthogonal,
        conflicting_pairs=conflicting,
    )
