"""Weight-space Trajectory PCA (raw & filter-normalized) and Functional Policy Manifold."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from rl.eval.bots import ACTION_TABLE_90
from rl.zoo.bundle import load_checkpoint_bundle
from sim_core import make_sim_group

from interp.checkpoints import CheckpointRecord


@dataclass
class WeightPCAResult:
    """Result of weight-space Trajectory PCA over shared parameters."""

    names: list[str]
    ref_name: str
    normalized: bool
    n_params: int
    n_components: int
    explained_variance_ratio: np.ndarray  # [k]
    singular_values: np.ndarray           # [k]
    coords: np.ndarray                    # [M, k]
    components: np.ndarray                # [k, D]
    mean_delta: np.ndarray                # [D]
    dist_to_ref: np.ndarray               # [M]
    dist_to_origin: np.ndarray            # [M]
    off_manifold_residual_norm: np.ndarray  # [M]
    off_manifold_frac: np.ndarray         # [M]


@dataclass
class ProbeStateSet:
    """Real EntityObs probe states sampled from RocketSim rollouts."""

    entities: torch.Tensor      # [N, 42, 26] float32
    entity_mask: torch.Tensor   # [N, 42] uint8
    action_mask: torch.Tensor   # [N, 90] uint8
    mode_labels: list[str]      # length N ("1v1" or "2v2")
    sources: list[str]          # checkpoint names used to roll out states


@dataclass
class FunctionalManifoldResult:
    """Functional policy-output manifold over probe RocketSim states."""

    names: list[str]
    n_states: int
    n_actions: int
    probs: np.ndarray                 # [M, N, A] float64
    greedy_actions: np.ndarray        # [M, N] int64
    v_sparse: np.ndarray              # [M, N] float64
    action_pca_coords: np.ndarray     # [M, k]
    action_pca_evr: np.ndarray        # [k]
    value_pca_coords: np.ndarray      # [M, k]
    value_pca_evr: np.ndarray         # [k]
    jsd_matrix: np.ndarray            # [M, M] bits
    sym_kl_matrix: np.ndarray         # [M, M] nats
    top1_agreement: np.ndarray        # [M, M] in [0, 1]


def compute_filter_scales(
    ref_vec: np.ndarray,
    key_slices: Sequence[tuple[str, slice, tuple[int, ...]]],
    *,
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute Li et al. (2018) filter/tensor scale vector matching `ref_vec` shape.

    For >=2D weight matrices, each output row (axis 0) is scaled by its L2 norm;
    for 1D tensors (biases / RMSNorm weights), the full tensor L2 norm is used.
    """
    scales = np.ones_like(ref_vec, dtype=np.float64)
    for _key, slc, shape in key_slices:
        block = ref_vec[slc].reshape(shape)
        if block.ndim >= 2:
            flat_rows = block.reshape(shape[0], -1)
            row_norms = np.linalg.norm(flat_rows, axis=1, keepdims=True)
            row_norms = np.maximum(row_norms, eps)
            scale_block = np.broadcast_to(row_norms, flat_rows.shape).reshape(shape)
            scales[slc] = scale_block.reshape(-1)
        else:
            tnorm = max(float(np.linalg.norm(block)), eps)
            scales[slc] = tnorm
    return scales


def _svd_pca(
    matrix: np.ndarray,
    n_components: int,
    *,
    already_centered: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run exact float64 centered thin SVD on `[M, D]` matrix (via fast Gram `eigh` when `M << D`)."""
    x = np.asarray(matrix, dtype=np.float64)
    m, d = x.shape
    if already_centered:
        centered = x
    else:
        mean = x.mean(axis=0, keepdims=True)
        centered = x - mean

    if m * 2 < d and m > 1:
        ct = torch.from_numpy(np.ascontiguousarray(centered))
        gram = (ct @ ct.T).numpy()
        gram = 0.5 * (gram + gram.T)
        eigvals, eigvecs = np.linalg.eigh(gram)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        u = eigvecs[:, order]
        s = np.sqrt(eigvals)
        k_max = min(int(n_components), m, d)
        valid = s[:k_max] > 1e-12
        vt = np.zeros((k_max, d), dtype=np.float64)
        if valid.any():
            u_sub = torch.from_numpy(np.ascontiguousarray(u[:, :k_max][:, valid].T))
            vt_valid = (u_sub @ ct).numpy() / s[:k_max][valid, None]
            row_n = np.linalg.norm(vt_valid, axis=1, keepdims=True)
            vt[valid] = vt_valid / np.maximum(row_n, 1e-12)
        var_all = eigvals / max(m - 1, 1)
        total_var = float(var_all.sum())
        evr_all = var_all / total_var if total_var > 0.0 else np.zeros_like(var_all)
        u_k = u[:, :k_max]
        s_k = s[:k_max]
        evr_k = evr_all[:k_max]
    else:
        u_full, s_full, vt_full = np.linalg.svd(centered, full_matrices=False)
        k_max = min(int(n_components), vt_full.shape[0], m, d)
        var_all = (s_full ** 2) / max(m - 1, 1)
        total_var = float(var_all.sum())
        evr_all = var_all / total_var if total_var > 0.0 else np.zeros_like(var_all)
        u_k = u_full[:, :k_max]
        s_k = s_full[:k_max]
        vt = vt_full[:k_max]
        evr_k = evr_all[:k_max]

    # Deterministic sign convention: largest-magnitude element of each right vector is positive.
    for j in range(vt.shape[0]):
        idx = int(np.argmax(np.abs(vt[j])))
        if vt[j, idx] < 0.0:
            vt[j] *= -1.0
            u_k[:, j] *= -1.0

    coords = u_k * s_k
    return coords, vt, evr_k, s_k


def compute_weight_pca(
    param_matrix: np.ndarray,
    names: Sequence[str],
    key_slices: Sequence[tuple[str, slice, tuple[int, ...]]],
    *,
    ref_name: str | None = "t2_27_ctrl",
    normalized: bool = False,
    n_components: int = 12,
) -> WeightPCAResult:
    """Compute Weight-Space Trajectory PCA on `[M, D]` shared-parameter matrix."""
    m, d = param_matrix.shape
    name_list = list(names)

    if ref_name is not None and ref_name in name_list:
        ref_idx = name_list.index(ref_name)
        ref_vec = np.asarray(param_matrix[ref_idx], dtype=np.float64).copy()
        resolved_ref = ref_name
    else:
        ref_vec = np.asarray(param_matrix, dtype=np.float64).mean(axis=0)
        resolved_ref = "centroid"

    # Compute row norms and deltas in-place to minimize peak RAM on 2.4M-D matrices
    dist_to_origin = np.linalg.norm(param_matrix, axis=1).astype(np.float64)
    work = np.empty((m, d), dtype=np.float64)
    np.subtract(param_matrix, ref_vec[None, :], out=work, dtype=np.float64)
    if normalized:
        scales = compute_filter_scales(ref_vec, key_slices)
        work /= scales[None, :]

    dist_to_ref = np.linalg.norm(work, axis=1)

    mean_delta = work.mean(axis=0)
    work -= mean_delta[None, :]
    coords, components, evr, sv = _svd_pca(work, n_components=n_components, already_centered=True)

    # Exact residual norm by orthogonality of PCA components (avoids allocating [M, D] residual):
    # ||c_i - P_k c_i||_2^2 = ||c_i||_2^2 - ||coords_i||_2^2
    cen_sq = np.sum(work * work, axis=1)
    coord_sq = np.sum(coords * coords, axis=1)
    res_norm = np.sqrt(np.maximum(cen_sq - coord_sq, 0.0))
    cen_norm = np.sqrt(np.maximum(cen_sq, 0.0))
    res_frac = np.where(cen_norm > 1e-12, res_norm / np.maximum(cen_norm, 1e-12), 0.0)

    return WeightPCAResult(
        names=name_list,
        ref_name=resolved_ref,
        normalized=bool(normalized),
        n_params=int(d),
        n_components=int(coords.shape[1]),
        explained_variance_ratio=evr,
        singular_values=sv,
        coords=coords,
        components=components,
        mean_delta=mean_delta,
        dist_to_ref=dist_to_ref,
        dist_to_origin=dist_to_origin,
        off_manifold_residual_norm=res_norm,
        off_manifold_frac=res_frac,
    )


@torch.inference_mode()
def sample_probe_states(
    bundle_paths: Sequence[str | Path],
    *,
    n_1v1: int = 256,
    n_2v2: int = 256,
    seed: int = 2026,
    warmup_steps: int = 12,
    stride: int = 8,
    repo_root: str | Path = ".",
) -> ProbeStateSet:
    """Sample real `EntityObs` probe states from `1v1` and `2v2` RocketSim rollouts."""
    if not bundle_paths:
        raise ValueError("sample_probe_states requires at least one checkpoint bundle path.")

    root = Path(repo_root).resolve()
    models = []
    sources: list[str] = []
    for bp in bundle_paths:
        mdl, _meta, _ = load_checkpoint_bundle(bp, device="cpu", load_train_state=False)
        mdl.eval()
        models.append(mdl)
        sources.append(Path(bp).name)

    action_table = torch.from_numpy(ACTION_TABLE_90.copy())
    ents_all: list[torch.Tensor] = []
    emask_all: list[torch.Tensor] = []
    amask_all: list[torch.Tensor] = []
    mode_labels: list[str] = []

    def _collect_mode(team_size: int, target_n: int, mode_tag: str, mode_seed: int) -> None:
        if target_n <= 0:
            return
        num_arenas = 16
        grp, buf = make_sim_group(
            num_arenas=num_arenas,
            team_size=team_size,
            base_seed=mode_seed,
            num_threads=4,
            tick_skip=8,
            action_delay=7,
            no_touch_seconds=12.0,
            max_episode_seconds=120.0,
            collision_meshes_dir=root / "assets",
            pin_memory=False,
            use_direct_controls=True,
        )
        try:
            grp.reset_all()
            collected = 0
            step_idx = 0
            gen = torch.Generator(device="cpu").manual_seed(mode_seed + 17)
            p_per_arena = 2 * team_size
            blue_mdl = models[0]
            orange_mdl = models[1 % len(models)]

            while collected < target_n:
                ent = buf.entities.clone()
                em = buf.entity_mask.clone()
                am = buf.action_mask.clone()

                if step_idx >= warmup_steps and (step_idx - warmup_steps) % stride == 0:
                    need = target_n - collected
                    take = min(need, ent.shape[0])
                    # Subsample evenly across arenas/players for diversity
                    perm = torch.randperm(ent.shape[0], generator=gen)[:take]
                    ents_all.append(ent[perm])
                    emask_all.append(em[perm])
                    amask_all.append(am[perm])
                    mode_labels.extend([mode_tag] * take)
                    collected += take

                # Assign alternating models to Blue vs Orange players
                blue_mask = torch.zeros(ent.shape[0], dtype=torch.bool)
                for a in range(num_arenas):
                    blue_mask[a * p_per_arena : a * p_per_arena + team_size] = True

                grp.step_first_half_async()
                ctrls = torch.empty((ent.shape[0], 8), dtype=torch.float32)
                for side_mask, mdl in ((blue_mask, blue_mdl), (~blue_mask, orange_mdl)):
                    if not side_mask.any():
                        continue
                    logits = mdl.actor_logits(
                        ent[side_mask], em[side_mask], am[side_mask]
                    )
                    probs = torch.softmax(logits.float() / 0.5, dim=-1)
                    act_idx = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
                    ctrls[side_mask] = action_table[act_idx]

                grp.sync()
                buf.controls.copy_(ctrls)
                grp.step_second_half_async()
                grp.sync()
                step_idx += 1
        finally:
            del grp

    _collect_mode(1, int(n_1v1), "1v1", int(seed))
    _collect_mode(2, int(n_2v2), "2v2", int(seed) + 1000)

    return ProbeStateSet(
        entities=torch.cat(ents_all, dim=0),
        entity_mask=torch.cat(emask_all, dim=0),
        action_mask=torch.cat(amask_all, dim=0),
        mode_labels=mode_labels,
        sources=sources,
    )


def compute_pairwise_divergences(
    probs: np.ndarray,
    greedy_actions: np.ndarray,
    *,
    action_mask: np.ndarray | None = None,
    eps: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `[M, M]` mean JSD (bits), symmetric KL (nats), and top-1 agreement."""
    p = np.asarray(probs, dtype=np.float64)
    m, n, a = p.shape
    acts = np.asarray(greedy_actions, dtype=np.int64)

    # Vectorized top-1 agreement
    agree = (acts[:, None, :] == acts[None, :, :]).mean(axis=-1).astype(np.float64)
    agree = 0.5 * (agree + agree.T)
    np.fill_diagonal(agree, 1.0)

    # Smooth legal probabilities slightly for KL stability while preserving zero on illegal actions
    if action_mask is not None:
        legal = np.asarray(action_mask, dtype=np.float64)
        legal_cnt = np.maximum(legal.sum(axis=-1, keepdims=True), 1.0)
        p_smooth = p * (1.0 - eps) + (eps / legal_cnt) * legal[None, :, :]
    else:
        p_smooth = p * (1.0 - eps) + (eps / float(a))

    log_p = np.where(p_smooth > 0.0, np.log(np.maximum(p_smooth, 1e-30)), 0.0)
    ent = -np.sum(p_smooth * log_p, axis=-1).mean(axis=-1)  # [M] nats

    # Cross-entropy CE[i, j] = -(1/N) sum_{n,a} P_i log P_j via single matmul
    p_flat = np.ascontiguousarray(p_smooth.reshape(m, n * a))
    lp_flat = np.ascontiguousarray(log_p.reshape(m, n * a))
    ce = -(torch.from_numpy(p_flat) @ torch.from_numpy(lp_flat).T).numpy() / float(max(n, 1))
    kl = np.maximum(ce - ent[:, None], 0.0)
    sym_kl = 0.5 * (kl + kl.T)
    np.fill_diagonal(sym_kl, 0.0)

    jsd = np.zeros((m, m), dtype=np.float64)
    inv_ln2 = 1.0 / np.log(2.0)
    for i in range(m - 1):
        mid = 0.5 * (p_smooth[i : i + 1] + p_smooth[i + 1 :])
        log_mid = np.where(mid > 0.0, np.log(np.maximum(mid, 1e-30)), 0.0)
        h_mid = -np.sum(mid * log_mid, axis=-1).mean(axis=-1)
        row_jsd = np.maximum((h_mid - 0.5 * (ent[i] + ent[i + 1 :])) * inv_ln2, 0.0)
        jsd[i, i + 1 :] = row_jsd
        jsd[i + 1 :, i] = row_jsd

    return jsd, sym_kl, agree


@torch.inference_mode()
def compute_functional_manifold(
    records: Sequence[CheckpointRecord],
    probe_states: ProbeStateSet,
    *,
    device: str = "cpu",
    batch_size: int = 256,
    n_components: int = 10,
) -> FunctionalManifoldResult:
    """Evaluate checkpoints on probe states and compute functional policy/value PCA + JSD."""
    ent = probe_states.entities.to(device=device, dtype=torch.float32)
    em = probe_states.entity_mask.to(device=device)
    am = probe_states.action_mask.to(device=device)
    n_states = int(ent.shape[0])
    n_actions = int(am.shape[1])

    all_probs: list[np.ndarray] = []
    all_acts: list[np.ndarray] = []
    all_vals: list[np.ndarray] = []
    names: list[str] = []

    for rec in records:
        mdl, _meta, _ = load_checkpoint_bundle(rec.path, device=device, load_train_state=False)
        mdl.eval()
        p_chunks: list[np.ndarray] = []
        a_chunks: list[np.ndarray] = []
        v_chunks: list[np.ndarray] = []

        for s in range(0, n_states, batch_size):
            e_b = ent[s : s + batch_size]
            em_b = em[s : s + batch_size]
            am_b = am[s : s + batch_size]
            logits = mdl.actor_logits(e_b, em_b, am_b).float()
            logits = logits.masked_fill(~am_b.bool(), -1e9)
            probs = torch.softmax(logits.double(), dim=-1)
            acts = logits.argmax(dim=-1)
            v_sparse, _ = mdl.critic_values(e_b, em_b)

            p_chunks.append(probs.cpu().numpy())
            a_chunks.append(acts.cpu().numpy())
            v_chunks.append(v_sparse.float().cpu().numpy().astype(np.float64))

        names.append(rec.name)
        all_probs.append(np.concatenate(p_chunks, axis=0))
        all_acts.append(np.concatenate(a_chunks, axis=0))
        all_vals.append(np.concatenate(v_chunks, axis=0))

    probs_arr = np.stack(all_probs, axis=0)   # [M, N, A]
    acts_arr = np.stack(all_acts, axis=0)     # [M, N]
    vals_arr = np.stack(all_vals, axis=0)     # [M, N]

    m = len(names)
    act_coords, _act_comp, act_evr, _ = _svd_pca(
        probs_arr.reshape(m, n_states * n_actions), n_components=n_components
    )
    val_coords, _val_comp, val_evr, _ = _svd_pca(vals_arr, n_components=n_components)

    jsd, sym_kl, agree = compute_pairwise_divergences(
        probs_arr, acts_arr, action_mask=probe_states.action_mask.cpu().numpy()
    )

    return FunctionalManifoldResult(
        names=names,
        n_states=n_states,
        n_actions=n_actions,
        probs=probs_arr,
        greedy_actions=acts_arr,
        v_sparse=vals_arr,
        action_pca_coords=act_coords,
        action_pca_evr=act_evr,
        value_pca_coords=val_coords,
        value_pca_evr=val_evr,
        jsd_matrix=jsd,
        sym_kl_matrix=sym_kl,
        top1_agreement=agree,
    )
