"""Model merging recipes: DARE (Yu et al. 2024), TIES-Merging (Yadav et al. 2023), and Block-Wise Merge (Akiba et al. 2024)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from rl.models import ActorCriticEntityTx
from rl.zoo.bundle import BundleMeta, load_checkpoint_bundle, save_checkpoint_bundle

from interp.merge_search.blocks import BlockPartition, TaskVectorCatalog


def dare_sparsify_vector(
    delta: np.ndarray,
    drop_rate: float,
    uniform_draws: np.ndarray,
) -> np.ndarray:
    """Apply DARE (Yu et al., ICML 2024) Bernoulli drop + expectation-preserving 1/(1-p) rescale.

    Using pre-drawn `uniform_draws ~ Uniform(0, 1)^D` (Common Random Numbers) keeps the
    mapping deterministic and variance-reduced during evolutionary optimization.
    """
    p = float(drop_rate)
    if p <= 0.0:
        return np.asarray(delta, dtype=np.float64).copy()
    if p >= 1.0:
        raise ValueError(f"DARE drop_rate must be in [0, 1), got {p}")
    keep = uniform_draws >= p
    out = np.zeros_like(delta, dtype=np.float64)
    scale = 1.0 / (1.0 - p)
    out[keep] = delta[keep] * scale
    return out


def trim_by_magnitude(vec: np.ndarray, keep_frac: float) -> np.ndarray:
    """TIES Step 1 (Yadav et al., NeurIPS 2023): retain top `keep_frac` entries by |value|."""
    kf = float(keep_frac)
    if kf >= 1.0:
        return np.asarray(vec, dtype=np.float64).copy()
    if kf <= 0.0:
        return np.zeros_like(vec, dtype=np.float64)
    n = int(vec.size)
    if n == 0:
        return vec.copy()
    k = max(1, min(n, int(np.ceil(kf * n))))
    if k == n:
        return vec.copy()
    abs_v = np.abs(vec)
    # Partition around the (n - k)-th smallest magnitude so exactly k largest magnitudes survive.
    thresh_idx = n - k
    thresh = float(np.partition(abs_v, thresh_idx)[thresh_idx])
    out = np.zeros_like(vec, dtype=np.float64)
    above = abs_v > thresh
    out[above] = vec[above]
    remaining = k - int(np.count_nonzero(above))
    if remaining > 0:
        ties_idx = np.flatnonzero(abs_v == thresh)[:remaining]
        out[ties_idx] = vec[ties_idx]
    return out


def ties_merge_vectors(
    deltas: np.ndarray,
    weights: np.ndarray,
    *,
    trim_keep_frac: float = 1.0,
    output_scale: float | None = None,
) -> np.ndarray:
    """TIES-Merging (Yadav et al., NeurIPS 2023) over `[T, D]` deltas with weights `[T]`.

    Steps:
      1) Trim each task vector to top `trim_keep_frac` by magnitude.
      2) Elect coordinate-wise sign `gamma_m = sgn(sum_t w_t * tau_hat_{t,m})`.
      3) Disjoint merge over agreeing vectors `A_m = {t : sgn(w_t * tau_hat_{t,m}) == gamma_m}`:
           Delta_m = lambda * (sum_{t in A_m} w_t * tau_hat_{t,m}) / (sum_{t in A_m} |w_t|)
         where `lambda = sum_t |w_t|` by default (reducing identically to linear soup when all
         task signs agree and `trim_keep_frac == 1.0`).
    """
    t_cnt, dim = deltas.shape
    if weights.shape != (t_cnt,):
        raise ValueError(f"Expected weights shape ({t_cnt},), got {weights.shape}")
    if dim == 0 or t_cnt == 0:
        return np.zeros((dim,), dtype=np.float64)

    trimmed = np.stack(
        [trim_by_magnitude(deltas[t], trim_keep_frac) for t in range(t_cnt)],
        axis=0,
    )  # [T, D]

    w = np.asarray(weights, dtype=np.float64)[:, None]  # [T, 1]
    signed_contrib = w * trimmed                       # [T, D]
    total_vote = np.sum(signed_contrib, axis=0)        # [D]
    elected_sign = np.sign(total_vote)                 # [D] in {-1, 0, +1}

    agree = (np.sign(signed_contrib) == elected_sign[None, :]) & (elected_sign[None, :] != 0.0) & (trimmed != 0.0)
    agree_num = np.sum(np.where(agree, signed_contrib, 0.0), axis=0)
    agree_den = np.sum(np.where(agree, np.abs(w), 0.0), axis=0)

    lam = float(np.sum(np.abs(weights))) if output_scale is None else float(output_scale)
    merged = np.zeros((dim,), dtype=np.float64)
    valid = agree_den > 1e-12
    merged[valid] = lam * (agree_num[valid] / agree_den[valid])
    return merged


@dataclass(frozen=True)
class MergeSearchSpace:
    """Parameterization mapping flat CMA-ES genome `x in R^d` to per-block merge recipe."""

    recipe_kind: str                   # "block_dare_ties" | "block_linear_soup"
    num_blocks: int
    num_tasks: int
    weight_bounds: tuple[float, float] = (-0.75, 1.50)
    dare_bounds: tuple[float, float] = (0.0, 0.85)
    trim_bounds: tuple[float, float] = (0.20, 1.00)

    @property
    def dim(self) -> int:
        w_dim = self.num_blocks * self.num_tasks
        if self.recipe_kind == "block_linear_soup":
            return w_dim
        if self.recipe_kind == "block_dare_ties":
            return w_dim + self.num_tasks + 1
        raise ValueError(f"Unsupported recipe_kind: {self.recipe_kind!r}")

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        w_dim = self.num_blocks * self.num_tasks
        lo = [np.full((w_dim,), self.weight_bounds[0], dtype=np.float64)]
        hi = [np.full((w_dim,), self.weight_bounds[1], dtype=np.float64)]
        if self.recipe_kind == "block_dare_ties":
            lo.append(np.full((self.num_tasks,), self.dare_bounds[0], dtype=np.float64))
            hi.append(np.full((self.num_tasks,), self.dare_bounds[1], dtype=np.float64))
            lo.append(np.array([self.trim_bounds[0]], dtype=np.float64))
            hi.append(np.array([self.trim_bounds[1]], dtype=np.float64))
        return np.concatenate(lo), np.concatenate(hi)

    def decode(self, x: np.ndarray) -> dict[str, Any]:
        arr = np.asarray(x, dtype=np.float64).reshape(-1)
        if arr.size != self.dim:
            raise ValueError(f"Expected genome dim {self.dim}, got {arr.size}")
        lo, hi = self.bounds()
        arr = np.clip(arr, lo, hi)
        w_dim = self.num_blocks * self.num_tasks
        weights = arr[:w_dim].reshape(self.num_blocks, self.num_tasks)
        if self.recipe_kind == "block_linear_soup":
            return {
                "recipe_kind": self.recipe_kind,
                "block_weights": weights,
                "dare_drop_rates": np.zeros(self.num_tasks, dtype=np.float64),
                "trim_keep_frac": 1.0,
            }
        dare_p = arr[w_dim : w_dim + self.num_tasks]
        trim_k = float(arr[w_dim + self.num_tasks])
        return {
            "recipe_kind": self.recipe_kind,
            "block_weights": weights,
            "dare_drop_rates": dare_p,
            "trim_keep_frac": trim_k,
        }

    def encode_uniform_soup(
        self,
        task_weights: Sequence[float],
        *,
        dare_drop_rates: Sequence[float] | None = None,
        trim_keep_frac: float = 1.0,
    ) -> np.ndarray:
        """Build a warm-start genome repeating `task_weights` across all blocks."""
        tw = np.asarray(task_weights, dtype=np.float64)
        if tw.shape != (self.num_tasks,):
            raise ValueError(f"Expected {self.num_tasks} task_weights, got {tw.shape}")
        w_mat = np.tile(tw[None, :], (self.num_blocks, 1)).reshape(-1)
        if self.recipe_kind == "block_linear_soup":
            parts = [w_mat]
        else:
            dp = (
                np.zeros(self.num_tasks, dtype=np.float64)
                if dare_drop_rates is None
                else np.asarray(dare_drop_rates, dtype=np.float64)
            )
            parts = [w_mat, dp, np.array([float(trim_keep_frac)], dtype=np.float64)]
        lo, hi = self.bounds()
        return np.clip(np.concatenate(parts), lo, hi)


def generate_dare_crn_masks(
    num_tasks: int,
    total_dim: int,
    *,
    seed: int = 20261216,
) -> np.ndarray:
    """Pre-draw `[T, D]` Uniform(0,1) Common Random Numbers for deterministic DARE evaluation."""
    rng = np.random.default_rng(int(seed))
    return rng.random((int(num_tasks), int(total_dim)), dtype=np.float64)


def synthesize_actor_vector(
    catalog: TaskVectorCatalog,
    space: MergeSearchSpace,
    genome: np.ndarray,
    *,
    dare_crn_uniforms: np.ndarray | None = None,
) -> np.ndarray:
    """Apply decoded block-wise merge recipe to produce a `[D]` float64 actor parameter vector."""
    decoded = space.decode(genome)
    w_mat: np.ndarray = decoded["block_weights"]        # [B, T]
    dare_p: np.ndarray = decoded["dare_drop_rates"]     # [T]
    trim_k: float = float(decoded["trim_keep_frac"])

    if decoded["recipe_kind"] == "block_dare_ties" and np.any(dare_p > 0.0):
        if dare_crn_uniforms is None:
            raise ValueError("dare_crn_uniforms must be supplied when DARE drop_rate > 0")
        sparsified = np.stack(
            [
                dare_sparsify_vector(catalog.task_vectors[t], dare_p[t], dare_crn_uniforms[t])
                for t in range(catalog.num_tasks)
            ],
            axis=0,
        )
    else:
        sparsified = catalog.task_vectors

    out = catalog.base_vector.copy()
    part: BlockPartition = catalog.partition
    for b_idx, blk in enumerate(part.blocks):
        idx = blk.indices
        wb = w_mat[b_idx]
        if decoded["recipe_kind"] == "block_linear_soup":
            delta_b = wb @ sparsified[:, idx]
        else:
            delta_b = ties_merge_vectors(
                sparsified[:, idx],
                wb,
                trim_keep_frac=trim_k,
            )
        out[idx] = catalog.base_vector[idx] + delta_b
    return out


def apply_actor_vector_to_model(
    model: ActorCriticEntityTx,
    actor_vector: np.ndarray,
    key_slices: Sequence[tuple[str, slice, tuple[int, ...]]],
    *,
    base_state_dict: dict[str, torch.Tensor] | None = None,
) -> None:
    """Patch `actor_trunk.*` + `actor_head.*` weights on an in-memory model with zero disk I/O."""
    sd = base_state_dict if base_state_dict is not None else {k: v.clone() for k, v in model.state_dict().items()}
    patched = dict(sd)
    for key, slc, shape in key_slices:
        ref = patched[key]
        arr = np.asarray(actor_vector[slc], dtype=np.float32).reshape(shape)
        t = torch.from_numpy(arr).to(device=ref.device, dtype=ref.dtype)
        patched[key] = t
    model.load_state_dict(patched, strict=True)


def materialize_merged_bundle(
    base_bundle_dir: str | Path,
    actor_vector: np.ndarray,
    key_slices: Sequence[tuple[str, slice, tuple[int, ...]]],
    out_dir: str | Path,
    *,
    run_name: str,
    recipe_metadata: dict[str, Any] | None = None,
) -> tuple[Path, BundleMeta]:
    """Write a SHA-256 verified checkpoint bundle (`weights.pt` + `meta.json`, no `train_state.pt`)."""
    model, base_meta, _ = load_checkpoint_bundle(base_bundle_dir, device="cpu", load_train_state=False)
    apply_actor_vector_to_model(model, actor_vector, key_slices)
    dst = Path(out_dir).resolve()
    meta = save_checkpoint_bundle(
        dst,
        model,
        step=base_meta.step,
        iteration=base_meta.iteration,
        run_name=run_name,
        parent_policy_hash=base_meta.policy_hash,
    )
    if recipe_metadata is not None:
        import json

        (dst / "merge_recipe.json").write_text(
            json.dumps(recipe_metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return dst, meta
