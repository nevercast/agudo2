"""PCA-subspace Ridge regression for behavioral & Elo trait vectors."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from interp.checkpoints import CheckpointRecord
from interp.manifold import WeightPCAResult
from interp.conflict import cosine_similarity_matrix

DEFAULT_TRAITS: tuple[str, ...] = (
    "high_air_pct",
    "aerial_touch_pct",
    "ko_first_touch_pct",
    "mean_boost",
    "demos_for_per_game",
    "slow_roller_goals_conceded",
    "1v1_chronos_wr",
    "1v1_ripple_wr",
    "1v1_elo",
    "2v2_elo",
    "3v3_elo",
)


@dataclass
class TraitFitResult:
    """Ridge regression trait vector in top-k PCA subspace with LOO-CV metrics."""

    trait_name: str
    n_samples: int
    n_components: int
    alpha: float
    r2_in_sample: float
    r2_loo_cv: float
    pearson_r_loo: float
    unit_dir_pca: np.ndarray     # [k]
    unit_dir_weight: np.ndarray  # [D]
    checkpoint_names: list[str]
    y_true: np.ndarray
    y_pred_loo: np.ndarray


@dataclass
class TraitMappingSummary:
    """Collection of trait fits, directional cosines, and raw metric correlations."""

    trait_names: list[str]
    fits: dict[str, TraitFitResult]
    cosine_matrix: np.ndarray       # [T, T] between trait unit vectors in PCA subspace
    metric_corr_matrix: np.ndarray  # [T, T] pairwise Pearson r of raw metrics
    metric_pair_n: np.ndarray       # [T, T] sample counts for raw metric pairs


def _fit_ridge_closed_form(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit standardized Ridge regression and return `(w_raw, intercept, x_mean, x_std)`."""
    x_mean = x_tr.mean(axis=0)
    x_std = np.maximum(x_tr.std(axis=0), 1e-8)
    y_mean = float(y_tr.mean())

    xs = (x_tr - x_mean) / x_std
    yc = y_tr - y_mean
    k = xs.shape[1]
    gram = xs.T @ xs + float(alpha) * np.eye(k, dtype=np.float64)
    w_std = np.linalg.solve(gram, xs.T @ yc)
    w_raw = w_std / x_std
    intercept = y_mean - float(np.dot(x_mean, w_raw))
    return w_raw, intercept, x_mean, x_std


def _loo_cv_ridge(
    z: np.ndarray,
    y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, float, float]:
    """Run strict leak-free LOO-CV Ridge and return `(y_pred_loo, r2_loo, pearson_r_loo)`."""
    n = z.shape[0]
    preds = np.empty(n, dtype=np.float64)
    idx_all = np.arange(n)

    for i in range(n):
        mask = idx_all != i
        w_raw, b, _, _ = _fit_ridge_closed_form(z[mask], y[mask], alpha)
        preds[i] = float(np.dot(z[i], w_raw) + b)

    ss_tot = float(np.sum((y - y.mean()) ** 2))
    ss_res = float(np.sum((y - preds) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    if np.std(preds) > 1e-12 and np.std(y) > 1e-12:
        r = float(np.corrcoef(y, preds)[0, 1])
    else:
        r = 0.0
    return preds, r2, r


def fit_single_trait(
    z_all: np.ndarray,
    y: np.ndarray,
    components: np.ndarray,
    trait_name: str,
    checkpoint_names: Sequence[str],
    *,
    alphas: Sequence[float] = (0.5, 1.0, 3.0, 10.0, 30.0, 100.0),
) -> TraitFitResult:
    """Fit Ridge in top-k PCA subspace for one scalar trait, tuning `alpha` by LOO-CV."""
    n, k = z_all.shape
    best_alpha = float(alphas[0])
    best_r2 = -np.inf
    best_preds = np.zeros_like(y)
    best_r = 0.0

    for alpha in alphas:
        preds, r2_loo, r_loo = _loo_cv_ridge(z_all, y, float(alpha))
        if r2_loo > best_r2:
            best_r2 = r2_loo
            best_alpha = float(alpha)
            best_preds = preds
            best_r = r_loo

    w_raw, b, _, _ = _fit_ridge_closed_form(z_all, y, best_alpha)
    in_preds = z_all @ w_raw + b
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2_in = 1.0 - (float(np.sum((y - in_preds) ** 2)) / ss_tot) if ss_tot > 1e-12 else 0.0

    w_norm = float(np.linalg.norm(w_raw))
    unit_pca = w_raw / w_norm if w_norm > 1e-12 else np.zeros(k, dtype=np.float64)
    unit_weight = unit_pca @ components[:k]
    uw_norm = float(np.linalg.norm(unit_weight))
    if uw_norm > 1e-12:
        unit_weight = unit_weight / uw_norm

    return TraitFitResult(
        trait_name=trait_name,
        n_samples=n,
        n_components=k,
        alpha=best_alpha,
        r2_in_sample=float(r2_in),
        r2_loo_cv=float(best_r2),
        pearson_r_loo=float(best_r),
        unit_dir_pca=unit_pca,
        unit_dir_weight=unit_weight,
        checkpoint_names=list(checkpoint_names),
        y_true=y.copy(),
        y_pred_loo=best_preds,
    )


def fit_trait_directions(
    pca_result: WeightPCAResult,
    records: Sequence[CheckpointRecord],
    *,
    trait_names: Sequence[str] = DEFAULT_TRAITS,
    k_components: int = 7,
    alphas: Sequence[float] = (0.5, 1.0, 3.0, 10.0, 30.0, 100.0),
    min_samples: int = 6,
) -> TraitMappingSummary:
    """Fit PCA-subspace Ridge trait vectors and compute pairwise directional cosines."""
    rec_by_name = {r.name: r for r in records}
    name_to_idx = {n: i for i, n in enumerate(pca_result.names)}
    k = min(int(k_components), pca_result.n_components)

    fits: dict[str, TraitFitResult] = {}
    valid_traits: list[str] = []

    for tname in trait_names:
        idxs: list[int] = []
        vals: list[float] = []
        cnames: list[str] = []
        for cname in pca_result.names:
            rec = rec_by_name.get(cname)
            if rec is None:
                continue
            val = rec.metrics.get(tname)
            if val is None or not np.isfinite(val):
                continue
            idxs.append(name_to_idx[cname])
            vals.append(float(val))
            cnames.append(cname)

        if len(vals) < min_samples:
            continue
        y = np.asarray(vals, dtype=np.float64)
        if np.std(y) < 1e-12:
            continue
        z = pca_result.coords[idxs, :k]
        # Avoid rank-deficient LOO when n <= k + 1
        k_eff = min(k, max(2, len(vals) - 2))
        fit = fit_single_trait(
            z[:, :k_eff],
            y,
            pca_result.components[:k_eff],
            tname,
            cnames,
            alphas=alphas,
        )
        fits[tname] = fit
        valid_traits.append(tname)

    t_cnt = len(valid_traits)
    # Pad unit_dir_pca to common k so cosine matrix works cleanly across k_eff
    max_k = max((fits[t].unit_dir_pca.size for t in valid_traits), default=k)
    dirs = np.zeros((t_cnt, max_k), dtype=np.float64)
    for i, tname in enumerate(valid_traits):
        u = fits[tname].unit_dir_pca
        dirs[i, : u.size] = u
    cos_mat = cosine_similarity_matrix(dirs)

    # Raw metric pairwise Pearson correlation matrix across all records
    corr_mat = np.eye(t_cnt, dtype=np.float64)
    pair_n = np.zeros((t_cnt, t_cnt), dtype=np.int64)
    for i, ti in enumerate(valid_traits):
        pair_n[i, i] = fits[ti].n_samples
        for j in range(i + 1, t_cnt):
            tj = valid_traits[j]
            xs: list[float] = []
            ys: list[float] = []
            for rec in records:
                vi = rec.metrics.get(ti)
                vj = rec.metrics.get(tj)
                if vi is not None and vj is not None and np.isfinite(vi) and np.isfinite(vj):
                    xs.append(float(vi))
                    ys.append(float(vj))
            pair_n[i, j] = len(xs)
            pair_n[j, i] = len(xs)
            if len(xs) >= 3 and np.std(xs) > 1e-12 and np.std(ys) > 1e-12:
                r = float(np.corrcoef(xs, ys)[0, 1])
            else:
                r = np.nan
            corr_mat[i, j] = r
            corr_mat[j, i] = r

    return TraitMappingSummary(
        trait_names=valid_traits,
        fits=fits,
        cosine_matrix=cos_mat,
        metric_corr_matrix=corr_mat,
        metric_pair_n=pair_n,
    )
