"""McGrath et al.-style linear concept probing of EntityTx actor_trunk vs critic_trunk."""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from rl.eval.behavioral_metrics import GOAL_Y, SUPERSONIC_SPEED, UU_PER_SEC_TO_KPH
from rl.eval.bots import ACTION_TABLE_90
from rl.models import ActorCriticEntityTx
from rl.zoo.bundle import load_checkpoint_bundle
from sim_core import make_sim_group

from interp.manifold import ProbeStateSet
from interp.plots import _apply_style

LAYER_SPECS: tuple[tuple[str, str, str], ...] = (
    ("blocks.0", "actor_trunk.blocks.0", "critic_trunk.blocks.0"),
    ("blocks.1", "actor_trunk.blocks.1", "critic_trunk.blocks.1"),
    ("blocks.2", "actor_trunk.blocks.2", "critic_trunk.blocks.2"),
    ("pool_norm", "actor_trunk.pool_norm", "critic_trunk.pool_norm"),
)

REGRESSION_TARGETS: tuple[str, ...] = (
    "ball_height_z",
    "ball_speed",
    "ego_boost",
    "boost_diff",
    "ego_dist_to_ball",
    "opp_dist_to_ball",
    "ball_dist_to_own_goal",
)

BINARY_TARGETS: tuple[str, ...] = (
    "first_to_ball",
    "aerial_ball",
    "ego_airborne",
    "ball_moving_to_own_goal",
    "slow_roller_danger",
    "demo_risk",
)

DEFAULT_PROBE_ALPHAS: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0, 10000.0)


@dataclass
class LabeledProbeSet:
    """RocketSim EntityObs probe states paired with exact ArenaState physics/tactical labels."""

    probes: ProbeStateSet
    regression: dict[str, np.ndarray]  # name -> [N] float64
    binary: dict[str, np.ndarray]      # name -> [N] int64 in {0, 1}
    positive_rates: dict[str, float]


@dataclass
class ProbeScore:
    """5-fold CV linear probe result for one (model, layer, branch, concept) tuple."""

    model_name: str
    layer: str
    branch: str   # "actor" | "critic"
    concept: str
    kind: str     # "regression" | "binary"
    alpha: float
    r2_cv: float | None = None
    pearson_r: float | None = None
    balanced_acc: float | None = None
    auroc: float | None = None
    accuracy: float | None = None
    pos_rate: float | None = None


@dataclass
class ConceptProbeReport:
    """Full actor_trunk vs critic_trunk linear concept probing report."""

    model_names: list[str]
    n_states: int
    n_1v1: int
    n_2v2: int
    positive_rates: dict[str, float]
    scores: list[ProbeScore]


def _dist3(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _hypot3(v: Sequence[float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def extract_arena_labels(
    state: dict[str, Any],
    player_idx: int,
) -> tuple[dict[str, float], dict[str, int]] | None:
    """Extract exact regression & binary tactical/physics labels from an ArenaState dict.

    Returns ``None`` if the ego car is currently demoed or has no opponents.
    """
    cars = state["cars"]
    if player_idx < 0 or player_idx >= len(cars):
        return None
    ego = cars[player_idx]
    if bool(ego.get("is_demoed", False)):
        return None

    ego_team = 0 if int(ego["team"]) == 0 else 1
    opps = [c for c in cars if (0 if int(c["team"]) == 0 else 1) != ego_team]
    if not opps:
        return None
    alive_opps = [c for c in opps if not bool(c.get("is_demoed", False))] or opps

    ball = state["ball"]
    b_pos = ball["pos"]
    b_vel = ball["vel"]
    b_speed = _hypot3(b_vel)

    ego_pos = ego["pos"]
    ego_boost = float(ego.get("boost", 0.0))
    nearest_opp_ego = min(alive_opps, key=lambda c: _dist3(c["pos"], ego_pos))
    opp_boost = float(nearest_opp_ego.get("boost", 0.0))

    ego_d_ball = _dist3(ego_pos, b_pos)
    opp_d_ball = min(_dist3(c["pos"], b_pos) for c in alive_opps)
    own_goal_y = -GOAL_Y if ego_team == 0 else GOAL_Y
    b_d_own_goal = _dist3(b_pos, (0.0, own_goal_y, 0.0))

    # Team 0 (Blue) defends -Y; Team 1 (Orange) defends +Y.
    v_toward_own = (-float(b_vel[1])) if ego_team == 0 else float(b_vel[1])
    b_speed_kph = b_speed * UU_PER_SEC_TO_KPH
    opp_speed = _hypot3(nearest_opp_ego["vel"])
    opp_d_ego = _dist3(nearest_opp_ego["pos"], ego_pos)

    reg = {
        "ball_height_z": float(b_pos[2]),
        "ball_speed": float(b_speed),
        "ego_boost": ego_boost,
        "boost_diff": ego_boost - opp_boost,
        "ego_dist_to_ball": float(ego_d_ball),
        "opp_dist_to_ball": float(opp_d_ball),
        "ball_dist_to_own_goal": float(b_d_own_goal),
    }
    binary = {
        "first_to_ball": int(ego_d_ball < opp_d_ball),
        "aerial_ball": int(float(b_pos[2]) > 350.0),
        "ego_airborne": int((not bool(ego.get("is_on_ground", True))) and float(ego_pos[2]) > 150.0),
        "ball_moving_to_own_goal": int(v_toward_own > 100.0),
        "slow_roller_danger": int(
            float(b_pos[2]) < 200.0
            and b_d_own_goal < 3200.0
            and v_toward_own > 10.0
            and b_speed_kph < 65.0
        ),
        "demo_risk": int(opp_speed >= SUPERSONIC_SPEED and opp_d_ego < 2000.0),
    }
    return reg, binary


@torch.inference_mode()
def collect_labeled_probe_states(
    bundle_paths: Sequence[str | Path],
    *,
    n_1v1: int = 1000,
    n_2v2: int = 1000,
    seed: int = 2026,
    warmup_steps: int = 12,
    stride: int = 8,
    repo_root: str | Path = ".",
) -> LabeledProbeSet:
    """Roll out RocketSim 1v1 + 2v2 matches and collect EntityObs states + ArenaState labels."""
    if not bundle_paths:
        raise ValueError("collect_labeled_probe_states requires at least one bundle path.")

    root = Path(repo_root).resolve()
    models: list[ActorCriticEntityTx] = []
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
    reg_acc: dict[str, list[float]] = {k: [] for k in REGRESSION_TARGETS}
    bin_acc: dict[str, list[int]] = {k: [] for k in BINARY_TARGETS}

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
            blue_mask = torch.zeros(num_arenas * p_per_arena, dtype=torch.bool)
            for a in range(num_arenas):
                blue_mask[a * p_per_arena : a * p_per_arena + team_size] = True

            while collected < target_n:
                ent = buf.entities.clone()
                em = buf.entity_mask.clone()
                am = buf.action_mask.clone()

                if step_idx >= warmup_steps and (step_idx - warmup_steps) % stride == 0:
                    arena_states = [grp.get_arena_state(a) for a in range(num_arenas)]
                    keep_indices: list[int] = []
                    for flat_idx in torch.randperm(ent.shape[0], generator=gen).tolist():
                        a_idx, lp = divmod(flat_idx, p_per_arena)
                        extracted = extract_arena_labels(arena_states[a_idx], lp)
                        if extracted is None:
                            continue
                        reg_d, bin_d = extracted
                        for k in REGRESSION_TARGETS:
                            reg_acc[k].append(reg_d[k])
                        for k in BINARY_TARGETS:
                            bin_acc[k].append(bin_d[k])
                        keep_indices.append(flat_idx)
                        collected += 1
                        if collected >= target_n:
                            break
                    if keep_indices:
                        idx_t = torch.tensor(keep_indices, dtype=torch.long)
                        ents_all.append(ent[idx_t])
                        emask_all.append(em[idx_t])
                        amask_all.append(am[idx_t])
                        mode_labels.extend([mode_tag] * len(keep_indices))

                grp.step_first_half_async()
                ctrls = torch.empty((ent.shape[0], 8), dtype=torch.float32)
                for side_mask, mdl in ((blue_mask, blue_mdl), (~blue_mask, orange_mdl)):
                    if not side_mask.any():
                        continue
                    logits = mdl.actor_logits(ent[side_mask], em[side_mask], am[side_mask])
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

    probes = ProbeStateSet(
        entities=torch.cat(ents_all, dim=0),
        entity_mask=torch.cat(emask_all, dim=0),
        action_mask=torch.cat(amask_all, dim=0),
        mode_labels=mode_labels,
        sources=sources,
    )
    reg_np = {k: np.asarray(v, dtype=np.float64) for k, v in reg_acc.items()}
    bin_np = {k: np.asarray(v, dtype=np.int64) for k, v in bin_acc.items()}
    pos_rates = {k: float(v.mean()) if v.size else 0.0 for k, v in bin_np.items()}
    return LabeledProbeSet(
        probes=probes,
        regression=reg_np,
        binary=bin_np,
        positive_rates=pos_rates,
    )


def _pool_block_activation(
    act: torch.Tensor,
    dyn_mask: torch.Tensor,
) -> torch.Tensor:
    """Pool `[B, 8, D]` token activations into `[B, 4*D]` matching EntityTxTrunk."""
    if act.ndim == 2:
        return act.float()
    valid_f = dyn_mask[:, : act.shape[1]].bool().unsqueeze(-1).float()
    denom = valid_f.sum(dim=1).clamp_min(1.0)
    mean_pool = (act.float() * valid_f).sum(dim=1) / denom
    return torch.cat([act[:, 0].float(), act[:, 1].float(), act[:, 7].float(), mean_pool], dim=-1)


@torch.inference_mode()
def extract_trunk_activations(
    model: ActorCriticEntityTx,
    probes: ProbeStateSet,
    *,
    batch_size: int = 256,
    device: str = "cpu",
    layer_specs: Sequence[tuple[str, str, str]] | None = None,
) -> dict[str, np.ndarray]:
    """Run forward hooks across actor_trunk and critic_trunk layers and return float64 arrays."""
    model.eval()
    model.to(device)
    named = dict(model.named_modules())

    captured: dict[str, torch.Tensor] = {}
    handles = []

    def _make_hook(mod_name: str):
        def _hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            captured[mod_name] = t.detach()

        return _hook

    if layer_specs is not None:
        specs = list(layer_specs)
        target_names = [nm for _lbl, a_nm, c_nm in specs for nm in (a_nm, c_nm)]
        for nm in target_names:
            if nm not in named:
                raise KeyError(f"Expected module {nm!r} not found on ActorCriticEntityTx")
    else:
        specs = [(lbl, a_nm, c_nm) for lbl, a_nm, c_nm in LAYER_SPECS if a_nm in named and c_nm in named]
        if not specs:
            raise KeyError("No matching actor_trunk/critic_trunk layers found on model.")
        target_names = [nm for _lbl, a_nm, c_nm in specs for nm in (a_nm, c_nm)]

    try:
        for nm in target_names:
            handles.append(named[nm].register_forward_hook(_make_hook(nm)))

        ent = probes.entities.to(device=device, dtype=torch.float32)
        em = probes.entity_mask.to(device=device)
        am = probes.action_mask.to(device=device)
        n_states = int(ent.shape[0])

        chunks: dict[str, list[np.ndarray]] = {nm: [] for nm in target_names}
        for s in range(0, n_states, batch_size):
            captured.clear()
            e_b = ent[s : s + batch_size]
            em_b = em[s : s + batch_size]
            am_b = am[s : s + batch_size]
            _ = model.actor_logits(e_b, em_b, am_b)
            _ = model.critic_values(e_b, em_b)
            for nm in target_names:
                pooled = _pool_block_activation(captured[nm], em_b)
                chunks[nm].append(pooled.cpu().numpy().astype(np.float64, copy=False))
    finally:
        for h in handles:
            h.remove()

    return {nm: np.concatenate(parts, axis=0) for nm, parts in chunks.items()}


def _solve_ridge_multi_alpha(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    alphas: Sequence[float],
    sample_weight: np.ndarray | None = None,
    *,
    return_train_preds: bool = False,
) -> list[np.ndarray] | tuple[list[np.ndarray], list[np.ndarray]]:
    """Fit standardized (optionally weighted) Ridge for all `alphas` using one eigendecomposition."""
    n, d = x_tr.shape
    y_2d = y_tr[:, None] if y_tr.ndim == 1 else y_tr
    if sample_weight is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(sample_weight, dtype=np.float64)
        w = w * (float(n) / max(float(w.sum()), 1e-12))

    w_sum = max(float(w.sum()), 1e-12)
    x_mean = (w[:, None] * x_tr).sum(axis=0) / w_sum
    xc = x_tr - x_mean[None, :]
    var = (w[:, None] * (xc * xc)).sum(axis=0) / w_sum
    x_std = np.sqrt(np.maximum(var, 1e-12))
    x_std = np.where(x_std < 1e-6, 1.0, x_std)
    xs = xc / x_std[None, :]
    x_te_s = (x_te - x_mean[None, :]) / x_std[None, :]

    y_mean = (w[:, None] * y_2d).sum(axis=0) / w_sum
    yc = y_2d - y_mean[None, :]

    sw = np.sqrt(w)
    x_w = xs * sw[:, None]
    y_w = yc * sw[:, None]

    preds_te: list[np.ndarray] = []
    preds_tr: list[np.ndarray] = []
    if d <= n:
        g = x_w.T @ x_w
        eigvals, q = np.linalg.eigh(0.5 * (g + g.T))
        eigvals = np.maximum(eigvals, 0.0)
        rhs = q.T @ (x_w.T @ y_w)
        x_te_q = x_te_s @ q
        x_tr_q = (xs @ q) if return_train_preds else None
        for alpha in alphas:
            coeff_q = rhs / (eigvals[:, None] + float(alpha))
            preds_te.append(x_te_q @ coeff_q + y_mean[None, :])
            if return_train_preds and x_tr_q is not None:
                preds_tr.append(x_tr_q @ coeff_q + y_mean[None, :])
    else:
        k_mat = x_w @ x_w.T
        eigvals, q = np.linalg.eigh(0.5 * (k_mat + k_mat.T))
        eigvals = np.maximum(eigvals, 0.0)
        rhs = q.T @ y_w
        k_cross_q = (x_te_s @ x_w.T) @ q
        k_tr_q = ((xs @ x_w.T) @ q) if return_train_preds else None
        for alpha in alphas:
            dual_q = rhs / (eigvals[:, None] + float(alpha))
            preds_te.append(k_cross_q @ dual_q + y_mean[None, :])
            if return_train_preds and k_tr_q is not None:
                preds_tr.append(k_tr_q @ dual_q + y_mean[None, :])

    if y_tr.ndim == 1:
        preds_te = [p[:, 0] for p in preds_te]
        preds_tr = [p[:, 0] for p in preds_tr]
    if return_train_preds:
        return preds_te, preds_tr
    return preds_te


def _compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based AUROC (Mann-Whitney U with average tie handling)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    n = len(s_sorted)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j

    inv_ranks = np.empty_like(ranks)
    inv_ranks[order] = ranks
    sum_pos_ranks = float(inv_ranks[y == 1].sum())
    u = sum_pos_ranks - (n_pos * (n_pos + 1)) * 0.5
    return float(u / float(n_pos * n_neg))


def _kfold_indices(n: int, n_folds: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    return [arr for arr in np.array_split(perm, n_folds) if arr.size > 0]


def _stratified_kfold_indices(y: np.ndarray, n_folds: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    pos_idx = np.nonzero(y == 1)[0]
    neg_idx = np.nonzero(y == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    pos_splits = np.array_split(pos_idx, n_folds)
    neg_splits = np.array_split(neg_idx, n_folds)
    folds = [
        np.concatenate([pos_splits[i], neg_splits[i]])
        for i in range(n_folds)
        if (pos_splits[i].size + neg_splits[i].size) > 0
    ]
    return folds


def _best_youden_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Find threshold maximizing TPR + TNR on training predictions (vectorized)."""
    y = np.asarray(y_true, dtype=np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y[order]
    # Threshold between adjacent distinct sorted scores: pred = 1 for index >= k
    tp_above = n_pos - np.cumsum(y_sorted)[:-1]
    tn_below = np.cumsum(1 - y_sorted)[:-1]
    j_vals = (tp_above / float(n_pos)) + (tn_below / float(n_neg))
    distinct = np.nonzero(np.diff(s_sorted) > 1e-12)[0]
    if distinct.size == 0:
        return float(np.median(scores))
    best_idx = int(distinct[int(np.argmax(j_vals[distinct]))])
    return float(0.5 * (s_sorted[best_idx] + s_sorted[best_idx + 1]))


def fit_cv_ridge_all_targets(
    x: np.ndarray,
    reg_targets: dict[str, np.ndarray],
    bin_targets: dict[str, np.ndarray],
    *,
    n_folds: int = 5,
    alphas: Sequence[float] = DEFAULT_PROBE_ALPHAS,
    seed: int = 2026,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Fit 5-fold CV Ridge simultaneously for all regression & binary targets via one eigh/fold."""
    x_arr = np.asarray(x, dtype=np.float64)
    reg_names = list(reg_targets.keys())
    bin_names = list(bin_targets.keys())
    y_cols = [np.asarray(reg_targets[k], dtype=np.float64) for k in reg_names] + [
        np.where(np.asarray(bin_targets[k], dtype=np.int64) == 1, 1.0, -1.0)
        for k in bin_names
    ]
    y_mat = np.column_stack(y_cols)
    n, t_cnt = y_mat.shape
    folds = _kfold_indices(n, min(n_folds, n), seed)
    preds_by_alpha = [np.empty((n, t_cnt), dtype=np.float64) for _ in alphas]
    pred_bins_by_alpha = [np.zeros((n, len(bin_names)), dtype=np.int64) for _ in alphas]
    all_idx = np.arange(n)
    r_cnt = len(reg_names)

    for te_idx in folds:
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te_idx] = False
        tr_idx = all_idx[tr_mask]
        fold_te, fold_tr = _solve_ridge_multi_alpha(
            x_arr[tr_idx], y_mat[tr_idx], x_arr[te_idx], alphas, return_train_preds=True
        )
        for a_i in range(len(alphas)):
            preds_by_alpha[a_i][te_idx] = fold_te[a_i]
            for b_i, bname in enumerate(bin_names):
                y_tr_bin = np.asarray(bin_targets[bname], dtype=np.int64)[tr_idx]
                thr = _best_youden_threshold(y_tr_bin, fold_tr[a_i][:, r_cnt + b_i])
                pred_bins_by_alpha[a_i][te_idx, b_i] = (
                    fold_te[a_i][:, r_cnt + b_i] >= thr
                ).astype(np.int64)

    reg_out: dict[str, dict[str, float]] = {}
    for t_i, cname in enumerate(reg_names):
        y_col = y_mat[:, t_i]
        ss_tot = float(np.sum((y_col - y_col.mean()) ** 2))
        best_r2 = -np.inf
        best_r = 0.0
        best_alpha = float(alphas[0])
        for a_i, alpha in enumerate(alphas):
            p_col = preds_by_alpha[a_i][:, t_i]
            ss_res = float(np.sum((y_col - p_col) ** 2))
            r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
            if r2 > best_r2:
                best_r2 = r2
                best_alpha = float(alpha)
                best_r = (
                    float(np.corrcoef(y_col, p_col)[0, 1])
                    if np.std(y_col) > 1e-12 and np.std(p_col) > 1e-12
                    else 0.0
                )
        reg_out[cname] = {"r2_cv": float(best_r2), "pearson_r": float(best_r), "alpha": best_alpha}

    bin_out: dict[str, dict[str, float]] = {}
    for b_i, cname in enumerate(bin_names):
        y_bin = np.asarray(bin_targets[cname], dtype=np.int64)
        pos_cnt = int((y_bin == 1).sum())
        neg_cnt = int((y_bin == 0).sum())
        if pos_cnt < 2 or neg_cnt < 2:
            bin_out[cname] = {
                "balanced_acc": 0.5,
                "auroc": 0.5,
                "accuracy": float(max(pos_cnt, neg_cnt) / max(n, 1)),
                "alpha": float(alphas[0]),
            }
            continue
        best_auc = -np.inf
        best_bal = 0.5
        best_acc = 0.5
        best_alpha = float(alphas[0])
        for a_i, alpha in enumerate(alphas):
            sc = preds_by_alpha[a_i][:, r_cnt + b_i]
            auc = _compute_auroc(y_bin, sc)
            if auc > best_auc:
                pred_b = pred_bins_by_alpha[a_i][:, b_i]
                tpr = float(((pred_b == 1) & (y_bin == 1)).sum() / max(pos_cnt, 1))
                tnr = float(((pred_b == 0) & (y_bin == 0)).sum() / max(neg_cnt, 1))
                best_auc = auc
                best_bal = 0.5 * (tpr + tnr)
                best_acc = float((pred_b == y_bin).mean())
                best_alpha = float(alpha)
        bin_out[cname] = {
            "balanced_acc": float(best_bal),
            "auroc": float(best_auc),
            "accuracy": float(best_acc),
            "alpha": best_alpha,
        }
    return reg_out, bin_out


def fit_cv_ridge_regression_multi(
    x: np.ndarray,
    targets: dict[str, np.ndarray],
    *,
    n_folds: int = 5,
    alphas: Sequence[float] = DEFAULT_PROBE_ALPHAS,
    seed: int = 2026,
) -> dict[str, dict[str, float]]:
    """Fit 5-fold CV Ridge simultaneously for multiple regression targets."""
    x_arr = np.asarray(x, dtype=np.float64)
    names = list(targets.keys())
    y_mat = np.column_stack([np.asarray(targets[k], dtype=np.float64) for k in names])
    n, t_cnt = y_mat.shape
    folds = _kfold_indices(n, min(n_folds, n), seed)
    preds_by_alpha = [np.empty((n, t_cnt), dtype=np.float64) for _ in alphas]
    all_idx = np.arange(n)

    for te_idx in folds:
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te_idx] = False
        tr_idx = all_idx[tr_mask]
        fold_preds = _solve_ridge_multi_alpha(x_arr[tr_idx], y_mat[tr_idx], x_arr[te_idx], alphas)
        for a_i, p in enumerate(fold_preds):
            preds_by_alpha[a_i][te_idx] = p

    out: dict[str, dict[str, float]] = {}
    for t_i, cname in enumerate(names):
        y_col = y_mat[:, t_i]
        ss_tot = float(np.sum((y_col - y_col.mean()) ** 2))
        best_r2 = -np.inf
        best_r = 0.0
        best_alpha = float(alphas[0])
        for a_i, alpha in enumerate(alphas):
            p_col = preds_by_alpha[a_i][:, t_i]
            ss_res = float(np.sum((y_col - p_col) ** 2))
            r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
            if r2 > best_r2:
                best_r2 = r2
                best_alpha = float(alpha)
                best_r = (
                    float(np.corrcoef(y_col, p_col)[0, 1])
                    if np.std(y_col) > 1e-12 and np.std(p_col) > 1e-12
                    else 0.0
                )
        out[cname] = {"r2_cv": float(best_r2), "pearson_r": float(best_r), "alpha": best_alpha}
    return out


def fit_cv_ridge_regression(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_folds: int = 5,
    alphas: Sequence[float] = DEFAULT_PROBE_ALPHAS,
    seed: int = 2026,
) -> dict[str, float]:
    """Fit 5-fold CV Ridge regression on a single target."""
    return fit_cv_ridge_regression_multi(
        x, {"target": y}, n_folds=n_folds, alphas=alphas, seed=seed
    )["target"]


def _balanced_weights(y_bin: np.ndarray) -> np.ndarray:
    n = y_bin.size
    n_pos = max(int((y_bin == 1).sum()), 1)
    n_neg = max(int((y_bin == 0).sum()), 1)
    w = np.where(y_bin == 1, 0.5 * n / n_pos, 0.5 * n / n_neg)
    return w.astype(np.float64)


def fit_cv_ridge_binary(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_folds: int = 5,
    alphas: Sequence[float] = DEFAULT_PROBE_ALPHAS,
    seed: int = 2026,
) -> dict[str, float]:
    """Fit stratified 5-fold CV class-balanced Ridge probe on binary concepts."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_bin = np.asarray(y, dtype=np.int64)
    n = x_arr.shape[0]
    pos_cnt = int((y_bin == 1).sum())
    neg_cnt = int((y_bin == 0).sum())
    if pos_cnt < 2 or neg_cnt < 2:
        return {
            "balanced_acc": 0.5,
            "auroc": 0.5,
            "accuracy": float(max(pos_cnt, neg_cnt) / max(n, 1)),
            "alpha": float(alphas[0]),
        }

    folds = _stratified_kfold_indices(y_bin, min(n_folds, pos_cnt, neg_cnt), seed)
    scores_by_alpha = [np.empty(n, dtype=np.float64) for _ in alphas]
    y_signed = np.where(y_bin == 1, 1.0, -1.0)
    all_idx = np.arange(n)

    for te_idx in folds:
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te_idx] = False
        tr_idx = all_idx[tr_mask]
        w_tr = _balanced_weights(y_bin[tr_idx])
        fold_scores = _solve_ridge_multi_alpha(
            x_arr[tr_idx], y_signed[tr_idx], x_arr[te_idx], alphas, sample_weight=w_tr
        )
        for a_i, sc in enumerate(fold_scores):
            scores_by_alpha[a_i][te_idx] = sc

    best_auc = -np.inf
    best_bal = 0.5
    best_acc = 0.5
    best_alpha = float(alphas[0])
    for a_i, alpha in enumerate(alphas):
        sc = scores_by_alpha[a_i]
        auc = _compute_auroc(y_bin, sc)
        if auc > best_auc:
            pred_bin = (sc >= 0.0).astype(np.int64)
            tpr = float(((pred_bin == 1) & (y_bin == 1)).sum() / max(pos_cnt, 1))
            tnr = float(((pred_bin == 0) & (y_bin == 0)).sum() / max(neg_cnt, 1))
            best_auc = auc
            best_bal = 0.5 * (tpr + tnr)
            best_acc = float((pred_bin == y_bin).mean())
            best_alpha = float(alpha)

    return {
        "balanced_acc": float(best_bal),
        "auroc": float(best_auc),
        "accuracy": float(best_acc),
        "alpha": best_alpha,
    }


def run_concept_probing(
    bundle_paths: Sequence[str | Path],
    probe_dataset: LabeledProbeSet,
    *,
    n_folds: int = 5,
    alphas: Sequence[float] = DEFAULT_PROBE_ALPHAS,
    seed: int = 2026,
    device: str = "cpu",
    batch_size: int = 256,
) -> ConceptProbeReport:
    """Probe actor_trunk vs critic_trunk across every layer for one or more checkpoints."""
    scores: list[ProbeScore] = []
    model_names: list[str] = []

    for bp in bundle_paths:
        model_name = Path(bp).name
        model_names.append(model_name)
        mdl, _meta, _ = load_checkpoint_bundle(bp, device=device, load_train_state=False)
        acts = extract_trunk_activations(mdl, probe_dataset.probes, batch_size=batch_size, device=device)

        for layer_lbl, actor_mod, critic_mod in LAYER_SPECS:
            for branch, mod_name in (("actor", actor_mod), ("critic", critic_mod)):
                x = acts[mod_name]
                reg_res, bin_res = fit_cv_ridge_all_targets(
                    x,
                    {c: probe_dataset.regression[c] for c in REGRESSION_TARGETS},
                    {c: probe_dataset.binary[c] for c in BINARY_TARGETS},
                    n_folds=n_folds,
                    alphas=alphas,
                    seed=seed,
                )
                for cname in REGRESSION_TARGETS:
                    res = reg_res[cname]
                    scores.append(
                        ProbeScore(
                            model_name=model_name,
                            layer=layer_lbl,
                            branch=branch,
                            concept=cname,
                            kind="regression",
                            alpha=res["alpha"],
                            r2_cv=res["r2_cv"],
                            pearson_r=res["pearson_r"],
                        )
                    )
                for cname in BINARY_TARGETS:
                    res = bin_res[cname]
                    scores.append(
                        ProbeScore(
                            model_name=model_name,
                            layer=layer_lbl,
                            branch=branch,
                            concept=cname,
                            kind="binary",
                            alpha=res["alpha"],
                            balanced_acc=res["balanced_acc"],
                            auroc=res["auroc"],
                            accuracy=res["accuracy"],
                            pos_rate=probe_dataset.positive_rates[cname],
                        )
                    )

    n_1v1 = sum(1 for m in probe_dataset.probes.mode_labels if m == "1v1")
    n_2v2 = sum(1 for m in probe_dataset.probes.mode_labels if m == "2v2")
    return ConceptProbeReport(
        model_names=model_names,
        n_states=int(probe_dataset.probes.entities.shape[0]),
        n_1v1=n_1v1,
        n_2v2=n_2v2,
        positive_rates=dict(probe_dataset.positive_rates),
        scores=scores,
    )


def plot_actor_vs_critic_probes(
    report: ConceptProbeReport,
    out_path: str | Path,
    *,
    primary_model: str | None = None,
) -> Path:
    """Plot actor_trunk vs critic_trunk layer-by-layer linear concept decodability."""
    _apply_style()
    target_model = primary_model or report.model_names[0]
    layers = [spec[0] for spec in LAYER_SPECS]
    lookup = {
        (s.model_name, s.layer, s.branch, s.concept): s
        for s in report.scores
    }

    fig, axes = plt.subplots(2, 2, figsize=(17.5, 10.5), dpi=220, constrained_layout=True)

    # Panel A (top-left): Regression R^2 heatmap (Actor vs Critic across layers for primary model)
    ax_reg = axes[0, 0]
    reg_cols = [f"{ly}\n({br})" for ly in layers for br in ("actor", "critic")]
    reg_mat = np.zeros((len(REGRESSION_TARGETS), len(reg_cols)), dtype=np.float64)
    for r, cname in enumerate(REGRESSION_TARGETS):
        for c_i, (ly, br) in enumerate((ly, br) for ly in layers for br in ("actor", "critic")):
            sc = lookup.get((target_model, ly, br, cname))
            reg_mat[r, c_i] = sc.r2_cv if (sc and sc.r2_cv is not None) else 0.0

    im_r = ax_reg.imshow(np.clip(reg_mat, 0.0, 1.0), cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax_reg.set_xticks(range(len(reg_cols)))
    ax_reg.set_xticklabels(reg_cols, fontsize=8.0)
    ax_reg.set_yticks(range(len(REGRESSION_TARGETS)))
    ax_reg.set_yticklabels(REGRESSION_TARGETS, fontsize=8.8)
    for c_sep in (1.5, 3.5, 5.5):
        ax_reg.axvline(c_sep, color="#24292f", lw=1.0)
    for r in range(reg_mat.shape[0]):
        for c_i in range(reg_mat.shape[1]):
            val = float(reg_mat[r, c_i])
            ax_reg.text(c_i, r, f"{val:.2f}", ha="center", va="center", fontsize=7.6, color="white" if val > 0.6 else "#1f2328")
    fig.colorbar(im_r, ax=ax_reg, shrink=0.85, pad=0.02).set_label("5-Fold CV R²", fontsize=9)
    ax_reg.set_title(f"Physics Regression Probes on {target_model} (5-Fold CV R²)")

    # Panel B (top-right): Binary AUROC heatmap (Actor vs Critic across layers)
    ax_bin = axes[0, 1]
    bin_mat = np.zeros((len(BINARY_TARGETS), len(reg_cols)), dtype=np.float64)
    for r, cname in enumerate(BINARY_TARGETS):
        for c_i, (ly, br) in enumerate((ly, br) for ly in layers for br in ("actor", "critic")):
            sc = lookup.get((target_model, ly, br, cname))
            bin_mat[r, c_i] = sc.auroc if (sc and sc.auroc is not None) else 0.5

    im_b = ax_bin.imshow(np.clip(bin_mat, 0.5, 1.0), cmap="YlOrRd", vmin=0.5, vmax=1.0, aspect="auto")
    ax_bin.set_xticks(range(len(reg_cols)))
    ax_bin.set_xticklabels(reg_cols, fontsize=8.0)
    ax_bin.set_yticks(range(len(BINARY_TARGETS)))
    ax_bin.set_yticklabels(
        [f"{c} ({100.0 * report.positive_rates.get(c, 0.0):.1f}%+)" for c in BINARY_TARGETS],
        fontsize=8.4,
    )
    for c_sep in (1.5, 3.5, 5.5):
        ax_bin.axvline(c_sep, color="#24292f", lw=1.0)
    for r in range(bin_mat.shape[0]):
        for c_i in range(bin_mat.shape[1]):
            val = float(bin_mat[r, c_i])
            ax_bin.text(c_i, r, f"{val:.2f}", ha="center", va="center", fontsize=7.6, color="white" if val > 0.80 else "#1f2328")
    fig.colorbar(im_b, ax=ax_bin, shrink=0.85, pad=0.02).set_label("5-Fold CV AUROC", fontsize=9)
    ax_bin.set_title(f"Tactical Binary Concept Probes on {target_model} (5-Fold CV AUROC)")

    # Panel C (bottom-left): Actor - Critic advantage at blocks.2 vs pool_norm
    ax_diff = axes[1, 0]
    all_concepts = list(REGRESSION_TARGETS) + list(BINARY_TARGETS)
    y_pos = np.arange(len(all_concepts))
    diffs_b2 = []
    diffs_pn = []
    for cname in all_concepts:
        is_reg = cname in REGRESSION_TARGETS
        a2 = lookup.get((target_model, "blocks.2", "actor", cname))
        c2 = lookup.get((target_model, "blocks.2", "critic", cname))
        ap = lookup.get((target_model, "pool_norm", "actor", cname))
        cp = lookup.get((target_model, "pool_norm", "critic", cname))
        if is_reg:
            diffs_b2.append((a2.r2_cv or 0.0) - (c2.r2_cv or 0.0) if (a2 and c2) else 0.0)
            diffs_pn.append((ap.r2_cv or 0.0) - (cp.r2_cv or 0.0) if (ap and cp) else 0.0)
        else:
            diffs_b2.append((a2.auroc or 0.5) - (c2.auroc or 0.5) if (a2 and c2) else 0.0)
            diffs_pn.append((ap.auroc or 0.5) - (cp.auroc or 0.5) if (ap and cp) else 0.0)

    h = 0.36
    ax_diff.barh(y_pos - h / 2, diffs_b2, height=h, color="#1f77b4", edgecolor="#1f2328", lw=0.5, label="blocks.2 (Actor - Critic)")
    ax_diff.barh(y_pos + h / 2, diffs_pn, height=h, color="#ff7f0e", edgecolor="#1f2328", lw=0.5, label="pool_norm (Actor - Critic)")
    ax_diff.axvline(0.0, color="#24292f", lw=1.0)
    ax_diff.axhline(len(REGRESSION_TARGETS) - 0.5, color="#57606a", lw=0.9, ls="--")
    ax_diff.set_yticks(y_pos)
    ax_diff.set_yticklabels(
        [f"{c} (ΔR²)" if c in REGRESSION_TARGETS else f"{c} (ΔAUC)" for c in all_concepts],
        fontsize=8.2,
    )
    ax_diff.invert_yaxis()
    ax_diff.set_xlabel("Actor minus Critic Decodability (>0 = Actor Stronger, <0 = Critic Stronger)")
    ax_diff.set_title(f"Actor vs Critic Information Asymmetry ({target_model})")
    ax_diff.legend(loc="lower right", fontsize=8.2)
    ax_diff.grid(True, axis="x")

    # Panel D (bottom-right): Layer progression across checkpoints (mean Regression R^2 & Binary AUROC)
    ax_prog = axes[1, 1]
    x_ly = np.arange(len(layers))
    palette = ["#2ca02c", "#7b3294", "#1f77b4", "#d62728"]
    for idx, mname in enumerate(report.model_names):
        col = palette[idx % len(palette)]
        for br, ls, mk in (("actor", "-", "o"), ("critic", "--", "s")):
            mean_r2 = [
                float(np.mean([lookup[(mname, ly, br, c)].r2_cv or 0.0 for c in REGRESSION_TARGETS]))
                for ly in layers
            ]
            mean_auc = [
                float(np.mean([lookup[(mname, ly, br, c)].auroc or 0.5 for c in BINARY_TARGETS]))
                for ly in layers
            ]
            ax_prog.plot(x_ly, mean_r2, linestyle=ls, marker=mk, color=col, lw=1.8, markersize=5.5, label=f"{mname} {br} R²")
            ax_prog.plot(x_ly, mean_auc, linestyle=ls, marker="^", color=col, alpha=0.55, lw=1.2, markersize=4.5, label=f"{mname} {br} AUC")

    ax_prog.set_xticks(x_ly)
    ax_prog.set_xticklabels(layers, fontsize=9.0)
    ax_prog.set_ylim(0.32, 1.03)
    ax_prog.set_ylabel("Mean 5-Fold CV Score (R² / AUROC)")
    ax_prog.set_title(
        f"Layerwise Concept Emergence Across Checkpoints (n={report.n_states}: {report.n_1v1} 1v1 + {report.n_2v2} 2v2)"
    )
    ax_prog.legend(loc="lower left", fontsize=7.0, ncol=2)
    ax_prog.grid(True)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def report_to_dict(report: ConceptProbeReport) -> dict[str, Any]:
    """Serialize ConceptProbeReport to a clean JSON-ready dictionary."""
    by_model: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for s in report.scores:
        m = by_model.setdefault(s.model_name, {})
        ly = m.setdefault(s.layer, {})
        br = ly.setdefault(s.branch, {})
        if s.kind == "regression":
            br[s.concept] = {
                "kind": "regression",
                "r2_cv": round(float(s.r2_cv or 0.0), 6),
                "pearson_r": round(float(s.pearson_r or 0.0), 6),
                "alpha": s.alpha,
            }
        else:
            br[s.concept] = {
                "kind": "binary",
                "auroc": round(float(s.auroc or 0.5), 6),
                "balanced_acc": round(float(s.balanced_acc or 0.5), 6),
                "accuracy": round(float(s.accuracy or 0.0), 6),
                "pos_rate": round(float(s.pos_rate or 0.0), 6),
                "alpha": s.alpha,
            }

    return {
        "model_names": report.model_names,
        "n_states": report.n_states,
        "n_1v1": report.n_1v1,
        "n_2v2": report.n_2v2,
        "positive_rates": {k: round(v, 6) for k, v in report.positive_rates.items()},
        "results_by_model": by_model,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run actor_trunk vs critic_trunk linear concept probing.")
    parser.add_argument("--repo-root", default=".", help="Repository root")
    parser.add_argument("--output-dir", default="interp/outputs", help="Output directory")
    parser.add_argument("--n-1v1", type=int, default=1000, help="Number of 1v1 rollout states")
    parser.add_argument("--n-2v2", type=int, default=1000, help="Number of 2v2 rollout states")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    args = parser.parse_args()

    t0 = time.perf_counter()
    root = Path(args.repo_root).resolve()
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ctrl_path = root / "runs" / "tier2_ablations" / "checkpoints" / "t2_27_ctrl"
    inoc_path = root / "runs" / "tier2_ablations" / "checkpoints" / "t2_26_inoc"
    core1b_path = root / "runs" / "phase4_core" / "checkpoints" / "gen5_core_1b"

    dataset = collect_labeled_probe_states(
        [ctrl_path, inoc_path],
        n_1v1=args.n_1v1,
        n_2v2=args.n_2v2,
        seed=args.seed,
        repo_root=root,
    )
    probe_models = [p for p in (ctrl_path, inoc_path, core1b_path) if p.is_dir()]
    report = run_concept_probing(probe_models, dataset, seed=args.seed)

    plot_path = plot_actor_vs_critic_probes(
        report, out_dir / "05_actor_vs_critic_probes.png", primary_model="t2_27_ctrl"
    )
    payload = report_to_dict(report)
    payload["wall_seconds"] = round(time.perf_counter() - t0, 2)
    payload["plot"] = str(plot_path)
    json_path = out_dir / "concept_probes.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[probes] Done in {payload['wall_seconds']}s | states={report.n_states} | plot={plot_path} | json={json_path}")


if __name__ == "__main__":
    main()
