"""Publication-grade matplotlib visualizations for `interp`."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from interp.checkpoints import CheckpointRecord
from interp.conflict import ConflictAnalysisResult
from interp.manifold import FunctionalManifoldResult, WeightPCAResult
from interp.traits import TraitMappingSummary

CATEGORY_STYLES: dict[str, tuple[str, str, str]] = {
    "sl_init": ("#6e7781", "D", "SL Init"),
    "core_trunk": ("#1f77b4", "s", "Core Trunk (1B-4B)"),
    "t2_ctrl": ("#2ca02c", "o", "Tier-2 Ctrl"),
    "t2_ablation": ("#ff7f0e", "^", "Tier-2 Ablation"),
    "t2_inoc": ("#7b3294", "P", "Tier-2 Inoc"),
    "t2_sprint": ("#0072b2", "*", "Sprint (17.3B-20B)"),
    "stage1_exploiter": ("#d62728", "X", "Stage-1 Exploiter"),
    "p3_ablation": ("#8c564b", "v", "Phase-3 Ablation"),
    "distill": ("#17becf", "*", "Distill"),
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fbfcfd",
            "axes.edgecolor": "#444c56",
            "axes.linewidth": 0.9,
            "grid.color": "#d0d7de",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#d0d7de",
        }
    )


def _short_ckpt_label(name: str) -> str:
    s = name.replace("gen5_", "").replace("_m123", "")
    s = s.replace("t2_", "").replace("exp21d_", "e21d_").replace("exp21c_", "e21c_")
    s = s.replace("delayed_ko_dunk", "ko_dunk").replace("highair_boost", "highair")
    return s


def _place_labels_non_overlapping(
    ax: plt.Axes,
    xs: Sequence[float],
    ys: Sequence[float],
    labels: Sequence[str],
    *,
    fontsize: float = 7.5,
    fontweight: str = "normal",
    color: str = "#1f2328",
) -> None:
    """Place text annotations with deterministic repulsive relaxation inside axes bounds."""
    if not labels:
        return
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x_span = max(xlim[1] - xlim[0], 1e-6)
    y_span = max(ylim[1] - ylim[0], 1e-6)

    # Normalized [0, 1] anchor coords
    ax_pts = np.array([[(x - xlim[0]) / x_span, (y - ylim[0]) / y_span] for x, y in zip(xs, ys)])
    # Initial radial offsets outward from centroid
    cx, cy = float(ax_pts[:, 0].mean()), float(ax_pts[:, 1].mean())
    lbl_pts = ax_pts.copy()
    for i in range(len(labels)):
        dx = ax_pts[i, 0] - cx
        dy = ax_pts[i, 1] - cy
        ang = np.arctan2(dy, dx) if (abs(dx) + abs(dy) > 1e-4) else (i * 0.9)
        lbl_pts[i, 0] += 0.065 * np.cos(ang)
        lbl_pts[i, 1] += 0.065 * np.sin(ang)

    # Box half-sizes in normalized coords
    half_w = np.array([max(0.036, 0.0086 * len(lbl)) for lbl in labels])
    half_h = np.full(len(labels), 0.025)

    for _ in range(180):
        # Repel label-to-label overlaps
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                dx = lbl_pts[i, 0] - lbl_pts[j, 0]
                dy = lbl_pts[i, 1] - lbl_pts[j, 1]
                req_x = (half_w[i] + half_w[j]) * 1.08
                req_y = (half_h[i] + half_h[j]) * 1.25
                if abs(dx) < req_x and abs(dy) < req_y:
                    push_x = (req_x - abs(dx)) * 0.25 * (1.0 if dx >= 0 else -1.0)
                    push_y = (req_y - abs(dy)) * 0.35 * (1.0 if dy >= 0 else -1.0)
                    if abs(dx) < 1e-4 and abs(dy) < 1e-4:
                        push_y = 0.03 if (i % 2 == 0) else -0.03
                    lbl_pts[i, 0] += push_x
                    lbl_pts[j, 0] -= push_x
                    lbl_pts[i, 1] += push_y
                    lbl_pts[j, 1] -= push_y

            # Repel from anchor markers so labels never cover dots
            for j in range(len(labels)):
                dx_a = lbl_pts[i, 0] - ax_pts[j, 0]
                dy_a = lbl_pts[i, 1] - ax_pts[j, 1]
                req_ax = half_w[i] + 0.018
                req_ay = half_h[i] + 0.018
                if abs(dx_a) < req_ax and abs(dy_a) < req_ay:
                    if abs(dx_a) < 1e-4 and abs(dy_a) < 1e-4:
                        dx_a, dy_a = 0.02, 0.02
                    lbl_pts[i, 0] += (req_ax - abs(dx_a)) * 0.22 * (1.0 if dx_a >= 0 else -1.0)
                    lbl_pts[i, 1] += (req_ay - abs(dy_a)) * 0.28 * (1.0 if dy_a >= 0 else -1.0)

            # Pull back toward anchor only when farther than 0.08 in normalized coords
            dist_a = float(np.hypot(lbl_pts[i, 0] - ax_pts[i, 0], lbl_pts[i, 1] - ax_pts[i, 1]))
            if dist_a > 0.07:
                lbl_pts[i, 0] += 0.04 * (ax_pts[i, 0] - lbl_pts[i, 0])
                lbl_pts[i, 1] += 0.04 * (ax_pts[i, 1] - lbl_pts[i, 1])

            lbl_pts[i, 0] = float(np.clip(lbl_pts[i, 0], half_w[i] + 0.012, 0.988 - half_w[i]))
            lbl_pts[i, 1] = float(np.clip(lbl_pts[i, 1], 0.035, 0.955))

    for i, lbl in enumerate(labels):
        tx = xlim[0] + lbl_pts[i, 0] * x_span
        ty = ylim[0] + lbl_pts[i, 1] * y_span
        ax.annotate(
            lbl,
            xy=(xs[i], ys[i]),
            xytext=(tx, ty),
            fontsize=fontsize,
            fontweight=fontweight,
            color=color,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#d0d7de", alpha=0.82, lw=0.5),
            arrowprops=dict(arrowstyle="-", color="#6e7781", lw=0.65, alpha=0.75, shrinkA=2, shrinkB=3),
            zorder=6,
        )


def _draw_lineage_arrows(
    ax: plt.Axes,
    coords_2d: np.ndarray,
    names: Sequence[str],
    rec_by_name: dict[str, CheckpointRecord],
) -> None:
    name_to_idx = {n: i for i, n in enumerate(names)}
    for i, cname in enumerate(names):
        rec = rec_by_name.get(cname)
        if rec is None or not rec.parent_name or rec.parent_name not in name_to_idx:
            continue
        p_i = name_to_idx[rec.parent_name]
        x0, y0 = float(coords_2d[p_i, 0]), float(coords_2d[p_i, 1])
        x1, y1 = float(coords_2d[i, 0]), float(coords_2d[i, 1])
        if np.hypot(x1 - x0, y1 - y0) < 1e-6:
            continue
        is_exp = rec.category == "stage1_exploiter"
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.35,head_width=0.2",
                color="#d62728" if is_exp else "#57606a",
                lw=0.85 if is_exp else 1.15,
                alpha=0.45 if is_exp else 0.55,
                linestyle="--" if is_exp else "-",
                shrinkA=4,
                shrinkB=4,
            ),
            zorder=2,
        )


def plot_lineage_trajectory_pca(
    pca_raw: WeightPCAResult,
    pca_norm: WeightPCAResult,
    records: Sequence[CheckpointRecord],
    out_path: str | Path,
) -> Path:
    """Figure 1: 2-panel Weight Trajectory PCA (Raw vs Filter-Normalized), colored by 1v1 Elo."""
    _apply_style()
    rec_by_name = {r.name: r for r in records}

    elo_vals = [
        rec_by_name[n].elo_1v1
        for n in pca_raw.names
        if n in rec_by_name and rec_by_name[n].elo_1v1 is not None
    ]
    vmin = min(elo_vals) if elo_vals else 700.0
    vmax = max(elo_vals) if elo_vals else 2050.0
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("viridis")

    milestones = {
        "gen5_sl_d90_0m",
        "gen5_core_1b",
        "gen5_core_4b",
        "t2_21a_mmd_003",
        "t2_21b_exp",
        "t2_22_aux",
        "t2_22b_cur",
        "t2_23d_ctrl",
        "t2_24a_ppg",
        "t2_24b_exit",
        "t2_25_ctrl",
        "t2_25_inoc",
        "t2_26_inoc",
        "t2_27_ctrl",
        "t2_27_inoc",
        "t2_26_exp_speedflip_m123",
        "t2_27_exp_highair_boost_m123",
    }

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2), dpi=220, constrained_layout=True)
    panels = [
        (axes[0], pca_raw, f"Raw Weight-Space Trajectory PCA (ref={pca_raw.ref_name})"),
        (axes[1], pca_norm, f"Filter-Normalized Weight PCA (Li et al., ref={pca_norm.ref_name})"),
    ]

    last_sc = None
    for ax, pca_res, title in panels:
        coords = pca_res.coords[:, :2]
        _draw_lineage_arrows(ax, coords, pca_res.names, rec_by_name)

        # Plot points with Elo colored by viridis; points without Elo plotted with category marker
        elo_x, elo_y, elo_c = [], [], []
        no_elo_groups: dict[str, tuple[list[float], list[float]]] = {}
        for i, cname in enumerate(pca_res.names):
            rec = rec_by_name.get(cname)
            elo = rec.elo_1v1 if rec else None
            cat = rec.category if rec else "other"
            if elo is not None:
                elo_x.append(float(coords[i, 0]))
                elo_y.append(float(coords[i, 1]))
                elo_c.append(float(elo))
            else:
                gx, gy = no_elo_groups.setdefault(cat, ([], []))
                gx.append(float(coords[i, 0]))
                gy.append(float(coords[i, 1]))

        if elo_x:
            last_sc = ax.scatter(
                elo_x,
                elo_y,
                c=elo_c,
                cmap=cmap,
                norm=norm,
                s=72,
                edgecolors="#1f2328",
                linewidths=0.75,
                zorder=4,
            )
        for cat, (gx, gy) in no_elo_groups.items():
            col, marker, _lbl = CATEGORY_STYLES.get(cat, ("#d62728", "X", cat))
            ax.scatter(
                gx,
                gy,
                c="white",
                edgecolors=col,
                marker=marker,
                s=68,
                linewidths=1.4,
                zorder=4,
            )

        # Expand limits slightly before non-overlapping label placement
        xs_all, ys_all = coords[:, 0], coords[:, 1]
        xr = max(float(xs_all.max() - xs_all.min()), 1.0)
        yr = max(float(ys_all.max() - ys_all.min()), 1.0)
        ax.set_xlim(float(xs_all.min() - 0.14 * xr), float(xs_all.max() + 0.14 * xr))
        ax.set_ylim(float(ys_all.min() - 0.14 * yr), float(ys_all.max() + 0.14 * yr))

        lbl_x, lbl_y, lbl_t = [], [], []
        for i, cname in enumerate(pca_res.names):
            if cname in milestones:
                lbl_x.append(float(coords[i, 0]))
                lbl_y.append(float(coords[i, 1]))
                lbl_t.append(_short_ckpt_label(cname))
        _place_labels_non_overlapping(ax, lbl_x, lbl_y, lbl_t, fontsize=7.5)

        ev1 = pca_res.explained_variance_ratio[0] * 100.0
        ev2 = pca_res.explained_variance_ratio[1] * 100.0
        sum6 = pca_res.explained_variance_ratio[:6].sum() * 100.0
        ax.set_xlabel(f"PC1 ({ev1:.1f}% var)")
        ax.set_ylabel(f"PC2 ({ev2:.1f}% var)")
        ax.set_title(f"{title}\nTop-6 PCs explain {sum6:.1f}% variance (n={len(pca_res.names)})")
        ax.grid(True)

    if last_sc is not None:
        cbar = fig.colorbar(last_sc, ax=axes.ravel().tolist(), shrink=0.86, pad=0.02)
        cbar.set_label("Joint 1v1 Gauntlet BT Elo", fontsize=10)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Has 1v1 BT Elo (color)", markerfacecolor="#3b528b", markeredgecolor="#1f2328", markersize=7),
        Line2D([0], [0], marker="X", color="w", label="Stage-1 Exploiter (no ledger Elo)", markerfacecolor="white", markeredgecolor="#d62728", markeredgewidth=1.4, markersize=7.5),
        Line2D([0], [0], color="#57606a", lw=1.2, label="Trunk / Ablation parent->child"),
        Line2D([0], [0], color="#d62728", lw=0.9, ls="--", label="Stage-1 Exploiter branch"),
    ]
    axes[0].legend(handles=legend_handles, loc="lower left", fontsize=8.0)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_weight_vs_functional_pca(
    pca_weight: WeightPCAResult,
    func_res: FunctionalManifoldResult,
    records: Sequence[CheckpointRecord],
    out_path: str | Path,
) -> Path:
    """Figure 2: Side-by-side Weight-Space PCA vs Functional Policy-Output PCA on 512 probe states."""
    _apply_style()
    rec_by_name = {r.name: r for r in records}

    # Align order to func_res.names
    w_idx = {n: i for i, n in enumerate(pca_weight.names)}
    aligned_w = np.array([pca_weight.coords[w_idx[n], :2] for n in func_res.names])
    f_coords = func_res.action_pca_coords[:, :2]

    ref_idx = func_res.names.index("t2_27_ctrl") if "t2_27_ctrl" in func_res.names else len(func_res.names) - 1
    jsd_to_ref = func_res.jsd_matrix[ref_idx]

    highlights = {
        "gen5_sl_d90_0m",
        "gen5_core_1b",
        "gen5_core_4b",
        "t2_21a_mmd_003",
        "t2_21b_exp",
        "t2_22b_cur",
        "t2_24a_ppg",
        "t2_24b_exit",
        "t2_25_ctrl",
        "t2_26_inoc",
        "t2_27_ctrl",
        "t2_27_inoc",
        "t2_26_exp_speedflip_m123",
        "t2_25_exp_aerial_m123",
        "exp21d_demo_hunter_9b",
    }

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2), dpi=220, constrained_layout=True)

    panels = [
        (
            axes[0],
            aligned_w,
            f"Weight-Space PCA (D={pca_weight.n_params:,})\nPC1={pca_weight.explained_variance_ratio[0]*100:.1f}%, PC2={pca_weight.explained_variance_ratio[1]*100:.1f}%",
            f"Weight PC1 ({pca_weight.explained_variance_ratio[0]*100:.1f}%)",
            f"Weight PC2 ({pca_weight.explained_variance_ratio[1]*100:.1f}%)",
        ),
        (
            axes[1],
            f_coords,
            f"Functional Policy PCA ({func_res.n_states} RocketSim states: 1v1+2v2)\nPC1={func_res.action_pca_evr[0]*100:.1f}%, PC2={func_res.action_pca_evr[1]*100:.1f}%",
            f"Policy PC1 ({func_res.action_pca_evr[0]*100:.1f}%)",
            f"Policy PC2 ({func_res.action_pca_evr[1]*100:.1f}%)",
        ),
    ]

    for panel_idx, (ax, xy, title, xl, yl) in enumerate(panels):
        _draw_lineage_arrows(ax, xy, func_res.names, rec_by_name)
        seen_cats: set[str] = set()
        for i, cname in enumerate(func_res.names):
            rec = rec_by_name.get(cname)
            cat = rec.category if rec else "other"
            col, marker, lbl = CATEGORY_STYLES.get(cat, ("#555555", "o", cat))
            show_lbl = lbl if cat not in seen_cats else None
            seen_cats.add(cat)
            ax.scatter(
                xy[i, 0],
                xy[i, 1],
                c=col,
                marker=marker,
                s=76,
                edgecolors="#1f2328",
                linewidths=0.65,
                label=show_lbl,
                zorder=4,
            )

        xr = max(float(xy[:, 0].max() - xy[:, 0].min()), 1.0)
        yr = max(float(xy[:, 1].max() - xy[:, 1].min()), 1.0)
        ax.set_xlim(float(xy[:, 0].min() - 0.14 * xr), float(xy[:, 0].max() + 0.14 * xr))
        ax.set_ylim(float(xy[:, 1].min() - 0.14 * yr), float(xy[:, 1].max() + 0.14 * yr))

        lx, ly, lt = [], [], []
        for i, cname in enumerate(func_res.names):
            if cname in highlights:
                lx.append(float(xy[i, 0]))
                ly.append(float(xy[i, 1]))
                txt = _short_ckpt_label(cname)
                if panel_idx == 1 and cname != "t2_27_ctrl":
                    txt = f"{txt} ({jsd_to_ref[i]:.2f}b)"
                lt.append(txt)
        _place_labels_non_overlapping(ax, lx, ly, lt, fontsize=7.3)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title)
        ax.grid(True)

    axes[0].legend(loc="best", fontsize=8.2)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_task_vector_conflicts(
    conflict_res: ConflictAnalysisResult,
    out_path: str | Path,
) -> Path:
    """Figure 3: Pairwise task-vector cosine similarity heatmap + alignment with 10B->17B trunk."""
    _apply_style()
    k = len(conflict_res.labels)
    cat_order = {"t2_ctrl": 0, "t2_inoc": 1, "t2_ablation": 2, "stage1_exploiter": 3}
    order = sorted(
        range(k),
        key=lambda i: (cat_order.get(conflict_res.categories[i], 9), conflict_res.labels[i]),
    )

    cos_sorted = conflict_res.cosine_matrix[np.ix_(order, order)].copy()
    short_names = [
        _short_ckpt_label(conflict_res.labels[i].split(" <- ")[0]) for i in order
    ]
    cats_sorted = [conflict_res.categories[i] for i in order]

    # Symmetric color limit based on off-diagonal range so structure stands out clearly
    off_mask = ~np.eye(k, dtype=bool)
    off_max = float(np.max(np.abs(cos_sorted[off_mask]))) if k > 1 else 0.3
    vlim = max(0.25, min(0.60, round(off_max + 0.03, 2)))

    fig = plt.figure(figsize=(18.5, 9.2), dpi=220, constrained_layout=True)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.55, 1.0], figure=fig)

    ax_hm = fig.add_subplot(gs[0, 0])
    masked = np.ma.masked_where(np.eye(k, dtype=bool), cos_sorted)
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#eaeef2")
    im = ax_hm.imshow(masked, cmap=cmap, vmin=-vlim, vmax=vlim, aspect="auto")

    ax_hm.set_xticks(range(k))
    ax_hm.set_yticks(range(k))
    ax_hm.set_xticklabels(short_names, rotation=60, ha="right", fontsize=7.2)
    ax_hm.set_yticklabels(short_names, fontsize=7.4)

    # Color y-tick labels by category and draw group dividers
    for idx, cat in enumerate(cats_sorted):
        col = CATEGORY_STYLES.get(cat, ("#1f2328", "o", cat))[0]
        ax_hm.get_yticklabels()[idx].set_color(col)
        ax_hm.get_xticklabels()[idx].set_color(col)

    for b in range(1, k):
        if cats_sorted[b] != cats_sorted[b - 1]:
            ax_hm.axhline(b - 0.5, color="#24292f", lw=1.1)
            ax_hm.axvline(b - 0.5, color="#24292f", lw=1.1)

    # Annotate strongly aligned or negative entries cleanly
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            val = float(cos_sorted[i, j])
            if val >= 0.18 or val <= -0.022:
                txt_col = "white" if abs(val) > 0.22 else "#1f2328"
                ax_hm.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=4.6, color=txt_col)

    cbar = fig.colorbar(im, ax=ax_hm, shrink=0.78, pad=0.02)
    cbar.set_label("Cosine Similarity cos(τ_i, τ_j)", fontsize=9.5)
    ax_hm.set_title(
        f"Tier-2 Task-Vector Pairwise Cosines (K={k})\n"
        f"Aligned (>0.20): {len(conflict_res.aligned_pairs)} | Conflicting (<0): {len(conflict_res.conflicting_pairs)}"
    )

    # Right panel: alignment against 10B -> 17B trunk ray
    ax_bar = fig.add_subplot(gs[0, 1])
    bar_items = sorted(
        range(k),
        key=lambda i: conflict_res.trunk_cosines.get(conflict_res.labels[i], 0.0),
    )
    bar_vals = [conflict_res.trunk_cosines.get(conflict_res.labels[i], 0.0) for i in bar_items]
    bar_lbls = [_short_ckpt_label(conflict_res.labels[i].split(" <- ")[0]) for i in bar_items]
    bar_cols = [CATEGORY_STYLES.get(conflict_res.categories[i], ("#555555", "o", ""))[0] for i in bar_items]

    y_pos = np.arange(k)
    ax_bar.barh(y_pos, bar_vals, color=bar_cols, edgecolor="#1f2328", linewidth=0.45, height=0.74)
    ax_bar.axvline(0.0, color="#24292f", lw=0.9)
    ax_bar.axvline(0.20, color="#57606a", lw=0.8, ls=":")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(bar_lbls, fontsize=7.4)
    for idx, val in enumerate(bar_vals):
        ax_bar.text(
            val + (0.008 if val >= 0 else -0.008),
            idx,
            f"{val:+.3f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=6.6,
            color="#1f2328",
        )
    ax_bar.set_xlim(min(-0.08, min(bar_vals) - 0.05), max(bar_vals) + 0.09)
    ax_bar.set_xlabel(f"cos(τ_exp, {conflict_res.trunk_ray_name})")
    ax_bar.set_title("Alignment with Main Trunk Ray (10B -> 17B)")
    ax_bar.grid(True, axis="x")

    cat_legend = [
        Line2D([0], [0], color=CATEGORY_STYLES[c][0], lw=5, label=CATEGORY_STYLES[c][2])
        for c in ("t2_ctrl", "t2_inoc", "t2_ablation", "stage1_exploiter")
    ]
    ax_bar.legend(handles=cat_legend, loc="lower right", fontsize=8.0)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_trait_directions_and_metrics(
    trait_summary: TraitMappingSummary,
    records: Sequence[CheckpointRecord],
    out_path: str | Path,
) -> Path:
    """Figure 4: Trait-direction cosine matrix (with n & LOO R^2) + LOO Elo & 1v1/2v2 trade-off."""
    _apply_style()
    traits = trait_summary.trait_names
    t_cnt = len(traits)
    cos_mat = trait_summary.cosine_matrix

    fig = plt.figure(figsize=(17.2, 7.8), dpi=220, constrained_layout=True)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0], figure=fig)

    # Left panel spanning both rows: trait cosine heatmap
    ax_hm = fig.add_subplot(gs[:, 0])
    im = ax_hm.imshow(cos_mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")

    tick_labels = []
    for t in traits:
        f = trait_summary.fits[t]
        tick_labels.append(f"{t}\n(n={f.n_samples}, R²_LOO={f.r2_loo_cv:.2f})")

    ax_hm.set_xticks(range(t_cnt))
    ax_hm.set_yticks(range(t_cnt))
    ax_hm.set_xticklabels(traits, rotation=42, ha="right", fontsize=8.5)
    ax_hm.set_yticklabels(tick_labels, fontsize=8.2)
    for idx, t in enumerate(traits):
        if trait_summary.fits[t].r2_loo_cv >= 0.35:
            ax_hm.get_yticklabels()[idx].set_fontweight("bold")

    for i in range(t_cnt):
        for j in range(t_cnt):
            val = float(cos_mat[i, j])
            txt_col = "white" if abs(val) > 0.55 else "#1f2328"
            ax_hm.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.6, color=txt_col)

    cbar = fig.colorbar(im, ax=ax_hm, shrink=0.82, pad=0.02)
    cbar.set_label("PCA-Subspace Trait Cosine cos(û_a, û_b)", fontsize=9.5)
    ax_hm.set_title("Pairwise Cosines of Ridge Trait Vectors (Top-6 Weight PCA)\nBold labels indicate LOO R² >= 0.35")

    # Top-right: 1v1_elo LOO-CV predicted vs actual
    ax_loo = fig.add_subplot(gs[0, 1])
    if "1v1_elo" in trait_summary.fits:
        f_elo = trait_summary.fits["1v1_elo"]
        rec_by_name = {r.name: r for r in records}
        cols = [
            CATEGORY_STYLES.get(rec_by_name[n].category if n in rec_by_name else "other", ("#1f77b4", "o", ""))[0]
            for n in f_elo.checkpoint_names
        ]
        ax_loo.scatter(f_elo.y_true, f_elo.y_pred_loo, c=cols, s=62, edgecolors="#1f2328", linewidths=0.7, zorder=4)
        lo = min(float(f_elo.y_true.min()), float(f_elo.y_pred_loo.min())) - 60.0
        hi = max(float(f_elo.y_true.max()), float(f_elo.y_pred_loo.max())) + 60.0
        ax_loo.plot([lo, hi], [lo, hi], "--", color="#57606a", lw=1.0, label="y = x")
        ax_loo.set_xlim(lo, hi)
        ax_loo.set_ylim(lo, hi)

        # Annotate frontier & early milestones
        to_lbl = {"gen5_core_1b", "gen5_core_4b", "t2_21b_ctrl", "t2_24b_exit", "t2_25_ctrl", "t2_26_inoc", "t2_27_ctrl", "t2_27_inoc"}
        lx, ly, lt = [], [], []
        for idx, nm in enumerate(f_elo.checkpoint_names):
            if nm in to_lbl:
                lx.append(float(f_elo.y_true[idx]))
                ly.append(float(f_elo.y_pred_loo[idx]))
                lt.append(_short_ckpt_label(nm))
        _place_labels_non_overlapping(ax_loo, lx, ly, lt, fontsize=7.2)
        ax_loo.set_xlabel("Actual Joint 1v1 BT Elo")
        ax_loo.set_ylabel("LOO-CV Predicted 1v1 Elo")
        ax_loo.set_title(
            f"Linear Weight-Subspace Readout of 1v1 Elo\n"
            f"n={f_elo.n_samples}, k={f_elo.n_components}, LOO R²={f_elo.r2_loo_cv:.3f} (r={f_elo.pearson_r_loo:.3f})"
        )
        ax_loo.grid(True)

    # Bottom-right: 1v1 Elo vs 2v2 Elo trade-off (colored by 3v3 Elo)
    ax_tr = fig.add_subplot(gs[1, 1])
    pts = [
        r for r in records
        if r.elo_1v1 is not None and r.elo_2v2 is not None
    ]
    if pts:
        xs = [float(r.elo_1v1) for r in pts]
        ys = [float(r.elo_2v2) for r in pts]
        cs = [float(r.elo_3v3) if r.elo_3v3 is not None else 2100.0 for r in pts]
        sc = ax_tr.scatter(xs, ys, c=cs, cmap="plasma", s=68, edgecolors="#1f2328", linewidths=0.7, zorder=4)
        cbar_tr = fig.colorbar(sc, ax=ax_tr, pad=0.02)
        cbar_tr.set_label("3v3 BT Elo", fontsize=8.8)

        xr = max(max(xs) - min(xs), 1.0)
        yr = max(max(ys) - min(ys), 1.0)
        ax_tr.set_xlim(min(xs) - 0.14 * xr, max(xs) + 0.14 * xr)
        ax_tr.set_ylim(min(ys) - 0.16 * yr, max(ys) + 0.18 * yr)

        key_pts = {"t2_21c_ctrl", "t2_22_ctrl", "t2_22b_cur", "t2_24a_ppg", "t2_24b_exit", "t2_25_ctrl", "t2_25_inoc", "t2_26_ctrl", "t2_26_inoc", "t2_27_ctrl", "t2_27_inoc"}
        lx, ly, lt = [], [], []
        for r in pts:
            if r.name in key_pts:
                lx.append(float(r.elo_1v1))
                ly.append(float(r.elo_2v2))
                lt.append(_short_ckpt_label(r.name))
        _place_labels_non_overlapping(ax_tr, lx, ly, lt, fontsize=7.1)
        r_12 = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) >= 3 else 0.0
        ax_tr.set_xlabel("Joint 1v1 BT Elo")
        ax_tr.set_ylabel("2v2 BT Elo (external suite)")
        ax_tr.set_title(f"1v1 vs 2v2 Mode Elo Trade-off (n={len(pts)}, Pearson r={r_12:+.3f})")
        ax_tr.grid(True)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
