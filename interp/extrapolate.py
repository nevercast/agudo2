"""Weight-space / PC / logit-ensemble extrapolation & RocketSim match evaluations."""
from __future__ import annotations

import argparse
import gc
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
import torch.nn as nn

from rl.eval.behavioral_metrics import BehavioralTracker, aggregate_behavioral_records
from rl.eval.fast_batch import BatchedEvalContext, _entity_tx_act_batch, _normal_one_sided_p
from rl.models import ActorCriticEntityTx
from rl.zoo.bundle import load_checkpoint_bundle, save_checkpoint_bundle
from sim_core import TERMINAL_NORMAL, make_sim_group

from interp.checkpoints import (
    CheckpointRecord,
    discover_checkpoints,
    extract_shared_keys,
    load_parameter_matrix,
)
from interp.manifold import WeightPCAResult, compute_weight_pca
from interp.plots import _apply_style
from interp.run_initial_analysis import RL_LINEAGE_CATEGORIES
from interp.traits import TraitMappingSummary, fit_trait_directions

SCALE_1B_L2: float = 8.15


class LogitEnsemblePolicy(nn.Module):
    """Functional logit-space ensemble `w * logits_a + (1 - w) * logits_b` for EntityTx."""

    def __init__(
        self,
        model_a: ActorCriticEntityTx,
        model_b: ActorCriticEntityTx,
        *,
        weight_a: float = 0.5,
    ) -> None:
        super().__init__()
        if model_a.is_factored != model_b.is_factored:
            raise ValueError("LogitEnsemblePolicy requires matching action spaces.")
        self.model_a = model_a
        self.model_b = model_b
        self.weight_a = float(weight_a)
        self.is_factored = bool(model_a.is_factored)
        self.actor_trunk = model_a.actor_trunk

    def actor_logits(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        pads: torch.Tensor | None = None,
    ) -> torch.Tensor:
        la = self.model_a.actor_logits(entities, entity_mask, action_mask, pads=pads)
        lb = self.model_b.actor_logits(entities, entity_mask, action_mask, pads=pads)
        return self.weight_a * la + (1.0 - self.weight_a) * lb


@dataclass
class ExtrapolatedVariant:
    """Constructed weight-space or functional variant around `t2_27_ctrl`."""

    name: str
    family: str
    description: str
    bundle_dir: Path | None
    model: nn.Module
    l2_from_ctrl: float
    l2_from_inoc: float
    off_manifold_norm_k6: float | None = None
    off_manifold_frac_k6: float | None = None


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        raise ValueError("Cannot normalize zero vector.")
    return vec / norm


def build_weight_variant_vectors(
    param_matrix: np.ndarray,
    records: Sequence[CheckpointRecord],
    pca_rl: WeightPCAResult,
    traits_rl: TraitMappingSummary,
    *,
    scale_1b: float = SCALE_1B_L2,
) -> dict[str, tuple[str, str, np.ndarray]]:
    """Compute exact actor parameter vectors for all extrapolation and denoising variants."""
    idx_by_name = {r.name: i for i, r in enumerate(records)}
    for req in ("t2_27_ctrl", "t2_27_inoc", "t2_26_inoc", "t2_22b_cur"):
        if req not in idx_by_name:
            raise KeyError(f"Required checkpoint {req!r} missing from discovered records.")

    th_ctrl = np.asarray(param_matrix[idx_by_name["t2_27_ctrl"]], dtype=np.float64)
    th_inoc = np.asarray(param_matrix[idx_by_name["t2_27_inoc"]], dtype=np.float64)
    th_26 = np.asarray(param_matrix[idx_by_name["t2_26_inoc"]], dtype=np.float64)
    th_22b = np.asarray(param_matrix[idx_by_name["t2_22b_cur"]], dtype=np.float64)

    # 1. 50/50 Soup baseline
    th_soup50 = 0.5 * th_ctrl + 0.5 * th_inoc

    # 2. Top-6 RL PC projection denoising: P_6(theta_27_ctrl - theta_centroid) + theta_centroid
    k_denoise = min(6, pca_rl.n_components)
    v_k = pca_rl.components[:k_denoise]
    # Note: in compute_weight_pca(..., ref_name='t2_27_ctrl'), mean_delta = theta_centroid - theta_ctrl.
    if pca_rl.ref_name == "t2_27_ctrl":
        th_centroid = th_ctrl + pca_rl.mean_delta
    else:
        i_ref = idx_by_name[pca_rl.ref_name]
        th_centroid = np.asarray(param_matrix[i_ref], dtype=np.float64) + pca_rl.mean_delta
    delta_ctrl = th_ctrl - th_centroid
    th_denoise_k6 = th_centroid + ((delta_ctrl @ v_k.T) @ v_k)

    # 3. Multi-step 6B trajectory ray (11B t2_22b_cur -> 17B t2_27_ctrl)
    u_6b = _normalize(th_ctrl - th_22b)
    # 4. Recent 1B ray (16B t2_26_inoc -> 17B t2_27_ctrl)
    u_1b = _normalize(th_ctrl - th_26)

    # 5. Ridge top-6-PC Elo directions
    u_1v1 = _normalize(traits_rl.fits["1v1_elo"].unit_dir_weight)
    if "2v2_elo" in traits_rl.fits and "3v3_elo" in traits_rl.fits:
        u_team = _normalize(
            0.5 * traits_rl.fits["2v2_elo"].unit_dir_weight
            + 0.5 * traits_rl.fits["3v3_elo"].unit_dir_weight
        )
    elif "2v2_elo" in traits_rl.fits:
        u_team = _normalize(traits_rl.fits["2v2_elo"].unit_dir_weight)
    else:
        u_team = _normalize(traits_rl.fits["3v3_elo"].unit_dir_weight)

    variants: dict[str, tuple[str, str, np.ndarray]] = {
        "soup50": ("baseline", "0.5 * ctrl + 0.5 * inoc", th_soup50),
        "pc_denoise_k6": ("denoise", "Top-6 RL PC projection (strips PC7+ noise)", th_denoise_k6),
        "jump_6b_025": ("jump_6b", f"+0.25*8.15 along 6B ray (11B->17B)", th_ctrl + (0.25 * scale_1b) * u_6b),
        "jump_6b_050": ("jump_6b", f"+0.50*8.15 along 6B ray (11B->17B)", th_ctrl + (0.50 * scale_1b) * u_6b),
        "jump_6b_100": ("jump_6b", f"+1.00*8.15 along 6B ray (11B->17B)", th_ctrl + (1.00 * scale_1b) * u_6b),
        "jump_1b_050": ("jump_1b", f"+0.50*8.15 along 1B ray (16B->17B)", th_ctrl + (0.50 * scale_1b) * u_1b),
        "jump_1b_100": ("jump_1b", f"+1.00*8.15 along 1B ray (16B->17B)", th_ctrl + (1.00 * scale_1b) * u_1b),
        "pc_elo_step_1v1": ("pc_elo", "+6.0 L2 along top-6-PC 1v1_elo Ridge dir", th_ctrl + 6.0 * u_1v1),
        "pc_elo_step_team": ("pc_elo", "+6.0 L2 along top-6-PC 2v2/3v3_elo Ridge dir", th_ctrl + 6.0 * u_team),
    }
    return variants


def apply_actor_vector_to_model(
    base_bundle_dir: str | Path,
    actor_vec: np.ndarray,
    key_slices: Sequence[tuple[str, slice, tuple[int, ...]]],
    *,
    save_dir: str | Path | None = None,
    run_name: str = "extrap_variant",
) -> ActorCriticEntityTx:
    """Instantiate an ActorCriticEntityTx from `base_bundle_dir` with replaced actor weights."""
    base_model, base_meta, _ = load_checkpoint_bundle(
        base_bundle_dir, device="cpu", load_train_state=False
    )
    sd = {k: v.clone() for k, v in base_model.state_dict().items()}
    for key, slc, shape in key_slices:
        arr = np.asarray(actor_vec[slc], dtype=np.float32).reshape(shape)
        sd[key] = torch.from_numpy(arr.copy())
    base_model.load_state_dict(sd)
    base_model.eval()

    if save_dir is not None:
        save_checkpoint_bundle(
            save_dir,
            base_model,
            step=base_meta.step,
            iteration=base_meta.iteration,
            run_name=run_name,
            parent_policy_hash=base_meta.policy_hash,
        )
    return base_model


def _compute_off_manifold_stats(
    vec: np.ndarray,
    th_ctrl: np.ndarray,
    pca_rl: WeightPCAResult,
    k: int = 6,
) -> tuple[float, float]:
    th_centroid = th_ctrl + pca_rl.mean_delta
    delta = vec - th_centroid
    v_k = pca_rl.components[: min(k, pca_rl.n_components)]
    proj = (delta @ v_k.T) @ v_k
    res_norm = float(np.linalg.norm(delta - proj))
    tot_norm = float(np.linalg.norm(delta))
    return res_norm, (res_norm / tot_norm if tot_norm > 1e-12 else 0.0)


@torch.no_grad()
def eval_vs_external_with_behavior(
    ctx: BatchedEvalContext,
    model_a: nn.Module,
    *,
    opp_name: str = "chronos",
    team_size: int = 1,
    seed_pairs: int = 8,
    regulation_seconds: float = 180.0,
    base_seed: int = 900000,
    kickoff_window_seconds: float = 5.0,
    tick_skip: int = 8,
    action_delay: int = 7,
    include_raw_behavioral: bool = False,
) -> dict[str, Any]:
    """Paired side-swapped 1v1/2v2/3v3 eval vs batched external bot with BehavioralTracker."""
    n_pairs = max(1, int(seed_pairs))
    ts = max(1, int(team_size))
    p_per_arena = 2 * ts
    t_skip = max(1, int(tick_skip))
    step_dt = float(t_skip) / 120.0
    hz = 120.0 / float(t_skip)
    reg_steps = max(1, int(round(float(regulation_seconds) * hz)))
    ko_steps = int(round(float(kickoff_window_seconds) * hz))

    was_train = bool(getattr(model_a, "training", False))
    if hasattr(model_a, "eval"):
        model_a.eval()
    opp_key = opp_name.strip().lower()
    opp_bot = ctx._get_external_bot(opp_key)

    t_per_grp = max(1, min(n_pairs, max(1, ctx.sim_threads // 2)))
    sim_kwargs: dict[str, Any] = {
        "num_arenas": n_pairs,
        "team_size": ts,
        "base_seed": int(base_seed),
        "num_threads": t_per_grp,
        "tick_skip": t_skip,
        "action_delay": min(t_skip - 1, max(0, int(action_delay))),
        "no_touch_seconds": 0.0,
        "max_episode_seconds": 0.0,
        "collision_meshes_dir": ctx.repo_root / "assets",
        "pin_memory": False,
        "use_direct_controls": True,
    }
    grp0, buf0 = make_sim_group(**sim_kwargs)
    grp1, buf1 = make_sim_group(**sim_kwargs)
    n_games = 2 * n_pairs
    trackers = [BehavioralTracker(team_size=ts) for _ in range(n_games)]
    ag = np.zeros(n_games, dtype=np.int64)
    og = np.zeros(n_games, dtype=np.int64)
    ako = np.zeros(n_games, dtype=np.int64)
    oko = np.zeros(n_games, dtype=np.int64)
    steps_since_ko = np.zeros(n_games, dtype=np.int64)

    try:
        grp0.reset_all()
        grp1.reset_all()
        blue_idx = torch.tensor(
            [a * p_per_arena + lp for a in range(n_pairs) for lp in range(ts)], dtype=torch.long
        )
        orange_idx = torch.tensor(
            [a * p_per_arena + lp for a in range(n_pairs) for lp in range(ts, p_per_arena)],
            dtype=torch.long,
        )
        n_half = int(blue_idx.numel())
        opp_lps_all = [lp for _a in range(n_pairs) for lp in range(ts, p_per_arena)] + [
            lp for _a in range(n_pairs) for lp in range(ts)
        ]

        for _ in range(reg_steps):
            ent_a = torch.cat([buf0.entities[blue_idx], buf1.entities[orange_idx]], dim=0)
            em_a = torch.cat([buf0.entity_mask[blue_idx], buf1.entity_mask[orange_idx]], dim=0)
            am_a = torch.cat([buf0.action_mask[blue_idx], buf1.action_mask[orange_idx]], dim=0)
            ctrls_a = _entity_tx_act_batch(
                model_a,  # type: ignore[arg-type]
                ent_a,
                em_a,
                am_a,
                device=ctx.device,
                use_bf16=ctx.use_bf16,
                temperature=0.0,
            )
            buf0.controls[blue_idx] = ctrls_a[:n_half]
            buf1.controls[orange_idx] = ctrls_a[n_half:]

            st0 = [grp0.get_arena_state(a) for a in range(n_pairs)]
            st1 = [grp1.get_arena_state(a) for a in range(n_pairs)]
            for a in range(n_pairs):
                trackers[a].observe(st0[a], step_dt)
                trackers[n_pairs + a].observe(st1[a], step_dt)

            opp_states = [s for s in st0 for _ in range(ts)] + [s for s in st1 for _ in range(ts)]
            opp_am = torch.cat([buf0.action_mask[orange_idx], buf1.action_mask[blue_idx]], dim=0)
            _, ctrls_b_np = opp_bot.act_batch_controls(opp_states, opp_lps_all, opp_am, need_action90=False)
            ctrls_b = torch.from_numpy(np.ascontiguousarray(ctrls_b_np, dtype=np.float32))
            buf0.controls[orange_idx] = ctrls_b[:n_half]
            buf1.controls[blue_idx] = ctrls_b[n_half:]

            grp0.step_first_half_async()
            grp1.step_first_half_async()
            grp0.sync()
            grp1.sync()
            grp0.step_second_half_async()
            grp1.step_second_half_async()
            grp0.sync()
            grp1.sync()
            steps_since_ko += 1

            t0 = buf0.terminals[0::p_per_arena].numpy()
            if np.any(t0 == TERMINAL_NORMAL):
                r0 = buf0.rewards[0::p_per_arena, 0].numpy()
                for a in np.nonzero(t0 == TERMINAL_NORMAL)[0]:
                    ai = int(a)
                    is_ko = int(steps_since_ko[ai] <= ko_steps)
                    if r0[ai] > 0.0:
                        ag[ai] += 1
                        ako[ai] += is_ko
                        trackers[ai].on_goal(0)
                    elif r0[ai] < 0.0:
                        og[ai] += 1
                        oko[ai] += is_ko
                        trackers[ai].on_goal(1)
                    else:
                        trackers[ai].reset_kickoff()
                    steps_since_ko[ai] = 0

            t1 = buf1.terminals[0::p_per_arena].numpy()
            if np.any(t1 == TERMINAL_NORMAL):
                r1 = buf1.rewards[0::p_per_arena, 0].numpy()
                for a in np.nonzero(t1 == TERMINAL_NORMAL)[0]:
                    ai = int(a)
                    gi = n_pairs + ai
                    is_ko = int(steps_since_ko[gi] <= ko_steps)
                    if r1[ai] > 0.0:
                        og[gi] += 1
                        oko[gi] += is_ko
                        trackers[gi].on_goal(0)
                    elif r1[ai] < 0.0:
                        ag[gi] += 1
                        ako[gi] += is_ko
                        trackers[gi].on_goal(1)
                    else:
                        trackers[gi].reset_kickoff()
                    steps_since_ko[gi] = 0
    finally:
        del grp0, grp1, buf0, buf1
        if was_train and hasattr(model_a, "train"):
            model_a.train()

    beh_records = [
        {"side": 0 if i < n_pairs else 1, "behavioral_raw": trackers[i].export_raw()}
        for i in range(n_games)
    ]
    beh_summary = aggregate_behavioral_records(beh_records)
    cand_beh = beh_summary.get("cand", {})

    wins = int((ag > og).sum())
    draws = int((ag == og).sum())
    losses = int((ag < og).sum())
    pts = float(wins) + 0.5 * float(draws)
    wr = pts / float(n_games)
    se = math.sqrt(max(wr * (1.0 - wr), 1e-4) / float(n_games))
    tot_ag = int(ag.sum())
    tot_og = int(og.sum())
    tot_ako = int(ako.sum())
    tot_oko = int(oko.sum())
    open_for = tot_ag - tot_ako
    open_against = tot_og - tot_oko
    op_a = ag - ako
    op_o = og - oko
    pair_op_gd = ((op_a[:n_pairs] - op_o[:n_pairs]) + (op_a[n_pairs:] - op_o[n_pairs:])).astype(np.float64)
    p_gd_mean = float(pair_op_gd.mean())
    p_gd_se = float(pair_op_gd.std(ddof=1) / math.sqrt(n_pairs)) if n_pairs > 1 else 0.0

    out = {
        "mode": f"{ts}v{ts}",
        "opp": f"external_{opp_key}",
        "games": n_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "winrate": round(wr, 4),
        "se": round(se, 4),
        "ci95": [round(max(0.0, wr - 1.96 * se), 4), round(min(1.0, wr + 1.96 * se), 4)],
        "p_value_one_sided": round(_normal_one_sided_p(pts, n_games, p0=0.5), 6),
        "goals_for": tot_ag,
        "goals_against": tot_og,
        "ko_for": tot_ako,
        "ko_against": tot_oko,
        "open_for": open_for,
        "open_against": open_against,
        "open_play_gd_per_game": round((open_for - open_against) / float(n_games), 4),
        "pair_op_gd_list": [int(x) for x in pair_op_gd.tolist()],
        "pair_op_gd_mean": round(p_gd_mean, 4),
        "pair_op_gd_se": round(p_gd_se, 4),
        "slow_roller_goals_conceded": int(cand_beh.get("slow_roller_goals_conceded", 0)),
        "behavioral_cand": cand_beh,
    }
    if include_raw_behavioral:
        out["behavioral_raw_records"] = beh_records
    return out


@torch.no_grad()
def eval_vs_chronos_with_behavior(
    ctx: BatchedEvalContext,
    model_a: nn.Module,
    *,
    team_size: int = 1,
    seed_pairs: int = 8,
    regulation_seconds: float = 180.0,
    base_seed: int = 900000,
    kickoff_window_seconds: float = 5.0,
    tick_skip: int = 8,
    action_delay: int = 7,
    include_raw_behavioral: bool = False,
) -> dict[str, Any]:
    """Backwards-compatible wrapper for paired eval vs external_chronos."""
    return eval_vs_external_with_behavior(
        ctx,
        model_a,
        opp_name="chronos",
        team_size=team_size,
        seed_pairs=seed_pairs,
        regulation_seconds=regulation_seconds,
        base_seed=base_seed,
        kickoff_window_seconds=kickoff_window_seconds,
        tick_skip=tick_skip,
        action_delay=action_delay,
    )


def plot_extrapolation_sweeps(
    chronos_results: dict[str, dict[str, Any]],
    h2h_results: dict[str, dict[str, Any]],
    variant_meta: dict[str, dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Plot 4-panel extrapolation sweep results vs Chronos (winrate, open-play GD, slow-rollers) + H2H."""
    _apply_style()
    order = [
        "t2_27_ctrl",
        "t2_27_inoc",
        "soup50",
        "logit_ens_ctrl_inoc",
        "pc_denoise_k6",
        "jump_6b_025",
        "jump_6b_050",
        "jump_6b_100",
        "jump_1b_050",
        "jump_1b_100",
        "pc_elo_step_1v1",
        "pc_elo_step_team",
    ]
    names = [n for n in order if n in chronos_results]
    fam_colors = {
        "baseline": "#24292f",
        "ensemble": "#17becf",
        "denoise": "#9467bd",
        "jump_6b": "#1f77b4",
        "jump_1b": "#ff7f0e",
        "pc_elo": "#2ca02c",
    }
    cols = [fam_colors.get(variant_meta[n]["family"], "#555555") for n in names]
    x = np.arange(len(names))

    fig, axes = plt.subplots(2, 2, figsize=(17.5, 10.2), dpi=220, constrained_layout=True)

    # Panel A: 1v1 Chronos Winrate (16g) with 1-SE error bars
    ax_wr = axes[0, 0]
    wrs = [100.0 * chronos_results[n]["winrate"] for n in names]
    ses = [100.0 * chronos_results[n]["se"] for n in names]
    bars = ax_wr.bar(x, wrs, yerr=ses, capsize=3, color=cols, edgecolor="#1f2328", linewidth=0.6, zorder=3)
    ctrl_wr = 100.0 * chronos_results["t2_27_ctrl"]["winrate"] if "t2_27_ctrl" in chronos_results else 18.75
    ax_wr.axhline(ctrl_wr, color="#24292f", ls="--", lw=1.1, label=f"t2_27_ctrl baseline ({ctrl_wr:.1f}%)")
    for b, val in zip(bars, wrs):
        ax_wr.text(b.get_x() + b.get_width() / 2.0, val + 2.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax_wr.set_xticks(x)
    ax_wr.set_xticklabels(names, rotation=32, ha="right", fontsize=8.0)
    ax_wr.set_ylim(0, max(max(wrs) + 14, 45))
    ax_wr.set_ylabel("1v1 Winrate vs Chronos (%)")
    ax_wr.set_title("1v1 Chronos Winrate Across Weight/PC/Logit Variants (16g @ 180s, ±1 SE)")
    ax_wr.legend(loc="upper right", fontsize=8.2)
    ax_wr.grid(True, axis="y")

    # Panel B: Open-Play GD/game vs Chronos
    ax_gd = axes[0, 1]
    gds = [chronos_results[n]["open_play_gd_per_game"] for n in names]
    bars_gd = ax_gd.bar(x, gds, color=cols, edgecolor="#1f2328", linewidth=0.6, zorder=3)
    ctrl_gd = chronos_results["t2_27_ctrl"]["open_play_gd_per_game"] if "t2_27_ctrl" in chronos_results else 0.0
    ax_gd.axhline(ctrl_gd, color="#24292f", ls="--", lw=1.1, label=f"t2_27_ctrl ({ctrl_gd:+.2f}/g)")
    ax_gd.axhline(0.0, color="#6e7781", lw=0.8)
    for b, val in zip(bars_gd, gds):
        offset = -0.25 if val < 0 else 0.15
        va = "top" if val < 0 else "bottom"
        ax_gd.text(b.get_x() + b.get_width() / 2.0, val + offset, f"{val:+.2f}", ha="center", va=va, fontsize=7.4)
    ax_gd.set_xticks(x)
    ax_gd.set_xticklabels(names, rotation=32, ha="right", fontsize=8.0)
    ax_gd.set_ylim(min(min(gds) - 1.2, -5.5), max(max(gds) + 1.0, 1.0))
    ax_gd.set_ylabel("Open-Play Goal Diff / Game vs Chronos")
    ax_gd.set_title("Open-Play Goal Differential / Game vs Chronos (excludes KO goals)")
    ax_gd.legend(loc="lower right", fontsize=8.2)
    ax_gd.grid(True, axis="y")

    # Panel C: Slow-Roller Goals Conceded vs Chronos (16g total)
    ax_sr = axes[1, 0]
    srs = [chronos_results[n]["slow_roller_goals_conceded"] for n in names]
    bars_sr = ax_sr.bar(x, srs, color=cols, edgecolor="#1f2328", linewidth=0.6, zorder=3)
    ctrl_sr = chronos_results["t2_27_ctrl"]["slow_roller_goals_conceded"] if "t2_27_ctrl" in chronos_results else 0
    ax_sr.axhline(ctrl_sr, color="#24292f", ls="--", lw=1.1, label=f"t2_27_ctrl ({ctrl_sr} slow-rollers)")
    for b, val in zip(bars_sr, srs):
        ax_sr.text(b.get_x() + b.get_width() / 2.0, val + 0.25, f"{val}", ha="center", va="bottom", fontsize=7.8)
    ax_sr.set_xticks(x)
    ax_sr.set_xticklabels(names, rotation=32, ha="right", fontsize=8.0)
    ax_sr.set_ylim(0, max(max(srs) + 2.5, 6))
    ax_sr.set_ylabel("Slow-Roller Goals Conceded (16 games)")
    ax_sr.set_title("Goal-Line Slow-Roller Goals Conceded vs Chronos (Lower is Better)")
    ax_sr.legend(loc="upper right", fontsize=8.2)
    ax_sr.grid(True, axis="y")

    # Panel D: Direct 30-game 1v1 H2H vs t2_27_ctrl
    ax_h2h = axes[1, 1]
    if h2h_results:
        h_names = list(h2h_results.keys())
        hx = np.arange(len(h_names))
        h_wrs = [100.0 * h2h_results[n]["winrate"] for n in h_names]
        h_ses = [100.0 * h2h_results[n]["se"] for n in h_names]
        h_cols = [fam_colors.get(variant_meta[n]["family"], "#1f77b4") for n in h_names]
        bars_h = ax_h2h.bar(hx, h_wrs, yerr=h_ses, capsize=4, color=h_cols, edgecolor="#1f2328", linewidth=0.7, width=0.52, zorder=3)
        ax_h2h.axhline(50.0, color="#d62728", ls="--", lw=1.2, label="50% parity vs t2_27_ctrl")
        for b, nm, val in zip(bars_h, h_names, h_wrs):
            r = h2h_results[nm]
            op_gd = r["open_goals_a"] - r["open_goals_b"]
            ax_h2h.text(
                b.get_x() + b.get_width() / 2.0,
                val + h_ses[h_names.index(nm)] + 1.8,
                f"{val:.1f}% ({r['wins']}W-{r['draws']}D-{r['losses']}L)\nOP GD={op_gd:+d}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
        ax_h2h.set_xticks(hx)
        ax_h2h.set_xticklabels(h_names, rotation=15, ha="right", fontsize=8.8)
        ax_h2h.set_ylim(0, max(max(h_wrs) + 18, 75))
        ax_h2h.set_ylabel("Direct H2H Winrate vs t2_27_ctrl (%)")
        ax_h2h.set_title("30-Game Paired 1v1 H2H vs t2_27_ctrl (Top Extrapolations + PC Denoise)")
        ax_h2h.legend(loc="upper right", fontsize=8.2)
        ax_h2h.grid(True, axis="y")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def run_extrapolation_suite(
    repo_root: str | Path = ".",
    output_dir: str | Path = "interp/outputs",
    *,
    chronos_seed_pairs: int = 8,
    h2h_seed_pairs: int = 15,
    regulation_seconds: float = 180.0,
) -> dict[str, Any]:
    """Construct weight/PC/logit variants, evaluate vs Chronos and H2H vs t2_27_ctrl."""
    t_start = time.perf_counter()
    torch.set_num_threads(1)

    root = Path(repo_root).resolve()
    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out_dir = out_dir / "extrap_ckpts"
    ckpt_out_dir.mkdir(parents=True, exist_ok=True)

    records = discover_checkpoints(root)
    shared_keys, _ = extract_shared_keys(records, prefixes=("actor_trunk.", "actor_head."))
    param_mat, key_slices = load_parameter_matrix(records, shared_keys, dtype=np.dtype(np.float64))

    rl_idx = [i for i, r in enumerate(records) if r.category in RL_LINEAGE_CATEGORIES]
    rl_recs = [records[i] for i in rl_idx]
    pca_rl = compute_weight_pca(
        param_mat[rl_idx], [r.name for r in rl_recs], key_slices, ref_name="t2_27_ctrl", normalized=False, n_components=12
    )
    traits_rl = fit_trait_directions(pca_rl, records, k_components=6)

    idx_by_name = {r.name: i for i, r in enumerate(records)}
    ctrl_rec = records[idx_by_name["t2_27_ctrl"]]
    inoc_rec = records[idx_by_name["t2_27_inoc"]]
    th_ctrl = param_mat[idx_by_name["t2_27_ctrl"]]
    th_inoc = param_mat[idx_by_name["t2_27_inoc"]]

    weight_specs = build_weight_variant_vectors(param_mat, records, pca_rl, traits_rl)

    variants: dict[str, ExtrapolatedVariant] = {}
    model_ctrl, _, _ = load_checkpoint_bundle(ctrl_rec.path, device="cpu", load_train_state=False)
    model_ctrl.eval()
    model_inoc, _, _ = load_checkpoint_bundle(inoc_rec.path, device="cpu", load_train_state=False)
    model_inoc.eval()

    res_ctrl_k6, frac_ctrl_k6 = _compute_off_manifold_stats(th_ctrl, th_ctrl, pca_rl, k=6)
    res_inoc_k6, frac_inoc_k6 = _compute_off_manifold_stats(th_inoc, th_ctrl, pca_rl, k=6)
    variants["t2_27_ctrl"] = ExtrapolatedVariant(
        name="t2_27_ctrl",
        family="baseline",
        description="17B Stage-2 control baseline",
        bundle_dir=ctrl_rec.path,
        model=model_ctrl,
        l2_from_ctrl=0.0,
        l2_from_inoc=float(np.linalg.norm(th_ctrl - th_inoc)),
        off_manifold_norm_k6=res_ctrl_k6,
        off_manifold_frac_k6=frac_ctrl_k6,
    )
    variants["t2_27_inoc"] = ExtrapolatedVariant(
        name="t2_27_inoc",
        family="baseline",
        description="17B Stage-2 inoculated baseline",
        bundle_dir=inoc_rec.path,
        model=model_inoc,
        l2_from_ctrl=float(np.linalg.norm(th_inoc - th_ctrl)),
        l2_from_inoc=0.0,
        off_manifold_norm_k6=res_inoc_k6,
        off_manifold_frac_k6=frac_inoc_k6,
    )

    for vname, (family, desc, vec) in weight_specs.items():
        bdir = ckpt_out_dir / vname
        mdl = apply_actor_vector_to_model(
            ctrl_rec.path, vec, key_slices, save_dir=bdir, run_name=vname
        )
        res_k6, frac_k6 = _compute_off_manifold_stats(vec, th_ctrl, pca_rl, k=6)
        variants[vname] = ExtrapolatedVariant(
            name=vname,
            family=family,
            description=desc,
            bundle_dir=bdir,
            model=mdl,
            l2_from_ctrl=float(np.linalg.norm(vec - th_ctrl)),
            l2_from_inoc=float(np.linalg.norm(vec - th_inoc)),
            off_manifold_norm_k6=res_k6,
            off_manifold_frac_k6=frac_k6,
        )

    variants["logit_ens_ctrl_inoc"] = ExtrapolatedVariant(
        name="logit_ens_ctrl_inoc",
        family="ensemble",
        description="0.5 * logits(t2_27_ctrl) + 0.5 * logits(t2_27_inoc)",
        bundle_dir=None,
        model=LogitEnsemblePolicy(model_ctrl, model_inoc, weight_a=0.5),
        l2_from_ctrl=0.0,
        l2_from_inoc=0.0,
    )

    del param_mat
    gc.collect()
    print(f"[extrapolate] Built {len(variants)} variants in {time.perf_counter() - t_start:.1f}s", flush=True)

    ctx = BatchedEvalContext(device="cpu", sim_threads=4, repo_root=root)

    # 1. Paired 16g Chronos sweep across all 12 variants
    chronos_results: dict[str, dict[str, Any]] = {}
    for vname, var in variants.items():
        t_v = time.perf_counter()
        res = eval_vs_chronos_with_behavior(
            ctx,
            var.model,
            seed_pairs=chronos_seed_pairs,
            regulation_seconds=regulation_seconds,
            base_seed=900000,
        )
        chronos_results[vname] = res
        print(
            f"[extrapolate] vs Chronos | {vname:20s} | WR={res['winrate']*100:5.1f}% "
            f"({res['wins']}W-{res['draws']}D-{res['losses']}L) | OP_GD={res['open_play_gd_per_game']:+.2f}/g "
            f"| slowR={res['slow_roller_goals_conceded']} | {time.perf_counter()-t_v:.1f}s",
            flush=True,
        )

    # 2. Pick top-2 promising weight extrapolations + pc_denoise_k6 for 30g H2H vs t2_27_ctrl
    extrap_candidates = [
        n for n, v in variants.items() if v.family in ("jump_6b", "jump_1b", "pc_elo")
    ]
    extrap_candidates.sort(
        key=lambda n: (
            chronos_results[n]["winrate"],
            chronos_results[n]["open_play_gd_per_game"],
            -chronos_results[n]["slow_roller_goals_conceded"],
        ),
        reverse=True,
    )
    h2h_targets = extrap_candidates[:2] + ["pc_denoise_k6"]
    h2h_results: dict[str, dict[str, Any]] = {}
    for idx, vname in enumerate(h2h_targets):
        t_h = time.perf_counter()
        res = ctx.eval_models_h2h(
            model_a=variants[vname].model,
            model_b=model_ctrl,
            team_size=1,
            seed_pairs=h2h_seed_pairs,
            regulation_seconds=regulation_seconds,
            base_seed=910000 + idx * 1000,
            label_b="t2_27_ctrl",
        )
        h2h_results[vname] = res
        print(
            f"[extrapolate] H2H vs ctrl | {vname:20s} | WR={res['winrate']*100:5.1f}% "
            f"({res['wins']}W-{res['draws']}D-{res['losses']}L) | OP={res['open_goals_a']}-{res['open_goals_b']} "
            f"| {time.perf_counter()-t_h:.1f}s",
            flush=True,
        )

    variant_meta = {
        n: {
            "family": v.family,
            "description": v.description,
            "bundle_dir": str(v.bundle_dir) if v.bundle_dir else None,
            "l2_from_ctrl": round(v.l2_from_ctrl, 6),
            "l2_from_inoc": round(v.l2_from_inoc, 6),
            "off_manifold_norm_k6": round(v.off_manifold_norm_k6, 6) if v.off_manifold_norm_k6 is not None else None,
            "off_manifold_frac_k6": round(v.off_manifold_frac_k6, 6) if v.off_manifold_frac_k6 is not None else None,
        }
        for n, v in variants.items()
    }

    plot_path = plot_extrapolation_sweeps(
        chronos_results, h2h_results, variant_meta, out_dir / "06_extrapolation_sweeps.png"
    )

    findings = {
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "scale_1b_l2": SCALE_1B_L2,
        "chronos_seed_pairs": chronos_seed_pairs,
        "h2h_seed_pairs": h2h_seed_pairs,
        "regulation_seconds": regulation_seconds,
        "h2h_selected_targets": h2h_targets,
        "variants": variant_meta,
        "chronos_evals": chronos_results,
        "h2h_vs_t2_27_ctrl": h2h_results,
        "outputs": {
            "plot": str(plot_path),
            "extrap_ckpts_dir": str(ckpt_out_dir),
        },
    }
    json_path = out_dir / "followup_findings.json"
    json_path.write_text(json.dumps(findings, indent=2) + "\n", encoding="utf-8")
    findings["outputs"]["json"] = str(json_path)
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description="Run agudo2 extrapolation & ensemble evals.")
    parser.add_argument("--repo-root", default=".", help="Repository root")
    parser.add_argument("--output-dir", default="interp/outputs", help="Output directory")
    parser.add_argument("--chronos-seed-pairs", type=int, default=8, help="Paired seeds vs Chronos")
    parser.add_argument("--h2h-seed-pairs", type=int, default=15, help="Paired seeds for H2H vs ctrl")
    parser.add_argument("--regulation-seconds", type=float, default=180.0, help="Match length (s)")
    args = parser.parse_args()

    res = run_extrapolation_suite(
        repo_root=args.repo_root,
        output_dir=args.output_dir,
        chronos_seed_pairs=args.chronos_seed_pairs,
        h2h_seed_pairs=args.h2h_seed_pairs,
        regulation_seconds=args.regulation_seconds,
    )
    print(f"[extrapolate] Finished all evals in {res['wall_seconds']}s | json={res['outputs']['json']}")


if __name__ == "__main__":
    main()
