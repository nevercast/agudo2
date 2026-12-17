"""CLI probe for the Counterfactual ExIt Wayfinder + Block-Soup Steering prototype.

Runs Gumbel MuZero lookahead (`GumbelMuZeroSearcher`) on a small bank of critic-surprise
blunder snapshots (`ArenaSnapshot`), computes the steepest-descent ExIt parameter direction
`g = -grad_theta KL(pi_ExIt || pi_0)` across the 10 EntityTx actor blocks, scores candidate
checkpoints on both per-block gradient alignment and exact post-blunder `Delta_KL`, and
optimizes a trust-region-regularized per-block linear soup.

Example:
  python scripts/run_wayfinder_probe.py \
      --base runs/t3_cmaes_stage32/bundles/cand_rank2_g6_i6 \
      --critic runs/t3_kickstart_stage1/checkpoints/milestone_002000000000 \
      --candidates \
          runs/t3_cmaes_stage32/bundles/cand_rank1_g0_i11 \
          runs/t3_cmaes_stage32/bundles/cand_rank3_g6_i9 \
          runs/t3_kickstart_stage1/checkpoints/milestone_001500000000 \
          runs/t3_kickstart_stage1/checkpoints/milestone_002000000000 \
          runs/tier2_ablations/checkpoints/gen5_20b \
      --bank data/kaggle_replays_v2/drill_critic_surprise_2v2.bin \
      --max-states 64 \
      --num-simulations 16
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from interp.merge_search.recipes import materialize_merged_bundle
from interp.wayfinder import (
    compute_block_wayfinder_grad,
    load_candidate_vectors,
    score_candidate_alignment,
    steer_block_soup,
)
from rl.curriculum.dataset import load_snapshot_bank
from rl.distill.search_labeler import GumbelMuZeroSearcher, SearchConfig
from rl.distill.teachers import DistillTeacher
from rl.zoo.bundle import load_checkpoint_bundle
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, ArenaSnapshot


def _resolve_device(device_arg: str) -> torch.device:
    d = str(device_arg or "auto").strip().lower()
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(d)


def _parse_candidate_spec(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        label, raw_path = spec.split("=", 1)
        p = Path(raw_path.strip())
        return label.strip() or p.name, p
    p = Path(spec.strip())
    return p.name, p


def _extract_obs_from_snapshots(
    sim_grp: Any,
    sim_buf: Any,
    n_sim_arenas: int,
    p_per_arena: int,
    snapshots: list[ArenaSnapshot],
    ego_lps: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract bit-exact `(entities, entity_mask, action_mask)` via batched `restore_snapshots`."""
    n = len(snapshots)
    entities = torch.empty((n, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    entity_mask = torch.empty((n, ENTITY_COUNT), dtype=torch.uint8)
    action_mask = torch.empty((n, NUM_ACTIONS), dtype=torch.uint8)
    if n == 0:
        return entities, entity_mask, action_mask

    cap = max(1, int(n_sim_arenas))
    for start in range(0, n, cap):
        batch_snaps = snapshots[start : start + cap]
        batch_lps = ego_lps[start : start + cap]
        n_real = len(batch_snaps)
        padded = (
            batch_snaps
            if n_real == cap
            else batch_snaps + [batch_snaps[0]] * (cap - n_real)
        )
        sim_grp.restore_snapshots(padded)
        flat_idx = torch.tensor(
            [i * p_per_arena + int(batch_lps[i]) for i in range(n_real)],
            dtype=torch.long,
        )
        entities[start : start + n_real].copy_(sim_buf.entities[flat_idx])
        entity_mask[start : start + n_real].copy_(sim_buf.entity_mask[flat_idx])
        action_mask[start : start + n_real].copy_(sim_buf.action_mask[flat_idx])
    return entities, entity_mask, action_mask


def _sample_sim_baseline_obs(
    sim_grp: Any,
    sim_buf: Any,
    n_sim_arenas: int,
    p_per_arena: int,
    team_size: int,
    n_states: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample lightweight procedural/kickoff baseline observations for anchor KL checking."""
    if n_states <= 0:
        return (
            torch.empty((0, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32),
            torch.empty((0, ENTITY_COUNT), dtype=torch.uint8),
            torch.empty((0, NUM_ACTIONS), dtype=torch.uint8),
        )
    rng = np.random.default_rng(seed + 9191)
    if hasattr(sim_grp, "set_setter_weights"):
        sim_grp.set_setter_weights([0.25, 0.75, 0.0])
    ent_chunks: list[torch.Tensor] = []
    em_chunks: list[torch.Tensor] = []
    am_chunks: list[torch.Tensor] = []
    collected = 0
    while collected < n_states:
        sim_grp.reset_all()
        # Step a few frames with random zero/coast controls to get diverse valid masks
        for _ in range(3):
            sim_grp.step_first_half_async()
            sim_grp.sync()
            ctrls = np.zeros((n_sim_arenas * p_per_arena, 8), dtype=np.float32)
            ctrls[:, 0] = rng.choice([-1.0, 0.0, 1.0], size=ctrls.shape[0]).astype(np.float32)
            ctrls[:, 1] = rng.uniform(-1.0, 1.0, size=ctrls.shape[0]).astype(np.float32)
            sim_buf.controls.copy_(torch.from_numpy(ctrls))
            sim_grp.step_second_half_async()
            sim_grp.sync()
        take = min(n_sim_arenas, n_states - collected)
        flat_idx = torch.tensor(
            [i * p_per_arena + (i % team_size) for i in range(take)], dtype=torch.long
        )
        ent_chunks.append(sim_buf.entities[flat_idx].clone())
        em_chunks.append(sim_buf.entity_mask[flat_idx].clone())
        am_chunks.append(sim_buf.action_mask[flat_idx].clone())
        collected += take
    return (
        torch.cat(ent_chunks, dim=0),
        torch.cat(em_chunks, dim=0),
        torch.cat(am_chunks, dim=0),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Counterfactual ExIt Wayfinder probe + block-soup steering."
    )
    p.add_argument("--base", required=True, help="Base EntityTx bundle directory (theta_0)")
    p.add_argument("--critic", required=True, help="Critic bundle directory (HL-Gauss or scalar)")
    p.add_argument(
        "--candidates",
        nargs="+",
        required=True,
        help="Candidate bundle paths (optionally label=path)",
    )
    p.add_argument("--bank", required=True, help="Snapshot bank .bin (AG2BANK1)")
    p.add_argument(
        "--baseline-bank",
        default=None,
        help="Optional baseline snapshot bank .bin for anchor KL evaluation",
    )
    p.add_argument("--baseline-states", type=int, default=64, help="Baseline states if no --baseline-bank")
    p.add_argument("--max-states", type=int, default=64, help="Max blunder root states to search")
    p.add_argument(
        "--stride",
        type=int,
        default=0,
        help="Snapshot subsampling stride (0 = auto 4 if len >= 4*max_states else 1)",
    )
    p.add_argument("--num-simulations", type=int, default=16, help="MCTS simulations per root")
    p.add_argument("--num-candidates", type=int, default=8, help="Gumbel-Top-m root candidates")
    p.add_argument("--edge-steps", type=int, default=1, help="Decision steps per MCTS edge")
    p.add_argument(
        "--opp-policy",
        default="student",
        choices=["student", "teacher"],
        help="Opponent rollout policy inside MCTS",
    )
    p.add_argument(
        "--opp-teacher",
        default=None,
        help="Optional external teacher spec (e.g. nexto, galactus) if --opp-policy teacher",
    )
    p.add_argument("--search-batch-roots", type=int, default=8)
    p.add_argument("--sim-threads", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=20261217)
    p.add_argument("--kl-anchor-weight", type=float, default=0.25)
    p.add_argument("--l2-weight", type=float, default=1e-3)
    p.add_argument("--soup-steps", type=int, default=60)
    p.add_argument("--soup-lr", type=float, default=0.08)
    p.add_argument("--w-min", type=float, default=-0.50)
    p.add_argument("--w-max", type=float, default=1.50)
    p.add_argument("--top-k-swaps", type=int, default=8)
    p.add_argument(
        "--out-json",
        default="interp/outputs/wayfinder_probe.json",
        help="Output JSON report path",
    )
    p.add_argument(
        "--out-bundle",
        default=None,
        help="Optional directory to materialize steered soup checkpoint bundle",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    device = _resolve_device(args.device)

    snaps_all, bank_meta = load_snapshot_bank(args.bank)
    if not snaps_all:
        raise RuntimeError(f"Snapshot bank {args.bank!r} is empty")
    stride = int(args.stride)
    if stride <= 0:
        stride = 4 if len(snaps_all) >= 4 * int(args.max_states) else 1
    snaps = snaps_all[::stride][: int(args.max_states)]
    team_size = int(snaps[0].num_blue)
    if any(s.num_blue != team_size or s.num_orange != team_size for s in snaps):
        raise ValueError("Wayfinder probe requires symmetric team sizes matching snaps[0]")
    ego_lps = [i % team_size for i in range(len(snaps))]

    cand_specs = [_parse_candidate_spec(s) for s in args.candidates]
    base_vec, cand_vecs, key_slices, partition = load_candidate_vectors(
        args.base, cand_specs, partition_preset="10block"
    )

    base_model, base_meta, _ = load_checkpoint_bundle(
        args.base, device=device, load_train_state=False
    )
    base_model.eval()
    critic_model, _, _ = load_checkpoint_bundle(
        args.critic, device=device, load_train_state=False
    )
    critic_model.eval()

    teacher_spec = args.opp_teacher if (args.opp_policy == "teacher" and args.opp_teacher) else args.base
    teacher = DistillTeacher(teacher_spec, device=device, repo_root=REPO_ROOT)

    sim_threads = int(args.sim_threads) if int(args.sim_threads) > 0 else min(8, os.cpu_count() or 4)
    search_cfg = SearchConfig(
        teacher=str(teacher_spec),
        init_bundle=str(args.base),
        out_dir=str(Path(args.out_json).parent),
        repo_root=str(REPO_ROOT),
        num_simulations=int(args.num_simulations),
        num_candidates=int(args.num_candidates),
        edge_steps=int(args.edge_steps),
        prior_source="student",
        ego_rollout_policy="student",
        opp_rollout_policy=str(args.opp_policy),
        search_batch_roots=int(args.search_batch_roots),
        sim_threads=sim_threads,
        device=str(device),
        seed=int(args.seed),
    )
    t_search0 = time.perf_counter()
    searcher = GumbelMuZeroSearcher(
        team_size=team_size,
        student=base_model,
        critic=critic_model,
        teacher=teacher,
        cfg=search_cfg,
        device=device,
    )

    entities, entity_mask, action_mask = _extract_obs_from_snapshots(
        searcher.sim_grp,
        searcher.sim_buf,
        searcher.n_sim_arenas,
        searcher.p_per_arena,
        snaps,
        ego_lps,
    )
    torch_gen = torch.Generator(device="cpu")
    torch_gen.manual_seed(int(args.seed) + 17)
    pi_exit, search_stats = searcher.search_roots(
        snaps,
        ego_lps,
        entities=entities,
        entity_mask=entity_mask,
        legal_mask90=action_mask.bool(),
        generator=torch_gen,
    )
    t_search1 = time.perf_counter()

    # Optional independent baseline anchor states
    if args.baseline_bank:
        b_snaps, _ = load_snapshot_bank(args.baseline_bank)
        b_snaps = [s for s in b_snaps if s.num_blue == team_size and s.num_orange == team_size]
        b_take = min(len(b_snaps), max(1, int(args.baseline_states)))
        b_snaps = b_snaps[:b_take]
        b_lps = [i % team_size for i in range(len(b_snaps))]
        base_ent, base_em, base_am = _extract_obs_from_snapshots(
            searcher.sim_grp,
            searcher.sim_buf,
            searcher.n_sim_arenas,
            searcher.p_per_arena,
            b_snaps,
            b_lps,
        )
    elif int(args.baseline_states) > 0:
        base_ent, base_em, base_am = _sample_sim_baseline_obs(
            searcher.sim_grp,
            searcher.sim_buf,
            searcher.n_sim_arenas,
            searcher.p_per_arena,
            team_size,
            int(args.baseline_states),
            int(args.seed),
        )
    else:
        base_ent = base_em = base_am = None

    del searcher

    # 1) Gradient Wayfinder
    t_grad0 = time.perf_counter()
    wf = compute_block_wayfinder_grad(
        base_model,
        entities,
        entity_mask,
        action_mask,
        pi_exit,
        key_slices=key_slices,
        partition=partition,
        batch_size=int(args.batch_size),
        device=device,
    )
    t_grad1 = time.perf_counter()

    # 2) Candidate Alignment + Post-Blunder Delta_KL
    scores = score_candidate_alignment(
        base_model,
        base_vec,
        cand_vecs,
        wf,
        entities,
        entity_mask,
        action_mask,
        pi_exit,
        baseline_entities=base_ent,
        baseline_entity_mask=base_em,
        baseline_action_mask=base_am,
        batch_size=int(args.batch_size),
        device=device,
    )
    t_score1 = time.perf_counter()

    # 3) Wayfinder Block Soup Steering
    soup_res = steer_block_soup(
        base_model,
        base_vec,
        cand_vecs,
        wf,
        entities,
        entity_mask,
        action_mask,
        pi_exit,
        base_name=Path(args.base).name,
        baseline_entities=base_ent,
        baseline_entity_mask=base_em,
        baseline_action_mask=base_am,
        kl_anchor_weight=float(args.kl_anchor_weight),
        l2_weight=float(args.l2_weight),
        weight_bounds=(float(args.w_min), float(args.w_max)),
        steps=int(args.soup_steps),
        lr=float(args.soup_lr),
        batch_size=int(args.batch_size),
        top_k_swaps=int(args.top_k_swaps),
        device=device,
    )
    t_end = time.perf_counter()

    if args.out_bundle:
        materialize_merged_bundle(
            args.base,
            soup_res.soup_vector,
            key_slices,
            args.out_bundle,
            run_name=f"wayfinder_soup_{Path(args.base).name}",
            recipe_metadata={
                "base": str(args.base),
                "critic": str(args.critic),
                "bank": str(args.bank),
                "task_names": list(soup_res.task_names),
                "block_names": list(soup_res.block_names),
                "block_weights": np.round(soup_res.block_weights, 6).tolist(),
                "kl_exit_before": soup_res.kl_exit_before,
                "kl_exit_after": soup_res.kl_exit_after,
                "delta_kl_exit": soup_res.delta_kl_exit,
                "kl_baseline_after": soup_res.kl_baseline_after,
            },
        )

    # Print concise empirical summary
    print("=" * 78)
    print(
        f"[WAYFINDER] base={Path(args.base).name} critic={Path(args.critic).name} "
        f"bank={Path(args.bank).name} (N={wf.num_states}, {team_size}v{team_size}, device={device})"
    )
    print(
        f"[SEARCH]    sims={args.num_simulations} m={args.num_candidates} "
        f"override={search_stats.get('override_rate', 0.0):.3f} "
        f"q_gain={search_stats.get('expected_q_gain', 0.0):.4f} "
        f"depth={search_stats.get('mean_tree_depth', 0.0):.2f} "
        f"({t_search1 - t_search0:.2f}s)"
    )
    print(
        f"[BASE]      KL(pi_ExIt || pi_0)={wf.kl_base_mean:.5f}  "
        f"match={wf.action_match_rate:.3f}  ||g||_2={wf.total_grad_norm:.4f} "
        f"(grad={t_grad1 - t_grad0:.2f}s)"
    )
    print("\n[BLOCK GRADIENT NORMS]")
    for b_name in partition.block_names:
        print(f"  {b_name:12s}: ||g_b||_2 = {wf.block_grad_norms[b_name]:.5f}")

    print("\n[CANDIDATE ALIGNMENT & POST-BLUNDER DELTA_KL]")
    hdr = (
        f"  {'candidate':22s} | {'dL2':>6s} | {'dot':>9s} | {'cos':>7s} | "
        f"{'KL_exit':>8s} | {'DeltaKL':>8s} | {'KL_base':>8s} | {'match':>5s}"
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for sc in sorted(scores, key=lambda x: x.delta_kl, reverse=True):
        kb_str = f"{sc.kl_baseline:8.5f}" if sc.kl_baseline is not None else "     n/a"
        print(
            f"  {sc.name:22s} | {sc.delta_l2:6.3f} | {sc.total_dot:+9.4f} | "
            f"{sc.total_cosine:+7.4f} | {sc.kl_exit:8.5f} | {sc.delta_kl:+8.5f} | "
            f"{kb_str} | {sc.action_match_rate:5.3f}"
        )

    print("\n[PER-BLOCK COSINE ALIGNMENT]")
    b_cols = " ".join(f"{b[:8]:>8s}" for b in partition.block_names)
    print(f"  {'candidate':22s} | {b_cols}")
    for sc in scores:
        vals = " ".join(f"{sc.block_cosine[b]:+8.4f}" for b in partition.block_names)
        print(f"  {sc.name:22s} | {vals}")

    print("\n[WAYFINDER BLOCK SOUP]")
    print(
        f"  KL_exit: {soup_res.kl_exit_before:.5f} -> {soup_res.kl_exit_after:.5f} "
        f"(Delta_KL={soup_res.delta_kl_exit:+.5f}) | "
        f"KL_baseline={soup_res.kl_baseline_after:.5f} | "
        f"dL2={soup_res.delta_l2:.3f} | "
        f"match: {soup_res.action_match_before:.3f} -> {soup_res.action_match_after:.3f}"
    )
    if soup_res.top_block_swaps:
        print("\n[TOP PREDICTED SINGLE-BLOCK SWAPS]")
        for sw in soup_res.top_block_swaps[:5]:
            print(
                f"  {sw['block']:12s} <- {sw['candidate']:20s} | "
                f"dot={sw['linear_dot_pred']:+.5f} | "
                f"Delta_KL={sw['delta_kl_exit']:+.5f} | "
                f"KL_anc={sw['kl_anchor']:.5f}"
            )
    print(f"\n[TIMING] total={t_end - t_start:.2f}s (score={t_score1 - t_grad1:.2f}s, soup={t_end - t_score1:.2f}s)")
    print("=" * 78)

    payload = {
        "meta": {
            "base": str(args.base),
            "base_run_name": base_meta.run_name,
            "critic": str(args.critic),
            "bank": str(args.bank),
            "bank_metadata": bank_meta,
            "team_size": team_size,
            "num_states": wf.num_states,
            "stride": stride,
            "device": str(device),
            "num_simulations": int(args.num_simulations),
            "num_candidates": int(args.num_candidates),
            "opp_policy": str(args.opp_policy),
            "elapsed_seconds": round(t_end - t_start, 3),
        },
        "search_stats": search_stats,
        "wayfinder_grad": {
            "kl_base_mean": wf.kl_base_mean,
            "total_grad_norm": wf.total_grad_norm,
            "action_match_rate": wf.action_match_rate,
            "block_grad_norms": wf.block_grad_norms,
        },
        "candidates": [
            {
                "name": sc.name,
                "delta_l2": sc.delta_l2,
                "total_dot": sc.total_dot,
                "total_cosine": sc.total_cosine,
                "kl_exit": sc.kl_exit,
                "delta_kl": sc.delta_kl,
                "kl_baseline": sc.kl_baseline,
                "action_match_rate": sc.action_match_rate,
                "block_dot": sc.block_dot,
                "block_cosine": sc.block_cosine,
                "block_delta_l2": sc.block_delta_l2,
            }
            for sc in scores
        ],
        "block_soup": {
            "task_names": list(soup_res.task_names),
            "block_names": list(soup_res.block_names),
            "block_weights": np.round(soup_res.block_weights, 6).tolist(),
            "kl_exit_before": soup_res.kl_exit_before,
            "kl_exit_after": soup_res.kl_exit_after,
            "delta_kl_exit": soup_res.delta_kl_exit,
            "kl_baseline_after": soup_res.kl_baseline_after,
            "delta_l2": soup_res.delta_l2,
            "action_match_before": soup_res.action_match_before,
            "action_match_after": soup_res.action_match_after,
            "top_block_swaps": soup_res.top_block_swaps,
        },
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    main()
