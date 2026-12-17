"""End-to-end CMA-ES + DARE-TIES manifold merge optimizer and Stage-2 validator."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from interp.merge_search.blocks import (
    TaskVectorCatalog,
    build_bundle_task_catalog,
    build_sprint_task_catalog,
)
from interp.merge_search.cma_es import CMAES
from interp.merge_search.evaluator import (
    DEFAULT_STAGE1A_SPECS,
    DEFAULT_STAGE1B_SPECS,
    EvalStageSpec,
    FastMultiModeEvaluator,
)
from interp.merge_search.fitness import (
    FitnessConfig,
    MatchupStats,
    assert_no_ripple_keys,
    compute_manifold_fitness,
    pareto_nondominated_indices,
)
from interp.merge_search.recipes import (
    MergeSearchSpace,
    generate_dare_crn_masks,
    materialize_merged_bundle,
    synthesize_actor_vector,
)

WARM_START_PRESETS: dict[str, dict[str, float]] = {
    "soup_19b_20b_50": {"gen5_18b": 0.0, "gen5_19b": 0.5, "gen5_20b": 0.5, "u3_noripple": 0.0},
    "soup_19b_20b_75": {"gen5_18b": 0.0, "gen5_19b": 0.25, "gen5_20b": 0.75, "u3_noripple": 0.0},
    "soup_18b_19b_20b": {
        "gen5_18b": 1.0 / 3.0,
        "gen5_19b": 1.0 / 3.0,
        "gen5_20b": 1.0 / 3.0,
        "u3_noripple": 0.0,
    },
    "soup_u3_hybrid": {"gen5_18b": 0.15, "gen5_19b": 0.45, "gen5_20b": 0.40, "u3_noripple": 0.25},
}


def resolve_warm_start_weights(task_names: Sequence[str], preset: str) -> np.ndarray:
    """Map a named soup preset onto `task_names` (0.0 for extra Tier-2 leaf tasks)."""
    if preset not in WARM_START_PRESETS:
        raise ValueError(f"Unknown warm-start preset {preset!r}; expected one of {sorted(WARM_START_PRESETS)}")
    mapping = WARM_START_PRESETS[preset]
    return np.array([float(mapping.get(nm, 0.0)) for nm in task_names], dtype=np.float64)


_FIVE_TO_TEN_BLOCK_MAP: dict[str, str] = {
    "in_embed": "embed_pads",
    "pad_cross": "embed_pads",
    "block0_attn": "block0",
    "block0_mlp": "block0",
    "block1_attn": "block1",
    "block1_mlp": "block1",
    "block2_attn": "block2",
    "block2_mlp": "block2",
    "pool_norm": "readout_head",
    "actor_head": "readout_head",
}


def lift_recipe_to_search_space(
    recipe_path: str | Path,
    catalog: TaskVectorCatalog,
    space: MergeSearchSpace,
    *,
    init_dare_p: float = 0.05,
    init_trim_keep: float = 0.90,
) -> np.ndarray:
    """Load `merge_recipe.json` and map block/task weights onto `catalog` + `space` (e.g. 5group -> 10block)."""
    raw = json.loads(Path(recipe_path).read_text(encoding="utf-8"))
    assert_no_ripple_keys(raw, context="lift_recipe_to_search_space")
    src_blocks: list[str] = list(raw["block_names"])
    src_tasks: list[str] = list(raw["task_names"])
    decoded = raw["decoded"]
    src_w = np.asarray(decoded["block_weights"], dtype=np.float64)
    if src_w.shape != (len(src_blocks), len(src_tasks)):
        raise ValueError(f"Unexpected block_weights shape {src_w.shape}")

    src_block_idx = {b: i for i, b in enumerate(src_blocks)}
    src_task_idx = {t: i for i, t in enumerate(src_tasks)}

    dst_w = np.zeros((catalog.partition.num_blocks, catalog.num_tasks), dtype=np.float64)
    for b_i, b_name in enumerate(catalog.partition.block_names):
        if b_name in src_block_idx:
            src_bi = src_block_idx[b_name]
        elif b_name in _FIVE_TO_TEN_BLOCK_MAP and _FIVE_TO_TEN_BLOCK_MAP[b_name] in src_block_idx:
            src_bi = src_block_idx[_FIVE_TO_TEN_BLOCK_MAP[b_name]]
        else:
            raise ValueError(f"Cannot map target block {b_name!r} from source blocks {src_blocks}")
        for t_j, t_name in enumerate(catalog.task_names):
            if t_name in src_task_idx:
                dst_w[b_i, t_j] = src_w[src_bi, src_task_idx[t_name]]

    parts: list[np.ndarray] = [dst_w.reshape(-1)]
    if space.recipe_kind == "block_dare_ties":
        src_dp = decoded.get("dare_drop_rates", [])
        dst_dp = np.full(catalog.num_tasks, float(init_dare_p), dtype=np.float64)
        for t_j, t_name in enumerate(catalog.task_names):
            if t_name in src_task_idx and src_task_idx[t_name] < len(src_dp):
                dst_dp[t_j] = float(src_dp[src_task_idx[t_name]])
        trim_k = float(decoded.get("trim_keep_frac", init_trim_keep))
        parts.extend([dst_dp, np.array([trim_k], dtype=np.float64)])

    lo, hi = space.bounds()
    return np.clip(np.concatenate(parts), lo, hi)


def compute_per_block_delta_l2(
    catalog: TaskVectorCatalog,
    actor_vector: np.ndarray,
) -> dict[str, float]:
    """Compute per-block and total L2 displacement relative to `catalog.base_vector`."""
    diff = actor_vector - catalog.base_vector
    out = {
        blk.name: round(float(np.linalg.norm(diff[blk.indices])), 6)
        for blk in catalog.partition.blocks
    }
    out["total_actor_l2"] = round(float(np.linalg.norm(diff)), 6)
    return out


_WORKER_STATE: dict[str, Any] = {}


def _init_eval_worker(cfg: dict[str, Any]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    if cfg.get("bundle_task_catalog"):
        catalog = build_bundle_task_catalog(
            cfg["base_bundle"],
            [(str(x[0]), str(x[1])) for x in cfg["bundle_task_bundles"]],
            base_label=str(cfg.get("base_name", "base")),
            partition_preset=cfg["partition_preset"],
        )
    else:
        catalog = build_sprint_task_catalog(
            cfg["repo_root"],
            base_name=cfg["base_name"],
            anchor_names=tuple(cfg["anchor_names"]),
            include_u3_noripple=bool(cfg["include_u3_noripple"]),
            extra_leaf_pairs=tuple(tuple(x) for x in cfg["extra_leaf_pairs"]),
            partition_preset=cfg["partition_preset"],
        )
    space = MergeSearchSpace(
        recipe_kind=cfg["recipe_kind"],
        num_blocks=catalog.partition.num_blocks,
        num_tasks=catalog.num_tasks,
    )
    dare_crn = generate_dare_crn_masks(catalog.num_tasks, catalog.total_dim, seed=int(cfg["dare_seed"]))
    ev = FastMultiModeEvaluator(
        catalog.base_path,
        repo_root=cfg["repo_root"],
        device=cfg["device"],
        use_bf16=True,
        sim_threads=int(cfg["sim_threads"]),
        cache_sim_groups=True,
    )
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "catalog": catalog,
            "space": space,
            "dare_crn": dare_crn,
            "ev": ev,
            "stage1a_specs": tuple(cfg["stage1a_specs"]),
            "stage1b_specs": tuple(cfg["stage1b_specs"]),
            "gate_min_chronos_wr": cfg.get("gate_min_chronos_wr"),
            "gate_min_gal_gd": cfg.get("gate_min_gal_gd"),
        }
    )


def _eval_genome_worker(genome_list: list[float]) -> dict[str, dict[str, Any]]:
    st = _WORKER_STATE
    catalog: TaskVectorCatalog = st["catalog"]
    space: MergeSearchSpace = st["space"]
    ev: FastMultiModeEvaluator = st["ev"]
    genome = np.asarray(genome_list, dtype=np.float64)
    actor_vec = synthesize_actor_vector(catalog, space, genome, dare_crn_uniforms=st["dare_crn"])

    gate_chr = st["gate_min_chronos_wr"]
    gate_gal = st["gate_min_gal_gd"]

    def _gate(res1a: dict[str, MatchupStats]) -> bool:
        if gate_chr is not None and "1v1_chronos" in res1a and res1a["1v1_chronos"].winrate < float(gate_chr):
            return False
        if gate_gal is not None and "1v1_galactus" in res1a and res1a["1v1_galactus"].total_gd_per_game <= float(gate_gal):
            return False
        return True

    matchups = ev.evaluate_candidate(
        actor_vec,
        catalog.key_slices,
        stage1a_specs=st["stage1a_specs"],
        stage1b_specs=st["stage1b_specs"],
        stage1b_gate_fn=_gate if (gate_chr is not None or gate_gal is not None) else None,
    )
    return {k: asdict(v) for k, v in matchups.items()}


def run_cmaes_manifold_search(
    catalog: TaskVectorCatalog,
    *,
    recipe_kind: str = "block_dare_ties",
    warm_start: str = "soup_19b_20b_50",
    warm_start_genome: Sequence[float] | None = None,
    generations: int = 16,
    pop_size: int | None = 12,
    sigma: float = 0.25,
    init_dare_p: float = 0.05,
    init_trim_keep: float = 0.90,
    seed: int = 20261216,
    fitness_cfg: FitnessConfig | None = None,
    evaluate_actor_fn: Callable[[np.ndarray, int, int], dict[str, MatchupStats]] | None = None,
    evaluator: FastMultiModeEvaluator | None = None,
    num_workers: int = 1,
    worker_catalog_cfg: dict[str, Any] | None = None,
    stage1a_specs: Sequence[EvalStageSpec] = DEFAULT_STAGE1A_SPECS,
    stage1b_specs: Sequence[EvalStageSpec] = DEFAULT_STAGE1B_SPECS,
    stage1b_gate_fn: Callable[[dict[str, MatchupStats]], bool] | None = None,
    expected_matchup_keys: Sequence[str] | None = None,
    output_dir: str | Path | None = None,
    top_k_save: int = 3,
) -> dict[str, Any]:
    """Run CMA-ES over block-wise DARE-TIES / Linear Soup manifold without any Ripple access."""
    t0 = time.perf_counter()
    f_cfg = fitness_cfg or FitnessConfig()
    space = MergeSearchSpace(
        recipe_kind=recipe_kind,
        num_blocks=catalog.partition.num_blocks,
        num_tasks=catalog.num_tasks,
    )
    if warm_start_genome is not None:
        mean0 = np.asarray(warm_start_genome, dtype=np.float64)
        if mean0.shape != (space.dim,):
            raise ValueError(f"warm_start_genome must have shape ({space.dim},), got {mean0.shape}")
        lo, hi = space.bounds()
        mean0 = np.clip(mean0, lo, hi)
    else:
        init_w = resolve_warm_start_weights(catalog.task_names, warm_start)
        # Interior warm-start for DARE/TIES avoids ~50% Gen-0 boundary collisions & penalties
        mean0 = space.encode_uniform_soup(
            init_w,
            dare_drop_rates=np.full(catalog.num_tasks, float(init_dare_p), dtype=np.float64),
            trim_keep_frac=float(init_trim_keep),
        )
    cma = CMAES(
        mean=mean0,
        sigma=float(sigma),
        pop_size=pop_size,
        bounds=space.bounds(),
        seed=int(seed),
    )
    dare_crn = generate_dare_crn_masks(catalog.num_tasks, catalog.total_dim, seed=int(seed) + 1)

    use_parallel = int(num_workers) > 1 and evaluate_actor_fn is None
    if not use_parallel and evaluate_actor_fn is None and evaluator is None:
        raise ValueError("Either `evaluate_actor_fn`, `evaluator`, or `num_workers > 1` with `worker_catalog_cfg` must be provided")

    eff_expected_keys: list[str] | None = (
        list(expected_matchup_keys)
        if expected_matchup_keys is not None
        else ([s.key for s in (*stage1a_specs, *stage1b_specs)] if (evaluator is not None or use_parallel) else None)
    )
    if eff_expected_keys is not None:
        assert_no_ripple_keys(eff_expected_keys, context="run_cmaes_manifold_search.expected_keys")

    history: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []

    pool_ex: concurrent.futures.ProcessPoolExecutor | None = None
    if use_parallel:
        if worker_catalog_cfg is None:
            raise ValueError("`worker_catalog_cfg` is required when `num_workers > 1`")
        init_cfg = {
            **worker_catalog_cfg,
            "recipe_kind": recipe_kind,
            "partition_preset": catalog.partition.preset,
            "dare_seed": int(seed) + 1,
            "stage1a_specs": list(stage1a_specs),
            "stage1b_specs": list(stage1b_specs),
        }
        mp_ctx = multiprocessing.get_context("spawn")
        pool_ex = concurrent.futures.ProcessPoolExecutor(
            max_workers=int(num_workers),
            mp_context=mp_ctx,
            initializer=_init_eval_worker,
            initargs=(init_cfg,),
        )

    try:
        for gen in range(int(generations)):
            t_gen0 = time.perf_counter()
            pop = cma.ask()
            gen_fits: list[float] = []
            gen_records: list[dict[str, Any]] = []

            if pool_ex is not None:
                raw_results = list(pool_ex.map(_eval_genome_worker, [pop[i].tolist() for i in range(pop.shape[0])]))
                batch_matchups: list[dict[str, MatchupStats]] = [
                    {k: MatchupStats(**v) for k, v in raw_m.items()} for raw_m in raw_results
                ]
            else:
                batch_matchups = []
                for idx in range(pop.shape[0]):
                    genome = pop[idx]
                    actor_vec = synthesize_actor_vector(catalog, space, genome, dare_crn_uniforms=dare_crn)
                    if evaluate_actor_fn is not None:
                        matchups = evaluate_actor_fn(actor_vec, gen, idx)
                    else:
                        assert evaluator is not None
                        matchups = evaluator.evaluate_candidate(
                            actor_vec,
                            catalog.key_slices,
                            stage1a_specs=stage1a_specs,
                            stage1b_specs=stage1b_specs,
                            stage1b_gate_fn=stage1b_gate_fn,
                        )
                    batch_matchups.append(matchups)

            for idx, matchups in enumerate(batch_matchups):
                genome = pop[idx]
                assert_no_ripple_keys(matchups, context=f"gen={gen},idx={idx}")
                fit_res = compute_manifold_fitness(
                    matchups, f_cfg, expected_matchup_keys=eff_expected_keys
                )
                fit_val = float(fit_res["fitness"])
                gen_fits.append(fit_val)

                rec = {
                    "gen": gen,
                    "idx": idx,
                    "fitness": round(fit_val, 6),
                    "genome": [round(float(v), 6) for v in genome.tolist()],
                    "matchups": {k: asdict(st) for k, st in matchups.items()},
                    "fitness_breakdown": fit_res,
                }
                gen_records.append(rec)
                all_records.append(rec)

            state = cma.tell(pop, gen_fits, maximize=True)
            best_gen_rec = max(gen_records, key=lambda r: r["fitness"])
            gen_wall = round(time.perf_counter() - t_gen0, 2)
            gen_entry = {
                "generation": gen,
                "gen_wall_seconds": gen_wall,
                "sigma": round(state.sigma, 6),
                "gen_best_fitness": best_gen_rec["fitness"],
                "gen_mean_fitness": round(float(np.mean(gen_fits)), 6),
                "overall_best_fitness": round(state.best_fitness, 6),
                "gen_best_matchups": {
                    k: {
                        "wr": v["winrate"],
                        "ko": f"{v['ko_for']}-{v['ko_against']}",
                        "op": f"{v['op_for']}-{v['op_against']}",
                    }
                    for k, v in best_gen_rec["matchups"].items()
                },
            }
            history.append(gen_entry)
            print(
                f"[gen {gen:02d}/{int(generations)}] wall={gen_wall:.1f}s sigma={state.sigma:.3f} "
                f"best={best_gen_rec['fitness']:+.4f} overall={state.best_fitness:+.4f} "
                f"matchups={gen_entry['gen_best_matchups']}",
                flush=True,
            )
    finally:
        if pool_ex is not None:
            pool_ex.shutdown(wait=True)

    # Extract Pareto-optimal non-dominated candidates over key non-Ripple objectives
    pareto_objs: list[list[float]] = []
    for rec in all_records:
        ms = rec["matchups"]
        g1 = ms.get("1v1_galactus", {})
        c1 = ms.get("1v1_chronos", {})
        g2 = ms.get("2v2_galactus", {})
        n_g1 = max(1, int(g1.get("games", 1)))
        op_gd = (g1.get("op_for", 0) - g1.get("op_against", 0)) / float(n_g1)
        ko_gd = (g1.get("ko_for", 0) - g1.get("ko_against", 0)) / float(n_g1)
        pareto_objs.append(
            [
                float(g1.get("winrate", 0.0)),
                float(op_gd),
                float(ko_gd),
                float(c1.get("winrate", 0.0)),
                float(g2.get("winrate", 0.0)),
            ]
        )

    nd_indices = pareto_nondominated_indices(pareto_objs)
    ranked = sorted(all_records, key=lambda r: -r["fitness"])
    top_candidates = ranked[: max(1, int(top_k_save))]

    saved_bundles: list[dict[str, Any]] = []
    if output_dir is not None:
        out_path = Path(output_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)
        for rank_i, rec in enumerate(top_candidates, start=1):
            genome_arr = np.asarray(rec["genome"], dtype=np.float64)
            actor_vec = synthesize_actor_vector(catalog, space, genome_arr, dare_crn_uniforms=dare_crn)
            delta_l2 = compute_per_block_delta_l2(catalog, actor_vec)
            b_name = f"cand_rank{rank_i}_g{rec['gen']}_i{rec['idx']}"
            b_dir, meta = materialize_merged_bundle(
                catalog.base_path,
                actor_vec,
                catalog.key_slices,
                out_path / "bundles" / b_name,
                run_name=b_name,
                recipe_metadata={
                    "rank": rank_i,
                    "recipe_kind": recipe_kind,
                    "partition_preset": catalog.partition.preset,
                    "block_names": list(catalog.partition.block_names),
                    "task_names": list(catalog.task_names),
                    "per_block_delta_l2": delta_l2,
                    "decoded": {
                        k: (v.tolist() if isinstance(v, np.ndarray) else v)
                        for k, v in space.decode(genome_arr).items()
                    },
                    "stage1_fitness": rec["fitness"],
                    "stage1_matchups": rec["matchups"],
                },
            )
            saved_bundles.append(
                {
                    "name": b_name,
                    "bundle_dir": str(b_dir),
                    "policy_hash": meta.policy_hash,
                    "fitness": rec["fitness"],
                    "per_block_delta_l2": delta_l2,
                }
            )

        summary = {
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "recipe_kind": recipe_kind,
            "partition_preset": catalog.partition.preset,
            "warm_start": warm_start,
            "init_dare_p": init_dare_p,
            "init_trim_keep": init_trim_keep,
            "generations": generations,
            "pop_size": cma.lam,
            "dim": space.dim,
            "task_names": list(catalog.task_names),
            "block_names": list(catalog.partition.block_names),
            "history": history,
            "pareto_front": [all_records[i] for i in nd_indices],
            "top_candidates": saved_bundles,
        }
        (out_path / "search_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return summary

    return {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "recipe_kind": recipe_kind,
        "partition_preset": catalog.partition.preset,
        "warm_start": warm_start,
        "init_dare_p": init_dare_p,
        "init_trim_keep": init_trim_keep,
        "generations": generations,
        "pop_size": cma.lam,
        "dim": space.dim,
        "history": history,
        "pareto_front": [all_records[i] for i in nd_indices],
        "top_candidates": top_candidates,
    }


def _eval_1v3_nexto_stage2(
    bundle_dir: str | Path,
    *,
    repo_root: str | Path = ".",
    seed_pairs: int = 8,
    match_seconds: float = 180.0,
    base_seed: int = 20260701,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run paired 1v3 vs Nexto handicap validation (16 games by default) for Stage-2 finalists."""
    from scripts.eval_uneven_handicap import UnevenTeamPolicy, run_uneven_game, summarize_matchup

    root = Path(repo_root).resolve()
    agudo_pol = UnevenTeamPolicy(f"agudo:{Path(bundle_dir).resolve()}", 1, root, seed=base_seed, device=device)
    nexto_pol = UnevenTeamPolicy("nexto", 3, root, seed=base_seed + 17, device="cpu")
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for i in range(max(1, int(seed_pairs))):
        seed = int(base_seed + i * 31)
        g_a = run_uneven_game(
            blue_policy=agudo_pol,
            orange_policy=nexto_pol,
            num_blue=1,
            num_orange=3,
            agudo_team=0,
            seed=seed,
            match_seconds=match_seconds,
            collision_meshes_dir=root / "assets",
        )
        g_b = run_uneven_game(
            blue_policy=nexto_pol,
            orange_policy=agudo_pol,
            num_blue=3,
            num_orange=1,
            agudo_team=1,
            seed=seed,
            match_seconds=match_seconds,
            collision_meshes_dir=root / "assets",
        )
        pairs.append((asdict(g_a), asdict(g_b)))
    summary = summarize_matchup(pairs)
    n_games = int(summary["games"])
    wr = float(summary["winrate"])
    se = float(summary.get("winrate_se", math.sqrt(max(wr * (1.0 - wr), 1e-4) / max(n_games, 1))))
    return {
        "key": "1v3_nexto",
        "games": n_games,
        "wins": int(summary["wins"]),
        "draws": int(summary["draws"]),
        "losses": int(summary["losses"]),
        "winrate": round(wr, 4),
        "se": round(se, 4),
        "ko_for": int(summary["agudo_ko_goals"]),
        "ko_against": int(summary["opp_ko_goals"]),
        "op_for": int(summary["agudo_op_goals"]),
        "op_against": int(summary["opp_op_goals"]),
        "pair_op_gd_mean": round(float(summary["pair_op_gd_mean"]), 4),
        "pair_op_gd_ci95": round(float(summary["pair_op_gd_ci95"]), 4),
        "slow_roller_goals_conceded": int(
            summary.get("behavioral", {}).get("cand", {}).get("slow_roller_goals_conceded", 0)
        ),
    }


def run_stage2_full_validation(
    bundle_dir: str | Path,
    *,
    repo_root: str | Path = ".",
    h2h_ref_bundles: Mapping[str, str | Path] | None = None,
    include_1v3_nexto: bool = True,
    uneven_seed_pairs: int = 8,
    device: str = "auto",
) -> dict[str, Any]:
    """Run full >=16g external (Chronos + GalactusV2 + 1v3 Nexto) & >=30g H2H validation (Ripple excluded!)."""
    ev = FastMultiModeEvaluator(bundle_dir, repo_root=repo_root, device=device)
    specs: list[EvalStageSpec] = [
        EvalStageSpec("1v1_galactus", "galactus", team_size=1, seed_pairs=8, regulation_seconds=180.0, base_seed=951000),
        EvalStageSpec("1v1_chronos", "chronos", team_size=1, seed_pairs=8, regulation_seconds=180.0, base_seed=952000),
        EvalStageSpec("2v2_galactus", "galactus", team_size=2, seed_pairs=8, regulation_seconds=300.0, base_seed=953000),
        EvalStageSpec("2v2_chronos", "chronos", team_size=2, seed_pairs=8, regulation_seconds=300.0, base_seed=954000),
        EvalStageSpec("3v3_galactus", "galactus", team_size=3, seed_pairs=8, regulation_seconds=300.0, base_seed=955000),
        EvalStageSpec("3v3_chronos", "chronos", team_size=3, seed_pairs=8, regulation_seconds=300.0, base_seed=956000),
    ]
    if h2h_ref_bundles:
        for r_idx, (r_name, r_path) in enumerate(h2h_ref_bundles.items()):
            assert_no_ripple_keys({r_name: str(r_path)}, context="stage2_h2h_ref")
            for m_idx, (ts, reg_s) in enumerate(((1, 180.0), (2, 300.0), (3, 300.0))):
                specs.append(
                    EvalStageSpec(
                        f"{ts}v{ts}_h2h_{r_name}",
                        str(r_path),
                        team_size=ts,
                        seed_pairs=15,
                        regulation_seconds=reg_s,
                        base_seed=960000 + r_idx * 1000 + m_idx * 100,
                    )
                )
    out: dict[str, Any] = {}
    try:
        for sp in specs:
            st = ev.eval_spec(sp)
            out[sp.key] = asdict(st)
    finally:
        ev.close()

    if include_1v3_nexto:
        out["1v3_nexto"] = _eval_1v3_nexto_stage2(
            bundle_dir,
            repo_root=repo_root,
            seed_pairs=uneven_seed_pairs,
            device=str(ev.device),
        )
    return out


def build_stage1_specs(
    *,
    stage1a_pairs: int = 4,
    stage1a_seconds: float = 180.0,
    stage1b_pairs: int = 3,
    stage1b_seconds: float = 300.0,
    include_3v3: bool = False,
    stage1b_3v3_pairs: int = 3,
    stage1b_3v3_seconds: float = 180.0,
) -> tuple[tuple[EvalStageSpec, ...], tuple[EvalStageSpec, ...]]:
    """Construct Stage-1A (1v1) and Stage-1B (2v2 + optional 3v3) CMA-ES matchup specs."""
    s1a = (
        EvalStageSpec("1v1_galactus", "galactus", team_size=1, seed_pairs=int(stage1a_pairs), regulation_seconds=float(stage1a_seconds), base_seed=911000),
        EvalStageSpec("1v1_chronos", "chronos", team_size=1, seed_pairs=int(stage1a_pairs), regulation_seconds=float(stage1a_seconds), base_seed=912000),
    )
    s1b_list: list[EvalStageSpec] = [
        EvalStageSpec("2v2_galactus", "galactus", team_size=2, seed_pairs=int(stage1b_pairs), regulation_seconds=float(stage1b_seconds), base_seed=921000),
        EvalStageSpec("2v2_chronos", "chronos", team_size=2, seed_pairs=int(stage1b_pairs), regulation_seconds=float(stage1b_seconds), base_seed=922000),
    ]
    if include_3v3:
        s1b_list.extend(
            [
                EvalStageSpec("3v3_galactus", "galactus", team_size=3, seed_pairs=int(stage1b_3v3_pairs), regulation_seconds=float(stage1b_3v3_seconds), base_seed=931000),
                EvalStageSpec("3v3_chronos", "chronos", team_size=3, seed_pairs=int(stage1b_3v3_pairs), regulation_seconds=float(stage1b_3v3_seconds), base_seed=932000),
            ]
        )
    return s1a, tuple(s1b_list)


def main() -> None:
    parser = argparse.ArgumentParser(description="CMA-ES Manifold Merge Search (Ripple-excluded).")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output-dir", default="interp/outputs/merge_search_run")
    parser.add_argument("--recipe", default="block_dare_ties", choices=("block_dare_ties", "block_linear_soup"))
    parser.add_argument("--partition", default="5group", choices=("5group", "10block"))
    parser.add_argument("--warm-start", default="soup_19b_20b_50", choices=sorted(WARM_START_PRESETS))
    parser.add_argument("--warm-start-recipe", default=None, help="Optional merge_recipe.json to lift as CMA-ES mean0")
    parser.add_argument("--base-bundle", default=None, help="Optional explicit base checkpoint bundle dir")
    parser.add_argument("--task-bundles", nargs="*", default=None, help="Optional label=path list of explicit task bundles")
    parser.add_argument("--warm-start-weights", nargs="*", default=None, help="Optional label=weight uniform warm-start weights")
    parser.add_argument("--top-k-save", type=int, default=3, help="Number of top candidates to materialize")
    parser.add_argument("--generations", type=int, default=16)
    parser.add_argument("--pop-size", type=int, default=12)
    parser.add_argument("--sigma", type=float, default=0.25)
    parser.add_argument("--init-dare-p", type=float, default=0.05)
    parser.add_argument("--init-trim-keep", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--sim-threads", type=int, default=4)
    parser.add_argument("--stage1a-pairs", type=int, default=4)
    parser.add_argument("--stage1b-pairs", type=int, default=3)
    parser.add_argument("--stage1a-seconds", type=float, default=180.0)
    parser.add_argument("--stage1b-seconds", type=float, default=300.0)
    parser.add_argument(
        "--include-3v3",
        action="store_true",
        help="Also score 3v3_galactus and 3v3_chronos inside Stage-1B fitness",
    )
    parser.add_argument("--stage1b-3v3-pairs", type=int, default=3)
    parser.add_argument("--stage1b-3v3-seconds", type=float, default=180.0)
    parser.add_argument("--include-tier2-leaves", action="store_true")
    args = parser.parse_args()

    extra_leaves: tuple[tuple[str, str, str], ...] = ()
    if args.include_tier2_leaves:
        extra_leaves = (
            ("ko_dunk_17b", "t2_26_inoc", "t2_27_exp_delayed_ko_dunk_m123"),
            ("speedflip_16b", "t2_25_inoc", "t2_26_exp_speedflip_m123"),
            ("highair_17b", "t2_26_inoc", "t2_27_exp_highair_boost_m123"),
        )

    anchor_names = ("gen5_18b", "gen5_19b", "gen5_20b")
    custom_task_pairs: list[tuple[str, str]] = []
    if args.base_bundle or args.task_bundles:
        if not (args.base_bundle and args.task_bundles):
            parser.error("Provide both --base-bundle and --task-bundles together.")
        for spec in args.task_bundles:
            if "=" not in spec:
                parser.error(f"Expected label=path in --task-bundles, got {spec!r}")
            lbl, path = spec.split("=", 1)
            custom_task_pairs.append((lbl.strip(), path.strip()))
        catalog = build_bundle_task_catalog(
            args.base_bundle,
            custom_task_pairs,
            base_label=Path(args.base_bundle).name or "base",
            partition_preset=args.partition,
        )
    else:
        catalog = build_sprint_task_catalog(
            args.repo_root,
            anchor_names=anchor_names,
            partition_preset=args.partition,
            extra_leaf_pairs=extra_leaves,
        )

    warm_genome: np.ndarray | None = None
    if args.warm_start_recipe:
        tmp_space = MergeSearchSpace(
            recipe_kind=args.recipe,
            num_blocks=catalog.partition.num_blocks,
            num_tasks=catalog.num_tasks,
        )
        warm_genome = lift_recipe_to_search_space(
            args.warm_start_recipe,
            catalog,
            tmp_space,
            init_dare_p=args.init_dare_p,
            init_trim_keep=args.init_trim_keep,
        )
    elif args.warm_start_weights:
        tmp_space = MergeSearchSpace(
            recipe_kind=args.recipe,
            num_blocks=catalog.partition.num_blocks,
            num_tasks=catalog.num_tasks,
        )
        w_map: dict[str, float] = {}
        for item in args.warm_start_weights:
            if "=" not in item:
                parser.error(f"Expected label=weight in --warm-start-weights, got {item!r}")
            lbl, val = item.split("=", 1)
            w_map[lbl.strip()] = float(val)
        init_w = np.array([w_map.get(nm, 0.0) for nm in catalog.task_names], dtype=np.float64)
        warm_genome = tmp_space.encode_uniform_soup(
            init_w,
            dare_drop_rates=np.full(catalog.num_tasks, float(args.init_dare_p), dtype=np.float64),
            trim_keep_frac=float(args.init_trim_keep),
        )
    stage1a_specs, stage1b_specs = build_stage1_specs(
        stage1a_pairs=args.stage1a_pairs,
        stage1a_seconds=float(args.stage1a_seconds),
        stage1b_pairs=args.stage1b_pairs,
        stage1b_seconds=float(args.stage1b_seconds),
        include_3v3=bool(args.include_3v3),
        stage1b_3v3_pairs=args.stage1b_3v3_pairs,
        stage1b_3v3_seconds=float(args.stage1b_3v3_seconds),
    )

    worker_cfg: dict[str, Any] = {
        "repo_root": args.repo_root,
        "base_name": catalog.base_name,
        "anchor_names": list(anchor_names),
        "include_u3_noripple": True,
        "extra_leaf_pairs": [list(x) for x in extra_leaves],
        "device": args.device,
        "sim_threads": int(args.sim_threads),
        "gate_min_chronos_wr": 0.25,
        "gate_min_gal_gd": -12.0,
    }
    if custom_task_pairs:
        worker_cfg.update(
            {
                "bundle_task_catalog": True,
                "base_bundle": str(Path(args.base_bundle).resolve()),
                "bundle_task_bundles": [[lbl, str(Path(p).resolve())] for lbl, p in custom_task_pairs],
            }
        )

    if int(args.workers) > 1:
        summary = run_cmaes_manifold_search(
            catalog,
            recipe_kind=args.recipe,
            warm_start=args.warm_start,
            warm_start_genome=warm_genome,
            generations=args.generations,
            pop_size=args.pop_size,
            sigma=args.sigma,
            init_dare_p=args.init_dare_p,
            init_trim_keep=args.init_trim_keep,
            seed=args.seed,
            num_workers=int(args.workers),
            worker_catalog_cfg=worker_cfg,
            stage1a_specs=stage1a_specs,
            stage1b_specs=stage1b_specs,
            output_dir=args.output_dir,
            top_k_save=int(args.top_k_save),
        )
    else:
        ev = FastMultiModeEvaluator(
            catalog.base_path,
            repo_root=args.repo_root,
            device=args.device,
            sim_threads=int(args.sim_threads),
        )

        def _gate_1b(res1a: dict[str, MatchupStats]) -> bool:
            c1 = res1a.get("1v1_chronos")
            g1 = res1a.get("1v1_galactus")
            if c1 is None or g1 is None:
                return True
            return c1.winrate >= 0.25 and g1.total_gd_per_game > -12.0

        try:
            summary = run_cmaes_manifold_search(
                catalog,
                recipe_kind=args.recipe,
                warm_start=args.warm_start,
                warm_start_genome=warm_genome,
                generations=args.generations,
                pop_size=args.pop_size,
                sigma=args.sigma,
                init_dare_p=args.init_dare_p,
                init_trim_keep=args.init_trim_keep,
                seed=args.seed,
                evaluator=ev,
                stage1a_specs=stage1a_specs,
                stage1b_specs=stage1b_specs,
                stage1b_gate_fn=_gate_1b,
                output_dir=args.output_dir,
                top_k_save=int(args.top_k_save),
            )
        finally:
            ev.close()
    print(
        f"Search complete in {summary['wall_seconds']}s | best={summary['history'][-1]['overall_best_fitness']}"
    )


if __name__ == "__main__":
    main()
