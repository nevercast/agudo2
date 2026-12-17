"""Manifold merge search package: block-wise DARE-TIES, CMA-ES, and Ripple-free fitness."""
from __future__ import annotations

from interp.merge_search.blocks import (
    BLOCK_GROUPS_5,
    BLOCK_GROUPS_10,
    BlockPartition,
    BlockSpec,
    TaskVectorCatalog,
    build_bundle_task_catalog,
    build_ripple_free_subspace_vectors,
    build_sprint_task_catalog,
    partition_actor_keys,
    strip_ripple_metrics,
)
from interp.merge_search.cma_es import CMAES, CMAESState
from interp.merge_search.evaluator import EvalStageSpec, FastMultiModeEvaluator
from interp.merge_search.fitness import (
    FitnessConfig,
    MatchupStats,
    assert_no_ripple_keys,
    compute_manifold_fitness,
    pareto_nondominated_indices,
    score_single_matchup,
)
from interp.merge_search.recipes import (
    MergeSearchSpace,
    apply_actor_vector_to_model,
    dare_sparsify_vector,
    generate_dare_crn_masks,
    materialize_merged_bundle,
    synthesize_actor_vector,
    ties_merge_vectors,
    trim_by_magnitude,
)
from interp.merge_search.run_search import (
    WARM_START_PRESETS,
    resolve_warm_start_weights,
    run_cmaes_manifold_search,
    run_stage2_full_validation,
)

__all__ = [
    "BLOCK_GROUPS_5",
    "BLOCK_GROUPS_10",
    "BlockPartition",
    "BlockSpec",
    "CMAES",
    "CMAESState",
    "EvalStageSpec",
    "FastMultiModeEvaluator",
    "FitnessConfig",
    "MatchupStats",
    "MergeSearchSpace",
    "TaskVectorCatalog",
    "WARM_START_PRESETS",
    "apply_actor_vector_to_model",
    "assert_no_ripple_keys",
    "build_bundle_task_catalog",
    "build_ripple_free_subspace_vectors",
    "build_sprint_task_catalog",
    "compute_manifold_fitness",
    "dare_sparsify_vector",
    "generate_dare_crn_masks",
    "materialize_merged_bundle",
    "pareto_nondominated_indices",
    "partition_actor_keys",
    "resolve_warm_start_weights",
    "run_cmaes_manifold_search",
    "run_stage2_full_validation",
    "score_single_matchup",
    "strip_ripple_metrics",
    "synthesize_actor_vector",
    "ties_merge_vectors",
    "trim_by_magnitude",
]
