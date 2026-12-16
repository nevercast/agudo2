"""Mechanistic interpretability, policy manifold, and task-vector conflict analysis for agudo2."""
from __future__ import annotations

from interp.checkpoints import (
    CheckpointRecord,
    discover_checkpoints,
    extract_shared_keys,
    load_parameter_matrix,
)
from interp.conflict import (
    ConflictAnalysisResult,
    TaskVector,
    build_task_vectors,
    compute_conflict_analysis,
    cosine_similarity_matrix,
)
from interp.extrapolate import (
    LogitEnsemblePolicy,
    apply_actor_vector_to_model,
    build_weight_variant_vectors,
    plot_extrapolation_sweeps,
)
from interp.gram_schmidt import (
    GS_TASK_SPECS,
    GramSchmidtResult,
    build_ordered_task_vectors,
    fit_gs_trait_regression,
    modified_gram_schmidt,
    plot_gram_schmidt_analysis,
    project_checkpoints_onto_basis,
)
from interp.manifold import (
    FunctionalManifoldResult,
    ProbeStateSet,
    WeightPCAResult,
    compute_filter_scales,
    compute_functional_manifold,
    compute_pairwise_divergences,
    compute_weight_pca,
    sample_probe_states,
)
from interp.probes import (
    ConceptProbeReport,
    LabeledProbeSet,
    ProbeScore,
    extract_arena_labels,
    extract_trunk_activations,
    fit_cv_ridge_all_targets,
    fit_cv_ridge_binary,
    fit_cv_ridge_regression,
    plot_actor_vs_critic_probes,
)
from interp.traits import (
    TraitFitResult,
    TraitMappingSummary,
    fit_single_trait,
    fit_trait_directions,
)

__all__ = [
    "CheckpointRecord",
    "ConceptProbeReport",
    "ConflictAnalysisResult",
    "FunctionalManifoldResult",
    "GS_TASK_SPECS",
    "GramSchmidtResult",
    "LabeledProbeSet",
    "LogitEnsemblePolicy",
    "ProbeScore",
    "ProbeStateSet",
    "TaskVector",
    "TraitFitResult",
    "TraitMappingSummary",
    "WeightPCAResult",
    "apply_actor_vector_to_model",
    "build_ordered_task_vectors",
    "build_task_vectors",
    "build_weight_variant_vectors",
    "compute_conflict_analysis",
    "compute_filter_scales",
    "compute_functional_manifold",
    "compute_pairwise_divergences",
    "compute_weight_pca",
    "cosine_similarity_matrix",
    "discover_checkpoints",
    "extract_arena_labels",
    "extract_shared_keys",
    "extract_trunk_activations",
    "fit_cv_ridge_all_targets",
    "fit_cv_ridge_binary",
    "fit_cv_ridge_regression",
    "fit_gs_trait_regression",
    "fit_single_trait",
    "fit_trait_directions",
    "load_parameter_matrix",
    "modified_gram_schmidt",
    "plot_actor_vs_critic_probes",
    "plot_extrapolation_sweeps",
    "plot_gram_schmidt_analysis",
    "project_checkpoints_onto_basis",
    "sample_probe_states",
]
