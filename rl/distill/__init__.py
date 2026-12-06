"""Offline Search-Augmented Distillation pipeline to agudo2's native EntityTx architecture.

3-Stage Pipeline:
  - Stage 1 (`dagger_runner.py`): Denoised DAgger warm-start (per-state entropy-capped KL +
    mode-seeking Reverse/Forward blend) + HL-Gauss sparse-goal critic calibration.
  - Stage 2 (`search_labeler.py`): Frame-gated batched sim_core Sequential Halving (64->16)
    with Margin-Gated Completed-Q soft targets.
  - Stage 3 (`kl_polish.py`): Short KL-anchored on-policy PPO polish against Frozen Teacher + Zoo.
  - CLI (`convert_to_zoo.py`): End-to-end orchestration + 3-gate Zoo Admission verifier.
"""
from __future__ import annotations

from rl.distill.dagger_runner import DaggerConfig, run_stage1_dagger
from rl.distill.kl_polish import KLPolishConfig, run_stage3_kl_polish
from rl.distill.losses import (
    HLGaussCritic,
    build_completed_q_target,
    compute_anchor_kl_per_sample,
    compute_cross_entropy_target,
    compute_denoised_kl_discrete90,
    compute_denoised_kl_factored8,
    fixed_temperature_target,
    fixed_temperature_target_factored,
    hl_gauss_loss,
    hl_gauss_targets,
    solve_entropy_capped_temperature,
    solve_entropy_capped_temperature_factored,
    sync_hl_gauss_to_student_critic,
)
from rl.distill.search_labeler import SearchConfig, SequentialHalvingSearcher, run_stage2_search_distill
from rl.distill.teachers import DEFAULT_TEACHER_TEMP, DistillTeacher, M_90_TO_29

__all__ = [
    "DEFAULT_TEACHER_TEMP",
    "DaggerConfig",
    "DistillTeacher",
    "HLGaussCritic",
    "KLPolishConfig",
    "M_90_TO_29",
    "SearchConfig",
    "SequentialHalvingSearcher",
    "build_completed_q_target",
    "compute_anchor_kl_per_sample",
    "compute_cross_entropy_target",
    "compute_denoised_kl_discrete90",
    "compute_denoised_kl_factored8",
    "fixed_temperature_target",
    "fixed_temperature_target_factored",
    "hl_gauss_loss",
    "hl_gauss_targets",
    "run_stage1_dagger",
    "run_stage2_search_distill",
    "run_stage3_kl_polish",
    "solve_entropy_capped_temperature",
    "solve_entropy_capped_temperature_factored",
    "sync_hl_gauss_to_student_critic",
]
