"""Offline Search-Augmented Distillation pipeline to agudo2's native EntityTx architecture.

3-Stage Textbook RL Pipeline:
  - Stage 1 (`dagger_runner.py`): Fixed-temperature Forward-KL DAgger (Ross et al., 2011;
    Rusu et al., 2016) + unbiased On-Policy Fitted TD(lambda) HL-Gauss sparse-goal critic
    calibration (Farebrother et al., ICML 2024).
  - Stage 2 (`search_labeler.py`): Batched multi-step Gumbel MuZero MCTS with Sequential
    Halving and Completed-Q policy improvement (Danihelka et al., ICLR 2022; Anthony et al., 2017).
  - Stage 3 (`kl_polish.py`): Short KL-anchored on-policy PPO polish with critic warmup and
    Forward-KL Kickstarting / AlphaStar anchor regularization (Schmitt et al., 2018; Vinyals et al., 2019).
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
    discrete90_forward_kl_per_sample,
    factored8_forward_kl_per_sample,
    fixed_temperature_target,
    fixed_temperature_target_factored,
    gumbel_sigma,
    hl_gauss_loss,
    hl_gauss_targets,
    solve_entropy_capped_temperature,
    solve_entropy_capped_temperature_factored,
    sync_hl_gauss_to_student_critic,
)
from rl.distill.search_labeler import SearchConfig, SequentialHalvingSearcher, run_stage2_search_distill
from rl.distill.teachers import (
    DEFAULT_TEACHER_TEMP,
    DistillTeacher,
    M_90_TO_29,
    factored29_logits_to_action90_logits,
)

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
    "discrete90_forward_kl_per_sample",
    "factored29_logits_to_action90_logits",
    "factored8_forward_kl_per_sample",
    "fixed_temperature_target",
    "fixed_temperature_target_factored",
    "gumbel_sigma",
    "hl_gauss_loss",
    "hl_gauss_targets",
    "run_stage1_dagger",
    "run_stage2_search_distill",
    "run_stage3_kl_polish",
    "solve_entropy_capped_temperature",
    "solve_entropy_capped_temperature_factored",
    "sync_hl_gauss_to_student_critic",
]
