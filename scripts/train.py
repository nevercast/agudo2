#!/usr/bin/env python3
"""Single resumable CLI entrypoint for agudo2 PPO training (local / RunPod)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.config import load_train_config
from rl.ppo import AsyncPPORunner


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="agudo2 Async Overlapped PPO Trainer (Phase 1 & 2)")
    p.add_argument("--config", type=str, default=str(REPO_ROOT / "configs" / "p1_train_1v1.yaml"))
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--total-timesteps", type=int, default=None)
    p.add_argument("--max-iters", type=int, default=None)
    p.add_argument("--team-size", type=int, default=None, choices=[1, 2, 3])
    p.add_argument("--arenas-per-group", type=int, default=None)
    p.add_argument("--steps-per-rollout", type=int, default=None)
    p.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument("--sync-learner", action="store_true", help="Disable 1-lag async learner overlap")
    p.add_argument(
        "--prioritize-learn-stream",
        action="store_true",
        help="Give learn_stream high CUDA priority (-1) and infer_stream normal (0)",
    )
    p.add_argument(
        "--soften-action-logits",
        type=float,
        default=None,
        help="One-time temperature (>1.0) to divide resumed actor_head.logits weights & bias",
    )
    p.add_argument(
        "--jump-logit-bias-boost",
        type=float,
        default=None,
        help="One-time additive bias boost on Action90V2 jump=1 logits upon resume",
    )
    # Phase 2 curriculum & annealing overrides
    p.add_argument("--snapshot-bank", type=str, default=None, help="Path to mined AG2BANK1 snapshot bank")
    p.add_argument("--kickoff-weight", type=float, default=None)
    p.add_argument("--procedural-weight", type=float, default=None)
    p.add_argument("--snapshot-weight", type=float, default=None)
    p.add_argument("--subgame-max-seconds", type=float, default=None)
    p.add_argument("--max-ball-z", type=float, default=None, help="Filter snapshot bank to ball_z <= Z")
    p.add_argument("--shape-lambda-start", type=float, default=None)
    p.add_argument("--shape-lambda-end", type=float, default=None)
    p.add_argument("--shape-lambda-anneal-steps", type=int, default=None)
    p.add_argument("--gamma-sparse-start", type=float, default=None)
    p.add_argument("--gamma-sparse-end", type=float, default=None)
    p.add_argument("--gamma-sparse-anneal-steps", type=int, default=None)
    p.add_argument("--ent-coef-start", type=float, default=None)
    p.add_argument("--ent-coef-end", type=float, default=None)
    p.add_argument("--ent-coef-anneal-steps", type=int, default=None)
    p.add_argument("--phi-replay-pbrs", type=str, default=None, help="Frozen phi_replay.pt for GPU PBRS")
    p.add_argument("--phi-replay-pbrs-weight", type=float, default=None)
    # Phase 3 League / Zoo overrides
    p.add_argument("--league", action="store_true", help="Enable Phase 3 Policy Zoo & PFSP opponent routing")
    p.add_argument("--no-league", action="store_true", help="Disable Phase 3 Policy Zoo & PFSP routing")
    p.add_argument("--zoo-dir", type=str, default=None)
    p.add_argument("--mirror-fraction", type=float, default=None)
    p.add_argument("--pfsp-mode", type=str, default=None, choices=["hard", "variance", "matchmaking", "uniform"])
    p.add_argument("--seed-bundles", type=str, nargs="*", default=None)
    p.add_argument("--external-opponents", type=str, nargs="*", default=None)
    p.add_argument("--external-arena-fraction", type=float, default=None)
    p.add_argument("--critic-warmup-steps", type=int, default=None)
    p.add_argument("--kl-prior-bundle", type=str, default=None)
    p.add_argument("--kl-prior-coef-start", type=float, default=None)
    p.add_argument("--kl-prior-anneal-steps", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_train_config(args.config)
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.total_timesteps is not None:
        cfg.total_timesteps = args.total_timesteps
    if args.team_size is not None:
        cfg.sim.team_size = args.team_size
    if args.arenas_per_group is not None:
        cfg.sim.num_arenas_per_group = args.arenas_per_group
    if args.steps_per_rollout is not None:
        cfg.ppo.steps_per_rollout = args.steps_per_rollout
    if args.no_resume:
        cfg.resume = False
    if args.no_compile:
        cfg.ppo.compile_learner = False
    if args.no_cuda_graph:
        cfg.ppo.use_cuda_graph = False
    if args.sync_learner:
        cfg.ppo.async_learner = False
    if args.prioritize_learn_stream:
        cfg.ppo.prioritize_learn_stream = True
    if args.soften_action_logits is not None:
        cfg.ppo.soften_action_logits = args.soften_action_logits
    if args.jump_logit_bias_boost is not None:
        cfg.ppo.jump_logit_bias_boost = args.jump_logit_bias_boost
    if args.snapshot_bank is not None:
        cfg.curriculum.snapshot_bank_path = args.snapshot_bank
    if args.kickoff_weight is not None:
        cfg.curriculum.kickoff_weight = args.kickoff_weight
    if args.procedural_weight is not None:
        cfg.curriculum.procedural_weight = args.procedural_weight
    if args.snapshot_weight is not None:
        cfg.curriculum.snapshot_weight = args.snapshot_weight
    if args.subgame_max_seconds is not None:
        cfg.curriculum.subgame_max_episode_seconds = args.subgame_max_seconds
    if args.max_ball_z is not None:
        cfg.curriculum.max_ball_z = args.max_ball_z
    if args.shape_lambda_start is not None:
        cfg.ppo.shape_lambda_start = args.shape_lambda_start
    if args.shape_lambda_end is not None:
        cfg.ppo.shape_lambda_end = args.shape_lambda_end
    if args.shape_lambda_anneal_steps is not None:
        cfg.ppo.shape_lambda_anneal_steps = args.shape_lambda_anneal_steps
    if args.gamma_sparse_start is not None:
        cfg.ppo.gamma_sparse_start = args.gamma_sparse_start
    if args.gamma_sparse_end is not None:
        cfg.ppo.gamma_sparse_end = args.gamma_sparse_end
    if args.gamma_sparse_anneal_steps is not None:
        cfg.ppo.gamma_sparse_anneal_steps = args.gamma_sparse_anneal_steps
    if args.ent_coef_start is not None:
        cfg.ppo.ent_coef_start = args.ent_coef_start
    if args.ent_coef_end is not None:
        cfg.ppo.ent_coef_end = args.ent_coef_end
    if args.ent_coef_anneal_steps is not None:
        cfg.ppo.ent_coef_anneal_steps = args.ent_coef_anneal_steps
    if args.phi_replay_pbrs is not None:
        cfg.curriculum.phi_replay_pbrs_path = args.phi_replay_pbrs
    if args.phi_replay_pbrs_weight is not None:
        cfg.curriculum.phi_replay_pbrs_weight = args.phi_replay_pbrs_weight
    if args.league:
        cfg.league.enabled = True
    if args.no_league:
        cfg.league.enabled = False
    if args.zoo_dir is not None:
        cfg.league.zoo_dir = args.zoo_dir
    if args.mirror_fraction is not None:
        cfg.league.mirror_fraction = args.mirror_fraction
    if args.pfsp_mode is not None:
        cfg.league.pfsp_mode = args.pfsp_mode
    if args.seed_bundles:
        cfg.league.seed_bundles = list(args.seed_bundles)
    if args.external_opponents is not None:
        cfg.league.external_opponents = list(args.external_opponents)
    if args.external_arena_fraction is not None:
        cfg.league.external_arena_fraction = args.external_arena_fraction
    if args.critic_warmup_steps is not None:
        cfg.ppo.critic_warmup_steps = args.critic_warmup_steps
    if args.kl_prior_bundle is not None:
        cfg.ppo.kl_prior_bundle = args.kl_prior_bundle
    if args.kl_prior_coef_start is not None:
        cfg.ppo.kl_prior_coef_start = args.kl_prior_coef_start
    if args.kl_prior_anneal_steps is not None:
        cfg.ppo.kl_prior_anneal_steps = args.kl_prior_anneal_steps

    runner = AsyncPPORunner(cfg, device_override=args.device)
    w_k, w_p, w_s = runner.curriculum_weights
    zoo_str = (
        f"zoo={len(runner.zoo)} active={len(runner.router.active_opponents)}+{len(runner.router.active_external)}ext "
        f"mirror={cfg.league.mirror_fraction:.2f} pfsp={cfg.league.pfsp_mode}"
        if (runner.zoo is not None and runner.router is not None)
        else "zoo=off"
    )
    print(
        f"Starting agudo2 training | run={cfg.run_name} | device={runner.device} | "
        f"team_size={cfg.sim.team_size} | total_players={runner.total_players} | "
        f"steps/iter={runner.timesteps_per_iter:,} | vram_slots={2 * runner.rollout_slots[0].vram_bytes() / 1e6:.1f} MB | "
        f"setter=[kick={w_k:.2f},proc={w_p:.2f},snap={w_s:.2f}] bank={runner.curriculum_snapshot_count} | "
        f"{zoo_str} | resumed_step={runner.timesteps:,}"
    )
    runner.run(max_iterations=args.max_iters)


if __name__ == "__main__":
    main()
