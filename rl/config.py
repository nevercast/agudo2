from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class RewardConfig:
    goal_weight: float = 1.0
    first_touch_weight: float = 0.25
    touch_weight: float = 0.30            # Per-touch shaping bonus (channel 1, annealed -> 0)
    target_distance_weight: float = 0.50  # Boundary-aware PBRS (channel 1)
    ball_progress_weight: float = 1.50    # Boundary-aware PBRS (channel 1)
    vel_to_ball_weight: float = 0.05      # Car velocity toward ball (channel 1, annealed -> 0)
    vel_ball_to_goal_weight: float = 0.20 # Ball velocity toward opp goal (channel 1, annealed -> 0)
    face_ball_weight: float = 0.01        # Nose alignment to ball (channel 1, annealed -> 0)
    touch_accel_weight: float = 0.0       # |dv_ball|/2000 on touch (channel 1, unlocks power-shots/flips)
    aerial_touch_weight: float = 0.0      # clamp((ball_z-150)/850, 0, 1) on touch (channel 1, unlocks aerials)
    boost_pickup_weight: float = 0.0      # Positive boost pickup delta/100 (channel 1, unlocks pad routing)
    demo_weight: float = 0.0              # Pure-Python exploiter-only demo shaping bonus (channel 1; 0.0 on Main)
    normalization_distance: float = 12000.0
    potential_gamma: float = 0.99


@dataclass
class SimConfig:
    num_arenas_per_group: int = 256
    num_groups: int = 2
    team_size: int = 1
    group_team_sizes: list[int] | None = None    # Optional per-group Blue team sizes (e.g. [1, 2, 3] or [1, 2, 3, 1, 1, 2])
    group_orange_team_sizes: list[int] | None = None  # Optional per-group Orange team sizes (defaults to group_team_sizes; e.g. [1, 2, 3, 2, 3, 3] for 1v2/1v3/2v3)
    group_num_arenas: list[int] | None = None    # Optional per-group arena counts (e.g. [256, 128, 96])
    group_num_threads: list[int] | None = None   # Optional per-group CPU threads (auto-balanced when None)
    num_threads_per_group: int = 0
    tick_skip: int = 8
    action_delay: int = 7
    no_touch_seconds: float = 10.0
    max_episode_seconds: float = 120.0
    collision_meshes_dir: str = "assets"
    pin_threads: bool = False
    light_mem_weight: bool = True
    reward: RewardConfig = field(default_factory=RewardConfig)


@dataclass
class ModelConfig:
    entity_count: int = 42
    entity_dim: int = 26
    num_actions: int = 90
    action_space: str = "discrete90"      # discrete90 | factored8
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 3
    ffn_dim: int = 768
    activation: str = "silu"
    use_bf16: bool = True
    equivariant_x_mirror: bool = False    # Opt-in exact x>=0 left-right equivariance inside EntityTx
    smooth_x_mirror_seam: bool = False    # Opt-in smooth x=0 mirror seam interpolation inside EntityTx
    x_mirror_seam_uu: float = 50.0        # Half-width (uu) for smooth x=0 mirror seam blend
    critic_type: str = "scalar"           # scalar | hl_gauss
    critic_hl_bins: int = 51
    critic_hl_vmin: float = -1.0
    critic_hl_vmax: float = 1.0
    critic_hl_sigma_ratio: float = 0.75
    aux_critic_enabled: bool = False      # Opt-in KataGo aux critic heads + Multi-Gamma HL-Gauss (critic-only, inert by default)
    ppg_aux_enabled: bool = False         # Opt-in Cobbe et al. (ICML 2021) Dual-Network PPG FP32 HL-Gauss head on actor_trunk
    actor_spatial_aux_enabled: bool = False  # Opt-in eased-on FP32 spatial physics probe head on actor_trunk
    actor_spatial_aux_hidden_dim: int = 128


@dataclass
class PPOConfig:
    steps_per_rollout: int = 100          # T steps per rollout (T * P = 102,400 for P=1024)
    minibatch_size: int = 8192
    microbatch_size: int = 4320           # Max microbatch per fwd+bwd for GPU L2 residency (0=disabled; exact divisor of minibatch_size)
    epochs: int = 2
    critic_epochs: int | None = None      # Optional separate critic epoch count (defaults to epochs; e.g. 1 with epochs=2)
    gamma_sparse: float = 0.995
    gamma_sparse_start: float | None = None  # Phase 2 annealing start (defaults to gamma_sparse)
    gamma_sparse_end: float | None = None    # Phase 2 annealing end (e.g. 0.99 -> 0.995+)
    gamma_sparse_anneal_steps: int = 0
    gamma_shape: float = 0.99             # Must match sim.reward.potential_gamma for exact PBRS
    gae_lambda: float = 0.95
    shape_lambda_start: float = 1.0       # Policy mixing weight lambda(t) on A_shape
    shape_lambda_end: float = 1.0         # Phase 2 anneals -> 0.0; Phase 1 can test drop 1.0 -> 0.0
    shape_lambda_anneal_steps: int = 0
    clip_range: float = 0.2
    ent_coef: float = 0.006
    ent_coef_start: float | None = None   # Optional decay start (defaults to ent_coef)
    ent_coef_end: float | None = None     # Optional decay end (e.g. 0.008 -> 0.002)
    ent_coef_anneal_steps: int = 0
    v_sparse_coef: float = 1.0
    v_shape_coef: float = 1.0
    actor_lr: float = 1.5e-4
    critic_lr: float = 2.0e-4
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    critic_weight_decay: float | None = None  # Optional decoupled critic AdamW weight decay (defaults to weight_decay)
    max_grad_norm: float = 0.5
    critic_max_grad_norm: float | None = None  # Optional separate critic grad-clip threshold (defaults to max_grad_norm)
    target_kl: float = 0.03               # Early-stop PPO epochs if approx_kl > 1.5 * target_kl (0=off)
    normalize_advantages: bool = True
    normalize_advantages_per_mode: bool = False  # Normalize advantages independently per mode slice (1v1/2v2/3v3)
    redo_enabled: bool = False            # Periodic in-place FFN ReDo recycling on critic_trunk
    redo_interval_iters: int = 500
    redo_tau: float = 0.025
    use_bf16: bool = True
    compile_learner: bool = True
    compile_learner_mode: str = "max-autotune-no-cudagraphs"  # "default" or "max-autotune-no-cudagraphs"
    use_learner_cuda_graph: bool = True   # Capture static-shape fwd+bwd+clip+AdamW minibatch step in CUDA Graph
    compile_actor_infer: bool = False
    use_cuda_graph: bool = True
    async_learner: bool = True            # 1-iteration-lag overlapped learner thread/stream
    appo_rho_clip: float = 1.0            # APPO/V-trace capped IS weight + trust-region rebase for 1-lag async PPO (<=0 disables)
    prioritize_learn_stream: bool = False # If True: learn_stream=-1 (high), infer_stream=0 (normal)
    plasticity_log_interval: int = 10     # Log SVD effective rank & dormant neurons every N iters
    min_steady_sps: float = 0.0           # Low-SPS watchdog: abort if SPS < threshold for 3 iters after iter 5 (0=off)
    soften_action_logits: float = 1.0     # One-time temperature (>1.0) to divide actor_head.logits on resume
    jump_logit_bias_boost: float = 0.0    # One-time additive bias on Action90V2 jump=1 logits on resume
    critic_warmup_steps: int = 0          # Freeze actor while critic warms up on-policy (for SL->RL crossover)
    actor_lr_warmup_steps: int = 0        # Smooth linear actor LR ramp after critic_warmup_steps (prevents cold-Adam shock)
    init_from_bundle: str | None = None        # Branch a fresh step=0 run copying BOTH actor & critic weights (warm critic!)
    init_load_train_state: bool = False        # Also restore Adam optimizer moments from init_from_bundle (zero cold-Adam shock!)
    init_actor_from_bundle: str | None = None  # Branch a fresh run at step=0 copying ONLY actor weights (fresh critic!)
    init_hl_critic_path: str | None = None     # Optional HL-Gauss critic weights path to load into critic_trunk/critic_head
    reset_critic_on_resume: bool = False  # Re-init critic trunk/head/optimizer on checkpoint resume
    kl_prior_bundle: str | None = None    # Optional frozen SL checkpoint bundle for KL-to-prior crossover
    kl_prior_coef_start: float = 0.0      # KL-to-prior weight start (decays to kl_prior_coef_end)
    kl_prior_coef_end: float = 0.0
    kl_prior_anneal_steps: int = 0        # Steps after critic_warmup_steps over which kl_prior_coef decays
    kl_prior_direction: str = "forward"   # "forward" = KL(rho || pi) SL crossover | "reverse" = KL(pi || rho) MMD/R-NaD
    kl_prior_init_from_self: bool = False # Initialize magnet rho from starting actor weights (no separate bundle needed)
    kl_prior_ema_tau: float = 0.0         # In-place Polyak EMA rate theta_rho <- (1-tau)*theta_rho + tau*theta_pi (0=frozen)
    kl_prior_ema_interval_iters: int = 1  # Update moving magnet every N learner iterations (tau=1.0 -> R-NaD periodic snap)
    # Mode-matched Multi-Teacher Function-Space Kickstart (Tier 3; inert when None or coef <= 0)
    kickstart_teachers: dict[str, list[dict[str, Any] | str]] | None = None
    kickstart_coef_start: float = 0.0
    kickstart_coef_end: float = 0.0
    kickstart_anneal_steps: int = 0
    kickstart_temperature: float = 1.0
    # KataGo Auxiliary Critic Heads + Multi-Gamma HL-Gauss (Exp 2.2; active only when model.aux_critic_enabled=True)
    aux_gamma_short: float = 0.985        # Tactical horizon (~4.4s at 15 Hz)
    aux_gamma_long: float = 0.999         # Macro horizon (~67s at 15 Hz)
    aux_lookahead_steps: int = 15         # Physical short-horizon lookahead Delta (15 steps = 1.0s at 15 Hz)
    aux_gamma_coef: float = 0.25          # Loss weight per multi-gamma HL-Gauss head (short & long)
    aux_ball_coef: float = 0.50           # Loss weight for right-censored future ball (pos, vel) prediction
    aux_boost_coef: float = 0.25          # Loss weight for right-censored future team boost-control delta prediction
    # Dual-Network PPG Auxiliary Phase (Cobbe et al., ICML 2021; Exp 2.4a; 100% inert when False)
    ppg_aux_enabled: bool = False         # Enable periodic actor-trunk value distillation + KL clone phase
    ppg_n_pi: int = 32                    # Policy-phase PPO iterations between Auxiliary Phases (N_pi)
    ppg_e_aux: int = 4                    # Auxiliary-phase epochs over buffered states (E_aux)
    ppg_beta_clone: float = 1.0           # Behavior-cloning KL(pi_old || pi_theta) weight (beta_clone)
    ppg_samples_per_iter: int = 4096      # Subsampled transitions stored per PPO iter in CPU RAM buffer
    ppg_aux_minibatch_size: int = 4096    # Minibatch size streamed to GPU during Auxiliary Phase
    ppg_aux_head_lr: float = 3.0e-4       # Learning rate for actor_aux_value_head (matches critic_lr)
    ppg_aux_max_grad_norm: float = 0.5    # Gradient clipping norm during Auxiliary Phase
    # Safe Eased-On Actor Spatial Physics Aux Phase (Stage 3.3; 100% inert when False)
    spatial_aux_enabled: bool = False
    spatial_aux_n_pi: int = 8
    spatial_aux_e_aux: int = 2
    spatial_aux_samples_per_iter: int = 1024
    spatial_aux_minibatch_size: int = 2048
    spatial_aux_head_warmup_steps: int = 200_000_000
    spatial_aux_ramp_steps: int = 600_000_000
    spatial_aux_coef: float = 0.08
    spatial_aux_beta_clone: float = 1.5
    spatial_aux_head_lr: float = 3.0e-4
    spatial_aux_max_grad_norm: float = 0.5


@dataclass
class CurriculumConfig:
    snapshot_bank_path: str | None = None
    group_snapshot_banks: list[str | None] | None = None  # Optional per-group snapshot bank paths
    group_snapshot_buckets: list[list[str]] | None = None  # Optional multi-bucket banks per group (SFL + balanced static pool)
    group_kickoff_weights: list[float] | None = None      # Optional per-group kickoff weights
    group_procedural_weights: list[float] | None = None   # Optional per-group procedural weights
    kickoff_weight: float = 1.0           # Permanent kickoff floor (>= 0.20) when mixed curriculum is active
    procedural_weight: float = 0.0
    snapshot_weight: float = 0.0
    min_kickoff_floor: float = 0.20       # SACL Nash requirement: never drop kickoff weight below 20%
    subgame_max_episode_seconds: float | None = None  # E.g. 12.0s play-through cap (strictly TRUNCATED)
    group_subgame_max_episode_seconds: list[float] | None = None  # Optional per-group subgame caps (e.g. [25.0, 40.0, 45.0])
    max_ball_z: float | None = None                   # Optional Stage-1 ground-only filter (e.g. 300.0 uu)
    phi_replay_pbrs_path: str | None = None           # Optional frozen Phi_replay(s) for learned GPU PBRS
    phi_replay_pbrs_weight: float = 0.0               # Weight on (gamma * Phi_replay(s') - Phi_replay(s))
    # Sampling for Learnability (SFL — Rutherford et al., ICLR 2025; inert when sfl_enabled=False)
    sfl_enabled: bool = False
    sfl_interval_iters: int = 500
    sfl_candidates_per_mode: int = 128
    sfl_rollouts_per_candidate: int = 4
    sfl_top_k_per_mode: int = 256
    sfl_explore_floor: float = 0.20
    sfl_active_pool_size: int = 2000
    sfl_eval_max_seconds: float = 25.0
    sfl_eval_temperature: float = 1.0
    sfl_opponent_temperature: float = 0.15
    sfl_max_drill_fraction: float = 0.18
    sfl_bucket_weights: list[list[float]] | None = None


@dataclass
class LeagueConfig:
    enabled: bool = False
    zoo_dir: str | None = None            # Defaults to <output_dir>/zoo
    init_zoo_from: str | None = None      # Optional parent zoo dir / zoo_index.json to seed fresh continuation runs
    mirror_fraction: float = 0.50         # Fraction of arenas in mirror self-play; rest play Zoo PFSP
    pfsp_mode: str = "hard"               # hard | variance | uniform | matchmaking
    pfsp_power: float = 2.0
    pfsp_target_winrate: float = 0.40     # Matchmaking sweet-spot winrate
    pfsp_sigma: float = 0.22              # Matchmaking Gaussian width
    pfsp_floor: float = 0.03              # Non-zero anti-forgetting & stretch floor
    max_active_opponents: int = 4         # Max frozen GPU opponent models active simultaneously
    min_seed_fraction: float = 0.0        # Guaranteed min fraction of active Zoo slots reserved for kind=='seed'
    min_exploiter_fraction: float = 0.0   # Guaranteed min fraction of active Zoo slots reserved for kind=='exploiter' (AlphaStar hard PFSP)
    snapshot_add_interval_iters: int = 25 # Promote Main Agent snapshot into Zoo every N iters
    opponent_refresh_iters: int = 25      # Re-sample active Zoo opponents via PFSP every M iters
    seed_temperature: float = 1.0         # Inference temperature for kind=='seed' distilled clones (e.g. 0.3)
    historical_temperature: float = 1.0   # Inference temperature for historical self-play snapshots
    exploiter_temperature: float | None = None  # Optional temperature for kind=='exploiter' (defaults to historical_temperature)
    vram_cache_max_entries: int = 48      # Max cached opponent actor weight dicts in cache_device (0=disabled)
    cache_device: str = "auto"            # auto (VRAM on CUDA, RAM on CPU) | cuda | cpu
    seed_bundles: list[str] = field(default_factory=list)
    historical_bundles: list[str] = field(default_factory=list)  # Optional pre-seeded kind=='historical' bundles (self-ancestors)
    exploiter_bundles: list[str] = field(default_factory=list)  # Optional kind=='exploiter' bundles (AlphaStar Main Exploiters)
    external_opponents: list[str] = field(default_factory=list)  # e.g. ["element", "necto", "nexto", "london"]
    external_arena_fraction: float = 0.08 # Capped arena share for real external bots (e.g. ~40 of 512)
    max_active_external: int = 2          # Active external bots per refresh cycle
    max_zoo_size: int = 64


@dataclass
class ExItConfig:
    # Schedule
    enabled: bool = False
    interval_steps: int = 250_000_000
    first_trigger_step: int | None = None
    max_phases: int = 0

    # State collection
    num_states: int = 8192
    collect_arenas: int = 64
    collect_team_sizes: list[int] | None = None
    collect_max_steps_per_arena: int = 1200
    collect_temp: float = 0.3
    collect_kickoff_skip_steps: int = 45
    collect_goal_rewind_steps: int = 45
    collect_high_dv_frac: float = 0.25
    collect_goal_rewind_frac: float = 0.35
    collect_capture_stride: int = 2
    collect_dv_threshold: float = 0.12
    collect_dv_window: int = 4
    collect_dv_rewind_steps: int = 8  # Rewind ~0.53s before |ΔV| inflection (0 = legacy post-swing s_t)
    collect_dv_rewind_prob: float = 0.65  # Prob of rewinding to s_{t-k} vs keeping AT-swing s_t (0.65 = 65% prevent / 35% save+rebound)

    # Search
    action_mode: str = "sampled_factored8"
    num_candidates: int = 8
    num_simulations: int = 32
    playout_cap_full_prob: float = 1.0  # Wu (2019) KataGo Playout Cap Randomization (1.0=all full; 0.25=25% full policy+val / 75% fast val-only)
    fast_num_simulations: int = 8       # Fast-playout sim count (value-only; NEVER enters actor distillation or exit_buffer)
    fast_num_candidates: int = 8        # Fast-playout candidate count (<= fast_num_simulations)
    opp_perturb_frac: float = 0.0       # Fraction of search roots using perturbed opponent policy (non-self search diversity)
    opp_perturb_temp: float = 1.0       # Temperature for perturbed opponent search rollouts
    collect_zoo_mix_frac: float = 0.0   # Fraction of harvesting arenas using diverse opponent temperature/policy
    edge_steps: int = 10
    action_hold_steps: int = 1
    search_gamma: float | None = None
    proposal_temp: float = 1.5
    c_visit: float = 50.0
    c_scale: float = 1.0
    rescale_values: bool = False
    search_batch_roots: int = 256
    search_max_sim_arenas: int = 512
    search_sim_threads: int = 0
    search_use_bf16: bool = True
    search_compile_cuda: bool = False
    critic_path: str | None = None
    min_q_gain: float = 1e-4

    # PPG refinement
    refine_epochs: int = 4
    refine_batch_size: int = 512
    refine_lr: float = 3.0e-5
    refine_weight_decay: float = 0.0
    refine_max_grad_norm: float = 0.5
    beta_clone: float = 1.0
    max_kl_from_pre: float = 0.06
    anchor_num_states: int = 8192  # Broad on-policy PPG anchor states incl. kickoffs (0 = anchor on searched set only)
    q_gain_weighting: bool = False
    reset_ppo_actor_momentum_on_accept: bool = True
    # Optional HL-Gauss Critic Unfreezing on mixed on-policy anchor + MCTS v_mix (default False = frozen critic)
    refine_critic_enabled: bool = False
    refine_critic_epochs: int = 2
    refine_critic_lr: float = 1.0e-4
    refine_critic_max_grad_norm: float = 5.0
    refine_critic_anchor_weight: float = 0.5

    # H2H grading & gate
    eval_enabled: bool = True
    eval_seed_pairs: int = 15
    eval_regulation_seconds: float = 180.0
    eval_team_sizes: list[int] | None = None
    eval_temp: float = 0.0
    eval_kickoff_weight: float = 0.25  # Mix tactical open-play starts with kickoffs when mode bank exists (1.0 = kickoffs only)
    eval_external_anchors: list[str] = field(default_factory=list)  # Optional external open-play gate anchors (e.g. ["nexto", "london"]; NEVER "ripple"!)
    eval_external_seed_pairs: int = 4
    eval_external_max_op_drop: float = 0.5
    rollback_on_regression: bool = True
    min_accept_winrate: float = 0.45
    save_pre_post_checkpoints: bool = True

    # PPO Aux KL (strictly inert when 0.0 or enabled=False)
    ppo_aux_kl_lambda: float = 0.0
    ppo_aux_batch_size: int = 512
    ppo_aux_buffer_capacity: int = 16384
    ppo_aux_ttl_steps: int = 100_000_000
    ppo_aux_decay_with_age: bool = True
    ppo_aux_min_q_gain: float = 1e-4
    persist_buffer_in_checkpoint: bool = True


@dataclass
class TrainConfig:
    run_name: str = "agudo2-p1-1v1"
    output_dir: str = "runs/agudo2-p1-1v1"
    experiment_group: str = ""            # Optional dashboard group override (auto-inferred from run_name if empty)
    tags: list[str] = field(default_factory=list)
    is_scratch: bool | None = None        # Optional scratch override (auto-inferred for _tmp_*/smoke if None)
    seed: int = 20260905
    total_timesteps: int = 10_000_000
    max_wall_seconds: float = 0.0         # Optional wall-clock training budget in seconds (0=off)
    milestone_steps: list[int] = field(default_factory=list)  # Non-pruned milestone bundles saved when crossed
    probe_interval_steps: int = 0         # Auto-run CPU diag_probe.py (mechanics + action sim) every N steps (0=off)
    probe_seconds: float = 120.0          # Regulation seconds per anchor for automatic periodic diag probes
    probe_include_strong: bool = True     # Include Necto & London in addition to Element & Nexto
    # Periodic in-training Gauntlet + H2H telemetry eval hook (strictly read-only; 0=off)
    periodic_eval_interval_steps: int = 0            # e.g. 500_000_000 for every 500M steps (0=disabled)
    periodic_eval_display_step_offset: int = 0       # Cumulative lineage offset added to step for --display-step
    periodic_eval_h2h_bundle: str | None = None      # Reference bundle for H2H (defaults to ppo.init_from_bundle)
    periodic_eval_ledger_dir: str = "runs/gauntlet_8anchor_5b_ledger"
    periodic_eval_snapshot_out: str | None = None    # Optional WAL-safe ledger snapshot dir
    periodic_eval_seed_pairs: int = 8                # 8 pairs = 16 side-swapped games per Gauntlet anchor
    periodic_eval_h2h_pairs: int = 15                # 15 pairs = 30 side-swapped H2H games
    periodic_eval_regulation_seconds: float = 180.0
    periodic_eval_workers: int = 16
    periodic_eval_device: str = "auto"               # 'auto' (cuda if runner is cuda), 'cuda', or 'cpu'
    periodic_eval_push_telemetry: bool = True
    periodic_eval_min_h2h_wr: float = 0.0            # Regression alert / early-stop threshold (0=off)
    periodic_eval_min_bt_elo: float = 0.0            # Optional 1v1 BT Elo floor (0=off)
    periodic_eval_early_stop_patience: int = 0       # 0=alert-only, >=1 stops cleanly after N consecutive regressions
    periodic_eval_timeout_seconds: float = 600.0
    log_interval_iters: int = 1
    telemetry_zoo_interval_iters: int = 10  # Push Policy Zoo snapshot to telemetry server every N iters (0=refresh only)
    checkpoint_interval_iters: int = 25
    keep_last_checkpoints: int = 5
    resume: bool = True
    sim: SimConfig = field(default_factory=SimConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    league: LeagueConfig = field(default_factory=LeagueConfig)
    exit: ExItConfig = field(default_factory=ExItConfig)

    def __post_init__(self) -> None:
        if self.curriculum.group_procedural_weights is not None:
            expected_groups = (
                len(self.sim.group_team_sizes)
                if self.sim.group_team_sizes is not None
                else int(self.sim.num_groups)
            )
            if len(self.curriculum.group_procedural_weights) != expected_groups:
                raise ValueError(
                    f"curriculum.group_procedural_weights length "
                    f"({len(self.curriculum.group_procedural_weights)}) != num_groups ({expected_groups})"
                )


@dataclass
class EvalConfig:
    ledger_dir: str = "runs/gauntlet_ledger"
    pool_id: str = "p1-gauntlet-1v1"
    regulation_seconds: float = 300.0
    seed_pairs: int = 2                   # 2 paired seeds * 2 sides = 4 games (or 8 if non-sweep)
    tournament_seed: int = 20260905
    tick_skip: int = 8
    action_delay: int = 7
    collision_meshes_dir: str = "assets"
    device: str = "cpu"
    max_workers: int = 1


@dataclass
class BenchConfig:
    duration_seconds: float = 60.0
    warmup_steps: int = 50
    seed: int = 20260905
    use_cuda_graph: bool = True
    simulate_learner_load: bool = True
    learner_matmul_size: int = 2048
    learner_matmuls_per_step: int = 2
    sim: SimConfig = field(default_factory=SimConfig)
    model: ModelConfig = field(default_factory=ModelConfig)


_NESTED_MAP: dict[str, type] = {
    "reward": RewardConfig,
    "sim": SimConfig,
    "model": ModelConfig,
    "ppo": PPOConfig,
    "curriculum": CurriculumConfig,
    "league": LeagueConfig,
    "exit": ExItConfig,
}


def _merge_dataclass(cls: type, data: dict[str, Any]):
    kwargs: dict[str, Any] = {}
    for f_name in cls.__dataclass_fields__:
        if f_name not in data:
            continue
        val = data[f_name]
        if f_name in _NESTED_MAP and isinstance(val, dict):
            kwargs[f_name] = _merge_dataclass(_NESTED_MAP[f_name], val)
        else:
            kwargs[f_name] = val
    return cls(**kwargs)


def load_bench_config(path: str | Path) -> BenchConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return _merge_dataclass(BenchConfig, raw)


def load_train_config(path: str | Path) -> TrainConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return _merge_dataclass(TrainConfig, raw)


def load_eval_config(path: str | Path) -> EvalConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return _merge_dataclass(EvalConfig, raw)


def save_config(cfg: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(asdict(cfg), sort_keys=False), encoding="utf-8")
