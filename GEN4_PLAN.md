# Gen-4 Multi-Mode (`1v1 / 2v2 / 3v3`) Training Plan

## 1. Locked Baseline Defaults (Proven by Phase C Fair-Fight Ablation)
Phase C evaluated four `1800s` wall-clock-matched arms on RTX 5090 + RocketSim v3 from the identical `gen4_sl_warm_critic_0m` start (`runs/phase_c_eval/`). **Arm C (`epochs=1, critic_epochs=1`, `actor_lr=3e-5, critic_lr=3e-4`)** swept **`18–0`** across every mode (`1v1/2v2/3v3`) on both wall-clock (`642.9M` steps, `364.1k` median SPS, `+53%` over `epochs=2`) and `300M` step-matched H2H (`83–97%` over `ep=2/ce=2` and `ep=2/ce=1`), and was the only arm to take 1v1 Gauntlet games off both Necto (`15.6%`) and fixed GC1/GC2 Nexto (`12.5%`).

- **Architecture:** `ActorCriticEntityTx` v2 (`d_model=256, n_heads=4, n_layers=3, ffn_dim=768, action_space=factored8`) with **`equivariant_x_mirror: true`**.
- **Rollout & Minibatch Geometry:** `192 × 1v1 + 96 × 2v2 + 64 × 3v3` (`P=1,152`, `T=100`, `mirror_fraction=0.50` -> `86,400` trained samples/iter), `minibatch_size=8640` (`10` exact minibatches), `microbatch_size=4320` (`2×` L2-resident grad accum).
- **PPO / APPO Update:** `epochs: 1`, `critic_epochs: 1`, `async_learner: true`, `appo_rho_clip: 1.0`, `actor_lr: 3e-5`, `critic_lr: 3e-4`, `ent_coef: 0.002`, `gamma_sparse: 0.9965`.
- **Zoo Seed Pool (Fixed Nexto Ready):** Includes the re-distilled fixed GC1/GC2 Nexto seed (`distil_nexto_softkl_r3`, `56.3%` 1v1 parity vs native fixed Nexto, `100%` vs `gen2_750m`), `distil_necto_softkl_r3`, `distil_element_softkl_r3`, `distil_london_softkl_r3`, and `gen2_750m`. (Ripple v1.1 remains Gauntlet-only per `third_party_bots/ripple/DISTIL.md`.)

## 2. Config Hygiene & Critic Plasticity Safeguards (Included for Gen-4)
Two targeted improvements from Phase C telemetry analysis are built into Gen-4 (`configs/gen4_multimode_2b.yaml` + `rl/ppo/learner.py`):

1. **`v_shape_coef: 0.0` whenever reward shaping is disabled (`shape_lambda == 0.0`):**
   - `TwoHeadCritic` shares `critic_trunk` between `v_sparse` and `v_shape`. With `r_shape = 0` and `shape_lambda = 0.0`, keeping `v_shape_coef = 1.0` backpropagates self-bootstrapped noise `(v_h - tgt_shape)^2` into `critic_trunk`.
   - Zeroing `v_shape_coef: 0.0` eliminates dead-head gradients cleanly with zero effect on sparse value estimation.

2. **Decoupled Critic Weight Decay (`critic_weight_decay`) & Critic Plasticity Check:**
   - Phase C revealed a sharp critic plasticity cliff under `weight_decay = 0.0`:
     - `critic_epochs=2, critic_lr=3e-4` (Arm A) and `critic_epochs=1, critic_lr=4.2e-4` (Arm D) collapsed critic effective rank to `c_rk = 18–26` with **`77–79%` dormant critic units (`c_drm`)**, correlating with stalled progress.
     - `critic_epochs=1, critic_lr=3e-4` (Arms B/C) plateaued cleanly at `c_rk = 35–44` and `c_drm = 0.56–0.60` across `440M → 643M`, but sits close to the `4.2e-4` cliff.
   - `PPOConfig.critic_weight_decay` is now wired independently of actor `weight_decay` in `rl/ppo/learner.py` (default `None` → inherits `weight_decay`).
   - **Pre-production single-variable plasticity check (`AGENTS.md` rigor):** Before committing to a multi-billion-step run, run a clean matched-wall-clock check from `gen4_phasec_winner` (or fresh `gen4_sl_warm_critic_0m`) varying **only** critic regularization/LR:
     - **Control:** `critic_lr=3e-4, critic_weight_decay=0.0, v_shape_coef=0.0`
     - **Treatment 1 (default in `configs/gen4_multimode_2b.yaml`):** `critic_lr=3e-4, critic_weight_decay=1e-4` (optionally test `3e-4` if `c_drm` stays `> 0.50`)
     - **Treatment 2 (if needed):** `critic_lr=2e-4, critic_weight_decay=1e-4`
   - Track `plasticity/critic_effective_rank`, `plasticity/critic_dormant_frac`, `ppo/ev_sparse`, and `>= 30` side-swapped H2H games (`1v1/2v2/3v3`) before locking the `2B+` run.

## 3. Execution Sequence (Once New Dashboard & Logging Format Land)
1. **Optional clean-start vs resume decision:**
   - **Fast path:** Resume directly from `runs/checkpoints/gen4_phasec_winner` (`642.9M`, `configs/gen4_multimode_2b.yaml`) with dynamic self-play snapshots (`snapshot_add_interval_iters: 250`, `opponent_refresh_iters: 100`) and the fixed `distil_nexto_softkl_r3` Zoo seed.
   - **Clean-start path:** Re-build `gen4_sl_0m` using fixed Nexto (30% of 1v1, 60% of 2v2/3v3!) + `6M` critic warmup (`v_shape_coef: 0.0`), then launch `gen4_multimode_2b.yaml` from `0M` under the new logging/brackets database.
2. **Periodic Anti-Cycling & Gauntlet Checks:**
   - Every `500M` steps (`1.0B`, `1.5B`, `2.0B`): run `>= 16` side-swapped games/anchor against the 6-anchor Gauntlet (`ATBA`, `TensorBot`, `Element`, `Necto`, fixed `Nexto`, `London`, plus `Ripple v1.1` once beating London) and a multi-checkpoint round-robin (`>= 30` games/pair) to verify monotonic improvement across `1v1`, `2v2`, and `3v3`.
3. **Storage & Lifecycle Hygiene (`AGENTS.md`):**
   - Keep `ppo.min_steady_sps >= 120000` enabled; mirror every `500M` milestone bundle and SQLite ledger locally before terminating pods; verify `active_pod_count == 0` when finished.
