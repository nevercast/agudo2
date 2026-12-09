# Gen-4 Multi-Mode (`1v1 / 2v2 / 3v3`) Training Plan

## 1. Locked Baseline Defaults (Proven by Phase C Fair-Fight Ablation)
Phase C evaluated four `1800s` wall-clock-matched arms on RTX 5090 + RocketSim v3 from the identical `gen4_sl_warm_critic_0m` start (`runs/phase_c_eval/`). **Arm C (`epochs=1, critic_epochs=1`, `actor_lr=3e-5, critic_lr=3e-4`)** swept **`18–0`** across every mode (`1v1/2v2/3v3`) on both wall-clock (`642.9M` steps, `364.1k` median SPS, `+53%` over `epochs=2`) and `300M` step-matched H2H (`83–97%` over `ep=2/ce=2` and `ep=2/ce=1`), and was the only arm to take 1v1 Gauntlet games off both Necto (`15.6%`) and fixed GC1/GC2 Nexto (`12.5%`).

- **Architecture:** `ActorCriticEntityTx` v2 (`d_model=256, n_heads=4, n_layers=3, ffn_dim=768, action_space=factored8`) with **`equivariant_x_mirror: true`**.
- **Rollout & Minibatch Geometry:** `192 × 1v1 + 96 × 2v2 + 64 × 3v3` (`P=1,152`, `T=100`, `mirror_fraction=0.50` -> `86,400` trained samples/iter), `minibatch_size=8640` (`10` exact minibatches), `microbatch_size=4320` (`2×` L2-resident grad accum).
- **PPO / APPO Update:** `epochs: 1`, `critic_epochs: 1`, `async_learner: true`, `appo_rho_clip: 1.0`, `actor_lr: 3e-5`, `critic_lr: 3e-4`, `ent_coef: 0.002`, `gamma_sparse: 0.9965`.
- **Zoo Seed Pool (Fixed + Mode-Split Nexto Ready):** Includes `distil_nexto_softkl_r3@1` (`56.3%` greedy `1v1` parity vs native fixed Nexto, `100%` vs `gen2_750m`), `distil_nexto_team_softkl_r3@2,3` (equivariant X-mirror + `2×` team-mode frame weighting; `34.4%` greedy `2v2` and `12.5%` greedy / `15.6%` `T=0.3` `3v3` parity vs native fixed Nexto, up from `0.0%`), `distil_necto_softkl_r3@1,2,3`, `distil_element_softkl_r3@1`, `distil_london_softkl_r3@1`, and `gen2_750m@1`. (Ripple v1.1 remains Gauntlet-only per `third_party_bots/ripple/DISTIL.md`.)

## 2. Pre-Gen-4 Hygiene, Critic Regularization & Dynamic League Findings
Before launching the full `2B+` run, we ran a three-arm `~230M`-step ablation from `gen4_phasec_winner` (`critic_weight_decay` ∈ `{0.0, 1e-4, 0.01}`, `v_shape_coef=0.0`, Dynamic League unlocked) with full `1v1/2v2/3v3` 30-game H2H + 4-anchor external evaluation (`runs/critic_reg_eval/h2h_creg.json`). Four high-leverage engineering takeaways are now locked into `configs/gen4_multimode_2b.yaml`:

1. **`v_shape_coef: 0.0` whenever reward shaping is disabled (`shape_lambda == 0.0`):**
   - Eliminates dead-head self-bootstrapped gradients into `critic_trunk` with zero drop in `ev_sparse` (`0.813–0.816`).

2. **Equivariant `_StackedBmmOpponents` Dynamic Zoo Speedup (`+30%` sustained SPS):**
   - Adding exact `equivariant_x_mirror=True` support directly inside `_StackedBmmOpponents` (`rl/zoo/router.py`) recovered the `-30%` late-run collector throughput regression when dynamic equivariant snapshots fill active Zoo slots (`177k → 230k` overall / `183k → 241k` collector SPS on RTX 4090).

3. **Tight, Anti-Crowding Dynamic League (`configs/gen4_multimode_2b.yaml` + `rl/zoo/pool.py`):**
   - In the pre-Gen-4 Dynamic League test, `snapshot_add_interval_iters=250` + `max_zoo_size=32` + `historical_temperature=1.0` + unconstrained PFSP caused `7` sloppy `T=1.0` self-snapshots to crowd out the `2` real `2v2/3v3` seeds (`distil_nexto_team`, `distil_necto`), causing a `72–80%` `2v2` regression and `15.6% → 0%` `1v1` Nexto regression across all three arms.
   - **Fixed cleanly with zero fragile thresholds:**
     - `league.min_seed_fraction: 0.50` — guarantees at least half of the 6 active Zoo slots go to `kind == "seed"` benchmarks (`distil_nexto`, `distil_nexto_team`, `distil_necto`, `distil_london`, `distil_element`).
     - `league.max_zoo_size: 12` — `6` seeds + at most `6` historical snapshots (dominated `>= 80%` WR historicals evicted first).
     - `league.historical_temperature: 0.3` — crisp historical opponents matching `seed_temperature: 0.3`.
     - `league.snapshot_add_interval_iters: 1000` (`~115M` steps/snapshot instead of `28.8M`).
   - *(Future milestone: once Agudo approaches/beats Nexto & London, add incremental $N \times N$ Nash-support pruning & AlphaStar-style Main Exploiters.)*

4. **Critic Regularization Verdict (`critic_weight_decay: 0.0` default; monitor live on Dashboard v2):**
   - Over `230M` steps (`~16k` critic updates at `critic_lr=3e-4`), `wd ∈ {0.0, 1e-4, 0.01}` barely moved `c_drm` (`0.641` vs `0.638` vs `0.637`) and produced mixed/rock-paper-scissors H2H across modes (`wd=0.01` crushed `element` `90.6%` and scored `40` vs `london` in `1v1` and won `2v2` among the 3 arms, but lost `3v3` H2H `31.7%` vs `base_643m`, whereas `wd=0.0` & `wd=1e-4` beat `base_643m` `66.7%` & `61.7%` in `3v3`).
   - Because broad weight decay showed mode trade-offs rather than a clean universal win, **`critic_weight_decay` stays `0.0` by default** (knob remains wired in `rl/ppo/learner.py`). Monitor `plasticity/critic_dormant_frac` & `critic_effective_rank` live on Dashboard v2 during the `2B` run, and prefer targeted dormant-neuron recycling (**ReDo**) over heavy broad decay if dormancy actually climbs.

## 3. Execution Sequence (Dashboard v2 + RunPod Secrets Ready)
1. **Live Telemetry & 4-Anchor RLGym Gauntlet (`https://agudo-telemetry.fly.dev/`):**
   - RunPod Secrets `AGUDO_TELEMETRY_URL` and `AGUDO_INGEST_TOKEN` are provisioned on the account and automatically injected via `--env` in both `tools/runpod_mcp/service.py` and `scripts/runpod/runpod_helper.ps1` (and auto-loaded from `/etc/rp_environment` in `rl/telemetry.py`).
   - Gauntlet Bradley-Terry Elo uses an L2 Gaussian prior pinned to the RLGym leaderboard scale (`external_nexto = 1102` in `1v1`, `1596` in `2v2`, `1512` in `3v3`) across the 4 neural anchors (`element`, `necto`, `nexto`, `london`, plus `ripple` once beating London).
2. **Clean-Start vs Resume Decision:**
   - **Recommended clean-start path:** Re-build `gen4_sl_0m` using fixed Nexto + `6M` critic warmup (`v_shape_coef: 0.0`), then run `configs/gen4_multimode_2b.yaml` continuously from `0M` into the clean Fly.io Dashboard v2 DB.
   - **Fast resume path:** Branch from `runs/checkpoints/gen4_phasec_winner` (`642.9M`) with the tightened Dynamic League settings above.
3. **Periodic Anti-Cycling & Gauntlet Checks:**
   - Every `500M` steps (`500M`, `1.0B`, `1.5B`, `2.0B`): run `>= 16` side-swapped games/anchor against the 4-anchor Gauntlet and a multi-checkpoint round-robin (`>= 30` games/pair) to verify monotonic improvement across `1v1`, `2v2`, and `3v3`.
4. **Storage & Lifecycle Hygiene (`AGENTS.md`):**
   - Keep `ppo.min_steady_sps >= 120000` enabled; mirror every `500M` milestone bundle locally via `scripts/sync_volume_s3.py pull` before terminating pods; verify `active_pod_count == 0` when finished.
