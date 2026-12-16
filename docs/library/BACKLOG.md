# agudo2 Backlog & Dead-End Registry

## Active / Next-Up (`$0.00/hr` Tier-2 Closeout -> Tier-3 Prep)
1. **Smooth `compute_x_mirror_mask` `±50 uu` Centerline Seam (`rl/models/entity_tx.py:32`):**
   - `X_MIRROR_CENTERLINE_NORM = 50.0 / 4096.0` creates a sharp policy/logit jump as `ego.x` crosses `±50 uu` (observed live in `interp/viz_3d/`). Design hysteresis or a dual-view/equivariant fix before Tier-3 RL training.
2. **Commit Docs & Finalize Closeout Cleanly:**
   - Commit `docs/library/` + `docs/devlog/2026-12-16.md` once *Agudo Live Dashboard*'s `SKILL.md` commit lands cleanly on `main`.
3. **Config-Only Throughput & External-Bot Optimization (Pre-Tier-3 GPU Run):**
   - Test `num_arenas = 2.0x` (`696` arenas, `+12.9%` SPS) and batch/graph `launch_all_external_overrides` (`518.8 ms` / `72.3%` rollout tax) or shift pressure to distilled Zoo seeds (`+27.6%` SPS ceiling).

---

## Theoretical / Tier-3 Backlog (Untested — Strictly Post-Tier-2)
*Nothing below has been empirically validated in `agudo2` yet.*
1. **Function-Space Kickstarting of Merge Specialists (High Priority):**
   - Preserve an unbroken trunk (`critic` + AdamW) + annealing auxiliary KL toward the Tier-2 Pareto specialists (`run3_rank1_g4_i4` `2016.4`, `run1_rank2_g5_i10` `1997.5`, `run4_pareto_g6_i2` `56.25%` `300s GalactusV2`, `soup_18b_19b_20b` `3v3`/`1v3`) so one policy absorbs specialist strengths without parameter-space trade-offs.
2. **Fix `actor_trunk.pool_norm` Spatial Physics Blind Spot:**
   - Add lightweight auxiliary spatial prediction heads on `actor_trunk` (`ball_dist_to_own_goal` `R^2` dropped `0.965 -> 0.125`) to reduce slow rollers and `zero_backstop_overcommit`.
3. **Macro-Option Search (`VQ-BeT` + Two-Stage RocketSim Lookahead + NGP Critic):**
   - Retrieve `32` `32`-tick `VQ-BeT` options -> prune to `8` via `critic_trunk` -> `128`-tick NGP rollout. (`adventure-gpt/catsim-better-inputs` applies only to live RLBot v5 lookahead inference, not headless `sim_core v3`.)
4. **AlphaFive Portfolio & Deep `$0/hr` Mech Interp:**
   - Multi-trunk specialist portfolio (`run3_rank1_g4_i4`, `run1_rank2_g5_i10`, `run4_pareto_g6_i2`, `soup_19b_20b_50`, `soup_18b_19b_20b`, `gen5_18b`); `blocks.0..2` head/slot causal ablation via `interp/viz_3d/` & `interp/`.

---

## Rejected / Do-Not-Repeat Dead-Ends (Empirically Disproven)
- **`GalactusBot.build_obs_258(..., shuffle_slots=True)` (`32a9930`):**
  - Introduced `0.766` kickoff logit drift vs deterministic `fast_obs` slot-0 ordering; keep `shuffle_slots=False` across all evaluators.
- **`block_dare_ties` vs `block_linear_soup` (`run2_dare_5g_summary.json` vs `run1_linear_5g_summary.json`):**
  - DARE-TIES topped out at **`-0.0306`** fitness (`16` gens) vs `block_linear_soup`'s **`+0.1786`** (`14` gens).
- **`bf16` Autocast on Third-Party `opp_bot` (`interp/merge_search/evaluator.py`):**
  - Caused `GalactusBot`/`ChronosBot` trajectory drift vs canonical `FP32` `BatchedEvalContext`; keep external bots strictly in `FP32`.
- **`MaxFilterBlurSampleCount=0` & `?noreplay` During RLBot Capture (`4783f73`):**
  - `MaxFilterBlurSampleCount=0` triggers UE3 rendering crash; `--skip-replays` (`?noreplay`) silently blocks `.replay` saving.
- **Ping-Pong A/B (`Test C`: `-12.9%` to `-22.7%`) & `pin_threads: true` (`Test A3`: `-3.0%`).**
- **`gen5_19b_plus_u3_orth_50` (`KO 0-215` vs `1v1 GalactusV2`), `17.0B soup50` (`3.1%`), `pc_denoise_k6` (`0.0%`), `jump_6b_100` (`0.0%`), `e_2` `alpha=2,6,8` (`0.0%`), `t2_24a_ppg` (`32.58` off-manifold), `t2_24b_exit` (`23.9%` H2H), `t2_23d_zpd`, `lr=6e-5` (`1327.5`), slow EPYC/TR5975WX hosts (`< 135k` SPS).**
