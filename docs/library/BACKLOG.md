# agudo2 Backlog & Dead-End Registry

## Active / Next-Up (Zero-Cloud Phase 1 & Tooling Commits)
1. **Manifold Merge Optimizer — Phase 1 (`interp/merge_search/`):**
   - Local design & unit-tested CMA-ES + block-wise DARE-TIES harness built (`test_manifold_merge_search.py`), strictly excluding `Ripple` from fitness/basis.
   - **Next:** Run Phase 1 search/evaluation locally or under the approved `$5.00` Vast cap once ready, then validate top Pareto candidates against held-out `Ripple` & `300s` Gauntlets. *(No search results claimed yet.)*
2. **Commit & Push Remaining Local Tooling (`$0/hr`):**
   - Review/commit uncommitted `interp/merge_search/`, `interp/`, `rlbot_bots/`, `pico/`, and `tools/gpu_mcp/` changes cleanly (`500M` periodic hook `582d1eb` is already on `origin/main`).
3. **Config-Only Throughput & External-Bot Optimization (Pre-Next GPU Run):**
   - Test `num_arenas = 2.0x` (`696` arenas, `+12.9%` free SPS) and investigate batching/graphing `launch_all_external_overrides` (`518.8 ms` / `72.3%` rollout tax) or shifting training pressure to distilled Zoo seeds (`+27.6%` SPS ceiling).

---

## Theoretical / Tier-3 Backlog (Untested — Strictly Post-`20B`)
*Nothing below has been empirically validated in `agudo2` yet.*
1. **Function-Space Kickstarting over Weight Surgery (High Priority):**
   - Preserve unbroken trunk (`critic` + AdamW) + annealing auxiliary KL loss toward specialist teachers (`soup_19b_20b_50` / `soup_18b_19b_20b` / `t2_contrast_burnin_300m`) so one trunk absorbs multi-mode strengths without parameter-space fragility.
2. **Fix `actor_trunk.pool_norm` Spatial Physics Blind Spot:**
   - Test lightweight auxiliary spatial prediction heads on `actor_trunk` (`ball_dist_to_own_goal` `R^2` dropped to `0.125` vs critic `0.965`) to cut goal-line slow rollers and `zero_backstop_overcommit`.
3. **Macro-Option Search (`VQ-BeT` + Two-Stage RocketSim Lookahead + NGP Critic):**
   - Retrieve `32` coherent `32`-tick `VQ-BeT` options -> prune to `8` via `critic_trunk` -> `128`-tick NGP rollout.
   - Note: `adventure-gpt/catsim-better-inputs` applies only to live RLBot v5 lookahead inference, not headless `sim_core v3`.
4. **AlphaFive Multi-Trunk / Soup Portfolio + `ExPO` Lookaround:**
   - Maintain a mode/opponent portfolio across intransitive RPS regimes (`soup_19b_20b_50`, `soup_18b_19b_20b`, `t2_contrast_burnin_300m`, `gen5_18b`) or test short-horizon `ExPO` lookaround.
5. **Deep `$0/hr` Mech Interp (`interp/`):**
   - `blocks.0..2` head/entity-slot causal ablation on slow-roller & kickoff-overcommit frames; Sparse Autoencoders if needed.

---

## Rejected / Do-Not-Repeat Dead-Ends (Empirically Disproven)
- **Ping-Pong A/B Rollout Overlap (`Test C`, `gen5_20b_and_rollout_profiling_report.md`):**
  - Splitting arenas `174+174` / `348+348` across `16+16` threads regressed **`-22.7%`** (`285.5k` vs `369.2k`) and **`-12.9%`** (`417.2k` vs `478.8k`) vs lockstep (`sim_sync` is already ~95% overlapped at `23.2 ms`/100 steps).
- **Thread Pinning `pin_threads: true` (`Test A3`):** Regressed `-3.0%` (`159.8k -> 154.9k` SPS).
- **`gen5_19b_plus_u3_orth_50` Pure-Vector Jump (`eval_gen5_19b_plus_u3_orth_50_1v1.json`, `tactical_behavior_traces_17b3_to_20b.json`):**
  - Conceded **`KO 0-215`** (`0-0-16`, `62.7%` zero-backstop overcommit) vs `1v1 GalactusV2` and dropped `1v1 Ripple` to `40.6%` (`3-7-6`).
- **Naive Weight Soup at `17.0B` (`soup50`) & `PC` Denoising (`followup_findings.json`):**
  - `17.0B soup50` collapsed to **`3.1%`** (`26` slowR) vs `1v1 Chronos`; `pc_denoise_k6` hit **`0.0%`** (`50` slowR). *(Contrast: `19B+20B` soups worked cleanly because `19B->20B` turned orthogonally outside `PC1-3` in the same basin.)*
- **Unconstrained `ExPO` Overshoot & Linear `e_2` Scaling (`gram_schmidt_findings.json`, `gs_inoc_verification.json`):**
  - `jump_6b_050` cut `1v1 Ripple` `93.8% -> 50.0%`; `jump_6b_100` hit `0.0%` vs `Chronos`; `e_2` `alpha = 2, 6, 8` all hit **`0.0%`** vs `Chronos`.
- **PPG Aux (`t2_24a_ppg`), Naive ExIt (`t2_24b_exit`), Unanchored ZPD (`t2_23d_zpd`), `lr=6e-5` (`t2_26_lr6e5`):**
  - `t2_24a_ppg` jumped `32.58` L2 off-manifold & lost across all modes; `t2_24b_exit` lost **`23.9% ± 4.5%`** (`90g` H2H vs `ctrl`); `t2_23d_zpd` trailed `ctrl` (`1526.8` vs `1594.8`); `t2_26_lr6e5` dropped to `1327.5 ± 48.5`.
- **Slow EPYC 7002/7K62 & Threadripper 5975WX Hosts (`< 135k` SPS gate):**
  - Bottleneck at `100-129k` SPS; terminate within 2 minutes rather than relaxing `min_steady_sps`.
