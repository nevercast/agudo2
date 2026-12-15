# agudo2 Backlog & Dead-End Registry

## Active / Next-Up (Tier-2 Completion -> `20.0B` Pause Gate)
1. **Execute `17.3B -> 20.0B` Sprint (`configs/gen5_t2_sprint_17b3_to_20b.yaml`):**
   - Branch from `t2_contrast_burnin_300m` (`init_load_train_state: true`), mixing equal-team (`1v1`/`2v2`/`3v3`) + `8.05%` uneven (`1v2`/`1v3`/`2v3`) vs `London+` Zoo, with `gs_inoc_contrast`, `t2_27_ctrl`, `t2_27_inoc`, `t2_26_inoc` in `historical_bundles`.
   - Evaluate milestones (`18B`/`19B`/`20B`) via `300s` multi-mode Gauntlet + `90g` H2H (`t2_contrast_burnin_300m` & `t2_27_ctrl`) + `1v3` uneven check (`London`/`Nexto`).
2. **Heal Remaining `t2_contrast_burnin_300m` Gaps During `20B` Sprint:**
   - Monitor `2v2` H2H recovery (regressed to `38.3%` vs `t2_27_ctrl`, `35.0%` vs `t2_27_inoc`) and `1v1` slow-roller rate vs `Chronos` (`39` slowR in `16g` at `17.3B`).
3. **Hard `$0.00/hr` Pause at `20.0B`:**
   - Mirror `20B` checkpoints, Zoo seeds, and `ledger.sqlite` to local disk + Cloudflare R2 (`scripts/sync_volume_s3.py`), terminate all cloud pods (`list_pods == []`), and pause before any Tier-3 changes.

---

## Theoretical / Tier-3 Backlog (Untested — Strictly Post-`20B`)
*Nothing below has been empirically validated in `agudo2` yet.*
1. **Function-Space Kickstarting over Weight Surgery (High Priority):**
   - Replace brittle parameter arithmetic (`gs_inoc_contrast` resonance at `alpha=4.075`) with **Kickstarting** (Schmitt et al. 2018): preserve unbroken trunk (`critic` + AdamW) + annealing auxiliary KL loss toward specialist teachers (`t2_contrast_burnin_300m` / `gs_inoc_contrast`).
2. **Fix `actor_trunk.pool_norm` Spatial Physics Blind Spot:**
   - Because `actor_trunk.pool_norm` loses `ball_dist_to_own_goal` (`R^2 = 0.125` vs critic `0.965`), test lightweight auxiliary spatial prediction heads directly on `actor_trunk` to reduce goal-line slow rollers and backboard misreads.
3. **Macro-Option Search (`VQ-BeT` + Two-Stage RocketSim Lookahead + NGP Critic):**
   - Retrieve `32` coherent multi-tick (`4 x 8` = `32`-tick) `VQ-BeT` options (Lee et al. ICML 2024) from SSL replay codebooks -> prune to `8` via `critic_trunk` -> `128`-tick NGP rollout.
   - Note: `adventure-gpt/catsim-better-inputs` applies **only** to future live RLBot v5 lookahead inference (action-delay/tick-skip packet alignment), not headless `sim_core v3` training/Gauntlets (not yet inspected in-repo).
4. **AlphaFive Multi-Trunk Portfolio + Short-Horizon `ExPO`/`Lookaround`:**
   - Maintain a top-3/top-5 trunk portfolio across RPS cycles (`ctrl` / `inoc` / `contrast`) and test `Lookaround`/`ExPO` inside `50M-100M` step trust regions.
5. **Deep `$0/hr` Mech Interp (`interp/`):**
   - `>2`-PC 3D projections, `blocks.0..2` head/entity-slot causal ablation on slow-roller failure frames, and Sparse Autoencoders if circuit editing is needed.
   - *De-prioritized:* `arXiv:2507.07986` (`EXPO`) targets continuous offline-to-online robotics (`DPPO/IDQL/RLPD`), lower leverage than `VQ-BeT` + Kickstarting.

---

## Rejected / Do-Not-Repeat Dead-Ends (Empirically Disproven)
- **Weight Soup Averaging (`50/50`) & Naive `PC` Denoising (`interp/outputs/followup_findings.json`):**
  - `soup50` collapsed to **`3.1%`** (`0-1-15`, `26` slowR, `op_gd=-6.00/g`) vs `1v1 Chronos`; `pc_denoise_k6` collapsed to **`0.0%`** (`0-0-16`, `50` slowR, `op_gd=-8.38/g`).
- **Naive Unconstrained `ExPO` Overshoot (`jump_6b_100` / `jump_6b_050` OOD Regression):**
  - `jump_6b_050` (`+4.075`) cut `1v1 Ripple` from `93.8%` to **`50.0% ± 12.5%`** (`gram_schmidt_findings.json`); `jump_6b_100` (`+8.15`) hit **`0.0%`** (`op_gd=-10.69/g`) vs `Chronos`.
- **Linear Scaling Along `e_2` (`gs_inoc_verification.json`):**
  - `alpha = 2.0, 6.0, 8.0` all scored **`0.0%`** (`0-0-16`) vs `1v1 Chronos` (`alpha=8.0` conceded `37` slowR). Do not treat `e_2` as a smooth dial.
- **PPG Auxiliary Loss (`t2_24a_ppg`):**
  - Jumped `32.58` L2 off-manifold (`0.222` bits JSD, `initial_findings.json`) and lost to `t2_24a_ctrl` across `1v1` (`1566.2` vs `1585.8`), `2v2` (`2108.0` vs `2118.8`), and `3v3` (`1850.8` vs `1996.4`, `exp24a_ppg_ctrl_ext_m123_288g.json`).
- **Naive Short-Horizon MCTS ExIt (`t2_24b_exit`):**
  - Collapsed **`23.9% ± 4.5%`** (`12-19-59`) in `90g` H2H vs `t2_24b_ctrl` (`eval_24b_exit_vs_ctrl.json`).
- **Unanchored ZPD Curriculum (`t2_23d_zpd`) & Elevated `lr=6e-5` (`t2_26_lr6e5`):**
  - `t2_23d_zpd` trailed `ctrl` (`1v1` `1526.8` vs `1594.8` ledger; `3v3` `1953.8` vs `2142.2`, `exp23d_zpd_ctrl_ext_m123_288g.json`); `t2_26_lr6e5` collapsed to `1327.5 ± 48.5` in `1v1` ledger (vs `t2_26_ctrl 1728.1`).
- **Slow EPYC 7002/7K62 Cloud Hosts (`AGENTS.md`):**
  - Bottleneck collector at `100-115k` SPS (`< 135k` `min_steady_sps` floor); never relax watchdog to tolerate slow hosts.
