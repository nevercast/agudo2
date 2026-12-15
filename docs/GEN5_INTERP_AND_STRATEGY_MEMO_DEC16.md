# Gen-5 Session Synthesis: Interpretability, Weight Geometry, and Strategy Memo

**Captured:** 2026-12-16 (NZDT) | **Scope:** Post-`17.0B` (`Exp 2.7`) local `$0/hr` mechanistic interpretability, weight-space surgery experiments, compute economy, and Tier-3 backlog planning while `17B -> 20B` executes.

---

## 1. Validated Facts & Metrics (Empirically Tested)

### A. Canonical Tier-2 State (`17.0B`, Held-Out `Ripple`, Uneven Support)
- **Promoted `17.0B` trunk (`t2_27_ctrl`):** Won `90g` direct H2H vs `t2_27_inoc` (`60.0% ± 5.2%`), `2v2` (`2297.7 ± 73.4` Elo, `12.5%` vs `GalactusV2`, `43.8%` vs `Chronos`), `3v3` (`2094.2 ± 71.2` Elo, `21.9%` vs `GalactusV2`, `68.8%` vs OOD `Ripple`), and `1v1` (`1895.5 ± 72.1` ledger Elo; `2011.1` in extended Joint BT, `18.8%` vs `1v1 Chronos` with `KO 0-17`, `OP 63-74`, `4` slow rollers in `16g`).
- **Inoculated sibling (`t2_27_inoc`, seeded into `historical_bundles` as `@1,2,3`):** First `2000+` `1v1` Elo (`2011.6 ± 72.2` ledger, `2027.7` Joint BT), `21.9%` vs `1v1 Chronos` (`0` slow rollers in `16g`).
- **Peak Tier-2 mode anchors (300s Gauntlet):** `1v1: 1896-2012 Elo`, `2v2: 2298-2353 Elo` (`t2_25_inoc 2353.1`), `3v3: 2094-2329 Elo` (`t2_26_inoc 2328.7`).
- **Uneven match support (`1v2`, `1v3`, `2v3`) verified (`9f4b8ca` + `50M` burn-in):** Live `16g` (`180s`) `1v3` check at `17.0B` (`t2_27_inoc`): `21.9% ± 10.3%` (`3-1-12`) vs `1v3 London`, and `OP 23-100` vs `1v3 Nexto` (`4.6x` goal volume vs `16B`'s `5-93`).

### B. Weight Geometry, RPS Cycles, and `interp/` Toolkit (`$0.00/hr`)
Built and tested `interp/` (`tests/test_interp_prototype.py`: `11/11` passing in `13.97s`) across `65` compatible `EntityTx-v2` checkpoints (`48` RL lineage, `2,398,810` shared `actor_*` weights):
1. **Smooth low-rank trajectory (`85.2%` raw / `84.3%` filter-normalized variance in top-6 PCs):**
   - `t2_27_ctrl` and `t2_27_inoc` share `cos_w = 0.996847` (`rel_L2_diff = 0.0804`), with equal `1B` deltas from `16.0B` (`8.154` vs `8.155`) pointing nearly orthogonally (`cos(Δ) = +0.1626`, `~80.6°`).
   - Top-6 Weight PCA Ridge predicts `1v1_elo` at **LOO `R^2 = 0.904`** (`r = 0.951, n = 34`), `1v1_ripple_wr` `0.720`, `ko_first_touch_pct` `0.584` (`0.689` Tier-2), `2v2_elo` `0.536`, `3v3_elo` `0.543`.
   - `2v2` and `3v3` Elo directions align tightly (`cos = +0.957`), separating cleanly from `1v1` (`+0.381` / `+0.266`). *Methodological caveat:* `traits.py` fits Ridge on standardized PCs (`w_raw = w_std / x_std`), which amplifies low-variance `PC3-6` nuances in `cosine_matrix` (producing `cos = -0.43` for late Tier-2 `ko_first_touch` vs `1v1_ripple_wr` even though raw Pearson correlation is `+0.403`).
2. **Real Rock-Paper-Scissors (RPS) intransitivity & weight-averaging failure modes:**
   - `30g` `1v1` CPU H2H formed a strict RPS triangle: `t2_27_soup50 > t2_27_ctrl` (`68.3% ± 8.5%`, `KO 37-0`), `t2_27_inoc > soup50` (`66.7% ± 8.6%`), and `ctrl > inoc` (`88.3%`).
   - Both `t2_27_soup50` (`0.0%`, `25` slow rollers) and `ties70` (`0.0%`, `OP 0-82`) collapsed against `1v1 Chronos`, whereas non-shrinking `task_add` (`W_16B + 0.65*(Δc + Δi)`) recovered `9.4%` (`0/6` slow rollers) and **`logit_ens_ctrl_inoc` hit `28.1%`** (`OP GD -1.19/g`, `1` slow roller).
   - Main trunk rays (`10B -> 17B`) align `+0.381` to `+0.424` across `41` task vectors, while `t2_24a_ppg` (`0.222` bits JSD, `32.58` off-manifold L2) and Stage-1 exploiters (`0.291-0.344` bits JSD, `cos +0.014` to `+0.053`) jump to orthogonal behavioral islands.
3. **Critical Architectural Discovery — `actor_trunk` Discards Spatial Physics (`interp/probes.py`):**
   - Linear concept probes (`n = 1,800` states on `t2_27_ctrl`) show `actor_trunk.pool_norm` strips out external ball/goal physics compared to `critic_trunk.pool_norm`:
     - `ball_dist_to_own_goal` `R^2`: actor **`0.125`** vs critic **`0.965`**
     - `ball_height_z` `R^2`: actor `0.308` vs critic `0.849`
     - `opp_dist_to_ball` `R^2`: actor `0.445` vs critic `0.691`
     - `ball_speed` `R^2`: actor `0.601` vs critic `0.825`
     - `aerial_ball` AUROC: actor `0.851` vs critic `0.969`
     - `ball_moving_to_own_goal` AUROC: actor `0.863` vs critic `0.983`
     - `slow_roller_danger` (`8/1800` pos) AUROC: actor `0.669` vs critic `0.944`
   - Conversely, `actor_trunk` preserves ego kinematics (`ego_airborne 0.966 vs 0.884`, `ego_boost 0.495 vs 0.441`).
4. **Trajectory Extrapolation (`ExPO`) & Modified Gram-Schmidt `gs_inoc_contrast` (`K=8`, `max |E E^T - I| = 1.87e-14`):**
   - Naive `jump_6b_050` (`+4.075` L2 along `11B -> 17B`) beat `ctrl` `78.3% ± 7.5%` in `30g` `1v1` and `61.7% ± 8.9%` in `30g` `2v2`, **but** regressed held-out `1v1 Ripple` from `93.8%` to `50.0%`. Doubling step size (`+8.15`) overshot (`0%/12.5%`).
   - **`gs_inoc_contrast` (`t2_27_ctrl + 4.075 * e_2`, actor-only weights, keeping `ctrl` critic):**
     - `1v1 Chronos` (pooled `32g`, `180s`): **`50.0% ± 8.8%`** (`15-2-15`, `146-146`, `1.81` demos/g), **but conceded `42` slow rollers (`1.31/g`)** vs `ctrl` (`0.25/g`) and `inoc` (`0.00/g`).
     - `e_2` magnitude sweep (`16g` vs `Chronos`): **`0.0%`** at `alpha = 2.0, 6.0, 8.0` vs `53.1%` at `4.075` — proving a **sharp non-linear weight-space resonance**, not a smooth linear knob.
     - `1v1 Ripple` (`16g`): **`100.0%`** (`16-0-0`, `+7.19/g`). `1v1 GalactusV2` (`16g`): **`9.4%`** (`1-1-14`, `36-110`).
     - `1v1` H2H vs `ctrl` (`30g`): **`25.0%`** (`5-5-20`, `121-174`); Joint `1v1` BT Elo **`1985.2 ± 66.0`** (vs `ctrl 2011.1`, `inoc 2027.7`).
     - `2v2` (`180s`): `28.1%` vs `Chronos`, `51.7%` vs `ctrl` (`9-13-8`).
     - `3v3` (`180s`, `16g/anchor`, [gs_inoc_3v3_pre.json](file:///C:/Users/jneve/Desktop/Projects/agudo2/interp/outputs/gs_inoc_3v3_pre.json)): **`71.9% ± 11.2%`** vs `Chronos` (`only 1 slowR`), **`21.9% ± 10.3%`** vs `GalactusV2`, **`75.0% ± 10.8%`** vs `Ripple` -> **`2260.2 ± 94.5`** BT Elo.

### C. Compute Economy (CPU-Bound PPO Collector Reality)
- Because `SimGroup` CPU collection ceilings sit around `~150k-155k` steady SPS with full actor+critic async overlap, faster GPUs (`RTX 4090` @ `$0.4637/hr`, `~153k SPS` = `~330k SPS/$`, **`~$0.84/1B`**) pay `~42%` more per billion steps than fast Zen 4/5 `RTX 5080` hosts (`~151-155k SPS @ $0.322/hr` = `~472k SPS/$`, **`~$0.59/1B`**).
- Always enforce `>= 32` high-IPC CPU cores + `min_steady_sps >= 135k`, and overlap new `RTX 5080` provisioning/bootstrap (`T-5m`) before tearing down an active pod.

---

## 2. In-Progress Execution (Tier-2 Completion, Pausing at `20B` Before Tier 3)
- *Gen-5 RL Builder* is running the **`300M` `gs_inoc_contrast` burn-in** (`configs/gen5_t2_contrast_burnin_300m.yaml` with `critic_warmup_steps: 6M` + `actor_lr_warmup_steps: 10M` + `t2_27_ctrl`/`t2_27_inoc` in Zoo, ~`153k SPS`, zero dormant neurons) to test whether PPO heals the `42`-slow-roller gap while preserving the `50%` `Chronos` / `2260` `3v3` edge.
- Plan on completion: full `300s` multi-mode + `90g` H2H evals, `T-5m` `RTX 5080` cutover, seed `gs_inoc_contrast` (and/or burn-in) into Zoo, and sprint **`17B -> 20B`** (including uneven `1v2/1v3/2v3` handicap curriculum), then **strictly pause at `list_pods == []` (`$0.00/hr`) before anything Tier 3**.

---

## 3. Theoretical / Untested Ideas (Strictly Tier-3 & Post-`20B` Backlog)

These are grounded in literature and our diagnostics, **not yet validated in `agudo2`**, and intentionally deferred past `20B`:

1. **Function-Space Distillation / Kickstarting over Weight Surgery (High Priority):**
   - *Theory:* Ortiz-Jimenez et al. (NeurIPS 2023, *Task Arithmetic in the Tangent Space*) explains why `+4.075 * e_2` sits on a fragile non-linear resonance (`0%` at `2.0/6.0/8.0`): subtracting "bad defect vectors" directly in parameter space (`TIES`, `TSV` Gargiulo et al. CVPR 2025, `AdaMerging` Yang et al. ICLR 2024) breaks non-linear coupling without RL feedback.
   - *Tier-3 Experiment:* Use **Kickstarting** (Schmitt et al. 2018) — keep the unbroken trunk (`critic` + AdamW intact) and add an annealing auxiliary KL-loss toward a specialist teacher (`gs_inoc_contrast` or winning trajectories) so the trunk absorbs specific counters safely and surpasses the teacher.
2. **Fix `actor_trunk`'s Spatial Physics Blind Spot:**
   - *Hypothesis:* Because `actor_trunk.pool_norm` scored `R^2 = 0.125` on `ball_dist_to_own_goal` (vs `0.965` on `critic_trunk`), adding lightweight **auxiliary physics/spatial prediction heads** directly onto `actor_trunk` (or sharing lower spatial readout signals without destroying policy modularity) could eliminate goal-line slow rollers and backboard misreads structurally.
3. **Macro-Option Search (`VQ-BeT` + Two-Stage RocketSim Lookahead + NGP Critic):**
   - *Theory:* Lee et al. (ICML 2024) `VQ-BeT` retrieves coherent multi-tick (`4 x 8` = `32`-tick) motor options from SSL replay codebooks rather than noisy `1`-frame `discrete90` sampling. Pairing `32` `VQ-BeT` candidates -> `8` finalists via our already-strong `critic_trunk` (`ev_sparse = 0.908`) -> `128`-tick NGP rollout directly solves why naive `10`-tick MCTS ExIt collapsed earlier.
   - *Inference Note:* `adventure-gpt/catsim-better-inputs` is relevant **only** for future live RLBot v5 lookahead inference (to reconcile action-delay/tick-skip packet skew before branching RocketSim v3), **not** for headless `sim_core v3` training/Gauntlets. *(Not yet inspected/tested in-repo.)*
   - *De-prioritized note:* `arXiv:2507.07986` (`EXPO`, Dong et al. 2025) targets continuous robotics offline-to-online (`DPPO/IDQL/RLPD`) rather than discrete PPO self-play controls; treat `VQ-BeT` + `Kickstarting` as higher leverage.
4. **AlphaFive Multi-Trunk Portfolio + `ExPO` Lookaround:**
   - Instead of forcing one trunk to survive intransitive RPS cycles (`ctrl` vs `inoc` vs `contrast`), maintain a **top-3/top-5 trunk portfolio** (generalist + demo/aerial specialist + search/RL variant) and test `Lookaround` / `ExPO` (`ACL 2024`, `Lookahead` `NeurIPS 2019`) inside `50M-100M` step trust regions.
5. **Follow-Up `$0/hr` Mech Interp (`interp/`):**
   - `>2`-PC 3D projections (`(PC1, PC2, PC3)`), `blocks.0..2` attention-head / entity-slot ablation on slow-roller failure frames (Hilton et al. 2020; Jenner et al. NeurIPS 2024), and Sparse Autoencoders (Bricken et al. 2023) if deeper circuit editing is warranted.
