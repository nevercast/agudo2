# agudo2 Validated Findings

Only empirically measured results backed by primary JSON/SQLite artifacts on disk are recorded here.

## 1. Tier-2 RL Progression (`15B -> 17.3B`, `runs/tier2_ablations/evals/`, `ledger.sqlite`)
- **Inoculation (`15B -> 17.0B`):** Seeding stage-1 exploiters (`highair_boost`, `delayed_ko_dunk`) into `t2_*_inoc` lifted `1v1` Elo (`t2_26_inoc 1837.8`, `t2_27_inoc 1989.6`, `seq=52`) and peak `2v2`/`3v3` (`t2_25_inoc 2353.1`, `t2_26_inoc 2328.7`), while `t2_27_ctrl` (`1882.5`) retained broader H2H dominance (`60.0%` over `t2_27_inoc` in `exp27_h2h_inoc_vs_ctrl_90g.json`: `1v1 88.3% ± 5.9%`, `2v2 56.7% ± 9.0%` to `inoc`, `3v3 51.7% ± 9.1%` to `inoc`).
- **Uneven Handicap Generalization (`1v3`, `180s`, `16g`):** Adding asymmetric arenas (`50M` burn-in, `eval_uneven_17b_1v3_nexto_london.json`) lifted `17.0B` (`t2_27_inoc`) vs `1v3 London` to **`21.9% ± 10.3%`** (`3-1-12`, `OP 20-63`), and raised `1v3 Nexto` Open-Play goals **`4.6x`** from `5-93` (`16B`, `eval_uneven_16b_1v3_nexto.json`, `0-0-16`, `GF 11-93`) to **`23-100`** (`0-0-16`, `OP 23-100`).
- **Orthogonal Burn-In (`17.3B` `t2_contrast_burnin_300m`):** Initializing PPO from `gs_inoc_contrast` with `6M` critic warmup + `10M` actor LR ramp pushed `1v1` ledger Elo from `1882.5` (`t2_27_ctrl`) to **`2161.7 ± 74.9`** (`87.5%` vs `Chronos`, `81.7%` vs `t2_27_ctrl`) and `3v3` BT Elo to **`2412.8 ± 120.7`** (`90.6%` vs OOD `Ripple`), without touching `Ripple` in training.

## 2. Weight Manifold & Trait Geometry (`interp/outputs/initial_findings.json`, `followup_findings.json`)
Across `65` compatible `EntityTx-v2` checkpoints (`48` RL lineage, `41` Tier-2, `2,398,810` shared `actor_*` params):
- **Low-Rank Weight Trajectory:** Top-6 PCs capture **`85.2%`** raw (`84.3%` filter-normalized) variance across `48` RL checkpoints (`PC1=58.0%, PC2=11.7%`), and `87.0%` across all `65`.
- **`17.0B` Sibling Orthogonal Split:** `t2_27_ctrl` and `t2_27_inoc` share `cos_w = 0.996847` (`L2 diff = 10.554`), with equal `~8.154` (`1B`) steps from `16.0B` pointing nearly orthogonally (`cos(Δ) = +0.1626`, `~80.6°`).
- **Behavioral Islands:** Functional action PCA (`512` states: `256` `1v1` + `256` `2v2`) shows `t2_24a_ppg` (`cos=+0.053` vs `ctrl`, `0.222` bits JSD) and Stage-1 exploiters jump off the main trunk ray (`10B -> 17B`).
- **Weight-Space Trait Predictability (LOO Ridge on Top-6 RL PCs):**
  - `1v1_elo`: **`R^2 = 0.904`**, `r = 0.951` (`n=34`); `1v1_ripple_wr`: `R^2 = 0.720`, `r = 0.849` (`n=28`).
  - `ko_first_touch_pct`: `R^2 = 0.584`, `r = 0.777` (`n=19`; Tier-2 `R^2 = 0.689`, `r = 0.841`).
  - `2v2_elo`: `R^2 = 0.536`, `r = 0.737` (`n=24`); `3v3_elo`: `R^2 = 0.543`, `r = 0.739` (`n=24`).
  - *Methodological caveat:* `traits.py` standardizes PCs before Ridge (`w_raw = w_std / x_std`), amplifying low-variance `PC3-6` in `cosine_matrix` (making `ko_first_touch` vs `1v1_ripple_wr` appear `cos < 0` despite positive raw correlation).

## 3. Linear Concept Probes — `actor_trunk` Spatial Blind Spot (`interp/outputs/concept_probes.json`)
Evaluated on `n = 1,800` states (`900` `1v1` + `900` `2v2`) of `t2_27_ctrl`:
- `blocks.0 -> blocks.2` retain high spatial predictability in both trunks, but **`actor_trunk.pool_norm` strips external ball/goal physics** relative to `critic_trunk.pool_norm`:
  - `ball_dist_to_own_goal` `R^2`: actor **`0.125`** vs critic **`0.965`** (at `blocks.0`: `0.977` vs `0.997`).
  - `ball_height_z` `R^2`: actor **`0.308`** vs critic **`0.849`**.
  - `opp_dist_to_ball` `R^2`: actor **`0.445`** vs critic **`0.691`**.
  - `ball_speed` `R^2`: actor **`0.601`** vs critic **`0.825`**.
  - `aerial_ball` AUROC: actor **`0.851`** vs critic **`0.969`**.
  - `ball_moving_to_own_goal` AUROC: actor **`0.863`** vs critic **`0.983`**.
  - `slow_roller_danger` (`0.444%` pos, `8/1800`) AUROC: actor **`0.669`** vs critic **`0.944`**.
- Conversely, `actor_trunk.pool_norm` preserves ego kinematics (`ego_airborne` AUROC **`0.966`** vs critic `0.884`; `ego_boost` `R^2` **`0.494`** vs `0.441`).

## 4. Extrapolation (`ExPO`), Gram-Schmidt `gs_inoc_contrast`, & Ensembling
From `followup_findings.json`, `gram_schmidt_findings.json`, `gs_inoc_verification.json`, `gs_inoc_3v3_pre.json`:
- **Naive `ExPO` (`jump_6b_050` = `+4.075` L2 along `11B -> 17B`):** Beat `t2_27_ctrl` `78.3% ± 7.5%` (`30g` `1v1`) and `61.7% ± 8.9%` (`30g` `2v2`), and hit `25.0%` (`15` slowR) vs `1v1 Chronos`, **but regressed `1v1 Ripple` from `93.8%` to `50.0% ± 12.5%` (`16g`)**. Doubling to `+8.15` (`jump_6b_100`) collapsed to `0.0%` (`op_gd = -10.69/g`) vs `Chronos`.
- **Logit Ensemble (`logit_ens_ctrl_inoc`, `16g` `180s` vs `1v1 Chronos`):** **`28.1%`** (`4-1-11`, `op_gd = -1.19/g`, `1` slowR) — best zero-shot `180s` `Chronos` non-GS variant, outperforming weight soup `soup50` (`3.1%`, `0-1-15`, `26` slowR).
- **`gs_inoc_contrast` (`t2_27_ctrl + 4.075 * e_2`, actor-only, `K=8` MGS `max |E E^T - I| = 1.87e-14`):**
  - `1v1 Chronos` (`32g` pooled, `180s`): **`50.0% ± 8.8%`** (`15-2-15`, `146-146`), **but `42` slow rollers conceded (`1.31/g`)**.
  - `1v1` `e_2` magnitude sweep vs `Chronos` (`16g` each, `180s`): `alpha=0.0` `18.8%` (`4` slowR), `2.0` **`0.0%`**, `4.075` **`53.1%`** (`20` slowR), `6.0` **`0.0%`**, `8.0` **`0.0%`** (`37` slowR) — proving a **sharp non-linear weight-space resonance**, not a linear slider.
  - `1v1` `Ripple` (`16g`): **`100.0%`** (`185-70`, `2` slowR); `GalactusV2` (`16g`): `9.4% ± 7.3%` (`36-110`); `H2H vs ctrl` (`30g`): **`25.0% ± 7.9%`** (`121-174`); Joint BT Elo `1985.2 ± 66.0` (vs `ctrl 2011.1`, `inoc 2027.7`).
  - `2v2` (`180s`): `28.1% ± 11.2%` vs `Chronos` (`3-3-10`, `13` slowR), `51.7%` vs `ctrl` (`9-13-8`, `30g`).
  - `3v3` (`180s`, `16g`/anchor): **`2260.2 ± 94.5`** BT Elo — **`71.9% ± 11.2%`** vs `Chronos` (`11-1-4`, `38-18`, `1` slowR), `21.9% ± 10.3%` vs `GalactusV2` (`19-46`), `75.0% ± 10.8%` vs `Ripple`.

## 5. Primary-Artifact Discrepancies Flagged vs Dec-16 Memo
- `t2_27_ctrl` vs `1v1 Chronos`: `gauntlet_frontier_t2_27_ctrl.json` (`300s`) shows `18.8%`, `0` slowR (memo mixed `300s` `KO 0-17, OP 63-74` with `180s` `followup_findings.json` `4` slowR).
- `t2_27_inoc` vs `1v1 Chronos`: `gauntlet_frontier_t2_27_inoc.json` (`300s`) shows **`9.4%` (`1-1-14`, `11` slowR)**, whereas `followup_findings.json` (`180s`) showed `21.9%` (`3-1-12`, `0` slowR).
- Memo's `ties70` (`0.0%, OP 0-82`), `task_add` (`9.4%`), and `30g` RPS triangle (`soup50 > ctrl 68.3%`, `inoc > soup50 66.7%`) have **no persisted JSON files** in `interp/outputs/` locally (`followup_findings.json` records `soup50` `3.1%`, `26` slowR vs `Chronos`).
