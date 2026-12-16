# agudo2 Validated Findings

Only empirically measured results backed by primary JSON/SQLite/report artifacts on disk are recorded here.

## 1. `17.3B -> 20.0B` Sprint Divergence, Model Soups & Tactical Traces
From `ledger.sqlite` (`seq=53..61`), `runs/tier2_ablations/eval_*.json`, and `tactical_behavior_traces_17b3_to_20b.json`:
- **Checkpoint Divergence (`gen5_18b` / `19b` / `20b`):**
  - `gen5_18b`: `2v2` BT peak **`2482.7 ± 84.0`** (`81.2%` vs `Ripple`), **`34.4%` (`4-3-9`, `OP 30-56`)** all-time `3v3` record vs `GalactusV2`, `56.2% ± 12.4%` vs `1v3 London`, yet `18.8%` vs `1v1 Ripple` and `0.0%` vs `1v1 Chronos`.
  - `gen5_19b`: Won `90g` H2H vs `17.3B` **`63.9%`** (`1v1 81.7%` `KO 34-0, OP 119-75`; `2v2 66.7%` `OP 53-33`), swept `1v1 Ripple` `100%` (`16-0-0`, `OP 90-10`), `84.4%` vs `3v3 Chronos`.
  - `gen5_20b`: **`21.9% ± 10.3%`** (`3-1-12`, `OP 33-67`) breakthrough in `1v3 Nexto` (up from `0.0%` at `16B`/`17.3B`), `84.4%` vs `2v2 Chronos`, `75.0%` vs `3v3` `Chronos`/`Ripple`, but regressed to `6.7%` (`1-2-27`) in `1v1` H2H vs `17.3B`.
- **Linear Soups Break Trade-Offs Zero-Shot (`seq=56..61`, `eval_soups_4cand_multimode_300s.json`, `eval_ridge_19b_20b_multimode_300s.json`):**
  - `soup_19b_20b_50`: `#1` `1v1` ledger **`1925.6 ± 61.8`**, beat `gen5_19b` **`73.9%`** in `90g` H2H (`1v1 88.3%`, `2v2 81.7%`, `3v3 51.7%`), `21.9%` vs `2v2 GalactusV2`, `81.2%` vs `3v3 Chronos`.
  - `soup_19b_20b_75`: `#2` `1v1` ledger **`1903.7 ± 61.5`**, **`62.5%`** vs `1v1 Chronos` (`KO 115-0, OP 25-90`), `90.6%` vs `3v3 Chronos`.
  - `soup_18b_19b_20b`: **`93.8%`** (`14-2-0`, `OP 60-25`) vs `3v3 Chronos` (`2374.5 ± 79.9`), `28.1%` vs `3v3 GalactusV2`, **`50.0% ± 12.5%` (`7-2-7`, `OP 62-68`, `0` slowR)** vs `1v3 Nexto`.
  - `soup_19b_20b_25`: **`100.0%` (`16-0-0`, `OP 90-25`, `0` slowR)** vs `3v3 Chronos`; `soup_18b_19b_50`: **`12.5%` (`1-2-13`, `OP 44-69`)** vs `1v1 GalactusV2` and `100%` (`279-1`) vs `1v1 Ripple`.
- **Tactical Behavior Traces & 5-Phase KL (`tactical_behavior_traces_17b3_to_20b.json`):**
  - `1v1` fragility tracks `zero_backstop_overcommit_pct` & low `goal_side_pct`: `t2_17b3` vs `Chronos` had `81.4%` zero-backstop overcommit (`43.7%` goal-side) and `gen5_19b` had `57.1%` (`51.7%` goal-side), whereas `gen5_20b` (`20.2%` overcommit, `75.7%` goal-side) and `soup_19b_20b_50` (`28.8%` / `74.3%`) stabilized defense.
  - `gen5_19b_plus_u3_orth_50` (`eval_gen5_19b_plus_u3_orth_50_1v1.json`) suffered catastrophic `1v1 GalactusV2` kickoffs (`KO 0-215`, `OP 46-16`) and `62.7%` zero-backstop overcommit, while jumping to `93.8%` (`OP 75-19`, `5.8%` overcommit) in `2v2 Chronos` trace.
  - 5-phase symmetric KL (`gen5_19b` vs `gen5_20b`) peaked on **`1v3_outnumbered` (`0.685`)**, followed by `shadow_defense` (`0.461`), `kickoff` (`0.420`), `wall_corner` (`0.404`), and `aerial_high_ball` (`0.379`), while `soup_19b_20b_50` cut `sym_kl` to `0.087–0.172` against both parents.

## 2. Rollout Profiling (`Tests A/B/C`, `gen5_20b_and_rollout_profiling_report.md`)
Measured on `vast:66084201` (`RTX 4090` + `32c EPYC 9474F Genoa`, 6 warmup + 24 steady iters):
- **Test A (`348` arenas, `steps=100`, async learner):** `A1` baseline (`ext=0.125, pin=false`) = `159.8k` SPS (`collect_ms = 717.3 ms`), with **`ext_infer_launch = 518.8 ms` (`72.3%` of collect time)**! Setting `ext=0.0` (`A2`) jumped `overall_sps` **`+27.6%`** to **`203.8k`** (`94.8%` GPU util). `pin_threads=true` (`A3`) regressed `-3.0%` (`154.9k`).
- **Test B (`num_arenas` scaling, `ext=0.125`):** `1.5x` (`522` arenas) = `174.9k` (`+9.5%`); **`2.0x` (`696` arenas, `steps=100`) = `180.4k` (`+12.9%`, `4.64 GB` VRAM)**.
- **Test C (Ping-Pong A/B vs Lockstep, `ext=0.0`, zero learner):** Lockstep `348`/`696` = `369.2k` / **`478.8k` SPS** (`sim_sync` only `23.2 ms`/100 steps); splitting `174+174` / `348+348` Ping-Pong **regressed `-22.7%` (`285.5k`) and `-12.9%` (`417.2k`)**.

## 3. Weight Manifold, Target-Oriented Rotation & Concept Probes (`interp/outputs/`)
- **Trajectory PCA (`initial_findings.json`, `48` RL ckpts):** Top-6 PCs explain `85.2%` raw (`84.3%` filter-normalized) variance; `t2_27_ctrl` & `t2_27_inoc` share `cos_w = 0.9968` with `~80.6°` orthogonal `1B` steps (`cos(Δ) = +0.1626`).
- **Sprint Geometry & Rotated PCA (`mode_opponent_rotation.json`, `53` RL ckpts, `K=8` MGS `max_err = 8.19e-16`):**
  - `19B -> 20B` (`l2_full = 8.065`) kept only **`10.7%` (`0.867`) inside `PC1-3`** (`89.3%` orthogonal) and turned **`~91.7°`** (`step_turn_cos_full = -0.030`; `17.3B->18B` `-0.059`, `18B->19B` `-0.040`) while moving `+0.981` forward in `PC1-3`.
  - Rotated axes LOO Ridge: `u1_rising_tide` `R^2=0.873` (`r=0.934, n=28`), `u2_1v1_sharpness_orth` `R^2=0.841` (`r=0.918, n=38`), `u3_team_skill_orth` `R^2=0.780` (`r=0.885, n=28`).
  - Target cosines confirm **`cos(2v2_Elo, 3v3_Elo) = +0.951`**, separating from **`cos(1v1_Elo, 2v2/3v3_Elo) = +0.283 / +0.225`**.
- **Linear Concept Probes (`concept_probes.json`, `n=1,800` states on `t2_27_ctrl`):** `actor_trunk.pool_norm` drops external physics vs `critic_trunk.pool_norm`: `ball_dist_to_own_goal` `R^2 = 0.125 vs 0.965`, `ball_height_z` `0.308 vs 0.849`, `slow_roller_danger` AUROC `0.669 vs 0.944` (while keeping `ego_airborne` `0.966 vs 0.884`).

## 4. `ExPO`, Gram-Schmidt `gs_inoc_contrast` & Ensembling (`interp/outputs/`)
- **`jump_6b_050` (`+4.075` along `11B->17B`):** Beat `ctrl` `78.3% ± 7.5%` (`1v1`, `30g`), `61.7% ± 8.9%` (`2v2`, `30g`), **but cut `1v1 Ripple` from `93.8%` to `50.0% ± 12.5%` (`16g`)**.
- **`logit_ens_ctrl_inoc` (`180s` `1v1 Chronos`):** `28.1%` (`4-1-11`, `op_gd=-1.19/g`, `1` slowR), beating `soup50` (`3.1%`, `26` slowR).
- **`gs_inoc_contrast` (`t2_27_ctrl + 4.075 * e_2`, `K=8` MGS `max_err = 1.87e-14`):** `1v1 Chronos` (`32g`) `50.0% ± 8.8%` (`42` slowR), `1v1 Ripple` `100%`, `3v3` `2260.2 ± 94.5` (`71.9%` `Chronos`). `e_2` sweep (`alpha=2, 6, 8`) scored `0.0%` vs `Chronos` (sharp non-linear resonance at `4.075`). Subsequent `300M` PPO burn-in (`t2_contrast_burnin_300m`) surged to `87.5%` `1v1 Chronos` and `2412.8` `3v3` BT Elo (`90.6%` `Ripple`).

## 5. Infrastructure & Tooling Verified (`origin/main` `582d1eb`)
- **Dashboard & `agudo-telemetry` MCP (`7b5a41d` -> `3455db7`):** Mobile iPhone 15 (`390x844`) bottom-tab overhaul, `GZipMiddleware` (`app.py`), `DEFAULT_INLINE_BUDGET_BYTES = 9000` stratified MCP slicing (`routes_mcp.py`), `self@step` UI formatting (`b14463b`), and `cp->run` lineage parent + multi-parent synthesis provenance (`3455db7`).
- **Periodic In-Training Eval Hook (`582d1eb`):** `rl/eval/periodic_hook.py` + `rl/ppo/runner.py` (`test_periodic_eval_hook.py`), plus local uncommitted `interp/merge_search/` (`tests/test_{manifold_merge_search,devlog_extractor,interp_prototype}.py` passed **`20/20`**).
