# agudo2 Validated Findings

Only empirically measured results backed by primary JSON/SQLite/code artifacts on disk are recorded here.

## 1. `17.3B -> 20.0B` Sprint Divergence, Model Soups & Tactical Traces
From `ledger.sqlite` (`seq=53..61`), `runs/tier2_ablations/eval_*.json`, and `tactical_behavior_traces_17b3_to_20b.json`:
- **Checkpoint Divergence (`gen5_18b` / `19b` / `20b`):**
  - `gen5_18b`: `2v2` BT peak **`2482.7 ± 84.0`** (`81.2%` `Ripple`), **`34.4%` (`4-3-9`, `OP 30-56`)** `3v3 GalactusV2`, `56.2% ± 12.4%` `1v3 London`, vs `18.8%` `1v1 Ripple` and `0.0%` `1v1 Chronos`.
  - `gen5_19b`: `63.9%` `90g` H2H vs `17.3B` (`1v1 81.7%` `KO 34-0, OP 119-75`; `2v2 66.7%` `OP 53-33`), `100%` (`16-0-0`, `OP 90-10`) `1v1 Ripple`, `84.4%` `3v3 Chronos`.
  - `gen5_20b`: **`21.9% ± 10.3%`** (`3-1-12`, `OP 33-67`) `1v3 Nexto` (vs `0.0%` at `16B`/`17.3B`), `84.4%` `2v2 Chronos`, `75.0%` `3v3` `Chronos`/`Ripple`, `6.7%` `1v1` H2H vs `17.3B`.
- **Linear Soups (`seq=56..61`, `eval_soups_4cand_multimode_300s.json`, `eval_ridge_19b_20b_multimode_300s.json`):**
  - `soup_19b_20b_50`: `#1` `1v1` ledger **`1925.6 ± 61.8`**, `73.9%` `90g` H2H vs `19B` (`1s 88.3%, 2s 81.7%, 3s 51.7%`), `21.9%` `2v2 GalactusV2`, `81.2%` `3v3 Chronos`.
  - `soup_19b_20b_75`: `#2` `1v1` ledger **`1903.7 ± 61.5`**, **`62.5%`** `1v1 Chronos` (`KO 115-0, OP 25-90`), `90.6%` `3v3 Chronos`.
  - `soup_18b_19b_20b`: **`93.8%`** (`14-2-0`, `OP 60-25`) `3v3 Chronos` (`2374.5 ± 79.9`), `28.1%` `3v3 GalactusV2`, **`50.0% ± 12.5%` (`7-2-7`, `0` slowR)** `1v3 Nexto`.
  - `soup_19b_20b_25`: **`100.0%` (`16-0-0`, `OP 90-25`, `0` slowR)** `3v3 Chronos`; `soup_18b_19b_50`: **`12.5%` (`1-2-13`, `OP 44-69`)** `1v1 GalactusV2`, `100%` (`279-1`) `1v1 Ripple`.
- **Tactical Traces & 5-Phase KL (`tactical_behavior_traces_17b3_to_20b.json`):**
  - `zero_backstop_overcommit` vs `1v1 Chronos` dropped from `81.4%` (`17.3B`) and `57.1%` (`19B`) to `20.2%` (`20B`) and `28.8%` (`soup_19b_20b_50`). `gen5_19b_plus_u3_orth_50` collapsed to `KO 0-215` (`62.7%` overcommit) vs `1v1 GalactusV2` while hitting `93.8%` in `2v2 Chronos`.
  - 5-phase `sym_kl` (`19B` vs `20B`) peaked on `1v3_outnumbered` (`0.685`), then `shadow_defense` (`0.461`), `kickoff` (`0.420`), `wall_corner` (`0.404`), `aerial_high_ball` (`0.379`).

## 2. Manifold Merge Optimizer (`interp/merge_search/`, `interp/outputs/merge_search_results/`)
Across `4` CMA-ES runs (`12–16` gens × `12` pop; `9/9` tests passing in `tests/test_manifold_merge_search.py`):
- **`block_linear_soup` (`+0.1786`, `run1_linear_5g_summary.json`) > `block_dare_ties` (`-0.0306`, `run2_dare_5g_summary.json`):** Weight dropping/sign-trimming degraded performance relative to continuous per-block linear combination on the shared basin (`10block` reached `+0.2613` `run3`, `+0.2354` `run4`).
- **Critical `FP32` `opp_bot` Fix (`interp/merge_search/evaluator.py`):** Running third-party `opp_bot` under `bf16` autocast caused trajectory drift vs canonical `FP32` `BatchedEvalContext`; fixed so `opp_bot` executes strictly in `FP32` (`lines 395, 405`).
- **`300s` Canonical Validation (`stage3_run4_*`, `stage3_*_4finalists.json`, `stage2_run4_300s_validation_results.json`):**
  - `run4_pareto_g6_i2` (`10block`, `FP32`): **`56.25%` (`9-0-7`, `KO 70-44, OP 113-100`)** vs `1v1 GalactusV2` (`stage3`), **`88.3%`** (`25-3-2`, `KO 234-91, OP 211-64`) vs `1v1 soup_19b_20b_50` (`stage2`), and **`59.4%` (`1v1` `1463.2 ± 87.4`) / `59.4%` (`2v2` `2307.6`) / `65.6%` (`3v3` `2194.8`)** vs OOD `Ripple`.
  - Recipe structure (`run4_pareto_g6_i2/merge_recipe.json`): `-u3` in `block0` (`-0.459`/`-0.398`), `+u3` + `18b/19b` in `block2` (`+0.654`/`+1.500`), `20b` in `actor_head` (`+1.315`).
  - Specialist Pareto spread (`300s`): `run3_pareto_g10_i10` **`96.9%` (`15-1-0`, `KO 167-70`)** `1v1 Chronos`; `run1_rank2_g5_i10` **`34.4%` (`4-3-9`)** `3v3 GalactusV2`, `91.7%` `2v2 H2H` vs `soup_19b_20b_50`, `90.6%` `1v1 Ripple`; `run3_rank1_g4_i4` **`100.0%` (`16-0-0`, `OP 166-31`)** `1v1 Ripple` and `100.0%` (`30-0-0`) `1v1` vs `soup_19b_20b_50`.
- **Canonical `1v1` Ledger Closeout (`ledger.sqlite` `seq=65`, `runs/gauntlet_8anchor_5b_ledger/run*_gauntlet_report.json`, `180s` 8-anchor + `30g` H2H):**
  - `run3_rank1_g4_i4`: **`2016.4 ± 59.8`** (`#1` Agudo, above `Chronos 1946.5 ± 34.0`) — `100%` (`16-0-0`, `KO 237-52`, `OP 0-56`, `0` slowR) vs `Chronos`, `90.6%` (`13-3-0`, `OP 71-28`) vs `Ripple`, `6.2%` vs `GalactusV2`, `50.0%` (`15-0-15`, `OP 105-111`) vs `soup_19b_20b_50`.
  - `run1_rank2_g5_i10`: **`1997.5 ± 59.7`** (`#2` Agudo, also above `Chronos`) — `100%` (`16-0-0`, `OP 79-18`) vs `Ripple`, `28.1%` (`3-3-10`, `OP 59-95`, `0` slowR) vs `GalactusV2`, `65.6%` (`9-3-4`) vs `Chronos`, `46.7%` (`12-4-14`, `OP 105-103`) vs `soup_19b_20b_50`.
  - `run3_pareto_g10_i10`: `1884.0 ± 59.9` (`90.6%` `Ripple`, `78.1%` `Chronos`, `21.9%` `GalactusV2`, `18.3%` vs `soup_19b_20b_50`). `run4_pareto_g6_i2`: `1809.4 ± 61.3` on `180s` (`66.7%` `19-2-9` `KO 145-79, OP 53-31` vs `soup_19b_20b_50`, `12.5%` `180s GalactusV2` vs `56.25%` at `300s`).

## 3. Rollout Profiling (`Tests A/B/C`) & Weight / Concept Geometry
- **Rollout Profiling (`gen5_20b_and_rollout_profiling_report.md`, `RTX 4090` + `32c EPYC 9474F`):** `ext_infer_launch` consumed **`518.8 ms` (`72.3%`)** of `collect_ms`; `ext=0.0` jumped **`+27.6%`** (`159.8k -> 203.8k` SPS); `2x` arenas (`696`) added `+12.9%` (`180.4k`); `pin_threads=true` `-3.0%`; Ping-Pong A/B `-12.9%` to `-22.7%` vs lockstep (`478.8k`).
- **Rotated PCA (`mode_opponent_rotation.json`, `53` RL ckpts):** `19B->20B` moved **`89.3%`** orthogonally outside `PC1-3` (`~91.7°` turn); `cos(2v2_Elo, 3v3_Elo)=+0.951` vs `cos(1v1_Elo, 2v2/3v3)=+0.283/+0.225`.
- **Concept Probes (`concept_probes.json`, `n=1,800`):** `actor_trunk.pool_norm` drops external physics vs `critic_trunk.pool_norm` (`ball_dist_to_own_goal` `R^2 = 0.125 vs 0.965`, `slow_roller_danger` AUROC `0.669 vs 0.944`), while keeping `ego_airborne` (`0.966 vs 0.884`).
- **`ExPO` & `gs_inoc_contrast` (`interp/outputs/`):** `jump_6b_050` beat `ctrl` `78.3%` (`1v1`) / `61.7%` (`2v2`) but cut `1v1 Ripple` `93.8% -> 50.0%`; `gs_inoc_contrast` (`+4.075 * e_2`) hit `50.0%` `1v1 Chronos` (`32g`, `42` slowR; `0.0%` at `alpha=2,6,8`) and `2260.2` `3v3` before `300M` burn-in (`87.5%` `1v1 Chronos`).

## 4. 3D Visualizer, RLBot v5, Nexto Kickoff Parity & Telemetry Tooling
- **3D WebGL Visualizer (`interp/viz_3d/`, `4/4` tests in `tests/test_viz_3d_export.py`):** 8-track `InstancedMesh` Z-depth model (`2x2` `pool_in`, `9x10` action grid, Free-Look `WASD`/`Space`/`Ctrl`, `1-Hop | Full Circuit` cascade) + live SSE streaming over `match_replay.npz` (`5,150` ticks, `2.31 MiB`, `soup_19b_20b_50 vs GalactusV2` `3-14`, zero browser caching). Exposed an **inference discontinuity seam across `ego.x = ±50 uu`** in `compute_x_mirror_mask` (`rl/models/entity_tx.py:32`, `X_MIRROR_CENTERLINE_NORM = 50.0 / 4096.0`).
- **RLBot v5 & Cleanup (`4783f73`, `scripts/run_rlbot_v5_match.py`, `9` tests in `test_rlbot_v5_runner.py`):** Fixed `cmd.exe /c` quoting and `--skip-replays` (`?noreplay`) default, diagnosed `MaxFilterBlurSampleCount=0` UE3 crash, ran live `2v2` (`soup_18b_19b_20b x2` beat `Nexto x2`, reported `10-5` in `567.39s` in session log), and removed BakkesMod + Steam RL (`+43.09 GB` -> `119.61 GB` free).
- **Nexto Kickoff Parity (`2a5df00`):** Added `--nexto-hardcoded-kickoffs` (`fast_batch.py` `ko0/ko1` cache key preserves `ledger.sqlite` `external_nexto = 1102`; `eval_uneven_handicap.py` & `eval_discord_role.py` default `True`; session spot-check reported `1v1` `8-0-0` `241-0` vs `1v2` `2-1-9` `20.8%`).
- **Dashboard, Cross-Device Channel, `gpu_mcp` & Parity Fixes (`7b5a41d..4a9de07`):**
  - Mobile iPhone 15 UI, `GZipMiddleware`, `9000 B` MCP inline budgets, `self@step`, `cp->run` provenance (`3455db7`), `500M` periodic hook (`582d1eb`), and `gpu_mcp` `.gitignore`/excludes (`1a0866f`).
  - `GalactusBot` deterministic `shuffle_slots=False` parity (`32a9930`: `rl/eval/bots.py`, `eval_multimode_external_gauntlet.py`, `eval_uneven_handicap.py`, resolving `0.766` kickoff logit drift; `25/25` tests per session log).
  - Cross-Device Board (`board_{list_topics,post_message,read_messages}`), `agdev_` device keys + `Channel` tab (`7e814a6`), and public `GET /SKILL.md` (`4a9de07`, `22/22` tests per session log); `interp/` (`83` files, zero `.pt`) committed (`9fe8a0a`).
