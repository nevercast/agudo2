# agudo2 State of Play

**Updated:** 2026-12-18 | **Stage Status:** **Tier 3 Stage 3.3 Complete (`2.0B`) -> Stage 3.4 / Wayfinder Steering Prep**
**Cloud Spend:** **`$0.00/hr`** (`vast:66393533` `RTX 5080` terminated cleanly post-Stage-3.3 R2/Drive mirror; `list_pods == []`).
**Architecture:** `EntityTx-v2` (`d_model=256, n_heads=4, n_layers=3, ffn_dim=768`, `discrete90`, `hl_gauss`, `equivariant_x_mirror=true`).

## Canonical `1v1` Ledger & Multimode Frontier (`ledger.sqlite` `seq=77`, `4,587,520 B`, `9,210` games)
Stage 3.3 (`gen5-t3-stage33-2b`, `SpatialPhysicsAuxHead` `R^2 0.12 -> 0.891`, `kickstart_end=0.02`) lifted `actor_trunk.pool_norm` spatial encoding (`ball_dist_to_own_goal R^2 0.131 -> 0.375`), swept `2v2`/`3v3` H2H vs `cand_rank2_g6_i6`, and reached new `2v2`/`3v3` `Ripple` peaks (`2525.1` / `2299.6` at `2.0B`), while `cand_rank1_g0_i11` (`1984.8` `seq=77` / `2002.5` `seq=73`) & `cand_rank2_g6_i6` (`1806.8` `seq=77` / `2017.8` `seq=73`) still top `1v1`:

| Candidate / Checkpoint | `1v1` Ledger (`seq=77`) | `1v1` Highlights (`16g` / `30g` H2H) | `2v2` BT (`300s`) | `3v3` BT (`300s`) | Key Mode / Specialist Edge |
|---|---:|---|---:|---:|---|
| **`s32_r1` (`cand_rank1_g0_i11`)** | **`1984.8 ± 58.8` (#1 Agudo)** | **`93.8%` Galactus (`15-0-1`)**, `96.9%` Ripple | `2444.8 ± 77.9` | `2165.7 ± 68.0` | **`81.2%` `300s` `1v1 Galactus`**, **`37.5%` `3v3 Galactus`**, `40.6%` `1v2 Nexto` |
| **`s32_r2` (`cand_rank2_g6_i6`)** | `1806.8 ± 41.3` (*`2017.8` `seq=73`*) | **`59.4%` Galactus**, **`93.8%` Chronos**, **`100%` Ripple** | `2402.0 ± 94.9` (`R`) | `2106.3 ± 86.1` (`R`) | **`2022.4` `300s` `1v1` BT** (`62.5%` Galactus), `40.6%` `1v2 Nexto` |
| **`s33_2p0b`** (`Stage 3.3` `2.0B`) | `1746.7 ± 55.0` | `81.2%` Ripple, `59.4%` Chronos, `38.3%` vs `s32_r2` | **`2525.1 ± 114.9`** (`R`) | **`2299.6 ± 102.4`** (`R`) | **`84.4%` (`11-5-0`) `2v2 Ripple`**, **`78.1%` `3v3 Ripple`** (`0` slowR, `2.7%` dblC), **`34.4%` `3v3 Galactus`** |
| **`s33_1p0b`** (`Stage 3.3` `1.0B`) | `1764.8 ± 54.8` | **`100%` Ripple**, `58.3%` vs `s32_r2` | `2489.5 ± 107.8` (`R`) | `2194.8 ± 90.2` (`R`) | **`61.7%` `2v2` & `83.3%` `3v3` (`64-17`) vs `s32_r2`**, **`18.8%` `2v2 Galactus`**, **`93.8%` `3v3 Chronos`** |
| **`s33_1p5b`** (`Stage 3.3` `1.5B`) | `1794.5 ± 54.6` | **`85.0%` (`24-3-3`) vs `s32_r2`**, `28.1%` Ripple | *unrated* | *unrated* | `53.1%` `1v1 Chronos`, `3.1%` `1v1 Galactus` (RPS dip on `Ripple`) |
| **`s32_r3` (`cand_rank3_g6_i9`)** | *unrated* | `300s`: **`100%` Chronos/Ripple**, `40.6%` Galactus | `2374.3 ± 73.8` | `2174.7 ± 68.3` | **`98.3%` `300s` `1v1` vs `soup50`**, `90.6%` `3v3 Chronos` |
| **`t3_s1_1p5b`** (`Stage 3.1` `1.5B`) | `1882.3 ± 43.9` | `96.7%` `soup50`, `78.1%` `Chronos`, `12.5%` `Galactus` | `2336.1 ± 74.7` | **`2370.1 ± 83.8`** | `96.9%` `300s` `1v1 Chronos`, `21.9%` `3v3 Galactus` |
| **`t3_s1_2p0b`** (`Stage 3.1` `2.0B`) | `1748.1 ± 42.2` | `90.6%` `Ripple`, `59.4%` `Chronos`, `58.3%` `soup50` | **`2712.1 ± 105.9`** | `2275.4 ± 77.7` | `66.7%` `3-mode` vs `soup50` (`70%` `2v2`), `93.8%` `2v2` `Chronos`/`Ripple` |
| **`soup_18b_19b_20b`** (`T2` 3-way) | *<top-20 (`seq=77`)* | *1611.3 (`seq=61`)*; `100%` `Ripple` | `2472.9 ± 74.2` | **`2374.5 ± 79.9`** | `93.8%` `3v3 Chronos`, **`50.0%` `1v3 Nexto`**, `37.5%` `1v2 Nexto` |

*\*Sub-tournament note: `(R)` marks `eval_s33_ripple_2v2_3v3.json` `300s` 4-way BT (`cand_r2` vs `s33_1p0b` vs `s33_2p0b` vs `Ripple`, anchored `2243.1`/`2085.0`). Canonical `runs/gauntlet_8anchor_5b_ledger/ledger.sqlite` is reconciled at `seq=77` (`4,587,520 B`, `9,210` games, `ok`: `GalactusV2 2112.5`, `Chronos 1822.3`; `cand_rank2_g6_i6` shifted `2017.8 -> 1806.8` after Stage 3.3 periodic H2Hs went `58.3%`/`85.0%` against it).*

## Held-Out Discipline, Infra & Recent Landings (`origin/main` `d22e7ed`)
- **`Ripple` strictly held-out:** Excluded from all training Zoos, kickstart teachers, and merge-search fitness (`interp/merge_search/fitness.py`).
- **Recent Commits (`main`, `402928c..d22e7ed`):** `402928c` + `17cf068` + `f326fcb` (Stage 3.3 `SpatialPhysicsAuxHead` + asymmetric critic-surprise miner + `ko_beat` zones), `b7a0adb` (Ballchasing telemetry in `BehavioralTracker`), `8c44d35` (real entropy emit + `actor_frozen` warmup alert guard), `31e655d` (Counterfactual ExIt Wayfinder + block-soup steering), `d22e7ed` (Curriculum v2 + `6x500ms` cross-pitch passing reverse-curriculum miner).
- **Live RLBot v5 & Durable Storage:** All 5 `2026-12-17` RLBot archives (`50-1` Saltie, `7-3` `3v3 ChronosV2.1` + MP4, `50-0` Nexto, `50-27` `1v1 Ripple v1.1`, `6-3` `2v2 Ripple v1.1` + MP4), canonical `ledger.sqlite` (`seq=77`, `4,587,520 B`), `drill_passing_{2v2,3v3}.bin`, and Stage 3.3 (`27/27` R2 objects) triple-mirrored across Local, R2, and Drive.
