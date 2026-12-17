# agudo2 State of Play

**Updated:** 2026-12-17 | **Stage Status:** **Tier 3 Stage 3.2 Complete -> Ready for Next Phase / RLBot Exhibition**
**Cloud Spend:** **`$0.00/hr`** (`vast:66295323` deleted cleanly post-Stage-3.2 mirror; cumulative Vast spend across Stage 3.0b+3.1+3.2 = **`$2.9665`**).
**Architecture:** `EntityTx-v2` (`d_model=256, n_heads=4, n_layers=3, ffn_dim=768`, `discrete90`, `hl_gauss`, `equivariant_x_mirror=true`).

## Canonical `1v1` Ledger & Multimode Frontier (`ledger.sqlite` `seq=73`, `4,395,008 B`, `8,898` games, `77` cands)
Stage 3.2 `10block` CMA-ES (`runs/t3_cmaes_stage32/`, mixing `[t3_15b, t3_20b, t3_05b, run4_pareto_g6_i2, run3_rank1_g4_i4]`) broke the **`2000+` `1v1` ledger barrier** (`cand_rank2_g6_i6` **`2017.8`**, `cand_rank1_g0_i11` **`2002.5`**) and beat `180s`/`300s` `1v1 GalactusV2` decisively (**`93.8%` / `81.2%`** for `s32_r1`; **`59.4%` / `62.5%`** for `s32_r2`):

| Candidate / Checkpoint | `1v1` Ledger (`seq=73`) | `1v1` Highlights (`16g` / `30g` H2H) | `2v2` BT (`300s`) | `3v3` BT (`300s`) | Key Mode / Specialist Edge |
|---|---:|---|---:|---:|---|
| **`s32_r2` (`cand_rank2_g6_i6`)** | **`2017.8 ± 59.6` (`#1`)** | **`59.4%` Galactus**, **`93.8%` Chronos**, **`100%` Ripple**, **`85%` soup50** | `2396.9 ± 74.9` | `2130.2 ± 67.4` | **`2022.4` `300s` `1v1` BT** (`62.5%` Galactus), **`83.3%` `1v1` vs `1.5B`**, `40.6%` `1v2 Nexto` |
| **`s32_r1` (`cand_rank1_g0_i11`)** | **`2002.5 ± 59.0` (`#2`)** | **`93.8%` Galactus (`15-0-1`)**, `96.9%` Ripple, `68.8%` Chronos | `2444.8 ± 77.9` | `2165.7 ± 68.0` | **`81.2%` `300s` `1v1 Galactus`**, **`37.5%` `3v3 Galactus`**, **`80%` `3v3` vs `soup50`**, `40.6%` `1v2 Nexto` |
| **`s32_r3` (`cand_rank3_g6_i9`)** | *unrated (`seq=73`)* | `300s`: **`100%` Chronos**, **`100%` Ripple**, `40.6%` Galactus | `2374.3 ± 73.8` | `2174.7 ± 68.3` | **`98.3%` `300s` `1v1` vs `soup50`**, **`90.6%` `3v3 Chronos`**, `25.0%` `3v3 Galactus` |
| **`t3_s1_1p5b`** (`1.5B` kickstart) | `1902.1 ± 44.5` | `96.7%` `soup50`, `78.1%` `Chronos`, `12.5%` `Galactus` | `2336.1 ± 74.7` | **`2370.1 ± 83.8`** | `96.9%` `300s` `1v1 Chronos`, `21.9%` `3v3 Galactus`, `34.4%` `1v2 Nexto` |
| **`run3_rank1_g4_i4`** (`T2` merge) | `1842.9 ± 55.0` | `100%` `Chronos`, `90.6%` `Ripple`, `6.2%` `Galactus` | *unrated* | *unrated* | `50.0%` `1v1` vs `soup50`, `100%` `300s` `1v1 Ripple`, `3.1%` `1v2 Nexto` |
| **`run1_rank2_g5_i10`** (`T2` merge) | `1824.2 ± 54.7` | `100%` `Ripple`, `28.1%` `Galactus`, `65.6%` `Chronos` | *unrated* | *unrated* | `34.4%` `300s` `3v3 Galactus`, `91.7%` `2v2` vs `soup50`, `18.8%` `1v2 Nexto` |
| **`t3_s1_2p0b`** (`2.0B` kickstart) | `1768.8 ± 42.9` | `90.6%` `Ripple`, `59.4%` `Chronos`, `58.3%` `soup50` | **`2712.1 ± 105.9`** | `2275.4 ± 77.7` | `66.7%` `3-mode` vs `soup50` (`70%` `2v2`), `93.8%` `2v2` `Chronos`/`Ripple` |
| **`soup_19b_20b_75`** (`T2` ridge) | `1767.7 ± 55.4` | `62.5%` `Chronos`, `84.4%` `Ripple`, `6.2%` `Galactus` | `2369.0 ± 81.0`* | `2252.4 ± 91.0`* | `90.6%` `3v3 Chronos`, `78.1%` `2v2 Chronos` |
| **`t3_s1_0p5b`** (`0.5B` kickstart) | `1689.4 ± 54.5` | `100%` `Ripple`, `60.0%` `soup50`, `0%` `Chronos`/`Galactus` | `2437.7 ± 79.4` | `2345.5 ± 82.0` | `28.1%` `3v3 GalactusV2`, `84.4%` `3v3` `Chronos`/`Ripple` |
| **`soup_19b_20b_50`** (`T2` ref) | `1709.9 ± 35.4` | `37.5%` `Chronos`, `93.8%` `Ripple`, `78.3%` vs `19B` | `2429.0 ± 71.9` | `2245.6 ± 71.3` | Baseline H2H anchor (`s32_r2` `85.0%` `180s` / `95.0%` `300s` vs it) |
| **`pareto_g6_i2`** (`T2` `10block`) | `1645.4 ± 55.0` | `66.7%` vs `soup50`, `12.5%` `180s` `Galactus` | *unrated* | *unrated* | `56.25%` `300s` `1v1 GalactusV2`, `59-66%` `Ripple`, `6.2%` `1v2 Nexto` |
| **`gen5_18b`** (`T2` specialist) | *<top-20 (`seq=73`)* | *1656.7 (`seq=65`)*; `3.1%` `Galactus`, `18.8%` `Ripple` | `2482.7 ± 84.0` | `2196.1 ± 75.2` | `34.4%` `3v3 GalactusV2`, `56.2%` `1v3 London` |
| **`soup_18b_19b_20b`** (`T2` 3-way) | *<top-20 (`seq=73`)* | *1611.3 (`seq=61`)*; `100%` `Ripple` | `2472.9 ± 74.2` | **`2374.5 ± 79.9`** | `93.8%` `3v3 Chronos`, **`50.0%` `1v3 Nexto`**, `37.5%` `1v2 Nexto` |

*\*Notice `2v2`/`3v3` BT columns across `eval_t3_s1_multimode_300s.json` and `eval_s32_multimode_300s.json` come from separate 4-way/6-way sub-tournaments (`Ripple` anchored at `1v1=1398.7, 2v2=2243.1, 3v3=2085.0`). `seq=73` compressed `external_galactus` (`2244.5 -> 2117.6`) after `s32_r1`/`s32_r2` went `15-0-1`/`9-1-6` against it.*
- **External `1v1` Anchors (`seq=73`):** `GalactusV2` `2117.6 ± 40.2`, `Chronos` `1843.4 ± 29.3`, `Ripple` `1381.5 ± 23.6`, `Nexto` `1102.0 ± 0.0`, `London` `1083.3 ± 23.8`.

## Held-Out Discipline, Infra & Recent Landings (`origin/main` `1bfc1be`)
- **`Ripple` strictly held-out:** Excluded from all training Zoos, kickstart teachers, and merge-search fitness (`interp/merge_search/fitness.py`).
- **Recent Commits (`main`, `915d04a..1bfc1be`):** `915d04a` (CLI bundle task-catalog CMA-ES), `2f338ef` (`/api/v1/sync/stream` + ETag/304 + IndexedDB/TanStack worker), `e13fcf3` + `aa89be5` (BoardRichText CPU/block-progress fix + `no-store` SPA index), `1bfc1be` (headless OBS 720p30 recording + `ReplayCycleHUD` spectator bar hide, `12/12` tests).
- **Live RLBot v5 & Durable Storage:** Archived `50-1` All-Star (`agudo_20261217_152444_9800.replay`), **`7-3` `3v3` vs `ChronosV2.1`** (`soup_19b_20b_25` Orange, `agudo_20261217_180119_8400.replay` + `431.6 MB` OBS MP4 `agudo_orange_soup25_vs_chronos_3v3_5m_v1.mp4`), **`50-0` Nexto Nullifier** (`cand_rank1_g0_i11` Orange vs `Nexto`, `agudo_20261217_191409_c400.replay`), **`50-27` `1v1` vs `Ripple v1.1`** (`cand_rank2_g6_i6` Orange, `agudo_20261217_200943_e000.replay`), and **`6-3` `2v2` vs `Ripple v1.1`** (`t3_s1_2p0b` Orange ×2, `agudo_20261217_211228_8400.replay` + `398.5 MB` OBS MP4 `agudo_orange_t3_2p0b_vs_ripple_2v2_5m_v1.mp4`). Ledger (`4,395,008 B`, `ok`), `runs/t3_*`, and RLBot archives mirrored (Local + R2/Drive).
