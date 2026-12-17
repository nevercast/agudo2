# agudo2 State of Play

**Updated:** 2026-12-17 | **Stage Status:** **Tier 3 Stage 3.1 Complete -> Stage 3.2 Pre-Screen / Merge Prep**
**Cloud Spend:** `vast:66295323` (`RTX 4090` + 32c `AMD EPYC 9684X`, `$0.4711/hr`) held warm post-Stage-3.1 (`$2.097` Stage-3.1 train+eval spend) for pre-screen/merge prior to teardown.
**Architecture:** `EntityTx-v2` (`d_model=256, n_heads=4, n_layers=3, ffn_dim=768`, `discrete90`, `hl_gauss`, `equivariant_x_mirror=true`).

## Canonical `1v1` Ledger & Multimode Frontier (`ledger.sqlite` `seq=71`, `4,222,976 B`, `75` candidates)
Mode-matched Multi-Teacher Kickstart (`gen5-t3-kickstart-stage1-2b`) set a new `#1` all-time Agudo `1v1` record at **`1.5B`** (`1949.4 ± 46.8`, `96.7%` vs `soup_19b_20b_50`) and a new all-time **`2v2`** peak at **`2.0B`** (`2712.1 ± 105.9`, `93.8%` vs `Chronos` & `Ripple`):

| Candidate / Checkpoint | `1v1` Ledger (`seq=71`) | `1v1` Highlights (`16g` / `30g` H2H) | `2v2` BT (`300s`) | `3v3` BT (`300s`) | Key Mode / Specialist Edge |
|---|---:|---|---:|---:|---|
| **`t3_s1_1p5b`** (`1.5B` kickstart) | **`1949.4 ± 46.8` (`#1`)** | **`96.7%`** (`28-2-0`) `soup50`, `78.1%` `Chronos`, `12.5%` `Galactus` | `2336.1 ± 74.7` | **`2370.1 ± 83.8`** | **`96.9%` `300s` `1v1 Chronos`**, **`21.9%` `3v3 Galactus`**, `1v2 Nexto 34.4%` |
| **`run3_rank1_g4_i4`** (`10block`) | `1885.3 ± 57.3` | **`100%` Chronos** (`KO 237-52`), `90.6%` `Ripple` | *unrated* | *unrated* | `50.0%` `1v1` H2H vs `soup50`; `100%` `1v1 Ripple` (`300s`) |
| **`run1_rank2_g5_i10`** (`5group`) | `1865.1 ± 56.9` | `100%` `Ripple`, **`28.1%` Galactus**, `65.6%` `Chronos` | *unrated* | *unrated* | **`34.4%` `3v3 GalactusV2`** (`300s`), `91.7%` `2v2` vs `soup50` |
| **`soup_19b_20b_75`** (`T2` ridge) | `1809.3 ± 57.2` | `62.5%` `Chronos`, `84.4%` `Ripple`, `6.2%` `Galactus` | `2369.0 ± 81.0`* | `2252.4 ± 91.0`* | `90.6%` `3v3 Chronos`, `78.1%` `2v2 Chronos` |
| **`t3_s1_2p0b`** (`2.0B` kickstart) | `1805.4 ± 44.7` | **`90.6%` `Ripple`** (`100%` `300s`), `59.4%` `Chronos`, `58.3%` `soup50` | **`2712.1 ± 105.9`** | `2275.4 ± 77.7` | **`66.7%` `3-mode` H2H vs `soup50`** (`70%` `2v2`), `93.8%` `2v2` `Chronos`/`Ripple` |
| **`t3_s1_0p5b`** (`0.5B` kickstart) | `1723.0 ± 56.1` | `100%` `Ripple`, `60.0%` `soup50`, `0%` `Chronos`/`Galactus` | `2437.7 ± 79.4` | `2345.5 ± 82.0` | **`28.1%` `3v3 GalactusV2`**, `84.4%` `3v3` `Chronos`/`Ripple` |
| **`soup_19b_20b_50`** (`T2` ref) | `1736.8 ± 37.3` | `37.5%` `Chronos`, `93.8%` `Ripple`, `78.3%` vs `19B` | `2429.0 ± 71.9` | `2245.6 ± 71.3` | Baseline H2H anchor (`1.5B` `96.7%` / `2.0B` `58.3%` vs it) |
| **`pareto_g6_i2`** (`10block` `FP32`) | `1677.2 ± 56.5` | `66.7%` vs `soup50`, `12.5%` `180s` `Galactus` | *unrated* | *unrated* | **`56.25%` (`9-0-7`) `300s` `1v1 GalactusV2`**, `59-66%` `Ripple` |
| **`gen5_19b`** (`Stage 3.1` init) | `1679.6 ± 39.5` | `100%` `Ripple` (`OP 90-10`), `93.3%` vs `17.3B` | `2275.9 ± 74.8` | `2167.2 ± 74.2` | Starting trunk (`1.5B` gained **`+269.8`** `1v1` Elo) |
| **`gen5_18b`** (`T2` specialist) | *<top-16 (`seq=71`)* | *1656.7 (`seq=65`)*; `3.1%` `Galactus`, `18.8%` `Ripple` | `2482.7 ± 84.0` | `2196.1 ± 75.2` | **`34.4%` `3v3 GalactusV2`**, `56.2%` `1v3 London` |
| **`soup_18b_19b_20b`** (`T2` 3-way) | *<top-16 (`seq=71`)* | *1611.3 (`seq=61`)*; `100%` `Ripple` | `2472.9 ± 74.2` | `2374.5 ± 79.9` | **`93.8%` `3v3 Chronos`**, **`50.0%` `1v3 Nexto`** |

*\*`eval_ridge_19b_20b_multimode_300s.json` tested `soup_19b_20b_25/75` vs `[ripple, chronos]` only. Note `seq=71` joint BT recalibrated earlier ratings vs `seq=65` after `t3_s1_1p5b` swept `soup50` `28-2-0` and `Chronos` `12-1-3`.*
- **External `1v1` Anchors (`seq=71`):** `GalactusV2` `2244.5 ± 48.5`, `Chronos` `1877.0 ± 30.5`, `Ripple` `1397.2 ± 24.1`, `Nexto` `1102.0 ± 0.0`, `London` `1064.1 ± 24.1`.

## Held-Out Discipline, Infra & Recent Landings (`origin/main` `012ede3`)
- **`Ripple` strictly held-out:** Excluded from all training Zoos, kickstart teachers, and merge-search fitness (`interp/merge_search/fitness.py`).
- **Recent Commits (`main`, `22bb8e1..012ede3`):**
  - `99858be` + `38e844a`: Mode-matched Multi-Teacher Kickstart forward-KL hook (`rl/ppo/{learner,runner}.py`) + Stage 3.0/3.1 configs (`min_steady_sps=150000`).
  - `c02207e` + `22bb8e1` + `b2c4232` + `3cee9d1` + `012ede3`: Board SSE `/api/v1/board/stream`, standalone `tools/board_bridge/` sidecar (`agdev_` auth, 5-layer echo/authority guardrails), `#*` unified feed, Markdown rich text + wake/tag badges.
  - `f3bdc23` + `cd7bd63` + `7d61944`: Standalone `rlbot_bots/nexto_v5/`, custom Fennec Huntress `loadout.toml`, Windows tempdir lock / early RL crash hardening, `MaxScoreMutator` up to 151 goals.
- **Durable Storage:** Canonical `ledger.sqlite` (`4,222,976 B`) and `runs/t3_kickstart_stage1/` (`41` files, `558.86 MB`) triple-mirrored across Local, R2, and Google Drive.
