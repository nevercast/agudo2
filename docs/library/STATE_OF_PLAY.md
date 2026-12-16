# agudo2 State of Play

**Updated:** 2026-12-16 | **Stage Status:** **Tier 2 Ready for Closeout** | **Cloud Spend:** **`$0.00/hr`** (all pods terminated; merge campaign spent `$2.4074` of `$5.00` cap).
**Architecture:** `EntityTx-v2` (`d_model=256, n_heads=4, n_layers=3, ffn_dim=768`, `discrete90`, `hl_gauss`, `equivariant_x_mirror=true`).

## Canonical `1v1` Ledger & Multimode Frontier (`ledger.sqlite` `seq=65`, `3,878,912 B`)
Both top Manifold Merge finalists now outrank `external_chronos` (`1946.5 ± 34.0`) and `soup_19b_20b_50` (`1940.3 ± 46.9`) in the canonical `1v1` ledger (`180s` 8-anchor + `30g` H2H):

| Candidate / Checkpoint | `1v1` Ledger (`seq=65`) | `1v1` 8-Anchor Highlights (`16g`) | `2v2` BT (`300s`) | `3v3` BT (`300s`) | Key Mode / Specialist Edge |
|---|---:|---|---:|---:|---|
| **`run3_rank1_g4_i4`** (`10block` merge) | **`2016.4 ± 59.8` (`#1`)** | **`100%` Chronos** (`KO 237-52`), **`90.6%` Ripple** | *unrated* | *unrated* | `50.0%` `1v1` H2H vs `soup_19b_20b_50`; `100%` `1v1 Ripple` (`300s`) |
| **`run1_rank2_g5_i10`** (`5group` merge) | **`1997.5 ± 59.7` (`#2`)** | **`100%` Ripple**, **`28.1%` Galactus**, `65.6%` Chronos | *unrated* | *unrated* | **`34.4%` `3v3 GalactusV2`** (`300s`), `91.7%` `2v2` vs `soup50` |
| **`soup_19b_20b_50`** (`0.5·19B+0.5·20B`) | `1940.3 ± 46.9` | `37.5%` Chronos, `93.8%` Ripple, `78.3%` vs `19B` | `2429.0 ± 71.9` | `2245.6 ± 71.3` | `73.9%` H2H vs `19B`, `21.9%` `2v2 GalactusV2` |
| **`run3_pareto_g10_i10`** (`10block` merge) | `1884.0 ± 59.9` | `78.1%` Chronos, `90.6%` Ripple, `21.9%` Galactus | *unrated* | *unrated* | **`96.9%` `1v1 Chronos`** (`300s`), `65.6%` `2v2 Chronos` |
| **`soup_19b_20b_75`** (`0.25·19B+0.75·20B`) | `1871.8 ± 59.2` | `62.5%` Chronos, `6.2%` Galactus, `84.4%` Ripple | `2369.0 ± 81.0`* | `2252.4 ± 91.0`* | `90.6%` `3v3 Chronos`, `78.1%` `2v2 Chronos` |
| **`run4_pareto_g6_i2`** (`10block` `FP32`) | `1809.4 ± 61.3` | **`66.7%` vs `soup_19b_20b_50`**, `12.5%` `180s` Galactus | *unrated* | *unrated* | **`56.25%` (`9-0-7`) `300s` `1v1 GalactusV2`**, `59–66%` `Ripple` |
| **`soup_18b_19b_50`** (`0.5·18B+0.5·19B`) | `1790.7 ± 58.8` | `12.5%` GalactusV2, `100%` Ripple (`279-1`) | `2429.0 ± 71.9` | `2192.6 ± 69.1` | `84.4%` `2v2 Ripple`, `87.5%` `3v3 Ripple` |
| **`gen5_19b`** (`19.0B` raw peak) | `1751.0 ± 42.3` | `100%` Ripple (`OP 90-10`), `93.3%` vs `17.3B` | `2275.9 ± 74.8` | `2167.2 ± 74.2` | `63.9%` H2H vs `17.3B`, `84.4%` `3v3 Chronos` |
| **`gen5_18b`** (`18.0B`) | `1656.7 ± 60.1` | `18.8%` Ripple, `3.1%` Galactus | **`2482.7 ± 84.0`** | `2196.1 ± 75.2` | **`34.4%` `3v3 GalactusV2`**, `56.2%` `1v3 London` |
| **`soup_18b_19b_20b`** (`1/3` each) | *1611.3 (`seq=61`)* | `100%` Ripple, `0%` Chronos/Galactus | `2472.9 ± 74.2` | **`2374.5 ± 79.9`** | **`93.8%` `3v3 Chronos`**, `28.1%` `3v3 Galactus`, **`50.0%` `1v3 Nexto`** |
| **`gen5_20b`** (`20.0B` end) | *1614.0 (`seq=61`)* | `21.9%` Chronos, `78.1%` Ripple | `2318.6 ± 86.3` | `2250.3 ± 93.5` | **`21.9%` `1v3 Nexto`** (`OP 33-67`), `84.4%` `2v2 Chronos` |
| **`t2_contrast_burnin_300m`** (`17.3B`) | `1651.5 ± 46.3` | `87.5%` Chronos (`KO 260-150`) | `2284.7 ± 84.9` | **`2412.8 ± 120.7`** | `31.2%` `2v2 GalactusV2`, `90.6%` `3v3 Ripple` |

*\*`eval_ridge_19b_20b_multimode_300s.json` tested `soup_19b_20b_25/75` vs `[ripple, chronos]` only. `soup_18b_19b_20b`/`gen5_20b` ranked outside top-20 in `seq=65` (check `seq=61` values italicized).*
- **External `1v1` Anchors (`seq=65`):** `GalactusV2` `2295.3 ± 55.1`, `Chronos` `1946.5 ± 34.0`. (Earlier `seq=61`: `Ripple 1395.6`, `Nexto 1102.0`, `London 1056.4`.)

## Held-Out, Closeout Commits & Tooling (`origin/main` `4a9de07`)
- **`Ripple` strictly held-out:** Excluded from all training Zoos and merge-search fitness (`interp/merge_search/fitness.py`).
- **Closeout Landed on `origin/main` (`32a9930..4a9de07`):**
  - `32a9930` (`GalactusBot` deterministic `shuffle_slots=False` parity), `1a0866f` (`gpu_mcp` `.gitignore`/excludes + `sync_volume_s3.py`), `9fe8a0a` (`83` `interp/`/`viz_3d/`/`merge_search/` files + `gen5_t2_contrast_burnin_300m.yaml`, zero `.pt` binaries), `7e814a6` + `4a9de07` (Cross-Device Board, `agdev_` device keys, `Channel` tab, public `GET /SKILL.md`).
- **Durable Storage:** Canonical `ledger.sqlite` (`3,878,912 B`), 4 `run*_gauntlet_report.json` files, and merge bundles/evals triple-mirrored (Local + R2 + Google Drive) and pushed live (`--push-telemetry`).
