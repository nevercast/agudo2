# agudo2 State of Play

**Updated:** 2026-12-19 | **Stage Status:** **Tier 3 Stage 3.4 RL Complete (`2.0B` on `vast:66595207`) -> Ledger `seq=80` Sync & Post-3.4 Analysis**
**Cloud Spend:** **`$0.00/hr`** (`vast:66595207` `Ryzen 9 5950X + RTX 5080`, `$0.2833/hr`, `~$1.47` over `~5.17h` terminated cleanly: `list_pods == []`, `list_leases == []`).
**Architecture:** `EntityTx-v2` (`d_model=256, n_heads=4, n_layers=3, ffn_dim=768`, `discrete90`, `hl_gauss`, `equivariant_x_mirror=true`; `smooth_x_mirror_seam=false` for Stage 3.4 training throughput `9308a51`).

## Canonical `1v1` Ledger & Multimode Frontier (`seq=78` Canonical / `seq=80` Stage 3.4 Periodic + `stage34_validation.json`)
Stage 3.4 RL (`gen5-t3-stage34`, `2.0B` steps from `cand_rank3_g6_i0`, `8%` PFSP exploiters, `kickstart_end=0.02`, `0.00%` dormant) lifted `1v1` H2H vs `cand_rank3_g6_i0` to **`88.3%`** (`25-3-2`) & swept `1v1 Chronos` `100%` at `2.0B`, boosted `3v3 GalactusV2` to **`43.8%`** (`s34_1p5b`), and had `s34_1p0b` beat `cand_rank3` **`71.7%` `2v2` / `65.0%` `3v3`** (`eval_multimode_milestones.json`), while **`cand_rank1_g0_i11`** (`1977.4` `seq=80`) & Stage 3.4 CMA-ES (`s34_r3` `89.58%` `Ripple`, `s34_r1` `67.01%` all-ext) retain top `1v1` anchors:

| Candidate / Checkpoint | `1v1` Ledger (`seq=80`) | `1v1` Highlights (`16g` / `30g` H2H) | `2v2` (`16g` / `300s` BT) | `3v3` (`16g` / `300s` BT) | Key Mode / Specialist Edge |
|---|---:|---|---|---|---|
| **`s32_r1` (`cand_rank1_g0_i11`)** | **`1977.4 ± 58.9` (#1 Agudo)** | **`93.8%` Galactus (`15-0-1`)**, `96.9%` Ripple | `2444.8 ± 77.9` (`300s`) | `2165.7 ± 68.0` (`300s`) | **`81.2%` `300s` `1v1 Galactus`**, `37.5%` `3v3 Galactus`, `40.6%` `1v2 Nexto` |
| **`s34_r3` (`cand_rank3_g6_i0`)** | `1809.0 ± 92.6` (`seq=78`) | **`59.4%` Galactus**, **`100%` Ripple**, **`100%` vs `s32_r2`** | `78.1%` Chr, `90.6%` Rip, `18.8%` Gal | `71.9%` Chr, `78.1%` Rip, `28.1%` Gal | **`89.58%` held-out `Ripple`** (+OP GD 3/3 modes), `76.1%` vs `s32_r2`, `0` slowR |
| **`s34_r1` (`cand_rank1_g6_i8`)** | *unrated* | **`100%` Chronos/Ripple**, `28.1%` Galactus | `78.1%` Chr, `96.9%` Rip, **`31.2%` Gal** | `71.9%` Chr, `62.5%` Rip, `34.4%` Gal | **`67.01%` all-ext** (`57.29%` Gal+Chr), KO-skewed (`5.0%` `1v1` vs `s32_r2`), `0` slowR |
| **`gs_s33_2p0b_orth_a1p5`** | *unrated* | **`75.0%` Galactus (`OP 97-9`)**, **`100%` Ripple** | `87.5%` Chr, `60.0%` vs `s32_r2` | `75.0%` Chr, `78.1%` Rip | `1v1_gal` GS specialist (`61.7%` `1v1` vs `s33_2p0b`), `0` slowR |
| **`s34_500m`** (`Stage 3.4` `0.5B`) | `1840.2 ± 68.3` (`seq=78`) | **`40.6%` Galactus**, **`100%` Ripple**, `53.3%` vs `s34_r3` | **`2333.0 ± 64.5`** (`78.1%` Chr, `28.1%` Gal) | `2207.8 ± 67.0` (`84.4%` Chr, `37.5%` Gal) | Peak `2v2` BT & `1v1 Galactus` in `Stage 3.4` |
| **`s34_1p0b`** (`Stage 3.4` `1.0B`) | `1649.8 ± 59.9` (`seq=80`) | **`100%` Ripple**, `68.8%` Chronos, `41.7%` vs `s34_r3` | `2324.5 ± 64.4` (`78.1%` Rip, **`71.7%` vs `s34_r3`**) | `2198.7 ± 66.7` (`78.1%` Chr, **`65.0%` vs `s34_r3`**) | **`68.3%` `2v2+3v3` H2H vs `s34_r3`** (`OP 93-45`) |
| **`s34_1p5b`** (`Stage 3.4` `1.5B`) | `1662.9 ± 59.9` (`seq=80`) | `93.8%` Ripple, **`83.3%` vs `s34_r3`**, `0%` Chronos | `2273.4 ± 63.9` (`28.1%` Gal, `53.1%` Chr) | **`2264.2 ± 69.3`** (**`43.8%` Gal**, `84.4%` Chr) | **`43.8%` (`5-4-7`) `3v3 GalactusV2`**, `28.1%` `2v2 Galactus` |
| **`s34_2p0b`** (`Stage 3.4` `2.0B`) | `1724.1 ± 60.0` (`seq=80`) | **`100%` Chronos**, **`88.3%` (`25-3-2`) vs `s34_r3`**, `15.6%` Rip | `2316.0 ± 64.2` (`78.1%` Rip, `56.2%` Chr) | `2254.6 ± 68.8` (**`87.5%` Chr**, `81.2%` Rip) | **`88.3%` `1v1` vs `s34_r3`** (`KO 186-0`), **`87.5%` `3v3 Chronos`** (`0` slowR) |
| **`s33_2p0b`** (`Stage 3.3` `2.0B`) | `1737.0 ± 54.6` (`seq=80`) | `81.2%` Ripple, `59.4%` Chronos, `38.3%` vs `s32_r2` | **`2525.1 ± 114.9`** (`R`) | **`2299.6 ± 102.4`** (`R`) | **`84.4%` (`11-5-0`) `2v2 Ripple`**, `78.1%` `3v3 Ripple` (`0` slowR) |
| **`t3_s1_1p5b`** (`Stage 3.1` `1.5B`) | `1873.5 ± 43.6` (`seq=80`) | `96.7%` `soup50`, `78.1%` `Chronos`, `12.5%` `Galactus` | `2336.1 ± 74.7` (`300s`) | **`2370.1 ± 83.8`** (`300s`) | `96.9%` `300s` `1v1 Chronos`, `21.9%` `3v3 Galactus` |
| **`t3_s1_2p0b`** (`Stage 3.1` `2.0B`) | `1738.9 ± 41.7` (`seq=80`) | `90.6%` `Ripple`, `59.4%` `Chronos`, `58.3%` `soup50` | **`2712.1 ± 105.9`** (`300s`) | `2275.4 ± 77.7` (`300s`) | `66.7%` `3-mode` vs `soup50`, `93.8%` `2v2` `Chronos`/`Ripple` |

*Ledger note: `runs/gauntlet_8anchor_5b_ledger/ledger.sqlite` is at `seq=78` (`4,632,576 B`, `9,288` games, incl. `s34_500m` `1840.2` & `s34_r3` `1809.0`), while `runs/t3_stage34/periodic_ledger/ledger.sqlite` holds `seq=80` (`4,726,784 B`, `9,444` games: `GalactusV2 2117.2`, `Chronos 1801.3`; `s34_1p0b/1p5b/2p0b` rated in `seq=80` after `1.5B`/`2.0B` periodic swings).*

## Held-Out Discipline, Infra & Recent Landings (`origin/main` `025cfa0`)
- **`Ripple` strictly held-out evaluation only:** Excluded from all training Zoos, kickstart teachers, and CMA-ES fitness (`interp/merge_search/fitness.py`).
- **Recent Commits (`main`, `b5fe5d3..025cfa0`):** `b5fe5d3` (`configs/gen5_t3_stage34.yaml`: `cand_rank3_g6_i0` init, 4-mode kickstart, `8%` PFSP exploiters), `9308a51` (`smooth_x_mirror_seam=false` throughput fix after `iter 131` watchdog trip at `95.7k` -> `136.5–137.4k` steady SPS), `025cfa0` (PyTorch `2.16.0+cu132` TorchScript removal fix in `rl/eval/bots.py` + `rl/distill/fast_obs.py`, `14/14` tests).
- **Durable Storage:** `runs/t3_stage34/` (`31` files locally, `71` objs / `720.6 MB` R2, `G:\My Drive\agudo2\runs\t3_stage34\`) + `ledger.sqlite` (`seq=78` local / `seq=80` in `periodic_ledger/`) + RLBot archives mirrored.
