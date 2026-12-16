# agudo2 State of Play

**Updated:** 2026-12-16 | **Cloud Spend:** **`$0.00/hr`** (`vast:66084201` terminated cleanly post-`20B` & evals).
**Architecture:** `EntityTx-v2` (`d_model=256, n_heads=4, n_layers=3, ffn_dim=768`, `discrete90`, `hl_gauss`, `equivariant_x_mirror=true`).

## Sprint Completion (`17.3B -> 20.0B`: `gen5-t2-sprint-17b3-to-20b`)
Completed `2,700,096,000` steps (`iter=23520`) on `vast:66084201` (`RTX 4090` + `32c EPYC 9474F Genoa`, `$0.4637/hr`, `~159.8k` steady SPS, `0.00` dormant, `~5h35m` per session report), saving milestones `gen5_18b` (`700.05M`), `gen5_19b` (`1.70B`), and `gen5_20b` (`2.70B`). Checkpoints diverged sharply by mode — **no single raw checkpoint dominates every mode**, while **weight soups** sit at the top of the `1v1` and `2v2`/`3v3` leaderboards (`ledger.sqlite` `seq=61`, `eval_soups_4cand_multimode_300s.json`, `eval_ridge_19b_20b_multimode_300s.json`):

| Candidate / Checkpoint | `1v1` Ledger (`seq=61`) | `1v1` Highlights (`16g`) | `2v2` BT (`300s`) | `3v3` BT (`300s`) | Key Mode / Handicap Edge |
|---|---:|---|---:|---:|---|
| **`soup_19b_20b_50`** (`0.5·19B+0.5·20B`) | **`1925.6 ± 61.8` (`#1`)** | `37.5%` Chronos, `93.8%` Ripple, `78.3%` vs `19B` | `2429.0 ± 71.9` | `2245.6 ± 71.3` | **`73.9%` H2H vs `19B`** (`1s 88.3%, 2s 81.7%`), `21.9%` `2v2 GalactusV2` |
| **`soup_19b_20b_75`** (`0.25·19B+0.75·20B`) | **`1903.7 ± 61.5` (`#2`)** | **`62.5%` Chronos**, `6.2%` Galactus, `84.4%` Ripple | `2369.0 ± 81.0`* | `2252.4 ± 91.0`* | `90.6%` `3v3 Chronos` (`78.1%` `2v2 Chronos`) |
| **`gen5_19b`** (`19.0B` raw peak) | `1771.7 ± 44.2` | **`100%` Ripple** (`OP 90-10`), `93.3%` vs `17.3B` | `2275.9 ± 74.8` | `2167.2 ± 74.2` | `63.9%` H2H vs `17.3B`, `84.4%` `3v3 Chronos` |
| **`soup_18b_19b_50`** (`0.5·18B+0.5·19B`) | `1818.5 ± 60.9` | **`12.5%` GalactusV2**, `100%` Ripple (`279-1`) | `2429.0 ± 71.9` | `2192.6 ± 69.1` | `84.4%` `2v2 Ripple`, `87.5%` `3v3 Ripple` |
| **`gen5_18b`** (`18.0B`) | `1679.6 ± 61.9` | `18.8%` Ripple, `3.1%` Galactus | **`2482.7 ± 84.0`** | `2196.1 ± 75.2` | **`34.4%` `3v3 GalactusV2`**, `56.2%` `1v3 London` |
| **`soup_18b_19b_20b`** (`1/3` each) | `1611.3 ± 62.7` | `100%` Ripple, `0%` Chronos/Galactus | `2472.9 ± 74.2` | **`2374.5 ± 79.9`** | **`93.8%` `3v3 Chronos`**, `28.1%` `3v3 Galactus`, **`50.0%` `1v3 Nexto`** |
| **`soup_19b_20b_25`** (`0.75·19B+0.25·20B`) | `1569.2 ± 63.6` | `62.5%` Ripple, `0%` Chronos/Galactus | `2439.1 ± 86.0`* | `2172.8 ± 84.6`* | **`100%` (`16-0-0`, `0` slowR) `3v3 Chronos`** |
| **`gen5_20b`** (`20.0B` end) | `1614.0 ± 61.9` | `21.9%` Chronos, `78.1%` Ripple | `2318.6 ± 86.3` | `2250.3 ± 93.5` | **`21.9%` `1v3 Nexto`** (`OP 33-67`), `84.4%` `2v2 Chronos` |
| **`t2_contrast_burnin_300m`** (`17.3B`) | `1673.5 ± 47.6` | **`87.5%` Chronos** (`KO 260-150`) | `2284.7 ± 84.9` | **`2412.8 ± 120.7`** | `31.2%` `2v2 GalactusV2`, `90.6%` `3v3 Ripple` |

*\*Note: `eval_ridge_19b_20b_multimode_300s.json` evaluated `soup_19b_20b_25/75` against `[ripple, chronos]` only (omitting `GalactusV2`).*
- **External `1v1` Anchors (`ledger.sqlite` `seq=61`):** `GalactusV2` `2392.8 ± 76.4`, `Chronos` `1988.5 ± 36.4`, `Ripple` `1395.6 ± 24.8`, `Nexto` `1102.0 ± 0.0`, `London` `1056.4 ± 24.5`. (Earlier `t2_27_inoc = 1874.9 ± 63.8`, `t2_27_ctrl = 1644.2 ± 53.5`.)

## Held-Out, Governance & Compute Economy Rules (`AGENTS.md`)
- **`Ripple` strictly held-out:** Never distill `Ripple` or include it in any Zoo or optimization fitness (`interp/merge_search/fitness.py` asserts zero `Ripple` keys/opponents).
- **Eval Standards:** `>= 16` side-swapped games/anchor (`--seed-pairs 8`), `>= 30` games/mode H2H, Kickoff vs Open-Play goals reported separately.
- **Rollout Economy & Host Gate:** Require high-IPC `>= 32 vCPU` Zen 4/5 hosts (`min_steady_sps >= 135000`; reject slow EPYC 7002/7K62 & Threadripper 5975WX `< 130k`). `Test A/B/C` profiling showed `ext=0.125` consumes **`518.8 ms` (`72.3%`)** of rollout time (`ext=0.0` `+27.6%` SPS), while `2x` arenas (`696`) adds `+12.9%` SPS (`180.4k`).

## Active Local & Committed Tooling (Zero Cloud Spend)
- **Tier-2 Pause Gate Reached (`20.0B`):** Cloud pods terminated (`$0.00/hr`) prior to Tier-3 decisions.
- **`500M` Periodic Gauntlet + H2H Hook (`582d1eb`):** Committed & pushed (`rl/eval/periodic_hook.py`, `rl/config.py`, `rl/ppo/runner.py` with `torch.cuda.empty_cache()`).
- **Manifold Merge Optimizer (`interp/merge_search/`, uncommitted):** Phase 1 CMA-ES + block-wise DARE-TIES harness implemented (`20/20` tests passing across `test_manifold_merge_search.py`, `test_devlog_extractor.py`, `test_interp_prototype.py`); **no search optimization runs executed yet**.
