# agudo2 State of Play

**Updated:** 2026-12-16 | **Architecture:** `EntityTx-v2` (`d_model=256, n_heads=4, n_layers=3, ffn_dim=768`, `discrete90`, `hl_gauss`, `equivariant_x_mirror=true`).

## Promoted Frontier Trunk (`17.3B`: `t2_contrast_burnin_300m`)
Branched from `gs_inoc_contrast` (`t2_27_ctrl + 4.075 * e_2`, actor-only) + `300M` PPO burn-in (`configs/gen5_t2_contrast_burnin_300m.yaml`; `critic_warmup_steps=6M`, `actor_lr_warmup_steps=10M`). **Verified on disk (`ledger.sqlite` `seq=52`, `gauntlet_frontier_t2_contrast_burnin_300m.json`, `contrast_300m_multimode_ext_23v_300s.json`, `contrast_300m_h2h_vs_t2_27_inoc_90g.json`):**
- **`1v1` Ledger Elo:** **`2161.7 ± 74.9`** (surpasses `external_chronos` `2086.7 ± 46.6`):
  - vs `Chronos`: **`87.5% ± 8.5%`** (`14-0-2`, `260-150`, `KO 260-150`, `OP 0-0`, `39` slowR).
  - vs `GalactusV2`: `6.2% ± 4.3%` (`0-2-14`, `39-102`, `KO 22-35`, `OP 17-67`, `22` slowR).
  - vs `Ripple`: `81.2% ± 9.0%` (`12-2-2`, `82-53`, `KO 17-0`, `OP 65-53`, `14` slowR).
  - vs `t2_27_ctrl` (`30g` ledger): **`81.7% ± 7.0%`** (`24-1-5`, `143-71`, `KO 110-40`, `OP 33-31`, `0` slowR).
- **`2v2` (`300s`, `16g`/anchor):** **`2284.7 ± 84.9`** BT Elo — **`71.9% ± 11.2%`** vs `Chronos` (`11-1-4`, `KO 17-9`, `OP 61-43`, `5` slowR), **`31.2% ± 11.6%`** vs `GalactusV2` (`4-2-10`, `KO 14-19`, `OP 57-90`, `9` slowR), `56.2% ± 12.4%` vs `Ripple` (`8-2-6`, `KO 1-6`, `OP 58-57`, `5` slowR).
- **`3v3` (`300s`, `16g`/anchor):** **`2412.8 ± 120.7`** BT Elo (Tier-2 peak) — `68.8% ± 11.6%` vs `Chronos` (`10-2-4`, `KO 11-1`, `OP 59-36`, `3` slowR), `6.2% ± 6.0%` vs `GalactusV2` (`0-2-14`, `KO 1-8`, `OP 18-63`, `4` slowR), **`90.6% ± 7.3%`** vs `Ripple` (`14-1-1`, `KO 71-1`, `OP 41-29`, `1` slowR).
- **Direct `90g` H2H (`30g`/mode, `300s`/`180s`):**
  - vs `t2_27_ctrl` (`mean 59.4%`): `1v1` **`83.3% ± 6.8%`** (`23-4-3`, `KO 97-0`, `OP 52-61`), `2v2` `38.3% ± 8.9%` (`8-7-15`, `KO 6-0`, `OP 54-65`), `3v3` `56.7% ± 9.0%` (`14-6-10`, `OP 31-19`).
  - vs `t2_27_inoc` (`mean 52.2%`): `1v1` `58.3% ± 9.0%` (`16-3-11`, `OP 117-102`), `2v2` `35.0% ± 8.7%` (`9-3-18`, `OP 39-59`), `3v3` `63.3% ± 8.8%` (`13-12-5`, `OP 31-19`).
- **Remaining Gap:** `2v2` H2H regressed vs both `t2_27_ctrl` (`38.3%`) and `t2_27_inoc` (`35.0%`), and `1v1` vs `Chronos` still conceded `39` slow rollers (`OP 0-0`, `KO 260-150`).

## Prior `17.0B` Trunks & Tier-2 Mode Peaks (`300s` Gauntlets)
- **`t2_27_ctrl` (`17.0B` promoted):** `1v1` ledger `1882.5 ± 65.4` (`seq=52`; `1895.5 ± 72.1` at `seq=51`), `2v2` `2297.7 ± 73.4`, `3v3` `2094.2 ± 71.2`. Won `90g` H2H vs `t2_27_inoc` (`60.0%` mean: `1v1 88.3%`, `2v2 43.3%`, `3v3 48.3%`).
- **`t2_27_inoc` (`17.0B` Zoo `@1,2,3`):** `1v1` ledger `1989.6 ± 70.2` (`seq=52`; `2011.6 ± 72.2` at `seq=51`), `2v2` `2220.5 ± 73.1`, `3v3` `2052.7 ± 71.4`.
- **Earlier Tier-2 Peaks:** `t2_25_inoc` `2v2` `2353.1 ± 76.6` (`eval_25_external_300s.json`); `t2_26_inoc` `3v3` `2328.7 ± 88.0` (`eval_26_external_300s.json`).
- **External Anchors (`ledger.sqlite` `seq=52`):** `GalactusV2` `2557.7 ± 110.9` (`1v1`), `Chronos` `2086.7 ± 46.6`, `Ripple` `1392.4 ± 25.3`, `Nexto` `1102.0 ± 0.0`, `London` `1059.4 ± 24.6`.

## Held-Out & Governance Rules (`AGENTS.md`)
- **`Ripple` strictly held-out:** Never distill `Ripple` into warmstarts or place it in any training Zoo (`configs/gen5_t2_*.yaml` enforce zero `Ripple` contact).
- **Eval Standards:** `>= 16` side-swapped games/anchor (`--seed-pairs 8`), `>= 30` games/mode for H2H, Kickoff vs Open-Play goals reported separately.

## Active Sprint & Hardware / Compute Economy
- **Next Scheduled Run (`17.3B -> 20.0B`):** `configs/gen5_t2_sprint_17b3_to_20b.yaml` (`2.7B` steps, milestones at `18B`/`19B`/`20B`, `8.05%` asymmetric `1v2`/`1v3`/`2v3` vs `London+` Zoo). **Local status:** config exists on disk; **no `t2_sprint_17b3_to_20b` checkpoints or evals exist locally yet.**
- **Pause Gate:** Strictly terminate all cloud pods (`list_pods == []`, `$0.00/hr`) after `20B` evals before starting any Tier-3 work.
- **CPU-Bound PPO Economy:** `SimGroup` CPU collection caps steady throughput at `~150k-155k` SPS with async actor+critic overlap. High-IPC Zen 4/5 `RTX 5080` (`>= 32 vCPU`, `$0.322/hr`, `~151-155k SPS`, `~472k SPS/$`, `~$0.59/1B`) beats `RTX 4090` (`$0.4637/hr`, `~153k SPS`, `~330k SPS/$`, `~$0.84/1B`) by `~42%` in `Elo/$`. Enforce `min_steady_sps >= 135000`; reject slow EPYC 7002/7K62 hosts (`100-115k SPS`) within 2 min.
