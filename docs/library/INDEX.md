# agudo2 Living Documentation Index

**Workspace:** `c:/Users/jneve/Desktop/Projects/agudo2` | **Library Policy:** Strictly 4 living docs in `docs/library/`.

## Living Library (`docs/library/`)
- [INDEX.md](INDEX.md) — Workspace sitemap, canonical ledgers, configs, and scripts (`<= 100` lines).
- [STATE_OF_PLAY.md](STATE_OF_PLAY.md) — Active trunks, mode Elos (`1v1`/`2v2`/`3v3`), sprint status, compute economy (`<= 150` lines).
- [VALIDATED_FINDINGS.md](VALIDATED_FINDINGS.md) — Verified RL, eval, and `interp/` metrics with sample sizes and splits (`<= 220` lines).
- [BACKLOG.md](BACKLOG.md) — Active next steps, theoretical Tier-3 ideas (untested), and rejected dead-ends (`<= 150` lines).
- **Daily Journals (`docs/devlog/YYYY-MM-DD.md`):** Chronological historical records (`gen5-devlog` skill) — read for "what & why on that date", **never** treat as current frontier state.

## Core Codebase (`rl/`, `sim_core/`, `interp/`)
- `rl/models/`: `entity_tx.py` (`EntityTx-v2`, `d_model=256, n_heads=4, n_layers=3, ffn_dim=768`), `heads.py`, `micro_attn.py`, `diagnostics.py`.
- `rl/ppo/`: `runner.py`, `learner.py`, `gae.py`, `buffer.py`, `exit_buffer.py`, `exit_phase.py`.
- `rl/zoo/`: `pool.py`, `router.py`, `bundle.py`, `exploiter.py`, `external_runner.py`.
- `rl/eval/`: `runner.py`, `ledger.py`, `fast_batch.py`, `behavioral_metrics.py`, `bots.py`, `ripple.py`, `actor_state.py`, `domain.py`.
- `rl/curriculum/`: `sfl.py`, `dataset.py`, `extractor.py`, `miner.py`, `value_model.py`.
- `rl/distill/`: `dagger_runner.py`, `kl_polish.py`, `losses.py`, `teachers.py`, `search_frontend.py`, `search_labeler.py`, `convert_to_zoo.py`, `fast_obs.py`.
- `sim_core/`: C++ RocketSim bindings (`src/*.cpp`, `CMakeLists.txt`, `_sim_core.cp312-win_amd64.pyd`) and Rust `v3/` (`_sim_core_v3.pyd`).
- `interp/`: `checkpoints.py`, `manifold.py`, `conflict.py`, `traits.py`, `probes.py`, `extrapolate.py`, `gram_schmidt.py`, `verify_gs_inoc.py`, `run_initial_analysis.py`, `plots.py`, `README.md`.
- `tests/`: 51 test files (`test_exp25_configs.py`, `test_exp26_configs.py`, `test_exp27_configs.py`, `test_gauntlet.py`, `test_interp_prototype.py`, etc.).

## Key Scripts (`scripts/`)
- Training & Infra: `train.py`, `run_tier2_arm.py`, `run_tier2_exploiter_arm.py`, `build_sim_core.py`, `sync_volume_s3.py`, `s3_mirror_daemon.py`.
- Evaluation: `eval_gauntlet_8anchor.py`, `eval_multimode_external_gauntlet.py`, `h2h_eval.py`, `eval_uneven_handicap.py`, `eval_worker.py`, `play_match.py`, `run_rlbot_v5_match.py`.
- Data & Mining: `ingest_kaggle_replays.py`, `mine_curriculum.py`, `mine_tactical_buckets.py`, `mine_behavioral_ssl_buckets.py`, `build_sfl_drill_buckets.py`, `fix_snapshot_angvel.py`.

## Active Configs (`configs/`)
- Promoted `17.0B` (`Exp 2.7`): `configs/gen5_t2_27_ctrl_16b_to_17b.yaml`, `configs/gen5_t2_27_inoc_16b_to_17b.yaml`.
- Contrast Burn-In (`17.3B`): `configs/gen5_t2_contrast_burnin_300m.yaml`.
- Next Sprint (`17.3B -> 20.0B`): `configs/gen5_t2_sprint_17b3_to_20b.yaml`.
- Uneven Support Check: `configs/gen5_t2_uneven_burnin_50m.yaml`.

## Canonical Ledgers, Checkpoints & Artifacts
- Primary `1v1` Elo Ledger: `runs/gauntlet_8anchor_5b_ledger/ledger.sqlite` (latest `seq=52`, `t000052`).
- Legacy 6-Anchor Ledger: `runs/gauntlet_6anchor_ledger/ledger.sqlite` (8 tournaments).
- Tier-2 Checkpoints: `runs/tier2_ablations/checkpoints/` (`t2_27_ctrl`, `t2_27_inoc`, `gs_inoc_contrast`, `t2_contrast_burnin_300m`).
- Tier-2 Evals & H2H: `runs/tier2_ablations/evals/` (`gauntlet_frontier_*.json`, `*_multimode_ext_23v_300s.json`, `*_h2h_*.json`, `eval_uneven_*.json`).
- Zoo Seeds: `runs/zoo_seeds/` (`distil_chronos_d90_m123`, `distil_galactus_d90_m123`, `distil_nexto_d90`, `distil_nexto_team_d90`, `distil_necto_d90`, `distil_element_d90`, `distil_london_d90_v2_r1`, `challenger_chronos_d90_stage2_109m`).
- Interpretability Outputs: `interp/outputs/` (`initial_findings.json`, `concept_probes.json`, `followup_findings.json`, `gram_schmidt_findings.json`, `gs_inoc_verification.json`, `gs_inoc_3v3_pre.json`, plots `01_*.png`–`08_*.png`).
- Background Reference Memo (superseded past `17.0B`): `docs/GEN5_INTERP_AND_STRATEGY_MEMO_DEC16.md`.
