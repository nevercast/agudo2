# agudo2 Living Documentation Index

**Workspace:** `c:/Users/jneve/Desktop/Projects/agudo2` | **Library Policy:** Strictly 4 living docs in `docs/library/`.

## Living Library & Journals
- [INDEX.md](INDEX.md) — Workspace sitemap, canonical ledgers, configs, and scripts (`<= 100` lines).
- [STATE_OF_PLAY.md](STATE_OF_PLAY.md) — Active trunks, mode Elos (`1v1`/`2v2`/`3v3`), sprint status, compute economy (`<= 150` lines).
- [VALIDATED_FINDINGS.md](VALIDATED_FINDINGS.md) — Verified RL, eval, profiling, merge, and `interp/` metrics (`<= 220` lines).
- [BACKLOG.md](BACKLOG.md) — Active next steps, theoretical Tier-3 ideas (untested), and rejected dead-ends (`<= 150` lines).
- **Daily Journals (`docs/devlog/YYYY-MM-DD.md`):** Chronological historical records (`gen5-devlog` skill) — never treat as current frontier state.

## Core Codebase (`rl/`, `sim_core/`, `interp/`, `dashboard/`)
- `rl/models/`: `entity_tx.py` (`EntityTx-v2`, `d_model=256, n_heads=4, n_layers=3, ffn_dim=768`, `C^1` smooth equivariant X-mirror), `heads.py`, `micro_attn.py`, `diagnostics.py`.
- `rl/ppo/`: `runner.py`, `learner.py`, `gae.py`, `buffer.py`, `exit_buffer.py`, `exit_phase.py` (+ `rl/config.py`, `rl/config_audit.py`).
- `rl/zoo/`: `pool.py`, `router.py`, `bundle.py`, `exploiter.py`, `external_runner.py`.
- `rl/eval/`: `runner.py`, `ledger.py`, `fast_batch.py` (`ko0`/`ko1` Nexto isolation), `behavioral_metrics.py` (Ballchasing core/boost/pos/movement), `bots.py` (PyTorch `2.16+` pure-zip JIT fallback `025cfa0`), `ripple.py`, `actor_state.py`, `domain.py`, `periodic_hook.py`.
- `rl/curriculum/`: `sfl.py`, `dataset.py`, `extractor.py`, `miner.py`, `value_model.py`, `critic_surprise.py` (`v1`/`v2`), `passing_miner.py`.
- `rl/distill/`: `dagger_runner.py`, `kl_polish.py`, `losses.py`, `teachers.py`, `search_frontend.py`, `search_labeler.py`, `convert_to_zoo.py`, `fast_obs.py`.
- `sim_core/`: C++ RocketSim bindings (`src/*.cpp`, `CMakeLists.txt`, `_sim_core.cp312-win_amd64.pyd`) and Rust `v3/` (`_sim_core_v3.pyd`).
- `interp/`: `checkpoints.py`, `manifold.py`, `conflict.py`, `traits.py`, `probes.py`, `extrapolate.py`, `gram_schmidt.py`, `verify_gs_inoc.py`, `mode_opponent_rotation.py`, `wayfinder.py`, `run_initial_analysis.py`, `plots.py`, `README.md`.
- `interp/merge_search/`: Manifold Merge Optimizer (`blocks.py`, `recipes.py`, `cma_es.py`, `fitness.py`, `evaluator.py`, `run_search.py`).
- `interp/viz_3d/`: WebGL Three.js 3D `EntityTx-v2` visualizer (`export_trace.py`, `record_match.py`, `serve.py`, `app.js`, `index.html`, `style.css`, `sample_trace.json`, `match_replay.npz`).
- `dashboard/`: FastAPI + MCP (`backend/app.py`, `routes_mcp.py`, `routes_ingest.py`, `routes_ui.py`, `event_bus.py`, `auth.py`, `service.py`, `db.py`, `channel_skill.md` `/SKILL.md`) + mobile React UI (`frontend/src/` incl. `ChannelView.tsx`, `BoardRichText.tsx`).
- `tools/`: `gpu_mcp/` (cloud GPU lifecycle & `.gitignore`-aware workspace sync) and `board_bridge/` (`SSE /api/v1/board/stream` Antigravity sidecar).
- `tests/`: 62 `test_*.py` suites (`test_config_audit_and_curriculum.py`, `test_equivariant_x_mirror.py`, `test_wayfinder.py`, `test_passing_miner.py`, `test_critic_surprise_miner.py`, `test_behavioral_metrics.py`, `test_kickstart_teachers.py`, `test_board_bridge.py`, `test_manifold_merge_search.py`, `test_rlbot_v5_runner.py`, `test_devlog_extractor.py`, etc.).

## Key Scripts (`scripts/`)
- Training & Infra: `train.py`, `audit_config.py`, `run_tier2_arm.py`, `run_tier2_exploiter_arm.py`, `build_sim_core.py`, `sync_volume_s3.py`, `s3_mirror_daemon.py`, `extract_devlog_context.py`.
- Evaluation & Interp: `eval_gauntlet_8anchor.py`, `eval_multimode_external_gauntlet.py`, `h2h_eval.py`, `eval_uneven_handicap.py`, `eval_discord_role.py`, `eval_worker.py`, `play_match.py`, `run_rlbot_v5_match.py`, `run_wayfinder_probe.py`.
- Data & Mining: `ingest_kaggle_replays.py`, `mine_curriculum.py`, `mine_tactical_buckets.py`, `mine_behavioral_ssl_buckets.py`, `mine_critic_surprise_drills.py`, `mine_passing_drills.py`, `build_sfl_drill_buckets.py`, `fix_snapshot_angvel.py`.

## Active Configs (`configs/`)
- `17.0B` (`Exp 2.7`): `configs/gen5_t2_27_ctrl_16b_to_17b.yaml`, `configs/gen5_t2_27_inoc_16b_to_17b.yaml`.
- `17.3B` Contrast Burn-In: `configs/gen5_t2_contrast_burnin_300m.yaml`.
- `17.3B -> 20.0B` Sprint: `configs/gen5_t2_sprint_17b3_to_20b.yaml` (milestones `700M` / `1.7B` / `2.7B`).
- Tier-3 Stage 3.0/3.1 Kickstart: `configs/gen5_t3_kickstart_smoke_50m.yaml`, `configs/gen5_t3_kickstart_stage1.yaml` (`2.0B` steps, 4 modes).
- Tier-3 Stage 3.3 Spatial Aux & 3.4: `configs/gen5_t3_stage33.yaml` (`2.0B`), `configs/gen5_t3_stage34_draft.yaml`, `configs/gen5_t3_stage34.yaml` (`2.0B` from `cand_rank3_g6_i0`, `8%` PFSP exploiters, `smooth_x_mirror_seam=false`).

## Canonical Ledgers, Checkpoints & Artifacts
- Primary `1v1` Elo Ledger: `runs/gauntlet_8anchor_5b_ledger/ledger.sqlite` (`4,632,576 B`, `9,288` games, `seq=78` w/ `s34_500m`); Stage 3.4 `2.0B` periodic ledger at `runs/t3_stage34/periodic_ledger/ledger.sqlite` (`4,726,784 B`, `9,444` games, `seq=80`).
- Tier-3 Stage 3.5 CMA-ES & GS: `runs/t3_cmaes_stage35/` (`gs_contrast_eval.json`, `search_summary.json`, `stage35_validation.json`, `bundles_top3.tar.gz`, `bundles/cand_rank{1_g1_i6,2_g4_i1,3_g7_i3}`, `gs_bundles/`).
- Tier-3 Stage 3.4 RL Run: `runs/t3_stage34/` (`31` files locally, `71` objs / `720.6 MB` R2: `periodic_evals/eval_step_00{05..20}00000000.json`, `eval_multimode_milestones.json`, `metrics.jsonl`, `config_audit.json`).
- Tier-3 Stage 3.4 CMA-ES & GS: `runs/t3_cmaes_stage34/` (`gs_contrast_eval.json`, `search_summary.json`, `stage34_validation.json`, `bundles/cand_rank{1_g6_i8,2_g0_i9,3_g6_i0}`, `gs_bundles/`).
- Tier-3 Stage 3.3 Spatial Aux: `runs/t3_stage33/` (`periodic_evals/eval_step_00{05..20}00000000.json`, `eval_s33_multimode_2v2_3v3.json`, `eval_s33_ripple_2v2_3v3.json`, `metrics.jsonl`).
- Tier-3 Stage 3.1/3.2: `runs/t3_kickstart_stage1/` (`milestone_000500..002000`, `stage31_prescreen/`, `eval_*`) and `runs/t3_cmaes_stage32/` (`cand_rank{1_g0_i11,2_g6_i6,3_g6_i9}`, `eval_*`).
- Legacy 6-Anchor Ledger: `runs/gauntlet_6anchor_ledger/ledger.sqlite` (8 tournaments).
- Tier-2 Checkpoints & Evals: `runs/tier2_ablations/checkpoints/` (`t2_27_ctrl`, `t2_27_inoc`, `gs_inoc_contrast`, `t2_contrast_burnin_300m`, `gen5_18b`, `gen5_19b`, `gen5_20b`) + `eval_*`, `tactical_behavior_traces_17b3_to_20b.json`.
- RLBot v5 Bots, Replays & Videos: `rlbot_bots/` (`agudo2_gen5/`, `agudo2_t2_21c_exp/`, `agudo_pico/`, `nexto_v5/`), `runs/rlbot_replays/` (`allstar_50g/`, `chronos_3v3_orange_obs/`, `nexto_nullifier/`, `ripple_50g/`, `ripple_2v2_orange_obs/`), and `runs/rlbot_videos/`.
- Candidate Blends: `interp/outputs/candidates/` (`soup_19b_20b_50`, `soup_19b_20b_75`, `soup_19b_20b_25`, `soup_18b_19b_50`, `soup_18b_19b_20b`, `gen5_19b_plus_u3_orth_50`).
- Manifold Merge Campaign: `interp/outputs/merge_search_results/` (`bundles/` 9 candidates, `evals/stage{2,3}_*.json`, `summaries/run{1..4}_*.json`).
- Interpretability Outputs: `interp/outputs/` (`initial_findings.json`, `concept_probes.json`, `followup_findings.json`, `gram_schmidt_findings.json`, `gs_inoc_verification.json`, `gs_inoc_3v3_pre.json`, `mode_opponent_rotation.json`, plots `01_*.png`–`10_*.png`).
- Zoo Seeds: `runs/zoo_seeds/` (`distil_{chronos,galactus}_d90_m123`, `distil_nexto_d90`, `distil_nexto_team_d90`, `distil_necto_d90`, `distil_element_d90`, `distil_london_d90_v2_r1`, `challenger_chronos_d90_stage2_109m`).
