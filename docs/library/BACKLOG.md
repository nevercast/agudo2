# agudo2 Backlog & Dead-End Registry

## Active / Next-Up (`$0.00/hr` Post-Stage-3.2 -> RLBot Nullifier Cleared -> Stage 3.3 Prep)
1. **Smooth `compute_x_mirror_mask` `±50 uu` Centerline Seam (`rl/models/entity_tx.py:32`):**
   - `X_MIRROR_CENTERLINE_NORM = 50.0 / 4096.0` creates a sharp policy/logit jump as `ego.x` crosses `±50 uu` (observed in `interp/viz_3d/`). Fix before Stage 3.3+ RL continuation.
2. **Verify `s32_r3` (`cand_rank3_g6_i9`) & Resolve `s32_r1`/`s32_r2` `2v2` vs `1v1` Specialization:**
   - Optionally rate `s32_r3` (`100%` `300s` `1v1 Chronos`, `98.3%` `soup50`, `90.6%` `3v3 Chronos`) in `ledger.sqlite`; note Stage 3.2 `s32_r1`/`s32_r2` swept `1v1 GalactusV2` (`93.8%`/`59.4%`) while remaining `0-0-16` (`2v2 GalactusV2`) and below `2.0B`'s `2712.1` `2v2` peak.
3. **Completed `2026-12-17` RLBot Qualification Milestones (Ready for Review/Publish):**
   - All-Star `50-1` (`agudo_20261217_152444_9800.replay`), `3v3` `ChronosV2.1` **`7-3`** + OBS MP4 (`agudo_orange_soup25_vs_chronos_3v3_5m_v1.mp4`), and **`50-0` Nexto Nullifier sweep** (`cand_rank1_g0_i11`, `agudo_20261217_191409_c400.replay`, `42-<28` bar cleared) are archived locally & on Drive.

---

## Theoretical / Tier-3 Backlog (Remaining / Untested)
1. **Non-Decaying Mode-Matched Kickstart + `actor_trunk.pool_norm` Spatial Aux Heads (Stage 3.3+ RL):**
   - Stage 3.1 proved mode-matched forward-KL lifted `1v1` to `1949.4` (`1.5B`) and `2v2` to `2712.1` (`2.0B`), and Stage 3.2 CMA-ES jumped `1v1` to **`2017.8`** (`93.8%` `1v1 GalactusV2` on `s32_r1`), yet `2v2 GalactusV2` (`0-0-16`) and `s32_r2` slow-roller vulnerability (`slowR=44` `180s` / `77` `300s` vs `1v1 GalactusV2`) remain open. Test `s32_r2`/`s32_r1` or `gen5_19b` continuation with a non-zero KL floor toward `{s32_r1, s32_r2, t3_s1_2p0b, run1_rank2_g5_i10}` + `actor_trunk` spatial physics heads (`ball_dist_to_own_goal` `R^2` `0.125 -> 0.9+`).
2. **Macro-Option Search (`VQ-BeT` + Two-Stage RocketSim Lookahead + NGP Critic):**
   - Retrieve `32` `32`-tick `VQ-BeT` options -> prune to `8` via `critic_trunk` -> `128`-tick NGP rollout. (`adventure-gpt/catsim-better-inputs` applies only to live RLBot v5 lookahead inference, not headless `sim_core v3`.)
3. **AlphaFive Portfolio & Deep `$0/hr` Mech Interp:**
   - Multi-trunk specialist portfolio (`t3_s1_1p5b`, `t3_s1_2p0b`, `run3_rank1_g4_i4`, `run1_rank2_g5_i10`, `run4_pareto_g6_i2`, `soup_18b_19b_20b`); `blocks.0..2` head/slot causal ablation via `interp/viz_3d/` & `interp/`.

---

## Rejected / Do-Not-Repeat Dead-Ends (Empirically Disproven)
- **`GalactusBot.build_obs_258(..., shuffle_slots=True)` (`32a9930`):**
  - Introduced `0.766` kickoff logit drift vs deterministic `fast_obs` slot-0 ordering; keep `shuffle_slots=False` across all evaluators.
- **`block_dare_ties` vs `block_linear_soup` (`run2_dare_5g_summary.json` vs `run1_linear_5g_summary.json`):**
  - DARE-TIES topped out at **`-0.0306`** fitness (`16` gens) vs `block_linear_soup`'s **`+0.1786`** (`14` gens).
- **`bf16` Autocast on Third-Party `opp_bot` (`interp/merge_search/evaluator.py`):**
  - Caused `GalactusBot`/`ChronosBot` trajectory drift vs canonical `FP32` `BatchedEvalContext`; keep external bots strictly in `FP32`.
- **`MaxFilterBlurSampleCount=0` & `?noreplay` During RLBot Capture (`4783f73`):**
  - `MaxFilterBlurSampleCount=0` triggers UE3 rendering crash; `--skip-replays` (`?noreplay`) silently blocks `.replay` saving.
- **Ping-Pong A/B (`Test C`: `-12.9%` to `-22.7%`) & `pin_threads: true` (`Test A3`: `-3.0%`).**
- **`gen5_19b_plus_u3_orth_50` (`KO 0-215` vs `1v1 GalactusV2`), `17.0B soup50` (`3.1%`), `pc_denoise_k6` (`0.0%`), `jump_6b_100` (`0.0%`), `e_2` `alpha=2,6,8` (`0.0%`), `t2_24a_ppg` (`32.58` off-manifold), `t2_24b_exit` (`23.9%` H2H), `t2_23d_zpd`, `lr=6e-5` (`1327.5`), slow EPYC/TR5975WX hosts (`< 135k` SPS).**
