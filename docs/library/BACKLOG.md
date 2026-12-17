# agudo2 Backlog & Dead-End Registry

## Active / Next-Up (`$0.00/hr` Post-Stage-3.3 -> Consolidation & Stage 3.4 Prep)
1. **Direct Multi-Mode CMA-ES Merge (`Stage 3.3` + `Stage 3.2`) Under RocketSim Fitness:**
   - Merge `s33_2p0b` (`2v2` `2525.1` / `3v3` `2299.6` `Ripple`, `0` slowR) & `s33_1p0b` (`83.3%` `3v3` / `61.7%` `2v2` vs `s32_r2`, `93.8%` `3v3 Chronos`) with `cand_rank2_g6_i6` / `cand_rank1_g0_i11` driven by live `1v1 + 2v2 + 3v3` RocketSim fitness (not standalone 16-sim `KL_exit`, which overfit in OOS split-half checks). *(Canonical `ledger.sqlite` reconciled at `seq=77`, `4,587,520 B`.)*
2. **Wire Triple-Mirrored `6x500ms` Passing & `v2` Blunder Drills into Stage 3.4 Curriculum:**
   - Ares CUDA `6x500ms` `drill_passing_{2v2,3v3}.bin` (`20`/`46` events) and `drill_critic_surprise_*_v2.bin` are triple-mirrored locally (`data/kaggle_replays_v2/`) and ready for Stage 3.4 training.
3. **Smooth `compute_x_mirror_mask` `±50 uu` Centerline Seam (`rl/models/entity_tx.py:32`):**
   - `X_MIRROR_CENTERLINE_NORM = 50.0 / 4096.0` creates a sharp policy/logit jump as `ego.x` crosses `±50 uu` (observed in `interp/viz_3d/`). Fix before Stage 3.4 RL continuation.

---

## Theoretical / Tier-3 Backlog (Remaining / Untested)
1. **Close Remaining `1v1` vs `2v2` Trade-Off & Push `actor_trunk.pool_norm` Spatial `R^2` Above `0.375` (Stage 3.4 RL):**
   - Stage 3.3 lifted `actor_trunk.pool_norm` `ball_dist_to_own_goal R^2` (`0.131 -> 0.375`, aux head `0.891`) and eliminated `3v3` slow rollers (`0`), yet `s33_2p0b` still dropped `1v1` H2H (`85.0% -> 38.3%`) and `2v2 GalactusV2` stayed `<= 18.8%`. Test higher `spatial_aux_coef` (`> 0.08`) or stronger `1v1`/`2v2` replay+passing balance on Stage 3.4.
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
