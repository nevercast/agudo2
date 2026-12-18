# agudo2 Backlog & Dead-End Registry

## Active / Next-Up (`$0.00/hr` Post-Stage-3.4 CMA-ES -> RL Launch & Tooling)
1. **Rate Stage 3.4 Finalists in `ledger.sqlite` & Lock `configs/gen5_t3_stage34_draft.yaml`:**
   - Rate `cand_rank3_g6_i0` (`89.58%` held-out `Ripple`, `100%/61.7%/66.7%` vs `cand_rank2`, `59.4%` `1v1 Galactus`), `cand_rank1_g6_i8` (`31.2%/34.4%` `2v2/3v3 Galactus`), and `gs_s33_2p0b_orth_a1p5` (`75.0%` `1v1 Galactus`) in canonical `ledger.sqlite` (`seq=77`); finalize Stage 3.4 RL config (`cand_rank3_g6_i0` init + `C^1` smooth X-mirror `a2a0694` + `group_procedural_weights` `bebd433` + `6x500ms` passing & `v2` drills).
2. **`mercy_gd` + Exposure-Rate Screening Scoping (Eval & League):**
   - Scope `mercy_gd` early-termination rules and opponent exposure-rate screening across Gauntlet/CMA-ES/league evaluators to accelerate validation without distorting true open-play signal.
3. **Clean `/100` `ReplayValueNet` / Next-Touch Prediction (NTP) Prep & `RocketGPU` Rollout Parity:**
   - Prepare clean normalized `/100` `ReplayValueNet`/NTP targets and maintain `RocketGPU` GPU-native rollout parity work (`C^1` smooth `±50 uu` X-mirror centerline seam already resolved in `a2a0694`).

---

## Theoretical / Tier-3 & Deferred Backlog
1. **Longer-Horizon Automated Outer-Loop Meta-Search (Deferred Post Recipe Lock-In):**
   - Automate outer-loop curriculum/hyperparameter/merge meta-search only **after** Stage 3.4+ training recipe and value/NTP foundations lock in.
2. **Macro-Option Search (`VQ-BeT` + Two-Stage RocketSim Lookahead + NGP Critic):**
   - Retrieve `32` `32`-tick `VQ-BeT` options -> prune to `8` via `critic_trunk` -> `128`-tick NGP rollout. (`adventure-gpt/catsim-better-inputs` applies only to live RLBot v5 lookahead inference, not headless `sim_core v3`.)
3. **AlphaFive Portfolio & Deep `$0/hr` Mech Interp:**
   - Multi-trunk specialist portfolio (`cand_rank3_g6_i0`, `cand_rank1_g6_i8`, `gs_s33_2p0b_orth_a1p5`, `s33_2p0b`, `s32_r1`, `t3_s1_2p0b`); `blocks.0..2` head/slot causal ablation via `interp/viz_3d/` & `interp/`.
4. **Google Colab H100 Training/Eval (Explicitly Shelved / Deferred):**
   - Shelved due to engineering overhead vs fast self-hosted `ares-2060` + high-IPC `agudo2-gpu` Vast pods.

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
