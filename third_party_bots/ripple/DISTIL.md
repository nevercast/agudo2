# Ripple v1.1 Distillation Conclusion (Gauntlet-Only)

**Decision:** Do **not** distill Ripple v1.1 into Agudo's `EntityTx` (`factored8`) policy. Ripple v1.1 runs **strictly as a native `120 Hz` Gauntlet evaluation anchor** (via `rl/eval/ripple.py` + `run_match_1v1_native_cadence`) and **does not participate in the self-play Zoo** until Agudo dominates `London` (`7,433` Elo) and requires a stronger sparring partner.

---

## Native Gauntlet Strength (Why We Keep Ripple for Eval)

- Adapter parity vs. Rolv's original Python runner (`src/obs.py`): `mean_KL = 3.8e-10` (`1v1`), `4.9e-8` (`2v2`), `1.3e-8` (`3v3`), `100.00%` (`1,260/1,260`) argmax agreement.
- 64-game paired `120 Hz` benchmark vs. Native `London` (`mode=kl`, `180s`):
  - **Open-Play (`subgames_1v1.bin`, `N=32`):** **`89.1% ± 5.1%`** (`28-1-3`, goals `236–100`, `~+365` Elo above London).
  - **Kickoff (`N=32`):** **`54.7% ± 8.6%`** (`15-5-12`, goals `151–139`; KO `11–90`, Open-Play `140–49`).

---

## What We Tried

We built a dedicated multi-mode (`1v1 / 2v2 / 3v3`) **time-aligned shifted-logit-queue Soft-KL DAgger** pipeline (`EntityTx` v2: `d=256, n_heads=4, n_layers=3, ffn=768, factored8`) with:
- Exact barycentric `276 -> 29` (`M_276_TO_29`) marginal projection preserving `E[u]` to `< 1e-5`.
- Contrastive `kl_mix (w=0.5)` soft targets (`50%` exact `mode=kl` argmax + `50%` RL softmax: `100%` 276-space / `98.8%` 29-space argmax match to `mode=kl`, `H_29 = 0.806` nats).
- Exact queue-slot time alignment (`prob_queue[-3]` at `+8` ticks for `15 Hz`, `prob_queue[-2]` at `+4` ticks for `30 Hz`) skipping Ripple's idle kickoff frames, plus exact offline DAgger shadow-labeling conditioned on the student's actual executed 6-step future controls (verified to `< 1e-5` online-vs-shadow equivalence).

### Experimental Results (RTX 4090, `16` Paired `180s` `120 Hz` Games / Matchup)

| Metric | `15 Hz` Student (`skip=8, delay=7, slot[-3]`, 3 DAgger rounds, `2.25M` frames) | `30 Hz` Student (`skip=4, delay=3, slot[-2]`, 1 DAgger round, `1.35M` frames) |
|---|---:|---:|
| **Val KL (`1v1 / 2v2 / 3v3`)** | `1.442 / 1.415 / 1.222` (R0: `1.421 / 1.441 / 1.200`) | `1.243 / 1.179 / 1.025` (R0: `1.192 / 1.134 / 0.937`) |
| **Val `exact-8` (`1v1 / 2v2 / 3v3`)** | `57.0% / 56.8% / 60.4%` | `59.0% / 61.7% / 64.8%` |
| **vs Real Ripple (`1v1`)** | `0/16` (`1–276`, OP `0–56`) | `0/16` (`18–251`, OP `18–130`) |
| **vs Real Ripple (`2v2` / `3v3`)** | `0/16` (`0–175`) / `0/16` (`0–181`) | `0/16` (`0–231`) / `0/16` (`0–331`) |
| **vs Native London (`1v1` KO / OP)** | `0/16` (`0–130`) / `0/16` (`6–176`) | `0/16` (`0–223`) / `0/16` (`7–202`) |
| **vs `gen2_750m` (`1v1`, `5040` Elo)** | `0.5/16` (`17–65`) | `0/16` (`2–225`) |
| **vs `Element` / `Nexto` / `Necto`** | `0/4` (`4–36`, `0–19`, `2–11` local) | `0/16` (`8–196`, `10–129`, `0–260`) |
| **vs `ATBA` (`1000` Elo)** | `4/4` (`22–0` local) | — |

---

## Why Distillation Failed (Measured Root Causes)

Diagnostics confirmed zero adapter, symmetry, or evaluator bugs (`sim_core` `tick_skip=1` vs `tick_skip=8` obs diff = `0.0`, L/R and Blue/Orange symmetry exact). Instead, four structural mismatches prevented pure Soft-KL cloning into `EntityTx (factored8)` from reaching competitive play (contrast `val KL = 1.2–1.4` here vs. `0.25–0.35` on `Nexto`, `Necto`, `London`, and `Element`):

1. **Joint `276`-Action Impulses vs. Independent `factored8` Marginals (Primary Blocker):**
   Ripple outputs a single coupled categorical over `276` atomic maneuvers (e.g., a 1-frame speedflip `[pitch=-1, roll=-1, jump=1, hb=1]`). Projecting onto 8 independent factored marginals blurs multimodal/timing-sensitive 1-frame impulses: in tick-by-tick `30 Hz` traces, the student fired the first jump (`p_jump = 0.90–0.99`) cleanly, then peaked at `p_jump = 0.126` (`< 0.50`) on the second jump — so greedy `factored8` decoding **never triggered the speedflip** and floated into the air (`on_ground = 0.53` vs London's `0.74`, jumping `3×` too rarely overall).
2. **`30 Hz` Micro-Pulses & Compounding Drift:**
   Ripple changes controls on `40.4%` of `4`-tick (`33 ms`) steps (`45.9%` per `8` ticks). At `15 Hz`, `67 ms` holds cannot represent `33 ms` micro-pulses. Matching `30 Hz` lowered supervised `KL` by `-0.25`, but made 1-frame flip impulses half as wide (`33 ms`) and doubled decision-step drift once off-manifold — causing worse match scores against every anchor (`gen2_750m`: `2–225` vs `17–65`).
3. **Hidden `5s` Ball Trajectory Predictor (`+1s..+5s`):**
   Ripple receives exact RocketSim multi-bounce ball predictions up to 5 seconds ahead; `EntityTx` sees only instantaneous `(pos, vel, ang_vel)`, creating irreducible steer KL noise on wall/corner reads (`57–63%` open-play steer accuracy).
4. **`200 ms` Action Queue & OOD DAgger Drift:**
   Ripple conditions on its 6-step committed action queue and cannot react to unexpected opponent touches during that `200 ms` window. In DAgger rounds (`R1–R3`), feeding the student's off-manifold trajectories into Ripple's shadow queue caused `val KL` to worsen (`1.19 → 1.24` at `30 Hz`, `1.36 → 1.44` at `15 Hz`).

---

## Operational Consequence

- **Zoo / Multi-Mode SL Warm-Start:** Use our clean native `15 Hz` Soft-KL clones (`Nexto`, `Necto`, `London`, `Element`) — none have hidden queues or ball rollouts, and all distill cleanly to `KL ~ 0.25–0.35`.
- **Gauntlet Only:** Keep `third_party_bots/ripple/` + `rl/eval/ripple.py` strictly for native `120 Hz` Gauntlet evaluation once Agudo approaches or surpasses `London`.
