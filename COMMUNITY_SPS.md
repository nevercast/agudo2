# Community & RunPod SPS Benchmarks (RLGym Discord)

*Compiled Dec 5, 2026 from RLGym Discord (`"Post your specs, setup, and sps here"` thread + server-wide searches for `4090`, `5090`, `Blackwell`, `PRO 6000`, `PRO 4000`, `RunPod`, `RocketGPU`, `rocketsim-v3`, and `transformer`/`attention`), benchmarked against `agudo2` (`runs/gen3_trial_30m_eval/metrics.jsonl`).*

*(Note: **RTX PRO 4000 Blackwell** returned 0 benchmark reports anywhere in the RLGym Discord.)*

---

## 1. Benchmark Table (RunPod-Tier GPUs & Standout References)

| Author (Date) | GPU / CPU | Framework & Sim | Model / PPO Setup | Collect SPS | Consume SPS | **Overall SPS** |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **`agudo2` (Ref)** *(Gen-3)* | **RTX 4090** (BF16) / RunPod vCPUs | C++20 `sim_core` + **RocketSim v2**, 352 arenas (`1s/2s/3s`), `ts=8`, **async overlap** + 6 active Zoo opps | **Decoupled** Actor+Critic `EntityTx` (`d=256, L=3`, 8 dyn + 34 pad x-attn, ~4.4M total), **`2 epochs`** | ~95k *(overlapped)* | ~105k *(overlapped)* | **~93.4k** |
| **Cryy_Stall** *(9/10/26)* | **RTX 4090** / i7-13700K | `KiyoLearn` + opt. **RocketSim v2** (CPU), 1,024 arenas | **10M params** w/ Attention + Residual MLPs *(sync)* | ~500k | ~450k | **~240k** |
| **snurf** *(10/27/25)* | **RTX 4090** (BF16) / i9-14900K | `rlgym-learn` + RocketSim v2, 64 envs (2v2), `ts=8` | Actor `1024×4`, Critic `1024×4`, `1 epoch`, 200k batch | 120k | — | **80k** |
| **Aech** *(7/4/24)* | **RTX 4090** / Ryzen 7 7700X | Python `RLGym-PPO` + RocketSim, 128 envs (1v1), `ts=8` | Actor & Critic `1024×4`, `1 epoch`, 100k batch | 44k | — | **28k** |
| **Kaiyotech** *(11/29/23)* | **RTX 4090** / Ryzen 9 7950X | Python `rlgym-ppo` (`100` procs) | `178k` / `2.3M` / `4.4M` MLP, 15 epochs | 93k / 93k / 91k | 44.5k / 31k / 25k | — |
| **Bald Velocity** *(11/16/26)* | **RTX 5090** / *(not stated)* | `Aion` (`1s/2s/3s`, hivemind) | *(not stated)* | — | — | **~600k** |
| **Duri** *(12/4/26)* | **RTX 5090** / *(not stated)* | **RocketGPU** (GPU physics) | *(not stated)* | — | — | **~1.0M** |
| **naraeh** *(11/8/26)* | **RTX 5090** / *(not stated)* | `rlmax` (**GPU physics**, **8,192 arenas**) | GPU pinned at 100% | — | — | **~1.26M** |
| **`?`** *(12/1/26)* | **RTX 5090** / *(not stated)* | *(not stated)*, **`tick_skip = 1`** | **10M params** | — | — | **1.4M** *(at ts=1)* |
| **turdle** *(8/29/26)* | **RTX PRO 6000 Blackwell 96GB** / i9-13900KF | GigaLearn + **CPU RocketSim** → **CUDA RocketSim port** | *(not stated; physics-only 47M/s @ 524k cars)* | — | — | **60k (CPU)** → **15.26M (GPU)** |
| **Temperant** *(11/24/26)* | *(GPU/CPU not stated)* | GigaLearn CUDA 13.0 + **`rocketsim-v3`** | `512×4` MLP (**2M params**) | — | — | **1.015M** |
| **HappyBavarian07** *(9/1/26)* | **RTX 5080** / Ryzen 9 9950X3D | GigaLearn + CPU RocketSim, 650 arenas | Actor `1024×3`, Critic `1024×4`, Shared `1536×2` *(sync)* | 536k | 632k | **291.6k** |
| **p1ga** *(9/3/26)* | **RTX 5070 Ti** / Ryzen 7 9800X3D | Opt. GigaLearn (Linux), 650 arenas | Actor/Critic `1024×3`, Shared `1024×2` *(sync)* | ~660k | ~300k | **~200k** |
| **barack obama** *(11/26/26)* | **RTX 3070 Ti** / Ryzen 7 5700G | Custom C++ `BUTA-PPO MoE` + LibTorch + CPU RocketSim | **1.38M params** (4 MoE experts) | — | — | **~128k** |
| **PiruLinD1** *(10/18/25)* | **RTX 3080 10GB** / i9-13900K | Custom GigaLearn, 512 envs, `ts=8` | Shared `2048×2`, Policy/Critic `1024-512-512` (10M), 1 epoch | 380k | 150k | **110k** |
| **Waddles** *(5/3/25)* | **L40S** / **2×96-core EPYC** | Python `RLGym-PPO` + RocketSim v2, 128 envs (1v1), `ts=8` | `1024×4` / `256×3`, 1 epoch | 52k / 54k | — | **24k / 28k** |

---

## 2. Structural Normalization Notes (Apples-to-Apples vs. `agudo2`)

1. **Transformers (`EntityTx`) vs. Flat MLPs:**
   - A `512×4` or `1024×3` MLP runs **1 token** per sample. `agudo2`'s `EntityTx` runs **8 dynamic tokens** through 3 full Transformer blocks + `8×34` boost-pad cross-attention, **and** trains **decoupled Actor + Critic trunks** (2 full Transformer forward+backward passes per PPO update). That is roughly **8–15× more FLOPs per parameter** than a 1-token MLP.
   - Community observations confirm this (`tedzards509`: *"Transformers tank SPS hard. Actic I get like 200k with 1M parameters"*; `Nashh`: *"26m transformer and 70k sps ????"*; `absolutelyFirePussy`: *"20m self attention 200k sps sounds fucking insane on an rtx 5080"*).
2. **PPO Epochs (`2` vs. `1`):**
   - Most high-SPS community setups (`Cryy_Stall`, `snurf`, `PiruLinD1`, `Aech`) run **`epochs = 1`**. At 1 epoch, `agudo2`'s ~105k overlapped consume SPS corresponds to **~210k consume SPS**.
3. **Sync (Harmonic Mean) vs. Async Overlap:**
   - The major GigaLearn / KiyoLearn posts are synchronous (`collect` then `consume`), so Overall SPS = harmonic mean (`Cryy_Stall`: `500k`/`450k` → `237k ≈ 240k`; `HappyBavarian07`: `536k`/`632k` → `290k ≈ 291.6k`; `p1ga`: `660k`/`300k` → `206k ≈ 200k`).
   - `agudo2` overlaps collection and learning asynchronously, so Overall SPS ≈ `min(collect, consume)`, **and** both reported numbers are measured under simultaneous GPU contention (main actor + 6 Zoo opponents on `infer_stream` running concurrently with `learn_stream`).
4. **CPU Physics vs. GPU Physics & `tick_skip`:**
   - Every >1M SPS report on 5090 / PRO 6000 is either GPU physics (`RocketGPU`, `rlmax` @ 8,192 arenas, custom CUDA RocketSim @ 524k cars), `tick_skip = 1` (8× fewer physics ticks per step), or a tiny 2M MLP (`Temperant` `512×4` @ 1.015M on `rocketsim-v3`).

---

## 3. Verdict & Actionable Takeaways for `agudo2`

* **Baseline Assessment:** ~93.4k overall SPS for a decoupled 3-layer Transformer (`EntityTx`) + `2 epochs` + 6-opponent League Zoo on an RTX 4090 with CPU RocketSim v2 is **in a solid ballpark** — far ahead of Python `RLGym-PPO` (`24k–28k` even on 192 EPYC cores + L40S).
* **Unrealized SPS (~1.5×–2.5× on 4090; ~2.5×–4× on 5090):**
  1. **Collection ceiling:** Top C++ CPU setups pull **500k–660k Collection SPS** on 650–1,024 arenas (`HappyBavarian07`, `Cryy_Stall`, `p1ga`) and >1M overall on `rocketsim-v3`. Upgrading `agudo2` to **RocketSim v3** (~2× CPU physics), increasing arena count (512–1,024), and reducing multi-model Zoo inference contention prevents collection from starving faster GPUs (5090) or `epochs = 1`.
  2. **Stream contention & Zoo batching:** Measure isolated vs. overlapped `collect_sps` and `consume_sps` to quantify `infer_stream` vs. `learn_stream` contention (especially with 6 separate Zoo models).
  3. **PPO `epochs = 1` vs. `epochs = 2`:** Worth a clean single-variable ablation at matched wall-clock time.
* **RunPod GPU Sizing:**
  * **RTX 5090** matches community RunPod consensus (`Whiskers`: *"in the end I found that like a 5090 ends up being best cost/SPS"*). Paired with `rocketsim-v3` and Transformer optimizations, a 5090 should cleanly lift `agudo2` into the **180k–300k+ overall SPS** range.
  * **Avoid RTX PRO 6000 Blackwell** for CPU-physics training: as `turdle` (60k SPS on CPU RocketSim) and `Cryy_Stall` (~20% GPU utilization in `rlgym-learn`) demonstrated, a 96GB Blackwell card sits severely starved unless physics + obs + rewards all run on GPU (8,192+ arenas).
