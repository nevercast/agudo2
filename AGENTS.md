# agudo2 Engineering & Experiment Rules

## Experiment & Statistical Rigor
- **Single-variable ablations:** When claiming an improvement from a hyperparameter change (e.g. `epochs`, `lr`, anneal schedule), change only that variable—or explicitly note confounders and run a clean single-variable check before concluding.
- **Statistical significance before calling winners:** Do not declare a winner from small samples (e.g. 4–10 games where `55%` is within ~0.3 SE of a coin flip). Use `>= 16` side-swapped games per Gauntlet anchor (`--seed-pairs 8`) and `>= 30` side-swapped games for direct H2H comparisons, reporting standard errors / 95% CIs.
- **Direct H2H & anti-cycling checks:** When comparing matched-cost models, battle them directly head-to-head instead of relying solely on indirect anchor ratings. Periodically run multi-checkpoint round-robins to verify monotonic improvement and catch rock-paper-scissors cycles in self-play. Always report Open-Play goals separately from Kickoff goals.
- **Keep `Ripple` (`1468` Elo) strictly held-out:** Never distill `Ripple` into warmstarts or place it in the training Zoo; preserve it permanently as an out-of-training-distribution Rocket League generalization anchor.
- **Preserve model architecture:** Keep the `EntityTx` v2 architecture (`d_model=256, n_heads=4, n_layers=3, ffn_dim=768`) unchanged unless explicitly asked to resize it.

## Performance & Reliability Guardrails
- **Always enforce a low-SPS watchdog:** Every GPU training config must keep `ppo.min_steady_sps` enabled so throughput regressions fail fast automatically instead of requiring manual log tailing.
- **Prevent `torch.compile` recompilation storms:** Never wrap functions taking changing Python `float` scalars (such as annealing `gamma_sparse`) in `torch.compile`.
- **Prefer RocketSim-native neural bots for Gauntlet milestones:** Keep external evaluation bots compact (weights + pure PyTorch RocketSim adapters under `third_party_bots/`), never committing bloated runner trees or raw release archives.

## Cloud GPU & Durable Storage Lifecycle
- **Prefer high-efficiency cards & high-IPC host CPUs (Vast.ai / RunPod via `agudo2-gpu` MCP):** Prioritize `RTX 5080` / `RTX 5090` / `RTX 4090` / `RTX PRO Blackwell` based on **effective `SPS/$` and `Elo/$`**, not GPU model alone. Because `agudo2` PPO is collector/CPU-bound, **strictly reject slow single-thread hosts** (e.g., older EPYC 7002/7K62 nodes that bottleneck at `100–115k` SPS) and require high-IPC CPUs (`>= 32 vCPU`, e.g., Ryzen 7950X/7950X3D/9950X, Threadripper 3970X+/7000, or EPYC 9004+ Genoa/Turin). **Never lower `ppo.min_steady_sps` to tolerate a slow host** — terminate and replace the pod immediately during the first 2 minutes if steady SPS misses target (`< 135k` on RTX 5080).
- **Hold scarce GPUs across back-to-back runs:** Do not destroy a captured fast GPU instance between closely spaced training/eval runs; terminate pods cleanly once the full GPU session is finished and verify `list_pods == []` and zero active compute spend.
- **Cloudflare R2 + Google Drive + Local Disk durability:** Mirror canonical checkpoints, distilled Zoo seeds, and `runs/gauntlet_8anchor_5b_ledger/ledger.sqlite` (+ `runs/gauntlet_6anchor_ledger/ledger.sqlite`) to local disk and Cloudflare R2 (`scripts/sync_volume_s3.py`) after every milestone. Store large Kaggle replay / snapshot banks (`data/kaggle_replays*`) on local disk and Google Drive (enabling Colab access without paid pod volume burn). Never rely on ephemeral cloud pod disks or RunPod volumes for sole copies.

## Discord & Human Communication
- **Acknowledge Discord messages immediately before doing slow or delegated work:** Whenever NeverCast (Josh) messages in Discord (e.g., `#director` or an `agents` forum thread), your **first action** is to decide how to respond *immediately* before launching investigation, multi-step lookups, or delegation:
  - If the complete answer is genuinely fast (a few seconds), reply directly.
  - If it requires checking logs, debugging, running commands, or delegating to another agent thread, **send a brief upfront Discord reply right away** saying what you're looking into or delegating and roughly how long it will take (or an emoji reaction when only a quick ack is needed), then follow up with a second message once the work completes. Multiple messages (early ack + follow-up) are explicitly preferred over leaving Josh waiting in silence.
- **Keep Discord replies brief and executive (Director / CEO style):** Be direct and terse. Surface only the status, decision, or action Josh needs to steer or execute his part; omit implementation minutiae unless asked or genuinely required for a decision.
