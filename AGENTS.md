# agudo2 Engineering & Experiment Rules

## Experiment & Statistical Rigor
- **Single-variable ablations:** When claiming an improvement from a hyperparameter change (e.g. `epochs`, `lr`, anneal schedule), change only that variable—or explicitly note confounders and run a clean single-variable check before concluding.
- **Statistical significance before calling winners:** Do not declare a winner from small samples (e.g. 4–10 games where `55%` is within ~0.3 SE of a coin flip). Use `>= 16` side-swapped games per Gauntlet anchor (`--seed-pairs 8`) and `>= 30` side-swapped games for direct H2H comparisons, reporting standard errors / 95% CIs.
- **Direct H2H & anti-cycling checks:** When comparing matched-cost models, battle them directly head-to-head instead of relying solely on indirect anchor ratings. Periodically run multi-checkpoint round-robins to verify monotonic improvement and catch rock-paper-scissors cycles in self-play.
- **Preserve model architecture:** Keep the `EntityTx` v2 architecture (`d_model=256, n_heads=4, n_layers=3, ffn_dim=768`) unchanged unless explicitly asked to resize it.

## Performance & Reliability Guardrails
- **Always enforce a low-SPS watchdog:** Every GPU training config must keep `ppo.min_steady_sps` enabled so throughput regressions fail fast automatically instead of requiring manual log tailing.
- **Prevent `torch.compile` recompilation storms:** Never wrap functions taking changing Python `float` scalars (such as annealing `gamma_sparse`) in `torch.compile`.
- **Prefer RocketSim-native neural bots for Gauntlet milestones:** Keep external evaluation bots compact (weights + pure PyTorch RocketSim adapters under `third_party_bots/`), never committing bloated runner trees or raw release archives.

## RunPod GPU Lifecycle
- **Prefer fast cards in `EU-RO-1`:** Prioritize `RTX 4090` / `RTX 5090` / `RTX PRO Blackwell` over slower `L4` cards whenever available.
- **Hold scarce GPUs across back-to-back runs:** Do not destroy a captured `RTX 4090` pod between closely spaced training/eval runs; terminate pods cleanly once the full GPU session is finished and verify `pod list == []` and zero active compute spend.
- **Treat RunPod Network Volumes as ephemeral scratch, not durable storage:** RunPod schedules volumes for deletion if account balance drops below zero. Mirror every irreplaceable asset (canonical checkpoints, distilled Zoo seeds, SSL snapshot banks, and `runs/gauntlet_6anchor_ledger/ledger.sqlite`) to local disk via `scripts/sync_volume_s3.py pull` after every milestone (and use `scripts/sync_volume_s3.py push` to re-hydrate a fresh volume if needed).
