---
name: agudo2-training-eval
description: >-
  Operational runbook for running agudo2 training, parallel RocketSim Gauntlets,
  and RunPod GPU workflows from Windows PowerShell. Use when launching remote
  training or evaluation jobs, syncing/rebuilding sim_core, or debugging
  PowerShell-to-RunPod SSH/SCP commands in this repository.
---

# agudo2 Operational Runbook (Windows -> RunPod)

## 1. Windows PowerShell 5.1 -> RunPod SSH/SCP Conventions
- **Never use `&&` in PowerShell 5.1**; separate local commands with `;`.
- **Never nest complex quotes or `$(...)` inside double-quoted `ssh "..."` strings**; PowerShell evaluates them locally. Upload YAML configs or Python scripts via `scp` instead.
- **Run detached jobs with `setsid` + log redirection** to `/workspace/runs/<name>.log` (`> /workspace/runs/<name>.log 2>&1 < /dev/null &`) so SSH disconnects never kill training. Inspect progress with `tail -n 30`.
- **Process grep safety:** Always bracket the first character (e.g. `ps aux | grep '[s]cripts/train.py'`) so the command never matches itself.
- **Rebuild C++ after `sim_core/` edits:** Always run `python3 scripts/build_sim_core.py --run-tests` on the Linux pod after syncing C++ changes.
- **Protect Zoo seed bundles:** Copy checkpoints referenced by `--seed-bundles` into a dedicated directory (e.g. `/workspace/runs/zoo_seeds/`) so `keep_last_checkpoints` pruning never deletes them.

## 2. Parallel Gauntlet & Ledger Evaluation
- **Pin Elo-400 at `cheese_atba_shooter = 1000.0`** and reuse a persistent SQLite `--ledger-dir` so anchor calibration history is preserved across evaluations.
- **Use `--workers` for parallel speedup and statistically meaningful sample sizes:**
  ```bash
  python3 -u scripts/eval_worker.py \
    --bundle <checkpoint_dir> \
    --ledger-dir /workspace/runs/gauntlet_8anchor_ledger \
    --pool-id stage1-8anchor-atba1000 \
    --regulation-seconds 180 \
    --seed-pairs 8 \
    --device cuda \
    --workers 6 \
    --json-out <out.json>
  ```
- **Verify non-transitivity:** Run side-swapped H2H / round-robin evaluations (`>= 16–30` games per pair) across recent checkpoints to verify monotonic progress rather than self-play cycling.
