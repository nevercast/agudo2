---
name: agudo2-training-eval
description: >-
  Operational runbook for running agudo2 training, parallel RocketSim Gauntlets,
  and Vast.ai / RunPod GPU workflows from Windows PowerShell. Use when launching
  remote training or evaluation jobs, syncing/rebuilding sim_core, or managing
  Cloudflare R2 / Google Drive data workflows in this repository.
---

# agudo2 Operational Runbook (Windows -> Vast.ai / Cloud GPU)

## 1. Windows PowerShell 5.1 & Remote GPU Conventions
- **Never use `&&` in PowerShell 5.1**; separate local commands with `;`.
- **Prefer `agudo2-gpu` MCP (`tools/gpu_mcp/`)** for provisioning, leases, file sync, and remote commands on Vast.ai / RunPod.
- **Fast Vast.ai image:** Pass `image_name: "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"` (`~90s` boot) and run `scripts/vast/bootstrap_vast.sh` (installs `gcc libc6-dev` required by Triton JIT in `rl/models/micro_attn.py`, `uv` Python 3.12 venv, and hydrates assets via `scripts/sync_volume_s3.py`).
- **Line endings & thread safety:** Always strip `\r` from uploaded `.env` files and set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` before importing `torch` in multi-worker CPU eval scripts.
- **Run detached jobs cleanly** with `setsid` / `nohup` and `< /dev/null`, and pair long runs with `scripts/s3_mirror_daemon.py` (auto-prunes old remote `step_*` checkpoints).
- **Process grep safety:** Always bracket the first character (e.g. `ps aux | grep '[s]cripts/train.py'`) so `pkill`/`grep` never matches its own shell.
- **Rebuild `sim_core` after `sim_core/` edits:** Always run `python3 scripts/build_sim_core.py --run-tests` on the Linux pod after syncing `sim_core/` changes.
- **Storage split:** Mirror canonical checkpoints, `discrete90` Zoo seeds, and `runs/gauntlet_8anchor_5b_ledger/ledger.sqlite` to **Cloudflare R2** (`scripts/sync_volume_s3.py`, 10 GB free tier). Keep large Kaggle replay / snapshot banks (`data/kaggle_replays*`) on local disk + **Google Drive** (for Colab & pod reuse without paid volume burn).

## 2. Parallel 8-Anchor Gauntlet & Anti-Cycling Evaluation
- **Pin Elo-400 at `external_nexto` on the RLGym leaderboard scale** (`1v1 = 1102.0`, `2v2 = 1596.0`, `3v3 = 1512.0`) and reuse `runs/gauntlet_8anchor_5b_ledger/ledger.sqlite`.
- **Keep `Ripple` (`1468` Elo) strictly held-out:** Never distill `Ripple` or place it in the training Zoo; treat it as our permanent out-of-training-distribution Rocket League generalization anchor.
- **Mandatory sample sizes & KO/OP separation (`AGENTS.md`):**
  - 8-Anchor Gauntlet (`scripts/eval_gauntlet_8anchor.py`): `>= 16` side-swapped games/anchor (`--seed-pairs 8`), always reporting **Open-Play goals** separately from **Kickoff goals** + SE/95% CI.
  - Direct H2H / Round-Robin (`scripts/h2h_eval.py`): `>= 30` side-swapped games/mode (`N=90` pooled across `1v1/2v2/3v3`, requiring `>= 55/90 = 61.1%` for two-sided `p < 0.05` + no mode `< 40%`, OR paired seed-pair Open-Play GD 95% CI `> 0`; `N=60` / `>= 39/60` for single-mode tie-breakers).
