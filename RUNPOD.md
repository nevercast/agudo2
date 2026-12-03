# Runpod Training Guide (`agudo2`)

> **For agents and contributors:** The local Windows workstation has no GPU. All PyTorch RL training and GPU evaluation for `agudo2` (C++20 RocketSim `sim_core` + async PyTorch PPO) run on **Runpod GPU Pods** attached to the persistent network volume below.

---

## 1. Provisioned Persistent Storage (Network Volume)

A persistent Runpod Network Volume is already created and mount-tested at `/workspace`:

| Field | Value |
| --- | --- |
| **Volume ID** | `xhyw9g8dbn` |
| **Name** | `agudo2-workspace` |
| **Data Center** | `EU-RO-1` (Secure Cloud) |
| **Size** | `20 GB` (expandable later via `runpodctl network-volume update`; cannot shrink) |
| **Mount Path** | `/workspace` (replaces pod volume disk when attached) |
| **Storage Cost** | ~\$0.07/GB/month (~**\$1.40/month**, ~\$0.0019/hr) |

### Initialized `/workspace` Layout
Data under `/workspace` survives pod stop and termination:
- `/workspace/agudo2` — synced repository code and Linux `sim_core/build`
- `/workspace/runs` — training logs, metrics, TensorBoard event files
- `/workspace/checkpoints` — saved PPO policy/value checkpoints
- `/workspace/.cache` — persistent `PIP_CACHE_DIR`, `UV_CACHE_DIR`, `HF_HOME`

> **Data-center constraint:** Network volumes are pinned to their data center (`EU-RO-1`) and require **Secure Cloud** pods (`--cloud-type SECURE --data-center-ids EU-RO-1`). Do not write to the same network volume from two pods concurrently.

---

## 2. Local CLI, Auth, and SSH

- **CLI binary**: `.\bin\runpodctl.exe` (v3.1.1; gitignored via `bin/` in `.gitignore`)
- **API key location**: `C:\Users\jneve\.runpod\config.toml` (configured via `runpodctl doctor`; **never** commit keys or place them in repo files)
- **Registered SSH keys** (injected into pods automatically at boot):
  1. `C:\Users\jneve\.ssh\id_ed25519_runpod_step_editx` (`codex-step-audio-editx`) — **verified working with Windows OpenSSH**, default in `scripts/runpod/runpod_helper.ps1`.
  2. `C:\Users\jneve\.runpod\ssh\runpodctl-ssh-key` (`runpodctl-ssh-key`, created by `runpodctl doctor`) — note that Windows OpenSSH may reject this file with `UNPROTECTED PRIVATE KEY FILE` until its ACL is tightened:
     ```powershell
     icacls "$env:USERPROFILE\.runpod\ssh\runpodctl-ssh-key" /inheritance:r /grant:r "$($env:USERNAME):(R)"
     ```

Verify CLI/auth/resources anytime:
```powershell
.\scripts\runpod\runpod_helper.ps1 check
```

---

## 3. GPU Selection in `EU-RO-1` (Secure Cloud)

RocketSim PPO training uses modest VRAM (16–24 GB is ample) and benefits from fast single-GPU throughput plus CPU cores for C++20 `sim_core` rollouts. Always check live stock before provisioning (`.\bin\runpodctl.exe gpu list` / `datacenter list`):

| GPU ID (`--gpu-id`) | VRAM | Secure Rate | Notes |
| --- | --- | --- | --- |
| `NVIDIA RTX 2000 Ada Generation` | 16 GB | \$0.24/hr | Lowest-cost dev/smoke-test GPU when in stock |
| `NVIDIA RTX PRO 4000 Blackwell` | 24 GB | \$0.57/hr | Good mid-cost 24 GB Secure option |
| `NVIDIA L4` | 24 GB | \$0.69/hr | Solid 24 GB Secure option |
| `NVIDIA RTX PRO 4500 Blackwell` | 32 GB | \$0.72/hr | Tested working; good stock in `EU-RO-1` |
| `NVIDIA GeForce RTX 4090` | 24 GB | \$0.89/hr | High throughput for larger PPO batches |
| `NVIDIA GeForce RTX 5090` | 32 GB | \$1.39/hr | Top single-GPU throughput |

> **CPU sizing note for `sim_core`:** On-pod `nproc` reflects container cgroup CPU allocation (e.g., `8` vCPUs observed on the `RTX PRO 4500` mount-test pod even when host metadata reported more). Always size RocketSim rollout worker threads from `nproc` / `os.sched_getaffinity(0)` rather than hardcoding high thread counts.

---

## 4. Standard Pod Workflow

Helper scripts live in `scripts/runpod/`:
- `scripts/runpod/runpod_helper.ps1` — Windows CLI wrapper (defaults to volume `xhyw9g8dbn`, DC `EU-RO-1`, image `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404`)
- `scripts/runpod/bootstrap_pod.sh` — Idempotent on-pod C++20 + Python dependency bootstrap

### Step-by-step
```powershell
# 1. Check live GPU availability in EU-RO-1
.\scripts\runpod\runpod_helper.ps1 datacenters

# 2. Launch a pod attached to xhyw9g8dbn at /workspace (waits until SSH is reachable)
.\scripts\runpod\runpod_helper.ps1 create-pod -GpuId "NVIDIA RTX PRO 4500 Blackwell"

# 3. Get SSH host & port (also printed in step 2 JSON under .ssh)
.\scripts\runpod\runpod_helper.ps1 ssh-info -PodId <pod-id>

# 4. Sync local agudo2 repo -> /workspace/agudo2 (excludes .git, .env, bin, build, runs, checkpoints)
.\scripts\runpod\runpod_helper.ps1 sync -SshHost <host> -SshPort <port>

# 5. Bootstrap C++20 toolchain (g++, cmake, ninja) + Python deps + build sim_core
.\scripts\runpod\runpod_helper.ps1 bootstrap -SshHost <host> -SshPort <port>
```

### Running Long Training Jobs Over SSH
- **Never run training directly in a foreground SSH command** — closing SSH sends `SIGHUP` and kills the job.
- Launch detached inside `tmux` or with `setsid ... < /dev/null &`, logging to `/workspace/runs/`:
  ```bash
  ssh -i ~/.ssh/id_ed25519_runpod_step_editx -o StrictHostKeyChecking=no -p <port> root@<host> \
    'setsid bash -c "cd /workspace/agudo2 && python3 -u <train_cmd>" > /workspace/runs/train.log 2>&1 < /dev/null &'
  ```
- Poll progress in a separate SSH call:
  ```bash
  ssh -i ~/.ssh/id_ed25519_runpod_step_editx -p <port> root@<host> 'tail -n 40 /workspace/runs/train.log'
  ```

### Teardown (Required After Every Session)
```powershell
# Delete (terminate) the pod — /workspace network volume data persists
.\scripts\runpod\runpod_helper.ps1 delete-pod -PodId <pod-id>

# Confirm 0 running pods and $0/hr active compute spend
.\bin\runpodctl.exe pod list
.\bin\runpodctl.exe user
```

---

## 5. Critical On-Pod Rules & Gotchas for Agents

1. **Use the template's system Python (do NOT create a bare `venv`/`uv venv`):** `runpod/pytorch:...` ships CUDA-enabled PyTorch in system Python. Creating a fresh venv hides system `torch` and forces multi-GB reinstalls. `bootstrap_pod.sh` installs missing deps (`numpy`, `pyyaml`, `nanobind`, `pytest`, `ruff`) with `pip install --break-system-packages` so pre-installed CUDA `torch` is preserved.
2. **Pod `--env` variables are NOT present in SSH shells:** Runpod injects creation `--env` vars into PID 1 only. Pass any runtime env vars explicitly when invoking commands over SSH.
3. **Ports must be declared at pod creation:** `runpod_helper.ps1 create-pod` exposes `8888/http,6006/http,22/tcp` (Jupyter, TensorBoard, SSH). Bind web services to `0.0.0.0` to reach them via `https://<pod-id>-<port>.proxy.runpod.net`.
4. **Delete, don't just stop, finished pods:** Stopped pods can still incur container/volume disk charges; terminating the pod brings compute billing to \$0/hr while everything in `/workspace` stays safely on network volume `xhyw9g8dbn`.
5. **Run `runpodctl` and `ssh` outside read-only sandboxes:** On Windows, `runpodctl.exe` reads `C:\Users\jneve\.runpod\config.toml` and calls the Runpod API over the network.
