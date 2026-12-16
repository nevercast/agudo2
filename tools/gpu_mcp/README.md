# agudo2 Multi-Provider Timed-Lease GPU MCP Server (`tools/gpu_mcp`)

Pure-Python MCP stdio server for unattended GPU provisioning, timed leases with grace-period auto-reaping, and direct Paramiko SSH/SFTP operations across multiple cloud GPU providers (zero `ssh.exe`/`scp.exe` shell chains).

## Provider Plugin Architecture

Every provider implements `CloudProvider` (`tools/gpu_mcp/providers/base.py`) and registers into `ProviderRegistry` (`tools/gpu_mcp/providers/registry.py`):

| Provider | Name | API | Credentials |
| --- | --- | --- | --- |
| **RunPod** | `runpod` | GraphQL (`api.runpod.io/graphql`) | `RUNPOD_API_KEY` or `~/.runpod/config.toml` |
| **Vast.ai** | `vast` (aliases: `vast.ai`, `vastai`) | REST v0 (`console.vast.ai/api/v0`) | `VAST_API_KEY` / `VASTAI_API_KEY` or `~/.config/vastai/vast_api_key` (public `find_gpus` search works without a key) |
| **Future** (Clore.ai, etc.) | `<name>` | Implement `CloudProvider` under `providers/<name>.py` and register in `create_default_service()` | Provider-specific env/file |

## Auth & SSH Keys

- **RunPod API key**: `RUNPOD_API_KEY` or `~/.runpod/config.toml` (`apikey` / `api_key` / `key`). Never logged or returned.
- **Vast.ai API key**: `VAST_API_KEY` (or `VASTAI_API_KEY`) or `~/.config/vastai/vast_api_key` (or `~/.vast_api_key`). Never logged or returned.
- **SSH keys**: automatically discovers `~/.ssh/id_ed25519_runpod_step_editx` and `~/.runpod/ssh/runpodctl-ssh-key` (or `GPU_SSH_KEY_PATH` / `GPU_SSH_PUBKEY_PATH`):
  - **RunPod**: injected via `PUBLIC_KEY` env at deploy time.
  - **Vast.ai**: synced to account SSH keys (`POST /api/v0/ssh/`) and attached to newly created instances (`POST /api/v0/instances/{id}/ssh/`), preferring direct public port `22/tcp` mappings with proxy fallback.

## Timed Lease + Auto-Reaper Lifecycle

1. Compare prices across all providers: `find_gpus(provider="all", min_vcpu=16, gpu_prefs=["RTX 4090", "RTX 5090"])`.
2. Provision with an explicit lock:
   - Vast.ai (auto cheapest verified offer): `provision_pod(name="train", provider="vast", gpu_prefs=["RTX 4090"], min_vcpu=16, max_price_hr=0.50, lease_minutes=20)`
   - Vast.ai (exact offer ID): `provision_pod(name="train", provider="vast", offer_id="63501220", lease_minutes=20)`
   - RunPod: `provision_pod(name="train", provider="runpod", gpu_prefs=["RTX 4090"], min_vcpu=16, lease_minutes=20)`
3. Leases persist keyed by `<provider>:<pod_id>` in `tools/gpu_mcp/state.json` (gitignored). Subsequent calls (`sync_workspace`, `run_remote`, `launch_job`, `job_status`, `renew_lease`, `delete_pod`) auto-route by `pod_id` or accept explicit `provider=...` / `"<provider>:<pod_id>"`.
4. Background reaper runs every `12s` (`GPU_MCP_REAPER_INTERVAL_S`):
   - At **15, 10, and 5 minutes** before `lease_expires_at` (`GPU_MCP_WARNING_MINUTES`, default `15,10,5`): emits a `warning` MCP `notifications/message` (`LEASE EXPIRING SOON`) stating remaining lock time, expiry/collection deadline, and how to call `renew_lease`.
   - At `lease_expires_at`: emits a `warning` MCP `notifications/message` (`BORROWED TIME (grace period)`) tagged with `[<provider>]`.
   - At `grace_expires_at` (`lease_expires_at + grace_minutes`, default `5` min): terminates the instance on its owning provider, verifies deletion, removes the lease, and emits an `AUTO-TERMINATED` notification.

## Workspace Sync Filtering (`sync_workspace`)

`sync_workspace(pod_id, paths=..., exclude=..., use_gitignore=True)` prunes excluded directories before traversal and layers three filters:
1. **Built-in safety & build-artifact defaults**: `.git`, `.venv`, `runs`, `checkpoints`, `wandb`, `__pycache__`, `node_modules`, `build`, `target`, `sim_core/build`, `sim_core/v3/target`, `CMakeFiles`, `*.egg-info`, `cmake-build-*`, `.env*` (except `.env.example`), `tools/gpu_mcp/state.json*`, and compiled binaries (`*.pyd`, `*.so`, `*.dll`, `*.dylib`, `*.exe`, `*.lib`, `*.exp`, `*.o`, `*.obj`, `*.a`, `*.pdb`, `*.ilk`, `*.rlib`, `*.rmeta`, plus `.old`/`.bak`/`.manifest` wrappers).
2. **`.gitignore` & `.gpuignore`** (enabled by default via `use_gitignore=True`): loads root and nested `.gitignore`/`.gpuignore` rules (comments, trailing `/` dir rules, anchored `/path`, `**` globs, character classes, `!negation`).
3. **Per-call `exclude`** (e.g. `exclude=["tests/**", "*.bin"]`): optional gitignore-style patterns applied on top of defaults and ignore files.

## Antigravity Registration (`~/.gemini/config/mcp_config.json`)

```json
{
  "mcpServers": {
    "agudo2-gpu": {
      "command": "c:/Users/jneve/Desktop/Projects/agudo2/.venv/Scripts/python.exe",
      "args": [
        "-m",
        "tools.gpu_mcp"
      ],
      "env": {
        "PYTHONPATH": "c:/Users/jneve/Desktop/Projects/agudo2",
        "AGUDO2_REPO_ROOT": "c:/Users/jneve/Desktop/Projects/agudo2",
        "PYTHONUNBUFFERED": "1"
      }
    }
  }
}
```
