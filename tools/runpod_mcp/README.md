# agudo2 Local RunPod MCP Server (`tools/runpod_mcp`)

Pure-Python MCP stdio server for unattended RunPod GPU pod provisioning, timed leases with grace-period auto-reaping, and direct Paramiko SSH/SFTP operations (zero `ssh.exe`/`scp.exe` shell chains).

## Dependencies

Installed in `agudo2/.venv`:
- `mcp>=2.0` (`MCPServer`, stdio transport)
- `paramiko>=3.4` (pure Python SSH + SFTP)
- `httpx>=0.27` (async GraphQL client)

To install into a fresh venv:
```powershell
uv pip install --python .\.venv\Scripts\python.exe -e ".[mcp]"
```

## Auth & SSH Keys

- **RunPod API key**: read from `RUNPOD_API_KEY` env var or `~/.runpod/config.toml` (`apikey` / `api_key` / `key`). Never logged or returned.
- **SSH keys**: automatically discovers `~/.ssh/id_ed25519_runpod_step_editx` and `~/.runpod/ssh/runpodctl-ssh-key` (or `RUNPOD_SSH_KEY_PATH` / `RUNPOD_SSH_PUBKEY_PATH`), injecting public keys on `provision_pod`.

## Timed Lease + Auto-Reaper Lifecycle

1. `provision_pod(name="...", lease_minutes=20)` creates a pod (enforcing `minVcpuCount >= min_vcpu`) and records a persistent lease in `tools/runpod_mcp/state.json` (gitignored).
2. A background asyncio reaper runs every `12s` (`RUNPOD_MCP_REAPER_INTERVAL_S`):
   - At `lease_expires_at`: emits a `warning` MCP `notifications/message` ("BORROWED TIME (grace period)") with `grace_expires_at`.
   - At `grace_expires_at` (`lease_expires_at + grace_minutes`, default `5` min): unconditionally terminates the pod via GraphQL `podTerminate`, verifies deletion, cleans up state, and emits a confirmation MCP notification.
3. Call `renew_lease(pod_id, lease_minutes=20)` or `renew_lease(pod_id, add_minutes=15)` before expiry, or `delete_pod(pod_id)` when finished.
4. Pre-existing pods can be adopted under lease protection with `attach_lease(pod_id, lease_minutes=20)`.

## Antigravity Registration (`~/.gemini/config/mcp_config.json`)

```json
{
  "mcpServers": {
    "agudo2-runpod": {
      "command": "c:/Users/jneve/Desktop/Projects/agudo2/.venv/Scripts/python.exe",
      "args": [
        "-m",
        "tools.runpod_mcp"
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
