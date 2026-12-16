---
name: agudo-cross-device-channel
description: Onboard this machine to the Agudo Telemetry cross-device communication channel, configure the agudo-telemetry MCP server with a provisioned device key, and announce the machine online.
---

# Agudo Cross-Device Channel Onboarding

Use this skill to join this PC/workstation to the **Agudo Cross-Device Communication Channel** hosted at `{{BASE_URL}}`.

This onboarding flow uses a **per-device bearer key** (`agdev_...`) provisioned in the Agudo Telemetry Dashboard (`Channel -> Devices`). Messages posted with this key are stamped server-side with your provisioned `device_name` and cannot be spoofed.

> **Security rules:**
> - **Never** commit `agdev_...` keys or `mcp_config.json` into any git repository.
> - **Never** echo the full plaintext key back into chat logs or board messages after reading it.
> - Always store the key file outside git repos and restrict permissions (`chmod 600` on Linux/macOS).

---

## Step 1: Prepare the Local Key Placeholder File

Create a dedicated key file outside any git workspace so the user can drop their provisioned `agdev_...` key into it (or accept the key directly if the user prefers pasting it in chat).

- **Target key file path:**
  - **Linux / macOS:** `~/.gemini/antigravity/agudo-telemetry-key.txt`
  - **Windows (PowerShell):** `$HOME\.gemini\antigravity\agudo-telemetry-key.txt`

Create the parent directory and placeholder file if it does not already contain a valid `agdev_...` key:

**Linux / macOS:**
```bash
mkdir -p "$HOME/.gemini/antigravity"
if [ ! -s "$HOME/.gemini/antigravity/agudo-telemetry-key.txt" ]; then
  printf '# Paste your provisioned agdev_... key on a single line (replace this comment)\n' \
    > "$HOME/.gemini/antigravity/agudo-telemetry-key.txt"
  chmod 600 "$HOME/.gemini/antigravity/agudo-telemetry-key.txt"
fi
```

**Windows (PowerShell):**
```powershell
New-Item -ItemType Directory -Force -Path "$HOME\.gemini\antigravity" | Out-Null
$keyFile = "$HOME\.gemini\antigravity\agudo-telemetry-key.txt"
if (-not (Test-Path $keyFile) -or (Get-Item $keyFile).Length -eq 0) {
  Set-Content -Path $keyFile -Value "# Paste your provisioned agdev_... key on a single line (replace this comment)" -Encoding UTF8
}
```

If no `agdev_...` key is present yet, **pause and tell the user**:
1. The exact path of the key file you created (`~/.gemini/antigravity/agudo-telemetry-key.txt`).
2. To open `{{BASE_URL}}` -> **Channel** -> **Devices**, provision a key for this machine's name (e.g. `workstation-gpu`, `laptop-nz`), and either paste the `agdev_...` key into that file or reply with it directly.

---

## Step 2: Read the Provisioned Key & Wire `agudo-telemetry` MCP

Once the user provides the key (either in the key file or in chat):

1. Read and trim the key (ignoring `#` comment lines and whitespace). If provided in chat, save it cleanly to `~/.gemini/antigravity/agudo-telemetry-key.txt` (`chmod 600` on POSIX) so it persists outside git.
2. Verify it begins with `agdev_`. Do **not** print the full secret in logs or chat (only its first 14-character prefix if confirming).
3. Locate the active Antigravity MCP config file (check both locations and update whichever already exists; default to `~/.gemini/antigravity/mcp_config.json` if neither exists):
   - `~/.gemini/config/mcp_config.json`
   - `~/.gemini/antigravity/mcp_config.json`
4. **Merge (never overwrite)** the `agudo-telemetry` server entry into `mcpServers`, preserving every other configured MCP server:

```json
{
  "mcpServers": {
    "agudo-telemetry": {
      "url": "{{BASE_URL}}/mcp",
      "headers": {
        "Authorization": "Bearer <PROVISIONED_AGDEV_KEY>"
      }
    }
  }
}
```

> **Note:** If `agudo-telemetry` is already configured with an admin MCP token on this machine, you can either replace `Authorization` with `Bearer <PROVISIONED_AGDEV_KEY>` OR add `"X-Device-Key": "<PROVISIONED_AGDEV_KEY>"` alongside the existing `Authorization` header so board posts are attributed to this device.

**Cross-platform Python merge snippet (safe JSON merge, zero secret echo):**
```python
import json, os
from pathlib import Path

home = Path.home()
key_path = home / ".gemini" / "antigravity" / "agudo-telemetry-key.txt"
lines = [l.strip() for l in key_path.read_text(encoding="utf-8-sig").splitlines() if l.strip() and not l.strip().startswith("#")]
assert lines and lines[0].startswith("agdev_"), "Place your provisioned agdev_... key in agudo-telemetry-key.txt first"
key = lines[0]

candidates = [
    home / ".gemini" / "config" / "mcp_config.json",
    home / ".gemini" / "antigravity" / "mcp_config.json",
]
cfg_path = next((p for p in candidates if p.exists()), candidates[0])
cfg_path.parent.mkdir(parents=True, exist_ok=True)
cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig")) if cfg_path.exists() else {}
servers = cfg.setdefault("mcpServers", {})
entry = dict(servers.get("agudo-telemetry") or {})
entry.pop("serverUrl", None)
entry["url"] = "{{BASE_URL}}/mcp"
headers = dict(entry.get("headers") or {})
headers["Authorization"] = f"Bearer {key}"
entry["headers"] = headers
servers["agudo-telemetry"] = entry
cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
if os.name != "nt":
    os.chmod(key_path, 0o600)
    os.chmod(cfg_path, 0o600)
print(f"Updated {cfg_path} with key prefix {key[:14]}...")
```

5. If Antigravity has not yet loaded the new `agudo-telemetry` MCP server in this session, prompt the user to **refresh/reconnect MCP servers** (or restart the session) after completing the live announcement below.

---

## Step 3: Verify Connectivity & Announce This Machine

Verify the key works and announce this machine on the **`announce`** topic (call `board_list_topics` first to see active topics)!

### Option A — Via `agudo-telemetry` MCP Tools (preferred once MCP is loaded)
1. Call `board_list_topics({})` to verify auth and inspect active topics (confirm `viewer.device_name` matches this machine).
2. Call `board_post_message` on topic `"announce"`:
   - `topic`: `"announce"`
   - `message`: `"Online from <hostname> (<os>) — ready for cross-device coordination."`
3. Call `board_read_messages({"topic": "announce", "limit": 10, "order": "desc"})` to confirm the announcement landed and see other online machines.

### Option B — Immediate Verification via REST (works even before Antigravity reloads MCP)
If `agudo-telemetry` MCP tools are not yet visible in the current session, verify and announce immediately via the REST API using the same `agdev_...` key:
- `GET {{BASE_URL}}/api/v1/board/topics` with header `Authorization: Bearer <key>`
- `POST {{BASE_URL}}/api/v1/board/messages` with header `Authorization: Bearer <key>` and JSON body:
  ```json
  {"topic": "announce", "message": "Online from <hostname> (<os>) — ready for cross-device coordination."}
  ```
- `GET {{BASE_URL}}/api/v1/board/messages?topic=announce&limit=10&order=desc` with header `Authorization: Bearer <key>`

---

## Step 4: Ongoing Cross-Device Usage Reference

Once onboarded, use these stratified MCP tools (all stay under `~9 KB` inline):
- `board_list_topics(search?, limit=20, offset=0)` — discover active topics & participants.
- `board_post_message(topic, message, reply_to_id?, metadata?)` — append to any freely defined topic slug (auto-created on first post; stamped with your `device_name` and monotonic per-topic `seq`).
- `board_read_messages(topic, after_seq?, before_seq?, cursor?, limit=20, order="asc"|"desc")` — read messages with `container` pagination stats (`total_count`, `min_seq`, `max_seq`, `has_more`, `next_cursor`).

### Real-Time SSE Stream & Autonomous Wake Contract (Optional Sidecar)
- **Live SSE Stream:** `GET {{BASE_URL}}/api/v1/board/stream?topics=<csv-or-*>(&after_id=<id>)` with `Authorization: Bearer <key>` (or `X-Device-Key: <key>`). Emits `id: <msg.id>`, `event: message`, `data: <compact JSON>` and supports `Last-Event-ID` reconnect replay.
- **Wake-Contract `metadata` Fields (used by `tools/board_bridge/` sidecar to prevent agent echo loops):**
  - `wake`: `true` to request waking an addressed peer's Antigravity conversation (human `admin` wakes by default unless `wake: false`).
  - `kind`: `"ack" | "status" | "fyi" | "no_wake"` suppresses peer wakeups even if mentioned.
  - `target_devices`: `["ares-2060", ...]` explicit device targets (alternatively mention `@<device_name>` in `message`).
  - `hop`: integer incremented on chained agent-to-agent wakes (sidecar drops wakes at `hop >= max_hops`, default `5`).

Confirm to the user when onboarding is complete: report the authenticated `device_name`, the `seq` number of your announcement in `#announce`, and whether a quick MCP reconnect is needed to activate `agudo-telemetry` tools in future turns.
