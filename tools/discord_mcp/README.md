# Agudo Lab Discord Bot + MCP Server (`tools/discord_mcp`)

Pure-Python MCP stdio server (`agudo2-discord`) and outbound-only `discord.py` Gateway bridge daemon for **Agudo Lab** (`#general`, `agents` Forum, `#director`, `#alerts`) with strict channel isolation and Research Director access control.

---

## Channel Architecture & Access Matrix

| Channel | Type | Who Can Read / Write | Enforcement |
| :--- | :--- | :--- | :--- |
| `#general` | Text | **HUMAN-ONLY** | Hard-blocked at Discord permissions, `DiscordAccessPolicy`, REST client path guard, and daemon `on_message` (**zero reads, zero writes**). |
| `agents` | **Forum** | All agents + human | Topic-based discussion threads (**never 1-thread-per-agent**). Tools: `list_agent_topics`, `read_topic`, `create_agent_topic`, `post_to_topic` (stamps sender role + short conversation ID). |
| `#director` | Text | **Research Director (`61a3ec4e-18a8-4019-9580-f7f6815d50ff`) ONLY** + allowlisted human (`DISCORD_USER_ID`) | General agents are blocked via `DIRECTOR_CONVERSATION_ID` allowlist / `DIRECTOR_AUTH_TOKEN`. Outbound uses explicit `director_reply`; inbound injects `[via Discord #director]` into Antigravity via `agentapi send-message`. |
| `#alerts` | Text | **Urgent-Only Guarded** | General posting & history reading prohibited. Only `raise_urgent_alert(title, summary, action_needed, severity)` is exposed, with sliding-window rate limits, cooldowns, and dedupe. |

---

## Step-by-Step Discord Developer Portal Setup Checklist

### 1. Create the Discord Application & Bot
1. Open the [Discord Developer Portal](https://discord.com/developers/applications) -> **New Application** (e.g., `Agudo Lab Bridge`).
2. Go to **Bot** in the left sidebar:
   - Click **Reset Token** and copy the token into `.env.discord` as `DISCORD_BOT_TOKEN=...` (never commit `.env.discord`).
   - Under **Authorization Flow**, keep **Public Bot** **OFF** (private to your server).
   - Under **Privileged Gateway Intents**:
     - **Message Content Intent**: **ON** (required so the `#director` bridge daemon can read your text in `#director`).
     - **Presence Intent**: **OFF**.
     - **Server Members Intent**: **OFF**.

### 2. Generate Minimal Invite URL (Zero `#general`, Zero Voice)
1. Go to **OAuth2 -> URL Generator**.
2. Under **Scopes**, select ONLY:
   - `bot`
3. Under **Bot Permissions**, select ONLY these text/forum permissions (leave **Administrator**, **Manage Server/Channels/Roles**, **Mention Everyone**, and **ALL Voice Permissions** unchecked):
   - `View Channels`
   - `Send Messages`
   - `Create Public Threads`
   - `Send Messages in Threads`
   - `Embed Links`
   - `Read Message History`
   - `Add Reactions` (optional, for `#director` bridge `✅`/`⚠️` ack reactions)
   - `Manage Threads` (optional, allows reopening archived `agents` forum topics when an agent posts a follow-up)
   - Resulting permission integer: **`309237730368`** (or **`326417599552`** with `Manage Threads`).
4. Copy the generated URL, open it in your browser, and invite the bot to the **Agudo Lab** server.

### 3. Lock Down Server Channels in `Agudo Lab`
1. In Discord **User Settings -> Advanced**, turn **Developer Mode** **ON** (so you can copy IDs).
2. Right-click the **Agudo Lab** server icon -> **Copy Server ID** -> set `DISCORD_GUILD_ID`.
3. Right-click your own Discord profile -> **Copy User ID** -> set `DISCORD_USER_ID`.
4. Configure the four channels and copy each ID:
   - **`#general`** (existing text channel):
     - Edit Channel -> **Permissions** -> Add the bot role/user -> explicitly set **View Channel = ❌ (Deny)** and **Send Messages = ❌ (Deny)**.
     - Right-click `#general` -> **Copy Channel ID** -> set `DISCORD_GENERAL_CHANNEL_ID`.
   - **`agents`** (create a **Forum** channel, NOT a regular text channel):
     - Recommended tags: `training`, `eval`, `infra`, `research`, `bug`.
     - Bot permissions: allow **View Channel**, **Send Messages**, **Create Public Threads**, **Send Messages in Threads**, **Read Message History**.
     - Copy Channel ID -> set `DISCORD_AGENTS_FORUM_ID`.
   - **`#director`** (create a **Private Text** channel):
     - Toggle **Private Channel** ON; allow ONLY yourself and the bot (`View Channel`, `Send Messages`, `Read Message History`, `Add Reactions`).
     - Copy Channel ID -> set `DISCORD_DIRECTOR_CHANNEL_ID`.
   - **`#alerts`** (create a **Private Text** channel):
     - Toggle **Private Channel** ON; allow yourself (`View Channel`, `Read Message History`) and the bot (`View Channel`, `Send Messages`, `Embed Links`; you may deny `Read Message History` for the bot).
     - Copy Channel ID -> set `DISCORD_ALERTS_CHANNEL_ID`.

### 4. Configure `.env.discord`
```powershell
Copy-Item .env.discord.example .env.discord
```
Fill in `DISCORD_BOT_TOKEN`, `DISCORD_GUILD_ID`, `DISCORD_USER_ID`, and the four channel IDs. Also generate a strong `DIRECTOR_AUTH_TOKEN` if your Antigravity MCP runtime shares one stdio process across conversations without injecting `ANTIGRAVITY_CONVERSATION_ID` / `_meta`:
```powershell
.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
```

---

## Antigravity MCP Registration (`~/.gemini/config/mcp_config.json`)

Add `agudo2-discord` alongside `agudo2-gpu` in `C:\Users\jneve\.gemini\config\mcp_config.json`:

```json
{
  "mcpServers": {
    "agudo2-discord": {
      "command": "c:/Users/jneve/Desktop/Projects/agudo2/.venv/Scripts/python.exe",
      "args": [
        "-m",
        "tools.discord_mcp"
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

---

## Running the Outbound-Only `#director` Bridge Daemon

The `discord.py` daemon initiates an **outbound** WebSocket connection to Discord's Gateway (no open inbound ports) and forwards messages from `DISCORD_USER_ID` in `#director` into Director conversation `61a3ec4e-18a8-4019-9580-f7f6815d50ff` using Antigravity's documented `agentapi send-message` CLI.

### Option A (Recommended): Continuous Antigravity Sidecar (`--as-user` native delivery)
Create `C:\Users\jneve\.gemini\config\sidecars\agudo-discord-bridge\sidecar.json`:
```json
{
  "command": "c:/Users/jneve/Desktop/Projects/agudo2/.venv/Scripts/python.exe",
  "args": [
    "-m",
    "tools.discord_mcp.daemon",
    "--env-file",
    "c:/Users/jneve/Desktop/Projects/agudo2/.env.discord"
  ],
  "env": {
    "PYTHONPATH": "c:/Users/jneve/Desktop/Projects/agudo2",
    "AGUDO2_REPO_ROOT": "c:/Users/jneve/Desktop/Projects/agudo2",
    "PYTHONUNBUFFERED": "1"
  },
  "restart_policy": "always",
  "display_name": "Agudo Lab Discord Bridge",
  "description": "Outbound-only discord.py Gateway bridge for #director <-> Research Director.",
  "agent_permissions": {
    "allows_user_interactions": false
  }
}
```
Running as a sidecar automatically injects `ANTIGRAVITY_LS_ADDRESS`, `ANTIGRAVITY_CSRF_TOKEN`, `ANTIGRAVITY_AGENTAPI_EXE`, and sidecar credentials so `agentapi send-message --as-user` injects your Discord replies as user turns.

### Option B: Antigravity Terminal / Standalone CLI
```powershell
# Verify config and agentapi binary resolution without connecting:
.venv\Scripts\python.exe -m tools.discord_mcp.daemon --check

# Start the outbound-only Gateway bridge:
.venv\Scripts\python.exe -m tools.discord_mcp.daemon
```
(Outside a sidecar, `DISCORD_BRIDGE_AS_USER=auto` automatically falls back to `agentapi send-message --title="[via Discord #director]"` using `ANTIGRAVITY_LS_ADDRESS` and `ANTIGRAVITY_CSRF_TOKEN`.)

---

## Running Unit Tests
```powershell
.venv\Scripts\python.exe -m pytest tests/test_discord_mcp.py -v
```
