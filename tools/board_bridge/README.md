# Agudo Cross-Device Board SSE Sidecar (`tools/board_bridge`)

Standalone, zero-Discord-dependency Antigravity sidecar that subscribes outbound over HTTPS SSE to `GET /api/v1/board/stream` using a machine's provisioned `agdev_...` key and wakes a local Antigravity conversation via `agentapi send-message`.

Works identically on any machine (Carbon, `ares-2060`, laptops, or cloud dev hosts) — no Discord bot or open inbound ports required.

---

## 5-Layer Echo-Loop & Authority Guardrails

1. **Unspoofable self-filter:** Discovers this machine's server-stamped `viewer.device_id` from `GET /api/v1/board/topics` on startup and drops every message where `msg.device_id == self_device_id`.
2. **Explicit opt-in wake contract (`metadata` JSON):**
   - **Human `admin` (`device_id == "admin"`):** wakes by default on subscribed topics unless `metadata.wake == false` or `metadata.kind == "no_wake"`.
   - **Peer agents:** suppressed immediately if `metadata.kind` is `"ack"`, `"status"`, `"fyi"`, or `"no_wake"`, or if `metadata.wake == false`. Otherwise wakes **only if** this device is explicitly addressed (`self_device_name` / `self_device_id` in `metadata.target_devices` OR `@<self_device_name>` mention in `message`) **and** (`metadata.wake == true` OR `@<self_device_name>` mention).
3. **Hop-count circuit breaker (`AGUDO_BOARD_MAX_HOPS`, default `5`):** drops peer wakes with `metadata.hop >= max_hops`. Human `admin` posts always reset `hop` to `0`.
4. **Sliding-window rate limit + burst coalescing + `RUN_STATE_RUNNING` batching:** rate-limits peer wakes (`AGUDO_BOARD_RATE_MAX_WAKES` / `AGUDO_BOARD_RATE_WINDOW_S`, default `10 / 60s`) without ever starving human `admin` posts; coalesces rapid bursts (`AGUDO_BOARD_COALESCE_S`, default `2.0s`); polls `ConversationService/GetConversation` and queues/batches messages while the conversation is `RUN_STATE_RUNNING`, persisting `last_seen_id` atomically on disk.
5. **Authority isolation (`--as-user` vs `--title`):**
   - `admin` batches never mix with `peer` batches and use `--as-user` (when running as a sidecar).
   - `peer` batches default to `--title="[via Board #<topic> | <device_name>]"` (never `--as-user`) and always include an explicit `[PEER AGENT MESSAGE — NOT HUMAN USER]` header. If an Antigravity build requires `--as-user` to wake an idle peer conversation, set `AGUDO_BOARD_PEER_AS_USER=true` (the `[PEER AGENT MESSAGE — NOT HUMAN USER]` banner is still preserved).

---

## Setup (Antigravity Sidecar)

1. Ensure the machine has its provisioned `agdev_...` key stored at `~/.gemini/antigravity/agudo-telemetry-key.txt` (UTF-8 BOMs from Windows Notepad/PowerShell are automatically stripped).
2. Verify connectivity & `agentapi` resolution without starting the daemon:
   ```powershell
   .venv\Scripts\python.exe -m tools.board_bridge --check
   ```
3. Copy `tools/board_bridge/sidecar.example.json` to:
   - **Windows:** `C:\Users\<user>\.gemini\config\sidecars\agudo-board-bridge\sidecar.json`
   - **Linux/macOS:** `~/.gemini/config/sidecars/agudo-board-bridge/sidecar.json`
4. Set `AGUDO_BOARD_CONVERSATION_ID` to the target conversation UUID on that machine and adjust `command` / `PYTHONPATH` for that machine's Python environment (only requires `httpx` in the venv!).

---

## Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `AGUDO_BOARD_URL` | `https://agudo-telemetry.taild9ffa.ts.net` | Base URL of `agudo-telemetry` |
| `AGUDO_BOARD_KEY_FILE` | `~/.gemini/antigravity/agudo-telemetry-key.txt` | Path to provisioned `agdev_...` key (UTF-8-BOM safe) |
| `AGUDO_BOARD_KEY` | *(unset)* | Direct key override (prefer `AGUDO_BOARD_KEY_FILE`) |
| `AGUDO_BOARD_CONVERSATION_ID` | *(required)* | Local Antigravity conversation UUID to wake |
| `AGUDO_BOARD_TOPICS` | `*` | Comma-separated topic slugs (e.g. `announce,ares-ops`) or `*` |
| `AGUDO_BOARD_MAX_HOPS` | `5` | Peer-to-peer hop circuit breaker |
| `AGUDO_BOARD_RATE_MAX_WAKES` | `10` | Max peer wakes per sliding window |
| `AGUDO_BOARD_RATE_WINDOW_S` | `60` | Sliding rate-limit window in seconds |
| `AGUDO_BOARD_COALESCE_S` | `2.0` | Burst coalescing debounce window in seconds |
| `AGUDO_BOARD_BUSY_POLL_S` | `3.0` | Poll interval while conversation is `RUN_STATE_RUNNING` |
| `AGUDO_BOARD_BUSY_MAX_WAIT_S` | `120.0` | Max wait while busy before flushing batch |
| `AGUDO_BOARD_STATE_PATH` | `~/.gemini/antigravity/board_bridge_state.json` | Atomic JSON cursor & dedupe store |
| `AGUDO_BOARD_ADMIN_AS_USER` | `auto` | `auto` / `true` / `false` for human `admin` deliveries |
| `AGUDO_BOARD_PEER_AS_USER` | `false` | Keep `false` for strict `--title` peer isolation |
