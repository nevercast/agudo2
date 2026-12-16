---
name: rlbot-v5-match-runner
description: >-
  Run automated Rocket League matches via RLBot v5 from the command line,
  automatically spinning up Rocket League + RLBotServer, saving `.replay` files,
  and shutting Rocket League down cleanly. Use when playing exhibition or
  mode-specific RLBot matches locally with agudo2 checkpoints or bot configs.
---

# RLBot v5 Automated CLI Match & Replay Runner

## Installed Local Environment
- **Server binary (`v5.0.1`):** `%LOCALAPPDATA%\RLBot5\bin\RLBotServer.exe`
- **Python client (`.venv`):** `c:\Users\jneve\Desktop\Projects\agudo2\.venv\Scripts\python.exe` (`rlbot==2.0.0b58`, `rlbot-flatbuffers==0.19.0`, `psutil==7.2.2`)
- **Runner script:** [run_rlbot_v5_match.py](file:///c:/Users/jneve/Desktop/Projects/agudo2/scripts/run_rlbot_v5_match.py)
- **Low-spec display config:** [TASystemSettings.ini](file:///C:/Users/jneve/Documents/My%20Games/Rocket%20League/TAGame/Config/TASystemSettings.ini) (`800x600` windowed, lowest quality, `CustomFPS=30`; original backed up to `TASystemSettings.ini.bak`)
- **Default replay folder:** `%USERPROFILE%\Documents\My Games\Rocket League\TAGame\Demos`

## Quick-Start PowerShell Commands

Validate config without launching Rocket League (`--dry-run`):
```powershell
c:\Users\jneve\Desktop\Projects\agudo2\.venv\Scripts\python.exe scripts/run_rlbot_v5_match.py `
  --blue ckpt:runs/tier2_ablations/checkpoints/t2_26_inoc `
  --orange psyonix:AllStar `
  --auto-save-replay --dry-run
```

Run a `1v1` checkpoint vs Psyonix `AllStar` (auto-saves `.replay`, copies to `out/`, kills Rocket League on finish):
```powershell
c:\Users\jneve\Desktop\Projects\agudo2\.venv\Scripts\python.exe scripts/run_rlbot_v5_match.py `
  --blue ckpt:runs/tier2_ablations/checkpoints/t2_26_inoc `
  --orange psyonix:AllStar `
  --replay-out-dir runs/rlbot_replays
```

Run a `2v2` mirror or `bot.toml` vs checkpoint match:
```powershell
c:\Users\jneve\Desktop\Projects\agudo2\.venv\Scripts\python.exe scripts/run_rlbot_v5_match.py `
  --blue ckpt:runs/tier2_ablations/checkpoints/t2_26_inoc `
  --blue ckpt:runs/tier2_ablations/checkpoints/t2_26_inoc `
  --orange bot:rlbot_bots/agudo2_gen5/exp/bot.toml `
  --orange bot:rlbot_bots/agudo2_gen5/exp/bot.toml `
  --mode Soccar --map Stadium_P --replay-out-dir runs/rlbot_replays
```

Run Hoops (`2v2`) or Dropshot (`3v3`):
```powershell
# Hoops
... --mode Hoops --map HoopsStadium_P --blue ... --blue ... --orange ... --orange ...
# Dropshot
... --mode Dropshot --map ShatterShot_P --blue ... --blue ... --blue ... --orange ... --orange ... --orange ...
```

## Operational Guardrails
- **Memory safety (`7.8 GB` laptop RAM):** Leave `--min-free-virt-gb 2.0` enabled so the runner aborts cleanly and shuts down Rocket League if system virtual commit headroom drops below `2.0 GB`. Keep Chrome/heavy apps closed when running `2v2`/`3v3`.
- **Replay flush wait:** Never kill `RocketLeague.exe` immediately on `MatchPhase.Ended`; the runner waits up to `--replay-wait-seconds 15` until the new `.replay` file size stabilizes in `Demos\` before tearing down `RLBotServer` and Rocket League.
- **Steam vs Epic/Legendary offline:** Default `--launcher Steam` needs Steam running (already `-silent` / minimal overhead). To run completely without Steam or Epic UI for extra RAM headroom on an Epic install, migrate/import with `legendary` and pass `--launcher Custom --launcher-arg legendary`.
- **Keep Rocket League open between back-to-back matches:** Pass `--keep-rl-open` on intermediate runs, and omit it on the final run so Rocket League terminates cleanly.
