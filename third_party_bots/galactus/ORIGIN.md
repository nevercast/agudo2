# GalactusV2 (External Benchmark Bot)

- **Upstream Repository:** `https://github.com/SoldierDoge/GalactusV2` (via official `RLBot/botpack` v5 submodule `Botpack/GalactusV2`)
- **Author:** `SoldierDoge`
- **Checkpoint:** `201349702397` (`201.35B` steps)
- **Modes:** Native `1v1`, `2v2`, `3v3` (`GalactusOBS(maxPlayers=3)` — `258` obs, `DefaultAction` `90` discrete actions, `tick_skip=8`, `action_delay=7`)
- **Architecture:** GigaLearnCPP MLP — `SHARED_HEAD.lt` (`258 -> 1024 -> 1024`, LayerNorm + LeakyReLU) + `POLICY.lt` (`1024 -> 1024 -> 1024 -> 1024 -> 1024 -> 90`, LayerNorm + LeakyReLU)
- **Usage in agudo2:** Compact pure-PyTorch RocketSim adapter (`rl.eval.bots.GalactusBot`) for evaluation Gauntlets and Match Player showcase.
