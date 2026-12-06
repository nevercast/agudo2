# Chronos v2.1 (KingJake/ChronosV2.1.1)

- **Author:** KingJake (`KingJake3113`)
- **Source Repository:** https://github.com/KingJake3113/Chronos (via `RLBot/botpack` submodule `Botpack/Chronos`)
- **Pinned Commit:** `4f8fdd27e4802d977b33b9ade4759ff6aeaca5aa`
- **Training Lineage:** 125B steps, GigaLearnCPP / GGLBot, multi-mode (`1v1`, `2v2`, `3v3`)
- **License:** No root LICENSE file in upstream repository; retained strictly for private offline evaluation, teacher-student distillation, and local benchmarking.

## Checksums (SHA-256)

- `shared_head.lt` (`4,580,995` bytes): `e0aac68af61c43c30b78a036466e9199fe10735e2006cbb5f080e81d6caf1640`
- `policy.lt` (`10,726,925` bytes): `cb4e93c281cc89bf5635a6c1c20d7de55f70667b9f744faac4be014f2cc72360`

## Observed Contract (`src/RLBotMain.cpp`)

- **Obs Builder:** `RLGC::AdvancedObsPadded(maxPlayers=3, enableBallPrediction=false)` → **225** scalar features (`9` ball + `8` prevAction + `34` boost pads + `29` self + `2*29` padded teammates + `3*29` padded opponents), with exact X-mirroring when `InvertPhys(self).pos.x > 0`.
- **Action Parser:** `RLGC::DefaultAction(mirrorActionsX=true)` → **90** masked discrete actions, deterministic argmax (`tick_skip = 8`, `action_delay = 7`, 15 Hz).
- **Shared Head:** `225 -> 960 -> 960` (`LayerNorm + ReLU`, no output layer).
- **Policy Head:** `960 -> 960 -> 800 -> 640 -> 640 -> 90` (`LayerNorm + ReLU`).
