# Ripple v1.1 ONNX Weights

- **Author:** Rolv (Rolv-Arild)
- **Source Repository:** https://github.com/Rolv-Arild/Ripple-RLBot
- **Pinned Commit:** `7ca4273a891ab1d04d001b48cb86f1bc8914aa85`
- **License:** CC BY-NC-SA 4.0 (see [LICENSE](LICENSE) in this directory)

## Checksums (SHA-256)

- `ripple-v1.1.onnx` (`4,566,846` bytes): `a083b57372c4330cda4a3adf397c3dee4ced2706b3ff40f39ef57d42d927ef24`
- `ripple-v1.1-bcm.onnx` (`4,566,844` bytes): `c2c11536cb74757775b81e7070e123a24307562ba2539a98dc1114233b48e360`

## Native Execution Parameters

- Decision cadence: `tick_skip = 4` (`30 Hz` on `120 Hz` RocketSim physics)
- Action queue: `(6, n_ctrl, 8)` FIFO (`24` ticks = `200 ms` reaction/planning queue, fed back into the network as `actions`)
- Action space: `276`-action lookup table (`RippleLookupAction([-1, 0, 0.5, 1], 5, 5, 16)`)
- Ball trajectory input: current ball + `+1s..+5s` RocketSim predictions (`6 x 9`)
