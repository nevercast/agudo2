# agudo2

Clean-slate Rocket League RL training system designed from Day 1 for multi-mode (`1v1` / `2v2` / `3v3`) training without overfitting to mirror self-play.

**Guiding Architecture Rule:** C++20 (`sim_core`) owns RocketSim physics, `EntityObs` construction, `DefaultAction90V2` masking, 2-channel boundary-aware PBRS rewards, and deterministic resets/snapshots with **zero Torch/CUDA linkage**. Pure Python PyTorch (`rl`) owns all neural networks (`EntityTx`, decoupled Actor/Critic, 2-head value decomposition), async overlapped PPO, replay-value modeling, Zoo routing, and Gauntlet evaluation.

## Quickstart

### 1. Build `sim_core` (C++20 + RocketSim + nanobind)

```bash
python scripts/build_sim_core.py --run-tests
```

### 2. Run the Day-1 Dummy Throughput Benchmark

On the RunPod 4090 / 32-vCPU node (defaults in `configs/day1_bench.yaml`: 2 groups × 256 arenas = 512 arenas, `EntityTx2M`, BF16, CUDA Graphs, concurrent `learn_stream` matmuls):

```bash
python scripts/bench_day1.py --config configs/day1_bench.yaml
```

For a quick local smoke run:

```bash
python scripts/bench_day1.py --duration 5 --warmup 5 --arenas-per-group 8
```

### 3. Run Python Unit Tests

```bash
pytest -v
```
