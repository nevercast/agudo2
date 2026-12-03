#!/usr/bin/env python3
"""Day-1 Dummy Throughput Benchmark for agudo2.

Validates the zero-copy pinned interface, double-buffered SimGroups, CUDA-graphed
EntityTx2M inference on a high-priority stream, and concurrent dummy learn_stream
matmuls before implementing full PPO.

Exit gate target (RTX 4090 + 32-vCPU RunPod node):
    h2d_us + infer_us + gil_gap_us < env_wait_us  (~350k+ real overlapped Overall SPS)
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

# Ensure repo root is importable when invoked as `python scripts/bench_day1.py`.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from rl.config import BenchConfig, load_bench_config
from rl.models import ActorCriticEntityTx, sample_masked_gumbel_max
from sim_core import GroupBuffers, make_sim_group


class GroupInferenceSlot:
    """Static VRAM buffers + optional CUDA Graph for one arena group."""

    def __init__(
        self,
        cpu_buf: GroupBuffers,
        model: ActorCriticEntityTx,
        device: torch.device,
        use_bf16: bool,
        use_cuda_graph: bool,
        infer_stream: torch.cuda.Stream | None,
    ) -> None:
        self.cpu_buf = cpu_buf
        self.model = model
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if (use_bf16 and self.is_cuda) else torch.float32
        self.infer_stream = infer_stream
        self.graph: torch.cuda.CUDAGraph | None = None

        p_g = cpu_buf.entities.shape[0]
        e_cnt, e_dim = cpu_buf.entities.shape[1], cpu_buf.entities.shape[2]
        n_act = cpu_buf.action_mask.shape[1]

        self.gpu_entities_f32 = torch.empty((p_g, e_cnt, e_dim), dtype=torch.float32, device=device)
        self.gpu_entity_mask = torch.empty((p_g, e_cnt), dtype=torch.uint8, device=device)
        self.gpu_action_mask = torch.empty((p_g, n_act), dtype=torch.uint8, device=device)
        self.gpu_actions = torch.empty((p_g,), dtype=torch.int32, device=device)
        self.gpu_log_probs = torch.empty((p_g,), dtype=torch.float32, device=device)

        self.infer_done_event = torch.cuda.Event() if self.is_cuda else None
        self.h2d_start_event = torch.cuda.Event(enable_timing=True) if self.is_cuda else None
        self.h2d_end_event = torch.cuda.Event(enable_timing=True) if self.is_cuda else None
        self.infer_end_event = torch.cuda.Event(enable_timing=True) if self.is_cuda else None

        if self.is_cuda and use_cuda_graph:
            self._capture_graph()

    @torch.no_grad()
    def _infer_body(self) -> None:
        entities = self.gpu_entities_f32.to(self.amp_dtype)
        logits = self.model.actor_logits(entities, self.gpu_entity_mask, self.gpu_action_mask)
        actions, log_probs = sample_masked_gumbel_max(logits)
        self.gpu_actions.copy_(actions)
        self.gpu_log_probs.copy_(log_probs)

    def _capture_graph(self) -> None:
        assert self.infer_stream is not None
        # Fill valid masks for warmup/capture
        self.gpu_entities_f32.zero_()
        self.gpu_entity_mask.fill_(1)
        self.gpu_action_mask.fill_(1)

        with torch.cuda.stream(self.infer_stream):
            for _ in range(3):
                self._infer_body()
        self.infer_stream.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.infer_stream):
            self._infer_body()
        self.infer_stream.synchronize()

    @torch.no_grad()
    def launch_h2d_and_infer(self) -> tuple[float, float]:
        """Launches H2D copy, model inference (CUDA-graphed on GPU), and D2H actions copy.

        Returns (h2d_us, infer_us) for CPU mode (GPU timings are read via CUDA events on sync).
        """
        if self.is_cuda:
            assert self.infer_stream is not None
            with torch.cuda.stream(self.infer_stream):
                self.h2d_start_event.record(self.infer_stream)
                self.gpu_entities_f32.copy_(self.cpu_buf.entities, non_blocking=True)
                self.gpu_entity_mask.copy_(self.cpu_buf.entity_mask, non_blocking=True)
                self.gpu_action_mask.copy_(self.cpu_buf.action_mask, non_blocking=True)
                self.h2d_end_event.record(self.infer_stream)

                if self.graph is not None:
                    self.graph.replay()
                else:
                    self._infer_body()

                # Copy ONLY int32 actions D2H (log_probs stay in VRAM!)
                self.cpu_buf.actions.copy_(self.gpu_actions, non_blocking=True)
                self.infer_end_event.record(self.infer_stream)
                self.infer_done_event.record(self.infer_stream)
            return 0.0, 0.0

        # CPU fallback path
        t0 = time.perf_counter_ns()
        self.gpu_entities_f32.copy_(self.cpu_buf.entities)
        self.gpu_entity_mask.copy_(self.cpu_buf.entity_mask)
        self.gpu_action_mask.copy_(self.cpu_buf.action_mask)
        t1 = time.perf_counter_ns()
        self._infer_body()
        self.cpu_buf.actions.copy_(self.gpu_actions)
        t2 = time.perf_counter_ns()
        return (t1 - t0) / 1e3, (t2 - t1) / 1e3

    def sync_actions(self) -> tuple[float, float]:
        """Event-only synchronization (NEVER calls torch.cuda.synchronize())."""
        if not self.is_cuda:
            return 0.0, 0.0
        self.infer_done_event.synchronize()
        h2d_us = self.h2d_start_event.elapsed_time(self.h2d_end_event) * 1000.0
        infer_us = self.h2d_end_event.elapsed_time(self.infer_end_event) * 1000.0
        return h2d_us, infer_us


class DummyLearnerThread:
    """Runs continuous dummy matmuls on a lower-priority CUDA stream to test overlap."""

    def __init__(
        self,
        device: torch.device,
        matmul_size: int,
        matmuls_per_iter: int,
        use_bf16: bool,
    ) -> None:
        self.device = device
        self.matmul_size = matmul_size
        self.matmuls_per_iter = matmuls_per_iter
        self.dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
        self.stop_event = threading.Event()
        self.iterations = 0
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        if self.device.type != "cuda":
            return
        self.thread = threading.Thread(target=self._run, name="dummy-learner", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        learn_stream = torch.cuda.Stream(device=self.device, priority=0)
        a = torch.randn((self.matmul_size, self.matmul_size), dtype=self.dtype, device=self.device)
        b = torch.randn((self.matmul_size, self.matmul_size), dtype=self.dtype, device=self.device)
        out = torch.empty_like(a)
        done_evt = torch.cuda.Event()

        while not self.stop_event.is_set():
            with torch.cuda.stream(learn_stream):
                for _ in range(self.matmuls_per_iter):
                    torch.mm(a, b, out=out)
                done_evt.record(learn_stream)
            # Event-only wait keeps GPU busy without flooding the command queue.
            done_evt.synchronize()
            self.iterations += 1
            # Yield briefly (~0.5ms) so dummy matmuls model realistic ~50% PPO learner duty cycle
            # rather than 100% synthetic GEMM starvation of the high-priority infer stream.
            time.sleep(0.0005)

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=5.0)


def run_benchmark(cfg: BenchConfig, device_override: str | None = None) -> dict[str, float]:
    if device_override:
        device = torch.device(device_override)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_cuda = device.type == "cuda"
    use_bf16 = cfg.model.use_bf16 and is_cuda
    if is_cuda:
        torch.set_float32_matmul_precision("high")

    torch.manual_seed(cfg.seed)
    if is_cuda:
        torch.cuda.manual_seed_all(cfg.seed)

    # Create double-buffered SimGroups (G0, G1)
    num_groups = cfg.sim.num_groups
    assert num_groups >= 1
    groups = []
    buffers = []
    threads_per_group = cfg.sim.num_threads_per_group
    if threads_per_group <= 0:
        cpu_cnt = os.cpu_count() or 1
        if hasattr(os, "sched_getaffinity"):
            cpu_cnt = min(cpu_cnt, len(os.sched_getaffinity(0)))
        # Respect Linux cgroup v2 CPU quota (e.g., RunPod container vCPU limit).
        cgroup_max = Path("/sys/fs/cgroup/cpu.max")
        if cgroup_max.exists():
            try:
                parts = cgroup_max.read_text(encoding="utf-8").strip().split()
                if len(parts) == 2 and parts[0] != "max":
                    quota_cpus = max(1, int(int(parts[0]) // int(parts[1])))
                    cpu_cnt = min(cpu_cnt, quota_cpus)
            except OSError:
                pass
        threads_per_group = max(1, min(cfg.sim.num_arenas_per_group, cpu_cnt // num_groups))

    for g in range(num_groups):
        grp, buf = make_sim_group(
            num_arenas=cfg.sim.num_arenas_per_group,
            team_size=cfg.sim.team_size,
            base_seed=cfg.seed + g * 1_000_003,
            num_threads=threads_per_group,
            tick_skip=cfg.sim.tick_skip,
            action_delay=cfg.sim.action_delay,
            no_touch_seconds=cfg.sim.no_touch_seconds,
            max_episode_seconds=cfg.sim.max_episode_seconds,
            collision_meshes_dir=cfg.sim.collision_meshes_dir,
            pin_threads=cfg.sim.pin_threads,
            thread_affinity_offset=g * threads_per_group,
            light_mem_weight=cfg.sim.light_mem_weight,
            pin_memory=is_cuda,
        )
        grp.reset_all()
        groups.append(grp)
        buffers.append(buf)

    total_arenas = sum(g.num_arenas for g in groups)
    total_players = sum(g.num_players for g in groups)

    model = ActorCriticEntityTx(cfg.model).to(device=device)
    if use_bf16:
        model.actor_trunk = model.actor_trunk.to(dtype=torch.bfloat16)
    model.eval()
    p_counts = model.parameter_counts()

    infer_stream = torch.cuda.Stream(device=device, priority=-1) if is_cuda else None
    slots = [
        GroupInferenceSlot(
            cpu_buf=buffers[g],
            model=model,
            device=device,
            use_bf16=use_bf16,
            use_cuda_graph=cfg.use_cuda_graph,
            infer_stream=infer_stream,
        )
        for g in range(num_groups)
    ]

    print(
        f"agudo2 Day-1 Benchmark | device={device} | bf16={use_bf16} | "
        f"cuda_graph={cfg.use_cuda_graph and is_cuda} | groups={num_groups} | "
        f"arenas={total_arenas} | players={total_players} (team_size={cfg.sim.team_size}) | "
        f"threads/group={threads_per_group} | actor_params={p_counts['actor']:,} | "
        f"critic_params={p_counts['critic']:,}"
    )

    learner = DummyLearnerThread(
        device=device,
        matmul_size=cfg.learner_matmul_size,
        matmuls_per_iter=cfg.learner_matmuls_per_step,
        use_bf16=use_bf16,
    )
    if cfg.simulate_learner_load and is_cuda:
        learner.start()

    # Zero-bubble ring-overlapped pipeline across double-buffered groups:
    # While group g finishes second_half (tick_skip - action_delay ticks),
    # group (g + 1) % G runs first_half (action_delay ticks) overlapped with GPU inference.
    second_half_in_flight = [False] * num_groups

    def step_pipeline_once() -> tuple[float, float, float, float, int]:
        env_wait_us = 0.0
        h2d_us = 0.0
        infer_us = 0.0
        gil_gap_us = 0.0
        total_boot = 0

        for g in range(num_groups):
            if second_half_in_flight[g]:
                t_s0 = time.perf_counter_ns()
                total_boot += groups[g].sync()
                t_s1 = time.perf_counter_ns()
                env_wait_us += (t_s1 - t_s0) / 1e3
                second_half_in_flight[g] = False

            t_disp0 = time.perf_counter_ns()
            groups[g].step_first_half_async()
            c_h2d, c_inf = slots[g].launch_h2d_and_infer()
            t_disp1 = time.perf_counter_ns()

            if is_cuda:
                gil_gap_us += (t_disp1 - t_disp0) / 1e3
            else:
                h2d_us += c_h2d
                infer_us += c_inf

            t_w0 = time.perf_counter_ns()
            g_h2d, g_inf = slots[g].sync_actions()
            if is_cuda:
                h2d_us += g_h2d
                infer_us += g_inf
            t_w1 = time.perf_counter_ns()
            groups[g].sync()
            t_w2 = time.perf_counter_ns()
            # env_wait_us measures residual CPU physics wait after GPU actions are ready
            # (plus second_half sync below). Pure physics ceiling = max(gpu_wait, env_wait).
            env_wait_us += (t_w2 - t_w1) / 1e3
            if not is_cuda:
                env_wait_us += (t_w1 - t_w0) / 1e3

            t_disp2 = time.perf_counter_ns()
            groups[g].step_second_half_async()
            t_disp3 = time.perf_counter_ns()
            if is_cuda:
                gil_gap_us += (t_disp3 - t_disp2) / 1e3
            second_half_in_flight[g] = True

        return env_wait_us, h2d_us, infer_us, gil_gap_us, total_boot

    try:
        # Warmup
        for _ in range(cfg.warmup_steps):
            step_pipeline_once()

        sum_env_wait = 0.0
        sum_h2d = 0.0
        sum_infer = 0.0
        sum_gil_gap = 0.0
        sum_boot = 0
        steps = 0

        t_start = time.perf_counter()
        deadline = t_start + cfg.duration_seconds
        while time.perf_counter() < deadline:
            ew, h2d, inf, gil, bc = step_pipeline_once()
            sum_env_wait += ew
            sum_h2d += h2d
            sum_infer += inf
            sum_gil_gap += gil
            sum_boot += bc
            steps += 1
        for g in range(num_groups):
            if second_half_in_flight[g]:
                sum_boot += groups[g].sync()
                second_half_in_flight[g] = False
        elapsed = time.perf_counter() - t_start
    finally:
        for g in range(num_groups):
            if second_half_in_flight[g]:
                groups[g].sync()
                second_half_in_flight[g] = False
        learner.stop()

    steps = max(steps, 1)
    env_wait_us = sum_env_wait / steps
    h2d_us = sum_h2d / steps
    infer_us = sum_infer / steps
    gil_gap_us = sum_gil_gap / steps
    step_total_us = (elapsed / steps) * 1e6
    overall_sps = (steps * total_players) / elapsed
    gpu_budget_us = h2d_us + infer_us + gil_gap_us
    overlap_gate_ok = gpu_budget_us < env_wait_us

    metrics = {
        "steps": float(steps),
        "elapsed_s": elapsed,
        "overall_sps": overall_sps,
        "step_total_us": step_total_us,
        "env_wait_us": env_wait_us,
        "h2d_us": h2d_us,
        "infer_us": infer_us,
        "gil_gap_us": gil_gap_us,
        "gpu_budget_us": gpu_budget_us,
        "boot_players_total": float(sum_boot),
        "dummy_learner_iters": float(learner.iterations),
        "overlap_gate_ok": float(overlap_gate_ok),
    }

    print(
        "\n--- Day-1 Benchmark Summary ---\n"
        f"  steps               : {steps:,} ({elapsed:.2f} s)\n"
        f"  overall_sps         : {overall_sps:,.0f} player-steps/sec\n"
        f"  step_total_us       : {step_total_us:,.1f} us/step\n"
        f"  env_wait_us         : {env_wait_us:,.1f} us\n"
        f"  h2d_us              : {h2d_us:,.1f} us\n"
        f"  infer_us            : {infer_us:,.1f} us\n"
        f"  gil_gap_us          : {gil_gap_us:,.1f} us\n"
        f"  h2d+infer+gil_us    : {gpu_budget_us:,.1f} us  (gate < env_wait_us: {'PASS' if overlap_gate_ok else 'CHECK'})\n"
        f"  boot_players_total  : {sum_boot:,}\n"
        f"  dummy_learner_iters : {learner.iterations:,}"
    )
    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="agudo2 Day-1 Dummy Throughput Benchmark")
    p.add_argument("--config", type=str, default=str(REPO_ROOT / "configs" / "day1_bench.yaml"))
    p.add_argument("--duration", type=float, default=None, help="Override duration_seconds")
    p.add_argument("--warmup", type=int, default=None, help="Override warmup_steps")
    p.add_argument("--arenas-per-group", type=int, default=None, help="Override sim.num_arenas_per_group")
    p.add_argument("--team-size", type=int, default=None, help="Override sim.team_size (1/2/3)")
    p.add_argument("--threads-per-group", type=int, default=None, help="Override sim.num_threads_per_group")
    p.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"], help="Force device")
    p.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture")
    p.add_argument("--no-learner-load", action="store_true", help="Disable dummy learn_stream matmuls")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_bench_config(args.config)
    if args.duration is not None:
        cfg.duration_seconds = args.duration
    if args.warmup is not None:
        cfg.warmup_steps = args.warmup
    if args.arenas_per_group is not None:
        cfg.sim.num_arenas_per_group = args.arenas_per_group
    if args.team_size is not None:
        cfg.sim.team_size = args.team_size
    if args.threads_per_group is not None:
        cfg.sim.num_threads_per_group = args.threads_per_group
    if args.no_cuda_graph:
        cfg.use_cuda_graph = False
    if args.no_learner_load:
        cfg.simulate_learner_load = False

    run_benchmark(cfg, device_override=args.device)


if __name__ == "__main__":
    main()
