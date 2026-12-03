from __future__ import annotations

import torch

from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS


class RolloutSlot:
    """One slot of a ping-pong VRAM [T, P] rollout buffer.

    Collector writes into slot[active] while the 1-lag async learner consumes slot[1 - active].
    Observations are stored in `obs_dtype` (bfloat16 on CUDA -> ~423 MB for 102.4k steps);
    rewards, log_probs, and value targets stay fp32.
    """

    def __init__(
        self,
        steps: int,
        num_players: int,
        device: torch.device,
        *,
        use_bf16_obs: bool = True,
        initial_boot_capacity: int | None = None,
        action_dim: int = 1,
    ) -> None:
        self.steps = int(steps)
        self.num_players = int(num_players)
        self.action_dim = int(action_dim)
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.obs_dtype = torch.bfloat16 if (use_bf16_obs and self.is_cuda) else torch.float32

        t, p = self.steps, self.num_players
        self.entities = torch.empty((t, p, ENTITY_COUNT, ENTITY_DIM), dtype=self.obs_dtype, device=device)
        self.entity_mask = torch.empty((t, p, ENTITY_COUNT), dtype=torch.uint8, device=device)
        self.action_mask = torch.empty((t, p, NUM_ACTIONS), dtype=torch.uint8, device=device)
        act_shape = (t, p) if self.action_dim <= 1 else (t, p, self.action_dim)
        self.actions = torch.empty(act_shape, dtype=torch.int32, device=device)
        self.log_probs = torch.empty((t, p), dtype=torch.float32, device=device)
        self.rewards = torch.empty((t, p, 2), dtype=torch.float32, device=device)
        self.terminals = torch.empty((t, p), dtype=torch.int8, device=device)

        # Post-final-step observations for t = T - 1 horizon bootstrap
        self.horizon_entities = torch.empty((p, ENTITY_COUNT, ENTITY_DIM), dtype=self.obs_dtype, device=device)
        self.horizon_entity_mask = torch.empty((p, ENTITY_COUNT), dtype=torch.uint8, device=device)

        # Compact truncation bootstrap storage (pre-reset obs strictly for TERMINAL_TRUNCATED rows)
        cap = initial_boot_capacity if initial_boot_capacity is not None else max(4096, p * 4)
        self.boot_capacity = int(cap)
        self.boot_count = 0
        self.boot_t = torch.empty((cap,), dtype=torch.long, device=device)
        self.boot_p = torch.empty((cap,), dtype=torch.long, device=device)
        self.boot_entities = torch.empty((cap, ENTITY_COUNT, ENTITY_DIM), dtype=self.obs_dtype, device=device)
        self.boot_entity_mask = torch.empty((cap, ENTITY_COUNT), dtype=torch.uint8, device=device)

        # CPU staging for boot_t/boot_p (tiny int64 slice, zero sync)
        self._cpu_boot_t = torch.empty((p,), dtype=torch.long, pin_memory=self.is_cuda)
        self._cpu_boot_p = torch.empty((p,), dtype=torch.long, pin_memory=self.is_cuda)

    def reset(self) -> None:
        self.boot_count = 0

    def _ensure_boot_capacity(self, needed: int) -> None:
        if needed <= self.boot_capacity:
            return
        new_cap = max(needed, self.boot_capacity * 2)
        new_t = torch.empty((new_cap,), dtype=torch.long, device=self.device)
        new_p = torch.empty((new_cap,), dtype=torch.long, device=self.device)
        new_e = torch.empty((new_cap, ENTITY_COUNT, ENTITY_DIM), dtype=self.obs_dtype, device=self.device)
        new_m = torch.empty((new_cap, ENTITY_COUNT), dtype=torch.uint8, device=self.device)
        if self.boot_count > 0:
            n = self.boot_count
            new_t[:n].copy_(self.boot_t[:n])
            new_p[:n].copy_(self.boot_p[:n])
            new_e[:n].copy_(self.boot_entities[:n])
            new_m[:n].copy_(self.boot_entity_mask[:n])
        self.boot_t = new_t
        self.boot_p = new_p
        self.boot_entities = new_e
        self.boot_entity_mask = new_m
        self.boot_capacity = new_cap

    def write_obs_and_action(
        self,
        t: int,
        p_start: int,
        p_end: int,
        gpu_entities: torch.Tensor,
        gpu_entity_mask: torch.Tensor,
        gpu_action_mask: torch.Tensor,
        gpu_actions: torch.Tensor,
        gpu_log_probs: torch.Tensor,
    ) -> None:
        """GPU-to-GPU copy on the caller's active stream."""
        self.entities[t, p_start:p_end].copy_(gpu_entities.to(self.obs_dtype))
        self.entity_mask[t, p_start:p_end].copy_(gpu_entity_mask)
        self.action_mask[t, p_start:p_end].copy_(gpu_action_mask)
        self.actions[t, p_start:p_end].copy_(gpu_actions)
        self.log_probs[t, p_start:p_end].copy_(gpu_log_probs)

    def write_step_result(
        self,
        t: int,
        p_start: int,
        p_end: int,
        cpu_rewards: torch.Tensor,
        cpu_terminals: torch.Tensor,
        boot_count: int,
        cpu_boot_indices: torch.Tensor,
        cpu_boot_entities: torch.Tensor,
        cpu_boot_entity_mask: torch.Tensor,
    ) -> None:
        """H2D copy of rewards, terminals, and compact truncated bootstrap obs."""
        self.rewards[t, p_start:p_end].copy_(cpu_rewards, non_blocking=self.is_cuda)
        self.terminals[t, p_start:p_end].copy_(cpu_terminals, non_blocking=self.is_cuda)

        if boot_count > 0:
            dst_start = self.boot_count
            dst_end = dst_start + boot_count
            self._ensure_boot_capacity(dst_end)

            self._cpu_boot_t[:boot_count].fill_(t)
            self._cpu_boot_p[:boot_count].copy_(cpu_boot_indices[:boot_count].long())
            self._cpu_boot_p[:boot_count].add_(p_start)

            self.boot_t[dst_start:dst_end].copy_(self._cpu_boot_t[:boot_count], non_blocking=self.is_cuda)
            self.boot_p[dst_start:dst_end].copy_(self._cpu_boot_p[:boot_count], non_blocking=self.is_cuda)
            # Downcast fp32 pinned boot_entities -> obs_dtype on GPU
            boot_e_src = cpu_boot_entities[:boot_count]
            if self.is_cuda:
                self.boot_entities[dst_start:dst_end].copy_(
                    boot_e_src.to(device=self.device, non_blocking=True).to(self.obs_dtype)
                )
            else:
                self.boot_entities[dst_start:dst_end].copy_(boot_e_src.to(self.obs_dtype))
            self.boot_entity_mask[dst_start:dst_end].copy_(
                cpu_boot_entity_mask[:boot_count], non_blocking=self.is_cuda
            )
            self.boot_count = dst_end

    def write_horizon(
        self,
        p_start: int,
        p_end: int,
        cpu_entities: torch.Tensor,
        cpu_entity_mask: torch.Tensor,
    ) -> None:
        """Copy post-final-step observations for horizon bootstrap at t = T - 1."""
        if self.is_cuda:
            self.horizon_entities[p_start:p_end].copy_(
                cpu_entities.to(device=self.device, non_blocking=True).to(self.obs_dtype)
            )
        else:
            self.horizon_entities[p_start:p_end].copy_(cpu_entities.to(self.obs_dtype))
        self.horizon_entity_mask[p_start:p_end].copy_(cpu_entity_mask, non_blocking=self.is_cuda)

    def vram_bytes(self) -> int:
        tensors = [
            self.entities,
            self.entity_mask,
            self.action_mask,
            self.actions,
            self.log_probs,
            self.rewards,
            self.terminals,
            self.horizon_entities,
            self.horizon_entity_mask,
            self.boot_t,
            self.boot_p,
            self.boot_entities,
            self.boot_entity_mask,
        ]
        return sum(t.numel() * t.element_size() for t in tensors)
