from __future__ import annotations

import torch

from rl.models.entity_tx import NUM_DYNAMIC_TOKENS, PAD_FEATURE_DIM
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, NUM_BOOST_PADS


class RolloutSlot:
    """One slot of a ping-pong VRAM [T, P] rollout buffer.

    Collector writes into slot[active] while the 1-lag async learner consumes slot[1 - active].
    When `compact_obs=True` (used by AsyncPPORunner):
      - Stores observations stripped of the 34x15 dead boost-pad zero columns as contiguous
        `dyn_entities [T, P_active, 8, 26]` + `pad_entities [T, P_active, 34, 11]` (-46.7% bytes)
        and `entity_mask [T, P_active, 8]` (-81% bytes).
      - Uses flat backing storage viewed to `[T, P_active, ...]` on `reset(active_players=...)`,
        so League pre-filtering to `P_train < P_total` is zero-copy and contiguous!
    When `compact_obs=False` (default, backward-compatible with direct unit tests):
      - Preserves the legacy full `[T, P, 42, 26]` `entities` / `horizon_entities` / `boot_entities` layout.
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
        compact_obs: bool = False,
    ) -> None:
        self.steps = int(steps)
        self.num_players = int(num_players)
        self.active_players = self.num_players
        self.action_dim = int(action_dim)
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.compact_obs = bool(compact_obs)
        self.obs_dtype = torch.bfloat16 if (use_bf16_obs and self.is_cuda) else torch.float32

        t, p = self.steps, self.num_players
        n_max = t * p
        cap = initial_boot_capacity if initial_boot_capacity is not None else max(4096, p * 4)
        self.boot_capacity = int(cap)
        self.boot_count = 0

        if self.compact_obs:
            self._dyn_buf = torch.empty((n_max, NUM_DYNAMIC_TOKENS, ENTITY_DIM), dtype=self.obs_dtype, device=device)
            self._pad_buf = torch.empty((n_max, NUM_BOOST_PADS, PAD_FEATURE_DIM), dtype=self.obs_dtype, device=device)
            self._emask_buf = torch.empty((n_max, NUM_DYNAMIC_TOKENS), dtype=torch.uint8, device=device)
            self._amask_buf = torch.empty((n_max, NUM_ACTIONS), dtype=torch.uint8, device=device)
            act_flat = (n_max,) if self.action_dim <= 1 else (n_max, self.action_dim)
            self._act_buf = torch.empty(act_flat, dtype=torch.int32, device=device)
            self._lp_buf = torch.empty((n_max,), dtype=torch.float32, device=device)
            self._rew_buf = torch.empty((n_max, 2), dtype=torch.float32, device=device)
            self._term_buf = torch.empty((n_max,), dtype=torch.int8, device=device)

            self._horizon_dyn_buf = torch.empty((p, NUM_DYNAMIC_TOKENS, ENTITY_DIM), dtype=self.obs_dtype, device=device)
            self._horizon_pad_buf = torch.empty((p, NUM_BOOST_PADS, PAD_FEATURE_DIM), dtype=self.obs_dtype, device=device)
            self._horizon_emask_buf = torch.empty((p, NUM_DYNAMIC_TOKENS), dtype=torch.uint8, device=device)

            self.boot_t = torch.empty((cap,), dtype=torch.long, device=device)
            self.boot_p = torch.empty((cap,), dtype=torch.long, device=device)
            self.boot_dyn = torch.empty((cap, NUM_DYNAMIC_TOKENS, ENTITY_DIM), dtype=self.obs_dtype, device=device)
            self.boot_pad = torch.empty((cap, NUM_BOOST_PADS, PAD_FEATURE_DIM), dtype=self.obs_dtype, device=device)
            self.boot_entity_mask = torch.empty((cap, NUM_DYNAMIC_TOKENS), dtype=torch.uint8, device=device)

            # Unused legacy attributes kept as None for clarity
            self.entities = None
            self.horizon_entities = None
            self.boot_entities = None
            self._bind_compact_views(p)
        else:
            self.entities = torch.empty((t, p, ENTITY_COUNT, ENTITY_DIM), dtype=self.obs_dtype, device=device)
            self.entity_mask = torch.empty((t, p, ENTITY_COUNT), dtype=torch.uint8, device=device)
            self.action_mask = torch.empty((t, p, NUM_ACTIONS), dtype=torch.uint8, device=device)
            act_shape = (t, p) if self.action_dim <= 1 else (t, p, self.action_dim)
            self.actions = torch.empty(act_shape, dtype=torch.int32, device=device)
            self.log_probs = torch.empty((t, p), dtype=torch.float32, device=device)
            self.rewards = torch.empty((t, p, 2), dtype=torch.float32, device=device)
            self.terminals = torch.empty((t, p), dtype=torch.int8, device=device)

            self.horizon_entities = torch.empty((p, ENTITY_COUNT, ENTITY_DIM), dtype=self.obs_dtype, device=device)
            self.horizon_entity_mask = torch.empty((p, ENTITY_COUNT), dtype=torch.uint8, device=device)

            self.boot_t = torch.empty((cap,), dtype=torch.long, device=device)
            self.boot_p = torch.empty((cap,), dtype=torch.long, device=device)
            self.boot_entities = torch.empty((cap, ENTITY_COUNT, ENTITY_DIM), dtype=self.obs_dtype, device=device)
            self.boot_entity_mask = torch.empty((cap, ENTITY_COUNT), dtype=torch.uint8, device=device)

            self.dyn_entities = None
            self.pad_entities = None
            self.horizon_dyn = None
            self.horizon_pad = None
            self.boot_dyn = None
            self.boot_pad = None

        # Pinned CPU staging for boot_t / boot_p + optional step-level filtered rewards/terminals
        # Sized for full `num_players` per step so multi-group all_par writes never race on DMA.
        self._cpu_boot_t = torch.empty((p,), dtype=torch.long, pin_memory=self.is_cuda)
        self._cpu_boot_p = torch.empty((p,), dtype=torch.long, pin_memory=self.is_cuda)
        self._cpu_boot_cursor = 0
        self._cpu_rew_stage = torch.empty((p, 2), dtype=torch.float32, pin_memory=self.is_cuda)
        self._cpu_term_stage = torch.empty((p,), dtype=torch.int8, pin_memory=self.is_cuda)

    def _bind_compact_views(self, p_active: int) -> None:
        t = self.steps
        n = t * p_active
        self.active_players = p_active
        self.dyn_entities = self._dyn_buf[:n].view(t, p_active, NUM_DYNAMIC_TOKENS, ENTITY_DIM)
        self.pad_entities = self._pad_buf[:n].view(t, p_active, NUM_BOOST_PADS, PAD_FEATURE_DIM)
        self.entity_mask = self._emask_buf[:n].view(t, p_active, NUM_DYNAMIC_TOKENS)
        self.action_mask = self._amask_buf[:n].view(t, p_active, NUM_ACTIONS)
        act_shape = (t, p_active) if self.action_dim <= 1 else (t, p_active, self.action_dim)
        self.actions = self._act_buf[:n].view(act_shape)
        self.log_probs = self._lp_buf[:n].view(t, p_active)
        self.rewards = self._rew_buf[:n].view(t, p_active, 2)
        self.terminals = self._term_buf[:n].view(t, p_active)
        self.horizon_dyn = self._horizon_dyn_buf[:p_active]
        self.horizon_pad = self._horizon_pad_buf[:p_active]
        self.horizon_entity_mask = self._horizon_emask_buf[:p_active]

    def reset(self, active_players: int | None = None) -> None:
        self.boot_count = 0
        self._cpu_boot_cursor = 0
        if self.compact_obs:
            p_act = self.num_players if active_players is None else int(active_players)
            if p_act <= 0 or p_act > self.num_players:
                raise ValueError(f"active_players={p_act} out of range (1..{self.num_players})")
            self._bind_compact_views(p_act)
        else:
            self.active_players = self.num_players

    def begin_step_boot_staging(self) -> None:
        """Reset per-step pinned CPU boot index staging cursor (after prior stream sync)."""
        self._cpu_boot_cursor = 0

    def _ensure_boot_capacity(self, needed: int) -> None:
        if needed <= self.boot_capacity:
            return
        new_cap = max(needed, self.boot_capacity * 2)
        new_t = torch.empty((new_cap,), dtype=torch.long, device=self.device)
        new_p = torch.empty((new_cap,), dtype=torch.long, device=self.device)
        if self.boot_count > 0:
            n = self.boot_count
            new_t[:n].copy_(self.boot_t[:n])
            new_p[:n].copy_(self.boot_p[:n])
        self.boot_t = new_t
        self.boot_p = new_p

        if self.compact_obs:
            new_d = torch.empty((new_cap, NUM_DYNAMIC_TOKENS, ENTITY_DIM), dtype=self.obs_dtype, device=self.device)
            new_pd = torch.empty((new_cap, NUM_BOOST_PADS, PAD_FEATURE_DIM), dtype=self.obs_dtype, device=self.device)
            new_m = torch.empty((new_cap, NUM_DYNAMIC_TOKENS), dtype=torch.uint8, device=self.device)
            if self.boot_count > 0:
                n = self.boot_count
                assert self.boot_dyn is not None and self.boot_pad is not None
                new_d[:n].copy_(self.boot_dyn[:n])
                new_pd[:n].copy_(self.boot_pad[:n])
                new_m[:n].copy_(self.boot_entity_mask[:n])
            self.boot_dyn = new_d
            self.boot_pad = new_pd
            self.boot_entity_mask = new_m
        else:
            new_e = torch.empty((new_cap, ENTITY_COUNT, ENTITY_DIM), dtype=self.obs_dtype, device=self.device)
            new_m = torch.empty((new_cap, ENTITY_COUNT), dtype=torch.uint8, device=self.device)
            if self.boot_count > 0:
                n = self.boot_count
                assert self.boot_entities is not None
                new_e[:n].copy_(self.boot_entities[:n])
                new_m[:n].copy_(self.boot_entity_mask[:n])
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
        """GPU-to-GPU copy on the caller's active stream (legacy full or compact)."""
        if self.compact_obs:
            assert self.dyn_entities is not None and self.pad_entities is not None
            ent_cast = gpu_entities.to(self.obs_dtype)
            self.dyn_entities[t, p_start:p_end].copy_(ent_cast[:, :NUM_DYNAMIC_TOKENS, :])
            self.pad_entities[t, p_start:p_end].copy_(ent_cast[:, NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM])
            self.entity_mask[t, p_start:p_end].copy_(gpu_entity_mask[:, :NUM_DYNAMIC_TOKENS])
        else:
            assert self.entities is not None
            self.entities[t, p_start:p_end].copy_(gpu_entities.to(self.obs_dtype))
            self.entity_mask[t, p_start:p_end].copy_(gpu_entity_mask)
        self.action_mask[t, p_start:p_end].copy_(gpu_action_mask)
        self.actions[t, p_start:p_end].copy_(gpu_actions)
        self.log_probs[t, p_start:p_end].copy_(gpu_log_probs)

    def write_obs_and_action_compact(
        self,
        t: int,
        gpu_dyn: torch.Tensor,
        gpu_pad: torch.Tensor,
        gpu_emask8: torch.Tensor,
        gpu_amask: torch.Tensor,
        gpu_actions: torch.Tensor,
        gpu_log_probs: torch.Tensor,
        train_indices_gpu: torch.Tensor | None = None,
    ) -> None:
        """Unified GPU-to-GPU copy for step `t` into compact `[T, P_active, ...]` views."""
        assert self.compact_obs and self.dyn_entities is not None and self.pad_entities is not None
        if train_indices_gpu is not None:
            self.dyn_entities[t].copy_(gpu_dyn.index_select(0, train_indices_gpu))
            self.pad_entities[t].copy_(gpu_pad.index_select(0, train_indices_gpu))
            self.entity_mask[t].copy_(gpu_emask8.index_select(0, train_indices_gpu))
            self.action_mask[t].copy_(gpu_amask.index_select(0, train_indices_gpu))
            self.actions[t].copy_(gpu_actions.index_select(0, train_indices_gpu))
            self.log_probs[t].copy_(gpu_log_probs.index_select(0, train_indices_gpu))
        else:
            self.dyn_entities[t].copy_(gpu_dyn)
            self.pad_entities[t].copy_(gpu_pad)
            self.entity_mask[t].copy_(gpu_emask8)
            self.action_mask[t].copy_(gpu_amask)
            self.actions[t].copy_(gpu_actions)
            self.log_probs[t].copy_(gpu_log_probs)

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
        *,
        train_dst_start: int | None = None,
        train_dst_end: int | None = None,
        train_local_indices_cpu: torch.Tensor | None = None,
        player_to_train_slot_cpu: torch.Tensor | None = None,
    ) -> None:
        """H2D copy of rewards, terminals, and compact truncated bootstrap obs.

        When `train_local_indices_cpu` + `player_to_train_slot_cpu` are supplied, copies ONLY
        trained player slots directly into `[t, train_dst_start:train_dst_end]` and filters
        bootstrap rows to trained players (zero wasted VRAM/critic work on frozen opponents!).
        """
        if train_local_indices_cpu is not None and train_dst_start is not None and train_dst_end is not None:
            n_sel = train_dst_end - train_dst_start
            if n_sel > 0:
                torch.index_select(
                    cpu_rewards, 0, train_local_indices_cpu, out=self._cpu_rew_stage[train_dst_start:train_dst_end]
                )
                torch.index_select(
                    cpu_terminals, 0, train_local_indices_cpu, out=self._cpu_term_stage[train_dst_start:train_dst_end]
                )
                self.rewards[t, train_dst_start:train_dst_end].copy_(
                    self._cpu_rew_stage[train_dst_start:train_dst_end], non_blocking=self.is_cuda
                )
                self.terminals[t, train_dst_start:train_dst_end].copy_(
                    self._cpu_term_stage[train_dst_start:train_dst_end], non_blocking=self.is_cuda
                )
        else:
            self.rewards[t, p_start:p_end].copy_(cpu_rewards, non_blocking=self.is_cuda)
            self.terminals[t, p_start:p_end].copy_(cpu_terminals, non_blocking=self.is_cuda)

        if boot_count > 0:
            raw_p = cpu_boot_indices[:boot_count].long() + p_start
            if player_to_train_slot_cpu is not None:
                mapped_p = player_to_train_slot_cpu[raw_p]
                keep_mask = mapped_p >= 0
                if not bool(keep_mask.any()):
                    return
                kept_p = mapped_p[keep_mask]
                boot_e_src = cpu_boot_entities[:boot_count][keep_mask]
                boot_m_src = cpu_boot_entity_mask[:boot_count][keep_mask]
                n_keep = int(kept_p.numel())
            else:
                kept_p = raw_p
                boot_e_src = cpu_boot_entities[:boot_count]
                boot_m_src = cpu_boot_entity_mask[:boot_count]
                n_keep = boot_count

            dst_start = self.boot_count
            dst_end = dst_start + n_keep
            self._ensure_boot_capacity(dst_end)

            c_start = self._cpu_boot_cursor
            c_end = c_start + n_keep
            if c_end > self._cpu_boot_t.shape[0]:
                # Fallback if multiple steps appended without reset
                bt_cpu = torch.full((n_keep,), t, dtype=torch.long)
                bp_cpu = kept_p
            else:
                self._cpu_boot_t[c_start:c_end].fill_(t)
                self._cpu_boot_p[c_start:c_end].copy_(kept_p)
                bt_cpu = self._cpu_boot_t[c_start:c_end]
                bp_cpu = self._cpu_boot_p[c_start:c_end]
                self._cpu_boot_cursor = c_end

            self.boot_t[dst_start:dst_end].copy_(bt_cpu, non_blocking=self.is_cuda)
            self.boot_p[dst_start:dst_end].copy_(bp_cpu, non_blocking=self.is_cuda)

            if self.compact_obs:
                assert self.boot_dyn is not None and self.boot_pad is not None
                if self.is_cuda:
                    boot_e_gpu = boot_e_src.to(device=self.device, non_blocking=True).to(self.obs_dtype)
                else:
                    boot_e_gpu = boot_e_src.to(self.obs_dtype)
                self.boot_dyn[dst_start:dst_end].copy_(boot_e_gpu[:, :NUM_DYNAMIC_TOKENS, :])
                self.boot_pad[dst_start:dst_end].copy_(boot_e_gpu[:, NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM])
                self.boot_entity_mask[dst_start:dst_end].copy_(
                    boot_m_src[:, :NUM_DYNAMIC_TOKENS], non_blocking=self.is_cuda
                )
            else:
                assert self.boot_entities is not None
                if self.is_cuda:
                    self.boot_entities[dst_start:dst_end].copy_(
                        boot_e_src.to(device=self.device, non_blocking=True).to(self.obs_dtype)
                    )
                else:
                    self.boot_entities[dst_start:dst_end].copy_(boot_e_src.to(self.obs_dtype))
                self.boot_entity_mask[dst_start:dst_end].copy_(
                    boot_m_src, non_blocking=self.is_cuda
                )
            self.boot_count = dst_end

    def write_horizon(
        self,
        p_start: int,
        p_end: int,
        cpu_entities: torch.Tensor,
        cpu_entity_mask: torch.Tensor,
        *,
        train_dst_start: int | None = None,
        train_dst_end: int | None = None,
        train_local_indices_cpu: torch.Tensor | None = None,
    ) -> None:
        """Copy post-final-step observations for horizon bootstrap at t = T - 1."""
        if train_local_indices_cpu is not None and train_dst_start is not None and train_dst_end is not None:
            if train_dst_end <= train_dst_start:
                return
            ent_src = cpu_entities.index_select(0, train_local_indices_cpu)
            em_src = cpu_entity_mask.index_select(0, train_local_indices_cpu)
            d_start, d_end = train_dst_start, train_dst_end
        else:
            ent_src = cpu_entities
            em_src = cpu_entity_mask
            d_start, d_end = p_start, p_end

        if self.compact_obs:
            assert self.horizon_dyn is not None and self.horizon_pad is not None
            if self.is_cuda:
                ent_gpu = ent_src.to(device=self.device, non_blocking=True).to(self.obs_dtype)
            else:
                ent_gpu = ent_src.to(self.obs_dtype)
            self.horizon_dyn[d_start:d_end].copy_(ent_gpu[:, :NUM_DYNAMIC_TOKENS, :])
            self.horizon_pad[d_start:d_end].copy_(ent_gpu[:, NUM_DYNAMIC_TOKENS:, :PAD_FEATURE_DIM])
            self.horizon_entity_mask[d_start:d_end].copy_(
                em_src[:, :NUM_DYNAMIC_TOKENS], non_blocking=self.is_cuda
            )
        else:
            assert self.horizon_entities is not None
            if self.is_cuda:
                self.horizon_entities[d_start:d_end].copy_(
                    ent_src.to(device=self.device, non_blocking=True).to(self.obs_dtype)
                )
            else:
                self.horizon_entities[d_start:d_end].copy_(ent_src.to(self.obs_dtype))
            self.horizon_entity_mask[d_start:d_end].copy_(em_src, non_blocking=self.is_cuda)

    def vram_bytes(self) -> int:
        if self.compact_obs:
            tensors = [
                self._dyn_buf,
                self._pad_buf,
                self._emask_buf,
                self._amask_buf,
                self._act_buf,
                self._lp_buf,
                self._rew_buf,
                self._term_buf,
                self._horizon_dyn_buf,
                self._horizon_pad_buf,
                self._horizon_emask_buf,
                self.boot_t,
                self.boot_p,
                self.boot_dyn,
                self.boot_pad,
                self.boot_entity_mask,
            ]
        else:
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
        return sum(t.numel() * t.element_size() for t in tensors if t is not None)
