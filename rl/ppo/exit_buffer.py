from __future__ import annotations

from typing import Any

import torch

from rl.models.entity_tx import NUM_DYNAMIC_TOKENS, PAD_FEATURE_DIM
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, NUM_BOOST_PADS


class ExItReplayBuffer:
    """Compact VRAM/RAM ring buffer for Expert Iteration (ExIt) search-improved targets.

    Stores observations in EntityTx compact split layout (`dyn [C, 8, 26]` + `pad [C, 34, 11]`,
    `emask8 [C, 8] uint8`, `amask [C, 90] uint8`) alongside float32 `target_probs [C, target_dim]`,
    `q_gain [C]`, and `created_step [C]`.

    Design guarantees:
    - Uses an isolated `torch.Generator` so sampling NEVER perturbs the global PyTorch / PPO RNG stream.
    - O(1) zero-GPU-sync fast path in `fresh_count` / `effective_lambda` when empty or expired, plus
      per-step caching of `_fresh_indices` so repeated `sample_into` calls during a PPO update incur
      zero host-device synchronization and zero large allocations (CUDA-Graph friendly).
    - `state_dict()` returns detached `.cpu().clone()` tensors sliced to `[:size]` so background
      checkpoint writers (`write_checkpoint_payload`) are 100% thread-safe.
    """

    def __init__(
        self,
        capacity: int,
        device: torch.device,
        *,
        target_dim: int = 29,
        use_bf16: bool = True,
        ttl_steps: int = 100_000_000,
        min_q_gain: float = 1e-4,
        seed: int = 20260909,
    ) -> None:
        if int(capacity) <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        if int(target_dim) <= 0:
            raise ValueError(f"target_dim must be positive, got {target_dim}")
        if int(ttl_steps) < 0:
            raise ValueError(f"ttl_steps must be non-negative, got {ttl_steps}")

        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.target_dim = int(target_dim)
        self.use_bf16 = bool(use_bf16)
        self.obs_dtype = torch.bfloat16 if (self.use_bf16 and self.is_cuda) else torch.float32
        self.ttl_steps = int(ttl_steps)
        self.min_q_gain = float(min_q_gain)
        self._seed = int(seed)

        c = self.capacity
        self.dyn = torch.zeros(
            (c, NUM_DYNAMIC_TOKENS, ENTITY_DIM), dtype=self.obs_dtype, device=self.device
        )
        self.pad = torch.zeros(
            (c, NUM_BOOST_PADS, PAD_FEATURE_DIM), dtype=self.obs_dtype, device=self.device
        )
        self.emask8 = torch.zeros((c, NUM_DYNAMIC_TOKENS), dtype=torch.uint8, device=self.device)
        self.amask = torch.zeros((c, NUM_ACTIONS), dtype=torch.uint8, device=self.device)
        self.target_probs = torch.zeros((c, self.target_dim), dtype=torch.float32, device=self.device)
        self.q_gain = torch.zeros((c,), dtype=torch.float32, device=self.device)
        self.created_step = torch.zeros((c,), dtype=torch.int64, device=self.device)

        self.size: int = 0
        self.write_ptr: int = 0
        self.total_pushed: int = 0
        self.last_insert_step: int = -1

        # Isolated RNG stream: never touches global torch.manual_seed / PPO RNG.
        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(self._seed)

        # Cached fresh-entry metadata keyed by `current_step` (invalidated on writes/loads).
        self._cached_step: int | None = None
        self._cached_fresh_indices: torch.Tensor | None = None
        self._cached_fresh_count: int = 0
        self._cached_mean_age: float = 0.0

        # Reusable index scratch buffers for zero-allocation `sample_into`.
        self._scratch_rand_pos: torch.Tensor | None = None
        self._scratch_idx: torch.Tensor | None = None

    def __len__(self) -> int:
        return self.size

    def memory_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (
                self.dyn,
                self.pad,
                self.emask8,
                self.amask,
                self.target_probs,
                self.q_gain,
                self.created_step,
            )
        )

    def _invalidate_fresh_cache(self) -> None:
        self._cached_step = None
        self._cached_fresh_indices = None
        self._cached_fresh_count = 0
        self._cached_mean_age = 0.0

    def clear(self) -> None:
        self.size = 0
        self.write_ptr = 0
        self.last_insert_step = -1
        self._invalidate_fresh_cache()

    @torch.no_grad()
    def add_batch(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        target_probs: torch.Tensor,
        q_gain: torch.Tensor,
        *,
        current_step: int,
        pads: torch.Tensor | None = None,
    ) -> int:
        """Filter and insert a batch of ExIt targets into the ring buffer.

        Accepts either full observations (`entities: [N, 42, 26]`, `pads=None`) or compact split
        observations (`entities: [N, 8, 26]`, `pads: [N, 34, 11]`).

        Returns the number of admitted rows (finite and `q_gain >= self.min_q_gain`).
        """
        if entities.ndim != 3:
            raise ValueError(f"Expected 3D entities tensor, got shape {tuple(entities.shape)}")
        n = int(entities.shape[0])
        if n == 0:
            return 0

        if pads is None:
            if entities.shape[1] < ENTITY_COUNT:
                raise ValueError(
                    f"pads must be provided when entities has {entities.shape[1]} < {ENTITY_COUNT} tokens"
                )
            dyn_in = entities[:, :NUM_DYNAMIC_TOKENS, :ENTITY_DIM]
            pad_in = entities[:, NUM_DYNAMIC_TOKENS:ENTITY_COUNT, :PAD_FEATURE_DIM]
        else:
            if entities.shape[1] < NUM_DYNAMIC_TOKENS:
                raise ValueError(
                    f"Expected at least {NUM_DYNAMIC_TOKENS} dynamic tokens, got {entities.shape[1]}"
                )
            if pads.ndim != 3 or pads.shape[0] != n or pads.shape[1] < NUM_BOOST_PADS:
                raise ValueError(
                    f"Expected pads shape [N, >={NUM_BOOST_PADS}, >={PAD_FEATURE_DIM}], "
                    f"got {tuple(pads.shape)} for N={n}"
                )
            dyn_in = entities[:, :NUM_DYNAMIC_TOKENS, :ENTITY_DIM]
            pad_in = pads[:, :NUM_BOOST_PADS, :PAD_FEATURE_DIM]

        if entity_mask.ndim != 2 or entity_mask.shape[0] != n or entity_mask.shape[1] < NUM_DYNAMIC_TOKENS:
            raise ValueError(
                f"Expected entity_mask [N, >={NUM_DYNAMIC_TOKENS}], got {tuple(entity_mask.shape)}"
            )
        if action_mask.ndim != 2 or action_mask.shape[0] != n or action_mask.shape[1] != NUM_ACTIONS:
            raise ValueError(
                f"Expected action_mask [N, {NUM_ACTIONS}], got {tuple(action_mask.shape)}"
            )
        if target_probs.ndim != 2 or target_probs.shape[0] != n or target_probs.shape[1] != self.target_dim:
            raise ValueError(
                f"Expected target_probs [N, {self.target_dim}], got {tuple(target_probs.shape)}"
            )

        q_flat = q_gain.reshape(-1)
        if q_flat.shape[0] != n:
            raise ValueError(f"Expected q_gain length {n}, got {q_flat.shape[0]}")

        emask_in = entity_mask[:, :NUM_DYNAMIC_TOKENS]

        # Build validity mask on a consistent device before transferring accepted rows to self.device.
        q_f32 = q_flat.to(dtype=torch.float32)
        probs_f32 = target_probs.to(dtype=torch.float32)

        valid = torch.isfinite(q_f32) & (q_f32 >= self.min_q_gain)
        mask_dev = valid.device
        valid = valid & torch.isfinite(probs_f32).all(dim=-1).to(device=mask_dev)
        valid = valid & torch.isfinite(dyn_in).all(dim=(1, 2)).to(device=mask_dev)
        valid = valid & torch.isfinite(pad_in).all(dim=(1, 2)).to(device=mask_dev)

        keep_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        admitted = int(keep_idx.numel())
        if admitted == 0:
            return 0

        # If a single push exceeds capacity, retain the most recent `capacity` admitted rows
        # while advancing `write_ptr` and `total_pushed` identically to sequential insertion.
        if admitted > self.capacity:
            drop = admitted - self.capacity
            keep_idx = keep_idx[drop:]
            start_ptr = (self.write_ptr + drop) % self.capacity
            n_write = self.capacity
        else:
            start_ptr = self.write_ptr
            n_write = admitted

        def _gather(t: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
            idx = keep_idx if keep_idx.device == t.device else keep_idx.to(device=t.device)
            return t.index_select(0, idx).to(device=self.device, dtype=dtype, non_blocking=False)

        dyn_sel = _gather(dyn_in, dtype=self.obs_dtype)
        pad_sel = _gather(pad_in, dtype=self.obs_dtype)
        emask_sel = (_gather(emask_in, dtype=torch.uint8) != 0).to(torch.uint8)
        amask_sel = (_gather(action_mask, dtype=torch.uint8) != 0).to(torch.uint8)
        probs_sel = _gather(probs_f32, dtype=torch.float32)
        q_sel = _gather(q_f32, dtype=torch.float32)

        step_val = int(current_step)
        first = min(n_write, self.capacity - start_ptr)
        end = start_ptr + first

        self.dyn[start_ptr:end].copy_(dyn_sel[:first])
        self.pad[start_ptr:end].copy_(pad_sel[:first])
        self.emask8[start_ptr:end].copy_(emask_sel[:first])
        self.amask[start_ptr:end].copy_(amask_sel[:first])
        self.target_probs[start_ptr:end].copy_(probs_sel[:first])
        self.q_gain[start_ptr:end].copy_(q_sel[:first])
        self.created_step[start_ptr:end].fill_(step_val)

        rem = n_write - first
        if rem > 0:
            self.dyn[:rem].copy_(dyn_sel[first:])
            self.pad[:rem].copy_(pad_sel[first:])
            self.emask8[:rem].copy_(emask_sel[first:])
            self.amask[:rem].copy_(amask_sel[first:])
            self.target_probs[:rem].copy_(probs_sel[first:])
            self.q_gain[:rem].copy_(q_sel[first:])
            self.created_step[:rem].fill_(step_val)

        self.write_ptr = (self.write_ptr + admitted) % self.capacity
        self.size = min(self.capacity, self.size + admitted)
        self.total_pushed += admitted
        self.last_insert_step = (
            step_val if self.last_insert_step < 0 else max(self.last_insert_step, step_val)
        )
        self._invalidate_fresh_cache()
        return admitted

    @torch.no_grad()
    def _refresh_fresh_cache(self, current_step: int) -> None:
        step = int(current_step)
        if self._cached_step == step:
            return

        if self.size == 0:
            self._cached_step = step
            self._cached_fresh_indices = None
            self._cached_fresh_count = 0
            self._cached_mean_age = 0.0
            return

        if self.ttl_steps > 0 and (step - self.last_insert_step) >= self.ttl_steps:
            # O(1) zero-GPU-sync fast path: even the newest entry has expired.
            self._cached_step = step
            self._cached_fresh_indices = None
            self._cached_fresh_count = 0
            self._cached_mean_age = float(self.ttl_steps)
            return

        active_steps = self.created_step[: self.size]
        ages = step - active_steps

        if self.ttl_steps <= 0:
            fresh_idx = torch.arange(self.size, dtype=torch.long, device=self.device)
            self._cached_step = step
            self._cached_fresh_indices = fresh_idx
            self._cached_fresh_count = self.size
            self._cached_mean_age = float(ages.clamp_min(0).float().mean().item())
            return

        fresh_mask = ages < self.ttl_steps
        fresh_idx = torch.nonzero(fresh_mask, as_tuple=False).squeeze(-1)
        count = int(fresh_idx.numel())
        if count > 0:
            mean_age = float(ages.index_select(0, fresh_idx).clamp_min(0).float().mean().item())
            self._cached_fresh_indices = fresh_idx
            self._cached_fresh_count = count
            self._cached_mean_age = mean_age
        else:
            self._cached_fresh_indices = None
            self._cached_fresh_count = 0
            self._cached_mean_age = float(self.ttl_steps)
        self._cached_step = step

    def fresh_count(self, current_step: int) -> int:
        """Number of entries with `(current_step - created_step) < ttl_steps` (O(1) when cached/empty/expired)."""
        self._refresh_fresh_cache(current_step)
        return self._cached_fresh_count

    def mean_age_steps(self, current_step: int) -> float:
        """Mean age in environment steps of currently fresh entries (0.0 when empty, ttl_steps when expired)."""
        self._refresh_fresh_cache(current_step)
        return self._cached_mean_age

    def effective_lambda(
        self,
        base_lambda: float,
        current_step: int,
        *,
        decay_with_age: bool = True,
    ) -> float:
        """Compute active PPO aux-KL weight, optionally decayed linearly by mean age over `ttl_steps`."""
        lam = float(base_lambda)
        if lam <= 0.0:
            return 0.0
        self._refresh_fresh_cache(current_step)
        if self._cached_fresh_count == 0:
            return 0.0
        if not decay_with_age or self.ttl_steps <= 0:
            return lam
        decay = max(0.0, min(1.0, 1.0 - (self._cached_mean_age / float(self.ttl_steps))))
        return lam * decay

    @torch.no_grad()
    def _sample_indices_into(self, batch_size: int, *, current_step: int) -> torch.Tensor:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self._refresh_fresh_cache(current_step)
        n_fresh = self._cached_fresh_count
        if n_fresh <= 0 or self._cached_fresh_indices is None:
            raise RuntimeError(
                f"ExItReplayBuffer has no fresh samples at step={current_step} "
                f"(size={self.size}, ttl_steps={self.ttl_steps})"
            )

        if self._scratch_rand_pos is None or self._scratch_rand_pos.shape[0] != batch_size:
            self._scratch_rand_pos = torch.empty((batch_size,), dtype=torch.long, device=self.device)
            self._scratch_idx = torch.empty((batch_size,), dtype=torch.long, device=self.device)

        torch.randint(
            0,
            n_fresh,
            (batch_size,),
            generator=self._rng,
            out=self._scratch_rand_pos,
        )
        assert self._scratch_idx is not None
        torch.index_select(self._cached_fresh_indices, 0, self._scratch_rand_pos, out=self._scratch_idx)
        return self._scratch_idx

    @torch.no_grad()
    def sample_into(
        self,
        out_dyn: torch.Tensor,
        out_pad: torch.Tensor,
        out_emask: torch.Tensor,
        out_amask: torch.Tensor,
        out_probs: torch.Tensor,
        *,
        current_step: int,
    ) -> None:
        """Zero-allocation in-place gather from fresh entries into caller-owned static buffers."""
        batch_size = int(out_dyn.shape[0])
        idx = self._sample_indices_into(batch_size, current_step=current_step)

        if out_dyn.dtype == self.dyn.dtype and out_dyn.device == self.device:
            torch.index_select(self.dyn, 0, idx, out=out_dyn)
        else:
            out_dyn.copy_(self.dyn.index_select(0, idx))

        if out_pad.dtype == self.pad.dtype and out_pad.device == self.device:
            torch.index_select(self.pad, 0, idx, out=out_pad)
        else:
            out_pad.copy_(self.pad.index_select(0, idx))

        if out_emask.dtype == self.emask8.dtype and out_emask.device == self.device:
            torch.index_select(self.emask8, 0, idx, out=out_emask)
        else:
            out_emask.copy_(self.emask8.index_select(0, idx))

        if out_amask.dtype == self.amask.dtype and out_amask.device == self.device:
            torch.index_select(self.amask, 0, idx, out=out_amask)
        else:
            out_amask.copy_(self.amask.index_select(0, idx))

        if out_probs.dtype == self.target_probs.dtype and out_probs.device == self.device:
            torch.index_select(self.target_probs, 0, idx, out=out_probs)
        else:
            out_probs.copy_(self.target_probs.index_select(0, idx))

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        *,
        current_step: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a fresh batch of `(dyn, pad, emask8, amask, target_probs)` on `self.device`."""
        idx = self._sample_indices_into(int(batch_size), current_step=current_step)
        return (
            self.dyn.index_select(0, idx),
            self.pad.index_select(0, idx),
            self.emask8.index_select(0, idx),
            self.amask.index_select(0, idx),
            self.target_probs.index_select(0, idx),
        )

    @torch.no_grad()
    def state_dict(self) -> dict[str, Any]:
        """Return thread-safe detached CPU clones sliced to `[:size]` for async checkpointing."""
        n = int(self.size)
        return {
            "version": 1,
            "capacity": int(self.capacity),
            "target_dim": int(self.target_dim),
            "ttl_steps": int(self.ttl_steps),
            "min_q_gain": float(self.min_q_gain),
            "size": n,
            "write_ptr": int(self.write_ptr),
            "total_pushed": int(self.total_pushed),
            "last_insert_step": int(self.last_insert_step),
            "seed": int(self._seed),
            "rng_device_type": self.device.type,
            "rng_state": self._rng.get_state().detach().cpu().clone(),
            "dyn": self.dyn[:n].detach().cpu().clone(),
            "pad": self.pad[:n].detach().cpu().clone(),
            "emask8": self.emask8[:n].detach().cpu().clone(),
            "amask": self.amask[:n].detach().cpu().clone(),
            "target_probs": self.target_probs[:n].detach().cpu().clone(),
            "q_gain": self.q_gain[:n].detach().cpu().clone(),
            "created_step": self.created_step[:n].detach().cpu().clone(),
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore buffer contents, metadata, and generator state onto `self.device`."""
        saved_target_dim = int(state.get("target_dim", self.target_dim))
        if saved_target_dim != self.target_dim:
            raise ValueError(
                f"ExItReplayBuffer target_dim mismatch: checkpoint has {saved_target_dim}, "
                f"buffer expects {self.target_dim}"
            )

        saved_cap = int(state.get("capacity", self.capacity))
        saved_size = int(state.get("size", 0))
        saved_write_ptr = int(state.get("write_ptr", 0))

        self.dyn.zero_()
        self.pad.zero_()
        self.emask8.zero_()
        self.amask.zero_()
        self.target_probs.zero_()
        self.q_gain.zero_()
        self.created_step.zero_()

        if saved_size > 0:
            s_dyn = state["dyn"][:saved_size]
            s_pad = state["pad"][:saved_size]
            s_emask = state["emask8"][:saved_size]
            s_amask = state["amask"][:saved_size]
            s_probs = state["target_probs"][:saved_size]
            s_q = state["q_gain"][:saved_size]
            s_step = state["created_step"][:saved_size]

            if saved_cap == self.capacity and saved_size <= self.capacity:
                n = saved_size
                self.dyn[:n].copy_(s_dyn.to(device=self.device, dtype=self.obs_dtype))
                self.pad[:n].copy_(s_pad.to(device=self.device, dtype=self.obs_dtype))
                self.emask8[:n].copy_(s_emask.to(device=self.device, dtype=torch.uint8))
                self.amask[:n].copy_(s_amask.to(device=self.device, dtype=torch.uint8))
                self.target_probs[:n].copy_(s_probs.to(device=self.device, dtype=torch.float32))
                self.q_gain[:n].copy_(s_q.to(device=self.device, dtype=torch.float32))
                self.created_step[:n].copy_(s_step.to(device=self.device, dtype=torch.int64))
                self.size = n
                self.write_ptr = saved_write_ptr % self.capacity
            else:
                # Capacity changed: unroll ring chronologically and keep the newest entries.
                if saved_size == saved_cap and saved_write_ptr % saved_size != 0:
                    order = (torch.arange(saved_size, dtype=torch.long) + (saved_write_ptr % saved_size)) % saved_size
                else:
                    order = torch.arange(saved_size, dtype=torch.long)
                if saved_size > self.capacity:
                    order = order[-self.capacity :]
                n = int(order.numel())
                self.dyn[:n].copy_(s_dyn.index_select(0, order).to(device=self.device, dtype=self.obs_dtype))
                self.pad[:n].copy_(s_pad.index_select(0, order).to(device=self.device, dtype=self.obs_dtype))
                self.emask8[:n].copy_(s_emask.index_select(0, order).to(device=self.device, dtype=torch.uint8))
                self.amask[:n].copy_(s_amask.index_select(0, order).to(device=self.device, dtype=torch.uint8))
                self.target_probs[:n].copy_(s_probs.index_select(0, order).to(device=self.device, dtype=torch.float32))
                self.q_gain[:n].copy_(s_q.index_select(0, order).to(device=self.device, dtype=torch.float32))
                self.created_step[:n].copy_(s_step.index_select(0, order).to(device=self.device, dtype=torch.int64))
                self.size = n
                self.write_ptr = n % self.capacity
        else:
            self.size = 0
            self.write_ptr = 0

        self.total_pushed = int(state.get("total_pushed", self.size))
        if self.size > 0:
            if "last_insert_step" in state and int(state["last_insert_step"]) >= 0:
                self.last_insert_step = int(state["last_insert_step"])
            else:
                self.last_insert_step = int(self.created_step[: self.size].max().item())
        else:
            self.last_insert_step = -1

        self._seed = int(state.get("seed", self._seed))
        rng_state = state.get("rng_state")
        rng_dev_type = state.get("rng_device_type")
        if rng_state is not None and (rng_dev_type is None or rng_dev_type == self.device.type):
            try:
                self._rng.set_state(rng_state.detach().to(device="cpu", dtype=torch.uint8))
            except RuntimeError:
                self._rng.manual_seed(self._seed + self.total_pushed)
        elif rng_state is not None:
            self._rng.manual_seed(self._seed + self.total_pushed)

        self._invalidate_fresh_cache()
