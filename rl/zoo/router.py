"""Phase 3 / Gen-2 / Gen-3 Per-Arena Batched GPU Policy Router for Mirror + Matchmaking PFSP Zoo.

Supports:
  - Heterogeneous multi-mode SimGroups (e.g. 1v1 + 2v2 + 3v3 simultaneously) with mode-filtered
    PFSP sampling so 1v1-only seeds never enter 2v2/3v3 arenas.
  - Tiered actor-only weight cache (VRAM by default on CUDA, ~4.8 MB per EntityTx v2 model,
    evicted automatically when Zoo entries are pruned) — zero MooseFS disk I/O on refresh.
  - Persistent zero-recapture CUDA-Graph opponent slots with in-place parameter copy + in-graph
    temperature scaling (`seed_temperature`, e.g. 0.3 for true-parity Soft-KL clones vs 1.0 for
    historical self-play snapshots).
  - Capped arena slice for live real external RLBot anchors (Element, Necto, Nexto, London).
"""
from __future__ import annotations

import random
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rl.config import ModelConfig
from rl.models import (
    ActorCriticEntityTx,
    factored_active_axis_mask,
    sample_factored_gumbel_max,
    sample_masked_gumbel_max,
)
from rl.zoo.bundle import load_checkpoint_bundle
from rl.zoo.pool import PolicyZoo, ZooEntry
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, TERMINAL_NORMAL


def _model_arch_sig(cfg: ModelConfig) -> tuple[Any, ...]:
    return (
        int(cfg.entity_count),
        int(cfg.entity_dim),
        int(cfg.num_actions),
        str(cfg.action_space),
        int(cfg.d_model),
        int(cfg.n_heads),
        int(cfg.n_layers),
        int(cfg.ffn_dim),
        str(cfg.activation),
    )


@dataclass
class _CachedActorWeights:
    model_cfg: ModelConfig
    arch_sig: tuple[Any, ...]
    trunk_params: list[torch.Tensor]
    trunk_buffers: list[torch.Tensor]
    head_params: list[torch.Tensor]
    head_buffers: list[torch.Tensor]


@dataclass
class _GroupGraphSlot:
    model: ActorCriticEntityTx
    arch_sig: tuple[Any, ...]
    n_players: int
    opp_indices: torch.Tensor
    ent_buf: torch.Tensor
    emask_buf: torch.Tensor
    amask_buf: torch.Tensor
    inv_temp_buf: torch.Tensor      # [1] float32 scalar (1.0 / temperature) inside CUDA graph
    act_buf: torch.Tensor           # [N] int32 (when use_direct_controls=False)
    ctrl_buf: torch.Tensor          # [N, 8] float32 (when use_direct_controls=True)
    graph: torch.cuda.CUDAGraph | None = None


@dataclass
class _GroupActiveOpponent:
    entry: ZooEntry
    slot: _GroupGraphSlot
    main_probe_indices: torch.Tensor  # [n_arenas_for_opp] CPU int64
    temperature: float = 1.0


@dataclass
class _GroupActiveExternal:
    entry: ZooEntry
    bot_key: str
    bot: Any
    # list of (arena_idx, local_player_idx_in_arena, flat_player_idx_in_group)
    assignments: list[tuple[int, int, int]] = field(default_factory=list)
    main_probe_indices: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))


class ArenaPolicyRouter:
    """Routes each SimGroup arena cleanly between Mirror Self-Play, Neural Zoo, and External Bots.

    Supports both uniform (`num_groups`, `arenas_per_group`, `team_size`) and heterogeneous
    multi-mode (`group_team_sizes=[1, 2, 3]`, `group_arenas=[256, 128, 96]`) SimGroup layouts.
    """

    def __init__(
        self,
        *,
        num_groups: int,
        arenas_per_group: int,
        team_size: int,
        mirror_fraction: float,
        max_active_opponents: int,
        device: torch.device,
        use_bf16: bool,
        use_cuda_graph: bool = True,
        use_direct_controls: bool = False,
        external_arena_fraction: float = 0.0,
        max_active_external: int = 2,
        seed_temperature: float = 1.0,
        historical_temperature: float = 1.0,
        vram_cache_max_entries: int = 48,
        cache_device: str = "auto",
        group_team_sizes: list[int] | None = None,
        group_arenas: list[int] | None = None,
        repo_root: str | Path = ".",
        infer_stream: torch.cuda.Stream | None = None,
        seed: int = 20260905,
    ) -> None:
        self.group_team_sizes = (
            [int(ts) for ts in group_team_sizes]
            if group_team_sizes is not None
            else [int(team_size)] * int(num_groups)
        )
        self.num_groups = len(self.group_team_sizes)
        self.group_arenas = (
            [int(a) for a in group_arenas]
            if group_arenas is not None
            else [int(arenas_per_group)] * self.num_groups
        )
        if len(self.group_arenas) != self.num_groups:
            raise ValueError(
                f"group_arenas length ({len(self.group_arenas)}) != group_team_sizes length ({self.num_groups})"
            )

        # Preserve backward-compatible scalar attributes (for uniform configs/tests)
        self.arenas_per_group = self.group_arenas[0]
        self.team_size = self.group_team_sizes[0]
        self.group_players_per_arena = [2 * ts for ts in self.group_team_sizes]
        self.group_players = [a * ppa for a, ppa in zip(self.group_arenas, self.group_players_per_arena)]
        self.group_offsets: list[int] = []
        off = 0
        for pg in self.group_players:
            self.group_offsets.append(off)
            off += pg
        self.players_per_arena = self.group_players_per_arena[0]
        self.players_per_group = self.group_players[0]
        self.total_players = off

        self.mirror_fraction = max(0.0, min(1.0, float(mirror_fraction)))
        self.max_active_opponents = max(1, int(max_active_opponents))
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.use_bf16 = bool(use_bf16 and self.is_cuda)
        self.obs_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        self.use_cuda_graph = bool(use_cuda_graph and self.is_cuda and infer_stream is not None)
        self.use_direct_controls = bool(use_direct_controls)
        self.external_arena_fraction = max(0.0, min(1.0 - self.mirror_fraction, float(external_arena_fraction)))
        self.max_active_external = max(1, int(max_active_external))
        self.seed_temperature = max(1e-3, float(seed_temperature))
        self.historical_temperature = max(1e-3, float(historical_temperature))
        self.vram_cache_max_entries = max(0, int(vram_cache_max_entries))

        cdev = str(cache_device).strip().lower()
        if cdev == "auto":
            self.cache_device = self.device
        elif cdev == "cuda" and self.is_cuda:
            self.cache_device = self.device
        else:
            self.cache_device = torch.device("cpu")

        self.repo_root = Path(repo_root).resolve()
        self.infer_stream = infer_stream
        self.rng = random.Random(seed)

        self.group_n_mirror = [
            max(0, min(a, int(round(a * self.mirror_fraction)))) for a in self.group_arenas
        ]
        self.group_n_zoo = [a - m for a, m in zip(self.group_arenas, self.group_n_mirror)]
        self.n_mirror_arenas = self.group_n_mirror[0]
        self.n_zoo_arenas = self.group_n_zoo[0]

        from rl.eval.bots import ACTION_TABLE_90

        self._action_table_90_gpu = torch.from_numpy(ACTION_TABLE_90).to(
            device=self.device, dtype=torch.float32
        )
        self._external_bot_cache: dict[str, Any] = {}
        self._weight_cache: OrderedDict[str, _CachedActorWeights] = OrderedDict()
        self._persistent_slots: dict[tuple[int, int], _GroupGraphSlot] = {}

        # Observability counters (useful for benchmarks & tests)
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.graph_reuses: int = 0
        self.graph_captures: int = 0

        self.group_active_opponents: list[list[_GroupActiveOpponent]] = [[] for _ in range(self.num_groups)]
        self.group_active_external: list[list[_GroupActiveExternal]] = [[] for _ in range(self.num_groups)]
        self.train_player_mask = torch.ones((self.total_players,), dtype=torch.bool, device=device)

    @property
    def active_opponents(self) -> list[_GroupActiveOpponent]:
        """Unique active neural opponent bindings (deduplicated by entry_id across groups)."""
        seen: set[str] = set()
        out: list[_GroupActiveOpponent] = []
        for g_ops in self.group_active_opponents:
            for op in g_ops:
                if op.entry.entry_id not in seen:
                    seen.add(op.entry.entry_id)
                    out.append(op)
        return out

    @property
    def active_external(self) -> list[_GroupActiveExternal]:
        """Unique active external opponent bindings (deduplicated by entry_id across groups)."""
        seen: set[str] = set()
        out: list[_GroupActiveExternal] = []
        for g_ops in self.group_active_external:
            for op in g_ops:
                if op.entry.entry_id not in seen:
                    seen.add(op.entry.entry_id)
                    out.append(op)
        return out

    @property
    def has_active_opponents(self) -> bool:
        return any(len(g_ops) > 0 for g_ops in self.group_active_opponents)

    @property
    def has_active_external(self) -> bool:
        return any(len(g_ops) > 0 for g_ops in self.group_active_external)

    @property
    def active_entry_ids(self) -> set[str]:
        ids = {op.entry.entry_id for g_ops in self.group_active_opponents for op in g_ops}
        ids.update(op.entry.entry_id for g_ops in self.group_active_external for op in g_ops)
        return ids

    def _entry_temperature(self, entry: ZooEntry) -> float:
        return self.seed_temperature if entry.kind == "seed" else self.historical_temperature

    def _get_external_bot(self, bot_key: str) -> Any:
        from rl.eval.bots import ElementBot, LondonBot, NectoBot, NextoBot

        key = bot_key.strip().lower()
        if key in self._external_bot_cache:
            return self._external_bot_cache[key]
        tp = self.repo_root / "third_party_bots"
        if key == "element":
            bot = ElementBot(tp / "element" / "model.p", device=self.device)
        elif key == "necto":
            bot = NectoBot(tp / "necto" / "necto-model.pt", device="cpu")
        elif key == "nexto":
            bot = NextoBot(tp / "nexto" / "nexto-model.pt", device="cpu")
        elif key == "london":
            bot = LondonBot(tp / "redd", device=self.device)
        else:
            raise ValueError(f"Unsupported external League opponent '{bot_key}'")
        self._external_bot_cache[key] = bot
        return bot

    @torch.no_grad()
    def _get_cached_actor_weights(self, entry: ZooEntry) -> _CachedActorWeights:
        """Fetch actor-only tensors from VRAM/RAM cache, loading from disk only on cache miss."""
        eid = entry.entry_id
        if self.vram_cache_max_entries > 0 and eid in self._weight_cache:
            self._weight_cache.move_to_end(eid)
            self.cache_hits += 1
            return self._weight_cache[eid]

        self.cache_misses += 1
        model, _, _ = load_checkpoint_bundle(
            entry.bundle_path, device=self.cache_device, load_train_state=False
        )
        if self.use_bf16:
            model.actor_trunk = model.actor_trunk.to(dtype=torch.bfloat16)
        cached = _CachedActorWeights(
            model_cfg=model.cfg,
            arch_sig=_model_arch_sig(model.cfg),
            trunk_params=[p.detach().clone() for p in model.actor_trunk.parameters()],
            trunk_buffers=[b.detach().clone() for b in model.actor_trunk.buffers()],
            head_params=[p.detach().clone() for p in model.actor_head.parameters()],
            head_buffers=[b.detach().clone() for b in model.actor_head.buffers()],
        )
        del model

        if self.vram_cache_max_entries > 0:
            self._weight_cache[eid] = cached
            while len(self._weight_cache) > self.vram_cache_max_entries:
                self._weight_cache.popitem(last=False)
        return cached

    def _evict_pruned_cache_entries(self, zoo: PolicyZoo) -> None:
        live = zoo.entries
        stale = [eid for eid in self._weight_cache if eid not in live]
        for eid in stale:
            self._weight_cache.pop(eid, None)

    @staticmethod
    @torch.no_grad()
    def _copy_cached_into_model(cached: _CachedActorWeights, dst: ActorCriticEntityTx) -> None:
        for src_p, dst_p in zip(cached.trunk_params, dst.actor_trunk.parameters(), strict=True):
            dst_p.copy_(src_p.to(device=dst_p.device, dtype=dst_p.dtype, non_blocking=True))
        for src_b, dst_b in zip(cached.trunk_buffers, dst.actor_trunk.buffers(), strict=True):
            dst_b.copy_(src_b.to(device=dst_b.device, dtype=dst_b.dtype, non_blocking=True))
        for src_p, dst_p in zip(cached.head_params, dst.actor_head.parameters(), strict=True):
            dst_p.copy_(src_p.to(device=dst_p.device, dtype=dst_p.dtype, non_blocking=True))
        for src_b, dst_b in zip(cached.head_buffers, dst.actor_head.buffers(), strict=True):
            dst_b.copy_(src_b.to(device=dst_b.device, dtype=dst_b.dtype, non_blocking=True))

    def _build_train_mask_from_occupied(self, occupied_per_group: list[set[int]]) -> torch.Tensor:
        mask = torch.ones((self.total_players,), dtype=torch.bool, device=self.device)
        for g in range(self.num_groups):
            occ = occupied_per_group[g]
            if not occ:
                continue
            g_off = self.group_offsets[g]
            ts = self.group_team_sizes[g]
            ppa = self.group_players_per_arena[g]
            for a in occ:
                a_off = g_off + a * ppa
                opp_is_orange = (a % 2 == 0)
                if opp_is_orange:
                    mask[a_off + ts : a_off + ppa] = False
                else:
                    mask[a_off : a_off + ts] = False
        return mask

    @torch.no_grad()
    def _acquire_group_slot(
        self,
        group_idx: int,
        slot_k: int,
        cached: _CachedActorWeights,
        idxs: list[int],
        temperature: float,
    ) -> _GroupGraphSlot | None:
        """Reuse persistent captured CUDA-Graph slot in-place if arch & size match, else capture once."""
        if not idxs:
            return None
        n = len(idxs)
        inv_temp = 1.0 / max(1e-3, float(temperature))
        key = (group_idx, slot_k)
        existing = self._persistent_slots.get(key)

        if existing is not None and existing.arch_sig == cached.arch_sig and existing.n_players == n:
            if self.is_cuda and self.infer_stream is not None:
                with torch.cuda.stream(self.infer_stream):
                    self._copy_cached_into_model(cached, existing.model)
                    existing.inv_temp_buf.fill_(inv_temp)
            else:
                self._copy_cached_into_model(cached, existing.model)
                existing.inv_temp_buf.fill_(inv_temp)
            existing.opp_indices = torch.tensor(idxs, dtype=torch.long, device=self.device)
            self.graph_reuses += 1
            return existing

        # Cold path: allocate slot model (actor-only inference) and capture CUDA graph once
        model = ActorCriticEntityTx(cached.model_cfg).to(self.device)
        if self.use_bf16:
            model.actor_trunk = model.actor_trunk.to(dtype=torch.bfloat16)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self._copy_cached_into_model(cached, model)

        opp_idx_t = torch.tensor(idxs, dtype=torch.long, device=self.device)
        ent_buf = torch.zeros((n, ENTITY_COUNT, ENTITY_DIM), dtype=self.obs_dtype, device=self.device)
        emask_buf = torch.ones((n, ENTITY_COUNT), dtype=torch.uint8, device=self.device)
        amask_buf = torch.ones((n, NUM_ACTIONS), dtype=torch.uint8, device=self.device)
        inv_temp_buf = torch.tensor([inv_temp], dtype=torch.float32, device=self.device)
        act_buf = torch.zeros((n,), dtype=torch.int32, device=self.device)
        ctrl_buf = torch.zeros((n, 8), dtype=torch.float32, device=self.device)
        graph: torch.cuda.CUDAGraph | None = None
        is_fact = bool(getattr(model, "is_factored", False))
        table90 = self._action_table_90_gpu

        if self.use_cuda_graph and self.infer_stream is not None:
            def _body() -> None:
                logits = model.actor_logits(ent_buf, emask_buf, amask_buf) * inv_temp_buf
                if self.use_direct_controls:
                    if is_fact:
                        act_m = factored_active_axis_mask(ent_buf, amask_buf)
                        _, ctrls, _ = sample_factored_gumbel_max(logits, act_m)
                        ctrl_buf.copy_(ctrls)
                    else:
                        acts, _ = sample_masked_gumbel_max(logits)
                        ctrl_buf.copy_(table90.index_select(0, acts.long()))
                else:
                    acts, _ = sample_masked_gumbel_max(logits)
                    act_buf.copy_(acts)

            with torch.cuda.stream(self.infer_stream):
                for _ in range(2):
                    _body()
            self.infer_stream.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.infer_stream):
                _body()
            self.infer_stream.synchronize()
            self.graph_captures += 1

        slot = _GroupGraphSlot(
            model=model,
            arch_sig=cached.arch_sig,
            n_players=n,
            opp_indices=opp_idx_t,
            ent_buf=ent_buf,
            emask_buf=emask_buf,
            amask_buf=amask_buf,
            inv_temp_buf=inv_temp_buf,
            act_buf=act_buf,
            ctrl_buf=ctrl_buf,
            graph=graph,
        )
        self._persistent_slots[key] = slot
        return slot

    def refresh_opponents(
        self,
        zoo: PolicyZoo,
        *,
        pfsp_mode: str = "hard",
        pfsp_power: float = 2.0,
        pfsp_target_winrate: float = 0.40,
        pfsp_sigma: float = 0.22,
        pfsp_floor: float = 0.03,
    ) -> int:
        """PFSP-sample mode-compatible active Zoo policies + optional capped real external bots."""
        self._evict_pruned_cache_entries(zoo)
        if len(zoo) == 0 or all(z == 0 for z in self.group_n_zoo):
            self.group_active_opponents = [[] for _ in range(self.num_groups)]
            self.group_active_external = [[] for _ in range(self.num_groups)]
            self.train_player_mask = self._build_train_mask_from_occupied(
                [set() for _ in range(self.num_groups)]
            )
            return 0

        neural_kinds = {"historical", "seed", "exploiter", "milestone"}

        # Sample once per distinct team_size so homogeneous groups share the same PFSP draw
        sampled_neural_by_ts: dict[int, list[ZooEntry]] = {}
        sampled_ext_by_ts: dict[int, list[ZooEntry]] = {}
        for ts in sorted(set(self.group_team_sizes)):
            sampled_neural_by_ts[ts] = zoo.sample_pfsp(
                self.max_active_opponents,
                mode=pfsp_mode,
                power=pfsp_power,
                target_winrate=pfsp_target_winrate,
                sigma=pfsp_sigma,
                floor=pfsp_floor,
                kind_filter=neural_kinds,
                team_size=ts,
                rng=self.rng,
            )
            if self.external_arena_fraction > 0.0:
                sampled_ext_by_ts[ts] = zoo.sample_pfsp(
                    self.max_active_external,
                    mode=pfsp_mode,
                    power=pfsp_power,
                    target_winrate=pfsp_target_winrate,
                    sigma=pfsp_sigma,
                    floor=pfsp_floor,
                    kind_filter={"external"},
                    team_size=ts,
                    rng=self.rng,
                )
            else:
                sampled_ext_by_ts[ts] = []

        # Pre-fetch cached weights once per unique sampled entry across all groups
        cached_by_eid: dict[str, _CachedActorWeights] = {}
        for entries in sampled_neural_by_ts.values():
            for e in entries:
                if e.entry_id not in cached_by_eid:
                    cached_by_eid[e.entry_id] = self._get_cached_actor_weights(e)

        new_group_ops: list[list[_GroupActiveOpponent]] = [[] for _ in range(self.num_groups)]
        new_group_ext: list[list[_GroupActiveExternal]] = [[] for _ in range(self.num_groups)]
        occupied_per_group: list[set[int]] = [set() for _ in range(self.num_groups)]
        unique_active_ids: set[str] = set()

        for g in range(self.num_groups):
            n_zoo = self.group_n_zoo[g]
            if n_zoo <= 0:
                continue
            ts = self.group_team_sizes[g]
            ppa = self.group_players_per_arena[g]
            n_mirror = self.group_n_mirror[g]
            neural_entries = sampled_neural_by_ts[ts]
            ext_entries = sampled_ext_by_ts[ts]

            n_ext_arenas = 0
            if ext_entries and self.external_arena_fraction > 0.0:
                n_ext_arenas = max(
                    len(ext_entries),
                    int(round(self.group_arenas[g] * self.external_arena_fraction)),
                )
                n_ext_arenas = min(n_ext_arenas, n_zoo)
            n_neural_arenas = (n_zoo - n_ext_arenas) if neural_entries else 0

            if neural_entries and n_neural_arenas > 0:
                k_act = len(neural_entries)
                per_slot_idxs: list[list[int]] = [[] for _ in range(k_act)]
                per_slot_probes: list[list[int]] = [[] for _ in range(k_act)]
                neural_start = n_mirror
                neural_end = neural_start + n_neural_arenas
                for idx_z, a in enumerate(range(neural_start, neural_end)):
                    occupied_per_group[g].add(a)
                    slot_k = idx_z % k_act
                    a_off = a * ppa
                    opp_is_orange = (a % 2 == 0)
                    if opp_is_orange:
                        per_slot_idxs[slot_k].extend(range(a_off + ts, a_off + ppa))
                        per_slot_probes[slot_k].append(a_off)
                    else:
                        per_slot_idxs[slot_k].extend(range(a_off, a_off + ts))
                        per_slot_probes[slot_k].append(a_off + ts)

                for slot_k, entry in enumerate(neural_entries):
                    if not per_slot_idxs[slot_k]:
                        continue
                    temp = self._entry_temperature(entry)
                    slot = self._acquire_group_slot(
                        g, slot_k, cached_by_eid[entry.entry_id], per_slot_idxs[slot_k], temp
                    )
                    if slot is not None:
                        new_group_ops[g].append(
                            _GroupActiveOpponent(
                                entry=entry,
                                slot=slot,
                                main_probe_indices=torch.tensor(
                                    per_slot_probes[slot_k], dtype=torch.long, device="cpu"
                                ),
                                temperature=temp,
                            )
                        )
                        unique_active_ids.add(entry.entry_id)

            if ext_entries and n_ext_arenas > 0:
                k_ext = len(ext_entries)
                per_ext_assign: list[list[tuple[int, int, int]]] = [[] for _ in range(k_ext)]
                per_ext_probes: list[list[int]] = [[] for _ in range(k_ext)]
                ext_start = n_mirror + n_neural_arenas
                ext_end = ext_start + n_ext_arenas
                for idx_e, a in enumerate(range(ext_start, ext_end)):
                    occupied_per_group[g].add(a)
                    slot_k = idx_e % k_ext
                    a_off = a * ppa
                    opp_is_orange = (a % 2 == 0)
                    if opp_is_orange:
                        for lp in range(ts, ppa):
                            per_ext_assign[slot_k].append((a, lp, a_off + lp))
                        per_ext_probes[slot_k].append(a_off)
                    else:
                        for lp in range(0, ts):
                            per_ext_assign[slot_k].append((a, lp, a_off + lp))
                        per_ext_probes[slot_k].append(a_off + ts)

                for slot_k, entry in enumerate(ext_entries):
                    if not per_ext_assign[slot_k]:
                        continue
                    bot_key = entry.bundle_path.replace("external://", "").strip().lower()
                    bot = self._get_external_bot(bot_key)
                    new_group_ext[g].append(
                        _GroupActiveExternal(
                            entry=entry,
                            bot_key=bot_key,
                            bot=bot,
                            assignments=per_ext_assign[slot_k],
                            main_probe_indices=torch.tensor(
                                per_ext_probes[slot_k], dtype=torch.long, device="cpu"
                            ),
                        )
                    )
                    unique_active_ids.add(entry.entry_id)

        self.group_active_opponents = new_group_ops
        self.group_active_external = new_group_ext
        self.train_player_mask = self._build_train_mask_from_occupied(occupied_per_group)
        return len(unique_active_ids)

    @torch.no_grad()
    def override_group_actions(
        self,
        group_idx: int,
        gpu_entities: torch.Tensor,
        gpu_entity_mask: torch.Tensor,
        gpu_action_mask: torch.Tensor,
        gpu_actions: torch.Tensor,
    ) -> None:
        """Overwrite `gpu_actions` [P_g] in-place for frozen neural Zoo opponents (discrete90 mode)."""
        for opp in self.group_active_opponents[group_idx]:
            gslot = opp.slot
            idx = gslot.opp_indices
            if gslot.graph is not None:
                gslot.ent_buf.copy_(gpu_entities.index_select(0, idx))
                gslot.emask_buf.copy_(gpu_entity_mask.index_select(0, idx))
                gslot.amask_buf.copy_(gpu_action_mask.index_select(0, idx))
                gslot.graph.replay()
                gpu_actions.index_copy_(0, idx, gslot.act_buf)
            else:
                logits = (
                    gslot.model.actor_logits(
                        gpu_entities.index_select(0, idx),
                        gpu_entity_mask.index_select(0, idx),
                        gpu_action_mask.index_select(0, idx),
                    )
                    * gslot.inv_temp_buf
                )
                acts, _ = sample_masked_gumbel_max(logits)
                gpu_actions.index_copy_(0, idx, acts)

    @torch.no_grad()
    def override_group_controls(
        self,
        group_idx: int,
        gpu_entities: torch.Tensor,
        gpu_entity_mask: torch.Tensor,
        gpu_action_mask: torch.Tensor,
        gpu_controls: torch.Tensor,
    ) -> None:
        """Overwrite `gpu_controls` [P_g, 8] in-place for frozen neural Zoo opponents (direct controls)."""
        for opp in self.group_active_opponents[group_idx]:
            gslot = opp.slot
            idx = gslot.opp_indices
            if gslot.graph is not None:
                gslot.ent_buf.copy_(gpu_entities.index_select(0, idx))
                gslot.emask_buf.copy_(gpu_entity_mask.index_select(0, idx))
                gslot.amask_buf.copy_(gpu_action_mask.index_select(0, idx))
                gslot.graph.replay()
                gpu_controls.index_copy_(0, idx, gslot.ctrl_buf)
            else:
                sub_e = gpu_entities.index_select(0, idx)
                sub_em = gpu_entity_mask.index_select(0, idx)
                sub_am = gpu_action_mask.index_select(0, idx)
                logits = gslot.model.actor_logits(sub_e, sub_em, sub_am) * gslot.inv_temp_buf
                if getattr(gslot.model, "is_factored", False):
                    act_m = factored_active_axis_mask(sub_e, sub_am)
                    _, ctrls, _ = sample_factored_gumbel_max(logits, act_m)
                else:
                    acts, _ = sample_masked_gumbel_max(logits)
                    ctrls = self._action_table_90_gpu.index_select(0, acts.long())
                gpu_controls.index_copy_(0, idx, ctrls)

    def capture_external_states(
        self,
        group_idx: int,
        sim_group: Any,
        cpu_action_mask: torch.Tensor,
    ) -> list[tuple[Any, list[int], list[dict[str, Any]], list[int], torch.Tensor]]:
        """Fast (~0.1ms) state snapshot for external-bot arenas while sim_group is synced."""
        exts = self.group_active_external[group_idx]
        if not exts:
            return []
        captured = []
        for ext in exts:
            if not ext.assignments:
                continue
            states = [sim_group.get_arena_state(a) for (a, _, _) in ext.assignments]
            local_ps = [lp for (_, lp, _) in ext.assignments]
            flat_ps = [fp for (_, _, fp) in ext.assignments]
            amasks = cpu_action_mask[flat_ps].clone()
            captured.append((ext.bot, flat_ps, states, local_ps, amasks))
        return captured

    @torch.no_grad()
    def infer_external_overrides(
        self,
        captured: list[tuple[Any, list[int], list[dict[str, Any]], list[int], torch.Tensor]],
        *,
        use_direct_controls: bool,
    ) -> list[tuple[list[int], np.ndarray, np.ndarray]]:
        """Run batched external bot forward passes."""
        if not captured:
            return []
        overrides: list[tuple[list[int], np.ndarray, np.ndarray]] = []
        for bot, flat_ps, states, local_ps, amasks in captured:
            idxs, ctrls = bot.act_batch_controls(
                states, local_ps, amasks, need_action90=not use_direct_controls
            )
            overrides.append((flat_ps, idxs, ctrls))
        return overrides

    @staticmethod
    def apply_external_overrides(
        overrides: list[tuple[list[int], np.ndarray, np.ndarray]],
        cpu_buf: Any,
        *,
        use_direct_controls: bool,
    ) -> None:
        """Overwrite external bot player slots in CPU buffer right before step_second_half_async."""
        if not overrides:
            return
        for flat_ps, idxs, ctrls in overrides:
            if use_direct_controls:
                cpu_buf.controls[flat_ps] = torch.from_numpy(ctrls)
            else:
                cpu_buf.actions[flat_ps] = torch.from_numpy(idxs)

    def record_step_goals(
        self,
        group_idx: int,
        cpu_rewards: torch.Tensor,
        cpu_terminals: torch.Tensor,
        zoo: PolicyZoo,
    ) -> tuple[int, int]:
        """Track Main Agent goals for/against each active Zoo & External opponent."""
        goals_for = 0
        goals_against = 0
        for opp in (*self.group_active_opponents[group_idx], *self.group_active_external[group_idx]):
            probes = opp.main_probe_indices
            if probes.numel() == 0:
                continue
            terms = cpu_terminals.index_select(0, probes)
            scored_mask = terms == TERMINAL_NORMAL
            if not bool(scored_mask.any().item()):
                continue
            r_sparse = cpu_rewards.index_select(0, probes)[scored_mask, 0]
            for val in r_sparse.tolist():
                if val > 0.0:
                    zoo.record_goal_event(opp.entry.entry_id, main_scored=True)
                    goals_for += 1
                elif val < 0.0:
                    zoo.record_goal_event(opp.entry.entry_id, main_scored=False)
                    goals_against += 1
        return goals_for, goals_against
