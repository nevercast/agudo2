"""Phase 3 / Gen-2 Per-Arena Batched GPU Policy Router for Mirror + Matchmaking PFSP Zoo.

Supports:
  - CUDA-Graph capture for every active neural EntityTx Zoo opponent (both Gen-1 discrete90 and
    Gen-2 factored8 checkpoints, seamlessly mixed via native 8-float controls when direct controls
    are enabled).
  - Capped arena slice for live real external RLBot anchors (Element, Necto, Nexto, London)
    sampled by the exact same Matchmaking PFSP curve, using batched forward passes.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rl.models import (
    ActorCriticEntityTx,
    factored_active_axis_mask,
    sample_factored_gumbel_max,
    sample_masked_gumbel_max,
)
from rl.zoo.bundle import load_checkpoint_bundle
from rl.zoo.pool import PolicyZoo, ZooEntry
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, TERMINAL_NORMAL


@dataclass
class _GroupGraphSlot:
    opp_indices: torch.Tensor
    ent_buf: torch.Tensor
    emask_buf: torch.Tensor
    amask_buf: torch.Tensor
    act_buf: torch.Tensor           # [N] int32 (when use_direct_controls=False)
    ctrl_buf: torch.Tensor          # [N, 8] float32 (when use_direct_controls=True)
    graph: torch.cuda.CUDAGraph | None = None


@dataclass
class _ActiveOpponent:
    entry: ZooEntry
    model: ActorCriticEntityTx
    group_slots: list[_GroupGraphSlot | None] = field(default_factory=list)
    group_main_probe_indices: list[torch.Tensor] = field(default_factory=list)


@dataclass
class _ActiveExternalOpponent:
    entry: ZooEntry
    bot_key: str
    bot: Any
    # Per group: list of (arena_idx, local_player_idx_in_arena, flat_player_idx_in_group)
    group_assignments: list[list[tuple[int, int, int]]] = field(default_factory=list)
    group_main_probe_indices: list[torch.Tensor] = field(default_factory=list)


class ArenaPolicyRouter:
    """Routes each SimGroup arena cleanly between Mirror Self-Play, Neural Zoo, and External Bots.

    Layout per SimGroup (A arenas, team_size=ts, players_per_arena=2*ts):
      - Arenas [0 .. n_mirror - 1]                      : Mirror Self-Play (all players train)
      - Arenas [n_mirror .. n_mirror + n_neural - 1]    : Neural EntityTx Zoo (alternating sides)
      - Arenas [n_mirror + n_neural .. A - 1]           : Capped External Bots slice (alternating sides)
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
        repo_root: str | Path = ".",
        infer_stream: torch.cuda.Stream | None = None,
        seed: int = 20260905,
    ) -> None:
        self.num_groups = num_groups
        self.arenas_per_group = arenas_per_group
        self.team_size = team_size
        self.players_per_arena = 2 * team_size
        self.players_per_group = arenas_per_group * self.players_per_arena
        self.total_players = num_groups * self.players_per_group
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
        self.repo_root = Path(repo_root).resolve()
        self.infer_stream = infer_stream
        self.rng = random.Random(seed)

        self.n_mirror_arenas = int(round(arenas_per_group * self.mirror_fraction))
        self.n_mirror_arenas = max(0, min(arenas_per_group, self.n_mirror_arenas))
        self.n_zoo_arenas = arenas_per_group - self.n_mirror_arenas

        from rl.eval.bots import ACTION_TABLE_90

        self._action_table_90_gpu = torch.from_numpy(ACTION_TABLE_90).to(
            device=self.device, dtype=torch.float32
        )
        self._external_bot_cache: dict[str, Any] = {}

        self.active_opponents: list[_ActiveOpponent] = []
        self.active_external: list[_ActiveExternalOpponent] = []
        self.train_player_mask = torch.ones((self.total_players,), dtype=torch.bool, device=device)

    @property
    def has_active_opponents(self) -> bool:
        return len(self.active_opponents) > 0 and self.n_zoo_arenas > 0

    @property
    def has_active_external(self) -> bool:
        return len(self.active_external) > 0 and self.n_zoo_arenas > 0

    @property
    def active_entry_ids(self) -> set[str]:
        ids = {op.entry.entry_id for op in self.active_opponents}
        ids.update(op.entry.entry_id for op in self.active_external)
        return ids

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

    def _build_train_mask_from_occupied(self, occupied_opp_arenas: set[int]) -> torch.Tensor:
        mask = torch.ones((self.total_players,), dtype=torch.bool, device=self.device)
        if not occupied_opp_arenas:
            return mask
        for g in range(self.num_groups):
            g_off = g * self.players_per_group
            for a in occupied_opp_arenas:
                a_off = g_off + a * self.players_per_arena
                opp_is_orange = (a % 2 == 0)
                if opp_is_orange:
                    mask[a_off + self.team_size : a_off + self.players_per_arena] = False
                else:
                    mask[a_off : a_off + self.team_size] = False
        return mask

    @torch.no_grad()
    def _build_group_graph_slot(
        self, model: ActorCriticEntityTx, idxs: list[int]
    ) -> _GroupGraphSlot | None:
        if not idxs:
            return None
        n = len(idxs)
        opp_idx_t = torch.tensor(idxs, dtype=torch.long, device=self.device)
        ent_buf = torch.zeros((n, ENTITY_COUNT, ENTITY_DIM), dtype=self.obs_dtype, device=self.device)
        emask_buf = torch.ones((n, ENTITY_COUNT), dtype=torch.uint8, device=self.device)
        amask_buf = torch.ones((n, NUM_ACTIONS), dtype=torch.uint8, device=self.device)
        act_buf = torch.zeros((n,), dtype=torch.int32, device=self.device)
        ctrl_buf = torch.zeros((n, 8), dtype=torch.float32, device=self.device)
        graph: torch.cuda.CUDAGraph | None = None
        is_fact = bool(getattr(model, "is_factored", False))
        table90 = self._action_table_90_gpu

        if self.use_cuda_graph and self.infer_stream is not None:
            def _body() -> None:
                logits = model.actor_logits(ent_buf, emask_buf, amask_buf)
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

        return _GroupGraphSlot(
            opp_indices=opp_idx_t,
            ent_buf=ent_buf,
            emask_buf=emask_buf,
            amask_buf=amask_buf,
            act_buf=act_buf,
            ctrl_buf=ctrl_buf,
            graph=graph,
        )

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
        """PFSP-sample active neural Zoo policies + optional capped real external bots."""
        if self.n_zoo_arenas == 0 or len(zoo) == 0:
            self.active_opponents = []
            self.active_external = []
            self.train_player_mask = self._build_train_mask_from_occupied(set())
            return 0

        neural_kinds = {"historical", "seed", "exploiter", "milestone"}
        neural_entries = zoo.sample_pfsp(
            self.max_active_opponents,
            mode=pfsp_mode,
            power=pfsp_power,
            target_winrate=pfsp_target_winrate,
            sigma=pfsp_sigma,
            floor=pfsp_floor,
            kind_filter=neural_kinds,
            rng=self.rng,
        )
        ext_entries: list[ZooEntry] = []
        n_ext_arenas = 0
        if self.external_arena_fraction > 0.0 and self.team_size == 1:
            ext_entries = zoo.sample_pfsp(
                self.max_active_external,
                mode=pfsp_mode,
                power=pfsp_power,
                target_winrate=pfsp_target_winrate,
                sigma=pfsp_sigma,
                floor=pfsp_floor,
                kind_filter={"external"},
                rng=self.rng,
            )
            if ext_entries:
                n_ext_arenas = max(
                    len(ext_entries),
                    int(round(self.arenas_per_group * self.external_arena_fraction)),
                )
                n_ext_arenas = min(n_ext_arenas, self.n_zoo_arenas)

        n_neural_arenas = self.n_zoo_arenas - n_ext_arenas
        if not neural_entries:
            n_neural_arenas = 0
        if n_neural_arenas == 0 and n_ext_arenas == 0:
            self.active_opponents = []
            self.active_external = []
            self.train_player_mask = self._build_train_mask_from_occupied(set())
            return 0

        occupied: set[int] = set()
        new_active: list[_ActiveOpponent] = []
        if neural_entries and n_neural_arenas > 0:
            k_act = len(neural_entries)
            per_opp_indices: list[list[list[int]]] = [
                [[] for _ in range(self.num_groups)] for _ in range(k_act)
            ]
            per_opp_probes: list[list[list[int]]] = [
                [[] for _ in range(self.num_groups)] for _ in range(k_act)
            ]
            neural_start = self.n_mirror_arenas
            neural_end = neural_start + n_neural_arenas
            for a in range(neural_start, neural_end):
                occupied.add(a)
            for g in range(self.num_groups):
                for idx_z, a in enumerate(range(neural_start, neural_end)):
                    slot_k = idx_z % k_act
                    a_off = a * self.players_per_arena
                    opp_is_orange = (a % 2 == 0)
                    if opp_is_orange:
                        opp_slice = range(a_off + self.team_size, a_off + self.players_per_arena)
                        main_probe = a_off
                    else:
                        opp_slice = range(a_off, a_off + self.team_size)
                        main_probe = a_off + self.team_size
                    per_opp_indices[slot_k][g].extend(opp_slice)
                    per_opp_probes[slot_k][g].append(main_probe)

            for slot_k, entry in enumerate(neural_entries):
                model, _, _ = load_checkpoint_bundle(
                    entry.bundle_path, device=self.device, load_train_state=False
                )
                if self.use_bf16:
                    model.actor_trunk = model.actor_trunk.to(dtype=torch.bfloat16)
                model.eval()
                for p in model.parameters():
                    p.requires_grad_(False)
                g_slots = [
                    self._build_group_graph_slot(model, per_opp_indices[slot_k][g])
                    for g in range(self.num_groups)
                ]
                new_active.append(
                    _ActiveOpponent(
                        entry=entry,
                        model=model,
                        group_slots=g_slots,
                        group_main_probe_indices=[
                            torch.tensor(idxs, dtype=torch.long, device="cpu")
                            for idxs in per_opp_probes[slot_k]
                        ],
                    )
                )

        new_external: list[_ActiveExternalOpponent] = []
        if ext_entries and n_ext_arenas > 0:
            k_ext = len(ext_entries)
            ext_start = self.n_mirror_arenas + n_neural_arenas
            ext_end = ext_start + n_ext_arenas
            for a in range(ext_start, ext_end):
                occupied.add(a)
            per_ext_assign: list[list[list[tuple[int, int, int]]]] = [
                [[] for _ in range(self.num_groups)] for _ in range(k_ext)
            ]
            per_ext_probes: list[list[list[int]]] = [
                [[] for _ in range(self.num_groups)] for _ in range(k_ext)
            ]
            for g in range(self.num_groups):
                for idx_e, a in enumerate(range(ext_start, ext_end)):
                    slot_k = idx_e % k_ext
                    a_off = a * self.players_per_arena
                    opp_is_orange = (a % 2 == 0)
                    if opp_is_orange:
                        local_p = 1
                        flat_p = a_off + 1
                        main_probe = a_off
                    else:
                        local_p = 0
                        flat_p = a_off
                        main_probe = a_off + 1
                    per_ext_assign[slot_k][g].append((a, local_p, flat_p))
                    per_ext_probes[slot_k][g].append(main_probe)

            for slot_k, entry in enumerate(ext_entries):
                bot_key = entry.bundle_path.replace("external://", "").strip().lower()
                bot = self._get_external_bot(bot_key)
                new_external.append(
                    _ActiveExternalOpponent(
                        entry=entry,
                        bot_key=bot_key,
                        bot=bot,
                        group_assignments=per_ext_assign[slot_k],
                        group_main_probe_indices=[
                            torch.tensor(idxs, dtype=torch.long, device="cpu")
                            for idxs in per_ext_probes[slot_k]
                        ],
                    )
                )

        self.active_opponents = new_active
        self.active_external = new_external
        self.train_player_mask = self._build_train_mask_from_occupied(occupied)
        return len(self.active_opponents) + len(self.active_external)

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
        for opp in self.active_opponents:
            gslot = opp.group_slots[group_idx]
            if gslot is None:
                continue
            idx = gslot.opp_indices
            if gslot.graph is not None:
                gslot.ent_buf.copy_(gpu_entities.index_select(0, idx))
                gslot.emask_buf.copy_(gpu_entity_mask.index_select(0, idx))
                gslot.amask_buf.copy_(gpu_action_mask.index_select(0, idx))
                gslot.graph.replay()
                gpu_actions.index_copy_(0, idx, gslot.act_buf)
            else:
                logits = opp.model.actor_logits(
                    gpu_entities.index_select(0, idx),
                    gpu_entity_mask.index_select(0, idx),
                    gpu_action_mask.index_select(0, idx),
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
        for opp in self.active_opponents:
            gslot = opp.group_slots[group_idx]
            if gslot is None:
                continue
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
                logits = opp.model.actor_logits(sub_e, sub_em, sub_am)
                if getattr(opp.model, "is_factored", False):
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
        if not self.active_external:
            return []
        captured = []
        for ext in self.active_external:
            assigns = ext.group_assignments[group_idx]
            if not assigns:
                continue
            states = [sim_group.get_arena_state(a) for (a, _, _) in assigns]
            local_ps = [lp for (_, lp, _) in assigns]
            flat_ps = [fp for (_, _, fp) in assigns]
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
        """Run batched external bot forward passes (overlapped with RocketSim first-half & GPU infer!)."""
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
        for opp in (*self.active_opponents, *self.active_external):
            probes = opp.group_main_probe_indices[group_idx]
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
