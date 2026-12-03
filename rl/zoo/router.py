"""Phase 3 Per-Arena Batched GPU Policy Router for Mixed Mirror + PFSP Zoo Training.

Supports CUDA-Graph capture for every active Zoo opponent slot so per-tick Zoo inference
adds negligible overhead (<0.5 ms/step) and never invalidates the Main Agent's CUDA Graph.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import torch

from rl.models import ActorCriticEntityTx, sample_masked_gumbel_max
from rl.zoo.bundle import load_checkpoint_bundle
from rl.zoo.pool import PolicyZoo, ZooEntry
from sim_core import ENTITY_COUNT, ENTITY_DIM, NUM_ACTIONS, TERMINAL_NORMAL


@dataclass
class _GroupGraphSlot:
    opp_indices: torch.Tensor
    ent_buf: torch.Tensor
    emask_buf: torch.Tensor
    amask_buf: torch.Tensor
    act_buf: torch.Tensor
    graph: torch.cuda.CUDAGraph | None = None


@dataclass
class _ActiveOpponent:
    entry: ZooEntry
    model: ActorCriticEntityTx
    group_slots: list[_GroupGraphSlot | None] = field(default_factory=list)
    group_main_probe_indices: list[torch.Tensor] = field(default_factory=list)


class ArenaPolicyRouter:
    """Routes each SimGroup arena cleanly between Mirror Self-Play and PFSP Zoo Opponents.

    Layout per SimGroup (A arenas, team_size=ts, players_per_arena=2*ts):
      - Arenas [0 .. n_mirror - 1]: Mirror Self-Play (all players are Main Agent -> train_mask=True)
      - Arenas [n_mirror .. A - 1]: Zoo Opponents (alternating Blue/Orange side assignment for exact
        symmetry; Main Agent players have train_mask=True, Zoo opponent players have train_mask=False)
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
        self.infer_stream = infer_stream
        self.rng = random.Random(seed)

        self.n_mirror_arenas = int(round(arenas_per_group * self.mirror_fraction))
        self.n_mirror_arenas = max(0, min(arenas_per_group, self.n_mirror_arenas))
        self.n_zoo_arenas = arenas_per_group - self.n_mirror_arenas

        self.active_opponents: list[_ActiveOpponent] = []
        self.train_player_mask = torch.ones((self.total_players,), dtype=torch.bool, device=device)

    @property
    def has_active_opponents(self) -> bool:
        return len(self.active_opponents) > 0 and self.n_zoo_arenas > 0

    def _build_train_mask(self, has_opponents: bool) -> torch.Tensor:
        if not has_opponents or self.n_zoo_arenas == 0:
            return torch.ones((self.total_players,), dtype=torch.bool, device=self.device)
        mask = torch.ones((self.total_players,), dtype=torch.bool, device=self.device)
        for g in range(self.num_groups):
            g_off = g * self.players_per_group
            for a in range(self.n_mirror_arenas, self.arenas_per_group):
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
        graph: torch.cuda.CUDAGraph | None = None

        if self.use_cuda_graph and self.infer_stream is not None:
            def _body() -> None:
                logits = model.actor_logits(ent_buf, emask_buf, amask_buf)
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
            graph=graph,
        )

    def refresh_opponents(
        self,
        zoo: PolicyZoo,
        *,
        pfsp_mode: str = "hard",
        pfsp_power: float = 2.0,
    ) -> int:
        """PFSP-sample up to `max_active_opponents` frozen Zoo policies and capture CUDA Graphs."""
        if self.n_zoo_arenas == 0 or len(zoo) == 0:
            self.active_opponents = []
            self.train_player_mask = self._build_train_mask(False)
            return 0

        entries = zoo.sample_pfsp(
            self.max_active_opponents,
            mode=pfsp_mode,
            power=pfsp_power,
            rng=self.rng,
        )
        k_act = len(entries)
        if k_act == 0:
            self.active_opponents = []
            self.train_player_mask = self._build_train_mask(False)
            return 0

        per_opp_indices: list[list[list[int]]] = [
            [[] for _ in range(self.num_groups)] for _ in range(k_act)
        ]
        per_opp_probes: list[list[list[int]]] = [
            [[] for _ in range(self.num_groups)] for _ in range(k_act)
        ]

        for g in range(self.num_groups):
            for idx_z, a in enumerate(range(self.n_mirror_arenas, self.arenas_per_group)):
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

        new_active: list[_ActiveOpponent] = []
        for slot_k, entry in enumerate(entries):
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

        self.active_opponents = new_active
        self.train_player_mask = self._build_train_mask(True)
        return len(self.active_opponents)

    @torch.no_grad()
    def override_group_actions(
        self,
        group_idx: int,
        gpu_entities: torch.Tensor,
        gpu_entity_mask: torch.Tensor,
        gpu_action_mask: torch.Tensor,
        gpu_actions: torch.Tensor,
    ) -> None:
        """Overwrite `gpu_actions` in-place for all frozen Zoo opponent players in group `group_idx`."""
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

    def record_step_goals(
        self,
        group_idx: int,
        cpu_rewards: torch.Tensor,
        cpu_terminals: torch.Tensor,
        zoo: PolicyZoo,
    ) -> tuple[int, int]:
        """Track Main Agent goals for/against each active Zoo opponent directly from CPU buffers."""
        goals_for = 0
        goals_against = 0
        for opp in self.active_opponents:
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
