from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch


def _load_backend():
    req = os.environ.get("AGUDO_SIM_BACKEND", "auto").strip().lower()
    if req in ("auto", "v3"):
        try:
            from sim_core import _sim_core_v3 as mod
            return mod, "v3"
        except ImportError:
            if req == "v3":
                raise
            from sim_core import _sim_core as mod
            return mod, "v2"
    if req == "v2":
        from sim_core import _sim_core as mod
        return mod, "v2"
    raise ValueError(
        f"Unknown AGUDO_SIM_BACKEND={req!r}; expected 'auto', 'v3', or 'v2'"
    )


_sim_core, BACKEND = _load_backend()

ENTITY_COUNT: int = _sim_core.ENTITY_COUNT
ENTITY_DIM: int = _sim_core.ENTITY_DIM
NUM_ACTIONS: int = _sim_core.NUM_ACTIONS
MAX_CARS: int = _sim_core.MAX_CARS
NUM_BOOST_PADS: int = _sim_core.NUM_BOOST_PADS
TERMINAL_NOT_TERMINAL: int = _sim_core.TERMINAL_NOT_TERMINAL
TERMINAL_NORMAL: int = _sim_core.TERMINAL_NORMAL
TERMINAL_TRUNCATED: int = _sim_core.TERMINAL_TRUNCATED
SETTER_KICKOFF: int = getattr(_sim_core, "SETTER_KICKOFF", 0)
SETTER_PROCEDURAL: int = getattr(_sim_core, "SETTER_PROCEDURAL", 1)
SETTER_SNAPSHOT: int = getattr(_sim_core, "SETTER_SNAPSHOT", 2)
SNAPSHOT_BYTES: int = _sim_core.SNAPSHOT_BYTES

init_rocketsim = _sim_core.init_rocketsim
mirror_snapshot = _sim_core.mirror_snapshot
swap_snapshot_teams = _sim_core.swap_snapshot_teams
fill_obs_from_snapshot = _sim_core.fill_obs_from_snapshot
snapshot_summary = _sim_core.snapshot_summary
build_snapshot_from_state = _sim_core.build_snapshot_from_state
action_table_90 = getattr(_sim_core, "action_table_90", None)
RewardConfig = _sim_core.RewardConfig
SimConfig = _sim_core.SimConfig
GroupBufferPointers = _sim_core.GroupBufferPointers
ArenaSnapshot = _sim_core.ArenaSnapshot
SimGroup = _sim_core.SimGroup
MatchSim = getattr(_sim_core, "MatchSim", None)


@dataclass
class GroupBuffers:
    """Zero-copy pinned CPU tensor contract bound once to a C++ SimGroup."""

    entities: torch.Tensor          # [P_g, 42, 26] float32
    entity_mask: torch.Tensor       # [P_g, 42]     uint8
    action_mask: torch.Tensor       # [P_g, 90]     uint8
    actions: torch.Tensor           # [P_g]         int32
    controls: torch.Tensor          # [P_g, 8]      float32 (direct controls when enabled)
    rewards: torch.Tensor           # [P_g, 2]      float32
    terminals: torch.Tensor         # [P_g]         int8
    boot_indices: torch.Tensor      # [P_g]         int32
    boot_entities: torch.Tensor     # [P_g, 42, 26] float32
    boot_entity_mask: torch.Tensor  # [P_g, 42]     uint8
    setter_modes: torch.Tensor      # [N_arenas]    uint8   (0=kickoff, 1=procedural, 2=snapshot)

    @classmethod
    def allocate(
        cls,
        num_players: int,
        pin_memory: bool | None = None,
        num_arenas: int | None = None,
    ) -> "GroupBuffers":
        if pin_memory is None:
            pin_memory = torch.cuda.is_available()
        if num_arenas is None:
            num_arenas = max(1, num_players // 2)

        def alloc(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device="cpu", pin_memory=pin_memory)

        return cls(
            entities=alloc((num_players, ENTITY_COUNT, ENTITY_DIM), torch.float32),
            entity_mask=alloc((num_players, ENTITY_COUNT), torch.uint8),
            action_mask=alloc((num_players, NUM_ACTIONS), torch.uint8),
            actions=alloc((num_players,), torch.int32),
            controls=alloc((num_players, 8), torch.float32),
            rewards=alloc((num_players, 2), torch.float32),
            terminals=alloc((num_players,), torch.int8),
            boot_indices=alloc((num_players,), torch.int32),
            boot_entities=alloc((num_players, ENTITY_COUNT, ENTITY_DIM), torch.float32),
            boot_entity_mask=alloc((num_players, ENTITY_COUNT), torch.uint8),
            setter_modes=alloc((num_arenas,), torch.uint8),
        )

    def to_pointers(self) -> GroupBufferPointers:
        ptrs = GroupBufferPointers()
        kwargs = dict(
            entities=self.entities.data_ptr(),
            entity_mask=self.entity_mask.data_ptr(),
            action_mask=self.action_mask.data_ptr(),
            actions=self.actions.data_ptr(),
            rewards=self.rewards.data_ptr(),
            terminals=self.terminals.data_ptr(),
            boot_indices=self.boot_indices.data_ptr(),
            boot_entities=self.boot_entities.data_ptr(),
            boot_entity_mask=self.boot_entity_mask.data_ptr(),
            controls=self.controls.data_ptr(),
        )
        if BACKEND == "v3":
            kwargs["setter_modes"] = self.setter_modes.data_ptr()
        ptrs.set_ptrs(**kwargs)
        return ptrs


def make_sim_group(
    num_arenas: int,
    team_size: int = 1,
    blue_team_size: int | None = None,
    orange_team_size: int | None = None,
    base_seed: int = 1,
    num_threads: int = 0,
    tick_skip: int = 8,
    action_delay: int = 7,
    no_touch_seconds: float = 10.0,
    max_episode_seconds: float = 120.0,
    collision_meshes_dir: str | Path = "assets",
    pin_threads: bool = False,
    thread_affinity_offset: int = 0,
    light_mem_weight: bool = True,
    pin_memory: bool | None = None,
    reward_cfg=None,
    use_direct_controls: bool = False,
    subgame_max_episode_seconds: float = 0.0,
) -> tuple[SimGroup, GroupBuffers]:
    nb = int(team_size if blue_team_size is None else blue_team_size)
    no = int(team_size if orange_team_size is None else orange_team_size)
    cfg = SimConfig()
    cfg.num_arenas = num_arenas
    cfg.team_size = nb
    if hasattr(cfg, "blue_team_size"):
        cfg.blue_team_size = nb
    if hasattr(cfg, "orange_team_size"):
        cfg.orange_team_size = no
    elif nb != no:
        raise ValueError(
            f"Asymmetric teams ({nb}v{no}) require sim_core v3 backend; active backend={BACKEND!r}"
        )
    cfg.num_threads = num_threads
    cfg.tick_skip = tick_skip
    cfg.action_delay = action_delay
    cfg.no_touch_seconds = no_touch_seconds
    cfg.max_episode_seconds = max_episode_seconds
    if hasattr(cfg, "subgame_max_episode_seconds"):
        cfg.subgame_max_episode_seconds = float(subgame_max_episode_seconds)
    cfg.collision_meshes_dir = str(collision_meshes_dir)
    cfg.pin_threads = pin_threads
    cfg.thread_affinity_offset = thread_affinity_offset
    cfg.light_mem_weight = light_mem_weight
    cfg.use_direct_controls = bool(use_direct_controls)
    if reward_cfg is not None:
        cfg.reward.goal_weight = float(reward_cfg.goal_weight)
        cfg.reward.first_touch_weight = float(reward_cfg.first_touch_weight)
        cfg.reward.touch_weight = float(getattr(reward_cfg, "touch_weight", 0.0))
        cfg.reward.target_distance_weight = float(reward_cfg.target_distance_weight)
        cfg.reward.ball_progress_weight = float(reward_cfg.ball_progress_weight)
        cfg.reward.vel_to_ball_weight = float(getattr(reward_cfg, "vel_to_ball_weight", 0.0))
        cfg.reward.vel_ball_to_goal_weight = float(getattr(reward_cfg, "vel_ball_to_goal_weight", 0.0))
        cfg.reward.face_ball_weight = float(getattr(reward_cfg, "face_ball_weight", 0.0))
        cfg.reward.touch_accel_weight = float(getattr(reward_cfg, "touch_accel_weight", 0.0))
        cfg.reward.aerial_touch_weight = float(getattr(reward_cfg, "aerial_touch_weight", 0.0))
        cfg.reward.boost_pickup_weight = float(getattr(reward_cfg, "boost_pickup_weight", 0.0))
        cfg.reward.normalization_distance = float(reward_cfg.normalization_distance)
        cfg.reward.potential_gamma = float(reward_cfg.potential_gamma)

    group = SimGroup(cfg, base_seed)
    buffers = GroupBuffers.allocate(
        group.num_players,
        pin_memory=pin_memory,
        num_arenas=group.num_arenas,
    )
    group.bind_buffers(buffers.to_pointers())
    return group, buffers


def obs_from_snapshot(
    snapshot: ArenaSnapshot,
    ego_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute canonical EntityObs ([42, 24] f32, [42] u8) from a POD ArenaSnapshot."""
    entities = torch.empty((ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    mask = torch.empty((ENTITY_COUNT,), dtype=torch.uint8)
    fill_obs_from_snapshot(snapshot, ego_idx, entities.data_ptr(), mask.data_ptr())
    return entities, mask


__all__ = [
    "ArenaSnapshot",
    "BACKEND",
    "ENTITY_COUNT",
    "ENTITY_DIM",
    "GroupBufferPointers",
    "GroupBuffers",
    "MAX_CARS",
    "MatchSim",
    "NUM_ACTIONS",
    "NUM_BOOST_PADS",
    "RewardConfig",
    "SETTER_KICKOFF",
    "SETTER_PROCEDURAL",
    "SETTER_SNAPSHOT",
    "SNAPSHOT_BYTES",
    "SimConfig",
    "SimGroup",
    "TERMINAL_NORMAL",
    "TERMINAL_NOT_TERMINAL",
    "TERMINAL_TRUNCATED",
    "action_table_90",
    "build_snapshot_from_state",
    "fill_obs_from_snapshot",
    "init_rocketsim",
    "make_sim_group",
    "mirror_snapshot",
    "obs_from_snapshot",
    "snapshot_summary",
    "swap_snapshot_teams",
]
