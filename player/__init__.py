"""Agudo2 offline RocketSim v3 Match Player built on BeautifulVis."""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from player.bot_registry import BotSpec, discover_bots, instantiate_bot
from player.match_engine import MatchConfig, MatchProgress, simulate_match
from player.replay import GoalMarker, MatchReplay, PlayerInfo

__all__ = [
    "BotSpec",
    "GoalMarker",
    "MatchConfig",
    "MatchProgress",
    "MatchReplay",
    "PlayerInfo",
    "discover_bots",
    "instantiate_bot",
    "simulate_match",
]
