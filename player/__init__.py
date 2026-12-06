"""Agudo2 offline RocketSim v3 Match Player built on BeautifulVis."""
from __future__ import annotations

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
