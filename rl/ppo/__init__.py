from .buffer import RolloutSlot
from .exit_buffer import ExItReplayBuffer
from .gae import combine_advantages, compute_two_head_gae
from .learner import PPOLearner
from .runner import AsyncPPORunner

__all__ = [
    "AsyncPPORunner",
    "ExItPhaseOrchestrator",
    "ExItReplayBuffer",
    "PPOLearner",
    "RolloutSlot",
    "combine_advantages",
    "compute_two_head_gae",
]


def __getattr__(name: str):
    if name == "ExItPhaseOrchestrator":
        from .exit_phase import ExItPhaseOrchestrator

        return ExItPhaseOrchestrator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
