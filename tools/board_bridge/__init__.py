"""Standalone cross-device Board SSE -> Antigravity bridge sidecar (`tools.board_bridge`).

Zero Discord dependencies. Connects outbound over HTTPS SSE to
`/api/v1/board/stream` using a provisioned `agdev_...` device key and wakes
a local Antigravity conversation via `agentapi send-message` under a strict
5-layer echo-loop and authority isolation policy.
"""
from __future__ import annotations

__all__ = [
    "BoardBridgeConfig",
    "BoardBridgeDaemon",
    "BoardBridgeStateStore",
    "BoardWakePolicy",
    "WakeDecision",
]
