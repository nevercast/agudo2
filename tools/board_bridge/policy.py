"""5-layer echo-loop & authority isolation policy for `tools.board_bridge`."""
from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

SUPPRESSED_PEER_KINDS: frozenset[str] = frozenset({"ack", "status", "fyi", "no_wake"})


@dataclass(frozen=True, slots=True)
class WakeDecision:
    should_wake: bool
    reason: str
    authority: Literal["admin", "peer", "self", "ignored"] = "ignored"
    hop: int = 0
    use_as_user: bool = False


class SlidingWindowRateLimiter:
    """Bounded sliding-window rate limiter for peer-triggered wakeups."""

    def __init__(
        self,
        *,
        max_events: int = 10,
        window_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_events = max(1, int(max_events))
        self.window_s = max(1.0, float(window_s))
        self._clock = clock
        self._timestamps: deque[float] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    def allow_and_record(self) -> bool:
        now = float(self._clock())
        self._prune(now)
        if len(self._timestamps) >= self.max_events:
            return False
        self._timestamps.append(now)
        return True

    def remaining(self) -> int:
        now = float(self._clock())
        self._prune(now)
        return max(0, self.max_events - len(self._timestamps))


class BoardWakePolicy:
    """Evaluates whether an inbound board message should wake the local Antigravity conversation.

    Guardrail layers:
      1. Unspoofable self-filter: compares server-stamped `device_id` against `self_device_id`.
      2. Topic filter & explicit opt-in wake contract (`metadata.wake`, `metadata.kind`,
         `metadata.target_devices`, and `@<self_device_name>` mention matching).
      3. Hop-count circuit breaker (`hop >= max_hops` dropped for peer wakes; `admin` resets to 0).
      4. Sliding-window rate limit for peer wakes (human `admin` is never starved by peers).
      5. Authority isolation: `admin` may use `--as-user`; peers default to `--title` only.
    """

    def __init__(
        self,
        *,
        self_device_id: str,
        self_device_name: str,
        subscribed_topics: tuple[str, ...] = ("*",),
        max_hops: int = 5,
        admin_as_user: str = "auto",
        peer_as_user: bool = False,
        rate_limiter: SlidingWindowRateLimiter | None = None,
    ) -> None:
        self.self_device_id = str(self_device_id).strip()
        self.self_device_name = str(self_device_name).strip()
        self.subscribed_topics = tuple(t.strip().lower().lstrip("#") for t in subscribed_topics if t.strip())
        self.subscribe_all = (not self.subscribed_topics) or ("*" in self.subscribed_topics)
        self.max_hops = max(1, int(max_hops))
        self.admin_as_user = str(admin_as_user or "auto").strip().lower()
        self.peer_as_user = bool(peer_as_user)
        self.rate_limiter = rate_limiter or SlidingWindowRateLimiter()
        self._mention_re = (
            re.compile(
                rf"(?<![A-Za-z0-9_-])@{re.escape(self.self_device_name)}(?![A-Za-z0-9_-])",
                re.IGNORECASE,
            )
            if self.self_device_name
            else None
        )

    def _topic_allowed(self, topic: str) -> bool:
        if self.subscribe_all:
            return True
        return topic.strip().lower().lstrip("#") in self.subscribed_topics

    def _is_targeted(self, message: str, meta: dict[str, Any]) -> tuple[bool, bool]:
        """Returns `(in_target_devices, has_at_mention)`."""
        in_targets = False
        raw_targets = meta.get("target_devices")
        if isinstance(raw_targets, (list, tuple, set)):
            lowered = {str(x).strip().lower() for x in raw_targets if str(x).strip()}
            if (
                (self.self_device_name and self.self_device_name.lower() in lowered)
                or (self.self_device_id and self.self_device_id.lower() in lowered)
            ):
                in_targets = True
        has_mention = bool(self._mention_re and self._mention_re.search(message or ""))
        return in_targets, has_mention

    @staticmethod
    def _parse_hop(meta: dict[str, Any]) -> int:
        raw = meta.get("hop", 0)
        try:
            return max(0, int(raw or 0))
        except (TypeError, ValueError):
            return 0

    def evaluate(self, msg: dict[str, Any]) -> WakeDecision:
        if not isinstance(msg, dict):
            return WakeDecision(False, "invalid_payload", "ignored")

        sender_id = str(msg.get("device_id") or "").strip()
        topic = str(msg.get("topic") or "").strip().lower()
        body = str(msg.get("message") or "")
        meta = msg.get("metadata") if isinstance(msg.get("metadata"), dict) else {}

        # Layer 1: Unspoofable self-filter (server-stamped device_id)
        if self.self_device_id and sender_id == self.self_device_id:
            return WakeDecision(False, "self_message", "self")

        # Layer 2a: Subscribed topic filter
        if not self._topic_allowed(topic):
            return WakeDecision(False, "topic_not_subscribed", "ignored")

        kind = str(meta.get("kind") or "").strip().lower()
        wake_flag = meta.get("wake")

        # Layer 2b: Human admin authority (wakes by default unless wake=False or kind=no_wake)
        if sender_id == "admin":
            if wake_flag is False or kind == "no_wake":
                return WakeDecision(False, "admin_opt_out", "admin", hop=0)
            return WakeDecision(
                should_wake=True,
                reason="admin_wake",
                authority="admin",
                hop=0,
                use_as_user=(self.admin_as_user != "false"),
            )

        # Layer 2c: Peer agent strict opt-in wake contract
        if kind in SUPPRESSED_PEER_KINDS:
            return WakeDecision(False, f"suppressed_kind:{kind}", "peer")
        if wake_flag is False:
            return WakeDecision(False, "peer_wake_false", "peer")

        in_targets, has_mention = self._is_targeted(body, meta)
        if not (in_targets or has_mention):
            return WakeDecision(False, "not_addressed_to_self", "peer")
        if not (wake_flag is True or has_mention):
            return WakeDecision(False, "wake_not_requested", "peer")

        # Layer 3: Hop-count circuit breaker (resets only on human admin posts)
        hop = self._parse_hop(meta)
        if hop >= self.max_hops:
            return WakeDecision(False, f"hop_limit_exceeded:{hop}>={self.max_hops}", "peer", hop=hop)

        # Layer 4: Sliding-window rate limit for peer wakes
        if not self.rate_limiter.allow_and_record():
            return WakeDecision(False, "peer_rate_limited", "peer", hop=hop)

        # Layer 5: Authority isolation (peers NEVER use --as-user unless explicitly enabled)
        return WakeDecision(
            should_wake=True,
            reason="peer_targeted_wake",
            authority="peer",
            hop=hop,
            use_as_user=self.peer_as_user,
        )
