"""Discover and instantiate Agudo2, external neural, and scripted bots strictly on CPU."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rl.eval.bots import (
    ATBAGoalShooterBot,
    ChronosBot,
    DelayedKickoffBot,
    DemoChaserBot,
    ElementBot,
    EntityTxPolicy,
    EvalPolicy,
    GoalLineCamperBot,
    LondonBot,
    NectoBot,
    NextoBot,
    TensorBot,
    policy_act_controls,
)
from rl.eval.ripple import RippleActionMode, RippleBot

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class BotSpec:
    """Metadata describing a selectable bot in the Match Setup UI."""

    bot_id: str
    display_name: str
    category: str  # "Agudo2" | "External Neural" | "Scripted" | "Custom"
    description: str
    path: str | None = None
    supports_multicar_native: bool = True


class _NearestOpponent1v1Adapter:
    """Adapts 1v1-only MLP bots (London / Element) so they can safely play in 2v2 / 2v3 / 3v3."""

    def __init__(self, inner: EvalPolicy) -> None:
        self._inner = inner
        self.name = getattr(inner, "name", "1v1_bot")
        self.native_tick_skip = getattr(inner, "native_tick_skip", 8)
        self.native_action_delay = getattr(inner, "native_action_delay", 7)

    def reset(self) -> None:
        self._inner.reset()

    def _project_1v1(self, arena_state: dict[str, Any], player_idx: int) -> tuple[dict[str, Any], int]:
        cars = arena_state["cars"]
        if len(cars) == 2:
            return arena_state, player_idx
        ego = cars[player_idx]
        ego_team = int(ego["team"])
        ex, ey, ez = ego["pos"]
        opps = [c for i, c in enumerate(cars) if i != player_idx and int(c["team"]) != ego_team]
        if not opps:
            opps = [c for i, c in enumerate(cars) if i != player_idx]
        if not opps:
            # Degenerate solo-car arena: synthesize a far-away dummy opponent
            dummy = dict(ego)
            dummy["team"] = 1 - ego_team
            dummy["pos"] = (0.0, 4800.0 if ego_team == 0 else -4800.0, 17.0)
            dummy["vel"] = (0.0, 0.0, 0.0)
            opp = dummy
        else:
            def _dist2(c: dict[str, Any]) -> float:
                cx, cy, cz = c["pos"]
                # Prefer non-demoed opponents closest to the ball/ego
                pen = 1e12 if c.get("is_demoed") else 0.0
                return pen + (cx - ex) ** 2 + (cy - ey) ** 2 + (cz - ez) ** 2

            opp = min(opps, key=_dist2)
        projected = {
            "tick_count": arena_state["tick_count"],
            "ball": arena_state["ball"],
            "boost_pads": arena_state["boost_pads"],
            "cars": [ego, opp],
        }
        return projected, 0

    def act_controls(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> np.ndarray:
        proj, pidx = self._project_1v1(arena_state, player_idx)
        return policy_act_controls(self._inner, proj, pidx, entity_obs, entity_mask, action_mask)

    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        proj, pidx = self._project_1v1(arena_state, player_idx)
        return self._inner.act(proj, pidx, entity_obs, entity_mask, action_mask)


class _SharedEntityTxView:
    """Lightweight per-slot wrapper around a shared read-only EntityTxPolicy on CPU."""

    def __init__(self, shared: EntityTxPolicy, deterministic: bool) -> None:
        self._shared = shared
        self.deterministic = deterministic
        self.name = shared.name
        self.is_factored = shared.is_factored
        self.native_tick_skip = getattr(shared, "native_tick_skip", 8)
        self.native_action_delay = getattr(shared, "native_action_delay", 7)

    def reset(self) -> None:
        pass

    def act_controls(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> np.ndarray:
        prev = self._shared.deterministic
        self._shared.deterministic = self.deterministic
        try:
            return self._shared.act_controls(arena_state, player_idx, entity_obs, entity_mask, action_mask)
        finally:
            self._shared.deterministic = prev

    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        prev = self._shared.deterministic
        self._shared.deterministic = self.deterministic
        try:
            return self._shared.act(arena_state, player_idx, entity_obs, entity_mask, action_mask)
        finally:
            self._shared.deterministic = prev


def _format_step(step: Any) -> str:
    try:
        n = int(step)
    except (TypeError, ValueError):
        return ""
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.0f}M"
    if n >= 1_000:
        return f"{n / 1e3:.0f}k"
    return str(n)


def _discover_checkpoint_specs(repo_root: Path) -> list[BotSpec]:
    runs_dir = repo_root / "runs"
    if not runs_dir.is_dir():
        return []

    found: list[tuple[int, str, BotSpec]] = []
    for meta_path in sorted(runs_dir.rglob("meta.json")):
        bundle_dir = meta_path.parent
        if not any((bundle_dir / fn).is_file() for fn in ("weights.pt", "actor.pt", "model.pt")):
            continue
        rel = bundle_dir.relative_to(runs_dir).as_posix()
        meta: dict[str, Any] = {}
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass
        step_str = _format_step(meta.get("step", 0))
        folder = bundle_dir.name
        is_primary = rel.startswith("checkpoints/")
        prefix = "Agudo2" if is_primary else "Zoo Seed"
        label = f"{prefix}: {folder}" + (f" ({step_str})" if step_str and step_str != "0" else "")
        action_space = str(meta.get("action_space", "discrete90"))
        desc = f"EntityTx CPU checkpoint ({action_space}) — {rel}"
        priority = 0 if is_primary else 1
        # Prefer gen4_2b_final / gen4_phasec_winner near the top
        sort_key = ("0_" + folder) if "final" in folder or "winner" in folder else ("1_" + folder)
        found.append(
            (
                priority,
                sort_key,
                BotSpec(
                    bot_id=f"ckpt:{rel}",
                    display_name=label,
                    category="Agudo2" if is_primary else "Agudo2 Zoo Seeds",
                    description=desc,
                    path=str(bundle_dir),
                    supports_multicar_native=True,
                ),
            )
        )
    found.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in found]


def discover_bots(repo_root: str | Path | None = None) -> list[BotSpec]:
    """Return all available CPU-runnable bots (Agudo2 checkpoints, external neural bots, scripted)."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    specs: list[BotSpec] = []

    specs.extend(_discover_checkpoint_specs(root))

    tp = root / "third_party_bots"
    if (tp / "chronos" / "shared_head.lt").is_file() and (tp / "chronos" / "policy.lt").is_file():
        specs.append(
            BotSpec(
                bot_id="ext:chronos",
                display_name="Chronos v2.1 (125B)",
                category="External Neural",
                description="KingJake's Chronos v2.1 125B GigaLearn MLP (CPU, native 1v1–3v3)",
                path=str(tp / "chronos"),
                supports_multicar_native=True,
            )
        )
    if (tp / "ripple" / "ripple-v1.1.onnx").is_file():
        specs.append(
            BotSpec(
                bot_id="ext:ripple",
                display_name="Ripple v1.1 (ONNX 30Hz)",
                category="External Neural",
                description="Rolv-Arild's Ripple v1.1 ONNX bot (CPU, native 30Hz cadence, 1v1–3v3)",
                path=str(tp / "ripple" / "ripple-v1.1.onnx"),
                supports_multicar_native=True,
            )
        )
    if (tp / "nexto" / "nexto-model.pt").is_file():
        specs.append(
            BotSpec(
                bot_id="ext:nexto",
                display_name="Nexto v2",
                category="External Neural",
                description="Nexto v2 TorchScript transformer (CPU, 1v1–3v3 & uneven)",
                path=str(tp / "nexto" / "nexto-model.pt"),
                supports_multicar_native=True,
            )
        )
    if (tp / "necto" / "necto-model.pt").is_file():
        specs.append(
            BotSpec(
                bot_id="ext:necto",
                display_name="Necto",
                category="External Neural",
                description="Necto TorchScript transformer (CPU, 1v1–3v3 & uneven)",
                path=str(tp / "necto" / "necto-model.pt"),
                supports_multicar_native=True,
            )
        )
    if (tp / "redd" / "shared_head.lt").is_file() and (tp / "redd" / "policy.lt").is_file():
        specs.append(
            BotSpec(
                bot_id="ext:london",
                display_name="London / Redd (1v1 model)",
                category="External Neural",
                description="Redd's London 1v1 MLP (CPU; tracks nearest opponent in multi-car games)",
                path=str(tp / "redd"),
                supports_multicar_native=False,
            )
        )
    if (tp / "element" / "model.p").is_file():
        specs.append(
            BotSpec(
                bot_id="ext:element",
                display_name="Element (1v1 model)",
                category="External Neural",
                description="Element 1v1 MLP (CPU; tracks nearest opponent in multi-car games)",
                path=str(tp / "element" / "model.p"),
                supports_multicar_native=False,
            )
        )
    if (tp / "tensorbot" / "blueTorchModel.pt").is_file():
        specs.append(
            BotSpec(
                bot_id="ext:tensorbot",
                display_name="TensorBot v5",
                category="External Neural",
                description="TensorBot v5 TorchScript bot (CPU)",
                path=str(tp / "tensorbot"),
                supports_multicar_native=True,
            )
        )

    specs.extend(
        [
            BotSpec(
                bot_id="script:atba",
                display_name="ATBA Goal Shooter (Scripted)",
                category="Scripted",
                description="Fast scripted striker that aligns behind the ball and shoots on goal",
            ),
            BotSpec(
                bot_id="script:delayed_kickoff",
                display_name="Delayed Kickoff (Scripted)",
                category="Scripted",
                description="Waits on kickoff then charges the ball",
            ),
            BotSpec(
                bot_id="script:goal_camper",
                display_name="Goal Line Camper (Scripted)",
                category="Scripted",
                description="Defends the goal line and clears incoming shots",
            ),
            BotSpec(
                bot_id="script:demo_chaser",
                display_name="Demo Chaser (Scripted)",
                category="Scripted",
                description="Hunts opposing cars for bumps and demolitions",
            ),
        ]
    )

    return specs


def make_custom_checkpoint_spec(bundle_dir: str | Path) -> BotSpec:
    """Create a BotSpec for a user-browsed EntityTx checkpoint directory."""
    p = Path(bundle_dir).resolve()
    if not p.is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {p}")
    if not any((p / fn).is_file() for fn in ("weights.pt", "actor.pt", "model.pt")):
        raise ValueError(f"No weights.pt, actor.pt, or model.pt found in {p}")
    return BotSpec(
        bot_id=f"custom:{p}",
        display_name=f"Custom: {p.name}",
        category="Custom",
        description=f"Custom EntityTx checkpoint at {p}",
        path=str(p),
        supports_multicar_native=True,
    )


def instantiate_bot(
    spec_or_id: BotSpec | str,
    *,
    deterministic: bool = True,
    seed: int = 0,
    repo_root: str | Path | None = None,
    shared_cache: dict[str, Any] | None = None,
) -> EvalPolicy:
    """Instantiate a CPU-only EvalPolicy for a single player slot.

    Pass a per-match `shared_cache` dict so multiple slots using the same heavy EntityTx checkpoint
    share read-only weights in memory while keeping mutable bot states completely isolated.
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    if isinstance(spec_or_id, str):
        if spec_or_id.startswith("custom:"):
            spec = make_custom_checkpoint_spec(spec_or_id[len("custom:") :])
        else:
            all_specs = {s.bot_id: s for s in discover_bots(root)}
            if spec_or_id not in all_specs:
                raise KeyError(f"Unknown bot_id: {spec_or_id!r}")
            spec = all_specs[spec_or_id]
    else:
        spec = spec_or_id

    bid = spec.bot_id
    cache = shared_cache if shared_cache is not None else {}

    if bid.startswith("ckpt:") or bid.startswith("custom:"):
        assert spec.path is not None
        cache_key = f"entity_tx::{Path(spec.path).resolve()}"
        shared = cache.get(cache_key)
        if shared is None:
            shared = EntityTxPolicy(spec.path, device="cpu", deterministic=deterministic)
            cache[cache_key] = shared
        return _SharedEntityTxView(shared, deterministic=deterministic)

    if bid == "ext:chronos":
        assert spec.path is not None
        return ChronosBot(spec.path, device="cpu")

    if bid == "ext:ripple":
        assert spec.path is not None
        mode = RippleActionMode.DETERMINISTIC if deterministic else RippleActionMode.STOCHASTIC
        return RippleBot(
            model_path=spec.path,
            mode=mode,
            seed=int(seed),
            collision_meshes_dir=root / "assets",
        )

    if bid == "ext:nexto":
        assert spec.path is not None
        return NextoBot(spec.path, device="cpu")

    if bid == "ext:necto":
        assert spec.path is not None
        return NectoBot(spec.path, device="cpu")

    if bid == "ext:london":
        assert spec.path is not None
        return _NearestOpponent1v1Adapter(LondonBot(spec.path, device="cpu"))

    if bid == "ext:element":
        assert spec.path is not None
        return _NearestOpponent1v1Adapter(ElementBot(spec.path, device="cpu"))

    if bid == "ext:tensorbot":
        assert spec.path is not None
        return TensorBot(spec.path, device="cpu")

    if bid == "script:atba":
        return ATBAGoalShooterBot()
    if bid == "script:delayed_kickoff":
        return DelayedKickoffBot()
    if bid == "script:goal_camper":
        return GoalLineCamperBot()
    if bid == "script:demo_chaser":
        return DemoChaserBot()

    raise ValueError(f"Unsupported bot spec: {spec!r}")


def default_bot_id(specs: list[BotSpec], prefer: tuple[str, ...] = ("ckpt:checkpoints/gen4_2b_final", "ckpt:checkpoints/gen4_phasec_winner", "ext:nexto", "script:atba")) -> str:
    by_id = {s.bot_id for s in specs}
    for candidate in prefer:
        if candidate in by_id:
            return candidate
    return specs[0].bot_id if specs else "script:atba"
