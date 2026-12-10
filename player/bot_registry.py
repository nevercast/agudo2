"""Discover and instantiate Agudo2, external neural, and scripted bots strictly on CPU."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace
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
    GalactusBot,
    GoalLineCamperBot,
    LondonBot,
    NectoBot,
    NextoBot,
    TensorBot,
    policy_act_controls,
)
from rl.eval.ripple import RippleActionMode, RippleBot

REPO_ROOT = Path(__file__).resolve().parents[1]
PLAYER_DISPLAY_NAMES_PATH = Path(__file__).resolve().parent / "vis" / "player_model_names.json"


def load_display_name_overrides(path: str | Path | None = None) -> dict[str, str]:
    """Load player-only bot display name overrides `{bot_id: custom_name}` (never affects training/eval)."""
    p = Path(path) if path is not None else PLAYER_DISPLAY_NAMES_PATH
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in raw.items():
        ks = str(k).strip()
        vs = str(v).strip()
        if ks and vs:
            out[ks] = vs
    return out


def save_display_name_overrides(overrides: dict[str, str], path: str | Path | None = None) -> Path:
    """Persist player-only bot display name overrides atomically (blank values revert to default)."""
    p = Path(path) if path is not None else PLAYER_DISPLAY_NAMES_PATH
    clean = {str(k).strip(): str(v).strip() for k, v in overrides.items() if str(k).strip() and str(v).strip()}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(clean, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p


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

    def __init__(self, shared: EntityTxPolicy, deterministic: bool, temperature: float | None = None) -> None:
        self._shared = shared
        if temperature is None:
            self.temperature = 0.0 if deterministic else 1.0
        else:
            self.temperature = max(0.0, float(temperature))
        self.deterministic = bool(self.temperature <= 0.0)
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
        prev_d = self._shared.deterministic
        prev_t = getattr(self._shared, "temperature", 0.0 if prev_d else 1.0)
        self._shared.deterministic = self.deterministic
        self._shared.temperature = self.temperature
        try:
            return self._shared.act_controls(arena_state, player_idx, entity_obs, entity_mask, action_mask)
        finally:
            self._shared.deterministic = prev_d
            self._shared.temperature = prev_t

    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        prev_d = self._shared.deterministic
        prev_t = getattr(self._shared, "temperature", 0.0 if prev_d else 1.0)
        self._shared.deterministic = self.deterministic
        self._shared.temperature = self.temperature
        try:
            return self._shared.act(arena_state, player_idx, entity_obs, entity_mask, action_mask)
        finally:
            self._shared.deterministic = prev_d
            self._shared.temperature = prev_t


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
        is_gen5_primary = (
            rel.startswith("tier2_ablations/checkpoints/")
            or rel.startswith("phase4_core/checkpoints/")
        )
        is_primary = is_gen5_primary or rel.startswith("checkpoints/")
        prefix = "Agudo2" if is_primary else "Zoo Seed"
        label = f"{prefix}: {folder}" + (f" ({step_str})" if step_str and step_str != "0" else "")
        action_space = str(meta.get("action_space", "discrete90"))
        desc = f"EntityTx CPU checkpoint ({action_space}) — {rel}"
        if rel.startswith("tier2_ablations/checkpoints/"):
            priority = 0
            # Sort newest Tier-2 arms (21b before 21a) at the top
            sort_key = ("0_" if "21b" in folder else "1_") + folder
        elif rel.startswith("phase4_core/checkpoints/"):
            priority = 1
            sort_key = ("0_" if folder.endswith("_4b") else "1_") + folder
        elif rel.startswith("checkpoints/"):
            priority = 2
            # Prefer gen4_2b_final / gen4_phasec_winner near the top of legacy checkpoints
            sort_key = ("0_" + folder) if "final" in folder or "winner" in folder else ("1_" + folder)
        else:
            priority = 3
            sort_key = folder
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


def discover_bots(
    repo_root: str | Path | None = None,
    *,
    apply_overrides: bool = True,
    overrides_path: str | Path | None = None,
) -> list[BotSpec]:
    """Return all available CPU-runnable bots (Agudo2 checkpoints, external neural bots, scripted).

    When `apply_overrides` is True (default), player-only custom display names from
    `player_model_names.json` are applied to `BotSpec.display_name`.
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    specs: list[BotSpec] = []

    specs.extend(_discover_checkpoint_specs(root))

    tp = root / "third_party_bots"
    if (tp / "galactus" / "SHARED_HEAD.lt").is_file() and (tp / "galactus" / "POLICY.lt").is_file():
        specs.append(
            BotSpec(
                bot_id="ext:galactus",
                display_name="Galactus v2 (201B)",
                category="External Neural",
                description="SoldierDoge's GalactusV2 201.35B GigaLearn MLP (CPU, native 1v1–3v3)",
                path=str(tp / "galactus"),
                supports_multicar_native=True,
            )
        )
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
        has_bcm = (tp / "ripple" / "ripple-v1.1-bcm.onnx").is_file()
        specs.append(
            BotSpec(
                bot_id="ext:ripple",
                display_name="Ripple v1.1 (ONNX 30Hz + BCM)" if has_bcm else "Ripple v1.1 (ONNX 30Hz)",
                category="External Neural",
                description=(
                    "Rolv-Arild's Ripple v1.1 ONNX bot (CPU, KL+BCM mode, stochastic kickoffs, native 30Hz, 1v1–3v3)"
                    if has_bcm
                    else "Rolv-Arild's Ripple v1.1 ONNX bot (CPU, native 30Hz cadence, 1v1–3v3)"
                ),
                path=str(tp / "ripple" / "ripple-v1.1.onnx"),
                supports_multicar_native=True,
            )
        )
    if (tp / "nexto" / "nexto-model.pt").is_file():
        specs.append(
            BotSpec(
                bot_id="ext:nexto",
                display_name="Nexto v2 (RLBot KO)",
                category="External Neural",
                description="Nexto v2 TorchScript transformer (CPU, official RLBot scripted + stochastic kickoffs, 1v1–3v3)",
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

    if apply_overrides:
        overrides = load_display_name_overrides(overrides_path)
        if overrides:
            specs = [
                replace(s, display_name=overrides[s.bot_id]) if s.bot_id in overrides else s
                for s in specs
            ]

    return specs


def make_custom_checkpoint_spec(
    bundle_dir: str | Path,
    *,
    apply_overrides: bool = True,
    overrides_path: str | Path | None = None,
) -> BotSpec:
    """Create a BotSpec for a user-browsed EntityTx checkpoint directory."""
    p = Path(bundle_dir).resolve()
    if not p.is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {p}")
    if not any((p / fn).is_file() for fn in ("weights.pt", "actor.pt", "model.pt")):
        raise ValueError(f"No weights.pt, actor.pt, or model.pt found in {p}")
    bot_id = f"custom:{p}"
    disp = f"Custom: {p.name}"
    if apply_overrides:
        overrides = load_display_name_overrides(overrides_path)
        if bot_id in overrides:
            disp = overrides[bot_id]
    return BotSpec(
        bot_id=bot_id,
        display_name=disp,
        category="Custom",
        description=f"Custom EntityTx checkpoint at {p}",
        path=str(p),
        supports_multicar_native=True,
    )


def instantiate_bot(
    spec_or_id: BotSpec | str,
    *,
    deterministic: bool = True,
    temperature: float | None = None,
    seed: int = 0,
    repo_root: str | Path | None = None,
    shared_cache: dict[str, Any] | None = None,
) -> EvalPolicy:
    """Instantiate a CPU-only EvalPolicy for a single player slot.

    Pass a per-match `shared_cache` dict so multiple slots using the same heavy EntityTx checkpoint
    share read-only weights in memory while keeping mutable bot states completely isolated.
    """
    eff_temp = (0.0 if deterministic else 1.0) if temperature is None else max(0.0, float(temperature))
    is_det = bool(eff_temp <= 0.0)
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
            shared = EntityTxPolicy(spec.path, device="cpu", deterministic=is_det, temperature=eff_temp)
            cache[cache_key] = shared
        return _SharedEntityTxView(shared, deterministic=is_det, temperature=eff_temp)

    if bid == "ext:galactus":
        assert spec.path is not None
        return GalactusBot(
            spec.path,
            device="cpu",
            temperature=eff_temp,
            collision_meshes_dir=root / "assets",
            seed=int(seed),
        )

    if bid == "ext:chronos":
        assert spec.path is not None
        return ChronosBot(spec.path, device="cpu", temperature=eff_temp)

    if bid == "ext:ripple":
        assert spec.path is not None
        bcm_path = Path(spec.path).with_name("ripple-v1.1-bcm.onnx")
        if bcm_path.is_file():
            # Match official RLBot Ripple: BCM-guided KL action selection + stochastic kickoffs
            mode = RippleActionMode.KL
            base_arg: Path | None = bcm_path
        else:
            mode = RippleActionMode.DETERMINISTIC if is_det else RippleActionMode.STOCHASTIC
            base_arg = None
        return RippleBot(
            model_path=spec.path,
            base_path=base_arg,
            mode=mode,
            temperature=eff_temp,
            stochastic_kickoffs=True,
            seed=int(seed),
            collision_meshes_dir=root / "assets",
        )

    if bid == "ext:nexto":
        assert spec.path is not None
        return NextoBot(
            spec.path,
            device="cpu",
            temperature=eff_temp,
            hardcoded_kickoffs=True,
            stochastic_kickoffs=True,
            seed=int(seed),
        )

    if bid == "ext:necto":
        assert spec.path is not None
        return NectoBot(spec.path, device="cpu", temperature=eff_temp)

    if bid == "ext:london":
        assert spec.path is not None
        return _NearestOpponent1v1Adapter(LondonBot(spec.path, device="cpu", temperature=eff_temp))

    if bid == "ext:element":
        assert spec.path is not None
        return _NearestOpponent1v1Adapter(ElementBot(spec.path, device="cpu", temperature=eff_temp))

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


_RLGYM_NEXTO_ELO: dict[str, float] = {
    "1v1": 1102.0,
    "2v2": 1596.0,
    "3v3": 1512.0,
}
_EXT_BOT_TO_LEDGER_NAME: dict[str, str] = {
    "ext:galactus": "external_galactus",
    "ext:chronos": "external_chronos",
    "ext:ripple": "external_ripple",
    "ext:nexto": "external_nexto",
    "ext:necto": "external_necto",
    "ext:london": "external_london",
    "ext:element": "external_element",
    "ext:tensorbot": "external_tensorbot",
}
_LEDGER_ELO_CACHE: dict[tuple[str, str], dict[str, float]] = {}


def _load_gauntlet_elo_table(repo_root: Path, mode: str) -> dict[str, float]:
    """Load re-anchored Gauntlet Elo ratings (anchored to external_nexto for `mode`) from runs/**/ledger.sqlite."""
    key = (str(repo_root.resolve()), mode)
    cached = _LEDGER_ELO_CACHE.get(key)
    if cached is not None:
        return cached

    import sqlite3

    anchor_elo = _RLGYM_NEXTO_ELO.get(mode, 1596.0)
    runs_dir = repo_root / "runs"
    elo_map: dict[str, float] = {}
    if not runs_dir.is_dir():
        _LEDGER_ELO_CACHE[key] = elo_map
        return elo_map

    # Priority order: newest 8-anchor ledger first, then Phase-C fixed-nexto, then 6-anchor, then any others
    preferred = [
        runs_dir / "gauntlet_8anchor_5b_ledger" / "ledger.sqlite",
        runs_dir / "phase_c_eval" / "gauntlet_fixed_nexto_ledger" / "ledger.sqlite",
        runs_dir / "gauntlet_6anchor_ledger" / "ledger.sqlite",
    ]
    seen: set[Path] = set()
    ordered: list[Path] = []
    for p in preferred:
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                ordered.append(rp)
    for p in sorted(runs_dir.rglob("ledger.sqlite")):
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            ordered.append(rp)

    for db_path in ordered:
        try:
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cur = con.cursor()
            cands = {
                str(r[0]): (str(r[1]), int(r[2] or 0), str(r[3] or ""))
                for r in cur.execute("SELECT policy_hash, name, step, source_run_id FROM candidates")
            }
            row = cur.execute("SELECT body FROM ratings ORDER BY rowid DESC LIMIT 1").fetchone()
            con.close()
            if not row or not row[0]:
                continue
            rats = json.loads(row[0])
            # Find external_nexto in this ledger to rebase all ratings onto consistent RLGym mode Elo
            nexto_raw: float | None = None
            for h, info in rats.items():
                nm = cands.get(h, ("", 0, ""))[0]
                if nm == "external_nexto":
                    nexto_raw = float(info.get("elo", 0.0))
                    break
            if nexto_raw is None:
                continue
            shift = anchor_elo - nexto_raw
            for h, info in rats.items():
                nm, stp, run_id = cands.get(h, ("", 0, ""))
                if not nm:
                    continue
                val = float(info.get("elo", 0.0)) + shift
                if not math.isfinite(val) or val < -500.0 or val > 4000.0:
                    continue
                if nm not in elo_map:
                    elo_map[nm] = val
                if run_id and stp > 0:
                    rk = f"{run_id}@step{stp}"
                    if rk not in elo_map:
                        elo_map[rk] = val
        except Exception:
            continue

    _LEDGER_ELO_CACHE[key] = elo_map
    return elo_map


def resolve_bot_telemetry(
    bot_id: str,
    spec: BotSpec | None,
    *,
    repo_root: str | Path | None = None,
    mode: str = "2v2",
) -> tuple[int | None, float | None, str]:
    """Return `(steps, estimated_elo, category)` for a bot slot (omitting unavailable fields as None)."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    category = spec.category if spec is not None else (
        "Agudo2" if (bot_id.startswith("ckpt:") or bot_id.startswith("custom:")) else
        "External Neural" if bot_id.startswith("ext:") else "Scripted"
    )
    steps: int | None = None
    elo: float | None = None
    run_name = ""

    if spec is not None and spec.path and (bot_id.startswith("ckpt:") or bot_id.startswith("custom:")):
        meta_path = Path(spec.path) / "meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                st = int(meta.get("step", 0) or 0)
                if st > 0:
                    steps = st
                run_name = str(meta.get("run_name", "") or "")
                for ek in ("elo", "gauntlet_elo", "estimated_elo"):
                    if meta.get(ek) is not None:
                        ev = float(meta[ek])
                        if math.isfinite(ev):
                            elo = ev
                            break
            except Exception:
                pass

    if elo is None:
        elo_table = _load_gauntlet_elo_table(root, mode)
        if bot_id in _EXT_BOT_TO_LEDGER_NAME:
            lname = _EXT_BOT_TO_LEDGER_NAME[bot_id]
            if lname in elo_table:
                elo = elo_table[lname]
            elif bot_id == "ext:nexto":
                elo = _RLGYM_NEXTO_ELO.get(mode, 1596.0)
        elif run_name and steps is not None:
            exact_key = f"{run_name}@step{steps}"
            if exact_key in elo_table:
                elo = elo_table[exact_key]
            else:
                # Match same run_name within +-2% step tolerance
                prefix = f"{run_name}@step"
                best_diff = float("inf")
                best_val: float | None = None
                for k, v in elo_table.items():
                    if k.startswith(prefix):
                        try:
                            ks = int(k[len(prefix):])
                        except ValueError:
                            continue
                        diff = abs(ks - steps)
                        if diff <= max(500_000, int(0.02 * steps)) and diff < best_diff:
                            best_diff = diff
                            best_val = v
                if best_val is not None:
                    elo = best_val

    if elo is not None:
        elo = round(float(elo), 1)
    return steps, elo, category
