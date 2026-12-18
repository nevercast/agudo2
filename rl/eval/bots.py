"""Gauntlet policy adapters: EntityTx checkpoints, scripted cheese bots, Nexto, and London/Redd."""
from __future__ import annotations

from collections import OrderedDict
import math
from pathlib import Path
import pickle
from typing import Any, Protocol
import zipfile

import numpy as np
import torch
import torch.nn as nn

from rl.eval.ripple import RippleActionMode, RippleBot
from rl.models import (
    factored_active_axis_mask,
    greedy_factored_controls,
    sample_factored_gumbel_max,
)
from rl.zoo.bundle import load_checkpoint_bundle
from sim_core import NUM_ACTIONS

# Exact RLGym / CommonValues 34-pad order used by AdvancedObs (London) and Nexto.
COMMON_BOOST_LOCATIONS: np.ndarray = np.array(
    [
        [0.0, -4240.0, 70.0],
        [-1792.0, -4184.0, 70.0],
        [1792.0, -4184.0, 70.0],
        [-3072.0, -4096.0, 73.0],
        [3072.0, -4096.0, 73.0],
        [-940.0, -3308.0, 70.0],
        [940.0, -3308.0, 70.0],
        [0.0, -2816.0, 70.0],
        [-3584.0, -2484.0, 70.0],
        [3584.0, -2484.0, 70.0],
        [-1788.0, -2300.0, 70.0],
        [1788.0, -2300.0, 70.0],
        [-2048.0, -1036.0, 70.0],
        [0.0, -1024.0, 70.0],
        [2048.0, -1036.0, 70.0],
        [-3584.0, 0.0, 73.0],
        [-1024.0, 0.0, 70.0],
        [1024.0, 0.0, 70.0],
        [3584.0, 0.0, 73.0],
        [-2048.0, 1036.0, 70.0],
        [0.0, 1024.0, 70.0],
        [2048.0, 1036.0, 70.0],
        [-1788.0, 2300.0, 70.0],
        [1788.0, 2300.0, 70.0],
        [-3584.0, 2484.0, 70.0],
        [3584.0, 2484.0, 70.0],
        [0.0, 2816.0, 70.0],
        [-940.0, 3310.0, 70.0],
        [940.0, 3308.0, 70.0],
        [-3072.0, 4096.0, 73.0],
        [3072.0, 4096.0, 73.0],
        [-1792.0, 4184.0, 70.0],
        [1792.0, 4184.0, 70.0],
        [0.0, 4240.0, 70.0],
    ],
    dtype=np.float32,
)

# Ground indices in DefaultAction90V2:
#   throttle=-1, steer=0, boost=0, hb=0 -> idx 2
#   throttle= 0, steer=0, boost=0, hb=0 -> idx 8 (coast)
#   throttle=+1, steer=-1, boost=0/1    -> idx 12 / 14
#   throttle=+1, steer= 0, boost=0/1    -> idx 16 / 18
#   throttle=+1, steer=+1, boost=0/1    -> idx 20 / 22
_ACT_REVERSE = 2
_ACT_COAST = 8
_ACT_FWD_LEFT = 12
_ACT_FWD_LEFT_HB = 13
_ACT_FWD_LEFT_BOOST = 14
_ACT_FWD = 16
_ACT_FWD_BOOST = 18
_ACT_FWD_RIGHT = 20
_ACT_FWD_RIGHT_HB = 21
_ACT_FWD_RIGHT_BOOST = 22


def _extract_jit_state_dict_from_zip(path: Path) -> dict[str, torch.Tensor]:
    """Extract a state_dict directly from a TorchScript zip archive without torch.jit.load."""

    with zipfile.ZipFile(path, "r") as zf:
        pkl_names = [name for name in zf.namelist() if name.endswith("/data.pkl") or name == "data.pkl"]
        if not pkl_names:
            raise RuntimeError(f"TorchScript archive {path} does not contain data.pkl")
        pkl_name = pkl_names[0]
        root_dir = pkl_name[: -len("data.pkl")]
        dummy_classes: dict[tuple[str, str], type] = {}

        class _JitStub:
            def __setstate__(self, state: Any) -> None:
                self._jit_state = state

        class _JitUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str) -> Any:
                if module == "torch._utils" and hasattr(torch._utils, name):
                    return getattr(torch._utils, name)
                if module == "torch" and hasattr(torch, name):
                    return getattr(torch, name)
                if module == "collections" and name == "OrderedDict":
                    return OrderedDict
                key = (module, name)
                cls = dummy_classes.get(key)
                if cls is None:
                    cls = type(name, (_JitStub,), {"__module__": module})
                    dummy_classes[key] = cls
                return cls

            def persistent_load(self, saved_id: Any) -> Any:
                if not isinstance(saved_id, tuple) or len(saved_id) < 3 or saved_id[0] != "storage":
                    raise pickle.UnpicklingError(f"Unsupported persistent_load id in {path}: {saved_id!r}")
                storage_type, key = saved_id[1], saved_id[2]
                dtype = getattr(storage_type, "dtype", None)
                if dtype is None:
                    dtype = storage_type().dtype
                raw = zf.read(f"{root_dir}data/{key}")
                if len(raw) == 0:
                    return torch.empty(0, dtype=dtype)._typed_storage()
                return torch.frombuffer(bytearray(raw), dtype=dtype).clone()._typed_storage()

        with zf.open(pkl_name, "r") as fp:
            root_obj = _JitUnpickler(fp).load()

    out: dict[str, torch.Tensor] = {}

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, torch.Tensor):
            if prefix:
                out[prefix] = node.detach().clone()
            return
        if hasattr(node, "_jit_state"):
            _walk(node._jit_state, prefix)
            return
        if isinstance(node, dict):
            for key, val in node.items():
                if key in ("training", "_is_full_backward_hook"):
                    continue
                next_prefix = f"{prefix}.{key}" if prefix else str(key)
                _walk(val, next_prefix)

    _walk(root_obj, "")
    return out


def _load_jit_state_dict(path: Path) -> dict[str, torch.Tensor]:
    """Load a TorchScript archive's state_dict, falling back to zip parsing on PyTorch >=2.16."""
    jit_load = getattr(torch.jit, "load", None)
    if callable(jit_load):
        return {k: v.detach().clone() for k, v in jit_load(str(path), map_location="cpu").state_dict().items()}
    return _extract_jit_state_dict_from_zip(path)


def _load_jit_module(path: Path, device: str | torch.device) -> Any:
    """Load an executable TorchScript module, raising a clear error if torch.jit.load is absent."""
    jit_load = getattr(torch.jit, "load", None)
    if callable(jit_load):
        return jit_load(str(path), map_location=device)
    raise RuntimeError(
        f"torch.jit.load is unavailable in PyTorch {torch.__version__}; "
        f"cannot load traced TorchScript bot {path} (install torch<2.15 or convert weights)."
    )


def _make_action_table_90() -> np.ndarray:
    rows: list[list[float]] = []
    for throttle in (-1.0, 0.0, 1.0):
        for steer in (-1.0, 0.0, 1.0):
            for boost in (0.0, 1.0):
                for hb in (0.0, 1.0):
                    if boost == 1.0 and throttle != 1.0:
                        continue
                    rows.append([throttle, steer, 0.0, steer, 0.0, 0.0, boost, hb])
    for pitch in (-1.0, 0.0, 1.0):
        for yaw in (-1.0, 0.0, 1.0):
            for roll in (-1.0, 0.0, 1.0):
                for jump in (0.0, 1.0):
                    for boost in (0.0, 1.0):
                        if jump == 1.0 and yaw != 0.0:
                            continue
                        if pitch == 0.0 and roll == 0.0 and jump == 0.0:
                            continue
                        hb = 1.0 if (jump == 1.0 and (pitch != 0.0 or yaw != 0.0 or roll != 0.0)) else 0.0
                        rows.append([boost, yaw, pitch, yaw, roll, jump, boost, hb])
    arr = np.asarray(rows, dtype=np.float32)
    assert arr.shape == (NUM_ACTIONS, 8)
    return arr


ACTION_TABLE_90 = _make_action_table_90()


class EvalPolicy(Protocol):
    name: str

    def reset(self) -> None: ...

    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int: ...


def _legal_or_fallback(idx: int, action_mask: torch.Tensor) -> int:
    if 0 <= idx < NUM_ACTIONS and int(action_mask[idx].item()) != 0:
        return idx
    legal = torch.nonzero(action_mask, as_tuple=False)
    if legal.numel() == 0:
        return _ACT_COAST
    return int(legal[0].item())


def _drive_toward(
    car: dict[str, Any],
    target_xy: tuple[float, float],
    action_mask: torch.Tensor,
    *,
    use_boost: bool = True,
    stop_dist: float = 0.0,
) -> int:
    cx, cy, _ = car["pos"]
    fx, fy, _ = car["forward"]
    rx, ry, _ = car["right"]
    dx = target_xy[0] - cx
    dy = target_xy[1] - cy
    dist = math.hypot(dx, dy)
    if stop_dist > 0.0 and dist < stop_dist:
        return _legal_or_fallback(_ACT_COAST, action_mask)
    if dist < 1e-5:
        return _legal_or_fallback(_ACT_COAST, action_mask)

    fwd_dot = (dx * fx + dy * fy) / dist
    right_dot = (dx * rx + dy * ry) / dist
    can_boost = use_boost and car["boost"] > 1.0 and fwd_dot > 0.90

    if fwd_dot < -0.2:
        # Sharp powerslide turn around
        steer_act = _ACT_FWD_RIGHT_HB if right_dot >= 0.0 else _ACT_FWD_LEFT_HB
        return _legal_or_fallback(steer_act, action_mask)

    sharp_turn = fwd_dot < 0.65 and dist > 250.0
    if right_dot > 0.12:
        if sharp_turn:
            act = _ACT_FWD_RIGHT_HB
        else:
            act = _ACT_FWD_RIGHT_BOOST if can_boost else _ACT_FWD_RIGHT
    elif right_dot < -0.12:
        if sharp_turn:
            act = _ACT_FWD_LEFT_HB
        else:
            act = _ACT_FWD_LEFT_BOOST if can_boost else _ACT_FWD_LEFT
    else:
        act = _ACT_FWD_BOOST if can_boost else _ACT_FWD
    return _legal_or_fallback(act, action_mask)


def _sample_logits(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Return argmax indices when temperature <= 0, else temperature-scaled categorical samples along dim=-1."""
    t = float(temperature)
    if t <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits.float() / t
    probs = torch.softmax(scaled, dim=-1)
    flat = probs.reshape(-1, probs.shape[-1])
    picks = torch.multinomial(flat, 1).squeeze(-1)
    return picks.reshape(probs.shape[:-1])


# ---------------------------------------------------------------------------
# 1) agudo2 EntityTx Checkpoint Policy Adapter
# ---------------------------------------------------------------------------
class EntityTxPolicy:
    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        device: str | torch.device = "cpu",
        deterministic: bool = True,
        temperature: float | None = None,
        use_bf16: bool | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.model, self.meta, _ = load_checkpoint_bundle(bundle_dir, device=self.device, load_train_state=False)
        self.model.eval()
        self.is_factored = bool(getattr(self.model, "is_factored", False))
        if use_bf16 is None:
            self.use_bf16 = bool(self.device.type == "cuda" and getattr(self.model.cfg, "use_bf16", True))
        else:
            self.use_bf16 = bool(use_bf16 and self.device.type == "cuda")
        trunk = getattr(self.model, "actor_trunk", None)
        pad_attn = getattr(trunk, "pad_cross_attn", None)
        pad_kv = getattr(pad_attn, "pad_kv", None)
        self._pad_dim = int(getattr(pad_kv, "in_features", 11))
        if temperature is None:
            self.temperature = 0.0 if deterministic else 1.0
        else:
            self.temperature = max(0.0, float(temperature))
        self.deterministic = bool(self.temperature <= 0.0)
        self.name = f"{self.meta.run_name}@step{self.meta.step}"

    def reset(self) -> None:
        pass

    @torch.inference_mode()
    def act_batch_controls_split(
        self,
        dyn: torch.Tensor,
        pads: torch.Tensor | None,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> np.ndarray:
        """Batched 8-float controls from compact `[B, 8, D]` dynamic + optional `[B, 34, pad_dim]` pad tensors."""
        nb = self.device.type == "cuda"
        d_dev = dyn.to(self.device, non_blocking=nb)
        p_dev = pads.to(self.device, non_blocking=nb) if pads is not None else None
        em_dev = entity_mask.to(self.device, non_blocking=nb)
        am_dev = action_mask.to(self.device, non_blocking=nb)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            logits = self.model.actor_logits(d_dev, em_dev, am_dev, pads=p_dev)
        logits_f = logits.float()
        temp = 0.0 if self.deterministic else max(0.0, float(self.temperature))
        if self.is_factored:
            if temp <= 0.0:
                _, ctrl = greedy_factored_controls(logits_f)
            else:
                act_m = factored_active_axis_mask(d_dev, am_dev)
                _, ctrl, _ = sample_factored_gumbel_max(logits_f / temp, act_m)
            return ctrl.detach().cpu().numpy().astype(np.float32, copy=False)
        idxs = _sample_logits(logits_f, temp).cpu().numpy()
        return ACTION_TABLE_90[idxs].copy()

    @torch.inference_mode()
    def act_batch_controls(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> np.ndarray:
        """Batched 8-float controls from full `[B, 42, 26]` (or `[B, 8, 26]`) SimGroup observation tensors."""
        if entities.shape[1] > 8:
            dyn = entities[:, :8, :]
            pads: torch.Tensor | None = entities[:, 8:, : self._pad_dim]
            em = entity_mask[:, :8]
        else:
            dyn = entities
            pads = None
            em = entity_mask
        return self.act_batch_controls_split(dyn, pads, em, action_mask)

    @torch.inference_mode()
    def act_controls(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> np.ndarray:
        """Return native 8-float RocketSim control vector (supports both discrete90 and factored8)."""
        del arena_state, player_idx
        return self.act_batch_controls(
            entity_obs.unsqueeze(0),
            entity_mask.unsqueeze(0),
            action_mask.unsqueeze(0),
        )[0]

    @torch.inference_mode()
    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        if self.is_factored:
            ctrl = self.act_controls(arena_state, player_idx, entity_obs, entity_mask, action_mask)
            # Nearest-neighbor fallback into Action90V2 for legacy 90-index callers
            diffs = np.abs(ACTION_TABLE_90 - ctrl[None, :]).sum(axis=1)
            return int(np.argmin(diffs))
        e = entity_obs.unsqueeze(0)
        em = entity_mask.unsqueeze(0)
        am = action_mask.unsqueeze(0)
        if e.shape[1] > 8:
            dyn = e[:, :8, :].to(self.device)
            pads: torch.Tensor | None = e[:, 8:, : self._pad_dim].to(self.device)
            em_s = em[:, :8].to(self.device)
        else:
            dyn = e.to(self.device)
            pads = None
            em_s = em.to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            logits = self.model.actor_logits(dyn, em_s, am.to(self.device), pads=pads)
        temp = 0.0 if self.deterministic else max(0.0, float(self.temperature))
        return int(_sample_logits(logits.float(), temp).item())


def policy_act_controls(
    policy: EvalPolicy,
    arena_state: dict[str, Any],
    player_idx: int,
    entity_obs: torch.Tensor,
    entity_mask: torch.Tensor,
    action_mask: torch.Tensor,
) -> np.ndarray:
    """Universal 8-float control adapter for any EvalPolicy (factored8, discrete90, external bots)."""
    fn = getattr(policy, "act_controls", None)
    if callable(fn):
        return np.asarray(fn(arena_state, player_idx, entity_obs, entity_mask, action_mask), dtype=np.float32)
    idx = policy.act(arena_state, player_idx, entity_obs, entity_mask, action_mask)
    return ACTION_TABLE_90[int(idx)].copy()


# ---------------------------------------------------------------------------
# 2) Scripted Anti-Cheese Gauntlet Bots
# ---------------------------------------------------------------------------
class DelayedKickoffBot:
    """Cheese bot #1: sits AFK/delayed on every kickoff for ~1.8s, then charges the ball."""

    name = "cheese_delayed_kickoff"

    def __init__(self, delay_steps: int = 27) -> None:
        self.delay_steps = delay_steps
        self._kickoff_wait = 0

    def reset(self) -> None:
        self._kickoff_wait = self.delay_steps

    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        bx, by, _ = arena_state["ball"]["pos"]
        bvx, bvy, _ = arena_state["ball"]["vel"]
        # Detect fresh stationary kickoff ball at center
        if abs(bx) < 1.0 and abs(by) < 1.0 and abs(bvx) < 1.0 and abs(bvy) < 1.0:
            if self._kickoff_wait > 0:
                self._kickoff_wait -= 1
                return _legal_or_fallback(_ACT_COAST, action_mask)
        else:
            self._kickoff_wait = self.delay_steps

        car = arena_state["cars"][player_idx]
        return _drive_toward(car, (bx, by), action_mask, use_boost=True)


class GoalLineCamperBot:
    """Cheese bot #2: camps on own goal line and lunges only when ball enters defensive box."""

    name = "cheese_goal_camper"

    def reset(self) -> None:
        pass

    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        car = arena_state["cars"][player_idx]
        bx, by, _ = arena_state["ball"]["pos"]
        is_orange = car["team"] == 1
        goal_y = 4850.0 if is_orange else -4850.0
        in_box = (by > 2800.0) if is_orange else (by < -2800.0)
        if in_box:
            return _drive_toward(car, (bx, by), action_mask, use_boost=True)
        camp_x = max(-700.0, min(700.0, bx * 0.25))
        return _drive_toward(car, (camp_x, goal_y), action_mask, use_boost=False, stop_dist=180.0)


class DemoChaserBot:
    """Cheese bot #3: ignores the ball and boosts straight at the opponent car."""

    name = "cheese_demo_chaser"

    def reset(self) -> None:
        pass

    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        cars = arena_state["cars"]
        ego = cars[player_idx]
        opp = next((c for i, c in enumerate(cars) if i != player_idx and c["team"] != ego["team"]), None)
        if opp is None or opp["is_demoed"]:
            bx, by, _ = arena_state["ball"]["pos"]
            return _drive_toward(ego, (bx, by), action_mask, use_boost=True)
        ox, oy, _ = opp["pos"]
        ovx, ovy, _ = opp["vel"]
        return _drive_toward(ego, (ox + 0.15 * ovx, oy + 0.15 * ovy), action_mask, use_boost=True)


class ATBAGoalShooterBot:
    """Cheese bot #4: Always-Towards-Ball-Attack with goal alignment (lines up behind ball and shoots)."""

    name = "cheese_atba_shooter"

    def reset(self) -> None:
        pass

    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        car = arena_state["cars"][player_idx]
        cx, cy, _ = car["pos"]
        bx, by, _ = arena_state["ball"]["pos"]
        bvx, bvy, _ = arena_state["ball"]["vel"]

        is_orange = car["team"] == 1
        opp_goal_y = -5200.0 if is_orange else 5200.0

        dist_raw = math.hypot(bx - cx, by - cy)
        lead_t = min(0.25, dist_raw / 2500.0)
        px = max(-3850.0, min(3850.0, bx + bvx * lead_t))
        py = max(-4950.0, min(4950.0, by + bvy * lead_t))

        # Unit vector from predicted ball -> opponent goal center
        gx = -px
        gy = opp_goal_y - py
        g_norm = math.hypot(gx, gy) + 1e-6
        ux, uy = gx / g_norm, gy / g_norm

        # Alignment of (car -> ball) with (ball -> opponent goal)
        cbx, cby = px - cx, py - cy
        cb_dist = math.hypot(cbx, cby) + 1e-6
        align = (cbx * ux + cby * uy) / cb_dist

        if align > 0.84:
            # Well aligned behind ball -> drive/boost cleanly through ball center into goal
            tx = px - 55.0 * ux
            ty = py - 55.0 * uy
            return _drive_toward(car, (tx, ty), action_mask, use_boost=True)

        if align >= 0.10:
            # Curve behind the ball along the goal line before striking
            offset = max(220.0, min(750.0, cb_dist * 0.55))
            tx = max(-3800.0, min(3800.0, px - offset * ux))
            ty = max(-4850.0, min(4850.0, py - offset * uy))
            return _drive_toward(car, (tx, ty), action_mask, use_boost=(cb_dist > 1100.0))

        # Wrong side of the ball: arc wide behind it without own-goaling
        side = 1.0 if cx >= px else -1.0
        if abs(px + side * 650.0) > 3750.0:
            side = -side
        tx = max(-3750.0, min(3750.0, px + side * 650.0))
        ty = max(-4800.0, min(4800.0, py - 700.0 * uy))
        return _drive_toward(car, (tx, ty), action_mask, use_boost=(cb_dist > 900.0))


# ---------------------------------------------------------------------------
# 3) External Benchmark Bot: London / Redd (1v1 AdvancedObs-109 + DefaultAction-90)
# ---------------------------------------------------------------------------
def _build_pad_index_map(arena_pads: list[dict[str, Any]]) -> list[int]:
    """Map CommonValues::BOOST_LOCATIONS index [0..33] -> RocketSim boost_pads index."""
    rs_xy = np.array([[p["pos"][0], p["pos"][1]] for p in arena_pads], dtype=np.float32)
    mapping: list[int] = []
    for loc in COMMON_BOOST_LOCATIONS:
        d2 = (rs_xy[:, 0] - loc[0]) ** 2 + (rs_xy[:, 1] - loc[1]) ** 2
        mapping.append(int(np.argmin(d2)))
    return mapping


class LondonBot:
    """Python adapter for Redd's London bot (1v1 AdvancedObs 109 / DefaultAction 90 / GELU)."""

    name = "external_london"

    def __init__(
        self,
        rlbot_dir: str | Path = "third_party_bots/redd",
        *,
        device: str | torch.device = "cpu",
        temperature: float = 0.0,
    ) -> None:
        self.device = torch.device(device)
        self.temperature = max(0.0, float(temperature))
        root = Path(rlbot_dir)
        sh_sd = _load_jit_state_dict(root / "shared_head.lt")
        pol_sd = _load_jit_state_dict(root / "policy.lt")

        self.shared_head = nn.Sequential(
            nn.Linear(109, 2048),
            nn.LayerNorm(2048),
            nn.GELU(),
            nn.Linear(2048, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
        )
        self.policy = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Linear(1024, 90),
        )
        self.shared_head.load_state_dict(sh_sd)
        self.policy.load_state_dict(pol_sd)
        self.shared_head.to(self.device).eval()
        self.policy.to(self.device).eval()

        self._prev_action = np.zeros(8, dtype=np.float32)
        self._pad_map: list[int] | None = None

    def reset(self) -> None:
        self._prev_action.fill(0.0)

    @staticmethod
    def _invert_vec(v: tuple[float, float, float], inv: bool) -> np.ndarray:
        if inv:
            return np.array([-v[0], -v[1], v[2]], dtype=np.float32)
        return np.array([v[0], v[1], v[2]], dtype=np.float32)

    def _add_player_obs(
        self,
        out: list[float],
        car: dict[str, Any],
        inv: bool,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
    ) -> None:
        pos_coef = 1.0 / 5000.0
        vel_coef = 1.0 / 2300.0
        ang_coef = 1.0 / 3.0

        pos = self._invert_vec(car["pos"], inv)
        vel = self._invert_vec(car["vel"], inv)
        ang = self._invert_vec(car["ang_vel"], inv)
        fwd = self._invert_vec(car["forward"], inv)
        right = self._invert_vec(car["right"], inv)
        up = self._invert_vec(car["up"], inv)

        # R^T @ v = [dot(v, forward), dot(v, right), dot(v, up)]
        def dot_rot(vec: np.ndarray) -> list[float]:
            return [float(np.dot(vec, fwd)), float(np.dot(vec, right)), float(np.dot(vec, up))]

        out.extend((pos * pos_coef).tolist())
        out.extend(fwd.tolist())
        out.extend(up.tolist())
        out.extend((vel * vel_coef).tolist())
        out.extend((ang * ang_coef).tolist())
        out.extend([x * ang_coef for x in dot_rot(ang)])
        out.extend([x * pos_coef for x in dot_rot(ball_pos - pos)])
        out.extend([x * vel_coef for x in dot_rot(ball_vel - vel)])
        out.append(float(car["boost"]) / 100.0)
        out.append(1.0 if car["is_on_ground"] else 0.0)
        out.append(1.0 if car["has_flip_or_jump"] else 0.0)
        out.append(1.0 if car["is_demoed"] else 0.0)
        out.append(1.0 if car["has_jumped"] else 0.0)

    def build_obs_109(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        prev_action: np.ndarray | None = None,
    ) -> np.ndarray:
        cars = arena_state["cars"]
        ego = cars[player_idx]
        inv = ego["team"] == 1
        pads = arena_state["boost_pads"]
        if self._pad_map is None:
            self._pad_map = _build_pad_index_map(pads)

        ball_pos = self._invert_vec(arena_state["ball"]["pos"], inv)
        ball_vel = self._invert_vec(arena_state["ball"]["vel"], inv)
        ball_ang = self._invert_vec(arena_state["ball"]["ang_vel"], inv)

        out: list[float] = []
        out.extend((ball_pos / 5000.0).tolist())
        out.extend((ball_vel / 2300.0).tolist())
        out.extend((ball_ang / 3.0).tolist())
        pa = self._prev_action if prev_action is None else prev_action
        out.extend(pa.tolist())

        for i in range(34):
            cmn_idx = (33 - i) if inv else i
            p = pads[self._pad_map[cmn_idx]]
            if p["is_active"]:
                out.append(1.0)
            else:
                out.append(1.0 / (1.0 + float(p["cooldown"])))

        self._add_player_obs(out, ego, inv, ball_pos, ball_vel)
        # 1v1 opponent
        for i, other in enumerate(cars):
            if i != player_idx:
                self._add_player_obs(out, other, inv, ball_pos, ball_vel)

        arr = np.asarray(out, dtype=np.float32)
        if arr.shape != (109,):
            raise ValueError(f"LondonBot requires 1v1 (109 features), got {arr.shape}")
        return arr

    @torch.inference_mode()
    def act_batch_controls(
        self,
        arena_states: list[dict[str, Any]],
        player_indices: list[int],
        action_masks: torch.Tensor,
        *,
        need_action90: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        del need_action90
        obs_list = [
            self.build_obs_109(
                st, pidx, prev_action=np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
            )
            for st, pidx in zip(arena_states, player_indices)
        ]
        x = torch.from_numpy(np.stack(obs_list, axis=0)).to(self.device)
        logits = self.policy(self.shared_head(x)).cpu()
        masked = logits.masked_fill(~action_masks.cpu().bool(), -1e9)
        idxs = _sample_logits(masked, self.temperature).numpy().astype(np.int32)
        return idxs, ACTION_TABLE_90[idxs].copy()

    @torch.inference_mode()
    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        obs_np = self.build_obs_109(arena_state, player_idx)
        x = torch.from_numpy(obs_np).unsqueeze(0).to(self.device)
        logits = self.policy(self.shared_head(x)).squeeze(0).cpu()
        masked = logits.masked_fill(~action_mask.bool(), -1e9)
        idx = int(_sample_logits(masked, self.temperature).item())
        self._prev_action = ACTION_TABLE_90[idx].copy()
        return idx


def _build_boost_pad_mirror_x() -> list[int]:
    """Exact X-mirror permutation for the 34 CommonValues boost pads (tolerance 3 uu)."""
    out: list[int] = []
    for i in range(len(COMMON_BOOST_LOCATIONS)):
        lx, ly = float(COMMON_BOOST_LOCATIONS[i, 0]), float(COMMON_BOOST_LOCATIONS[i, 1])
        match = -1
        for j in range(len(COMMON_BOOST_LOCATIONS)):
            ox, oy = float(COMMON_BOOST_LOCATIONS[j, 0]), float(COMMON_BOOST_LOCATIONS[j, 1])
            if abs(lx + ox) < 3.0 and abs(ly - oy) < 3.0:
                match = j
                break
        if match < 0:
            raise RuntimeError(f"Failed to find X-mirrored boost pad for index {i}")
        out.append(match)
    return out


def _build_action90_mirror_x() -> np.ndarray:
    """Exact X-mirror permutation of DefaultAction90 (negates steer, yaw, roll)."""
    perm = np.zeros(NUM_ACTIONS, dtype=np.int64)
    for i in range(NUM_ACTIONS):
        mirrored = ACTION_TABLE_90[i].copy()
        mirrored[1] *= -1.0  # steer
        mirrored[3] *= -1.0  # yaw
        mirrored[4] *= -1.0  # roll
        dists = np.abs(ACTION_TABLE_90 - mirrored[None, :]).max(axis=1)
        j = int(np.argmin(dists))
        if dists[j] > 1e-5:
            raise RuntimeError(f"Failed to find X-mirrored action for index {i}")
        perm[i] = j
    return perm


BOOST_PAD_MIRROR_X: list[int] = _build_boost_pad_mirror_x()
ACTION90_MIRROR_X: np.ndarray = _build_action90_mirror_x()
ACTION90_MIRROR_X_T: torch.Tensor = torch.from_numpy(ACTION90_MIRROR_X)


class ChronosBot:
    """Python adapter for KingJake's Chronos v2.1 (1v1/2v2/3v3 AdvancedObsPadded 225 / DefaultAction 90 / ReLU)."""

    name = "external_chronos"

    def __init__(
        self,
        rlbot_dir: str | Path = "third_party_bots/chronos",
        *,
        device: str | torch.device = "cpu",
        temperature: float = 0.0,
    ) -> None:
        self.device = torch.device(device)
        self.temperature = max(0.0, float(temperature))
        root = Path(rlbot_dir)
        sh_path = root / "shared_head.lt"
        if not sh_path.is_file():
            sh_path = root / "SHARED_HEAD.lt"
        pol_path = root / "policy.lt"
        if not pol_path.is_file():
            pol_path = root / "POLICY.lt"

        sh_sd = _load_jit_state_dict(sh_path)
        pol_sd = _load_jit_state_dict(pol_path)

        self.shared_head = nn.Sequential(
            nn.Linear(225, 960),
            nn.LayerNorm(960),
            nn.ReLU(),
            nn.Linear(960, 960),
            nn.LayerNorm(960),
            nn.ReLU(),
        )
        self.policy = nn.Sequential(
            nn.Linear(960, 960),
            nn.LayerNorm(960),
            nn.ReLU(),
            nn.Linear(960, 800),
            nn.LayerNorm(800),
            nn.ReLU(),
            nn.Linear(800, 640),
            nn.LayerNorm(640),
            nn.ReLU(),
            nn.Linear(640, 640),
            nn.LayerNorm(640),
            nn.ReLU(),
            nn.Linear(640, 90),
        )
        self.shared_head.load_state_dict(sh_sd)
        self.policy.load_state_dict(pol_sd)
        self.shared_head.to(self.device).eval()
        self.policy.to(self.device).eval()

        self._prev_action = np.zeros(8, dtype=np.float32)
        self._pad_map: list[int] | None = None

    def reset(self) -> None:
        self._prev_action.fill(0.0)

    @staticmethod
    def _xform_vec(v: tuple[float, float, float], inv: bool, mirror_x: bool) -> np.ndarray:
        """Apply InvertPhys then MirrorPhysX for pos, vel, forward, up."""
        x, y, z = float(v[0]), float(v[1]), float(v[2])
        if inv:
            x, y = -x, -y
        if mirror_x:
            x = -x
        return np.array([x, y, z], dtype=np.float32)

    @staticmethod
    def _xform_right_or_ang(v: tuple[float, float, float], inv: bool, mirror_x: bool) -> np.ndarray:
        """Apply InvertPhys then MirrorPhysX for rotMat.right and angVel: (*= (1, -1, -1) on mirrorX)."""
        x, y, z = float(v[0]), float(v[1]), float(v[2])
        if inv:
            x, y = -x, -y
        if mirror_x:
            y, z = -y, -z
        return np.array([x, y, z], dtype=np.float32)

    def _add_player_obs(
        self,
        out: list[float],
        car: dict[str, Any],
        inv: bool,
        mirror_x: bool,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
    ) -> None:
        pos_coef = 1.0 / 5000.0
        vel_coef = 1.0 / 2300.0
        ang_coef = 1.0 / 3.0

        pos = self._xform_vec(car["pos"], inv, mirror_x)
        vel = self._xform_vec(car["vel"], inv, mirror_x)
        ang = self._xform_right_or_ang(car["ang_vel"], inv, mirror_x)
        fwd = self._xform_vec(car["forward"], inv, mirror_x)
        right = self._xform_right_or_ang(car["right"], inv, mirror_x)
        up = self._xform_vec(car["up"], inv, mirror_x)

        def dot_rot(vec: np.ndarray) -> list[float]:
            return [float(np.dot(vec, fwd)), float(np.dot(vec, right)), float(np.dot(vec, up))]

        out.extend((pos * pos_coef).tolist())
        out.extend(fwd.tolist())
        out.extend(up.tolist())
        out.extend((vel * vel_coef).tolist())
        out.extend((ang * ang_coef).tolist())
        out.extend([x * ang_coef for x in dot_rot(ang)])
        out.extend([x * pos_coef for x in dot_rot(ball_pos - pos)])
        out.extend([x * vel_coef for x in dot_rot(ball_vel - vel)])
        out.append(float(car["boost"]) / 100.0)
        out.append(1.0 if car["is_on_ground"] else 0.0)
        out.append(1.0 if car["has_flip_or_jump"] else 0.0)
        out.append(1.0 if car["is_demoed"] else 0.0)
        out.append(1.0 if car["has_jumped"] else 0.0)

    def build_obs_225(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        prev_action: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool]:
        """Build exact AdvancedObsPadded(maxPlayers=3) 225-float vector and mirror_x flag."""
        cars = arena_state["cars"]
        ego = cars[player_idx]
        inv = ego["team"] == 1
        inv_ego_x = -float(ego["pos"][0]) if inv else float(ego["pos"][0])
        mirror_x = inv_ego_x > 0.0

        pads = arena_state["boost_pads"]
        if self._pad_map is None:
            self._pad_map = _build_pad_index_map(pads)

        ball_pos = self._xform_vec(arena_state["ball"]["pos"], inv, mirror_x)
        ball_vel = self._xform_vec(arena_state["ball"]["vel"], inv, mirror_x)
        ball_ang = self._xform_right_or_ang(arena_state["ball"]["ang_vel"], inv, mirror_x)

        out: list[float] = []
        out.extend((ball_pos / 5000.0).tolist())
        out.extend((ball_vel / 2300.0).tolist())
        out.extend((ball_ang / 3.0).tolist())

        pa = (self._prev_action if prev_action is None else prev_action).copy()
        if mirror_x:
            pa[1] *= -1.0
            pa[3] *= -1.0
            pa[4] *= -1.0
        out.extend(pa.tolist())

        for i in range(34):
            pad_idx = BOOST_PAD_MIRROR_X[i] if mirror_x else i
            cmn_idx = (33 - pad_idx) if inv else pad_idx
            p = pads[self._pad_map[cmn_idx]]
            if p["is_active"]:
                out.append(1.0)
            else:
                out.append(1.0 / (1.0 + float(p["cooldown"])))

        self._add_player_obs(out, ego, inv, mirror_x, ball_pos, ball_vel)

        teammates: list[list[float]] = []
        opponents: list[list[float]] = []
        for i, other in enumerate(cars):
            if i == player_idx:
                continue
            p_obs: list[float] = []
            self._add_player_obs(p_obs, other, inv, mirror_x, ball_pos, ball_vel)
            if other["team"] == ego["team"]:
                teammates.append(p_obs)
            else:
                opponents.append(p_obs)

        if len(teammates) > 2 or len(opponents) > 3:
            raise ValueError(
                f"ChronosBot supports up to 3v3 (got {len(teammates)} teammates, {len(opponents)} opponents)"
            )
        while len(teammates) < 2:
            teammates.append([0.0] * 29)
        while len(opponents) < 3:
            opponents.append([0.0] * 29)

        for tm in teammates:
            out.extend(tm)
        for op in opponents:
            out.extend(op)

        arr = np.asarray(out, dtype=np.float32)
        if arr.shape != (225,):
            raise ValueError(f"ChronosBot expected 225 features, got {arr.shape}")
        return arr, mirror_x

    @torch.inference_mode()
    def act_batch_world_logits(
        self,
        arena_states: list[dict[str, Any]],
        player_indices: list[int],
        action_masks: torch.Tensor | None = None,
        *,
        use_last_controls: bool = True,
    ) -> torch.Tensor:
        """Return world-frame (un-mirrored) [B, 90] masked logits for inference or Soft-KL distillation."""
        obs_list: list[np.ndarray] = []
        mirrors: list[bool] = []
        for st, pidx in zip(arena_states, player_indices):
            pa = (
                np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
                if use_last_controls
                else self._prev_action
            )
            obs_np, mx = self.build_obs_225(st, pidx, prev_action=pa)
            obs_list.append(obs_np)
            mirrors.append(mx)
        x = torch.from_numpy(np.stack(obs_list, axis=0)).to(self.device)
        logits = self.policy(self.shared_head(x)).float().cpu()
        # Un-mirror logits back to world-frame action indices whenever mirror_x was active
        for i, mx in enumerate(mirrors):
            if mx:
                logits[i] = logits[i, ACTION90_MIRROR_X_T]
        if action_masks is not None:
            logits = logits.masked_fill(~action_masks.cpu().bool(), -1e9)
        return logits

    @torch.inference_mode()
    def act_batch_controls(
        self,
        arena_states: list[dict[str, Any]],
        player_indices: list[int],
        action_masks: torch.Tensor,
        *,
        need_action90: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        del need_action90
        logits = self.act_batch_world_logits(arena_states, player_indices, action_masks)
        idxs = _sample_logits(logits, self.temperature).numpy().astype(np.int32)
        return idxs, ACTION_TABLE_90[idxs].copy()

    @torch.inference_mode()
    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        logits = self.act_batch_world_logits(
            [arena_state],
            [player_idx],
            action_mask.unsqueeze(0),
            use_last_controls=False,
        ).squeeze(0)
        idx = int(_sample_logits(logits, self.temperature).item())
        self._prev_action = ACTION_TABLE_90[idx].copy()
        return idx


# ---------------------------------------------------------------------------
# 3c) External Benchmark Bot: GalactusV2 (201.35B GigaLearnCPP 1v1/2v2/3v3)
# ---------------------------------------------------------------------------
_GALACTUS_BIG_BOOST_PAD_INDICES: tuple[int, ...] = (3, 4, 15, 18, 29, 30)
_GALACTUS_BIG_BOOST_DIST_GATE_SQ: float = 1500.0 * 1500.0
_GALACTUS_BALL_PRED_TICKS: tuple[int, ...] = (30, 60, 120, 180, 240)
_GALACTUS_PRED_REFRESH_TICKS: int = 32


class GalactusBot:
    """Pure-PyTorch RocketSim adapter for SoldierDoge's GalactusV2 (201.35B, 1v1/2v2/3v3).

    Exact parity with `SoldierDoge/GalactusV2`:
      - `GalactusOBS(maxPlayers=3)` (`258` floats): ball (9), prev_action (8),
        boost pad timers `1/(1+t)` (34), nearest active big boost pad within 1500 uu (3),
        self + 2 teammates + 3 opponents × 29 (174), and 5 RocketSim ball prediction
        samples at `{+30, +60, +120, +180, +240}` ticks (30).
      - `DefaultAction` (`90` discrete actions), `tick_skip=8`, `action_delay=7`.
      - `SHARED_HEAD.lt` (`258 -> 1024 -> 1024`) + `POLICY.lt` (`1024 x 4 -> 90`),
        LayerNorm + LeakyReLU(0.01).
    """

    name = "external_galactus"
    native_tick_skip: int = 8
    native_action_delay: int = 7

    def __init__(
        self,
        rlbot_dir: str | Path = "third_party_bots/galactus",
        *,
        device: str | torch.device = "cpu",
        temperature: float = 0.0,
        collision_meshes_dir: str | Path = "assets",
        seed: int = 0,
    ) -> None:
        self.device = torch.device(device)
        self.temperature = max(0.0, float(temperature))
        self._collision_meshes_dir = Path(collision_meshes_dir)
        self._rng = np.random.default_rng(int(seed))

        root = Path(rlbot_dir)
        sh_path = root / "SHARED_HEAD.lt"
        if not sh_path.is_file():
            sh_path = root / "shared_head.lt"
        pol_path = root / "POLICY.lt"
        if not pol_path.is_file():
            pol_path = root / "policy.lt"

        sh_sd = _load_jit_state_dict(sh_path)
        pol_sd = _load_jit_state_dict(pol_path)

        self.shared_head = nn.Sequential(
            nn.Linear(258, 1024),
            nn.LayerNorm(1024),
            nn.LeakyReLU(),
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.LeakyReLU(),
        )
        self.policy = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.LeakyReLU(),
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.LeakyReLU(),
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.LeakyReLU(),
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.LeakyReLU(),
            nn.Linear(1024, 90),
        )
        self.shared_head.load_state_dict(sh_sd)
        self.policy.load_state_dict(pol_sd)
        self.shared_head.to(self.device).eval()
        self.policy.to(self.device).eval()

        self._prev_action = np.zeros(8, dtype=np.float32)
        self._pad_map: list[int] | None = None
        self._ball_pred: Any = None
        self._last_pred_tick: int = -10_000

    def reset(self) -> None:
        self._prev_action.fill(0.0)
        self._last_pred_tick = -10_000
        if self._ball_pred is not None:
            self._ball_pred.clear()

    def _ensure_ball_pred(self):
        if self._ball_pred is None:
            from rl.eval.ripple import _RocketSimBallPredictor

            # tick_skip=2 (60 Hz), ball_steps=3 (3.0s = 360 ticks) covers all sample ticks
            # {30, 60, 120, 180, 240} + predAgeTicks <= 32 with exact integer slice indices.
            self._ball_pred = _RocketSimBallPredictor(
                tick_skip=2,
                ball_steps=3,
                collision_meshes_dir=self._collision_meshes_dir,
            )
        return self._ball_pred

    def _ball_pred_samples(self, arena_state: dict[str, Any], inv: bool) -> list[float]:
        pred = self._ensure_ball_pred()
        b = arena_state["ball"]
        cur_ball = np.array(
            [
                b["pos"][0], b["pos"][1], b["pos"][2],
                b["vel"][0], b["vel"][1], b["vel"][2],
                b["ang_vel"][0], b["ang_vel"][1], b["ang_vel"][2],
            ],
            dtype=np.float64,
        )
        tick_count = int(arena_state.get("tick_count", 0))
        age_ticks = tick_count - self._last_pred_tick
        need_refresh = (
            self._last_pred_tick < 0
            or age_ticks < 0
            or age_ticks >= _GALACTUS_PRED_REFRESH_TICKS
        )
        if not need_refresh:
            age_slice = age_ticks // 2
            if age_slice >= pred.num_slices:
                need_refresh = True
            else:
                expected = pred.predictions[age_slice]
                # Refresh early whenever the ball was touched/diverged from free-flight prediction
                if (
                    np.max(np.abs(expected[0:3] - cur_ball[0:3])) > 8.0
                    or np.max(np.abs(expected[3:6] - cur_ball[3:6])) > 15.0
                ):
                    need_refresh = True

        if need_refresh:
            pred.reset_slices(cur_ball)
            self._last_pred_tick = tick_count
            age_ticks = 0

        out: list[float] = []
        pos_coef = 1.0 / 5000.0
        vel_coef = 1.0 / 2300.0
        for sample_tick in _GALACTUS_BALL_PRED_TICKS:
            sl = (sample_tick + max(0, age_ticks)) // 2
            if sl < pred.num_slices:
                row = pred.predictions[sl]
                px, py, pz = float(row[0]), float(row[1]), float(row[2])
                vx, vy, vz = float(row[3]), float(row[4]), float(row[5])
                if inv:
                    px, py = -px, -py
                    vx, vy = -vx, -vy
                out.extend((px * pos_coef, py * pos_coef, pz * pos_coef))
                out.extend((vx * vel_coef, vy * vel_coef, vz * vel_coef))
            else:
                out.extend((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        return out

    @staticmethod
    def _inv_vec(v: tuple[float, float, float], inv: bool) -> np.ndarray:
        x, y, z = float(v[0]), float(v[1]), float(v[2])
        if inv:
            x, y = -x, -y
        return np.array([x, y, z], dtype=np.float32)

    def _add_player_obs(
        self,
        out: list[float],
        car: dict[str, Any],
        inv: bool,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
    ) -> None:
        pos_coef = 1.0 / 5000.0
        vel_coef = 1.0 / 2300.0
        ang_coef = 1.0 / 3.0

        pos = self._inv_vec(car["pos"], inv)
        vel = self._inv_vec(car["vel"], inv)
        ang = self._inv_vec(car["ang_vel"], inv)
        fwd = self._inv_vec(car["forward"], inv)
        right = self._inv_vec(car["right"], inv)
        up = self._inv_vec(car["up"], inv)

        def dot_rot(vec: np.ndarray) -> list[float]:
            return [float(np.dot(vec, fwd)), float(np.dot(vec, right)), float(np.dot(vec, up))]

        out.extend((pos * pos_coef).tolist())
        out.extend(fwd.tolist())
        out.extend(up.tolist())
        out.extend((vel * vel_coef).tolist())
        out.extend((ang * ang_coef).tolist())
        out.extend([x * ang_coef for x in dot_rot(ang)])
        out.extend([x * pos_coef for x in dot_rot(ball_pos - pos)])
        out.extend([x * vel_coef for x in dot_rot(ball_vel - vel)])
        out.append(float(car["boost"]) / 100.0)
        out.append(1.0 if car["is_on_ground"] else 0.0)
        out.append(1.0 if car["has_flip_or_jump"] else 0.0)
        out.append(1.0 if car["is_demoed"] else 0.0)
        out.append(1.0 if car["has_jumped"] else 0.0)

    def build_obs_258(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        prev_action: np.ndarray | None = None,
        *,
        shuffle_slots: bool = False,
    ) -> np.ndarray:
        """Build exact GalactusOBS(maxPlayers=3) 258-float observation vector."""
        cars = arena_state["cars"]
        ego = cars[player_idx]
        inv = int(ego["team"]) == 1

        pads = arena_state["boost_pads"]
        if self._pad_map is None:
            self._pad_map = _build_pad_index_map(pads)

        ball_pos = self._inv_vec(arena_state["ball"]["pos"], inv)
        ball_vel = self._inv_vec(arena_state["ball"]["vel"], inv)
        ball_ang = self._inv_vec(arena_state["ball"]["ang_vel"], inv)

        out: list[float] = []
        out.extend((ball_pos / 5000.0).tolist())
        out.extend((ball_vel / 2300.0).tolist())
        out.extend((ball_ang / 3.0).tolist())

        pa = self._prev_action if prev_action is None else prev_action
        out.extend(np.asarray(pa, dtype=np.float32).tolist())

        pad_active: list[bool] = [False] * 34
        for i in range(34):
            cmn_idx = (33 - i) if inv else i
            p = pads[self._pad_map[cmn_idx]]
            is_act = bool(p["is_active"])
            pad_active[i] = is_act
            out.append(1.0 if is_act else (1.0 / (1.0 + float(p["cooldown"]))))

        # Relative location of nearest active big boost pad within 1500 uu (2D)
        ego_pos = self._inv_vec(ego["pos"], inv)
        best_rel = np.zeros(3, dtype=np.float32)
        best_d2 = _GALACTUS_BIG_BOOST_DIST_GATE_SQ
        for pidx in _GALACTUS_BIG_BOOST_PAD_INDICES:
            if not pad_active[pidx]:
                continue
            pad_pos = COMMON_BOOST_LOCATIONS[pidx]
            dx = float(pad_pos[0]) - float(ego_pos[0])
            dy = float(pad_pos[1]) - float(ego_pos[1])
            d2 = dx * dx + dy * dy
            if d2 <= best_d2:
                best_d2 = d2
                best_rel = np.array([dx, dy, float(pad_pos[2]) - float(ego_pos[2])], dtype=np.float32)
        out.extend((best_rel / 5000.0).tolist())

        # Self
        self._add_player_obs(out, ego, inv, ball_pos, ball_vel)

        # Teammates (2 slots) & Opponents (3 slots) padded with 29 zeros
        teammates: list[list[float]] = []
        opponents: list[list[float]] = []
        for i, other in enumerate(cars):
            if i == player_idx:
                continue
            p_obs: list[float] = []
            self._add_player_obs(p_obs, other, inv, ball_pos, ball_vel)
            if int(other["team"]) == int(ego["team"]):
                teammates.append(p_obs)
            else:
                opponents.append(p_obs)

        if len(teammates) > 2 or len(opponents) > 3:
            raise ValueError(
                f"GalactusBot supports up to 3v3 (got {len(teammates)} teammates, {len(opponents)} opponents)"
            )
        while len(teammates) < 2:
            teammates.append([0.0] * 29)
        while len(opponents) < 3:
            opponents.append([0.0] * 29)

        # Match GalactusOBS slot-shuffling invariance across teammate/opponent slots
        if shuffle_slots:
            tm_order = self._rng.permutation(len(teammates))
            op_order = self._rng.permutation(len(opponents))
        else:
            tm_order = range(len(teammates))
            op_order = range(len(opponents))
        for k in tm_order:
            out.extend(teammates[int(k)])
        for k in op_order:
            out.extend(opponents[int(k)])

        # 5 RocketSim ball prediction samples (30 floats)
        out.extend(self._ball_pred_samples(arena_state, inv))

        arr = np.asarray(out, dtype=np.float32)
        if arr.shape != (258,):
            raise ValueError(f"GalactusBot expected 258 features, got {arr.shape}")
        return arr

    @torch.inference_mode()
    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        del entity_obs, entity_mask
        obs = self.build_obs_258(arena_state, player_idx)
        x = torch.from_numpy(obs).unsqueeze(0).to(self.device)
        logits = self.policy(self.shared_head(x)).float().cpu().squeeze(0)
        logits = logits.masked_fill(~action_mask.cpu().bool(), -1e9)
        idx = int(_sample_logits(logits, self.temperature).item())
        self._prev_action = ACTION_TABLE_90[idx].copy()
        return idx

    @torch.inference_mode()
    def act_batch_controls(
        self,
        arena_states: list[dict[str, Any]],
        player_indices: list[int],
        action_masks: torch.Tensor,
        *,
        need_action90: bool = True,
        shuffle_slots: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        del need_action90
        obs_list = [
            self.build_obs_258(
                st,
                pidx,
                prev_action=np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32),
                shuffle_slots=shuffle_slots,
            )
            for st, pidx in zip(arena_states, player_indices)
        ]
        x = torch.from_numpy(np.stack(obs_list, axis=0)).to(self.device)
        logits = self.policy(self.shared_head(x)).float().cpu()
        logits = logits.masked_fill(~action_masks.cpu().bool(), -1e9)
        idxs = _sample_logits(logits, self.temperature).numpy().astype(np.int32)
        return idxs, ACTION_TABLE_90[idxs].copy()

    def act_controls(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> np.ndarray:
        idx = self.act(arena_state, player_idx, entity_obs, entity_mask, action_mask)
        return ACTION_TABLE_90[idx].copy()


# ---------------------------------------------------------------------------
# 4) External Benchmark Bot: Nexto (TorchScript Transformer + 90-action lookup)
# ---------------------------------------------------------------------------
_NEXTO_KICKOFF_NUMPY: np.ndarray = np.array(
    [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]] * (11 * 4)
    + [[1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]] * (4 * 4)
    + [[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]] * (2 * 4)
    + [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]] * (1 * 4)
    + [[1.0, 0.0, -0.7, 0.8, 0.0, 1.0, 1.0, 0.0]] * (1 * 4)
    + [[1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]] * (13 * 4)
    + [[1.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0]] * (10 * 4),
    dtype=np.float32,
)


class NextoBot:
    """Standalone PyTorch adapter for Nexto v2 directly over sim_core RocketSim states."""

    name = "external_nexto"
    _INVERT = np.array([1.0] * 5 + [-1.0, -1.0, 1.0] * 5 + [1.0] * 4, dtype=np.float32)
    _NORM = np.array([1.0] * 5 + [2300.0] * 6 + [1.0] * 6 + [5.5] * 3 + [1.0] * 4, dtype=np.float32)

    def __init__(
        self,
        model_path: str | Path = "third_party_bots/nexto/nexto-model.pt",
        *,
        device: str | torch.device = "cpu",
        temperature: float = 0.0,
        hardcoded_kickoffs: bool = False,
        stochastic_kickoffs: bool = False,
        seed: int = 0,
    ) -> None:
        # Nexto's traced TorchScript graph hardcodes `torch.device("cpu")` on internal
        # action-embedding constants, so it must always execute on CPU (also fastest at B=1).
        del device
        self.temperature = max(0.0, float(temperature))
        self.hardcoded_kickoffs = bool(hardcoded_kickoffs)
        self.stochastic_kickoffs = bool(stochastic_kickoffs)
        # Official RLBot Nexto's hardcoded kickoff has 4-tick (30 Hz) jump/flip steps while its
        # neural net runs at tick_skip=8 (15 Hz). Use 4-tick cadence only when scripted KO is enabled.
        self.native_tick_skip = 4 if self.hardcoded_kickoffs else 8
        self.native_action_delay = 0 if self.hardcoded_kickoffs else 7
        self.is_factored = bool(self.hardcoded_kickoffs)
        self.device = torch.device("cpu")
        self.actor = _load_jit_module(Path(model_path), self.device)
        self.actor.eval()
        self._prev_action = np.zeros(8, dtype=np.float32)
        self._last_nn_ctrl = np.zeros(8, dtype=np.float32)
        self._pad_map: list[int] | None = None
        self._kickoff_index: int = -1
        self._step_calls: int = 0
        self._rng = torch.Generator(device="cpu")
        self._rng.manual_seed(int(seed) & 0x7FFFFFFF)

    def reset(self) -> None:
        self._prev_action.fill(0.0)
        self._last_nn_ctrl.fill(0.0)
        self._kickoff_index = -1
        self._step_calls = 0

    def build_obs(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        prev_action: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cars = arena_state["cars"]
        ego = cars[player_idx]
        ego_team = ego["team"]
        inv = ego_team == 1

        # Reorder cars: [ego] + teammates + opponents (matching nexto_v2.py)
        ordered = (
            [ego]
            + [c for i, c in enumerate(cars) if i != player_idx and c["team"] == ego_team]
            + [c for i, c in enumerate(cars) if c["team"] != ego_team]
        )
        n_players = len(ordered)
        n_entities = n_players + 1 + 34

        kv = np.zeros((1, n_entities, 24), dtype=np.float32)
        m = np.zeros((1, n_entities), dtype=np.float32)

        # Players [0..n_players-1]
        for i, c in enumerate(ordered):
            if i == 0:
                kv[0, i, 0] = 1.0  # IS_SELF
            if c["team"] == ego_team:
                kv[0, i, 1] = 1.0  # IS_MATE (ego is also marked IS_MATE=1 in Nexto_V2_ObsBuilder)
            else:
                kv[0, i, 2] = 1.0  # IS_OPP
            kv[0, i, 5:8] = c["pos"]
            kv[0, i, 8:11] = c["vel"]
            kv[0, i, 11:14] = c["forward"]
            kv[0, i, 14:17] = c["up"]
            kv[0, i, 17:20] = c["ang_vel"]
            kv[0, i, 20] = float(c["boost"]) / 100.0
            kv[0, i, 21] = 1.0 if c["is_demoed"] else 0.0
            kv[0, i, 22] = 1.0 if c["is_on_ground"] else 0.0
            kv[0, i, 23] = 1.0 if c["has_flip_or_jump"] else 0.0

        # Ball [n_players]
        sel_ball = n_players
        kv[0, sel_ball, 3] = 1.0  # IS_BALL
        kv[0, sel_ball, 5:8] = arena_state["ball"]["pos"]
        kv[0, sel_ball, 8:11] = arena_state["ball"]["vel"]
        kv[0, sel_ball, 17:20] = arena_state["ball"]["ang_vel"]

        # Boost pads [n_players+1 .. n_players+34]
        pads = arena_state["boost_pads"]
        if self._pad_map is None:
            self._pad_map = _build_pad_index_map(pads)
        sel_boosts = slice(sel_ball + 1, n_entities)
        kv[0, sel_boosts, 4] = 1.0  # IS_BOOST
        kv[0, sel_boosts, 5:8] = COMMON_BOOST_LOCATIONS
        kv[0, sel_boosts, 20] = 0.12 + 0.88 * (COMMON_BOOST_LOCATIONS[:, 2] > 72.0)
        pad_active = np.array(
            [1.0 if pads[self._pad_map[k]]["is_active"] else 0.0 for k in range(34)],
            dtype=np.float32,
        )
        kv[0, sel_boosts, 21] = pad_active

        if inv:
            kv *= self._INVERT
        kv /= self._NORM

        q = np.zeros((1, 1, 32), dtype=np.float32)
        q[0, 0, :24] = kv[0, 0, :]
        q[0, 0, 24:32] = self._prev_action if prev_action is None else prev_action

        # Ego-relative rotation matching Nexto_V2_ObsBuilder.convert_to_relative
        kv[..., 5:8] -= q[..., 5:8]
        fwd = q[..., 11:14]
        theta = np.arctan2(fwd[..., 0], fwd[..., 1])[..., None]
        ct = np.cos(theta)
        st = np.sin(theta)
        xs = kv[..., 5:20:3]
        ys = kv[..., 6:20:3]
        nx = ct * xs - st * ys
        ny = st * xs + ct * ys
        kv[..., 5:20:3] = nx
        kv[..., 6:20:3] = ny

        return (
            torch.from_numpy(q).to(self.device),
            torch.from_numpy(kv).to(self.device),
            torch.from_numpy(m).to(self.device),
        )

    @torch.inference_mode()
    def act_batch_controls(
        self,
        arena_states: list[dict[str, Any]],
        player_indices: list[int],
        action_masks: torch.Tensor,
        *,
        need_action90: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        del action_masks, need_action90
        qs, kvs, ms = [], [], []
        for st, pidx in zip(arena_states, player_indices):
            pa = np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
            q, kv, m = self.build_obs(st, pidx, prev_action=pa)
            qs.append(q)
            kvs.append(kv)
            ms.append(m)
        out, _ = self.actor((torch.cat(qs, dim=0), torch.cat(kvs, dim=0), torch.cat(ms, dim=0)))
        idxs = _sample_logits(out.reshape(len(arena_states), -1), self.temperature).cpu().numpy().astype(np.int32)
        return idxs, ACTION_TABLE_90[idxs].copy()

    def _sample_action_idx(self, logits: torch.Tensor, temp: float) -> int:
        if temp <= 0.0:
            return int(torch.argmax(logits).item())
        probs = torch.softmax(logits.float() / float(temp), dim=-1)
        return int(torch.multinomial(probs, num_samples=1, generator=self._rng).item())

    @staticmethod
    def _is_kickoff_ball(arena_state: dict[str, Any]) -> bool:
        bpos = arena_state["ball"]["pos"]
        return abs(float(bpos[0])) < 1e-3 and abs(float(bpos[1])) < 1e-3

    def _maybe_hardcoded_kickoff(self, arena_state: dict[str, Any], player_idx: int) -> np.ndarray | None:
        """Exact port of official RLBot Nexto `maybe_do_kickoff` (closest car / left goes)."""
        if not self._is_kickoff_ball(arena_state):
            self._kickoff_index = -1
            return None

        if self._kickoff_index >= 0:
            self._kickoff_index += self.native_tick_skip
        elif self._kickoff_index == -1:
            cars = arena_state["cars"]
            ego = cars[player_idx]
            ego_team = int(ego["team"])
            bpos = np.array([float(arena_state["ball"]["pos"][0]), float(arena_state["ball"]["pos"][1])])
            positions = np.array([[float(c["pos"][0]), float(c["pos"][1])] for c in cars], dtype=np.float64)
            dists = np.linalg.norm(positions - bpos[None, :], axis=1)
            is_taker = False
            if abs(float(dists.min()) - float(dists[player_idx])) <= 10.0:
                is_taker = True
                for idx in np.argsort(dists):
                    idx_i = int(idx)
                    if (
                        abs(float(dists[idx_i]) - float(dists[player_idx])) <= 10.0
                        and int(cars[idx_i]["team"]) == ego_team
                        and idx_i != player_idx
                    ):
                        is_left = (
                            positions[idx_i, 0] < positions[player_idx, 0]
                            if ego_team == 0
                            else positions[idx_i, 0] > positions[player_idx, 0]
                        )
                        if not is_left:
                            is_taker = False  # Left goes
            self._kickoff_index = 0 if is_taker else -2

        if 0 <= self._kickoff_index < len(_NEXTO_KICKOFF_NUMPY):
            ctrl = _NEXTO_KICKOFF_NUMPY[self._kickoff_index].copy()
            self._prev_action = ctrl.copy()
            return ctrl
        return None

    @torch.inference_mode()
    def act_controls(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> np.ndarray:
        del entity_obs, entity_mask, action_mask
        is_ko = self._is_kickoff_ball(arena_state)
        run_nn = (not self.hardcoded_kickoffs) or ((self._step_calls % 2) == 0)
        if run_nn:
            obs = self.build_obs(arena_state, player_idx)
            out, _ = self.actor(obs)
            logits = out.reshape(-1).cpu()
            # Official RLBot Nexto uses beta=0.5 (T=1.0) during kickoff when stochastic_kickoffs=True
            eff_temp = 1.0 if (self.stochastic_kickoffs and is_ko) else self.temperature
            idx = self._sample_action_idx(logits, eff_temp)
            self._last_nn_ctrl = ACTION_TABLE_90[idx].copy()
            self._prev_action = self._last_nn_ctrl.copy()
        self._step_calls += 1

        if self.hardcoded_kickoffs:
            ko_ctrl = self._maybe_hardcoded_kickoff(arena_state, player_idx)
            if ko_ctrl is not None:
                return ko_ctrl
        return self._last_nn_ctrl.copy()

    @torch.inference_mode()
    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        obs = self.build_obs(arena_state, player_idx)
        out, _ = self.actor(obs)
        logits = out.reshape(-1).cpu()
        is_ko = self._is_kickoff_ball(arena_state)
        eff_temp = 1.0 if (self.stochastic_kickoffs and is_ko) else self.temperature
        idx = self._sample_action_idx(logits, eff_temp)
        self._prev_action = ACTION_TABLE_90[idx].copy()
        return idx


def _controls8_to_action90_idx(
    ctrl8: np.ndarray,
    *,
    is_on_ground: bool,
    action_mask: torch.Tensor,
) -> int:
    """Map an 8-float control vector [th, st, pi, ya, ro, ju, bo, hb] to closest legal Action90 index."""
    c = np.asarray(ctrl8, dtype=np.float32).reshape(8)
    mask_np = action_mask.detach().cpu().numpy().astype(bool)
    if not mask_np.any():
        return _ACT_COAST

    if is_on_ground and c[5] < 0.5:
        # Ground driving: match throttle, steer, boost, handbrake (indices 0..26)
        w = np.array([2.0, 2.0, 0.0, 0.0, 0.0, 5.0, 3.0, 2.0], dtype=np.float32)
    else:
        # Jump / aerial: match pitch, yaw, roll, jump, boost, handbrake
        w = np.array([0.2, 0.2, 2.0, 2.0, 2.0, 5.0, 3.0, 1.0], dtype=np.float32)

    diff = (ACTION_TABLE_90 - c[None, :]) * w[None, :]
    dists = np.sum(diff * diff, axis=1)
    dists[~mask_np] = np.inf
    return int(np.argmin(dists))


# ---------------------------------------------------------------------------
# 5) External Benchmark Bot: Necto (TorchScript Transformer, 5-head controls)
# ---------------------------------------------------------------------------
class NectoBot:
    """Standalone PyTorch adapter for Necto (Rolv-Arild/Necto) directly over RocketSim states."""

    name = "external_necto"
    _INVERT = np.array([1.0] * 5 + [-1.0, -1.0, 1.0] * 5 + [1.0] * 4, dtype=np.float32)
    _NORM = np.array([1.0] * 5 + [2300.0] * 6 + [1.0] * 6 + [5.5] * 3 + [1.0] * 4, dtype=np.float32)

    def __init__(
        self,
        model_path: str | Path = "third_party_bots/necto/necto-model.pt",
        *,
        device: str | torch.device = "cpu",
        temperature: float = 0.0,
    ) -> None:
        del device
        self.temperature = max(0.0, float(temperature))
        self.device = torch.device("cpu")
        self.actor = _load_jit_module(Path(model_path), self.device)
        self.actor.eval()
        self._prev_action = np.zeros(8, dtype=np.float32)
        self._pad_map: list[int] | None = None

    def reset(self) -> None:
        self._prev_action.fill(0.0)

    def build_obs(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        prev_action: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cars = arena_state["cars"]
        ego = cars[player_idx]
        inv = ego["team"] == 1
        n_players = len(cars)
        n_entities = 1 + n_players + 34

        qkv = np.zeros((1, n_entities, 24), dtype=np.float32)
        mask = np.zeros((1, n_entities), dtype=np.float32)

        # Entity 0: Ball
        qkv[0, 0, 3] = 1.0  # is_ball
        qkv[0, 0, 5:8] = arena_state["ball"]["pos"]
        qkv[0, 0, 8:11] = arena_state["ball"]["vel"]
        qkv[0, 0, 17:20] = arena_state["ball"]["ang_vel"]

        # Entities 1..n_players: Players (team flags in Blue frame, swapped later if Orange)
        for i, c in enumerate(cars):
            n = 1 + i
            if c["team"] == 0:
                qkv[0, n, 1] = 1.0
            else:
                qkv[0, n, 2] = 1.0
            qkv[0, n, 5:8] = c["pos"]
            qkv[0, n, 8:11] = c["vel"]
            qkv[0, n, 11:14] = c["forward"]
            qkv[0, n, 14:17] = c["up"]
            qkv[0, n, 17:20] = c["ang_vel"]
            qkv[0, n, 20] = float(c["boost"]) / 100.0
            qkv[0, n, 21] = 0.3 if c["is_demoed"] else 0.0
            qkv[0, n, 22] = 1.0 if c["is_on_ground"] else 0.0
            qkv[0, n, 23] = 1.0 if c["has_flip_or_jump"] else 0.0

        # Entities 1+n_players..end: 34 Boost Pads
        pads = arena_state["boost_pads"]
        if self._pad_map is None:
            self._pad_map = _build_pad_index_map(pads)
        base = 1 + n_players
        qkv[0, base:, 4] = 1.0  # is_boost
        qkv[0, base:, 5:8] = COMMON_BOOST_LOCATIONS
        qkv[0, base:, 20] = 0.12 + 0.88 * (COMMON_BOOST_LOCATIONS[:, 2] > 72.0)
        qkv[0, base:, 21] = np.array(
            [
                0.0 if pads[self._pad_map[k]]["is_active"] else min(float(pads[self._pad_map[k]]["cooldown"]) / 10.0, 1.0)
                for k in range(34)
            ],
            dtype=np.float32,
        )

        qkv /= self._NORM
        main_n = 1 + player_idx
        qkv[0, main_n, 0] = 1.0  # is_main
        if inv:
            qkv[0, :, (1, 2)] = qkv[0, :, (2, 1)]
            qkv *= self._INVERT

        q = np.zeros((1, 1, 32), dtype=np.float32)
        q[0, 0, :24] = qkv[0, main_n, :]
        q[0, 0, 24:32] = self._prev_action if prev_action is None else prev_action

        kv = qkv.copy()
        kv[0, :, 5:11] -= q[0, 0, 5:11]
        return (
            torch.from_numpy(q).to(self.device),
            torch.from_numpy(kv).to(self.device),
            torch.from_numpy(mask).to(self.device),
        )

    @torch.inference_mode()
    def act_controls(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> np.ndarray:
        del entity_obs, entity_mask, action_mask
        obs = self.build_obs(arena_state, player_idx)
        out, _ = self.actor(obs)
        heads = [int(_sample_logits(h.reshape(-1), self.temperature).item()) for h in out]
        th = float(heads[0] - 1)
        st = float(heads[1] - 1)
        ju = float(heads[2])
        bo = float(heads[3])
        hb = float(heads[4])
        ctrl8 = np.array([th, st, th, st * (1.0 - hb), st * hb, ju, bo, hb], dtype=np.float32)
        self._prev_action = ctrl8
        return ctrl8

    @torch.inference_mode()
    def act_batch_controls(
        self,
        arena_states: list[dict[str, Any]],
        player_indices: list[int],
        action_masks: torch.Tensor,
        *,
        need_action90: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        qs, kvs, ms = [], [], []
        for st, pidx in zip(arena_states, player_indices):
            pa = np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
            q, kv, m = self.build_obs(st, pidx, prev_action=pa)
            qs.append(q)
            kvs.append(kv)
            ms.append(m)
        out, _ = self.actor((torch.cat(qs, dim=0), torch.cat(kvs, dim=0), torch.cat(ms, dim=0)))
        bsz = len(arena_states)
        h_arr = [_sample_logits(h.reshape(bsz, -1), self.temperature).cpu().numpy() for h in out]
        th = (h_arr[0] - 1).astype(np.float32)
        st_v = (h_arr[1] - 1).astype(np.float32)
        ju = h_arr[2].astype(np.float32)
        bo = h_arr[3].astype(np.float32)
        hb = h_arr[4].astype(np.float32)
        ctrls = np.stack([th, st_v, th, st_v * (1.0 - hb), st_v * hb, ju, bo, hb], axis=-1)
        if not need_action90:
            return np.zeros((bsz,), dtype=np.int32), ctrls
        idxs = np.array(
            [
                _controls8_to_action90_idx(
                    ctrls[i],
                    is_on_ground=bool(arena_states[i]["cars"][player_indices[i]]["is_on_ground"]),
                    action_mask=action_masks[i],
                )
                for i in range(bsz)
            ],
            dtype=np.int32,
        )
        return idxs, ctrls

    @torch.inference_mode()
    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        obs = self.build_obs(arena_state, player_idx)
        out, _ = self.actor(obs)
        heads = [int(_sample_logits(h.reshape(-1), self.temperature).item()) for h in out]
        th = float(heads[0] - 1)
        st = float(heads[1] - 1)
        ju = float(heads[2])
        bo = float(heads[3])
        hb = float(heads[4])
        ctrl8 = np.array(
            [th, st, th, st * (1.0 - hb), st * hb, ju, bo, hb],
            dtype=np.float32,
        )
        self._prev_action = ctrl8
        ego = arena_state["cars"][player_idx]
        return _controls8_to_action90_idx(
            ctrl8,
            is_on_ground=bool(ego["is_on_ground"]),
            action_mask=action_mask,
        )


# ---------------------------------------------------------------------------
# 6) External Benchmark Bot: Element (5-layer 256-MLP, 107-dim CustomObs)
# ---------------------------------------------------------------------------
class _ElementActor(nn.Module):
    def __init__(self, input_dim: int = 107, categoricals: int = 5, bernoullis: int = 3) -> None:
        super().__init__()
        self.categoricals = categoricals
        self.bernoullis = bernoullis
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)
        self.fc4 = nn.Linear(256, 256)
        self.fc5 = nn.Linear(256, 256)
        self.cat_heads = nn.Linear(256, 3 * categoricals)
        self.ber_heads = nn.Linear(256, 2 * bernoullis)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = torch.relu(self.fc4(x))
        x = torch.relu(self.fc5(x))
        cat_logits = self.cat_heads(x).view(-1, self.categoricals, 3)
        ber_logits = self.ber_heads(x).view(-1, self.bernoullis, 2)
        return cat_logits, ber_logits


class ElementBot:
    """Standalone PyTorch adapter for Element (RLBot botpack r-59) directly over RocketSim 1v1 states."""

    name = "external_element"
    _POS_STD = 2300.0
    _ANG_STD = math.pi
    _ACTION_TRANS = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def __init__(
        self,
        model_path: str | Path = "third_party_bots/element/model.p",
        *,
        device: str | torch.device = "cpu",
        temperature: float = 0.0,
    ) -> None:
        import pickle
        self.temperature = max(0.0, float(temperature))

        self.device = torch.device(device)
        self.actor = _ElementActor(input_dim=107, categoricals=5, bernoullis=3)
        with Path(model_path).open("rb") as f:
            state_dict = pickle.load(f)
        self.actor.load_state_dict(state_dict)
        self.actor.to(self.device).eval()
        self._prev_action = np.zeros(8, dtype=np.float32)
        self._pad_map: list[int] | None = None

    def reset(self) -> None:
        self._prev_action.fill(0.0)

    @staticmethod
    def _invert_vec(v: tuple[float, float, float], inv: bool) -> np.ndarray:
        if inv:
            return np.array([-v[0], -v[1], v[2]], dtype=np.float32)
        return np.array([v[0], v[1], v[2]], dtype=np.float32)

    def _add_player(
        self,
        out: list[float],
        car: dict[str, Any],
        inv: bool,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        pos = self._invert_vec(car["pos"], inv)
        vel = self._invert_vec(car["vel"], inv)
        ang = self._invert_vec(car["ang_vel"], inv)
        fwd = self._invert_vec(car["forward"], inv)
        up = self._invert_vec(car["up"], inv)
        out.extend(((ball_pos - pos) / self._POS_STD).tolist())
        out.extend(((ball_vel - vel) / self._POS_STD).tolist())
        out.extend((pos / self._POS_STD).tolist())
        out.extend(fwd.tolist())
        out.extend(up.tolist())
        out.extend((vel / self._POS_STD).tolist())
        out.extend((ang / self._ANG_STD).tolist())
        out.append(float(car["boost"]) / 100.0)
        out.append(1.0 if car["is_on_ground"] else 0.0)
        out.append(1.0 if car["has_flip_or_jump"] else 0.0)
        out.append(1.0 if car["is_demoed"] else 0.0)
        return pos, vel

    def build_obs_107(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        prev_action: np.ndarray | None = None,
    ) -> np.ndarray:
        cars = arena_state["cars"]
        ego = cars[player_idx]
        inv = ego["team"] == 1
        pads = arena_state["boost_pads"]
        if self._pad_map is None:
            self._pad_map = _build_pad_index_map(pads)

        ball_pos = self._invert_vec(arena_state["ball"]["pos"], inv)
        ball_vel = self._invert_vec(arena_state["ball"]["vel"], inv)
        ball_ang = self._invert_vec(arena_state["ball"]["ang_vel"], inv)

        out: list[float] = []
        out.extend((ball_pos / self._POS_STD).tolist())
        out.extend((ball_vel / self._POS_STD).tolist())
        out.extend((ball_ang / self._ANG_STD).tolist())
        pa = self._prev_action if prev_action is None else prev_action
        out.extend(pa.tolist())
        for i in range(34):
            cmn_idx = (33 - i) if inv else i
            out.append(1.0 if pads[self._pad_map[cmn_idx]]["is_active"] else 0.0)

        ego_pos, ego_vel = self._add_player(out, ego, inv, ball_pos, ball_vel)
        # 1v1 opponent
        opp = next(c for i, c in enumerate(cars) if i != player_idx)
        opp_pos, opp_vel = self._add_player(out, opp, inv, ball_pos, ball_vel)
        out.extend(((opp_pos - ego_pos) / self._POS_STD).tolist())
        out.extend(((opp_vel - ego_vel) / self._POS_STD).tolist())

        arr = np.asarray(out, dtype=np.float32)
        if arr.shape != (107,):
            raise ValueError(f"ElementBot requires 1v1 (107 features), got {arr.shape}")
        return arr

    @torch.inference_mode()
    def act_controls(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> np.ndarray:
        del entity_obs, entity_mask, action_mask
        obs_np = self.build_obs_107(arena_state, player_idx)
        x = torch.from_numpy(obs_np).unsqueeze(0).to(self.device)
        cat_logits, ber_logits = self.actor(x)
        a_cat = _sample_logits(cat_logits, self.temperature).squeeze(0).cpu().numpy().astype(np.float32)
        a_ber = _sample_logits(ber_logits, self.temperature).squeeze(0).cpu().numpy().astype(np.float32)
        raw8 = np.concatenate([a_cat, a_ber], axis=0) + self._ACTION_TRANS
        self._prev_action = raw8.copy()
        ctrl8 = raw8.copy()
        if ctrl8[5] > 0.0:
            ctrl8[3] = 0.0
        return ctrl8

    @torch.inference_mode()
    def act_batch_controls(
        self,
        arena_states: list[dict[str, Any]],
        player_indices: list[int],
        action_masks: torch.Tensor,
        *,
        need_action90: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        obs_list = [
            self.build_obs_107(
                st, pidx, prev_action=np.asarray(st["cars"][pidx]["last_controls"], dtype=np.float32)
            )
            for st, pidx in zip(arena_states, player_indices)
        ]
        x = torch.from_numpy(np.stack(obs_list, axis=0)).to(self.device)
        cat_logits, ber_logits = self.actor(x)
        a_cat = _sample_logits(cat_logits, self.temperature).cpu().numpy().astype(np.float32)
        a_ber = _sample_logits(ber_logits, self.temperature).cpu().numpy().astype(np.float32)
        ctrls = np.concatenate([a_cat, a_ber], axis=1) + self._ACTION_TRANS[None, :]
        jump_mask = ctrls[:, 5] > 0.0
        ctrls[jump_mask, 3] = 0.0
        bsz = len(arena_states)
        if not need_action90:
            return np.zeros((bsz,), dtype=np.int32), ctrls
        idxs = np.array(
            [
                _controls8_to_action90_idx(
                    ctrls[i],
                    is_on_ground=bool(arena_states[i]["cars"][player_indices[i]]["is_on_ground"]),
                    action_mask=action_masks[i],
                )
                for i in range(bsz)
            ],
            dtype=np.int32,
        )
        return idxs, ctrls

    @torch.inference_mode()
    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        obs_np = self.build_obs_107(arena_state, player_idx)
        x = torch.from_numpy(obs_np).unsqueeze(0).to(self.device)
        cat_logits, ber_logits = self.actor(x)
        a_cat = _sample_logits(cat_logits, self.temperature).squeeze(0).cpu().numpy().astype(np.float32)
        a_ber = _sample_logits(ber_logits, self.temperature).squeeze(0).cpu().numpy().astype(np.float32)
        raw8 = np.concatenate([a_cat, a_ber], axis=0) + self._ACTION_TRANS
        self._prev_action = raw8.copy()
        ctrl8 = raw8.copy()
        if ctrl8[5] > 0.0:
            ctrl8[3] = 0.0  # Element sets yaw=0 when jump>0
        ego = arena_state["cars"][player_idx]
        return _controls8_to_action90_idx(
            ctrl8,
            is_on_ground=bool(ego["is_on_ground"]),
            action_mask=action_mask,
        )


# ---------------------------------------------------------------------------
# 7) External Benchmark Bot: TensorBot (TorchScript blue/orange 24-dim obs)
# ---------------------------------------------------------------------------
class TensorBot:
    """Standalone PyTorch adapter for TensorBot-v5 (RLBot botpack r-59) over RocketSim states."""

    name = "external_tensorbot"

    def __init__(
        self,
        model_dir: str | Path = "third_party_bots/tensorbot",
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        root = Path(model_dir)
        self.blue_model = _load_jit_module(root / "blueTorchModel.pt", self.device)
        self.orange_model = _load_jit_module(root / "orangeTorchModel.pt", self.device)
        self.blue_model.eval()
        self.orange_model.eval()
        self._kickoff_touched = False
        self._kickoff_steer = 0.0

    def reset(self) -> None:
        self._kickoff_touched = False
        self._kickoff_steer = 0.0

    @staticmethod
    def _rotmat_to_euler(
        fwd: tuple[float, float, float],
        right: tuple[float, float, float],
        up: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        # UE3 / RLBot convention: pitch = asin(fwd.z), yaw = atan2(fwd.y, fwd.x), roll = atan2(-right.z, up.z)
        pitch = math.asin(max(-1.0, min(1.0, float(fwd[2]))))
        yaw = math.atan2(float(fwd[1]), float(fwd[0]))
        roll = math.atan2(-float(right[2]), float(up[2]))
        return pitch, yaw, roll

    def build_obs_24(self, arena_state: dict[str, Any], player_idx: int) -> np.ndarray:
        car = arena_state["cars"][player_idx]
        ball = arena_state["ball"]
        team = float(car["team"])
        cx, cy, cz = car["pos"]
        vx, vy, vz = car["vel"]
        ax, ay, az = car["ang_vel"]
        bx, by, bz = ball["pos"]
        bvx, bvy, bvz = ball["vel"]
        pitch, yaw, roll = self._rotmat_to_euler(car["forward"], car["right"], car["up"])
        is_supersonic = 1.0 if (vx * vx + vy * vy + vz * vz) >= (2200.0 * 2200.0) else 0.0

        return np.array(
            [
                team,
                cx / 4096.0,
                cy / 5120.0,
                cz / 2044.0,
                pitch / (math.pi / 2.0),
                yaw / math.pi,
                roll / math.pi,
                vx / 2300.0,
                vy / 2300.0,
                vz / 2300.0,
                ax / 5.5,
                ay / 5.5,
                az / 5.5,
                1.0 if car["is_on_ground"] else 0.0,
                is_supersonic,
                1.0 if car["has_jumped"] else 0.0,
                1.0 if car["has_double_jumped"] else 0.0,
                float(car["boost"]) / 100.0,
                bx / 4096.0,
                by / 5120.0,
                bz / 2044.0,
                bvx / 6000.0,
                bvy / 6000.0,
                bvz / 6000.0,
            ],
            dtype=np.float32,
        )

    @torch.inference_mode()
    def act(
        self,
        arena_state: dict[str, Any],
        player_idx: int,
        entity_obs: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> int:
        car = arena_state["cars"][player_idx]
        ball = arena_state["ball"]
        bx, by, _ = ball["pos"]
        bvx, bvy, bvz = ball["vel"]
        if not self._kickoff_touched:
            if abs(bx) > 5.0 or abs(by) > 5.0 or (bvx * bvx + bvy * bvy + bvz * bvz) > 25.0:
                self._kickoff_touched = True

        if not self._kickoff_touched:
            cx, cy, _ = car["pos"]
            _, yaw, _ = self._rotmat_to_euler(car["forward"], car["right"], car["up"])
            car_angle = (math.degrees(math.atan2(cy - by, cx - bx)) + 360.0) % 360.0
            ori = (((math.degrees(yaw) + 360.0) % 360.0) + 180.0) % 360.0
            angle_diff = ori - car_angle
            if abs(angle_diff) > 4.0:
                if angle_diff < 1.0:
                    self._kickoff_steer = 0.3
                elif angle_diff > 1.0:
                    self._kickoff_steer = -0.3
            steer_disc = 1.0 if self._kickoff_steer > 0.15 else (-1.0 if self._kickoff_steer < -0.15 else 0.0)
            ctrl8 = np.array([1.0, steer_disc, 0.0, steer_disc, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
            return _controls8_to_action90_idx(
                ctrl8,
                is_on_ground=bool(car["is_on_ground"]),
                action_mask=action_mask,
            )

        obs_np = self.build_obs_24(arena_state, player_idx)
        x = torch.from_numpy(obs_np).unsqueeze(0).to(self.device)
        model = self.blue_model if int(car["team"]) == 0 else self.orange_model
        steer_t, euler_t, jump_t, boost_t = model(x)
        def _snap(v: float, deadzone: float = 0.25) -> float:
            if v > deadzone:
                return 1.0
            if v < -deadzone:
                return -1.0
            return 0.0

        th = _snap(float(torch.clamp(steer_t[0, 0], -1.0, 1.0).item()))
        st = _snap(float(torch.clamp(steer_t[0, 1], -1.0, 1.0).item()))
        pi = _snap(float(torch.clamp(euler_t[0, 0], -1.0, 1.0).item()))
        ya = _snap(float(torch.clamp(euler_t[0, 1], -1.0, 1.0).item()))
        ro = _snap(float(torch.clamp(euler_t[0, 2], -1.0, 1.0).item()))
        ju = 1.0 if float(jump_t[0, 0].item()) > 0.5 else 0.0
        bo = 1.0 if float(boost_t[0, 0].item()) > 0.5 else 0.0
        ctrl8 = np.array([th, st, pi, ya, ro, ju, bo, 0.0], dtype=np.float32)
        return _controls8_to_action90_idx(
            ctrl8,
            is_on_ground=bool(car["is_on_ground"]),
            action_mask=action_mask,
        )


def build_default_gauntlet_anchors(
    repo_root: str | Path = ".",
    *,
    include_external: bool = True,
    device: str = "cpu",
) -> dict[str, tuple[EvalPolicy, str]]:
    """Return mapping of anchor_name -> (EvalPolicy instance, kind).

    Active 4-anchor neural ladder: Element -> Nexto (RLGym Elo pin) -> Necto -> London.
    ATBA Goal Shooter and TensorBot remain importable for legacy tests/fallback when
    `include_external=False`, but are excluded from the default Gauntlet pool.
    """
    root = Path(repo_root)
    anchors: dict[str, tuple[EvalPolicy, str]] = {}
    if include_external:
        element_p = root / "third_party_bots" / "element" / "model.p"
        if element_p.is_file():
            anchors["external_element"] = (ElementBot(element_p, device=device), "external")
        necto_pt = root / "third_party_bots" / "necto" / "necto-model.pt"
        if necto_pt.is_file():
            anchors["external_necto"] = (NectoBot(necto_pt, device=device), "external")
        nexto_pt = root / "third_party_bots" / "nexto" / "nexto-model.pt"
        if nexto_pt.is_file():
            anchors["external_nexto"] = (NextoBot(nexto_pt, device=device), "external")
        london_dir = root / "third_party_bots" / "redd"
        if (london_dir / "shared_head.lt").is_file() and (london_dir / "policy.lt").is_file():
            anchors["external_london"] = (LondonBot(london_dir, device=device), "external")
    if not anchors:
        anchors["cheese_atba_shooter"] = (ATBAGoalShooterBot(), "cheese")
    return anchors
