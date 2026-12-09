"""RocketSim v3 CPU regulation match simulator (up to 3v3, uneven matchups, proper kickoffs)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from player.bot_registry import (
    BotSpec,
    REPO_ROOT,
    _SharedEntityTxView,
    discover_bots,
    instantiate_bot,
    resolve_bot_telemetry,
)
from player.replay import GoalMarker, MatchReplay, PlayerInfo
from rl.eval.bots import ACTION_TABLE_90, COMMON_BOOST_LOCATIONS, EntityTxPolicy, policy_act_controls
from rl.eval.runner import policy_cadence
from rl.models import (
    factored_active_axis_mask,
    greedy_factored_controls,
    sample_factored_gumbel_max,
)
from sim_core import ENTITY_COUNT, ENTITY_DIM, MatchSim, NUM_ACTIONS

TICKS_PER_SECOND = 120
BALL_REST_Z = 93.15
ZERO_SEC_GROUND_Z = 108.0
ZERO_SEC_MAX_EXTRA_SECONDS = 25.0


@dataclass
class MatchConfig:
    """Full configuration for a CPU-simulated RocketSim v3 regulation match."""

    blue_bots: list[str]
    orange_bots: list[str]
    regulation_seconds: float = 300.0
    overtime_enabled: bool = True
    max_overtime_seconds: float = 300.0
    kickoff_countdown_seconds: float = 1.5
    goal_celebration_seconds: float = 2.5
    post_match_seconds: float = 2.5
    replay_fps: float = 60.0
    seed: int = 42
    temperature: float = 0.3
    deterministic: bool | None = None
    map_name: str = "obsidian"
    collision_meshes_dir: str = str(REPO_ROOT / "assets")
    default_tick_skip: int = 8
    default_action_delay: int = 7
    bot_specs_override: dict[str, BotSpec] = field(default_factory=dict)

    def effective_temperature(self) -> float:
        """Resolve effective sampling temperature (0.0 = deterministic greedy, >0.0 = temperature-scaled sampling)."""
        if self.deterministic is True:
            return 0.0
        if self.deterministic is False and self.temperature <= 0.0:
            return 1.0
        return max(0.0, float(self.temperature))

    def validate(self) -> None:
        nb = len(self.blue_bots)
        no = len(self.orange_bots)
        if not (1 <= nb <= 3):
            raise ValueError(f"Blue team must have 1 to 3 players, got {nb}")
        if not (1 <= no <= 3):
            raise ValueError(f"Orange team must have 1 to 3 players, got {no}")
        if self.regulation_seconds <= 0.0:
            raise ValueError(f"regulation_seconds must be > 0, got {self.regulation_seconds}")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if self.replay_fps <= 0.0 or TICKS_PER_SECOND % int(round(self.replay_fps)) != 0:
            raise ValueError(f"replay_fps must divide {TICKS_PER_SECOND} Hz cleanly (e.g. 30 or 60)")


@dataclass
class MatchProgress:
    """Live simulation progress reported to the UI."""

    fraction: float  # 0.0 .. 1.0
    clock_seconds_left: float
    is_overtime: bool
    score_blue: int
    score_orange: int
    status: str
    frames_recorded: int
    sim_elapsed_seconds: float


def _format_clock(seconds: float) -> str:
    total = max(0, int(math.ceil(seconds - 1e-6)))
    mins, secs = divmod(total, 60)
    return f"{mins}:{secs:02d}"


def _build_rlgym_pad_map(arena_pads: list[dict[str, Any]]) -> list[int]:
    """Map BeautifulVis/RLGym 34-pad indices -> sim_core canonical boost_pads indices."""
    rs_xy = np.array([[p["pos"][0], p["pos"][1]] for p in arena_pads], dtype=np.float32)
    mapping: list[int] = []
    for loc in COMMON_BOOST_LOCATIONS:
        d2 = (rs_xy[:, 0] - loc[0]) ** 2 + (rs_xy[:, 1] - loc[1]) ** 2
        mapping.append(int(np.argmin(d2)))
    return mapping


def _round3(v: tuple[float, float, float]) -> list[float]:
    return [round(float(v[0]), 2), round(float(v[1]), 2), round(float(v[2]), 2)]


def _round3_unit(v: tuple[float, float, float]) -> list[float]:
    return [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)]


def _ball_on_target_for_team(
    ball_pos: tuple[float, float, float],
    ball_vel: tuple[float, float, float],
    defender_team: int,
    *,
    max_time: float = 3.2,
    min_speed: float = 350.0,
) -> bool:
    """Return True if the ball's ballistic trajectory heads into `defender_team`'s goal mouth."""
    bx, by, bz = float(ball_pos[0]), float(ball_pos[1]), float(ball_pos[2])
    vx, vy, vz = float(ball_vel[0]), float(ball_vel[1]), float(ball_vel[2])
    spd = math.hypot(vx, vy, vz)
    if spd < min_speed:
        return False
    # Blue defends y = -5120, Orange defends y = +5120
    goal_y = -5120.0 if defender_team == 0 else 5120.0
    dy = goal_y - by
    if dy * vy <= 0.0:
        return False
    t_hit = dy / vy
    if t_hit <= 0.0 or t_hit > max_time:
        return False
    x_hit = bx + vx * t_hit
    if abs(x_hit) > 1020.0:
        return False
    z_hit = bz + vz * t_hit - 0.5 * 650.0 * t_hit * t_hit
    # Allow ground bounce for rolling/low shots; reject shots sailing well over the crossbar (642 uu)
    return z_hit <= 740.0


def _state_to_vis_frame(
    state: dict[str, Any],
    pad_map: list[int],
    *,
    video_time: float,
    score_blue: int,
    score_orange: int,
    time_left: float,
    is_overtime: bool,
    hud: str = "",
    ball_hidden: bool = False,
    goal_celebration: dict[str, Any] | None = None,
    touched_flags: list[bool] | None = None,
    player_stats: list[dict[str, int]] | None = None,
) -> dict[str, Any]:
    ball = state["ball"]
    cars_out: list[dict[str, Any]] = []
    for i, c in enumerate(state["cars"]):
        ctrl = c.get("controls") or c.get("last_controls") or (0.0,) * 8
        touched = bool(touched_flags[i]) if touched_flags is not None else bool(c.get("ball_touched", False))
        boost_val = float(c["boost"])
        cars_out.append(
            {
                "team_num": int(c["team"]),
                "phys": {
                    "pos": _round3(c["pos"]),
                    "vel": _round3(c["vel"]),
                    "ang_vel": _round3_unit(c["ang_vel"]),
                    "forward": _round3_unit(c["forward"]),
                    "up": _round3_unit(c["up"]),
                },
                "controls": {
                    "throttle": round(float(ctrl[0]), 3),
                    "steer": round(float(ctrl[1]), 3),
                    "pitch": round(float(ctrl[2]), 3),
                    "yaw": round(float(ctrl[3]), 3),
                    "roll": round(float(ctrl[4]), 3),
                    "boost": bool(ctrl[6] > 0.5),
                    "jump": bool(ctrl[5] > 0.5),
                    "handbrake": bool(ctrl[7] > 0.5),
                },
                "boost_amount": round(boost_val, 2),
                "is_boosting": bool(ctrl[6] > 0.5 and boost_val > 0.0),
                "on_ground": bool(c["is_on_ground"]),
                "has_flip": bool(c["has_flip_or_jump"]),
                "has_flipped_or_double_jumped": bool(c["has_flipped"] or c["has_double_jumped"]),
                "is_flipping": bool(c.get("is_flipping", False)),
                "world_contact": bool(c.get("world_contact", False)),
                "ball_touched": touched,
                "is_demoed": bool(c["is_demoed"]),
            }
        )

    pads = state["boost_pads"]
    pad_states = [bool(pads[pad_map[k]]["is_active"]) for k in range(34)]

    frame: dict[str, Any] = {
        "t": round(float(video_time), 5),
        "ball_phys": {
            "pos": _round3(ball["pos"]),
            "vel": _round3(ball["vel"]),
            "ang_vel": _round3_unit(ball["ang_vel"]),
        },
        "cars": cars_out,
        "boost_pad_states": pad_states,
        "scoreboard": {
            "score_blue": int(score_blue),
            "score_orange": int(score_orange),
            "time_left": round(max(0.0, float(time_left)), 2),
            "is_overtime": bool(is_overtime),
        },
    }
    if hud:
        frame["hud"] = hud
    if ball_hidden:
        frame["ball_hidden"] = True
    if goal_celebration is not None:
        frame["goal_celebration"] = goal_celebration
    if player_stats is not None:
        frame["player_stats"] = player_stats
    return frame


def _extract_entity_tx(policy: Any) -> tuple[EntityTxPolicy, float] | None:
    if isinstance(policy, _SharedEntityTxView):
        t = 0.0 if policy.deterministic else max(0.0, float(policy.temperature))
        return policy._shared, t
    if isinstance(policy, EntityTxPolicy):
        t = 0.0 if policy.deterministic else max(0.0, float(getattr(policy, "temperature", 1.0)))
        return policy, t
    return None


@torch.no_grad()
def _batch_entity_tx_controls(
    etx: EntityTxPolicy,
    temperature: float,
    idxs: list[int],
    obs_entities: torch.Tensor,
    obs_entity_mask: torch.Tensor,
    obs_action_mask: torch.Tensor,
) -> list[np.ndarray]:
    """Run one batched EntityTx forward pass for all players sharing a checkpoint on the same tick."""
    e = obs_entities[idxs].to(etx.device)
    em = obs_entity_mask[idxs].to(etx.device)
    am = obs_action_mask[idxs].to(etx.device)
    logits = etx.model.actor_logits(e, em, am)
    temp = max(0.0, float(temperature))
    if etx.is_factored:
        if temp <= 0.0:
            _, ctrls = greedy_factored_controls(logits)
        else:
            act_m = factored_active_axis_mask(e, am)
            _, ctrls, _ = sample_factored_gumbel_max(logits / temp, act_m)
        arr = ctrls.detach().cpu().numpy().astype(np.float32, copy=False)
        return [arr[k].copy() for k in range(len(idxs))]
    if temp <= 0.0:
        act_ids = logits.argmax(dim=-1).cpu().tolist()
    else:
        probs = torch.softmax(logits.float() / temp, dim=-1)
        act_ids = torch.multinomial(probs, 1).squeeze(-1).cpu().tolist()
    return [ACTION_TABLE_90[int(a)].copy() for a in act_ids]


def simulate_match(
    config: MatchConfig,
    *,
    progress_cb: Callable[[MatchProgress], None] | None = None,
    on_init: Callable[[MatchReplay], None] | None = None,
    on_ready: Callable[[MatchReplay], None] | None = None,
    on_chunk: Callable[[list[dict[str, Any]], list[GoalMarker], float], None] | None = None,
    chunk_size: int = 10,
    buffer_ahead_seconds: float = 1.5,
    cancel_check: Callable[[], bool] | None = None,
    repo_root: str | Path | None = None,
) -> MatchReplay:
    """Simulate a full regulation RocketSim v3 match on CPU, streaming frames into MatchReplay.

    When `on_ready` is provided, it is invoked as soon as `buffer_ahead_seconds` of gameplay have
    been buffered so the 3D video player can begin playback almost immediately while simulation
    continues filling the buffer in the background.
    """
    config.validate()
    if MatchSim is None:
        raise RuntimeError(
            "sim_core v3 MatchSim is unavailable. Rebuild sim_core v3 with "
            "`python scripts/build_sim_core.py --backend v3`."
        )

    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    t_wall_start = time.perf_counter()

    # Single-threaded PyTorch CPU avoids OpenMP barrier/spinning overhead on small B=1..6 Transformer
    # inference (2.2x faster on 3v3 CPU and avoids fighting the OpenGL renderer / OS scheduler).
    try:
        if torch.get_num_threads() != 1:
            torch.set_num_threads(1)
    except Exception:
        pass

    discovered = {s.bot_id: s for s in discover_bots(root)}
    discovered.update(config.bot_specs_override)

    all_bot_ids = list(config.blue_bots) + list(config.orange_bots)
    num_blue = len(config.blue_bots)
    num_orange = len(config.orange_bots)
    num_players = num_blue + num_orange

    if progress_cb is not None:
        progress_cb(
            MatchProgress(
                fraction=0.0,
                clock_seconds_left=config.regulation_seconds,
                is_overtime=False,
                score_blue=0,
                score_orange=0,
                status="Loading CPU models...",
                frames_recorded=0,
                sim_elapsed_seconds=0.0,
            )
        )

    shared_cache: dict[str, Any] = {}
    policies = []
    cadences: list[tuple[int, int]] = []
    players_info: list[PlayerInfo] = []

    eff_temp = config.effective_temperature()
    is_det = bool(eff_temp <= 0.0)
    torch.manual_seed(int(config.seed))

    mode_key = f"{max(num_blue, num_orange)}v{max(num_blue, num_orange)}"
    for idx, bid in enumerate(all_bot_ids):
        if cancel_check is not None and cancel_check():
            raise InterruptedError("Match simulation cancelled")
        team = 0 if idx < num_blue else 1
        spec = discovered.get(bid)
        pol = instantiate_bot(
            spec if spec is not None else bid,
            deterministic=is_det,
            temperature=eff_temp,
            seed=config.seed * 31 + idx + 1,
            repo_root=root,
            shared_cache=shared_cache,
        )
        policies.append(pol)
        cadences.append(
            policy_cadence(
                pol,
                default_tick_skip=config.default_tick_skip,
                default_action_delay=config.default_action_delay,
            )
        )
        display_name = spec.display_name if spec is not None else getattr(pol, "name", bid)
        bot_steps, bot_elo, bot_cat = resolve_bot_telemetry(bid, spec, repo_root=root, mode=mode_key)
        players_info.append(
            PlayerInfo(
                slot_index=idx,
                team=team,
                bot_id=bid,
                display_name=display_name,
                steps=bot_steps,
                elo=bot_elo,
                category=bot_cat,
            )
        )

    sim = MatchSim(num_blue, num_orange, int(config.seed), str(config.collision_meshes_dir))
    sim.reset_kickoff()
    for p in policies:
        p.reset()
    etx_info = [_extract_entity_tx(p) for p in policies]

    # Pre-allocated CPU obs buffers for EntityTx policies
    obs_entities = torch.zeros((num_players, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    obs_entity_mask = torch.zeros((num_players, ENTITY_COUNT), dtype=torch.uint8)
    obs_action_mask = torch.zeros((num_players, NUM_ACTIONS), dtype=torch.uint8)

    state = sim.get_state()
    pad_map = _build_rlgym_pad_map(state["boost_pads"])

    ticks_per_frame = max(1, int(round(TICKS_PER_SECOND / config.replay_fps)))
    dt_frame = ticks_per_frame / float(TICKS_PER_SECOND)
    countdown_ticks = max(0, int(round(config.kickoff_countdown_seconds * TICKS_PER_SECOND)))
    celebration_ticks = max(0, int(round(config.goal_celebration_seconds * TICKS_PER_SECOND)))
    post_match_ticks = max(0, int(round(config.post_match_seconds * TICKS_PER_SECOND)))
    regulation_ticks_total = max(1, int(round(config.regulation_seconds * TICKS_PER_SECOND)))
    max_ot_ticks = max(1, int(round(config.max_overtime_seconds * TICKS_PER_SECOND)))
    zero_sec_max_ticks = int(round(ZERO_SEC_MAX_EXTRA_SECONDS * TICKS_PER_SECOND))

    replay = MatchReplay(
        fps=float(config.replay_fps),
        map_name=config.map_name,
        seed=int(config.seed),
        regulation_seconds=float(config.regulation_seconds),
        num_blue=num_blue,
        num_orange=num_orange,
        players=players_info,
        is_complete=False,
        estimated_duration=float(
            config.regulation_seconds + config.kickoff_countdown_seconds + config.post_match_seconds
        ),
    )
    if on_init is not None:
        on_init(replay)
    ready_emitted = False
    video_time = 0.0
    chunk_frames: list[dict[str, Any]] = []
    chunk_goals: list[GoalMarker] = []
    flush_size = max(1, int(chunk_size))

    def _flush_chunk(force: bool = False) -> None:
        if on_chunk is None:
            return
        if not force and len(chunk_frames) < flush_size and not chunk_goals:
            return
        if not chunk_frames and not chunk_goals:
            return
        on_chunk(list(chunk_frames), list(chunk_goals), float(replay.estimated_duration))
        chunk_frames.clear()
        chunk_goals.clear()

    score_blue = 0
    score_orange = 0
    reg_ticks_left = regulation_ticks_total
    is_overtime = False
    ot_ticks_elapsed = 0
    zero_sec_ticks = 0

    zero_ctrl = np.zeros(8, dtype=np.float32)
    zero_all_list = [[0.0] * 8 for _ in range(num_players)]

    # Match state machine: "countdown" -> "live" -> "celebration" -> "countdown" ... -> "ended"
    phase = "countdown" if countdown_ticks > 0 else "live"
    phase_ticks = 0
    kickoff_ball_live = False
    ticks_since_go = 0
    celebration_goal_pos = [0.0, 0.0, 200.0]
    celebration_scorer_text = ""
    celebration_scorer_name = ""
    celebration_speed_kph = 0.0
    celebration_team = 0

    active_ctrl = [zero_ctrl.copy() for _ in range(num_players)]
    pending_ctrl: list[np.ndarray | None] = [None] * num_players
    apply_at_tick = [-1] * num_players
    touched_accum = [False] * num_players

    # Live per-player match statistics (goals, assists, saves, shots)
    player_stats: list[dict[str, int]] = [
        {"goals": 0, "assists": 0, "saves": 0, "shots": 0} for _ in range(num_players)
    ]
    touch_history: list[tuple[float, int, int]] = []  # (sim_t, player_idx, team)
    last_shot_time = [-10.0] * num_players
    last_save_time = [-10.0] * num_players
    shot_threat_team: int = -1   # defending team currently facing an on-target shot (-1 = none)
    shot_threat_time: float = -10.0

    sim_tick_counter = 0
    last_progress_wall = t_wall_start

    def _current_clock_display() -> float:
        if is_overtime:
            return ot_ticks_elapsed / float(TICKS_PER_SECOND)
        return reg_ticks_left / float(TICKS_PER_SECOND)

    def _record_frame(
        cur_state: dict[str, Any],
        *,
        hud: str = "",
        ball_hidden: bool = False,
        goal_cel: dict[str, Any] | None = None,
    ) -> None:
        nonlocal video_time, ready_emitted
        frame = _state_to_vis_frame(
            cur_state,
            pad_map,
            video_time=video_time,
            score_blue=score_blue,
            score_orange=score_orange,
            time_left=_current_clock_display(),
            is_overtime=is_overtime,
            hud=hud,
            ball_hidden=ball_hidden,
            goal_celebration=goal_cel,
            touched_flags=list(touched_accum),
            player_stats=[dict(s) for s in player_stats],
        )
        replay.append_frame(frame)
        if on_chunk is not None:
            chunk_frames.append(frame)
        video_time += dt_frame
        for k in range(num_players):
            touched_accum[k] = False
        if (not ready_emitted) and on_ready is not None and video_time >= max(0.2, float(buffer_ahead_seconds)):
            _flush_chunk(force=True)
            ready_emitted = True
            on_ready(replay)
        else:
            _flush_chunk(force=False)

    def _reset_for_next_kickoff() -> None:
        nonlocal phase, phase_ticks, kickoff_ball_live, ticks_since_go
        sim.reset_kickoff()
        for p in policies:
            p.reset()
        for i in range(num_players):
            active_ctrl[i] = zero_ctrl.copy()
            pending_ctrl[i] = None
            apply_at_tick[i] = -1
            touched_accum[i] = False
        sim.set_controls(zero_all_list)
        touch_history.clear()
        nonlocal shot_threat_team, shot_threat_time
        shot_threat_team = -1
        shot_threat_time = -10.0
        phase = "countdown" if countdown_ticks > 0 else "live"
        phase_ticks = 0
        kickoff_ball_live = False
        ticks_since_go = 0

    # Record initial kickoff frame at t=0
    init_hud = "OVERTIME — KICKOFF" if is_overtime else "KICKOFF — 3"
    _record_frame(state, hud=init_hud if countdown_ticks > 0 else "")

    def _report_progress(status: str, force: bool = False) -> None:
        nonlocal last_progress_wall
        if progress_cb is None:
            return
        now = time.perf_counter()
        if not force and (now - last_progress_wall) < 0.12:
            return
        last_progress_wall = now
        if is_overtime:
            frac = 0.96 + 0.03 * min(1.0, ot_ticks_elapsed / float(max_ot_ticks))
        else:
            frac = min(0.95, (regulation_ticks_total - reg_ticks_left) / float(regulation_ticks_total))
        progress_cb(
            MatchProgress(
                fraction=frac,
                clock_seconds_left=_current_clock_display(),
                is_overtime=is_overtime,
                score_blue=score_blue,
                score_orange=score_orange,
                status=status,
                frames_recorded=replay.frame_count(),
                sim_elapsed_seconds=now - t_wall_start,
            )
        )

    match_over = False
    match_winner_banner = ""

    while not match_over:
        if cancel_check is not None and cancel_check():
            raise InterruptedError("Match simulation cancelled")

        if phase == "countdown":
            # Hold cars stationary at kickoff spawn while countdown runs
            sim.set_controls(zero_all_list)
            sim.step_ticks(1)
            phase_ticks += 1
            sim_tick_counter += 1

            rem = max(0.0, (countdown_ticks - phase_ticks) / float(TICKS_PER_SECOND))
            if countdown_ticks > 0:
                stage = int(math.ceil(3.0 * rem / max(config.kickoff_countdown_seconds, 1e-3)))
                hud_msg = f"OVERTIME — {stage}" if (is_overtime and stage >= 1) else (f"KICKOFF — {stage}" if stage >= 1 else "GO!")
            else:
                hud_msg = ""

            if sim_tick_counter % ticks_per_frame == 0:
                _record_frame(sim.get_state(), hud=hud_msg)

            if phase_ticks >= countdown_ticks:
                phase = "live"
                phase_ticks = 0
                ticks_since_go = 0
                kickoff_ball_live = False
            continue

        if phase == "celebration":
            # Cars fly through the goal explosion while ball is hidden
            sim.set_controls(zero_all_list)
            sim.step_ticks(1)
            phase_ticks += 1
            sim_tick_counter += 1

            rem = max(0.0, (celebration_ticks - phase_ticks) / float(TICKS_PER_SECOND))
            if sim_tick_counter % ticks_per_frame == 0:
                _record_frame(
                    sim.get_state(),
                    hud=celebration_scorer_text,
                    ball_hidden=True,
                    goal_cel={
                        "pos": celebration_goal_pos,
                        "time_left": round(rem, 3),
                        "scorer": celebration_scorer_name,
                        "speed_kph": celebration_speed_kph,
                        "team": celebration_team,
                    },
                )

            if phase_ticks >= celebration_ticks:
                if is_overtime:
                    match_over = True
                    match_winner_banner = (
                        f"BLUE WINS IN OT! ({score_blue} - {score_orange})"
                        if score_blue > score_orange
                        else f"ORANGE WINS IN OT! ({score_blue} - {score_orange})"
                    )
                elif reg_ticks_left == 0:
                    # 0:00 buzzer-beater goal: go to OT if tied, otherwise end match immediately
                    if score_blue == score_orange and config.overtime_enabled:
                        is_overtime = True
                        ot_ticks_elapsed = 0
                        _reset_for_next_kickoff()
                        _report_progress(f"OVERTIME! Tied {score_blue} : {score_orange}", force=True)
                    else:
                        match_over = True
                        if score_blue > score_orange:
                            match_winner_banner = f"BLUE WINS! ({score_blue} - {score_orange})"
                        elif score_orange > score_blue:
                            match_winner_banner = f"ORANGE WINS! ({score_blue} - {score_orange})"
                        else:
                            match_winner_banner = f"DRAW ({score_blue} - {score_orange})"
                else:
                    _reset_for_next_kickoff()
                    _report_progress(f"Kickoff — Blue {score_blue} : {score_orange} Orange", force=True)
            continue

        # ---- LIVE PLAY TICK (120 Hz) ----
        due_indices = [i for i in range(num_players) if (ticks_since_go % cadences[i][0]) == 0]
        if due_indices:
            need_state_for_bot = any(etx_info[i] is None for i in due_indices)
            state = sim.get_state() if need_state_for_bot else None
            # Always fill Rust obs/action_mask (takes ~20 us; scripted bots rely on obs_action_mask)
            sim.fill_all_obs(
                obs_entities.data_ptr(),
                obs_entity_mask.data_ptr(),
                obs_action_mask.data_ptr(),
            )
            # Group EntityTx slots sharing the same checkpoint + temperature into one batched pass
            etx_groups: dict[tuple[int, float], tuple[EntityTxPolicy, float, list[int]]] = {}
            other_due: list[int] = []
            for i in due_indices:
                info = etx_info[i]
                if info is not None:
                    etx_pol, temp_v = info
                    gkey = (id(etx_pol), temp_v)
                    grp = etx_groups.get(gkey)
                    if grp is None:
                        etx_groups[gkey] = (etx_pol, temp_v, [i])
                    else:
                        grp[2].append(i)
                else:
                    other_due.append(i)

            computed_ctrls: dict[int, np.ndarray] = {}
            for etx_pol, temp_v, idxs in etx_groups.values():
                ctrls_list = _batch_entity_tx_controls(
                    etx_pol, temp_v, idxs, obs_entities, obs_entity_mask, obs_action_mask
                )
                for idx_p, ctrl_vec in zip(idxs, ctrls_list):
                    computed_ctrls[idx_p] = ctrl_vec
            for i in other_due:
                assert state is not None
                computed_ctrls[i] = policy_act_controls(
                    policies[i],
                    state,
                    i,
                    obs_entities[i],
                    obs_entity_mask[i],
                    obs_action_mask[i],
                )

            for i in due_indices:
                ctrl = computed_ctrls[i]
                delay = cadences[i][1]
                if delay == 0:
                    active_ctrl[i] = ctrl
                    sim.set_car_controls(i, ctrl.tolist())
                else:
                    pending_ctrl[i] = ctrl
                    apply_at_tick[i] = ticks_since_go + delay

        for i in range(num_players):
            if pending_ctrl[i] is not None and ticks_since_go >= apply_at_tick[i]:
                c = pending_ctrl[i]
                assert c is not None
                active_ctrl[i] = c
                pending_ctrl[i] = None
                apply_at_tick[i] = -1
                sim.set_car_controls(i, c.tolist())

        sim.step_ticks(1)
        ticks_since_go += 1
        sim_tick_counter += 1

        # Track touches & detect when kickoff ball becomes live
        step_state: dict[str, Any] | None = None
        need_state_now = (
            (sim_tick_counter % ticks_per_frame == 0)
            or (not kickoff_ball_live)
            or (sim.ball_scored_team() >= 0)
            or (not is_overtime and reg_ticks_left <= 1)
        )
        if need_state_now:
            step_state = sim.get_state()
            sim_now_s = sim_tick_counter / float(TICKS_PER_SECOND)
            bpos_now = step_state["ball"]["pos"]
            bvel_now = step_state["ball"]["vel"]
            for i, c in enumerate(step_state["cars"]):
                if c.get("ball_touched"):
                    touched_accum[i] = True
                    p_team = players_info[i].team
                    if (not touch_history) or touch_history[-1][1] != i or (sim_now_s - touch_history[-1][0]) > 0.15:
                        touch_history.append((sim_now_s, i, p_team))
                        if len(touch_history) > 12:
                            del touch_history[:-12]
                    # Check Save: defender intercepts active opponent shot threat near their own goal
                    own_sign = -1.0 if p_team == 0 else 1.0
                    if (
                        shot_threat_team == p_team
                        and (sim_now_s - shot_threat_time) <= 2.6
                        and float(bpos_now[1]) * own_sign >= 1800.0
                        and not _ball_on_target_for_team(bpos_now, bvel_now, p_team, max_time=2.5, min_speed=250.0)
                    ):
                        if (sim_now_s - last_save_time[i]) >= 2.0:
                            player_stats[i]["saves"] += 1
                            last_save_time[i] = sim_now_s
                        shot_threat_team = -1
                    # Check Shot: attacker hits ball on target into opponent goal
                    opp_team = 1 - p_team
                    if _ball_on_target_for_team(bpos_now, bvel_now, opp_team):
                        if (sim_now_s - last_shot_time[i]) >= 2.2:
                            player_stats[i]["shots"] += 1
                            last_shot_time[i] = sim_now_s
                        shot_threat_team = opp_team
                        shot_threat_time = sim_now_s
                    elif shot_threat_team == opp_team:
                        shot_threat_team = -1
            if shot_threat_team >= 0 and (sim_now_s - shot_threat_time) > 3.2:
                shot_threat_team = -1
            if not kickoff_ball_live:
                bx, by, _ = bpos_now
                bvx, bvy, _ = bvel_now
                if any(touched_accum) or abs(bx) > 5.0 or abs(by) > 5.0 or (bvx * bvx + bvy * bvy) > 25.0:
                    kickoff_ball_live = True

        # Advance regulation or overtime clock only once kickoff ball is live
        if kickoff_ball_live:
            if is_overtime:
                ot_ticks_elapsed += 1
            elif reg_ticks_left > 0:
                reg_ticks_left -= 1

        # Check goal scored
        scored_team = sim.ball_scored_team()
        if scored_team >= 0:
            if step_state is None:
                step_state = sim.get_state()
            if scored_team == 0:
                score_blue += 1
            else:
                score_orange += 1

            # Determine credited scorer & assist from touch history / last_touch_player
            sim_now_s = sim_tick_counter / float(TICKS_PER_SECOND)
            scorer_idx: int | None = None
            last_p = step_state.get("last_touch_player")
            if last_p is not None and 0 <= int(last_p) < num_players and players_info[int(last_p)].team == scored_team:
                scorer_idx = int(last_p)
            else:
                for _ts, pidx, pteam in reversed(touch_history):
                    if pteam == scored_team:
                        scorer_idx = pidx
                        break

            if scorer_idx is not None:
                scorer_name = players_info[scorer_idx].display_name
                player_stats[scorer_idx]["goals"] += 1
                # Ensure every credited goal also counts as a shot if it hadn't triggered a shot recently
                if (sim_now_s - last_shot_time[scorer_idx]) >= 3.5:
                    player_stats[scorer_idx]["shots"] += 1
                    last_shot_time[scorer_idx] = sim_now_s
                # Credit assist to the most recent different teammate who touched the ball within 6.0s
                for ts, pidx, pteam in reversed(touch_history):
                    if (sim_now_s - ts) > 6.0:
                        break
                    if pteam == scored_team and pidx != scorer_idx:
                        player_stats[pidx]["assists"] += 1
                        break
            else:
                scorer_name = "Blue Team" if scored_team == 0 else "Orange Team"

            bpos = step_state["ball"]["pos"]
            bvel = step_state["ball"]["vel"]
            goal_speed_kph = round(math.hypot(float(bvel[0]), float(bvel[1]), float(bvel[2])) * 0.036, 1)

            clock_str = f"OT +{_format_clock(_current_clock_display())}" if is_overtime else _format_clock(_current_clock_display())
            goal_marker = GoalMarker(
                video_time=round(video_time, 3),
                scorer_team=int(scored_team),
                scorer_name=scorer_name,
                score_blue=score_blue,
                score_orange=score_orange,
                clock_text=clock_str,
                is_overtime=is_overtime,
                ball_speed_kph=goal_speed_kph,
            )
            replay.append_goal(goal_marker)
            if on_chunk is not None:
                chunk_goals.append(goal_marker)
            # Extend estimated duration smoothly to include goal celebration + next kickoff countdown
            replay.estimated_duration += float(config.goal_celebration_seconds + config.kickoff_countdown_seconds)

            # Emit the exact goal-crossing frame so BeautifulVis's event detector triggers the goal explosion!
            celebration_goal_pos = [round(float(bpos[0]), 2), round(float(bpos[1]), 2), round(float(bpos[2]), 2)]
            celebration_scorer_name = scorer_name
            celebration_speed_kph = goal_speed_kph
            celebration_team = int(scored_team)
            celebration_scorer_text = f"{'BLUE' if scored_team == 0 else 'ORANGE'} SCORED — {scorer_name}"
            shot_threat_team = -1
            _record_frame(
                step_state,
                hud=celebration_scorer_text,
                goal_cel={
                    "pos": celebration_goal_pos,
                    "time_left": round(float(config.goal_celebration_seconds), 3),
                    "scorer": celebration_scorer_name,
                    "speed_kph": celebration_speed_kph,
                    "team": celebration_team,
                },
            )

            # Blast cars radially away from goal explosion and enter celebration phase
            sim.apply_goal_explosion(float(bpos[0]), float(bpos[1]), float(bpos[2]))
            phase = "celebration"
            phase_ticks = 0
            _report_progress(
                f"GOAL! Blue {score_blue} : {score_orange} Orange ({clock_str})",
                force=True,
            )
            continue

        # Record regular live frame at replay_fps
        if sim_tick_counter % ticks_per_frame == 0:
            assert step_state is not None
            live_hud = ""
            if not kickoff_ball_live and ticks_since_go < 75:
                live_hud = "GO!"
            elif not is_overtime and reg_ticks_left == 0:
                live_hud = "0:00 — KEEP IT UP!"
            _record_frame(step_state, hud=live_hud)

        # Check end of regulation (0:00 + ball touches ground) or max OT safety cap
        if not is_overtime and reg_ticks_left == 0:
            zero_sec_ticks += 1
            assert step_state is not None
            bz = float(step_state["ball"]["pos"][2])
            bvz = float(step_state["ball"]["vel"][2])
            ball_grounded = (bz <= ZERO_SEC_GROUND_Z and abs(bvz) < 60.0) or (zero_sec_ticks >= zero_sec_max_ticks)
            if ball_grounded:
                if score_blue == score_orange and config.overtime_enabled:
                    is_overtime = True
                    ot_ticks_elapsed = 0
                    _reset_for_next_kickoff()
                    _report_progress(f"OVERTIME! Tied {score_blue} : {score_orange}", force=True)
                else:
                    match_over = True
                    if score_blue > score_orange:
                        match_winner_banner = f"BLUE WINS! ({score_blue} - {score_orange})"
                    elif score_orange > score_blue:
                        match_winner_banner = f"ORANGE WINS! ({score_blue} - {score_orange})"
                    else:
                        match_winner_banner = f"DRAW ({score_blue} - {score_orange})"
        elif is_overtime and ot_ticks_elapsed >= max_ot_ticks:
            match_over = True
            match_winner_banner = f"OVERTIME DRAW ({score_blue} - {score_orange})"

        if sim_tick_counter % 240 == 0:
            cstr = f"OT +{_format_clock(_current_clock_display())}" if is_overtime else _format_clock(_current_clock_display())
            _report_progress(f"Simulating {num_blue}v{num_orange} — {cstr} | Blue {score_blue} : {score_orange} Orange")

    # Record brief post-match outro frames so the final result banner is clearly visible
    if post_match_ticks > 0:
        for _ in range(post_match_ticks):
            sim.set_controls(zero_all_list)
            sim.step_ticks(1)
            sim_tick_counter += 1
            if sim_tick_counter % ticks_per_frame == 0:
                _record_frame(sim.get_state(), hud=match_winner_banner)

    _flush_chunk(force=True)
    elapsed = time.perf_counter() - t_wall_start
    replay.mark_complete(
        final_score_blue=score_blue,
        final_score_orange=score_orange,
        went_overtime=is_overtime,
        sim_elapsed_seconds=elapsed,
    )
    if (not ready_emitted) and on_ready is not None:
        ready_emitted = True
        on_ready(replay)

    if progress_cb is not None:
        progress_cb(
            MatchProgress(
                fraction=1.0,
                clock_seconds_left=_current_clock_display(),
                is_overtime=is_overtime,
                score_blue=score_blue,
                score_orange=score_orange,
                status=f"Complete — {match_winner_banner}",
                frames_recorded=replay.frame_count(),
                sim_elapsed_seconds=elapsed,
            )
        )

    return replay
