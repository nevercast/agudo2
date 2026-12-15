"""Lightweight RocketSim behavioral telemetry for Gauntlet & H2H evaluation.

Tracks side-by-side Agudo vs. Opponent behavioral diagnostics strictly from
`sim_core`'s existing `get_arena_state(0)` dictionary (zero training overhead,
zero Rust changes):
  - Air Mechanics: air_time_pct, high_air_pct, aerial_touch_pct
  - Boost Economy: mean_boost, zero_boost_pct, boost_burned_per_min
  - Demos: demos_for_per_game, demos_against_per_game, goals_conceded_within_5s_of_demo
  - Shooting / Flicks: mean_shot_speed_kph, p90_shot_speed_kph, shots_on_target_per_game
  - Goal-Line Urgency: slow_roller_goals_conceded
  - Kickoffs: ko_first_touch_pct, ko_time_to_ball_s
  - Teamplay (2v2/3v3): supersonic_pct, double_commit_pct
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

UU_PER_SEC_TO_KPH = 0.036  # 1 uu = 1 cm -> 1 uu/s = 0.01 m/s = 0.036 kph
GRAVITY_Z = -650.0  # Rocket League standard gravity (uu/s^2)
GOAL_Y = 5120.0
GOAL_HALF_WIDTH = 893.0
GOAL_HEIGHT = 642.775
SUPERSONIC_SPEED = 2200.0


def _hypot3(v: Sequence[float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _dist3(a: Sequence[float], b: Sequence[float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


class BehavioralTracker:
    """Per-match physics-level behavioral telemetry tracker for Blue (0) vs Orange (1)."""

    def __init__(self, team_size: int = 1) -> None:
        self.team_size = max(1, int(team_size))
        self.elapsed_s = 0.0
        self.time_since_ko = 0.0
        self._ko_active = True
        self._prev_state: dict[str, Any] | None = None
        self._prev_goal_snapshot: tuple[
            tuple[float, float, float],
            tuple[float, float, float],
            list[tuple[int, bool, tuple[float, float, float]]],
        ] | None = None
        self._prev_ball_vel: tuple[float, float, float] | None = None
        self._prev_car_boost: list[float] | None = None
        self._prev_car_demoed: list[bool] | None = None
        self._last_touch_time: list[float] = [-999.0, -999.0]
        self._last_demo_against_time: list[float] = [-999.0, -999.0]

        # Per-team accumulators (index 0 = Blue, index 1 = Orange)
        self.frames = 0
        self.alive_car_frames = [0, 0]
        self.air_frames = [0, 0]
        self.high_air_frames = [0, 0]
        self.supersonic_frames = [0, 0]
        self.double_commit_frames = [0, 0]
        self.boost_sum = [0.0, 0.0]
        self.zero_boost_frames = [0, 0]
        self.boost_burned = [0.0, 0.0]

        self.touches = [0, 0]
        self.aerial_touches = [0, 0]
        self.demos_for = [0, 0]
        self.demos_against = [0, 0]
        self.goals_conceded_within_5s_of_demo = [0, 0]
        self.slow_roller_goals_conceded = [0, 0]

        self.shot_speeds_kph: list[list[float]] = [[], []]
        self.shots_on_target = [0, 0]

        self.ko_total = 0
        self.ko_first_touches = [0, 0]
        self.ko_times_to_ball_s: list[list[float]] = [[], []]

    def reset_kickoff(self) -> None:
        """Call immediately after a goal / arena reset."""
        self.time_since_ko = 0.0
        self._ko_active = True
        self._prev_ball_vel = None
        self._prev_car_boost = None
        self._prev_car_demoed = None
        self._last_demo_against_time = [-999.0, -999.0]

    def observe(self, state: dict[str, Any], dt: float) -> None:
        """Record one arena state snapshot taken `dt` seconds after the previous observation."""
        dt_f = max(float(dt), 1e-6)
        self.elapsed_s += dt_f
        self.time_since_ko += dt_f
        self.frames += 1

        ball = state["ball"]
        b_pos = ball["pos"]
        b_vel = ball["vel"]
        b_speed = _hypot3(b_vel)
        cars = state["cars"]

        near_ball_count = [0, 0]
        closest_car_team = -1
        closest_car_dist = 1e9

        cur_boosts: list[float] = []
        cur_demoed: list[bool] = []

        for idx, car in enumerate(cars):
            team = 0 if int(car["team"]) == 0 else 1
            demoed = bool(car.get("is_demoed", False))
            boost = float(car.get("boost", 0.0))
            cur_boosts.append(boost)
            cur_demoed.append(demoed)

            # Demo transition detection
            if self._prev_car_demoed is not None and idx < len(self._prev_car_demoed):
                if (not self._prev_car_demoed[idx]) and demoed:
                    opp = 1 - team
                    self.demos_against[team] += 1
                    self.demos_for[opp] += 1
                    self._last_demo_against_time[team] = self.elapsed_s

            if demoed:
                continue

            self.alive_car_frames[team] += 1
            c_pos = car["pos"]
            c_vel = car["vel"]
            on_ground = bool(car.get("is_on_ground", True))

            if (not on_ground) and c_pos[2] > 150.0:
                self.air_frames[team] += 1
                if c_pos[2] > 380.0:
                    self.high_air_frames[team] += 1

            if _hypot3(c_vel) >= SUPERSONIC_SPEED:
                self.supersonic_frames[team] += 1

            self.boost_sum[team] += boost
            if boost < 5.0:
                self.zero_boost_frames[team] += 1

            if (
                self._prev_car_boost is not None
                and self._prev_car_demoed is not None
                and idx < len(self._prev_car_boost)
                and not self._prev_car_demoed[idx]
            ):
                delta_b = self._prev_car_boost[idx] - boost
                if delta_b > 0.0:
                    self.boost_burned[team] += delta_b

            d_ball = _dist3(c_pos, b_pos)
            if d_ball < 800.0:
                near_ball_count[team] += 1
            if d_ball < closest_car_dist:
                closest_car_dist = d_ball
                closest_car_team = team

        if self.team_size >= 2:
            for t in (0, 1):
                if near_ball_count[t] >= 2:
                    self.double_commit_frames[t] += 1

        # Kickoff first-touch detection (ball leaves center spot)
        if self._ko_active:
            if b_speed > 50.0 or math.hypot(b_pos[0], b_pos[1]) > 40.0:
                self._ko_active = False
                self.ko_total += 1
                if closest_car_team in (0, 1):
                    self.ko_first_touches[closest_car_team] += 1
                    self.ko_times_to_ball_s[closest_car_team].append(self.time_since_ko)
            elif self.time_since_ko > 10.0:
                self._ko_active = False

        # Ball touch & shot/flick detection (velocity impulse with nearby car)
        if self._prev_ball_vel is not None and closest_car_team in (0, 1) and closest_car_dist <= 280.0:
            dvx = b_vel[0] - self._prev_ball_vel[0]
            dvy = b_vel[1] - self._prev_ball_vel[1]
            dvz_net = (b_vel[2] - self._prev_ball_vel[2]) - (GRAVITY_Z * dt_f)
            dv_xy = math.hypot(dvx, dvy)
            if (dv_xy > 120.0 or abs(dvz_net) > 160.0) and (
                self.elapsed_s - self._last_touch_time[closest_car_team] >= 0.25
            ):
                self._last_touch_time[closest_car_team] = self.elapsed_s
                self.touches[closest_car_team] += 1
                if b_pos[2] > 300.0:
                    self.aerial_touches[closest_car_team] += 1

                # Shot / flick toward opponent net
                target_y = GOAL_Y if closest_car_team == 0 else -GOAL_Y
                v_toward = b_vel[1] if closest_car_team == 0 else -b_vel[1]
                dist_y = (target_y - b_pos[1]) if closest_car_team == 0 else (b_pos[1] - target_y)
                if v_toward > 400.0 and dist_y > 0.0:
                    t_hit = dist_y / v_toward
                    if 0.0 < t_hit <= 3.5:
                        x_proj = b_pos[0] + b_vel[0] * t_hit
                        if abs(x_proj) <= (GOAL_HALF_WIDTH + 300.0):
                            speed_kph = b_speed * UU_PER_SEC_TO_KPH
                            self.shot_speeds_kph[closest_car_team].append(speed_kph)
                            if abs(x_proj) <= (GOAL_HALF_WIDTH + 30.0) and b_pos[2] <= (GOAL_HEIGHT + 300.0):
                                self.shots_on_target[closest_car_team] += 1

        self._prev_state = state
        self._prev_goal_snapshot = None
        self._prev_ball_vel = (float(b_vel[0]), float(b_vel[1]), float(b_vel[2]))
        self._prev_car_boost = cur_boosts
        self._prev_car_demoed = cur_demoed

    def observe_raw(self, ball_row: Any, cars_rows: Any, dt: float) -> None:
        """Zero-dict variant of `observe()` consuming `RawStateBuffers` slices (`ball[9]`, `cars[P, 32]`)."""
        dt_f = max(float(dt), 1e-6)
        self.elapsed_s += dt_f
        self.time_since_ko += dt_f
        self.frames += 1

        bx, by, bz = float(ball_row[0]), float(ball_row[1]), float(ball_row[2])
        bvx, bvy, bvz = float(ball_row[3]), float(ball_row[4]), float(ball_row[5])
        b_speed = math.sqrt(bvx * bvx + bvy * bvy + bvz * bvz)

        near_ball_count = [0, 0]
        closest_car_team = -1
        closest_car_dist = 1e9

        cur_boosts: list[float] = []
        cur_demoed: list[bool] = []
        goal_cars: list[tuple[int, bool, tuple[float, float, float]]] = []

        n_cars = len(cars_rows)
        for idx in range(n_cars):
            row = cars_rows[idx]
            team = 0 if int(float(row[0])) == 0 else 1
            demoed = float(row[22]) > 0.5
            boost = float(row[19])
            cx, cy, cz = float(row[1]), float(row[2]), float(row[3])
            cur_boosts.append(boost)
            cur_demoed.append(demoed)
            goal_cars.append((team, demoed, (cx, cy, cz)))

            if self._prev_car_demoed is not None and idx < len(self._prev_car_demoed):
                if (not self._prev_car_demoed[idx]) and demoed:
                    opp = 1 - team
                    self.demos_against[team] += 1
                    self.demos_for[opp] += 1
                    self._last_demo_against_time[team] = self.elapsed_s

            if demoed:
                continue

            self.alive_car_frames[team] += 1
            vx, vy, vz = float(row[4]), float(row[5]), float(row[6])
            on_ground = float(row[20]) > 0.5

            if (not on_ground) and cz > 150.0:
                self.air_frames[team] += 1
                if cz > 380.0:
                    self.high_air_frames[team] += 1

            if math.sqrt(vx * vx + vy * vy + vz * vz) >= SUPERSONIC_SPEED:
                self.supersonic_frames[team] += 1

            self.boost_sum[team] += boost
            if boost < 5.0:
                self.zero_boost_frames[team] += 1

            if (
                self._prev_car_boost is not None
                and self._prev_car_demoed is not None
                and idx < len(self._prev_car_boost)
                and not self._prev_car_demoed[idx]
            ):
                delta_b = self._prev_car_boost[idx] - boost
                if delta_b > 0.0:
                    self.boost_burned[team] += delta_b

            dx_b, dy_b, dz_b = cx - bx, cy - by, cz - bz
            d_ball = math.sqrt(dx_b * dx_b + dy_b * dy_b + dz_b * dz_b)
            if d_ball < 800.0:
                near_ball_count[team] += 1
            if d_ball < closest_car_dist:
                closest_car_dist = d_ball
                closest_car_team = team

        if self.team_size >= 2:
            for t in (0, 1):
                if near_ball_count[t] >= 2:
                    self.double_commit_frames[t] += 1

        if self._ko_active:
            if b_speed > 50.0 or math.hypot(bx, by) > 40.0:
                self._ko_active = False
                self.ko_total += 1
                if closest_car_team in (0, 1):
                    self.ko_first_touches[closest_car_team] += 1
                    self.ko_times_to_ball_s[closest_car_team].append(self.time_since_ko)
            elif self.time_since_ko > 10.0:
                self._ko_active = False

        if self._prev_ball_vel is not None and closest_car_team in (0, 1) and closest_car_dist <= 280.0:
            dvx = bvx - self._prev_ball_vel[0]
            dvy = bvy - self._prev_ball_vel[1]
            dvz_net = (bvz - self._prev_ball_vel[2]) - (GRAVITY_Z * dt_f)
            dv_xy = math.hypot(dvx, dvy)
            if (dv_xy > 120.0 or abs(dvz_net) > 160.0) and (
                self.elapsed_s - self._last_touch_time[closest_car_team] >= 0.25
            ):
                self._last_touch_time[closest_car_team] = self.elapsed_s
                self.touches[closest_car_team] += 1
                if bz > 300.0:
                    self.aerial_touches[closest_car_team] += 1

                target_y = GOAL_Y if closest_car_team == 0 else -GOAL_Y
                v_toward = bvy if closest_car_team == 0 else -bvy
                dist_y = (target_y - by) if closest_car_team == 0 else (by - target_y)
                if v_toward > 400.0 and dist_y > 0.0:
                    t_hit = dist_y / v_toward
                    if 0.0 < t_hit <= 3.5:
                        x_proj = bx + bvx * t_hit
                        if abs(x_proj) <= (GOAL_HALF_WIDTH + 300.0):
                            speed_kph = b_speed * UU_PER_SEC_TO_KPH
                            self.shot_speeds_kph[closest_car_team].append(speed_kph)
                            if abs(x_proj) <= (GOAL_HALF_WIDTH + 30.0) and bz <= (GOAL_HEIGHT + 300.0):
                                self.shots_on_target[closest_car_team] += 1

        self._prev_state = None
        self._prev_goal_snapshot = ((bx, by, bz), (bvx, bvy, bvz), goal_cars)
        self._prev_ball_vel = (bvx, bvy, bvz)
        self._prev_car_boost = cur_boosts
        self._prev_car_demoed = cur_demoed

    def on_goal(self, scoring_team: int) -> None:
        """Record goal-related diagnostics (demo-linked goals & slow-rollers) using pre-reset state."""
        scorer = 0 if int(scoring_team) == 0 else 1
        defender = 1 - scorer

        if (self.elapsed_s - self._last_demo_against_time[defender]) <= 5.0:
            self.goals_conceded_within_5s_of_demo[defender] += 1

        if self._prev_state is not None:
            b_pos = self._prev_state["ball"]["pos"]
            b_vel = self._prev_state["ball"]["vel"]
            speed_kph = _hypot3(b_vel) * UU_PER_SEC_TO_KPH
            if speed_kph < 55.0:
                defender_nearby_alive = any(
                    (int(c["team"]) == defender)
                    and (not bool(c.get("is_demoed", False)))
                    and (_dist3(c["pos"], b_pos) <= 2500.0)
                    for c in self._prev_state["cars"]
                )
                if defender_nearby_alive:
                    self.slow_roller_goals_conceded[defender] += 1
        elif self._prev_goal_snapshot is not None:
            b_pos, b_vel, goal_cars = self._prev_goal_snapshot
            speed_kph = _hypot3(b_vel) * UU_PER_SEC_TO_KPH
            if speed_kph < 55.0:
                defender_nearby_alive = any(
                    (c_team == defender)
                    and (not c_demoed)
                    and (_dist3(c_pos, b_pos) <= 2500.0)
                    for c_team, c_demoed, c_pos in goal_cars
                )
                if defender_nearby_alive:
                    self.slow_roller_goals_conceded[defender] += 1

        self.reset_kickoff()

    def export_raw(self) -> dict[str, Any]:
        """Export raw per-team counts/lists for exact multi-game aggregation."""
        return {
            "team_size": self.team_size,
            "elapsed_s": float(self.elapsed_s),
            "frames": int(self.frames),
            "ko_total": int(self.ko_total),
            "blue": self._export_team(0),
            "orange": self._export_team(1),
        }

    def _export_team(self, t: int) -> dict[str, Any]:
        return {
            "alive_car_frames": int(self.alive_car_frames[t]),
            "air_frames": int(self.air_frames[t]),
            "high_air_frames": int(self.high_air_frames[t]),
            "supersonic_frames": int(self.supersonic_frames[t]),
            "double_commit_frames": int(self.double_commit_frames[t]),
            "boost_sum": float(self.boost_sum[t]),
            "zero_boost_frames": int(self.zero_boost_frames[t]),
            "boost_burned": float(self.boost_burned[t]),
            "touches": int(self.touches[t]),
            "aerial_touches": int(self.aerial_touches[t]),
            "demos_for": int(self.demos_for[t]),
            "demos_against": int(self.demos_against[t]),
            "goals_conceded_within_5s_of_demo": int(self.goals_conceded_within_5s_of_demo[t]),
            "slow_roller_goals_conceded": int(self.slow_roller_goals_conceded[t]),
            "shot_speeds_kph": [round(float(x), 2) for x in self.shot_speeds_kph[t]],
            "shots_on_target": int(self.shots_on_target[t]),
            "ko_first_touches": int(self.ko_first_touches[t]),
            "ko_times_to_ball_s": [round(float(x), 3) for x in self.ko_times_to_ball_s[t]],
        }


def _summarize_team_agg(agg: dict[str, Any], games: int, frames: int, elapsed_s: float, ko_total: int, team_size: int) -> dict[str, float]:
    alive = max(1, int(agg["alive_car_frames"]))
    touches = int(agg["touches"])
    n_games = max(1, int(games))
    elapsed_min = max(1e-6, float(elapsed_s) / 60.0)
    shots = agg["shot_speeds_kph"]
    ko_times = agg["ko_times_to_ball_s"]
    return {
        "air_time_pct": round(100.0 * agg["air_frames"] / alive, 2),
        "high_air_pct": round(100.0 * agg["high_air_frames"] / alive, 2),
        "aerial_touch_pct": round(100.0 * agg["aerial_touches"] / max(1, touches), 2) if touches > 0 else 0.0,
        "mean_boost": round(agg["boost_sum"] / alive, 2),
        "zero_boost_pct": round(100.0 * agg["zero_boost_frames"] / alive, 2),
        "boost_burned_per_min": round(agg["boost_burned"] / (elapsed_min * max(1, team_size)), 1),
        "demos_for_per_game": round(agg["demos_for"] / n_games, 3),
        "demos_against_per_game": round(agg["demos_against"] / n_games, 3),
        "goals_conceded_within_5s_of_demo": int(agg["goals_conceded_within_5s_of_demo"]),
        "mean_shot_speed_kph": round(float(np.mean(shots)), 1) if shots else 0.0,
        "p90_shot_speed_kph": round(float(np.percentile(shots, 90)), 1) if shots else 0.0,
        "shots_on_target_per_game": round(agg["shots_on_target"] / n_games, 2),
        "slow_roller_goals_conceded": int(agg["slow_roller_goals_conceded"]),
        "ko_first_touch_pct": round(100.0 * agg["ko_first_touches"] / max(1, ko_total), 1) if ko_total > 0 else 0.0,
        "ko_time_to_ball_s": round(float(np.mean(ko_times)), 3) if ko_times else 0.0,
        "supersonic_pct": round(100.0 * agg["supersonic_frames"] / alive, 2),
        "double_commit_pct": round(100.0 * agg["double_commit_frames"] / max(1, frames), 2) if team_size >= 2 else 0.0,
    }


def aggregate_behavioral_records(
    records: Sequence[dict[str, Any]],
    *,
    side_key: str = "side",
    raw_key: str = "behavioral_raw",
) -> dict[str, Any]:
    """Aggregate per-game raw behavioral dicts into Candidate (`cand`) vs Opponent (`opp`) summaries.

    When `rec[side_key] == 0`, Candidate played Blue (`raw["blue"]`) and Opponent played Orange.
    When `rec[side_key] == 1`, Candidate played Orange (`raw["orange"]`) and Opponent played Blue.
    """
    valid = [r for r in records if isinstance(r.get(raw_key), dict)]
    if not valid:
        return {}

    def _empty() -> dict[str, Any]:
        return {
            "alive_car_frames": 0,
            "air_frames": 0,
            "high_air_frames": 0,
            "supersonic_frames": 0,
            "double_commit_frames": 0,
            "boost_sum": 0.0,
            "zero_boost_frames": 0,
            "boost_burned": 0.0,
            "touches": 0,
            "aerial_touches": 0,
            "demos_for": 0,
            "demos_against": 0,
            "goals_conceded_within_5s_of_demo": 0,
            "slow_roller_goals_conceded": 0,
            "shot_speeds_kph": [],
            "shots_on_target": 0,
            "ko_first_touches": 0,
            "ko_times_to_ball_s": [],
        }

    cand_agg = _empty()
    opp_agg = _empty()
    total_frames = 0
    total_elapsed = 0.0
    total_ko = 0
    team_size = int(valid[0][raw_key].get("team_size", 1))

    for r in valid:
        raw = r[raw_key]
        total_frames += int(raw.get("frames", 0))
        total_elapsed += float(raw.get("elapsed_s", 0.0))
        total_ko += int(raw.get("ko_total", 0))
        side = int(r.get(side_key, 0))
        c_src = raw["blue"] if side == 0 else raw["orange"]
        o_src = raw["orange"] if side == 0 else raw["blue"]
        for dst, src in ((cand_agg, c_src), (opp_agg, o_src)):
            for k, v in src.items():
                if isinstance(v, list):
                    dst[k].extend(v)
                else:
                    dst[k] += v

    n_games = len(valid)
    return {
        "games": n_games,
        "team_size": team_size,
        "cand": _summarize_team_agg(cand_agg, n_games, total_frames, total_elapsed, total_ko, team_size),
        "opp": _summarize_team_agg(opp_agg, n_games, total_frames, total_elapsed, total_ko, team_size),
    }


def format_behavioral_line(beh: dict[str, Any]) -> str:
    """Format a compact one-line Agudo vs Opponent behavioral diagnostic summary."""
    if not beh or "cand" not in beh or "opp" not in beh:
        return ""
    c, o = beh["cand"], beh["opp"]
    base = (
        f"air={c['air_time_pct']:.1f}%/{o['air_time_pct']:.1f}% "
        f"(hi={c['high_air_pct']:.1f}%/{o['high_air_pct']:.1f}% aerT={c['aerial_touch_pct']:.0f}%/{o['aerial_touch_pct']:.0f}%) | "
        f"boost={c['mean_boost']:.1f}/{o['mean_boost']:.1f} (0%={c['zero_boost_pct']:.1f}/{o['zero_boost_pct']:.1f}) | "
        f"demo={c['demos_for_per_game']:.2f}/{c['demos_against_per_game']:.2f} (5sG={c['goals_conceded_within_5s_of_demo']}) | "
        f"shot={c['mean_shot_speed_kph']:.0f}/{o['mean_shot_speed_kph']:.0f}kph (p90={c['p90_shot_speed_kph']:.0f}/{o['p90_shot_speed_kph']:.0f}) | "
        f"slowG={c['slow_roller_goals_conceded']}/{o['slow_roller_goals_conceded']} | "
        f"KO1st={c['ko_first_touch_pct']:.0f}% ({c['ko_time_to_ball_s']:.2f}s/{o['ko_time_to_ball_s']:.2f}s)"
    )
    if int(beh.get("team_size", 1)) >= 2:
        base += f" | ss={c['supersonic_pct']:.1f}%/{o['supersonic_pct']:.1f}% dc={c['double_commit_pct']:.1f}%/{o['double_commit_pct']:.1f}%"
    return base
