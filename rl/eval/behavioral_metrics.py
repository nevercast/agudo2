"""Lightweight RocketSim behavioral telemetry for Gauntlet & H2H evaluation.

Tracks side-by-side Agudo vs. Opponent behavioral diagnostics strictly from
`sim_core`'s existing `get_arena_state(0)` dictionary or `RawStateBuffers` slices
(zero training overhead, zero Rust/C++ changes):
  - Core: goals, shots, shots_on_target_per_game, shooting_pct, saves, assists,
          touches, aerial_touch_pct, mean_shot_speed_kph, p90_shot_speed_kph
  - Ball & Pressure: possession_pct, pressure_def_half_pct, pressure_off_half_pct
  - Demos: demos_for_per_game, demos_against_per_game, goals_conceded_within_5s_of_demo
  - Boost Economy: mean_boost, zero_boost_pct, full_boost_pct, boost_0_25/25_50/50_75/75_100_pct,
                   boost_burned_per_min (BPM), boost_collected, boost_overfill,
                   boost_stolen, big_pads, small_pads, stolen_big_pads, stolen_small_pads,
                   boost_used_supersonic
  - Positioning: def/neut/off_third_pct, def/off_half_pct, behind_ball_pct,
                 in_front_ball_pct, avg_dist_to_ball, avg_dist_to_teammates,
                 double_commit_pct, ko_first_touch_pct, ko_time_to_ball_s,
                 slow_roller_goals_conceded
  - Movement: avg_speed_uu, avg_speed_pct, total_dist_per_game, slow_speed_pct,
              boost_speed_pct, supersonic_pct, ground_pct, air_time_pct, high_air_pct,
              powerslide_per_game, powerslide_time_s_per_game, powerslide_avg_duration_s
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

UU_PER_SEC_TO_KPH = 0.036  # 1 uu = 1 cm -> 1 uu/s = 0.01 m/s = 0.036 kph
GRAVITY_Z = -650.0  # Rocket League standard gravity (uu/s^2)
GOAL_Y = 5120.0
THIRD_Y = 5120.0 / 3.0  # ~1706.7 uu
GOAL_HALF_WIDTH = 893.0
GOAL_HEIGHT = 642.775
MAX_CAR_SPEED = 2300.0
BOOST_SPEED_THRESHOLD = 1400.0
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
        self._prev_car_pos: list[tuple[float, float, float]] | None = None
        self._prev_car_handbrake: list[bool] | None = None
        self._prev_pads_active: list[bool] | None = None
        self._last_touch_time: list[float] = [-999.0, -999.0]
        self._last_touch_team: int = -1
        # Recent touch history per team for assist credit: (player_idx, elapsed_s)
        self._touch_history: list[tuple[int, int, float]] = []
        # Pending opponent shot-on-target for save credit: (shooting_team, expiry_s)
        self._active_shot: tuple[int, float] | None = None
        self._last_demo_against_time: list[float] = [-999.0, -999.0]

        # Per-team accumulators (index 0 = Blue, index 1 = Orange)
        self.frames = 0
        self.alive_car_frames = [0, 0]
        self.ground_frames = [0, 0]
        self.air_frames = [0, 0]
        self.high_air_frames = [0, 0]
        self.slow_speed_frames = [0, 0]
        self.boost_speed_frames = [0, 0]
        self.supersonic_frames = [0, 0]
        self.speed_sum = [0.0, 0.0]
        self.total_distance = [0.0, 0.0]
        self.powerslide_count = [0, 0]
        self.powerslide_duration_s = [0.0, 0.0]
        self.double_commit_frames = [0, 0]

        # Boost economy
        self.boost_sum = [0.0, 0.0]
        self.zero_boost_frames = [0, 0]
        self.full_boost_frames = [0, 0]
        self.boost_0_25_frames = [0, 0]
        self.boost_25_50_frames = [0, 0]
        self.boost_50_75_frames = [0, 0]
        self.boost_75_100_frames = [0, 0]
        self.boost_burned = [0.0, 0.0]
        self.boost_used_supersonic = [0.0, 0.0]
        self.boost_collected = [0.0, 0.0]
        self.boost_overfill = [0.0, 0.0]
        self.boost_stolen = [0.0, 0.0]
        self.big_pads_collected = [0, 0]
        self.small_pads_collected = [0, 0]
        self.stolen_big_pads = [0, 0]
        self.stolen_small_pads = [0, 0]

        # Positioning & Ball possession/pressure
        self.possession_frames = [0, 0]
        self.pressure_def_half_frames = [0, 0]
        self.pressure_off_half_frames = [0, 0]
        self.def_third_frames = [0, 0]
        self.neut_third_frames = [0, 0]
        self.off_third_frames = [0, 0]
        self.def_half_frames = [0, 0]
        self.off_half_frames = [0, 0]
        self.behind_ball_frames = [0, 0]
        self.in_front_ball_frames = [0, 0]
        self.dist_to_ball_sum = [0.0, 0.0]
        self.dist_to_tm_sum = [0.0, 0.0]
        self.dist_to_tm_samples = [0, 0]

        # Core, Demos & Kickoffs
        self.goals_for = [0, 0]
        self.assists = [0, 0]
        self.saves = [0, 0]
        self.touches = [0, 0]
        self.aerial_touches = [0, 0]
        self.demos_for = [0, 0]
        self.demos_against = [0, 0]
        self.goals_conceded_within_5s_of_demo = [0, 0]
        self.slow_roller_goals_conceded = [0, 0]

        self.shot_speeds_kph: list[list[float]] = [[], []]
        self.shots = [0, 0]
        self.shots_on_target = [0, 0]

        self.ko_total = 0
        self.ko_first_touches = [0, 0]
        self.ko_times_to_ball_s: list[list[float]] = [[], []]

    def reset_kickoff(self) -> None:
        """Call immediately after a goal / arena reset so edge deltas never span teleports."""
        self.time_since_ko = 0.0
        self._ko_active = True
        self._prev_ball_vel = None
        self._prev_car_boost = None
        self._prev_car_demoed = None
        self._prev_car_pos = None
        self._prev_car_handbrake = None
        self._prev_pads_active = None
        self._last_touch_team = -1
        self._touch_history.clear()
        self._active_shot = None
        self._last_demo_against_time = [-999.0, -999.0]

    def observe(self, state: dict[str, Any], dt: float) -> None:
        """Record one arena state snapshot from `SimGroup.get_arena_state`."""
        ball = state["ball"]
        b_pos = (float(ball["pos"][0]), float(ball["pos"][1]), float(ball["pos"][2]))
        b_vel = (float(ball["vel"][0]), float(ball["vel"][1]), float(ball["vel"][2]))
        parsed_cars: list[tuple[int, bool, float, tuple[float, float, float], tuple[float, float, float], bool, bool]] = []
        for car in state["cars"]:
            team = 0 if int(car["team"]) == 0 else 1
            demoed = bool(car.get("is_demoed", False))
            boost = float(car.get("boost", 0.0))
            cp = (float(car["pos"][0]), float(car["pos"][1]), float(car["pos"][2]))
            cv = (float(car["vel"][0]), float(car["vel"][1]), float(car["vel"][2]))
            on_g = bool(car.get("is_on_ground", True))
            lc = car.get("last_controls")
            hb = bool(float(lc[7]) > 0.5) if (lc is not None and len(lc) > 7) else False
            parsed_cars.append((team, demoed, boost, cp, cv, on_g, hb))

        raw_pads = state.get("boost_pads")
        parsed_pads: list[tuple[tuple[float, float, float], bool, bool]] | None = None
        if raw_pads:
            parsed_pads = [
                (
                    (float(p["pos"][0]), float(p["pos"][1]), float(p["pos"][2])),
                    bool(p.get("is_big", float(p["pos"][2]) > 72.0)),
                    bool(p.get("is_active", True)),
                )
                for p in raw_pads
            ]

        self._observe_parsed(
            b_pos=b_pos,
            b_vel=b_vel,
            parsed_cars=parsed_cars,
            dt=dt,
            parsed_pads=parsed_pads,
            raw_state=state,
        )

    def observe_raw(
        self,
        ball_row: Any,
        cars_rows: Any,
        dt: float,
        *,
        pad_locs: Any = None,
        pad_active_rows: Any = None,
    ) -> None:
        """Zero-dict variant of `observe()` consuming `RawStateBuffers` slices (`ball[9]`, `cars[P, 32]`)."""
        b_pos = (float(ball_row[0]), float(ball_row[1]), float(ball_row[2]))
        b_vel = (float(ball_row[3]), float(ball_row[4]), float(ball_row[5]))
        parsed_cars: list[tuple[int, bool, float, tuple[float, float, float], tuple[float, float, float], bool, bool]] = []
        for idx in range(len(cars_rows)):
            row = cars_rows[idx]
            team = 0 if int(float(row[0])) == 0 else 1
            demoed = float(row[22]) > 0.5
            boost = float(row[19])
            cp = (float(row[1]), float(row[2]), float(row[3]))
            cv = (float(row[4]), float(row[5]), float(row[6]))
            on_g = float(row[20]) > 0.5
            hb = bool(float(row[31]) > 0.5) if len(row) > 31 else False
            parsed_cars.append((team, demoed, boost, cp, cv, on_g, hb))

        parsed_pads: list[tuple[tuple[float, float, float], bool, bool]] | None = None
        if pad_locs is not None and pad_active_rows is not None:
            parsed_pads = [
                (
                    (float(pad_locs[k][0]), float(pad_locs[k][1]), float(pad_locs[k][2])),
                    bool(float(pad_locs[k][2]) > 72.0),
                    bool(float(pad_active_rows[k][0]) > 0.5),
                )
                for k in range(len(pad_locs))
            ]

        self._observe_parsed(
            b_pos=b_pos,
            b_vel=b_vel,
            parsed_cars=parsed_cars,
            dt=dt,
            parsed_pads=parsed_pads,
            raw_state=None,
        )

    def _observe_parsed(
        self,
        *,
        b_pos: tuple[float, float, float],
        b_vel: tuple[float, float, float],
        parsed_cars: list[
            tuple[int, bool, float, tuple[float, float, float], tuple[float, float, float], bool, bool]
        ],
        dt: float,
        parsed_pads: list[tuple[tuple[float, float, float], bool, bool]] | None,
        raw_state: dict[str, Any] | None,
    ) -> None:
        dt_f = max(float(dt), 1e-6)
        self.elapsed_s += dt_f
        self.time_since_ko += dt_f
        self.frames += 1

        b_speed = _hypot3(b_vel)
        near_ball_count = [0, 0]
        closest_car_idx = -1
        closest_car_team = -1
        closest_car_dist = 1e9

        cur_boosts: list[float] = []
        cur_demoed: list[bool] = []
        cur_pos: list[tuple[float, float, float]] = []
        cur_hb: list[bool] = []
        goal_cars: list[tuple[int, bool, tuple[float, float, float]]] = []
        alive_by_team: list[list[tuple[float, float, float]]] = [[], []]

        for idx, (team, demoed, boost, c_pos, c_vel, on_ground, hb) in enumerate(parsed_cars):
            cur_boosts.append(boost)
            cur_demoed.append(demoed)
            cur_pos.append(c_pos)
            cur_hb.append(hb)
            goal_cars.append((team, demoed, c_pos))

            prev_demoed = (
                self._prev_car_demoed[idx]
                if (self._prev_car_demoed is not None and idx < len(self._prev_car_demoed))
                else False
            )
            if (not prev_demoed) and demoed:
                opp = 1 - team
                self.demos_against[team] += 1
                self.demos_for[opp] += 1
                self._last_demo_against_time[team] = self.elapsed_s

            if demoed:
                continue

            self.alive_car_frames[team] += 1
            alive_by_team[team].append(c_pos)

            # Movement speeds & air/ground zones
            spd = _hypot3(c_vel)
            self.speed_sum[team] += spd
            if spd >= SUPERSONIC_SPEED:
                self.supersonic_frames[team] += 1
            elif spd >= BOOST_SPEED_THRESHOLD:
                self.boost_speed_frames[team] += 1
            else:
                self.slow_speed_frames[team] += 1

            if on_ground:
                self.ground_frames[team] += 1
            elif c_pos[2] > 150.0:
                self.air_frames[team] += 1
                if c_pos[2] > 380.0:
                    self.high_air_frames[team] += 1

            if (
                self._prev_car_pos is not None
                and idx < len(self._prev_car_pos)
                and not prev_demoed
            ):
                self.total_distance[team] += _dist3(c_pos, self._prev_car_pos[idx])

            if hb:
                self.powerslide_duration_s[team] += dt_f
                prev_hb = (
                    self._prev_car_handbrake[idx]
                    if (
                        self._prev_car_handbrake is not None
                        and idx < len(self._prev_car_handbrake)
                        and not prev_demoed
                    )
                    else False
                )
                if self._prev_car_handbrake is not None and not prev_hb:
                    self.powerslide_count[team] += 1

            # Boost amounts & range buckets
            self.boost_sum[team] += boost
            if boost < 5.0:
                self.zero_boost_frames[team] += 1
            if boost >= 99.0:
                self.full_boost_frames[team] += 1
            if boost < 25.0:
                self.boost_0_25_frames[team] += 1
            elif boost < 50.0:
                self.boost_25_50_frames[team] += 1
            elif boost < 75.0:
                self.boost_50_75_frames[team] += 1
            else:
                self.boost_75_100_frames[team] += 1

            if (
                self._prev_car_boost is not None
                and idx < len(self._prev_car_boost)
                and not prev_demoed
            ):
                delta_b = boost - self._prev_car_boost[idx]
                if delta_b < 0.0:
                    burned = -delta_b
                    self.boost_burned[team] += burned
                    if spd >= SUPERSONIC_SPEED:
                        self.boost_used_supersonic[team] += burned
                elif delta_b > 0.0 and parsed_pads is None:
                    # Fallback collection counter when boost_pads aren't provided (synthetic tests)
                    self.boost_collected[team] += delta_b

            # Positioning relative to field & ball (team 0 Blue defends -Y, team 1 Orange defends +Y)
            rel_y = c_pos[1] if team == 0 else -c_pos[1]
            if rel_y < -THIRD_Y:
                self.def_third_frames[team] += 1
            elif rel_y > THIRD_Y:
                self.off_third_frames[team] += 1
            else:
                self.neut_third_frames[team] += 1
            if rel_y < 0.0:
                self.def_half_frames[team] += 1
            else:
                self.off_half_frames[team] += 1

            rel_ball_y = b_pos[1] if team == 0 else -b_pos[1]
            if rel_y <= rel_ball_y:
                self.behind_ball_frames[team] += 1
            else:
                self.in_front_ball_frames[team] += 1

            d_ball = _dist3(c_pos, b_pos)
            self.dist_to_ball_sum[team] += d_ball
            if d_ball < 800.0:
                near_ball_count[team] += 1
            if d_ball < closest_car_dist:
                closest_car_dist = d_ball
                closest_car_team = team
                closest_car_idx = idx

        # Pairwise teammate distance (2v2 / 3v3)
        if self.team_size >= 2:
            for t in (0, 1):
                if near_ball_count[t] >= 2:
                    self.double_commit_frames[t] += 1
                pts = alive_by_team[t]
                for i in range(len(pts)):
                    for j in range(i + 1, len(pts)):
                        self.dist_to_tm_sum[t] += _dist3(pts[i], pts[j])
                        self.dist_to_tm_samples[t] += 1

        # Boost pad pickup attribution (collected, overfill, big/small, stolen on opponent side)
        if parsed_pads is not None:
            cur_pads_active = [p[2] for p in parsed_pads]
            if self._prev_pads_active is not None and len(self._prev_pads_active) == len(parsed_pads):
                for k, (pad_pos, is_big, is_active) in enumerate(parsed_pads):
                    if self._prev_pads_active[k] and not is_active:
                        best_i = -1
                        best_d = 360.0
                        for idx, (team, demoed, _b, c_pos, _v, _og, _hb) in enumerate(parsed_cars):
                            if demoed:
                                continue
                            d_pad = _dist3(c_pos, pad_pos)
                            if d_pad < best_d:
                                best_d = d_pad
                                best_i = idx
                        if best_i >= 0:
                            p_team = parsed_cars[best_i][0]
                            prev_b = (
                                self._prev_car_boost[best_i]
                                if (self._prev_car_boost is not None and best_i < len(self._prev_car_boost))
                                else parsed_cars[best_i][2]
                            )
                            pad_val = 100.0 if is_big else 12.0
                            gained = min(pad_val, max(0.0, 100.0 - prev_b))
                            overfill = max(0.0, (prev_b + pad_val) - 100.0)
                            self.boost_collected[p_team] += gained
                            self.boost_overfill[p_team] += overfill
                            if is_big:
                                self.big_pads_collected[p_team] += 1
                            else:
                                self.small_pads_collected[p_team] += 1
                            # Ballchasing definition: opponent half, excluding middle y==0 pads
                            is_stolen = (
                                pad_pos[1] > 100.0 if p_team == 0 else pad_pos[1] < -100.0
                            )
                            if is_stolen:
                                self.boost_stolen[p_team] += gained
                                if is_big:
                                    self.stolen_big_pads[p_team] += 1
                                else:
                                    self.stolen_small_pads[p_team] += 1
            self._prev_pads_active = cur_pads_active

        # Field pressure (ball side) & active possession
        if b_pos[1] < 0.0:
            self.pressure_def_half_frames[0] += 1
            self.pressure_off_half_frames[1] += 1
        else:
            self.pressure_off_half_frames[0] += 1
            self.pressure_def_half_frames[1] += 1

        if self._last_touch_team in (0, 1):
            self.possession_frames[self._last_touch_team] += 1

        # Kickoff first-touch detection (ball leaves center spot)
        if self._ko_active:
            if b_speed > 50.0 or math.hypot(b_pos[0], b_pos[1]) > 40.0:
                self._ko_active = False
                self.ko_total += 1
                if closest_car_team in (0, 1):
                    self.ko_first_touches[closest_car_team] += 1
                    self.ko_times_to_ball_s[closest_car_team].append(self.time_since_ko)
                    self._last_touch_team = closest_car_team
            elif self.time_since_ko > 10.0:
                self._ko_active = False

        # Ball touch, shot/flick, and save detection
        if self._prev_ball_vel is not None and closest_car_team in (0, 1) and closest_car_dist <= 280.0:
            dvx = b_vel[0] - self._prev_ball_vel[0]
            dvy = b_vel[1] - self._prev_ball_vel[1]
            dvz_net = (b_vel[2] - self._prev_ball_vel[2]) - (GRAVITY_Z * dt_f)
            dv_xy = math.hypot(dvx, dvy)
            if (dv_xy > 120.0 or abs(dvz_net) > 160.0) and (
                self.elapsed_s - self._last_touch_time[closest_car_team] >= 0.25
            ):
                self._last_touch_time[closest_car_team] = self.elapsed_s
                self._last_touch_team = closest_car_team
                self._touch_history.append((closest_car_team, closest_car_idx, self.elapsed_s))
                if len(self._touch_history) > 8:
                    self._touch_history = self._touch_history[-8:]
                self.touches[closest_car_team] += 1
                if b_pos[2] > 300.0:
                    self.aerial_touches[closest_car_team] += 1

                # Credit save if defender intercepts/redirects an active opponent shot on target
                if self._active_shot is not None:
                    shot_team, shot_exp = self._active_shot
                    if closest_car_team != shot_team and self.elapsed_s <= shot_exp:
                        v_to_def_goal = -b_vel[1] if closest_car_team == 0 else b_vel[1]
                        if v_to_def_goal < 150.0:
                            self.saves[closest_car_team] += 1
                            self._active_shot = None
                    elif self.elapsed_s > shot_exp:
                        self._active_shot = None

                # Shot / flick toward opponent net
                target_y = GOAL_Y if closest_car_team == 0 else -GOAL_Y
                v_toward = b_vel[1] if closest_car_team == 0 else -b_vel[1]
                dist_y = (target_y - b_pos[1]) if closest_car_team == 0 else (b_pos[1] - target_y)
                if v_toward > 400.0 and dist_y > 0.0:
                    t_hit = dist_y / v_toward
                    if 0.0 < t_hit <= 3.5:
                        x_proj = b_pos[0] + b_vel[0] * t_hit
                        if abs(x_proj) <= (GOAL_HALF_WIDTH + 300.0):
                            self.shots[closest_car_team] += 1
                            speed_kph = b_speed * UU_PER_SEC_TO_KPH
                            self.shot_speeds_kph[closest_car_team].append(speed_kph)
                            if abs(x_proj) <= (GOAL_HALF_WIDTH + 30.0) and b_pos[2] <= (GOAL_HEIGHT + 300.0):
                                self.shots_on_target[closest_car_team] += 1
                                self._active_shot = (closest_car_team, self.elapsed_s + min(2.5, t_hit + 0.35))

        self._prev_state = raw_state
        self._prev_goal_snapshot = (b_pos, b_vel, goal_cars)
        self._prev_ball_vel = b_vel
        self._prev_car_boost = cur_boosts
        self._prev_car_demoed = cur_demoed
        self._prev_car_pos = cur_pos
        self._prev_car_handbrake = cur_hb

    def on_goal(self, scoring_team: int) -> None:
        """Record goal, assist, demo-linked & slow-roller diagnostics using pre-reset state."""
        scorer = 0 if int(scoring_team) == 0 else 1
        defender = 1 - scorer
        self.goals_for[scorer] += 1

        # Credit assist if two distinct teammates touched cleanly within 5.0s prior to goal
        scorer_touches = [
            (p_idx, t_s)
            for (t_id, p_idx, t_s) in self._touch_history
            if (self.elapsed_s - t_s) <= 5.0 and t_id == scorer
        ]
        # Ensure no opponent touch occurred between assister and final scorer touch
        if len(scorer_touches) >= 2 and scorer_touches[-1][0] != scorer_touches[-2][0]:
            t_assist = scorer_touches[-2][1]
            opp_intervened = any(
                (t_id == defender and t_s > t_assist)
                for (t_id, _p, t_s) in self._touch_history
            )
            if not opp_intervened:
                self.assists[scorer] += 1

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
            "ground_frames": int(self.ground_frames[t]),
            "air_frames": int(self.air_frames[t]),
            "high_air_frames": int(self.high_air_frames[t]),
            "slow_speed_frames": int(self.slow_speed_frames[t]),
            "boost_speed_frames": int(self.boost_speed_frames[t]),
            "supersonic_frames": int(self.supersonic_frames[t]),
            "speed_sum": float(self.speed_sum[t]),
            "total_distance": float(self.total_distance[t]),
            "powerslide_count": int(self.powerslide_count[t]),
            "powerslide_duration_s": float(self.powerslide_duration_s[t]),
            "double_commit_frames": int(self.double_commit_frames[t]),
            "boost_sum": float(self.boost_sum[t]),
            "zero_boost_frames": int(self.zero_boost_frames[t]),
            "full_boost_frames": int(self.full_boost_frames[t]),
            "boost_0_25_frames": int(self.boost_0_25_frames[t]),
            "boost_25_50_frames": int(self.boost_25_50_frames[t]),
            "boost_50_75_frames": int(self.boost_50_75_frames[t]),
            "boost_75_100_frames": int(self.boost_75_100_frames[t]),
            "boost_burned": float(self.boost_burned[t]),
            "boost_used_supersonic": float(self.boost_used_supersonic[t]),
            "boost_collected": float(self.boost_collected[t]),
            "boost_overfill": float(self.boost_overfill[t]),
            "boost_stolen": float(self.boost_stolen[t]),
            "big_pads_collected": int(self.big_pads_collected[t]),
            "small_pads_collected": int(self.small_pads_collected[t]),
            "stolen_big_pads": int(self.stolen_big_pads[t]),
            "stolen_small_pads": int(self.stolen_small_pads[t]),
            "possession_frames": int(self.possession_frames[t]),
            "pressure_def_half_frames": int(self.pressure_def_half_frames[t]),
            "pressure_off_half_frames": int(self.pressure_off_half_frames[t]),
            "def_third_frames": int(self.def_third_frames[t]),
            "neut_third_frames": int(self.neut_third_frames[t]),
            "off_third_frames": int(self.off_third_frames[t]),
            "def_half_frames": int(self.def_half_frames[t]),
            "off_half_frames": int(self.off_half_frames[t]),
            "behind_ball_frames": int(self.behind_ball_frames[t]),
            "in_front_ball_frames": int(self.in_front_ball_frames[t]),
            "dist_to_ball_sum": float(self.dist_to_ball_sum[t]),
            "dist_to_tm_sum": float(self.dist_to_tm_sum[t]),
            "dist_to_tm_samples": int(self.dist_to_tm_samples[t]),
            "goals_for": int(self.goals_for[t]),
            "assists": int(self.assists[t]),
            "saves": int(self.saves[t]),
            "touches": int(self.touches[t]),
            "aerial_touches": int(self.aerial_touches[t]),
            "demos_for": int(self.demos_for[t]),
            "demos_against": int(self.demos_against[t]),
            "goals_conceded_within_5s_of_demo": int(self.goals_conceded_within_5s_of_demo[t]),
            "slow_roller_goals_conceded": int(self.slow_roller_goals_conceded[t]),
            "shot_speeds_kph": [round(float(x), 2) for x in self.shot_speeds_kph[t]],
            "shots": int(self.shots[t]),
            "shots_on_target": int(self.shots_on_target[t]),
            "ko_first_touches": int(self.ko_first_touches[t]),
            "ko_times_to_ball_s": [round(float(x), 3) for x in self.ko_times_to_ball_s[t]],
        }


def _summarize_team_agg(
    agg: dict[str, Any], games: int, frames: int, elapsed_s: float, ko_total: int, team_size: int
) -> dict[str, float]:
    alive = max(1, int(agg["alive_car_frames"]))
    touches = int(agg["touches"])
    n_games = max(1, int(games))
    n_frames = max(1, int(frames))
    elapsed_min = max(1e-6, float(elapsed_s) / 60.0)
    shots = agg["shot_speeds_kph"]
    n_shots = int(agg.get("shots", len(shots)))
    ko_times = agg["ko_times_to_ball_s"]
    ps_cnt = int(agg.get("powerslide_count", 0))
    ps_dur = float(agg.get("powerslide_duration_s", 0.0))
    poss_tot = int(agg.get("possession_total_frames", 0))
    avg_spd = float(agg.get("speed_sum", 0.0)) / alive
    tm_samples = int(agg.get("dist_to_tm_samples", 0))

    return {
        # Existing canonical keys (preserved verbatim)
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
        "double_commit_pct": round(100.0 * agg["double_commit_frames"] / n_frames, 2) if team_size >= 2 else 0.0,
        # Core & Ball Possession/Pressure
        "goals_per_game": round(agg.get("goals_for", 0) / n_games, 2),
        "shots_per_game": round(n_shots / n_games, 2),
        "shooting_pct": round(100.0 * agg.get("goals_for", 0) / n_shots, 1) if n_shots > 0 else 0.0,
        "assists_per_game": round(agg.get("assists", 0) / n_games, 2),
        "saves_per_game": round(agg.get("saves", 0) / n_games, 2),
        "possession_pct": round(100.0 * agg.get("possession_frames", 0) / poss_tot, 2) if poss_tot > 0 else 0.0,
        "pressure_def_half_pct": round(100.0 * agg.get("pressure_def_half_frames", 0) / n_frames, 2),
        "pressure_off_half_pct": round(100.0 * agg.get("pressure_off_half_frames", 0) / n_frames, 2),
        # Boost Economy, Ranges & Steals
        "full_boost_pct": round(100.0 * agg.get("full_boost_frames", 0) / alive, 2),
        "boost_0_25_pct": round(100.0 * agg.get("boost_0_25_frames", 0) / alive, 2),
        "boost_25_50_pct": round(100.0 * agg.get("boost_25_50_frames", 0) / alive, 2),
        "boost_50_75_pct": round(100.0 * agg.get("boost_50_75_frames", 0) / alive, 2),
        "boost_75_100_pct": round(100.0 * agg.get("boost_75_100_frames", 0) / alive, 2),
        "boost_collected_per_game": round(agg.get("boost_collected", 0.0) / n_games, 1),
        "boost_overfill_per_game": round(agg.get("boost_overfill", 0.0) / n_games, 1),
        "boost_stolen_per_game": round(agg.get("boost_stolen", 0.0) / n_games, 1),
        "big_pads_per_game": round(agg.get("big_pads_collected", 0) / n_games, 2),
        "small_pads_per_game": round(agg.get("small_pads_collected", 0) / n_games, 2),
        "stolen_big_pads_per_game": round(agg.get("stolen_big_pads", 0) / n_games, 2),
        "stolen_small_pads_per_game": round(agg.get("stolen_small_pads", 0) / n_games, 2),
        "boost_used_supersonic_per_game": round(agg.get("boost_used_supersonic", 0.0) / n_games, 1),
        # Positioning & Spacing
        "def_third_pct": round(100.0 * agg.get("def_third_frames", 0) / alive, 2),
        "neut_third_pct": round(100.0 * agg.get("neut_third_frames", 0) / alive, 2),
        "off_third_pct": round(100.0 * agg.get("off_third_frames", 0) / alive, 2),
        "def_half_pct": round(100.0 * agg.get("def_half_frames", 0) / alive, 2),
        "off_half_pct": round(100.0 * agg.get("off_half_frames", 0) / alive, 2),
        "behind_ball_pct": round(100.0 * agg.get("behind_ball_frames", 0) / alive, 2),
        "in_front_ball_pct": round(100.0 * agg.get("in_front_ball_frames", 0) / alive, 2),
        "avg_dist_to_ball": round(agg.get("dist_to_ball_sum", 0.0) / alive, 1),
        "avg_dist_to_teammates": round(agg.get("dist_to_tm_sum", 0.0) / tm_samples, 1) if tm_samples > 0 else 0.0,
        # Movement & Powerslide
        "avg_speed_uu": round(avg_spd, 1),
        "avg_speed_pct": round(100.0 * avg_spd / MAX_CAR_SPEED, 2),
        "total_dist_per_game": round(agg.get("total_distance", 0.0) / n_games, 1),
        "slow_speed_pct": round(100.0 * agg.get("slow_speed_frames", 0) / alive, 2),
        "boost_speed_pct": round(100.0 * agg.get("boost_speed_frames", 0) / alive, 2),
        "ground_pct": round(100.0 * agg.get("ground_frames", 0) / alive, 2),
        "powerslide_per_game": round(ps_cnt / n_games, 2),
        "powerslide_time_s_per_game": round(ps_dur / n_games, 2),
        "powerslide_avg_duration_s": round(ps_dur / ps_cnt, 3) if ps_cnt > 0 else 0.0,
    }


def aggregate_behavioral_records(
    records: Sequence[dict[str, Any]],
    *,
    side_key: str = "side",
    raw_key: str = "behavioral_raw",
) -> dict[str, Any]:
    """Aggregate per-game raw behavioral dicts into Candidate (`cand`) vs Opponent (`opp`) summaries."""
    valid = [r for r in records if isinstance(r.get(raw_key), dict)]
    if not valid:
        return {}

    cand_agg: dict[str, Any] = {}
    opp_agg: dict[str, Any] = {}
    total_frames = 0
    total_elapsed = 0.0
    total_ko = 0
    total_poss_frames = 0
    team_size = int(valid[0][raw_key].get("team_size", 1))

    for r in valid:
        raw = r[raw_key]
        total_frames += int(raw.get("frames", 0))
        total_elapsed += float(raw.get("elapsed_s", 0.0))
        total_ko += int(raw.get("ko_total", 0))
        side = int(r.get(side_key, 0))
        c_src = raw["blue"] if side == 0 else raw["orange"]
        o_src = raw["orange"] if side == 0 else raw["blue"]
        total_poss_frames += int(c_src.get("possession_frames", 0)) + int(o_src.get("possession_frames", 0))
        for dst, src in ((cand_agg, c_src), (opp_agg, o_src)):
            for k, v in src.items():
                if isinstance(v, list):
                    dst.setdefault(k, []).extend(v)
                else:
                    dst[k] = dst.get(k, 0) + v

    cand_agg["possession_total_frames"] = total_poss_frames
    opp_agg["possession_total_frames"] = total_poss_frames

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
        f"boost={c['mean_boost']:.1f}/{o['mean_boost']:.1f} (0%={c['zero_boost_pct']:.1f}/{o['zero_boost_pct']:.1f} bpm={c['boost_burned_per_min']:.0f}/{o['boost_burned_per_min']:.0f} ovf={c['boost_overfill_per_game']:.0f}/{o['boost_overfill_per_game']:.0f} stl={c['boost_stolen_per_game']:.0f}/{o['boost_stolen_per_game']:.0f}) | "
        f"demo={c['demos_for_per_game']:.2f}/{o['demos_against_per_game']:.2f} (5sG={c['goals_conceded_within_5s_of_demo']}) | "
        f"shot={c['mean_shot_speed_kph']:.0f}/{o['mean_shot_speed_kph']:.0f}kph (sh%={c['shooting_pct']:.0f}/{o['shooting_pct']:.0f} sv={c['saves_per_game']:.1f}/{o['saves_per_game']:.1f}) | "
        f"poss={c['possession_pct']:.0f}%/{o['possession_pct']:.0f}% bhnd={c['behind_ball_pct']:.0f}%/{o['behind_ball_pct']:.0f}% spd={c['avg_speed_uu']:.0f}/{o['avg_speed_uu']:.0f} ps={c['powerslide_per_game']:.0f}/{o['powerslide_per_game']:.0f} | "
        f"slowG={c['slow_roller_goals_conceded']}/{o['slow_roller_goals_conceded']} | "
        f"KO1st={c['ko_first_touch_pct']:.0f}% ({c['ko_time_to_ball_s']:.2f}s/{o['ko_time_to_ball_s']:.2f}s)"
    )
    if int(beh.get("team_size", 1)) >= 2:
        base += f" | ss={c['supersonic_pct']:.1f}%/{o['supersonic_pct']:.1f}% dc={c['double_commit_pct']:.1f}%/{o['double_commit_pct']:.1f}% tmD={c['avg_dist_to_teammates']:.0f}/{o['avg_dist_to_teammates']:.0f}"
    return base
