from __future__ import annotations

from rl.eval.behavioral_metrics import (
    BehavioralTracker,
    aggregate_behavioral_records,
    format_behavioral_line,
)


def _make_state(
    *,
    ball_pos=(0.0, 0.0, 93.0),
    ball_vel=(0.0, 0.0, 0.0),
    cars=None,
) -> dict:
    if cars is None:
        cars = [
            {"team": 0, "pos": (0.0, -2000.0, 17.0), "vel": (0.0, 0.0, 0.0), "boost": 33.0, "is_on_ground": True, "is_demoed": False},
            {"team": 1, "pos": (0.0, 2000.0, 17.0), "vel": (0.0, 0.0, 0.0), "boost": 33.0, "is_on_ground": True, "is_demoed": False},
        ]
    return {"ball": {"pos": ball_pos, "vel": ball_vel}, "cars": cars}


def test_air_boost_supersonic_and_double_commit() -> None:
    tr = BehavioralTracker(team_size=2)
    dt = 8.0 / 120.0
    # Frame 1: Blue car 0 high aerial (z=450, boost=80, supersonic), Blue car 1 near ball (double commit!)
    st1 = _make_state(
        ball_pos=(0.0, 0.0, 400.0),
        cars=[
            {"team": 0, "pos": (100.0, 0.0, 450.0), "vel": (2250.0, 0.0, 0.0), "boost": 80.0, "is_on_ground": False, "is_demoed": False},
            {"team": 0, "pos": (-100.0, 0.0, 17.0), "vel": (500.0, 0.0, 0.0), "boost": 2.0, "is_on_ground": True, "is_demoed": False},
            {"team": 1, "pos": (0.0, 3000.0, 17.0), "vel": (0.0, 0.0, 0.0), "boost": 50.0, "is_on_ground": True, "is_demoed": False},
            {"team": 1, "pos": (0.0, 3500.0, 17.0), "vel": (0.0, 0.0, 0.0), "boost": 50.0, "is_on_ground": True, "is_demoed": False},
        ],
    )
    # Frame 2: Blue car 0 burns 20 boost (80 -> 60)
    st2 = _make_state(
        ball_pos=(0.0, 0.0, 400.0),
        cars=[
            {"team": 0, "pos": (100.0, 0.0, 200.0), "vel": (2250.0, 0.0, 0.0), "boost": 60.0, "is_on_ground": False, "is_demoed": False},
            {"team": 0, "pos": (-100.0, 0.0, 17.0), "vel": (500.0, 0.0, 0.0), "boost": 2.0, "is_on_ground": True, "is_demoed": False},
            {"team": 1, "pos": (0.0, 3000.0, 17.0), "vel": (0.0, 0.0, 0.0), "boost": 50.0, "is_on_ground": True, "is_demoed": False},
            {"team": 1, "pos": (0.0, 3500.0, 17.0), "vel": (0.0, 0.0, 0.0), "boost": 50.0, "is_on_ground": True, "is_demoed": False},
        ],
    )
    tr.observe(st1, dt)
    tr.observe(st2, dt)
    agg = aggregate_behavioral_records([{"side": 0, "behavioral_raw": tr.export_raw()}])
    c, o = agg["cand"], agg["opp"]

    assert c["air_time_pct"] == 50.0
    assert c["high_air_pct"] == 25.0
    assert c["supersonic_pct"] == 50.0
    assert c["double_commit_pct"] == 100.0
    assert c["zero_boost_pct"] == 50.0
    assert o["air_time_pct"] == 0.0
    assert o["double_commit_pct"] == 0.0
    assert c["boost_burned_per_min"] > 0.0
    assert o["boost_burned_per_min"] == 0.0
    assert "dc=100.0%/0.0%" in format_behavioral_line(agg)


def test_demo_goal_within_5s_and_slow_roller_detection() -> None:
    tr = BehavioralTracker(team_size=1)
    dt = 0.5
    # t=0.5: both alive
    tr.observe(_make_state(), dt)
    # t=1.0: Blue gets demoed by Orange
    tr.observe(
        _make_state(
            ball_pos=(0.0, -4900.0, 93.0),
            ball_vel=(0.0, -800.0, 0.0),  # 28.8 kph (< 55 kph)
            cars=[
                {"team": 0, "pos": (0.0, -4500.0, 17.0), "vel": (0.0, 0.0, 0.0), "boost": 0.0, "is_on_ground": True, "is_demoed": True},
                {"team": 1, "pos": (0.0, -4000.0, 17.0), "vel": (0.0, 0.0, 0.0), "boost": 50.0, "is_on_ground": True, "is_demoed": False},
            ],
        ),
        dt,
    )
    # Orange scores 0.5s after demoing Blue -> demo goal counted, NOT slow roller (defender is demoed!)
    tr.on_goal(scoring_team=1)
    assert tr.demos_against[0] == 1
    assert tr.demos_for[1] == 1
    assert tr.goals_conceded_within_5s_of_demo[0] == 1
    assert tr.slow_roller_goals_conceded[0] == 0

    # Next kickoff: slow roller (40 kph = 1111 uu/s) conceded while Blue defender is ALIVE & within 2500 uu
    tr.observe(
        _make_state(
            ball_pos=(0.0, -5000.0, 93.0),
            ball_vel=(0.0, -1100.0, 0.0),  # 39.6 kph < 55 kph
            cars=[
                {"team": 0, "pos": (200.0, -4200.0, 17.0), "vel": (0.0, 0.0, 0.0), "boost": 30.0, "is_on_ground": True, "is_demoed": False},
                {"team": 1, "pos": (0.0, -3000.0, 17.0), "vel": (0.0, 0.0, 0.0), "boost": 50.0, "is_on_ground": True, "is_demoed": False},
            ],
        ),
        dt,
    )
    tr.on_goal(scoring_team=1)
    assert tr.slow_roller_goals_conceded[0] == 1


def test_kickoff_first_touch_and_aerial_shot_speed_with_side_swap() -> None:
    tr = BehavioralTracker(team_size=1)
    dt = 0.5
    # Kickoff ticks: ball stationary until t=2.0s when Orange touches it first (2.0s speedflip!)
    for _ in range(3):
        tr.observe(_make_state(ball_pos=(0.0, 0.0, 93.0), ball_vel=(0.0, 0.0, 0.0)), dt)
    tr.observe(
        _make_state(
            ball_pos=(0.0, -50.0, 350.0),
            ball_vel=(0.0, -2500.0, 0.0),  # 90 kph shot toward Blue goal (y=-5120)
            cars=[
                {"team": 0, "pos": (0.0, -1500.0, 17.0), "vel": (0.0, 0.0, 0.0), "boost": 33.0, "is_on_ground": True, "is_demoed": False},
                {"team": 1, "pos": (0.0, 80.0, 340.0), "vel": (0.0, -2000.0, 0.0), "boost": 20.0, "is_on_ground": False, "is_demoed": False},
            ],
        ),
        dt,
    )
    raw = tr.export_raw()
    # Aggregate with side=1 -> Candidate is Orange!
    agg = aggregate_behavioral_records([{"side": 1, "behavioral_raw": raw}])
    c, o = agg["cand"], agg["opp"]
    assert c["ko_first_touch_pct"] == 100.0
    assert abs(c["ko_time_to_ball_s"] - 2.0) < 1e-3
    assert c["aerial_touch_pct"] == 100.0
    assert abs(c["mean_shot_speed_kph"] - 90.0) < 0.2
    assert c["shots_on_target_per_game"] == 1.0
    assert o["ko_first_touch_pct"] == 0.0


def test_ballchasing_boost_pads_positioning_movement_powerslide_and_reset() -> None:
    tr = BehavioralTracker(team_size=2)
    dt = 0.25

    def _pads(*, stolen_big_active: bool = True) -> list[dict]:
        # Pad 0: Orange big corner (+3072, +4096, 73), Pad 1: Blue small pad (0, -2816, 70)
        return [
            {"pos": (3072.0, 4096.0, 73.0), "is_big": True, "is_active": stolen_big_active, "cooldown": 0.0},
            {"pos": (0.0, -2816.0, 70.0), "is_big": False, "is_active": True, "cooldown": 0.0},
        ]

    # Step 1: Blue car 0 starts near Orange big corner at boost=50 with handbrake ON, car 1 behind ball
    st1 = _make_state(
        ball_pos=(0.0, 1000.0, 93.0),
        ball_vel=(0.0, 0.0, 0.0),
        cars=[
            {"team": 0, "pos": (3000.0, 4050.0, 17.0), "vel": (0.0, 2250.0, 0.0), "boost": 50.0, "is_on_ground": True, "is_demoed": False, "last_controls": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)},
            {"team": 0, "pos": (0.0, -2000.0, 17.0), "vel": (0.0, 1500.0, 0.0), "boost": 100.0, "is_on_ground": True, "is_demoed": False, "last_controls": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)},
            {"team": 1, "pos": (0.0, 2500.0, 17.0), "vel": (0.0, -500.0, 0.0), "boost": 30.0, "is_on_ground": True, "is_demoed": False, "last_controls": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)},
            {"team": 1, "pos": (500.0, 3500.0, 17.0), "vel": (0.0, -500.0, 0.0), "boost": 80.0, "is_on_ground": True, "is_demoed": False, "last_controls": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)},
        ],
    )
    st1["boost_pads"] = _pads(stolen_big_active=True)

    # Step 2: Blue car 0 steals Orange big corner (+100 from 50 -> gained=50, overfill=50!), hits handbrake, burns 10 supersonic boost
    st2 = _make_state(
        ball_pos=(0.0, 1000.0, 93.0),
        ball_vel=(0.0, 0.0, 0.0),
        cars=[
            {"team": 0, "pos": (3050.0, 4100.0, 17.0), "vel": (0.0, 2250.0, 0.0), "boost": 90.0, "is_on_ground": True, "is_demoed": False, "last_controls": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0)},
            {"team": 0, "pos": (0.0, -1800.0, 17.0), "vel": (0.0, 1500.0, 0.0), "boost": 100.0, "is_on_ground": True, "is_demoed": False, "last_controls": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)},
            {"team": 1, "pos": (0.0, 2500.0, 17.0), "vel": (0.0, -500.0, 0.0), "boost": 30.0, "is_on_ground": True, "is_demoed": False, "last_controls": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)},
            {"team": 1, "pos": (500.0, 3500.0, 17.0), "vel": (0.0, -500.0, 0.0), "boost": 80.0, "is_on_ground": True, "is_demoed": False, "last_controls": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)},
        ],
    )
    st2["boost_pads"] = _pads(stolen_big_active=False)

    tr.observe(st1, dt)
    tr.observe(st2, dt)
    # Trigger goal & reset: verify reset clears handbrake edge / car pos so kickoff spawn doesn't count teleport or bogus powerslide
    tr.on_goal(scoring_team=0)
    st_ko = _make_state(
        ball_pos=(0.0, 0.0, 93.0),
        ball_vel=(0.0, 0.0, 0.0),
        cars=[
            {"team": 0, "pos": (0.0, -4608.0, 17.0), "vel": (0.0, 0.0, 0.0), "boost": 33.0, "is_on_ground": True, "is_demoed": False, "last_controls": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)},
            {"team": 0, "pos": (-256.0, -3840.0, 17.0), "vel": (0.0, 0.0, 0.0), "boost": 33.0, "is_on_ground": True, "is_demoed": False, "last_controls": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)},
            {"team": 1, "pos": (0.0, 4608.0, 17.0), "vel": (0.0, 0.0, 0.0), "boost": 33.0, "is_on_ground": True, "is_demoed": False, "last_controls": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)},
            {"team": 1, "pos": (256.0, 3840.0, 17.0), "vel": (0.0, 0.0, 0.0), "boost": 33.0, "is_on_ground": True, "is_demoed": False, "last_controls": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)},
        ],
    )
    st_ko["boost_pads"] = _pads(stolen_big_active=True)
    tr.observe(st_ko, dt)

    agg = aggregate_behavioral_records([{"side": 0, "behavioral_raw": tr.export_raw()}])
    c = agg["cand"]
    assert c["goals_per_game"] == 1.0
    assert c["big_pads_per_game"] == 1.0
    assert c["stolen_big_pads_per_game"] == 1.0
    assert c["boost_collected_per_game"] == 50.0
    assert c["boost_overfill_per_game"] == 50.0
    assert c["boost_stolen_per_game"] == 50.0
    # Only the genuine step-2 rising edge counts (not step-3 reset frame with handbrake=1.0)
    assert c["powerslide_per_game"] == 1.0
    assert c["avg_dist_to_teammates"] > 1000.0
    assert abs(c["boost_0_25_pct"] + c["boost_25_50_pct"] + c["boost_50_75_pct"] + c["boost_75_100_pct"] - 100.0) < 0.1
    assert "ovf=50" in format_behavioral_line(agg)
