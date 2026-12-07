"""Unit and end-to-end tests for the Agudo2 RocketSim v3 + BeautifulVis Match Player."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from player.bot_registry import discover_bots, instantiate_bot
from player.match_engine import MatchConfig, simulate_match
from player.replay import MatchReplay
from player.replay_driver import ReplayDriver
from sim_core import ENTITY_COUNT, ENTITY_DIM, MatchSim, NUM_ACTIONS


def test_match_sim_uneven_kickoff_and_obs_parity():
    """Verify RocketSim v3 MatchSim supports uneven 2v3, fair kickoffs, and valid entity masks."""
    assert MatchSim is not None
    sim = MatchSim(2, 3, 123, "assets")
    assert sim.num_blue == 2
    assert sim.num_orange == 3
    assert sim.num_players == 5

    slots = sim.reset_kickoff(99)
    assert len(slots) == 3

    st = sim.get_state()
    assert len(st["cars"]) == 5
    assert [c["team"] for c in st["cars"]] == [0, 0, 1, 1, 1]
    assert len(st["boost_pads"]) == 34

    # First 2 Blue and first 2 Orange cars must be mirrored kickoff spawns
    for i in range(2):
        bx, by, _ = st["cars"][i]["pos"]
        ox, oy, _ = st["cars"][2 + i]["pos"]
        assert abs(bx + ox) < 1e-2
        assert abs(by + oy) < 1e-2

    # EntityTx obs buffers
    ents = torch.zeros((5, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    emask = torch.zeros((5, ENTITY_COUNT), dtype=torch.uint8)
    amask = torch.zeros((5, NUM_ACTIONS), dtype=torch.uint8)
    sim.fill_all_obs(ents.data_ptr(), emask.data_ptr(), amask.data_ptr())

    # Blue P0: 1 teammate (slot 2), 3 opponents (slots 4, 5, 6)
    assert int(emask[0, 2]) == 1 and int(emask[0, 3]) == 0
    assert int(emask[0, 4]) == 1 and int(emask[0, 5]) == 1 and int(emask[0, 6]) == 1
    # Orange P0 (idx 2): 2 teammates (slots 2, 3), 2 opponents (slots 4, 5)
    assert int(emask[2, 2]) == 1 and int(emask[2, 3]) == 1
    assert int(emask[2, 4]) == 1 and int(emask[2, 5]) == 1 and int(emask[2, 6]) == 0


def test_bot_discovery_and_cpu_adapters_in_uneven_2v3():
    """Every discovered bot class (including 1v1-trained adapters) must act cleanly in 2v3 on CPU."""
    specs = discover_bots()
    ids = {s.bot_id for s in specs}
    assert "script:atba" in ids

    sim = MatchSim(2, 3, 7, "assets")
    state = sim.get_state()
    ents = torch.zeros((5, ENTITY_COUNT, ENTITY_DIM), dtype=torch.float32)
    emask = torch.zeros((5, ENTITY_COUNT), dtype=torch.uint8)
    amask = torch.zeros((5, NUM_ACTIONS), dtype=torch.uint8)
    sim.fill_all_obs(ents.data_ptr(), emask.data_ptr(), amask.data_ptr())

    # Test representative bots across categories on CPU in a 2v3 state
    candidates = [
        bid
        for bid in (
            "ckpt:checkpoints/gen4_2b_final",
            "ext:nexto",
            "ext:necto",
            "ext:london",
            "ext:element",
            "ext:tensorbot",
            "ext:ripple",
            "script:atba",
            "script:goal_camper",
            "script:demo_chaser",
        )
        if bid in ids
    ]
    from rl.eval.bots import policy_act_controls

    cache: dict = {}
    for idx, bid in enumerate(candidates):
        pol = instantiate_bot(bid, deterministic=True, seed=idx + 1, shared_cache=cache)
        pol.reset()
        ctrl = policy_act_controls(pol, state, idx % 5, ents[idx % 5], emask[idx % 5], amask[idx % 5])
        assert ctrl.shape == (8,)
        assert torch.isfinite(torch.from_numpy(ctrl)).all()


def test_simulate_uneven_2v3_match_and_replay_roundtrip(tmp_path: Path):
    """Simulate a short 2v3 match on CPU, verify kickoff/scoreboard/replay save+load & ReplayDriver."""
    cfg = MatchConfig(
        blue_bots=["script:atba", "script:goal_camper"],
        orange_bots=["script:atba", "script:delayed_kickoff", "script:demo_chaser"],
        regulation_seconds=8.0,
        overtime_enabled=False,
        kickoff_countdown_seconds=0.5,
        goal_celebration_seconds=1.0,
        post_match_seconds=0.5,
        replay_fps=30.0,
        seed=17,
        map_name="paris",
    )
    progress_events = []
    replay = simulate_match(cfg, progress_cb=progress_events.append)

    assert replay.matchup_label == "2v3"
    assert replay.num_blue == 2 and replay.num_orange == 3
    assert len(replay.players) == 5
    assert len(replay.frames) > 200
    assert progress_events and progress_events[-1].fraction == pytest.approx(1.0)

    # First frame must show kickoff countdown and full 8.0s clock paused
    f0 = replay.frames[0]
    assert f0["scoreboard"]["time_left"] == pytest.approx(8.0)
    assert len(f0["cars"]) == 5
    assert len(f0["boost_pad_states"]) == 34

    # Save & reload gzipped replay
    out_file = tmp_path / "test_2v3.agudo.json.gz"
    replay.save(out_file)
    loaded = MatchReplay.load(out_file)
    assert loaded.matchup_label == "2v3"
    assert len(loaded.frames) == len(replay.frames)
    assert loaded.final_score_blue == replay.final_score_blue
    assert loaded.final_score_orange == replay.final_score_orange

    # Verify ReplayDriver advance, pause, speed, and seek
    drv = ReplayDriver()
    drv.load(loaded, autoplay=True)
    assert drv.playing is True
    assert drv.play_time == pytest.approx(0.0)

    drv.set_speed(2.0)
    drv.advance(0.1)
    assert drv.play_time == pytest.approx(0.2)

    drv.set_playing(False)
    drv.advance(0.1)
    assert drv.play_time == pytest.approx(0.2)

    drv.seek(loaded.duration * 0.5)
    assert drv.play_time == pytest.approx(loaded.duration * 0.5)


def test_match_setup_and_player_ui_smoke():
    """Verify PyQt5 MatchSetupWidget & GoalTimelineSlider instantiate and build uneven 2v3 config."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5 import QtWidgets

    from player.playback_ui import GoalTimelineSlider, PlayerTopBar, VideoTransportBar
    from player.setup_ui import MatchSetupWidget

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    _ = app

    setup = MatchSetupWidget()
    setup._apply_preset(2, 3)
    cfg = setup.build_config()
    assert len(cfg.blue_bots) == 2
    assert len(cfg.orange_bots) == 3
    assert cfg.regulation_seconds == pytest.approx(300.0)

    setup._on_swap_teams()
    cfg2 = setup.build_config()
    assert len(cfg2.blue_bots) == 3
    assert len(cfg2.orange_bots) == 2

    slider = GoalTimelineSlider()
    slider.set_replay_meta(300.0, [])
    slider.set_position(125.0)

    top = PlayerTopBar()
    bar = VideoTransportBar()
    assert top is not None and bar is not None


def test_live_streaming_buffer_starts_early_and_completes():
    """Verify on_ready triggers playback as soon as initial frames buffer while sim continues."""
    ready_snapshots: list[tuple[bool, float, int]] = []

    def _on_ready(rep: MatchReplay) -> None:
        ready_snapshots.append((rep.is_complete, rep.buffered_duration, rep.frame_count()))

    cfg = MatchConfig(
        blue_bots=["script:atba"],
        orange_bots=["script:atba"],
        regulation_seconds=6.0,
        overtime_enabled=False,
        kickoff_countdown_seconds=0.5,
        post_match_seconds=0.5,
        replay_fps=30.0,
        seed=5,
    )
    replay = simulate_match(cfg, on_ready=_on_ready, buffer_ahead_seconds=1.0)

    assert len(ready_snapshots) == 1
    was_complete, buf_at_ready, frames_at_ready = ready_snapshots[0]
    assert was_complete is False
    assert buf_at_ready >= 0.9
    assert frames_at_ready < replay.frame_count()
    assert replay.is_complete is True
    assert replay.buffered_duration >= 6.0

    # Verify ReplayDriver buffering hold & auto-resume semantics on an incomplete replay
    partial = MatchReplay(
        fps=30.0,
        map_name="paris",
        seed=1,
        regulation_seconds=10.0,
        num_blue=1,
        num_orange=1,
        players=replay.players,
        frames=replay.get_frames_slice(0, 10),
        is_complete=False,
        estimated_duration=10.0,
    )
    drv = ReplayDriver()
    drv.load(partial, autoplay=True)
    drv.advance(0.1)
    assert drv.buffering is False
    # Push past partial buffer edge -> holds & sets buffering=True without stopping play
    for _ in range(6):
        drv.advance(0.1)
    assert drv.playing is True
    assert drv.buffering is True
    # Hysteresis: adding only 3 tiny frames (~0.1s) keeps buffering=True (no frame-by-frame flicker)
    for fr in replay.get_frames_slice(10, 13):
        partial.append_frame(fr)
    drv.advance(0.05)
    assert drv.buffering is True
    # Adding >= 1.0s of headroom resumes smoothly
    for fr in replay.get_frames_slice(13, 45):
        partial.append_frame(fr)
    drv.advance(0.05)
    assert drv.buffering is False


def test_persistent_sim_process_streams_chunks_and_completes():
    """Verify the isolated child simulation process streams init/chunks/ready/done cleanly."""
    from player.sim_process import PersistentSimProcess

    proc = PersistentSimProcess()
    try:
        cfg = MatchConfig(
            blue_bots=["script:atba"],
            orange_bots=["script:atba"],
            regulation_seconds=3.0,
            overtime_enabled=False,
            kickoff_countdown_seconds=0.5,
            post_match_seconds=0.0,
            replay_fps=30.0,
            seed=11,
        )
        job_id = proc.start_job(cfg, None, 0.5)
        recv = proc.out_recv
        saw_init = False
        saw_ready = False
        saw_done = False
        total_frames = 0
        while True:
            assert recv.poll(30.0), "Timed out waiting for child sim process"
            msg = recv.recv()
            tag = msg[0]
            if tag == "boot_ok":
                continue
            assert tag != "boot_error" and tag != "error", f"Worker error: {msg}"
            if msg[1] != job_id:
                continue
            if tag == "init":
                saw_init = True
            elif tag == "chunk":
                total_frames += len(msg[2])
            elif tag == "ready":
                saw_ready = True
                assert total_frames > 0
            elif tag == "done":
                saw_done = True
                break
        assert saw_init and saw_ready and saw_done
        assert total_frames >= 90
    finally:
        proc.shutdown()


def test_wheel_steer_calibration_matches_rocketsim():
    """Verify max steer angle matches RocketSim v3 tightest turn curvature across speeds and eases smoothly."""
    import math
    import sys

    import sim_core

    vis_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "player", "vis"))
    if vis_dir not in sys.path:
        sys.path.insert(0, vis_dir)
    from carrig import WHEELBASE, WheelRig, max_steer_angle_for_speed

    # Strictly decreases with speed from ~30 deg at rest down to ~4.2 deg at supersonic
    speeds = [0.0, 250.0, 500.0, 1000.0, 1500.0, 1750.0, 2300.0]
    angles = [max_steer_angle_for_speed(v) for v in speeds]
    assert all(angles[i] > angles[i + 1] for i in range(len(angles) - 1))
    assert math.degrees(angles[0]) == pytest.approx(30.1, abs=0.3)
    assert math.degrees(angles[-1]) == pytest.approx(4.2, abs=0.3)

    # Directly verify against live RocketSim v3 tightest turns at low, mid, and high speed
    for accel_ticks, throttle, boost in [(20, 0.5, False), (100, 1.0, False), (95, 1.0, True)]:
        sim = sim_core.MatchSim(1, 0, seed=1)
        for _ in range(accel_ticks):
            sim.set_car_controls(0, [throttle, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 if boost else 0.0, 0.0])
            sim.step_ticks(1)
        vs, ws = [], []
        for k in range(36):
            sim.set_car_controls(0, [throttle, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0 if boost else 0.0, 0.0])
            sim.step_ticks(1)
            c = sim.get_state()["cars"][0]
            if k >= 18:
                vs.append(math.hypot(float(c["vel"][0]), float(c["vel"][1])))
                ws.append(abs(float(c["ang_vel"][2])))
        v_mean = sum(vs) / len(vs)
        w_mean = sum(ws) / len(ws)
        measured_deg = math.degrees(math.atan2(WHEELBASE * w_mean, v_mean))
        calibrated_deg = math.degrees(max_steer_angle_for_speed(v_mean))
        assert abs(measured_deg - calibrated_deg) < 1.0

    # Verify WheelRig eases smoothly toward the speed-calibrated target
    centers = [
        [50.98, 25.69, -1.83],
        [50.98, -25.69, -1.83],
        [-32.93, 26.64, -0.36],
        [-32.93, -26.64, -0.36],
    ]
    rig = WheelRig(centers, [12.5, 12.5, 15.0, 15.0])
    assert rig.wheelbase == pytest.approx(WHEELBASE, abs=0.05)
    target_1000 = max_steer_angle_for_speed(1000.0, rig.wheelbase)
    rig.matrices(0, (0, 0, 17), (1, 0, 0), (0, 0, 1), (1000, 0, 0), True, 1 / 60, steer_input=1.0)
    first_step = rig.cars[0].steer
    assert 0.0 < first_step < target_1000  # eased, not snapped
    for _ in range(40):
        rig.matrices(0, (0, 0, 17), (1, 0, 0), (0, 0, 1), (1000, 0, 0), True, 1 / 60, steer_input=1.0)
    assert rig.cars[0].steer == pytest.approx(target_1000, abs=1e-3)


def test_mp4_export_presets_and_async_pipeline(tmp_path: Path):
    """Verify Export Options presets (Low/Med/High) and end-to-end async MP4 export."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5 import QtWidgets

    from player.app import _ExportOptionsDialog
    from player.video_export import export_replay_mp4, find_ffmpeg

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dlg = _ExportOptionsDialog()
    assert dlg.selected_options() == {
        "quality_preset": "low",
        "width": 1280,
        "height": 720,
        "fps": 30,
        "msaa": 2,
    }
    dlg.preset_combo.setCurrentIndex(1)  # medium
    assert dlg.selected_options() == {
        "quality_preset": "medium",
        "width": 1280,
        "height": 720,
        "fps": 60,
        "msaa": 4,
    }
    dlg.preset_combo.setCurrentIndex(2)  # high
    assert dlg.selected_options() == {
        "quality_preset": "high",
        "width": 1920,
        "height": 1080,
        "fps": 60,
        "msaa": 4,
    }

    if not find_ffmpeg():
        return

    cfg = MatchConfig(
        blue_bots=["script:atba"],
        orange_bots=["script:atba"],
        regulation_seconds=1.5,
        overtime_enabled=False,
        kickoff_countdown_seconds=0.0,
        post_match_seconds=0.0,
        replay_fps=30.0,
        seed=3,
    )
    rep = simulate_match(cfg)
    out_mp4 = tmp_path / "export_low.mp4"
    msgs: list[str] = []
    saved = export_replay_mp4(
        rep,
        out_mp4,
        width=640,
        height=360,
        fps=30,
        quality_preset="low",
        msaa=2,
        progress_cb=lambda _f, m: msgs.append(m),
    )
    assert saved.is_file()
    assert saved.stat().st_size > 10_000
    assert any("fps" in m and "ETA" in m for m in msgs)


def test_broadcast_hud_and_telemetry_pipeline():
    """Verify bot steps/Elo lookup, live player_stats tracking, and Agudo Broadcast HUD rasterization."""
    import sys

    from player.bot_registry import discover_bots, resolve_bot_telemetry

    specs = {s.bot_id: s for s in discover_bots()}
    if "ext:nexto" in specs:
        st, elo, cat = resolve_bot_telemetry("ext:nexto", specs["ext:nexto"], mode="2v2")
        assert st is None
        assert elo == pytest.approx(1596.0, abs=1.0)
        assert "External" in cat
    st_s, elo_s, cat_s = resolve_bot_telemetry("script:atba", specs.get("script:atba"), mode="2v2")
    assert st_s is None and elo_s is None and cat_s == "Scripted"

    cfg = MatchConfig(
        blue_bots=["script:atba", "script:goal_camper"],
        orange_bots=["script:atba", "script:demo_chaser"],
        regulation_seconds=4.0,
        overtime_enabled=False,
        kickoff_countdown_seconds=0.5,
        post_match_seconds=0.0,
        replay_fps=30.0,
        seed=9,
    )
    rep = simulate_match(cfg)
    assert len(rep.players) == 4
    assert all("player_stats" in fr and len(fr["player_stats"]) == 4 for fr in rep.frames[:5])

    vis_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "player", "vis"))
    if vis_dir not in sys.path:
        sys.path.insert(0, vis_dir)
    from broadcast_hud import AgudoBroadcastHUD

    for h in (720, 1080):
        sb_img, sb_pad = AgudoBroadcastHUD.build_scoreboard_image(3, 2, 47.0, True, h)
        wm_img, _ = AgudoBroadcastHUD.build_watermark_image(h)
        bo_img, _ = AgudoBroadcastHUD.build_boost_image(88, h)
        pc_img, pc_pad = AgudoBroadcastHUD.build_player_card_image(
            "Agudo2: gen4_5b_exit_final (5.00B)",
            0,
            5_000_025_600,
            1524.1,
            "Agudo2",
            {"goals": 2, "assists": 1, "saves": 3, "shots": 5},
            True,
            h,
        )
        gb_img, gb_pad = AgudoBroadcastHUD.build_goal_banner_image(0, "Agudo2: gen4_5b_exit_final (5.00B)", 104.0, h)
        st_img, _ = AgudoBroadcastHUD.build_status_banner_image("KICKOFF — 3", h)
        # Ensure obsidian fills remain solid (not accidentally erased by alpha compositing)
        assert sb_img.getpixel((sb_pad + 20, sb_pad + 10))[3] >= 200
        assert pc_img.getpixel((pc_pad + 30, pc_pad + 20))[3] >= 200
        assert gb_img.getpixel((gb_pad + 20, gb_pad + 15))[3] >= 200
        assert wm_img.size[0] > 40 and bo_img.size[0] > 40 and st_img.size[0] > 40


def test_agudo_exclusive_fennec_mesh_and_obsidian_stadium():
    """Verify the widebody Fennec/Integrale mesh, strict Agudo-only routing, and dark cyber Obsidian stadium build."""
    import sys

    vis_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "player", "vis"))
    if vis_dir not in sys.path:
        sys.path.insert(0, vis_dir)
    import carrig
    import fennec_mesh
    import maps as rl_maps

    # 1. Widebody Fennec/Integrale mesh integrity & Octane-compatible wheelbase
    fen = fennec_mesh.build_fennec_widebody()
    assert fen["pos"].ndim == 2 and fen["pos"].shape[1] == 3 and len(fen["pos"]) > 100
    assert fen["pos"].shape == fen["nrm"].shape
    assert len(fen["mat"]) == len(fen["pos"])
    assert fen["wheel_centers"].shape == (4, 3)
    assert fen["wheel_radius"].shape == (4,)
    rig = carrig.WheelRig(fen["wheel_centers"], fen["wheel_radius"])
    assert rig.wheelbase == pytest.approx(carrig.WHEELBASE, abs=0.05)
    for k in range(4):
        assert len(fen[f"w{k}_pos"]) > 60
        assert fen[f"w{k}_pos"].shape == fen[f"w{k}_nrm"].shape

    # 2. Strict Agudo-only body routing (external & scripted bots ALWAYS drive Octane)
    assert fennec_mesh.is_agudo_bot_meta({"bot_id": "ckpt:checkpoints/gen4_5b_exit_final", "category": "Agudo2", "name": "Agudo2"}) is True
    assert fennec_mesh.is_agudo_bot_meta({"bot_id": "custom:foo.pt", "category": "Custom", "name": "MyCkpt"}) is True
    assert fennec_mesh.is_agudo_bot_meta({"bot_id": "ext:nexto", "category": "External Neural", "name": "Nexto v2"}) is False
    assert fennec_mesh.is_agudo_bot_meta({"bot_id": "ext:ripple", "category": "External Neural", "name": "Ripple"}) is False
    assert fennec_mesh.is_agudo_bot_meta({"bot_id": "ext:chronos", "category": "External Neural", "name": "Chronos"}) is False
    assert fennec_mesh.is_agudo_bot_meta({"bot_id": "script:atba", "category": "Scripted", "name": "ATBA"}) is False
    assert fennec_mesh.is_agudo_bot_meta({"bot_id": "ext:nexto", "category": "External Neural", "name": "Agudo-imposter"}) is False
    assert fennec_mesh.is_agudo_bot_meta(None, fallback_name="Nexto v2") is False
    assert fennec_mesh.is_agudo_bot_meta(None, fallback_name="Agudo2 v4") is True

    # 3. Dark cyber Agudo Obsidian stadium builds cleanly with geometry & crowd
    mesh, crowd = rl_maps.build_obsidian(seed=51)
    assert mesh.ndim == 2 and mesh.shape[1] == 8 and len(mesh) > 10_000
    assert crowd.ndim == 2 and crowd.shape[1] == 8 and len(crowd) > 500





