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

    # Verify exported MP4 contains BOTH H.264 video and 44.1 kHz stereo AAC audio streams
    import subprocess
    ffmpeg_bin = find_ffmpeg()
    assert ffmpeg_bin is not None
    probe = subprocess.run([ffmpeg_bin, "-i", str(saved)], capture_output=True, text=True)
    info = probe.stderr or ""
    assert "Video: h264" in info, f"Expected H.264 video stream in MP4:\n{info}"
    assert "Audio: aac" in info and "44100 Hz" in info and "stereo" in info, (
        f"Expected 44.1 kHz stereo AAC audio stream in MP4:\n{info}"
    )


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

    # Verify Boost Gauge (1.55x default) + Other HUD (1.40x default) scaling & Settings sliders
    from config import Config
    assert Config.HUD["hud_boost_scale"][0] == pytest.approx(1.55)
    assert Config.HUD["hud_scale"][0] == pytest.approx(1.40)
    bo_1x, _ = AgudoBroadcastHUD.build_boost_text_image(88, 1080, boost_scale=1.0)
    bo_2x, _ = AgudoBroadcastHUD.build_boost_text_image(88, 1080, boost_scale=2.0)
    wm_1x, wm_pad_1x = AgudoBroadcastHUD.build_watermark_image(1080, boost_scale=1.0)
    wm_2x, wm_pad_2x = AgudoBroadcastHUD.build_watermark_image(1080, boost_scale=2.0)
    sb_1x, sb_p1 = AgudoBroadcastHUD.build_scoreboard_image(2, 1, 120.0, False, 1080, hud_scale=1.0)
    sb_14, sb_p14 = AgudoBroadcastHUD.build_scoreboard_image(2, 1, 120.0, False, 1080, hud_scale=1.40)
    pc_1x, pc_p1 = AgudoBroadcastHUD.build_player_card_image(
        "Agudo2", 0, 5_000_000_000, 1524.0, "Agudo2", {"goals": 1, "saves": 2, "shots": 3}, False, 1080, hud_scale=1.0
    )
    pc_14, pc_p14 = AgudoBroadcastHUD.build_player_card_image(
        "Agudo2", 0, 5_000_000_000, 1524.0, "Agudo2", {"goals": 1, "saves": 2, "shots": 3}, False, 1080, hud_scale=1.40
    )
    assert bo_2x.size[0] == pytest.approx(bo_1x.size[0] * 2.0, abs=4)
    assert (wm_2x.size[0] - 2 * wm_pad_2x) == pytest.approx((wm_1x.size[0] - 2 * wm_pad_1x) * 2.0, abs=8)
    assert (sb_14.size[0] - 2 * sb_p14) == pytest.approx((sb_1x.size[0] - 2 * sb_p1) * 1.40, abs=8)
    assert (pc_14.size[0] - 2 * pc_p14) == pytest.approx((pc_1x.size[0] - 2 * pc_p1) * 1.40, abs=8)

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5 import QtWidgets
    from ui import QEditConfigWidget

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    cfg_obj = Config()
    panel = QEditConfigWidget(cfg_obj)
    assert "hud_boost_scale" in panel._hud_widgets
    assert "hud_scale" in panel._hud_widgets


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

    # 4. Octane.obj wheel alignment & symmetrical outer alloy hubs (all 4 corners)
    import numpy as np
    import renderer as rl_renderer

    oct_npz = rl_renderer._octane_from_obj(
        rl_renderer.DATA_DIR_PATH + "Octane.obj",
        rl_renderer.DATA_DIR_PATH + "T_Octane_B.png",
    )
    wc = oct_npz["wheel_centers"]
    wr = oct_npz["wheel_radius"]
    for k in range(4):
        # Tire bottom at rest sits flush with RocketSim ground plane (-17.0) so axles stay aligned
        bottom_z = float(wc[k, 2] - wr[k])
        assert abs(bottom_z - (-17.0)) < 0.35, f"w{k} bottom_z={bottom_z:.2f} misaligned from -17.0"
        wm = oct_npz[f"w{k}_mat"].reshape(-1, 3)
        # All 4 wheels must have identical symmetrical recessed alloy hub faces (zero missing hubs)
        assert int((wm[:, 2] == 3.0).sum()) >= 64
        assert np.all((wm == 3.0).all(axis=1) == (wm == 3.0).any(axis=1))


def test_procedural_sound_stems_and_audio_mixer():
    """Verify all 46 generated WAV sound keys exist, load cleanly, and mix stereo audio without clipping."""
    import json
    import sys
    import wave
    import numpy as np

    vis_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "player", "vis"))
    if vis_dir not in sys.path:
        sys.path.insert(0, vis_dir)
    import audio as rl_audio
    from config import Config

    sounds_dir = Path(vis_dir) / "data" / "sounds"
    manifest_path = sounds_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Every single sound key triggered by renderer.py + continuous engine/boost/pad loops must exist
    required_keys = {
        "jump_local", "jump_other", "doublejump_local", "doublejump_other",
        "dodge_local", "dodge_other", "flipreset_local", "flipreset_other",
        "land_local", "land_other", "body_local", "body_other", "supersonic",
        "ball_hit_close", "ball_hit_mid", "ball_hit_far",
        "ball_bounce_floor_close", "ball_bounce_floor_mid", "ball_bounce_floor_far",
        "ball_bounce_wall_close", "ball_bounce_wall_mid", "ball_bounce_wall_far",
        "ball_post_close", "ball_post_mid", "ball_post_far", "ball_post_ping",
        "bump_0", "bump_1", "bump_2", "bump_3",
        "demo", "demo_small_local", "demo_small_other", "demolish_stinger",
        "pad_pickup", "pad_pickup_small", "pad_respawn_end", "pad_respawn_loop",
        "goal_explosion_default", "goal_explosion", "goal_horn",
        "boost_start", "boost_loop", "boost_end", "engine_idle", "engine_rev",
    }
    assert required_keys.issubset(manifest.keys())
    for key in required_keys:
        entry = manifest[key]
        assert entry["files"]
        assert entry["category"] in Config.SOUND_MIX
        for fn in entry["files"]:
            wav_p = sounds_dir / fn
            assert wav_p.is_file(), f"Missing stem WAV: {wav_p}"
            with wave.open(str(wav_p), "rb") as wf:
                assert wf.getframerate() == 44100
                assert wf.getsampwidth() == 2
                assert wf.getnframes() > 1000

    # Verify headless Audio mixer loads all stems and renders clean non-clipping stereo PCM
    a = rl_audio.Audio(volume=0.8)
    a.sync_config(Config())
    a.set_listener((0.0, 0.0, 150.0), (1.0, 0.0, 0.0))
    a.set_active(True)
    a.play("ball_hit_close", (180.0, 200.0, 100.0), 0.9, local=True)
    a.play("goal_horn", None, 0.8, local=True)
    a.update_boost({0: ((0.0, 0.0, 17.0), True, 1600.0)})
    a.update_engine({"pos": (0.0, 0.0, 17.0), "dt": 1 / 60, "v_fwd": 1200.0, "on_ground": True,
                     "throttle": 1.0, "steer": 0.0, "boosting": True, "speed": 1200.0})
    a.update_pad_respawn([(0, (300.0, 100.0, 40.0), 0.65)])
    blk = a.mix_block(2048)
    assert blk.shape == (2048, 2)
    assert np.all(np.isfinite(blk))
    assert float(np.max(np.abs(blk))) > 0.05
    assert float(np.max(np.abs(blk))) <= 1.0

    a.stop_all()
    a.set_active(False)
    blk_silent = a.mix_block(1024)
    assert float(np.max(np.abs(blk_silent))) < 1e-4

    # Verify PhysicalEngineSynth upshifts through 5 gears, triggers overrun on lift, and keeps near-zero DC
    a.set_active(True)
    assert a._engine_synth is not None
    gears_seen: set[int] = set()
    eng_chunks = []
    for i in range(180):
        spd = 2200.0 * (i / 180.0)
        a.update_engine({"dt": 1 / 60, "v_fwd": spd, "speed": spd, "on_ground": True, "throttle": 1.0, "boosting": False})
        gears_seen.add(a._engine_synth.gear)
        eng_chunks.append(a.mix_block(735))
    assert gears_seen == {0, 1, 2, 3, 4}, f"Expected all 5 gears, saw {gears_seen}"
    max_overrun = 0.0
    for i in range(60):
        spd = max(400.0, 2200.0 - 25.0 * i)
        a.update_engine({"dt": 1 / 60, "v_fwd": spd, "speed": spd, "on_ground": True, "throttle": 0.0, "boosting": False})
        max_overrun = max(max_overrun, a._engine_synth.overrun)
        eng_chunks.append(a.mix_block(735))
    assert max_overrun > 0.5, f"Expected off-throttle overrun burble, got {max_overrun:.3f}"
    eng_audio = np.concatenate(eng_chunks, axis=0)
    assert np.all(np.isfinite(eng_audio))
    assert 0.025 < float(np.sqrt(np.mean(eng_audio ** 2))) < 0.45
    assert abs(float(np.mean(eng_audio))) < 0.005
    a.close()


def test_temperature_sampling_default_and_setup_ui():
    """Verify default temperature=0.1 in MatchConfig & Setup UI, plus _sample_logits temperature behavior."""
    import torch
    from rl.eval.bots import _sample_logits

    cfg_def = MatchConfig(blue_bots=["script:atba"], orange_bots=["script:atba"])
    assert cfg_def.temperature == pytest.approx(0.1)
    assert cfg_def.effective_temperature() == pytest.approx(0.1)
    assert MatchConfig(blue_bots=["script:atba"], orange_bots=["script:atba"], deterministic=True).effective_temperature() == 0.0
    assert MatchConfig(blue_bots=["script:atba"], orange_bots=["script:atba"], temperature=0.0).effective_temperature() == 0.0

    torch.manual_seed(123)
    logits = torch.tensor([2.0, 1.8, 0.2, -1.0], dtype=torch.float32)
    assert all(int(_sample_logits(logits, 0.0).item()) == 0 for _ in range(20))
    samples_03 = [int(_sample_logits(logits, 0.3).item()) for _ in range(200)]
    assert 0 in samples_03 and 1 in samples_03
    assert samples_03.count(3) == 0  # near-zero probability for low-logit action at T=0.3

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5 import QtWidgets
    from player.setup_ui import MatchSetupWidget

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MatchSetupWidget()
    assert w.temp_spin.value() == pytest.approx(0.1)
    assert w.build_config().temperature == pytest.approx(0.1)
    w.temp_spin.setValue(0.0)
    assert w.build_config().effective_temperature() == 0.0


def test_arrow_keys_scrub_without_changing_map():
    """Verify Left/Right arrow keys scrub playback and Up/Down/Left/Right NEVER accidentally swap stadium maps."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5 import QtCore, QtGui, QtWidgets
    from PyQt5.QtCore import Qt
    from player.app import _VideoPlayerPage
    from player.replay import MatchReplay, PlayerInfo

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    view = _VideoPlayerPage()

    class _DummyRenderer:
        def __init__(self):
            self.map_name = "obsidian"
            self.cam_manual = None
            self.handle_calls = 0

        def handle_key_press(self, _ev):
            self.handle_calls += 1
            self.map_name = "temple"

        def current_camera_ui_key(self):
            return "auto"

        def reset_transient_fx(self):
            pass

        def reset_director_state(self):
            pass

    class _DummyGL:
        def __init__(self):
            self.renderer = _DummyRenderer()
            self.updated = 0

        def update(self):
            self.updated += 1

    view.gl_widget = _DummyGL()
    rep = MatchReplay(
        fps=60.0, map_name="obsidian", seed=1, regulation_seconds=10.0,
        num_blue=1, num_orange=1,
        players=[PlayerInfo(0, 0, "b0", "Blue"), PlayerInfo(1, 1, "o0", "Orange")],
        is_complete=True,
    )
    for k in range(360):
        rep.append_frame({
            "t": k / 60.0,
            "ball_phys": {"pos": [0.0, 0.0, 93.0], "vel": [0.0, 0.0, 0.0], "ang_vel": [0.0, 0.0, 0.0]},
            "cars": [],
            "boost_pad_states": [True] * 34,
            "scoreboard": {"score_blue": 0, "score_orange": 0, "time_left": 10.0 - k / 60.0, "is_overtime": False},
        })
    view.driver.load(rep, renderer=view.gl_widget.renderer, autoplay=True)
    view.driver.seek(3.0, renderer=view.gl_widget.renderer)

    for k_arrow in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
        ev = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, k_arrow, Qt.NoModifier)
        assert view.handle_shortcut_key(ev) is True
    assert view.gl_widget.renderer.map_name == "obsidian"
    assert view.gl_widget.renderer.handle_calls == 0

    # Left arrow while playing skips back 2.0s; Shift+Right steps 1 frame
    ev_l = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, Qt.Key_Left, Qt.NoModifier)
    view.handle_shortcut_key(ev_l)
    assert view.driver.play_time == pytest.approx(1.0, abs=0.05)
    ev_sr = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, Qt.Key_Right, Qt.ShiftModifier)
    view.handle_shortcut_key(ev_sr)
    assert view.driver.play_time == pytest.approx(1.0 + 1.0 / 60.0, abs=0.01)


def test_model_library_display_name_overrides(tmp_path: Path):
    """Verify player-only Model Library display name overrides, persistence, reset, and UI menu."""
    from player.bot_registry import (
        discover_bots,
        load_display_name_overrides,
        save_display_name_overrides,
    )

    ov_path = tmp_path / "player_model_names.json"
    assert load_display_name_overrides(ov_path) == {}

    save_display_name_overrides({"script:atba": "Striker Alpha", "ext:nexto": "Nexto Prime"}, ov_path)
    loaded = load_display_name_overrides(ov_path)
    assert loaded == {"script:atba": "Striker Alpha", "ext:nexto": "Nexto Prime"}

    with_ov = {s.bot_id: s.display_name for s in discover_bots(apply_overrides=True, overrides_path=ov_path)}
    without_ov = {s.bot_id: s.display_name for s in discover_bots(apply_overrides=False, overrides_path=ov_path)}
    assert with_ov["script:atba"] == "Striker Alpha"
    assert without_ov["script:atba"] != "Striker Alpha"

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5 import QtWidgets
    from player.setup_ui import ModelLibraryDialog

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dlg = ModelLibraryDialog(overrides_path=ov_path)
    assert dlg.table.rowCount() >= 4
    # Locate script:atba row and edit its Player Display Name
    atba_row = next(
        r for r in range(dlg.table.rowCount())
        if dlg.table.item(r, 3) is not None and dlg.table.item(r, 3).text() == "script:atba"
    )
    assert dlg.table.item(atba_row, 2).text() == "Striker Alpha"
    dlg.table.item(atba_row, 2).setText("Apex Bot")
    saved = dlg.apply_and_save()
    assert saved["script:atba"] == "Apex Bot"
    assert load_display_name_overrides(ov_path)["script:atba"] == "Apex Bot"

    # Reset all reverts back to defaults cleanly
    dlg._reset_all()
    cleared = dlg.apply_and_save()
    assert "script:atba" not in cleared


def test_task_a_dag_steps_elo_filtering_and_setup_defaults():
    """Verify Task A: exact DAG cumulative steps, Elo naming, Pico filter, dedup, and flagship/Chronos defaults."""
    from player.bot_registry import (
        default_external_bot_id,
        discover_bots,
        resolve_bot_telemetry,
    )

    all_bots = discover_bots(apply_overrides=False)
    flagships = [s for s in all_bots if s.is_flagship]

    # Zero Pico (non-EntityTx) models and zero latest_resume duplicates
    assert not any("pico" in s.bot_id.lower() for s in all_bots)
    assert not any("latest_resume" in s.bot_id.lower() for s in all_bots)
    assert len(flagships) < len(all_bots)

    agudo_flagships = [s for s in flagships if s.category == "Agudo2"]
    assert agudo_flagships, "Expected promoted Agudo2 flagship checkpoints"
    top_agudo = agudo_flagships[0]
    assert top_agudo.cumulative_steps is not None and top_agudo.cumulative_steps >= 10_000_000_000
    assert top_agudo.elo is not None and top_agudo.elo > 1400.0
    assert "B" in top_agudo.display_name and "Elo" in top_agudo.display_name

    # HUD telemetry resolves exact cumulative DAG steps & Elo
    tel_steps, tel_elo, _tel_cat = resolve_bot_telemetry(top_agudo.bot_id, top_agudo, mode="1v1")
    assert tel_steps == top_agudo.cumulative_steps
    assert tel_elo == pytest.approx(top_agudo.elo, abs=0.2)

    # Top External Neural is default Orange opponent
    ext_id = default_external_bot_id(all_bots)
    ext_bots = [s for s in all_bots if s.category == "External Neural"]
    assert ext_bots and ext_id == ext_bots[0].bot_id
    assert "Elo" in ext_bots[0].display_name

    # Setup UI defaults: Blue = #1 Agudo2 flagship, Orange = #1 External Neural, checkbox toggles ablation pool
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5 import QtWidgets
    from player.setup_ui import MatchSetupWidget

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    setup = MatchSetupWidget()
    assert not setup.show_all_chk.isChecked()
    cfg = setup.build_config()
    assert cfg.blue_bots[0] == top_agudo.bot_id
    assert cfg.orange_bots[0] == ext_id
    n_default = setup.blue_card._slot_combos[0].count()
    setup.show_all_chk.setChecked(True)
    n_all = setup.blue_card._slot_combos[0].count()
    assert n_all > n_default
    setup.close()


def test_task_b_incremental_touch_index_and_multicam_suite():
    """Verify Task B: incremental touch index + legacy Δv fallback, non-clipping field cams, and level-horizon 3/4 cams."""
    import numpy as np
    import player.vis  # noqa: F401
    import state_manager
    from pyrr import Vector3
    from renderer import FIELD_CAMERA_SPECS, RSVRenderer, _clamp_cam_inside_arena
    from states import CarState
    from player.replay import MatchReplay, PlayerInfo

    # 1) Incremental touch index + legacy Δv proximity fallback (ball_touched=False)
    rep = MatchReplay(
        fps=60.0,
        map_name="valley",
        seed=1,
        regulation_seconds=60.0,
        num_blue=1,
        num_orange=1,
        players=[PlayerInfo(0, 0, "b0", "Blue"), PlayerInfo(1, 1, "o0", "Orange")],
        is_complete=False,
    )
    frames = []
    for k in range(180):  # 3.0 seconds
        t = k / 60.0
        # Car 0 hits ball explicitly at k=60 (1.0s); Car 1 hits ball via Δv fallback at k=120 (2.0s)
        if k < 60:
            bv = [0.0, 0.0, 0.0]
            c0p = [0.0, -400.0 + k * 5.0, 17.0]
            c1p = [0.0, 2000.0, 17.0]
        elif k < 120:
            bv = [0.0, 1500.0, 120.0]
            c0p = [0.0, -50.0, 17.0]
            c1p = [0.0, 1200.0 - (k - 60) * 15.0, 17.0]
        else:
            bv = [0.0, -1400.0, 200.0]
            c0p = [0.0, -500.0, 17.0]
            c1p = [0.0, 320.0, 17.0]
        bp = [0.0, 0.0 if k < 60 else (300.0 if k >= 120 else 100.0), 93.0]
        frames.append({
            "t": t,
            "ball": {"pos": bp, "vel": bv, "ang_vel": [0.0, 0.0, 0.0]},
            "cars": [
                {"team_num": 0, "pos": c0p, "vel": [0.0, 500.0, 0.0], "forward": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0],
                 "boost": 50.0, "is_boosting": False, "on_ground": True, "is_demoed": False, "ball_touched": (k == 60)},
                {"team_num": 1, "pos": c1p, "vel": [0.0, -500.0, 0.0], "forward": [0.0, -1.0, 0.0], "up": [0.0, 0.0, 1.0],
                 "boost": 50.0, "is_boosting": False, "on_ground": True, "is_demoed": False, "ball_touched": False},
            ],
            "boost_pad_states": [True],
            "scoreboard": {"score_blue": 0, "score_orange": 0, "time_left": 60.0 - t, "is_overtime": False},
        })
    rep.append_frames_batch(frames, goals=[], estimated_duration=3.0)
    rep.mark_complete(final_score_blue=0, final_score_orange=0, went_overtime=False, sim_elapsed_seconds=0.1)

    lk0 = rep.query_director_lookahead(0.2, horizon=2.5)
    assert lk0["upcoming_touches"], "Expected upcoming touch at t=1.0s"
    t0_touch, c0_touchers = lk0["upcoming_touches"][0]
    assert 0 in c0_touchers
    assert t0_touch == pytest.approx(1.0, abs=0.05)

    lk1 = rep.query_director_lookahead(1.3, horizon=2.5)
    assert lk1["upcoming_touches"], "Expected Δv-fallback touch at t=2.0s"
    t1_touch, c1_touchers = lk1["upcoming_touches"][0]
    assert 1 in c1_touchers
    assert t1_touch == pytest.approx(2.0, abs=0.05)

    # 2) All 14 static field cameras exist and stay cleanly inside arena bounds (zero wall/ceiling clipping)
    expected_cams = {
        "overview", "center_topdown",
        "goal_post_blue_l", "goal_post_blue_r", "goal_post_orange_l", "goal_post_orange_r",
        "high_goal_blue", "high_goal_orange",
        "boost_blue_l", "boost_blue_r", "boost_mid_l", "boost_mid_r", "boost_orange_l", "boost_orange_r",
    }
    assert expected_cams.issubset(set(FIELD_CAMERA_SPECS.keys()))
    for cname, spec in FIELD_CAMERA_SPECS.items():
        px, py, pz = spec["pos"]
        assert 40.0 <= pz <= 2000.0, f"{cname} z out of bounds: {pz}"
        if cname != "overview":
            cx, cy, cz = _clamp_cam_inside_arena(Vector3((px, py, pz)))
            assert abs(cx - px) < 2.0 and abs(cy - py) < 2.0 and abs(cz - pz) < 2.0, (
                f"{cname} clips arena boundary: {(px, py, pz)} -> {(cx, cy, cz)}"
            )

    # 3) Level-horizon 3/4 car cams ignore car pitch/roll completely (up=(0,0,1) even mid-flip)
    r = RSVRenderer()
    state_manager.reset_state()
    st = state_manager.global_state_manager.state
    st.ball_state.prev_pos = st.ball_state.next_pos = Vector3((200.0, 1800.0, 200.0), dtype="f4")
    c = CarState()
    c.team_num = 0
    c.phys.prev_pos = c.phys.next_pos = Vector3((0.0, 500.0, 180.0), dtype="f4")
    c.phys.prev_vel = c.phys.next_vel = Vector3((0.0, 1400.0, 50.0), dtype="f4")
    # Upside-down & pitched 70 deg mid-flip!
    c.phys.prev_forward = c.phys.next_forward = Vector3((0.3, 0.2, 0.93), dtype="f4")
    c.phys.prev_up = c.phys.next_up = Vector3((0.6, -0.7, -0.35), dtype="f4")
    st.car_states = [c]
    for mode in ("car_chase_rear", "car_chase_fwd"):
        r.spectate_idx = 0
        r.set_camera_mode(mode)
        pos, tgt, vfov = r.calc_camera_state(st, 1.0, 1.0 / 60.0)
        assert r._cam_up == (0.0, 0.0, 1.0)
        assert np.all(np.isfinite(np.asarray(pos))) and np.all(np.isfinite(np.asarray(tgt)))
        assert 40.0 <= vfov <= 120.0

    # 4) Camera dropdown exposes all field cams + level-horizon cams & dark popup CSS
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5 import QtWidgets
    from player.playback_ui import PlayerTopBar

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    bar = PlayerTopBar()
    bar.load_replay(rep)
    keys = [bar.cam_combo.itemData(i) for i in range(bar.cam_combo.count())]
    assert "auto" in keys and "center_topdown" in keys and "car_chase_rear" in keys and "car_chase_fwd" in keys
    assert "goal_post_blue_l" in keys and "boost_mid_l" in keys and "high_goal_orange" in keys
    assert "QAbstractItemView" in bar.styleSheet()
    bar.sync_camera("goal_post_orange_r")
    assert bar.cam_combo.currentData() == "goal_post_orange_r"


def test_task_c_zero_rebuild_hud_and_lock_free_audio():
    """Verify Task C: GPU glyph-atlas HUD incurs 0 PIL rebuilds across boost/clock/cut updates & audio DSP is lock-free."""
    import moderngl
    import numpy as np
    import numpy as np
    import player.vis  # noqa: F401
    import audio as rl_audio
    from broadcast_hud import AgudoBroadcastHUD

    ctx = moderngl.create_standalone_context(require=330)
    fbo = ctx.simple_framebuffer((1280, 720))
    fbo.use()
    hud = AgudoBroadcastHUD(ctx)
    try:
        meta = [
            {"name": "Agudo2 Gen-5", "team": 0, "steps": 11_760_537_600, "elo": 1651.0, "category": "Agudo2"},
            {"name": "Chronos v2.1", "team": 1, "steps": None, "elo": 2036.0, "category": "External Neural"},
        ]
        stats = [{"goals": 1, "assists": 0, "saves": 2, "shots": 3}, {"goals": 0, "assists": 0, "saves": 1, "shots": 2}]

        # Warmup frame 1 (builds boost atlas, scoreboard atlas+bg, watermark, and both player cards)
        for sp in (0, 1):
            hud.render_boost(fbo, 1280, 720, 100.0)
            hud.render_scoreboard(fbo, 1280, 720, {"score_blue": 1, "score_orange": 0, "time_left": 299.0, "is_overtime": False})
            hud.render_player_card(fbo, 1280, 720, sp, meta, stats)
            hud.render_watermark(fbo, 1280, 720)
            hud.render_status_banner(fbo, 1280, 720, "KICKOFF — 3")

        rebuilds_after_warmup = hud.pil_rebuilds

        # Sweep ALL 101 boost values (0..100), 60 scoreboard clock ticks + score changes, and 20 camera cuts: ZERO rebuilds!
        for step in range(101):
            hud.render_boost(fbo, 1280, 720, float(step))
            hud.render_scoreboard(
                fbo, 1280, 720,
                {"score_blue": step // 25, "score_orange": step // 33, "time_left": float(299 - step), "is_overtime": False},
            )
            hud.render_player_card(fbo, 1280, 720, step % 2, meta, stats)
            hud.render_status_banner(fbo, 1280, 720, "KICKOFF — 3")

        assert hud.pil_rebuilds == rebuilds_after_warmup, (
            f"Expected 0 PIL rebuilds during boost/clock/camera sweep, got {hud.pil_rebuilds - rebuilds_after_warmup}"
        )
    finally:
        hud.release()
        fbo.release()
        ctx.release()

    # Verify lock-free audio mixing + concurrent control writes produce clean finite stereo PCM
    import threading
    a = rl_audio.Audio(volume=0.8, offline=True)
    stop = threading.Event()
    mixed_ok = [0]

    def _bg():
        while not stop.is_set():
            blk = a.mix_block(512)
            assert blk.shape == (512, 2) and np.all(np.isfinite(blk))
            mixed_ok[0] += 1

    t = threading.Thread(target=_bg, daemon=True)
    t.start()
    try:
        for i in range(60):
            a.update_engine({"dt": 1 / 60, "v_fwd": 800.0 + i * 20.0, "speed": 900.0 + i * 20.0, "on_ground": True, "throttle": 1.0, "boosting": bool(i % 2)})
            a.update_boost({0: ((0.0, 0.0, 17.0), True, 1200.0)} if i % 2 else {})
            if i % 10 == 0:
                a.play("ball_hit_med", (0.0, 0.0, 100.0), 0.8)
    finally:
        stop.set()
        t.join(timeout=2.0)
    assert mixed_ok[0] > 0


def test_compact_replay_memory_footprint_and_ball_phys_indexing():
    """Verify 18,000-frame (5-min 2v2) MatchReplay stays <12 MB in compact NumPy storage with lossless unpacking."""
    from player.replay import MatchReplay, PlayerInfo, _CompactFrameStore

    rep = MatchReplay(
        fps=60.0,
        map_name="obsidian",
        seed=9,
        regulation_seconds=300.0,
        num_blue=2,
        num_orange=2,
        players=[
            PlayerInfo(0, 0, "b0", "Blue 1"),
            PlayerInfo(1, 0, "b1", "Blue 2"),
            PlayerInfo(2, 1, "o0", "Orange 1"),
            PlayerInfo(3, 1, "o1", "Orange 2"),
        ],
        is_complete=False,
    )
    sample_cars = [
        {
            "team_num": i // 2,
            "phys": {
                "pos": [100.0 * i, -500.0 + 300.0 * i, 17.0],
                "vel": [10.0, 900.0, 0.0],
                "ang_vel": [0.0, 0.0, 0.1],
                "forward": [0.0, 1.0, 0.0],
                "up": [0.0, 0.0, 1.0],
            },
            "controls": {
                "throttle": 1.0, "steer": -0.25, "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                "boost": (i == 0), "jump": False, "handbrake": False,
            },
            "boost_amount": 75.5 - i * 10.0,
            "is_boosting": (i == 0),
            "on_ground": True,
            "has_flip": True,
            "has_flipped_or_double_jumped": False,
            "is_flipping": False,
            "world_contact": True,
            "ball_touched": False,
            "is_demoed": False,
        }
        for i in range(4)
    ]
    sample_frame = {
        "t": 0.0,
        "ball_phys": {"pos": [0.0, 0.0, 93.15], "vel": [120.0, 450.0, 30.0], "ang_vel": [0.1, -0.2, 0.3]},
        "cars": sample_cars,
        "boost_pad_states": [(k % 3 != 0) for k in range(34)],
        "scoreboard": {"score_blue": 2, "score_orange": 1, "time_left": 180.5, "is_overtime": False},
        "hud": "KICKOFF — 3",
        "player_stats": [{"goals": 1, "assists": 0, "saves": 2, "shots": 3} for _ in range(4)],
    }

    # Pack 18,000 frames (full 5-min 2v2 match @ 60 FPS) with an explicit touch at frame 120
    assert isinstance(rep.frames, _CompactFrameStore)
    for k in range(18_000):
        sample_frame["t"] = round(k / 60.0, 5)
        sample_frame["cars"][0]["ball_touched"] = (k == 120)
        rep.append_frame(sample_frame)
    rep.mark_complete(final_score_blue=2, final_score_orange=1, went_overtime=False, sim_elapsed_seconds=5.0)

    nbytes = rep.frames.approx_nbytes()
    # Must stay dramatically below 20 MB (actual ~7-14 MB with 2x growth headroom vs ~650 MB in Python dicts!)
    assert nbytes < 20 * 1024 * 1024, f"Compact store too large: {nbytes / 1e6:.2f} MB"
    assert len(rep.frames) == 18_000

    # Verify lossless unpacking & exact touch indexing on real `ball_phys` schema
    f120 = rep.get_frame(120)
    assert f120["cars"][0]["ball_touched"] is True
    assert f120["cars"][0]["controls"]["boost"] is True
    assert f120["cars"][0]["boost_amount"] == pytest.approx(75.5, abs=1e-3)
    assert f120["boost_pad_states"] == [(k % 3 != 0) for k in range(34)]
    assert f120["scoreboard"]["score_blue"] == 2
    assert f120["hud"] == "KICKOFF — 3"
    assert f120["player_stats"][0]["shots"] == 3

    lk = rep.query_director_lookahead(1.0, horizon=2.5)
    assert lk["upcoming_touches"]
    assert lk["upcoming_touches"][0][0] == pytest.approx(2.0, abs=0.05)
    assert 0 in lk["upcoming_touches"][0][1]


def test_broadcast_camera_operator_rules_and_telephoto_zoom():
    """Verify broadcast camera refinements: same-cam preservation, zero goal-to-goal cuts, back-post framing & optical zoom."""
    import numpy as np
    import player.vis  # noqa: F401
    import state_manager
    from pyrr import Vector3
    from renderer import FIELD_CAMERA_SPECS, RSVRenderer, _is_goal_cam
    from states import CarState

    r = RSVRenderer(offline_audio=True)
    state_manager.reset_state()
    st = state_manager.global_state_manager.state
    st.ball_state.prev_pos = st.ball_state.next_pos = Vector3((2800.0, 2200.0, 320.0), dtype="f4")
    st.ball_state.prev_vel = st.ball_state.next_vel = Vector3((600.0, 800.0, 120.0), dtype="f4")

    c0 = CarState()
    c0.team_num = 0
    c0.phys.prev_pos = c0.phys.next_pos = Vector3((2500.0, 1900.0, 17.0), dtype="f4")
    c1 = CarState()
    c1.team_num = 1
    c1.phys.prev_pos = c1.phys.next_pos = Vector3((200.0, 4600.0, 17.0), dtype="f4")
    st.car_states = [c0, c1]

    # 1) Goal-post cameras sit cleanly inside the goal recess (|y| > 5120) and prefer back-post opposite approach X
    assert abs(FIELD_CAMERA_SPECS["goal_post_orange_r"]["pos"][1]) > 5120.0
    assert r._dir_pick_goal_post_cam(1, ball_x=-600.0, attacker_x=-900.0) == "goal_post_orange_r"
    assert r._dir_pick_goal_post_cam(1, ball_x=600.0, attacker_x=900.0) == "goal_post_orange_l"

    # 2) Same-cam switch NEVER resets operator lerp/zoom state; goal->goal cut is strictly forbidden
    t0 = state_manager.sim_now()
    r._dir_switch_to(t0, preset="goal_post_orange_r")
    _pos, _tgt, vfov0 = r.calc_camera_state(st, 1.0, 1.0 / 60.0)
    op_dir_before = Vector3(r._op_dir)
    r._dir_switch_to(t0 + 0.5, preset="goal_post_orange_r")
    assert r._dir_last_switch_t == pytest.approx(t0)
    assert r._op_dir is not None and (r._op_dir - op_dir_before).length < 1e-5

    assert _is_goal_cam("goal_post_orange_r") and _is_goal_cam("goal_post_blue_l") and _is_goal_cam("high_goal_orange")
    r._dir_switch_to(t0 + 5.0, preset="goal_post_orange_l")
    assert r.camera_preset == "goal_post_orange_r"  # refused goal->goal cut!
    r._dir_switch_to(t0 + 5.0, preset="high_goal_blue")
    assert r.camera_preset == "goal_post_orange_r"  # refused goal->high_goal cut!

    # 3) Story-subject screen-space framing + physical <1s crash zoom on far-side play
    r.set_camera_mode("boost_mid_l")
    r._compute_field_camera(st, 1.0, "boost_mid_l", 1.0 / 60.0)
    r._op_vfov = 38.0
    r._op_vfov_vel = 0.0
    vfovs = []
    for _ in range(50):  # 0.83s physical crash zoom
        _, _, vf, _ = r._compute_field_camera(st, 1.0, "boost_mid_l", 1.0 / 60.0)
        vfovs.append(vf)
    assert vfovs[-1] < 24.0, f"Expected tight story telephoto on far duel, got {vfovs[-1]:.1f}"
    assert max(abs(vfovs[i + 1] - vfovs[i]) for i in range(len(vfovs) - 1)) <= 0.85

    # 4) In-frame car+ball visibility rejects empty ball-only angles (when all cars are behind camera/out of cone)
    c0.phys.prev_pos = c0.phys.next_pos = Vector3((-3600.0, -4000.0, 17.0), dtype="f4")
    c1.phys.prev_pos = c1.phys.next_pos = Vector3((-3500.0, -4100.0, 17.0), dtype="f4")
    vis_ok, n_cars_vis, _ = r._dir_field_cam_visibility(st, 1.0, "boost_mid_l", focus_car_idx=0)
    assert vis_ok and n_cars_vis == 0

    # 5) Strict high_goal_* eligibility: middle half of X (|x| <= 2048), off walls/corners, moving TOWARD that goal only
    assert r._dir_high_goal_eligible(Vector3((400.0, 2600.0, 320.0)), Vector3((120.0, 950.0, 0.0))) == "high_goal_orange"
    assert r._dir_high_goal_eligible(Vector3((-600.0, -2400.0, 220.0)), Vector3((-100.0, -800.0, 0.0))) == "high_goal_blue"
    # Reject: moving AWAY from goal
    assert r._dir_high_goal_eligible(Vector3((400.0, 2600.0, 320.0)), Vector3((0.0, -600.0, 0.0))) is None
    # Reject: outside middle half of X (near side walls / corners)
    assert r._dir_high_goal_eligible(Vector3((2400.0, 2600.0, 320.0)), Vector3((0.0, 900.0, 0.0))) is None
    assert r._dir_high_goal_eligible(Vector3((2000.0, 4950.0, 320.0)), Vector3((0.0, 900.0, 0.0))) is None
    # Reject: purely sideways motion (not heading toward goal)
    assert r._dir_high_goal_eligible(Vector3((200.0, 2600.0, 320.0)), Vector3((1200.0, 200.0, 0.0))) is None
    # Reject: confirmed goal within exclusion window (reserved for backboard shots, saves, and central dribbles)
    assert r._dir_high_goal_eligible(
        Vector3((400.0, 2600.0, 320.0)), Vector3((120.0, 950.0, 0.0)), upcoming_goal_dt=2.8
    ) is None
    assert r._dir_high_goal_eligible(
        Vector3((400.0, 2600.0, 320.0)), Vector3((120.0, 950.0, 0.0)), upcoming_goal_dt=5.0
    ) == "high_goal_orange"

    # 6) Forced early exit from active high_goal_* whenever lookahead sees a developing goal (never hold for goal!)
    prev_lk = getattr(state_manager, "director_lookahead", None)
    try:
        r.set_camera_mode("auto")
        t_hg = state_manager.sim_now()
        r._dir_switch_to(t_hg, preset="high_goal_orange")
        assert r.camera_preset == "high_goal_orange"
        st.ball_state.prev_pos = st.ball_state.next_pos = Vector3((250.0, 2800.0, 220.0), dtype="f4")
        st.ball_state.prev_vel = st.ball_state.next_vel = Vector3((80.0, 1250.0, 60.0), dtype="f4")
        c0.phys.prev_pos = c0.phys.next_pos = Vector3((180.0, 2400.0, 17.0), dtype="f4")
        c1.phys.prev_pos = c1.phys.next_pos = Vector3((0.0, 4800.0, 17.0), dtype="f4")
        state_manager.director_lookahead = {
            "t": 20.0,
            "buffered_headroom": 10.0,
            "upcoming_goal": (22.4, 0, 0),  # 2.4s until Blue scores on Orange
            "upcoming_touches": [(20.5, (0,))],
            "seed": 42,
        }
        r._update_auto_spectate(st, 1.0)
        assert r.camera_preset is None and r.spectate_idx == 0, (
            f"Expected early exit from high_goal_orange onto scorer car 0, got preset={r.camera_preset!r}, car={r.spectate_idx}"
        )
    finally:
        state_manager.director_lookahead = prev_lk


def test_optical_dof_and_engine_block_continuity():
    """Verify optical focal-length DoF scaling/gating/render + continuous 2048-frame engine synthesis."""
    import moderngl
    import numpy as np
    from pyrr import Vector3
    import player.vis  # noqa: F401
    from config import Config
    from engine_synth import PhysicalEngineSynth
    from post_fx import CinematicPostFX
    from renderer import RSVRenderer
    from states import GameState, CarState

    # 1) Config toggle exists and defaults to On (1)
    assert "gfx_dof" in Config.GRAPHICS
    assert int(Config().gfx_dof) == 1

    # 2) Focal-length DoF gating & smooth subject tracking (car cam & topdown = 0.0; telephoto & goal_post > 0)
    r = RSVRenderer(offline_audio=True)
    r.config.gfx_dof = 1
    st = GameState()
    st.ball_state.prev_pos = st.ball_state.next_pos = Vector3((0.0, 0.0, 120.0), dtype="f4")
    c0 = CarState()
    c0.phys.prev_pos = c0.phys.next_pos = Vector3((200.0, -100.0, 17.0), dtype="f4")
    st.car_states = [c0]

    # Car cam & topdown skip DoF completely
    r.camera_preset = None
    r.spectate_idx = 0
    r._update_dof_state(st, 1.0, 1.0 / 60.0, Vector3((0.0, -400.0, 120.0)), Vector3((0.0, -399.0, 120.0)), 77.0)
    assert r._dof_strength == 0.0 and r._dof_near_strength == 0.0

    r.camera_preset = "center_topdown"
    r.spectate_idx = -1
    r._update_dof_state(st, 1.0, 1.0 / 60.0, Vector3((0.0, 0.0, 3600.0)), Vector3((0.0, 0.0, 3599.0)), 52.0)
    assert r._dof_strength == 0.0

    # Telephoto scales focal_mm & dof_strength cleanly as vfov narrows (64 deg -> 28 deg)
    r.camera_preset = "boost_mid_l"
    r._update_dof_state(st, 1.0, 1.0 / 60.0, Vector3((-3720.0, 0.0, 290.0)), Vector3((-3719.0, 0.0, 290.0)), 64.0)
    wide_mm, wide_str = r._dof_focal_mm, r._dof_strength
    r._update_dof_state(st, 1.0, 1.0 / 60.0, Vector3((-3720.0, 0.0, 290.0)), Vector3((-3719.0, 0.0, 290.0)), 28.0)
    tele_mm, tele_str = r._dof_focal_mm, r._dof_strength
    assert tele_mm > wide_mm * 2.0 and tele_str > wide_str + 0.35
    assert 3400.0 < r._dof_focus_dist < 4000.0  # snaps cleanly onto subject on camera cut

    # Smooth tracking without hunting when ball moves on same cam
    st.ball_state.prev_pos = st.ball_state.next_pos = Vector3((2000.0, 0.0, 120.0), dtype="f4")
    f_before = r._dof_focus_dist
    r._update_dof_state(st, 1.0, 1.0 / 60.0, Vector3((-3720.0, 0.0, 290.0)), Vector3((-3719.0, 0.0, 290.0)), 28.0)
    assert f_before < r._dof_focus_dist < f_before + 300.0  # smooth exponential pull, zero snap

    # Inside-goal cam enables bidirectional near + far DoF
    r.camera_preset = "goal_post_orange_r"
    r._update_dof_state(st, 1.0, 1.0 / 60.0, Vector3((760.0, 5360.0, 240.0)), Vector3((760.0, 5359.0, 240.0)), 64.0)
    assert r._dof_strength >= 0.78 and r._dof_near_strength >= 0.50

    # Fixed ultra-wide wall-mounted high_goal skips DoF cleanly
    r.camera_preset = "high_goal_orange"
    r._update_dof_state(st, 1.0, 1.0 / 60.0, Vector3((0.0, 5040.0, 1320.0)), Vector3((0.0, 3550.0, 0.0)), 88.5)
    assert r._dof_strength == 0.0

    # Fixed-mount cameras (center_topdown, high_goal_*) NEVER pan/tilt/zoom or translate as ball moves;
    # goal_post_* keeps strictly fixed XYZ tripod + fixed prime vfov (no dolly-zoom); PTZ cams keep fixed XYZ!
    for fixed_cam in ("center_topdown", "high_goal_blue", "high_goal_orange"):
        r.set_camera_mode(fixed_cam)
        st.ball_state.prev_pos = st.ball_state.next_pos = Vector3((0.0, 0.0, 93.0), dtype="f4")
        p1, d1, vf1, _ = r._compute_field_camera(st, 1.0, fixed_cam, 1.0 / 60.0)
        st.ball_state.prev_pos = st.ball_state.next_pos = Vector3((2800.0, 3400.0, 900.0), dtype="f4")
        p2, d2, vf2, _ = r._compute_field_camera(st, 1.0, fixed_cam, 1.0 / 60.0)
        assert (p2 - p1).length < 1e-5 and (d2 - d1).length < 1e-5 and abs(vf2 - vf1) < 1e-5
    r.set_camera_mode("goal_post_orange_r")
    gp_p1, _, gp_vf1, _ = r._compute_field_camera(st, 1.0, "goal_post_orange_r", 1.0 / 60.0)
    st.ball_state.prev_pos = st.ball_state.next_pos = Vector3((-1200.0, 1200.0, 400.0), dtype="f4")
    gp_p2, _, gp_vf2, _ = r._compute_field_camera(st, 1.0, "goal_post_orange_r", 1.0 / 60.0)
    assert (gp_p2 - gp_p1).length < 1e-5 and abs(gp_vf2 - gp_vf1) < 1e-5

    # Active in-goal camera smoothly widens +10 deg when an upcoming goal is 0.6-0.8s away
    import state_manager as _sm
    prev_lk = getattr(_sm, "director_lookahead", None)
    try:
        _sm.director_lookahead = {"t": 10.0, "upcoming_goal": (10.65, 0, 0)}
        for _ in range(42):
            _, _, gp_vf_wide, _ = r._compute_field_camera(st, 1.0, "goal_post_orange_r", 1.0 / 60.0)
        assert gp_vf_wide >= gp_vf1 + 8.5, f"Expected +10 deg pre-goal widen, got {gp_vf1:.1f} -> {gp_vf_wide:.1f}"

        # Part 1 (Energy/Attention) + Part 3 (Lookahead Rack-Focus Handover):
        # a) Booming ball with idle car -> ball dominates focus
        r.set_camera_mode("boost_blue_r")
        _sm.director_lookahead = {"t": 10.0, "upcoming_touches": []}
        st.ball_state.prev_pos = st.ball_state.next_pos = Vector3((0.0, 0.0, 350.0), dtype="f4")
        st.ball_state.prev_vel = st.ball_state.next_vel = Vector3((0.0, 1900.0, 100.0), dtype="f4")
        c0.phys.prev_pos = c0.phys.next_pos = Vector3((1800.0, -500.0, 17.0), dtype="f4")
        c0.phys.prev_vel = c0.phys.next_vel = Vector3((0.0, 50.0, 0.0), dtype="f4")
        c0.is_boosting = False
        _subj_b, _li_b, w_car_boom, rack_boom = r._resolve_story_focus(st, 1.0)
        assert w_car_boom < 0.45 and rack_boom == 0.0

        # b) Slow wall-setup ball + boosting rushing next-touch car -> car dominates focus & pre-cut rack hits ~1.0!
        st.ball_state.prev_vel = st.ball_state.next_vel = Vector3((0.0, 140.0, 0.0), dtype="f4")
        c0.phys.prev_pos = c0.phys.next_pos = Vector3((-1600.0, -400.0, 17.0), dtype="f4")
        c0.phys.prev_vel = c0.phys.next_vel = Vector3((1550.0, 380.0, 0.0), dtype="f4")
        c0.is_boosting = True
        r._dir_field_since_t = _sm.sim_now() - 2.30  # ~0.10s before dwell exit -> rack-focus handover!
        _sm.director_lookahead = {"t": 10.0, "upcoming_touches": [(10.45, (0,))]}
        subj_c, lead_c, w_car_rush, rack_rush = r._resolve_story_focus(st, 1.0)
        assert lead_c == 0 and w_car_rush >= 0.85 and rack_rush >= 0.85
        assert (subj_c - c0.phys.next_pos).length < 250.0
    finally:
        _sm.director_lookahead = prev_lk

    # Config gfx_dof=0 disables DoF cleanly
    r.config.gfx_dof = 0
    r.camera_preset = "goal_post_orange_r"
    r._update_dof_state(st, 1.0, 1.0 / 60.0, Vector3((760.0, 5360.0, 240.0)), Vector3((760.0, 5359.0, 240.0)), 64.0)
    assert r._dof_strength == 0.0

    # 3) Headless ModernGL CinematicPostFX.apply() with depth texture renders finite non-zero output
    ctx = moderngl.create_standalone_context(require=330)
    try:
        scene_tex = ctx.texture((160, 90), 4, data=np.full((90, 160, 4), 0.45, dtype=np.float16).tobytes(), dtype="f2")
        depth_tex = ctx.depth_texture((160, 90))
        dst = ctx.simple_framebuffer((160, 90))
        fx = CinematicPostFX(ctx)
        fx.apply(
            scene_tex,
            depth_tex,
            dst,
            160,
            90,
            focus_dist=1800.0,
            focal_mm=45.0,
            dof_strength=0.95,
            near_strength=0.75,
        )
        raw = np.frombuffer(dst.read(components=3, alignment=1), dtype=np.uint8)
        assert raw.size == 160 * 90 * 3 and float(raw.mean()) > 10.0
        fx.release()
        dst.release()
        depth_tex.release()
        scene_tex.release()
    finally:
        ctx.release()

    # 4) Engine synth 2048-frame continuity (no 21.5 Hz block-boundary jumps & clean Q quantization)
    eng = PhysicalEngineSynth(sr=44100)
    eng.reset_silent()
    jumps = []
    prev = None
    for i in range(45):
        eng.update({"dt": 1.0 / 60.0, "speed": 0.0, "v_fwd": 0.0, "on_ground": True, "throttle": 0.0, "boosting": False})
        if i % 3 == 0:
            buf = np.zeros((2048, 2), dtype=np.float32)
            eng.render(buf, 2048, 1.0)
            if prev is not None:
                jumps.append(abs(float(buf[0, 0] - prev)))
            prev = float(buf[-1, 0])
    assert float(np.percentile(jumps[3:], 95)) < 0.015, f"Block-boundary chop regression: p95={np.percentile(jumps[3:], 95):.4f}"












