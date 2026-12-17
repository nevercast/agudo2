"""Unit tests for the automated RLBot v5 CLI match & replay runner."""
from __future__ import annotations

import json
import os
import sys
import tomllib
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
GEN5_BOT_SRC = REPO_ROOT / "rlbot_bots" / "agudo2_gen5" / "src"
CHECKPOINT_26_INOC = REPO_ROOT / "runs" / "tier2_ablations" / "checkpoints" / "t2_26_inoc"

from scripts.run_rlbot_v5_match import (  # noqa: E402
    build_match_toml,
    check_memory_pressure,
    extract_actor_weights,
    find_new_replays,
    is_rocket_league_running,
    main,
    parse_participant_spec,
    resolve_server_path,
    run_match,
    snapshot_replays,
)


def _import_actor_loader():
    sys.path.insert(0, str(GEN5_BOT_SRC))
    try:
        from model import EntityTxActor, load_actor
    finally:
        if str(GEN5_BOT_SRC) in sys.path:
            sys.path.remove(str(GEN5_BOT_SRC))
    return EntityTxActor, load_actor


def test_build_match_toml_roundtrip() -> None:
    toml_text = build_match_toml(
        [
            {"team": 0, "type": "RLBot", "config_file": "C:\\bots\\agudo.toml", "auto_start": True},
            {"team": 1, "type": "Psyonix", "skill": "AllStar"},
        ],
        launcher="Steam",
        game_mode="Hoops",
        game_map_upk="HoopsStadium_P",
        auto_save_replay=True,
        match_length="FiveMinutes",
        max_score="ThreeGoals",
    )
    parsed = tomllib.loads(toml_text)
    assert parsed["rlbot"]["launcher"] == "Steam"
    assert parsed["match"]["game_mode"] == "Hoops"
    assert parsed["match"]["game_map_upk"] == "HoopsStadium_P"
    assert parsed["match"]["auto_save_replay"] is True
    assert parsed["mutators"]["match_length"] == "FiveMinutes"
    assert parsed["mutators"]["max_score"] == "ThreeGoals"
    assert len(parsed["cars"]) == 2
    assert parsed["cars"][0]["team"] == 0
    assert parsed["cars"][1]["type"] == "Psyonix"
    assert parsed["cars"][1]["skill"] == "AllStar"


def test_extract_actor_weights_strips_prefix_and_loads(tmp_path: Path) -> None:
    EntityTxActor, load_actor = _import_actor_loader()
    ref_actor = EntityTxActor()
    raw_sd = {f"_orig_mod.{k}": v.clone() for k, v in ref_actor.state_dict().items()}
    raw_sd["critic_trunk.weight"] = torch.zeros(4, 4)
    raw_sd["aux_head.bias"] = torch.zeros(4)

    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    torch.save(raw_sd, bundle_dir / "weights.pt")

    out_pt = tmp_path / "actor_only.pt"
    extract_actor_weights(bundle_dir, out_pt)

    extracted = torch.load(out_pt, map_location="cpu", weights_only=True)
    assert set(extracted.keys()) == set(ref_actor.state_dict().keys())
    loaded = load_actor(out_pt, device="cpu")
    assert loaded.training is False


def test_extract_actor_weights_from_real_16b_bundle(tmp_path: Path) -> None:
    if not (CHECKPOINT_26_INOC / "weights.pt").is_file():
        pytest.skip("16B bundle not present locally")
    EntityTxActor, load_actor = _import_actor_loader()
    out_pt = tmp_path / "actor_16b.pt"
    extract_actor_weights(CHECKPOINT_26_INOC, out_pt)
    extracted = torch.load(out_pt, map_location="cpu", weights_only=True)
    assert len(extracted) == len(EntityTxActor().state_dict())
    loaded = load_actor(out_pt, device="cpu")
    assert loaded is not None


def test_parse_participant_specs(tmp_path: Path) -> None:
    bot_toml = REPO_ROOT / "rlbot_bots" / "agudo2_gen5" / "exp" / "bot.toml"
    py_exe = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    if not py_exe.is_file():
        py_exe = Path(sys.executable)

    c_psyonix = parse_participant_spec("psyonix:pro", 1, 0, tmp_path, py_exe)
    assert c_psyonix == {"team": 1, "type": "Psyonix", "skill": "Pro"}

    c_human = parse_participant_spec("human", 0, 0, tmp_path, py_exe)
    assert c_human == {"team": 0, "type": "Human"}

    c_bot = parse_participant_spec(f"bot:{bot_toml}", 0, 0, tmp_path, py_exe, use_repo_venv=True)
    staged = tomllib.loads(Path(c_bot["config_file"]).read_text(encoding="utf-8"))
    assert str(py_exe) in staged["settings"]["run_command"]
    assert "actor_weights.pt" in staged["settings"]["run_command"]


def test_find_new_replays_detects_only_new(tmp_path: Path) -> None:
    old_r = tmp_path / "old.replay"
    old_r.write_bytes(b"old-data")
    before = snapshot_replays(tmp_path)

    new_r = tmp_path / "new.replay"
    new_r.write_bytes(b"new-replay-bytes")
    assert find_new_replays(tmp_path, before) == [new_r.resolve()]


def test_check_memory_pressure_reports_positive_headroom() -> None:
    ok, stats = check_memory_pressure(0.1)
    assert ok is True
    assert stats["free_phys_gb"] > 0.0
    assert stats["free_commit_gb"] > 0.0


def _resolve_or_stub_server(tmp_path: Path) -> str:
    try:
        return str(resolve_server_path(None))
    except FileNotFoundError:
        stub = tmp_path / ("RLBotServer.exe" if os.name == "nt" else "RLBotServer")
        stub.write_bytes(b"")
        return str(stub)


def test_cli_dry_run_ckpt_and_psyonix(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    srv_arg = _resolve_or_stub_server(tmp_path)
    if not (CHECKPOINT_26_INOC / "weights.pt").is_file():
        pytest.skip("16B bundle not present locally")

    rc = main(
        [
            "--blue",
            f"ckpt:{CHECKPOINT_26_INOC}",
            "--orange",
            "psyonix:AllStar",
            "--server-path",
            srv_arg,
            "--auto-save-replay",
            "--dry-run",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert payload["dry_run"] is True
    assert payload["auto_save_replay"] is True
    assert tomllib.loads(payload["match_toml"])["match"]["skip_replays"] is False
    assert len(payload["cars"]) == 2


def test_cli_skip_replays_default_and_conflict_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    srv_arg = _resolve_or_stub_server(tmp_path)
    rc_no_save = main(
        [
            "--blue",
            "psyonix:Pro",
            "--orange",
            "psyonix:AllStar",
            "--server-path",
            srv_arg,
            "--no-auto-save-replay",
            "--dry-run",
        ]
    )
    assert rc_no_save == 0
    cap_no_save = capsys.readouterr()
    assert cap_no_save.err == ""
    assert tomllib.loads(json.loads(cap_no_save.out)["match_toml"])["match"]["skip_replays"] is True

    rc_conflict = main(
        [
            "--blue",
            "psyonix:Pro",
            "--orange",
            "psyonix:AllStar",
            "--server-path",
            srv_arg,
            "--auto-save-replay",
            "--skip-replays",
            "--dry-run",
        ]
    )
    assert rc_conflict == 0
    cap_conflict = capsys.readouterr()
    assert "?noreplay" in cap_conflict.err
    assert tomllib.loads(json.loads(cap_conflict.out)["match_toml"])["match"]["skip_replays"] is True


def test_staged_bot_run_command_avoids_spurious_quotes(tmp_path: Path) -> None:
    if not (CHECKPOINT_26_INOC / "weights.pt").is_file():
        pytest.skip("16B bundle not present locally")
    py_exe = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    if not py_exe.is_file():
        py_exe = Path(sys.executable)
    car = parse_participant_spec(f"ckpt:{CHECKPOINT_26_INOC}", 0, 0, tmp_path, py_exe)
    staged = tomllib.loads(Path(car["config_file"]).read_text(encoding="utf-8"))
    run_cmd = staged["settings"]["run_command"]
    if " " not in str(py_exe):
        assert not run_cmd.startswith('"')


def test_run_match_exits_early_if_rl_dies_and_ignores_tempdir_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tempfile as _tempfile
    import types
    import rlbot.managers

    srv_arg = _resolve_or_stub_server(tmp_path)
    alive_states = iter([True, False])

    class FakeMatchManager:
        def __init__(self, rlbot_server_path=None):
            self.packet = None

        def start_match(self, *args, **kwargs):
            return None

        def shut_down(self, use_force_if_necessary=True):
            return None

        def disconnect(self):
            return None

    monkeypatch.setattr(rlbot.managers, "MatchManager", FakeMatchManager)
    monkeypatch.setattr("scripts.run_rlbot_v5_match.is_rocket_league_running", lambda: next(alive_states, False))
    monkeypatch.setattr("scripts.run_rlbot_v5_match.terminate_rocket_league", lambda: [])
    monkeypatch.setattr("scripts.run_rlbot_v5_match.time.sleep", lambda _s: None)

    orig_tempdir = _tempfile.TemporaryDirectory

    class LockedTempDir(orig_tempdir):
        def __init__(self, *args, **kwargs):
            assert kwargs.get("ignore_cleanup_errors") is True
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(_tempfile, "TemporaryDirectory", LockedTempDir)

    args = types.SimpleNamespace(
        server_path=srv_arg,
        demos_dir=str(tmp_path),
        replay_out_dir=None,
        python_exe=None,
        use_repo_venv=True,
        skip_replays=True,
        auto_save_replay=False,
        blue=["psyonix:Pro"],
        orange=["psyonix:AllStar"],
        launcher="Steam",
        launcher_arg="",
        mode="Soccar",
        map="Stadium_P",
        start_without_countdown=False,
        match_length="FiveMinutes",
        max_score="Unlimited",
        dry_run=False,
        timeout_seconds=120.0,
        min_free_virt_gb=0.0,
        replay_wait_seconds=0.0,
        keep_rl_open=True,
    )
    res = run_match(args)
    assert res["end_reason"] == "rocket_league_exited"
    assert isinstance(is_rocket_league_running(), bool)


def test_blue_name_loadout_override_and_nexto_v5_wrapper(tmp_path: Path) -> None:
    bot_toml = REPO_ROOT / "rlbot_bots" / "nexto_v5" / "bot.toml"
    assert bot_toml.is_file()
    parsed = tomllib.loads(bot_toml.read_text(encoding="utf-8"))
    assert parsed["settings"]["name"] == "Nexto"

    custom_loadout = tmp_path / "fennec.toml"
    custom_loadout.write_text("[blue_loadout]\ncar_id = 4284\n", encoding="utf-8")

    py_exe = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    if not py_exe.is_file():
        py_exe = Path(sys.executable)

    staged = parse_participant_spec(
        f"bot:{bot_toml}",
        0,
        0,
        tmp_path,
        py_exe,
        bot_name="Agudo",
        loadout_file=custom_loadout,
    )
    staged_cfg = tomllib.loads(Path(staged["config_file"]).read_text(encoding="utf-8"))
    assert staged_cfg["settings"]["name"] == "Agudo"
    assert staged_cfg["settings"]["loadout_file"] == str(custom_loadout.resolve())

    nexto_pt = REPO_ROOT / "third_party_bots" / "nexto" / "nexto-model.pt"
    if nexto_pt.is_file():
        nexto_src = REPO_ROOT / "rlbot_bots" / "nexto_v5"
        sys.path.insert(0, str(nexto_src))
        try:
            from bot import NextoV5Bot  # type: ignore
            from rlbot.flat import AirState, BallInfo, BoxShape, ControllerState, GamePacket, MatchInfo, MatchPhase, Physics, PlayerInfo, Rotator, Vector3  # noqa: E402
        finally:
            if str(nexto_src) in sys.path:
                sys.path.remove(str(nexto_src))

        nb = NextoV5Bot(weights_path=nexto_pt, default_agent_id="nexto/v2")
        nb._actor = torch.jit.load(str(nexto_pt), map_location="cpu")
        nb._actor.eval()
        nb.index = 0
        pkt = GamePacket(
            players=[
                PlayerInfo(
                    physics=Physics(
                        location=Vector3(0.0, -2000.0, 17.0),
                        velocity=Vector3(0.0, 500.0, 0.0),
                        rotation=Rotator(0.0, 1.57, 0.0),
                        angular_velocity=Vector3(0.0, 0.0, 0.0),
                    ),
                    air_state=AirState.OnGround,
                    boost=33,
                    team=0,
                ),
                PlayerInfo(
                    physics=Physics(
                        location=Vector3(0.0, 2000.0, 17.0),
                        velocity=Vector3(0.0, -500.0, 0.0),
                        rotation=Rotator(0.0, -1.57, 0.0),
                        angular_velocity=Vector3(0.0, 0.0, 0.0),
                    ),
                    air_state=AirState.OnGround,
                    boost=33,
                    team=1,
                ),
            ],
            balls=[BallInfo(physics=Physics(location=Vector3(0.0, 0.0, 93.15)), shape=BoxShape())],
            match_info=MatchInfo(match_phase=MatchPhase.Active, frame_num=10),
        )
        ctrl = nb.get_output(pkt)
        assert isinstance(ctrl, ControllerState)
        assert nb._next_decision_frame == 18


def test_obs_record_dry_run_sets_never_show_and_backend(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    srv_arg = _resolve_or_stub_server(tmp_path)
    out_mp4 = tmp_path / "showcase.mp4"
    rc = main(
        [
            "--blue",
            "psyonix:AllStar",
            "--orange",
            "psyonix:Pro",
            "--server-path",
            srv_arg,
            "--record-mp4",
            str(out_mp4),
            "--hide-spectator-bar",
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["record_backend"] == "obs"
    assert payload["record_mp4"] == str(out_mp4.resolve())
    assert 'performance_monitor = "NeverShow"' in payload["match_toml"]
