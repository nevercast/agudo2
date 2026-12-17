"""Automated RLBot v5 CLI match runner with auto-save replay and teardown.

Supports running Rocket League matches against Psyonix bots, standalone RLBot
agent ``bot.toml`` configs, or directly against agudo2 checkpoint bundles
(``ckpt:<bundle_dir_or_weights.pt>``), waiting for ``MatchPhase.Ended`` and
`.replay` flush before cleanly shutting down ``RLBotServer`` and Rocket League.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any

import psutil
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PYTHON_EXE = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
DEFAULT_AGUDO_BOT_PY = REPO_ROOT / "rlbot_bots" / "agudo2_gen5" / "src" / "bot.py"
DEFAULT_LOADOUT_TOML = REPO_ROOT / "rlbot_bots" / "agudo2_gen5" / "exp" / "loadout.toml"
DEFAULT_DEMOS_DIR = Path.home() / "Documents" / "My Games" / "Rocket League" / "TAGame" / "Demos"

VALID_LAUNCHERS = ("Steam", "Epic", "Custom", "NoLaunch")
VALID_MODES = ("Soccar", "Soccer", "Hoops", "Dropshot", "Snowday", "Rumble", "Heatseeker", "Gridiron", "Knockout")
VALID_MATCH_LENGTHS = ("FiveMinutes", "TenMinutes", "TwentyMinutes", "Unlimited")
VALID_MAX_SCORES = (
    "Unlimited",
    "OneGoal",
    "ThreeGoals",
    "FiveGoals",
    "SevenGoals",
    "TenGoals",
    "TwentyGoals",
    "ThirtyGoals",
    "FortyGoals",
    "FiftyGoals",
    "SixtyGoals",
    "SeventyGoals",
    "EightyGoals",
    "NinetyGoals",
    "HundredGoals",
    "OneHundredFiftyOneGoals",
)
PSYONIX_SKILLS = {
    "beginner": "Beginner",
    "rookie": "Rookie",
    "pro": "Pro",
    "allstar": "AllStar",
}

_ACTOR_PREFIXES = ("actor_trunk.", "actor_head.")


def _toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _toml_val(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    return _toml_str(str(value))


def resolve_server_path(server_path: str | Path | None = None) -> Path:
    """Locate ``RLBotServer.exe`` from an explicit path, CWD, or ``%LOCALAPPDATA%``."""
    exe_name = "RLBotServer.exe" if os.name == "nt" else "RLBotServer"
    if server_path is not None:
        p = Path(server_path)
        if p.is_dir():
            p = p / exe_name
        if p.is_file():
            return p
        raise FileNotFoundError(f"RLBotServer not found at {p}")

    local_app = os.environ.get("LOCALAPPDATA")
    candidates = [Path.cwd() / exe_name]
    if local_app:
        candidates.append(Path(local_app) / "RLBot5" / "bin" / exe_name)
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Unable to locate RLBotServer. Checked: " + ", ".join(str(c) for c in candidates)
    )


def _resolve_weights_input(target: Path) -> Path:
    if target.is_dir():
        for name in ("actor_weights.pt", "weights.pt"):
            cand = target / name
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"No actor_weights.pt or weights.pt found in {target}")
    if target.is_file():
        return target
    raise FileNotFoundError(f"Weights file or bundle directory not found: {target}")


def extract_actor_weights(weights_or_bundle: str | Path, out_path: Path) -> Path:
    """Extract actor-only ``EntityTxActor`` weights from a checkpoint bundle or ``.pt``."""
    src = _resolve_weights_input(Path(weights_or_bundle))
    raw = torch.load(str(src), map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        raw = raw["state_dict"]
    if not isinstance(raw, dict):
        raise ValueError(f"Expected state_dict mapping in {src}, got {type(raw).__name__}")

    actor_sd: dict[str, torch.Tensor] = {}
    for key, val in raw.items():
        clean_key = key[10:] if key.startswith("_orig_mod.") else key
        if clean_key.startswith(_ACTOR_PREFIXES):
            actor_sd[clean_key] = val.detach().cpu() if isinstance(val, torch.Tensor) else val

    if not actor_sd:
        raise ValueError(f"No actor_trunk.*/actor_head.* weights found in {src}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(actor_sd, str(out_path))
    return out_path


def _format_cmd_tokens(tokens: list[str]) -> str:
    """Format run_command tokens without spurious quotes that break Windows cmd.exe /c."""
    return " ".join(f'"{t}"' if (" " in t or "\t" in t) else t for t in tokens)


def _rewrite_run_command(
    run_cmd: str,
    bot_dir: Path,
    python_exe: Path,
    use_repo_venv: bool,
) -> str:
    """Resolve relative script/weights paths cleanly and swap missing venvs for repo Python."""
    tokens = shlex.split(run_cmd, posix=False)
    if not tokens:
        return run_cmd

    stripped = [t.strip('"').strip("'") for t in tokens]
    first_lower = stripped[0].lower()
    is_python_token = "python" in Path(first_lower).name
    if is_python_token:
        raw_py = Path(stripped[0])
        resolved_py = raw_py if raw_py.is_absolute() else (bot_dir / raw_py)
        if use_repo_venv and (not resolved_py.is_file()) and python_exe.is_file():
            stripped[0] = str(python_exe)
        elif resolved_py.is_file():
            stripped[0] = str(resolved_py.resolve())

    rewritten: list[str] = []
    expect_weights_arg = False
    for idx, tok in enumerate(stripped):
        if expect_weights_arg:
            p = Path(tok)
            if not p.is_absolute():
                cand = (bot_dir / p).resolve()
                tok = str(cand) if cand.exists() else tok
            expect_weights_arg = False
        elif idx == 1 and tok.endswith(".py"):
            p = Path(tok)
            if not p.is_absolute():
                cand = (bot_dir / p).resolve()
                tok = str(cand) if cand.exists() else tok
        elif tok == "--weights":
            expect_weights_arg = True
        rewritten.append(tok)
    return _format_cmd_tokens(rewritten)


def _format_agent_toml(settings: dict[str, Any], details: dict[str, Any] | None = None) -> str:
    lines = ["#:schema https://rlbot.org/schemas/agent.json", "", "[settings]"]
    for k, v in settings.items():
        if v is not None:
            lines.append(f"{k} = {_toml_val(v)}")
    if details:
        lines.extend(["", "[details]"])
        for k, v in details.items():
            if v is not None:
                lines.append(f"{k} = {_toml_val(v)}")
    lines.append("")
    return "\n".join(lines)


def _stage_existing_bot_toml(
    toml_path: Path,
    team: int,
    slot_idx: int,
    work_dir: Path,
    python_exe: Path,
    use_repo_venv: bool,
    *,
    bot_name: str | None = None,
    loadout_file: Path | None = None,
) -> dict[str, Any]:
    with toml_path.open("rb") as f:
        data = tomllib.load(f)
    settings = dict(data.get("settings", {}))
    details = dict(data.get("details", {})) if isinstance(data.get("details"), dict) else None
    bot_dir = toml_path.parent.resolve()

    if bot_name:
        settings["name"] = str(bot_name)

    for key in ("loadout_file", "logo_file"):
        val = settings.get(key)
        if isinstance(val, str) and val.strip():
            p = Path(val)
            if not p.is_absolute():
                cand = (bot_dir / p).resolve()
                if cand.exists():
                    settings[key] = str(cand)

    if loadout_file is not None:
        settings["loadout_file"] = str(loadout_file.resolve())

    if isinstance(settings.get("run_command"), str):
        settings["run_command"] = _rewrite_run_command(
            settings["run_command"], bot_dir, python_exe, use_repo_venv
        )

    staged_path = work_dir / f"bot_t{team}_{slot_idx}.toml"
    staged_path.write_text(_format_agent_toml(settings, details), encoding="utf-8")
    return {
        "team": team,
        "type": "RLBot",
        "config_file": str(staged_path),
        "auto_start": True,
    }


def _stage_checkpoint_bot(
    ckpt_target: Path,
    team: int,
    slot_idx: int,
    work_dir: Path,
    python_exe: Path,
    *,
    bot_name: str | None = None,
    loadout_file: Path | None = None,
) -> dict[str, Any]:
    if not python_exe.is_file():
        raise FileNotFoundError(f"Python executable not found: {python_exe}")
    if not DEFAULT_AGUDO_BOT_PY.is_file():
        raise FileNotFoundError(f"Agudo RLBot v5 entrypoint not found: {DEFAULT_AGUDO_BOT_PY}")

    weights_out = work_dir / f"actor_weights_t{team}_{slot_idx}.pt"
    extract_actor_weights(ckpt_target, weights_out)

    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", ckpt_target.stem).strip("_") or f"t{team}_{slot_idx}"
    agent_id = f"agudo2/{slug}_{team}_{slot_idx}"
    resolved_name = str(bot_name) if bot_name else f"Agudo2 ({ckpt_target.name})"
    resolved_loadout = (
        str(loadout_file.resolve())
        if loadout_file is not None
        else (str(DEFAULT_LOADOUT_TOML) if DEFAULT_LOADOUT_TOML.is_file() else "")
    )
    settings: dict[str, Any] = {
        "agent_id": agent_id,
        "name": resolved_name,
        "loadout_file": resolved_loadout,
        "run_command": _format_cmd_tokens(
            [
                str(python_exe),
                str(DEFAULT_AGUDO_BOT_PY),
                "--weights",
                str(weights_out),
                "--agent-id",
                agent_id,
            ]
        ),
        "logo_file": "",
    }
    staged_path = work_dir / f"bot_t{team}_{slot_idx}.toml"
    staged_path.write_text(
        _format_agent_toml(
            settings,
            {"developer": "Agudo", "language": "Python", "tags": ["1v1", "2v2", "3v3"]},
        ),
        encoding="utf-8",
    )
    return {
        "team": team,
        "type": "RLBot",
        "config_file": str(staged_path),
        "auto_start": True,
    }


def parse_participant_spec(
    spec: str,
    team: int,
    slot_idx: int,
    work_dir: Path,
    python_exe: Path,
    use_repo_venv: bool = True,
    *,
    bot_name: str | None = None,
    loadout_file: Path | None = None,
) -> dict[str, Any]:
    """Convert a CLI participant spec into a ``[[cars]]`` entry."""
    raw = spec.strip()
    lower = raw.lower()

    if lower == "human":
        return {"team": team, "type": "Human"}

    if lower == "psyonix" or lower.startswith("psyonix:"):
        skill_key = lower.split(":", 1)[1].strip() if ":" in lower else "allstar"
        if skill_key not in PSYONIX_SKILLS:
            raise ValueError(f"Unknown Psyonix skill '{skill_key}'; expected {list(PSYONIX_SKILLS)}")
        return {"team": team, "type": "Psyonix", "skill": PSYONIX_SKILLS[skill_key]}

    if lower.startswith("bot:"):
        raw = raw[4:].strip()
    elif lower.startswith("ckpt:"):
        return _stage_checkpoint_bot(
            Path(raw[5:].strip()),
            team,
            slot_idx,
            work_dir,
            python_exe,
            bot_name=bot_name,
            loadout_file=loadout_file,
        )

    candidate = Path(raw)
    if candidate.suffix.lower() == ".toml":
        if not candidate.is_file():
            raise FileNotFoundError(f"Bot config not found: {candidate}")
        return _stage_existing_bot_toml(
            candidate,
            team,
            slot_idx,
            work_dir,
            python_exe,
            use_repo_venv,
            bot_name=bot_name,
            loadout_file=loadout_file,
        )

    if candidate.is_dir() or candidate.suffix.lower() == ".pt":
        return _stage_checkpoint_bot(
            candidate,
            team,
            slot_idx,
            work_dir,
            python_exe,
            bot_name=bot_name,
            loadout_file=loadout_file,
        )

    raise ValueError(
        f"Unrecognized participant '{spec}'. Use psyonix[:skill], human, bot:<path.toml>, or ckpt:<path>."
    )


def build_match_toml(
    cars: list[dict[str, Any]],
    *,
    launcher: str = "Steam",
    launcher_arg: str = "",
    game_mode: str = "Soccar",
    game_map_upk: str = "Stadium_P",
    skip_replays: bool | None = None,
    start_without_countdown: bool = False,
    auto_save_replay: bool = True,
    match_length: str = "FiveMinutes",
    max_score: str = "Unlimited",
    existing_match_behavior: str = "Restart",
) -> str:
    """Serialize a complete RLBot v5.0.1 ``match.toml`` string and verify TOML syntax."""
    effective_skip = (not auto_save_replay) if skip_replays is None else bool(skip_replays)
    lines = ["#:schema https://rlbot.org/schemas/match.json", "", "[rlbot]"]
    lines.append(f"launcher = {_toml_str(launcher)}")
    if launcher_arg:
        lines.append(f"launcher_arg = {_toml_str(launcher_arg)}")
    lines.extend([
        "auto_start_agents = true",
        "wait_for_agents = true",
        'performance_monitor = "ShowWhenSuboptimal"',
        "",
        "[match]",
        f"game_mode = {_toml_str(game_mode)}",
        f"game_map_upk = {_toml_str(game_map_upk)}",
        f"skip_replays = {_toml_val(effective_skip)}",
        f"start_without_countdown = {_toml_val(start_without_countdown)}",
        f"existing_match_behavior = {_toml_str(existing_match_behavior)}",
        'enable_rendering = "OffByDefault"',
        "enable_state_setting = true",
        f"auto_save_replay = {_toml_val(auto_save_replay)}",
        "freeplay = false",
        "",
        "[mutators]",
        f"match_length = {_toml_str(match_length)}",
        f"max_score = {_toml_str(max_score)}",
    ])

    for car in cars:
        lines.extend(["", "[[cars]]"])
        for key in ("team", "type", "skill", "config_file", "auto_start", "name", "loadout_file"):
            if key in car and car[key] is not None:
                lines.append(f"{key} = {_toml_val(car[key])}")

    text = "\n".join(lines) + "\n"
    tomllib.loads(text)
    return text


def snapshot_replays(demos_dir: Path) -> dict[Path, tuple[int, float]]:
    if not demos_dir.is_dir():
        return {}
    snap: dict[Path, tuple[int, float]] = {}
    for p in demos_dir.glob("*.replay"):
        try:
            st = p.stat()
            snap[p.resolve()] = (int(st.st_size), float(st.st_mtime))
        except OSError:
            continue
    return snap


def find_new_replays(demos_dir: Path, before: dict[Path, tuple[int, float]]) -> list[Path]:
    """Return newly created or modified ``.replay`` files compared with ``before``."""
    after = snapshot_replays(demos_dir)
    created = [
        p for p, sig in after.items()
        if p not in before or sig[0] != before[p][0] or sig[1] > before[p][1]
    ]
    return sorted(created, key=lambda p: after[p][1])


def wait_for_replays(
    demos_dir: Path,
    before: dict[Path, tuple[int, float]],
    wait_seconds: float,
) -> list[Path]:
    """Poll until new ``.replay`` files appear and remain size-stable for >= 1.0 s."""
    deadline = time.monotonic() + max(0.0, wait_seconds)
    last_sizes: dict[Path, int] = {}
    stable_since: dict[Path, float] = {}
    while True:
        found = find_new_replays(demos_dir, before)
        now = time.monotonic()
        ready: list[Path] = []
        for p in found:
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if sz <= 0:
                continue
            if last_sizes.get(p) == sz:
                if now - stable_since.get(p, now) >= 1.0:
                    ready.append(p)
            else:
                last_sizes[p] = sz
                stable_since[p] = now
        if ready or now >= deadline:
            return ready or found
        time.sleep(0.5)


def _windows_free_commit_bytes() -> int | None:
    if os.name != "nt":
        return None
    import ctypes

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return int(status.ullAvailPageFile)
    return None


def check_memory_pressure(min_free_virt_gb: float) -> tuple[bool, dict[str, float]]:
    """Check whether Windows virtual commit / physical memory has safe headroom."""
    vm = psutil.virtual_memory()
    free_phys_gb = float(vm.available) / (1024.0 ** 3)
    win_avail = _windows_free_commit_bytes()
    if win_avail is not None:
        free_commit_gb = float(win_avail) / (1024.0 ** 3)
    else:
        sm = psutil.swap_memory()
        free_commit_gb = float(sm.free) / (1024.0 ** 3) if sm.total > 0 else free_phys_gb
    ok = (min_free_virt_gb <= 0.0) or (free_commit_gb >= min_free_virt_gb)
    return ok, {
        "free_phys_gb": round(free_phys_gb, 2),
        "free_commit_gb": round(free_commit_gb, 2),
        "mem_percent": round(float(vm.percent), 1),
    }


def _iter_rocket_league_procs() -> list[psutil.Process]:
    """Return active ``RocketLeague.exe`` processes."""
    procs: list[psutil.Process] = []
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if name in ("rocketleague.exe", "rocketleague"):
                procs.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return procs


def is_rocket_league_running() -> bool:
    """Return True if any ``RocketLeague.exe`` process is alive."""
    return bool(_iter_rocket_league_procs())


def terminate_rocket_league(wait_seconds: float = 5.0) -> list[int]:
    """Gracefully terminate ``RocketLeague.exe`` (then force-kill stragglers)."""
    killed: list[int] = []
    targets: list[psutil.Process] = []
    for proc in _iter_rocket_league_procs():
        try:
            proc.terminate()
            targets.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    gone, alive = psutil.wait_procs(targets, timeout=wait_seconds)
    killed.extend(p.pid for p in gone)
    for proc in alive:
        try:
            proc.kill()
            killed.append(proc.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return killed


def _copy_replays(replays: list[Path], out_dir: Path | None) -> list[str]:
    if out_dir is None or not replays:
        return [str(p) for p in replays]
    out_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for src in replays:
        dst = out_dir / src.name
        shutil.copy2(src, dst)
        copied.append(str(dst))
    return copied


def resolve_skip_replays(skip_replays: bool | None, auto_save_replay: bool) -> bool:
    """Default skip_replays=False when saving replays because ?noreplay disables .replay recording."""
    if skip_replays is None:
        return not auto_save_replay
    if skip_replays and auto_save_replay:
        print(
            "WARNING: --skip-replays passes ?noreplay to Rocket League, which disables "
            "in-engine .replay saving even with --auto-save-replay.",
            file=sys.stderr,
        )
    return bool(skip_replays)


def run_match(args: argparse.Namespace) -> dict[str, Any]:
    """Stage config, run one RLBot v5 match, collect replays, and tear down cleanly."""
    server_path = resolve_server_path(args.server_path)
    demos_dir = Path(args.demos_dir)
    out_dir = Path(args.replay_out_dir) if args.replay_out_dir else None
    python_exe = Path(args.python_exe) if args.python_exe else (
        DEFAULT_PYTHON_EXE if DEFAULT_PYTHON_EXE.is_file() else Path(sys.executable)
    )
    skip_replays = resolve_skip_replays(args.skip_replays, bool(args.auto_save_replay))

    blue_loadout = Path(args.blue_loadout) if getattr(args, "blue_loadout", None) else None
    orange_loadout = Path(args.orange_loadout) if getattr(args, "orange_loadout", None) else None
    blue_name = getattr(args, "blue_name", None)
    orange_name = getattr(args, "orange_name", None)
    if blue_loadout is not None and not blue_loadout.is_file():
        raise FileNotFoundError(f"Blue loadout not found: {blue_loadout}")
    if orange_loadout is not None and not orange_loadout.is_file():
        raise FileNotFoundError(f"Orange loadout not found: {orange_loadout}")

    with tempfile.TemporaryDirectory(prefix="agudo_rlbot_v5_", ignore_cleanup_errors=True) as tmp:
        work_dir = Path(tmp)
        cars: list[dict[str, Any]] = []
        for idx, spec in enumerate(args.blue):
            cars.append(
                parse_participant_spec(
                    spec,
                    0,
                    idx,
                    work_dir,
                    python_exe,
                    args.use_repo_venv,
                    bot_name=blue_name,
                    loadout_file=blue_loadout,
                )
            )
        for idx, spec in enumerate(args.orange):
            cars.append(
                parse_participant_spec(
                    spec,
                    1,
                    idx,
                    work_dir,
                    python_exe,
                    args.use_repo_venv,
                    bot_name=orange_name,
                    loadout_file=orange_loadout,
                )
            )

        match_toml_str = build_match_toml(
            cars,
            launcher=args.launcher,
            launcher_arg=args.launcher_arg,
            game_mode=args.mode,
            game_map_upk=args.map,
            skip_replays=skip_replays,
            start_without_countdown=args.start_without_countdown,
            auto_save_replay=args.auto_save_replay,
            match_length=args.match_length,
            max_score=args.max_score,
        )
        match_toml_path = work_dir / "match.toml"
        match_toml_path.write_text(match_toml_str, encoding="utf-8")

        if args.dry_run:
            return {
                "dry_run": True,
                "server_path": str(server_path),
                "match_toml": match_toml_str,
                "cars": cars,
                "demos_dir": str(demos_dir),
                "auto_save_replay": args.auto_save_replay,
            }

        from rlbot import flat
        from rlbot.managers import MatchManager

        before_replays = snapshot_replays(demos_dir)
        manager = MatchManager(rlbot_server_path=server_path)
        t_start = time.monotonic()
        end_reason = "completed"
        final_scores: list[int] = [0, 0]
        mem_warn: dict[str, float] | None = None

        try:
            manager.start_match(match_toml_path, wait_for_start=True, ensure_server_started=True)
            deadline = time.monotonic() + float(args.timeout_seconds)
            saw_rl_alive = False
            while True:
                pkt = manager.packet
                if pkt is not None:
                    saw_rl_alive = True
                    teams = getattr(pkt, "teams", None) or []
                    if len(teams) >= 2:
                        final_scores = [int(teams[0].score), int(teams[1].score)]
                    if pkt.match_info.match_phase == flat.MatchPhase.Ended:
                        end_reason = "match_ended"
                        break
                rl_alive = is_rocket_league_running()
                if rl_alive:
                    saw_rl_alive = True
                elif saw_rl_alive:
                    end_reason = "rocket_league_exited"
                    break
                ok, mem_stats = check_memory_pressure(float(args.min_free_virt_gb))
                if not ok:
                    end_reason = "memory_pressure_abort"
                    mem_warn = mem_stats
                    break
                if time.monotonic() >= deadline:
                    end_reason = "timeout"
                    break
                time.sleep(0.5)

            replays = (
                wait_for_replays(demos_dir, before_replays, float(args.replay_wait_seconds))
                if args.auto_save_replay
                else []
            )
            saved_paths = _copy_replays(replays, out_dir)
        finally:
            try:
                manager.shut_down(use_force_if_necessary=True)
            except Exception:
                manager.disconnect()
            killed_pids = [] if args.keep_rl_open else terminate_rocket_league()

        return {
            "dry_run": False,
            "end_reason": end_reason,
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "scores": {"blue": final_scores[0], "orange": final_scores[1]},
            "replays": saved_paths,
            "terminated_rl_pids": killed_pids,
            "memory_abort": mem_warn,
        }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run an automated RLBot v5 match with auto-save replay.")
    p.add_argument("--blue", action="append", default=[], help="Blue participant (ckpt:<path>, bot:<toml>, psyonix[:skill], human)")
    p.add_argument("--orange", action="append", default=[], help="Orange participant (ckpt:<path>, bot:<toml>, psyonix[:skill], human)")
    p.add_argument("--blue-name", default=None, help="Override display name for staged Blue RLBot bots")
    p.add_argument("--orange-name", default=None, help="Override display name for staged Orange RLBot bots")
    p.add_argument("--blue-loadout", default=None, help="Override loadout.toml path for staged Blue RLBot bots")
    p.add_argument("--orange-loadout", default=None, help="Override loadout.toml path for staged Orange RLBot bots")
    p.add_argument("--mode", default="Soccar", choices=VALID_MODES)
    p.add_argument("--map", default="Stadium_P", help="UPK map name (e.g. Stadium_P, HoopsStadium_P, ShatterShot_P)")
    p.add_argument("--match-length", default="FiveMinutes", choices=VALID_MATCH_LENGTHS)
    p.add_argument("--max-score", default="Unlimited", choices=VALID_MAX_SCORES)
    p.add_argument(
        "--skip-replays",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Skip goal-cam replays (defaults to False when --auto-save-replay is active, True otherwise)",
    )
    p.add_argument("--start-without-countdown", action="store_true", default=False)
    p.add_argument("--auto-save-replay", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--launcher", default="Steam", choices=VALID_LAUNCHERS)
    p.add_argument("--launcher-arg", default="")
    p.add_argument("--server-path", default=None)
    p.add_argument("--python-exe", default=None)
    p.add_argument("--use-repo-venv", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--demos-dir", default=str(DEFAULT_DEMOS_DIR))
    p.add_argument("--replay-out-dir", default=None)
    p.add_argument("--replay-wait-seconds", type=float, default=15.0)
    p.add_argument("--timeout-seconds", type=float, default=600.0)
    p.add_argument("--min-free-virt-gb", type=float, default=2.0)
    p.add_argument("--keep-rl-open", action="store_true", default=False)
    p.add_argument("--json-out", default=None)
    p.add_argument("--dry-run", action="store_true", default=False)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not args.blue and not args.orange:
        parser.error("Provide at least one --blue or --orange participant.")
    result = run_match(args)
    payload = json.dumps(result, indent=2)
    print(payload)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
