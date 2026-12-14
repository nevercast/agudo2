"""Module entrypoint: `python -m player`."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from player.app import launch_player
from player.bot_registry import discover_bots
from player.match_engine import MatchConfig, simulate_match
from player.replay import MatchReplay
from player.video_export import export_replay_mp4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Agudo2 Match Player — RocketSim v3 CPU simulation + BeautifulVis 3D Video Player"
    )
    parser.add_argument("--replay", type=str, default=None, help="Open an existing .agudo.json.gz replay directly")
    parser.add_argument("--list-bots", action="store_true", help="List all discovered CPU bots and exit")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Simulate a match headlessly on CPU (no GUI) and optionally save replay / export MP4",
    )
    parser.add_argument("--blue", nargs="+", default=None, help="1-3 bot IDs for Blue team (headless mode)")
    parser.add_argument("--orange", nargs="+", default=None, help="1-3 bot IDs for Orange team (headless mode)")
    parser.add_argument("--duration", type=float, default=300.0, help="Regulation seconds (default 300 = 5:00)")
    parser.add_argument("--seed", type=int, default=42, help="Match kickoff RNG seed")
    parser.add_argument(
        "--map",
        type=str,
        default="obsidian",
        choices=["obsidian", "paris", "temple", "valley", "space"],
    )
    parser.add_argument("--no-overtime", action="store_true", help="Disable sudden-death overtime on ties")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Bot action sampling temperature (0.0 = deterministic greedy, default 0.1)",
    )
    parser.add_argument("--deterministic", action="store_true", help="Force deterministic greedy actions (temperature=0.0)")
    parser.add_argument("--stochastic", action="store_true", help="Alias for full stochastic sampling (temperature=1.0)")
    parser.add_argument("--save-replay", type=str, default=None, help="Path to write .agudo.json.gz replay")
    parser.add_argument("--export-mp4", type=str, default=None, help="Path to export MP4 video via BeautifulVis + ffmpeg")
    parser.add_argument("--mp4-size", type=str, default="1280x720", help="MP4 resolution WxH (default 1280x720)")
    parser.add_argument("--mp4-fps", type=int, default=60, help="MP4 framerate (default 60)")
    args = parser.parse_args(argv)

    if args.list_bots:
        for spec in discover_bots():
            print(f"{spec.bot_id:48s} | {spec.category:16s} | {spec.display_name}")
        return 0

    if args.headless:
        if args.replay:
            replay = MatchReplay.load(args.replay)
        else:
            blue = args.blue or ["script:atba"]
            orange = args.orange or ["script:atba"]
            temp = 0.0 if args.deterministic else (1.0 if args.stochastic else float(args.temperature))
            cfg = MatchConfig(
                blue_bots=blue,
                orange_bots=orange,
                regulation_seconds=args.duration,
                overtime_enabled=not args.no_overtime,
                seed=args.seed,
                temperature=temp,
                map_name=args.map,
            )
            replay = simulate_match(
                cfg,
                progress_cb=lambda p: print(f"[sim] {p.fraction*100:5.1f}% | {p.status}", flush=True),
            )
            print(
                f"Finished {replay.matchup_label}: Blue {replay.final_score_blue} - {replay.final_score_orange} Orange "
                f"({len(replay.frames)} frames, {replay.duration:.1f}s video, simulated in {replay.sim_elapsed_seconds:.2f}s)"
            )
        if args.save_replay:
            out = replay.save(args.save_replay)
            print(f"Saved replay -> {out}")
        if args.export_mp4:
            w_s, h_s = args.mp4_size.lower().split("x", 1)
            out_mp4 = export_replay_mp4(
                replay,
                args.export_mp4,
                width=int(w_s),
                height=int(h_s),
                fps=int(args.mp4_fps),
                map_name=args.map,
                progress_cb=lambda f, m: print(f"[mp4] {f*100:5.1f}% | {m}", flush=True),
            )
            print(f"Exported MP4 -> {out_mp4}")
        return 0

    return launch_player(replay_path=args.replay)


if __name__ == "__main__":
    raise SystemExit(main())
