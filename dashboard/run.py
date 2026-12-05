"""Single-command local launcher for Agudo Telemetry Dashboard v2."""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_DIR = REPO_ROOT / "dashboard"
FRONTEND_DIR = DASHBOARD_DIR / "frontend"
DIST_INDEX = FRONTEND_DIR / "dist" / "index.html"


def _ensure_venv_python() -> None:
    has_deps = all(
        importlib.util.find_spec(pkg) is not None for pkg in ("fastapi", "uvicorn")
    )
    if has_deps:
        return
    candidates = [
        REPO_ROOT / ".venv" / "Scripts" / "python.exe",
        REPO_ROOT / ".venv" / "bin" / "python",
        DASHBOARD_DIR / ".venv" / "Scripts" / "python.exe",
        DASHBOARD_DIR / ".venv" / "bin" / "python",
    ]
    for cand in candidates:
        if cand.is_file() and Path(sys.executable).resolve() != cand.resolve():
            raise SystemExit(
                subprocess.call(
                    [str(cand), str(Path(__file__).resolve()), *sys.argv[1:]]
                )
            )


def _ensure_frontend_built(force_rebuild: bool = False) -> None:
    if DIST_INDEX.is_file() and not force_rebuild:
        return
    npm_exe = shutil.which("npm.cmd") or shutil.which("npm")
    if not npm_exe:
        raise RuntimeError(
            "npm was not found on PATH; cannot build dashboard/frontend."
        )
    node_modules = FRONTEND_DIR / "node_modules"
    if not node_modules.is_dir():
        print("[agudo-dashboard] Installing frontend dependencies...")
        subprocess.run([npm_exe, "install"], cwd=str(FRONTEND_DIR), check=True)
    print("[agudo-dashboard] Building frontend...")
    subprocess.run([npm_exe, "run", "build"], cwd=str(FRONTEND_DIR), check=True)


def main() -> None:
    _ensure_venv_python()

    parser = argparse.ArgumentParser(description="Run Agudo Telemetry Dashboard v2")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--db", default=None, help="Path to SQLite telemetry database")
    parser.add_argument("--rebuild", action="store_true", help="Force frontend rebuild before serving")
    parser.add_argument("--no-build", action="store_true", help="Skip frontend build check")
    parser.add_argument("--open", action="store_true", help="Open dashboard URL in default browser")
    args = parser.parse_args()

    if args.db:
        os.environ["AGUDO_DB_PATH"] = str(Path(args.db).resolve())

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    if not args.no_build:
        _ensure_frontend_built(force_rebuild=args.rebuild)

    url = f"http://{args.host}:{args.port}"
    print(f"[agudo-dashboard] Serving Agudo Telemetry v2 at {url}")
    if args.open:
        webbrowser.open(url)

    import uvicorn

    uvicorn.run(
        "dashboard.backend.app:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
