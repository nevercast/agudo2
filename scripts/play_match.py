#!/usr/bin/env python3
"""Launch the Agudo2 Match Player (RocketSim v3 CPU + BeautifulVis 3D Video Player)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from player.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
