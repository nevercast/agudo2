"""Network-stripped BeautifulVis 3D rendering package for Agudo2 Match Player."""
from __future__ import annotations

import sys
from pathlib import Path

VIS_DIR = Path(__file__).resolve().parent
if str(VIS_DIR) not in sys.path:
    sys.path.insert(0, str(VIS_DIR))
