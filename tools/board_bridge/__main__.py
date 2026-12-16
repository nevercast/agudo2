"""Module entrypoint for `python -m tools.board_bridge`."""
from __future__ import annotations

import sys

from tools.board_bridge.daemon import main

if __name__ == "__main__":
    sys.exit(main())
