"""Generate all original Agudo2 procedural WAV sound stems and manifest.json into player/vis/data/sounds/."""
from __future__ import annotations

import json
import time
from pathlib import Path

from player.vis.sound_synth import stems_ball, stems_car, stems_events

DEFAULT_SOUNDS_DIR = Path(__file__).resolve().parents[1] / "data" / "sounds"


def build_all(out_dir: Path = DEFAULT_SOUNDS_DIR) -> dict[str, dict]:
    """Synthesize all ball, car, engine/boost, demo, pad, and goal stems + write manifest.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    manifest: dict[str, dict] = {}
    for mod in (stems_ball, stems_car, stems_events):
        part = mod.generate(out)
        overlap = set(manifest).intersection(part)
        if overlap:
            raise RuntimeError(f"Duplicate sound manifest keys from {mod.__name__}: {sorted(overlap)}")
        manifest.update(part)

    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    total_files = sum(len(v["files"]) for v in manifest.values())
    total_bytes = sum((out / fn).stat().st_size for v in manifest.values() for fn in v["files"])
    dt = time.perf_counter() - t0
    print(
        f"[sound_synth] Built {len(manifest)} keys / {total_files} WAV stems "
        f"({total_bytes / (1024 * 1024):.2f} MB) into {out} in {dt:.2f}s"
    )
    return manifest


if __name__ == "__main__":
    build_all()
