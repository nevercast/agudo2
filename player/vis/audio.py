"""Silent NoAudio stub for BeautifulVis (no pygame / sound files required)."""
from __future__ import annotations


class Audio:
    def __init__(self, volume: float = 0.0) -> None:
        self.ok = False
        self.volume = 0.0
        self.muted = True
        self.listener = None
        self.cat: dict[str, float] = {}

    def set_listener(self, pos, right) -> None:
        self.listener = (pos, right)

    def set_active(self, active: bool) -> None:
        pass

    def distance(self, pos) -> float:
        return 1000.0

    def play(self, *args, **kwargs) -> None:
        pass

    def update_boost(self, *args, **kwargs) -> None:
        pass

    def update_engine(self, *args, **kwargs) -> None:
        pass

    def update_pad_respawn(self, *args, **kwargs) -> None:
        pass

    def toggle_mute(self) -> None:
        pass

    def stop_all(self) -> None:
        pass
