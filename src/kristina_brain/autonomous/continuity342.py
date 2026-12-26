"""Short-lived evidence for a single already identified encounter."""
from __future__ import annotations

from collections import Counter, deque

from .camera33 import Box, _overlap
from .vision33 import ENTER

# Each new detection must still agree with the last *identified* box.
# A missed detection must never move that reference or refresh its time.
_MAX_BRIDGE = .9
_WINDOW = 1.6
_TECHNICAL = {"eyes_missing", "blur", "texture", "light", "border", "size", "verify_empty"}


class Continuity:
    def __init__(self) -> None:
        self.stats: Counter[str] = Counter()
        self.matches: deque[float] = deque(maxlen=64)
        self.box: Box | None = None
        self.misses = 0

    def clear(self) -> None:
        if self.misses:
            self.stats["broken"] += 1
        self.matches.clear()
        self.box = None
        self.misses = 0

    def update(self, t: float, quality: str, same: bool, reason: str | None, box: Box | None) -> None:
        if self.matches and t - self.matches[-1] > _MAX_BRIDGE + 1e-9:
            self.clear()
        if quality == "no_detection" and self.matches and not self.misses:
            self.stats["gaps"] += 1
            self.misses = 1
            return
        if quality != "single" or box is None or min(box[:2]) < 0 or min(box[2:]) <= 0:
            self.clear()
            return
        if self.box is not None and _overlap(self.box, box) < .55:
            self.clear()
        if not same:
            if self.matches and reason in _TECHNICAL and self.misses < 2:
                if not self.misses:
                    self.stats["gaps"] += 1
                self.misses += 1
            else:
                self.clear()
            return
        if self.misses:
            self.stats["recovered"] += 1
            self.misses = 0
        self.box = box
        self.matches.append(t)
        while t - self.matches[0] > _WINDOW + 1e-9:
            self.matches.popleft()

    def supported(self, t: float) -> bool:
        return (not self.misses and len(self.matches) >= 3 and self.matches[-1] == t
                and t - self.matches[0] + 1e-9 >= ENTER)
