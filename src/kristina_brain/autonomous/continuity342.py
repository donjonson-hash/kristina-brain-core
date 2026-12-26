"""Bounded, per-encounter visual continuity. Only real profile matches vote."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from statistics import median

from .camera33 import Box, _overlap
from .pose3421 import Pose
from .vision33 import ENTER, GAP, Row

_BASE = .9
_CONFIRM = .6
_WINDOW = 1.6
_TECHNICAL = {"eyes_missing", "blur", "texture", "light", "border", "size", "verify_empty"}


@dataclass
class _Gap:
    start: float  # Last verified match, never moved by an unconfirmed sample.
    reason: str
    limit: float
    misses: int = 0
    cautious: bool = False
    moving: bool = False
    turn: bool = False
    eye_change: bool = False
    first: float | None = None
    eye_box: Box | None = None  # In memory only. Never replace the first match with this box.
    trace: list[Row] = field(default_factory=list)

    def observe(self, t: float, code: str) -> None:
        # Up to six initial misses, two matches and one intervening eye miss.
        self.trace.append({"ms": round((t - self.start) * 1000), "code": code})

    def record(self, t: float, result: str) -> Row:
        lost = (self.first if self.first is not None else t) - self.start
        cue = "absence" if self.reason == "no_detection" else "uncertain"
        if self.turn:
            cue = "possible_turn"
        elif self.moving:
            cue = "motion"
        elif (self.eye_change or self.reason == "eyes_missing") and lost <= .65:
            cue = "brief_eye_change"
        anchor = self.start if self.first is None else self.first
        budget = self.limit if self.first is None else _CONFIRM
        return {
            "trigger": self.reason, "cue": cue, "outcome": result, "misses": self.misses,
            "phase": "first" if self.first is None else "second", "trace": self.trace,
            "eye_wait": self.eye_box is not None,
            "phase_ms": round((t - anchor) * 1000), "phase_limit_ms": round(budget * 1000),
            "duration_ms": round(lost * 1000), "elapsed_ms": round((t-self.start)*1000),
            "limit_ms": round(self.limit * 1000),
        }


class Continuity:
    def __init__(self) -> None:
        self.stats: Counter[str] = Counter()
        self.break_reasons: Counter[str] = Counter()
        self.matches: deque[float] = deque(maxlen=64)
        self.periods: deque[float] = deque(maxlen=6)
        self.recent: deque[Row] = deque(maxlen=32)
        self.losses: deque[Row] = deque(maxlen=32)
        self._verified_at: float | None = None
        self._loss_reason: str | None = None
        self.box: Box | None = None
        self.pose: Pose | None = None
        self.last_box: Box | None = None
        self.last_t: float | None = None
        self.pending: _Gap | None = None

    def _finish(self, t: float, outcome: str) -> None:
        if self.pending is None:
            return
        record = self.pending.record(t, outcome)
        self.stats["recovered" if outcome == "recovered" else "broken"] += 1
        if self.pending.eye_box is not None:
            self.stats["eye_recovered" if outcome == "recovered" else "eye_broken"] += 1
        if outcome != "recovered":
            self.break_reasons[outcome] += 1
        self.recent.append(record)
        self.pending = None

    def clear(self, reason: str = "interrupted", t: float | None = None) -> None:
        self._finish(t if t is not None else self.last_t or 0., reason)
        self.matches.clear()
        self.periods.clear()
        self.box = self.last_box = None
        self.pose = None
        self.last_t = None

    def _limit(self, adaptive: bool) -> float:
        if not adaptive or len(self.matches) < 3 or self.matches[-1] - self.matches[0] + 1e-9 < ENTER:
            return _BASE
        # Allow roughly six frame periods on a stable track. A stall never
        # lengthens the budget. The estimate is frozen at the first miss.
        return min(1.5, max(_BASE, 6.5 * median(self.periods))) if self.periods else _BASE

    def _motion(self, gap: _Gap, box: Box, pose: Pose | None) -> None:
        if self.box is not None:
            gap.moving |= _overlap(self.box, box) < .84
        if pose is not None and self.pose is not None:
            gap.turn |= abs(self.pose.offset-pose.offset) > .045 or abs(self.pose.roll-pose.roll) > 6
            gap.eye_change |= self.pose.eye_detail >= .08 and pose.eye_detail < self.pose.eye_detail * .5

    def _end_loss(self, t: float, result: str) -> None:
        if self._verified_at is not None and self._loss_reason:
            self.losses.append({"trigger": self._loss_reason, "outcome": result,
                                    "duration_ms": round((t - self._verified_at)*1000)})
        self._loss_reason = None

    def end(self, reason: str, t: float | None) -> None:
        if t is not None:
            self._end_loss(t, reason)
        self._verified_at = None
        self.clear(reason, t)

    def update(self, t: float, quality: str, same: bool, reason: str | None, box: Box | None,
               *, near_current: bool = False, pose: Pose | None = None) -> None:
        # Preserve the observation even if a deadline or geometry check takes
        # precedence. A late match is evidence for diagnostics only.
        if self.pending is not None:
            code = quality if quality != "single" else ("matched" if same else reason or "unconfirmed")
            self.pending.observe(t, code)
        # Time until another positive identification separately from the
        # shorter decision on whether it is safe to bridge a gap.
        if self._verified_at is not None and not self._loss_reason:
            if self.last_t is not None and t - self.last_t > GAP:
                self._loss_reason = "stream_gap"
            elif not same:
                self._loss_reason = quality if quality != "single" else reason or "unconfirmed"
        if same:
            self._end_loss(t, "matched_again")
            self._verified_at = t
        if self.last_t is not None:
            if t - self.last_t > GAP:
                self.clear("stream_gap", t)
            elif same and self.pending is None:
                self.periods.append(t - self.last_t)
        self.last_t = t
        if quality == "no_detection":
            if self.matches and self.pending is None and t-self.matches[-1] <= _BASE:
                self.pending = _Gap(self.matches[-1], "no_detection", _BASE, misses=1)
                self.pending.observe(t, "no_detection")
                self.stats["gaps"] += 1
            else:
                self.clear("no_detection", t)
            return
        if quality != "single" or box is None or min(box[:2]) < 0 or min(box[2:]) <= 0:
            self.clear(quality if quality != "single" else "no_box", t)
            return

        # Test both consecutive motion and the last identified location.
        # Overlapping tentative frames cannot walk the anchor across a scene.
        if ((self.box is not None and _overlap(self.box, box) < .55)
                or (self.last_box is not None and _overlap(self.last_box, box) < .55)):
            self.clear("position", t)

        gap = self.pending
        if gap is not None:
            if gap.first is not None:
                elapsed = t - gap.first
                if gap.eye_box is not None and _overlap(gap.eye_box, box) < .55:
                    self.clear("position", t)
                elif (not same and reason == "eyes_missing" and gap.eye_box is None
                      and elapsed < _CONFIRM - 1e-9):
                    # Keep both verified anchors, the original deadline and the
                    # vote history unchanged. Only the next match can finish.
                    gap.eye_box = box
                    gap.misses += 1
                    self.stats["eye_waits"] += 1
                    return
                elif not same or elapsed > _CONFIRM + 1e-9:
                    self.clear("confirmation_lost", t)
            elif t-gap.start > gap.limit + 1e-9:
                self.clear("timeout", t)
        elif self.matches and t-self.matches[-1] > _BASE + 1e-9:
            self.clear("timeout", t)

        self.last_t = t
        if not same:
            if not self.matches:
                return
            weak = reason == "near" and near_current
            if not weak and reason not in _TECHNICAL:
                self.clear(reason or "unconfirmed", t)
                return
            adaptive = weak or reason == "eyes_missing"
            if self.pending is None:
                self.pending = _Gap(self.matches[-1], reason or "unknown", self._limit(adaptive))
                self.pending.observe(t, self.pending.reason)
                self.stats["gaps"] += 1
            gap = self.pending
            if gap.reason == "no_detection":
                self.clear("mixed_absence", t)
                return
            self._motion(gap, box, pose)
            gap.misses += 1
            gap.cautious |= weak or gap.misses > 2 or t - gap.start > _BASE
            if not adaptive:
                gap.limit = min(gap.limit, _BASE)
            if gap.misses > (6 if adaptive else 2) or t-gap.start > gap.limit + 1e-9:
                self.clear("timeout" if t-gap.start > gap.limit else "miss_limit", t)
                return
            self.last_box = box
            return

        gap = self.pending
        if gap is not None:
            self._motion(gap, box, pose)
            if gap.first is None and (gap.cautious or t-gap.start > _BASE + 1e-9):
                gap.first = t
                self.last_box = box
                return
            if gap.first is not None:
                self.matches.append(gap.first)
            self._finish(t, "recovered")
        self.box = self.last_box = box
        self.pose = pose
        self.matches.append(t)
        while t - self.matches[0] > _WINDOW + 1e-9:
            self.matches.popleft()

    def supported(self, t: float) -> bool:
        return (self.pending is None and len(self.matches) >= 3 and self.matches[-1] == t
                and t - self.matches[0] + 1e-9 >= ENTER)
