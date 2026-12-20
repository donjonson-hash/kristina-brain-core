"""Offline deliberation over a single uninterrupted post-rest watch. No execution path."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal

from .clock import FixedClock
from .engine import BrainEngine
from .impulse import Impulse, Watch, begin_watch, preview_impulse
from .respite import RespiteView

STEP = timedelta(minutes=1)
DWELL = timedelta(minutes=5)
GRACE = timedelta(minutes=5)
HORIZON = timedelta(hours=2)
Operation = Literal["review_basis", "compare_outcomes"]
Status = Literal["resting", "quiet", "considering", "declined", "formed", "held", "released", "stale", "closed"]


@dataclass(frozen=True, slots=True)
class _Option:
    expectation_id: str = field(repr=False)
    source_id: str = field(repr=False)
    operation: Operation


@dataclass(frozen=True, slots=True)
class PrivateIntention(_Option):
    """A private next step about a specific unresolved observation, never a job."""
    formed_at: datetime


@dataclass(frozen=True, slots=True)
class Reading:
    impulse: Impulse
    status: Status
    intention: PrivateIntention | None = field(default=None, repr=False)
    release_if_unsupported_at: datetime | None = None


def _option(view: Impulse, *, capacity_floor: float = 0.65) -> _Option | None:
    if (view.status != "focused" or view.energy is None or view.pressure is None
            or view.curiosity is None or view.energy * max(0.0, 1 - view.pressure) < capacity_floor):
        return None
    candidate = view.candidates[0]
    review = 1 - candidate.uncertainty if candidate.emotional else 0.0
    compare = view.curiosity * candidate.uncertainty
    if max(review, compare) < 0.25 or abs(review - compare) < 0.10:
        return None
    return _Option(candidate.expectation_id, candidate.source_id,
                   "review_basis" if review > compare else "compare_outcomes")


class Deliberation:
    """Host-owned volatile state. Start via begin_deliberation on a fixed clock."""

    def __init__(self, brain: BrainEngine, watch: Watch) -> None:
        self._brain = brain
        self._store = brain.store
        self._profile = brain.profile
        self._watch = watch
        self._lock = asyncio.Lock()
        self._last: Reading | None = None
        self._candidate: _Option | None = None
        self._since = watch.opened

    async def observe(self, brain: BrainEngine) -> Reading:
        """Sample the bound store directly. Missing evidence ends the trial."""
        async with self._lock:
            if brain is not self._brain or brain.store is not self._store:
                raise ValueError("different observation session")
            last = self._last
            if last and last.status in ("stale", "closed"):
                raise ValueError("observation ended")
            if not isinstance(brain.clock, FixedClock):
                raise ValueError("expected a fixed replay clock")
            now = brain.clock.now_utc()
            since_end = now - self._watch.until
            previous = last.impulse.at if last else self._watch.opened
            if now < previous or since_end % STEP:
                raise ValueError("expected monotonic whole minutes from pause end")
            reader = BrainEngine(self._store, profile=brain.profile, clock=FixedClock(now))
            view = await preview_impulse(reader, self._watch)
            if (view.status == "stale" or brain.profile != self._profile
                    or (last and now == previous and last.impulse != view)):
                result = Reading(Impulse("stale", now), "stale")
            elif last and now == previous:
                return last
            elif since_end < timedelta(0):
                result = Reading(view, "resting")
            elif (since_end > HORIZON or view.energy is None
                  or now != max(previous + STEP, self._watch.until)):
                result = Reading(view, "closed")
            else:
                result = self._advance(view)
            self._last = result
            return result

    def _select(self, view: Impulse) -> _Option | None:
        return _option(view)

    def _advance(self, view: Impulse) -> Reading:
        option = self._select(view)
        last = self._last
        if last and last.intention is not None:
            # Other topics cannot quietly collect dwell time behind the active one.
            if option != self._candidate:
                if last.release_if_unsupported_at is None or view.at >= last.release_if_unsupported_at:
                    self._candidate = None
                    return Reading(view, "released")
                return Reading(view, "held", last.intention, last.release_if_unsupported_at)
            return Reading(view, "held", last.intention, view.at + GRACE)
        if option != self._candidate:
            self._candidate, self._since = option, view.at
        if option is None:
            return Reading(view, "declined" if view.status == "focused" else "quiet")
        if view.at - self._since < DWELL:
            return Reading(view, "considering")
        plan = PrivateIntention(option.expectation_id, option.source_id, option.operation, view.at)
        return Reading(view, "formed", plan, view.at + GRACE)


async def _accepted_watch(brain: BrainEngine, pause: RespiteView, observer_id: str) -> Watch:
    """Use the receipt at acceptance. No user-supplied target, plan, scores or samples."""
    if not isinstance(brain.clock, FixedClock) or not pause.active:
        raise ValueError("expected a fixed-clock pause")
    watch = await begin_watch(brain, pause.scope_id, observer_id=observer_id)
    if (pause.turn != watch.turn or pause.version != watch.pause_version
            or pause.until != watch.until or pause.as_of != watch.opened):
        raise ValueError("deliberation must start at pause acceptance")
    return watch


async def begin_deliberation(brain: BrainEngine, pause: RespiteView, *, observer_id: str) -> Deliberation:
    return Deliberation(brain, await _accepted_watch(brain, pause, observer_id))
