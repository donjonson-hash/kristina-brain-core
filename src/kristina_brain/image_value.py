"""Delayed, private attention to an image actually formed in this interaction."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from itertools import combinations
from typing import TYPE_CHECKING, Any, Literal

from .clock import FixedClock
from .composition import _INDEX, _LIMIT, _ROLES, Composition, Image, _assemble, _labels
from .engine import BrainEngine, _contact_gap
from .image_affect import _contributions, _overlay, _Pulse
from .private_intention import DWELL, HORIZON, STEP
from .respite import advance
from .state_store import SnapshotStore
from .thought_interest import _FLOOR, _MARGIN, _history, _support

if TYPE_CHECKING:
    from .imagination import Preview

# Experimental, measured from the images themselves, never from the last poll.
_DELAY = HORIZON
_LIFETIME = timedelta(hours=8)
_HALF_LIFE = timedelta(hours=4)
# Experimental units of remaining happiness, independent of historical support.
_JOY_FLOOR = 0.01
_JOY_MARGIN = 0.0025
# A moderate joy response after two half-lives sets the reference rate.
_REFERENCE_JOY = 0.025
Status = Literal["waiting", "returned", "weak", "tie", "spent", "expired", "quiet", "incomplete", "timeout"]


@dataclass(frozen=True, slots=True, repr=False)
class _Trace:
    at: datetime
    image: Image
    source: Preview


@dataclass(frozen=True, slots=True)
class Value:
    created_at: datetime
    links: tuple[float, ...]
    score: float
    joy: float | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class _Attention:
    created_at: datetime | None = None
    basis: str | None = None
    credit: float = 0.0


@dataclass(frozen=True, slots=True)
class Revisit:
    status: Status
    capacity: float = 0.0
    options: tuple[Value, ...] = field(default=(), repr=False)
    _selected: _Trace | None = field(default=None, repr=False)
    _at: datetime | None = field(default=None, repr=False)
    variation: Composition | None = field(default=None, repr=False)
    _superseded: asyncio.Event = field(default_factory=asyncio.Event, compare=False, repr=False)
    basis: Literal["history", "affect"] | None = None
    selected_at: datetime | None = None
    _attention: _Attention = field(default=_Attention(), repr=False)

    @property
    def image(self) -> Image | None:
        return self._selected.image if self._selected else None

    @property
    def created_at(self) -> datetime | None:
        return self._selected.at if self._selected else None

    async def is_current(self, brain: BrainEngine, scope_id: str, *, observer_id: str) -> bool:
        """Only the current read may resolve the original private references."""
        return bool(self._selected and self._at == brain.clock.now_utc()
                    and await self._selected.source.is_current(brain, scope_id, observer_id=observer_id)
                    and self._at == brain.clock.now_utc() and not self._superseded.is_set())


def _pair(cues: list[str]) -> str | None:
    # Do not reuse a place vote, an ambiguous fragment, or a whole scene.
    if any(c.startswith("topic.") for c in cues):
        return None
    labels = _labels(cues)
    if len(labels) != 2 or "episode" in labels:
        return None
    return "|".join(f"{r}={labels[r]}" for r in _ROLES if r in labels)


def _value(trace: _Trace, daily: dict[str, dict[date, bool]], capacity: float, now: datetime,
           joy: float | None) -> Value:
    keys = [f"{role}={v}" for role, v in zip(_ROLES, trace.image.key, strict=True)]
    links = []
    for a, b in combinations(keys, 2):
        days = daily.get(f"{a}|{b}", {})
        links.append(_support(len(days), sum(days.values())))
    # The second strongest link requires evidence spanning all three components.
    strength = sorted(links)[1]
    freshness = 2 ** (-(now - trace.at) / _HALF_LIFE)
    return Value(trace.at, tuple(links), capacity * strength * freshness, joy)


def _from_affect(
    traces: tuple[_Trace, ...], options: tuple[Value, ...], capacity: float, now: datetime,
) -> Revisit:
    """A fallback only. Never add incomparable scores or break a historical tie."""
    levels = [v.joy or 0.0 for v in options]
    order = sorted(range(len(levels)), key=lambda i: -levels[i])
    lead = order[0]
    if capacity < _FLOOR or levels[lead] < _JOY_FLOOR:
        return Revisit("weak", capacity, options)
    if len(order) > 1 and round(levels[lead] - levels[order[1]], 4) < _JOY_MARGIN:
        return Revisit("tie", capacity, options)
    # Only the original image is eligible. No variation, reappraisal or work.
    return Revisit("returned", capacity, options, traces[lead], now, basis="affect")


def _rank(
    traces: tuple[_Trace, ...], pulses: tuple[_Pulse, ...], now: datetime, baseline: dict[str, float],
    daily: dict[str, dict[date, bool]], capacity: float,
) -> Revisit:
    # A skipped appraisal leaves no pulse. Match the unique formation minute,
    # not the position in the (possibly shorter) sequence of accepted reactions.
    joy = {}
    if pulses:
        full = _overlay(baseline, now, pulses)
        joy = {c.created_at: max(0.0, c.delta["happiness"]) for c in _contributions(full, pulses)}
    options = tuple(_value(t, daily, capacity, now, joy.get(t.at)) for t in traces)
    order = sorted(range(len(options)), key=lambda i: -options[i].score)
    lead = order[0]
    if options[lead].score < _FLOOR:
        if joy:
            return _from_affect(traces, options, capacity, now)
        return Revisit("weak", capacity, options)
    if len(order) > 1 and options[lead].score - options[order[1]].score < _MARGIN:
        return Revisit("tie", capacity, options)
    return Revisit("returned", capacity, options, traces[lead], now, basis="history")


def _step(result: Revisit, at: datetime, previous: _Attention) -> Revisit:
    """Accumulate exactly one eligible minute. A break or another leader drops the credit."""
    if result._selected is None:
        return result
    option = next(v for v in result.options if v.created_at == result.created_at)
    if result.basis == "affect":
        rate = result.capacity * min(1.0, (option.joy or 0.0) / _REFERENCE_JOY)
    else:
        rate = option.score
    same = (previous.created_at, previous.basis) == (result.created_at, result.basis)
    credit = (previous.credit if same else 0.0) + rate
    if credit >= DWELL / STEP:
        return replace(result, selected_at=at)
    attention = _Attention(result.created_at, result.basis, credit)
    return Revisit("waiting", result.capacity, result.options, _attention=attention)


async def _first_choice(start: datetime, now: datetime, evaluate: Callable[[datetime], Revisit]) -> Revisit:
    """Replay only elapsed minutes. No poll history, extra drift, future samples or writes."""
    result = Revisit("waiting")
    for minute in range((now - start) // STEP + 1):
        if minute % 8 == 0:
            await asyncio.sleep(0)  # Bound CPU work between cancellation points.
        at = start + minute * STEP
        result = _step(evaluate(at), at, result._attention)
        if result.status == "incomplete":
            return result
        if result.selected_at is not None:
            return replace(result, _at=now)
    return result


async def _compare(
    brain: BrainEngine, scope: str, observer: str, traces: tuple[_Trace, ...], now: datetime, turn: int,
    pulses: tuple[_Pulse, ...], *, timed: bool, attention: _Attention | None,
) -> Revisit:
    if not isinstance(brain.store, SnapshotStore):
        return Revisit("incomplete")
    async with brain.store.read_snapshot():
        reader = BrainEngine(brain.store, profile=brain.profile, clock=FixedClock(now))
        profile = await reader.profile_for(scope)
        schedule = await reader.store.get_proactive_schedule(scope)
        raw = await reader.store.load_fast_state(scope)
        local = await reader.homeostasis.load_state(scope)

        def project(at: datetime) -> dict[str, Any]:
            return reader.emotions.project_state(
                scope, raw, at=at, profile=profile, hours_since_contact=_contact_gap(schedule, at),
            )

        current = project(now)
        if current["is_night"] or local.resting_at(now.timestamp()):
            return Revisit("quiet")
        state = await reader.store.get_expectation_state(scope) or {}
        reset = int(state.get("scene_cleared_at", 0))
        entries = await reader.store.find_observer_page(scope, _INDEX, observer, after=None, limit=_LIMIT + 1)
        if len(entries) > _LIMIT:
            return Revisit("incomplete")

    def history(at: datetime) -> dict[str, dict[date, bool]]:
        return _history(entries, observer, reset, turn, at, classify=_pair, observed_by=traces[0].at)

    def evaluate(at: datetime) -> Revisit:
        fast = current if at == now else project(at)
        if fast["is_night"] or local.resting_at(at.timestamp()):
            return Revisit("quiet")
        physiology = deepcopy(local) if timed else local
        advance(physiology, at, quiet=False)
        capacity = float(fast["state"]["curiosity"]) * physiology.energy.v_cognitive * max(0.0, 1 - physiology.pressure)
        try:
            daily = history(at)
        except ValueError:
            return Revisit("incomplete")
        return _rank(traces, pulses, at, fast["state"], daily, capacity)

    if attention is not None:
        result = _step(evaluate(now), now, attention)
    elif timed:
        result = await _first_choice(traces[-1].at + _DELAY + STEP, now, evaluate)
    else:
        result = evaluate(now)
    chosen = result._selected
    if not chosen or result.basis != "history":
        return result
    daily = history(result.selected_at or now)
    # Only after fixing the winner, look for a different impression linked
    # to its activity or place. Neither candidate can influence the return.
    scene = chosen.image
    prefixes = (f"activity={scene.activity.value}|detail=", f"place={scene.place.value}|detail=")
    supported = frozenset(label.split("|detail=")[1] for label, days in daily.items()
                          if label.startswith(prefixes) and _support(len(days), sum(days.values())) > 0)
    variant = _assemble(entries, observer, anchor=scene.place.source_id, reset=reset,
                        turn=turn, now=chosen.at, seen=frozenset(t.image.key for t in traces), seed=chosen.source.seed,
                        original=scene, supported=supported)
    return replace(result, variation=variant)


async def _revisit(
    brain: BrainEngine, scope: str, observer: str, traces: tuple[_Trace, ...], now: datetime, turn: int,
    milliseconds: int, *, pulses: tuple[_Pulse, ...] = (), timed: bool = False,
    attention: _Attention | None = None,
) -> Revisit:
    if not traces:
        return Revisit("spent")
    if now - traces[-1].at <= _DELAY:
        return Revisit("waiting")
    # Expire the comparison together. Dropping the older image alone would
    # briefly break a tie in favour of the one formed one minute later.
    if now - traces[0].at >= _LIFETIME:
        return Revisit("expired")
    deadline = asyncio.timeout(milliseconds / 1000)
    try:
        async with deadline:
            return await _compare(brain, scope, observer, traces, now, turn, pulses, timed=timed, attention=attention)
    except TimeoutError:
        if not deadline.expired():
            raise
        return Revisit("timeout")
