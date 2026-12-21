"""Pure replay of attributed reactions. No live engine, memory writes or outgoing actions."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime

from .appraisal import REACTION_ALIASES
from .emotions import FAST_STATE_KEYS, REACTION_DELTAS

# Match the legacy one-hour retention without a dependence on read frequency.
RETENTION = 0.88


def _unit(value: float) -> None:
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("expected a finite number in [0, 1]")


def _key(value: str) -> None:
    if type(value) is not str or not value or len(value) > 128 or any(c.isspace() for c in value):
        raise ValueError("expected an opaque reference")


def _utc(at: datetime) -> datetime:
    if not isinstance(at, datetime) or at.utcoffset() is None:
        raise ValueError("expected an aware timestamp")
    return at.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class Assessment:
    """One annotation, not a second event. Roles are supplied by the observer."""

    raw: str | None
    intensity: float | None
    experiencer: str
    cause: str | None = None
    focus: str | None = None
    aimed_at_self: bool | None = None
    confidence: float = 1.0

    def __post_init__(self) -> None:
        _key(self.experiencer)
        for ref in (self.cause, self.focus, self.raw):
            if ref is not None:
                _key(ref)
        if self.aimed_at_self is not None and type(self.aimed_at_self) is not bool:
            raise ValueError("ambiguous target")
        if self.intensity is not None:
            _unit(self.intensity)
        _unit(self.confidence)

    @property
    def normalized(self) -> str | None:
        if self.raw is None:
            return None
        name = self.raw.lower()
        name = REACTION_ALIASES.get(name, name)
        return name if name in REACTION_DELTAS else None

    @property
    def reason(self) -> str:
        if self.raw is None:
            return "missing"
        if self.normalized is None:
            return "unmapped"
        if self.normalized == "frustration" and self.aimed_at_self is False:
            return "not_aimed_at_self"
        return "alias" if self.raw != self.normalized else "unchanged"

    @property
    def final(self) -> str | None:
        # Mirror the companion's explicit target rule. Missing target is not false.
        return "concern" if self.reason == "not_aimed_at_self" else self.normalized


@dataclass(frozen=True, slots=True)
class Episode:
    scope: str
    event_id: str
    at: datetime
    parts: tuple[Assessment, ...]

    def __post_init__(self) -> None:
        _key(self.scope)
        _key(self.event_id)
        object.__setattr__(self, "at", _utc(self.at))
        if (type(self.parts) is not tuple or not all(type(p) is Assessment for p in self.parts)
                or len(set(self.parts)) != len(self.parts)):
            raise ValueError("expected distinct annotations of one event")


@dataclass(frozen=True, slots=True)
class Trace:
    """Event, role and residual evidence remain inspectable even when shifts cancel."""

    event_id: str
    part: Assessment
    weight: float
    residual: float


@dataclass(frozen=True, slots=True)
class Projection:
    state: dict[str, float]
    traces: tuple[Trace, ...]
    unique_events: int


def relax(value: float, baseline: float, hours: float) -> float:
    _unit(value)
    _unit(baseline)
    if not math.isfinite(hours) or hours < 0:
        raise ValueError("expected a nonnegative interval")
    return baseline + (value - baseline) * math.pow(RETENTION, hours)


def capacity(value: float, baseline: float, positive: bool) -> float:
    """Attenuate near the boundary in the direction of motion only."""
    _unit(value)
    if not 0 < baseline < 1:
        raise ValueError("baseline must be interior")
    return min(1.0, (1 - value) / (1 - baseline) if positive else value / baseline)


def project(events: Iterable[Episode], *, scope: str, observer: str, start: datetime, end: datetime,
            initial: Mapping[str, float], baseline: Mapping[str, float],
            attenuate: bool = False, concern_gain: float = REACTION_DELTAS["concern"]["anxiety"]) -> Projection:
    """One explicit observer and relationship per replay. No history from other scopes."""
    _key(scope)
    _key(observer)
    _unit(concern_gain)
    if type(attenuate) is not bool:
        raise ValueError("expected a boolean model switch")
    start, end = _utc(start), _utc(end)
    if end < start or set(initial) != set(FAST_STATE_KEYS) or set(baseline) != set(FAST_STATE_KEYS):
        raise ValueError("invalid replay bounds or axes")
    for axis in FAST_STATE_KEYS:
        capacity(initial[axis], baseline[axis], True)

    unique: dict[str, Episode] = {}
    for event in events:
        if event.scope != scope or not start <= event.at <= end:
            raise ValueError("unrelated event or timestamp")
        if unique.setdefault(event.event_id, event) != event:
            raise ValueError("conflicting observations for one event")

    state = dict(initial)
    traces = []
    last = start
    for event in sorted(unique.values(), key=lambda e: (e.at, e.event_id)):
        parts = [p for p in event.parts if p.experiencer == observer and p.final is not None
                 and p.intensity is not None and p.confidence > 0]
        masses = [(p.intensity or 0.0) * p.confidence for p in parts]
        total = max(1.0, math.fsum(masses))
        shifts: dict[str, list[float]] = {k: [] for k in FAST_STATE_KEYS}
        for part, mass in zip(parts, masses, strict=True):
            weight = mass / total
            residual = weight * RETENTION ** ((end - event.at).total_seconds() / 3600)
            traces.append(Trace(event.event_id, part, weight, residual))
            for axis, gain in REACTION_DELTAS[str(part.final)].items():
                if part.final == "concern" and axis == "anxiety":
                    gain = concern_gain
                shifts[axis].append(gain * weight)

        hours = (event.at - last).total_seconds() / 3600
        for axis, contributions in shifts.items():
            x = relax(state[axis], baseline[axis], hours)
            delta = math.fsum(contributions)
            change = delta * capacity(x, baseline[axis], delta >= 0) if attenuate else delta
            state[axis] = min(1.0, max(0.0, x + change))
        last = event.at
    tail = (end - last).total_seconds() / 3600
    return Projection({k: relax(v, baseline[k], tail) for k, v in state.items()}, tuple(traces), len(unique))
