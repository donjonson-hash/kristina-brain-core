"""Offline, versioned hypotheses about two observations. No engine writes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import TYPE_CHECKING, Literal

from .affect_shadow import _key, _unit, _utc
from .cognitive_input import Fact, load_fact

if TYPE_CHECKING:
    from .engine import BrainEngine

Timing = Literal["same_day", "before", "after", "unknown"]
Stance = Literal["open", "accepted", "rejected"]


@dataclass(frozen=True, slots=True)
class Days:
    """Inclusive bounds on the event in a host-specified story calendar and zone."""

    calendar: str
    first: date
    last: date

    def __post_init__(self) -> None:
        _key(self.calendar)
        if type(self.first) is not date or type(self.last) is not date or self.first > self.last:
            raise ValueError("invalid event dates")


def timing(left: Days | None, right: Days | None) -> Timing:
    if left is None or right is None or left.calendar != right.calendar:
        return "unknown"
    if left.last < right.first:
        return "before"
    if right.last < left.first:
        return "after"
    if left.first == left.last == right.first == right.last:
        return "same_day"
    return "unknown"


@dataclass(frozen=True, slots=True)
class Anchor:
    """A received turn, its original evidence ID and any upstream speakers in order."""

    fact: Fact
    root: str
    via: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.fact, Fact) or type(self.via) is not tuple:
            raise ValueError("expected a fact and an immutable attribution path")
        _key(self.root)
        for speaker in self.via:
            _key(speaker)

    @property
    def path(self) -> tuple[str, ...]:
        source = self.fact.source
        return (*self.via, source.author_id, source.observer_id)


@dataclass(frozen=True, slots=True)
class Reading:
    """Host annotation. Confidence refers only to the proposed relationship."""

    at: datetime
    reason_id: str
    producer: Literal["analysis", "model", "core"]
    stance: Stance = "open"
    confidence: float | None = None
    left_days: Days | None = None
    right_days: Days | None = None
    basis: Anchor | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "at", _utc(self.at))
        _key(self.reason_id)
        if self.producer not in ("analysis", "model", "core") or self.stance not in ("open", "accepted", "rejected"):
            raise ValueError("unknown producer or stance")
        if self.confidence is not None:
            _unit(self.confidence)
        if any(d is not None and not isinstance(d, Days) for d in (self.left_days, self.right_days)):
            raise ValueError("expected calendar dates")

    @property
    def temporal(self) -> Timing:
        return timing(self.left_days, self.right_days)


@dataclass(frozen=True, slots=True)
class Relation:
    """An ordered pair, one hypothesis and its append-only, one-based reading history."""

    left: Anchor
    right: Anchor
    hypothesis_id: str
    history: tuple[Reading, ...]

    def __post_init__(self) -> None:
        _key(self.hypothesis_id)
        if type(self.history) is not tuple or not self.history or not all(isinstance(r, Reading) for r in self.history):
            raise ValueError("expected a nonempty history")
        if not isinstance(self.left, Anchor) or not isinstance(self.right, Anchor):
            raise ValueError("expected two observation anchors")
        ref = self.left.fact
        revisions: set[int] = set()
        roots: set[str] = set()
        sources: set[str] = set()
        events: set[str] = set()

        def add(anchor: Anchor, at: datetime) -> None:
            fact = anchor.fact
            source = fact.source
            if (fact.scope != ref.scope or source.observer_id != ref.source.observer_id
                    or (source.kind == "synthetic") != (ref.source.kind == "synthetic")):
                raise ValueError("incompatible observations")
            if source.occurred_at > at:
                raise ValueError("observation not yet available")
            if anchor.root in roots or source.source_id in sources or source.event_id in events:
                raise ValueError("reused evidence")
            if fact.revision in revisions:
                raise ValueError("reused dialogue revision")
            revisions.add(fact.revision)
            roots.add(anchor.root)
            sources.add(source.source_id)
            events.add(source.event_id)

        first = self.history[0]
        if first.basis is not None:
            raise ValueError("initial reading is grounded in the pair")
        add(self.left, first.at)
        add(self.right, first.at)
        previous = first.at
        for reading in self.history[1:]:
            basis = reading.basis
            if not isinstance(basis, Anchor) or basis.fact.source.occurred_at <= previous:
                raise ValueError("revision requires a new observation after the preceding reading")
            if basis.fact.revision <= max(revisions):
                raise ValueError("expected a later dialogue revision")
            add(basis, reading.at)
            previous = reading.at

    @property
    def version(self) -> int:
        return len(self.history)

    @property
    def current(self) -> Reading:
        return self.history[-1]

    def revise(self, reading: Reading, *, expected_version: int) -> Relation:
        if type(expected_version) is not int or expected_version != self.version:
            raise ValueError("stale relation version")
        return Relation(self.left, self.right, self.hypothesis_id, (*self.history, reading))

    def as_of(self, at: datetime) -> Reading | None:
        instant = _utc(at)
        return next((r for r in reversed(self.history) if r.at <= instant), None)

    async def verify(self, engine: BrainEngine) -> None:
        """Check the registered observations. Attribution and annotations remain host inputs."""
        if self.current.at > _utc(engine.clock.now_utc()):
            raise ValueError("future reading")
        for anchor in (self.left, self.right, *(r.basis for r in self.history if r.basis is not None)):
            fact = anchor.fact
            if await load_fact(engine, scope=fact.scope, source_id=fact.source.source_id) != fact:
                raise ValueError("source or revision differs from the journal")
