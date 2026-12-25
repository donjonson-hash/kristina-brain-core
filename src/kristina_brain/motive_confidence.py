"""Test a frozen prediction of one's own later appraisal. Never revise the underlying experience."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from .affect_shadow import _key, _utc
from .ambivalence import Topic
from .motive_aftereffect import Side
from .motive_learning import Evidence, Outcome, _evidence

VERSION = "motive-confidence-1"
Finding = Literal["unformed", "stale", "untested", "supported", "mixed", "opposed"]


@dataclass(frozen=True, slots=True)
class Encounter:
    """The host measured own energy before the turn and annotated the request before choice."""

    energy_at: datetime
    repeated: bool | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "energy_at", _utc(self.energy_at))
        if self.repeated is not None and type(self.repeated) is not bool:
            raise ValueError("expected a request annotation or unknown")


@dataclass(frozen=True, slots=True)
class Case:
    """Host labels fixed before the action. One origin can cover several related acts."""

    outcome: Outcome = field(repr=False)
    context: str | None
    origin: str | None
    tagged_at: datetime
    topic_finished: bool | None = None
    measurements: tuple[tuple[str, int], ...] = field(default=(), repr=False)
    encounter: Encounter | None = field(default=None, repr=False)

    @property
    def observations(self) -> tuple[tuple[str, int], ...]:
        topic = () if self.topic_finished is None else (("topic_finished", int(self.topic_finished)),)
        return topic + self.measurements

    def __post_init__(self) -> None:
        if type(self.outcome) is not Outcome:
            raise ValueError("expected an enacted choice with its own assessment")
        if self.topic_finished is not None and type(self.topic_finished) is not bool:
            raise ValueError("expected a pre-choice observation or unknown")
        if type(self.measurements) is not tuple:
            raise ValueError("expected immutable pre-choice measurements")
        names = {"topic_finished"}
        for pair in self.measurements:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("expected a name and a measurement")
            name, value = pair
            _key(name)
            if name in names or type(value) is not int:
                raise ValueError("expected unique integer measurements")
            names.add(name)
        object.__setattr__(self, "measurements", tuple(sorted(self.measurements)))
        for label in (self.context, self.origin):
            if label is not None:
                _key(label)
        object.__setattr__(self, "tagged_at", _utc(self.tagged_at))
        decision = self.outcome.enacted.decision
        if self.encounter is not None:
            energy = dict(self.measurements).get("energy")
            start = self.outcome.enacted.trace.decision.experience.view.at
            if (type(self.encounter) is not Encounter or energy is None or not 0 <= energy <= 100
                    or not start < self.encounter.energy_at < decision.fact.source.occurred_at):
                raise ValueError("need own energy measured within this episode before the incoming turn")
        if not decision.fact.source.occurred_at <= self.tagged_at < decision.experience.view.at:
            raise ValueError("context must be known before the choice")


@dataclass(frozen=True, slots=True)
class Group:
    origin: str
    evidence: tuple[Evidence, ...]

    @property
    def signs(self) -> frozenset[bool]:
        return frozenset(e.value > 0 for e in self.evidence if e.value is not None and abs(e.value) > 1e-12)


@dataclass(frozen=True, slots=True)
class Forecast:
    topic: Topic
    side: Side
    context: str
    at: datetime
    grounds: tuple[Group, ...]
    snapshot: tuple[Case, ...] = field(repr=False)

    @property
    def positive(self) -> bool | None:
        # Each independent situation has at most one signed vote, regardless of intensity.
        balance = sum((True in g.signs) - (False in g.signs) for g in self.grounds)
        return balance > 0 if balance else None


@dataclass(frozen=True, slots=True)
class Audit:
    forecast: Forecast
    at: datetime
    checks: tuple[Group, ...]
    stale: bool

    @property
    def supporting(self) -> int:
        expected = self.forecast.positive
        return sum(g.signs == {expected} for g in self.checks)

    @property
    def opposing(self) -> int:
        expected = self.forecast.positive
        return sum(g.signs == {not expected} for g in self.checks)

    @property
    def conflicting(self) -> int:
        return sum(len(g.signs) > 1 for g in self.checks)

    @property
    def confidence(self) -> float | None:
        count = self.supporting + self.opposing + self.conflicting
        if self.stale or self.forecast.positive is None or not count:
            return None
        return max(0, self.supporting - self.opposing) / (1 + count)

    @property
    def finding(self) -> Finding:
        if self.stale:
            return "stale"
        if self.forecast.positive is None:
            return "unformed"
        if self.confidence is None:
            return "untested"
        if self.conflicting or (self.supporting and self.opposing):
            return "mixed"
        return "supported" if self.supporting else "opposed"


def _cut(
    topic: Topic, side: Side, rows: Iterable[Case], at: datetime,
) -> tuple[tuple[Case, ...], dict[str, Case], tuple[Evidence, ...]]:
    versions: dict[tuple[str, int], Case] = {}
    by_action: dict[str, Case] = {}
    for row in rows:
        if type(row) is not Case:
            raise ValueError("need typed historical cases")
        outcome = row.outcome
        if outcome.assessment.known_at >= at:
            continue
        key = outcome.enacted.action.event.event_id
        first = by_action.setdefault(key, row)
        if (first.context, first.origin, first.tagged_at, first.observations, first.encounter) != (
            row.context, row.origin, row.tagged_at, row.observations, row.encounter
        ):
            raise ValueError("cannot relabel a situation after observing its outcome")
        if versions.setdefault((key, outcome.assessment.version), row) != row:
            raise ValueError("conflicting case version")
    snapshot = tuple(versions[k] for k in sorted(versions))
    evidence = _evidence(topic, side, (r.outcome for r in snapshot), cut=at)
    return snapshot, by_action, evidence


def _groups(context: str, labels: dict[str, Case], evidence: Iterable[Evidence]) -> tuple[Group, ...]:
    grouped: dict[str, list[Evidence]] = {}
    for item in evidence:
        row = labels[item.action_id]
        if row.context == context and row.origin is not None:
            grouped.setdefault(row.origin, []).append(item)
    return tuple(Group(k, tuple(grouped[k])) for k in sorted(grouped))


def freeze(topic: Topic, side: Side, context: str, rows: Iterable[Case], *, at: datetime) -> Forecast:
    """No caller-supplied conclusion, confidence, or test outcome."""
    _key(context)
    if type(topic) is not Topic or side not in ("contact", "distance"):
        raise ValueError("expected a topic and a known motive")
    at = _utc(at)
    snapshot, labels, evidence = _cut(topic, side, rows, at)
    return Forecast(topic, side, context, at, _groups(context, labels, evidence), snapshot)


def assess(forecast: Forecast, rows: Iterable[Case], *, at: datetime) -> Audit:
    """Full ledger required. Later revisions never rewrite the original prediction."""
    at = _utc(at)
    if at <= forecast.at:
        raise ValueError("assessment must follow the forecast")
    ledger = tuple(rows)
    if freeze(forecast.topic, forecast.side, forecast.context, ledger, at=forecast.at) != forecast:
        raise ValueError("missing or altered forecast history")
    _, labels, evidence = _cut(forecast.topic, forecast.side, ledger, at)
    earlier = tuple(g for g in evidence if g.at < forecast.at)
    stale = _groups(forecast.context, labels, earlier) != forecast.grounds
    if stale or forecast.positive is None:
        return Audit(forecast, at, (), stale)

    # A new annotation on an old event is not a new trial. Neither is a continuation
    # of an episode that began before the prediction, even under another action ID.
    used = {r.origin for r in labels.values()
            if r.outcome.enacted.trace.decision.fact.source.occurred_at <= forecast.at}
    checks = (e for e in evidence if labels[e.action_id].origin not in used)
    return Audit(forecast, at, _groups(forecast.context, labels, checks), False)
