"""Private, prospective reconsideration of an overly broad personal forecast."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from .affect_shadow import _utc
from .motive_confidence import Audit, Case, Forecast, Group, assess
from .self_inquiry import Tick

VERSION = "motive-reconsideration-1"
Finding = Literal["possible_error", "narrowed", "alternative_failed"]


@dataclass(frozen=True, slots=True)
class Alternative:
    """Both signs are inferred from earlier episodes. Neither is a requested conclusion."""

    positive_when_finished: bool

    def predict(self, finished: bool) -> bool:
        return self.positive_when_finished == finished


@dataclass(frozen=True, slots=True)
class Trial:
    group: Group
    finished: bool
    expected: bool

    @property
    def matches(self) -> bool:
        return self.group.signs == {self.expected}


@dataclass(frozen=True, slots=True)
class Revision:
    version: int
    parent: int
    tick: Tick
    finding: Finding
    audit: Audit = field(repr=False)
    alternative: Alternative | None
    trials: tuple[Trial, ...]
    basis: tuple[Case, ...] = field(repr=False)


@dataclass(frozen=True, slots=True)
class Record:
    original: Forecast = field(repr=False)
    revisions: tuple[Revision, ...]
    superseded: bool

    @property
    def current(self) -> Revision | None:
        return self.revisions[-1] if self.revisions and not self.superseded else None


def _visible(ledger: tuple[Case, ...], at: datetime) -> dict[str, Case]:
    labels: dict[str, Case] = {}
    for row in ledger:
        key = row.outcome.enacted.action.event.event_id
        view = row.outcome.assessment
        if view.known_at < at and (key not in labels or labels[key].outcome.assessment.version < view.version):
            labels[key] = row
    return labels


def _basis(audit: Audit, labels: dict[str, Case]) -> tuple[Case, ...]:
    return tuple(labels[e.action_id] for g in (*audit.forecast.grounds, *audit.checks) for e in g.evidence)


def _condition(group: Group, labels: dict[str, Case]) -> bool | None:
    flags = {labels[e.action_id].topic_finished for e in group.evidence}
    return next(iter(flags)) if len(flags) == 1 else None


def _propose(audit: Audit, labels: dict[str, Case]) -> Alternative | None:
    signs: dict[bool, bool] = {}
    for group in (*audit.forecast.grounds, *audit.checks):
        if not group.signs:
            continue
        flag = _condition(group, labels)
        if flag is None or len(group.signs) != 1:
            return None
        positive, = group.signs
        if signs.setdefault(flag, positive) != positive:
            return None
    if len(signs) != 2 or signs[True] == signs[False]:
        return None
    return Alternative(signs[True])


def _independent(audit: Audit, labels: dict[str, Case], after: datetime) -> tuple[Group, ...]:
    # Exclude the entire originating situation, including late continuations.
    used = {r.origin for r in labels.values()
            if r.outcome.enacted.trace.decision.fact.source.occurred_at <= after}
    return tuple(g for g in audit.checks if g.origin not in used and g.signs)


def _trials(opening: Revision, audit: Audit, labels: dict[str, Case]) -> tuple[Trial, ...]:
    rule = opening.alternative
    if rule is None:
        return ()
    trials = []
    for group in _independent(audit, labels, opening.tick.at):
        flag = _condition(group, labels)
        if flag is not None:
            trials.append(Trial(group, flag, rule.predict(flag)))
    return tuple(trials)


def _intact(revisions: list[Revision], audit: Audit) -> bool:
    if audit.stale:
        return False
    return all(g in audit.checks for rev in revisions for g in rev.audit.checks)


def _opportunities(forecast: Forecast, ticks: Iterable[Tick], cut: datetime) -> tuple[Tick, ...]:
    clock: dict[datetime, Tick] = {}
    for tick in ticks:
        if type(tick) is not Tick:
            raise ValueError("expected typed reflection opportunities")
        if forecast.at < tick.at < cut and clock.setdefault(tick.at, tick) != tick:
            raise ValueError("conflicting triggers")
    return tuple(sorted(clock.values(), key=lambda t: t.at))


def _fresh_opposition(audit: Audit, seen: set[str]) -> bool:
    opposing = {g.origin for g in audit.checks if g.signs == {not audit.forecast.positive}}
    fresh = opposing - seen
    seen.update(opposing)
    return bool(fresh)


def reconsider(forecast: Forecast, rows: Iterable[Case], *, ticks: Iterable[Tick], at: datetime) -> Record:
    """Replay one hypothesis. Only the first opportunity after new evidence may start a revision."""
    cut = _utc(at)
    ledger = tuple(rows)
    final = assess(forecast, ledger, at=cut)
    revisions: list[Revision] = []
    seen_opposition: set[str] = set()
    previous_tests: tuple[Trial, ...] = ()
    for tick in _opportunities(forecast, ticks, cut):
        audit = assess(forecast, ledger, at=tick.at)
        if not _intact(revisions, audit):
            return Record(forecast, tuple(revisions), True)
        labels = _visible(ledger, tick.at)
        if not revisions:
            if _fresh_opposition(audit, seen_opposition) and tick.trigger == "free":
                revisions.append(Revision(2, 1, tick, "possible_error", audit, _propose(audit, labels), (),
                                          _basis(audit, labels)))
            continue

        opening = revisions[0]
        tests = _trials(opening, audit, labels)
        if tests == previous_tests:
            continue
        previous_tests = tests
        if tick.trigger != "free":
            continue
        # Evaluate all comparable groups together. No picking the most convenient outcome.
        finding: Finding
        if any(t.group.signs == {not t.expected} for t in tests):
            finding = "alternative_failed"
        elif all(t.matches for t in tests) and {t.finished for t in tests} == {True, False}:
            finding = "narrowed"
        else:
            continue
        if revisions[-1].finding != finding:
            parent = revisions[-1].version
            revisions.append(Revision(parent + 1, parent, tick, finding, audit, opening.alternative, tests,
                                      _basis(audit, labels)))

    stale = not _intact(revisions, final)
    if revisions and revisions[-1].finding == "narrowed":
        labels = _visible(ledger, cut)
        stale |= any(not t.matches for t in _trials(revisions[0], final, labels))
    return Record(forecast, tuple(revisions), stale)
