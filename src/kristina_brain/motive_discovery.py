"""Private search for a missing condition on an earlier appraisal forecast."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from .affect_shadow import _utc
from .motive_confidence import Audit, Case, Forecast, Group, assess
from .motive_reconsideration import _basis, _fresh_opposition, _independent, _opportunities, _visible
from .self_inquiry import Tick

VERSION = "motive-discovery-1"
Phase = Literal["search", "incomplete", "selected", "supported", "rejected"]


@dataclass(frozen=True, slots=True)
class Rule:
    name: str
    # Twice the midpoint between the two closest opposing observations.
    twice_cut: int
    high_positive: bool

    def predict(self, value: int) -> bool:
        return (2 * value >= self.twice_cut) == self.high_positive


@dataclass(frozen=True, slots=True)
class Revision:
    version: int
    tick: Tick
    phase: Phase
    remaining: tuple[Rule, ...]
    selected: Rule | None
    comparisons: tuple[Group, ...]
    checks: tuple[Group, ...]
    audit: Audit = field(repr=False)
    basis: tuple[Case, ...] = field(repr=False)


@dataclass(frozen=True, slots=True)
class Search:
    original: Forecast = field(repr=False)
    revisions: tuple[Revision, ...]
    superseded: bool

    @property
    def current(self) -> Revision | None:
        return self.revisions[-1] if self.revisions and not self.superseded else None


def _proposals(audit: Audit, labels: dict[str, Case]) -> tuple[Rule, ...]:
    """One split per fully observed field. No trial data participates in fitting."""
    samples: list[tuple[bool, dict[str, int]]] = []
    for group in (*audit.forecast.grounds, *audit.checks):
        if not group.signs:
            continue
        if len(group.signs) != 1:
            return ()
        sign, = group.signs
        samples.extend((sign, dict(labels[e.action_id].observations)) for e in group.evidence)
    names = set.intersection(*(set(values) for _, values in samples)) if samples else set()
    rules = []
    for name in sorted(names):
        pos = [values[name] for sign, values in samples if sign]
        neg = [values[name] for sign, values in samples if not sign]
        if pos and neg:
            if max(neg) < min(pos):
                rules.append(Rule(name, max(neg) + min(pos), True))
            elif max(pos) < min(neg):
                rules.append(Rule(name, max(pos) + min(neg), False))
    return tuple(rules)


def _prediction(rule: Rule, group: Group, labels: dict[str, Case]) -> bool | None:
    values = {dict(labels[e.action_id].observations).get(rule.name) for e in group.evidence}
    predictions = {rule.predict(v) for v in values if v is not None}
    if None in values or len(predictions) != 1:
        return None
    return next(iter(predictions))


def _compare(
    rules: tuple[Rule, ...], groups: tuple[Group, ...], labels: dict[str, Case],
) -> tuple[tuple[Rule, ...], bool]:
    # Missing data never counts as a correct prediction or eliminates a rival.
    remaining = []
    complete = True
    for rule in rules:
        refuted = False
        for group in groups:
            expected = _prediction(rule, group, labels)
            if expected is None or len(group.signs) != 1:
                complete = False
            elif group.signs != {expected}:
                refuted = True
        if not refuted:
            remaining.append(rule)
    return tuple(remaining), complete


def discover(forecast: Forecast, rows: Iterable[Case], *, ticks: Iterable[Tick], at: datetime) -> Search:
    """Replay proposal, competition and independent confirmation on separate episodes."""
    cut = _utc(at)
    ledger = tuple(rows)
    final = assess(forecast, ledger, at=cut)
    history: list[Revision] = []
    seen: set[str] = set()
    previous: tuple[Group, ...] = ()
    choice: Revision | None = None

    def intact(audit: Audit, labels: dict[str, Case]) -> bool:
        if audit.stale or not history:
            return not audit.stale
        last = history[-1]
        # Even an earlier act reported late in another context can invalidate independence.
        return (set(last.audit.checks) <= set(audit.checks)
                and set(last.comparisons) <= set(_independent(audit, labels, history[0].tick.at))
                and (choice is None or set(last.checks) <= set(_independent(audit, labels, choice.tick.at))))

    for tick in _opportunities(forecast, ticks, cut):
        audit = assess(forecast, ledger, at=tick.at)
        labels = _visible(ledger, tick.at)
        if not intact(audit, labels):
            return Search(forecast, tuple(history), True)
        if not history:
            if _fresh_opposition(audit, seen) and tick.trigger == "free":
                pool = _proposals(audit, labels)
                history.append(Revision(2, tick, "search" if pool else "incomplete", pool, None, (), (),
                                        audit, _basis(audit, labels)))
            continue

        opening = history[0]
        if not opening.remaining or history[-1].phase == "rejected":
            continue
        groups = _independent(audit, labels, opening.tick.at)
        if groups == previous:
            continue
        previous = groups
        if tick.trigger != "free":
            continue

        selected = choice.selected if choice else None
        rules = (selected,) if selected else opening.remaining
        remaining, complete = _compare(rules, groups, labels)
        checks = _independent(audit, labels, choice.tick.at) if choice else ()
        phase: Phase
        if not remaining:
            phase = "rejected"
        elif not complete:
            phase = "incomplete"
        elif choice:
            # Completeness above already excludes mixed signs within a group.
            both = {sign for group in checks for sign in group.signs} == {True, False}
            phase = "supported" if both else "selected"
        elif len(remaining) == 1:
            phase = "selected"
            selected, = remaining
        else:
            phase = "search"
        revision = Revision(len(history) + 2, tick, phase, remaining, selected, groups, checks, audit, _basis(audit, labels))
        history.append(revision)
        if selected and choice is None:
            choice = revision

    labels = _visible(ledger, cut)
    stale = not intact(final, labels)
    if choice and choice.selected and history[-1].phase in ("supported", "selected"):
        # An unreviewed contradiction must not leave an actionable current conclusion.
        remaining, complete = _compare((choice.selected,), _independent(final, labels, history[0].tick.at), labels)
        stale |= not remaining or not complete
    return Search(forecast, tuple(history), stale)
