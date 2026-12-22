"""Separate evidence of change, private recognition and provisional evaluation. Read only."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from math import fsum
from typing import TYPE_CHECKING, Literal

from .affect_shadow import _key, _utc
from .reappraisal import Mark
from .recovery import Signal
from .self_change import Direction, Plan, StudyResult, at_time
from .self_inquiry import Tick
from .self_knowledge import Trial
from .self_readiness import Budget, Log
from .self_review import Finding
from .value_learning import Effect, Learned, Review, _latest, derive

if TYPE_CHECKING:
    from .engine import BrainEngine

Axis = Literal["limit", "value"]
Attitude = Literal["approve", "disapprove", "balanced", "unknown", "conflict"]


@dataclass(frozen=True, slots=True)
class History:
    log: Log
    event: str
    plan: Plan
    budgets: tuple[Budget, ...]
    trials: tuple[Trial, ...]
    marks: tuple[Mark, ...]
    signals: tuple[Signal, ...]

    async def study(self, engine: BrainEngine, cut: datetime) -> StudyResult | None:
        return await at_time(engine, self.log, event=self.event, at=cut, plan=self.plan, budgets=self.budgets,
                             trials=self.trials, marks=self.marks, signals=self.signals)

    def reserved(self, cut: datetime) -> set[str]:
        keys = {r.scene.event for r in self.log.forecasts if r.scene.at < cut}
        keys.update(k for r in self.log.history if r.known_at < cut for k in (r.key, r.basis))
        keys.update(k for t in self.trials if t.review.known_at < cut
                    for k in (t.review.tradeoff.act.event.event_id, t.review.basis))
        keys.update(k for b in self.budgets if b.known_at < cut
                    for k in (b.basis, b.fact.source.source_id, b.fact.source.event_id))
        keys.update(m.note.interpretation_id for m in self.marks if m.known_at < cut)
        keys.update(s.event_id for s in self.signals if s.known_at < cut)
        return keys


@dataclass(frozen=True, slots=True)
class Change:
    target: Finding
    plan: Plan
    axis: Axis
    direction: Direction
    blocks: tuple[tuple[Trial, ...], ...]


@dataclass(frozen=True, slots=True)
class Notice:
    change: Change
    tick: Tick


@dataclass(frozen=True, slots=True)
class Outcome:
    """Comparable ratings of one concern in two periods, with no input weight or verdict."""

    goal: str
    before: float | None
    after: float | None

    def __post_init__(self) -> None:
        _key(self.goal)
        for value in (self.before, self.after):
            if value is not None and (type(value) not in (int, float) or not -1 <= value <= 1):
                raise ValueError("expected signed effects in [-1, 1]")


@dataclass(frozen=True, slots=True)
class Comparison:
    notice: Notice
    author: str
    version: int
    basis: str
    at: datetime
    known_at: datetime
    outcomes: tuple[Outcome, ...]

    def __post_init__(self) -> None:
        _key(self.basis)
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if (self.author != self.notice.change.target.forecast.scene.study.observer
                or not self.notice.tick.at < self.at <= self.known_at
                or type(self.version) is not int or self.version < 1):
            raise ValueError("need a later comparison by the owner")
        if (type(self.outcomes) is not tuple or len(self.outcomes) < 2
                or any(not isinstance(o, Outcome) for o in self.outcomes)
                or len({o.goal for o in self.outcomes}) != len(self.outcomes)):
            raise ValueError("need distinct concerns")


@dataclass(frozen=True, slots=True)
class Appraisal:
    tick: Tick
    comparison: Comparison
    priorities: Learned
    score: float | None
    attitude: Attitude


@dataclass(frozen=True, slots=True)
class Reflection:
    notice: Notice
    history: tuple[Appraisal, ...]
    superseded: bool
    latest_version: int
    priorities_revised: bool

    @property
    def current(self) -> Appraisal | None:
        if self.superseded or self.priorities_revised or not self.history:
            return None
        if self.history[-1].comparison.version != self.latest_version:
            return None
        return self.history[-1]


@dataclass(frozen=True, slots=True)
class Report:
    study: StudyResult | None
    reflections: tuple[Reflection, ...]


def _changes(study: StudyResult | None) -> tuple[Change, ...]:
    if study is None or study.pooled.source.finding is None:
        return ()
    result = []
    axes: tuple[Axis, ...] = ("limit", "value")
    for axis in axes:
        shift = study.limit if axis == "limit" else study.value
        if not shift.supported or shift.direction is None:
            continue
        roles = ("lower", "upper") if axis == "limit" else ("inquiry", "rest")
        blocks = tuple(tuple(r for r in b.evidence if r.contribution in roles)
                       for b in (study.before, study.candidate, study.check))
        result.append(Change(study.pooled.source.finding, study.plan, axis, shift.direction, blocks))
    return tuple(result)


def _evaluate(row: Comparison, preferences: tuple[Review, ...], tick: Tick) -> Appraisal:
    observed = row.notice.change.target.observed
    if observed is None:
        raise ValueError("missing focal act")
    goals = [Effect(o.goal, None, None, None) for o in row.outcomes]
    weights = derive(observed.case.act, preferences, effects=goals, expected_cost=None,
                     version=row.version, basis=row.basis, known_at=tick.at)
    if weights.status == "conflict":
        return Appraisal(tick, row, weights, None, "conflict")
    scores = {p.goal: p.weight for p in weights.perspective.priorities}
    terms = []
    for item in row.outcomes:
        if item.before is None or item.after is None or item.goal not in scores:
            return Appraisal(tick, row, weights, None, "unknown")
        terms.append(scores[item.goal] * (item.after - item.before))
    score = fsum(terms)
    attitude: Attitude = "balanced" if abs(score) <= 1e-12 else "approve" if score > 0 else "disapprove"
    return Appraisal(tick, row, weights, score, attitude)


async def replay(engine: BrainEngine, history: History, *, ticks: Iterable[Tick], at: datetime,
                 preferences: Iterable[Review] = (), comparisons: Iterable[Comparison] = ()) -> Report:
    """A free tick carries no target or conclusion. Reconstruct each axis from the original logs."""
    cut = _utc(at)
    clock: dict[datetime, Tick] = {}
    for tick in ticks:
        if tick.at < cut and clock.setdefault(tick.at, tick) != tick:
            raise ValueError("conflicting triggers")
    ordered = sorted(clock.values(), key=lambda t: t.at)
    first: dict[Change, Tick] = {}
    visible: dict[datetime, tuple[Change, ...]] = {}
    for tick in ordered:
        visible[tick.at] = _changes(await history.study(engine, tick.at))
        for change in visible[tick.at]:
            first.setdefault(change, tick)
    final = await history.study(engine, cut)
    active = _changes(final)
    notices = [Notice(change, tick) for change, tick in first.items() if tick.trigger == "free"]

    prior = tuple(r for r in preferences if r.known_at < cut)
    used = history.reserved(cut)
    for r in prior:
        act = r.tradeoff.act
        if act.event.event_id in used or r.basis in used:
            raise ValueError("change evidence cannot also establish a personal priority")
    used.update(k for r in prior for k in (r.tradeoff.act.event.event_id, r.basis))
    versions: dict[Notice, dict[int, Comparison]] = {n: {} for n in notices}
    for row in comparisons:
        if row.known_at >= cut:
            continue
        if row.notice not in versions:
            raise ValueError("unreproducible notice")
        book = versions[row.notice]
        if book.setdefault(row.version, row) != row:
            raise ValueError("conflicting comparison version")

    results = []
    for notice, book in versions.items():
        scene = notice.change.target.forecast.scene
        if any(r.tradeoff.act.recipient != scene.recipient for r in prior):
            raise ValueError("unrelated priority history")
        previous = None
        events = []
        for index in range(1, len(book) + 1):
            item = book.get(index)
            if item is None or item.basis in used or (previous and previous.known_at >= item.at):
                raise ValueError("need successive versions with independent grounds")
            if previous and {o.goal for o in previous.outcomes} != {o.goal for o in item.outcomes}:
                raise ValueError("a revision must compare the same concerns")
            previous = item
            used.add(item.basis)
            opportunity = next((t for t in ordered if t.at > item.known_at), None)
            # A new version may displace an unexamined one. Never revive a prompted assessment.
            if opportunity is None or opportunity.trigger != "free":
                continue
            if any(other.known_at < opportunity.at and other.version > index for other in book.values()):
                continue
            if notice.change not in visible[opportunity.at]:
                continue
            events.append(_evaluate(item, prior, opportunity))

        # A revised priority history can retire the latest attitude without undoing the notice.
        revised = False
        if events:
            latest = events[-1].priorities
            current = _latest(latest.perspective.action, prior, cut, latest.perspective.basis)
            revised = current != latest.evidence
        results.append(Reflection(notice, tuple(events), notice.change not in active, len(book), revised))
    return Report(final, tuple(results))
