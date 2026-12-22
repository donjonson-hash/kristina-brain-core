"""Private consequence comparisons following one independently audited choice."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING

from .affect_shadow import _key, _unit, _utc
from .self_inquiry import Tick
from .self_promise import Answer, Terms
from .self_regard import Regard, Snapshot, capture
from .self_responsibility import (
    Acknowledgment,
    Audit,
    Change,
    Entry,
    Frame,
    Recall,
    Situation,
    audit,
    compare,
    freeze,
)
from .self_review import Observed
from .self_standards import Forecast, Position, Source
from .value_discovery import Comparison

if TYPE_CHECKING:
    from .engine import BrainEngine


@dataclass(frozen=True, slots=True)
class Result(Entry):
    """A separately observed consequence. A choice or projection does not prove this."""
    fact: Observed
    outcome: str

    def __post_init__(self) -> None:
        Entry.__post_init__(self)
        _key(self.outcome)
        if self.at < self.fact.case.act.event.at or self.known_at < self.fact.known_at:
            raise ValueError("result cannot precede its act or be linked before confirmation")


@dataclass(frozen=True, slots=True)
class Valuation(Entry):
    """Two private ratings with one varying dimension. None withdraws the pair."""
    result: Result
    author: str
    revision: int
    actual: float | None
    alternative: float | None
    breach: Acknowledgment | None = None

    def __post_init__(self) -> None:
        Entry.__post_init__(self)
        if (self.author != self.result.fact.case.act.observer or type(self.revision) is not int
                or self.revision < 1 or self.at <= self.result.known_at):
            raise ValueError("need a later versioned comparison by the owner")
        if self.breach is not None and (self.breach.fact != self.result.fact or self.at <= self.breach.known_at
                                        or not self.breach.intentional):
            raise ValueError("need the exact earlier acknowledgment")
        if (self.actual is None) != (self.alternative is None):
            raise ValueError("need a complete contrast or an explicit withdrawal")
        for x in (self.actual, self.alternative):
            if x is not None:
                _unit(x)

    @property
    def score(self) -> float | None:
        if self.actual is None or self.alternative is None:
            return None
        if self.breach is None:
            # Same conduct, observed outcome versus the owner's reference outcome.
            return self.actual - self.alternative
        # Same outcome, actual breach versus hypothetical fulfillment.
        return max(0.0, self.alternative - self.actual)


@dataclass(frozen=True, slots=True)
class Reading:
    valuation: Valuation
    tick: Tick


@dataclass(frozen=True, slots=True)
class Report:
    audit: Audit
    result: Result | None
    history: tuple[Reading, ...]
    satisfaction: float | None
    approval: bool | None
    regret: float | None
    without_event: Regard
    with_event: Regard
    as_of: datetime
    reserved: frozenset[str]


def _read(rows: dict[int, Valuation], clock: tuple[Tick, ...]) -> tuple[list[Reading], float | None]:
    previous = None
    history = []
    current = None
    for index in range(1, len(rows) + 1):
        row = rows.get(index)
        if row is None or (previous and previous.known_at >= row.at):
            raise ValueError("need consecutive non-overlapping personal revisions")
        previous = row
        tick = next((t for t in clock if row.known_at < t.at), None)
        newer = rows.get(index + 1)
        if not tick or tick.trigger != "free" or (newer and newer.known_at < tick.at):
            continue
        history.append(Reading(row, tick))
        if newer is None:
            current = row.score
    return history, current


@dataclass(frozen=True, slots=True)
class Study:
    """Two time cuts reconstructed from the same source. Audit and regard share one receipt."""
    frame: Frame
    snapshot: Snapshot

    def __post_init__(self) -> None:
        if self.frame.at >= self.snapshot.at:
            raise ValueError("need a distinct later cut")
        fact = self.fact
        if fact and fact.case.act.event.at <= self.frame.at:
            raise ValueError("the comparison must precede the actual choice")

    @property
    def fact(self) -> Observed | None:
        review = self.frame.review
        matches = [f for f in self.snapshot.choices
                   if f.prospect == review.terms.wish.prospect and f.formation == review.formation]
        if len(matches) != 1:
            raise ValueError("missing original intention or opportunity in the later history")
        return matches[0].fact

    def evaluate(self, situation: Situation, *, changes: Iterable[Change] = (), recall: Recall | None = None,
                 account: Acknowledgment | None = None, result: Result | None = None,
                 comparisons: Iterable[Comparison] = (), valuations: Iterable[Valuation] = ()) -> Report:
        cut = self.snapshot.at
        pair = compare(self.frame, situation, changes=changes, recall=recall)
        verified = audit(pair, at=cut, observations=() if self.fact is None else (self.fact,), account=account)
        if result and result.known_at >= cut:
            result = None
        if result and result.fact != verified.fact:
            raise ValueError("a result belongs to exactly one confirmed act")

        reserved = set(self.snapshot.reserved | self.frame.reserved)

        def reserve(key: str) -> None:
            if key in reserved:
                raise ValueError("each independent judgment needs its own grounds")
            reserved.add(key)

        for entry in (situation, *pair.changes, pair.recall, verified.account, result):
            if entry is not None:
                reserve(entry.basis)

        reviews = tuple(r for r in comparisons if r.known_at < cut)
        # Reuse the full behavioral record exactly once. Breach is not another choice.
        snapshot = replace(self.snapshot, reserved=frozenset(reserved))
        with_event = snapshot.evaluate(reviews)
        key = situation.prospect.scene.event
        other = replace(snapshot, choices=tuple(f for f in snapshot.choices if f.prospect.scene.event != key))
        without_event = other.evaluate(r for r in reviews if r.key != key)
        approval = True if key in with_event.endorsed else False if key in with_event.reconsidered else None

        reserved.update(r.basis for r in reviews)
        outcomes: dict[int, Valuation] = {}
        promises: dict[int, Valuation] = {}
        for row in valuations:
            if row.known_at >= cut:
                continue
            if row.result != result:
                raise ValueError("unrelated or unavailable result")
            if row.breach is not None and (verified.outcome != "deliberate_breach" or row.breach != verified.account):
                raise ValueError("no matching deliberate breach in this branch")
            book = outcomes if row.breach is None else promises
            if row.revision in book:
                if book[row.revision] != row:
                    raise ValueError("conflicting valuation")
                continue
            reserve(row.basis)
            book[row.revision] = row
        gains, satisfaction = _read(outcomes, snapshot.clock)
        losses, regret = _read(promises, snapshot.clock)
        readings = tuple(sorted(gains + losses, key=lambda r: (r.tick.at, r.valuation.basis)))
        return Report(verified, result, readings, satisfaction, approval, regret, without_event, with_event,
                      cut, frozenset(reserved))


async def reconstruct(engine: BrainEngine, source: Source, *, terms: Terms, answers: Iterable[Answer],
                      before: datetime, at: datetime, forecasts: Iterable[Forecast] = (),
                      positions: Iterable[Position] = ()) -> Study:
    """Bind the original promise and the later, independently confirmed act without a second journal."""
    before, cut = _utc(before), _utc(at)
    if before >= cut:
        raise ValueError("need a distinct later cut")
    estimates, views = tuple(forecasts), tuple(positions)
    decisions = tuple(a for a in answers if a.known_at < cut)
    if any(a.known_at >= before for a in decisions):
        raise ValueError("late answers cannot replace a frozen promise decision")
    frame = await freeze(engine, source, terms=terms, answers=decisions, at=before,
                         forecasts=estimates, positions=views)
    plan = terms.wish.prospect
    snapshot = await capture(engine, source, outlook_basis=plan.outlook_basis, context=plan.scene.context,
                             at=cut, forecasts=estimates, positions=views)
    if snapshot.reserved.intersection({terms.wish.basis, terms.basis, *(a.basis for a in decisions)}):
        raise ValueError("later evidence reused grounds for the original promise decision")
    return Study(frame, snapshot)
