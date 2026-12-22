"""Paired private decisions and a separate audit of the subsequently confirmed action."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from .affect_shadow import _key, _utc
from .direction_gap import Prospect, projected_losses
from .self_direction import EPS
from .self_inquiry import Tick
from .self_promise import Answer, PrivatePromise, Review, Terms, replay
from .self_review import Observed, _check
from .self_standards import Forecast, Position, Source

if TYPE_CHECKING:
    from .engine import BrainEngine

Availability = Literal["both", "first_only", "second_only", "unknown"]
State = Literal["none", "active", "revised", "exception", "released", "uncertain"]
Outcome = Literal["pending", "no_promise", "released", "exception", "unknown", "constrained", "impossible",
                  "matched", "kept", "unmet", "deliberate_breach"]


@dataclass(frozen=True, slots=True)
class Entry:
    basis: str
    at: datetime
    known_at: datetime

    def __post_init__(self) -> None:
        _key(self.basis)
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if self.known_at < self.at:
            raise ValueError("premature evidence")


@dataclass(frozen=True, slots=True)
class Situation(Entry):
    prospect: Prospect
    first_value: float
    second_value: float
    availability: Availability
    deadline: bool | None

    def __post_init__(self) -> None:
        Entry.__post_init__(self)
        for x in (self.first_value, self.second_value):
            if type(x) not in (float, int) or not -1 <= x <= 1:
                raise ValueError("expected bounded local benefits")
        if (self.availability not in ("both", "first_only", "second_only", "unknown")
                or (self.deadline is not None and type(self.deadline) is not bool)):
            raise ValueError("invalid conditions")


@dataclass(frozen=True, slots=True)
class Personal(Entry):
    promise: PrivatePromise
    author: str
    version: int

    def __post_init__(self) -> None:
        Entry.__post_init__(self)
        if (self.author != self.promise.owner or self.at <= self.promise.at
                or type(self.version) is not int or self.version < 1):
            raise ValueError("need the owner's subsequent versioned evidence")


@dataclass(frozen=True, slots=True)
class Change(Personal):
    """One permitted narrowing of the conditions, or a terminal release."""
    kind: Literal["except_deadline", "release"]
    voluntary: bool

    def __post_init__(self) -> None:
        Personal.__post_init__(self)
        if self.kind not in ("except_deadline", "release") or self.voluntary is not True:
            raise ValueError("need an explicit voluntary change")


@dataclass(frozen=True, slots=True)
class Recall(Personal):
    aware: bool

    def __post_init__(self) -> None:
        Personal.__post_init__(self)
        if type(self.aware) is not bool:
            raise ValueError("unknown recall must not be inferred")


@dataclass(frozen=True, slots=True)
class Acknowledgment(Personal):
    fact: Observed
    intentional: bool

    def __post_init__(self) -> None:
        Personal.__post_init__(self)
        if self.at <= self.fact.known_at or type(self.intentional) is not bool:
            raise ValueError("need a separate retrospective account")


@dataclass(frozen=True, slots=True)
class Frame:
    at: datetime
    review: Review
    decision: Tick
    promise: PrivatePromise | None
    ticks: tuple[Tick, ...]
    reserved: frozenset[str]


async def freeze(engine: BrainEngine, source: Source, *, terms: Terms, answers: Iterable[Answer],
                 at: datetime, forecasts: Iterable[Forecast] = (), positions: Iterable[Position] = ()) -> Frame:
    """Reconstruct a genuine acceptance or decline before this event. No future receipt is read."""
    cut = _utc(at)
    plan = terms.wish.prospect
    if any(o.known_at < cut and o.case.act.event.event_id == plan.scene.event for o in source.observations):
        raise ValueError("cannot forecast an already confirmed action")
    estimates = tuple(f for f in forecasts if f.known_at < cut)
    views = tuple(p for p in positions if p.known_at < cut)
    report = await replay(engine, source, at=cut, wish=terms.wish, terms=terms, answers=answers,
                          forecasts=estimates, positions=views)
    if (report.status not in ("promised", "declined") or report.review is None or report.answer is None
            or report.decision is None or report.review.readiness != "favorable"):
        raise ValueError("need a resolved voluntary choice on comparable favorable terms")
    used = source.reserved(cut)
    used.update((terms.wish.basis, terms.basis, report.answer.basis))
    used.update(f.basis for f in estimates)
    used.update(p.basis for p in views)
    ticks = tuple(sorted({t for t in source.ticks if t.at < cut}, key=lambda t: t.at))
    return Frame(cut, report.review, report.decision, report.promise, ticks, frozenset(used))


@dataclass(frozen=True, slots=True)
class Scores:
    first: float
    second: float

    def choice(self, plan: Prospect) -> str | None:
        if abs(self.first - self.second) <= EPS:
            return None
        return plan.first.aim if self.first > self.second else plan.second.aim


@dataclass(frozen=True, slots=True)
class Pair:
    frame: Frame
    situation: Situation
    changes: tuple[Change, ...]
    recall: Recall | None
    state: State
    baseline: Scores | None
    effective: Scores | None

    @property
    def version(self) -> int:
        return len(self.changes) + 1


def compare(frame: Frame, situation: Situation, *, changes: Iterable[Change] = (),
            recall: Recall | None = None) -> Pair:
    """Ablate only the effect of the promise. No observed act or hindsight is an input."""
    review = frame.review
    terms = review.terms
    plan = terms.wish.prospect
    if (situation.prospect != plan or situation.known_at >= frame.at or situation.at <= frame.decision.at
            or situation.basis in frame.reserved):
        raise ValueError("need a fresh situation before the decision cut")
    used = set(frame.reserved)
    used.add(situation.basis)
    history = tuple(sorted({c for c in changes if c.known_at < frame.at}, key=lambda c: c.version))
    state: State = "none" if frame.promise is None else "active"
    since = frame.decision.at
    for version, change in enumerate(history, start=2):
        tick = next((t for t in frame.ticks if t.at > change.known_at), None)
        if (change.promise != frame.promise or change.version != version or change.basis in used
                or change.at <= since or not tick or tick.trigger != "free" or state == "released"):
            raise ValueError("need consecutive private changes on distinct free ticks")
        used.add(change.basis)
        since = tick.at
        if change.kind == "release":
            state = "released"
        elif version == 2:
            state = "uncertain" if situation.deadline is None else "exception" if situation.deadline else "revised"
        else:
            raise ValueError("the exception is already in force")

    if recall and recall.known_at >= frame.at:
        recall = None
    if recall and (recall.promise != frame.promise or recall.version != 1 + len(history)
                   or recall.at <= since or recall.basis in used or state == "released"):
        raise ValueError("recall must concern the exact active version")

    def pair(base: Scores | None, effective: Scores | None) -> Pair:
        return Pair(frame, situation, history, recall, state, base, effective)

    if situation.availability != "both":
        return pair(None, None)
    losses = projected_losses(plan, review.formation)
    assert losses is not None and plan.first.cost is not None and plan.second.cost is not None
    base = Scores(situation.first_value - losses[plan.first.aim] - plan.first.cost,
                  situation.second_value - losses[plan.second.aim] - plan.second.cost)
    if state in ("none", "released", "exception") or (recall is not None and not recall.aware):
        return pair(base, base)
    if state == "uncertain" or recall is None:
        return pair(base, None)
    assert terms.benefit is not None and terms.burden is not None and frame.promise is not None
    bonus, penalty = terms.benefit, -terms.burden
    a, b = (bonus, penalty) if plan.first.aim == frame.promise.aim else (penalty, bonus)
    return pair(base, Scores(base.first + a, base.second + b))


@dataclass(frozen=True, slots=True)
class Audit:
    pair: Pair
    fact: Observed | None
    account: Acknowledgment | None
    outcome: Outcome


def audit(pair: Pair, *, at: datetime, observations: Iterable[Observed] = (),
          account: Acknowledgment | None = None) -> Audit:
    """Audit only the confirmed choice. Scores never stand in for an observation."""
    cut = _utc(at)
    if cut <= pair.frame.at:
        raise ValueError("audit must follow the frozen comparison")
    facts = {f for f in observations if f.known_at < cut}
    if len(facts) > 1:
        raise ValueError("conflicting confirmed acts")
    fact = next(iter(facts), None)
    if account and account.known_at >= cut:
        account = None
    promise = pair.frame.promise
    plan = pair.situation.prospect
    if account:
        used = pair.frame.reserved | {pair.situation.basis, *(c.basis for c in pair.changes)}
        if (account.promise != promise or account.version != pair.version or account.fact != fact
                or account.basis in used or (pair.recall and account.basis == pair.recall.basis)
                or pair.state not in ("active", "revised")):
            raise ValueError("unrelated or repeated personal account")

    def result(value: Outcome) -> Audit:
        return Audit(pair, fact, account, value)

    if fact is None:
        return result("pending")
    _check(plan.scene, fact.case)
    if fact.case.act.event.at <= pair.frame.at:
        raise ValueError("cannot change the comparison after the act")
    availability = pair.situation.availability
    chosen = fact.case.act.aim
    if availability in ("first_only", "second_only"):
        only = plan.first if availability == "first_only" else plan.second
        if chosen != only.aim or fact.case.free is True:
            raise ValueError("observed act conflicts with the recorded constraint")
    if promise is None:
        return result("no_promise")
    if pair.state == "released":
        return result("released")
    if pair.state == "exception":
        return result("exception")
    if pair.state == "uncertain" or availability == "unknown" or fact.case.free is None:
        return result("unknown")
    if fact.case.free is False:
        if availability != "both" and chosen != promise.aim:
            return result("impossible")
        return result("constrained")
    aware = pair.recall is not None and pair.recall.aware
    if chosen == promise.aim:
        return result("kept" if aware else "matched")
    if aware and account and account.intentional:
        return result("deliberate_breach")
    return result("unmet")
