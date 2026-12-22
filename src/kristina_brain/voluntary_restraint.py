"""Private choice between intervening and refraining. No supplied decision or execution."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum
from typing import Literal

from .repair_boundaries import Assistance, Choice, Contact, Proposal, Statement, View, _versions, prepare
from .repair_intention import Timeline
from .self_direction import EPS
from .self_inquiry import Tick
from .value_learning import Effect, Learned, Review, derive

GOALS = ("wellbeing", "agency")
Reason = Literal["selected", "restricted", "unavailable", "not_free", "unknown", "tie", "uncertain"]


@dataclass(frozen=True, slots=True)
class Contrast:
    """Bounds for an expected outcome with intervention minus that without it."""
    low: float
    high: float

    def __post_init__(self) -> None:
        if (any(type(x) not in (float, int) for x in (self.low, self.high))
                or not -1 <= self.low <= self.high <= 1):
            raise ValueError("need ordered finite contrasts in [-1, 1]")


@dataclass(frozen=True, slots=True)
class Outlook(Statement):
    view: View
    available: bool | None
    free_choice: bool | None
    wellbeing: Contrast | None
    agency: Contrast | None

    def __post_init__(self) -> None:
        Statement.__post_init__(self)
        if self.author != self.view.proposal.parties.sender:
            raise ValueError("forecasts must belong to the owner")
        for item in (self.view.proposal, self.view.contact, self.view.assistance):
            if item is not None and item.known_at >= self.at:
                raise ValueError("forecast cannot precede the evidence")
        for flag in (self.available, self.free_choice):
            if flag is not None and type(flag) is not bool:
                raise ValueError("availability and freedom must be explicit")
        for effect in (self.wellbeing, self.agency):
            if effect is not None and type(effect) is not Contrast:
                raise ValueError("need separate forecasts about the recipient")


@dataclass(frozen=True, slots=True)
class Evaluation:
    outlook: Outlook
    tick: Tick
    priorities: Learned
    reason: Reason
    margin: Contrast | None = None
    choice: Choice | None = None


@dataclass(frozen=True, slots=True)
class Report:
    view: View
    active: bool
    history: tuple[Evaluation, ...]
    current: Evaluation | None
    reserved: frozenset[str]

    @property
    def choice(self) -> Choice | None:
        return self.current.choice if self.current else None


def _compare(row: Outlook, tick: Tick, learned: Learned) -> Evaluation:
    def unresolved(reason: Reason) -> Evaluation:
        return Evaluation(row, tick, learned, reason)

    if row.view.permission != "allowed":
        return unresolved("unknown" if row.view.permission == "unknown" else "restricted")
    if row.available is False:
        return unresolved("unavailable")
    if row.free_choice is False:
        return unresolved("not_free")
    if (row.available is None or row.free_choice is None or row.wellbeing is None or row.agency is None
            or learned.status != "estimated" or learned.supported_goals != frozenset(GOALS)):
        return unresolved("unknown")

    weights = {p.goal: p.weight for p in learned.perspective.priorities}
    w, a = weights["wellbeing"], weights["agency"]
    # Only the incremental effects on the recipient. Preparation has already been evaluated.
    low = fsum((w * row.wellbeing.low, a * row.agency.low))
    high = fsum((w * row.wellbeing.high, a * row.agency.high))
    margin = Contrast(low, high)
    if low > EPS:
        return Evaluation(row, tick, learned, "selected", margin, "proceed")
    if high < -EPS:
        return Evaluation(row, tick, learned, "selected", margin, "refrain")
    reason: Reason = "tie" if max(abs(low), abs(high)) <= EPS else "uncertain"
    return Evaluation(row, tick, learned, reason, margin)


def replay(timeline: Timeline, proposal: Proposal, *, contacts: Iterable[Contact] = (),
           assistance: Iterable[Assistance] = (), preferences: Iterable[Review] = (),
           outlooks: Iterable[Outlook] = ()) -> Report:
    """Reconstruct the owner's private choice, without turning forecasts into recipient testimony."""
    frame = prepare(timeline, proposal, contacts, assistance)
    cut = timeline.as_of
    used = set(frame.reserved)
    act = proposal.intention.forecast.impact.result.fact.case.act
    prior = tuple(r for r in preferences if r.known_at < act.event.at)
    for review in prior:
        trade = review.tradeoff
        if (trade.act.recipient != proposal.parties.recipient or {trade.protected, trade.forgone} != set(GOALS)
                or review.basis in used or trade.act.event.event_id in used):
            raise ValueError("need independent earlier comparisons about this recipient and these two goals")
    used.update(k for r in prior for k in (r.basis, r.tradeoff.act.event.event_id))
    rows = _versions(outlooks, Outlook, cut, used)
    history = []
    for i, row in enumerate(rows):
        newer = rows[i + 1].known_at if i + 1 < len(rows) else cut
        tick = frame.opportunity(row, row.view, newer)
        if tick is None:
            continue
        learned = derive(act, prior, effects=(Effect(k, None, None, None) for k in GOALS),
                         expected_cost=None, version=row.version, basis=row.basis, known_at=act.event.at)
        history.append(_compare(row, tick, learned))

    latest = frame.view(cut)
    current = None
    if frame.active and history and history[-1].outlook == rows[-1] and history[-1].outlook.view == latest:
        current = history[-1]
    return Report(latest, frame.active, tuple(history), current, frozenset(used))
