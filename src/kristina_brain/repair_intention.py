"""Private, prospective responses to a remembered consequence. No outreach or execution."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from math import fsum
from typing import Literal

from .affect_shadow import _key, _unit, _utc
from .promise_consequences import Report, Result
from .self_direction import EPS
from .self_inquiry import Tick
from .self_responsibility import Entry
from .value_learning import Effect, Learned, Review, derive

GOALS = ("relief", "regard", "other")
Reason = Literal["selected", "unknown", "unlinked", "blocked", "no_gain", "tie"]


@dataclass(frozen=True, slots=True)
class Impact(Entry):
    """Separate evidence of a burden, including its bearer and link to the original event."""
    result: Result
    person: str
    linked: bool | None
    burden: float | None

    def __post_init__(self) -> None:
        Entry.__post_init__(self)
        _key(self.person)
        if self.person == self.result.fact.case.act.observer or self.at <= self.result.known_at:
            raise ValueError("need later evidence about a distinct person")
        if self.linked is not None and type(self.linked) is not bool:
            raise ValueError("invalid attribution")
        if self.burden is not None:
            _unit(self.burden)


@dataclass(frozen=True, slots=True)
class Option:
    """Expected signed fractions of the room for change, relative to leaving things alone."""
    aim: str
    relief: float | None
    regard: float | None
    other: float | None
    cost: float | None

    def __post_init__(self) -> None:
        _key(self.aim)
        for value in (self.relief, self.regard, self.other):
            if value is not None and (type(value) not in (int, float) or not -1 <= value <= 1):
                raise ValueError("expected a signed fraction")
        if self.cost is not None:
            _unit(self.cost)


@dataclass(frozen=True, slots=True)
class Forecast(Entry):
    memory: Report
    impact: Impact
    author: str
    version: int
    options: tuple[Option, ...]
    capacity: float | None
    limit: float | None

    def __post_init__(self) -> None:
        Entry.__post_init__(self)
        if (self.memory.result != self.impact.result or self.memory.audit.fact != self.impact.result.fact
                or self.author != self.impact.result.fact.case.act.observer
                or not self.memory.as_of < self.impact.at or not self.impact.known_at < self.at):
            raise ValueError("need the same confirmed result, owner and subsequent impact")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("expected a positive version")
        if (type(self.options) is not tuple or not self.options or any(not isinstance(o, Option) for o in self.options)
                or len({o.aim for o in self.options}) != len(self.options)):
            raise ValueError("need distinct options")
        for x in (self.capacity, self.limit):
            if x is not None:
                _unit(x)
        object.__setattr__(self, "options", tuple(sorted(self.options, key=lambda o: o.aim)))


@dataclass(frozen=True, slots=True)
class Score:
    aim: str
    relief: float
    regard: float
    other: float
    cost: float

    @property
    def net(self) -> float:
        return fsum((self.relief, self.regard, self.other, -self.cost))


@dataclass(frozen=True, slots=True)
class Choice:
    reason: Reason
    selected: Score | None = None


@dataclass(frozen=True, slots=True)
class Reflection:
    forecast: Forecast
    tick: Tick
    priorities: Learned
    scores: tuple[Score, ...]
    full: Choice
    without_personal_gain: Choice
    without_other_gain: Choice

    @property
    def beneficiary(self) -> str | None:
        winner = self.full.selected
        return self.forecast.impact.person if winner and winner.other > EPS else None


@dataclass(frozen=True, slots=True)
class Timeline:
    history: tuple[Reflection, ...]
    current: Reflection | None
    as_of: datetime
    forecasts: tuple[Forecast, ...]
    reserved: frozenset[str]
    clock: tuple[Tick, ...]


def _change(room: float | None, fraction: float | None) -> float | None:
    # Known absence of an effect differs from an unknown prediction.
    if fraction == 0:
        return 0.0
    if room is None or fraction is None:
        return None
    return fraction * (room if fraction > 0 else 1 - room)


def _pick(scores: tuple[Score, ...]) -> Choice:
    best = max(s.net for s in scores)
    if best <= EPS:
        return Choice("no_gain")
    leaders = [s for s in scores if best - s.net <= EPS]
    return Choice("selected", leaders[0]) if len(leaders) == 1 else Choice("tie")


def _reflect(row: Forecast, tick: Tick, prior: tuple[Review, ...]) -> Reflection:
    act = row.impact.result.fact.case.act
    learned = derive(act, prior, effects=(Effect(k, None, None, None) for k in GOALS),
                     expected_cost=None, version=row.version, basis=row.basis, known_at=act.event.at)

    def abstain(reason: Reason) -> Reflection:
        choice = Choice(reason)
        return Reflection(row, tick, learned, (), choice, choice, choice)

    if row.impact.linked is False or row.impact.burden == 0:
        return abstain("unlinked")
    if (row.impact.linked is None or row.impact.burden is None or learned.status != "estimated"
            or row.capacity is None or row.limit is None):
        return abstain("unknown")
    weights = {p.goal: p.weight for p in learned.perspective.priorities}
    respect = row.memory.with_event.respect
    room = None if respect is None else (1 - respect) / 2
    eligible = []
    for option in row.options:
        if option.cost is None:
            return abstain("unknown")
        if option.cost > min(row.capacity, row.limit):
            continue
        relief = _change(row.memory.regret, option.relief)
        regard = _change(room, option.regard)
        other = _change(row.impact.burden, option.other)
        if relief is None or regard is None or other is None:
            return abstain("unknown")
        # Smoothing a pairwise ratio must not invent a goal the owner never endorsed.
        if any(x > EPS and goal not in learned.supported_goals
               for goal, x in zip(GOALS, (relief, regard, other), strict=True)):
            return abstain("unknown")
        eligible.append(Score(option.aim, weights["relief"] * relief, weights["regard"] * regard,
                              weights["other"] * other, option.cost))
    if not eligible:
        return abstain("blocked")

    # Repeat the entire comparison, preserving all costs and adverse effects.
    scores = tuple(eligible)
    no_self = tuple(Score(s.aim, min(s.relief, 0), min(s.regard, 0), s.other, s.cost) for s in scores)
    no_other = tuple(Score(s.aim, s.relief, s.regard, min(s.other, 0), s.cost) for s in scores)
    return Reflection(row, tick, learned, scores, _pick(scores), _pick(no_self), _pick(no_other))


def replay(memory: Report, impact: Impact, *, preferences: Iterable[Review], forecasts: Iterable[Forecast],
           ticks: Iterable[Tick], at: datetime) -> Timeline:
    """One frozen personal perspective, one affected person, and later forecasts with independent grounds."""
    cut = _utc(at)
    if cut <= memory.as_of:
        raise ValueError("cannot use a later memory to explain an earlier decision")
    clock: dict[datetime, Tick] = {}
    for point in ticks:
        if memory.as_of < point.at < cut and clock.setdefault(point.at, point) != point:
            raise ValueError("conflicting triggers")
    ordered = sorted(clock.values(), key=lambda t: t.at)
    versions: dict[int, Forecast] = {}
    for row in forecasts:
        if row.known_at >= cut:
            continue
        if row.memory != memory or row.impact != impact or versions.setdefault(row.version, row) != row:
            raise ValueError("foreign or conflicting forecast")
    if not versions:
        return Timeline((), None, cut, (), memory.reserved, tuple(ordered))

    act = impact.result.fact.case.act
    prior = tuple(r for r in preferences if r.known_at < act.event.at)
    used = set(memory.reserved)
    for r in prior:
        earlier = r.tradeoff.act
        if earlier.recipient != impact.person or r.basis in used or earlier.event.event_id in used:
            raise ValueError("unrelated priorities or reused evidence")
    used.update(k for r in prior for k in (r.basis, r.tradeoff.act.event.event_id))
    if impact.basis in used:
        raise ValueError("impact requires independent grounds")
    used.add(impact.basis)

    previous = None
    history = []
    for index in range(1, len(versions) + 1):
        item = versions.get(index)
        if item is None or item.basis in used or (previous and item.at <= previous.known_at):
            raise ValueError("need successive forecasts with separate grounds")
        used.add(item.basis)
        previous = item
        tick = next((t for t in ordered if item.known_at < t.at), None)
        newer = versions.get(index + 1)
        if tick is None or tick.trigger != "free" or (newer and newer.known_at < tick.at):
            continue
        history.append(_reflect(item, tick, prior))
    current = history[-1] if history and history[-1].forecast == previous else None
    ordered_forecasts = tuple(versions[i] for i in sorted(versions))
    return Timeline(tuple(history), current, cut, ordered_forecasts, frozenset(used), tuple(ordered))
