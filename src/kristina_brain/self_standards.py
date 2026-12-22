"""Private reassessment of present standards. Never rewrites an aspiration or a past act."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from math import fsum
from typing import TYPE_CHECKING, Literal

from .affect_shadow import _key, _unit, _utc
from .change_appraisal import Comparison, History
from .direction_gap import Finding, Prospect
from .direction_gap import replay as gaps
from .self_direction import EPS, Formation, Outlook, Profile, at_time
from .self_inquiry import Tick
from .self_review import Observed
from .value_learning import Review

if TYPE_CHECKING:
    from .engine import BrainEngine

Path = Literal["retry", "method", "step"]
Reason = Literal["selected", "unknown", "blocked", "no_gain", "tie"]
Axis = Literal["self_acceptance", "pursuit"]


@dataclass(frozen=True, slots=True)
class Attempt:
    chance: float | None
    cost: float | None

    def __post_init__(self) -> None:
        for value in (self.chance, self.cost):
            if value is not None:
                _unit(value)


@dataclass(frozen=True, slots=True)
class Question:
    formation: Formation
    evidence: tuple[Finding, ...]
    aspiration: Profile
    step: Profile


@dataclass(frozen=True, slots=True)
class Forecast:
    """Independent estimates for a new attempt. No winner or replacement goal on input."""
    target: Question
    author: str
    basis: str
    version: int
    at: datetime
    known_at: datetime
    current_method: str
    alternative_method: str
    retry: Attempt
    method: Attempt
    step: Attempt
    capacity: float | None
    limit: float | None

    def __post_init__(self) -> None:
        _key(self.author)
        _key(self.current_method)
        _key(self.alternative_method)
        if self.current_method == self.alternative_method:
            raise ValueError("need a distinct alternative method")
        _key(self.basis)
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if self.author != self.target.formation.outlook.author:
            raise ValueError("forecast from another owner")
        if type(self.version) is not int or self.version < 1 or self.known_at < self.at:
            raise ValueError("invalid forecast chronology")
        if not all(isinstance(x, Attempt) for x in (self.retry, self.method, self.step)):
            raise ValueError("need all three estimates")
        for value in (self.capacity, self.limit):
            if value is not None:
                _unit(value)


@dataclass(frozen=True, slots=True)
class Option:
    path: Path
    method: str
    standard: Profile
    net: float | None
    feasible: bool | None


@dataclass(frozen=True, slots=True)
class Assessment:
    question: Question
    forecast: Forecast
    tick: Tick
    options: tuple[Option, ...]
    choice: Option | None
    reason: Reason


@dataclass(frozen=True, slots=True)
class Position:
    """A separate owner-attested position about this exact private assessment."""
    target: Assessment
    author: str
    axis: Axis
    value: bool
    basis: str
    version: int
    at: datetime
    known_at: datetime

    def __post_init__(self) -> None:
        _key(self.basis)
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if (self.author != self.target.forecast.author or self.axis not in ("self_acceptance", "pursuit")
                or type(self.value) is not bool or type(self.version) is not int or self.version < 1
                or not self.target.tick.at < self.at <= self.known_at):
            raise ValueError("need an explicit later position from the owner")


@dataclass(frozen=True, slots=True)
class Report:
    question: Question | None
    history: tuple[Assessment, ...]
    current: Assessment | None
    positions: tuple[Position, ...]
    # Retain all choices for independent analyses, including those without a notice.
    findings: tuple[Finding, ...] = ()
    active_intention: bool = False

    def stance(self, axis: Axis) -> bool | None:
        return next((p.value for p in reversed(self.positions) if p.axis == axis and p.target == self.current), None)

    @property
    def standard(self) -> Profile | None:
        """The proposed next standard, suppressed after explicit withdrawal."""
        if self.stance("pursuit") is False or self.current is None or self.current.choice is None:
            return None
        return self.current.choice.standard


def _question(target: Formation, findings: tuple[Finding, ...], cut: datetime) -> Question | None:
    if target.intention is None:
        return None
    evidence = tuple(f for f in findings if f.formation == target and f.fact and f.fact.known_at < cut
                     and (f.result in ("closer", "tie") or (f.notice and f.notice.at < cut)))
    if len({f.notice.at for f in evidence if f.notice}) < 2:
        return None
    levels: list[dict[str, float]] = []
    for item in evidence:
        assert item.fact is not None
        plan = item.prospect
        chosen = plan.first if item.fact.case.act.aim == plan.first.aim else plan.second
        levels.append({k: x for k, x in chosen.levels if x is not None})
    goal = target.intention.profile
    # A single intermediate step, halfway from the capped historical mean to the original goal.
    step = tuple((k, t - fsum(max(0.0, t - row[k]) for row in levels) / (2 * len(levels))) for k, t in goal)
    return Question(target, evidence, goal, step)


def _assess(question: Question, forecast: Forecast, tick: Tick) -> Assessment:
    source = question.formation.outlook
    weights = source.target.priorities.perspective.priorities
    goal = dict(question.aspiration)

    def loss(profile: Profile) -> float:
        levels = dict(profile)
        return fsum(p.weight * max(0.0, goal[p.goal] - levels[p.goal]) for p in weights)

    # The original baseline is frozen for all routes, including the easier standard.
    baseline = loss(tuple((k, x) for k, x in source.baseline if x is not None))

    def option(path: Path, profile: Profile, attempt: Attempt) -> Option:
        gain = baseline - loss(profile)
        p, cost = attempt.chance, attempt.cost
        net = None if p is None or cost is None else p * gain - cost
        ceilings = (forecast.capacity, forecast.limit)
        feasible: bool | None = None
        if p == 0 or (cost is not None and any(x is not None and cost > x for x in ceilings)):
            feasible = False
        elif p is not None and cost is not None and None not in ceilings:
            feasible = True
        method = forecast.alternative_method if path == "method" else forecast.current_method
        return Option(path, method, profile, net, feasible)

    options = (option("retry", question.aspiration, forecast.retry),
               option("method", question.aspiration, forecast.method),
               option("step", question.step, forecast.step))

    def result(reason: Reason, winner: Option | None = None) -> Assessment:
        return Assessment(question, forecast, tick, options, winner, reason)

    if any(o.feasible is None for o in options):
        return result("unknown")
    available = [o for o in options if o.feasible]
    if not available:
        return result("blocked")
    best = max(o.net for o in available if o.net is not None)
    if best <= EPS:
        return result("no_gain")
    winners = [o for o in available if o.net is not None and best - o.net <= EPS]
    return result("selected", winners[0]) if len(winners) == 1 else result("tie")


@dataclass(frozen=True, slots=True)
class Source:
    history: History
    ticks: tuple[Tick, ...]
    preferences: tuple[Review, ...]
    comparisons: tuple[Comparison, ...]
    outlooks: tuple[Outlook, ...]
    prospects: tuple[Prospect, ...]
    observations: tuple[Observed, ...]

    def reserved(self, cut: datetime) -> set[str]:
        used = self.history.reserved(cut)
        used.update(k for r in self.preferences if r.known_at < cut for k in (r.tradeoff.act.event.event_id, r.basis))
        used.update(c.basis for c in self.comparisons if c.known_at < cut)
        used.update(o.basis for o in self.outlooks if o.known_at < cut)
        used.update(k for p in self.prospects if p.known_at < cut for k in (p.basis, p.scene.event))
        return used


async def replay(engine: BrainEngine, source: Source, *, outlook_basis: str, at: datetime,
                 forecasts: Iterable[Forecast] = (), positions: Iterable[Position] = ()) -> Report:
    """Rebuild eligible choices and notices, then compare strategies on the first later free tick."""
    cut = _utc(at)
    clock = tuple(sorted({t for t in source.ticks if t.at < cut}, key=lambda t: t.at))
    prior = await gaps(engine, source.history, ticks=clock, at=cut, preferences=source.preferences,
                       comparisons=source.comparisons, outlooks=source.outlooks, prospects=source.prospects,
                       observations=source.observations)
    target = next((f for f in prior.directions.history if f.outlook.basis == outlook_basis), None)
    forecasts = tuple(r for r in forecasts if r.known_at < cut)
    positions = tuple(p for p in positions if p.known_at < cut)
    if target is None:
        if forecasts or positions:
            raise ValueError("no such formation")
        return Report(None, (), None, ())

    async def question_at(when: datetime) -> Question | None:
        question = _question(target, prior.findings, when)
        if question is None:
            return None
        timeline = prior.directions if when == cut else await at_time(
            engine, source.history, ticks=clock, at=when, preferences=source.preferences,
            comparisons=source.comparisons, outlooks=source.outlooks)
        return question if target in timeline.current else None

    used = source.reserved(cut)
    book: dict[int, Forecast] = {}
    for row in forecasts:
        if row.author != target.outlook.author or book.setdefault(row.version, row) != row:
            raise ValueError("wrong author or conflicting forecast")
    history = []
    previous = None
    for index in range(1, len(book) + 1):
        item = book.get(index)
        if item is None or item.basis in used or (previous and item.at <= previous.known_at):
            raise ValueError("need consecutive forecasts with independent grounds")
        question = await question_at(item.at)
        if question is None or question != item.target:
            raise ValueError("need the exact question after two independent notices")
        previous = item
        used.add(item.basis)
        tick = next((t for t in clock if t.at > item.known_at), None)
        newer = book.get(index + 1)
        if tick is None or tick.trigger != "free" or (newer and newer.known_at < tick.at):
            continue
        if question == await question_at(tick.at):
            history.append(_assess(question, item, tick))

    active = await question_at(cut)
    current = history[-1] if history and history[-1].forecast == previous and history[-1].question == active else None
    views: list[Position] = []
    last: dict[tuple[Assessment, Axis], Position] = {}
    for view in sorted(set(positions), key=lambda p: (p.known_at, p.basis)):
        key = (view.target, view.axis)
        earlier = last.get(key)
        if (view.target not in history or view.basis in used or view.version != (earlier.version + 1 if earlier else 1)
                or (earlier and view.at <= earlier.known_at)):
            raise ValueError("need a reproducible assessment and independent consecutive positions")
        used.add(view.basis)
        last[key] = view
        views.append(view)
    findings = tuple(f for f in prior.findings if f.formation == target)
    return Report(active, tuple(history), current, tuple(views), findings,
                  target.intention is not None and target in prior.directions.current)
