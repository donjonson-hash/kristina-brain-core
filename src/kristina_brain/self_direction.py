"""Private directions for self-change. No scheduling, model calls or public decisions."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from math import fsum
from typing import TYPE_CHECKING, Literal

from .affect_shadow import _key, _unit, _utc
from .change_appraisal import Appraisal, Comparison, History, Report, replay
from .self_inquiry import Tick
from .value_learning import Review

if TYPE_CHECKING:
    from .engine import BrainEngine

Direction = Literal["keep", "restore", "combine"]
Profile = tuple[tuple[str, float], ...]
Reason = Literal["selected", "unknown", "blocked", "no_gain", "tie", "indistinct"]
EPS = 1e-12


@dataclass(frozen=True, slots=True)
class Route:
    """Forecast conditional on trying. Success reaches the profile, failure leaves the baseline."""

    direction: Direction
    chance: float | None
    cost: float | None

    def __post_init__(self) -> None:
        if self.direction not in ("keep", "restore", "combine"):
            raise ValueError("unknown direction")
        for x in (self.chance, self.cost):
            if x is not None:
                _unit(x)


@dataclass(frozen=True, slots=True)
class Outlook:
    """A separate owner's forecast about one exact appraisal, with no desired winner."""

    target: Appraisal
    author: str
    version: int
    basis: str
    at: datetime
    known_at: datetime
    baseline: tuple[tuple[str, float | None], ...]
    routes: tuple[Route, ...]
    capacity: float | None
    limit: float | None

    def __post_init__(self) -> None:
        _key(self.basis)
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if (self.author != self.target.comparison.author or not self.target.tick.at < self.at <= self.known_at
                or type(self.version) is not int or self.version < 1):
            raise ValueError("need a separate, later forecast by the owner")
        if (type(self.baseline) is not tuple or any(type(r) is not tuple or len(r) != 2 for r in self.baseline)
                or len(dict(self.baseline)) != len(self.baseline)
                or set(dict(self.baseline)) != {o.goal for o in self.target.comparison.outcomes}):
            raise ValueError("need one baseline for each and only the original concerns")
        for goal, value in self.baseline:
            _key(goal)
            if value is not None and (type(value) not in (float, int) or not -1 <= value <= 1):
                raise ValueError("invalid baseline")
        if (type(self.routes) is not tuple or any(not isinstance(r, Route) for r in self.routes)
                or len({r.direction for r in self.routes}) != len(self.routes)):
            raise ValueError("need distinct route forecasts")
        for x in (self.capacity, self.limit):
            if x is not None:
                _unit(x)
        object.__setattr__(self, "baseline", tuple(sorted(self.baseline)))
        object.__setattr__(self, "routes", tuple(sorted(self.routes, key=lambda r: r.direction)))


@dataclass(frozen=True, slots=True)
class Evaluation:
    direction: Direction
    profile: Profile
    gain: float
    net: float | None
    feasible: bool | None


@dataclass(frozen=True, slots=True)
class Formation:
    outlook: Outlook
    tick: Tick
    ideal: Profile | None
    options: tuple[Evaluation, ...]
    intention: Evaluation | None
    reason: Reason


@dataclass(frozen=True, slots=True)
class Timeline:
    history: tuple[Formation, ...]
    current: tuple[Formation, ...]


def _form(outlook: Outlook, tick: Tick) -> Formation:
    appraisal = outlook.target
    before: dict[str, float] = {}
    after: dict[str, float] = {}
    for o in appraisal.comparison.outcomes:
        if o.before is None or o.after is None:
            return Formation(outlook, tick, None, (), None, "unknown")
        before[o.goal], after[o.goal] = o.before, o.after

    old, now = tuple(sorted(before.items())), tuple(sorted(after.items()))
    ideal = tuple((k, max(x, after[k])) for k, x in old)
    if old == now:
        return Formation(outlook, tick, ideal, (), None, "indistinct")
    targets: list[tuple[Direction, Profile]] = [("keep", now), ("restore", old)]
    if ideal not in (old, now):
        targets.append(("combine", ideal))

    weights = {p.goal: p.weight for p in appraisal.priorities.perspective.priorities}
    baseline = {k: x for k, x in outlook.baseline if x is not None}
    if appraisal.score is None or weights.keys() != before.keys() or baseline.keys() != before.keys():
        return Formation(outlook, tick, ideal, (), None, "unknown")
    routes = {r.direction: r for r in outlook.routes}
    options = []
    for name, profile in targets:
        gain = fsum(weights[k] * (x - baseline[k]) for k, x in profile)
        route = routes.get(name)
        chance = route.chance if route else None
        cost = route.cost if route else None
        net = None if cost is None or chance is None else chance * gain - cost
        feasible: bool | None = None
        if chance == 0 or (cost is not None and any(
                ceiling is not None and cost > ceiling for ceiling in (outlook.capacity, outlook.limit))):
            feasible = False
        elif cost is not None and chance is not None and outlook.capacity is not None and outlook.limit is not None:
            feasible = True
        options.append(Evaluation(name, profile, gain, net, feasible))

    def finish(reason: Reason, selected: Evaluation | None = None) -> Formation:
        return Formation(outlook, tick, ideal, tuple(options), selected, reason)

    # No intervention has zero incremental value. An unknown competitive route prevents a forced choice.
    possible = [o for o in options if o.feasible is not False and o.gain > EPS]
    if any(o.feasible is None for o in possible):
        return finish("unknown")
    winners = [o for o in possible if o.net is not None and o.net > EPS]
    if not winners:
        if not possible and any(o.gain > EPS for o in options):
            return finish("blocked")
        return finish("no_gain")
    best = max(o.net for o in winners if o.net is not None)
    leaders = [o for o in winners if o.net is not None and best - o.net <= EPS]
    return finish("selected", leaders[0]) if len(leaders) == 1 else finish("tie")


async def at_time(engine: BrainEngine, history: History, *, ticks: Iterable[Tick], at: datetime,
                  preferences: Iterable[Review], comparisons: Iterable[Comparison],
                  outlooks: Iterable[Outlook]) -> Timeline:
    """Replay the same clock for appraisal and formation. Never revive a prompted or stale choice."""
    cut = _utc(at)
    clock = tuple(sorted({t for t in ticks if t.at < cut}, key=lambda t: t.at))
    prior = tuple(r for r in preferences if r.known_at < cut)
    evidence = tuple(c for c in comparisons if c.known_at < cut)
    reports: dict[datetime, Report] = {}

    async def report(when: datetime) -> Report:
        if when not in reports:
            reports[when] = await replay(engine, history, ticks=clock, at=when,
                                         preferences=prior, comparisons=evidence)
        return reports[when]

    final = await report(cut)
    active = {r.current for r in final.reflections if r.current is not None}
    used = history.reserved(cut)
    used.update(k for r in prior for k in (r.tradeoff.act.event.event_id, r.basis))
    used.update(c.basis for c in evidence)
    books: dict[Appraisal, dict[int, Outlook]] = {}
    for row in outlooks:
        if row.known_at >= cut:
            continue
        book = books.setdefault(row.target, {})
        if book.setdefault(row.version, row) != row:
            raise ValueError("conflicting version")

    formed, current = [], []
    for target, versions in books.items():
        previous = None
        for index in range(1, len(versions) + 1):
            item = versions.get(index)
            if item is None or item.basis in used or (previous and previous.known_at >= item.at):
                raise ValueError("need ordered versions and independent grounds")
            if not any(r.current == target for r in (await report(item.at)).reflections):
                raise ValueError("unreproducible or superseded appraisal")
            previous = item
            used.add(item.basis)
            tick = next((t for t in clock if item.known_at < t.at), None)
            if tick is None or tick.trigger != "free":
                continue
            newer = versions.get(index + 1)
            if newer and newer.known_at < tick.at:
                continue
            # Replay at the exclusive boundary immediately before this decision.
            if not any(r.current == target for r in (await report(tick.at)).reflections):
                continue
            result = _form(item, tick)
            formed.append(result)
            if target in active and index == len(versions):
                current.append(result)

    def order(row: Formation) -> tuple[datetime, str]:
        return row.tick.at, row.outlook.basis

    return Timeline(tuple(sorted(formed, key=order)), tuple(sorted(current, key=order)))
