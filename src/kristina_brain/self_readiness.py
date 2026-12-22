"""Read-only readiness to reconsider a self-hypothesis, independent of agreement or disclosure."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from .affect_shadow import _key, _unit, _utc
from .cognitive_input import Fact
from .reappraisal import Mark
from .recovery import Recovery, Signal
from .recovery import at_time as recovery_at
from .self_inquiry import Tick
from .self_review import Finding, Forecast, Observed, review
from .value_discovery import Comparison, Study

if TYPE_CHECKING:
    from .engine import BrainEngine

Status = Literal["no_reading", "superseded", "unknown", "defer", "ready"]


@dataclass(frozen=True, slots=True)
class Log:
    """Complete stage 10 inputs. Recompute the finding at each historical cut."""

    study: Study
    history: tuple[Comparison, ...]
    ticks: tuple[Tick, ...]
    forecasts: tuple[Forecast, ...]
    observations: tuple[Observed, ...]

    def find(self, event: str, at: datetime) -> Finding | None:
        rows = review(self.study, self.history, ticks=self.ticks, forecasts=self.forecasts,
                      observations=self.observations, at=at)
        return next((r for r in rows if r.forecast.scene.event == event), None)


@dataclass(frozen=True, slots=True)
class Budget:
    """One private estimate for reconsideration, not a decision or a consent signal."""

    target: Finding
    fact: Fact
    author: str
    version: int
    basis: str
    at: datetime
    known_at: datetime
    capacity: float | None
    limit: float | None
    effort: float | None
    sensitivity: float | None

    def __post_init__(self) -> None:
        _key(self.basis)
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        for value in (self.capacity, self.limit, self.effort, self.sensitivity):
            if value is not None:
                _unit(value)
        if type(self.version) is not int or self.version < 1 or self.at > self.known_at:
            raise ValueError("invalid budget version or availability")
        scene = self.target.forecast.scene
        source = self.fact.source
        if (self.fact.scope, source.observer_id, source.author_id, source.kind == "synthetic") != (
                scene.study.scope, scene.study.observer, scene.recipient, scene.study.synthetic):
            raise ValueError("unrelated observation")
        if self.author != scene.study.observer or not self.target.observed or not self.target.assessment:
            raise ValueError("need the owner's estimate for an assessed question")
        if self.target.superseded or self.at <= self.target.assessment.review.at:
            raise ValueError("need a separate estimate after the provisional reading")
        # The incoming observation is linked explicitly. It must not impersonate the actor's act.
        if (source.event_id == scene.event or not self.target.observed.case.act.event.at <= source.occurred_at < self.at):
            raise ValueError("need a distinct related observation before the estimate")


@dataclass(frozen=True, slots=True)
class Readiness:
    finding: Finding | None
    budget: Budget | None
    experience: Recovery | None
    margin: tuple[float, float] | None
    status: Status


def _latest(log: Log, event: str, budgets: Iterable[Budget], cut: datetime) -> Budget | None:
    versions: dict[int, Budget] = {}
    for item in budgets:
        if item.known_at >= cut:
            continue
        if versions.setdefault(item.version, item) != item:
            raise ValueError("conflicting estimates")
    used = {k for r in log.history if r.known_at < cut for k in (r.key, r.basis)}
    used.update(p.scene.event for p in log.forecasts if p.scene.at < cut)
    previous = None
    for number, key in enumerate(sorted(versions), start=1):
        item = versions[key]
        if key != number or item.basis in used or item.basis in (item.fact.source.event_id, item.fact.source.source_id):
            raise ValueError("missing version or reused grounds")
        if previous and (item.at <= previous.known_at or item.fact != previous.fact or item.target != previous.target):
            raise ValueError("revision must retain its target and follow the previous available estimate")
        if log.find(event, item.at) != item.target:
            raise ValueError("cannot reproduce the exact provisional reading")
        previous = item
        used.add(item.basis)
    return previous


def cost_range(budget: Budget, recovery: Recovery) -> tuple[float, float] | None:
    """Bounds for total effort before applying capacity or a personal spending limit."""
    effort, sensitivity = budget.effort, budget.sensitivity
    if effort is None or sensitivity is None:
        return None
    view = recovery.view
    if view.status != "active" or view.burden is None:
        return effort, effort + sensitivity
    cost = effort + sensitivity * view.burden / 10
    return cost, cost


async def at_time(engine: BrainEngine, log: Log, *, event: str, at: datetime, budgets: Iterable[Budget],
                  marks: Iterable[Mark], signals: Iterable[Signal]) -> Readiness:
    """Read one private budget history and one associated emotional source, strictly before at."""
    cut = _utc(at)
    finding = log.find(event, cut)
    budget = _latest(log, event, budgets, cut)
    if finding is None or finding.assessment is None:
        return Readiness(finding, None, None, None, "no_reading")
    if finding.superseded:
        return Readiness(finding, budget, None, None, "superseded")
    if budget is None:
        return Readiness(finding, None, None, None, "unknown")
    if budget.target != finding:
        raise ValueError("budget belongs to another finding")

    fact = budget.fact
    source = fact.source
    recovery = await recovery_at(engine, scope=fact.scope, observer=source.observer_id,
                                 recipient=source.author_id, source_id=source.source_id,
                                 at=cut, marks=marks, signals=signals)
    if recovery is None:
        raise ValueError("missing linked emotional source")
    view = recovery.view
    if view.source != source or recovery.source_revision != fact.revision or view.scope != fact.scope:
        raise ValueError("different source or revision")
    if view.record and view.record.topic != finding.forecast.scene.context:
        raise ValueError("unrelated emotional topic")

    capacity, limit = budget.capacity, budget.limit
    costs = cost_range(budget, recovery)
    if capacity is None or limit is None or costs is None:
        return Readiness(finding, budget, recovery, None, "unknown")
    available = min(capacity, limit)
    low, high = available - costs[1], available - costs[0]
    status: Status = "ready" if low >= -1e-12 else "defer" if high < -1e-12 else "unknown"
    return Readiness(finding, budget, recovery, (low, high), status)
