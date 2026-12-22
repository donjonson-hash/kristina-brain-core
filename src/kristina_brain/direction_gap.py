"""Compare a confirmed later choice with a private direction. No execution or feedback."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from math import fsum
from typing import TYPE_CHECKING, Literal

from .affect_shadow import _key, _unit, _utc
from .change_appraisal import Comparison, History
from .self_direction import EPS, Formation, Outlook, Timeline, at_time
from .self_inquiry import Tick
from .self_review import Observed, Opportunity, _check
from .value_learning import Review

if TYPE_CHECKING:
    from .engine import BrainEngine

Result = Literal["pending", "no_intention", "superseded", "constrained", "unknown",
                 "over_limit", "tie", "closer", "farther"]


@dataclass(frozen=True, slots=True)
class Projection:
    aim: str
    levels: tuple[tuple[str, float | None], ...]
    cost: float | None

    def __post_init__(self) -> None:
        _key(self.aim)
        if self.cost is not None:
            _unit(self.cost)
        if (type(self.levels) is not tuple or any(type(p) is not tuple or len(p) != 2 for p in self.levels)
                or len(dict(self.levels)) != len(self.levels)):
            raise ValueError("need distinct projected levels")
        for goal, x in self.levels:
            _key(goal)
            if x is not None and (type(x) not in (int, float) or not -1 <= x <= 1):
                raise ValueError("invalid projected level")
        object.__setattr__(self, "levels", tuple(sorted(self.levels)))


@dataclass(frozen=True, slots=True)
class Prospect:
    """Both alternatives recorded before the act. Only a reference to the earlier outlook."""
    scene: Opportunity
    outlook_basis: str
    basis: str
    known_at: datetime
    first: Projection
    second: Projection
    limit: float | None

    def __post_init__(self) -> None:
        _key(self.outlook_basis)
        _key(self.basis)
        if self.limit is not None:
            _unit(self.limit)
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if self.known_at < self.scene.at or (self.first.aim, self.second.aim) != (
                self.scene.first.aim, self.scene.second.aim):
            raise ValueError("projections must match the original opportunity")


@dataclass(frozen=True, slots=True)
class Finding:
    prospect: Prospect
    formation: Formation
    fact: Observed | None
    result: Result
    chosen_loss: float | None = None
    other_loss: float | None = None
    notice: Tick | None = None

    @property
    def gap(self) -> float | None:
        if self.chosen_loss is None or self.other_loss is None:
            return None
        return self.chosen_loss - self.other_loss


@dataclass(frozen=True, slots=True)
class Report:
    directions: Timeline
    findings: tuple[Finding, ...]


def projected_losses(plan: Prospect, target: Formation) -> dict[str, float] | None:
    """Evaluate the two alternatives before any choice is known."""
    # Target levels are minima. Surplus in one concern cannot erase a deficit in another.
    if target.intention is None:
        return None
    goals = dict(target.intention.profile)
    weights = target.outlook.target.priorities.perspective.priorities
    losses = {}
    for option in (plan.first, plan.second):
        levels = {k: x for k, x in option.levels if x is not None}
        if levels.keys() != goals.keys():
            return None
        losses[option.aim] = fsum(p.weight * max(0.0, goals[p.goal] - levels[p.goal]) for p in weights)
    return losses


def _compare(plan: Prospect, target: Formation, fact: Observed, clock: tuple[Tick, ...]) -> Finding:
    def skip(reason: Result) -> Finding:
        return Finding(plan, target, fact, reason)

    if fact.case.free is False:
        return skip("constrained")
    if fact.case.free is None:
        return skip("unknown")
    if (plan.limit is None or plan.first.cost is None or plan.second.cost is None):
        return skip("unknown")
    if max(plan.first.cost, plan.second.cost) > plan.limit:
        return skip("over_limit")

    losses = projected_losses(plan, target)
    if losses is None:
        return skip("unknown")
    chosen, other = losses[fact.case.act.aim], losses[fact.case.alternative]
    delta = chosen - other
    result: Result = "tie" if abs(delta) <= EPS else "farther" if delta > 0 else "closer"
    opportunity = next((t for t in clock if t.at > fact.known_at), None)
    notice = opportunity if result == "farther" and opportunity and opportunity.trigger == "free" else None
    return Finding(plan, target, fact, result, chosen, other, notice)


async def replay(engine: BrainEngine, history: History, *, ticks: Iterable[Tick], at: datetime,
                 preferences: Iterable[Review], comparisons: Iterable[Comparison], outlooks: Iterable[Outlook],
                 prospects: Iterable[Prospect], observations: Iterable[Observed]) -> Report:
    """Reconstruct the direction before the opportunity and again just before the act."""
    cut = _utc(at)
    clock = tuple(sorted({t for t in ticks if t.at < cut}, key=lambda t: t.at))
    prior = tuple(r for r in preferences if r.known_at < cut)
    evidence = tuple(c for c in comparisons if c.known_at < cut)
    forecasts = tuple(o for o in outlooks if o.known_at < cut)
    snapshots: dict[datetime, Timeline] = {}

    async def snapshot(when: datetime) -> Timeline:
        if when not in snapshots:
            snapshots[when] = await at_time(engine, history, at=when, ticks=clock, preferences=prior,
                                            comparisons=evidence, outlooks=forecasts)
        return snapshots[when]

    final = await snapshot(cut)
    used = history.reserved(cut)
    used.update(k for r in prior for k in (r.tradeoff.act.event.event_id, r.basis))
    used.update(c.basis for c in evidence)
    used.update(o.basis for o in forecasts)
    plans: dict[str, Prospect] = {}
    for plan in prospects:
        if plan.known_at >= cut:
            continue
        key = plan.scene.event
        if key in plans:
            if plans[key] != plan:
                raise ValueError("conflicting prospect")
            continue
        if key == plan.basis or key in used or plan.basis in used:
            raise ValueError("need an independent event and forecast")
        used.update((key, plan.basis))
        plans[key] = plan

    facts: dict[str, Observed] = {}
    for receipt in observations:
        if receipt.known_at >= cut:
            continue
        key = receipt.case.act.event.event_id
        if key not in plans or facts.setdefault(key, receipt) != receipt:
            raise ValueError("missing prospect or conflicting act")
        plan = plans[key]
        _check(plan.scene, receipt.case)
        if plan.known_at >= receipt.case.act.event.at:
            raise ValueError("both projections must be known before the act")

    findings = []
    for plan in sorted(plans.values(), key=lambda p: (p.scene.at, p.scene.event)):
        previous = await snapshot(plan.scene.at)
        target = next((f for f in previous.current if f.outlook.basis == plan.outlook_basis), None)
        if target is None:
            raise ValueError("no current formation at the opportunity")
        comparison = target.outlook.target.comparison
        origin = comparison.notice.change.target.forecast.scene
        if (plan.scene.study, plan.scene.recipient) != (origin.study, origin.recipient):
            raise ValueError("unrelated owner, scope, source or recipient")
        goals = {o.goal for o in comparison.outcomes}
        if any(dict(p.levels).keys() != goals for p in (plan.first, plan.second)):
            raise ValueError("need exactly the original concerns")

        fact = facts.get(plan.scene.event)
        if target.intention is None:
            finding = Finding(plan, target, fact, "no_intention")
        elif fact is None:
            finding = Finding(plan, target, None, "pending")
        elif target not in (await snapshot(fact.case.act.event.at)).current:
            finding = Finding(plan, target, fact, "superseded")
        else:
            finding = _compare(plan, target, fact, clock)
        findings.append(finding)
    return Report(final, tuple(findings))
