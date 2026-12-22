"""Prospective, separate checks for a changed spending limit and a changed preference."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from .affect_shadow import _utc
from .reappraisal import Mark
from .recovery import Signal
from .self_knowledge import Estimate, Result, Trial, _classify, _summarize
from .self_knowledge import at_time as pooled_at
from .self_readiness import Budget, Log, Status

if TYPE_CHECKING:
    from .engine import BrainEngine

Direction = Literal["up", "down"]
Verdict = Literal["insufficient", "compatible", "conflict", "pending", "supported", "challenged", "inconclusive"]


@dataclass(frozen=True, slots=True)
class Plan:
    """Two cuts declared before the first offer. The target forecast closes the test block."""

    declared: datetime
    baseline_end: datetime
    freeze: datetime

    def __post_init__(self) -> None:
        for field in ("declared", "baseline_end", "freeze"):
            object.__setattr__(self, field, _utc(getattr(self, field)))
        if not self.declared < self.baseline_end < self.freeze:
            raise ValueError("need ordered, distinct phase boundaries")


@dataclass(frozen=True, slots=True)
class Shift:
    direction: Direction | None
    verdict: Verdict
    revised: bool

    @property
    def supported(self) -> bool:
        return self.verdict == "supported" and not self.revised


@dataclass(frozen=True, slots=True)
class StudyResult:
    plan: Plan
    pooled: Result
    before: Estimate
    candidate: Estimate
    check: Estimate
    limit: Shift
    value: Shift
    # A conditional projection for the target only. The pooled result is preserved.
    projected_status: Status | Literal["conflict"] | None


def _limit(old: Estimate, new: Estimate, test: Estimate, revised: bool) -> Shift:
    if old.conflict or new.conflict:
        return Shift(None, "conflict", revised)
    if any(e.accepted is None and e.refused is None for e in (old, new)):
        return Shift(None, "insufficient", revised)
    direction: Direction
    if new.accepted is not None and old.refused is not None and new.accepted >= old.refused:
        direction, left, right = "up", old.refused, new.accepted
    elif old.accepted is not None and new.refused is not None and old.accepted >= new.refused:
        direction, left, right = "down", new.refused, old.accepted
    else:
        return Shift(None, "compatible", revised)

    # Only choices in the gap give opposite predictions under both entire intervals.
    # Any inconsistency with the new interval blocks support, even outside the gap.
    if test.conflict:
        return Shift(direction, "conflict", revised)
    if _summarize(new.evidence + test.evidence).conflict:
        return Shift(direction, "challenged", revised)
    expected = "lower" if direction == "up" else "upper"
    if any(row.contribution == expected and row.offer.price is not None and left <= row.offer.price <= right
           for row in test.evidence):
        return Shift(direction, "supported", revised)
    return Shift(direction, "pending", revised)


def _majority(block: Estimate) -> int | None:
    # Three is a design choice, not a statistical significance threshold.
    if block.value is None or sum(r.contribution in ("inquiry", "rest") for r in block.evidence) < 3:
        return None
    return (block.value > 0.5) - (block.value < 0.5)


def _value(old: Estimate, new: Estimate, test: Estimate, revised: bool) -> Shift:
    first, second, last = map(_majority, (old, new, test))
    if first is None or second is None:
        return Shift(None, "insufficient", revised)
    if not first or not second:
        return Shift(None, "inconclusive", revised)
    if first == second:
        return Shift(None, "compatible", revised)
    direction: Direction = "up" if second > 0 else "down"
    if last is None:
        return Shift(direction, "pending", revised)
    if not last:
        return Shift(direction, "inconclusive", revised)
    return Shift(direction, "supported" if last == second else "challenged", revised)


async def at_time(engine: BrainEngine, log: Log, *, event: str, at: datetime, plan: Plan,
                  budgets: Iterable[Budget], trials: Iterable[Trial],
                  marks: Iterable[Mark], signals: Iterable[Signal]) -> StudyResult | None:
    """Replay a predeclared design from complete logs after the target finding is available."""
    cut = _utc(at)
    history = tuple(trials)
    pooled = await pooled_at(engine, log, event=event, at=cut, budgets=budgets,
                             trials=history, marks=marks, signals=signals)
    budget = pooled.source.budget
    if budget is None or pooled.estimate is None:
        return None
    end = budget.target.forecast.scene.at
    if plan.freeze >= end:
        raise ValueError("the test must precede the target forecast")

    # The pooled run has already verified all visible versions and immutable offers.
    by_event: dict[str, list[Trial]] = {}
    for row in history:
        if row.review.known_at < cut:
            by_event.setdefault(row.review.tradeoff.act.event.event_id, []).append(row)
    boundaries = (plan.declared, plan.baseline_end, plan.freeze, end)
    blocks: tuple[list[Trial], ...] = ([], [], [])
    changed: set[str] = set()
    for current in pooled.estimate.evidence:
        quote = current.offer.quoted_at
        if quote <= plan.declared:
            raise ValueError("schedule must predate every offer")
        index = 0 if quote < plan.baseline_end else 1 if quote < plan.freeze else 2
        start, stop = boundaries[index:index + 2]
        if quote == start:
            raise ValueError("ambiguous order of freeze and offer")
        key = current.review.tradeoff.act.event.event_id
        frozen = max((r for r in by_event[key] if r.review.known_at < stop),
                     key=lambda r: r.review.version, default=None)
        if frozen is not None:
            blocks[index].append(frozen)
        relevant = current.contribution != "excluded" or (frozen is not None and frozen.contribution != "excluded")
        if relevant and current != frozen:
            # An old event learned late or newly interpreted cannot count as a fresh test.
            changed.add("value" if current.offer.price == 0 else "limit")

    def summarize(rows: list[Trial]) -> Estimate:
        return _summarize(tuple(sorted(rows, key=lambda t: (t.offer.quoted_at, t.review.tradeoff.act.event.event_id))))

    old, new, check = map(summarize, blocks)
    limit = _limit(old, new, check, "limit" in changed)
    value = _value(old, new, check, "value" in changed)
    projected = _classify(new, pooled.costs, budget.capacity) if limit.supported else None
    return StudyResult(plan, pooled, old, new, check, limit, value, projected)
