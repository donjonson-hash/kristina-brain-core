"""Learn the relative value and affordable price of private inquiry from separate choices."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from .affect_shadow import _key, _unit, _utc
from .private_revisit import Trigger
from .reappraisal import Mark
from .recovery import Signal
from .self_readiness import Budget, Log, Readiness, Status, cost_range
from .self_readiness import at_time as readiness_at
from .value_learning import Review, _latest

if TYPE_CHECKING:
    from .engine import BrainEngine


@dataclass(frozen=True, slots=True)
class Offer:
    """Rest costs zero. The price is the full incremental cost quoted before the choice."""

    topic: str
    quoted_at: datetime
    price: float | None
    capacity: float | None
    comparable: bool | None
    trigger: Trigger | None

    def __post_init__(self) -> None:
        _key(self.topic)
        object.__setattr__(self, "quoted_at", _utc(self.quoted_at))
        for x in (self.price, self.capacity):
            if x is not None:
                _unit(x)
        if self.comparable is not None and type(self.comparable) is not bool:
            raise ValueError("unknown comparability")
        if self.trigger not in ("free", "cue", "prompt", None):
            raise ValueError("unknown trigger")


@dataclass(frozen=True, slots=True)
class Trial:
    offer: Offer
    review: Review
    refused_for_cost: bool | None = None

    def __post_init__(self) -> None:
        pair = self.review.tradeoff
        if {pair.protected, pair.forgone} != {"inquiry", "rest"} or self.offer.quoted_at >= pair.act.event.at:
            raise ValueError("need a prior quote for inquiry versus rest")
        if self.refused_for_cost is not None and type(self.refused_for_cost) is not bool:
            raise ValueError("unknown refusal reason")
        if self.refused_for_cost and (pair.protected != "rest" or not self.offer.price):
            raise ValueError("price refusal requires an actual choice of rest at a positive price")

    @property
    def contribution(self) -> Literal["inquiry", "rest", "lower", "upper", "excluded"]:
        offer, pair = self.offer, self.review.tradeoff
        preferred = self.review.supported_goal
        if (offer.trigger != "free" or offer.comparable is not True or not preferred
                or offer.price is None or offer.capacity is None or offer.capacity < offer.price):
            return "excluded"
        if offer.price == 0:
            return "inquiry" if preferred == "inquiry" else "rest"
        # A hindsight preference alone cannot establish a price the actor actually chose.
        if preferred == pair.protected:
            if preferred == "inquiry":
                return "lower"
            if self.refused_for_cost:
                return "upper"
        return "excluded"


@dataclass(frozen=True, slots=True)
class Estimate:
    evidence: tuple[Trial, ...]
    value: float | None
    accepted: float | None
    refused: float | None

    @property
    def conflict(self) -> bool:
        return self.refused is not None and self.accepted is not None and self.refused <= self.accepted


@dataclass(frozen=True, slots=True)
class Result:
    source: Readiness
    estimate: Estimate | None
    costs: tuple[float, float] | None
    status: Status | Literal["conflict"]


def _estimate(budget: Budget, trials: Iterable[Trial], cut: datetime, reserved: set[str]) -> Estimate:
    scene = budget.target.forecast.scene
    observed = budget.target.observed
    if observed is None:
        raise ValueError("missing target act")
    offers: dict[str, Offer] = {}
    rows: dict[tuple[str, int], Trial] = {}
    for trial in trials:
        if not isinstance(trial, Trial):
            raise TypeError("only recorded trials can inform a limit")
        row = trial.review
        if row.known_at >= cut:
            continue
        act = row.tradeoff.act
        key = act.event.event_id
        if (key in reserved or row.basis in reserved or act.event.at >= scene.at
                or act.recipient != scene.recipient or trial.offer.topic != scene.context):
            raise ValueError("not a separate earlier choice for this topic and recipient")
        if offers.setdefault(key, trial.offer) != trial.offer or rows.setdefault((key, row.version), trial) != trial:
            raise ValueError("a revision cannot change a quote or conflict with the same version")

    # Stage 5 checks provenance, immutable actions, chronology, versions and unique grounds.
    latest = _latest(observed.case.act, (t.review for t in rows.values()), cut, budget.basis)
    evidence = tuple(rows[r.tradeoff.act.event.event_id, r.version] for r in latest)
    return _summarize(evidence)


def _summarize(evidence: tuple[Trial, ...]) -> Estimate:
    """Summarize already validated, unique event versions."""
    yes = no = 0
    lower, upper = [], []
    for item in evidence:
        kind, price = item.contribution, item.offer.price
        if kind == "inquiry":
            yes += 1
        elif kind == "rest":
            no += 1
        elif kind == "lower" and price is not None:
            lower.append(price)
        elif kind == "upper" and price is not None:
            upper.append(price)
    value = (1 + yes) / (2 + yes + no) if yes + no else None
    return Estimate(evidence, value, max(lower, default=None), min(upper, default=None))


async def at_time(engine: BrainEngine, log: Log, *, event: str, at: datetime,
                  budgets: Iterable[Budget], trials: Iterable[Trial],
                  marks: Iterable[Mark], signals: Iterable[Signal]) -> Result:
    """Replay a single topic. Never use predicted readiness as a training decision."""
    cut = _utc(at)
    inputs = tuple(b for b in budgets if b.known_at < cut)
    if any(b.limit is not None for b in inputs):
        raise ValueError("a learned limit cannot be preset")
    notes, answers = tuple(marks), tuple(signals)
    state = await readiness_at(engine, log, event=event, at=cut, budgets=inputs, marks=notes, signals=answers)
    budget, experience = state.budget, state.experience
    if budget is None or experience is None:
        return Result(state, None, None, state.status)

    used = {k for r in log.history if r.known_at < cut for k in (r.key, r.basis)}
    used.update(p.scene.event for p in log.forecasts if p.scene.at < cut)
    used.update(b.basis for b in inputs)
    used.update(s.event_id for s in answers if s.known_at < cut)
    used.update(m.note.interpretation_id for m in notes if m.known_at < cut)
    used.update((budget.fact.source.event_id, budget.fact.source.source_id))
    estimate = _estimate(budget, trials, cut, used)
    costs = cost_range(budget, experience)
    return Result(state, estimate, costs, _classify(estimate, costs, budget.capacity))


def _classify(estimate: Estimate, costs: tuple[float, float] | None,
              capacity: float | None) -> Status | Literal["conflict"]:
    if estimate.conflict:
        return "conflict"
    if costs is None or capacity is None:
        return "unknown"

    # All compatible limits must agree. Equality is affordable at the lower bound.
    # The observed refusal is a strict upper bound, including a refusal at price 1.
    low, high = costs
    floor = estimate.accepted if estimate.accepted is not None else 0.0
    if high <= min(capacity, floor) + 1e-12:
        return "ready"
    if low > capacity + 1e-12 or (estimate.refused is not None and low >= estimate.refused - 1e-12):
        return "defer"
    return "unknown"
