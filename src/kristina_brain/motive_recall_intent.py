"""A private intention to seek contrary experience. Never opens an episode or schedules a search."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from .affect_shadow import _key, _unit, _utc
from .ambivalence import Report as Feelings
from .motive_attribution import ExclusiveClaim
from .motive_confidence import Case, Forecast
from .motive_fairness import Standard, _references
from .motive_judgment import Question
from .motive_reconsideration import _opportunities
from .motive_selectivity import Audit, Impression, examine
from .motive_selectivity import Result as Selection
from .self_inquiry import Tick
from .value_learning import Review as Comparison

VERSION = "motive-recall-intent-1"
EPS = 1e-12
Tone = Literal[-1, 1]
Outcome = Literal["seek", "set_aside", "defer", "blocked", "tie", "incomplete"]
Status = Literal["pending", "no_basis", "no_doubt", "no_contrast", "prompted", "unknown_trigger",
                 "incomplete", "superseded", "assessed"]


@dataclass(frozen=True, slots=True)
class Estimate:
    """One owner's forecast for this exact audit. No winner or preferred tone is supplied."""

    target: Audit = field(repr=False)
    author: str
    basis: str
    at: datetime
    known_at: datetime
    chance: float | None
    cost: float | None
    capacity: float | None
    limit: float | None

    def __post_init__(self) -> None:
        _key(self.basis)
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if (type(self.target) is not Audit or self.author != self.target.state.topic.observer
                or not self.target.tick.at < self.at <= self.known_at):
            raise ValueError("need the owner's separate estimate after the audit")
        for value in (self.chance, self.cost, self.capacity, self.limit):
            if value is not None:
                _unit(value)


@dataclass(frozen=True, slots=True)
class Formation:
    estimate: Estimate = field(repr=False)
    tick: Tick
    outcome: Outcome
    score: float | None
    alternative: float | None
    # The private query is a direction, never the identifier of a retrieved memory.
    seek_tone: Tone | None = None

    @property
    def inclined(self) -> bool | None:
        if self.score is None or self.alternative is None or abs(self.score - self.alternative) <= EPS:
            return None
        return self.score > self.alternative


@dataclass(frozen=True, slots=True)
class Result:
    status: Status
    historical: Formation | None = None

    @property
    def current(self) -> Formation | None:
        return self.historical if self.status == "assessed" else None


def _contrast(audit: Audit) -> Tone | None:
    # Use only counts from the earlier audit. No additional query, ranking or content access.
    selected = set(audit.emotional.selected)
    sample = Counter(r.tone for r in audit.history if r.key in selected)
    history = Counter(r.tone for r in audit.history)
    n, k = len(audit.history), len(selected)

    def surplus(sign: Tone) -> int:
        return sample[sign] * n - history[sign] * k

    if sample[-1] > sample[1] and surplus(-1) > 0 > surplus(1):
        return 1
    if sample[1] > sample[-1] and surplus(1) > 0 > surplus(-1):
        return -1
    return None


def _choose(estimate: Estimate, tick: Tick, tone: Tone) -> Formation:
    audit = estimate.target
    earlier = audit.prior.prior
    learned = earlier.priorities
    recognition = earlier.recognition
    if learned is None or recognition is None or learned.status != "estimated":
        return Formation(estimate, tick, "incomplete", None, None)
    used = _references(recognition.qualification)
    used.update((audit.state.episode.event_id, recognition.standard.basis))
    used.update(item.basis for item in audit.history)
    for item in learned.evidence:
        used.update((item.basis, item.tradeoff.act.event.event_id))
    if estimate.basis in used:
        raise ValueError("reused evidence for the estimate")

    weights = {p.goal: p.weight for p in learned.perspective.priorities}
    other = max(weights["rest"], weights["relief"])
    chance, cost = estimate.chance, estimate.cost
    if chance is None or cost is None:
        return Formation(estimate, tick, "incomplete", None, other)
    score = weights["fairness"] * chance - cost
    if abs(score - other) <= EPS:
        return Formation(estimate, tick, "tie", score, other)
    if score < other:
        return Formation(estimate, tick, "set_aside", score, other)
    if estimate.limit is not None and cost > estimate.limit:
        return Formation(estimate, tick, "defer", score, other)
    if estimate.capacity is not None and cost > estimate.capacity:
        return Formation(estimate, tick, "blocked", score, other)
    if estimate.limit is None or estimate.capacity is None:
        return Formation(estimate, tick, "incomplete", score, other)
    return Formation(estimate, tick, "seek", score, other, tone)


def form(forecast: Forecast, rows: Iterable[Case], *, claim: ExclusiveClaim | None, standard: Standard | None,
         preferences: Iterable[Comparison], ticks: Iterable[Tick], question: Question, at: datetime,
         impressions: Iterable[Impression], state: Feelings, estimate: Estimate | None, limit: int = 4) -> Result:
    """Use the first opportunity after the audit. Recheck a withdrawn basis at decision time."""
    cut = _utc(at)
    clock = _opportunities(forecast, ticks, cut)
    ledger, prior, annotations = tuple(rows), tuple(preferences), tuple(impressions)

    def snapshot(moment: datetime) -> Selection:
        return examine(forecast, ledger, claim=claim, standard=standard, preferences=prior, ticks=clock,
                       question=question, at=moment, impressions=annotations, state=state, limit=limit)

    prior_result = snapshot(cut)
    audit = prior_result.historical
    if audit is None:
        return Result("pending" if prior_result.status == "pending" else "no_basis")
    tick = next((t for t in clock if t.at > audit.tick.at), None)
    if tick is None:
        return Result("pending")
    if prior_result.current is None and snapshot(tick.at).current != audit:
        return Result("no_basis")
    if not audit.doubt:
        return Result("no_doubt")
    tone = _contrast(audit)
    if tone is None:
        return Result("no_contrast")
    if tick.trigger != "free":
        return Result("unknown_trigger" if tick.trigger is None else "prompted")
    if estimate is not None and type(estimate) is not Estimate:
        raise ValueError("expected a typed estimate")
    if estimate is None or estimate.known_at >= tick.at:
        return Result("incomplete")
    if estimate.target != audit:
        raise ValueError("estimate belongs to another audit")
    formation = _choose(estimate, tick, tone)
    if prior_result.current is None:
        return Result("superseded", formation)
    return Result("assessed", formation)
