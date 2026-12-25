"""Choose one private reference after a contrary-recall intention. No content access or execution."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from .affect_shadow import _key, _unit, _utc
from .ambivalence import Report as Feelings
from .cognitive_autonomy import Binding
from .motive_attribution import ExclusiveClaim
from .motive_confidence import Case, Forecast
from .motive_fairness import Standard, _references
from .motive_judgment import Question
from .motive_recall_intent import EPS, Estimate, Formation, form
from .motive_recall_intent import Result as IntentResult
from .motive_reconsideration import _opportunities
from .motive_selectivity import Impression
from .self_inquiry import Tick
from .value_learning import Review as Comparison

VERSION = "motive-episode-choice-1"
Outcome = Literal["selected", "tie", "incomplete", "no_gain", "blocked", "defer"]
Status = Literal["pending", "no_intent", "prompted", "unknown_trigger", "incomplete", "assessed", "superseded"]


@dataclass(frozen=True, slots=True)
class Importance:
    """Personal appraisal recorded before the question, independent of retrieval and tone."""

    key: Binding
    author: str
    basis: str
    known_at: datetime
    value: float | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", Binding.model_validate(self.key))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        _key(self.basis)
        if self.author != self.key.speaker:
            raise ValueError("need the speaker's own appraisal")
        if self.value is not None:
            _unit(self.value)


@dataclass(frozen=True, slots=True)
class Prospect:
    importance: Importance
    chance: float | None
    cost: float | None

    def __post_init__(self) -> None:
        if type(self.importance) is not Importance:
            raise ValueError("expected a dated appraisal")
        for value in (self.chance, self.cost):
            if value is not None:
                _unit(value)


@dataclass(frozen=True, slots=True)
class Outlook:
    """One later forecast for the complete comparison, with no preferred episode."""

    target: Formation = field(repr=False)
    author: str
    basis: str
    at: datetime
    known_at: datetime
    prospects: tuple[Prospect, ...] = field(repr=False)

    def __post_init__(self) -> None:
        _key(self.basis)
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if (type(self.target) is not Formation or self.target.outcome != "seek"
                or self.author != self.target.estimate.author or not self.target.tick.at < self.at <= self.known_at):
            raise ValueError("need a separate owner forecast after a search intention")
        if type(self.prospects) is not tuple or any(type(p) is not Prospect for p in self.prospects):
            raise ValueError("expected typed prospects")
        # Transport order and identical redeliveries must not change the recorded decision.
        distinct: dict[Binding, Prospect] = {}
        for p in self.prospects:
            if distinct.setdefault(p.importance.key, p) != p:
                raise ValueError("conflicting forecasts for one episode")
        order = {r.key: i for i, r in enumerate(self.target.estimate.target.history)}
        ordered = sorted(distinct, key=lambda k: order.get(k, len(order)))
        object.__setattr__(self, "prospects", tuple(distinct[k] for k in ordered))


@dataclass(frozen=True, slots=True)
class Evaluation:
    prospect: Prospect
    score: float | None
    eligible: bool | None


@dataclass(frozen=True, slots=True)
class Choice:
    outlook: Outlook = field(repr=False)
    tick: Tick
    outcome: Outcome
    evaluations: tuple[Evaluation, ...] = field(repr=False)
    selected: Binding | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class Result:
    status: Status
    historical: Choice | None = None

    @property
    def current(self) -> Choice | None:
        return self.historical if self.status == "assessed" else None


def _pool(outlook: Outlook) -> tuple[Prospect, ...]:
    intent = outlook.target
    audit = intent.estimate.target
    prior = audit.prior.prior
    if prior.recognition is None or prior.priorities is None or intent.seek_tone is None:
        raise ValueError("missing grounds for the intention")
    used = _references(prior.recognition.qualification)
    used.update((audit.state.episode.event_id, prior.recognition.standard.basis, intent.estimate.basis))
    used.update(r.basis for r in audit.history)
    for review in prior.priorities.evidence:
        used.update((review.basis, review.tradeoff.act.event.event_id))
    if outlook.basis in used:
        raise ValueError("reused forecast basis")
    used.add(outlook.basis)

    # Rebuild H minus E from the original index. The control window can also miss a candidate.
    recalled = set(audit.emotional.selected)
    expected = {r.key: r for r in audit.history if r.key not in recalled and r.tone == intent.seek_tone}
    seen: dict[Binding, Prospect] = {}
    for option in outlook.prospects:
        mark = option.importance
        row = expected.get(mark.key)
        if row is None or mark.author != outlook.author:
            raise ValueError("unrelated, already recalled or wrong-tone episode")
        if not row.known_at <= mark.known_at < audit.prior.question.opened_at:
            raise ValueError("importance must be known before the private question")
        if mark.basis in used:
            raise ValueError("reused importance basis")
        used.add(mark.basis)
        seen[mark.key] = option
    if seen.keys() != expected.keys():
        return ()
    return tuple(seen[key] for key in expected)


def _choose(outlook: Outlook, tick: Tick) -> Choice:
    estimate = outlook.target.estimate
    capacity, limit = estimate.capacity, estimate.limit
    if capacity is None or limit is None:
        raise ValueError("missing limits of the original intention")
    options = _pool(outlook)
    evaluations = []
    for p in options:
        value, chance, cost = p.importance.value, p.chance, p.cost
        score = None if value is None or chance is None or cost is None else value * chance - cost
        eligible = None if cost is None else cost <= min(capacity, limit)
        evaluations.append(Evaluation(p, score, eligible))
    rows = tuple(evaluations)
    if not rows or any(r.eligible is None or (r.eligible and r.score is None) for r in rows):
        return Choice(outlook, tick, "incomplete", rows)
    viable = [(r.score, r.prospect.importance.key) for r in rows if r.eligible and r.score is not None]
    if not viable:
        # A personal boundary alone rules out every route only if all costs exceed it.
        reason: Outcome = "defer" if all(p.cost is not None and p.cost > limit for p in options) else "blocked"
        return Choice(outlook, tick, reason, rows)
    best = max(score for score, _ in viable)
    if best <= EPS:
        return Choice(outlook, tick, "no_gain", rows)
    leaders = [key for score, key in viable if best - score <= EPS]
    if len(leaders) != 1:
        return Choice(outlook, tick, "tie", rows)
    return Choice(outlook, tick, "selected", rows, leaders[0])


def choose(forecast: Forecast, rows: Iterable[Case], *, claim: ExclusiveClaim | None, standard: Standard | None,
           preferences: Iterable[Comparison], ticks: Iterable[Tick], question: Question, at: datetime,
           impressions: Iterable[Impression], state: Feelings, estimate: Estimate | None, outlook: Outlook | None,
           limit: int = 4) -> Result:
    """Validate the original intention and allow exactly its first subsequent opportunity."""
    cut = _utc(at)
    clock = _opportunities(forecast, ticks, cut)
    ledger, prior, annotations = tuple(rows), tuple(preferences), tuple(impressions)

    def snapshot(moment: datetime) -> IntentResult:
        return form(forecast, ledger, claim=claim, standard=standard, preferences=prior, ticks=clock,
                    question=question, at=moment, impressions=annotations, state=state, estimate=estimate, limit=limit)

    result = snapshot(cut)
    intent = result.historical
    if intent is None or intent.outcome != "seek":
        return Result("pending" if result.status == "pending" else "no_intent")
    tick = next((t for t in clock if t.at > intent.tick.at), None)
    if tick is None:
        return Result("pending")
    if result.current is None and snapshot(tick.at).current != intent:
        return Result("no_intent")
    if tick.trigger != "free":
        return Result("unknown_trigger" if tick.trigger is None else "prompted")
    if outlook is not None and type(outlook) is not Outlook:
        raise ValueError("expected a typed forecast")
    if outlook is None or outlook.known_at >= tick.at:
        return Result("incomplete")
    if outlook.target != intent:
        raise ValueError("forecast belongs to another intention")
    choice = _choose(outlook, tick)
    return Result("superseded" if result.current is None else "assessed", choice)
