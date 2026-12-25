"""Private fairness review. No claim of harm, contact, duty or executed correction."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from .affect_shadow import _key, _utc
from .ambivalence import Topic
from .motive_attribution import ExclusiveClaim, Qualification, Review, review
from .motive_confidence import Case, Forecast
from .motive_reconsideration import _opportunities
from .self_inquiry import Tick
from .value_learning import Effect, Learned, derive
from .value_learning import Review as Comparison

VERSION = "motive-fairness-1"
GOALS = ("fairness", "rest", "relief")
Status = Literal["no_revision", "no_standard", "pending", "prompted", "unknown_trigger",
                 "incomplete", "conflict", "tie", "rest", "relief", "wish", "superseded"]


@dataclass(frozen=True, slots=True)
class Standard:
    """The observer's prior rule against exclusive attribution when another factor is plausible."""

    topic: Topic
    author: str
    basis: str
    at: datetime
    known_at: datetime
    adopted_freely: bool | None

    def __post_init__(self) -> None:
        _key(self.basis)
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if type(self.topic) is not Topic or self.author != self.topic.observer or self.known_at < self.at:
            raise ValueError("need the observer's own dated standard")
        if self.adopted_freely is not None and type(self.adopted_freely) is not bool:
            raise ValueError("unknown endorsement is not assent")


@dataclass(frozen=True, slots=True)
class Recognition:
    qualification: Qualification = field(repr=False)
    standard: Standard
    tick: Tick
    meaning: Literal["too_categorical_by_own_standard"] = field(default="too_categorical_by_own_standard", init=False)


@dataclass(frozen=True, slots=True)
class Wish:
    """A direction for future private judgments, never an instruction to act."""

    recognition: Recognition = field(repr=False)
    tick: Tick
    priorities: Learned = field(repr=False)
    aim: Literal["avoid_carrying_forward_exclusive_attribution"] = field(
        default="avoid_carrying_forward_exclusive_attribution", init=False
    )


@dataclass(frozen=True, slots=True)
class Result:
    attribution: Review = field(repr=False)
    status: Status
    recognition: Recognition | None = None
    comparison_tick: Tick | None = None
    priorities: Learned | None = field(default=None, repr=False)
    formed: Wish | None = None

    @property
    def current(self) -> Wish | None:
        return self.formed if self.status == "wish" else None


def _references(qualification: Qualification) -> set[str]:
    used = {qualification.parent.basis}
    for row in (*qualification.discovery.basis, *qualification.panel.cases):
        act = row.outcome.enacted
        used.update((row.outcome.assessment.basis, act.action.event.event_id))
        for key in (act.trace.decision.key, act.decision.key):
            used.update((key.source_id, key.event_id))
        if row.origin is not None:
            used.add(row.origin)
        if act.delivery_id is not None:
            used.add(act.delivery_id)
    return used


def _preferences(target: Case, recognition: Recognition, history: Iterable[Comparison]) -> Learned:
    act = target.outcome.enacted
    start = act.trace.decision.fact.source.occurred_at
    used = _references(recognition.qualification)
    used.add(recognition.standard.basis)
    prior = []
    for item in history:
        if type(item) is not Comparison:
            raise ValueError("expected typed personal comparisons")
        if item.known_at >= start:
            continue
        pair = item.tradeoff
        if (pair.act.recipient != act.action.recipient or pair.act.event.event_id in used or item.basis in used
                or pair.protected not in GOALS or pair.forgone not in GOALS):
            raise ValueError("need independent prior comparisons for this relationship and these goals")
        prior.append(item)
    # The original activity anchors identity only. No past/future value or cost is assigned.
    return derive(act.action, prior, effects=(Effect(goal, None, None, None) for goal in GOALS),
                  expected_cost=None, version=1, basis=recognition.standard.basis, known_at=act.action.event.at)


def _leading(learned: Learned) -> Status:
    if learned.status != "estimated":
        return learned.status
    weights = {p.goal: p.weight for p in learned.perspective.priorities}
    best = max(weights.values())
    leaders = [name for name, weight in weights.items() if best - weight <= 1e-12]
    if len(leaders) != 1:
        return "tie"
    leader, = leaders
    if leader not in learned.supported_goals:
        return "incomplete"
    if leader == "fairness":
        return "wish"
    return "rest" if leader == "rest" else "relief"


def replay(forecast: Forecast, rows: Iterable[Case], *, claim: ExclusiveClaim | None, standard: Standard | None,
           preferences: Iterable[Comparison], ticks: Iterable[Tick], at: datetime) -> Result:
    """Rebuild both private steps on distinct first opportunities after the attribution."""
    cut = _utc(at)
    ledger = tuple(rows)
    clock = _opportunities(forecast, ticks, cut)

    def snapshot(moment: datetime) -> Review:
        return review(forecast, ledger, claim=claim, ticks=clock, at=moment)

    final = snapshot(cut)
    qualification = final.revision
    if qualification is None or final.target is None:
        return Result(final, "no_revision")
    start = final.target.outcome.enacted.trace.decision.fact.source.occurred_at
    if standard is not None and type(standard) is not Standard:
        raise ValueError("expected a personal standard")
    if standard is None or standard.known_at >= start or standard.adopted_freely is not True:
        return Result(final, "no_standard")
    if standard.topic != forecast.topic or standard.basis in _references(qualification):
        raise ValueError("unrelated standard or reused basis")

    recognition = None
    for tick in clock:
        if tick.at <= qualification.tick.at:
            continue
        # Rebuild the old cut even after a withdrawal. Never create a step on an already stale basis.
        if snapshot(tick.at).current != qualification:
            return Result(final, "superseded", recognition)
        if tick.trigger != "free":
            blocked: Status = "unknown_trigger" if tick.trigger is None else "prompted"
            return Result(final, blocked, recognition)
        if recognition is None:
            recognition = Recognition(qualification, standard, tick)
            continue
        learned = _preferences(final.target, recognition, preferences)
        status = _leading(learned)
        wish = Wish(recognition, tick, learned) if status == "wish" else None
        if final.current != qualification:
            status = "superseded"
        return Result(final, status, recognition, tick, learned, wish)
    return Result(final, "pending" if final.current else "superseded", recognition)
