"""Offline self-review from prospective forecasts. No View, model, speech or persistence."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from .affect_shadow import _key, _utc
from .self_hypothesis import Conjecture, _intact, reflect
from .self_inquiry import Tick
from .value_discovery import Comparison, Contrast, Facts, Study, discover, validate_facts

Reading = Literal["agreement", "doubt", "disagreement"]


@dataclass(frozen=True, slots=True)
class Option:
    aim: str
    facts: Facts

    def __post_init__(self) -> None:
        _key(self.aim)
        validate_facts(self.facts)


@dataclass(frozen=True, slots=True)
class Opportunity:
    """Two available options before the action. Neither is labelled as the outcome."""

    study: Study
    event: str
    recipient: str
    context: str
    at: datetime
    first: Option
    second: Option

    def __post_init__(self) -> None:
        for key in (self.event, self.recipient, self.context):
            _key(key)
        object.__setattr__(self, "at", _utc(self.at))
        if self.first.aim == self.second.aim or self.recipient == self.study.observer:
            raise ValueError("need distinct options and a separate recipient")


@dataclass(frozen=True, slots=True)
class Forecast:
    scene: Opportunity
    theory: Conjecture
    expected: str


@dataclass(frozen=True, slots=True)
class Observed:
    """A confirmed act and the time it became available, independent of later judgments."""

    case: Contrast
    known_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if self.known_at < self.case.act.event.at:
            raise ValueError("premature observation")


@dataclass(frozen=True, slots=True)
class Assessment:
    """A provisional reading for this pair only. Never an owner's attested position."""

    review: Tick
    comparison: Comparison
    followup: Forecast
    observed: Observed
    reading: Reading


@dataclass(frozen=True, slots=True)
class Finding:
    forecast: Forecast
    observed: Observed | None
    mismatch: bool | None
    question: Tick | None
    assessment: Assessment | None
    superseded: bool

    @property
    def current(self) -> Reading | None:
        return self.assessment.reading if self.assessment and not self.superseded else None


def predict(scene: Opportunity, history: Iterable[Comparison], *, ticks: Iterable[Tick]) -> Forecast | None:
    """Only one reproducible, isolated hypothesis may supply the expectation."""
    log = tuple(history)
    if any(r.key == scene.event and r.known_at < scene.at for r in log):
        raise ValueError("event already known")
    a, b = scene.first, scene.second
    left, right = dict(a.facts), dict(b.facts)
    options = []
    for state in reflect(scene.study, log, ticks=ticks, at=scene.at):
        theory = state.conjecture
        if state.stale or any(r.case.context == scene.context for r in theory.snapshot):
            continue
        types = {k: int if kind == "number" else str for k, kind in theory.schema}
        if any(set(side) != set(types) or any(type(side[k]) is not typ for k, typ in types.items())
               for side in (left, right)):
            continue
        if any(left[k] != right[k] for k in left if k != theory.focus.field):
            continue
        sign = theory.focus.compare(scene.study.observer, a.facts, b.facts)
        if sign:
            options.append(Forecast(scene, theory, a.aim if sign > 0 else b.aim))
    return options[0] if len(options) == 1 else None


def _check(scene: Opportunity, case: Contrast) -> None:
    scene.study.check(case)
    act = case.act
    planned = {o.aim: dict(o.facts) for o in (scene.first, scene.second)}
    actual = {act.aim: dict(case.actual), case.alternative: dict(case.other)}
    if (act.event.event_id != scene.event or act.recipient != scene.recipient or case.context != scene.context
            or act.event.at <= scene.at or planned != actual):
        raise ValueError("the act must follow and match the exact opportunity")


def _read(first: Forecast, next_one: Forecast, outcome: Observed, comparison: Comparison, tick: Tick) -> Assessment:
    # Two different events. A later preference may favor the alternative never performed.
    agrees_in_hindsight = (comparison.vote > 0) == (comparison.case.act.aim == first.expected)
    agrees_in_action = outcome.case.act.aim == next_one.expected
    reading: Reading = "doubt"
    if agrees_in_hindsight == agrees_in_action:
        reading = "agreement" if agrees_in_action else "disagreement"
    return Assessment(tick, comparison, next_one, outcome, reading)


def review(study: Study, history: Iterable[Comparison], *, ticks: Iterable[Tick], forecasts: Iterable[Forecast],
           observations: Iterable[Observed], at: datetime) -> tuple[Finding, ...]:
    """Replay complete logs. The first subsequent eligible opportunity is fixed before its result."""
    cut = _utc(at)
    log = tuple(history)
    current = {r.key: r for r in discover(study, log, at=cut).evidence}
    clock: dict[datetime, Tick] = {}
    for pulse in ticks:
        if pulse.at < cut and clock.setdefault(pulse.at, pulse) != pulse:
            raise ValueError("conflicting triggers")
    ordered = sorted(clock.values(), key=lambda t: t.at)

    def first_review(after: datetime) -> Tick | None:
        tick = next((t for t in ordered if t.at > after), None)
        return tick if tick and tick.trigger == "free" else None

    plans: dict[str, Forecast] = {}
    for plan in forecasts:
        scene = plan.scene
        if scene.at >= cut:
            continue
        if scene.study != study or plans.setdefault(scene.event, plan) != plan:
            raise ValueError("unrelated or conflicting forecast")
    for key, plan in plans.items():
        if predict(plan.scene, log, ticks=ordered) != plan:
            raise ValueError("unreproducible expectation")
        if key in current:
            _check(plan.scene, current[key].case)

    facts: dict[str, Observed] = {}
    for receipt in observations:
        if receipt.known_at >= cut:
            continue
        key = receipt.case.act.event.event_id
        if key not in plans or facts.setdefault(key, receipt) != receipt:
            raise ValueError("missing forecast or conflicting observation")
        _check(plans[key].scene, receipt.case)
        if key in current and current[key].case != receipt.case:
            raise ValueError("judgment rewrites the observed act")

    timeline = sorted(plans.values(), key=lambda p: (p.scene.at, p.scene.event))
    results = []
    for plan in timeline:
        event, theory = plan.scene.event, plan.theory
        fact = facts.get(event)
        mismatch = None
        question = None
        assessment = None
        stale = not _intact(theory, tuple(current.values()))
        if fact is not None and fact.case.free is True:
            mismatch = fact.case.act.aim != plan.expected
            if mismatch:
                question = first_review(fact.known_at)
        if question and not _intact(theory, discover(study, log, at=question.at).evidence):
            question = None
        if question:
            later = [p for p in timeline if p.scene.at > question.at and p.theory == theory
                     and p.scene.recipient == plan.scene.recipient and p.scene.context != plan.scene.context]
            # Simultaneous opportunities do not have an unambiguous first member.
            if later and (len(later) == 1 or later[0].scene.at != later[1].scene.at):
                followup = later[0]
                outcome = facts.get(followup.scene.event)
                before = discover(study, log, at=followup.scene.at).evidence
                prior = next((r for r in before if r.key == event), None)
                if outcome and outcome.case.free is True and prior and prior.vote:
                    tick = first_review(outcome.known_at)
                    if tick:
                        visible = discover(study, log, at=tick.at).evidence
                        if prior in visible and _intact(theory, visible):
                            assessment = _read(plan, followup, outcome, prior, tick)
                            stale = stale or current.get(event) != prior
        results.append(Finding(plan, fact, mismatch, question, assessment, stale))
    return tuple(results)
