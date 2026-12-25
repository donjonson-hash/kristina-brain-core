"""Reassess a selected encounter's personal significance without revising its fact or affect."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Literal

from .affect_shadow import _key, _utc
from .ambivalence import Report
from .cognitive_autonomy import Binding
from .motive_attribution import ExclusiveClaim
from .motive_confidence import Case, Forecast
from .motive_episode_choice import Outlook
from .motive_fairness import Standard
from .motive_judgment import Question
from .motive_recall_intent import EPS, Estimate
from .motive_reconsideration import _opportunities
from .motive_reexperience import Response, Timeline, Visit, _reserved, replay
from .motive_selectivity import Impression
from .personal_value import Perspective, past_value
from .self_inquiry import Tick
from .value_learning import Effect, Learned, Review, derive

VERSION = "motive-past-meaning-1"
GOALS = ("closeness", "self_direction")
Status = Literal["no_response", "pending", "prompted", "unknown_trigger", "incomplete", "active", "superseded"]


@dataclass(frozen=True, slots=True)
class Reading:
    """Signed personal effects, without weights or a requested conclusion."""

    key: Binding = field(repr=False)
    author: str
    basis: str
    at: datetime
    known_at: datetime
    closeness: float | None
    self_direction: float | None
    response: Response | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", Binding.model_validate(self.key))
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        _key(self.basis)
        if self.author != self.key.speaker or self.at > self.known_at:
            raise ValueError("need the owner's dated personal effects")
        for value in (self.closeness, self.self_direction):
            if value is not None and (type(value) not in (float, int) or not -1 <= value <= 1):
                raise ValueError("expected signed effects or unknown")
        r = self.response
        if r is not None and (type(r) is not Response or r.visit.key != self.key or r.visit.known_at >= self.at):
            raise ValueError("need an earlier response to this exact encounter")


@dataclass(frozen=True, slots=True)
class Meaning:
    reading: Reading = field(repr=False)
    perspective: Perspective = field(repr=False)
    tick: Tick | None
    value: float | None

    @property
    def sign(self) -> Literal["positive", "negative", "balanced", "unknown"]:
        if self.value is None:
            return "unknown"
        if abs(self.value) <= EPS:
            return "balanced"
        return "positive" if self.value > 0 else "negative"


@dataclass(frozen=True, slots=True)
class Record:
    status: Status
    experience: Timeline = field(repr=False)
    learned: Learned | None = field(default=None, repr=False)
    initial: Meaning | None = None
    revisions: tuple[Meaning, ...] = ()

    @property
    def current(self) -> Meaning | None:
        return self.revisions[-1] if self.status == "active" else None

    @property
    def delta(self) -> float | None:
        if not self.current or self.current.value is None or not self.initial or self.initial.value is None:
            return None
        return self.current.value - self.initial.value


def _learn(timeline: Timeline, initial: Reading, comparisons: Iterable[Review], used: set[str]) -> Learned:
    original = timeline.original
    choice = timeline.visits[0].target
    audit = choice.outlook.target.estimate.target
    recognition = audit.prior.prior.recognition
    if original is None or recognition is None or initial.key != original.key or initial.response is not None:
        raise ValueError("unrelated original assessment")
    qualification = recognition.qualification
    cases = (*qualification.discovery.basis, *qualification.panel.cases)
    act, = (r.outcome.enacted.action for r in cases if r.outcome.enacted.decision.key == original.key)
    if (not max(original.known_at, act.event.at) < initial.at or initial.known_at >= audit.prior.question.opened_at
            or initial.basis in used):
        raise ValueError("need an independent personal assessment before the question")
    used.add(initial.basis)
    prior = []
    for row in comparisons:
        if type(row) is not Review:
            raise ValueError("expected a typed comparison")
        if row.known_at >= original.feelings.episode.at:
            continue
        pair = row.tradeoff
        if (pair.act.recipient != act.recipient or {pair.protected, pair.forgone} != set(GOALS)
                or pair.act.event.event_id in used or row.basis in used):
            raise ValueError("need independent earlier comparisons in the same relationship")
        prior.append(row)
    for row in prior:
        used.update((row.basis, row.tradeoff.act.event.event_id))
    effects = (Effect("closeness", initial.closeness, None, None),
               Effect("self_direction", initial.self_direction, None, None))
    return derive(act, prior, effects=effects, expected_cost=None, version=1,
                  basis=initial.basis, known_at=initial.known_at)


def reassess(forecast: Forecast, rows: Iterable[Case], *, claim: ExclusiveClaim | None, standard: Standard | None,
             preferences: Iterable[Review], ticks: Iterable[Tick], question: Question, at: datetime,
             impressions: Iterable[Impression], state: Report, estimate: Estimate | None, outlook: Outlook | None,
             visits: Iterable[Visit], initial: Reading | None, comparisons: Iterable[Review],
             readings: Iterable[Reading], limit: int = 4, previous: Record | None = None) -> Record:
    """Only an independent first free opportunity after each verified reopening can yield a revision."""
    cut = _utc(at)
    clock = _opportunities(forecast, ticks, cut)
    ledger, prior, annotations, attempts = tuple(rows), tuple(preferences), tuple(impressions), tuple(visits)

    def experience(moment: datetime, prefix: Timeline | None = None) -> Timeline:
        return replay(forecast, ledger, claim=claim, standard=standard, preferences=prior, ticks=clock,
                      question=question, at=moment, impressions=annotations, state=state, estimate=estimate,
                      outlook=outlook, visits=attempts, limit=limit, previous=prefix)

    timeline = experience(cut, previous.experience if previous else None)
    history: list[Meaning] = []
    learned: Learned | None = None
    first: Meaning | None = None

    def finish(status: Status) -> Record:
        if previous is not None:
            prefix = tuple(m for m in history if m.tick and m.tick.at < previous.experience.at)
            if (prefix != previous.revisions or (previous.initial is not None and previous.initial != first)
                    or (previous.learned is not None and previous.learned != learned)):
                raise ValueError("cannot rewrite historical meaning")
        return Record("superseded" if timeline.status == "superseded" else status,
                      timeline, learned, first, tuple(history))

    if not timeline.visits:
        return finish("no_response")
    if initial is None:
        return finish("incomplete")
    used = _reserved(timeline.visits[0].target)
    for visit in timeline.visits:
        used.update((visit.basis, visit.before.episode.event_id))
        if visit.receipt is not None:
            used.add(visit.receipt)
    learned = _learn(timeline, initial, comparisons, used)
    if learned.status != "estimated":
        return finish("incomplete")
    base = learned.perspective
    perspectives = [base]
    _, original_value = past_value(base.action, perspectives, at=cut)
    first = Meaning(initial, base, None, original_value)
    visible: dict[int, Reading] = {}
    for reading in readings:
        if type(reading) is not Reading:
            raise ValueError("expected typed effects")
        if reading.known_at >= cut:
            continue
        target = reading.response
        if target is None or target not in timeline.history:
            raise ValueError("unverified response")
        if visible.setdefault(target.version, reading) != reading or reading.basis in used:
            raise ValueError("conflicting or reused basis")
    status: Status = "no_response"
    for response in timeline.history:
        visit = response.visit
        tick = next((t for t in clock if t.at > visit.known_at), None)
        if tick is None or any(v.request == tick for v in attempts):
            status = "pending"
            continue
        if timeline.status == "superseded" and experience(tick.at).current != response:
            break
        if tick.trigger != "free":
            status = "unknown_trigger" if tick.trigger is None else "prompted"
            continue
        row = visible.get(response.version)
        if row is None or row.known_at >= tick.at:
            status = "incomplete"
            continue
        if row.basis in used:
            raise ValueError("reused meaning basis")
        used.add(row.basis)
        effects = {"closeness": row.closeness, "self_direction": row.self_direction}
        priorities = tuple(replace(p, past=effects[p.goal]) for p in base.priorities)
        view = replace(base, version=len(perspectives) + 1, known_at=row.known_at, basis=row.basis,
                       priorities=priorities)
        perspectives.append(view)
        _, value = past_value(base.action, perspectives, at=tick.at)
        history.append(Meaning(row, view, tick, value))
        status = "incomplete" if value is None else "active"
    if timeline.current is None:
        status = "no_response"
    return finish(status)
