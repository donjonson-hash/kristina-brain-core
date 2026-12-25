"""Private, versioned responses to an explicitly reopened memory. No writes or contact."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from .affect_shadow import _key, _unit, _utc
from .ambivalence import Pair, Report
from .cognitive_autonomy import Binding
from .motive_attribution import ExclusiveClaim
from .motive_confidence import Case, Forecast
from .motive_episode_choice import Choice, Outlook, choose
from .motive_episode_choice import Result as Selection
from .motive_fairness import Standard, _references
from .motive_judgment import Question
from .motive_recall_intent import Estimate
from .motive_reconsideration import _opportunities
from .motive_selectivity import Impression
from .self_inquiry import Tick
from .value_learning import Review as Comparison

VERSION = "motive-reexperience-1"
Status = Literal["no_choice", "pending", "unavailable", "incomplete", "active", "superseded"]


@dataclass(frozen=True, slots=True)
class Visit:
    """One host-attested private attempt. A missing receipt here means explicit failure."""

    target: Choice = field(repr=False)
    key: Binding = field(repr=False)
    author: str
    sequence: int
    basis: str
    before: Report = field(repr=False)
    request: Tick
    known_at: datetime
    receipt: str | None
    strength: float | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", Binding.model_validate(self.key))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        _key(self.basis)
        if (type(self.target) is not Choice or self.target.outcome != "selected"
                or self.target.selected != self.key or self.author != self.key.speaker):
            raise ValueError("need the owner's exact selected episode")
        audit = self.target.outlook.target.estimate.target
        if type(self.before) is not Report or self.before.topic != audit.state.topic:
            raise ValueError("unrelated present state")
        if (type(self.sequence) is not int or self.sequence < 1 or type(self.request) is not Tick
                or self.request.trigger != "free"
                or not self.target.tick.at < self.before.episode.at < self.request.at < self.known_at):
            raise ValueError("need a fresh state, private request and later access result")
        if self.receipt is not None:
            _key(self.receipt)
        if self.strength is not None:
            _unit(self.strength)
            if self.receipt is None:
                raise ValueError("failed access cannot carry activation")


@dataclass(frozen=True, slots=True)
class Response:
    """A new reading, never a new version of the source or its original decision."""

    version: int
    visit: Visit = field(repr=False)
    before: Pair
    impulse: Pair
    applied: Pair
    residual: Pair
    after: Pair


@dataclass(frozen=True, slots=True)
class Timeline:
    at: datetime
    status: Status
    original: Impression | None = field(default=None, repr=False)
    visits: tuple[Visit, ...] = field(default=(), repr=False)
    history: tuple[Response, ...] = ()

    @property
    def current(self) -> Response | None:
        return self.history[-1] if self.status == "active" else None


def _respond(original: Pair, visit: Visit, version: int) -> Response | None:
    before = visit.before.feelings()
    strength = visit.strength
    if (strength is None or original.first is None or original.second is None
            or before.first is None or before.second is None):
        return None
    # Both channels have their own headroom. An earlier response never becomes a new source.
    w, a = strength * original.first, strength * original.second
    dw, da = w * (1 - before.first), a * (1 - before.second)
    return Response(version, visit, before, Pair(w, a), Pair(dw, da), Pair(w - dw, a - da),
                    Pair(before.first + dw, before.second + da))


def _reserved(choice: Choice) -> set[str]:
    outlook = choice.outlook
    estimate = outlook.target.estimate
    audit = estimate.target
    earlier = audit.prior.prior
    if earlier.recognition is None or earlier.priorities is None:
        raise ValueError("incomplete history of the choice")
    used = _references(earlier.recognition.qualification)
    used.update((earlier.recognition.standard.basis, audit.state.episode.event_id, estimate.basis, outlook.basis))
    used.update(r.basis for r in audit.history)
    used.update(p.importance.basis for p in outlook.prospects)
    for review in earlier.priorities.evidence:
        used.update((review.basis, review.tradeoff.act.event.event_id))
    return used


def replay(forecast: Forecast, rows: Iterable[Case], *, claim: ExclusiveClaim | None, standard: Standard | None,
           preferences: Iterable[Comparison], ticks: Iterable[Tick], question: Question, at: datetime,
           impressions: Iterable[Impression], state: Report, estimate: Estimate | None, outlook: Outlook | None,
           visits: Iterable[Visit], limit: int = 4, previous: Timeline | None = None) -> Timeline:
    """Replay the complete attempt ledger strictly before the cut, keeping the valid historical prefix."""
    cut = _utc(at)
    clock = _opportunities(forecast, ticks, cut)
    ledger, prior, annotations = tuple(rows), tuple(preferences), tuple(impressions)

    def snapshot(moment: datetime) -> Selection:
        return choose(forecast, ledger, claim=claim, standard=standard, preferences=prior, ticks=clock,
                      question=question, at=moment, impressions=annotations, state=state,
                      estimate=estimate, outlook=outlook, limit=limit)

    def checked(timeline: Timeline) -> Timeline:
        if previous is not None:
            if type(previous) is not Timeline or previous.at > cut:
                raise ValueError("expected an earlier timeline")
            prefix = tuple(v for v in timeline.visits if v.known_at < previous.at)
            if (prefix != previous.visits or timeline.history[:len(previous.history)] != previous.history
                    or (previous.original is not None and previous.original != timeline.original)
                    or (previous.status == "superseded" and timeline.status != "superseded")):
                raise ValueError("cannot rewrite a recorded timeline")
        return timeline

    result = snapshot(cut)
    choice = result.historical
    if choice is None or choice.selected is None:
        return checked(Timeline(cut, "pending" if result.status == "pending" else "no_choice"))
    audit = choice.outlook.target.estimate.target
    source = next(r for r in audit.history if r.key == choice.selected)
    original = source.feelings.feelings()
    attempts: dict[int, Visit] = {}
    for item in visits:
        if type(item) is not Visit:
            raise ValueError("expected a typed visit")
        if item.known_at >= cut:
            continue
        if attempts.setdefault(item.sequence, item) != item:
            raise ValueError("conflicting attempts at the same sequence number")

    used = _reserved(choice)
    last = choice.tick.at
    accepted: list[Visit] = []
    history: list[Response] = []
    status: Status = "pending"
    for index, number in enumerate(sorted(attempts), 1):
        visit = attempts[number]
        if visit.target != choice or visit.request not in clock:
            raise ValueError("different choice or unverified private request")
        if number != index or visit.before.episode.at <= last:
            raise ValueError("need consecutive attempts with independent, ordered states")
        # An old decision cannot justify a later access once its evidence is gone.
        if result.current is None and snapshot(visit.known_at).current != choice:
            break
        for ref in (visit.basis, visit.before.episode.event_id, visit.receipt):
            if ref is not None:
                if ref in used:
                    raise ValueError("reused evidence, state or opening receipt")
                used.add(ref)
        last = visit.known_at
        accepted.append(visit)
        if visit.receipt is None:
            status = "unavailable"
            continue
        response = _respond(original, visit, len(history) + 1)
        if response is None:
            status = "incomplete"
            continue
        history.append(response)
        status = "active"
    if result.current is None:
        status = "superseded"
    return checked(Timeline(cut, status, source, tuple(accepted), tuple(history)))
