"""Private synthetic replay. Learn from enacted choices, never from the unchosen branch."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import InitVar, dataclass, field
from datetime import datetime
from itertools import groupby
from math import fsum

from .affect_contour import Frame
from .ambivalence import Topic
from .cognitive_autonomy import Binding, Decision, Feeling, Probe
from .cognitive_input import Fact
from .farewell_choice import Experience
from .motive_aftereffect import Reading, Side, Trace, review
from .motive_choice import Contrast, compare
from .personal_value import Perspective, past_value
from .recovery import Recovery
from .self_appraisal import Activity

VERSION = "motive-learning-1"


@dataclass(frozen=True, slots=True)
class Enactment:
    """Snapshot the host's one committed branch and its own activity, not a simulated twin."""

    trace: Trace = field(repr=False)
    fresh: Reading = field(repr=False)
    committed: Binding
    action: Activity
    probe: InitVar[Probe]
    decision: Decision = field(init=False, repr=False)
    delivery_id: str | None = field(init=False)

    def __post_init__(self, probe: Probe) -> None:
        if type(probe) is not Probe or type(self.action) is not Activity:
            raise ValueError("expected a core probe and a confirmed activity")
        d = probe.decision
        key = Binding.model_validate(self.committed)
        event, old = self.fresh.report.episode, self.trace.before.key
        view, act = d.experience.view, self.action
        if (d.key != key or not self.trace.before.synthetic or d.fact.source.kind != "synthetic"
                or (key.scope, key.speaker, key.recipient) != (old.scope, old.speaker, old.recipient)
                or key.source_id == old.source_id or key.source_revision <= old.source_revision
                or key.event_id != event.event_id or event.at != d.fact.source.occurred_at
                or view.status != "active" or view.record is None
                or view.record.topic != self.trace.before.report.topic.name
                or view.record.recorded_at >= view.at or view.record.sample.episode != event
                or (view.record.observer, view.record.sample.recipient) != (key.speaker, key.recipient)
                or event.at >= view.at or view.at > act.event.at):
            raise ValueError("unrelated or out-of-order committed decision")
        current = review(self.trace, (self.fresh,), at=event.at).current
        if current is None or not current.value:
            raise ValueError("the earlier unchosen motive must be independently remeasured")
        if ((act.event.scope, act.observer, act.recipient) != (key.scope, key.speaker, key.recipient)
                or not act.synthetic or act.event.event_id in (old.event_id, key.event_id)):
            raise ValueError("unrelated activity")
        delivery_id = None
        if self.trace.side == "distance":
            if act.aim != "pause" or d.intent.choice != "pause":
                raise ValueError("only an explicit voluntary pause can confirm distance")
        else:
            meaning = d.intent.selected
            if (act.aim != "farewell" or d.intent.choice != "speak" or meaning is None
                    or meaning.content != {"farewell"} or meaning.commitments or meaning.disclosed
                    or len(probe.said) != 1 or probe.said[0].ticket.key != key):
                raise ValueError("need one confirmed plain farewell for this exact decision")
            delivery_id = probe.said[0].receipt_id
        object.__setattr__(self, "committed", key)
        object.__setattr__(self, "decision", d)
        object.__setattr__(self, "delivery_id", delivery_id)


@dataclass(frozen=True, slots=True)
class Outcome:
    enacted: Enactment
    assessment: Perspective = field(repr=False)

    def __post_init__(self) -> None:
        p, act = self.assessment, self.enacted.action
        if type(p) is not Perspective or p.action != act or p.known_at <= act.event.at:
            raise ValueError("need a later personal appraisal of this action")


@dataclass(frozen=True, slots=True)
class Evidence:
    action_id: str
    at: datetime
    version: int
    basis: str
    known_at: datetime
    value: float | None


@dataclass(frozen=True, slots=True)
class Moment:
    at: datetime
    evidence: tuple[Evidence, ...]
    positive: float
    negative: float

    @property
    def estimate(self) -> float | None:
        if not (self.positive or self.negative):
            return None
        return self.positive / (1 + self.negative)


@dataclass(frozen=True, slots=True)
class Result:
    timeline: tuple[Moment, ...] = field(repr=False)
    contrast: Contrast = field(repr=False)

    @property
    def estimate(self) -> float | None:
        return self.timeline[-1].estimate if self.timeline else None


def _evidence(topic: Topic, side: Side | None, outcomes: Iterable[Outcome], *, cut: datetime,
              target: tuple[Trace, Fact] | None = None) -> tuple[Evidence, ...]:
    """One strict historical cut shared by the choice and independent forecast audit."""
    actions: dict[str, Enactment] = {}
    revisions: dict[str, list[Perspective]] = {}
    events: dict[str, Decision] = {}
    sources: dict[str, Decision] = {}
    origins: set[str] = set()
    committed: set[str] = set()

    def register(d: Decision) -> None:
        key = d.key
        if target is not None:
            fact = target[1]
            if (key.event_id == fact.source.event_id or key.source_id == fact.source.source_id
                    or key.source_revision >= fact.revision):
                raise ValueError("current or conflicting historical decision")
        if events.setdefault(key.event_id, d) != d or sources.setdefault(key.source_id, d) != d:
            raise ValueError("current or conflicting historical decision")

    if target is not None:
        register(target[0].decision)
        origins.add(target[0].before.key.event_id)
    receipts: set[str] = set()
    grounds: dict[str, tuple[str, int]] = {}
    for item in outcomes:
        p, row = item.assessment, item.enacted
        if p.known_at >= cut:
            continue
        if row.trace.before.report.topic != topic:
            raise ValueError("different personal context or topic")
        ref = row.action.event.event_id
        if ref not in actions:
            # Adjacent A -> B -> C is valid only for one and the same frozen B.
            register(row.trace.decision)
            register(row.decision)
            start, end = row.trace.before.key.event_id, row.committed.event_id
            if start in origins or end in committed or row.delivery_id in receipts:
                raise ValueError("reused origin, branch or receipt")
            origins.add(start)
            committed.add(end)
            if row.delivery_id is not None:
                receipts.add(row.delivery_id)
            actions[ref] = row
            revisions[ref] = []
        if actions[ref] != row or grounds.setdefault(p.basis, (ref, p.version)) != (ref, p.version):
            raise ValueError("conflicting activity or reused grounds")
        revisions[ref].append(p)
    reserved = set(events) | set(sources) | receipts
    if target is not None:
        reserved.update((target[1].source.event_id, target[1].source.source_id))
    if set(actions) & reserved or set(grounds) & (reserved | set(actions)):
        raise ValueError("a consequence needs an independent basis")

    evidence = []
    for ref, enacted in actions.items():
        latest, value = past_value(enacted.action, revisions[ref], at=cut)
        if latest is not None and enacted.trace.side == side:
            evidence.append(Evidence(ref, enacted.action.event.at, latest.version, latest.basis, latest.known_at, value))

    return tuple(sorted(evidence, key=lambda e: (e.at, e.action_id)))


def _timeline(trace: Trace, fact: Fact, outcomes: Iterable[Outcome]) -> tuple[Moment, ...]:
    ordered = _evidence(trace.before.report.topic, trace.side, outcomes,
                        cut=fact.source.occurred_at, target=(trace, fact))
    positive = negative = 0.0
    timeline = []
    for at, simultaneous in groupby(ordered, key=lambda e: e.at):
        batch = tuple(simultaneous)
        plus = fsum(e.value for e in batch if e.value is not None and e.value > 0)
        minus = fsum(-e.value for e in batch if e.value is not None and e.value < 0)
        denominator = 1 + plus + minus
        positive = (positive + plus) / denominator
        negative = (negative + minus) / denominator
        timeline.append(Moment(at, batch, positive, negative))
    return tuple(timeline)


def decide(trace: Trace, rows: Iterable[Reading], fact: Fact, experience: Recovery, frame: Frame, *,
           outcomes: Iterable[Outcome], history: Iterable[Experience], feelings: frozenset[Feeling],
           first_version: int, present_gain: float) -> Result:
    """Reconstruct the gain strictly before the new event. No manual memory coefficient."""
    timeline = _timeline(trace, fact, outcomes)
    gain = (timeline[-1].estimate or 0.0) if timeline else 0.0
    pair = compare(trace, rows, fact, experience, frame, history=history, feelings=feelings,
                   first_version=first_version, present_gain=present_gain, memory_gain=gain)
    return Result(timeline, pair)
