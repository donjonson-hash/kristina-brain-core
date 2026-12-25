"""Paired, offline test of an explicitly remeasured motive on a later neutral farewell."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace

from .affect_contour import Frame
from .affect_shadow import _unit
from .ambivalence import Pair
from .cognitive_autonomy import Feeling
from .cognitive_input import Fact
from .farewell_choice import Experience, Formation, _choose, form
from .motive_aftereffect import Reading, Trace, review
from .recovery import Recovery

VERSION = "motive-choice-1"


@dataclass(frozen=True, slots=True)
class Contrast:
    trace: Trace = field(repr=False)
    fresh: Reading | None = field(repr=False)
    baseline: Formation = field(repr=False)
    present: Formation = field(repr=False)
    linked: Formation = field(repr=False)
    present_gain: float
    memory_gain: float
    reinforcement: float

    @property
    def changed(self) -> bool:
        """A change of speak / pause / undecided, independently of wording."""
        return self.present.decision.intent.choice != self.linked.decision.intent.choice


def _adjust(base: Formation, *, version: int, contact: float, distance: float) -> Formation:
    # Do not change "talk" globally: it also feeds a promise to write first.
    gains = {"farewell": contact, "pause": distance}
    scores = tuple(
        replace(score, impulse=score.impulse + (1 - score.impulse) * gains[score.aim])
        if score.aim in gains else score for score in base.scores
    )
    d = base.decision
    return _choose(d.fact, d.experience, version, d.intent.feelings, scores, base.evidence_ids)


def compare(trace: Trace, rows: Iterable[Reading], fact: Fact, experience: Recovery, frame: Frame, *,
            history: Iterable[Experience], feelings: frozenset[Feeling], first_version: int,
            present_gain: float, memory_gain: float) -> Contrast:
    """Three private versions of one decision. The paired comparison is present vs linked."""
    _unit(present_gain)
    _unit(memory_gain)
    old, topic = trace.before.key, trace.before.report.topic
    event, source, view = frame.step.episode, fact.source, experience.view
    if (source.kind != "synthetic" or not trace.before.synthetic
            or (fact.scope, source.observer_id, source.author_id) != (old.scope, old.speaker, old.recipient)
            or source.source_id == old.source_id or source.event_id == old.event_id
            or fact.revision <= old.source_revision or event.at <= trace.decision.experience.view.at):
        raise ValueError("need a later synthetic observation in the same relationship")
    if (event.parts or frame.step.choice is not None or view.status != "active" or view.record is None
            or view.record.topic != topic.name or view.record.sample.episode != event
            or view.record.observer != old.speaker or view.record.sample.recipient != old.recipient
            or view.record.recorded_at >= view.at):
        raise ValueError("need a neutral event and matching active topic before choice")

    # Validate the whole visible ledger, including simultaneous conflicts and the original key.
    # A same-time observation on a different event cannot substitute for this event.
    ledger = tuple(rows)
    audit = review(trace, ledger, at=event.at)
    fresh = None
    for row in ledger:
        if row.known_at <= event.at and row.report.episode.event_id == event.event_id:
            if row.report.episode != event:
                raise ValueError("current event reused with different evidence")
            fresh = row
    levels = fresh.report.contact_distance if fresh is not None else Pair()
    baseline = form(fact, experience, frame, version=first_version, history=history, feelings=feelings)
    present = _adjust(baseline, version=first_version + 1,
                      contact=present_gain * (levels.first or 0.0),
                      distance=present_gain * (levels.second or 0.0))

    # Current evidence can stand alone. Only a verified positive origin allows an extra term.
    reinforcement = 0.0
    if fresh is not None and trace.initial is not None:
        for point in audit.timeline:
            if point.reading == fresh and point.value is not None:
                reinforcement = memory_gain * trace.initial * point.value
                break
    linked = _adjust(present, version=first_version + 2,
                     contact=reinforcement if trace.side == "contact" else 0.0,
                     distance=reinforcement if trace.side == "distance" else 0.0)
    return Contrast(trace, fresh, baseline, present, linked, present_gain, memory_gain, reinforcement)
