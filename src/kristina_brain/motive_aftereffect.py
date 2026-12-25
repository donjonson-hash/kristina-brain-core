"""Private, read-only follow-up of a motive not selected for the current turn."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from itertools import groupby
from typing import Literal

from .affect_shadow import _utc
from .ambivalence import Report
from .cognitive_autonomy import Binding, Decision

VERSION = "motive-aftereffect-1"
Side = Literal["contact", "distance"]
Origin = Literal["no_decision", "unmeasured", "absent", "recorded"]
Status = Literal["unknown", "observed_again", "zero", "returned"]


@dataclass(frozen=True, slots=True)
class Reading:
    """Host attribution to a particular decision. known_at dates the report, not the join."""

    key: Binding
    report: Report = field(repr=False)
    known_at: datetime
    synthetic: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", Binding.model_validate(self.key))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if type(self.report) is not Report or type(self.synthetic) is not bool:
            raise ValueError("expected a typed report and explicit provenance")
        if self.known_at < self.report.episode.at:
            raise ValueError("report predates its event")
        topic = self.report.topic
        if (topic.scope, topic.observer, topic.recipient) != (self.key.scope, self.key.speaker, self.key.recipient):
            raise ValueError("report belongs to another relationship")

    def level(self, side: Side) -> float | None:
        pair = self.report.contact_distance
        return pair.first if side == "contact" else pair.second


@dataclass(frozen=True, slots=True)
class Trace:
    """Only the speak-now / pause-now axis is supported. Preserve both original levels."""

    decision: Decision = field(repr=False)
    before: Reading = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.decision) is not Decision or type(self.before) is not Reading:
            raise ValueError("expected a frozen core decision and pre-choice evidence")
        view = self.decision.experience.view
        event = self.before.report.episode
        if (self.before.key != self.decision.key or self.before.synthetic != (view.source.kind == "synthetic")
                or event.event_id != view.source.event_id or event.at != view.source.occurred_at
                or self.before.known_at >= view.at):
            raise ValueError("need the exact source and a reading known before this decision")
        if view.status != "active" or view.record is None or view.record.topic != self.before.report.topic.name:
            raise ValueError("need an active matching topic")

    @property
    def side(self) -> Side | None:
        choice = self.decision.intent.choice
        if choice is None:
            return None
        return "distance" if choice == "speak" else "contact"

    @property
    def initial(self) -> float | None:
        return self.before.level(self.side) if self.side is not None else None

    @property
    def origin(self) -> Origin:
        if self.side is None:
            return "no_decision"
        if self.initial is None:
            return "unmeasured"
        return "recorded" if self.initial > 0 else "absent"


@dataclass(frozen=True, slots=True)
class Point:
    reading: Reading = field(repr=False)
    value: float | None
    status: Status
    change_from_origin: float | None


@dataclass(frozen=True, slots=True)
class Review:
    trace: Trace = field(repr=False)
    at: datetime
    timeline: tuple[Point, ...] = field(repr=False)

    @property
    def last_measured(self) -> Point | None:
        return next((p for p in reversed(self.timeline) if p.value is not None), None)

    @property
    def current(self) -> Point | None:
        last = self.last_measured
        return last if last is not None and last.reading.report.episode.at == self.at else None


def review(trace: Trace, rows: Iterable[Reading], *, at: datetime) -> Review:
    """Inclusive audit cut. No decay, interpolation, automatic disclosure or actuation."""
    at = _utc(at)
    chosen_at = trace.decision.experience.view.at
    if at < chosen_at:
        raise ValueError("review precedes decision")
    side, initial = trace.side, trace.initial
    seen: dict[str, Reading] = {}
    for row in rows:
        if type(row) is not Reading:
            raise ValueError("expected a linked reading")
        if row.known_at > at:
            continue
        event = row.report.episode
        if (row.key != trace.before.key or row.synthetic != trace.before.synthetic
                or row.report.topic != trace.before.report.topic
                or event.at <= chosen_at or event.event_id == row.key.event_id):
            raise ValueError("expected a distinct later event linked to this decision")
        if seen.setdefault(event.event_id, row) != row:
            raise ValueError("conflicting readings of one event")
    if side is None or initial is None or initial == 0:
        # A later positive reading cannot supply a missing earlier motive.
        return Review(trace, at, ())

    points: list[Point] = []
    previous = initial
    ordered = sorted(seen.values(), key=lambda r: (r.report.episode.at, r.report.episode.event_id))
    for _, batch in groupby(ordered, key=lambda r: r.report.episode.at):
        measured = None
        for row in batch:
            value = row.level(side)
            if value is None:
                points.append(Point(row, None, "unknown", None))
                continue
            if measured is not None and value != measured:
                raise ValueError("incompatible simultaneous levels")
            measured = value
            status: Status = "zero" if value == 0 else "returned" if previous == 0 else "observed_again"
            points.append(Point(row, value, status, value - initial))
        if measured is not None:
            previous = measured
    return Review(trace, at, tuple(points))
