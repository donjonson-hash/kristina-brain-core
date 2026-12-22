"""Read-only separation of reported experience from a recorded emotional reappraisal."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from .affect_shadow import _key, _utc
from .reappraisal import Mark, View
from .reappraisal import at_time as emotional_view

if TYPE_CHECKING:
    from .engine import BrainEngine

Axis = Literal["understanding", "acceptance", "wants_relief", "completion"]


@dataclass(frozen=True, slots=True)
class Signal:
    """An explicit answer about one incident, independent of its emotional versions."""

    scope: str
    observer: str
    recipient: str
    source_id: str
    source_revision: int
    event_id: str
    at: datetime
    known_at: datetime
    axis: Axis
    value: bool

    def __post_init__(self) -> None:
        for key in (self.scope, self.observer, self.recipient, self.source_id, self.event_id):
            _key(key)
        if self.observer == self.recipient or type(self.source_revision) is not int or self.source_revision < 1:
            raise ValueError("invalid signal binding")
        if type(self.value) is not bool or self.axis not in ("understanding", "acceptance", "wants_relief", "completion"):
            raise ValueError("need an explicit boolean answer on a known axis")
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if self.known_at < self.at:
            raise ValueError("answer known before it occurred")


@dataclass(frozen=True, slots=True)
class Recovery:
    """Each axis points to the first answer in its current run. Missing answers stay unknown."""

    view: View
    understanding: Signal | None
    acceptance: Signal | None
    wants_relief: Signal | None
    completion: Signal | None
    reappraised_at: datetime | None
    prior_burden: float | None
    source_revision: int | None = None

    @property
    def delta(self) -> float | None:
        if self.prior_burden is None or self.view.burden is None:
            return None
        return self.view.burden - self.prior_burden


def _answers(signals: Iterable[Signal], view: View, revision: int) -> dict[Axis, Signal]:
    source = view.source
    binding = (view.scope, source.observer_id, source.author_id, source.source_id, revision)
    seen: dict[tuple[str, Axis], Signal] = {}
    times: dict[str, datetime] = {}
    values: dict[tuple[Axis, datetime], bool] = {}
    for row in signals:
        if row.known_at >= view.at:
            continue
        if (row.scope, row.observer, row.recipient, row.source_id, row.source_revision) != binding:
            raise ValueError("answer belongs to a different incident")
        if row.at < source.occurred_at or row.event_id == source.event_id:
            raise ValueError("answer must be distinct from its source and cannot precede it")
        if times.setdefault(row.event_id, row.at) != row.at or seen.setdefault((row.event_id, row.axis), row) != row:
            raise ValueError("conflicting versions of one answer")
        if values.setdefault((row.axis, row.at), row.value) != row.value:
            raise ValueError("opposite answers at the same instant")

    answers: dict[Axis, Signal] = {}
    for item in sorted(seen.values(), key=lambda s: (s.at, s.event_id)):
        previous = answers.get(item.axis)
        if previous is not None and item.value == previous.value:
            continue
        answers[item.axis] = item
    return answers


async def at_time(engine: BrainEngine, *, scope: str, observer: str, recipient: str, source_id: str,
                  at: datetime, marks: Iterable[Mark], signals: Iterable[Signal]) -> Recovery | None:
    """Report one historical cut. Neither the answers nor the elapsed time change a rating.

    A signed difference requires two consecutive estimates of the same topic.
    The earlier estimate must already have been available when the new version
    was recorded. A withdrawal, gap or ambiguous ordering breaks comparison.
    """
    state = await engine.store.get_expectation_state(scope) or {}
    annotations = tuple(marks)
    view = await emotional_view(engine, scope=scope, observer=observer, recipient=recipient,
                                source_id=source_id, at=at, marks=annotations)
    if view is None:
        return None
    entry = await engine.memory_source(scope, source_id=source_id)
    if entry["source"] is None:
        raise ValueError("source disappeared during the join")
    answers = _answers(signals, view, entry["source"]["revision"])
    changed = None
    prior = None
    if view.version > 1 and view.status != "withdrawn":
        row = next((r for r in entry["interpretations"]
                    if r["zone"] == "emotional" and r["version"] == view.version), None)
        if row is None:
            raise ValueError("interpretation disappeared during the join")
        changed = _utc(datetime.fromisoformat(row["recorded_at"]))
        previous = await emotional_view(engine, scope=scope, observer=observer, recipient=recipient,
                                        source_id=source_id, at=changed, marks=annotations)
        if (previous is not None and previous.version == view.version - 1
                and previous.record is not None and view.record is not None
                and previous.record.topic == view.record.topic):
            prior = previous.burden
    current = await engine.store.get_expectation_state(scope) or {}
    if current.get("rev") != state.get("rev"):
        raise ValueError("memory changed during the join")
    return Recovery(view, answers.get("understanding"), answers.get("acceptance"), answers.get("wants_relief"),
                    answers.get("completion"), changed, prior, source_revision=entry["source"]["revision"])
