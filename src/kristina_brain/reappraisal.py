"""Read-only, as-of emotional views of an immutable memory source.

Numerical annotations live with the observer. The journal owns the version,
its supporting evidence and its withdrawal. Neither reading a view nor making
a reminder writes a new fact, modifies a past decision or triggers a heartbeat.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

from .affect_shadow import Assessment, Episode, _key, _unit, _utc
from .provenance import MemoryInterpretation, MemorySource
from .relationship_history import Sample
from .relationship_impact import Reading
from .relationship_response import Record

if TYPE_CHECKING:
    from .engine import BrainEngine


@dataclass(frozen=True, slots=True)
class Mark:
    """A direct reading or a signed change keyed by the exact journal request."""

    scope: str
    note: MemoryInterpretation
    known_at: datetime
    reading: Reading
    topic: str
    effect: float | None = None

    def __post_init__(self) -> None:
        _key(self.scope)
        _key(self.topic)
        object.__setattr__(self, "known_at", _utc(self.known_at))
        object.__setattr__(self, "note", MemoryInterpretation.model_validate(self.note))
        if self.note.zone != "emotional" or self.note.meaning_id is None or not isinstance(self.reading, Reading):
            raise ValueError("expected a rating of an active emotional interpretation")
        if self.effect is not None:
            if type(self.effect) not in (float, int) or not -1 <= self.effect <= 1:
                raise ValueError("expected a signed effect in [-1, 1]")
            if self.reading.burden is not None or not self.note.basis_source_id or self.note.expected_version == 0:
                raise ValueError("a relative change needs a prior version, evidence and no absolute burden")


@dataclass(frozen=True, slots=True)
class View:
    """Exactly one interpretation visible just before a decision."""

    source: MemorySource
    scope: str
    at: datetime
    version: int
    status: Literal["active", "withdrawn", "unrated"]
    basis: MemorySource | None = None
    record: Record | None = None
    burden: float | None = None

    def reminder(self, *, event_id: str, at: datetime, strength: float) -> Episode:
        """Explicit worry cue for this probe only. A read alone produces no impulse."""
        if _utc(at) != self.at or event_id == self.source.event_id or (self.basis and event_id == self.basis.event_id):
            raise ValueError("need a distinct cue at the query time")
        _unit(strength)
        parts: tuple[Assessment, ...] = ()
        if self.status == "active" and self.burden and strength:
            parts = (Assessment("concern", strength * self.burden / 10, self.source.observer_id,
                                cause=self.source.source_id, focus=self.source.author_id),)
        return Episode(self.scope, event_id, at, parts)


def _observation(row: dict[str, Any], source_id: str, observer: str, recipient: str) -> MemorySource:
    source = MemorySource.model_validate({key: row[key] for key in MemorySource.model_fields})
    if (source.source_id, source.observer_id, source.author_id, source.channel) != (
        source_id, observer, recipient, "observation"
    ) or source.kind not in ("observed", "confirmed", "synthetic"):
        raise ValueError("expected an observation in the same relationship")
    return source


async def at_time(engine: BrainEngine, *, scope: str, observer: str, recipient: str, source_id: str,
                  at: datetime, marks: Iterable[Mark]) -> View | None:
    """Join the last available journal version to its own numerical annotation.

    Supply the full annotation history for one source. An unannotated newer
    version obscures older scores. All comparisons are strictly before the cut.
    """
    for key in (scope, observer, recipient, source_id):
        _key(key)
    at = _utc(at)
    state = await engine.store.get_expectation_state(scope) or {}
    entry = await engine.memory_source(scope, source_id=source_id)
    raw = entry["source"]
    if raw is None:
        return None
    source = _observation(raw, source_id, observer, recipient)
    if source.occurred_at >= at:
        return None

    # No version (or supporting observation) that was still unknown at the cut
    # can participate, including changes recorded at the decision instant.
    annotations: dict[str, Mark] = {}
    for mark in marks:
        if mark.known_at >= at:
            continue
        note = mark.note
        if (mark.scope, note.source_id, note.source_revision) != (scope, source_id, raw["revision"]):
            raise ValueError("annotation belongs to another source")
        if annotations.setdefault(note.interpretation_id, mark) != mark:
            raise ValueError("conflicting annotations for one version")

    last_time = source.occurred_at
    used = {source_id}
    version = 0
    view = None
    for row in entry["interpretations"]:
        if row["zone"] != "emotional":
            continue
        recorded = _utc(datetime.fromisoformat(row["recorded_at"]))
        if recorded >= at:
            continue
        if (recorded < last_time or row["source_id"] != source_id or row["source_revision"] != raw["revision"]
                or row["expected_version"] != version or row["version"] != version + 1):
            raise ValueError("inconsistent emotional history")
        last_time, version = recorded, version + 1
        if row["meaning_id"] is None:
            view = View(source, scope, at, version, "withdrawn")
            continue
        selected = annotations.get(row["interpretation_id"])
        if selected is None:
            view = View(source, scope, at, version, "unrated")
            continue
        if any(row[k] != v for k, v in selected.note.model_dump(mode="json").items()):
            raise ValueError("annotation and journal disagree")

        basis = None
        basis_id = selected.note.basis_source_id
        if basis_id is not None:
            if basis_id in used:
                raise ValueError("cannot count the same supporting observation twice")
            used.add(basis_id)
            other = await engine.memory_source(scope, source_id=basis_id)
            if not other["source"]:
                raise ValueError("missing supporting observation")
            other_raw = other["source"]
            basis = _observation(other_raw, basis_id, observer, recipient)
            if (other_raw["revision"] <= raw["revision"] or basis.event_id == source.event_id
                    or not source.occurred_at < basis.occurred_at <= last_time
                    or (basis.kind == "synthetic") != (source.kind == "synthetic")):
                raise ValueError("need later compatible evidence known by the time of the interpretation")
        elif version > 1:
            raise ValueError("reappraisal needs a supporting observation")

        # A signed update moves a fraction of the remaining distance to 0 or
        # 10. A gap or withdrawal breaks the chain until a direct new reading.
        known = max(last_time, selected.known_at)
        burden: float | None = selected.reading.burden
        if selected.effect is not None:
            if view is None or view.burden is None or view.record is None:
                view = View(source, scope, at, version, "unrated", basis)
                continue
            if view.record.topic != selected.topic:
                raise ValueError("relative change cannot cross topics")
            known = max(known, view.record.recorded_at)
            impact = selected.effect
            room = view.burden if impact < 0 else 10 - view.burden
            burden = view.burden + impact * room

        # Preserve original age and identity. A note is not another encounter.
        original = Episode(scope, source.event_id, source.occurred_at, ())
        sample = Sample(original, recipient, selected.reading.ratings)
        record = Record(observer, sample, known, selected.topic)
        view = View(source, scope, at, version, "active", basis, record, burden)

    current = await engine.store.get_expectation_state(scope) or {}
    if current.get("rev") != state.get("rev"):
        raise ValueError("memory changed during the join")
    return view
