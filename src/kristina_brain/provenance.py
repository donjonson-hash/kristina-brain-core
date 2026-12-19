"""Immutable, host-resolvable sources and append-only interpretations.

The host owns the words and transport receipts. Only opaque references cross
this boundary. An interpretation never writes a scene fact or schedules work.
"""
from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .authoring import append_reading
from .clock import ClockProvider
from .convictions import attach as attach_conviction
from .expectations import ExpectationConflict, _validate_ids
from .reading_change import attach as attach_reading_change
from .routing import route, work_cue
from .state_store import StateStore

Row = dict[str, Any]
OpaqueId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}$")]
ObservationKind = Literal[
    "observed", "confirmed", "reported", "dream", "fiction", "hypothesis", "uncertain", "synthetic",
]
Zone = Literal[
    "working", "episodic", "semantic", "autobiographical", "emotional",
    "associative", "prospective", "procedural", "creative",
]


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, revalidate_instances="always")


class MemorySource(_Record):
    """The source_id resolves to one immutable entry in this relationship's host journal."""

    source_id: OpaqueId
    observer_id: OpaqueId
    author_id: OpaqueId
    channel: Literal["observation", "reply"]
    event_id: OpaqueId
    kind: ObservationKind | Literal["statement"]
    occurred_at: datetime
    delivery_id: OpaqueId | None = None

    @field_validator("occurred_at", mode="before")
    @classmethod
    def _time(cls, value: object) -> datetime:
        if isinstance(value, str):
            value = datetime.fromisoformat(value)
        if not isinstance(value, datetime) or value.utcoffset() is None:
            raise ValueError("occurred_at requires an explicit time zone")
        try:
            return value.astimezone(UTC)
        except OverflowError as exc:
            raise ValueError("occurred_at is outside the UTC range") from exc

    @model_validator(mode="after")
    def _origin(self) -> Self:
        if self.channel == "reply":
            if self.author_id != self.observer_id or not self.delivery_id:
                raise ValueError("own replies require the observer as author and a delivery receipt")
            if self.kind in {"observed", "confirmed", "reported", "synthetic"}:
                raise ValueError("a reply cannot originate an incoming observation")
        elif self.author_id == self.observer_id or self.delivery_id is not None or self.kind == "statement":
            raise ValueError("observations require an external author and no reply receipt")
        return self


class RevisionRef(_Record):
    """Identify a delivered source at a specific dialogue revision, even across resets."""

    source_id: OpaqueId
    revision: int = Field(ge=1)
    scope_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @classmethod
    def in_scope(cls, scope_id: str, *, source_id: str, revision: int) -> RevisionRef:
        """Disambiguate coincident local identifiers. The host still authenticates scope_id."""
        return cls(source_id=source_id, revision=revision, scope_hash=hashlib.sha256(scope_id.encode()).hexdigest())


class WorkRevision(_Record):
    """An explicit authoring event. Null means the host witnessed the original."""

    work_id: OpaqueId
    previous: RevisionRef | None  # Required. Missing metadata never creates a first version.

    async def check_parent(
        self, store: StateStore, scope_id: str, source: MemorySource, revision: int,
    ) -> None:
        if source.channel != "reply" or source.kind != "statement":
            raise ExpectationConflict("only a delivered author's statement can record a work revision")
        heads = await store.find_memory_entries(scope_id, [work_cue(self.work_id)], limit=1)
        if not heads and self.previous is None:
            return
        if not heads or self.previous is None:
            raise ExpectationConflict("work has no matching predecessor in this relationship")
        head = heads[0]["source"]
        if (
            self.previous != RevisionRef.in_scope(scope_id, source_id=head["source_id"], revision=head["revision"])
            or head.get("work_revision", {}).get("work_id") != self.work_id
            or head["channel"] != "reply" or head["kind"] != "statement" or not head.get("delivery_id")
            or head["observer_id"] != source.observer_id or head["author_id"] != source.author_id
            or self.previous.revision >= revision or datetime.fromisoformat(head["occurred_at"]) > source.occurred_at
        ):
            raise ExpectationConflict("expected the current version of this work by the same author")


class MemoryInterpretation(_Record):
    """One version of the observer's reading of a source in one zone."""

    source_id: OpaqueId
    source_revision: int = Field(ge=1)
    interpretation_id: OpaqueId
    zone: Zone
    meaning_id: OpaqueId | None  # Explicit null withdraws an interpretation, retaining its history.
    expected_version: int = Field(ge=0)
    basis_source_id: OpaqueId | None = None


def projection(state: Row, channel: str, event_id: str, revision: int, kind: str) -> Row:
    """Link a structured projection to its exact turn. Unannotated legacy turns stay unchanged."""
    head = state.get("source_heads", {}).get(channel)
    if not head or head["event_id"] != event_id:
        return {}
    if head["revision"] != revision or head["kind"] != kind:
        raise ExpectationConflict("projection conflicts with the source revision or origin")
    return {"source_id": head["source_id"]}


def _anchor(state: Row, dialogue: Row, source: MemorySource) -> int:
    heads = state.get("source_heads", {})
    if heads and heads["observer_id"] != source.observer_id:
        raise ExpectationConflict("this relationship belongs to a different observer")
    if source.channel == "observation":
        latest, revision = dialogue.get("last_user_event_id"), dialogue.get("last_user_revision")
        projected = (
            state.get("scene", {}).get("event_id") == source.event_id
            or state.get("untyped_revision") == revision
        )
    else:
        latest, revision = dialogue.get("last_reply_id"), dialogue.get("revision")
        plans = state.get("prospects", {})
        images = state.get("episodes", {})
        projected = any(
            item["reply_id"] == source.event_id
            for key in ("pending", "history") for item in plans.get(key, [])
        ) or any(
            item["channel"] == "reply" and item["event_id"] == source.event_id
            for key in ("recent", "archive") for item in images.get(key, [])
        )
    if latest != source.event_id or not isinstance(revision, int) or revision <= state.get("scene_cleared_at", 0):
        raise ExpectationConflict("source requires the latest turn on its channel after reset")
    if projected:
        raise ExpectationConflict("record a source before projecting the turn")
    return revision


def _same(saved: Row, request: Row) -> bool:
    return all(saved[key] == value for key, value in request.items())


class MemoryJournal:
    """The live state retains just the two channel heads. The store indexes historical sources."""

    def __init__(self, store: StateStore, clock: ClockProvider) -> None:
        self.store = store
        self.clock = clock

    async def _state(self, scope_id: str) -> Row:
        if not isinstance(scope_id, str) or not scope_id.strip():
            raise ValueError("scope_id must be non-empty")
        return await self.store.get_expectation_state(scope_id) or {}

    async def record(
        self, scope_id: str, source: MemorySource, *, work_revision: WorkRevision | None = None,
    ) -> Row:
        source = MemorySource.model_validate(source)
        request = source.model_dump(mode="json")
        if work_revision is not None:
            work_revision = WorkRevision.model_validate(work_revision)
        link = work_revision.model_dump(mode="json") if work_revision else None
        for _ in range(8):
            state = await self._state(scope_id)
            entry = await self.store.get_memory_entry(scope_id, source.source_id)
            if entry:
                if _same(entry["source"], request) and entry["source"].get("work_revision") == link:
                    return {"applied": False, "source": entry["source"]}
                raise ExpectationConflict("source_id already identifies a different event")
            dialogue = await self.store.get_dialogue_state(scope_id) or {}
            try:
                revision = _anchor(state, dialogue, source)
                if work_revision is not None:
                    # Re-read the head inside every CAS attempt. Do not rebase a losing edit.
                    await work_revision.check_parent(self.store, scope_id, source, revision)
            except ExpectationConflict:
                # A concurrent retry may have committed and advanced the conversation.
                if (await self._state(scope_id)).get("rev") != state.get("rev"):
                    continue
                raise
            record = {**request, "schema_version": 1, "revision": revision}
            if link is not None:
                record["work_revision"] = link
            now = self.clock.now_utc()
            notes, cues = route(record, dialogue, now)
            # route() returns notes only for signals from this exact channel and dialogue revision.
            if notes and source.kind == "statement" and work_revision is None:
                signals = dialogue.get("_memory_signals", {}).get("reply", {})
                hints = signals.get("authorship")
                if hints:
                    await append_reading(self.store, scope_id, record, hints, notes, cues, now)
                if signals.get("reading_change"):
                    await attach_reading_change(self.store, scope_id, record, signals["reading_change"], cues, notes, now)
                if signals.get("conviction"):
                    await attach_conviction(self.store, scope_id, record, signals["conviction"], cues, notes, now)
            if work_revision is not None and not notes:
                raise ExpectationConflict("work revisions require a routed turn")
            options: Row = {"memory_notes": notes, "memory_cues": cues} if notes else {}
            heads = {
                **state.get("source_heads", {}), "observer_id": source.observer_id,
                source.channel: {k: record[k] for k in ("source_id", "event_id", "kind", "revision")},
            }
            if await self.store.commit_expectation_state(
                scope_id, {**state, "source_heads": heads}, expected_rev=state.get("rev", 0),
                expected_dialogue_revision=dialogue["revision"], memory_write=record, **options,
            ):
                return {"applied": True, "source": record}
        raise ExpectationConflict("concurrent changes while recording the source")

    async def interpret(self, scope_id: str, note: MemoryInterpretation) -> Row:
        note = MemoryInterpretation.model_validate(note)
        request = note.model_dump(mode="json")
        for _ in range(8):
            state = await self._state(scope_id)
            entry = await self.store.get_memory_entry(scope_id, note.source_id)
            if not entry or entry["source"]["revision"] != note.source_revision:
                raise ExpectationConflict("missing or stale source in this relationship")
            history = entry["interpretations"]
            if note.interpretation_id.startswith("auto.v1.") and any(n.get("router_version") for n in history):
                raise ExpectationConflict("automatic interpretation IDs are reserved")
            for previous in history:
                if previous["interpretation_id"] == note.interpretation_id:
                    if _same(previous, request):
                        return {"applied": False, "interpretation": previous}
                    raise ExpectationConflict("interpretation_id already used for this source")
            last = next((row for row in reversed(history) if row["zone"] == note.zone), None)
            if note.expected_version != (last["version"] if last else 0):
                raise ExpectationConflict("interpretation version changed")
            if note.meaning_id is None and (not last or last["meaning_id"] is None):
                raise ExpectationConflict("no active interpretation to withdraw")
            if note.basis_source_id and not await self.store.get_memory_entry(scope_id, note.basis_source_id):
                raise ExpectationConflict("supporting source must exist in the same relationship")
            record = {
                **request, "version": note.expected_version + 1, "sequence": len(history) + 1,
                "recorded_at": self.clock.now_utc().astimezone(UTC).isoformat(),
            }
            if await self.store.commit_expectation_state(
                scope_id, state, expected_rev=state.get("rev", 0), memory_write=record,
            ):
                return {"applied": True, "interpretation": record}
        raise ExpectationConflict("concurrent changes while recording the interpretation")

    async def lookup(self, scope_id: str, source_id: str) -> Row:
        _validate_ids(source_id=source_id)
        # A source, its views and any retained plans must come from the same memory revision.
        for _ in range(8):
            state = await self._state(scope_id)
            entry = await self.store.get_memory_entry(scope_id, source_id)
            if not entry:
                return {"source": None, "interpretations": [], "intentions": []}
            if state.get("rev") != (await self._state(scope_id)).get("rev"):
                continue
            plans = state.get("prospects", {})
            intentions = [
                {**item, "status": item.get("outcome", "pending")}
                for key in ("pending", "history") for item in plans.get(key, [])
                if item.get("source_id") == source_id
            ]
            return {**entry, "intentions": intentions}
        raise ExpectationConflict("concurrent changes during source lookup")
