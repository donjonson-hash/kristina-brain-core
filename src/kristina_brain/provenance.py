"""Immutable, host-resolvable sources and append-only interpretations.

The host owns the words and transport receipts. Only opaque references cross
this boundary. An interpretation never writes a scene fact or schedules work.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .clock import ClockProvider
from .expectations import ExpectationConflict, _validate_ids
from .routing import route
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


class MemoryInterpretation(_Record):
    """One version of the observer's reading of a source in one zone."""

    source_id: OpaqueId
    source_revision: int = Field(ge=1)
    interpretation_id: OpaqueId
    zone: Zone
    meaning_id: OpaqueId | None  # Explicit null withdraws an interpretation, retaining its history.
    expected_version: int = Field(ge=0)
    basis_source_id: OpaqueId | None = None
    valence: float | None = Field(default=None, ge=-1, le=1, allow_inf_nan=False)

    @field_validator("valence", mode="before")
    @classmethod
    def _number(cls, value: object) -> object:
        if value is not None and type(value) not in (int, float):
            raise ValueError("valence requires a number")
        return value

    @model_validator(mode="after")
    def _active(self) -> Self:
        if self.valence is not None and (self.zone != "emotional" or self.meaning_id is None):
            raise ValueError("valence requires an active emotional interpretation")
        return self


def _check_valence(note: MemoryInterpretation, entry: Row, basis: Row | None, now: datetime) -> None:
    source = entry["source"]
    if source["channel"] != "observation" or source["kind"] not in ("observed", "confirmed", "reported"):
        raise ExpectationConflict("valence requires an observed, confirmed or reported incoming source")
    occurred = datetime.fromisoformat(source["occurred_at"])
    if occurred > now:
        raise ExpectationConflict("cannot appraise a future source")
    if basis is None:
        if note.expected_version:
            raise ExpectationConflict("a revised valence requires new evidence")
        return
    evidence = basis["source"]
    if (evidence["channel"] != "observation" or evidence["kind"] not in ("observed", "confirmed")
            or evidence["author_id"] != source["author_id"] or evidence["observer_id"] != source["observer_id"]
            or evidence["revision"] <= source["revision"]
            or not occurred < datetime.fromisoformat(evidence["occurred_at"]) <= now):
        raise ExpectationConflict("valence evidence requires a later observation from the same pair")
    if any(n.get("basis_source_id") == note.basis_source_id for n in entry["interpretations"]):
        raise ExpectationConflict("evidence already used for this source")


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
        self, scope_id: str, source: MemorySource, *, reflect: bool = False, revisit: bool = False,
    ) -> Row:
        source = MemorySource.model_validate(source)
        request = source.model_dump(mode="json")
        for _ in range(8):
            state = await self._state(scope_id)
            entry = await self.store.get_memory_entry(scope_id, source.source_id)
            if entry:
                if _same(entry["source"], request):
                    return {"applied": False, "source": entry["source"]}
                raise ExpectationConflict("source_id already identifies a different event")
            dialogue = await self.store.get_dialogue_state(scope_id) or {}
            revision = _anchor(state, dialogue, source)
            record = {**request, "schema_version": 1, "revision": revision}
            now = self.clock.now_utc()
            notes, cues = route(record, dialogue, now)
            options: Row = {"memory_notes": notes, "memory_cues": cues} if notes else {}
            extra: Row = {}
            if reflect and source.channel == "observation" and notes:
                from .reflection import register_claim

                signal = dialogue["_memory_signals"]["observation"].get("claim")
                if signal:
                    review, note = await register_claim(
                        self.store, scope_id, {"source": record, "interpretations": notes}, cues, signal, now,
                    )
                    extra["reflection"] = review
                    if revisit and review["reason"] == "indexed":
                        from .revisit import remember_key

                        state = remember_key(state, cues, now)
                    if note:
                        options["memory_review"] = note
                        state = {**state, "reflection_basis_revision": revision}
                else:
                    extra["reflection"] = {"status": "defer", "reason": "no_claim"}
            heads = {
                **state.get("source_heads", {}), "observer_id": source.observer_id,
                source.channel: {k: record[k] for k in ("source_id", "event_id", "kind", "revision")},
            }
            if await self.store.commit_expectation_state(
                scope_id, {**state, "source_heads": heads}, expected_rev=state.get("rev", 0),
                expected_dialogue_revision=dialogue["revision"], memory_write=record, **options,
            ):
                return {"applied": True, "source": record, **extra}
        raise ExpectationConflict("concurrent changes while recording the source")

    async def interpret(self, scope_id: str, note: MemoryInterpretation) -> Row:
        note = MemoryInterpretation.model_validate(note)
        # Omit an absent value on disk. A retry still has to match a stored zero.
        request = note.model_dump(mode="json", exclude={"valence"} if note.valence is None else set())
        for _ in range(8):
            state = await self._state(scope_id)
            entry = await self.store.get_memory_entry(scope_id, note.source_id)
            if not entry or entry["source"]["revision"] != note.source_revision:
                raise ExpectationConflict("missing or stale source in this relationship")
            history = entry["interpretations"]
            if note.interpretation_id.startswith("auto.reflect.") or (
                note.interpretation_id.startswith("auto.v1.") and any(n.get("router_version") for n in history)
            ):
                raise ExpectationConflict("automatic interpretation IDs are reserved")
            for previous in history:
                if previous["interpretation_id"] == note.interpretation_id:
                    if previous.get("valence") == note.valence and _same(previous, request):
                        return {"applied": False, "interpretation": previous}
                    raise ExpectationConflict("interpretation_id already used for this source")
            last = next((row for row in reversed(history) if row["zone"] == note.zone), None)
            if note.expected_version != (last["version"] if last else 0):
                raise ExpectationConflict("interpretation version changed")
            if note.meaning_id is None and (not last or last["meaning_id"] is None):
                raise ExpectationConflict("no active interpretation to withdraw")
            basis = None
            if note.basis_source_id:
                if note.basis_source_id == note.source_id:
                    raise ExpectationConflict("an interpretation cannot be its own evidence")
                basis = await self.store.get_memory_entry(scope_id, note.basis_source_id)
                if not basis:
                    raise ExpectationConflict("supporting source must exist in the same relationship")
            now = self.clock.now_utc().astimezone(UTC)
            if note.valence is not None:
                _check_valence(note, entry, basis, now)
            if note.zone == "emotional" and last and datetime.fromisoformat(last["recorded_at"]) > now:
                raise ExpectationConflict("cannot revise a future interpretation")
            record = {
                **request, "version": note.expected_version + 1, "sequence": len(history) + 1,
                "recorded_at": now.isoformat(),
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
