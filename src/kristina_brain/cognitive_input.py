"""Separate a registered incoming turn from a model's reading in an isolated journal.

The fact is that this turn occurred, not that every assertion in it is true.
The host retains the words. No model output is registered as a source here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .affect_shadow import _key
from .provenance import MemoryInterpretation, MemorySource

if TYPE_CHECKING:
    from .engine import BrainEngine


@dataclass(frozen=True, slots=True)
class Fact:
    """The observation and its dialogue revision. Synthetic fixtures retain their kind."""

    scope: str
    source: MemorySource
    revision: int

    def __post_init__(self) -> None:
        _key(self.scope)
        source = MemorySource.model_validate(self.source)
        object.__setattr__(self, "source", source)
        if source.channel != "observation" or source.kind not in ("observed", "confirmed", "synthetic"):
            raise ValueError("expected an incoming observation")
        if type(self.revision) is not int or self.revision < 1:
            raise ValueError("invalid source revision")


async def load_fact(engine: BrainEngine, *, scope: str, source_id: str) -> Fact:
    """Read just the source, never substituting an interpretation for the turn."""
    entry = await engine.memory_source(scope, source_id=source_id)
    row = entry["source"]
    if row is None or row["source_id"] != source_id:
        raise ValueError("missing observation")
    source = MemorySource.model_validate({k: row[k] for k in MemorySource.model_fields})
    if source.occurred_at > engine.clock.now_utc():
        raise ValueError("future observation")
    return Fact(scope, source, row["revision"])


async def interpret(engine: BrainEngine, *, fact: Fact, note: MemoryInterpretation) -> int:
    """Append a semantic reading only. Return this request's version, even on replay.

    The trusted host labels the producer in model.<producer>.<reading>. The journal
    enforces version ordering and idempotency. A new reading after version one
    needs a distinct later observation, never the model's prior reading.
    """
    note = MemoryInterpretation.model_validate(note)
    parts = note.interpretation_id.split(".", 2)
    if note.zone != "semantic" or len(parts) != 3 or parts[0] != "model" or not all(parts):
        raise ValueError("expected a model-labelled semantic interpretation")
    source = fact.source
    if (note.source_id, note.source_revision) != (source.source_id, fact.revision):
        raise ValueError("interpretation belongs to another observation")
    if await load_fact(engine, scope=fact.scope, source_id=source.source_id) != fact:
        raise ValueError("source does not match the journal")
    if note.expected_version and not note.basis_source_id:
        raise ValueError("reconsideration requires a basis")
    if note.basis_source_id:
        basis = await load_fact(engine, scope=fact.scope, source_id=note.basis_source_id)
        other = basis.source
        if (basis.revision <= fact.revision or other.occurred_at <= source.occurred_at
                or other.event_id == source.event_id or other.observer_id != source.observer_id
                or other.author_id != source.author_id or (other.kind == "synthetic") != (source.kind == "synthetic")):
            raise ValueError("expected later evidence in the same relationship and context")
    saved = await engine.interpret_memory(fact.scope, interpretation=note)
    return int(saved["interpretation"]["version"])
