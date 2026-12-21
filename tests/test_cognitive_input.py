"""Typed inputs for the offline Chris/Alex probe. No language model or transport."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemoryInterpretation, MemorySource
from kristina_brain.cognitive_input import interpret, load_fact
from kristina_brain.expectations import ExpectationConflict


@pytest.fixture
async def engine():
    core = BrainEngine(AsyncSQLiteStateStore(":memory:"), clock=FixedClock(datetime(2000, 1, 1, tzinfo=UTC)))
    await core.start()
    try:
        yield core
    finally:
        await core.shutdown()


async def observe(engine, key, *, author="alex", kind="synthetic", offset=0):
    at = engine.clock.advance(minutes=1) + timedelta(minutes=offset)
    event = f"event-{key}"
    await engine.ingest_message(scope_id="scene", event_id=event, user_input="До встречи")
    source = MemorySource(source_id=key, observer_id="chris", author_id=author, channel="observation",
                          event_id=event, occurred_at=at, kind=kind)
    await engine.record_memory_source("scene", source=source)


def reading(fact, **updates):
    return MemoryInterpretation(**{
        "source_id": fact.source.source_id, "source_revision": fact.revision,
        "interpretation_id": "model.probe.initial", "zone": "semantic",
        "meaning_id": "request-contact", "expected_version": 0, **updates,
    })


async def test_reinterpretation_preserves_event_and_never_creates_a_commitment(engine):
    await observe(engine, "bye")
    fact = await load_fact(engine, scope="scene", source_id="bye")
    first = reading(fact)
    assert await interpret(engine, fact=fact, note=first) == 1
    await observe(engine, "clarification")
    second = reading(fact, expected_version=1, interpretation_id="model.probe.revised",
                     meaning_id="farewell", basis_source_id="clarification")
    assert await interpret(engine, fact=fact, note=second) == 2
    assert await interpret(engine, fact=fact, note=first) == 1
    with pytest.raises(ExpectationConflict):
        await interpret(engine, fact=fact, note=reading(fact, interpretation_id="model.probe.stale"))

    assert await load_fact(engine, scope="scene", source_id="bye") == fact
    entry = await engine.memory_source("scene", source_id="bye")
    notes = [row for row in entry["interpretations"] if row["zone"] == "semantic"]
    assert [(r["version"], r["meaning_id"], r["basis_source_id"]) for r in notes] == [
        (1, "request-contact", None), (2, "farewell", "clarification"),
    ]
    assert entry["intentions"] == []


async def test_no_rewrite_by_unsupported_or_unrelated_evidence(engine):
    await observe(engine, "bye")
    fact = await load_fact(engine, scope="scene", source_id="bye")
    await interpret(engine, fact=fact, note=reading(fact))
    await observe(engine, "other", author="stranger")
    await observe(engine, "guess", kind="hypothesis")
    await observe(engine, "live", kind="observed")
    await observe(engine, "later", offset=10)
    before = await engine.memory_source("scene", source_id="bye")
    for key in (None, "bye", "absent", "model.probe.initial", "other", "guess", "live", "later"):
        unsupported = reading(fact, expected_version=1, interpretation_id="model.probe.edit", basis_source_id=key)
        with pytest.raises(ValueError):
            await interpret(engine, fact=fact, note=unsupported)
    assert await engine.memory_source("scene", source_id="bye") == before


async def test_reading_cannot_claim_another_source_or_modify_emotional_state(engine):
    await observe(engine, "bye")
    fact = await load_fact(engine, scope="scene", source_id="bye")
    wrong_person = replace(fact, source=fact.source.model_copy(update={"author_id": "other"}))
    before = await engine.memory_source("scene", source_id="bye")
    for changes in ({"zone": "emotional"}, {"interpretation_id": "core"}, {"source_id": "other"},
                    {"source_revision": fact.revision + 1}):
        with pytest.raises(ValueError):
            await interpret(engine, fact=fact, note=reading(fact, **changes))
    with pytest.raises(ValueError):
        await interpret(engine, fact=wrong_person, note=reading(fact))
    assert await engine.memory_source("scene", source_id="bye") == before
