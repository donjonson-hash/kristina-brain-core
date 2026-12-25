"""Versioned appraisals keep their evidence and never replace the source."""
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

import pytest

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemoryInterpretation, MemorySource
from kristina_brain.expectations import ExpectationConflict

NOW = datetime(2026, 1, 3, tzinfo=UTC)
SCOPE = "reader"


@asynccontextmanager
async def session(path):
    brain = BrainEngine(AsyncSQLiteStateStore(path), clock=FixedClock(NOW))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def register(brain, name, *, kind="observed", author="peer", scope=SCOPE, hours=0):
    await brain.ingest_message(scope_id=scope, event_id=name, user_input="Private observation")
    saved = await brain.record_memory_source(scope, source=MemorySource(
        observer_id="self", author_id=author, channel="observation", event_id=name, source_id=name,
        kind=kind, occurred_at=NOW + timedelta(hours=hours),
    ))
    return saved["source"]


def note(name, version=0, **changes):
    return MemoryInterpretation.model_validate({
        "source_id": "original", "source_revision": 1, "zone": "emotional", "interpretation_id": name,
        "expected_version": version, "meaning_id": "assessment", **changes,
    })


def test_valence_is_finite_and_requires_an_active_emotional_reading():
    for value in (True, False, "0.5", float("nan"), float("inf"), 1.01, -1.01):
        with pytest.raises(ValueError):
            note("invalid", valence=value)
    for changes in ({"meaning_id": None}, {"zone": "semantic"}):
        with pytest.raises(ValueError):
            note("invalid", valence=0, **changes)


async def test_old_shape_and_retries_survive_revision_withdrawal_and_restart(tmp_path):
    path = tmp_path / "case.db"
    old = note("legacy")
    zero = note("neutral", 1, valence=0, basis_source_id="context")
    revised = note("new", 2, valence=-1, basis_source_id="correction")
    async with session(path) as brain:
        original = await register(brain, "original", kind="reported", hours=-3)
        saved = await brain.interpret_memory(SCOPE, interpretation=old)
        assert "valence" not in saved["interpretation"]
        await register(brain, "context", hours=-2)
        await register(brain, "correction", kind="confirmed")
        for item in (zero, revised, note("withdraw", 3, meaning_id=None)):
            assert (await brain.interpret_memory(SCOPE, interpretation=item))["applied"]

    async with session(path) as brain:
        for item in (old, zero, revised):
            assert not (await brain.interpret_memory(SCOPE, interpretation=item))["applied"]
        for bad in (
            note("legacy", valence=0), note("neutral", 1, basis_source_id="context"),
            note("repeat", 4, valence=1, basis_source_id="context"), note("unsupported", 4, valence=1),
        ):
            with pytest.raises(ExpectationConflict):
                await brain.interpret_memory(SCOPE, interpretation=bad)
        snapshot = await brain.memory_source(SCOPE, source_id="original")
        assert snapshot["source"] == original
        assert [n.get("valence") for n in snapshot["interpretations"]] == [None, 0, -1, None]
        assert snapshot["interpretations"][-1]["meaning_id"] is None


async def test_reappraisal_requires_later_verified_evidence_from_same_relationship(tmp_path):
    async with session(tmp_path / "case.db") as brain:
        await register(brain, "original", hours=-1)
        await brain.interpret_memory(SCOPE, interpretation=note("first", valence=1))
        await register(brain, "foreign", scope="other")
        await register(brain, "other-author", author="another")
        await register(brain, "earlier", hours=-2)
        await register(brain, "same-time", hours=-1)
        await register(brain, "rumour", kind="reported")
        await register(brain, "future", hours=1)
        before = await brain.store.get_expectation_state(SCOPE)
        for basis in (None, "original", "foreign", "other-author", "earlier", "same-time", "rumour", "future"):
            with pytest.raises(ExpectationConflict):
                await brain.interpret_memory(
                    SCOPE, interpretation=note("update", 1, valence=-0.75, basis_source_id=basis),
                )
        assert await brain.store.get_expectation_state(SCOPE) == before


async def test_imagined_outgoing_or_future_event_cannot_supply_a_numeric_rating(tmp_path):
    async with session(tmp_path / "case.db") as brain:
        for kind in ("dream", "hypothesis", "synthetic", "fiction", "uncertain", "confirmed"):
            await register(brain, "original", scope=kind, kind=kind, hours=int(kind == "confirmed"))
            with pytest.raises(ExpectationConflict):
                await brain.interpret_memory(kind, interpretation=note("first", valence=0.25))
        await brain.record_assistant_reply(scope_id=SCOPE, reply_id="out", reply_text="Private")
        await brain.record_memory_source(SCOPE, source=MemorySource(
            observer_id="self", author_id="self", channel="reply", event_id="out", source_id="original",
            kind="statement", occurred_at=NOW, delivery_id="receipt",
        ))
        with pytest.raises(ExpectationConflict):
            await brain.interpret_memory(SCOPE, interpretation=note("first", valence=0.25))
