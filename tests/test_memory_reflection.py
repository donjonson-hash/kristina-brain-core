"""Counterfactuals for a correction, including forgotten context and atomicity."""
import asyncio
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from kristina_brain import DEFAULT_PROFILE, BrainEngine, FixedClock, MemoryInterpretation, MemorySource
from kristina_brain.appraisal import Appraisal
from kristina_brain.expectations import ExpectationConflict
from kristina_brain.postgres_store import create_state_store

# Put the proposal near the reflection boundary through intrinsic curiosity.
PROFILE = replace(DEFAULT_PROFILE, timezone="UTC", memory_routing=True, memory_coordinator=True,
                  traits=replace(DEFAULT_PROFILE.traits, openness=0.65),
                  memory_reappraisal=True, memory_reflection=True, proactive_threshold=0.35)
FIRST = "Мы отменили вечернее чтение."
UPDATE = "На самом деле мы не отменили вечернее чтение, а перенесли его в другой зал."
NOW = datetime(2026, 1, 10, 9, tzinfo=UTC)


@asynccontextmanager
async def session(db, clock, enabled=True):
    engine = BrainEngine(create_state_store(str(db)), clock=clock, profile=replace(PROFILE, memory_reflection=enabled))
    await engine.start()
    try:
        yield engine
    finally:
        await engine.shutdown()


async def stage(brain, scope, event, text, reaction="neutral", kind="confirmed", author="reader"):
    result = await brain.ingest_message(
        scope_id=scope, event_id=event, user_input=text, memory_cues=["reading", "evening"],
        explicit_appraisal=Appraisal(reaction, 0.5, text, "keep", "reading", ""),
    )
    assert "claim" not in result["dialogue_state"]
    source = MemorySource(observer_id="writer", author_id=author, event_id=event, source_id=event,
                          channel="observation", kind=kind, occurred_at=brain.clock.now_utc())
    brain.clock.advance(minutes=5)
    return source


async def record(brain, scope, *args, **kwargs):
    return await brain.record_memory_source(scope, source=await stage(brain, scope, *args, **kwargs))


async def readings(brain, scope):
    history = await brain.memory_source(scope, source_id="book")
    return [n for n in history["interpretations"] if n["zone"] == "emotional"]


async def test_identical_observations_change_choice_only_at_the_boundary(tmp_path):
    variants = []
    for enabled in (False, True):
        clock = FixedClock(NOW)
        async with session(tmp_path / str(enabled), clock, enabled) as brain:
            scope = "writer"
            await record(brain, scope, "book", FIRST, "frustration")
            await record(brain, scope, "news", UPDATE)
            clock.advance(hours=8)
            tick = await brain.heartbeat_tick(scope, memory_cues=["reading"], commit_proactive_send=True)
            variants.append(tick)
    off, on = variants
    assert off["effective_decision"]["reason"] == "memory_reflect" and "reservation_id" not in off
    assert on["effective_decision"]["action"] == "message" and on["reservation_id"]
    for name in ("control", "contact", "space", "threshold"):
        assert off["memory"]["reappraisal"][name] == on["memory"]["reappraisal"][name]
    assert on["memory"]["reappraisal"]["events"][0]["valence"] == -0.25


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
async def test_correction_survives_context_loss_concurrent_delivery_and_restart(tmp_path, backend):
    if backend == "postgres" and not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    db = tmp_path / "file.db" if backend == "sqlite" else os.environ["TEST_DATABASE_URL"]
    scope, clock = uuid4().hex, FixedClock(NOW)
    async with session(db, clock) as brain:
        original = await record(brain, scope, "book", FIRST, "frustration")
        for index in range(25):
            await brain.ingest_message(scope_id=scope, event_id=f"new{index}", user_input="Unrelated")
            clock.advance(minutes=1)
    async with session(db, clock) as first, session(db, clock) as second:
        correction = await stage(first, scope, "news", UPDATE)
        results = await asyncio.gather(*(b.record_memory_source(scope, source=correction) for b in (first, second)))
        assert sum(r["applied"] for r in results) == 1
        assert next(r for r in results if r["applied"])["reflection"]["status"] == "revise"
    async with session(db, clock) as brain:
        assert (await brain.memory_source(scope, source_id="book"))["source"] == original["source"]
        history = await readings(brain, scope)
        assert [n["valence"] for n in history] == [-0.5, -0.25]
        assert history[1]["basis_source_id"] == "news"
        assert history[1]["reflection"]["response"] is None
        assert "чтение" not in str(history)
        assert not (await brain.record_memory_source(scope, source=correction))["applied"]
        again = await record(brain, scope, "again", UPDATE)
        assert again["reflection"]["status"] == "keep" and await readings(brain, scope) == history
        await brain.clear_expectations(scope)
        assert (await record(brain, scope, "after", UPDATE))["reflection"]["reason"] == "no_match"


@pytest.mark.parametrize(("text", "changes", "reason"), [
    ("На самом деле мы отменили вечернее чтение.", {}, "restatement"),
    ("На самом деле мы не отменили утреннее чтение.", {}, "no_match"),
    ("На самом деле мы не отменили вечернее чтение?", {}, "no_claim"),
    ("Мы не отменили вечернее чтение.", {}, "indexed"),
    ("Если бы мы не отменили вечернее чтение.", {}, "no_claim"),
    (UPDATE, {"author": "outsider"}, "no_match"),
    (UPDATE, {"kind": "reported"}, "unverified"),
    (UPDATE, {"kind": "dream"}, "unverified"),
    (UPDATE, {"reaction": "frustration"}, "consistent_reaction"),
    (UPDATE, {"reaction": "concern"}, "unclear_reaction"),
])
async def test_no_revision_without_clear_contradiction(tmp_path, text, changes, reason):
    async with session(tmp_path / "case.db", FixedClock(NOW)) as brain:
        await record(brain, "a", "book", FIRST, "frustration")
        result = await record(brain, "a", "news", text, **changes)
        assert result["reflection"]["reason"] == reason
        assert len(await readings(brain, "a")) == 1


async def test_ambiguity_and_a_withdrawal_never_restore_an_old_reading(tmp_path):
    async with session(tmp_path / "case.db", FixedClock(NOW)) as brain:
        await record(brain, "a", "book", FIRST, "frustration")
        await record(brain, "a", "other", FIRST, "warmth")
        assert (await record(brain, "a", "why", UPDATE))["reflection"]["reason"] == "ambiguous"
        assert len(await readings(brain, "a")) == 1
        await record(brain, "b", "book", FIRST, "frustration")
        note = MemoryInterpretation(source_id="book", source_revision=1, expected_version=1, zone="emotional",
                                    interpretation_id="withdraw", meaning_id=None)
        with pytest.raises(ExpectationConflict):
            await brain.interpret_memory("b", interpretation=note.model_copy(update={
                "interpretation_id": "auto.reflect.v1.correction",
            }))
        await brain.interpret_memory("b", interpretation=note)
        assert (await record(brain, "b", "why", UPDATE))["reflection"]["status"] == "defer"
        assert (await readings(brain, "b"))[-1]["meaning_id"] is None


async def test_failed_revision_rolls_back_new_source_and_retry_is_clean(tmp_path, monkeypatch):
    async with session(tmp_path / "case.db", FixedClock(NOW)) as brain:
        await record(brain, "a", "book", FIRST, "frustration")
        update = await stage(brain, "a", "new", UPDATE)
        before = await brain.store.get_expectation_state("a")
        commit = brain.store.commit_expectation_state

        async def conflict(*args, **kwargs):
            kwargs["memory_review"]["sequence"] = 1
            return await commit(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(brain.store, "commit_expectation_state", conflict)
            with pytest.raises(ExpectationConflict):
                await brain.record_memory_source("a", source=update)
        assert not await brain.store.get_memory_entry("a", "new")
        assert before == await brain.store.get_expectation_state("a")
        assert (await brain.record_memory_source("a", source=update))["reflection"]["status"] == "revise"


async def test_positive_memory_can_also_weaken_but_only_for_an_earlier_event(tmp_path):
    clock = FixedClock(NOW)
    async with session(tmp_path / "case.db", clock) as brain:
        for scope in ("a", "b"):
            old = await record(brain, scope, "book", "We have not cancelled evening reading.", "warmth")
            new = await stage(brain, scope, "news", "Correction: we have cancelled evening reading.")
            if scope == "b":
                new = new.model_copy(update={"occurred_at": datetime.fromisoformat(old["source"]["occurred_at"])})
            result = await brain.record_memory_source(scope, source=new)
            assert result["reflection"]["status"] == ("revise" if scope == "a" else "defer")
        assert [n["valence"] for n in await readings(brain, "a")] == [0.5, 0.25]
        assert len(await readings(brain, "b")) == 1
