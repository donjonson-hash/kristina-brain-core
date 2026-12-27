"""Private, cue-free reviews must survive a restart and respect evidence boundaries."""
import asyncio
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from kristina_brain import DEFAULT_PROFILE, BrainEngine, FixedClock, MemoryInterpretation, MemorySource
from kristina_brain.appraisal import Appraisal
from kristina_brain.expectations import ExpectationConflict
from kristina_brain.postgres_store import create_state_store

FIRST = "Мы отменили вечернее чтение."
LATER = "Мы не отменили вечернее чтение."
NOW = datetime(2026, 1, 10, 9, tzinfo=UTC)
# Put the proposal near the reflection boundary through intrinsic curiosity.
PROFILE = replace(DEFAULT_PROFILE, timezone="UTC", memory_routing=True, memory_coordinator=True,
                  traits=replace(DEFAULT_PROFILE.traits, openness=0.65),
                  memory_reappraisal=True, memory_reflection=True, memory_revisit=True)


@asynccontextmanager
async def session(db, clock):
    brain = BrainEngine(create_state_store(str(db)), clock=clock, profile=PROFILE)
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def observe(brain, scope, event, text, *, author="peer", kind="confirmed"):
    reaction = "frustration" if text == FIRST else "neutral"
    await brain.ingest_message(
        scope_id=scope, event_id=event, user_input=text,
        memory_cues=["reading"] if text in (FIRST, LATER) else ["other"],
        explicit_appraisal=Appraisal(reaction, 0.5, text, "keep", "reading", ""),
    )
    result = await brain.record_memory_source(scope, source=MemorySource(
        source_id=event, event_id=event, channel="observation", author_id=author,
        observer_id="writer", kind=kind, occurred_at=brain.clock.now_utc(),
    ))
    brain.clock.advance(minutes=1)
    return result["source"]


async def ratings(brain, scope, event="book"):
    entry = await brain.memory_source(scope, source_id=event)
    return [n for n in entry["interpretations"] if n["zone"] == "emotional"]


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
async def test_two_workers_revisit_once_outside_recent_context_and_across_restarts(tmp_path, backend):
    if backend == "postgres" and not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    db = tmp_path / "story.db" if backend == "sqlite" else os.environ["TEST_DATABASE_URL"]
    scope, clock = uuid4().hex, FixedClock(NOW)
    async with session(db, clock) as brain:
        original = await observe(brain, scope, "book", FIRST)
        await observe(brain, scope, "news", LATER)
        for i in range(25):
            await observe(brain, scope, f"weather{i}", f"Wind at the coast, day {i}.")
        assert [n["valence"] for n in await ratings(brain, scope)] == [-0.5]
    clock.advance(hours=2)
    async with session(db, clock) as first, session(db, clock) as second:
        ticks = await asyncio.gather(first.heartbeat_tick(scope), second.heartbeat_tick(scope))
        assert sum(t["memory"]["revisit"]["status"] == "revise" for t in ticks) == 1
        assert all("reservation_id" not in tick for tick in ticks)
    clock.advance(hours=2)
    async with session(db, clock) as brain:
        await brain.heartbeat_tick(scope)
        assert (await brain.memory_source(scope, source_id="book"))["source"] == original
        one, two = await ratings(brain, scope)
        assert (one["valence"], two["valence"]) == (-0.5, -0.25)
        assert two["version"] == 2 and two["basis_source_id"] == "news"


@pytest.mark.parametrize("target,zone", [
    ("book", "emotional"), ("book", "associative"), ("news", "associative"),
])
async def test_withdrawing_a_link_or_rating_invalidates_a_pending_pair(tmp_path, target, zone):
    async with session(tmp_path / "case.db", FixedClock(NOW)) as brain:
        await observe(brain, "a", "book", FIRST)
        await observe(brain, "a", "news", LATER)
        entry = await brain.memory_source("a", source_id=target)
        await brain.interpret_memory("a", interpretation=MemoryInterpretation(
            source_id=target, source_revision=entry["source"]["revision"], expected_version=1, zone=zone,
            interpretation_id="withdraw", meaning_id=None,
        ))
        before = await ratings(brain, "a")
        brain.clock.advance(hours=2)
        await brain.heartbeat_tick("a")
        assert await ratings(brain, "a") == before


async def test_ambiguous_antecedents_are_not_disambiguated_by_recency(tmp_path):
    async with session(tmp_path / "case.db", FixedClock(NOW)) as brain:
        await observe(brain, "a", "book", FIRST)
        await observe(brain, "a", "another", FIRST)
        await observe(brain, "a", "news", LATER)
        brain.clock.advance(hours=2)
        await brain.heartbeat_tick("a")
        for event in ("book", "another"):
            assert len(await ratings(brain, "a", event)) == 1


@pytest.mark.parametrize("changes", [{"author": "third"}, {"kind": "reported"}, {"kind": "dream"}])
async def test_cross_scope_or_unverified_contradictions_do_not_revise(tmp_path, changes):
    async with session(tmp_path / "case.db", FixedClock(NOW)) as brain:
        await observe(brain, "a", "book", FIRST)
        await observe(brain, "a", "news", LATER, **changes)
        await observe(brain, "b", "news", LATER)
        brain.clock.advance(hours=2)
        for scope in ("a", "b"):
            await brain.heartbeat_tick(scope)
        assert len(await ratings(brain, "a")) == 1


async def test_concurrent_erasure_fences_a_review_already_in_flight(tmp_path, monkeypatch):
    db, clock = tmp_path / "race.db", FixedClock(NOW)
    async with session(db, clock) as reader, session(db, clock) as eraser:
        await observe(reader, "a", "book", FIRST)
        await observe(reader, "a", "news", LATER)
        clock.advance(hours=2)
        commit = reader.store.commit_expectation_state
        erased = False

        async def erase_before_commit(*args, **kwargs):
            nonlocal erased
            if not erased:
                await eraser.clear_expectations("a")
                erased = True
            return await commit(*args, **kwargs)

        monkeypatch.setattr(reader.store, "commit_expectation_state", erase_before_commit)
        await reader.heartbeat_tick("a")
        assert erased
        assert await reader.store.get_memory_entry("a", "book") is None
        assert await reader.store.get_memory_entry("a", "news") is None
        await observe(reader, "a", "fresh", FIRST)
        clock.advance(hours=2)
        await reader.heartbeat_tick("a")
        assert len(await ratings(reader, "a", "fresh")) == 1


async def test_failed_note_write_rolls_back_review_state_and_allows_retry(tmp_path):
    db, clock = tmp_path / "rollback.db", FixedClock(NOW)
    async with session(db, clock) as brain:
        await observe(brain, "a", "book", FIRST)
        await observe(brain, "a", "news", LATER)
        clock.advance(hours=2)
        before = await brain.store.get_expectation_state("a")
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("""
                CREATE TRIGGER block_review BEFORE INSERT ON brain_memory_interpretations
                WHEN NEW.zone = 'emotional' AND NEW.version = 2
                BEGIN SELECT RAISE(ABORT, 'injected review failure'); END
            """)
            with pytest.raises(ExpectationConflict):
                await brain.heartbeat_tick("a")
            conn.execute("DROP TRIGGER block_review")
        assert await brain.store.get_expectation_state("a") == before
        assert len(await ratings(brain, "a")) == 1
        await brain.heartbeat_tick("a")
        assert len(await ratings(brain, "a")) == 2


async def test_rest_starts_after_the_last_reply_and_only_an_uncued_tick_can_write(tmp_path):
    async with session(tmp_path / "rest.db", FixedClock(NOW)) as brain:
        await observe(brain, "a", "book", FIRST)
        await observe(brain, "a", "news", LATER)
        brain.clock.advance(minutes=50)
        await brain.record_assistant_reply(scope_id="a", reply_id="reply", reply_text="I understand.")
        brain.clock.advance(minutes=59)
        assert (await brain.heartbeat_tick("a"))["memory"]["revisit"]["reason"] == "recent_activity"
        brain.clock.advance(minutes=1)
        before = await brain.store.get_expectation_state("a")
        await brain.preview_proactive("a", variants=[{"name": "tomorrow", "hours_ahead": 24}])
        await brain.heartbeat_tick("a", memory_cues=["reading"])
        await brain.heartbeat_tick("a", commit_proactive_send=True)
        assert before == await brain.store.get_expectation_state("a")
        rest = await brain.heartbeat_tick("a")
        assert rest["memory"]["revisit"]["status"] == "revise"
        assert rest["memory"]["reappraisal"]["status"] == "no_cue" and "reservation_id" not in rest


async def test_one_revision_two_choices_and_no_private_source_in_working_text(tmp_path):
    async with session(tmp_path / "projection.db", FixedClock(NOW)) as brain:
        await observe(brain, "a", "book", FIRST)
        await observe(brain, "a", "news", LATER)
        brain.clock.advance(hours=1)
        await brain.heartbeat_tick("a")
        before = await brain.store.get_expectation_state("a")
        packet = await brain.preview_proactive("a", variants=[
            {"name": name, "hours_ahead": hours, "proactive_threshold": 0.35}
            for name, hours in (("early", 4), ("later", 7), ("night", 14), ("expiry", 24))
        ])
        early, later, night, expired = packet["variants"]
        assert early["effective_decision"]["reason"] == "memory_reflect"
        reading = later["memory"]["reappraisal"]
        assert reading["prior_version"]["choice"] == "reflect"
        assert reading["choice_changed_by_revision"] and reading["choice"] == "proceed"
        assert night["effective_decision"]["reason"] == "quiet_hours"
        assert expired["memory"]["reappraisal"]["status"] == "no_cue"
        assert before == await brain.store.get_expectation_state("a")
        brain.clock.advance(hours=7)
        tick = await brain.heartbeat_tick("a")
        assert tick["effective_decision"]["action"] == "none"  # Ordinary threshold is higher.
        assert not tick["memory"]["working"]
        assert not any(word in tick["fast_state_for_llm"] for word in ("book", "news", "revisit", "чтение"))
        await brain.ingest_message(scope_id="a", user_input="A new conversation", event_id="new")
        assert (await brain.heartbeat_tick("a"))["memory"]["reappraisal"]["status"] == "no_cue"
        assert len(await ratings(brain, "a")) == 2


async def test_a_new_dialogue_turn_before_claim_invalidates_the_old_decision(tmp_path, monkeypatch):
    db, clock = tmp_path / "interrupted.db", FixedClock(NOW)
    brain = BrainEngine(create_state_store(str(db)), clock=clock, profile=replace(PROFILE, proactive_threshold=0.35))
    await brain.start()
    try:
        await observe(brain, "a", "book", FIRST)
        await observe(brain, "a", "news", LATER)
        clock.advance(hours=1)
        await brain.heartbeat_tick("a")
        clock.advance(hours=7)
        claim = brain._reserve_outreach

        async def interrupt(*args, **kwargs):
            await brain.record_assistant_reply(scope_id="a", reply_id="fresh", reply_text="Just replied")
            return await claim(*args, **kwargs)

        monkeypatch.setattr(brain, "_reserve_outreach", interrupt)
        tick = await brain.heartbeat_tick("a", commit_proactive_send=True)
        assert tick["memory"]["reappraisal"]["choice"] == "proceed"
        assert tick["effective_decision"]["reason"] == "dialogue_revision_changed"
        assert "reservation_id" not in tick
    finally:
        await brain.shutdown()
