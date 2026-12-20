"""An unresolved observation can draw attention without authorizing work."""

import os
from dataclasses import replace
from datetime import timedelta
from unittest.mock import patch
from uuid import uuid4

import pytest
from test_preview_isolation import PROFILE, session, snapshot

from kristina_brain import Appraisal, MemorySource
from kristina_brain.impulse import begin_watch, compare_topics, preview_impulse
from kristina_brain.respite import choose_respite, preview_respite

ENABLED = replace(PROFILE, memory_routing=True, daytime_recovery=True, voluntary_return=True)


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "impulse.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


async def open_thread(brain, scope, *, kind="observed"):
    await brain.ingest_message(scope_id=scope, event_id="arrival", user_input="На столе лежит конверт.")
    await brain.record_memory_source(scope, source=MemorySource(
        source_id="source.letter", event_id="arrival", observer_id="writer", author_id="editor",
        channel="observation", kind=kind, occurred_at=brain.clock.now_utc(),
    ))
    await brain.open_expectation(
        scope, expectation_id="letter", key="opened", source_event_id="arrival", prediction=0.5,
    )


async def pause(brain, scope):
    state = await brain.homeostasis.load_state(scope)
    state.energy.v_cognitive = 0.965
    await brain.homeostasis.save_state(scope, state)
    return await choose_respite(brain, scope, await preview_respite(brain, scope), minutes=30)


async def test_repeated_inspection_and_restart_leave_the_same_focus_without_writes(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        await open_thread(brain, scope)
        await pause(brain, scope)
        before = await snapshot(brain.store, scope)
        with patch.object(brain, "heartbeat_tick", side_effect=AssertionError("unexpected heartbeat")):
            watch = await begin_watch(brain, scope, observer_id="writer")
            brain.clock.advance(minutes=29)
            resting = await preview_impulse(brain, watch)
            assert resting.status == "resting" and not resting.candidates and resting.focus is None
            brain.clock.advance(minutes=16)
            await preview_impulse(brain, watch)
            brain.clock.advance(minutes=15)
            peak = await preview_impulse(brain, watch)
            assert peak.status == "focused" and peak.focus == "letter"
            assert await preview_impulse(brain, watch) == peak
        assert await snapshot(brain.store, scope) == before

    async with session(database, ENABLED) as brain:
        brain.clock.advance(minutes=60)
        assert await preview_impulse(brain, watch) == peak
        assert await snapshot(brain.store, scope) == before


@pytest.mark.parametrize("change", ["turn", "memory", "new_pause"])
async def test_watch_is_bound_to_original_turn_memory_and_pause(database, change):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        await open_thread(brain, scope)
        await pause(brain, scope)
        watch = await begin_watch(brain, scope, observer_id="writer")
        brain.clock.advance(minutes=30)
        if change == "turn":
            await brain.ingest_message(scope_id=scope, event_id="new", user_input="Кто-то вошёл.")
        elif change == "memory":
            await brain.clear_expectations(scope)
        else:
            await choose_respite(brain, scope, await preview_respite(brain, scope), minutes=10)
        brain.clock.advance(minutes=30)
        result = await preview_impulse(brain, watch)
        assert result.status == "stale" and result.focus is None and not result.candidates


async def test_observer_clock_and_scope_boundaries(database):
    scope, other = uuid4().hex, uuid4().hex
    async with session(database, ENABLED) as brain:
        await open_thread(brain, scope)
        await pause(brain, scope)
        with pytest.raises(ValueError):
            await begin_watch(brain, scope, observer_id="visitor")
        watch = await begin_watch(brain, scope, observer_id="writer")
        await pause(brain, other)
        empty = await begin_watch(brain, other, observer_id="writer")
        brain.clock.advance(seconds=-1)
        with pytest.raises(ValueError):
            await preview_impulse(brain, watch)
        brain.clock.advance(seconds=1, minutes=60)
        assert (await preview_impulse(brain, watch)).focus == "letter"
        unrelated = await preview_impulse(brain, empty)
        assert unrelated.status == "quiet" and not unrelated.candidates and unrelated.focus is None


@pytest.mark.parametrize("control", ["reported", "job", "reminder"])
async def test_indirect_report_or_plan_alone_does_not_create_an_impulse(database, control):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        if control == "reported":
            await open_thread(brain, scope, kind="reported")
        elif control == "job":
            job = await brain.intentions.schedule(
                scope_id=scope, source_event_id="first", kind="writing", topic="Письмо", ttl_minutes=120,
            )
            assert job is not None
        else:
            await brain.record_assistant_reply(
                scope_id=scope, reply_id="later", reply_text="Через сорок пять минут я вернусь к письму.",
            )
            await brain.record_memory_source(scope, source=MemorySource(
                source_id="later", event_id="later", observer_id="writer", author_id="writer",
                channel="reply", kind="statement", delivery_id="receipt", occurred_at=brain.clock.now_utc(),
            ))
            await brain.remember_intention(
                scope, intention_id="resume", reply_id="later", topic="writing",
                target={"subject": "letter", "relation": "next", "value": "paragraph"},
                not_before=brain.clock.now_utc() + timedelta(minutes=45),
            )
        await pause(brain, scope)
        watch = await begin_watch(brain, scope, observer_id="writer")
        before = await snapshot(brain.store, scope)
        brain.clock.advance(minutes=60)
        result = await preview_impulse(brain, watch)
        assert result.status == "quiet" and not result.candidates and result.focus is None
        assert await snapshot(brain.store, scope) == before


async def test_equal_competing_threads_do_not_select_by_insertion_order(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        await open_thread(brain, scope)
        await brain.open_expectation(
            scope, expectation_id="author", key="identified", source_event_id="arrival", prediction=0.5,
        )
        await pause(brain, scope)
        watch = await begin_watch(brain, scope, observer_id="writer")
        brain.clock.advance(minutes=60)
        result = await preview_impulse(brain, watch)
        assert result.status == "conflict" and result.focus is None
        assert {row.expectation_id for row in result.candidates} == {"letter", "author"}
        assert len({row.strength for row in result.candidates}) == 1


async def test_earlier_emotional_focus_can_yield_and_both_can_fade_without_a_decision(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        await open_thread(brain, scope)
        words = "Мост закрыт."
        await brain.ingest_message(
            scope_id=scope, event_id="bridge", user_input=words,
            explicit_appraisal=Appraisal("concern", 0.75, words, "keep", "bridge", ""),
        )
        await brain.record_memory_source(scope, source=MemorySource(
            source_id="source.bridge", event_id="bridge", observer_id="writer", author_id="editor",
            channel="observation", kind="confirmed", occurred_at=brain.clock.now_utc(),
        ))
        await brain.open_expectation(
            scope, expectation_id="road", key="reopen", source_event_id="bridge", prediction=0.95,
        )
        await pause(brain, scope)
        before = await snapshot(brain.store, scope)
        watch = await begin_watch(brain, scope, observer_id="writer")
        brain.clock.advance(minutes=30)
        assert (await preview_impulse(brain, watch)).focus is None
        brain.clock.advance(minutes=8)
        early = await preview_impulse(brain, watch)
        assert early.focus == "road" and early.candidates[0].emotional
        brain.clock.advance(minutes=37)
        later = await preview_impulse(brain, watch)
        assert later.focus == "letter" and not later.candidates[0].emotional
        brain.clock.advance(minutes=90)
        faded = await preview_impulse(brain, watch)
        assert faded.status == "quiet" and faded.focus is None
        assert await snapshot(brain.store, scope) == before


@pytest.mark.parametrize("gap_us", [0, 1])
async def test_recency_uses_exact_time_even_for_zero_strength_and_groups_sources(database, gap_us):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        await open_thread(brain, scope)
        await brain.open_expectation(
            scope, expectation_id="author", key="identified", source_event_id="arrival", prediction=0.5,
        )
        brain.clock.set_utc(brain.clock.now_utc() + timedelta(microseconds=gap_us))
        await brain.ingest_message(scope_id=scope, event_id="map", user_input="Карта на стене.")
        await brain.record_memory_source(scope, source=MemorySource(
            source_id="source.map", event_id="map", observer_id="writer", author_id="editor",
            channel="observation", kind="observed", occurred_at=brain.clock.now_utc(),
        ))
        await brain.open_expectation(
            scope, expectation_id="certain", key="visible", source_event_id="map", prediction=1.0,
        )
        receipt = await pause(brain, scope)
        watch = await begin_watch(brain, scope, observer_id="writer")
        before = await snapshot(brain.store, scope)
        for _ in range(2):
            brain.clock.advance(minutes=30)
            pair = await compare_topics(brain, watch, receipt)
            assert pair.sources == 2 and pair.impulse is None
            assert pair.recent == ("source.map" if gap_us else None)
        assert await snapshot(brain.store, scope) == before


async def test_comparison_rejects_late_watch_intervention_or_missing_competition(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        await open_thread(brain, scope)
        receipt = await pause(brain, scope)
        watch = await begin_watch(brain, scope, observer_id="writer")
        brain.clock.advance(minutes=1)
        late = await begin_watch(brain, scope, observer_id="writer")
        with pytest.raises(ValueError, match="daytime"):
            await compare_topics(brain, watch, receipt)
        brain.clock.advance(minutes=32)
        with pytest.raises(ValueError, match="acceptance"):
            await compare_topics(brain, late, receipt)
        with pytest.raises(ValueError, match="two different"):
            await compare_topics(brain, watch, receipt)
        await brain.ingest_message(scope_id=scope, event_id="knock", user_input="Стук в дверь.")
        with pytest.raises(ValueError, match="uninterrupted"):
            await compare_topics(brain, watch, receipt)
