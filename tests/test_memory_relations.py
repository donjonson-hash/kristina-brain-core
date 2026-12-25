"""Relation replay against a disposable journal. No language model or network."""
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.cognitive_input import Fact, load_fact
from kristina_brain.memory_relations import Anchor, Days, Reading, Relation, timing

DAY = date(2001, 2, 1)
TODAY = Days("story.UTC", DAY, DAY)
NEXT = Days("story.UTC", DAY + timedelta(days=1), DAY + timedelta(days=1))


@pytest.fixture
async def engine():
    core = BrainEngine(AsyncSQLiteStateStore(":memory:"), clock=FixedClock(datetime(2001, 2, 5, tzinfo=UTC)))
    await core.start()
    try:
        yield core
    finally:
        await core.shutdown()


async def receive(engine, key, author="clerk", via=()):
    at = engine.clock.advance(minutes=1)
    source = MemorySource(source_id=key, observer_id="reader", author_id=author, channel="observation",
                          kind="synthetic", event_id=f"event-{key}", occurred_at=at)
    await engine.ingest_message(scope_id="scene", event_id=source.event_id, user_input=key)
    await engine.record_memory_source("scene", source=source)
    return Anchor(await load_fact(engine, scope="scene", source_id=key), f"root-{key}", via)


@pytest.fixture
async def pair(engine):
    a = await receive(engine, "first")
    b = await receive(engine, "second", "messenger", ("witness",))
    return Relation(a, b, "common-cause", (Reading(engine.clock.now_utc(), "juxtaposition", "analysis"),))


async def test_two_messages_today_do_not_date_the_events_or_prove_a_connection(engine, pair):
    await pair.verify(engine)
    assert pair.right.path == ("witness", "messenger", "reader")
    assert pair.current.temporal == "unknown" and pair.current.confidence is None
    correction = await receive(engine, "calendar")
    updated = pair.revise(replace(pair.current, at=engine.clock.now_utc(), basis=correction, reason_id="dates",
                                  left_days=TODAY, right_days=TODAY), expected_version=1)
    assert updated.current.temporal == "same_day"
    assert updated.current.stance == "open" and updated.current.confidence is None


def test_overlapping_ranges_or_different_calendars_are_inconclusive():
    assert timing(TODAY, NEXT) == "before"
    assert timing(NEXT, TODAY) == "after"
    assert timing(TODAY, Days("story.UTC", DAY, NEXT.last)) == "unknown"
    assert timing(TODAY, replace(TODAY, calendar="other.UTC")) == "unknown"
    with pytest.raises(ValueError):
        Days("story.UTC", NEXT.last, DAY)


async def test_revision_is_a_new_reading_and_keeps_sources_and_competing_hypothesis(engine, pair):
    other = replace(pair, hypothesis_id="coincidence")
    refutation = await receive(engine, "independent")
    before = [await engine.memory_source("scene", source_id=k) for k in ("first", "second", "independent")]
    update = Reading(engine.clock.now_utc(), "new-account", "analysis", "rejected", 0.0, TODAY, NEXT, refutation)
    revised = pair.revise(update, expected_version=1)
    await revised.verify(engine)
    assert revised.version == 2 and revised.current.temporal == "before"
    assert revised.current.confidence == 0.0 and pair.current.confidence is None
    assert revised.as_of(pair.left.fact.source.occurred_at) is None
    assert revised.as_of(pair.current.at) == pair.current
    assert revised.as_of(update.at).stance == "rejected"
    assert other.version == 1 and other.current.stance == "open"
    assert [await engine.memory_source("scene", source_id=k) for k in ("first", "second", "independent")] == before
    with pytest.raises(ValueError, match="stale"):
        revised.revise(update, expected_version=1)


async def test_retelling_or_unavailable_observation_cannot_revise(engine, pair):
    echo = await receive(engine, "retelling", "messenger")
    update = Reading(engine.clock.now_utc(), "again", "model", basis=echo)
    prior = replace(echo, fact=replace(echo.fact, revision=pair.left.fact.revision))
    with pytest.raises(ValueError, match="later dialogue revision"):
        pair.revise(replace(update, basis=prior), expected_version=1)
    with pytest.raises(ValueError, match="reused dialogue revision"):
        replace(pair, right=replace(pair.right, fact=replace(pair.right.fact, revision=pair.left.fact.revision)))
    for invalid in (replace(update, basis=replace(echo, root=pair.right.root)), replace(update, basis=None),
                    replace(update, basis=pair.left), replace(update, at=pair.current.at)):
        with pytest.raises(ValueError):
            pair.revise(invalid, expected_version=1)
    with pytest.raises(ValueError):
        replace(pair, right=replace(pair.left, root="alias"))
    with pytest.raises(ValueError):
        replace(pair, history=(replace(pair.current, at=pair.left.fact.source.occurred_at),))


async def test_journal_rejects_wrong_revision_or_speaker_and_future_reading(engine, pair):
    fact = pair.right.fact
    wrong_author = fact.source.model_copy(update={"author_id": "witness"})
    for fake in (replace(fact, revision=fact.revision + 1), replace(fact, source=wrong_author)):
        with pytest.raises(ValueError, match="journal"):
            await replace(pair, right=replace(pair.right, fact=fake)).verify(engine)
    with pytest.raises(ValueError, match="future"):
        await replace(pair, history=(replace(pair.current, at=pair.current.at + timedelta(days=1)),)).verify(engine)


async def test_context_and_origin_boundaries(pair):
    fact = pair.right.fact
    for change in ({"observer_id": "someone"}, {"kind": "observed"}):
        with pytest.raises(ValueError):
            replace(pair, right=replace(pair.right, fact=replace(fact, source=fact.source.model_copy(update=change))))
    with pytest.raises(ValueError):
        replace(pair, right=replace(pair.right, fact=replace(fact, scope="elsewhere")))
    reply = fact.source.model_copy(update=dict(channel="reply", kind="statement", author_id="reader", delivery_id="sent"))
    with pytest.raises(ValueError):
        Fact("scene", reply, 9)
    for confidence in (True, float("nan"), 1.1):
        with pytest.raises(ValueError):
            replace(pair.current, confidence=confidence)
