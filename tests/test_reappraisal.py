"""Journal-backed checks for an emotional view and a separate, explicit reminder."""
import runpy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemoryInterpretation, MemorySource
from kristina_brain.affect_shadow import Episode
from kristina_brain.reappraisal import Mark, at_time
from kristina_brain.relationship_history import Ratings
from kristina_brain.relationship_impact import Reading
from kristina_brain.relationship_response import evaluate

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
DEMO = runpy.run_path(str(EXAMPLES / "memory_reappraisal.py"))
PAIRS = runpy.run_path(str(EXAMPLES / "relationship_replay.py"))
START = datetime(1999, 12, 24, 10, tzinfo=UTC)
SECOND = timedelta(seconds=1)
QUERY = dict(scope="demo", observer="observer", recipient="visitor", source_id="origin")


@pytest.fixture
async def journal():
    clock = FixedClock(START)
    engine = BrainEngine(AsyncSQLiteStateStore(":memory:"), clock=clock)
    await engine.start()
    try:
        yield engine, clock
    finally:
        await engine.shutdown()


async def observe(journal, key, *, author="visitor", kind="observed", offset=0):
    engine, clock = journal
    event = "event-" + key
    await engine.ingest_message(scope_id="demo", event_id=event, user_input="Test")
    source = MemorySource(source_id=key, event_id=event, author_id=author, observer_id="observer",
                          channel="observation", kind=kind, occurred_at=clock.now_utc() + timedelta(days=offset))
    saved = await engine.record_memory_source("demo", source=source)
    return saved["source"]["revision"]


async def annotate(journal, revision, version, *, basis=None, effect=None, burden=None):
    engine, clock = journal
    clock.advance(minutes=1)
    note = MemoryInterpretation(source_id="origin", source_revision=revision, expected_version=version - 1,
                                zone="emotional", interpretation_id=f"note-{version}",
                                meaning_id=f"view-{version}", basis_source_id=basis)
    await engine.interpret_memory("demo", interpretation=note)
    return Mark("demo", note, clock.now_utc(), Reading(burden, Ratings(8, 9, 2)), "dream", effect)


async def pair(journal, **kwargs):
    revision = await observe(journal, "origin")
    first = await annotate(journal, revision, 1, burden=8)
    journal[1].advance(hours=24)
    await observe(journal, "later", **kwargs)
    second = await annotate(journal, revision, 2, basis="later", effect=-0.5)
    return first, second


async def test_as_of_join_uses_both_timestamps_and_original_age(journal):
    engine, _ = journal
    first, second = await pair(journal)

    async def query(at, marks):
        return await at_time(engine, **QUERY, at=at, marks=marks)

    marks = [second, first, second]
    assert await query(first.known_at, marks) is None
    old = await query(second.known_at, marks)
    now = await query(second.known_at + SECOND, marks)
    assert old.burden == 8 and now.burden == 4
    assert old.record.sample.episode == now.record.sample.episode == Episode("demo", "event-origin", START, ())
    assert old.source == now.source and now.basis.source_id == "later"
    assert (await query(now.at, [first])).status == "unrated"
    late = replace(first, known_at=now.at)
    assert (await query(now.at, [late, second])).status == "unrated"
    assert (await query(now.at + SECOND, [late, second])).record.recorded_at == late.known_at
    frame = DEMO["DEMO"]["scenarios"]()["curiosity"]
    history = evaluate(frame, [now.record, now.record], model=PAIRS["MODEL"]).history
    assert history.events == 1
    assert history.trust.weight == pytest.approx(2 ** (-8 / 30))
    assert history.trust.weight == evaluate(frame, [old.record], model=PAIRS["MODEL"]).history.trust.weight


async def test_source_and_annotation_conflicts_are_not_resolved_by_order(journal):
    first, second = await pair(journal)
    cut = second.known_at + SECOND
    for conflict in (replace(second, effect=0.5), replace(second, scope="different"),
                     replace(second, topic="other"), replace(second, note=second.note.model_copy(
                         update={"meaning_id": "unrelated"}))):
        with pytest.raises(ValueError):
            await at_time(journal[0], **QUERY, at=cut, marks=[first, conflict, second])
    with pytest.raises(ValueError):
        await at_time(journal[0], **dict(QUERY, recipient="other"), at=cut, marks=[first, second])
    third = await annotate(journal, first.note.source_revision, 3, basis="later", effect=0.3)
    with pytest.raises(ValueError, match="twice"):
        await at_time(journal[0], **QUERY, at=third.known_at + SECOND, marks=[first, second, third])


@pytest.mark.parametrize("bad", [{"author": "other"}, {"kind": "synthetic"}, {"kind": "dream"},
                                 {"offset": 1}, {"offset": -2}])
async def test_reject_invalid_supporting_evidence(journal, bad):
    first, second = await pair(journal, **bad)
    with pytest.raises(ValueError):
        await at_time(journal[0], **QUERY, at=second.known_at + SECOND, marks=[first, second])


async def test_withdrawal_breaks_chain_until_a_direct_reading(journal):
    engine, clock = journal
    first, second = await pair(journal)
    revision = first.note.source_revision
    clock.advance(minutes=1)
    await engine.interpret_memory("demo", interpretation=MemoryInterpretation(
        source_id="origin", source_revision=revision, expected_version=2,
        interpretation_id="remove", zone="emotional", meaning_id=None,
    ))
    await observe(journal, "third")
    change = await annotate(journal, revision, 4, basis="third", effect=0.6)
    view = await at_time(engine, **QUERY, at=change.known_at + SECOND, marks=[first, second, change])
    assert view.status == "unrated" and view.record is None
    await observe(journal, "fourth")
    direct = await annotate(journal, revision, 5, basis="fourth", burden=0)
    restored = await at_time(engine, **QUERY, at=direct.known_at + SECOND, marks=[first, second, change, direct])
    assert restored.status == "active" and restored.burden == 0


async def test_reminder_does_not_reuse_the_past_or_manufacture_a_new_reaction(journal):
    first, second = await pair(journal)
    at = second.known_at + SECOND
    view = await at_time(journal[0], **QUERY, at=at, marks=[first, second])
    assert not view.reminder(event_id="new", at=at, strength=0).parts
    assert view.reminder(event_id="new", at=at, strength=0.5).parts[0].intensity == pytest.approx(0.2)
    for event_id, when in (("event-later", at), ("event-origin", at), ("new", at - SECOND)):
        with pytest.raises(ValueError):
            view.reminder(event_id=event_id, at=when, strength=1)
    for invalid in (True, float("nan"), 1.1):
        with pytest.raises(ValueError):
            replace(second, effect=invalid)


async def test_mixed_direction_replay_is_read_only():
    report = await DEMO["experiment"]()
    assert report["source_unchanged"] and report["fast_state_unchanged"]
    assert report["before_interpretation"] == [8, 4]
    rows = report["versions"]
    assert [r["burden"] for r in rows] == [8, 4, 8.5, None]
    assert [r["trust"] for r in rows] == [2, 8, 3, None]
    assert [r["readiness"] for r in rows] == [2, 2, 2, None]
    assert [r["anxiety_delta"] for r in rows] == pytest.approx([0.096, 0.048, 0.102, 0])
    assert [r["impulses"] for r in rows] == [1, 1, 1, 0]
    assert rows[-1]["status"] == "withdrawn"
