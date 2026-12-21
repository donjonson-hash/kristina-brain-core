"""One fixed incident, independently timed reports, and a real in-memory journal."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemoryInterpretation, MemorySource
from kristina_brain.reappraisal import Mark
from kristina_brain.recovery import Signal, at_time
from kristina_brain.relationship_history import Ratings
from kristina_brain.relationship_impact import Reading

START = datetime(2000, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
SECOND = timedelta(seconds=1)
PAIR = dict(scope="demo", observer="writer", recipient="visitor", source_id="absence")


@pytest.fixture
async def journal():
    clock = FixedClock(START)
    engine = BrainEngine(AsyncSQLiteStateStore(":memory:"), clock=clock)
    await engine.start()
    try:
        marks = []
        for index, key in enumerate(("absence", "explanation", "contradiction")):
            if index:
                clock.advance(hours=24)
            event = f"event-{index}"
            await engine.ingest_message(scope_id="demo", event_id=event, user_input="Synthetic")
            source = MemorySource(source_id=key, event_id=event, author_id="visitor", observer_id="writer",
                                  channel="observation", kind="synthetic", occurred_at=clock.now_utc())
            saved = await engine.record_memory_source("demo", source=source)
            if index == 0:
                revision = saved["source"]["revision"]
            note = MemoryInterpretation(source_id="absence", source_revision=revision, expected_version=index,
                                        zone="emotional", interpretation_id=f"reading-{index}", meaning_id=key,
                                        basis_source_id=key if index else None)
            clock.advance(minutes=1)
            await engine.interpret_memory("demo", interpretation=note)
            reading = Reading(None if index else 8, Ratings(4, 9, 2))
            marks.append(Mark("demo", note, clock.now_utc(), reading, "meeting", (None, -0.5, 0.75)[index]))
        yield engine, clock, marks
    finally:
        await engine.shutdown()


def answer(journal, axis, value=True, *, hour=2):
    at = START + timedelta(hours=hour)
    return Signal(**PAIR, source_revision=journal[2][0].note.source_revision, event_id=f"report-{hour}",
                  at=at, known_at=at, axis=axis, value=value)


async def read(journal, at, *signals):
    return await at_time(journal[0], **PAIR, at=at, marks=iter(journal[2]), signals=iter(signals))


async def test_reports_and_elapsed_time_do_not_change_burden(journal):
    engine, clock, _ = journal
    before = await engine.memory_source("demo", source_id="absence")
    state = await engine.store.load_fast_state("demo")
    signals = [answer(journal, key) for key in ("understanding", "acceptance", "wants_relief", "completion")]
    early = await read(journal, START + DAY, *signals)
    assert early.view.burden == 8 and early.delta is None and early.reappraised_at is None
    assert early.completion.value and early.wants_relief.value
    later = await read(journal, clock.now_utc() + SECOND)
    assert later.completion is None and later.view.burden == 8.5
    far = clock.advance(hours=24 * 3650)
    repeated = await read(journal, far, *signals, *signals)
    assert repeated == await read(journal, far, *reversed(signals))
    assert repeated.view.burden == later.view.burden and repeated.acceptance == signals[1]
    assert await engine.memory_source("demo", source_id="absence") == before
    assert await engine.store.load_fast_state("demo") == state


async def test_acceptance_keeps_its_own_date_through_relief_and_return_of_burden(journal):
    _, _, (_, second, third) = journal
    accepted = answer(journal, "acceptance")
    again = answer(journal, "acceptance", hour=3)
    at_cut = await read(journal, second.known_at, accepted)
    assert at_cut.view.burden == 8 and at_cut.reappraised_at is None
    lighter = await read(journal, second.known_at + SECOND, again, accepted)
    heavier = await read(journal, third.known_at + SECOND, accepted, again)
    assert lighter.acceptance == heavier.acceptance == accepted
    assert lighter.reappraised_at == second.known_at and heavier.reappraised_at == third.known_at
    assert (lighter.prior_burden, lighter.delta) == (8, -4)
    assert (heavier.prior_burden, heavier.delta) == (4, 4.5)
    assert heavier.completion is None and heavier.understanding is None


async def test_late_answer_is_not_backfilled_and_completion_can_be_reconsidered(journal):
    done = replace(answer(journal, "completion"), known_at=START + DAY)
    reopened = answer(journal, "completion", False, hour=26)
    assert (await read(journal, done.known_at, done, reopened)).completion is None
    assert (await read(journal, done.known_at + SECOND, done, reopened)).completion == done
    latest = await read(journal, reopened.at + SECOND, reopened, done)
    assert latest.completion.value is False and latest.acceptance is None


async def test_no_inferred_relief_from_missing_marks_or_withdrawal(journal):
    engine, clock, marks = journal
    first = replace(marks[0], known_at=marks[1].known_at + SECOND)
    late = await read((engine, clock, [first, marks[1]]), marks[1].known_at + 2 * SECOND)
    assert late.view.burden == 4 and late.delta is None
    unrated = await read((engine, clock, marks[:2]), clock.now_utc() + SECOND)
    assert unrated.view.burden is None and unrated.delta is None
    clock.advance(minutes=2)
    withdrawal = MemoryInterpretation(source_id="absence", source_revision=first.note.source_revision,
                                      expected_version=3, interpretation_id="withdraw", zone="emotional", meaning_id=None)
    await engine.interpret_memory("demo", interpretation=withdrawal)
    lost = await read(journal, clock.now_utc() + SECOND, answer(journal, "acceptance"))
    assert lost.view.status == "withdrawn" and lost.view.burden is None
    assert lost.delta is None and lost.completion is None and lost.acceptance.value


async def test_identity_conflicts_and_ambiguous_answers(journal):
    row = answer(journal, "understanding")
    for field in ("scope", "observer", "recipient", "source_id", "source_revision"):
        with pytest.raises(ValueError):
            await read(journal, START + DAY, replace(row, **{field: 999 if field == "source_revision" else "other"}))
    for key in (row.event_id, "another"):
        with pytest.raises(ValueError):
            await read(journal, START + DAY, row, replace(row, event_id=key, value=False))
    with pytest.raises(ValueError):
        replace(row, value=1)
    with pytest.raises(ValueError):
        replace(row, known_at=row.at - SECOND)


async def test_understanding_and_desire_for_relief_set_no_deadline(journal):
    _, clock, _ = journal
    understood = answer(journal, "understanding", hour=49)
    wants = answer(journal, "wants_relief", hour=50)
    now = clock.advance(hours=3)
    early = await read(journal, now, understood, wants)
    far = clock.advance(hours=24 * 3650)
    late = await read(journal, far, understood, wants)
    for state in (early, late):
        assert state.understanding == understood and state.wants_relief == wants
        assert state.acceptance is None and state.completion is None
        assert state.view.burden == 8.5

    accepted = replace(answer(journal, "acceptance", hour=51), at=far, known_at=far)
    after = await read(journal, far + SECOND, understood, wants, accepted)
    assert after.acceptance == accepted and after.completion is None
    assert after.view.burden == late.view.burden
