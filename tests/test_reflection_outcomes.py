"""Observed prediction errors can reconsider an appraisal without teaching a second outcome."""
import asyncio
from dataclasses import replace
from datetime import UTC, datetime

import pytest
import pytest_asyncio

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.appraisal import Appraisal
from kristina_brain.expectations import ExpectationConflict

SCOPE = "reader:host"


@pytest_asyncio.fixture
async def brain(tmp_path):
    profile = replace(DEFAULT_PROFILE, memory_routing=True, memory_coordinator=True,
                      memory_reappraisal=True, memory_reflection=True)
    engine = BrainEngine(AsyncSQLiteStateStore(tmp_path / "outcomes.db"), profile=profile,
                         clock=FixedClock(datetime(2026, 1, 8, 10, tzinfo=UTC)))
    await engine.start()
    try:
        yield engine
    finally:
        await engine.shutdown()


async def observation(brain, event, reaction, intensity, *, author="host", text="Private evidence"):
    await brain.ingest_message(
        scope_id=SCOPE, user_input=text, event_id=event, memory_cues=[event],
        explicit_appraisal=Appraisal(reaction, intensity, text, "keep", "reading", ""),
    )
    await brain.record_memory_source(SCOPE, source=MemorySource(
        observer_id="reader", author_id=author, channel="observation", event_id=event,
        source_id="src." + event, kind="confirmed", occurred_at=brain.clock.now_utc(),
    ))
    brain.clock.advance(minutes=1)


async def predict(brain, event="plan", prediction=0.1):
    await observation(brain, event, "frustration", 0.4)
    await brain.open_expectation(SCOPE, expectation_id=event, key="key." + event,
                                 source_event_id=event, prediction=prediction)


async def ratings(brain, event="plan"):
    record = await brain.memory_source(SCOPE, source_id="src." + event)
    return [n for n in record["interpretations"] if n["zone"] == "emotional"]


async def resolve(brain, event="plan", outcome="occurred"):
    return await brain.resolve_expectation(SCOPE, expectation_id=event, outcome_event_id="result", outcome=outcome)


@pytest.mark.parametrize(("prediction", "outcome"), [(0.1, "occurred"), (0.9, "did_not_occur")])
async def test_both_directions_of_surprise_can_improve_a_reading_once(brain, prediction, outcome):
    await predict(brain, prediction=prediction)
    await observation(brain, "result", "warmth", 0.95)
    before = await brain.store.get_expectation_state(SCOPE)
    attempts = await asyncio.gather(*(resolve(brain, outcome=outcome) for _ in range(3)))
    assert sum(result["applied"] for result in attempts) == 1
    assert sorted(result["reflection"]["status"] for result in attempts) == ["defer", "defer", "revise"]
    after = await brain.store.get_expectation_state(SCOPE)
    assert after["rev"] == before["rev"] + 1
    assert len(after["history"]) == 1 and "reflection" not in after
    original, revised = await ratings(brain)
    assert revised["valence"] > original["valence"]
    assert revised["basis_source_id"] == "src.result"
    counts = after["beliefs"]["key.plan"]
    assert counts["positive"] + counts["negative"] == 1


@pytest.mark.parametrize(("prediction", "outcome", "status"), [
    (0.9, "occurred", "keep"), (0.5, "did_not_occur", "defer"),
    (0.1, "unknown", "defer"), (0.1, "withdrawn", "defer"),
])
async def test_weak_and_unscored_outcomes_preserve_the_original(brain, prediction, outcome, status):
    await predict(brain, prediction=prediction)
    await observation(brain, "result", "warmth", 0.95)
    result = await resolve(brain, outcome=outcome)
    assert result["reflection"]["status"] == status
    assert len(await ratings(brain)) == 1
    assert bool(result["pending"]) == (outcome == "unknown")
    assert bool(result["beliefs"]) == (outcome not in ("withdrawn", "unknown"))


async def test_one_observation_cannot_revise_two_distinct_forecasts(brain):
    await predict(brain)
    await predict(brain, "other")
    await observation(brain, "result", "warmth", 0.95)
    first, second = await asyncio.gather(resolve(brain), resolve(brain, "other"))
    assert first["applied"] and second["applied"]
    assert {first["reflection"]["status"], second["reflection"]["status"]} == {"defer", "revise"}
    assert len(await ratings(brain)) + len(await ratings(brain, "other")) == 3


async def test_verified_correction_cannot_also_revise_another_event_through_a_forecast(brain):
    await observation(brain, "reading", "frustration", 0.4, text="Мы отменили вечернее чтение.")
    await predict(brain)
    await observation(brain, "result", "warmth", 0.95, text="Уточнение: мы не отменили вечернее чтение.")
    assert len(await ratings(brain, "reading")) == 2
    result = await resolve(brain)
    assert result["reflection"]["status"] == "defer"
    assert result["beliefs"]["key.plan"]["positive"] == 1
    assert len(await ratings(brain)) == 1


async def test_evidence_from_another_speaker_cannot_change_an_appraisal(brain):
    await predict(brain)
    await observation(brain, "result", "warmth", 0.95, author="another")
    assert (await resolve(brain))["reflection"]["status"] == "defer"
    assert len(await ratings(brain)) == 1


async def test_failed_note_insert_rolls_back_counts_and_keeps_the_forecast_open(brain, monkeypatch):
    await predict(brain)
    await observation(brain, "result", "warmth", 0.95)
    before = await brain.store.get_expectation_state(SCOPE)
    commit = brain.store.commit_expectation_state

    async def duplicate_note(*args, **kwargs):
        # A failing UNIQUE constraint after the state update must roll back the whole transaction.
        kwargs["memory_notes"] *= 2
        return await commit(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(brain.store, "commit_expectation_state", duplicate_note)
        with pytest.raises(ExpectationConflict):
            await resolve(brain)
    assert before == await brain.store.get_expectation_state(SCOPE)
    assert len(await ratings(brain)) == 1
    assert (await resolve(brain))["reflection"]["status"] == "revise"
