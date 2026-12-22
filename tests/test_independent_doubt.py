"""Counterfactual controls for a private question on the same evidence."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest
import pytest_asyncio

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.cognitive_input import load_fact
from kristina_brain.forecast_evidence import Inference, Observation
from kristina_brain.forecast_evidence import Testimony as Statement
from kristina_brain.independent_doubt import replay
from kristina_brain.self_inquiry import Tick

demo = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "independent_doubt.py"))
minute, records, beliefs = demo["minute"], demo["RECORDS"], demo["BELIEFS"]
target, thought, left = beliefs[-1], demo["departure"], demo["LEFT"]
free = Tick(minute(5), "free")


@pytest_asyncio.fixture
async def engine():
    core = BrainEngine(AsyncSQLiteStateStore(":memory:"), clock=FixedClock(minute(60)))
    await core.start()
    try:
        yield core
    finally:
        await core.shutdown()


async def read(engine, *, evidence=records, stances=beliefs, ticks=(free,), cut=10):
    return await replay(engine, demo["STUDY"], records=evidence, beliefs=stances, ticks=ticks, at=minute(cut))


async def test_selects_only_the_unwitnessed_step_without_a_new_message(engine):
    before = await read(engine, ticks=())
    after = await read(engine)
    assert before.evidence == after.evidence and not before.history
    assert [r.finding for r in after.current] == ["supported", "supported", "unsupported"]
    assert after.doubts == (after.current[-1],)
    review = after.doubts[0]
    assert review.belief == target and review.tick == free
    assert review.status == "unknown" and review.inquiry == "find_observation"
    assert not review.observations and review.belief.confidence == "certain"
    assert after.evidence.status(left) == "unknown"
    assert not (await read(engine, cut=5)).history


async def test_caution_is_distinct_from_unjustified_certainty(engine):
    cautious = replace(target, confidence="tentative")
    report = await read(engine, stances=(cautious,))
    assert not report.doubts and report.current[0].inquiry is None
    assert report.current[0].status == "unknown"
    assert (await read(engine, stances=(target,))).doubts


async def test_repeated_inference_and_report_do_not_count_as_witnesses(engine):
    await engine.ingest_message(scope_id="square", event_id="hearsay", user_input="Его увезли.")
    source = MemorySource(source_id="said", observer_id="bella", author_id="gianni", channel="observation",
                          event_id="hearsay", occurred_at=minute(1), kind="synthetic")
    await engine.record_memory_source("square", source=source)
    fact = await load_fact(engine, scope="square", source_id="said")
    testimony = Statement("account", minute(1), minute(2), left, True, fact)
    guess = Inference("another-guess", minute(2), minute(2), left, True)
    b = replace(target, grounds=(testimony, guess))
    snapshot = await engine.memory_source("square", source_id="said")
    result = await read(engine, evidence=(*records, testimony, guess), stances=(b,))
    assert result.doubts[0].finding == "unsupported"
    assert await engine.memory_source("square", source_id="said") == snapshot


async def test_not_seeing_departure_is_not_seeing_that_it_did_not_happen(engine):
    negative = replace(thought, positive=False)
    b = replace(target, claim=negative)
    rows = (*records[:-1], negative)
    no_proof = await read(engine, evidence=rows, stances=(b,))
    assert no_proof.doubts[0].status == "unknown"
    yes = Observation("proof", minute(2), minute(2), left, True)
    contrary = await read(engine, evidence=(*rows, yes), stances=(b,))
    assert contrary.doubts[0].inquiry == "check_counterevidence"
    no = replace(yes, basis="negative-proof", positive=False)
    supported = await read(engine, evidence=(*rows, no), stances=(replace(b, grounds=(no,)),))
    assert not supported.doubts and supported.current[0].status == "refuted"
    conflict = await read(engine, evidence=(*rows, no, yes), stances=(b,))
    assert conflict.doubts[0].inquiry == "resolve_conflict"
    assert len(conflict.doubts[0].observations) == 2


async def test_confirmed_elsewhere_but_wrongly_attributed(engine):
    yes = Observation("independent", minute(2), minute(2), left, True)
    result = await read(engine, evidence=(*records, yes))
    assert not result.doubts
    review = result.current[-1]
    assert review.status == "confirmed" and review.inquiry == "trace_source"
    assert review.observations == (yes,) and yes not in review.belief.grounds
    for q in (replace(left, subject="other"), replace(left, episode="other")):
        assert (await read(engine, evidence=(*records, replace(yes, question=q)))).doubts


@pytest.mark.parametrize("trigger", ["cue", "prompt", None])
async def test_never_relabel_a_prompted_check_as_spontaneous(engine, trigger):
    ticks = (Tick(minute(5), trigger), Tick(minute(7), "free"))
    assert not (await read(engine, ticks=ticks, cut=59)).history
    delayed = replace(target, known_at=minute(6))
    assert not (await read(engine, ticks=ticks, stances=(delayed,))).history


async def test_late_evidence_can_retire_but_not_rewrite_an_earlier_doubt(engine):
    late = Observation("late", minute(1), minute(7), left, True)
    rows = (*records, late)
    before = await read(engine, evidence=rows, cut=7)
    after = await read(engine, evidence=rows, cut=8)
    assert after.history == before.history and before.doubts and not after.doubts
    assert after.history[-1].status == "unknown" and after.evidence.status(left) == "confirmed"
    assert after.evidence.status(left, before=minute(5)) == "unknown"
    assert not (await read(engine, evidence=rows, ticks=(Tick(minute(8), "free"),))).history
    assert not (await read(engine, evidence=rows, ticks=(Tick(minute(7), "free"),))).history


async def test_no_new_input_even_if_unrelated_during_the_quiet_interval(engine):
    incoming = Observation("new", minute(4), minute(4), replace(left, predicate="bell-rang"), True)
    assert not (await read(engine, evidence=(*records, incoming))).history


async def test_reconsideration_retains_history_and_needs_a_new_opportunity(engine):
    second = replace(target, version=2, basis="reconsider", at=minute(6), known_at=minute(6), confidence="tentative")
    pending = await read(engine, stances=(second, target))
    assert not pending.current and pending.history[0].doubt
    updated = await read(engine, stances=(target, second), ticks=(free, Tick(minute(7), "free")))
    assert updated.history == (*pending.history, *updated.current)
    assert updated.current[0].belief == second and not updated.doubts


async def test_reordering_duplicates_and_more_time_do_not_multiply_doubt(engine):
    repeated = await read(engine, evidence=(*reversed(records), *records), stances=(*reversed(beliefs), target),
                          ticks=(Tick(minute(35), "free"), free, free), cut=59)
    assert repeated == await read(engine)


async def test_missing_foreign_or_recycled_grounds_and_conflicting_versions_fail(engine):
    for b in (replace(target, version=2), replace(target, basis=thought.basis),
              replace(target, grounds=(replace(records[0], positive=False),))):
        with pytest.raises(ValueError):
            await read(engine, stances=(b,))
    with pytest.raises(ValueError):
        await read(engine, evidence=records[:-1])
    with pytest.raises(ValueError):
        await read(engine, stances=(target, replace(target, confidence="tentative")))
    with pytest.raises(ValueError):
        await read(engine, ticks=(free, replace(free, trigger="prompt")))
    with pytest.raises(ValueError):
        replace(target, grounds=(thought,))
    with pytest.raises(ValueError):
        replace(target, author="gianni")
    for question in (replace(left, scope="another"), replace(left, observer="gianni"), replace(left, synthetic=False)):
        with pytest.raises(ValueError):
            await read(engine, evidence=(*records, replace(thought, basis="foreign", question=question)))
