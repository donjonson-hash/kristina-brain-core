"""Exercise the prospective count snapshot, as-of joins and the independent stance."""
import runpy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemoryInterpretation, MemorySource
from kristina_brain.credibility import Statement, assess, check_key, freeze
from kristina_brain.reappraisal import Mark
from kristina_brain.relationship_history import Ratings
from kristina_brain.relationship_impact import Reading

DEMO = Path(__file__).resolve().parents[1] / "examples" / "explanation_replay.py"
BINDING = dict(scope="room", person="visitor", observer="writer", topic="meeting")


async def test_same_words_different_histories_and_retaining_an_opinion():
    data = await runpy.run_path(str(DEMO))["experiment"]()
    positive, negative = data["four_positive"], data["four_negative"]
    assert positive["words"]["prior"] == pytest.approx(5 / 6)
    assert negative["words"]["prior"] == pytest.approx(1 / 6)
    assert positive["words"]["burden"] == pytest.approx(8 / 3)
    assert negative["words"]["burden"] == 8
    assert negative["confirmed"]["burden"] == pytest.approx(20 / 3)
    for case in (positive, negative):
        assert case["confirmed"]["score"] == case["keep"]["score"]
        assert case["confirmed"]["burden"] < case["words"]["burden"]
        assert case["keep"]["burden"] == case["self_contradiction"]["burden"] == 8
        assert case["self_contradiction"]["reason"] == "self_contradiction"
        assert case["self_contradiction"]["score"] < case["confirmed"]["score"]
    kept = data["kept_commitments"]["confirmed"]
    missed = data["missed_commitments"]["confirmed"]
    assert kept["prior"] == missed["prior"] == positive["confirmed"]["prior"]
    assert kept["score"] == missed["score"] == positive["confirmed"]["score"]
    assert kept["allowance"] == 1 and missed["allowance"] == pytest.approx(1 / 3)
    assert missed["burden"] == pytest.approx(52 / 9)
    assert kept["burden"] == pytest.approx(4 / 3)
    selected = data["applied_positive_confirmation"]
    assert selected["burden"] == pytest.approx(4 / 3)
    assert selected["anxiety"] == pytest.approx(0.291)
    assert (selected["version"], selected["trust"], selected["readiness"]) == (2, 4, 2)


@pytest.fixture
async def case():
    clock = FixedClock(datetime(2000, 1, 1, tzinfo=UTC))
    engine = BrainEngine(AsyncSQLiteStateStore(":memory:"), clock=clock)
    await engine.start()

    async def observe(key, author="visitor", kind="observed", value="cancelled"):
        at = clock.advance(minutes=1)
        await engine.ingest_message(scope_id="room", event_id=key, user_input="probe")
        src = MemorySource(source_id=key, event_id=key, kind=kind, occurred_at=at,
                           channel="observation", author_id=author, observer_id="writer")
        await engine.record_memory_source("room", source=src)
        return Statement(key, author, "train7.day1", "status", value, at, "room")

    try:
        history = await freeze(engine, **BINDING)
        await observe("absence")
        note = MemoryInterpretation(source_id="absence", source_revision=1, expected_version=0,
                                    interpretation_id="first", zone="emotional", meaning_id="missed")
        await engine.interpret_memory("room", interpretation=note)
        mark = Mark("room", note, clock.now_utc(), Reading(8, Ratings(4, 9, 2)), "meeting")
        claim = await observe("claim")
        query = dict(history=history, source_id="absence", explanation=claim, marks=[mark], stance="reconsider")
        yield engine, clock, observe, query
    finally:
        await engine.shutdown()


async def test_no_history_no_inference_and_no_writes(case):
    engine, clock, observe, query = case
    repeat = await observe("repeat")
    copy = replace(await observe("copy", "friend"), origin="visitor")
    hearsay = await observe("rumor", "neighbor", kind="reported")
    unrelated = replace(await observe("other-trip", "rail"), subject="train7.day2")
    before = await engine.store.get_expectation_state("room")
    fast = await engine.store.load_fast_state("room")
    proposal = await assess(engine, **query, evidence=[repeat, copy, hearsay, unrelated], at=clock.advance(minutes=1))
    assert proposal.prior == proposal.score == 0.5
    assert proposal.reason == "insufficient" and proposal.burden == 8
    assert await engine.store.get_expectation_state("room") == before
    assert await engine.store.load_fast_state("room") == fast


async def test_one_direction_one_vote_and_opposition_blocks_relief(case):
    engine, clock, observe, query = case
    yes = await observe("schedule", "rail")
    more = await observe("second", "station")
    no = await observe("opposition", "dispatcher", value="ran")
    at = clock.advance(minutes=1)
    one = await assess(engine, **query, evidence=[yes], at=at)
    many = await assess(engine, **query, evidence=[more, yes, yes], at=at)
    assert one == many
    assert one.score == 0.75 and one.burden == 4
    blocked = await assess(engine, **query, evidence=[yes, no], at=at)
    assert blocked.reason == "contested" and blocked.effect == 0
    denied = await assess(engine, **query, evidence=[no], at=at)
    assert denied.reason == "contradicted" and denied.burden == 8
    with pytest.raises(ValueError):
        await assess(engine, **query, evidence=[yes, replace(yes, value="ran")], at=at)


async def test_time_cut_and_cross_scope_isolation(case):
    engine, clock, observe, query = case
    proof = await observe("schedule", "rail")
    late = await observe("later", value="ran")
    exact = await assess(engine, **query, evidence=[proof, late], at=proof.known_at)
    assert exact.score == 0.5
    current = await assess(engine, **query, evidence=[late, proof], at=late.known_at)
    assert current.score == 0.75 and not current.self_contradiction
    at = clock.advance(minutes=1)
    for bad in (replace(proof, scope="other"), replace(proof, known_at=proof.known_at - timedelta(seconds=1))):
        with pytest.raises(ValueError):
            await assess(engine, **query, evidence=[bad], at=at)
    with pytest.raises(ValueError):
        await assess(engine, **query, evidence=[], at=query["explanation"].known_at)
    for change in (dict(captured_at=at), dict(person="other"), dict(topic="letter")):
        wrong = replace(query["history"], **change)
        with pytest.raises(ValueError):
            await assess(engine, **dict(query, history=wrong), evidence=[], at=at)


async def test_no_retroactive_prior_and_unrelated_outcomes_ignored(case):
    engine, clock, observe, query = case
    for i, topic in enumerate(("letter", "meeting")):
        source = await observe(f"promise-{i}")
        await engine.open_expectation("room", expectation_id=f"check-{i}", source_event_id=source.source_id,
                                      key=check_key("visitor", topic))
        outcome = await observe(f"outcome-{i}", "rail")
        await engine.resolve_expectation("room", expectation_id=f"check-{i}", outcome_event_id=outcome.source_id,
                                         outcome="occurred")
    next_history = await freeze(engine, **BINDING)
    assert next_history.positive == 1 and next_history.negative == 0
    assert check_key("a.b", "c") != check_key("a", "b.c")
    replay = await assess(engine, **query, evidence=[], at=clock.advance(minutes=1))
    assert replay.prior == 0.5 and replay.effect == 0


async def test_no_implicit_reconsideration_or_cross_version_mark(case):
    engine, clock, observe, query = case
    evidence = [await observe("proof", "rail")]
    at = clock.advance(minutes=1)
    note = MemoryInterpretation(source_id="absence", source_revision=1, expected_version=1, zone="emotional",
                                interpretation_id="later", basis_source_id="claim", meaning_id="delay")
    candidate = await assess(engine, **query, evidence=evidence, at=at)
    query.pop("stance")
    held = await assess(engine, **query, evidence=evidence, at=at)
    assert held.score == candidate.score and held.effect == 0
    with pytest.raises(ValueError):
        held.as_mark(note)
    for change in (dict(source_id="other"), dict(expected_version=2), dict(basis_source_id="proof")):
        with pytest.raises(ValueError):
            candidate.as_mark(note.model_copy(update=change))
