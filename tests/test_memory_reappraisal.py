"""Check interventions on fixed evidence, then check the real claim boundary."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio

from kristina_brain import (
    DEFAULT_PROFILE,
    AsyncSQLiteStateStore,
    BrainEngine,
    FixedClock,
    MemoryInterpretation,
    MemorySource,
)
from kristina_brain.appraisal import Appraisal
from kristina_brain.autonomy import AutonomousDecision, ShadowDecisionReport
from kristina_brain.reappraisal import reconsider

# Put the proposal near the reflection boundary through intrinsic curiosity.
PROFILE = replace(DEFAULT_PROFILE, timezone="UTC", memory_routing=True, memory_coordinator=True,
                  traits=replace(DEFAULT_PROFILE.traits, openness=0.76),
                  memory_reappraisal=True, proactive_threshold=0.35)
SCOPE = "observer:peer"


@pytest_asyncio.fixture
async def brain(tmp_path):
    engine = BrainEngine(AsyncSQLiteStateStore(tmp_path / "sample.db"), profile=PROFILE,
                         clock=FixedClock(datetime(2026, 1, 10, 9, tzinfo=UTC)))
    await engine.start()
    try:
        yield engine
    finally:
        await engine.shutdown()


async def observe(brain, name, reaction, *, strength=0.5, author="peer", ago=0, cue="book"):
    await brain.ingest_message(
        scope_id=SCOPE, user_input="A private remark", event_id=name, memory_cues=[cue],
        explicit_appraisal=Appraisal(reaction, strength, "A private remark", "keep", "reading", ""),
    )
    await brain.record_memory_source(SCOPE, source=MemorySource(
        observer_id="observer", author_id=author, channel="observation", event_id=name, source_id=name,
        kind="confirmed", occurred_at=brain.clock.now_utc() - timedelta(minutes=ago),
    ))
    brain.clock.advance(minutes=5)


async def seed(brain):
    await observe(brain, "first", "frustration")
    await observe(brain, "clarification", "neutral", cue="details")
    brain.clock.advance(hours=5)


async def revise(brain, *, withdraw=False):
    await brain.interpret_memory(SCOPE, interpretation=MemoryInterpretation(
        source_id="first", source_revision=1, expected_version=2 if withdraw else 1,
        zone="emotional", interpretation_id="withdraw" if withdraw else "revised",
        meaning_id=None if withdraw else "inclusion", valence=None if withdraw else 0.5,
        basis_source_id=None if withdraw else "clarification",
    ))


async def test_projection_holds_evidence_fixed_and_withdrawal_removes_its_effect(brain):
    await seed(brain)
    snapshot = await brain.store.get_expectation_state(SCOPE)
    control = await brain.preview_proactive(SCOPE)
    variants = [{"name": "now"}, {"name": "tomorrow", "hours_ahead": 24}, {"name": "night", "hours_ahead": 10}]
    result = await brain.preview_proactive(SCOPE, memory_cues=["book"], variants=variants)
    assert result == await brain.preview_proactive(SCOPE, memory_cues=["book", "book"], variants=variants)
    assert snapshot == await brain.store.get_expectation_state(SCOPE)
    now, tomorrow, night = result["variants"]
    assert control["variants"][0]["effective_decision"]["action"] == "message"
    assert now["effective_decision"]["reason"] == "memory_reflect"
    assert now["memory"]["reappraisal"]["without"] == {"first": "proceed"}
    assert now["memory"]["reappraisal"]["events"] == tomorrow["memory"]["reappraisal"]["events"]
    assert tomorrow["effective_decision"]["action"] == "message"
    assert night["effective_decision"]["reason"] == "quiet_hours"
    await revise(brain)
    new = await brain.preview_proactive(SCOPE, memory_cues=["book"], variants=variants)
    assert new["variants"][0]["effective_decision"] == control["variants"][0]["effective_decision"]
    assert new["variants"][2]["effective_decision"] == night["effective_decision"]
    await revise(brain, withdraw=True)
    withdrawn = (await brain.preview_proactive(SCOPE, memory_cues=["book"]))["variants"][0]
    assert withdrawn["memory"]["reappraisal"]["events"] == []
    assert withdrawn["effective_decision"] == control["variants"][0]["effective_decision"]


async def test_only_a_surviving_proposal_can_reserve_and_private_data_stays_out_of_prompt(brain):
    await seed(brain)
    schedule = await brain.store.get_proactive_schedule(SCOPE)
    held = await brain.heartbeat_tick(SCOPE, memory_cues=["book"], commit_proactive_send=True)
    assert held["effective_decision"]["reason"] == "memory_reflect"
    assert "reservation_id" not in held and schedule == await brain.store.get_proactive_schedule(SCOPE)
    await revise(brain)
    tick = await brain.heartbeat_tick(SCOPE, memory_cues=["book"], commit_proactive_send=True)
    assert tick["effective_decision"]["action"] == "message" and tick["reservation_id"]
    assert tick["memory"]["reappraisal"]["events"][0]["version"] == 2
    assert "clarification" not in tick["fast_state_for_llm"] and "valence" not in tick["fast_state_for_llm"]
    repeat = await brain.heartbeat_tick(SCOPE, memory_cues=["book"], commit_proactive_send=True)
    assert "reservation_id" not in repeat


async def test_changed_revision_between_choice_and_claim_cannot_reserve(brain, monkeypatch):
    await seed(brain)
    await revise(brain)
    reserve = brain._reserve_outreach

    async def race(*args, **kwargs):
        await revise(brain, withdraw=True)
        return await reserve(*args, **kwargs)

    monkeypatch.setattr(brain, "_reserve_outreach", race)
    tick = await brain.heartbeat_tick(SCOPE, memory_cues=["book"], commit_proactive_send=True)
    assert "reservation_id" not in tick
    assert tick["effective_decision"]["reason"] == "memory_revision_changed"


@pytest.mark.parametrize(("ago", "choice"), [(0, "defer"), (5, "proceed"), (10, "proceed")])
async def test_order_uses_occurrence_not_insertion_and_ties_have_no_direction(brain, ago, choice):
    await observe(brain, "warm", "warmth", strength=0.8)
    await observe(brain, "cold", "frustration", strength=0.8, ago=ago)
    packet = await brain.recall_memory(SCOPE, cues=["book"])
    reading = packet["reappraisal"]
    proposal = AutonomousDecision("message", "ask", 0.5, "impulse")
    report = ShadowDecisionReport(proposal, proposal, {"be_alone": 0.3}, {"be_alone": 0.3}, {}, False, 0)
    _, detail = reconsider(proposal, report, replace(PROFILE, proactive_threshold=0.5), reading)
    assert detail["choice"] == choice
    assert detail["ambivalence"] > 0
    assert (reading["positive"] == reading["negative"]) == (ago == 5)
    assert (reading["positive"] > reading["negative"]) == (ago > 5)
    limited = await brain.recall_memory(SCOPE, cues=["book"], limit=1)
    assert limited["reappraisal"]["status"] == "incomplete"


async def test_basis_is_not_counted_again_and_other_speakers_do_not_mix(brain):
    await observe(brain, "first", "frustration")
    await observe(brain, "clarification", "warmth")
    await revise(brain)
    reading = (await brain.recall_memory(SCOPE, cues=["book"]))["reappraisal"]
    assert [e["source_id"] for e in reading["events"]] == ["first"]
    assert reading["basis_only"] == ["clarification"]
    await observe(brain, "other", "warmth", author="stranger")
    mixed = await brain.recall_memory(SCOPE, cues=["book"])
    assert mixed["reappraisal"]["status"] == "ambiguous"
    other = await brain.recall_memory("another", cues=["book"])
    assert not other["reappraisal"]["events"]


def test_decline_is_local_to_one_attempt_and_cannot_overrule_a_prior_hold():
    proposal = AutonomousDecision("message", "ask", 0.5, "impulse")
    desires = {"be_alone": 0.49}
    report = ShadowDecisionReport(proposal, proposal, desires, desires, {}, False, 0)
    evidence = {"status": "ready", "events": [{"source_id": "s", "occurred_at": "t", "valence": -0.8}]}
    hold, reading = reconsider(proposal, report, PROFILE, evidence)
    assert hold.reason == "memory_decline" and reading["changed"]
    evidence["events"][0]["valence"] = 0.8
    assert reconsider(hold, report, PROFILE, evidence)[0] == hold
    assert reconsider(proposal, report, PROFILE, evidence)[0].reason == "memory_reflect"
    evidence["events"][0]["valence"] = 1.0
    assert reconsider(proposal, report, PROFILE, evidence)[0] == proposal
