"""Choice, persistence, competing evidence and retraction on real memory stores."""
from dataclasses import replace
from datetime import UTC, datetime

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

SCOPE = "observer:reader"
PRIOR = "Мы открыли вечернее чтение."


@pytest_asyncio.fixture
async def brain(tmp_path):
    profile = replace(DEFAULT_PROFILE, timezone="UTC", memory_routing=True, memory_coordinator=True,
                      memory_reappraisal=True, memory_reflection=True, memory_revisit=True, memory_desire=True)
    engine = BrainEngine(AsyncSQLiteStateStore(tmp_path / "wish.db"), profile=profile,
                         clock=FixedClock(datetime(2026, 1, 10, 9, tzinfo=UTC)))
    await engine.start()
    try:
        yield engine
    finally:
        await engine.shutdown()


async def observe(brain, event, text, reaction, level, author="reader", kind="confirmed"):
    await brain.ingest_message(scope_id=SCOPE, event_id=event, user_input=text, memory_cues=["common"],
                               explicit_appraisal=Appraisal(reaction, level, text, "keep", "reading", ""))
    await brain.record_memory_source(SCOPE, source=MemorySource(
        source_id=event, event_id=event, channel="observation", author_id=author, observer_id="writer",
        kind=kind, occurred_at=brain.clock.now_utc(),
    ))
    brain.clock.advance(minutes=5)


async def rest(brain):
    brain.clock.advance(hours=1)
    tick = await brain.heartbeat_tick(SCOPE)
    assert tick["effective_decision"]["action"] == "none"
    assert "reservation_id" not in tick
    assert not await brain.intentions.list_for_scope(SCOPE)
    return tick["memory"]["desire"]


async def trigger(brain, intensity=0.5):
    await observe(brain, "book", "Мы отменили вечернее чтение.", "frustration", intensity)
    await observe(brain, "news", "Мы не отменили вечернее чтение.", "neutral", 0.5)
    return await rest(brain)


@pytest.mark.parametrize(("actor", "kind", "reaction", "level", "choice"), [
    ("reader", "confirmed", "warmth", 0.8, "intend"),
    ("reader", "confirmed", "frustration", 0.8, "release"),
    ("reader", "confirmed", "frustration", 0.1, "wish"),
    ("reader", "reported", "warmth", 0.8, "wish"),
    ("reader", "dream", "warmth", 0.8, "wish"),
    ("outsider", "confirmed", "warmth", 0.8, "wish"),
])
async def test_experience_changes_the_choice_but_never_issues_a_command(brain, actor, kind, reaction, level, choice):
    await observe(brain, "prior", PRIOR, reaction, level, actor, kind)
    birth = await trigger(brain)
    assert birth["status"] == "wish" and birth["decision_count"] == 0 and not birth["intention"]
    chosen = await rest(brain)
    assert chosen["status"] == choice
    assert bool(chosen["intention"]) == (choice == "intend")
    assert chosen["decision"]["without_experience"] == "wish"
    assert not (await brain.goals(SCOPE))["active"]
    if actor != "reader" or kind != "confirmed":
        assert not chosen["decision"]["evidence"]


async def test_independent_evidence_reopens_an_intention_ordinary_rehearsal_does_not(brain):
    await observe(brain, "prior", PRIOR, "warmth", 0.8)
    await trigger(brain)
    initial = await rest(brain)
    assert initial["status"] == "intend"
    await observe(brain, "repeat", PRIOR, "warmth", 0.8)
    repeated = await rest(brain)
    assert repeated["decision"] == initial["decision"]
    await observe(brain, "fresh", "Мы перенесли вечернее чтение.", "frustration", 0.6)
    held = await rest(brain)
    assert held["decision"]["compared_new_sources"] == ["fresh"]
    assert len(held["decision"]["evidence"]) == 2 and held["decision_count"] == 2
    await observe(brain, "last", "Мы закрыли вечернее чтение.", "frustration", 1.0)
    final = await rest(brain)
    assert final["status"] == "release" and not final["intention"]
    assert final["decision_count"] == 3


async def test_withdrawal_invalidates_private_intention_even_after_restart_of_quiet_cycle(brain):
    await observe(brain, "prior", PRIOR, "warmth", 0.8)
    await trigger(brain)
    assert (await rest(brain))["status"] == "intend"
    origin = await brain.memory_source(SCOPE, source_id="book")
    await brain.interpret_memory(SCOPE, interpretation=MemoryInterpretation(
        source_id="book", source_revision=origin["source"]["revision"], expected_version=2,
        interpretation_id="withdraw", meaning_id=None, zone="emotional",
    ))
    assert (await rest(brain))["status"] == "none"
    assert not (await brain.store.get_expectation_state(SCOPE))["private_desires"]


async def test_weak_reappraisal_can_leave_no_wish_even_with_positive_history(brain):
    await observe(brain, "prior", PRIOR, "warmth", 0.95)
    assert (await trigger(brain, 0.1))["status"] == "none"
    assert (await rest(brain))["status"] == "none"


async def test_erasure_during_unchanged_read_cannot_return_a_stale_wish(brain, monkeypatch):
    await trigger(brain)
    await rest(brain)
    load = brain.store.find_memory_entries
    cleared = False

    async def erase(*args, **kwargs):
        nonlocal cleared
        entries = await load(*args, **kwargs)
        if not cleared:
            cleared = True
            await brain.clear_expectations(SCOPE)
        return entries

    monkeypatch.setattr(brain.store, "find_memory_entries", erase)
    last = await rest(brain)
    assert cleared and last["status"] == "none" and "source_id" not in last
