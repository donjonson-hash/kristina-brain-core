"""Observable outcomes of inaction, without inferring the value of a hypothetical message."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from test_memory_priority import PROFILE, SCOPE, event, feedback, rest, retract, seed

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemoryInterpretation, MemorySource

START = datetime(2026, 1, 10, 9, tzinfo=UTC)
PAUSE = replace(PROFILE, memory_criteria=True, memory_pause=True, proactive_threshold=0.34)
BOOK = "Мы отменили вечернее чтение."
NEW = "Мы перенесли вечернее чтение."


@asynccontextmanager
async def session(path, clock=None, profile=PAUSE):
    brain = BrainEngine(AsyncSQLiteStateStore(path / "pause.db"), profile=profile, clock=clock or FixedClock(START))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def offer(brain):
    tick = await brain.heartbeat_tick(SCOPE, memory_cues=["reading"], commit_proactive_send=True)
    assert "reservation_id" not in tick
    return tick["memory"]["priority"]["pause"]["silence"]


async def prepare_offer(brain):
    await event(brain, "book", BOOK, -1)
    brain.clock.advance(minutes=270)
    # A small curiosity impulse from the writer's own work supplies a proposal
    # for memory to decline. Elapsed time alone no longer creates that impulse.
    await brain.apply_experience(scope_id=SCOPE, reaction="curiosity", intensity=0.08)


async def decline(brain):
    await prepare_offer(brain)
    assert (await offer(brain))["status"] == "declined"
    brain.clock.advance(minutes=10)


async def silence(brain):
    return (await rest(brain))["pause"]["silence"]


async def withdraw(brain, sid):
    entry = await brain.memory_source(SCOPE, source_id=sid)
    await brain.interpret_memory(SCOPE, interpretation=MemoryInterpretation(
        source_id=sid, source_revision=entry["source"]["revision"], expected_version=1,
        interpretation_id="withdraw", meaning_id=None, zone="emotional",
    ))


async def test_live_decline_is_unique_across_workers_and_survives_restart(tmp_path):
    clock = FixedClock(START)
    async with session(tmp_path, clock) as a, session(tmp_path, clock) as b:
        await prepare_offer(a)
        schedule = await a.store.get_proactive_schedule(SCOPE)
        await a.preview_proactive(SCOPE, memory_cues=["reading"])
        probe = await a.heartbeat_tick(SCOPE, memory_cues=["reading"])
        assert probe["effective_decision"]["reason"] == "memory_decline"
        assert "private_silence" not in await a.store.get_expectation_state(SCOPE)
        reports = await asyncio.gather(offer(a), offer(b))
        assert sum(r["status"] == "declined" for r in reports) == 1
        assert len((await b.store.get_expectation_state(SCOPE))["private_silence"]) == 1
        assert (await offer(b))["status"] == "already_recorded"
        assert schedule == await b.store.get_proactive_schedule(SCOPE)
        assert await a.store.get_proactive_contact(SCOPE) is None
    async with session(tmp_path, clock) as brain:
        clock.advance(minutes=10)
        await event(brain, "change", NEW, -0.8)
        result = await silence(brain)
        assert result["status"] == "topic_returned" and result["appraisal"] == -0.8
        assert result["alternative"] == "unknown" and result["observed_returns"] == 1
        assert result == await silence(brain)
        await withdraw(brain, "change")
        assert (await silence(brain))["observed_returns"] == 0
        await withdraw(brain, "book")
        assert (await silence(brain))["status"] == "invalidated"
        assert "private_silence" not in await brain.store.get_expectation_state(SCOPE)


@pytest.mark.parametrize("case", ["other_author", "reply", "late", "repetition", "delivered", "backdated", "dream"])
async def test_no_credit_for_confounded_or_unverified_returns(tmp_path, case):
    async with session(tmp_path) as brain:
        await decline(brain)
        if case == "reply":
            await brain.record_assistant_reply(scope_id=SCOPE, reply_id="out", reply_text="Спасибо.")
        if case == "delivered":
            await brain.record_external_proactive(SCOPE, delivery_id="fixture")
        if case == "late":
            brain.clock.advance(hours=24)
        brain.clock.advance(minutes=1)
        await brain.ingest_message(scope_id=SCOPE, event_id="change", memory_cues=["reading"],
                                   user_input=BOOK if case == "repetition" else NEW)
        await brain.record_memory_source(SCOPE, source=MemorySource(
            observer_id="writer", author_id="other" if case == "other_author" else "reader",
            channel="observation", event_id="change", source_id="change",
            kind="dream" if case == "dream" else "confirmed",
            occurred_at=START if case == "backdated" else brain.clock.now_utc(),
        ))
        report = await silence(brain)
        assert report["status"] == "unknown" and report["observed_returns"] == 0
        assert not await brain.intentions.list_for_scope(SCOPE)


async def test_scheduler_gate_still_applies_after_memory_declines(tmp_path):
    async with session(tmp_path, profile=replace(PAUSE, proactive_cooldown_seconds=21600)) as brain:
        await prepare_offer(brain)
        assert (await offer(brain))["status"] == "blocked"
        assert "private_silence" not in await brain.store.get_expectation_state(SCOPE)


async def test_no_attribution_across_clear_or_shutdown_of_observation(tmp_path):
    async with session(tmp_path) as brain:
        await decline(brain)
        clock = brain.clock
    async with session(tmp_path, clock, replace(PAUSE, memory_pause=False)) as brain:
        await brain.heartbeat_tick(SCOPE)
        assert "private_silence" not in await brain.store.get_expectation_state(SCOPE)
    async with session(tmp_path, clock) as brain:
        await event(brain, "change", NEW, 0.8)
        assert (await silence(brain))["status"] == "none"
        await brain.clear_expectations(SCOPE)
        assert "pause" not in await rest(brain)


async def test_repeated_unresolved_comparisons_accumulate_only_distinct_pairs(tmp_path):
    async with session(tmp_path, profile=replace(PAUSE, proactive_threshold=0.62)) as brain:
        assert (await seed(brain, 0.8, 0.8))["status"] == "unresolved"
        await feedback(brain, 0.5, 0.5)
        first = await rest(brain)
        assert first["pause"]["attention"]["counts"]["still_open"] == 1
        assert await rest(brain) == first
        brain.clock.advance(minutes=1)
        await event(brain, "secondE", "Мы закрыли вечернее чтение.", 0.9)
        await event(brain, "secondM", "Мы закрыли утреннее чтение.", 0.1)
        second = await rest(brain)
        wait = second["pause"]["attention"]
        assert wait["counts"] == {"still_open": 1, "clarified": 1, "narrowed": 0}
        assert wait["clarified_fraction"] == 0.5
        assert second["criteria"]["last_outcome"] is None
        await withdraw(brain, "secondE")
        assert (await rest(brain))["pause"]["attention"]["counts"]["clarified"] == 0
        await retract(brain, "privateM")
        assert (await rest(brain))["pause"]["attention"]["last"] is None
