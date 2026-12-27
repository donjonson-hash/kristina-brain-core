"""Timing is learned from supported waits, never from the number of quiet ticks."""
import asyncio
from dataclasses import replace

import pytest
from test_memory_pause import PAUSE, session, withdraw
from test_memory_priority import SCOPE, event, feedback, rest, seed

from kristina_brain import DEFAULT_PROFILE, MemorySource
from kristina_brain.appraisal import Appraisal

TIMING = replace(PAUSE, memory_timing=True, proactive_threshold=0.62)


@pytest.mark.parametrize("value", [True, 1, "true"])
def test_timing_requires_pause_history(value):
    with pytest.raises(ValueError, match="memory_timing"):
        replace(DEFAULT_PROFILE, memory_timing=value)


async def initial_wait(brain, *, narrow=False):
    assert (await seed(brain, 0.8, 0.8))["status"] == "unresolved"
    await rest(brain)
    ratings = (0.6, -1.0) if narrow else (0.7, 0.25)
    await feedback(brain, *ratings)
    choice = await rest(brain)
    assert not choice["timing"]["samples"]
    assert choice["pause"]["attention"]["last"]["status"] == ("narrowed" if narrow else "clarified")


async def close_call(brain, *, narrow=False):
    brain.clock.advance(minutes=1)
    await event(brain, "closeE", "Мы закрыли вечернее чтение.", -0.71 if narrow else 0.5)
    await event(brain, "closeM", "Мы закрыли утреннее чтение.", 1.0 if narrow else 0.5)


@pytest.mark.parametrize("narrow", [False, True])
async def test_timing_changes_the_next_decision_once_across_restart_and_idle_time(tmp_path, narrow):
    async with session(tmp_path, profile=TIMING) as brain:
        await initial_wait(brain, narrow=narrow)
        await close_call(brain, narrow=narrow)
        clock = brain.clock
    async with session(tmp_path, clock, TIMING) as a, session(tmp_path, clock, TIMING) as b:
        clock.advance(hours=1)
        ticks = await asyncio.gather(a.heartbeat_tick(SCOPE), b.heartbeat_tick(SCOPE))
        chosen, second = (t["memory"]["priority"] for t in ticks)
        assert chosen == second
        assert chosen["selected"] == ("privateE" if narrow else None)
        assert chosen["timing"]["without_timing"]["selected"] == (None if narrow else "privateE")
        assert len(chosen["timing"]["samples"]) == 1
        assert chosen["timing"]["samples"][0]["seconds"] == 3960
        state = await a.store.get_expectation_state(SCOPE)
        assert len(state["private_waits"]) == 1
        await b.preview_proactive(SCOPE, variants=[{"name": "later", "hours_ahead": 12}])
        clock.advance(hours=48)
        assert (await rest(b)) == chosen
        assert await b.store.get_expectation_state(SCOPE) == state
        assert not await a.intentions.list_for_scope(SCOPE)
        assert "timing" not in (await b.heartbeat_tick("someone_else"))["memory"]["priority"]


async def test_a_withdrawn_source_cannot_keep_biasing_a_later_choice(tmp_path):
    async with session(tmp_path, profile=TIMING) as brain:
        await initial_wait(brain)
        await close_call(brain)
        assert (await rest(brain))["timing"]["adjustment"] > 0
        await withdraw(brain, "freshE")
        report = await rest(brain)
        assert report["timing"]["adjustment"] == 0
        assert report["pause"]["attention"]["last"] is None
        assert "private_waits" not in await brain.store.get_expectation_state(SCOPE)
        await brain.clear_expectations(SCOPE)
        assert "timing" not in await rest(brain)


async def test_nominal_timing_is_restored_when_the_second_observation_is_only_backfill(tmp_path):
    async with session(tmp_path, profile=TIMING) as brain:
        await initial_wait(brain)
        old_time = brain.clock.now_utc()
        brain.clock.advance(minutes=1)
        text = "Мы закрыли вечернее чтение."
        await brain.ingest_message(scope_id=SCOPE, event_id="archived", user_input=text, memory_cues=["reading"],
                                   explicit_appraisal=Appraisal("warmth", 0.8, text, "keep", "reading", ""))
        await brain.record_memory_source(SCOPE, source=MemorySource(
            observer_id="writer", author_id="reader", channel="observation", event_id="archived",
            source_id="archived", kind="confirmed", occurred_at=old_time,
        ))
        choice = await rest(brain)
        assert len(choice["scores"]) == 2 and not choice["timing"]["samples"]


async def test_mixed_authors_do_not_share_timing_even_in_one_scope(tmp_path, monkeypatch):
    async with session(tmp_path, profile=TIMING) as brain:
        register = brain.record_memory_source

        async def with_speaker(scope, *, source):
            if source.source_id.startswith("privateM") or source.source_id.endswith("M"):
                source = source.model_copy(update={"author_id": "other"})
            return await register(scope, source=source)

        monkeypatch.setattr(brain, "record_memory_source", with_speaker)
        await initial_wait(brain)
        await close_call(brain)
        report = await rest(brain)
        assert report["pause"]["attention"]["counts"]["clarified"] == 1
        assert report["timing"]["samples"] == []
        assert report["selected"] == report["timing"]["without_timing"]["selected"] == "privateE"


async def test_reset_between_history_read_and_selection_discards_timing(tmp_path, monkeypatch):
    async with session(tmp_path, profile=TIMING) as brain:
        await initial_wait(brain)
        await close_call(brain)
        lookup = brain.store.find_memory_entries
        reset = False

        async def interrupt(*args, **kwargs):
            nonlocal reset
            rows = await lookup(*args, **kwargs)
            if not reset and {"freshE", "freshM"} <= set(kwargs.get("source_ids", ())):
                reset = True
                await brain.clear_expectations(SCOPE)
            return rows

        monkeypatch.setattr(brain.store, "find_memory_entries", interrupt)
        report = await rest(brain)
        assert reset and "timing" not in report and "privateE" not in str(report)
        assert not (await brain.store.get_expectation_state(SCOPE) or {}).get("private_waits")
