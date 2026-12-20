"""A background run owns the clock. Inspecting its journal never advances the scene."""
import asyncio
import sqlite3
from contextlib import closing
from datetime import timedelta
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import test_image_feedback as feedback
from test_impulse import ENABLED
from test_preview_isolation import session, snapshot

from kristina_brain import image_value
from kristina_brain.image_affect import Feeling
from kristina_brain.private_loop import start

world = feedback.world


async def test_unobserved_return_is_live_and_recorded_before_collecting_the_result(tmp_path, monkeypatch):
    path, scope = tmp_path / "private.db", uuid4().hex
    replay = AsyncMock(side_effect=AssertionError("replayed earlier minutes"))
    monkeypatch.setattr(image_value, "_first_choice", replay)
    async with session(path, ENABLED) as brain, asyncio.timeout(60):
        cycle = await feedback.prepare(brain, scope, background=True)
        monkeypatch.setattr(brain, "preview_proactive", AsyncMock(side_effect=AssertionError("queried outreach")))
        before = await snapshot(brain.store, scope)
        began = brain.clock.now_utc()
        judge = AsyncMock(side_effect=[Feeling("curiosity", 2), Feeling("joy", 2)])
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
            version = connection.execute("PRAGMA data_version").fetchone()
            run = start(cycle, minutes=180, judge=judge)
            # Wait for completion only. Do not read the journal, clock or scene during the run.
            await asyncio.wait([run.task])
            events = run.events
            assert connection.execute("PRAGMA data_version").fetchone() == version
        assert await run.task == "spent"
        assert isinstance(events, tuple) and run.events == events
        assert [e.minute for e in events] == list(range(1, len(events) + 1))
        assert brain.clock.now_utc() == began + timedelta(minutes=len(events))
        first, second, returned = [e for e in events if e.kind in ("formed", "developed", "returned")]
        assert (first.kind, first.minute, first.image) == ("formed", 15, 0)
        assert (second.kind, second.minute, second.image) == ("developed", 16, 1)
        assert (returned.kind, returned.basis, returned.image) == ("returned", "affect", 1)
        assert second.minute + 120 < returned.minute == len(events) - 1
        assert events[-1].kind == "spent"
        assert judge.await_count == 2
        replay.assert_not_awaited()
        assert await snapshot(brain.store, scope) == before


async def test_only_one_owner_and_cancellation_during_appraisal(world):
    brain, scope = world
    cycle = await feedback.prepare(brain, scope, background=True)
    entered = asyncio.Event()
    calls = []

    async def judge(image):
        calls.append(image)
        if len(calls) == 1:
            return Feeling("joy", 2)
        entered.set()
        await asyncio.Future()

    run = start(cycle, minutes=180, judge=judge)
    try:
        await asyncio.wait_for(entered.wait(), timeout=20)
        frozen = run.events
        assert any(e.kind == "formed" for e in frozen) and not run.task.done()
        with pytest.raises(ValueError):
            start(cycle, minutes=180, judge=judge)
        with pytest.raises(ValueError):
            await cycle.observe()
        assert run.events == frozen
    finally:
        run.task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run.task
    assert len(calls) == 2 and not any(e.kind == "returned" for e in run.events)


@pytest.mark.parametrize("interruption", ["message", "clock"])
async def test_interruption_during_appraisal_cannot_be_replayed_or_accepted(world, interruption):
    brain, scope = world
    cycle = await feedback.prepare(brain, scope, background=True)
    entered, release = asyncio.Event(), asyncio.Event()

    async def judge(image):
        entered.set()
        await release.wait()
        return Feeling("joy", 3)

    run = start(cycle, minutes=180, judge=judge)
    try:
        await asyncio.wait_for(entered.wait(), timeout=20)
        if interruption == "message":
            await brain.ingest_message(scope_id=scope, event_id="visitor", user_input="Ты здесь?")
        else:
            brain.clock.advance(minutes=140)
        expected = await snapshot(brain.store, scope)
        release.set()
        assert await asyncio.wait_for(run.task, timeout=20) == "stale"
        assert not any(e.kind in ("developed", "returned") for e in run.events)
        assert await snapshot(brain.store, scope) == expected
    finally:
        if not run.task.done():
            run.task.cancel()
            await asyncio.gather(run.task, return_exceptions=True)


async def test_unrated_image_can_remain_private_until_the_window_ends(world):
    brain, scope = world
    cycle = await feedback.prepare(brain, scope, background=True)
    run = start(cycle, minutes=20)
    assert await run.task == "elapsed"
    assert len(run.events) == 20
    assert [e.kind for e in run.events if e.kind in ("formed", "developed", "returned")] == ["formed"]
