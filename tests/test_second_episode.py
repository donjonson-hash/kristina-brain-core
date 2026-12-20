"""A second episode needs fresh material, its own feedback budget and an uninterrupted pause."""
import asyncio
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from unittest.mock import AsyncMock
from uuid import uuid4

import test_image_feedback as feedback
import test_interest_history
from test_composition import reply
from test_image_value import observation
from test_impulse import ENABLED
from test_interaction import rest
from test_interest_history import history
from test_preview_isolation import session, snapshot

from kristina_brain import image_value
from kristina_brain.composition import image_cues
from kristina_brain.image_affect import Feeling
from kristina_brain.interaction import Settings
from kristina_brain.private_loop import start


async def test_one_worker_can_finish_two_different_episodes_without_recovery_or_replay(tmp_path, monkeypatch):
    path, scope = tmp_path / "episodes.db", uuid4().hex
    async with session(path, ENABLED) as brain, asyncio.timeout(60):
        cycle = await feedback.prepare(brain, scope, background=True)
        before = await snapshot(brain.store, scope)
        began = brain.clock.now_utc()
        monkeypatch.setattr(image_value, "_first_choice", AsyncMock(side_effect=AssertionError("replayed minutes")))
        monkeypatch.setattr(cycle, "recover", AsyncMock(side_effect=AssertionError("another pause")))
        monkeypatch.setattr(brain, "preview_proactive", AsyncMock(side_effect=AssertionError("requested outreach")))
        judge = AsyncMock(side_effect=[Feeling.parse(code) for code in ("j2", "n0", "c2", "j2")])
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
            version = connection.execute("PRAGMA data_version").fetchone()
            run = start(cycle, minutes=420, judge=judge, second_episode=True)
            assert await run.task == "spent"
            assert connection.execute("PRAGMA data_version").fetchone() == version
        events = run.events
        assert [e.minute for e in events] == list(range(1, len(events) + 1))
        assert brain.clock.now_utc() == began + timedelta(minutes=len(events))
        assert [(e.episode, e.kind, e.image) for e in events if e.image is not None] == [
            (1, "formed", 0), (1, "developed", 1), (1, "returned", 0),
            (2, "formed", 2), (2, "developed", 3), (2, "returned", 3),
        ]
        first_end, second_end = [e for e in events if e.kind == "spent"]
        second = next(e for e in events if e.episode == 2 and e.kind == "formed")
        assert first_end.minute + 1 < second.minute < second_end.minute == len(events)
        assert any(e.kind == "between" and first_end.minute < e.minute < second.minute for e in events)
        images = [call.args[0] for call in judge.await_args_list]
        assert len(images) == len({image.key for image in images}) == 4
        assert all(image.origin == "imagination" and image.place == images[0].place for image in images)
        assert images[2].activity != images[3].activity and images[2].detail == images[3].detail
        assert await snapshot(brain.store, scope) == before


async def test_message_between_episodes_invalidates_the_pending_start(tmp_path):
    scope = uuid4().hex
    async with session(tmp_path / "interrupted.db", ENABLED) as brain, asyncio.timeout(60):
        cycle = await feedback.prepare(brain, scope, background=True)
        judge = AsyncMock(side_effect=[Feeling.parse("j2"), Feeling.parse("n0")])
        run = start(cycle, minutes=260, judge=judge, second_episode=True, interval_seconds=0.001)
        try:
            while not run.task.done():
                events = run.events
                if events and events[-1].kind == "between":
                    break
                await asyncio.sleep(0.001)
            else:
                raise AssertionError(f"no interval between episodes, ended with {await run.task}")
            await brain.ingest_message(scope_id=scope, event_id="visitor", user_input="Ты здесь?")
            expected = await snapshot(brain.store, scope)
            assert await run.task == "stale"
            assert judge.await_count == 2
            assert not any(e.episode == 2 and e.kind == "formed" for e in run.events)
            assert await snapshot(brain.store, scope) == expected
        finally:
            if not run.task.done():
                run.task.cancel()
                await asyncio.gather(run.task, return_exceptions=True)


async def test_only_one_possible_scene_cannot_be_generated_again_as_a_new_episode(tmp_path):
    scope = uuid4().hex
    async with session(tmp_path / "exhausted.db", ENABLED) as brain, asyncio.timeout(60):
        await history(brain, scope, "three_days")
        await reply(brain, scope, "read", "Я читаю вслух.", "statement", image_cues(activity="read"))
        await observation(brain, scope, "rain", "Пошёл дождь.", image_cues(detail="rain"))
        await reply(brain, scope, "story", "В моём рассказе наступил вечер.", "fiction", ["theme.story"])
        await reply(brain, scope, "place", "Возможно, я окажусь на причале.", "hypothesis",
                    ["theme.story", "topic.a", *image_cues(place="pier")])
        fast = await brain.store.load_fast_state(scope)
        fast["state"]["curiosity"] = 0.85
        await brain.store.save_fast_state_atomic(scope, fast)
        state = await brain.homeostasis.load_state(scope)
        state.energy.v_cognitive = 0.965
        await brain.homeostasis.save_state(scope, state)
        cycle = await brain.interaction(scope, observer_id="writer", settings=Settings(timed_revisit=True))
        await cycle.recover(rest)
        judge = AsyncMock(return_value=Feeling.parse("j2"))
        run = start(cycle, minutes=260, judge=judge, second_episode=True)
        assert await run.task == "exhausted"
        assert run.events[-1].kind == "exhausted"
        assert [e.kind for e in run.events if e.image is not None] == ["formed", "returned"]
        judge.assert_awaited_once()


async def test_night_during_the_gap_prevents_an_otherwise_available_restart(tmp_path, monkeypatch):
    # Same input clock, history and ratings. Only the beginning of quiet hours differs.
    monkeypatch.setattr(test_interest_history, "NOON", test_interest_history.NOON + timedelta(minutes=15))
    outcomes = []
    for hour in (15, 20):
        profile = replace(ENABLED, night_hours=(hour, 23))
        scope = uuid4().hex
        async with session(tmp_path / f"night{hour}.db", profile) as brain, asyncio.timeout(60):
            cycle = await feedback.prepare(brain, scope, background=True)
            ratings = iter(["j2", "n0", "n0"])

            async def judge(image, answers=ratings):
                return Feeling.parse(next(answers))

            run = start(cycle, minutes=200, judge=judge, second_episode=True)
            assert await run.task == "elapsed"
            assert any(e.kind == "spent" for e in run.events)
            outcomes.append(run.events)
    night, day = outcomes
    first_end = next(e.minute for e in day if e.kind == "spent")
    assert night[:first_end] == day[:first_end]
    assert all(e.kind == "between" for e in night[first_end:])
    assert any(e.episode == 2 and e.kind == "formed" for e in day)
