"""A private reaction can guide just the next minute of an imagined scene."""
import json
import os
from pathlib import Path
from runpy import run_path
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from test_composition import reply
from test_image_value import observation
from test_impulse import ENABLED
from test_interaction import rest
from test_interest_history import history
from test_preview_isolation import session, snapshot

from kristina_brain.composition import image_cues
from kristina_brain.image_affect import Feeling
from kristina_brain.interaction import Settings


@pytest.fixture(params=["sqlite", "postgres"])
async def world(request, tmp_path):
    database = tmp_path / "image_feedback.db" if request.param == "sqlite" else os.getenv("TEST_DATABASE_URL")
    if not database:
        pytest.skip("PostgreSQL runs in CI")
    async with session(database, ENABLED) as brain:
        yield brain, uuid4().hex


async def prepare(brain, scope, *, single_detail=False, background=False):
    await history(brain, scope, "three_days")
    for activity, text in (("read", "Я читаю вслух."), ("sing", "Я пою."), ("draw", "Я рисую.")):
        await reply(brain, scope, activity, text, "statement", image_cues(activity=activity))
    await observation(brain, scope, "rain", "Пошёл дождь.", image_cues(detail="rain"))
    if not single_detail:
        await observation(brain, scope, "fog", "Опустился туман.", image_cues(detail="fog"))
        await observation(brain, scope, "wind", "Поднялся ветер.", image_cues(detail="wind"))
    await reply(brain, scope, "story", "В моём рассказе наступил вечер.", "fiction", ["theme.story"])
    await reply(brain, scope, "place", "Возможно, я окажусь на причале.", "hypothesis",
                ["theme.story", "topic.a", *image_cues(place="pier")])
    fast = await brain.store.load_fast_state(scope)
    fast["state"]["curiosity"] = 0.85
    await brain.store.save_fast_state_atomic(scope, fast)
    state = await brain.homeostasis.load_state(scope)
    state.energy.v_cognitive = 0.965
    await brain.homeostasis.save_state(scope, state)
    settings = Settings(image_feedback=True, timed_revisit=background)
    cycle = await brain.interaction(scope, observer_id="writer", settings=settings)
    await cycle.recover(rest)
    if not background:
        brain.clock.advance(minutes=15)
    return cycle


async def assert_finished(brain, cycle):
    for step in ("ended", "quiet"):
        brain.clock.advance(minutes=1)
        frame = await cycle.observe()
        assert frame.thought_step == step
        assert not frame.imagination.branches
        assert not frame.imagination.composition or frame.imagination.composition.image is None


@pytest.mark.parametrize("feeling", [Feeling("joy", 2), Feeling("curiosity", 2)])
async def test_one_response_changes_one_part_for_one_minute(world, feeling):
    brain, scope = world
    cycle = await prepare(brain, scope)
    before = await snapshot(brain.store, scope)
    first = await cycle.observe()
    original = first.imagination.composition.image
    judge = AsyncMock(return_value=feeling)
    await cycle.appraise_image(first, judge)
    assert await cycle.observe() is first
    brain.clock.advance(minutes=1)
    second = await cycle.observe()
    assert second.thought_step == "develop"
    assert await cycle.observe() is second
    image = second.imagination.composition.image
    assert image.origin == "imagination" and image.place == original.place
    assert image.key != original.key
    assert second.imagination.feedback.parent == original.key
    if feeling.kind == "joy":
        assert image.activity == original.activity and image.detail != original.detail
    else:
        assert image.detail == original.detail and image.activity != original.activity
    assert second.imagination.wish is second.reading.intention is second.work is None
    # A third variant is available and the affect lingers, but the response was spent.
    state = await cycle.image_state(second)
    assert state.feeling is None and any(state.delta.values())
    await assert_finished(brain, cycle)
    judge.assert_awaited_once_with(original)
    assert await snapshot(brain.store, scope) == before


@pytest.mark.parametrize("feeling,single_detail", [
    (None, False), (Feeling("neutral", 0), False), (Feeling("joy", 2), True),
])
async def test_no_response_or_no_matching_variant_ends_the_scene(world, feeling, single_detail):
    brain, scope = world
    cycle = await prepare(brain, scope, single_detail=single_detail)
    before = await snapshot(brain.store, scope)
    first = await cycle.observe()
    assert first.imagination.composition.image is not None
    if feeling:
        await cycle.appraise_image(first, AsyncMock(return_value=feeling))
    await assert_finished(brain, cycle)
    assert await snapshot(brain.store, scope) == before


@pytest.mark.parametrize("interruption", ["gap", "message"])
async def test_feedback_cannot_cross_a_gap_or_new_message(world, interruption):
    brain, scope = world
    cycle = await prepare(brain, scope)
    await cycle.appraise_image(await cycle.observe(), AsyncMock(return_value=Feeling("joy", 2)))
    if interruption == "message":
        brain.clock.advance(minutes=1)
        await brain.ingest_message(scope_id=scope, event_id="visitor", user_input="Слышишь меня?")
    else:
        brain.clock.advance(minutes=2)
    before = await snapshot(brain.store, scope)
    frame = await cycle.observe()
    assert frame.status == ("stale" if interruption == "message" else "reflecting")
    assert frame.imagination is frame.thought_step is frame.outreach is None
    assert await snapshot(brain.store, scope) == before


async def test_paired_feedback_replay(monkeypatch, capsys):
    folder = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(folder))
    result = await run_path(str(folder / "image_feedback_probe.py"))["replay"]()
    rows = result.pop("rows")
    result.pop("scenes")
    assert result["trials"] == 297
    assert any(len(t["unlabelled"]["path"]) > 1 for t in rows)
    assert any(len(t["unlabelled"]["path"]) == 1 for t in rows)
    # Aggregate only the synthetic replay, never private records.
    with capsys.disabled():
        print("\nIMAGE_FEEDBACK", json.dumps(result))
        for arm in ("unlabelled", "own"):
            print("IMAGE_PATHS", arm, json.dumps([[p[0] for p in t[arm]["path"]] for t in rows]))
