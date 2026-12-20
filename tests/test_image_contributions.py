"""Observe individual private responses without reviving the scene."""
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
import test_image_feedback as feedback
from test_image_value import prepare
from test_preview_isolation import snapshot

from kristina_brain.emotions import FAST_STATE_KEYS
from kristina_brain.image_affect import Feeling

world = feedback.world


async def test_opposite_responses_remain_distinguishable_after_the_scene_ends(world):
    brain, scope = world
    cycle = await feedback.prepare(brain, scope)
    before = await snapshot(brain.store, scope)
    first = await cycle.observe()
    joy, disappointment = Feeling("joy", 2), Feeling("disappointment", 3)
    judge = AsyncMock(side_effect=[joy, disappointment])
    await cycle.appraise_image(first, judge)
    brain.clock.advance(minutes=1)
    second = await cycle.observe()
    assert second.thought_step == "develop"
    await cycle.appraise_image(second, judge)
    await feedback.assert_finished(brain, cycle)

    brain.clock.advance(minutes=57)
    frame = await cycle.observe()
    state = await cycle.image_state(frame)
    assert frame.revisit.status == "waiting" and state.feeling is None
    assert abs(state.delta["happiness"]) < 0.001
    positive, negative = await cycle.image_contributions(frame)
    assert (positive.created_at, negative.created_at) == (first.at, second.at)
    assert (positive.feeling, negative.feeling) == (joy, disappointment)
    assert positive.delta["happiness"] == pytest.approx(0.05, abs=0.0002)
    assert negative.delta["happiness"] == pytest.approx(-0.0506, abs=0.0002)
    assert positive.delta["loneliness"] == negative.delta["loneliness"] == 0
    with pytest.raises(TypeError):
        positive.delta["happiness"] = 1.0
    assert await cycle.image_contributions(frame) == (positive, negative)
    assert await cycle.image_state(frame) == state
    assert judge.await_count == 2
    assert await snapshot(brain.store, scope) == before


@pytest.mark.parametrize("rated", [False, True])
async def test_unrated_and_neutral_scenes_are_distinct_even_after_stopping(world, rated):
    brain, scope = world
    cycle = await feedback.prepare(brain, scope)
    first = await cycle.observe()
    neutral = Feeling("neutral", 0)
    if rated:
        await cycle.appraise_image(first, AsyncMock(return_value=neutral))
    await feedback.assert_finished(brain, cycle)
    frame = await cycle.observe()
    assert not any((await cycle.image_state(frame)).delta.values())
    parts = await cycle.image_contributions(frame)
    if rated:
        item, = parts
        assert (item.created_at, item.feeling) == (first.at, neutral)
        assert item.delta == dict.fromkeys(FAST_STATE_KEYS, 0.0)
    else:
        assert parts == ()


@pytest.mark.parametrize("hours", [3, 8])
async def test_return_neither_restarts_nor_duplicates_a_response_and_expiry_clears_it(world, hours):
    brain, scope = world
    cycle = await prepare(brain, scope, "two_days")
    first = await cycle.observe()
    await cycle.appraise_image(first, AsyncMock(return_value=Feeling("joy", 2)))
    brain.clock.advance(hours=hours)
    frame = await cycle.observe()
    with pytest.raises(ValueError):
        await cycle.image_contributions(first)
    parts = await cycle.image_contributions(frame)
    if hours == 3:
        assert frame.revisit.status == "returned"
        item, = parts
        assert item.created_at == first.at
        assert item.delta["happiness"] == pytest.approx(0.0125, abs=0.0002)
    else:
        assert frame.revisit.status == "expired"
        assert parts == ()
    brain.clock.advance(minutes=1)
    spent = await cycle.observe()
    assert spent.revisit.status == "spent"
    with pytest.raises(ValueError):
        await cycle.image_contributions(spent)


async def test_a_copied_or_invalidated_frame_cannot_reveal_past_responses(world):
    brain, scope = world
    cycle = await feedback.prepare(brain, scope)
    first = await cycle.observe()
    await cycle.appraise_image(first, AsyncMock(return_value=Feeling("joy", 1)))
    with pytest.raises(ValueError):
        await cycle.image_contributions(replace(first))
    await brain.ingest_message(scope_id=scope, event_id="interrupt", user_input="Ты здесь?")
    with pytest.raises(ValueError):
        await cycle.image_contributions(first)
    stale = await cycle.observe()
    assert stale.status == "stale"
    with pytest.raises(ValueError):
        await cycle.image_contributions(stale)


async def test_second_response_only_keeps_the_room_left_on_the_scale(world):
    brain, scope = world
    cycle = await feedback.prepare(brain, scope)
    judge = AsyncMock(return_value=Feeling("curiosity", 3))
    await cycle.appraise_image(await cycle.observe(), judge)
    brain.clock.advance(minutes=1)
    second = await cycle.observe()
    before = await cycle.image_state(second)
    remaining = 1 - before.state["curiosity"]
    assert 0 < remaining < 0.16
    after = await cycle.appraise_image(second, judge)
    assert after.state["curiosity"] == 1
    brain.clock.advance(hours=1)
    frame = await cycle.observe()
    earlier, later = await cycle.image_contributions(frame)
    assert later.delta["curiosity"] == pytest.approx(remaining / 2, abs=0.0002)
    assert earlier.delta["curiosity"] > later.delta["curiosity"]
