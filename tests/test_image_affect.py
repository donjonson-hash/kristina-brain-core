"""A private image can affect its own interaction without changing the stored relationship."""
import asyncio
import os
from dataclasses import replace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from test_image_value import prepare
from test_impulse import ENABLED
from test_preview_isolation import session, snapshot

from kristina_brain import MemoryInterpretation
from kristina_brain.emotions import FAST_STATE_KEYS
from kristina_brain.image_affect import Feeling, model_judge


@pytest.fixture(params=["sqlite", "postgres"])
async def scene(request, tmp_path):
    database = tmp_path / "image_affect.db" if request.param == "sqlite" else os.getenv("TEST_DATABASE_URL")
    if not database:
        pytest.skip("PostgreSQL runs in CI")
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        cycle = await prepare(brain, scope, "two_days")
        yield brain, scope, cycle, await cycle.observe()


async def test_one_private_response_decays_without_reappraising_the_returned_image(scene):
    brain, scope, cycle, frame = scene
    before = await snapshot(brain.store, scope)
    initial = await cycle.image_state(frame)
    assert initial.feeling is None and initial.state == initial.baseline
    assert not any(initial.delta.values())

    judge = AsyncMock(return_value=Feeling("joy", 2))
    result = await cycle.appraise_image(frame, judge)
    assert judge.await_args.args[0] is frame.imagination.composition.image
    assert result.feeling == Feeling("joy", 2)
    assert result.baseline == initial.baseline
    assert result.delta.keys() == result.baseline.keys() == result.state.keys() == set(FAST_STATE_KEYS)
    assert result.delta["happiness"] > 0 and result.delta["loneliness"] == 0
    for axis, change in result.delta.items():
        assert 0 <= result.state[axis] <= 1
        assert result.state[axis] == pytest.approx(result.baseline[axis] + change, abs=0.0002)
    assert await cycle.image_state(frame) == result
    assert await cycle.appraise_image(await cycle.observe(), judge) == result

    brain.clock.advance(hours=1)
    later = await cycle.observe()
    faded = await cycle.image_state(later)
    assert faded.feeling is None
    assert faded.delta == pytest.approx({k: v / 2 for k, v in result.delta.items()}, abs=0.0002)
    with pytest.raises(ValueError):
        await cycle.appraise_image(frame, judge)
    with pytest.raises(ValueError):
        await cycle.image_state(frame)

    brain.clock.advance(hours=2)
    returned = await cycle.observe()
    assert returned.revisit.image is frame.imagination.composition.image
    with pytest.raises(ValueError):
        await cycle.appraise_image(returned, judge)
    judge.assert_awaited_once()
    assert await snapshot(brain.store, scope) == before


async def test_neutral_judge_allows_observation_but_excludes_another_judge(scene):
    brain, scope, cycle, frame = scene
    before = await snapshot(brain.store, scope)
    duplicate = AsyncMock(return_value=Feeling("joy", 2))
    with pytest.raises(ValueError):
        await cycle.appraise_image(replace(frame), duplicate)

    async def judge(image):
        assert await cycle.observe() is frame
        with pytest.raises(ValueError):
            await asyncio.create_task(cycle.appraise_image(frame, duplicate))
        return Feeling("neutral", 0)

    async with asyncio.timeout(5):
        result = await cycle.appraise_image(frame, judge)
    duplicate.assert_not_awaited()
    assert result.feeling == Feeling("neutral", 0)
    assert result.state == result.baseline
    assert result.delta == dict.fromkeys(FAST_STATE_KEYS, 0.0)
    assert await snapshot(brain.store, scope) == before


@pytest.mark.parametrize("change", ["clock", "memory"])
async def test_judgement_is_discarded_when_its_inputs_change(scene, change):
    brain, scope, cycle, frame = scene
    expected = None

    async def judge(image):
        nonlocal expected
        if change == "clock":
            brain.clock.advance(minutes=1)
        else:
            await brain.interpret_memory(scope, interpretation=MemoryInterpretation(
                source_id=image.detail.source_id, source_revision=image.detail.revision,
                interpretation_id="withdraw", zone="semantic", expected_version=1, meaning_id=None,
            ))
        expected = await snapshot(brain.store, scope)
        return Feeling("joy", 2)

    with pytest.raises(ValueError):
        await cycle.appraise_image(frame, judge)
    assert await snapshot(brain.store, scope) == expected
    if change == "clock":
        current = await cycle.image_state(await cycle.observe())
        assert current.feeling is None and not any(current.delta.values())


async def test_bad_response_does_not_replace_indifference_or_consume_a_scene(scene):
    brain, scope, cycle, frame = scene
    before = await snapshot(brain.store, scope)
    actor = AsyncMock(side_effect=["n2", "j3 and send it", "d2"])

    def render(image):
        assert image is frame.imagination.composition.image
        return "Я на причале и читаю вслух под дождём."

    judge = model_judge(render, actor)
    for _ in range(2):
        with pytest.raises(ValueError):
            await cycle.appraise_image(frame, judge)
        assert (await cycle.image_state(frame)).feeling is None
    result = await cycle.appraise_image(frame, judge)
    assert result.feeling == Feeling("disappointment", 2)
    assert result.delta["happiness"] < 0 and result.delta["irritation"] > 0
    assert result.delta["loneliness"] == 0
    assert await snapshot(brain.store, scope) == before
