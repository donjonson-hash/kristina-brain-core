"""A fading, image-specific joy can permit one private return after a pause."""
from pathlib import Path
from runpy import run_path
from unittest.mock import AsyncMock

import pytest
import test_image_feedback as feedback
from test_image_value import prepare
from test_preview_isolation import snapshot

from kristina_brain import MemoryInterpretation
from kristina_brain.image_affect import Feeling

world = feedback.world


async def test_first_eligible_minute_returns_only_the_original_and_spends_it(world):
    brain, scope = world
    cycle = await prepare(brain, scope, "one_day", affective_revisit=True)
    before = await snapshot(brain.store, scope)
    first = await cycle.observe()
    image = first.imagination.composition.image
    judge = AsyncMock(return_value=Feeling("joy", 1))
    await cycle.appraise_image(first, judge)
    brain.clock.advance(minutes=120)
    waiting = (await cycle.observe()).revisit
    assert waiting.status == "waiting" and waiting.image is waiting.basis is None

    brain.clock.advance(minutes=1)
    frame = await cycle.observe()
    result = frame.revisit
    assert result.status == "returned" and result.basis == "affect"
    assert result.image is image and result.created_at == first.at and result.variation is None
    assert frame.work is frame.reading is frame.outreach is frame.imagination is None
    option, = result.options
    assert option.score == 0 and not any(option.links)
    effect, = await cycle.image_contributions(frame)
    assert option.joy == effect.delta["happiness"] > 0
    assert await result.is_current(brain, scope, observer_id="writer")
    assert not await result.is_current(brain, scope, observer_id="other")
    assert await cycle.observe() is frame
    with pytest.raises(ValueError):
        await cycle.appraise_image(frame, judge)
    judge.assert_awaited_once_with(image)

    brain.clock.advance(minutes=1)
    spent = (await cycle.observe()).revisit
    assert spent.status == "spent" and spent.image is spent.basis is None
    assert not await result.is_current(brain, scope, observer_id="writer")
    assert await snapshot(brain.store, scope) == before


@pytest.mark.parametrize("enabled,code,expected", [
    (False, "j3", None), (True, None, None), (True, "a3", 0.0), (True, "j1", 0.00625),
])
async def test_no_forced_return_at_three_hours(world, enabled, code, expected):
    brain, scope = world
    cycle = await prepare(brain, scope, "one_day", affective_revisit=enabled)
    first = await cycle.observe()
    if code:
        await cycle.appraise_image(first, AsyncMock(return_value=Feeling.parse(code)))
    brain.clock.advance(hours=3)
    frame = await cycle.observe()
    result = frame.revisit
    assert result.status == "weak" and result.image is result.basis is None
    option, = result.options
    if expected is None:
        assert option.joy is None
    else:
        assert option.joy == pytest.approx(expected, abs=0.0001)
    if not enabled:
        assert (await cycle.image_state(frame)).delta["happiness"] > 0.01


async def test_history_retains_priority_and_its_original_variation(world):
    brain, scope = world
    cycle = await prepare(brain, scope, "vary", affective_revisit=True)
    first = await cycle.observe()
    await cycle.appraise_image(first, AsyncMock(return_value=Feeling("joy", 3)))
    brain.clock.advance(hours=3)
    frame = await cycle.observe()
    assert (await cycle.image_state(frame)).delta["happiness"] > 0.01
    assert frame.revisit.basis == "history"
    assert frame.revisit.image is first.imagination.composition.image
    assert frame.revisit.variation.image.key == ("read", "pier", "fog")


async def test_eight_hour_boundary_erases_image_and_private_response(world):
    brain, scope = world
    cycle = await prepare(brain, scope, "one_day", affective_revisit=True)
    first = await cycle.observe()
    await cycle.appraise_image(first, AsyncMock(return_value=Feeling("joy", 3)))
    brain.clock.advance(minutes=480)
    frame = await cycle.observe()
    assert frame.revisit.status == "expired"
    assert frame.revisit.image is frame.revisit.basis is None
    assert not frame.revisit.options and not await cycle.image_contributions(frame)


async def test_joy_cannot_recover_a_withdrawn_source(world):
    brain, scope = world
    cycle = await prepare(brain, scope, "one_day", affective_revisit=True)
    first = await cycle.observe()
    detail = first.imagination.composition.image.detail
    await cycle.appraise_image(first, AsyncMock(return_value=Feeling("joy", 3)))
    brain.clock.advance(hours=1)
    await brain.interpret_memory(scope, interpretation=MemoryInterpretation(
        source_id=detail.source_id, source_revision=detail.revision, interpretation_id="withdraw",
        zone="semantic", expected_version=1, meaning_id=None,
    ))
    brain.clock.advance(hours=2)
    frame = await cycle.observe()
    assert frame.status == "stale" and frame.revisit is None
    with pytest.raises(ValueError):
        await cycle.image_contributions(frame)


async def test_swap_assigned_joy_between_two_already_formed_images(tmp_path, monkeypatch):
    folder = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(folder))
    probe = run_path(str(folder / "image_return_probe.py"))
    rows = await probe["controls"](tmp_path)
    assert rows and all(row["keys"][0] != row["keys"][1] for row in rows)
