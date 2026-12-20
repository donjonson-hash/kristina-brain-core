"""Balanced experiences can change a preference without writing it into dialogue memory."""
import asyncio
from pathlib import Path
from runpy import run_path
from unittest.mock import AsyncMock

import pytest

from kristina_brain import MemoryInterpretation
from kristina_brain.image_affect import Feeling
from kristina_brain.scene_preferences import open_study


@pytest.fixture
async def city(tmp_path, monkeypatch):
    folder = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(folder))
    probe = run_path(str(folder / "topic_choice_probe.py"))
    path = tmp_path / "city.db"
    await probe["prepare"](path, (0, 0, 0), probe["SITES"], probe["SITES"])
    return path, probe


def triples(study):
    pairs = sorted({scene.key[:2] for scene in study.images})
    return [tuple(scene for scene in study.images if scene.key[:2] == pair) for pair in pairs]


async def rate(study, block, groups, winner):
    async def judge(scene):
        return Feeling.parse("j2" if scene.detail.value == winner else "c3")

    for group in groups:
        for image in group:
            await study.assess(block, image, judge)


async def test_more_experience_can_remove_then_reverse_a_preference(city):
    path, probe = city
    async with probe["world"](path, probe["AT"]) as brain:
        study = await open_study(brain, probe["SCOPE"], observer_id=probe["AUTHOR"])
        groups = triples(study)
        assert study.preference("detail").selected is None
        with probe["passive"](path):
            for block in (0, 1):
                await rate(study, block, groups[:3], "d2")
            assert study.preference("detail").selected == "d2"
            for block in (0, 1):
                await rate(study, block, groups[3:6], "d1")
            assert await study.choose("detail", groups[-1]) is None
            for block in (0, 1):
                await rate(study, block, groups[6:8], "d1")
            chosen = await study.choose("detail", groups[-1][::-1])
            assert chosen.key == (*groups[-1][0].key[:2], "d1")


async def test_disagreement_between_blocks_and_partial_holdout_contamination(city):
    path, probe = city
    async with probe["world"](path, probe["AT"]) as brain:
        study = await open_study(brain, probe["SCOPE"], observer_id=probe["AUTHOR"])
        groups = triples(study)
        await rate(study, 0, groups[:-1], "d0")
        await rate(study, 1, groups[:-1], "d2")
        assert study.preference("detail").selected is None
        assert await study.choose("detail", groups[-1]) is None
        await study.assess(0, groups[-1][0], AsyncMock(return_value=Feeling.parse("j1")))
        with pytest.raises(ValueError):
            await study.choose("detail", groups[-1])


async def test_restart_preserves_only_the_private_checkpoint_and_never_rejudges(city):
    path, probe = city
    scope, author = probe["SCOPE"], probe["AUTHOR"]
    async with probe["world"](path, probe["AT"]) as brain:
        study = await open_study(brain, scope, observer_id=author)
        groups = triples(study)
        for block in (0, 1):
            await rate(study, block, groups[:-1], "d0")
        saved = study.checkpoint()

    async with probe["world"](path, probe["AT"]) as brain:
        fresh = await open_study(brain, scope, observer_id=author)
        assert fresh.preference("detail").selected is None
        restored = await open_study(brain, scope, observer_id=author, checkpoint=saved)
        groups = triples(restored)
        judge = AsyncMock(return_value=Feeling.parse("n0"))
        await restored.assess(1, groups[0][0], judge)
        judge.assert_not_awaited()
        assert (await restored.choose("detail", groups[-1])).detail.value == "d0"
        with pytest.raises(ValueError):
            await open_study(brain, scope, observer_id="other", checkpoint=saved)
        with pytest.raises(ValueError):
            await open_study(brain, "other", observer_id=author, checkpoint=saved)


async def test_source_withdrawn_during_assessment_invalidates_the_reply_and_checkpoint(city):
    path, probe = city
    scope, author = probe["SCOPE"], probe["AUTHOR"]
    async with probe["world"](path, probe["AT"]) as brain:
        study = await open_study(brain, scope, observer_id=author)
        saved = study.checkpoint()

        withdrawn = asyncio.Event()

        async def withdraw(image):
            await brain.interpret_memory(scope, interpretation=MemoryInterpretation(
                source_id=image.detail.source_id, source_revision=image.detail.revision,
                interpretation_id="withdraw", zone="semantic", expected_version=1, meaning_id=None,
            ))
            withdrawn.set()
            return Feeling.parse("j3")

        async with asyncio.timeout(10):
            with pytest.raises(ValueError):
                await study.assess(0, study.images[0], withdraw)
        assert withdrawn.is_set()
        with pytest.raises(ValueError):
            await open_study(brain, scope, observer_id=author, checkpoint=saved)


async def test_clock_rewind_cannot_present_scenes_from_the_future(city):
    path, probe = city
    async with probe["world"](path, probe["AT"]) as brain:
        study = await open_study(brain, probe["SCOPE"], observer_id=probe["AUTHOR"])
        brain.clock.advance(minutes=-60)
        judge = AsyncMock(return_value=Feeling.parse("j3"))
        with pytest.raises(ValueError):
            await study.assess(0, study.images[0], judge)
        judge.assert_not_awaited()
