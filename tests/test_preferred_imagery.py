"""A learned detail can influence an unseen composition without specifying its topic."""
from pathlib import Path
from runpy import run_path
from shutil import copyfile

import pytest
from test_scene_preferences import rate, triples

from kristina_brain.image_affect import Feeling
from kristina_brain.interaction import Settings
from kristina_brain.private_loop import start
from kristina_brain.scene_preferences import open_study


@pytest.fixture
async def bridge(tmp_path, monkeypatch):
    folder = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(folder))
    probe = run_path(str(folder / "topic_choice_probe.py"))
    path = tmp_path / "bridge.db"
    await probe["prepare"](path, (12, 0, 0), probe["SITES"], probe["SITES"])
    return path, probe


async def trained(brain, probe, winner, *, include_bridge=False):
    study = await open_study(brain, probe["SCOPE"], observer_id=probe["AUTHOR"])
    groups = [g for g in triples(study) if include_bridge or g[0].place.value != "p0"]
    for block in (0, 1):
        await rate(study, block, groups, winner)
    assert study.preference("detail").selected == winner
    return study


async def test_only_the_held_out_detail_can_change_and_the_other_options_remain_possible(bridge):
    base, probe = bridge
    path = base.with_name("trial.db")

    async def trial(seed, winner=None, *, include_bridge=False):
        copyfile(base, path)
        async with probe["world"](path, probe["AT"]) as brain:
            study = await trained(brain, probe, winner, include_bridge=include_bridge) if winner else None
            before = study.checkpoint() if study else None
            settings = Settings(seed=seed, timed_revisit=True, detail_study=study)
            cycle = await brain.interaction(probe["SCOPE"], observer_id=probe["AUTHOR"], settings=settings)
            await cycle.recover(probe["scripted"](action="pause", minutes=30))
            with probe["passive"](path):
                images = []

                async def judge(image):
                    images.append(image)
                    return Feeling.parse("n0")

                run = start(cycle, minutes=31, judge=judge)
                assert await run.task == "elapsed"
                assert not await brain.store.list_intentions(probe["SCOPE"])
                image, = images
                if study:
                    assert study.checkpoint() == before
                return image

    # These seeds produce the same unaided scene, but allow different responses to preference.
    baseline = await trial(1004)
    assert baseline.key == ("a2", "p0", "d0")
    for detail in ("d1", "d2"):
        changed = await trial(1004, detail)
        assert (changed.activity, changed.place) == (baseline.activity, baseline.place)
        assert changed.detail.value == detail and changed.detail.source_id == f"sense.{detail[1]}"
    assert await trial(1004, "d1", include_bridge=True) == baseline
    assert await trial(1018, "d1") == baseline


async def test_identical_journals_do_not_share_live_preferences(bridge):
    path, probe = bridge
    other = path.with_name("copy.db")
    copyfile(path, other)
    async with probe["world"](path, probe["AT"]) as source, probe["world"](other, probe["AT"]) as target:
        study = await trained(source, probe, "d1")
        settings = Settings(seed=1004, timed_revisit=True, detail_study=study)
        with pytest.raises(ValueError):
            await target.interaction(probe["SCOPE"], observer_id=probe["AUTHOR"], settings=settings)
        await source.ingest_message(scope_id=probe["SCOPE"], event_id="new-turn", user_input="Ты здесь?")
        with pytest.raises(ValueError):
            await source.interaction(probe["SCOPE"], observer_id=probe["AUTHOR"], settings=settings)


async def test_pending_judgment_cannot_supply_preferences_to_an_interaction(bridge):
    path, probe = bridge
    async with probe["world"](path, probe["AT"]) as brain:
        study = await trained(brain, probe, "d1")
        settings = Settings(seed=1004, timed_revisit=True, detail_study=study)

        async def judge(image):
            with pytest.raises(ValueError):
                await brain.interaction(probe["SCOPE"], observer_id=probe["AUTHOR"], settings=settings)
            return Feeling.parse("n0")

        bridge_image = next(im for im in study.images if im.place.value == "p0")
        await study.assess(0, bridge_image, judge)
        assert study.preference("detail").status == "unbalanced"


async def test_new_reactions_can_change_a_later_cycle_but_cannot_rewrite_an_open_one(bridge):
    base, probe = bridge
    path = base.with_name("later.db")
    copyfile(base, path)
    async with probe["world"](base, probe["AT"]) as brain:
        study = await trained(brain, probe, "d1")
        config = Settings(seed=1004, compose_imagery=True, detail_study=study)
        scope, author = probe["SCOPE"], probe["AUTHOR"]
        frozen = await brain.interaction(scope, observer_id=author, settings=config)
        # A response arrived after the snapshot. The new, incomplete comparison must
        # no longer steer another attempt, even though there was a strong winner.
        image = next(im for im in study.images if im.key == ("a2", "p0", "d0"))

        async def judge(_):
            return Feeling.parse("j2")

        await study.assess(0, image, judge)
        await frozen.recover(probe["scripted"](action="pause", minutes=30))
        brain.clock.advance(minutes=30)
        assert (await frozen.observe()).imagination.composition.image.detail.value == "d1"
        saved = study.checkpoint()

    async with probe["world"](path, probe["AT"]) as brain:
        updated_study = await open_study(brain, scope, observer_id=author, checkpoint=saved)
        cycle = await brain.interaction(scope, observer_id=author,
                                        settings=Settings(seed=1004, compose_imagery=True, detail_study=updated_study))
        await cycle.recover(probe["scripted"](action="pause", minutes=30))
        brain.clock.advance(minutes=30)
        assert (await cycle.observe()).imagination.composition.image.detail.value == "d0"


async def test_returning_to_the_same_activity_cannot_restore_a_used_favourite(bridge):
    path, probe = bridge
    async with probe["world"](path, probe["AT"]) as brain:
        study = await trained(brain, probe, "d1")
        settings = Settings(seed=1004, timed_revisit=True, detail_study=study)
        cycle = await brain.interaction(probe["SCOPE"], observer_id=probe["AUTHOR"], settings=settings)
        await cycle.recover(probe["scripted"](action="pause", minutes=30))
        keys = []

        async def judge(image):
            keys.append(image.key)
            return Feeling.parse("j2")

        with probe["passive"](path):
            run = start(cycle, minutes=360, judge=judge, episode_limit=2)
            assert await run.task == "spent"
            first, second = keys
            assert first == ("a2", "p0", "d1")
            assert second[:2] == first[:2] and second[2] != first[2]
            assert [event.image for event in run.events if event.kind == "returned"] == [0, 1]
