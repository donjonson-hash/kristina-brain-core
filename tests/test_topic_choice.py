"""A return to the same subject still requires a new scene and its own appraisal."""
import asyncio
from pathlib import Path
from runpy import run_path
from unittest.mock import AsyncMock
from uuid import uuid4

from test_composition import reply
from test_image_value import observation
from test_impulse import ENABLED
from test_interaction import rest
from test_interest_history import history
from test_preview_isolation import session, snapshot

from kristina_brain.composition import image_cues
from kristina_brain.image_affect import Feeling
from kristina_brain.interaction import Settings
from kristina_brain.private_loop import start


async def one_topic(brain, scope):
    await history(brain, scope, "three_days")
    for activity, words in (("draw", "Я рисую."), ("read", "Я читаю."), ("sing", "Я пою.")):
        await reply(brain, scope, activity, words, "statement", image_cues(activity=activity))
    await observation(brain, scope, "rain", "Идёт дождь.", image_cues(detail="rain"))
    await reply(brain, scope, "story", "В рассказе наступило утро.", "fiction", ["theme.story"])
    await reply(brain, scope, "place", "Может быть, я окажусь на причале.", "hypothesis",
                ["theme.story", "topic.a", *image_cues(place="pier")])
    fast = await brain.store.load_fast_state(scope)
    fast["state"]["curiosity"] = 0.85
    await brain.store.save_fast_state_atomic(scope, fast)
    local = await brain.homeostasis.load_state(scope)
    local.energy.v_cognitive = 0.965
    await brain.homeostasis.save_state(scope, local)
    cycle = await brain.interaction(scope, observer_id="writer", settings=Settings(timed_revisit=True))
    await cycle.recover(rest)
    return cycle


async def test_three_visits_exclude_every_prior_scene_and_require_fresh_interest(tmp_path):
    scope = uuid4().hex
    async with session(tmp_path / "three.db", ENABLED) as brain, asyncio.timeout(60):
        cycle = await one_topic(brain, scope)
        before = await snapshot(brain.store, scope)
        judge = AsyncMock(return_value=Feeling.parse("j2"))
        run = start(cycle, minutes=540, judge=judge, episode_limit=3)
        assert await run.task == "spent"
        assert [(e.episode, e.kind, e.image) for e in run.events if e.image is not None] == [
            (1, "formed", 0), (1, "returned", 0),
            (2, "formed", 1), (2, "returned", 1),
            (3, "formed", 2), (3, "returned", 2),
        ]
        assert judge.await_count == 3
        assert {call.args[0].key for call in judge.await_args_list} == {
            (activity, "pier", "rain") for activity in ("draw", "read", "sing")
        }
        _, second, third = [e.minute for e in run.events if e.kind == "formed"]
        first_end, second_end, _ = [e.minute for e in run.events if e.kind == "spent"]
        # The extra visit should slow the third start even though the second image was rewarding.
        assert third - second_end > second - first_end > 1
        assert await snapshot(brain.store, scope) == before


async def test_two_rewarding_visits_cannot_supply_a_return_to_a_neutral_third_scene(tmp_path):
    scope = uuid4().hex
    async with session(tmp_path / "neutral.db", ENABLED) as brain, asyncio.timeout(60):
        cycle = await one_topic(brain, scope)
        judge = AsyncMock(side_effect=[Feeling.parse(code) for code in ("j2", "j2", "n0")])
        run = start(cycle, minutes=540, judge=judge, episode_limit=3)
        assert await run.task == "elapsed"
        assert [e.episode for e in run.events if e.kind == "returned"] == [1, 2]
        third, = [e for e in run.events if e.kind == "formed" and e.episode == 3]
        assert run.events[-1].minute - third.minute > 120
        assert run.events[-1].kind == "weak"


async def test_three_equal_topics_stay_quiet_and_reversal_preserves_a_real_switch(tmp_path, monkeypatch):
    folder = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(folder))
    probe = run_path(str(folder / "topic_choice_probe.py"))
    prepare, sample = probe["prepare"], probe["sample"]
    sites = (0, 1, 2)
    quiet = tmp_path / "tie.db"
    await prepare(quiet, (12, 12, 12), sites, sites)
    status, seen, _, spans = await sample(quiet)
    assert status == "quiet" and not seen and spans[-1][-1] == "tie"

    for i, order in enumerate((sites, sites[::-1])):
        path = tmp_path / f"switch-{i}.db"
        await prepare(path, (8, 12, 10), order, (1, 2, 0))
        status, seen, _, spans = await sample(path)
        assert status == "spent"
        assert [place for _, place, _ in seen] == [1, 2, 1]
        assert seen[0] != seen[2]
        assert [span[3] for span in spans if span[2] == "spent"] == [1, 2, 3]
