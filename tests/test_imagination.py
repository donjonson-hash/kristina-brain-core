"""A private association, a past wish and an actual outcome have distinct evidence."""
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import MemorySource
from kristina_brain.imagination import Budget, preview_imagination


@pytest.fixture
def demo(monkeypatch):
    folder = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(folder))
    return run_path(str(folder / "imagination.py"))


@asynccontextmanager
async def session(demo, path, enabled=True):
    brain = demo["engine"](path, enabled)
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def test_restart_same_image_different_attitude_and_no_false_fact(tmp_path, demo):
    control = await demo["replay"](tmp_path)
    wish, habit = control["wish"], control["habit"]
    assert wish["branches"] == habit["branches"] == [[
        {"source_id": "reply.story", "kind": "fiction"},
        {"source_id": "reply.practice", "kind": "statement"},
    ]]
    assert wish["wish"]["plan"] == ("write", "read") and habit["wish"] is None
    assert wish["after_withdrawal"] == {"status": "imagined", "wish": None, "lemon": "unknown"}


async def record(brain, key, kind, themes):
    brain.clock.advance(minutes=1)
    event = "reply." + key
    await brain.record_assistant_reply(
        scope_id="demo", reply_id=event, reply_text="Отдельный фрагмент.", memory_cues=themes,
    )
    await brain.record_memory_source("demo", source=MemorySource(
        source_id=key, observer_id="writer", author_id="writer", event_id=event,
        channel="reply", delivery_id=key, kind=kind, occurred_at=brain.clock.now_utc(),
    ))


async def quiet(brain, **options):
    return await preview_imagination(brain, "demo", observer_id="writer", seed=69, **options)


async def test_linked_fragments_keep_origins_and_do_not_force_a_wish(tmp_path, demo):
    async with session(demo, tmp_path / "free.db") as brain:
        assert (await quiet(brain)).status == "quiet"
        await record(brain, "machine", "fiction", ["theme.motion"])
        await record(brain, "wheel", "hypothesis", ["theme.motion", "theme.time"])
        await record(brain, "clock", "statement", ["theme.time"])
        await record(brain, "other", "statement", ["theme.sea"])
        current = await quiet(brain, budget=Budget(branches=1, depth=3, steps=5))
        assert current.steps == 5 and current.wish is None
        branch, = current.branches
        assert branch.origin == "imagination"
        assert [(r.source_id, r.kind) for r in branch.fragments] == [
            ("machine", "fiction"), ("wheel", "hypothesis"), ("clock", "statement"),
        ]
        small = await quiet(brain, budget=Budget(steps=1))
        assert small.steps == 1 and small.branches[0].fragments == branch.fragments[:1]
        assert "machine" not in repr(current)
        await brain.ingest_message(scope_id="demo", event_id="next", user_input="Привет.")
        assert not await current.is_current(brain, "demo", observer_id="writer")


async def test_no_extra_pulse_on_low_energy_stop_or_timeout(tmp_path, demo, monkeypatch):
    path = tmp_path / "stop.db"
    async with session(demo, path) as brain:
        await record(brain, "sea", "dream", ["theme.sea"])
        assert (await quiet(brain)).branches[0].fragments[0].kind == "dream"
        stop = asyncio.Event()
        with monkeypatch.context() as patch:
            read = brain.store.find_memory_entries

            async def interrupted(*args, **kwargs):
                result = await read(*args, **kwargs)
                stop.set()
                return result

            patch.setattr(brain.store, "find_memory_entries", interrupted)
            stopped = await quiet(brain, stop=stop)
            assert stopped.status == "stopped" and not stopped.branches

            async def blocked(*args, **kwargs):
                await asyncio.Event().wait()

            patch.setattr(brain.store, "find_memory_entries", blocked)
            expired = await quiet(brain, budget=Budget(milliseconds=100))
            assert expired.status == "timeout" and not expired.branches

        # A timeout must release the snapshot and allow a real, unrelated write.
        state = await brain.homeostasis.load_state("demo")
        state.energy.v_cognitive = 0.01
        await brain.homeostasis.save_state("demo", state)
        before = await brain.store.get_homeostasis_state("demo")
        assert (await quiet(brain)).status == "quiet"
        assert await brain.store.get_homeostasis_state("demo") == before

    async with session(demo, path, enabled=False) as brain:
        assert (await quiet(brain)).status == "disabled"
        assert (await quiet(brain, budget=Budget(steps=0))).status == "stopped"
        with pytest.raises(ValueError):
            await quiet(brain, budget=Budget(depth=5))



async def test_same_idea_allows_two_futures_without_either_becoming_evidence(tmp_path, demo):
    async with session(demo, tmp_path / "branches.db") as brain:
        await record(brain, "draft", "fiction", ["theme.sea", "theme.stage"])
        await record(brain, "harbor", "hypothesis", ["theme.sea"])
        await record(brain, "theater", "hypothesis", ["theme.stage"])
        before = await brain.store.get_expectation_state("demo")
        branches = (await quiet(brain)).branches
        assert {tuple(f.source_id for f in b.fragments) for b in branches} == {
            ("draft", "harbor"), ("draft", "theater"),
        }
        assert len((await quiet(brain, budget=Budget(branches=1))).branches) == 1
        assert await brain.store.get_expectation_state("demo") == before


async def test_matching_revisions_in_parallel_worlds_cannot_validate_a_wish(tmp_path, demo):
    async with session(demo, tmp_path / "wish.db") as left, session(demo, tmp_path / "habit.db") as right:
        for brain, line in ((left, demo["WISH"]), (right, demo["HABIT"])):
            await demo["_record"](brain, "story", "В моём рассказе лимон плавает в чашке.", "fiction")
            await demo["_record"](brain, "practice", line)
        wish, habit = (await demo["_preview"](left), await demo["_preview"](right))
        assert wish.branches == habit.branches and wish.wish and not habit.wish
        for view, own, other in ((wish, left, right), (habit, right, left)):
            assert await view.is_current(own, "demo", observer_id="writer")
            assert not await view.is_current(other, "demo", observer_id="writer")


async def test_restart_requires_a_new_preview_of_the_same_story(tmp_path, demo):
    async with session(demo, tmp_path / "story.db") as brain:
        await demo["_record"](brain, "story", "В моём рассказе лимон плавает в чашке.", "fiction")
        before = await quiet(brain)
        assert await before.is_current(brain, "demo", observer_id="writer")
        now = brain.clock.now_utc()
    assert not await before.is_current(brain, "demo", observer_id="writer")
    async with session(demo, tmp_path / "story.db") as brain:
        brain.clock.set_utc(now)
        after = await quiet(brain)
        assert before.branches == after.branches
        assert not await before.is_current(brain, "demo", observer_id="writer")
        assert await after.is_current(brain, "demo", observer_id="writer")
