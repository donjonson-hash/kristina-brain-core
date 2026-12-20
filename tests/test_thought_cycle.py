"""One private train of thought ends on exhaustion or a revision to its sources."""
import os
from pathlib import Path
from runpy import run_path
from unittest.mock import patch
from uuid import uuid4

import pytest
from test_impulse import ENABLED
from test_interaction import rest
from test_preview_isolation import session, snapshot

from kristina_brain import MemoryInterpretation, MemorySource
from kristina_brain.interaction import Settings


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "thought.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


async def story(brain, scope, key, text):
    sent = await brain.record_assistant_reply(
        scope_id=scope, reply_id=key, reply_text=text, memory_cues=["theme.harbor"],
    )
    assert sent["accepted"]
    saved = await brain.record_memory_source(scope, source=MemorySource(
        source_id=key, observer_id="writer", author_id="writer", event_id=key,
        channel="reply", kind="fiction", delivery_id=key, occurred_at=brain.clock.now_utc(),
    ))
    return saved["source"]["revision"]


async def test_single_image_exhausts_once_without_creating_an_intention(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        await story(brain, scope, "boat", "В моём рассказе лодка вышла в море.")
        cycle = await brain.interaction(scope, observer_id="writer", settings=Settings(continuous_imagination=True))
        assert cycle.initial.imagination.status == "imagined"
        assert (await cycle.recover(rest)).imagination is None
        before = await snapshot(brain.store, scope)
        brain.clock.advance(minutes=15)
        first = await cycle.observe()
        assert first.imagination.status == "imagined" and first.reading.intention is None
        assert first.imagination.branches[0].fragments[0].source_id == "boat"
        assert await cycle.observe() is first
        for _ in range(3):
            brain.clock.advance(minutes=1)
            frame = await cycle.observe()
            assert frame.imagination.status == "quiet" and not frame.imagination.branches
            assert frame.imagination.wish is None and frame.reading.intention is None
        assert await snapshot(brain.store, scope) == before


async def test_withdrawing_a_source_without_a_dialogue_turn_ends_the_cycle(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        revision = await story(brain, scope, "boat", "В моём рассказе лодка вышла в море.")
        brain.clock.advance(minutes=1)
        await story(brain, scope, "light", "Маяк зажёгся над пустой пристанью.")
        cycle = await brain.interaction(scope, observer_id="writer", settings=Settings(continuous_imagination=True))
        await cycle.recover(rest)
        brain.clock.advance(minutes=15)
        first = await cycle.observe()
        assert first.imagination.status == "imagined"
        dialogue = await brain.store.get_dialogue_state(scope)
        await brain.interpret_memory(scope, interpretation=MemoryInterpretation(
            source_id="boat", source_revision=revision, interpretation_id="withdraw",
            zone="creative", expected_version=1, meaning_id=None,
        ))
        assert await brain.store.get_dialogue_state(scope) == dialogue
        brain.clock.advance(minutes=1)
        stopped = await cycle.observe()
        assert stopped.status == "stale" and stopped.imagination is stopped.reading is None
        assert not await first.imagination.is_current(brain, scope, observer_id="writer")


async def test_child_follows_selected_parent_only_and_failed_publication_does_not_consume_it(tmp_path, monkeypatch):
    folder = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(folder))
    example = run_path(str(folder / "thought_continuity.py"))
    path = tmp_path / "linked.db"
    await example["journal"](path, cut=False)
    async with example["world"](path, example["AT"]) as brain:
        config = Settings(continuous_imagination=True, aspiration=example["CONTEXT"], seed=1001)
        cycle = await brain.interaction("demo", observer_id="writer", settings=config)
        await cycle.recover(rest)
        brain.clock.advance(minutes=15)
        seen = set()
        wishes = 0
        for n in range(3):
            parent = await cycle.observe()
            assert parent.thought_step == ("start" if n == 0 else "alternative")
            (root, name), = example["paths"](parent.imagination)
            assert root == "story" and name not in seen and parent.imagination.wish is None
            seen.add(name)
            brain.clock.advance(minutes=1)
            if n == 0:
                with patch.object(brain, "preview_proactive", side_effect=RuntimeError("read interrupted")):
                    with pytest.raises(RuntimeError, match="read interrupted"):
                        await cycle.observe()
            child = await cycle.observe()
            assert child.thought_step == "extend"
            (anchor, detail), = example["paths"](child.imagination)
            assert anchor == name and detail == example["DETAILS"][name][0]
            assert (child.imagination.wish is not None) == (detail == "voice")
            wishes += int(child.imagination.wish is not None)
            brain.clock.advance(minutes=1)
        assert wishes == 1 and (await cycle.observe()).thought_step == "ended"


async def test_dense_cycles_stop_before_reusing_a_fragment_or_spending_unbounded_attention(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        for n in range(10):
            await story(brain, scope, f"boat{n}", f"Лодка {n} подошла к причалу.")
            brain.clock.advance(minutes=1)
        cycle = await brain.interaction(scope, observer_id="writer", settings=Settings(continuous_imagination=True))
        await cycle.recover(rest)
        brain.clock.advance(minutes=15)
        visited = set()
        previous = None
        for i in range(7):
            view = (await cycle.observe()).imagination
            left, right = view.branches[0].fragments
            if i:
                assert left.source_id == previous
            assert right.source_id not in visited
            visited.update((left.source_id, right.source_id))
            previous = right.source_id
            brain.clock.advance(minutes=1)
        assert len(visited) == 8
        capped = await cycle.observe()
        assert capped.imagination.status == "stopped" and not capped.imagination.branches
        brain.clock.advance(minutes=1)
        assert (await cycle.observe()).imagination.status == "quiet"
