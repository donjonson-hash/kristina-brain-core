"""Intention recall is independent of execution, completion and source correction."""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from kristina_brain.clock import FixedClock
from kristina_brain.dialogue import apply_assistant_turn, apply_user_turn
from kristina_brain.expectations import ExpectationConflict, ExpectationMemory
from kristina_brain.memory import UnifiedMemory
from kristina_brain.prospective import ProspectiveMemory, has_prospect, ready_prospects
from kristina_brain.scene import SceneMemory
from kristina_brain.state_store import AsyncSQLiteStateStore

SCOPE = "npc:writer/guest:1"
NOW = datetime(2026, 1, 2, 8, tzinfo=UTC)
HERE = {"subject": "writer", "relation": "at", "value": "desk"}
ALONE = {"subject": "room", "relation": "quiet", "value": "yes"}
WRITTEN = {"subject": "essay", "relation": "draft", "value": "voice"}
PLAN: dict[str, Any] = {"reply_id": "night", "intention_id": "write", "topic": "voice", "target": WRITTEN}


@pytest.fixture
async def memory(tmp_path: Path) -> AsyncIterator[ExpectationMemory]:
    store = AsyncSQLiteStateStore(tmp_path / "plans.db")
    await store.initialize()
    try:
        yield ExpectationMemory(store)
    finally:
        await store.close()


async def _turn(memory: ExpectationMemory, key: str, *, reply: bool = False) -> None:
    previous = await memory.store.get_dialogue_state(SCOPE)
    if reply:
        updated = apply_assistant_turn(previous, reply_id=key, reply_text="Private reply", at=NOW)
    else:
        updated = apply_user_turn(previous, event_id=key, user_input="Private input", at=NOW)
    await memory.store.save_dialogue_state(SCOPE, updated)


async def test_every_condition_must_still_hold_in_the_current_scene(memory: ExpectationMemory) -> None:
    plans, scene = ProspectiveMemory(memory), SceneMemory(memory)
    # An inbound dream with the same string ID belongs to another channel.
    await _turn(memory, "night")
    await scene.observe(SCOPE, event_id="night", source="dream", facts=[HERE, ALONE])
    await _turn(memory, "night", reply=True)
    boundary = NOW.astimezone(timezone(timedelta(hours=5, minutes=30)))
    assert (await plans.remember(
        SCOPE, **PLAN, not_before=boundary, requires=[HERE, ALONE], cues=["sound", "voice"]
    ))["applied"]
    assert not (await plans.remember(
        SCOPE, **PLAN, not_before=NOW, requires=[ALONE, HERE], cues=["sound"]
    ))["applied"]
    with pytest.raises(ExpectationConflict):
        await plans.remember(SCOPE, **PLAN, not_before=NOW, requires=[HERE])
    await plans.remember(SCOPE, **{**PLAN, "intention_id": "other"}, requires=[HERE])

    async def visible(at: datetime) -> set[str]:
        state = await memory.store.get_expectation_state(SCOPE) or {}
        return {row["intention_id"] for row in ready_prospects(state, now=at, tick=99)}

    assert not await visible(NOW)
    await _turn(memory, "yesterday")
    await scene.observe(SCOPE, event_id="yesterday", source="confirmed", facts=[HERE, ALONE], episode_id="past")
    assert not await visible(NOW)
    await _turn(memory, "arrival")
    await scene.observe(SCOPE, event_id="arrival", source="observed", facts=[HERE])
    assert await visible(NOW) == {"other"}
    await _turn(memory, "alone")
    await scene.observe(SCOPE, event_id="alone", source="confirmed", facts=[ALONE])
    assert await visible(NOW - timedelta(microseconds=1)) == {"other"}
    assert await visible(NOW) == {"write", "other"}
    await _turn(memory, "departure")
    await scene.observe(SCOPE, event_id="departure", source="observed", facts=[{**HERE, "value": None, "replaces": "arrival"}])
    assert not await visible(NOW)


async def test_only_new_live_target_evidence_completes_an_intention(memory: ExpectationMemory) -> None:
    plans, scene = ProspectiveMemory(memory), SceneMemory(memory)
    await _turn(memory, "early")
    await scene.observe(SCOPE, event_id="early", source="observed", facts=[WRITTEN])
    await _turn(memory, "night", reply=True)
    await plans.remember(SCOPE, **PLAN, not_before_tick=3)
    await _turn(memory, "second", reply=True)
    for outcome in ("completed", "withdrawn"):
        with pytest.raises(ExpectationConflict):
            await plans.resolve(SCOPE, intention_id="write", event_id="early", outcome=outcome)
    for key, source, episode, fact in (
        ("past", "confirmed", "old", WRITTEN),
        ("rumour", "reported", None, WRITTEN),
        ("unrelated", "observed", None, ALONE),
    ):
        await _turn(memory, key)
        await scene.observe(SCOPE, event_id=key, source=source, episode_id=episode, facts=[fact])
        with pytest.raises(ExpectationConflict):
            await plans.resolve(SCOPE, intention_id="write", event_id=key, outcome="completed")
    pending = await memory.store.get_expectation_state(SCOPE) or {}
    for tick in (None, 2):
        assert not list(ready_prospects(pending, now=NOW + timedelta(days=30), tick=tick))
    reminder, = ready_prospects(pending, now=NOW, tick=3)
    assert reminder["cues"] == ["voice"] and "target" not in reminder and "facts" not in reminder
    # Reading an eligible reminder leaves the prospective record open.
    assert pending == await memory.store.get_expectation_state(SCOPE)
    await _turn(memory, "written")
    await scene.observe(SCOPE, event_id="written", source="confirmed", facts=[WRITTEN])
    await _turn(memory, "later-reply", reply=True)
    with pytest.raises(ExpectationConflict):
        await plans.resolve(SCOPE, intention_id="write", event_id="unrelated", outcome="withdrawn")
    assert (await plans.resolve(SCOPE, intention_id="write", event_id="written", outcome="completed"))["applied"]
    await _turn(memory, "later-event")
    assert not (await plans.resolve(SCOPE, intention_id="write", event_id="written", outcome="completed"))["applied"]
    assert not (await plans.remember(SCOPE, **PLAN, not_before_tick=3))["applied"]
    with pytest.raises(ExpectationConflict):
        await plans.resolve(SCOPE, intention_id="write", event_id="written", outcome="withdrawn")
    final = await memory.store.get_expectation_state(SCOPE) or {}
    assert has_prospect(final, "night")
    assert not list(ready_prospects(final, now=NOW, tick=4))
    assert not final["beliefs"] and "Private" not in str(final)


async def test_reply_anchor_and_dream_classification_survive_consolidation(memory: ExpectationMemory) -> None:
    plans, view = ProspectiveMemory(memory), UnifiedMemory(memory, FixedClock(NOW))
    with pytest.raises(ExpectationConflict):
        await plans.remember(SCOPE, **PLAN, not_before=NOW)
    await _turn(memory, "night", reply=True)
    await view.dream(SCOPE, reply_id="night", facts=[WRITTEN])
    for _ in range(2):
        with pytest.raises(ExpectationConflict, match="dream"):
            await plans.remember(SCOPE, **PLAN, not_before=NOW)
        await view.sleep(SCOPE)
    await _turn(memory, "later", reply=True)
    with pytest.raises(ExpectationConflict, match="latest"):
        await plans.remember(SCOPE, **PLAN, not_before_tick=0)


async def test_unknown_or_ambiguous_triggers_are_rejected_before_writing(memory: ExpectationMemory) -> None:
    plans = ProspectiveMemory(memory)
    await _turn(memory, "night", reply=True)
    for bad in (
        {}, {"requires": []}, {"requires": [HERE, HERE]}, {"requires": [{**HERE, "relation": "alias"}]},
        {"not_before": NOW.replace(tzinfo=None)}, {"not_before": NOW, "not_before_tick": 0},
        {"not_before_tick": -1}, {"not_before_tick": True}, {"not_before_tick": 2**53},
        {"not_before": NOW, "target": {**WRITTEN, "replaces": "old"}},
        {"not_before": NOW, "target": {**WRITTEN, "relation": "alias"}},
        {"not_before": NOW, "cues": ["a"] * 17}, {"not_before": NOW, "topic": "free text"},
    ):
        with pytest.raises(ValueError):
            await plans.remember(SCOPE, **{**PLAN, **bad})
    with pytest.raises(ValueError):
        await plans.resolve(SCOPE, intention_id="write", event_id="next", outcome="running")
    assert await memory.store.get_expectation_state(SCOPE) is None


async def test_two_writers_withdraw_once_and_a_clear_fences_late_registration(
    memory: ExpectationMemory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    peer = AsyncSQLiteStateStore(tmp_path / "plans.db")
    await peer.initialize()
    try:
        other = ExpectationMemory(peer)
        writers = [ProspectiveMemory(memory), ProspectiveMemory(other)]
        await _turn(memory, "night", reply=True)
        saves = await asyncio.gather(*(p.remember(SCOPE, **PLAN, not_before_tick=0) for p in writers))
        assert sum(r["applied"] for r in saves) == 1
        await _turn(memory, "cancel")
        withdrawals = await asyncio.gather(*(
            p.resolve(SCOPE, intention_id="write", event_id="cancel", outcome="withdrawn") for p in writers
        ))
        assert sum(r["applied"] for r in withdrawals) == 1
        assert not list(ready_prospects(await peer.get_expectation_state(SCOPE) or {}, now=NOW, tick=0))
        await _turn(memory, "new", reply=True)
        commit = memory.store.commit_expectation_state

        async def reset_first(*args: Any, **kwargs: Any) -> bool:
            await other.clear(SCOPE)
            return await commit(*args, **kwargs)

        monkeypatch.setattr(memory.store, "commit_expectation_state", reset_first)
        with pytest.raises(ExpectationConflict):
            await writers[0].remember(SCOPE, **{**PLAN, "reply_id": "new", "intention_id": "retry"}, not_before=NOW)
        assert "prospects" not in (await peer.get_expectation_state(SCOPE) or {})
    finally:
        await peer.close()


async def test_closing_many_other_plans_never_evicts_an_open_intention(memory: ExpectationMemory) -> None:
    plans = ProspectiveMemory(memory)
    await _turn(memory, "night", reply=True)
    await plans.remember(SCOPE, **PLAN, not_before=NOW)
    for batch in range(3):
        reply = f"list-{batch}"
        await _turn(memory, reply, reply=True)
        items = [f"task-{batch}-{i}" for i in range(31 if batch < 2 else 3)]
        for key in items:
            await plans.remember(SCOPE, intention_id=key, reply_id=reply, topic=key, target=WRITTEN, not_before=NOW)
        if batch == 0:
            with pytest.raises(ExpectationConflict, match="capacity"):
                await plans.remember(SCOPE, intention_id="overflow", reply_id=reply, topic="extra", target=WRITTEN, not_before=NOW)
        event = f"cancel-{batch}"
        await _turn(memory, event)
        for key in items:
            await plans.resolve(SCOPE, intention_id=key, event_id=event, outcome="withdrawn")

    state = await memory.store.get_expectation_state(SCOPE) or {}
    assert len(state["prospects"]["history"]) == 64
    assert [row["intention_id"] for row in ready_prospects(state, now=NOW, tick=None)] == ["write"]
    # Once its receipt ages out, a delayed retry cannot establish a new plan on an old reply.
    with pytest.raises(ExpectationConflict, match="latest"):
        await plans.remember(SCOPE, intention_id="task-0-0", reply_id="list-0", topic="task-0-0", target=WRITTEN, not_before=NOW)
