"""A promise weighs in a choice, survives being broken, and binds what is said."""

from datetime import UTC, datetime

import pytest

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.expectations import ExpectationConflict

S = "companion"
WITH_DAUGHTER = {"subject": "companion", "relation": "with", "value": "daughter"}


@pytest.fixture
async def brain(tmp_path):
    engine = BrainEngine(
        AsyncSQLiteStateStore(tmp_path / "promise.db"), clock=FixedClock(datetime(2026, 1, 1, 12, tzinfo=UTC)),
    )
    await engine.start()
    yield engine
    await engine.shutdown()


async def event(brain, name):
    assert (await brain.ingest_message(scope_id=S, event_id=name, user_input="Scene update"))["event_applied"]
    return name


async def learn(brain, key):
    start = await event(brain, f"{key}.start")
    await brain.open_expectation(S, expectation_id=key, key=key, source_event_id=start)
    await brain.resolve_expectation(
        S, expectation_id=key, outcome_event_id=await event(brain, f"{key}.end"), outcome="occurred",
    )


async def promise(brain, name="vow"):
    await event(brain, f"asks-{name}")
    assert (await brain.record_assistant_reply(scope_id=S, reply_id=name, reply_text="I will be there."))["accepted"]
    await brain.remember_intention(
        S, intention_id=name, reply_id=name, topic="daughter", target=WITH_DAUGHTER, not_before_tick=50,
    )


def offers(price=1.0, *, back=4.0, promise_id="vow", level=0):
    """P(needed) is 2/3 after one success: going back is worth back*2/3 - 1 - price."""
    go = {"name": "go_back", "cost": 1.0, "limit": 1 - level}
    if price is not None:
        go["breaks"] = [{"intention_id": promise_id, "cost": price}]
    return [
        {"metric": "player-safe", "level": level, "keys": ["came-back"], "value": back, "deadline": 101,
         "actions": [go]},
        {"metric": "with-daughter", "level": 0, "keys": ["she-waits"], "value": 2.0, "deadline": 101,
         "actions": [{"name": "stay", "cost": 0.5, "limit": 1 - level}]},
    ]


async def ready(brain, *, vow=True):
    await learn(brain, "came-back")
    await learn(brain, "she-waits")
    if vow:
        await promise(brain)


async def consider(brain, name, world):
    return await brain.consider_goals(S, event_id=await event(brain, name), tick=100, opportunities=world)


async def claim(brain, decision, name, world):
    return await brain.claim_goal(
        S, goal_id=decision["active"]["goal_id"], event_id=await event(brain, name), tick=100, opportunities=world,
    )


async def vow_history(brain):
    state = await brain.store.get_expectation_state(S)
    return state["prospects"]["history"]


async def test_only_a_remembered_promise_changes_the_score(brain):
    await ready(brain, vow=False)
    free = await consider(brain, "free", offers())
    assert free["active"]["score"] == pytest.approx(4 * 2 / 3 - 1) and "breaks" not in free["active"]
    await promise(brain)
    bound = await consider(brain, "bound", offers())
    # The promise makes leaving dearer than staying, and the rejected choice stays on record.
    assert bound["active"]["first_step"] == "stay"
    assert bound["active"]["alternatives"] == [
        {"metric": "player-safe", "first_step": "go_back", "score": pytest.approx(4 * 2 / 3 - 2), "breaks": ["vow"]}
    ]
    assert bound["history"][-1]["alternatives"] == bound["active"]["alternatives"]


async def test_executing_the_choice_breaks_the_promise_but_keeps_it_on_record(brain):
    await ready(brain)
    world = offers(price=0.5, back=6.0)
    decision = await consider(brain, "plan", world)
    assert decision["active"]["first_step"] == "go_back" and decision["active"]["breaks"] == ["vow"]
    claimed = await claim(brain, decision, "go", world)
    assert claimed["command"]["breaks"] == ["vow"]
    # Deciding is not doing: until the step is executed the promise still stands.
    state = await brain.store.get_expectation_state(S)
    assert [row["intention_id"] for row in state["prospects"]["pending"]] == ["vow"]

    command = claimed["command"]["command_id"]
    receipt = await event(brain, "receipt")
    for _ in range(2):  # A repeated receipt changes nothing.
        done = await brain.record_goal_step(S, command_id=command, event_id=receipt, executed=True)
    assert done["history"][-1]["breaks"] == ["vow"]
    [kept] = await vow_history(brain)
    assert kept["outcome"] == "broken" and kept["outcome_event_id"] == "receipt"
    assert kept["broken_by"] == {
        "command_id": command, "action": "go_back", "goal_id": decision["active"]["goal_id"], "metric": "player-safe",
    }
    # It cannot be relabelled afterwards.
    with pytest.raises(ExpectationConflict):
        await brain.resolve_intention_memory(S, intention_id="vow", event_id=await event(brain, "x"), outcome="withdrawn")


async def test_a_step_that_was_not_taken_breaks_nothing(brain):
    await ready(brain)
    world = offers(price=0.0)
    claimed = await claim(brain, await consider(brain, "plan", world), "go", world)
    await brain.record_goal_step(
        S, command_id=claimed["command"]["command_id"], event_id=await event(brain, "receipt"), executed=False,
    )
    assert await vow_history(brain) == []


async def test_a_promise_made_after_planning_needs_a_fresh_approval(brain):
    await ready(brain, vow=False)
    world = offers(price=0.1)
    decision = await consider(brain, "plan", world)
    await promise(brain)
    revised = await claim(brain, decision, "go", world)
    assert revised["command"] is None and revised["status"] == "revised"
    assert revised["active"]["breaks"] == ["vow"]


async def test_routine_history_does_not_push_out_a_broken_promise(brain):
    await ready(brain)
    world = offers(price=0.0)
    claimed = await claim(brain, await consider(brain, "plan", world), "go", world)
    await brain.record_goal_step(
        S, command_id=claimed["command"]["command_id"], event_id=await event(brain, "receipt"), executed=True,
    )
    for i in range(66):
        await promise(brain, f"small-{i}")
        await brain.resolve_intention_memory(
            S, intention_id=f"small-{i}", event_id=await event(brain, f"off-{i}"), outcome="withdrawn",
        )
    history = await vow_history(brain)
    assert len(history) == 64 and history[0]["intention_id"] == "vow" and history[-1]["intention_id"] == "small-65"


async def test_speech_declared_as_another_action_is_refused(brain):
    async def say(name, action):
        return await brain.record_assistant_reply(
            scope_id=S, reply_id=name, reply_text="A line for the scene.", declared_action=action,
        )

    await ready(brain, vow=False)
    before = await say("early", "go_back")
    assert not before["accepted"] and before["reason"] == "no_decision"
    decision = await consider(brain, "plan", offers(price=None))
    revision = (await brain.store.get_dialogue_state(S))["revision"]
    wrong = await say("lie", "stay")
    assert not wrong["accepted"] and wrong["reason"] == "contradicts_decision" and wrong["decided_action"] == "go_back"
    assert (await brain.store.get_dialogue_state(S))["revision"] == revision
    right = await say("line", "go_back")
    assert right["accepted"] and right["goal_id"] == decision["active"]["goal_id"]


@pytest.mark.parametrize("bad", [
    {"breaks": []},
    {"breaks": [{"intention_id": "vow"}]},
    {"breaks": [{"intention_id": "vow", "cost": -1}]},
    {"breaks": [{"intention_id": "vow", "cost": 1}, {"intention_id": "vow", "cost": 1}]},
    {"breaks": [{"intention_id": "vow", "cost": 1}], "limit": 2},
])
async def test_invalid_breaks_are_rejected(brain, bad):
    world = offers(price=None)
    world[0]["actions"][0].update(bad)
    with pytest.raises(ValueError):
        await consider(brain, "plan", world)
