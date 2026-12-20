"""An expectation may start with a report. Scoring it needs an independent observation."""

import asyncio
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from kristina_brain import DEFAULT_PROFILE, BrainEngine, FixedClock, MemorySource, create_state_store
from kristina_brain.expectations import ExpectationConflict

NOW = datetime(2026, 12, 19, 12, tzinfo=UTC)
OFFER = {
    "metric": "visits", "keys": ["arrives"], "level": 0, "value": 2.0, "deadline": 12,
    "actions": [{"name": "prepare", "cost": 1.0, "limit": 1}],
}


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "outcomes.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


@asynccontextmanager
async def session(database, **flags):
    brain = BrainEngine(create_state_store(database), clock=FixedClock(NOW), profile=replace(DEFAULT_PROFILE, **flags))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def register(brain, scope, event, kind):
    source = MemorySource(
        source_id=f"record.{event}", event_id=event, observer_id="host", author_id="visitor",
        channel="observation", kind=kind, occurred_at=NOW,
    )
    assert (await brain.record_memory_source(scope, source=source))["applied"]


async def observe(brain, scope, event, kind):
    result = await brain.ingest_message(scope_id=scope, event_id=event, user_input="Visit update")
    assert result["event_applied"]
    if kind is not None:
        await register(brain, scope, event, kind)


async def start(brain, scope, kind="reported"):
    await observe(brain, scope, "invite", kind)
    opened = await brain.open_expectation(scope, expectation_id="visit", key="arrives", source_event_id="invite")
    assert opened["applied"]
    return await brain.expectations(scope)


async def resolve(brain, scope, event, outcome):
    return await brain.resolve_expectation(
        scope, expectation_id="visit", outcome_event_id=event, outcome=outcome,
    )


@pytest.mark.parametrize("kind", ["synthetic", "dream", "fiction", "hypothesis", "uncertain", "reported", None])
async def test_unverified_result_cannot_teach_either_sign_or_support_a_goal(database, kind):
    scope = uuid4().hex
    async with session(database) as brain:
        before = await start(brain, scope, "observed")
        # The same event ID and source ID are valid evidence for a different relationship.
        await observe(brain, uuid4().hex, "check", "confirmed")
        await observe(brain, scope, "check", kind)
        turn = await brain.record_assistant_reply(scope_id=scope, reply_id="check", reply_text="Спасибо.")
        assert turn["accepted"]
        for outcome in ("occurred", "did_not_occur"):
            with pytest.raises(ExpectationConflict):
                await resolve(brain, scope, "check", outcome)
        assert await brain.expectations(scope) == before

    async with session(database) as brain:
        assert await brain.expectations(scope) == before
        await observe(brain, scope, "later", "observed")
        plan = await brain.consider_goals(scope, event_id="later", tick=2, opportunities=[OFFER])
        assert plan["active"] is None and plan["command"] is None
        await observe(brain, scope, "roster", "confirmed")
        result = await resolve(brain, scope, "roster", "occurred")
        assert result["beliefs"]["arrives"] == {"positive": 1, "negative": 0, "probability": 2 / 3}
        await observe(brain, scope, "ready", "observed")
        plan = await brain.consider_goals(scope, event_id="ready", tick=3, opportunities=[OFFER])
        assert plan["active"]["evidence"] == ["roster"]


@pytest.mark.parametrize(("kind", "outcome"), [("observed", "did_not_occur"), ("confirmed", "occurred")])
async def test_report_opens_question_and_distinct_observation_scores_once(database, kind, outcome):
    scope = uuid4().hex
    async with session(database) as first, session(database) as second:
        await start(first, scope)
        await observe(first, scope, "check", kind)
        turn = await first.record_assistant_reply(scope_id=scope, reply_id="answer", reply_text="Записала.")
        assert turn["accepted"]
        results = await asyncio.gather(*(resolve(b, scope, "check", outcome) for b in (first, second)))
        assert sum(r["applied"] for r in results) == 1

    async with session(database) as brain:
        assert not (await resolve(brain, scope, "check", outcome))["applied"]
        state = await brain.expectations(scope)
        assert state["pending"] == []
        (result,) = state["history"]
        assert result["outcome_event_id"] == "check" and result["outcome_revision"] == 2
        assert result["source_origin"] == {"kind": "reported", "source_id": "record.invite"}
        assert result["outcome_origin"] == {"kind": kind, "source_id": "record.check"}
        assert state["beliefs"]["arrives"]["probability"] == (2 / 3 if outcome == "occurred" else 1 / 3)


async def test_parallel_registration_cannot_let_an_untyped_result_use_the_previous_source(database):
    scope = uuid4().hex
    async with session(database) as first, session(database) as second:
        before = await start(first, scope, "confirmed")
        # This event ID even matches the previous source ID, but it is a different observation.
        await observe(first, scope, "record.invite", None)
        result, registration = await asyncio.gather(
            resolve(first, scope, "record.invite", "occurred"),
            register(second, scope, "record.invite", "synthetic"),
            return_exceptions=True,
        )
        assert isinstance(result, ExpectationConflict)
        assert registration is None
        assert await first.expectations(scope) == before


async def test_no_goal_claim_receipt_or_effect_from_imagined_turn(database):
    scope = uuid4().hex
    async with session(database) as brain:
        await start(brain, scope)
        await observe(brain, scope, "present", "confirmed")
        await resolve(brain, scope, "present", "occurred")
        await observe(brain, scope, "plan", "observed")
        goal = await brain.consider_goals(scope, event_id="plan", tick=2, opportunities=[OFFER])
        goal_id = goal["active"]["goal_id"]
        await observe(brain, scope, "idea", "hypothesis")
        with pytest.raises(ExpectationConflict):
            await brain.claim_goal(scope, event_id="idea", goal_id=goal_id, tick=3, opportunities=[OFFER])
        await observe(brain, scope, "ready", "confirmed")
        claim = await brain.claim_goal(scope, event_id="ready", goal_id=goal_id, tick=3, opportunities=[OFFER])
        cmd = claim["command"]["command_id"]
        await observe(brain, scope, "sim", "synthetic")
        with pytest.raises(ExpectationConflict):
            await brain.record_goal_step(scope, event_id="sim", command_id=cmd, executed=True)
        await observe(brain, scope, "receipt", "observed")
        await brain.record_goal_step(scope, event_id="receipt", command_id=cmd, executed=True)
        before = await brain.goals(scope)
        await observe(brain, scope, "imagine", "dream")
        with pytest.raises(ExpectationConflict):
            await brain.consider_goals(
                scope, event_id="imagine", tick=4, opportunities=[dict(OFFER, level=1)], effect_command_id=cmd,
            )
        assert await brain.goals(scope) == before
        await observe(brain, scope, "verified", "confirmed")
        final = await brain.consider_goals(
            scope, event_id="verified", tick=4, opportunities=[dict(OFFER, level=1)], effect_command_id=cmd,
        )
        assert final["status"] == "fulfilled"


async def test_scene_first_and_outcome_first_cannot_disagree_about_origin(database):
    scope = uuid4().hex
    async with session(database) as brain:
        await start(brain, scope, None)
        fact = {"subject": "guest", "relation": "place", "value": "bar"}
        await observe(brain, scope, "scene", None)
        await brain.observe_scene(scope, event_id="scene", source="synthetic", facts=[fact])
        with pytest.raises(ExpectationConflict):
            await resolve(brain, scope, "scene", "occurred")
        await observe(brain, scope, "host", None)
        saved = await resolve(brain, scope, "host", "occurred")
        assert saved["history"][0]["outcome_origin"] == {"kind": "host"}
        with pytest.raises(ExpectationConflict):
            await register(brain, scope, "host", "synthetic")
        with pytest.raises(ExpectationConflict):
            await brain.observe_scene(scope, event_id="host", source="dream", facts=[fact])


async def test_first_routed_input_and_reset_do_not_fall_back_to_an_untyped_report(database):
    scope = uuid4().hex
    async with session(database, memory_routing=True) as brain:
        await observe(brain, scope, "first", None)
        with pytest.raises(ExpectationConflict):
            await brain.open_expectation(scope, expectation_id="x", key="visit", source_event_id="first")
        await register(brain, scope, "first", "fiction")
        with pytest.raises(ExpectationConflict):
            await brain.open_expectation(scope, expectation_id="x", key="visit", source_event_id="first")
        await brain.clear_expectations(scope)
    async with session(database) as brain:
        await observe(brain, scope, "new", None)
        with pytest.raises(ExpectationConflict):
            await brain.open_expectation(scope, expectation_id="x", key="visit", source_event_id="new")
        await register(brain, scope, "new", "reported")
        assert (await brain.open_expectation(scope, expectation_id="x", key="visit", source_event_id="new"))["applied"]


async def test_unchecked_aggregates_remain_inspectable_but_cannot_drive_new_goals(database):
    scope = uuid4().hex
    async with session(database, memory_neurons=True) as brain:
        await observe(brain, scope, "sim", "synthetic")
        # Reproduce a pre-A3 snapshot. The history cannot explain the cumulative totals.
        raw = await brain.store.get_expectation_state(scope)
        raw["beliefs"] = {"arrives": {"positive": 70, "negative": 0, "probability": 71 / 72}}
        raw["history"] = [{
            "key": "arrives", "source_event_id": "earlier", "source_revision": 1,
            "outcome_event_id": "sim", "outcome_revision": 2, "outcome": "occurred",
        }]
        assert await brain.store.commit_expectation_state(scope, raw, expected_rev=raw["rev"])
        assert (await brain.expectations(scope))["review_required"]
        archived = (await brain.recall_memory(scope, cues=["arrives"]))["working"]
        assert archived[0]["review_required"]
        tick = await brain.heartbeat_tick(scope, memory_cues=["arrives"])
        assert not tick["memory"]["working"]
        await observe(brain, scope, "ready", "observed")
        with pytest.raises(ExpectationConflict):
            await brain.consider_goals(scope, event_id="ready", tick=2, opportunities=[OFFER])
        assert (await brain.goals(scope))["active"] is None
        assert (await brain.expectations(scope))["beliefs"] == raw["beliefs"]
