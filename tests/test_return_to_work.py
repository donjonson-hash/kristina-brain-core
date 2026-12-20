"""A timer, a decision and a worker claim are three distinct events."""
import asyncio
import json
import os
from dataclasses import replace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from test_preview_isolation import NOON, PROFILE, session, snapshot

from kristina_brain import MemorySource
from kristina_brain.future_self import Future, Path, Proposal, Question, Term, preview_future
from kristina_brain.respite import choose_respite, preview_respite
from kristina_brain.return_to_work import begin_return, commit_return, preview_return, request_return

ENABLED = replace(PROFILE, daytime_recovery=True, voluntary_return=True, memory_routing=True)
CONTEXT = "Черновик главы открыт на столе."


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "return.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


async def schedule(brain, scope, event="chapter", ttl=120):
    job = await brain.intentions.schedule(
        scope_id=scope, source_event_id=event, kind="writing", topic="Глава", ttl_minutes=ttl,
    )
    assert job is not None
    return job


async def pause(brain, scope, minutes=30):
    return await choose_respite(brain, scope, await preview_respite(brain, scope), minutes=minutes)


async def decide(brain, scope, action="return"):
    actor = AsyncMock(return_value=json.dumps({"action": action}))
    return await request_return(brain, scope, actor, context=CONTEXT)


async def approve(brain, scope):
    return await commit_return(brain, scope, await decide(brain, scope))


async def promise(brain, scope):
    text = "Я обещаю остаться до конца сезона."
    proposal = Proposal("fixed", text, ("support",), Term("season"))
    question = Question("friend", "theatre", "support", (proposal,), (
        Future("later", (Path("stay", False, ("season",)),)),
    ))
    args = dict(observer_id="writer", decisions=(), question=question, writings={}, pledges={})
    initial = await preview_future(brain, scope, **args)
    cues, pledge = initial.delivery(scope, key="fixed", delivery_id="season", text=text)
    await brain.record_assistant_reply(scope_id=scope, reply_id="reply.season", reply_text=text, memory_cues=cues)
    await brain.record_memory_source(scope, source=MemorySource(
        source_id="reply.season", event_id="reply.season", observer_id="writer", author_id="writer",
        channel="reply", delivery_id="season", kind="statement", occurred_at=NOON,
    ))
    args["writings"]["season"] = text
    args["pledges"]["season"] = pledge
    return args


async def test_restart_timer_and_approval_keep_the_job_planned_and_the_promise_open(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        args = await promise(brain, scope)
        original, = (await preview_future(brain, scope, **args)).records
        assert original.status == "active"
        job = await schedule(brain, scope)
        await pause(brain, scope)
        assert (await preview_return(brain, scope)).status == "resting"

    async with session(database, ENABLED) as brain:
        brain.clock.advance(minutes=30)
        before = await snapshot(brain.store, scope)
        assert (await preview_return(brain, scope)).status == "pending"
        assert await brain.intentions.claim_next_planned(scope) is None
        plan = await decide(brain, scope)
        assert await snapshot(brain.store, scope) == before
        ready = await commit_return(brain, scope, plan)
        assert ready.status == "ready"
        assert await brain.intentions.claim_next_planned(scope) is None
        assert await brain.store.list_intentions(scope) == [job]

    async with session(database, ENABLED) as brain:
        brain.clock.advance(minutes=31)
        assert (await preview_return(brain, scope)).status == "ready"
        claimed = await begin_return(brain, scope, ready)
        assert claimed.intention_id == job.intention_id and claimed.status == "running"
        assert (await preview_future(brain, scope, **args)).records == (original,)
        after = await snapshot(brain.store, scope)
        assert {**after, "energy": before["energy"], "intentions": before["intentions"]} == before


async def test_ending_rest_early_and_reconsidering_are_not_permission_to_start(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        job = await schedule(brain, scope)
        await pause(brain, scope)
        brain.clock.advance(minutes=2)
        await pause(brain, scope, 0)
        assert (await preview_return(brain, scope)).status == "pending"
        for action in ("later", "switch"):
            choice = await commit_return(brain, scope, await decide(brain, scope, action))
            assert choice.status == action
            with pytest.raises(ValueError):
                await begin_return(brain, scope, choice)
            assert await brain.intentions.claim_next_planned(scope) is None
            assert await brain.store.list_intentions(scope) == [job]
        ready = await approve(brain, scope)
        assert (await begin_return(brain, scope, ready)).intention_id == job.intention_id


async def test_abstention_bad_reply_and_provider_failure_never_grant_access(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        await schedule(brain, scope)
        await pause(brain, scope)
        brain.clock.advance(minutes=30)
        before = await snapshot(brain.store, scope)
        await commit_return(brain, scope, await decide(brain, scope, "abstain"))
        for reply in ('{"action":"resume"}', '{"action":"later","action":"return"}', '{"action":"return","id":"x"}'):
            with pytest.raises(ValueError):
                await request_return(brain, scope, AsyncMock(return_value=reply), context=CONTEXT)
        with pytest.raises(TimeoutError):
            await request_return(brain, scope, AsyncMock(side_effect=TimeoutError), context=CONTEXT)
        assert await brain.intentions.claim_next_planned(scope) is None
        assert await snapshot(brain.store, scope) == before


async def test_two_workers_can_commit_and_begin_only_once(database):
    scope, neighbor = uuid4().hex, uuid4().hex
    async with session(database, ENABLED) as left, session(database, ENABLED) as right:
        job = await schedule(left, scope)
        await pause(left, scope)
        for brain in (left, right):
            brain.clock.advance(minutes=30)
        plan = await decide(left, scope)
        with pytest.raises(ValueError):
            await commit_return(right, neighbor, plan)
        votes = await asyncio.gather(
            commit_return(left, scope, plan), commit_return(right, scope, plan), return_exceptions=True,
        )
        assert sum(isinstance(vote, ValueError) for vote in votes) == 1
        ticket, = [vote for vote in votes if not isinstance(vote, BaseException)]
        with pytest.raises(ValueError):
            await begin_return(right, neighbor, ticket)
        claims = await asyncio.gather(
            begin_return(left, scope, ticket), begin_return(right, scope, ticket), return_exceptions=True,
        )
        assert sum(isinstance(claim, ValueError) for claim in claims) == 1
        winner, = [claim for claim in claims if not isinstance(claim, BaseException)]
        assert winner.intention_id == job.intention_id and winner.status == "running"


async def test_new_turn_during_deliberation_prevents_commit_without_holding_a_transaction(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        await schedule(brain, scope)
        await pause(brain, scope)
        brain.clock.advance(minutes=30)

        async def interrupted(prompt):
            await brain.ingest_message(scope_id=scope, event_id="news", user_input="Планы поменялись.")
            return '{"action":"return"}'

        async with asyncio.timeout(10):
            plan = await request_return(brain, scope, interrupted, context=CONTEXT)
        before = await snapshot(brain.store, scope)
        with pytest.raises(ValueError):
            await commit_return(brain, scope, plan)
        assert await snapshot(brain.store, scope) == before


@pytest.mark.parametrize("change", ["turn", "another_pause", "five_minutes", "job_deadline", "replacement"])
async def test_old_approval_cannot_authorize_changed_work(database, change):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        job = await schedule(brain, scope, ttl=31 if change == "job_deadline" else 120)
        await pause(brain, scope)
        brain.clock.advance(minutes=30)
        ready = await approve(brain, scope)
        if change == "turn":
            await brain.ingest_message(scope_id=scope, event_id="after", user_input="Есть уточнение.")
        elif change == "another_pause":
            await pause(brain, scope, 1)
            brain.clock.advance(minutes=1)
        elif change == "five_minutes":
            brain.clock.advance(minutes=5)
        elif change == "job_deadline":
            brain.clock.advance(minutes=1)
            assert (await preview_return(brain, scope)).status == "expired"
        else:
            assert await brain.complete_intention(scope_id=scope, intention_id=job.intention_id, status="cancelled")
            replacement = await schedule(brain, scope, event="new.chapter")
        before = await snapshot(brain.store, scope)
        with pytest.raises(ValueError):
            await begin_return(brain, scope, ready)
        assert await snapshot(brain.store, scope) == before
        if change == "replacement":
            assert (await brain.intentions.claim_next_planned(scope)).intention_id == replacement.intention_id
        else:
            assert await brain.intentions.claim_next_planned(scope) is None


async def test_a_newer_decision_revokes_an_unspent_ticket_and_a_preview_cannot_refresh_it(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        original = await schedule(brain, scope)
        await pause(brain, scope)
        brain.clock.advance(minutes=30)
        first = await approve(brain, scope)
        await commit_return(brain, scope, await decide(brain, scope, "later"))
        with pytest.raises(ValueError):
            await begin_return(brain, scope, first)
        await approve(brain, scope)
        brain.clock.advance(minutes=4)
        seen = await preview_return(brain, scope)
        assert seen.status == "ready"
        brain.clock.advance(minutes=1)
        with pytest.raises(ValueError):
            await begin_return(brain, scope, seen)
        assert (await preview_return(brain, scope)).status == "pending"
        assert await brain.store.list_intentions(scope) == [original]


async def test_a_pause_without_a_planned_task_never_freezes_future_work(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        await pause(brain, scope)
        new = await schedule(brain, scope)
        assert await brain.intentions.claim_next_planned(scope) is None
        brain.clock.advance(minutes=30)
        assert (await preview_return(brain, scope)).status == "unavailable"
        assert (await brain.intentions.claim_next_planned(scope)).intention_id == new.intention_id
