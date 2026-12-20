"""The unified interface keeps internal hypotheses separate from real receipts."""
import asyncio
import os
from dataclasses import replace
from datetime import timedelta
from unittest.mock import patch
from uuid import uuid4

import pytest
from test_impulse import ENABLED, open_thread
from test_intention_cost import series
from test_preview_isolation import session, snapshot

from kristina_brain.future_self import Future, Path, Proposal, Question, Term
from kristina_brain.interaction import Context, ForecastLink, Settings
from kristina_brain.respite import choose_respite
from kristina_brain.return_to_work import begin_return

QUESTION = Question("editor", "letter", None, (
    Proposal("bring", "Я обещаю приехать.", (), Term("bring")),
    Proposal("limit", "Я не обещаю приехать.", ()),
), (
    Future("yes", (Path("here", True, ("bring",)),), yes=("letter",)),
    Future("no", (Path("away", True, ()),), no=("letter",)),
))
LINK = ForecastLink("current", "source.current", "letter", "yes", "no")
CONFIG = Settings(context=Context(question=QUESTION), link=LINK)


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "cycle.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


async def rest(_prompt):
    return '{"action":"pause","minutes":15}'


async def start(brain, scope):
    await open_thread(brain, scope)
    draft = await brain.save_artifact(scope_id=scope, artifact_id="story", title="Text", excerpt="First draft.")
    task = await brain.intentions.schedule(scope_id=scope, source_event_id="story", kind="writing", topic="story",
                                           plan={"artifact_id": draft.artifact_id}, ttl_minutes=60)
    cycle = await brain.interaction(scope, observer_id="writer")
    return cycle, draft, task


async def test_live_data_and_forecasts_are_not_interchangeable(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        pause = await series(brain, scope)
        await choose_respite(brain, scope, pause, minutes=0)
        for link in (replace(LINK, source_id="source.end.15"), replace(LINK, yes="no", no="yes"),
                     replace(LINK, expectation_id="old.0"), replace(LINK, condition="wrong")):
            with pytest.raises(ValueError):
                await brain.interaction(scope, observer_id="writer", settings=replace(CONFIG, link=link))
        with pytest.raises(ValueError):
            await brain.interaction(scope, observer_id="other", settings=CONFIG)
        cycle = await brain.interaction(scope, observer_id="writer", settings=CONFIG)
        paused = await cycle.recover(rest)
        assert paused.imagination is paused.outlook is None
        before = await snapshot(brain.store, scope)
        with patch.object(brain, "heartbeat_tick", side_effect=AssertionError("live tick")):
            brain.clock.advance(minutes=15)
            rows = []
            for _ in range(13):
                row = await cycle.observe()
                assert await cycle.observe() is row
                rows.append(row)
                brain.clock.advance(minutes=1)
        assert rows[0].outlook.probability == 0.5
        assert rows[-1].outlook.revised and rows[-1].outlook.probability == pytest.approx(1 / 9)
        assert rows[-1].outlook.risks[0].blocked == pytest.approx(8 / 9)
        assert rows[-1].outlook.risks[1].blocked == 0
        assert rows[-1].reading.intention.operation == "compare_outcomes"
        assert await snapshot(brain.store, scope) == before
        await brain.clear_expectations(scope)
        stopped = await cycle.observe()
        assert stopped.status == "stale" and stopped.perspective is stopped.outlook is None


@pytest.mark.parametrize("change", ["revision", "new_turn", "replace_draft"])
async def test_actor_may_yield_but_cannot_commit_after_a_change(database, change):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        cycle, draft, task = await start(brain, scope)
        await cycle.recover(rest)
        brain.clock.advance(minutes=15)
        frame = await cycle.observe()

        async def actor(_prompt):
            if change == "revision":
                await brain.clear_expectations(scope)
            elif change == "new_turn":
                await brain.ingest_message(scope_id=scope, event_id="again", user_input="Changed.")
            else:
                await brain.save_artifact(scope_id=scope, artifact_id=draft.artifact_id, title=draft.title,
                                          excerpt="Someone else updated the story.")
            return '{"action":"return"}'

        with pytest.raises(ValueError):
            await cycle.decide_return(frame, actor)
        assert await brain.store.planned_intention(scope) == task
        assert (await cycle.observe()).status == "stale"


async def test_competing_returns_only_one_ticket_and_no_implicit_worker(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        cycle, draft, task = await start(brain, scope)
        paused = await cycle.recover(rest)
        with pytest.raises(ValueError):
            await cycle.decide_return(paused, rest)
        brain.clock.advance(minutes=15)
        frame = await cycle.observe()
        both = asyncio.Barrier(2)

        async def ready(_prompt):
            await both.wait()
            return '{"action":"return"}'

        results = await asyncio.wait_for(asyncio.gather(
            cycle.decide_return(frame, ready), cycle.decide_return(frame, ready), return_exceptions=True,
        ), timeout=15)
        assert sum(isinstance(x, ValueError) for x in results) == 1
        (ticket,) = (x for x in results if not isinstance(x, Exception))
        assert ticket.status == "ready" and ticket.intention_id == task.intention_id
        assert await brain.store.planned_intention(scope) == task and await brain.get_artifacts(scope) == [draft]
        brain.clock.advance(minutes=5)
        with pytest.raises(ValueError):
            await begin_return(brain, scope, ticket)


async def test_early_exit_and_abstention_never_issue_tickets(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        cycle, _, task = await start(brain, scope)
        before = await snapshot(brain.store, scope)

        async def decline(_prompt):
            return '{"action":"abstain"}'

        async def resume(_prompt):
            return '{"action":"resume"}'

        assert await cycle.recover(decline) is cycle.initial
        assert await snapshot(brain.store, scope) == before
        paused = await cycle.recover(rest)
        brain.clock.set_utc(paused.at + timedelta(minutes=5))
        assert (await cycle.observe()).status == "resting"
        result = await cycle.recover(resume)
        assert result.status == "resume" and result.return_status == "pending"
        assert await brain.store.planned_intention(scope) == task
        with pytest.raises(ValueError):
            await cycle.observe()


async def test_interrupted_observation_cannot_infer_an_intention(database):
    async with session(database, ENABLED) as brain:
        cycle, _, _ = await start(brain, uuid4().hex)
        await cycle.recover(rest)
        brain.clock.advance(minutes=16)
        result = await cycle.observe()
        assert result.status == "closed" and result.reading is result.outlook is None
