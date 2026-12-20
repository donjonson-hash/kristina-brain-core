"""An actor can decline, propose a personal method, or change its mind without a fabricated event."""

import asyncio
import json
import os
from dataclasses import replace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from test_preview_isolation import NOON, PROFILE, session, snapshot

from kristina_brain import Appraisal, MemorySource
from kristina_brain.recovery_choice import commit_recovery, model_actor, request_recovery
from kristina_brain.respite import preview_respite

ENABLED = replace(PROFILE, daytime_recovery=True, memory_routing=True)
CONTEXT = "До следующей встречи есть свободное время."


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "recovery-choice.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


def answer(action, **fields):
    return AsyncMock(return_value=json.dumps({"action": action, **fields}, ensure_ascii=False))


async def test_refusal_failure_and_disabled_profile_never_imply_consent(database):
    scope = uuid4().hex
    actor = answer("abstain")
    async with session(database) as brain:
        with pytest.raises(ValueError):
            await request_recovery(brain, scope, actor, context=CONTEXT)
        actor.assert_not_awaited()

    async with session(database, ENABLED) as brain:
        before = await snapshot(brain.store, scope)
        plan = await request_recovery(brain, scope, actor, context=CONTEXT)
        actor.assert_awaited_once()
        assert plan.action == "abstain"
        assert await commit_recovery(brain, scope, plan) == plan.before
        broken = AsyncMock(side_effect=TimeoutError("actor unavailable"))
        with pytest.raises(TimeoutError):
            await request_recovery(brain, scope, broken, context=CONTEXT)
        broken.assert_awaited_once()
        assert await snapshot(brain.store, scope) == before


async def test_ambiguous_or_inapplicable_answers_cannot_start_work_or_a_break(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        before = await snapshot(brain.store, scope)
        for response in (
            "Я поплачу и продолжу.",
            '{"action":"abstain","action":"continue"}',
            '{"action":"continue","minutes":30}',
            '{"action":"switch","minutes":30}',
            '{"action":"pause","minutes":true}',
            '{"action":"pause","minutes":20,"method":["прогулка"]}',
            '{"action":"abstain","method":"прогулка"}',
            '{"action":"resume"}',
        ):
            actor = AsyncMock(return_value=response)
            with pytest.raises(ValueError):
                await request_recovery(brain, scope, actor, context=CONTEXT)
            actor.assert_awaited_once()
        assert await snapshot(brain.store, scope) == before


async def test_actor_runs_outside_read_transaction_and_new_turn_supersedes_offer(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        async def interrupted(prompt):
            await brain.ingest_message(scope_id=scope, event_id="news", user_input="Встречу перенесли.")
            return '{"action":"pause","minutes":15}'

        async with asyncio.timeout(10):
            plan = await request_recovery(brain, scope, interrupted, context=CONTEXT)
        after_turn = await snapshot(brain.store, scope)
        assert (await preview_respite(brain, scope)).turn > plan.before.turn
        with pytest.raises(ValueError):
            await commit_recovery(brain, scope, plan)
        assert await snapshot(brain.store, scope) == after_turn


async def test_continue_and_pause_compete_for_the_same_choice_across_workers(database):
    scope, neighbor = uuid4().hex, uuid4().hex
    async with session(database, ENABLED) as left, session(database, ENABLED) as right:
        keep = await request_recovery(left, scope, answer("continue"), context=CONTEXT)
        pause = await request_recovery(right, scope, answer("pause", minutes=30), context=CONTEXT)
        assert keep.before == pause.before
        with pytest.raises(ValueError):
            await commit_recovery(right, neighbor, pause)
        outcomes = await asyncio.gather(
            commit_recovery(left, scope, keep), commit_recovery(right, scope, pause), return_exceptions=True,
        )
        assert sum(isinstance(item, ValueError) for item in outcomes) == 1
        current = await preview_respite(right, scope)
        assert current.version == keep.before.version + 1
        assert outcomes[int(current.active)] == current
        for plan in (keep, pause):
            with pytest.raises(ValueError):
                await commit_recovery(left, scope, plan)
        assert await preview_respite(left, scope) == current


async def test_private_methods_do_not_change_relief_or_create_biographical_evidence(database):
    scopes = (uuid4().hex, uuid4().hex)
    methods = ("Поплакать под шум воды", "Сложить журавлика из старой карты")
    async with session(database, ENABLED) as brain:
        for scope, method in zip(scopes, methods, strict=True):
            await brain.ingest_message(
                scope_id=scope, event_id="storm", user_input="Мост закрыт.",
                explicit_appraisal=Appraisal("concern", 0.9, "Мост закрыт.", "keep", "дорога", "Отложить поездку."),
            )
            await brain.record_memory_source(scope, source=MemorySource(
                source_id="route", observer_id="writer", author_id="guest", event_id="storm",
                channel="observation", kind="reported", occurred_at=NOON,
            ))
            before = await snapshot(brain.store, scope)
            actor = answer("pause", minutes=30, method=method)
            plan = await request_recovery(brain, scope, actor, context=CONTEXT)
            assert plan.method == method and plan.before.pressure > 0
            assert await snapshot(brain.store, scope) == before
            chosen = await commit_recovery(brain, scope, plan)
            assert chosen.active and chosen.pressure == plan.before.pressure
            after = await snapshot(brain.store, scope)
            assert {**after, "energy": before["energy"]} == before
            assert method not in repr(after)
        brain.clock.advance(minutes=15)
        first, second = [await preview_respite(brain, scope) for scope in scopes]
        assert 0 < first.pressure < chosen.pressure
        assert first.pressure == pytest.approx(second.pressure)
        assert first.cognitive == pytest.approx(second.cognitive)


async def test_only_explicit_resume_can_end_an_active_break_early(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        start = await request_recovery(brain, scope, answer("pause", minutes=30), context=CONTEXT)
        await commit_recovery(brain, scope, start)
        brain.clock.advance(minutes=5)
        before = await snapshot(brain.store, scope)
        for actor in (answer("continue"), answer("pause", minutes=45)):
            with pytest.raises(ValueError):
                await request_recovery(brain, scope, actor, context=CONTEXT)
        abstain = await request_recovery(brain, scope, answer("abstain"), context=CONTEXT)
        assert (await commit_recovery(brain, scope, abstain)).active
        assert await snapshot(brain.store, scope) == before
        resume = await request_recovery(brain, scope, answer("resume"), context=CONTEXT)
        assert not (await commit_recovery(brain, scope, resume)).active


async def test_expired_proposal_cannot_commit_even_if_the_dialogue_did_not_change(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        old = await request_recovery(brain, scope, answer("pause", minutes=45), context=CONTEXT)
        before = await snapshot(brain.store, scope)
        brain.clock.advance(minutes=6)
        with pytest.raises(ValueError):
            await commit_recovery(brain, scope, old)
        assert await snapshot(brain.store, scope) == before
        fresh = await request_recovery(brain, scope, answer("continue"), context=CONTEXT)
        current = await commit_recovery(brain, scope, fresh)
        assert not current.active and current.version == old.before.version + 1


async def test_activity_switch_is_not_a_rest_or_an_external_action(database):
    scope = uuid4().hex
    provider = AsyncMock()
    private = "Напишу подруге"
    provider.complete.return_value = json.dumps({"action": "switch", "method": private})
    async with session(database, ENABLED) as brain:
        await brain.ingest_message(
            scope_id=scope, event_id="signal", user_input="Нет связи.",
            explicit_appraisal=Appraisal("concern", 0.9, "Нет связи.", "keep", "радио", "Проверить позже."),
        )
        before = await snapshot(brain.store, scope)
        plan = await request_recovery(brain, scope, model_actor(provider), context=CONTEXT, rotation=2)
        provider.complete.assert_awaited_once()
        assert plan.method == private and private not in repr(plan)
        chosen = await commit_recovery(brain, scope, plan)
        assert not chosen.active and chosen.version == plan.before.version + 1
        current = await snapshot(brain.store, scope)
        assert {**current, "energy": before["energy"]} == before and private not in repr(current)
        brain.clock.advance(hours=2)
        assert (await preview_respite(brain, scope)).pressure == pytest.approx(chosen.pressure / 2)
