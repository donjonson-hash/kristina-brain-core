"""Observe post-rest work without manufacturing starts from contact, claims or unrelated edits."""

import json
import os
from dataclasses import replace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from test_preview_isolation import PROFILE, session, snapshot

from kristina_brain.initiative import WorkTrace, inspect_window, observe_tick, start_window, summarize
from kristina_brain.respite import choose_respite, preview_respite
from kristina_brain.return_to_work import ReturnChoice, begin_return, commit_return, preview_return, request_return

ENABLED = replace(PROFILE, memory_routing=True, daytime_recovery=True, voluntary_return=True)


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "initiative.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


async def pause_with_draft(brain, scope):
    draft = await brain.save_artifact(
        scope_id=scope, artifact_id="chapter", title="После дождя", excerpt="Сад опустел.",
    )
    job = await brain.intentions.schedule(
        scope_id=scope, source_event_id="first", kind="writing", topic=draft.title,
        plan={"artifact_id": draft.artifact_id}, ttl_minutes=120,
    )
    assert job is not None
    await choose_respite(brain, scope, await preview_respite(brain, scope), minutes=30)
    return draft, job


async def explicit_choice(brain, scope, action):
    actor = AsyncMock(return_value=json.dumps({"action": action}))
    choice = await request_return(brain, scope, actor, context="Глава ещё не закончена.")
    return await commit_return(brain, scope, choice)


async def test_prospective_window_survives_restart_and_inspection_never_ticks(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        draft, job = await pause_with_draft(brain, scope)
        before = await snapshot(brain.store, scope)
        with patch.object(brain, "heartbeat_tick", side_effect=AssertionError("unexpected live tick")):
            window = await start_window(brain, scope)
            assert (await inspect_window(brain, window)).status == "resting"
        assert await snapshot(brain.store, scope) == before

    async with session(database, ENABLED) as brain:
        brain.clock.advance(minutes=30)
        with pytest.raises(ValueError):
            await start_window(brain, scope)
        with patch.object(brain, "heartbeat_tick", side_effect=AssertionError("unexpected live tick")):
            row = await inspect_window(brain, window)
        assert row.status == "pending" and not row.turn_changed
        assert not row.claimed and not row.draft_changed and not row.initiative
        assert await snapshot(brain.store, scope) == before
        assert await brain.store.list_intentions(scope) == [job]
        assert await brain.get_artifacts(scope) == [draft]


async def test_repeated_message_decisions_never_reserve_a_slot_or_count_as_work(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        draft, job = await pause_with_draft(brain, scope)
        window = await start_window(brain, scope)
        brain.clock.advance(minutes=29)
        resting = await observe_tick(brain, window)
        assert resting.attention == "suppressed" and resting.outreach == "none"
        rows = [resting]
        for minutes in (1, 5):
            brain.clock.advance(minutes=minutes)
            row = await observe_tick(brain, window)
            assert row.status == "pending" and row.outreach == "message"
            assert not row.claimed and not row.verified_work and not row.initiative
            rows.append(row)
        assert not summarize(rows)["initiative"]
        assert await brain.store.get_proactive_contact(scope) is None
        assert (await brain.store.get_proactive_schedule(scope)).proactive_count_24h == 0
        assert await brain.store.list_intentions(scope) == [job]
        assert await brain.get_artifacts(scope) == [draft]


async def test_unattributed_edit_of_original_draft_is_not_evidence_of_initiative(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        draft, _ = await pause_with_draft(brain, scope)
        window = await start_window(brain, scope)
        brain.clock.advance(minutes=31)
        await brain.save_artifact(
            scope_id=scope, artifact_id=draft.artifact_id, title=draft.title, excerpt=draft.excerpt + " Пошёл дождь.",
        )
        row = await inspect_window(brain, window)
        assert row.draft_changed and not row.claimed
        assert not row.verified_work and not row.initiative


async def test_deferral_readiness_and_claim_without_a_new_paragraph_are_distinct(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        draft, _ = await pause_with_draft(brain, scope)
        window = await start_window(brain, scope)
        brain.clock.advance(minutes=30)
        rows = []
        for action, status in (("abstain", "pending"), ("later", "later"), ("return", "ready")):
            ticket = await explicit_choice(brain, scope, action)
            row = await inspect_window(brain, window)
            assert row.status == status and not row.claimed and not row.initiative
            rows.append(row)
            brain.clock.advance(seconds=10)
        await begin_return(brain, scope, ticket)
        running = await inspect_window(brain, window)
        assert running.claimed and not running.draft_changed
        assert not running.verified_work and not running.initiative
        assert not summarize([*rows, running])["initiative"]
        assert await brain.get_artifacts(scope) == [draft]


async def test_replacement_job_on_same_artifact_cannot_inherit_observation(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        draft, job = await pause_with_draft(brain, scope)
        window = await start_window(brain, scope)
        brain.clock.advance(minutes=31)
        assert await brain.complete_intention(scope_id=scope, intention_id=job.intention_id, status="cancelled")
        other = await brain.intentions.schedule(
            scope_id=scope, source_event_id="second", kind=job.kind, topic=job.topic, plan=job.plan,
        )
        assert (await brain.intentions.claim_next_planned(scope)).intention_id == other.intention_id
        await brain.save_artifact(
            scope_id=scope, artifact_id=draft.artifact_id, title=draft.title, excerpt="Обновление другой задачи.",
        )
        row = await inspect_window(brain, window)
        assert not row.claimed and not row.verified_work and not row.initiative


async def test_a_new_dialogue_turn_marks_the_window_as_interrupted(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        await pause_with_draft(brain, scope)
        window = await start_window(brain, scope)
        brain.clock.advance(minutes=30)
        before = await observe_tick(brain, window)
        brain.clock.advance(minutes=1)
        await brain.ingest_message(scope_id=scope, event_id="reminder", user_input="Как продвигается глава?")
        after = await observe_tick(brain, window)
        assert not before.turn_changed and after.turn_changed
        assert not after.initiative and not summarize([before, after])["initiative"]


@pytest.mark.parametrize("origin", ["independent", "prompted", "scripted", "reminder", "unknown"])
async def test_work_and_origin_are_separate_even_for_identical_verified_edits(database, origin):
    """Synthetic producer fixtures exercise both branches. They are excluded from the experiment."""
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        draft, job = await pause_with_draft(brain, scope)
        window = await start_window(brain, scope)
        brain.clock.advance(minutes=31)
        if origin == "prompted":
            ready = await explicit_choice(brain, scope, "return")
        else:
            view = await preview_return(brain, scope)
            ready = await commit_return(brain, scope, ReturnChoice(view, "return", origin=origin))
        first = await inspect_window(brain, window)
        assert first.status == "ready" and first.origin == origin and not first.initiative
        brain.clock.advance(minutes=1)
        claim = await begin_return(brain, scope, ready)
        brain.clock.advance(minutes=1)
        saved = await brain.save_artifact(
            scope_id=scope, artifact_id=draft.artifact_id, title=draft.title,
            excerpt=draft.excerpt + " С веток ещё падали капли.",
        )
        trace = WorkTrace(ready, claim, saved)
        assert not (await inspect_window(brain, window, trace=trace)).verified_work
        assert await brain.complete_intention(
            scope_id=scope, intention_id=job.intention_id, result={"artifact_id": saved.artifact_id},
        )

    async with session(database, ENABLED) as reader:
        reader.clock.advance(minutes=34)
        before = await snapshot(reader.store, scope)
        assert not (await inspect_window(reader, window)).initiative
        for wrong in (
            replace(trace, ready=replace(ready, version=ready.version + 1)),
            replace(trace, claim=replace(claim, intention_id="other")),
            replace(trace, saved=replace(saved, excerpt="Unrelated.")),
        ):
            bad = await inspect_window(reader, window, trace=wrong)
            assert not bad.verified_work and not bad.initiative
        last = await inspect_window(reader, window, trace=trace)
        assert last.verified_work and last.initiative == (origin == "independent")
        reader.clock.advance(minutes=1)
        repeat = await inspect_window(reader, window, trace=trace)
        report = summarize([first, last, repeat])
        assert report["initiative"] is (origin == "independent")
        assert report["origins"] == ([origin] if origin != "unknown" else [])
        assert before == await snapshot(reader.store, scope)
        with pytest.raises(ValueError):
            summarize([first, last, last])
        with pytest.raises(ValueError):
            summarize([first, replace(last, key=(scope, "other", 0))])
