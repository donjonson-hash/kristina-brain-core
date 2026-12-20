"""Inferred openings stay local to their relationship and separate from witnessed revisions."""

from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from kristina_brain import (
    DEFAULT_PROFILE,
    AsyncSQLiteStateStore,
    BrainEngine,
    FixedClock,
    MemoryInterpretation,
    MemorySource,
    WorkRevision,
    authoring,
)

NOW = datetime(2026, 12, 18, 1, tzinfo=UTC)
OPENING = "Я написала новый рассказ «Маяк». В гавани две лодки."
EDIT = "Я переписала рассказ «Маяк». В гавани теперь пять лодок."
QUESTION = "Сколько лодок было в первой версии рассказа «Маяк»?"


@asynccontextmanager
async def session(path):
    brain = BrainEngine(
        AsyncSQLiteStateStore(path), clock=FixedClock(NOW), profile=replace(DEFAULT_PROFILE, memory_routing=True),
    )
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def save(brain, scope, key, text, when=NOW, *, work_revision=None):
    reply = await brain.record_assistant_reply(
        scope_id=scope, reply_id=key, reply_text=text, infer_authorship=work_revision is None,
    )
    assert reply["accepted"]
    source = MemorySource(
        source_id=key, observer_id="writer", author_id="writer", channel="reply", event_id=key,
        kind="statement", delivery_id=f"receipt.{key}", occurred_at=when,
    )
    saved = await brain.record_memory_source(scope, source=source, work_revision=work_revision)
    assert saved["applied"]
    if work_revision is None:
        assert "work_revision" not in saved["source"]
    return source, saved["source"]["revision"]


async def recall(brain, scope, observer="writer"):
    return await authoring.recall_opening(brain, scope, observer_id=observer, question=QUESTION)


@pytest.mark.parametrize("action", ["withdraw", "clear"])
async def test_identical_ids_survive_restart_and_changes_stay_local(tmp_path, action):
    path = tmp_path / "openings.db"
    async with session(path) as brain:
        # Only the timestamps distinguish the two deliveries. Even the receipt IDs coincide.
        earlier = NOW - timedelta(minutes=1)
        first, revision = await save(brain, "a", "first", OPENING, earlier)
        edit, _ = await save(brain, "a", "edit", EDIT, earlier)
        other_first, _ = await save(brain, "b", "first", OPENING)
        other_edit, _ = await save(brain, "b", "edit", EDIT)

    async with session(path) as brain:
        result = await recall(brain, "a")
        assert result.status == "candidate"
        assert (result.first, result.edit) == (first, edit)
        other = await recall(brain, "a", observer="reader")
        assert other.first is other.edit is None

        if action == "withdraw":
            await brain.interpret_memory("a", interpretation=MemoryInterpretation(
                source_id="first", source_revision=revision, interpretation_id="withdraw",
                zone="creative", meaning_id=None, expected_version=1,
            ))
        else:
            await brain.clear_expectations("a")
        hidden = await recall(brain, "a")
        assert hidden.first is hidden.edit is None
        intact = await recall(brain, "b")
        assert intact.status == "candidate"
        assert (intact.first, intact.edit) == (other_first, other_edit)


async def test_inferred_edits_cannot_advance_a_witnessed_work(tmp_path):
    async with session(tmp_path / "work.db") as brain:
        work = WorkRevision(work_id="lighthouse", previous=None)
        original, _ = await save(brain, "a", "confirmed", OPENING, work_revision=work)
        before = await brain.work_versions("a", observer_id="writer", work_id=work.work_id)
        assert before.first.source == original

        await save(brain, "a", "first", OPENING)
        await save(brain, "a", "edit", EDIT)
        after = await brain.work_versions("a", observer_id="writer", work_id=work.work_id)
        assert after.first == after.latest == before.first


async def test_withdrawing_a_rename_invalidates_dependent_edits_even_under_the_old_name(tmp_path):
    path = tmp_path / "renames.db"
    new_q = QUESTION.replace("Маяк", "Сигнал")
    async with session(path) as brain:
        first, _ = await save(brain, "a", "first", OPENING)
        mid, revision = await save(brain, "a", "rename", "Переименовала «Маяк» в «Сигнал».")
        last, _ = await save(brain, "a", "later", EDIT.replace("Маяк", "Сигнал"))
        await save(brain, "b", "first", OPENING)
        await save(brain, "b", "later", EDIT.replace("Маяк", "Сигнал"))
    async with session(path) as brain:
        view = await authoring.recall_opening(brain, "a", observer_id="writer", question=new_q)
        assert (view.first, view.via, view.edit) == (first, mid, last)
        assert (await recall(brain, "b")).first is None
        await brain.interpret_memory("a", interpretation=MemoryInterpretation(
            source_id="rename", source_revision=revision, interpretation_id="withdraw",
            zone="creative", meaning_id=None, expected_version=1,
        ))
        assert not await view.is_current(brain, "a")
        assert (await recall(brain, "a")).first is None
        assert (await authoring.recall_opening(brain, "a", observer_id="writer", question=new_q)).first is None


async def test_rethinking_depends_on_active_rename_and_cannot_cross_scopes(tmp_path):
    path = tmp_path / "reflection.db"
    async with session(path) as brain:
        first, _ = await save(brain, "a", "first", OPENING)
        mid, revision = await save(brain, "a", "rename", "Переименовала «Маяк» в «Сигнал».")
        latest, _ = await save(brain, "a", "view", "Теперь я поняла, что «Сигнал» для меня про семью.")
        await save(brain, "b", "first", OPENING)
    async with session(path) as brain:
        async def read(scope="a", writer="writer", name="Маяк"):
            return await authoring.recall_meaning(
                brain, scope, observer_id=writer, question=f"Что для тебя значит рассказ «{name}»?",
            )
        found = await read()
        assert (found.first, found.via, found.latest) == (first, mid, latest)
        assert (await read("b")).latest is None and (await read(writer="other")).latest is None
        await brain.interpret_memory("a", interpretation=MemoryInterpretation(
            source_id="rename", source_revision=revision, interpretation_id="withdraw",
            zone="creative", meaning_id=None, expected_version=1,
        ))
        assert not await found.is_current(brain, "a")
        assert (await read()).latest is None and (await read(name="Сигнал")).latest is None


async def test_withdrawal_hides_latest_without_promoting_the_older_meaning(tmp_path):
    async with session(tmp_path / "views.db") as brain:
        async def read():
            return await authoring.recall_meaning(
                brain, "a", observer_id="writer", question="Какой смысл ты видишь в рассказе «Маяк»?",
            )
        await save(brain, "a", "open", OPENING)
        prior, _ = await save(brain, "a", "one", "Теперь я понимаю «Маяк» иначе. Он о море.")
        latest, rev = await save(brain, "a", "two", "Теперь «Маяк» для меня о доме.")
        view = await read()
        assert (view.previous, view.latest) == (prior, latest)
        await brain.interpret_memory("a", interpretation=MemoryInterpretation(
            source_id="two", source_revision=rev, interpretation_id="withdraw",
            zone="creative", meaning_id=None, expected_version=1,
        ))
        assert not await view.is_current(brain, "a")
        assert (await read()).latest is None
        newest, _ = await save(brain, "a", "three", "Я поняла, что «Маяк» для меня о семье.")
        found = await read()
        assert found.latest == newest and found.previous is None
        await brain.clear_expectations("a")
        assert not await found.is_current(brain, "a")
        assert (await read()).latest is None


async def test_doubt_invalidates_only_its_own_scope_and_breaks_the_sequence(tmp_path):
    async with session(tmp_path / "pause.db") as brain:
        async def read(scope):
            return await authoring.recall_meaning(
                brain, scope, observer_id="writer", question="Какой смысл ты видишь в рассказе «Маяк»?",
            )

        for scope in ("a", "b"):
            await save(brain, scope, "open", OPENING)
            await save(brain, scope, "one", "Теперь мне кажется, что «Маяк» для меня о море.")
        previous = await read("a")
        other = await read("b")
        assert previous.latest_confidence == other.latest_confidence == "tentative"
        await save(brain, "a", "two", "Я отказываюсь от прежнего понимания рассказа «Маяк».")
        assert not await previous.is_current(brain, "a")
        assert await other.is_current(brain, "b")
        assert (await read("a")).status == "unresolved"
        assert await read("b") == other
        entry, = await brain.store.find_memory_entries("a", (), source_ids=["two"], limit=1)
        assert "Маяк" not in str(entry) and "отказываюсь" not in str(entry)
        latest, _ = await save(brain, "a", "three", "Я поняла, что «Маяк» для меня о семье.")
        renewed = await read("a")
        assert (renewed.latest, renewed.latest_confidence) == (latest, "stated")
        assert renewed.previous is renewed.previous_confidence is None


async def test_a_turn_without_a_source_invalidates_resolved_text_only_in_its_own_scope(tmp_path):
    async with session(tmp_path / "pending.db") as brain:
        work = WorkRevision(work_id="lighthouse", previous=None)
        await save(brain, "a", "confirmed", OPENING, work_revision=work)
        await save(brain, "a", "first", OPENING)
        await save(brain, "a", "edit", EDIT)
        candidates = (
            await recall(brain, "a"),
            await brain.work_versions("a", observer_id="writer", work_id=work.work_id),
        )
        before = await brain.store.get_expectation_state("a")
        for scope in ("b", "a"):
            await brain.ingest_message(scope_id=scope, event_id="later", user_input="Подожди, я про другой текст.")
            assert before == await brain.store.get_expectation_state("a")
            for candidate in candidates:
                assert await candidate.is_current(brain, "a") is (scope == "b")
        fresh = await recall(brain, "a")
        assert await fresh.is_current(brain, "a")
        assert fresh.first == candidates[0].first and fresh.edit == candidates[0].edit
