"""Exercise recall through the real reply, receipt, storage and withdrawal paths."""

from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from kristina_brain import (
    DEFAULT_PROFILE,
    AsyncSQLiteStateStore,
    BrainEngine,
    FixedClock,
    MemoryInterpretation,
    MemorySource,
    WorkRevision,
)
from kristina_brain.detail_recall import recall_episode

NOW = datetime(2026, 12, 18, 12, tzinfo=UTC)
FIRST = "Я открыла синюю шкатулку. Внутри лежал медный компас."
QUESTION = "А помнишь ту синюю шкатулку?"


@asynccontextmanager
async def session(path, *, routing=True):
    brain = BrainEngine(
        AsyncSQLiteStateStore(path), clock=FixedClock(NOW), profile=replace(DEFAULT_PROFILE, memory_routing=routing),
    )
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def save(brain, scope, key, text, minute, *, kind="statement", opt_in=True, work=None):
    options = {"infer_episode": True} if opt_in else {}
    turn = await brain.record_assistant_reply(scope_id=scope, reply_id=key, reply_text=text, **options)
    assert turn["accepted"]
    source = MemorySource(
        source_id=key, event_id=key, author_id="writer", observer_id="writer", channel="reply",
        occurred_at=NOW + timedelta(minutes=minute), kind=kind, delivery_id=f"receipt.{key}",
    )
    result = await brain.record_memory_source(scope, source=source, work_revision=work)
    return source, result["source"]["revision"]


async def read(brain, scope, observer="writer"):
    return await recall_episode(brain, scope, observer_id=observer, question=QUESTION)


async def test_reused_local_ids_stay_in_their_relationship_after_restart_and_reset(tmp_path):
    path = tmp_path / "episodes.db"
    async with session(path) as brain:
        first, _ = await save(brain, "a", "s1", FIRST, 0)
        other, _ = await save(brain, "b", "s1", "Я отдала синюю шкатулку реставратору.", 5)
        for turn in range(24):
            await brain.ingest_message(scope_id="a", event_id=f"later.{turn}", user_input="Слушаю.")
        await brain.run_sleep_consolidation("a")

    async with session(path) as brain:
        before = await brain.store.get_expectation_state("a")
        view = await read(brain, "a")
        assert view.status == "candidate" and view.sources == (first,)
        assert await view.is_current(brain, "a") and not await view.is_current(brain, "b")
        assert (await read(brain, "a", observer="someone-else")).sources == ()
        assert before == await brain.store.get_expectation_state("a")
        await brain.ingest_message(scope_id="a", event_id="pending", user_input="Уточню вопрос.")
        assert not await view.is_current(brain, "a")
        view = await read(brain, "a")
        assert await view.is_current(brain, "a")
        await brain.clear_expectations("a")
        assert not await view.is_current(brain, "a")
        assert (await read(brain, "a")).sources == ()
        assert (await read(brain, "b")).sources == (other,)


async def test_withdrawal_breaks_the_path_to_an_indirect_source(tmp_path):
    async with session(tmp_path / "bridge.db") as brain:
        first, _ = await save(brain, "a", "start", FIRST, 0)
        bridge, revision = await save(brain, "a", "bridge", "Под медный компас я подложила полосатый конверт.", 1)
        end, _ = await save(brain, "a", "end", "Полосатый конверт я отправила в Самару.", 2)
        view = await read(brain, "a")
        assert view.sources == (first, bridge, end)
        await brain.interpret_memory("a", interpretation=MemoryInterpretation(
            source_id=bridge.source_id, source_revision=revision, interpretation_id="withdraw",
            zone="associative", meaning_id=None, expected_version=1,
        ))
        assert not await view.is_current(brain, "a")
        assert (await read(brain, "a")).sources == (first,)


async def test_matching_text_alone_cannot_supply_an_episode(tmp_path):
    path = tmp_path / "eligibility.db"
    async with session(path, routing=False) as brain:
        await save(brain, "a", "disabled", FIRST, 0)
        assert (await read(brain, "a")).sources == ()
    async with session(path) as brain:
        await save(brain, "a", "default", FIRST, 1, opt_in=False)
        for minute, kind in enumerate(("dream", "fiction", "hypothesis"), 2):
            await save(brain, "a", kind, FIRST, minute, kind=kind)
        await save(brain, "a", "work", FIRST, 5, work=WorkRevision(work_id="novel", previous=None))
        turn = await brain.record_assistant_reply(scope_id="a", reply_id="pending", reply_text=FIRST, infer_episode=True)
        assert turn["accepted"]
        assert (await read(brain, "a")).sources == ()
        sent, _ = await save(brain, "a", "delivered", FIRST, 6)
        assert (await read(brain, "a")).sources == (sent,)


async def test_same_details_in_unrelated_episodes_do_not_select_the_latest(tmp_path):
    async with session(tmp_path / "ambiguity.db") as brain:
        await save(brain, "a", "shop", FIRST, 0)
        for turn in range(14):
            await brain.ingest_message(scope_id="a", event_id=f"gap.{turn}", user_input="Хорошо.")
        await save(brain, "a", "theatre", "В театре я заметила синюю шкатулку у суфлёра.", 1440)
        view = await read(brain, "a")
        assert view.status == "ambiguous" and view.sources == ()


async def test_forks_distant_turns_and_contradictions_never_extend_the_chain(tmp_path):
    async with session(tmp_path / "boundaries.db") as brain:
        first, _ = await save(brain, "a", "seed", FIRST, 0)
        await save(brain, "a", "distant", "Я купила медный компас в порту.", 125)
        assert (await read(brain, "a")).sources == (first,)
        seed, _ = await save(brain, "b", "seed", FIRST, 0)
        await save(brain, "b", "bridge", "Медный компас лежит в рюкзаке.", 1)
        await save(brain, "b", "fork", "Медный компас я отдала соседке.", 2)
        assert (await read(brain, "b")).sources == (seed,)

        await save(brain, "a", "other", "Я нашла шкатулку без замка.", 126)
        await save(brain, "a", "dream", "Мне приснилась шкатулка с замком.", 127)
        for question in ("Помнишь шкатулку с замком?", "Помнишь шкатулку?", "Помнишь синюю шкатулку или ключ?"):
            assert not (await recall_episode(brain, "a", observer_id="writer", question=question)).sources
