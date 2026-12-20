"""Regression boundaries for personal conclusions. Real CAS writes and SQLite restarts."""
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, MemoryInterpretation, MemorySource
from kristina_brain.convictions import discover_convictions
from kristina_brain.expectations import ExpectationConflict

PLAY = run_path(str(Path(__file__).parents[1] / "examples" / "convictions.py"))["replay"]
CLAIM = "забота оставляет место для выбора"
LESSON = " Я поняла, что " + CLAIM + "."
A = "Я предложила сыну самому выбрать кружок." + LESSON
B = "Я выслушала пожелания спутника перед поездкой." + LESSON
C = "Я заказала ужин за подругу." + LESSON.replace("оставляет", "не оставляет")
D = "Я выбрала гостиницу за сестру." + LESSON.replace("оставляет", "не оставляет")
WITHDRAW = "Я отказываюсь от убеждения, что " + CLAIM + "."
NOW = datetime(2026, 12, 19, tzinfo=UTC)


@asynccontextmanager
async def session(path, enabled=True):
    brain = BrainEngine(AsyncSQLiteStateStore(path), profile=replace(DEFAULT_PROFILE, memory_routing=enabled))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def save(brain, n, text, *, scope="a", kind="statement", enabled=True, delivery=None, reading=False):
    key = f"source{n}"
    reply = await brain.record_assistant_reply(
        scope_id=scope, reply_id=key, reply_text=text, infer_convictions=enabled, infer_reading_change=reading,
    )
    assert reply["accepted"]
    source = MemorySource(
        source_id=key, observer_id="writer", author_id="writer", event_id=key, channel="reply",
        kind=kind, occurred_at=NOW + timedelta(minutes=n), delivery_id=delivery or f"receipt{n}",
    )
    result = await brain.record_memory_source(scope, source=source)
    assert result["applied"]
    assert not (await brain.record_memory_source(scope, source=source))["applied"]
    return result["source"]["revision"]


async def discover(brain, scope="a"):
    return await discover_convictions(brain, scope, observer_id="writer")


async def test_action_in_conflict_with_a_value_keeps_the_value_and_audit_trail():
    conflict = "Я выбрала за спутника, кому позвонить. Я поступила вопреки своему убеждению, что " + CLAIM + "."
    item, = await PLAY([A, B, conflict, C, C, D, "Я спросила у отца, куда он хочет поехать." + LESSON])
    assert [s["state"] for s in item["steps"]] == [
        "insufficient", "supported", "supported", "contested", "revised", "contested",
    ]
    assert item["steps"][2]["side"] == "conflict"
    assert item["current"] is None
    assert [s["source"] for s in item["steps"]] == [1, 2, 3, 4, 6, 7]


async def test_withdrawal_is_directional_and_old_evidence_cannot_be_replayed():
    item, = await PLAY([A, B, WITHDRAW.replace("оставляет", "не оставляет")])
    assert item["state"] == "supported" and item["current"] == 2
    item, = await PLAY([A, B, WITHDRAW, A, B])
    assert item["state"] == "withdrawn" and item["current"] is None
    assert [s["source"] for s in item["steps"]] == [1, 2, 3]
    item, = await PLAY([A, B, WITHDRAW, C, D])
    assert item["state"] == "supported" and item["current"] == 5


async def test_echoes_and_speculation_do_not_create_a_new_basis():
    first = "Я выбрала подруге подарок." + LESSON
    item, = await PLAY([
        first, "Я выбрала подарок подруге." + LESSON, "Вчера я выбрала подруге подарок." + LESSON,
        "Я записала этот вывод." + LESSON, "Я повторила тот же вывод." + LESSON,
        "Я могла помочь сестре." + LESSON, "Я мечтала помочь соседке." + LESSON,
        "Я купила билет. Подруга сказала, что " + CLAIM + ".",
        "Я отвезла сына в школу. Мне кажется, что " + CLAIM + ".",
        "Я помогла брату собрать рюкзак. Я поняла, что забота не всегда оставляет место для выбора.",
    ])
    assert item["current"] is None and len(item["steps"]) == 1


async def test_scope_controls_revision_and_no_change_to_prediction_or_goal(tmp_path):
    path = tmp_path / "views.db"
    async with session(path) as brain:
        await brain.ingest_message(scope_id="a", event_id="e1", user_input="Жду поезд.")
        await brain.record_memory_source("a", source=MemorySource(
            source_id="train.e1", event_id="e1", observer_id="writer", author_id="guest",
            channel="observation", kind="reported", occurred_at=NOW,
        ))
        await brain.open_expectation("a", expectation_id="expect", key="arrival", source_event_id="e1")
        await brain.ingest_message(scope_id="a", event_id="e2", user_input="Он пришёл.")
        await brain.record_memory_source("a", source=MemorySource(
            source_id="train.e2", event_id="e2", observer_id="writer", author_id="station",
            channel="observation", kind="confirmed", occurred_at=NOW,
        ))
        await brain.resolve_expectation("a", expectation_id="expect", outcome_event_id="e2", outcome="occurred")
        prior, goals = await brain.expectations("a"), await brain.goals("a")
        assert prior["beliefs"]["arrival"]["positive"] == 1
        for scope in ("a", "b"):
            await save(brain, 1, A, scope=scope)
            await save(brain, 2, B, scope=scope)
        assert prior == await brain.expectations("a") and goals == await brain.goals("a")
    async with session(path) as brain:
        view = await discover(brain)
        assert view.items[0].current.source_id == "source2" and await view.is_current(brain, "a")
        assert not await view.is_current(brain, "b")
        assert not (await discover_convictions(brain, "a", observer_id="other")).items
        assert view.items[0].topic != (await discover(brain, "b")).items[0].topic
        assert CLAIM not in str(await brain.store.get_dialogue_state("a"))
        await brain.clear_expectations("a")
        assert not await view.is_current(brain, "a")
        assert not (await discover(brain)).items and (await discover(brain, "b")).items[0].current
    async with session(path, enabled=False) as brain:
        assert (await discover(brain, "b")).status == "disabled"


async def test_separate_experience_from_reading_experiment_is_revalidated(tmp_path):
    async with session(tmp_path / "report.db") as brain:
        await save(brain, 1, A)
        rev = await save(brain, 2, "Я дала соседке ключ от мастерской.", enabled=False, reading=True)
        await save(brain, 3, "Я поняла, что " + CLAIM + ", потому что я дала соседке ключ от мастерской.")
        view = await discover(brain)
        assert view.items[0].state == "supported"
        assert view.items[0].history[-1].experience.source_id == "source2"
        await brain.interpret_memory("a", interpretation=MemoryInterpretation(
            source_id="source2", source_revision=rev, interpretation_id="removed", expected_version=1,
            zone="episodic", meaning_id=None,
        ))
        assert not await view.is_current(brain, "a")
        item, = (await discover(brain)).items
        assert item.state == "insufficient" and item.current is None and len(item.history) == 1


async def test_discovery_separates_topics_and_excludes_non_evidence(tmp_path):
    async with session(tmp_path / "many.db") as brain:
        await save(brain, 1, A, enabled=False)
        assert not (await discover(brain)).items
        await save(brain, 2, A, kind="dream")
        await save(brain, 3, B, kind="fiction")
        assert not (await discover(brain)).items
        await save(brain, 4, A)
        with pytest.raises(ExpectationConflict):
            await save(brain, 5, B, delivery="receipt4")
        await save(brain, 6, "Я вернула соседу кошелёк. Я поняла, что доверие требует честности.")
        items = (await discover(brain)).items
        assert len(items) == 2 and all(x.state == "insufficient" for x in items)


async def test_old_contradiction_is_retained_after_128_entries(tmp_path):
    async with session(tmp_path / "bound.db") as brain:
        for n, line in enumerate((C, A, B, *([A] * 126))):
            await save(brain, n, line)
        result = await discover(brain)
        assert result.status == "ok"
        item, = result.items
        assert item.history[0].statement.source_id == "source0"
        assert len(item.history) == 3


async def test_new_input_during_evidence_lookup_invalidates_a_report_even_before_registration(tmp_path, monkeypatch):
    async with session(tmp_path / "race.db") as brain:
        await save(brain, 1, A)
        await save(brain, 2, B)
        previous = await discover(brain)
        assert previous.items[0].state == "supported"
        before = await brain.store.get_expectation_state("a")
        read = brain.store.find_observer_page

        async def interrupted(*args, **kwargs):
            rows = await read(*args, **kwargs)
            await brain.ingest_message(scope_id="a", event_id="pending", user_input="Поговорим об этом позже.")
            return rows

        with monkeypatch.context() as patch:
            patch.setattr(brain.store, "find_observer_page", interrupted)
            current = await discover(brain)
        assert current.status == "stale" and not current.items
        assert before == await brain.store.get_expectation_state("a")
        assert not await previous.is_current(brain, "a")
        assert (await discover(brain)).items == previous.items
