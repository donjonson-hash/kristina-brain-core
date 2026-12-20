"""End-to-end evidence, attribution boundaries and invalidation of author-reported reasons."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, MemoryInterpretation, MemorySource
from kristina_brain.authoring import recall_meaning
from kristina_brain.reading_change import recall_reading_change

PLAY = run_path(str(Path(__file__).parents[1] / "examples" / "authoring.py"))["replay"]
OPEN = "Я написала рассказ «Мост». На перилах висит замок."
OLD = "Для меня рассказ «Мост» означает разлуку."
EVENT = "Я помогла соседке собрать чемодан."
NEW = "Теперь для меня рассказ «Мост» означает дружбу, потому что я помогла соседке собрать чемодан."
WHY = "Почему ты теперь иначе понимаешь рассказ «Мост»?"
WHAT = "Что для тебя значит рассказ «Мост»?"
NOW = datetime(2026, 12, 19, tzinfo=UTC)


async def test_same_work_after_restart_not_the_nearest_event():
    events = [OPEN, OLD, EVENT, "Я помогла соседке отнести посылку.", NEW]
    result = await PLAY(events, WHY, infer_reading_change=True)
    assert result.status == "candidate"
    assert (result.quotation, result.previous_quote, result.experience_quote, result.meaning_quote) == (
        OPEN, OLD, EVENT, NEW,
    )
    assert (await PLAY(events, WHY)).experience_quote is None


@pytest.mark.parametrize(("episode", "reason"), [
    ("Я уехала из Москвы в Тулу.", "я уехала из Тулы в Москву"),
    ("Я видела, как Анна обняла Марию.", "я видела, как Анну обняла Мария"),
    ("Я увидела 12 огней на причале.", "я увидела 18 огней на причале"),
    ("Я прошла через сад. Лена подарила деду варежки.", "я подарила деду варежки"),
    ("Я хотела помочь соседке.", "я помогла соседке"),
    ("Во сне я помогла соседке собрать чемодан.", "я помогла соседке собрать чемодан"),
])
async def test_event_roles_numbers_and_reality_status_must_agree(episode, reason):
    result = await PLAY([OPEN, OLD, episode, NEW.split("потому")[0] + "потому что " + reason + "."],
                        WHY, infer_reading_change=True)
    assert result.status == "unavailable" and result.quotation is None


@pytest.mark.parametrize("events", [
    [OPEN, OLD, EVENT, EVENT, NEW],
    [OPEN, EVENT, OLD, NEW],
    [OPEN, OLD, NEW, EVENT],
    [OPEN, OLD, EVENT, NEW.replace("дружбу", "разлуку")],
    [OPEN, OLD, EVENT, NEW.replace(", потому", ". Я опоздала, потому")],
    [OPEN, OLD, EVENT, NEW.replace("потому что", "после того как")],
    [OPEN, OLD, EVENT, NEW, "Я отказываюсь от прежнего понимания рассказа «Мост»."],
    [OPEN, OLD, EVENT, NEW, "Теперь для меня рассказ «Мост» означает прощение. Я не знаю, почему изменила мнение."],
])
async def test_do_not_reuse_an_explanation_for_another_change(events):
    result = await PLAY(events, WHY, infer_reading_change=True)
    assert result.status in {"unavailable", "unresolved"}
    assert result.quotation is result.experience_quote is result.meaning_quote is None


@pytest.mark.parametrize("action", ["withdraw", "clear", "wrong_kind", "out_of_order"])
async def test_evidence_is_scoped_revalidated_and_optional(tmp_path, action):
    brain = BrainEngine(AsyncSQLiteStateStore(tmp_path / "e.db"), profile=replace(DEFAULT_PROFILE, memory_routing=True))
    await brain.start()

    async def ask(scope):
        return await recall_reading_change(brain, scope, observer_id="writer", question=WHY)

    try:
        for scope in ("a", "b"):
            for i, text in enumerate([OPEN, OLD, EVENT, NEW]):
                key = f"line{i}"
                ok = await brain.record_assistant_reply(
                    scope_id=scope, reply_id=key, reply_text=text, infer_reading_change=True,
                )
                assert ok["accepted"]
                special = scope == "a" and i == 2
                source = MemorySource(
                    source_id=key, observer_id="writer", author_id="writer", channel="reply", event_id=key,
                    delivery_id=f"received.{key}", kind="dream" if special and action == "wrong_kind" else "statement",
                    occurred_at=NOW + timedelta(minutes=9 if special and action == "out_of_order" else i),
                )
                saved = await brain.record_memory_source(scope, source=source)
                assert saved["applied"]
                if special:
                    revision = saved["source"]["revision"]
        initial = await ask("a")
        if action in ("withdraw", "clear"):
            assert initial.experience and initial.experience.source_id == "line2"
            if action == "withdraw":
                await brain.interpret_memory("a", interpretation=MemoryInterpretation(
                    source_id="line2", source_revision=revision, zone="episodic", interpretation_id="withdraw",
                    meaning_id=None, expected_version=1,
                ))
            else:
                await brain.clear_expectations("a")
            assert not await initial.is_current(brain, "a")
        assert (await ask("a")).first is None
        if action != "clear":
            ordinary = await recall_meaning(brain, "a", observer_id="writer", question=WHAT)
            assert ordinary.latest and ordinary.latest.source_id == "line3"
        assert (await ask("b")).status == "candidate"
        for query in (WHY.replace("ты теперь", "ты не"), WHY.replace("рассказ", "взгляд подруги на рассказ")):
            empty = await recall_reading_change(brain, "b", observer_id="writer", question=query)
            assert empty.experience is None
        assert (await recall_reading_change(brain, "b", observer_id="reader", question=WHY)).first is None
    finally:
        await brain.shutdown()
