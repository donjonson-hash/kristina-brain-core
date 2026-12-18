"""End-to-end host-side checks with an actual scoped journal and a bounded recent window."""
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource

EXAMPLE = run_path(str(Path(__file__).parents[1] / "examples" / "draft_recall.py"))
T0 = datetime(2026, 12, 18, tzinfo=UTC)
QUESTION = "Сколько чашек было в первом варианте рассказа?"
ORIGINAL = "В моём первом варианте рассказа было две чашки."
EDIT = "В позднем варианте рассказа было двенадцать чашек."
RECAP = "В первом варианте рассказа было двадцать три чашки."


async def run(db, earlier, *, question=QUESTION, edit=EDIT, missing=False):
    def engine():
        return BrainEngine(
            AsyncSQLiteStateStore(db), clock=FixedClock(T0), profile=replace(DEFAULT_PROFILE, memory_routing=True),
        )

    brain = engine()
    await brain.start()
    records = {}

    async def say(text, kind="statement"):
        mid = len(records) + 1
        cue = "other" if text == "Хорошо." else "subject"
        result = await brain.record_assistant_reply(
            scope_id="one", reply_id=f"out.{mid}", reply_text=text, memory_cues=[cue],
        )
        assert result["accepted"]
        source = MemorySource(
            observer_id="writer", author_id="writer", event_id=f"out.{mid}", source_id=f"s.{mid}",
            channel="reply", kind=kind, delivery_id=f"receipt.{mid}", occurred_at=T0,
        )
        await brain.record_memory_source("one", source=source)
        records[source] = text

    try:
        if earlier:
            await say(earlier)
        for _ in range(21):
            await say("Хорошо.")
        await say(edit)
        await say("Мне снились двенадцать чашек.", "dream")
        await say(RECAP)
        await brain.run_sleep_consolidation("one")
    finally:
        await brain.shutdown()

    window = list(records)[-20:]

    def resolve(source):
        assert source in records and source.kind == "statement"
        if missing and source not in window:
            return None
        return records[source], source in window

    brain = engine()
    await brain.start()
    try:
        return await EXAMPLE["inspect_draft"](
            brain, "one", observer_id="writer", question=question, cues=["subject"], resolve=resolve,
        )
    finally:
        await brain.shutdown()


@pytest.mark.parametrize("number", ["две", "четыре"])
async def test_exact_prior_statement_survives_sleep_and_retelling(tmp_path, number):
    line = ORIGINAL.replace("две", number)
    result = await run(tmp_path / "book.db", line)
    assert result.status == "quote" and list(result.context().values()) == [line]


@pytest.mark.parametrize("earlier", [None, "Я отлично помню, в первом варианте было сто чашек.", ORIGINAL + "х" * 241])
async def test_missing_weak_or_oversized_source_returns_only_a_search_status(tmp_path, earlier):
    result = await run(tmp_path / "book.db", earlier)
    assert result.status == "unavailable" and result.excerpt is None
    assert len(result.context()) == 1 and "чаш" not in str(result.context())


async def test_mixed_titles_or_missing_journal_row_do_not_expose_an_excerpt(tmp_path):
    first = "В первом варианте «Лето» у окна было две чашки."
    edit = "В новой редакции «Зима» у окна теперь четыре чашки."
    conflict = await run(tmp_path / "titles.db", first, edit=edit)
    assert conflict.status == "ambiguous" and conflict.excerpt is None
    broken = await run(tmp_path / "missing.db", ORIGINAL, missing=True)
    assert broken.status == "stale" and broken.context() == {}


def test_reader_dream_and_creative_requests_remain_with_their_original_routes():
    for question in (
        "Сколько чашек было в моей первой зарисовке?",
        "Сколько чашек тебе снилось в первый раз?",
        "Придумай, сколько чашек было в первом черновике?",
        "Какое было твоё первое слово?",
        "Сколько чашек было в последней версии?",
    ):
        assert not EXAMPLE["early_question"](question)


async def test_author_introduction_requires_a_separate_assertion_about_the_subject(tmp_path):
    question = "Сколько башен было на рисунке, с которого ты начала?"
    edit = "Дорисовала ещё одну башню. Башен стало четыре."
    intro = "Знаешь, каким был мой набросок?"
    line = intro + " У ворот было три башенки."
    result = await run(tmp_path / "intro.db", line, question=question, edit=edit)
    assert result.status == "quote" and result.excerpt == line
    for i, text in enumerate((
        "Знаешь, сколько башен вмещал мой набросок? Покажу завтра.",
        intro + " Может, там было пять башен?",
    )):
        unresolved = await run(tmp_path / f"intro-{i}.db", text, question=question, edit=edit)
        assert unresolved.status == "unavailable" and unresolved.excerpt is None
