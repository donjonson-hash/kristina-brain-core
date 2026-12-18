"""End-to-end language and attribution boundaries for the opt-in authoring experiment."""
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, MemorySource
from kristina_brain.authoring import recall_opening

NOW = datetime(2026, 12, 18, tzinfo=UTC)
PLAY = run_path(str(Path(__file__).parents[1] / "examples" / "authoring.py"))["replay"]
OPEN = "Я набросала рассказ «Дорога». В порту было две яхты."
EDIT = "Я переписала рассказ «Дорога». В порту теперь семь яхт."
Q = "Сколько яхт было в первом варианте рассказа «Дорога»?"


async def test_free_prose_after_restart_keeps_event_roles_and_the_exact_text():
    result = await PLAY([
        OPEN, EDIT, "Я помню первую версию рассказа «Дорога». Там было три яхты.",
        "Теперь я понимаю рассказ «Дорога» иначе.", "Во сне я переписала «Дорога».",
        "Хочу переписать рассказ «Дорога» ещё раз.",
    ], Q)
    assert result.kinds == ("create", "edit", "recall", "rethink", "imagine", "other")
    assert result.bases == (None, 0, 0, 0, 0, None)
    assert (result.quotation, result.edit_index) == (OPEN, 1)


async def test_titles_disambiguate_siblings_even_when_the_most_recent_edit_is_to_the_other_story():
    lines = [OPEN, OPEN.replace("Дорога", "Отлив"), EDIT, EDIT.replace("Дорога", "Отлив")]
    named = await PLAY(lines, Q)
    assert (named.first_index, named.edit_index) == (0, 2)
    for q in (Q.replace(" «Дорога»", ""), Q.replace("Дорога", "Ветер")):
        miss = await PLAY(lines, q)
        assert miss.status in {"ambiguous", "unavailable"} and miss.quotation is None


@pytest.mark.parametrize("prose", [
    [EDIT, OPEN.replace("Я набросала рассказ", "В первом варианте рассказа")],
    [OPEN, "Я не переписала рассказ «Дорога».", "Если бы я переписала рассказ «Дорога»!"],
    ["Подруга написала рассказ «Дорога».", EDIT],
    [OPEN, "Я переписала рассказ «Отлив»."],
])
async def test_no_false_origin_or_edit(prose):
    result = await PLAY(prose, Q)
    assert result.status != "candidate" and result.quotation is None


async def test_delivery_binds_hints_and_source_kind_wins(tmp_path):
    brain = BrainEngine(AsyncSQLiteStateStore(tmp_path / "links.db"), profile=replace(DEFAULT_PROFILE, memory_routing=True))
    await brain.start()
    try:
        for i, (text, enabled, kind) in enumerate([
            (OPEN, False, "statement"), (OPEN, True, "dream"), (EDIT, True, "statement"),
        ]):
            key = f"s{i}"
            await brain.record_assistant_reply(scope_id="scope", reply_id=key, reply_text=text, infer_authorship=enabled)
            source = MemorySource(
                source_id=key, channel="reply", event_id=key, observer_id="writer", author_id="writer", kind=kind,
                occurred_at=NOW, delivery_id=f"receipt.{key}",
            )
            await brain.record_memory_source("scope", source=source)
            assert not (await brain.record_memory_source("scope", source=source))["applied"]
            row = await brain.memory_source("scope", source_id=key)
            notes = [n["meaning_id"] for n in row["interpretations"] if n["zone"] == "creative"]
            assert notes == [[], ["dream"], ["authorship.v1.edit"]][i]
            assert "Дорога" not in str(row)
        view = await recall_opening(brain, "scope", observer_id="writer", question=Q)
        assert view.first is None
    finally:
        await brain.shutdown()


async def test_negative_statements_reader_ownership_and_explicit_subjects():
    blocked = await PLAY([OPEN, "Я не отредактировала рассказ «Дорога».", "Я не изменила «Дорога»."], Q)
    assert blocked.quotation is None
    assert (await PLAY([OPEN, EDIT], "Какой был мой первый вариант «Дорога»?")).status == "pass"
    assert (await PLAY([OPEN, EDIT], "Что я сначала написала в «Дорога»?")).status == "pass"
    distinct = await PLAY([
        "Я написала рассказ про маяк, в нём 12 страниц.",
        "Я изменила рассказ про облака, в нём 17 страниц.",
    ], "Сколько страниц было в первой версии рассказа про птиц?")
    assert distinct.bases == (None, None) and distinct.first_index is None


async def test_an_elliptical_edit_can_only_use_an_uncontested_recent_project():
    edit = "Я переименовала капитана, теперь он Томас."
    only = await PLAY([OPEN, edit], Q)
    assert only.edit_index == 1
    both = await PLAY([OPEN, OPEN.replace("Дорога", "Отлив"), edit], Q)
    assert both.bases[-1] is None and both.first_index is None
    old = await PLAY([OPEN, *(["Доброе утро."] * 5), edit], Q)
    assert old.first_index is None


async def test_routine_change_and_reported_edit_are_not_the_author_revising_her_text():
    view = await PLAY([OPEN, "Я поменяла лампочку в ванной.", "Редактор переписала мой рассказ «Дорога»."], Q)
    assert view.first_index is None and view.bases == (None, None, None)
    ordinary = await PLAY([OPEN, "Поменяла лампочку в ванной.", "Заменила шину на запасную."], Q)
    assert ordinary.kinds == ("create", "other", "other")


async def test_fallback_title_requires_a_unique_full_form_and_preserves_exact_titles():
    story = "Закончила повесть «Голубая река». У окна две чайки."
    edit = "В «Голубой реке» я изменила сцену, теперь чаек три."
    question = "Сколько чаек было в первой версии «Голубой реки»?"
    view = await PLAY([story, edit], question)
    assert view.first_index == 0 and view.edit_index == 1
    sibling = "Написала повесть «Голубые реки». У окна стоят пять чаек."
    collided = await PLAY([story, sibling, edit], question)
    assert collided.status == "ambiguous" and collided.bases[-1] is None
    exact = await PLAY([story, sibling, "Я обновила повесть «Голубые реки»."],
                       "Сколько чаек было в первом варианте «Голубые реки»?")
    assert exact.first_index == 1 and exact.edit_index == 2


async def test_shared_action_cannot_override_the_declared_subject_of_an_untitled_story():
    draft = "Я написала рассказ про порт. Курьер приносит письмо на причал."
    edit = "Я изменила сцену в театре. Курьер теперь приносит письмо к гримёрке."
    question = "Что приносил курьер в первой версии рассказа про порт?"
    unrelated = await PLAY([draft, edit], question)
    assert unrelated.bases == (None, None) and unrelated.first_index is None
    matching = await PLAY([draft, edit.replace("в театре", "в порту")], question)
    assert matching.bases == (None, 0) and matching.quotation == draft


async def test_reading_again_does_not_create_an_edit_but_a_subsequent_rewrite_does():
    reading = "Я заново прочитала рассказ «Дорога» и подумала, что у капитана нет выбора."
    before = await PLAY([OPEN, reading], Q)
    assert before.kinds == ("create", "rethink") and before.first_index is None
    after = await PLAY([OPEN, reading, "Я заново написала рассказ «Дорога». Там теперь один паром."], Q)
    assert after.edit_index == 2 and after.first_index == 0
