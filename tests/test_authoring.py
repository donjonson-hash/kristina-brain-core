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


async def test_renamed_story_keeps_both_names_and_the_exact_opening_across_sleep():
    renamed = "Я переименовала «Дорогу» в «Дальний берег» и заменила яхты паромом."
    latest = "Я переписала «Дальний берег». Теперь паром везёт велосипед."
    for title in ("Дорога", "Дальнего берега"):
        view = await PLAY([OPEN, renamed, latest], Q.replace("Дорога", title))
        assert view.bases == (None, 0, 0)
        assert view.quotation == OPEN and view.edit_index == 2


async def test_new_name_requires_an_actual_rename_and_distinct_details():
    original = "Я написала рассказ «Подарок». На чердаке Марина прячет в сундуке две открытки."
    new = "Я сменила название на «Тайник». В сундуке на чердаке Марина теперь прячет бусы."
    question = "Что прятала Марина в первом варианте «Тайника»?"
    match = await PLAY([original, new], question)
    assert match.quotation == original and match.bases == (None, 0)
    for line in (
        "Мне приснилось, что я переименовала «Подарок» в «Тайник».",
        "Я не переименовала «Подарок» в «Тайник».",
        "Я переписала «Тайник». В сундуке на чердаке Марина теперь прячет бусы.",
        "Я сменила название на «Тайник». Марина, Марина, Марина.",
        "Вчера перечитала «Подарок» и «Тайник».",
    ):
        assert (await PLAY([original, line], question)).quotation is None


async def test_similar_untitled_stories_require_separating_details_not_recency():
    original = "Я написала рассказ про ураган. На острове рыбак меняет парус у старого катера."
    sibling = "Я написала рассказ про наводнение. На острове рыбак кормит собаку у лодки."
    ambiguous = "Я переписала рассказ. Теперь рыбак на острове рисует открытку."
    unique = "Я переделала сцену. Рыбак на острове чинит парус катера, а рядом лежит весло."
    question = "Что было в первой версии рассказа про ураган?"
    for left, right in ((original, sibling), (sibling, original)):
        texts = [left, right]
        hit = await PLAY([*texts, ambiguous, unique], question)
        assert hit.bases[2] is None and hit.bases[3] == texts.index(original)
        assert hit.quotation == original
        assert (await PLAY([*texts, ambiguous, unique], question.replace("ураган", "наводнение"))).quotation is None


async def test_alias_cannot_claim_another_work_or_override_a_later_title_collision():
    original_b = "Сочинила рассказ «Волна». Там летят чайки."
    rename = "Я переименовала «Дорогу» в «Волну»."
    question = "Что было в первом варианте «Волны»?"
    conflict = await PLAY([OPEN, original_b, rename], question)
    assert conflict.quotation is None and conflict.bases[-1] is None
    later = await PLAY([OPEN, rename, original_b], question)
    assert later.status == "ambiguous" and later.quotation is None


async def test_object_name_and_conflicting_work_name_do_not_redirect_later_edits():
    boat = "В рассказе «Дорога» я переименовала лодку в «Прилив»."
    other = "Написала рассказ «Прилив». В порту один буксир."
    rename = "Я переименовала рассказ «Дорога» в «Прилив»."
    question = "Что было в первом варианте «Прилив»?"
    assert (await PLAY([OPEN, boat], question)).quotation is None
    after = await PLAY([OPEN, other, rename, "Я переписала «Прилив». Теперь яхта одна."], question)
    assert after.quotation is None and after.bases[-1] is None
    account = "В первом варианте рассказа «Прилив» было пять катеров."
    view = await PLAY([OPEN, rename, account], question)
    assert view.kinds[-1] == "recall" and view.quotation == OPEN


async def test_incidental_place_is_not_the_explicit_subject():
    view = await PLAY([
        "Сочинила рассказ про болото. У озера курьер нашёл телеграмму.",
        "В рассказе про озеро я заменила телеграмму курьера на чемодан.",
    ], "Что было в первой версии рассказа про болото?")
    assert view.bases[-1] is None and view.quotation is None


async def test_replacement_uses_the_previous_object_not_the_one_from_the_other_story():
    first = "Я сочинила притчу про старого пекаря. Он испёк макет вокзала."
    second = "Я написала другую притчу. Молодая пекарша по памяти слепила фигурку вороны."
    edit = "У пекарши в притче я заменила фигурку вороны на макет вокзала."
    other = "В притче про старого пекаря я переделала финал. Теперь он печёт ворону."
    question = "Что слепила молодая пекарша в первом варианте притчи?"
    hit = await PLAY([first, second, edit, other], question)
    assert hit.kinds == ("create", "create", "edit", "edit")
    assert hit.quotation == second and hit.edit_index == 2 and hit.bases[2:] == (1, 0)
    for query in ("Чем я закончила первый вариант притчи?", "Вернёмся к моему первому варианту притчи?"):
        assert (await PLAY([first, second, edit, other], query)).status == "pass"


async def test_a_new_untitled_piece_blocks_a_single_false_match_on_shared_details():
    texts = [
        "Написала рассказ про фотографа. На карнавале фотограф прячет снимок сестры под шляпой.",
        "Допечатала ещё один рассказ. В метель фотограф прячет снимок дяди под пальто.",
        "Изменила рассказ про фотографа на карнавале. Теперь он прячет снимок брата под шляпой.",
        "Переписала рассказ о метели. Теперь он прячет снимок матери.",
    ]
    question = "Чей снимок прятал фотограф, когда шёл снег, в первой версии рассказа?"
    result = await PLAY(texts, question)
    assert result.kinds[:2] == ("create", "create")
    assert result.first_index != 0 and result.edit_index != 2


async def test_personal_meaning_keeps_the_prior_view_but_is_not_an_edit():
    story = [
        OPEN,
        "Для меня рассказ «Дорога» теперь о том, как трудно просить о помощи.",
        "Мне снилось, что рассказ «Дорога» на самом деле про остров.",
        "Я помню, что когда-то понимала «Дорогу» иначе.",
        "Я поняла, что рассказ «Дорога» для меня про право вернуться.",
        "Редактор говорит, что «Дорога» для меня про разлуку.",
    ]
    view = await PLAY(story, "Как изменился для тебя смысл рассказа «Дорога»?")
    assert (view.first_index, view.previous_index, view.meaning_index) == (0, 1, 4)
    assert view.previous_quote == story[1] and view.meaning_quote == story[4]
    assert view.edit_index is None and view.quotation == OPEN
    assert (await PLAY(story, Q)).quotation is None


async def test_meaning_never_comes_from_a_dream_agent_guess_or_reader_request():
    lines = [
        OPEN, EDIT,
        "Во сне я поняла, что для меня «Дорога» про тоску.",
        "Я не поняла, что для меня значит «Дорога».",
        "Подруга сказала, будто для меня «Дорога» про ревность.",
        "Хочу решить, чем станет для меня рассказ «Дорога».",
        "В первом варианте «Дорога» была о борьбе со стихией.",
    ]
    view = await PLAY(lines, "В чём для тебя смысл рассказа «Дорога»?")
    assert view.quotation is None and view.meaning_quote is None
    own = [OPEN, "Теперь я понимаю рассказ «Дорога» иначе. Для меня он о выборе."]
    for question in ("Что для меня значит «Дорога»?", "Придумай новый смысл рассказа «Дорога»?",
                     "Что для тебя значат «Дорога» и «Отлив»?"):
        assert (await PLAY(own, question)).meaning_quote is None


async def test_distinct_actors_same_setting_and_action_do_not_exchange_edits():
    left = "Я написала сказку про часовщика, который в башне зажигает фонарь."
    right = "Я написала сказку про художника, который в башне зажигает свечу."
    lines = [left, right, "В сказке про художника я заменила свечу на звезду."]
    absent = await PLAY(lines, "Что зажигал часовщик в башне в первом варианте сказки?")
    found = await PLAY(lines, "Что зажигал художник в башне в первом варианте сказки?")
    assert absent.quotation is None
    assert found.quotation == right and found.edit_index == 2
    assert (await PLAY(lines, "Что зажигали в башне в первой версии?")).quotation is None


async def test_no_character_speech_or_editor_perspective_as_the_writers_reason():
    own = "Теперь я понимаю рассказ «Дорога» иначе. Для меня он о выборе."
    character = "В рассказе «Дорога» героиня шепчет: теперь я поняла, что это про дом."
    lines = [OPEN, EDIT, own, character]
    result = await PLAY(lines, "Что для тебя означает «Дорога»?")
    assert result.meaning_quote == own
    assert (await PLAY(lines, "Что теперь означает «Дорога» для редактора?")).meaning_quote is None
    edited = await PLAY(lines, "Что ты изменила в первой версии рассказа «Дорога»?")
    assert edited.edit_index == 1 and edited.meaning_index is None


async def test_opposite_directions_of_the_same_action_are_distinct():
    first = "Я написала сказку о том, как художник учит пекаря петь."
    second = "Я сочинила другую сказку. Пекарь учит художника петь."
    change = "Я переписала сказку, где художник учит пекаря петь. Теперь они танцуют."
    story = [first, second, change]
    right = await PLAY(story, "Что было в самом первом варианте сказки, где пекарь учится петь у художника?")
    wrong = await PLAY(story, "Что было в самом первом варианте сказки, где художник учится петь у пекаря?")
    assert right.quotation == first and right.edit_index == 2
    assert wrong.quotation is None


async def test_similar_word_prefix_cannot_override_competing_location():
    lines = [
        "Я написала зарисовку о кладоискателе, который находит компас под мостом.",
        "Я написала зарисовку о кладоискателе, который обнаружил компас под лестницей.",
        "В зарисовке с мостом я вычеркнула компас и вписала вместо него часы.",
    ]
    assert (await PLAY(lines, "Что было в первой зарисовке о находке кладоискателя под лестницей?")).quotation is None
    assert (await PLAY(lines, "Что было в первой зарисовке о кладоискателе под мостом?")).quotation == lines[0]


async def test_written_story_can_contain_a_dream_and_an_edit_by_a_character():
    first = "Я написала историю «Сад» о том, как садовник засыпает в чужом саду и видит во сне море."
    change = "Я переписала историю «Сад». Теперь он видит маяк."
    q = "Что происходило в первой версии истории «Сад»?"
    actual = await PLAY([first, change], q)
    assert actual.quotation == first and actual.edit_index == 1
    imagined = await PLAY(["Во сне я написала историю «Сад» о том, как садовник видит море.", change], q)
    assert imagined.quotation is None
    unrelated = await PLAY(["Я написала повесть «Сад», где Лена переписала чужое письмо."], q)
    assert unrelated.kinds == ("create",) and unrelated.edit_index is None


async def test_retelling_a_change_of_view_is_one_statement_with_its_own_source():
    line = "Тогда я видела в «Дороге» просто отдых. Сейчас я читаю её как своё прощание с домом."
    meaning = "Как ты переосмыслила рассказ «Дорога»?"
    lines = [OPEN, EDIT, line, "Раньше я читала «Дорогу» сестре. Теперь я читаю её друзьям."]
    answer = await PLAY(lines, meaning)
    assert answer.meaning_quote == line and answer.previous_index is None
    assert answer.indexed == (True, True, True, False)
    assert (await PLAY(lines, Q)).edit_index == 1


async def test_unspoken_or_borrowed_ideas_do_not_replace_a_personal_interpretation():
    first = "Я поняла, что «Дорога» для меня о доме."
    lines = [OPEN, first,
             "Раньше я думала, что рассказ «Дорога» про страх.",
             "По её мнению, теперь я читаю «Дорогу» как своё признание.",
             "Если бы я переосмыслила «Дорогу», теперь я увидела бы в ней свой страх.",
             "Теперь я читаю «Дорогу» в своей комнате.",
             "Теперь я вижу в «Дороге» две опечатки.",
             "Редактор пишет: теперь я вижу в «Дороге» свою молодость.",
             "Рассказываю, что героиня поняла в «Дороге». Теперь я читаю главу детям."]
    answer = await PLAY(lines, "Что для тебя значит рассказ «Дорога»?")
    assert answer.meaning_quote == first and not any(answer.indexed[2:])


async def test_an_elliptical_new_work_needs_recent_active_writing_context():
    second = "Ещё я написала, как скрипач чинит старые часы у фонтана."
    edit = "Я переделала рассказ о скрипаче. Теперь он чинит часы дома."
    query = "Что было в первой версии рассказа о скрипаче?"
    assert (await PLAY([second, edit], query)).quotation is None
    assert (await PLAY([OPEN, second, edit], query)).quotation == second
    assert (await PLAY([OPEN, *(["Слушаю."] * 5), second, edit], query)).quotation is None


async def test_a_conditional_detail_does_not_restore_a_superseded_view():
    earlier = "Сначала я поняла «Дорогу» как признание в тоске."
    later = "Я поняла «Дорогу» иначе. Теперь она для меня о тех, кто поможет, если я упаду."
    guess = "Если я переосмыслю «Дорогу», то я увижу в ней свою слабость."
    view = await PLAY([OPEN, earlier, later, guess], "Как ты теперь понимаешь «Дорогу»?")
    assert view.meaning_quote == later and view.previous_quote == earlier
    assert not view.indexed[-1]


async def test_changing_an_opinion_never_creates_a_textual_revision():
    perspective = "Я пересмотрела своё отношение к рассказу «Дорога». Теперь я вижу в нём свой страх перемен."
    lines = [OPEN, perspective]
    read = await PLAY(lines, "Как изменилось твоё отношение к «Дороге»?")
    assert read.meaning_quote == perspective and read.edit_index is None
    assert (await PLAY(lines, Q)).quotation is None
    versions = await PLAY([*lines, EDIT], "О чём ты писала в первом варианте «Дороги»?")
    assert versions.quotation == OPEN and versions.edit_index == 2


async def test_revisiting_a_character_and_changing_a_clue_do_not_cross_indices():
    initial = "Я написала детектив «Снег». Я хотела передать тревогу."
    later = "Я пересмотрела своё понимание героя. Теперь «Снег» для меня о прощении."
    clue = "Я сменила улику в «Снеге». Для меня это по-прежнему история о прощении."
    q = "Какой была первая версия детектива «Снег»?"
    assert (await PLAY([initial, later], q)).first_index is None
    sources = [initial, later, clue]
    assert (await PLAY(sources, q)).edit_index == 2
    assert (await PLAY(sources, "Что для тебя значит «Снег»?")).meaning_quote == later


async def test_a_new_focus_can_identify_an_untitled_work_but_mixed_evidence_cannot():
    first = "Я написала рассказ про Марию, которая в метель нашла в ангаре потерянную брошку у кабины пилота."
    second = "Я написала другой рассказ про Катю, которая на перроне потеряла чемодан."
    edit = "В рассказе про ангар я перенесла находку брошки из кабины в карман пилота."
    mixed = "В рассказе про ангар я переделала сцену с чемоданом на перроне."
    question = "Что было в изначальной версии рассказа про Марию?"
    for texts in ([first], [second, first], [first, second]):
        hit = await PLAY([*texts, edit], question)
        assert hit.quotation == first and hit.bases[-1] == texts.index(first)
    conflict = await PLAY([first, second, mixed], question)
    assert conflict.quotation is None and conflict.bases[-1] is None


async def test_a_prop_shared_by_two_genres_cannot_redirect_a_revision():
    poem = "Я написала стихотворение. В порту моряк чинит алый зонт у лодки в память о матери."
    tale = "Я сочинила легенду, ещё не придумала названия. На пляже девочка с алым зонтом машет матери в лодке."
    edit = "Я изменила в легенде сигнал девочки. Теперь она раскрывает алый зонт, чтобы мать увидела его из лодки."
    result = await PLAY([poem, tale, edit], "Что в первой версии твоей легенды делала девочка на пляже?")
    assert result.kinds == ("create", "create", "edit")
    assert result.bases[-1] == 1 and result.quotation == tale
    other = await PLAY([poem, tale, edit], "Что чинил моряк в первой версии стихотворения?")
    assert other.quotation is None


@pytest.mark.parametrize("reverse", [True, False])
async def test_two_readings_of_the_same_deed_stay_with_the_correct_draft(reverse):
    opening = "Я написала рассказ без названия. Смотритель открывает калитку у реки."
    closing = "Я сочинила рассказ. Смотритель закрывает калитку у реки."
    works = [closing, opening] if reverse else [opening, closing]
    lines = [
        *works,
        "Теперь я вижу в рассказе, где смотритель открывал калитку, попытку кого-то отпустить.",
        "Теперь я понимаю рассказ, где смотритель открывает калитку, иначе. Для меня это доверие.",
        "Редактор говорит, что рассказ, где смотритель открывает калитку, для меня про страх.",
    ]
    question = "Как ты теперь понимаешь рассказ, где смотритель открывает калитку?"
    view = await PLAY(lines, question)
    assert (view.quotation, view.previous_quote, view.meaning_quote) == (opening, lines[2], lines[3])
    assert view.edit_index is None
    for verb in ("закрывает", "не открывает", "никогда не открывает", "больше не открывает", "ремонтирует"):
        assert (await PLAY(lines, question.replace("открывает", verb))).quotation is None
    assert (await PLAY(lines, "Какой смысл ты видишь в рассказе про смотрителя у калитки?")).quotation is None
    assert (await PLAY(lines, "Что было в первом варианте рассказа про смотрителя?")).quotation is None


async def test_a_later_interpretation_is_not_a_new_subject_or_a_revision():
    first = "Я сочинила басню про гордость. В мельнице висит касса из панциря."
    other = "Я написала басню про бедность. Воробей ищет ночлег."
    view = "В басне с кассой из панциря я ни строчки не поправила. Теперь для меня она про бедность."
    question = "Что для тебя теперь значит басня про гордость?"
    lines = [first, other, view]
    result = await PLAY(lines, question)
    assert result.kinds[-1] == "rethink"
    assert result.quotation == first and result.meaning_quote == view
    assert (await PLAY(lines, question.replace("гордость", "бедность"))).quotation is None
    assert (await PLAY(lines, "Что было в первой версии басни про гордость?")).quotation is None


async def test_a_denial_on_one_clause_does_not_hide_a_real_edit():
    lines = [
        OPEN,
        "В рассказе «Дорога» я не переписала финал, но заменила яхты на паромы. Для меня это теперь про разлуку.",
    ]
    view = await PLAY(lines, "Что было в первом варианте рассказа «Дорога»?")
    assert view.quotation == OPEN and view.edit_index == 1
    assert (await PLAY(lines, "Что для тебя значит рассказ «Дорога»?")).meaning_quote is None


async def test_a_third_party_rereading_does_not_replace_the_writers_view():
    earlier = "Сейчас для меня «Дорога» про тоску."
    sibling = "Моя сестра перечитала и поняла, что «Дорога» про страх."
    question = "Как ты теперь понимаешь рассказ «Дорога»?"
    result = await PLAY([OPEN, earlier, sibling], question)
    assert result.meaning_quote == earlier and not result.indexed[-1]
    current = "Перечитала и поняла, что «Дорога» для меня о доверии. В тексте всё по-прежнему."
    result = await PLAY([OPEN, earlier, sibling, current], question)
    assert result.meaning_quote == current and result.previous_quote == earlier


async def test_speech_in_the_scene_and_the_speaker_of_the_reading_stay_distinct():
    start = "Я сочинила рассказ о певице. Она поёт у окна, и из сада ей отвечает соловей."
    old = "Для меня рассказ про певицу теперь о радости возвращения."
    new = "Я вернулась к рассказу о певице. Теперь я слышу в пении у окна тоску той, которой отвечает соловей."
    guest = "Редактор отвечает, что рассказ о певице для меня теперь про страх."
    result = await PLAY([start, old, new, guest], "Что для тебя значит рассказ про певицу?")
    assert result.quotation == start and result.meaning_quote == new and result.previous_quote == old
    assert not result.indexed[-1]


async def test_act_named_before_an_abstract_explanation_keeps_the_latest_view():
    opening = "Я написала пьесу о продавщице. Она отдала пассажиру письмо."
    other = "Я написала пьесу про ожидание. Сосед дожидается сына на остановке."
    first = "Теперь я понимаю пьесу о продавщице иначе. Для меня это нежность."
    later = "Я иначе понимаю поступок продавщицы. Для меня вернуть письмо теперь значит сказать об ожидании."
    lines = [opening, other, first, later]
    view = await PLAY(lines, "Что для тебя значит поступок продавщицы с письмом?")
    assert (view.quotation, view.previous_quote, view.meaning_quote) == (opening, first, later)
    assert (await PLAY(lines, "Что для тебя значит пьеса про ожидание?")).quotation is None


async def test_reading_keeps_the_authors_qualification_after_an_edit_and_factual_guess():
    first = "Для меня рассказ «Дорога» означает возвращение домой."
    hedge = "Теперь мне кажется, что рассказ «Дорога» для меня о прощании."
    question = "Что для тебя значит рассказ «Дорога»?"
    lines = [
        OPEN, first, EDIT, hedge,
        "Мне кажется, в рассказе «Дорога» про Лиду письмо лежало на скамейке.",
        "Редактор сказал, что он отказывается от прежнего понимания рассказа «Дорога».",
        "Не уверена, в первой версии рассказа «Дорога» было три яхты.",
    ]
    view = await PLAY(lines, question)
    assert (view.previous_quote, view.previous_confidence) == (first, "stated")
    assert (view.meaning_quote, view.latest_confidence) == (hedge, "tentative")
    opening = await PLAY(lines, Q)
    assert (opening.quotation, opening.edit_index) == (OPEN, 2)
    next_view = await PLAY([*lines, "Я поняла, что «Дорога» для меня о семье."], question)
    assert (next_view.previous_quote, next_view.previous_confidence) == (hedge, "tentative")
    assert (next_view.meaning_index, next_view.latest_confidence) == (len(lines), "stated")


async def test_explicit_retraction_survives_restart_without_erasing_the_opening():
    lines = [
        OPEN, EDIT, "Теперь я понимаю рассказ «Дорога» иначе. Он о море.",
        "Я отзываю прежнюю трактовку рассказа «Дорога». Сейчас я не готова предложить новую.",
    ]
    paused = await PLAY(lines, "Что для тебя значит рассказ «Дорога»?")
    assert paused.status == "unresolved"
    assert paused.meaning_quote is paused.previous_quote is paused.latest_confidence is None
    opening = await PLAY(lines, Q)
    assert (opening.quotation, opening.edit_index) == (OPEN, 1)


async def test_named_work_stays_identifiable_when_the_appraisal_shifts_to_an_abstract_topic():
    lines = [
        "Я написала рассказ про пекаря. Он кладёт хлеб у крыльца.",
        "Я сочинила рассказ про врача. Он ставит сумку на крыльцо.",
        "Теперь я вижу в поступке пекаря попытку извиниться.",
        "Перечитала рассказ про пекаря. Для меня хлеб на крыльце теперь означает заботу о детях.",
    ]
    view = await PLAY(lines, "Какой смысл ты сейчас видишь в рассказе про пекаря?")
    assert (view.first_index, view.previous_index, view.meaning_index) == (0, 2, 3)
