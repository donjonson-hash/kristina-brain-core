"""Identity across grammatical cases, competing titles, and renames after restart."""

from pathlib import Path
from runpy import run_path

import pytest

replay = run_path(str(Path(__file__).parents[1] / "examples" / "authoring.py"))["replay"]


async def test_two_similar_works_keep_their_own_views_and_hedges():
    events = [
        "Я написала пьесу «Два этажа». Лифтёр даёт мальчику бечёвку.",
        "Я написала пьесу «Два этажа выше». Лифтёр даёт мальчику бечёвку.",
        "Для меня бечёвка в «Двух этажах» означает начало дружбы.",
        "Теперь мне кажется, что в «Двух этажах» бечёвка для меня про страх.",
        "Для меня бечёвка в «Двух этажах выше» означает доверие.",
    ]
    result = await replay(events, "Какой смысл ты видишь в «Двух этажах»?")
    assert result.bases == (None, None, 0, 0, 1)
    assert (result.quotation, result.previous_quote, result.meaning_quote) == (events[0], events[2], events[3])
    assert (result.previous_confidence, result.latest_confidence) == ("stated", "tentative")


@pytest.mark.parametrize("names", [("Два окна", "Двух окон"), ("Двух окон", "Два окна")])
async def test_collision_vetoes_both_write_and_read_but_exact_title_wins(names):
    events = [f"Я написала рассказ «{name}». На стекле узор." for name in names]
    events += [
        "Для меня узор в «Двух окнах» означает тоску.",
        "Для меня узор в «Два окна» означает надежду.",
    ]
    ambiguous = await replay(events, "Что для тебя значит узор в «Двух окнах»?")
    assert ambiguous.bases[2] is None and not ambiguous.indexed[2]
    assert ambiguous.status == "ambiguous" and ambiguous.quotation is None
    exact = await replay(events, "Что для тебя значит рассказ «Два окна»?")
    assert exact.first_index == names.index("Два окна") and exact.meaning_index == 3


async def test_inflected_alias_does_not_open_a_second_draft_or_claim_an_occupied_title():
    draft = "Я написала сказку «Дорога». На снегу варежка."
    rename = "Я переименовала «Дорогу» в «Тёплый лёд»."
    account = "В первом варианте сказки «Тёплого льда» было две варежки."
    edit = "Я переписала «Тёплый лёд». Теперь варежек три."
    question = "Что было в первой версии «Тёплого льда»?"
    result = await replay([draft, rename, account, edit], question)
    assert result.kinds[2] == "recall"
    assert result.quotation == draft and result.edit_index == 3
    rival = "Написала сказку «Тёплый лёд». На снегу валенки."
    conflict = await replay([draft, rival, rename.replace("Тёплый лёд", "Тёплым льдом"), edit], question)
    assert conflict.bases[2:] == (None, None) and conflict.quotation is None


async def test_high_fanout_never_chooses_a_partial_variant():
    title = "День, сон, огонь и лёд"
    draft = f"Я написала рассказ «{title}». В финале тишина."
    edit = f"Я переписала рассказ «{title}». В финале музыка."
    q = "Что было в первой версии «Дня, сна, огня и льда»?"
    assert (await replay([draft, edit], q)).quotation is None
    assert (await replay([draft, edit], f"Что было в первой версии «{title}»?")).quotation == draft


async def test_inflection_preserves_the_distinction_between_a_word_and_its_diminutive():
    events = [
        "Я написала рассказ «Один цветок». На подоконнике жёлтый лист.",
        "Я написала рассказ «Один цветочек». На подоконнике жёлтый лист.",
        "Для меня лист из «Одного цветка» означает осень.",
        "Для меня лист из «Одного цветочка» означает весну.",
    ]
    result = await replay(events, "Что для тебя значит лист в «Одном цветке»?")
    assert result.bases == (None, None, 0, 1)
    assert (result.quotation, result.meaning_quote) == (events[0], events[2])
