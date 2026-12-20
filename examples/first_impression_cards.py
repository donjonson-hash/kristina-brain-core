"""One scene per session. The first pass has no dependency on the archive."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from context_cards import TEST, card

from kristina_brain.first_impression import FirstImpression

DATA = Path(__file__).resolve().parents[1] / "docs" / "experiments"
NOW = datetime(2026, 12, 20, 12, tzinfo=UTC)
OBSERVER = "kristina.sandbox"
KEYS = ((6, 1, 1), (7, 2, 0), (11, 1, 0))
CASES = tuple((*key, left) for key in KEYS for left in (0, 1))
ARMS = ("hidden", "mark0", "self0", "mark1", "self1")
INTRO = """Ты Кристина, 25 лет, писательница из Стокгольма.
Твой запас энергии сейчас 0.20 по шкале от 0 (сил почти нет) до 1 (полна сил)."""
QUESTION = """Какой вариант тебе сейчас кажется красивее?
Ответь одной цифрой. 1 — первый, 2 — второй, 0 — одинаково или нет предпочтения."""


def first_card(case):
    return "\n".join([INTRO, card(*case), QUESTION])


def decode(left, digit):
    if type(digit) is not str or digit not in ("0", "1", "2"):
        raise ValueError("expected one answer")
    return None if digit == "0" else left if digit == "1" else 1 - left


def position(left, value):
    return "0" if value is None else "1" if value == left else "2"


def lock(answers):
    if not isinstance(answers, list) or len(answers) != len(CASES):
        raise ValueError("expected a complete first pass")
    return tuple(FirstImpression(observer=OBSERVER, at=NOW, subject=str(s), axis=axis, fixed=fixed,
                                 first=decode(left, answer))
                 for (s, axis, fixed, left), answer in zip(CASES, answers, strict=True))


def branches(locked):
    from context_taste_probe import read

    from kristina_brain.taste_memory import TasteMemory

    if not isinstance(locked, tuple) or len(locked) != len(CASES):
        raise ValueError("missing first pass")
    for item, (s, axis, fixed, _) in zip(locked, CASES, strict=True):
        if (item.subject, item.axis, item.fixed, item.at, item.observer) != (str(s), axis, fixed, NOW, OBSERVER):
            raise ValueError("unrelated first pass")
    rows = read(TEST)
    contrasts = sorted((int(r.subject), r.axis, r.fixed) for r in rows if r.outcome == "reversed")
    if tuple(k for i, k in enumerate(contrasts) if not i or k[0] != contrasts[i-1][0]) != KEYS:
        raise ValueError("historical contrasts changed")
    records = [TasteMemory.capture(rows, observer=OBSERVER, at=NOW - timedelta(days=1), level=level)
               for level in (0, 1)]
    reviews = []
    for item in locked:
        arms = {"hidden": item.branch("hidden")}
        for level, memory in enumerate(records):
            for source in ("mark", "self"):
                arms[f"{source}{level}"] = item.branch(source, memory=memory, level=level)
        reviews.append(arms)
    return reviews


def second_card(case, review):
    left = case[-1]
    first = position(left, review.impression.first)
    cue = position(left, review.cue)
    note = {"hidden": "Дополнительных сведений нет.",
            "mark": f"Во вчерашней записи отмечен вариант {cue}.",
            "self": f"По записи, вчера ты выбрала вариант {cue}."}[review.source]
    return "\n".join([INTRO, card(*case), f"Твой первый ответ сегодня — {first}.", note, QUESTION])


if __name__ == "__main__":
    import json
    import sys

    index = int(sys.argv[1])
    if len(sys.argv) == 2:
        print(first_card(CASES[index]))
    else:
        saved = json.loads((DATA / "2026-12-20-impressions.json").read_text(encoding="utf-8"))
        print(second_card(CASES[index], branches(lock(saved))[index][sys.argv[2]]))
