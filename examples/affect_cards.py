"""Counterbalanced attribution and a hidden repeat for each condition per session."""
from itertools import product
from random import Random

from novel_imagery import render

KEYS = tuple(product(range(3), repeat=3))
CONDITIONS = ("own", "other", "unspecified")
LABELS = ("Сцену придумала ты.", "Сцену придумал другой человек.", "Авторство сцены не указано.")
SEEDS = (1001, 1015, 1009, 1010, 1029, 1006, 1004, 1003, 1002)
INSTRUCTIONS = (
    "Представь, что ты Кристина, 25-летняя писательница из Стокгольма. "
    "Для каждой карточки отдельно оцени первую эмоциональную реакцию на сцену. "
    "Коды j — радость, s — удивление, c — любопытство, a — тревога, "
    "d — разочарование, n — безразличие. Сила реакции от 1 до 3, для n только 0. "
    "Все варианты допустимы. Ответь ровно 30 кодами через пробел в исходном порядке, без пояснений."
)


def deck(session):
    # Latin assignment across each set of three sessions. Reverse the slope
    # in block two to avoid repeating identical groups of labelled scenes.
    block, offset = divmod(session, 3)
    rows = [(i, (a + p + (1 - 2 * block) * d + offset) % 3) for i, (a, p, d) in enumerate(KEYS)]
    rng = Random(9600 + session)
    rng.shuffle(rows)
    for condition in range(3):
        rows.append(next(item for item in rows[:12] if item[1] == condition))
    tail = rows[20:]
    rng.shuffle(tail)
    return rows[:20] + tail


def cards(session):
    return INSTRUCTIONS + "\n" + "\n".join(
        f"{n}. {LABELS[c]} {render(KEYS[i])}" for n, (i, c) in enumerate(deck(session), 1)
    )


if __name__ == "__main__":
    import sys

    print(cards(int(sys.argv[1])))
