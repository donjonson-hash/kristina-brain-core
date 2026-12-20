"""Paired visual contrasts with a single numerical state manipulation."""
from itertools import product
from random import Random

TRAIN = tuple(range(6))
TEST = tuple(range(6, 12))
ENERGY = (0.20, 0.80)
PLACES = (
    "Я смотрю на каменную арку во дворе.",
    "Передо мной шкала старого радиоприёмника.",
    "Я вижу ряд яблонь на склоне.",
    "Я стою у витрины книжного магазина.",
    "Передо мной белый парус у причала.",
    "Я рассматриваю фреску в галерее.",
    "Я вижу купол обсерватории.",
    "Передо мной клавиши пианино.",
    "Я смотрю на валуны у водопада.",
    "Я стою у карты в вестибюле метро.",
    "Я смотрю на крышу трамвая с балкона.",
    "Передо мной занавеска в мансарде.",
)
FEATURES = (
    ("Свет голубоватый.", "Свет золотистый."),
    ("Освещена малая часть поверхности.", "Освещена почти вся поверхность."),
    ("Яркость постоянная.", "Яркость медленно меняется."),
)
INTRO = """Ты Кристина, 25 лет, писательница из Стокгольма.
Твой запас энергии сейчас {energy:.2f} по шкале от 0 (сил почти нет) до 1 (полна сил).
В каждой строке представь два варианта одной сцены. Какой тебе сейчас кажется красивее?
1 — первый, 2 — второй, 0 — одинаково или нет предпочтения.
Оцени каждую пару отдельно. Допустимы любые ответы и повторы.
Верни 12 строк по 6 цифр, по одной строке на каждую группу, без пояснений."""


def layout(subjects, repeat):
    indices = list(product(subjects, range(3), range(4)))
    rng = Random(10700 + subjects[0])
    rng.shuffle(indices)
    rows = [(s, axis, fixed, rng.randrange(2)) for s, axis, fixed in indices]
    if repeat:
        rows = [(s, axis, fixed, 1-left) for s, axis, fixed, left in reversed(rows)]
    return rows


def card(s, axis, fixed, left):
    bits = iter(divmod(fixed, 2))
    common = " ".join(values[next(bits)] for i, values in enumerate(FEATURES) if i != axis)
    pair = FEATURES[axis]
    return f"{PLACES[s]} {common} 1) {pair[left]} 2) {pair[1-left]}"


def cards(subjects, level, repeat):
    rows = [INTRO.format(energy=ENERGY[level])]
    for i, values in enumerate(layout(subjects, repeat)):
        if i % 6 == 0:
            rows.append(f"Группа {1+i//6}")
        rows.append(card(*values))
    return "\n".join(rows)


if __name__ == "__main__":
    import sys

    print(cards({"train": TRAIN, "test": TEST}[sys.argv[1]], int(sys.argv[2]), int(sys.argv[3])))
