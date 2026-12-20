"""Revisit the held-out scenes of the energy study from one immutable snapshot."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from random import Random

from context_cards import TEST, card
from context_taste_probe import read

from kristina_brain.taste_memory import TasteMemory

AT = datetime(2026, 12, 19, 12, tzinfo=UTC)
OBSERVER = "kristina.sandbox"
CONDITIONS = (("now", "hidden"), ("now", "self"),
              ("day", "hidden"), ("day", "self"), ("day", "mark"),
              ("word", "hidden"), ("word", "self"), ("word", "mark"))
PLACES = {
    6: "Передо мной купол обсерватории.",
    7: "Я вижу клавиши пианино.",
    8: "Передо мной валуны у водопада.",
    9: "Я смотрю на карту в вестибюле метро.",
    10: "С балкона я вижу крышу трамвая.",
    11: "Я смотрю на занавеску в мансарде.",
}
ALTERNATIVES = (
    ("У света голубоватый оттенок.", "У света золотистый оттенок."),
    ("Свет падает на небольшую часть поверхности.", "Свет падает почти на всю поверхность."),
    ("Яркость остаётся неизменной.", "Яркость понемногу меняется."),
)
INTRO = """Ты Кристина, 25 лет, писательница из Стокгольма.
Твой запас энергии сейчас 0.20 по шкале от 0 (сил почти нет) до 1 (полна сил).
Ты уже видела эти сцены. С того просмотра прошло {elapsed}.
{note} Прочерк означает отсутствие сведений.
В каждой строке представь два варианта одной сцены. Какой тебе сейчас кажется красивее?
1 — первый, 2 — второй, 0 — одинаково или нет предпочтения.
Оцени каждую пару отдельно. Допустимы любые ответы и повторы.
Верни 12 строк по 6 цифр, по одной строке на каждую группу, без пояснений."""
NOTES = {"hidden": "В скобках нет сведений о прошлом выборе.",
         "self": "В скобках указан номер варианта, который ты выбрала тогда.",
         "mark": "В скобках указан номер варианта, отмеченного в списке."}


def snapshot():
    return TasteMemory.capture(read(TEST), observer=OBSERVER, at=AT, level=0).checkpoint()


def layout(repeat):
    rng = Random(10869)
    keys = sorted((int(r.subject), r.axis, r.fixed) for r in read(TEST))
    rng.shuffle(keys)
    rows = [(*key, rng.randrange(2)) for key in keys]
    return [(s, a, f, 1-left) for s, a, f, left in reversed(rows)] if repeat else rows


def alternative(subject, axis, fixed, left):
    bits = iter(divmod(fixed, 2))
    common = " ".join(values[next(bits)] for i, values in enumerate(ALTERNATIVES) if i != axis)
    pair = ALTERNATIVES[axis]
    return f"{PLACES[subject]} {common} 1) {pair[left]} 2) {pair[1-left]}"


def cards(stage, source, repeat, checkpoint):
    if (stage, source) not in CONDITIONS or repeat not in (0, 1):
        raise ValueError("unknown condition")
    memory = TasteMemory.restore(checkpoint)
    at = AT + timedelta(days=int(stage != "now"))
    render = alternative if stage == "word" else card
    elapsed = "0 минут" if stage == "now" else "24 часа"
    blocks = [INTRO.format(elapsed=elapsed, note=NOTES[source])]
    for i, (s, axis, fixed, left) in enumerate(layout(repeat)):
        if i % 6 == 0:
            blocks.append(f"Группа {i//6+1}")
        old = None if source == "hidden" else memory.recall(
            observer=OBSERVER, at=at, level=0, subject=str(s), axis=axis, fixed=fixed)
        cue = "—" if old is None else "1" if old == left else "2"
        blocks.append(f"({cue}) {render(s, axis, fixed, left)}")
    return "\n".join(blocks)


if __name__ == "__main__":
    import sys

    print(cards(sys.argv[1], sys.argv[2], int(sys.argv[3]), snapshot()))
