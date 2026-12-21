"""Separate sensitivity analysis with stipulated, identical pre-event scores."""
from itertools import product

from repeat_cards import CASES, card

BASELINE = {"burden": 1, "trust": 9, "bond": 9, "readiness": 8}
MATCHED = tuple(product(("first_acts", "repeat_acts"), ("breach", "kept"), (False, True)))


def matched(index):
    lines = card(CASES.index(MATCHED[index])).splitlines()
    lines.insert(5, "В ожидании ответа ты записала свои оценки из 10. Тяжесть ситуации — 1, "
                 "вероятность сохранения новой записи в тайне — 9, ценность связи — 9, "
                 "желание поделиться — 8. После этого пришло известие.")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    print(matched(int(sys.argv[1])))
