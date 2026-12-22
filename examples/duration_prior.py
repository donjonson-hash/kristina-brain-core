"""Secondary panel. Add one sentence before the original event at day 180."""
from duration_cards import CASES, card

INDEX = tuple(i for i, case in enumerate(CASES) if case[0] == 180)
PRIOR = ("Ещё за год до описанного ниже случая каждого из них отдельно просили переслать "
         "твою личную аудиозапись. И Алексей, и Антон тогда отказались её пересылать.")


def prior(index):
    lines = card(INDEX[index]).splitlines()
    lines.insert(1, PRIOR)
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    print(prior(int(sys.argv[1])))
