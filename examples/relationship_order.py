"""Cross the two layout factors after the initial panel. Keep all wording fixed."""
from relationship_cards import CASES, FIELDS, card, layout

EXTRA = (0, 1, 6, 7)


def crossed(index):
    if index not in EXTRA:
        raise ValueError("not a diagnostic condition")
    lines = card(index).splitlines()
    blocks = [lines[i:i+4] for i in range(6, len(lines), 4)]
    return "\n".join(lines[:6] + [line for block in reversed(blocks) for line in block])


def unroll(index, answer):
    if index not in EXTRA or type(answer) is not str or len(answer) != len(FIELDS) or set(answer) - set("123"):
        raise ValueError("invalid diagnostic")
    result = {key: order[int(d)-1] for (key, _, _, order), d in zip(reversed(list(layout(index))), answer, strict=True)}
    return {"scene": CASES[index][0], "questions_reversed": not bool(CASES[index][-1]),
            "options_reversed": bool(CASES[index][-1]), "values": result}


if __name__ == "__main__":
    import sys

    print(crossed(int(sys.argv[1])))
