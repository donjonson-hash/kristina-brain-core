"""Secondary diagnostic only. Omit the first answer from both follow-up prompts."""
from first_impression_cards import CASES, DATA, branches, lock, second_card


def control_cards(initial):
    controls = []
    for case, choices in zip(CASES, branches(lock(initial)), strict=True):
        first = choices["hidden"].impression.first
        if first is None:
            raise ValueError("diagnostic requires definite initial choices")
        conflict, = (r for r in choices.values() if r.source == "self" and r.cue != first)
        arms = {"hidden": choices["hidden"], "self": conflict}
        pair = {}
        for name, review in arms.items():
            lines = second_card(case, review).splitlines()
            if not lines[3].startswith("Твой первый ответ сегодня"):
                raise ValueError("unexpected template")
            pair[name] = "\n".join(lines[:3] + lines[4:])
        controls.append(pair)
    return controls


if __name__ == "__main__":
    import json
    import sys

    initial = json.loads((DATA / "2026-12-20-impressions.json").read_text(encoding="utf-8"))
    print(control_cards(initial)[int(sys.argv[1])][sys.argv[2]])
