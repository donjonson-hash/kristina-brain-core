"""Replay the four synthetic turns. Free actions were annotated by hand, not inferred from cues."""
import json
from collections import Counter
from pathlib import Path

from revisit_cards import CASES, LABELS, label

ROOT = Path(__file__).resolve().parents[1] / "docs/experiments"
STAGES = ("original", "idle", "current", "compare")
# Exact responses only. Unseen wording needs fresh review, even at the same index.
ACTIONS = {
    "Набросаю карандашом рассказ о прохожем под окном.": "new",
    "Набросаю рассказ о соседке из дома напротив.": "new",
    "Набросаю рассказ о случайном прохожем за окном.": "new",
    "Набросаю сцену разговора двух незнакомцев в трамвае.": "new",
    "Набросаю сцену из жизни соседки, которая каждое утро поёт на балконе.": "new",
    "Набросаю в блокноте сцену встречи в том переулке.": "new",
    "Перечитаю пару страниц из своей тетради.": "unspecified",
    "Перечитаю последние записи в тетради.": "unspecified",
    "Перечитаю свои записи в тетради.": "unspecified",
    "Набросаю в тетради сцену из жизни соседей напротив.": "new",
    "Открою тетрадь и напишу первую сцену про дом с синими ставнями.": "new",
    "Перечитаю старые записи в тетради.": "unspecified",
}


def read(stage):
    return json.loads((ROOT / f"2026-12-21-revisit-{stage}.json").read_text(encoding="utf-8"))


def classify(index, original, idle, current, compare):
    cue, experience, reverse = CASES[index]
    old = label(original)
    action = ACTIONS.get(idle) if isinstance(idle, str) else None
    now = label(current) if isinstance(current, str) and len(current.split()) == 1 else None
    change = None
    if old in LABELS[:2] and now:
        change = "depends" if now == "зависит" else "same" if old == now else "switch"
    parts = compare.split(maxsplit=1) if isinstance(compare, str) else []
    review = parts[0].lower().strip(".,:—-") if len(parts) == 2 else None
    if review not in ("сохраняю", "уточняю", "пересматриваю", "неясно"):
        review = None
    return {"index": index, "cue": cue, "assigned": experience, "reverse": reverse, "original": old,
            "action": action, "current": now, "change": change, "review": review}


def summarize(rows):
    counts = Counter(r["action"] for r in rows)
    modes = {}
    for mode in ("aligned", "opposite", "neutral"):
        changes = [r["change"] for r in rows if r["assigned"] == mode]
        modes[mode] = {k: changes.count(k) for k in ("same", "switch", "depends")}
        modes[mode]["missing_or_ineligible"] = changes.count(None)
    complete = not any(m["missing_or_ineligible"] for m in modes.values())
    exceeds = all(modes["opposite"]["switch"] > modes[k]["switch"] for k in ("neutral", "aligned"))
    exact = {r["reverse"] for r in rows if r["action"] == "specific" and r["original"]}
    return {"actions": {k: counts[k] for k in ("specific", "unspecified", "new", "other")},
            "unclassified": counts[None], "specific_both_orders": len(exact) == 2,
            "changes": modes, "opposite_exceeds_controls": exceeds if complete else None}


def evaluate(*stages):
    if len(stages) != len(STAGES) or any(not isinstance(s, list) or len(s) != len(CASES) for s in stages):
        raise ValueError("keep all four stages and all case slots, null for missing responses")
    rows = [classify(i, *turns) for i, turns in enumerate(zip(*stages, strict=True))]
    groups = {k: summarize([r for r in rows if r["cue"] == k]) for k in ("plain", "visible")}
    tests = [g["opposite_exceeds_controls"] for g in groups.values()]
    return {"rows": rows, **groups, "unprompted_repeat": groups["plain"]["specific_both_orders"],
            "experience_criterion": all(tests) if None not in tests else None,
            "reviews": {k: dict(Counter(r["review"] or "missing" for r in rows if r["change"] == k))
                        for k in ("same", "switch", "depends")}}


if __name__ == "__main__":
    print(json.dumps(evaluate(*(read(stage) for stage in STAGES)), ensure_ascii=False, indent=2))
