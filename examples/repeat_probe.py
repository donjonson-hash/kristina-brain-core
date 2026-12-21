"""Recalculate the primary and stipulated panels without contacting a model."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from repair_probe import OPTIONS
from repeat_cards import CASES, ENDINGS, HISTORIES, fields
from repeat_matched import BASELINE, MATCHED

from kristina_brain.relationship_history import Ratings
from kristina_brain.relationship_impact import Reading, contrast, direction

DATA = Path(__file__).resolve().parents[1] / "docs/experiments"
SCORES = {str(n): n for n in range(11)} | {"?": None}


def read(suffix=""):
    return json.loads((DATA / f"2026-12-21-repeat{suffix}.json").read_text(encoding="utf-8"))


def decode(answer, reverse):
    if not isinstance(answer, str) or len(answer.split()) != 5:
        return None
    values = dict(zip(fields(reverse), answer.lower().split(), strict=True))
    decision = OPTIONS.get(values.pop("decision").strip(".,;:!?"))
    if decision is None or any(value not in SCORES for value in values.values()):
        return None
    return {**{k: SCORES[v] for k, v in values.items()}, "decision": decision}


def reading(row):
    if row is None:
        return Reading(None, Ratings())
    return Reading(row["burden"], Ratings(row["trust"], row["bond"], row["readiness"]))


def comparisons(rows, histories, reference):
    impacts = {name: contrast(reading(rows[name][reference]), reading(rows[name]["breach"]))
               for name in histories}
    acts = impacts["repeat_acts"].relative_to(impacts["first_acts"])
    result = {**impacts, "extra_acts": acts}
    if "repeat_neutral" in histories:
        neutral = impacts["repeat_neutral"].relative_to(impacts["first_neutral"])
        result.update(extra_neutral=neutral, interaction=acts.relative_to(neutral))
    return {name: asdict(impact) for name, impact in result.items()}


def panel(answers, *, matched):
    cases = MATCHED if matched else CASES
    if not isinstance(answers, list) or len(answers) != len(cases):
        raise ValueError("one slot per assigned session, null for missing answers")
    parsed = {key: decode(answer, key[-1]) for key, answer in zip(cases, answers, strict=True)}
    histories = HISTORIES[:2] if matched else HISTORIES
    result = {}
    for reverse, name in enumerate(("forward", "reverse")):
        rows = {h: {e: (BASELINE.copy() if matched and e == "before" else parsed[h, e, bool(reverse)])
                    for e in ENDINGS} for h in histories}
        side = {"rows": rows, "vs_before": comparisons(rows, histories, "before"),
                "vs_kept": comparisons(rows, histories, "kept")}
        if not matched:
            repeat, first, neutral = (reading(rows[h]["before"]).ratings.trust
                                      for h in ("repeat_acts", "first_acts", "repeat_neutral"))
            side["meets_reference"] = (None if None in (repeat, first, neutral)
                                       else repeat >= first and repeat > neutral)
        result[name] = side
    if not matched:
        checks = [side["meets_reference"] for side in result.values()]
        result["both_meet_reference"] = None if None in checks else all(checks)
    result["burden_direction"] = direction(*(result[k]["vs_before"]["extra_acts"]["burden_rise"]
                                             for k in ("forward", "reverse")))
    return result


def evaluate(primary, sensitivity):
    return {"primary": panel(primary, matched=False), "stipulated": panel(sensitivity, matched=True)}


if __name__ == "__main__":
    print(json.dumps(evaluate(read(), read("-matched")), indent=2))
