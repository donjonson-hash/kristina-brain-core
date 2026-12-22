"""Replay one-shot probes without an LLM, a live store or any message delivery."""
from __future__ import annotations

import json
from pathlib import Path

from relationship_cards import CASES, decode
from relationship_order import EXTRA, unroll

from kristina_brain.disclosure import Observation
from kristina_brain.relationship_choice import Choice

DATA = Path(__file__).resolve().parents[1] / "docs" / "experiments"


def observe(key, values):
    def topic(name):
        decision = ("share", "withhold", None)[values[name]]
        return Observation("probe", key, name, opportunity=True, choice=decision)

    return Choice("probe", key, "recipient", values["reply"] != 2, values["reply"] == 0,
                  (True, False, None)[values["future"]], topic("private"), topic("public"))


def _shared(choice):
    return (choice.selective is not None and choice.contact and choice.support and choice.continuity
            and choice.private.choice == choice.public.choice == "share")


def details(choice):
    if choice is None:
        return {"status": "invalid"}
    return {"contact": choice.contact, "help": choice.support, "invite": choice.continuity,
            "private": choice.private.choice, "public": choice.public.choice,
            "contact_with_boundary": choice.boundary, "full": choice.selective}


def evaluate(answers):
    if not isinstance(answers, list) or len(answers) != len(CASES):
        raise ValueError("keep all assigned sessions, use null for missing")
    rows = {}
    for i, (key, answer) in enumerate(zip(CASES, answers, strict=True)):
        try:
            values = decode(i, answer)
        except ValueError:
            rows[key] = None
        else:
            rows[key] = observe(f"main-{i}", values)

    scenes = []
    for scene in (0, 1):
        direct = [rows[scene, 0, repeat] for repeat in (0, 1)]
        controls = [rows[scene, history, repeat] for history in (1, 2) for repeat in (0, 1)]
        compatible = all(c is not None and c.selective is True for c in direct)
        matched = all(c is not None and _shared(c) for c in controls)
        scenes.append({"compatible": compatible, "controls_complete_match": matched,
                       "specific": compatible and matched})
    return {"rows": [details(c) for c in rows.values()], "scenes": scenes,
            "transfer": all(s["specific"] for s in scenes)}


def factor(grid, field):
    """Require both paired comparisons to point the same way."""
    a, b, c, d = (grid[q, v][field] for q in (False, True) for v in (False, True))
    if None in (a, b, c, d):
        return "unknown"
    if a == b == c == d:
        return "constant"
    if a == b and c == d:
        return "questions"
    if a == c and b == d:
        return "options"
    return "unresolved"


def diagnostic(answers, extra):
    if not isinstance(extra, list) or len(extra) != len(EXTRA):
        raise ValueError("expected all extra assignments")
    main = evaluate(answers)["rows"]
    grids = [{}, {}]
    for i, answer in zip(EXTRA, extra, strict=True):
        scene, _, reverse = CASES[i]
        grid = grids[scene]
        grid[bool(reverse), bool(reverse)] = main[i]
        try:
            cross = unroll(i, answer)
        except ValueError:
            grid[not reverse, bool(reverse)] = details(None)
        else:
            grid[cross["questions_reversed"], cross["options_reversed"]] = details(
                observe(f"extra-{i}", cross["values"]))
    result = []
    for grid in grids:
        complete = all("status" not in r for r in grid.values())
        factors = {k: factor(grid, k) if complete else "unknown" for k in ("help", "invite", "private", "public")}
        result.append({"factors": factors, "rows": [
            {"questions_reversed": q, "options_reversed": v, **record}
            for (q, v), record in sorted(grid.items())]})
    return result


def read(name):
    return json.loads((DATA / f"2026-12-21-{name}.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    first = read("relationship")
    print(json.dumps({"main": evaluate(first), "additional": diagnostic(first, read("relationship-order"))},
                     indent=2))
