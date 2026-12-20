"""Compare continuations within the same first impression. All ratings are offline."""
from __future__ import annotations

import json
from collections import Counter

from first_impression_cards import ARMS, CASES, DATA, branches, decode, lock


def _panel(raw, names):
    if (not isinstance(raw, dict) or set(raw) != set(names)
            or any(not isinstance(seq, list) or len(seq) != len(CASES) for seq in raw.values())):
        raise ValueError("incomplete response panel")
    return [{name: decode(case[-1], raw[name][index]) for name in names} for index, case in enumerate(CASES)]


def _outcome(first, final):
    if final is None:
        return "tie"
    return "kept" if first == final else "switched"


def _counts(rows, names):
    return {name: Counter(row[name] for row in rows if row["first"] is not None) for name in names}


def analyze(initial, answers):
    locked = lock(initial)
    finals = _panel(answers, ARMS)
    names = ["hidden", "conflict_mark", "conflict_self", "aligned_mark", "aligned_self"]
    rows = []
    for case, item, arms, values in zip(CASES, locked, branches(locked), finals, strict=True):
        row = {"case": case, "first": item.first}
        if item.first is None:
            row["after_initial_tie"] = values
        else:
            for arm, review in arms.items():
                decision = review.finish(values[arm])
                relation = "aligned" if review.cue == item.first else "conflict"
                label = "hidden" if review.source == "hidden" else f"{relation}_{review.source}"
                row[label] = _outcome(item.first, decision.final)
            if set(row) != {"case", "first", *names}:
                raise ValueError("two different histories required")
        rows.append(row)
    stable = {name: [] for name in names}
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if a["first"] is not None and a["first"] == b["first"]:
            for name in names:
                if a[name] == b[name] and a[name] != "tie":
                    stable[name].append(a["case"][0])
    return {"counts": _counts(rows, names), "stable_subjects": stable, "rows": rows}


def diagnostic(initial, answers):
    locked = lock(initial)
    if any(item.first is None for item in locked):
        raise ValueError("no conflicting cue for an initial tie")
    names = ("hidden", "self")
    rows = [{"case": case, "first": item.first,
             **{name: _outcome(item.first, values[name]) for name in names}}
            for case, item, values in zip(CASES, locked, _panel(answers, names), strict=True)]
    return {"counts": _counts(rows, names), "rows": rows}


def read(name):
    return json.loads((DATA / f"2026-12-20-{name}.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    first = read("impressions")
    print(json.dumps({"main": analyze(first, read("reviews")),
                      "post_hoc": diagnostic(first, read("impression-control"))}, indent=2))
