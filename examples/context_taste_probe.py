"""Recover the paired panel from four independent, position-balanced response strings."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path

from context_cards import TEST, TRAIN, layout

from kristina_brain.context_taste import Comparison, nominate, summarize

DATA = Path(__file__).resolve().parents[1] / "docs" / "experiments"


def decode(subjects, answers):
    if len(answers) != 2 or any(len(series) != 2 for series in answers):
        raise ValueError("two energy levels and two repetitions required")
    votes = {}
    for level, repeat in product(range(2), repeat=2):
        groups = answers[level][repeat].split()
        if len(groups) != 12 or any(len(g) != 6 or set(g)-set("012") for g in groups):
            raise ValueError("invalid response format")
        for (s, a, fixed, left), code in zip(layout(subjects, repeat), "".join(groups), strict=True):
            value = None if code == "0" else left if code == "1" else 1-left
            votes.setdefault((str(s), a, fixed), []).append(value)
    return tuple(Comparison(*slot, tuple(values)) for slot, values in sorted(votes.items()))


def read(subjects):
    name = {TRAIN: "train", TEST: "test"}[subjects]
    return decode(subjects, json.loads((DATA / f"2026-12-20-context-{name}.json").read_text(encoding="utf-8")))


def describe(rows):
    return {
        "panel": asdict(summarize(rows)),
        "outcomes": Counter(r.outcome for r in rows),
        "disagreements": [sum(r.votes[i] != r.votes[i+1] for r in rows) for i in (0, 2)],
        "outcomes_by_axis": [Counter(r.outcome for r in rows if r.axis == a) for a in range(3)],
    }


def decision():
    rows = read(TRAIN)
    return {**describe(rows), "nomination": nominate(summarize(rows))}


if __name__ == "__main__":
    print(json.dumps(decision(), indent=2))
