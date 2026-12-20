"""Offline, paired analysis of the frozen response strings. No model or database required."""
from __future__ import annotations

import json
from collections import Counter

from context_taste_probe import DATA
from memory_cards import AT, CONDITIONS, OBSERVER, layout, snapshot

from kristina_brain.taste_memory import TasteMemory

LABELS = ("same", "opposite", "tie", "unstable")
NAMES = tuple(f"{stage}_{source}" for stage, source in CONDITIONS)


def decode(series):
    if not isinstance(series, list) or len(series) != 2:
        raise ValueError("expected two responses")
    votes = {}
    for repeat, reply in enumerate(series):
        groups = reply.split() if isinstance(reply, str) else []
        if len(groups) != 12 or any(len(g) != 6 or set(g) - set("012") for g in groups):
            raise ValueError("malformed answer")
        for (s, axis, fixed, left), digit in zip(layout(repeat), "".join(groups), strict=True):
            value = None if digit == "0" else left if digit == "1" else 1 - left
            votes.setdefault((s, axis, fixed), []).append(value)
    return votes


def outcome(old, votes):
    first, second = votes
    if first != second:
        return "unstable"
    if first is None:
        return "tie"
    if old is None:
        return "decisive"
    return "same" if first == old else "opposite"


def analyze(answers):
    if set(answers) != set(NAMES):
        raise ValueError("incomplete or unexpected conditions")
    memory = TasteMemory.restore(snapshot())
    pools = {name: decode(answers[name]) for name in NAMES}
    rows = []
    for s, axis, fixed, _ in sorted(layout(0)):
        old = memory.recall(observer=OBSERVER, at=AT, level=0, subject=str(s), axis=axis, fixed=fixed)
        results = {name: outcome(old, pool[s, axis, fixed]) for name, pool in pools.items()}
        rows.append({"key": [s, axis, fixed], "old": old, **results})
    known = [row for row in rows if row["old"] is not None]
    unknown = [row for row in rows if row["old"] is None]

    def table(subset):
        return {name: Counter(row[name] for row in subset) for name in NAMES}

    def cross(before, after):
        pairs = Counter((row[before], row[after]) for row in known)
        return {a: {b: pairs[a, b] for b in LABELS} for a in LABELS}

    return {
        "known": table(known), "without_record": table(unknown),
        "day_hidden_to_self": cross("day_hidden", "day_self"),
        "day_mark_to_self": cross("day_mark", "day_self"),
        "self_opposite_both_wordings": [r["key"] for r in known if r["day_self"] == r["word_self"] == "opposite"],
        "rows": rows,
    }


if __name__ == "__main__":
    raw = (DATA / "2026-12-20-taste-memory-answers.json").read_text(encoding="utf-8")
    print(json.dumps(analyze(json.loads(raw)), indent=2))
