"""Offline, paired analysis of the frozen response strings. No model or database required."""
from __future__ import annotations

import json
from collections import Counter
from datetime import timedelta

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


def analyze(answers):
    if set(answers) != set(NAMES):
        raise ValueError("incomplete or unexpected conditions")
    memory = TasteMemory.restore(snapshot())
    pools = {name: decode(answers[name]) for name in NAMES}
    rows = []
    for s, axis, fixed, _ in sorted(layout(0)):
        results = {}
        for name, pool in pools.items():
            at = AT if name.startswith("now_") else AT + timedelta(days=1)
            results[name] = memory.compare(tuple(pool[s, axis, fixed]), observer=OBSERVER, at=at,
                                           level=0, subject=str(s), axis=axis, fixed=fixed)
        if len({result.previous for result in results.values()}) != 1:
            raise ValueError("reference changed between conditions")
        rows.append({"key": [s, axis, fixed], "old": results["now_hidden"].previous,
                     **{name: result.outcome for name, result in results.items()}})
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
