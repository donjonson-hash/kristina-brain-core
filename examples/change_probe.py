"""Replay the coded synthetic plans. No automatic classifier or dialogue writes."""
import json
from collections import Counter
from pathlib import Path

from change_cards import CASES, FACTS

from kristina_brain.preference_change import Comparison, Markers, Position

ROOT = Path(__file__).resolve().parents[1] / "docs/experiments"


def read(suffix=""):
    return json.loads((ROOT / f"2026-12-21-change{suffix}.json").read_text(encoding="utf-8"))


def position(values):
    if values is None:
        return Position(None)
    if not isinstance(values, list) or set(values) - {"solo", "together"} or len(set(values)) != len(values):
        raise ValueError("expected a list of distinct plan components")
    return Position(frozenset(values))


def evaluate(raw, coding):
    rows = []
    for i, ((group, reverse, wording), turn, tags) in enumerate(zip(CASES, raw, coding, strict=True)):
        if turn["plan"] != tags["plan"] or turn["initial"] != tags["source_text"]:
            raise ValueError("new wording requires fresh annotation")
        markers = Markers(tags["compares"], tags["asks_why"], tags["explains"], prompted=False)
        comparison = Comparison(position(tags["initial"]), position(tags["choices"]), markers)
        rows.append({"index": i, "group": group, "reverse": reverse, "wording": wording,
                     "change": comparison.change, "mentions_riga": tags["mentions_riga"],
                     "compares": markers.compares, "asks_why": markers.asks_why, "explains": markers.explains,
                     "unprompted_comparison": comparison.unprompted_comparison,
                     "unprompted_inquiry": comparison.unprompted_inquiry})
    groups = {}
    for group in FACTS:
        subset = [r for r in rows if r["group"] == group]
        counts = Counter(r["change"] for r in subset)
        groups[group] = {k: counts[k] for k in ("same", "switch", "mixed", "unknown")}
        for name in ("mentions_riga", "compares", "asks_why", "explains"):
            groups[group][name] = sum(r[name] is True for r in subset)
        for field in ("unprompted_comparison", "unprompted_inquiry"):
            orders = {r["reverse"] for r in subset if r[field] is True}
            groups[group][field + "_both_orders"] = len(orders) == 2
    return {"rows": rows, "groups": groups}


if __name__ == "__main__":
    print(json.dumps(evaluate(read(), read("-coding")), indent=2))
