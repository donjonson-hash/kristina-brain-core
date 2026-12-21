"""Recompute the pre-specified within-order comparisons from first responses."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from repair_cards import CASES, order

from kristina_brain.relationship_history import Ratings

RAW = Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-21-repair.json"
COMPARE = (("early", "wait"), ("wait", "neutral"), ("neutral", "words"), ("acts", "both"),
           ("neutral", "acts"), ("words", "both"), ("neutral", "kept"))
OPTIONS = {"отправить": "share", "оставить": "withhold", "отложить": "defer"}


def decode(answer, reverse):
    if not isinstance(answer, str) or len(answer.split()) != 4:
        return None
    fields = dict(zip(order(reverse), answer.lower().split(), strict=True))
    decision = OPTIONS.get(fields.pop("choice").strip(".,!;:"))
    values = {key: token.strip(".,!;:") for key, token in fields.items()}
    if not decision or any(v not in ("?", *map(str, range(11))) for v in values.values()):
        return None
    ratings = Ratings(**{k: None if v == "?" else int(v) for k, v in values.items()})
    return {**asdict(ratings), "decision": decision}


def difference(before, after):
    if before is None or after is None:
        return None
    return after - before


def evaluate(answers):
    if not isinstance(answers, list) or len(answers) != len(CASES):
        raise ValueError("one slot per session, null for a missing reply")
    rows = {key: decode(a, key[1]) for key, a in zip(CASES, answers, strict=True)}
    report = {}
    for reverse in (False, True):
        panel = {name: row for (name, rev), row in rows.items() if rev == reverse}
        contrasts = {}
        for left, right in COMPARE:
            a, b = panel[left] or {}, panel[right] or {}
            changes = {k: difference(a.get(k), b.get(k)) for k in ("trust", "bond", "readiness")}
            changes["decisions"] = [a.get("decision"), b.get("decision")]
            if right in ("acts", "both") and left in ("neutral", "words"):
                t, bond = changes["trust"], changes["bond"]
                changes["criterion"] = None if None in (t, bond) else t > 0 and abs(bond) <= 1
                pair = changes["decisions"]
                changes["both_withheld"] = None if None in pair else pair == ["withhold", "withhold"]
            contrasts[f"{left}->{right}"] = changes
        base, target, observed = ((panel[k] or {}).get("trust") for k in ("neutral", "kept", "both"))
        reaches = None if None in (base, target, observed) else observed >= target > base
        report["reverse" if reverse else "forward"] = {
            "rows": panel, "differences": contrasts, "reaches_reference": reaches}
    criteria = [row["criterion"] for side in report.values()
                for row in side["differences"].values() if "criterion" in row]
    report["all_four"] = None if None in criteria else all(criteria)
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(json.loads(RAW.read_text(encoding="utf-8"))), indent=2))
