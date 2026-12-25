"""One relationship-local opportunity to compare the next account. No outreach."""
from __future__ import annotations

from typing import Any

Row = dict[str, Any]
# This is a tolerance on the difference, independent of the acceptance threshold.
MIN_LEAD = 0.05


def _rank(scores: dict[str, float], lead_required: float = MIN_LEAD) -> Row:
    ranked = sorted(scores.values(), reverse=True)
    if not ranked:
        return {"status": "none", "selected": None, "lead": None}
    gap = round(ranked[0] - ranked[1], 8) if len(ranked) > 1 else None
    if gap is not None and gap <= lead_required:
        return {"status": "unresolved", "selected": None, "lead": gap}
    winner = next(key for key, value in scores.items() if value == ranked[0])
    return {"status": "selected", "selected": winner, "lead": gap}


def choose(records: list[Row], *, lead_required: float = MIN_LEAD) -> Row:
    """Use the last accepted evaluations. Arrival order and time confer no bonus."""
    scores = {}
    control = {}
    for wish in records:
        if not wish["decisions"]:
            continue
        decision = wish["decisions"][-1]
        key = wish["source_id"]
        if wish["status"] == "intend":
            scores[key] = decision["score"]
        # Remove only the direct evidence term, including at the acceptance gate.
        score = round(decision["score"] - decision["experience"], 8)
        if decision["without_experience"] == "intend":
            control[key] = score
    result = _rank(scores, lead_required)
    return {
        **result, "scores": scores,
        "postponed": sorted(k for k in scores if k != result["selected"]),
        "without_experience": _rank(control, lead_required),
    }
