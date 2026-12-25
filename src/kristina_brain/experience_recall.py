"""Read experience from a single relationship snapshot without updating beliefs."""
from __future__ import annotations

from collections.abc import Iterator

from .expectations import needs_evidence_review
from .scene import Row


def experience_candidates(
    state: Row, *, automatic: bool, include_counterexamples: bool = True,
) -> Iterator[Row]:
    """Yield pending forecasts, recent evidence (newest first), then the active goal.

    With counterexamples enabled, keep the most recent observed instance of each
    outcome per key. Opposite outcomes concern occurrence, not emotional valence.
    Counts alone cannot reconstruct an event evicted from the bounded history.
    """
    review = needs_evidence_review(state)
    if review and automatic:
        return
    marker = {"review_required": True} if review else {}
    for item in state.get("pending", []):
        yield {
            **marker, "zone": "expectation", "source": "prediction", "event_id": item["source_event_id"],
            "revision": item["source_revision"], "cues": [item["key"]],
            "expectation_id": item["expectation_id"], "prediction": item["prediction"],
            **({"source_origin": dict(item["source_origin"])} if "source_origin" in item else {}),
        }

    emitted: set[tuple[str, str]] = set()
    for result in reversed(state.get("history", [])):
        key, outcome = result["key"], result["outcome"]
        if outcome not in ("occurred", "did_not_occur"):
            continue
        group = (key, outcome if include_counterexamples else "")
        if group in emitted:
            continue
        emitted.add(group)
        yield {
            **marker, "zone": "outcome", "source": "outcome", "event_id": result["outcome_event_id"],
            "revision": result.get("outcome_revision", result["source_revision"]),
            "cues": [key], "outcome": outcome,
            **({"outcome_origin": dict(result["outcome_origin"])} if "outcome_origin" in result else {}),
            "source_event_id": result["source_event_id"], "belief": dict(state["beliefs"][key]),
        }
    if review:
        return
    goals = state.get("goals", {})
    active = goals.get("active")
    if active:
        last = goals["history"][-1]
        # Return motivation and evidence, never a previously issued command.
        yield {
            "zone": "goal", "source": "initiative", "event_id": last["event_id"], "revision": last["revision"],
            "cues": [active["metric"], *active["keys"]], "goal_id": active["goal_id"],
            "metric": active["metric"], "phase": active["phase"], "evidence": list(active["evidence"]),
        }
