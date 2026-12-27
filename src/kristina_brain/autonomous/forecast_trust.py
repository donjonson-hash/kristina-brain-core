"""Prospective evidence only. Keep raw predictions distinct from what the core expects."""
from __future__ import annotations

from math import fsum
from typing import Any

Row = dict[str, Any]
STATE_WINDOW = 8
CHOICE_WINDOW = 3
DECISIONS = ("wait", "decline", "consider")


def _outcomes(scores: Row, choice: Row) -> list[str]:
    # Each (evening decision, predicted morning decision) has its own bounded window.
    return list(scores.get("choices", {}).get(choice["evening"], {}).get(choice["predicted"], []))


def _snapshot(scores: Row, choice: Row | None) -> Row:
    comparisons = scores.get("state", [])
    result: Row = dict(state=dict(samples=len(comparisons), wins=comparisons.count("win"),
                                  losses=comparisons.count("loss"), ties=comparisons.count("tie")))
    if choice:
        outcomes = _outcomes(scores, choice)
        hits = outcomes.count(choice["predicted"])
        misses = len(outcomes) - hits
        level = "unknown" if len(outcomes) < 2 else "mixed"
        if hits >= 2:
            level = "supported"
        elif misses >= 2:
            level = "cautious"
        result["choice"] = dict(samples=len(outcomes), hits=hits, misses=misses, level=level)
    return result


def freeze(record: Row, view: Row) -> None:
    """Abstain from a directional expectation when evidence is weak. Still check the raw guess."""
    choice = view.get("choice")
    scores = record.get("scores", {})
    trust = _snapshot(scores, choice)
    view["trust"] = trust
    if not choice or choice["evening"] == "consider":
        return
    if choice["predicted"] == "consider":
        view["revisit"] = "expected" if trust["choice"]["level"] == "supported" else "open"
    elif _outcomes(scores, choice).count("consider") >= 2:
        # A negative forecast repeatedly missed a change of mind. Reopen the question,
        # without reversing the prediction or committing to a positive decision.
        choice["plan"] = True
        view["revisit"] = "open"


def review(record: Row, view: Row) -> None:
    """Called once when consuming the pending prediction, in the same transaction."""
    if "trust" not in view:
        # An evening saved by stage 15 had no frozen trust assessment.
        return
    scores = record.setdefault("scores", {})
    gap = fsum(view["error"].values()) - fsum(view["baseline_error"].values())
    comparison = "tie" if abs(gap) <= 1e-12 else "win" if gap < 0 else "loss"
    scores["state"] = (scores.get("state", []) + [comparison])[-STATE_WINDOW:]
    choice = view.get("choice")
    if choice and choice.get("cancelled") is False and choice.get("actual") in DECISIONS:
        past = _outcomes(scores, choice)
        bucket = scores.setdefault("choices", {}).setdefault(choice["evening"], {})
        bucket[choice["predicted"]] = (past + [choice["actual"]])[-CHOICE_WINDOW:]
    view["next_trust"] = _snapshot(scores, choice)
