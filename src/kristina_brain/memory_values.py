"""Reconstruct possible significance from supported returns, without steering a choice."""
from __future__ import annotations

from typing import Any

from .memory_priority import _rank
from .state_store import StateStore

Row = dict[str, Any]


async def values_report(
    store: StateStore, scope: str, current: dict[str, Row], history: list[Row],
) -> Row:
    """Read the existing bounded, revalidated comparison window. No separate lifetime counter."""
    topics: dict[str, Row] = {}
    report: Row = {"topics": topics, "status": "undetermined"}
    if len(history) < 3:
        return report

    ids: set[str] = set()
    for sample in history:
        ids.update(sample["choice"]["pair"])
        ids.update(sample["outcomes"])
    entries = await store.find_memory_entries(scope, (), source_ids=sorted(ids), limit=len(ids))
    owners = {s["source_id"]: (s["observer_id"], s["author_id"]) for s in (e["source"] for e in entries)}

    previous: Row | None = None
    seen: set[str] = set()
    for sample in history:
        trial = sample["choice"]
        winner, other = trial["pair"]
        owner = owners.get(winner)
        # Do not bridge a missing comparison by filtering an invalid step out of a sequence.
        if (not trial.get("unassisted") or "value_basis" not in trial or not owner
                or any(owners.get(k) != owner for k in (other, *sample["outcomes"]))):
            previous = None
            seen.clear()
            continue
        if previous is not None:
            prior = previous["choice"]
            if (previous["observed_at"] != trial["at"] or prior["revision"] >= trial["revision"]
                    or set(prior["pair"]) != {winner, other}):
                previous = None
                seen.clear()

        if previous is not None and winner in seen and previous["choice"]["pair"][0] == other:
            # Replace one experience term at a time. Freezing an entire past score
            # would mix two different moods and can invent evidence for a return.
            basis = trial["value_basis"]
            prior_basis = previous["choice"]["value_basis"]
            scores, margin = basis["scores"], basis["margin"]
            held = {key: round(scores[key] - basis["experience"][key] + prior_basis["experience"][key], 8)
                    for key in (winner, other)}
            without_own = _rank({winner: held[winner], other: scores[other]}, margin)
            without_other = _rank({winner: scores[winner], other: held[other]}, margin)
            needed = without_own["selected"] != winner
            enough = without_other["selected"] == winner
            topic = topics.setdefault(winner, {"returns": [], "needed": 0, "sufficient": 0})
            topic["returns"].append({
                "at": trial["at"], "confirmed_at": sample["observed_at"], "alternative": other,
                "lead": round(scores[winner] - scores[other], 8), "margin": margin,
                "without_own_update": without_own, "without_alternative_update": without_other,
                "needed": needed, "sufficient": enough,
            })
            topic["needed"] += int(needed)
            topic["sufficient"] += int(enough)
        seen.add(winner)
        previous = sample

    for key, topic in topics.items():
        topic["available"] = current[key]["choice"] == "intend"
        topic["status"] = ("recurring" if topic["needed"] >= 2 else
                           "provisional" if topic["needed"] else "inconclusive")
    if topics:
        report["status"] = "observed"
    return report
