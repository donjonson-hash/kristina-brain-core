"""A bounded allowance for repeated, unassisted priorities with live support."""
from __future__ import annotations

from math import fsum
from typing import Any

from .memory_priority import MIN_LEAD, _rank
from .state_store import StateStore

Row = dict[str, Any]
MAX_RELIEF = 0.015


async def preference_report(
    store: StateStore, scope: str, current: dict[str, Row], history: list[Row], required: float,
) -> Row:
    """Compare the same two accepted wishes. Never promote a runner-up or restore a lost wish."""
    scores = {key: d["score"] for key, d in current.items() if d["choice"] == "intend"}
    baseline = _rank(scores, required)
    report: Row = {
        "without_preference": {**baseline, "required_lead": required},
        "required_lead": required, "unassisted": 0, "adverse": 0, "cost": 0.0, "relief": 0.0,
    }
    if len(scores) != 2 or not history:
        return report

    # Only the most recent run of completed choices for this exact pair can count.
    pair = history[-1]["choice"]["pair"]
    if set(pair) != set(scores):
        return report
    run = []
    for sample in reversed(history):
        if sample["choice"]["pair"] != pair:
            break
        run.append(sample)
    ids = set(pair).union(sid for item in run for sid in item["outcomes"])
    entries = await store.find_memory_entries(scope, (), source_ids=sorted(ids), limit=len(ids))
    owners = {(entry["source"]["observer_id"], entry["source"]["author_id"]) for entry in entries}
    if len(owners) != 1 or len(entries) != len(ids):
        return report

    # A choice is recorded *before* its feedback. Neutral feedback confirms a new
    # opportunity too. A choice enabled by this rule never adds to its own strength.
    votes = {s["choice"]["revision"] for s in run if s["choice"]["unassisted"]}
    costs = [-s["difference"] for s in run if s["difference"] < 0]
    count = len(votes)
    cost = fsum(costs)
    report.update(candidate=pair[0], unassisted=count, adverse=len(costs), cost=round(cost, 8))
    if count < 2 or not costs or scores[pair[0]] <= scores[pair[1]] or required <= MIN_LEAD:
        return report
    # Unpaired, split or backfilled changes cannot borrow an old adjustment.
    if any(current[key]["evidence"] != run[0]["support"][key] for key in pair):
        return report
    relief = min(required - MIN_LEAD, MAX_RELIEF * count / (1 + count) / (1 + cost))
    adjusted = round(required - relief, 8)
    return {**report, "required_lead": adjusted, "relief": round(required - adjusted, 8)}
