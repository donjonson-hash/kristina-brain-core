"""Learn a relationship-local priority margin from paired, later appraisals."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from .memory_priority import MIN_LEAD, _rank, choose
from .state_store import StateStore

Row = dict[str, Any]
WINDOW = 8
SPAN = 0.03
NOISE = 0.05


def _contest(choice: Row) -> list[str]:
    """No arbitrary selection of a runner-up, including in a three-way contest."""
    selected = choice["selected"]
    others = {k: v for k, v in choice["scores"].items() if k != selected}
    if not selected or not others:
        return []
    best = max(others.values())
    rivals = [k for k, v in others.items() if v == best]
    return [selected, *rivals] if len(rivals) == 1 else []


def _valid(sample: Row, decisions: dict[str, Row]) -> bool:
    # The wishes themselves were revalidated by advance in this same CAS attempt.
    return all(key in decisions and all(item in decisions[key]["evidence"] for item in support)
               for key, support in sample["support"].items())


async def _observe(
    store: StateStore, scope: str, trial: Row, old: dict[str, Row], new: dict[str, Row], now: datetime,
) -> Row | None:
    """Admit exactly one new, independent observation per side in the same interval."""
    selected, rival = trial["pair"]
    fresh = []
    support = {}
    for key in (selected, rival):
        if key not in old or key not in new:
            return None
        before, after = old[key]["evidence"], new[key]["evidence"]
        if not all(item in after for item in before):
            return None
        added = [item for item in after if item not in before]
        if len(added) != 1:
            return None
        fresh.append(added[0])
        support[key] = after
    ids = [item["source_id"] for item in fresh]
    if ids[0] == ids[1] or new[selected]["compared_new_sources"] != ids[:1]:
        return None
    sources = await store.find_memory_entries(scope, (), source_ids=ids, limit=2)
    since = datetime.fromisoformat(trial["at"])
    if len(sources) != 2 or any(
        row["source"]["revision"] <= trial["revision"]
        or not since < datetime.fromisoformat(row["source"]["occurred_at"]) <= now
        for row in sources
    ):
        return None
    difference = round(fresh[0]["valence"] - fresh[1]["valence"], 8)
    if abs(difference) <= NOISE:
        return None
    return {"choice": trial, "observed_at": now.isoformat(), "outcomes": ids,
            "difference": difference, "support": support}


def _last(records: list[Row]) -> dict[str, Row]:
    return {w["source_id"]: w["decisions"][-1] for w in records if w["decisions"]}


def prune_outcomes(payload: Row, records: list[Row]) -> None:
    """A withdrawal also retires its lessons when learning is temporarily off."""
    if "private_outcomes" not in payload:
        return
    current = _last(records)
    remaining = [s for s in payload["private_outcomes"] if _valid(s, current)]
    if remaining:
        payload["private_outcomes"] = remaining
    else:
        payload.pop("private_outcomes")


async def calibrated_choice(
    store: StateStore, scope: str, state: Row, payload: Row, records: list[Row], revision: int, now: datetime,
) -> Row:
    """Plan updates in the caller's payload. No writes outside the quiet transaction."""
    old = _last(state.get("private_desires", []))
    current = _last(records)
    history: list[Row] = payload.get("private_outcomes", [])
    trial = state.get("private_comparison")
    if trial and old != current and state.get("private_priority") == trial["pair"][0]:
        sample = await _observe(store, scope, trial, old, current, now)
        if sample:
            history = [*history, sample][-WINDOW:]
            payload["private_outcomes"] = history

    favorable = sum(s["difference"] > 0 for s in history)
    unfavorable = len(history) - favorable
    required = round(MIN_LEAD + SPAN * (unfavorable - favorable) / (1 + len(history)), 8)
    choice = choose(records, lead_required=required)
    pair = _contest(choice)
    if not pair:
        payload.pop("private_comparison", None)
    elif not trial or old != current or trial["pair"] != pair:
        payload["private_comparison"] = {"pair": pair, "at": now.isoformat(), "revision": revision}
    choice["criteria"] = {
        "required_lead": required, "favorable": favorable, "unfavorable": unfavorable,
        "fixed_rule": _rank(choice["scores"]),
        "last_outcome": {k: v for k, v in history[-1].items() if k != "support"} if history else None,
    }
    return choice
