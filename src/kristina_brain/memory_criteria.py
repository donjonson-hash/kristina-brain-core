"""Learn a relationship-local priority margin from paired, later appraisals."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from .memory_preference import preference_report
from .memory_priority import MIN_LEAD, _rank, choose
from .memory_timing import timing_report
from .memory_values import values_report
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


async def _paired(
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
    if ids[0] == ids[1]:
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
    return {"choice": trial, "observed_at": now.isoformat(), "outcomes": ids,
            "difference": difference, "support": support}


def _last(records: list[Row]) -> dict[str, Row]:
    return {w["source_id"]: w["decisions"][-1] for w in records if w["decisions"]}


def prune_outcomes(payload: Row, records: list[Row]) -> None:
    """A withdrawal also retires its lessons when learning is temporarily off."""
    current = _last(records)
    for key in ("private_outcomes", "private_waits", "private_preferences"):
        remaining = [s for s in payload.get(key, []) if _valid(s, current)]
        if remaining:
            payload[key] = remaining
        else:
            payload.pop(key, None)


async def calibrated_choice(
    store: StateStore, scope: str, state: Row, payload: Row, records: list[Row], revision: int, now: datetime,
    *, pause: bool = False, timing: bool = False, habit: bool = False, preference: bool = False, values: bool = False,
) -> Row:
    """Plan updates in the caller's payload. No writes outside the quiet transaction."""
    old = _last(state.get("private_desires", []))
    current = _last(records)
    history: list[Row] = payload.get("private_outcomes", [])
    trial = state.get("private_comparison")
    if trial and old != current and state.get("private_priority") == trial["pair"][0]:
        sample = await _paired(store, scope, trial, old, current, now)
        if sample and current[trial["pair"][0]]["compared_new_sources"] == sample["outcomes"][:1]:
            significant = abs(sample["difference"]) > NOISE
            if significant:
                # Do not expose the preference marker in the criteria report.
                clean_trial = {k: v for k, v in trial.items() if k not in {"unassisted", "value_basis"}}
                history = [*history, {**sample, "choice": clean_trial}][-WINDOW:]
                payload["private_outcomes"] = history
            if preference and "unassisted" in trial:
                # Preserve the opportunity independently of the sign of its feedback.
                completed = sample if significant else {**sample, "difference": 0.0}
                payload["private_preferences"] = [*payload.get("private_preferences", []), completed][-WINDOW:]

    favorable = sum(s["difference"] > 0 for s in history)
    unfavorable = len(history) - favorable
    required = round(MIN_LEAD + SPAN * (unfavorable - favorable) / (1 + len(history)), 8)
    if pause:
        await _complete_wait(store, scope, payload, old, current, now)
    report = None
    if timing:
        report = await timing_report(
            store, scope, current, payload.get("private_waits", []), required, habit=habit,
        )
        required = report["required_lead"]
    value = None
    if preference:
        value = await preference_report(store, scope, current, payload.get("private_preferences", []), required)
        required = value["required_lead"]
    choice = choose(records, lead_required=required)
    if value is not None:
        choice["preference"] = value
    if report is not None:
        choice["timing"] = report
    if values:
        choice["values"] = await values_report(store, scope, current, payload.get("private_preferences", []))
    pair = _contest(choice)
    if not pair:
        payload.pop("private_comparison", None)
    elif not trial or old != current or trial["pair"] != pair:
        comparison: Row = {"pair": pair, "at": now.isoformat(), "revision": revision}
        if value is not None and len(choice["scores"]) == 2:
            comparison["unassisted"] = value["without_preference"]["selected"] == pair[0]
            if values and comparison["unassisted"]:
                comparison["value_basis"] = {
                    "scores": choice["scores"], "margin": value["without_preference"]["required_lead"],
                    "experience": {key: current[key]["experience"] for key in pair},
                }
        payload["private_comparison"] = comparison
    choice["criteria"] = {
        "required_lead": required, "favorable": favorable, "unfavorable": unfavorable,
        "fixed_rule": _rank(choice["scores"]),
        "last_outcome": {k: v for k, v in history[-1].items() if k != "support"} if history else None,
    }
    if pause:
        choice["pause"] = {"attention": _wait_report(payload, old, current, choice, now, revision)}
    return choice


async def _complete_wait(
    store: StateStore, scope: str, payload: Row, old: dict[str, Row], current: dict[str, Row], now: datetime,
) -> None:
    """Estimate how often a previously open comparison became clearer. No reward for a lost option."""
    prior = payload.get("private_wait")
    history: list[Row] = payload.get("private_waits", [])
    if prior and old != current:
        sample = await _paired(store, scope, prior, old, current, now)
        if sample:
            # Reuse the original margin. A change of criterion cannot masquerade as new information.
            scores = {k: current[k]["score"] for k in prior["pair"] if current[k]["choice"] == "intend"}
            result = _rank(scores, prior["margin"])
            status = ("narrowed" if len(scores) < 2 else
                      "clarified" if result["selected"] is not None else "still_open")
            sample.pop("difference")  # Neither side was selected. There is no signed reward.
            sample.update(status=status, remaining=sorted(scores), lead=result["lead"], alternative="unknown")
            history = [*history, sample][-WINDOW:]
            payload["private_waits"] = history


def _wait_report(
    payload: Row, old: dict[str, Row], current: dict[str, Row], choice: Row, now: datetime, revision: int,
) -> Row:
    prior = payload.get("private_wait")
    history: list[Row] = payload.get("private_waits", [])
    eligible = choice["status"] == "unresolved" and len(choice["scores"]) == 2
    if not eligible:
        payload.pop("private_wait", None)
    elif not prior or old != current:
        payload["private_wait"] = {
            "pair": sorted(choice["scores"]), "at": now.isoformat(), "revision": revision,
            "margin": choice["criteria"]["required_lead"], "lead": choice["lead"],
        }
    counts = {key: sum(s["status"] == key for s in history) for key in ("clarified", "narrowed", "still_open")}
    return {
        "status": "waiting" if eligible else "inactive", "counts": counts,
        "clarified_fraction": round(counts["clarified"] / len(history), 8) if history else None,
        "last": {k: v for k, v in history[-1].items() if k != "support"} if history else None,
    }
