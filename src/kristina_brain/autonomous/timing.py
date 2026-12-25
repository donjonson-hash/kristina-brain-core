"""Test temporal predictors within equal observation counts, before the waking tick."""
from __future__ import annotations

from datetime import datetime
from math import fsum
from typing import Any

from . import conditions
from .store import Journal

Row = dict[str, Any]
VERSION = 1
FEATURES = ("after_fraction", "age_minutes")
MAX_GROUPS = 16


def _features(snapshot: Row) -> Row:
    return dict(after_fraction=snapshot["after_sleep"] / snapshot["observations"],
                age_minutes=snapshot["age_minutes"])


async def before_wake(db: Journal, record: Row, now: datetime, check: Row | None) -> Row | None:
    """The preceding count check verified the originals in the same transaction."""
    if not check or not check["observations"]:
        return None
    pending = record["pending"]
    if pending.get("timing_version") != VERSION or "sleep_cursor" not in pending:
        return None
    view = pending["view"]
    span = await db.observation_timing(pending["cursor"], pending["sleep_cursor"], view["at"], now.isoformat())
    if not span or span[0] != check["observations"]:
        return None
    total, after, last = span
    age = (now - datetime.fromisoformat(last)).total_seconds() / 60
    result: Row = dict(observations=total, after_sleep=after, age_minutes=age)
    features = _features(result)
    group = record.get("timing_groups", {}).get(str(total), {})
    for kind, key in conditions._models(view).items():
        rule = group.get(key, {}).get("rule", conditions._fit([]))
        result[kind] = rule
        if rule["status"] not in ("testing", "active"):
            continue
        side = int(features[rule["feature"]] > rule["threshold"])
        estimate = rule["estimates"][side]
        prediction = dict(side=side, estimate=estimate, pooled=rule["pooled"])
        if view["conditions"][kind]["status"] == "active" and kind in check:
            prediction["reference"] = check[kind]["estimate"]
        result.setdefault("predictions", {})[kind] = prediction
        if kind == "choice" and rule["status"] == "active" and view.get("revisit"):
            prior = check.get("revisit", view["revisit"])
            result["revisit"] = "open" if estimate >= 0.5 else prior
    return result


def review(record: Row, view: Row, snapshot: Row | None) -> None:
    """Keep only aggregate history. Never transfer evidence between different event counts."""
    if snapshot is None:
        return
    view["timing"] = snapshot
    groups = record.setdefault("timing_groups", {})
    count_key = str(snapshot["observations"])
    group = groups.pop(count_key, {})
    groups[count_key] = group
    if len(groups) > MAX_GROUPS:
        del groups[next(iter(groups))]
    updated = {}
    for kind, key in conditions._models(view).items():
        rule = snapshot[kind]
        if kind == "choice":
            choice = view["choice"]
            if choice.get("cancelled") is not False or "actual" not in choice:
                updated[kind] = rule
                continue
            loss = float(choice["actual"] != choice["predicted"])
        else:
            loss = fsum(view["error"].values())
        model = group.setdefault(key, {})
        prediction = snapshot.get("predictions", {}).get(kind)
        conditions._advance(model, rule, _features(snapshot), prediction, loss, candidates_for_split=FEATURES)
        updated[kind] = model["rule"]
    view["next_timing"] = updated
