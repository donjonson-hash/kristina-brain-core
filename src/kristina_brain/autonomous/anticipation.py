"""Predict contact value from verified prior changes. Never execute a contact or open an expectation."""
from __future__ import annotations

from datetime import datetime
from math import fsum
from typing import Any

from ..memory_coordinator import INDEX_LIMIT
from .attribution import decompose, reference
from .calibration import correction, errors
from .significance import _verified, verified_pair
from .store import Journal
from .valuation import _balance, checked

Row = dict[str, Any]
MIN_EPISODES = 2
MARGIN = 0.002
MODEL = "contact.forecast.v1"


async def _history(db: Journal, subject: str, since: int, before: int, at: datetime) -> list[Row] | None:
    """Build only from earlier measurements. Neither manual labels nor forecasts are evidence."""
    episodes = []
    for start, end, first, last in await db.consequences(subject, since, before, INDEX_LIMIT):
        b = await verified_pair(db, subject, start, end, first, last, at)
        if not b:
            return None
        if "contact_turns" not in b[1]:
            continue
        item = checked(await db.contact_record(end), b[1], subject, last)
        if not item:
            return None
        if item["status"] == "measured":
            episodes.append(dict(scene=start, outcome=end, before=item["before"], after=item["after"],
                                 first=first, last=last, actual=item["value"], contact_turns=item["contact_turns"]))
    return episodes


def _estimate(ref: Row, current: Row, history: list[Row] | None, night: bool) -> Row:
    result = dict(ref, decision="wait", samples=len(history or ()), state=current, night=night)
    if history is None:
        return dict(result, status="unavailable", reason="incomplete")
    if len(history) < MIN_EPISODES:
        return dict(result, status="insufficient", reason="few_contacts")
    # Apply each observed change to today's state, including saturation at zero.
    # Never extrapolate a gain from an episode whose actual reduction was smaller.
    values = []
    for episode in history:
        projected = {k: current[k] + (episode["after"][k] - episode["before"][k]) for k in current}
        if projected["v_cognitive"] < 0 or current["v_cognitive"] < 0.05:
            return dict(result, status="unavailable", reason="insufficient_reserve")
        projected["loneliness"] = max(0.0, projected["loneliness"])
        values.append(_balance(current, projected)["value"])
    low, high = min(values), max(values)
    expected = round(fsum(values) / len(values), 8)
    result.update(status="predicted", expected=expected, low=low, high=high,
                  outcomes=[e["outcome"] for e in history], reason="uncertain")
    _decide(result)
    return result


def _decide(result: Row) -> None:
    result.update(decision="wait", reason="uncertain")
    if result["night"]:
        result.update(reason="night")
    elif result["low"] > MARGIN:
        result.update(decision="consider", reason="net_gain")
    elif result["high"] < -MARGIN:
        result.update(decision="decline", reason="net_cost")


async def anticipate(
    db: Journal, uid: str, subject: str, revision: int, at: datetime, current: Row, night: bool,
    *, legacy: bool = False, with_reference: bool = True,
) -> Row:
    state = await db.get_expectation_state(db.scope) or {}
    since = state.get("scene_cleared_at", 0)
    history = await _history(db, subject, since, revision, at)
    ref = dict(model=MODEL, event_id=uid, object_id=subject, revision=revision, at=at.isoformat())
    result = _estimate(ref, current, history, night)
    if legacy or history is None or result["status"] != "predicted":
        return result
    cal = await correction(db, result, history)
    result["calibration"] = cal
    if cal["offset"]:
        for key in ("expected", "low", "high"):
            result[key] = round(result[key] + cal["offset"], 8)
        _decide(result)
        cal["changed"] = result["decision"] != cal["baseline_decision"]
    if with_reference:
        result["reference"] = await reference(db, result, history)
    return result


async def _intact(db: Journal, record: Row, now: datetime) -> bool:
    """Revalidate at the original cut-off, never use a later outcome to revise an earlier forecast."""
    f: Row = record["forecast"]
    uid, rev = record["scene"], record["revision"]
    original = await _verified(db, uid, rev, now)
    if not original or original[1].get("objects") != [f.get("object_id")]:
        return False
    if f.get("event_id") != uid or f.get("revision") != rev or f.get("model") != MODEL:
        return False
    if f["status"] != "predicted":
        return True
    reconstructed = await anticipate(db, uid, f["object_id"], rev, datetime.fromisoformat(f["at"]), f["state"], f["night"],
                                      legacy="calibration" not in f, with_reference="reference" in f)
    return reconstructed == f


async def review(db: Journal, scene: str, uid: str, at: datetime, measured: Row | None) -> Row | None:
    record = await db.anticipation_record(scene)
    if not record or record["forecast"]["status"] != "predicted":
        return None
    f = record["forecast"]
    ref = dict(event_id=uid, scene=scene, at=at.isoformat())
    if (not measured or measured["status"] != "measured" or measured["event_id"] != uid
            or measured["object_id"] != f["object_id"] or record["outcome"] != uid
            or record["last"] <= record["revision"] or not await _intact(db, record, at)):
        return dict(ref, status="unavailable")
    actual = measured["value"]
    return dict(ref, status="compared", expected=f["expected"], actual=actual,
                error=round(actual - f["expected"], 8), within_range=f["low"] <= actual <= f["high"],
                attribution=decompose(f, measured, at), **errors(f, actual))


async def latest_anticipation(db: Journal, now: datetime) -> Row:
    record = await db.anticipation_record()
    if not record:
        return dict(status="idle")
    state = await db.get_expectation_state(db.scope) or {}
    if record["revision"] <= state.get("scene_cleared_at", 0):
        return dict(status="idle")
    if not await _intact(db, record, now):
        return dict(status="unavailable")
    f = record["forecast"]
    # The detailed basis stays in the event, not the recurring tick or panel.
    view = {k: v for k, v in f.items() if k not in ("state", "outcomes", "reference")}
    if "calibration" in f:
        view["calibration"] = {k: v for k, v in f["calibration"].items() if k not in ("basis", "tests")}
    if record["outcome"] and f["status"] == "predicted":
        view["review"] = dict(status="unavailable")
        uid, last = record["outcome"], record["last"]
        seen = await _verified(db, uid, last, now)
        if seen and "contact_turns" in seen[1] and seen[1].get("consequence_of") == record["scene"]:
            item = checked(await db.contact_record(uid), seen[1], f["object_id"], last)
            check = record["review"]
            if (item and item["status"] == "measured" and check and check.get("status") == "compared"
                    and check.get("event_id") == uid and check.get("scene") == record["scene"]
                    and check.get("expected") == f["expected"] and check.get("actual") == item["value"]
                    and check.get("error") == round(item["value"] - f["expected"], 8)
                    and all(check.get(k) == v for k, v in errors(f, item["value"]).items())):
                if ("reference" in f or "attribution" in check) and (
                    check.get("at") != item["at"]
                    or check.get("attribution") != decompose(f, item, datetime.fromisoformat(item["at"]))
                ):
                    return view
                view["review"] = check
    return view
