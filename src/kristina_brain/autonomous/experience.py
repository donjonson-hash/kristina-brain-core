"""Learn which measured changes predict recurrence. Never turn a forecast into a reward."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from ..emotions import FAST_STATE_KEYS
from . import conditions
from .significance import _verified, verified_pair
from .store import Journal
from .valuation import checked

Row = dict[str, Any]
SCALES = tuple(FAST_STATE_KEYS)
WINDOW = timedelta(minutes=5)


def _delta(start: Row, end: Row) -> Row:
    return {k: round(end[k] - start[k], 4) for k in SCALES}


async def _contact(db: Journal, uid: str, now: datetime) -> Row | None:
    record = await db.contact_record(uid)
    if not record:
        return None
    scene = await db.object_scene(record["scene"])
    cutoff = (await db.get_expectation_state(db.scope) or {}).get("scene_cleared_at", 0)
    if not scene or scene["revision"] <= cutoff or scene["objects"] != [record["object_id"]]:
        return None
    pair = await verified_pair(db, record["object_id"], record["scene"], uid, scene["revision"], record["revision"], now)
    if not pair or "contact_turns" not in pair[1] or datetime.fromisoformat(pair[0]["source"]["occurred_at"]) != datetime.fromisoformat(record["at"]):
        return None
    value = checked(record, pair[1], record["object_id"], record["revision"])
    if not value or value["status"] != "measured" or not value["contact_turns"]:
        return None
    return dict(record, first=scene["revision"], started=pair[2])


async def _measure(db: Journal, uid: str, signal: str, revision: int, before: Row, after: Row, at: datetime) -> Row | None:
    record = await _contact(db, uid, at)
    if not record or revision != record["revision"] + 1 or not timedelta() <= at - datetime.fromisoformat(record["at"]) <= WINDOW:
        return None
    event = await db.affect_event(uid)
    start = event.get("contact_scales")
    value = record["valuation"]
    if (not isinstance(start, dict) or event.get("after") != before
            or any(type(point.get(k)) not in (int, float) or not 0 <= point[k] <= 1
                   for point in (start, before, after) for k in SCALES)
            or start["loneliness"] != value["before"]["loneliness"] or before["loneliness"] != value["after"]["loneliness"]
            or any(start[k] != before[k] for k in SCALES if k != "loneliness")):
        return None
    return dict(subject=record["object_id"], turns=value["contact_turns"], signal=signal, revision=revision,
                outcome=uid, immediate=_delta(start, before), delta=_delta(start, after))


async def _intact(db: Journal, view: Row, now: datetime) -> bool:
    if not all(k in view for k in ("signal", "revision", "outcome", "rule", "prediction", "samples", "same")):
        return False
    source = await _verified(db, view["signal"], view["revision"], now)
    if not source or source[1].get("experience_of") != view["outcome"]:
        return False
    event = await db.affect_event(view["signal"])
    at = datetime.fromisoformat(source[0]["source"]["occurred_at"])
    if event.get("at") != at.isoformat() or not event.get("before") or not event.get("after"):
        return False
    measured = await _measure(db, view["outcome"], view["signal"], view["revision"], event["before"], event["after"], at)
    return bool(measured and all(view.get(k) == v for k, v in measured.items()))


def _predict(rule: Row, delta: Row) -> Row | None:
    if rule["status"] not in ("testing", "active"):
        return None
    side = int(delta[rule["feature"]] > rule["threshold"])
    return dict(side=side, estimate=rule["estimates"][side], pooled=rule["pooled"])


def _advance(model: Row, view: Row, same: bool) -> None:
    rule = model.get("rule", conditions._fit([]))
    prediction = _predict(rule, view["delta"])
    if prediction and (view["rule"] != rule or prediction != view["prediction"]):
        # A truncated or invalid history must never award a check retroactively.
        model.clear()
        rule, prediction = conditions._fit([]), None
    conditions._advance(model, rule, view["delta"], prediction, float(same), candidates_for_split=SCALES)


async def _settled(db: Journal, row: Row, now: datetime) -> Row | None:
    view = row["experience"]
    target = await _contact(db, row["id"], now)
    if not target or not isinstance(view.get("revision"), int) or target["first"] <= view["revision"] or not await _intact(db, view, target["started"]):
        return None
    issued = (await db.affect_event(view["signal"])).get("experience", {})
    if issued.get("status") != "pending":
        return None
    if (view["same"] is not (target["object_id"] == view["subject"])
            or view != dict(issued, status="checked", same=view["same"], rule=view["rule"], samples=view["samples"])):
        return None
    return dict(issued, same=view["same"])


async def _history(db: Journal, view: Row, at: datetime) -> tuple[Row, int]:
    history = await db.experience_records((view["subject"], view["turns"]))
    model: Row = {}
    samples = 0
    for row in reversed(history):
        past = await _settled(db, row, at)
        if past:
            _advance(model, past, past["same"])
            samples += 1
    model.setdefault("rule", conditions._fit([]))
    return model, samples


async def freeze(db: Journal, uid: str, signal: str, before: Row, after: Row, at: datetime) -> Row:
    """Issue before any later presentation. Only the immediately preceding contact can be linked."""
    record = await db.contact_record()
    entry = await db.get_memory_entry(db.scope, "mock." + signal)
    if not record or record["outcome"] != uid or not entry:
        raise ValueError("A linked response needs the latest measured contact")
    view = await _measure(db, uid, signal, entry["source"]["revision"], before, after, at)
    if not view:
        raise ValueError("A linked response needs an adjacent, verified nonzero contact within five minutes")
    model, samples = await _history(db, view, at)
    rule = model["rule"]
    return dict(view, status="pending", samples=samples, rule=rule, prediction=_predict(rule, view["delta"]), same=None)


async def review(db: Journal, scene: str, subject: str, at: datetime) -> Row | None:
    """Only called for a successful nonzero measurement, in the same turn as its journal save."""
    rows = await db.experience_records()
    if not rows or rows[0]["experience"]["status"] != "pending":
        return None
    signal = rows[0]
    view = signal["experience"]
    target = await db.object_scene(scene)
    seen = (await db.affect_event(scene))["at"]
    if (not target or target["revision"] <= view["revision"] or datetime.fromisoformat(seen) > at
            or not await _intact(db, view, datetime.fromisoformat(seen))):
        return dict(status="discarded")
    same = view["subject"] == subject
    model, samples = await _history(db, view, at)
    if samples != view["samples"] or model["rule"] != view["rule"] or _predict(view["rule"], view["delta"]) != view["prediction"]:
        return dict(status="discarded")
    _advance(model, view, same)
    return dict(view, status="checked", samples=view["samples"] + 1, same=same, rule=model["rule"])


async def latest(db: Journal, now: datetime) -> Row:
    rows = await db.experience_records()
    if rows:
        row = rows[0]
        view = row["experience"]
        if ((view["status"] == "pending" and await _intact(db, view, now))
                or (view["status"] == "checked" and await _settled(db, row, now))):
            return {k: view[k] for k in ("status", "immediate", "delta", "samples", "rule", "prediction", "same")}
    return dict(status="idle")
