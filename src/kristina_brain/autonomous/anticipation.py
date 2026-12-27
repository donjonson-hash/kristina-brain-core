"""Predict contact value from verified prior changes. Never execute a contact or open an expectation."""
from __future__ import annotations

from datetime import datetime
from math import fsum
from typing import Any

from ..memory_coordinator import INDEX_LIMIT
from . import affect_value, discovery
from .attribution import decompose, reference
from .calibration import correction, errors, period_score
from .significance import _verified, verified_pair
from .store import Journal
from .valuation import _balance, checked

Row = dict[str, Any]
MIN_EPISODES = 2
MARGIN = 0.002
PREVIOUS = "contact.forecast.v1"
MODEL = "contact.forecast.v2"


def _bounds(seconds: float) -> tuple[int, int]:
    """Minute bands [0, 2), [2, 4), [4, 8), ... are stable as new data arrive."""
    minutes = int(seconds // 60)
    if minutes < 2:
        return 0, 2
    lower = 1 << (minutes.bit_length() - 1)
    return lower, lower * 2


def _period(seconds: float) -> str:
    return f"m{_bounds(seconds)[0]}"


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
            finished = datetime.fromisoformat(b[0]["source"]["occurred_at"])
            if finished.isoformat() != item["at"]:
                return None
            episodes.append(dict(scene=start, outcome=end, before=item["before"], after=item["after"],
                                 period=_period((finished - b[2]).total_seconds()), started=b[2].isoformat(), at=item["at"],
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


async def _calibrate(db: Journal, result: Row, history: list[Row], period: str | None = None) -> None:
    cal = await correction(db, result, history, period=period)
    result["calibration"] = cal
    if cal["offset"]:
        for key in ("expected", "low", "high"):
            result[key] = round(result[key] + cal["offset"], 8)
        _decide(result)
        cal["changed"] = result["decision"] != cal["baseline_decision"]


async def _periods(db: Journal, subject: str, current: Row, history: list[Row], night: bool,
                   discover: bool) -> Row:
    """Freeze conditional estimates without reading how long the new encounter will last."""
    branches = {}
    groups: dict[str, list[Row]] = {}
    for episode in history:
        groups.setdefault(episode["period"], []).append(episode)
    for period, group in groups.items():
        branch = _estimate(dict(object_id=subject), current, group, night)
        if branch["status"] == "predicted":
            await _calibrate(db, branch, group, period)
            if discover:
                branch["discovery"] = await discovery.discover(db, subject, period, group)
        branches[period] = {k: v for k, v in branch.items() if k not in ("state", "night", "object_id")}
    return branches


def _selection(f: Row, at: datetime, *, closed: bool, night: bool) -> Row:
    """Open choices depend only on the clock. Once closed, report the scored interval."""
    seconds = (at - datetime.fromisoformat(f["at"])).total_seconds()
    period = _period(seconds)
    branches = f["periods"]
    branch = branches.get(period, dict(status="insufficient", samples=0))
    lower, upper = _bounds(seconds)
    view = dict(period=period, elapsed_seconds=seconds, closed=closed, status=branch["status"],
                from_minutes=lower, until_minutes=upper, samples=branch["samples"], total=f["samples"], decision="wait")
    if branch["status"] == "predicted":
        view.update(expected=branch["expected"], offset=branch["calibration"]["offset"])
        if not closed:
            live = dict(branch, night=night)
            _decide(live)
            view["decision"] = live["decision"]
    return view


def _discovery_view(f: Row, at: datetime, closed: bool, night: bool) -> Row:
    period = _period((at - datetime.fromisoformat(f["at"])).total_seconds())
    branch = f["periods"].get(period, {})
    rule = branch.get("discovery", dict(status="collecting", samples=0, checks=0))
    view = {k: rule[k] for k in ("status", "samples", "checks", "feature", "threshold") if k in rule}
    if not closed and rule["status"] == "active":
        _, offset = discovery.adjustment(rule, f, at)
        current = dict(night=night, low=round(branch["low"] + offset, 8), high=round(branch["high"] + offset, 8))
        _decide(current)
        view.update(expected=round(branch["expected"] + offset, 8), decision=current["decision"], offset=offset)
    return dict(view, closed=closed)


def _score(f: Row, at: datetime, actual: float) -> Row:
    if "periods" not in f:
        return {}
    period = _period((at - datetime.fromisoformat(f["at"])).total_seconds())
    branch = f["periods"].get(period, {})
    out = dict(period_score=period_score(period, branch, actual))
    rule = branch.get("discovery") or {}
    if rule.get("status") in ("testing", "active"):
        out["discovery_score"] = discovery.score(rule, f, at, branch["expected"], actual)
    return out


async def anticipate(
    db: Journal, uid: str, subject: str, revision: int, at: datetime, current: Row, night: bool,
    *, legacy: bool = False, with_reference: bool = True, selective: bool = True, discover: bool = True,
    presentation: tuple[Row, Row] | None = None,
) -> Row:
    state = await db.get_expectation_state(db.scope) or {}
    since = state.get("scene_cleared_at", 0)
    history = await _history(db, subject, since, revision, at)
    if presentation is not None:
        extra, scales = presentation
        extra["affect_forecast"], _ = await affect_value.prepare(db, history, current, scales)
    version = discovery.VERSION if discover else (MODEL if selective else PREVIOUS)
    ref = dict(model=version, event_id=uid, object_id=subject, revision=revision, at=at.isoformat())
    result = _estimate(ref, current, history, night)
    if legacy or history is None or result["status"] != "predicted":
        return result
    await _calibrate(db, result, history)
    if selective:
        result["periods"] = await _periods(db, subject, current, history, night, discover)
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
    if f.get("event_id") != uid or f.get("revision") != rev or f.get("model") not in (PREVIOUS, MODEL, discovery.VERSION):
        return False
    if f.get("at") != datetime.fromisoformat(original[0]["source"]["occurred_at"]).isoformat():
        return False
    if f["status"] != "predicted":
        return "periods" not in f
    if f["model"] != PREVIOUS and not all(k in f for k in ("calibration", "periods", "reference")):
        return False
    reconstructed = await anticipate(db, uid, f["object_id"], rev, datetime.fromisoformat(f["at"]), f["state"], f["night"],
                                      legacy="calibration" not in f, with_reference="reference" in f,
                                      selective=f["model"] != PREVIOUS, discover=f["model"] == discovery.VERSION)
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
                attribution=decompose(f, measured, at), **errors(f, actual), **_score(f, at, actual))


async def latest_anticipation(db: Journal, now: datetime, *, night: bool) -> Row:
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
    view = {k: v for k, v in f.items() if k not in ("state", "outcomes", "reference", "periods")}
    if "calibration" in f:
        view["calibration"] = {k: v for k, v in f["calibration"].items() if k not in ("basis", "tests")}
    if "periods" in f and not record["outcome"]:
        view["selection"] = _selection(f, now, closed=False, night=night)
        if f["model"] == discovery.VERSION:
            view["discovery"] = _discovery_view(f, now, False, night)
            view["current_decision"] = view["discovery"].get("decision", view["selection"]["decision"])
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
                if "periods" in f:
                    end = datetime.fromisoformat(item["at"])
                    scores = _score(f, end, item["value"])
                    if (end != datetime.fromisoformat(seen[0]["source"]["occurred_at"])
                            or end < datetime.fromisoformat(f["at"])
                            or check.get("period_score") != scores["period_score"]
                            or check.get("discovery_score") != scores.get("discovery_score")):
                        return view
                    view["selection"] = _selection(f, end, closed=True, night=night)
                    if f["model"] == discovery.VERSION:
                        view["discovery"] = _discovery_view(f, end, True, night)
                view["review"] = check
    return view
