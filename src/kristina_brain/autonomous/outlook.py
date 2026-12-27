"""One pre-sleep prediction, scored against the first observed waking state."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from statistics import median
from typing import Any
from zoneinfo import ZoneInfo

from . import conditions, forecast_trust, timing
from .anticipation import _estimate, _history
from .opportunity import _inspect
from .store import Journal

Row = dict[str, Any]
NEIGHBORS = 3
LIMIT = 8
HOUR = timedelta(hours=1)


def _point(sample: Row) -> Row:
    return dict(v_cognitive=sample["rails"]["v_cognitive"], loneliness=sample["emotions"]["loneliness"])


def _predict(before: Row, history: list[Row]) -> Row:
    # Ties favour more recent evidence. Negative shifts are allowed on both axes.
    nearest = sorted(reversed(history), key=lambda h: sum(
        (h["before"][k] - before[k]) ** 2 for k in before
    ))[:NEIGHBORS]
    result = {}
    for key, value in before.items():
        shift = median(h["actual"][key] - h["before"][key] for h in nearest)
        result[key] = min(1.0, max(0.0, value + shift))
    return result


async def _basis(db: Journal, sample: Row, now: datetime) -> tuple[Row, list[Row]] | None:
    # latest_anticipation already verified the original forecast and its sources.
    f = sample["anticipation"]
    if f["status"] != "predicted" or "review" in f:
        return None
    ref = {k: f[k] for k in ("event_id", "object_id", "revision", "at")}
    uid = ref["event_id"]
    if not await db.latest_scene_is(uid, ref["revision"]):
        return None
    head = (await db.availability_heads([uid])).get(uid)
    if head and (await _inspect(db, ref, head, now))[0] != "available":
        return None
    since = (await db.get_expectation_state(db.scope) or {}).get("scene_cleared_at", 0)
    history = await _history(db, ref["object_id"], since, ref["revision"], datetime.fromisoformat(ref["at"]))
    if not history:
        return None
    ref["outcomes"] = [h["outcome"] for h in history]
    return ref, history


async def _issue(db: Journal, record: Row, sample: Row, night: datetime, target: datetime) -> Row:
    before, history = _point(sample), record["history"]
    view = dict(status="collecting", samples=len(history), at=sample["at"], target=target.isoformat(), before=before)
    pending: Row = dict(view=view, epoch=sample["sleep_epoch"], night=night.isoformat(), seq=sample["seq"])
    record.update(pending=pending, last_target=target.isoformat())
    if len(history) < NEIGHBORS:
        return view
    predicted = _predict(before, history)
    view.update(status="forecast", predicted=predicted)
    now = datetime.fromisoformat(sample["at"])
    basis = await _basis(db, sample, now)
    if basis and now - datetime.fromisoformat(basis[0]["at"]) <= HOUR:
        ref, episodes = basis
        evening, future = (_estimate({}, point, episodes, False) for point in (before, predicted))
        if evening["status"] == future["status"] == "predicted":
            a, b = evening["decision"], future["decision"]
            view["choice"] = dict(evening=a, predicted=b, plan=a != "consider" and b == "consider")
            pending["ref"] = ref
    forecast_trust.freeze(record, view)
    await conditions.freeze(db, record, pending)
    pending["timing_version"] = timing.VERSION
    return view


async def _score(db: Journal, record: Row, sample: Row, now: datetime, sleep: Row) -> Row:
    pending = record.pop("pending")
    view: Row = pending["view"]
    actual = _point(sample)
    history = record["history"]
    history.append(dict(before=view["before"], actual=actual, at=view["at"], wake=sample["at"],
                        sleep=sleep["at"], epoch=sleep["epoch"], first=pending["seq"], last=sample["seq"]))
    record["history"] = history[-LIMIT:]
    if "predicted" not in view:
        return dict(status="collecting", samples=len(record["history"]), actual=actual)
    view.update(status="reviewed", actual=actual, checked_at=sample["at"])
    for field, key in (("error", "predicted"), ("baseline_error", "before")):
        view[field] = {k: abs(actual[k] - view[key][k]) for k in actual}
    if "choice" in view:
        basis = await _basis(db, sample, now)
        choice = view["choice"]
        choice["cancelled"] = True
        if basis and basis[0] == pending["ref"]:
            assessment = _estimate({}, actual, basis[1], False)
            if assessment["status"] == "predicted":
                choice.update(actual=assessment["decision"], cancelled=False)
    forecast_trust.review(record, view)
    return view


async def advance_outlook(db: Journal, state: Row, sample: Row, hours: tuple[int, int],
                          record: Row, check: Row | None, time_check: Row | None) -> None:
    """Run inside the scheduler transaction. No backfill and no outbound actions."""
    now = datetime.fromisoformat(sample["at"])
    local = now.astimezone(ZoneInfo(state["timezone"]))
    context = [state["timezone"], *hours]
    if record.get("context") != context:
        record = dict(context=context, history=[])
        state["outlook"] = dict(status="collecting", samples=0)
        await db.save_outlook(record)
    pending = record.get("pending")
    if pending:
        target = datetime.fromisoformat(pending["view"]["target"])
        if now < target:
            if sample["sleep"] and pending.get("timing_version") == timing.VERSION:
                pending["sleep_cursor"] = await db.event_cursor()
                await db.save_outlook(record)
            return
        sleep = state.get("last_consolidation") or {}
        if (now < target + HOUR and not sample["night"]
                and sleep.get("epoch") == pending["epoch"] + 1 == sample["sleep_epoch"]
                and datetime.fromisoformat(pending["night"]) <= datetime.fromisoformat(sleep["at"]) < target):
            state["outlook"] = await _score(db, record, sample, now, sleep)
            conditions.review(record, state["outlook"], check)
            timing.review(record, state["outlook"], time_check)
        else:
            record.pop("pending")
            state["outlook"] = dict(status="skipped", samples=len(record["history"]))
        await db.save_outlook(record)
        sample["outlook"] = state["outlook"]
    start, end = hours
    if sample["night"] or local.hour != (start - 1) % 24:
        return
    night = local.replace(minute=0, second=0, microsecond=0) + HOUR
    wake = night.replace(hour=end) + timedelta(days=int(end <= start))
    target = wake.astimezone(UTC)
    if record.get("last_target") == target.isoformat():
        return
    state["outlook"] = await _issue(db, record, sample, night.astimezone(UTC), target)
    sample["outlook"] = state["outlook"]
    await db.save_outlook(record)
