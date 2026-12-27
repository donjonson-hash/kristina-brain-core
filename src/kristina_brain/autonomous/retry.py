"""One optional return to a still-valued, unresolved goal, without a new input event."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from ..revisit import REST
from .inspection import INSPECT_COST, verify
from .object_search import price
from .room import PLACES
from .spatial import observations

if TYPE_CHECKING:
    from . import AutonomousCore

Row = dict[str, Any]
HALF_LIFE_MINUTES = 150
FINAL = {"found", "released", "cancelled"}
PUBLIC = ("status", "reason", "subject", "age_minutes", "gain", "cost", "next_place", "visits", "spent")


def _view(state: Row, *, changed: bool = False, debited: float = 0.0) -> Row:
    return dict({k: state[k] for k in PUBLIC if k in state}, changed=changed, debited=debited)


def discounted(gain: float, elapsed: timedelta, visits: int) -> float:
    return round(gain * 2 ** (-elapsed.total_seconds() / (60 * HALF_LIFE_MINUTES)) / (1 + visits), 8)


async def advance(core: AutonomousCore, memory: Row, fast: Row, now: datetime,
                  opportunity: Row, search: Row, check: Row, *, sleeping: bool) -> Row:
    idle = _view(dict(status="idle", visits=[], spent=0.0))
    room, db = core.room, core._db
    if room is None or check["status"] not in ("exhausted", "idle") or search["status"] not in ("searched", "idle"):
        return idle
    record = await db.object_search()
    if record.get("reason") != "remembered_place" or record.get("status") != "searched":
        return idle
    scene = record["scene"]
    original = await db.inspection(scene)
    state = original.get("retry")
    if not state or original.get("status") != "exhausted":
        return idle
    if state["status"] in FINAL:
        return _view(state) if check["status"] == "exhausted" else idle
    elapsed = now - datetime.fromisoformat(original["at"])
    state["age_minutes"] = max(0, int(elapsed.total_seconds() // 60))

    async def save(status: str, reason: str, *, debit: float = 0.0, **fields: Any) -> Row:
        updated = dict(state, status=status, reason=reason, at=now.isoformat())
        updated.pop("next_place", None)
        updated.update(fields)
        await db.save_inspection(scene, dict(original, retry=updated))
        return _view(updated, changed=True, debited=debit)

    def wait(reason: str) -> Row:
        return _view(dict(state, status="waiting", reason=reason))

    if original["room"] != room.room_id or search["status"] != "searched":
        return await save("cancelled", "context_changed" if original["room"] != room.room_id else "scene_changed")
    if elapsed < REST:
        return _view(state, changed=check["changed"])
    basis = await verify(core, original, record, memory, fast, now, opportunity, sleeping=sleeping)
    if basis.get("status") == "waiting":
        return wait(basis["reason"])
    if "status" in basis:
        reason = basis["reason"]
        return await save("released" if reason in ("expired", "no_preference") else "cancelled", reason)

    start = datetime.fromisoformat(record["at"])
    evidence = observations(original, record["subject"], basis["scene_place"], start, now)
    route = [v["place"] for v in original["visits"]]
    visits = state["visits"]
    if (not evidence or any(v["found"] for v in evidence) or set(route) != set(PLACES) - {basis["scene_place"]}
            or state["subject"] != record["subject"] or state["hint"] != original["hint"]):
        return await save("cancelled", "incomplete")
    if len(visits) >= len(route):
        return await save("released", "exhausted")
    place = route[len(visits)]
    if state["status"] == "planned":
        if state.get("next_place") != place:
            return await save("cancelled", "context_changed")
        if now < datetime.fromisoformat(state["at"]) + timedelta(minutes=1):
            return wait("pending")

    # The experiment discounts the current benefit with elapsed time, never with the number of ticks.
    gain = discounted(basis["gain"], elapsed, len(visits))
    state["gain"] = gain
    quote = await price(core, fast, now, INSPECT_COST)
    if quote is None:
        state.pop("cost", None)
        return wait("insufficient_reserve")
    budget, before, after, cost = quote
    state["cost"] = cost
    if gain <= cost:
        return await save("released", "too_costly")
    if state["status"] != "planned":
        return await save("planned", "retry", next_place=place)

    seen = list(room.inspect(place))
    debit = round(before - after, 8)
    visit = dict(place=place, seen=seen, planned_at=state["at"], at=now.isoformat(), before=before, after=after)
    await core._brain.homeostasis.save_state(db.scope, budget)
    found = record["subject"] in seen
    last = len(visits) + 1 == len(route)
    status, reason = ("found", "observed") if found else ("released", "exhausted") if last else ("miss", "absent")
    return await save(status, reason, debit=debit, visits=[*visits, visit], spent=round(state["spent"] + debit, 8))
