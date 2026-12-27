"""A durable plan precedes each read of one named location in a virtual room."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from .object_search import _lookup, assess, price
from .return_choice import _readiness
from .room import PLACES
from .significance import _candidate, choose

if TYPE_CHECKING:
    from . import AutonomousCore

Row = dict[str, Any]
INSPECT_COST = 0.035
PUBLIC = ("status", "reason", "subject", "visits", "next_place", "spent", "focus", "gain", "cost", "novelty_readiness", "spatial")
TERMINAL = {"found", "redirected", "stopped", "cancelled", "exhausted"}


def _view(state: Row, *, changed: bool = False, debited: float = 0.0) -> Row:
    return dict({k: state[k] for k in PUBLIC if k in state}, changed=changed, debited=debited)


async def verify(core: AutonomousCore, state: Row, record: Row, memory: Row, fast: Row,
                 now: datetime, opportunity: Row, *, sleeping: bool) -> Row:
    """Recheck the scene, the original preference and its spatial sources before either pass."""
    room, db, subject = core.room, core._db, record["subject"]
    if room is None:
        return dict(status="cancelled", reason="context_changed")
    if (state["room"] != room.room_id or record.get("room", room.room_id) != room.room_id
            or state["revision"] != record["revision"]
            or state["subject"] != subject or state["hint"] != record["place"]):
        return dict(status="cancelled", reason="context_changed")
    check = await assess(db, record, memory, fast, now, opportunity, sleeping=sleeping)
    if "status" in check:
        return check
    hint = await _lookup(db, subject, check["since"], record, check["scene_place"], check["scene_at"], record.get("room"))
    if (hint.get("place") != state["hint"] or hint.get("source") != record["source"]
            or hint.get("spatial") != state.get("spatial") or hint.get("episodes") != record.get("episodes")):
        return dict(status="cancelled", reason="unverified_hint")
    return check


async def advance(core: AutonomousCore, memory: Row, fast: Row, now: datetime,
                  opportunity: Row, search: Row, *, sleeping: bool) -> Row:
    room, db = core.room, core._db
    idle = _view(dict(status="idle", visits=[], spent=0.0))
    if room is None or search.get("debited"):
        return idle
    record = await db.object_search()
    if (record.get("reason") == "unconfirmed" and search["status"] == "searched"
            and record.get("room") == room.room_id):
        return _view(dict(status="stopped", reason="unconfirmed", subject=record["subject"],
                          spatial=record["spatial"], visits=[], spent=0.0))
    if record.get("reason") != "remembered_place" or record.get("status") != "searched":
        return idle
    scene, subject = record["scene"], record["subject"]
    state = await db.inspection(scene)
    if state.get("status") in TERMINAL:
        return _view(state) if search["status"] == "searched" and state["room"] == room.room_id else idle
    if not state:
        if search["status"] != "searched":
            return idle
        state = dict(room=room.room_id, scene=scene, revision=record["revision"], subject=subject,
                     signal=record["signal"], hint=record["place"], visits=[], spent=0.0)
        if "spatial" in record:
            state["spatial"] = record["spatial"]

    async def save(status: str, reason: str, *, debit: float = 0.0, **fields: Any) -> Row:
        updated = dict(state, status=status, reason=reason, at=now.isoformat())
        updated.pop("next_place", None)
        updated.update(fields)
        await db.save_inspection(scene, updated)
        return _view(updated, changed=True, debited=debit)

    check = await verify(core, state, record, memory, fast, now, opportunity, sleeping=sleeping)
    if check.get("status") == "waiting":
        return _view(dict(state, status="waiting", reason=check["reason"]))
    if "status" in check:
        return await save("cancelled", check["reason"])
    if "at" in state and now < datetime.fromisoformat(state["at"]) + timedelta(minutes=1):
        return _view(dict(state, status="waiting", reason="pending"))

    visits = state["visits"]
    if state.get("status") == "miss" and visits[-1]["seen"]:
        alternatives = []
        for obj in visits[-1]["seen"]:
            candidate = await _candidate(db, obj, check["since"], record["first"], now)
            if candidate is None:
                return await save("cancelled", "incomplete")
            alternatives.append(candidate)
        state["novelty_readiness"] = round(_readiness(fast["state"], {}), 8)
        _, reason, focus = choose(alternatives, fast["state"])
        if focus:
            return await save("redirected", reason, focus=focus)

    # The common scene is already known to be unavailable. No hidden contents enter this choice.
    excluded = {check["scene_place"], *(v["place"] for v in visits)}
    remaining = [place for place in PLACES if place not in excluded]
    if not remaining:
        return await save("exhausted", "no_places", retry=dict(
            status="pending", reason="rest", subject=subject, hint=state["hint"], visits=[], spent=0.0,
            age_minutes=0, at=now.isoformat(),
        ))
    place = state["hint"] if not visits else remaining[0]
    if place not in remaining or state.get("next_place", place) != place:
        return await save("cancelled", "unknown_place")
    quote = await price(core, fast, now, INSPECT_COST)
    if quote is None:
        return await save("stopped", "insufficient_reserve")
    budget, before, after, cost = quote
    gain = round(check["gain"] / (1 + len(visits)), 8)
    if gain <= cost:
        return await save("stopped", "too_costly", gain=gain, cost=cost)
    if state.get("status") != "planned":
        return await save("planned", "alternative" if visits else "memory", next_place=place, gain=gain, cost=cost)

    # The only environment read. It is pure, so a failed transaction can be retried safely.
    seen = list(room.inspect(place))
    debit = round(before - after, 8)
    visit = dict(place=place, seen=seen, planned_at=state["at"], at=now.isoformat(), before=before, after=after)
    await core._brain.homeostasis.save_state(db.scope, budget)
    found = subject in seen
    return await save("found" if found else "miss", "observed" if found else "absent",
                      visits=[*visits, visit], spent=round(state["spent"] + debit, 8), debit=debit, gain=gain, cost=cost)
