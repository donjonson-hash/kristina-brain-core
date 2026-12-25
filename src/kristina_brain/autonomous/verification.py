"""One optional paid check of a reported location during the pause after reading."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from ..revisit import REST
from . import content, reliability
from .inspection import INSPECT_COST, verify
from .object_search import price
from .return_choice import _readiness
from .room import PLACES
from .significance import _verified

if TYPE_CHECKING:
    from . import AutonomousCore
    from .store import Journal

Row = dict[str, Any]
ACTIVE = {"noticed", "planned"}
PUBLIC = ("status", "reason", "subject", "document", "previous", "reported", "gain", "cost", "spent", "trust")


def view(state: Row, *, debit: float = 0.0) -> Row:
    return dict({k: state[k] for k in PUBLIC if k in state}, debited=debit)


def notice(history: list[Row]) -> Row | None:
    """Use the final claim per object and an actual sighting, never an inferred location."""
    source = history[-1]
    facts = source.get("reading", {}).get("facts", [])
    latest = {fact["subject"]: fact for fact in facts}
    if not latest:
        return None
    sightings: dict[str, tuple[str, str]] = {}
    for action in history:
        if action["observed"] and action["debit"] > 0 and action["place"] in PLACES:
            sightings[action["subject"]] = (action["place"], action["at"])
        # The check belongs to the document but can concern a different object.
        check = action.get("verification", {})
        if action is source or check.get("status") not in ("confirmed", "absent"):
            continue
        subject = check["subject"]
        sightings.pop(subject, None)
        receipt = check.get("receipt", {})
        if (check["status"] == "confirmed" and receipt.get("place") == check["reported"]
                and subject in receipt.get("seen", []) and check["spent"] > 0
                and round(receipt["before"] - receipt["after"], 8) == check["spent"]):
            sightings[subject] = (receipt["place"], receipt["at"])
    candidates = []
    for subject, fact in latest.items():
        if fact["status"] == "conflict" or subject not in sightings:
            continue
        previous, seen_at = sightings[subject]
        reported = fact["current"]
        if reported in PLACES:
            candidates.append(dict(subject=subject, previous=previous, reported=reported,
                                   document=source["subject"], read_at=source["at"], seen_at=seen_at))
    if "prior" in source["reading"]:
        for candidate in candidates:
            candidate["trust"] = source["reading"]["prior"]
    differences = [c for c in candidates if c["previous"] != c["reported"]]
    # No tie-break by document order when multiple discrepancies compete.
    if len(differences) == 1:
        return dict(differences[0], status="noticed", spent=0.0)
    if not differences and len(candidates) == 1:
        return dict(candidates[0], status="aligned", spent=0.0)
    return None


async def available(db: Journal, uid: str) -> bool:
    head = (await db.availability_heads([uid])).get(uid)
    if not head:
        return True
    entry = await db.get_memory_entry(db.scope, head)
    event = await db.resolve_original(entry["source"]) if entry else None
    return bool(event and event.get("availability") == dict(event_id=uid, available=True))


async def advance(core: AutonomousCore, original: Row, record: Row, memory: Row, fast: Row, now: datetime,
                  opportunity: Row, *, sleeping: bool) -> Row:
    """Only a plan surviving a later heartbeat can open its named location."""
    history = original["competition"]["history"]
    action = history[-1]
    state = action["verification"]
    room, db = core.room, core._db

    async def save(status: str, reason: str, **extra: Any) -> Row:
        state.update(status=status, reason=reason, at=now.isoformat(), **extra)
        await db.save_inspection(record["scene"], original)
        return view(state, debit=extra.get("spent", 0.0))

    if room is None or room.room_id != original["room"]:
        return await save("cancelled", "context_changed")
    read_at = datetime.fromisoformat(action["at"])
    if now >= read_at + REST:
        return await save("cancelled", "expired")
    if now < read_at + timedelta(minutes=1):
        return view(dict(state, status="waiting", reason="pending"))
    peer = await db.peer_scene(0, record["first"])
    if (not peer or peer[0] != original["competition"]["sources"][0]
            or not await available(db, peer[0])):
        return await save("cancelled", "context_changed")
    basis = await verify(core, original, record, memory, fast, now, opportunity, sleeping=sleeping)
    if "status" in basis:
        if basis["status"] == "waiting":
            return view(dict(state, status="waiting", reason=basis["reason"]))
        return await save("cancelled", basis["reason"])
    source = await _verified(db, peer[0], peer[1], basis["scene_at"])
    if (not source or source[1].get("place") != basis["scene_place"]
            or source[1].get("objects") != peer[2] or peer[1] <= basis["since"]):
        return await save("cancelled", "incomplete")
    reports = await content.knowledge(db, room.room_id, now)
    if (not reports or reports.locations.get(state["subject"]) != state["reported"]
            or not any(f["scene"] == record["scene"] and f["at"] == action["at"]
                       and f["document"] == action["subject"] and f["subject"] == state["subject"]
                       for f in reports.history)):
        return await save("cancelled", "incomplete")
    evidence = notice(history)
    if not evidence or any(evidence[k] != state.get(k) for k in evidence if k != "status"):
        return await save("cancelled", "context_changed")
    for item in history:
        if item["subject"] not in (state["document"], state["subject"]):
            continue
        place = original["hint"] if item["subject"] == record["subject"] else basis["scene_place"]
        if (item["place"] != place or read_at < datetime.fromisoformat(item["at"])
                or (item["subject"] != record["subject"] and item["subject"] not in peer[2])):
            return await save("cancelled", "incomplete")
    # Apply the existing exploration threshold and real price again, even after a plan.
    gain = round(max(0.0, _readiness(fast["state"], {}) - 0.45), 8)
    if "trust" in state:
        gain = reliability.weigh(gain, state["trust"])
    quote = await price(core, fast, now, INSPECT_COST)
    if quote is None:
        waiting = dict(state, status="waiting", reason="insufficient_reserve", gain=gain)
        waiting.pop("cost", None)
        return view(waiting)
    budget, before, after, cost = quote
    if gain <= cost:
        return await save("declined", "too_costly", gain=gain, cost=cost)
    if state["status"] != "planned":
        return await save("planned", "discrepancy", gain=gain, cost=cost, planned_at=now.isoformat())
    planned = datetime.fromisoformat(state["planned_at"])
    if planned <= read_at:
        return await save("cancelled", "incomplete")
    if now < planned + timedelta(minutes=1):
        return view(dict(state, status="waiting", reason="pending"))
    seen = list(room.inspect(state["reported"]))
    found = state["subject"] in seen
    debit = round(before - after, 8)
    await core._brain.homeostasis.save_state(db.scope, budget)
    receipt = dict(place=state["reported"], seen=seen, before=before, after=after, at=now.isoformat())
    if "trust" in state:
        reading = action["reading"]
        receipt.update(source_id=reading["source_id"], message_id=reading["message_id"])
        result = reliability.updated(state["trust"], found)
        state["trust"] = dict(state["trust"], after=result["probability"])
    return await save("confirmed" if found else "absent", "observed", spent=debit, receipt=receipt, gain=gain, cost=cost)
