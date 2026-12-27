"""A neutral absence can prompt one self-selected, budgeted lookup in local spatial memory."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from ..homeostasis import NeurotransmitterPool, OpKind, ScopeHomeostasisState
from ..neuro import NeuromodulatorField
from ..revisit import FOCUS_LIFETIME, REST
from .mock import Observation
from .return_choice import compare
from .significance import _candidate, _verified
from .spatial import recall
from .store import Journal

if TYPE_CHECKING:
    from . import AutonomousCore

Row = dict[str, Any]
LOOKUP_COST = 0.05
PUBLIC = ("status", "reason", "subject", "gain", "cost", "spent", "before", "after", "place")


async def note_absence(db: Journal, event: Observation, now: datetime) -> None:
    """Register a fact only. The host may not pick a target, place, reward or urgency."""
    if not event.availability or event.availability.available or event.cues or event.reaction != "neutral" or event.intensity:
        return
    uid = event.availability.event_id
    scene = await db.object_scene(uid)
    previous = await db.object_search()
    if (not scene or len(scene["objects"]) < 2 or not await db.latest_scene_is(uid, scene["revision"])
            or previous.get("scene") == uid):
        return
    entry = await db.get_memory_entry(db.scope, "mock." + event.id)
    if entry:
        if previous:
            original = await db.inspection(previous["scene"])
            pending = original.get("retry", {})
            if pending.get("status") in ("pending", "planned", "miss"):
                pending.update(status="cancelled", reason="scene_changed", at=now.isoformat())
                pending.pop("next_place", None)
                await db.save_inspection(previous["scene"], original)
        await db.save_object_search(dict(scene=uid, first=scene["revision"], signal=event.id,
                                         revision=entry["source"]["revision"], at=now.isoformat(),
                                         status="waiting", reason="rest", spent=0.0))


def _view(record: Row, changed: bool = False) -> Row:
    return dict({k: record[k] for k in PUBLIC if k in record}, changed=changed,
                debited=record["spent"] if changed else 0.0)


async def _save(db: Journal, record: Row, status: str, reason: str, **details: Any) -> Row:
    updated = dict(record, status=status, reason=reason, **details)
    await db.save_object_search(updated)
    return _view(updated, True)


async def _lookup(db: Journal, subject: str, since: int, record: Row, place: str | None, at: datetime, room: str | None = None) -> Row:
    hint = await db.prior_place(subject, since, record["first"], place)
    if hint:
        uid, revision = hint
        prior = await _verified(db, uid, revision, at)
        head = (await db.availability_heads([uid])).get(uid)
        if head:
            entry = await db.get_memory_entry(db.scope, head)
            latest = await db.resolve_original(entry["source"]) if entry else None
            if not latest or latest.get("availability") != dict(event_id=uid, available=True):
                return {}
        if (prior and subject in prior[1].get("objects", []) and prior[1].get("place")
                and prior[1]["place"] != place):
            original = prior[1]["place"]
            if room is None:
                return dict(place=original, source=uid)
            return await recall(db, subject, room, uid, original, revision, record["first"], place, at)
    return {}


async def advance(core: AutonomousCore, memory: Row, fast: Row, now: datetime,
                  opportunity: Row, *, sleeping: bool) -> Row:
    db, brain = core._db, core._brain
    record = await db.object_search()
    if not record:
        return dict(status="idle", changed=False, spent=0.0, debited=0.0)
    uid, first = record["scene"], record["first"]
    latest = await db.latest_scene_is(uid, first)
    state = await db.get_expectation_state(db.scope) or {}
    since = state.get("scene_cleared_at", 0)
    head = (await db.availability_heads([uid])).get(uid)
    if record["status"] not in ("waiting", "planned"):
        if latest and since < first and (record["status"] == "cancelled" or head == "mock." + record["signal"]):
            return _view(record)
        return dict(status="idle", changed=False, spent=0.0, debited=0.0)
    result = await assess(db, record, memory, fast, now, opportunity, sleeping=sleeping, context=(latest, state, head))
    if result.get("status") == "waiting":
        return _view(dict(record, **result))
    if "status" in result:
        return await _save(db, record, result["status"], result["reason"])
    subject, gain, basis = result["subject"], result["gain"], result["basis"]
    quote = await price(core, fast, now, LOOKUP_COST)
    if quote is None:
        return await _save(db, record, "abstain", "insufficient_reserve", subject=subject, gain=gain)
    budget, before, after, cost = quote
    fields = dict(subject=subject, gain=gain, cost=cost, basis=basis)
    if gain <= cost:
        return await _save(db, record, "abstain", "too_costly", **fields)
    if record["status"] != "planned":
        return await _save(db, record, "planned", "preference", planned_at=now.isoformat(), **fields)
    hint = await _lookup(db, subject, since, record, result["scene_place"], result["scene_at"],
                         core.room.room_id if core.room else None)
    await brain.homeostasis.save_state(db.scope, budget)
    reason = "remembered_place" if "place" in hint else "unconfirmed" if hint else "no_trace"
    return await _save(db, record, "searched", reason,
                       spent=round(before - after, 8), before=before, after=after, **fields, **hint)


async def assess(db: Journal, record: Row, memory: Row, fast: Row, now: datetime,
                 opportunity: Row, *, sleeping: bool, context: tuple[bool, Row, str | None] | None = None) -> Row:
    """Shared, read-only validation for the memory lookup and any subsequent room inspection."""
    uid, first = record["scene"], record["first"]
    if context is None:
        latest = await db.latest_scene_is(uid, first)
        state = await db.get_expectation_state(db.scope) or {}
        head = (await db.availability_heads([uid])).get(uid)
    else:
        latest, state, head = context
    since = state.get("scene_cleared_at", 0)

    def failure(status: str, reason: str) -> Row:
        return dict(status=status, reason=reason)

    if not latest or head != "mock." + record["signal"]:
        return failure("cancelled", "scene_changed")
    at = datetime.fromisoformat(record["at"])
    if now >= at + FOCUS_LIFETIME:
        return failure("cancelled", "expired")
    scene = await db.object_scene(uid)
    seen = await _verified(db, uid, first, at)
    signal = await _verified(db, record["signal"], record["revision"], now)
    if (not scene or not seen or not signal or not since < first < record["revision"]
            or seen[1].get("objects") != scene["objects"]
            or signal[1].get("availability") != dict(event_id=uid, available=False)
            or datetime.fromisoformat(signal[0]["source"]["occurred_at"]) != at):
        return failure("cancelled", "incomplete")

    def wait(reason: str) -> Row:
        return failure("waiting", reason)

    if sleeping or fast["is_night"]:
        return wait("night")
    dialogue = await db.get_dialogue_state(db.scope) or {}
    quiet_since = max([at] + [datetime.fromisoformat(dialogue[k]) for k in ("last_user_at", "last_proactive_at")
                              if dialogue.get(k)])
    if now < quiet_since + REST:
        return wait("rest")
    if (memory["working"] or state.get("goals", {}).get("active")
            or memory["synaptic"]["status"] in ("partial", "error", "defer")
            or any(t["status"] in ("searched", "found") for t in opportunity.get("topics", [opportunity]))):
        return wait("busy")
    mood = fast["state"]
    if mood["energy"] * (1 - mood["anxiety"]) < 0.15:
        return wait("low_readiness")
    if record["status"] == "planned" and now < datetime.fromisoformat(record["planned_at"]) + timedelta(minutes=1):
        return wait("pending")

    options = []
    for obj in scene["objects"]:
        candidate = await _candidate(db, obj, since, first, now)
        if not candidate:
            return failure("cancelled", "incomplete")
        options.append(candidate)
    comparison = await compare(db, options, mood, first, now)
    if not comparison:
        return failure("abstain", "incomplete")
    subject = comparison["decision"][2]
    if not subject:
        return failure("abstain", "no_preference")
    basis = [e["outcome"] for c in options for e in c["evidence"]]
    if record["status"] in ("planned", "searched") and (subject != record["subject"] or basis != record["basis"]):
        return failure("cancelled", "incomplete")
    return dict(subject=subject, gain=comparison["gain"], basis=basis, since=since,
                scene_place=seen[1].get("place"), scene_at=datetime.fromisoformat(seen[0]["source"]["occurred_at"]))


async def price(core: AutonomousCore, fast: Row, now: datetime, nominal: float) -> tuple[ScopeHomeostasisState, float, float, float] | None:
    db, brain = core._db, core._brain
    # This is a private copy. Discard it unless a lookup actually executes.
    budget = await brain.homeostasis.load_state(db.scope)
    modes = await brain.modes.snapshot_readonly(db.scope, at=now)
    nt = budget.nt_override or NeurotransmitterPool.from_mapping(NeuromodulatorField.from_brain_state(fast, modes).to_dict())
    before = budget.energy.v_cognitive
    allowed, _ = budget.energy.gate_and_consume(OpKind.COGNITIVE_SYNTH, nominal, nt, budget.priors.synaptic_entropy())
    if not allowed:
        return None
    after = budget.energy.v_cognitive
    cost = round((1 - after) ** 2 - (1 - before) ** 2, 8)
    return budget, before, after, cost
