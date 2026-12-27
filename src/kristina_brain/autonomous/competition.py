"""Compare a pending search with grounded alternatives before allowing a single paid observation."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from ..revisit import REST
from . import content, retry, verification
from .inspection import INSPECT_COST, verify
from .object_search import price
from .return_choice import _readiness, compare
from .room import PLACES
from .significance import _candidate, _verified
from .spatial import observations

if TYPE_CHECKING:
    from . import AutonomousCore
    from .store import Journal

Row = dict[str, Any]
PUBLIC = ("status", "reason", "selected", "deferred", "options", "spent", "observed")
PLANS = {"planned", "revised"}


def select(options: list[Row]) -> tuple[str | None, str]:
    """No advantage from position or name. Equal net benefits do not break a tie."""
    scores = {o["subject"]: round(o["gain"] - o["cost"], 8) for o in options}
    best = max(scores.values(), default=0.0)
    if best <= 0:
        return None, "too_costly"
    leaders = [obj for obj, score in scores.items() if score == best]
    return (leaders[0], "preference") if len(leaders) == 1 else (None, "tie")


async def alternatives(db: Journal, record: Row, peer: tuple[str, int, list[str]], basis: Row,
                       mood: Row, now: datetime) -> tuple[list[Row], list[str]] | None:
    uid, revision, objects = peer
    source = await _verified(db, uid, revision, basis["scene_at"])
    if (not source or source[1].get("objects") != objects or source[1].get("place") != basis["scene_place"]
            or basis["scene_place"] not in PLACES):
        return None
    if not await verification.available(db, uid):
        return None
    anchor = await _candidate(db, record["subject"], basis["since"], record["first"], now)
    if not anchor:
        return None
    options, sources = [], [uid]
    for obj in sorted(objects):
        candidate = await _candidate(db, obj, basis["since"], record["first"], now)
        if not candidate:
            return None
        if candidate["evidence"]:
            matched = await compare(db, [anchor, candidate], mood, record["first"], now)
            if not matched:
                return None
            gain = matched["view"]["options"][1]["low"]
            sources.extend(e["outcome"] for e in candidate["evidence"])
            kind = "return"
        else:
            # Experimental novelty bonus above the existing exploration threshold.
            gain = round(max(0.0, _readiness(mood, {}) - 0.45), 8)
            kind = "explore"
        options.append(dict(subject=obj, kind=kind, gain=gain))
    return options, sources


async def advance(core: AutonomousCore, memory: Row, fast: Row, now: datetime, opportunity: Row,
                  search: Row, check: Row, *, sleeping: bool) -> tuple[Row, Row] | None:
    room, db = core.room, core._db
    if room is None or check["status"] != "exhausted" or search["status"] != "searched":
        return None
    record = await db.object_search()
    scene, target = record["scene"], record["subject"]
    original = await db.inspection(scene)
    pending = original.get("retry")
    if not pending:
        return None
    state = original.get("competition", {})
    elapsed = now - datetime.fromisoformat(original["at"])
    if not state and (elapsed < REST or pending["status"] != "pending"):
        return None
    previous = state.get("status")
    done = state.get("done", [])
    pending["age_minutes"] = int(elapsed.total_seconds() // 60)

    def output(data: Row, debit: float = 0.0) -> tuple[Row, Row]:
        view = dict({k: data[k] for k in PUBLIC if k in data}, debited=debit)
        history = data.get("history", [])
        if data["status"] in PLANS:
            projected = next(o["gain"] for o in data["options"] if o["subject"] == data["selected"])
            view["content"] = dict(status="pending", subject=data["selected"], expected=projected, changed=False)
        if data["status"] == "chosen" and history:
            last = history[-1]
            result = last.get("reading") or dict(status="unavailable", subject=last["subject"])
            view["content"] = content.view(result, debit > 0)
            if "verification" in last:
                view["verification"] = verification.view(last["verification"])
        follow = pending if pending["status"] in retry.FINAL else dict(pending, status="waiting", reason="competition")
        return view, retry._view(follow)

    async def save(status: str, reason: str, *, debit: float = 0.0, **fields: Any) -> tuple[Row, Row]:
        result = dict(status=status, reason=reason, at=now.isoformat(), done=done, spent=debit,
                      selected=None, deferred=[], options=[], history=state.get("history", []))
        result.update(fields)
        if status in ("cancelled", "abstain") and pending["status"] not in retry.FINAL:
            pending.update(status="cancelled" if status == "cancelled" else "released", reason=reason, at=now.isoformat())
        await db.save_inspection(scene, dict(original, competition=result))
        return output(result, debit)

    if previous in ("cancelled", "abstain"):
        return output(state)
    if pending["status"] == "cancelled":
        return await save("cancelled", "context_changed")
    if previous == "chosen":
        report = state["history"][-1].get("verification", {})
        if report.get("status") in verification.ACTIVE:
            progress = await verification.advance(core, original, record, memory, fast, now, opportunity, sleeping=sleeping)
            if progress.get("reason") != "expired":
                view, follow = output(state)
                view["verification"] = progress
                return view, follow
        if not state["deferred"] or now - datetime.fromisoformat(state["at"]) < REST:
            return output(state)
    context = await db.get_expectation_state(db.scope) or {}
    peer = await db.peer_scene(context.get("scene_cleared_at", 0), record["first"])
    current = await db.object_scene(scene)
    if not peer or not current or set(peer[2]).intersection(current["objects"]):
        return await save("cancelled", "context_changed") if state else None
    basis = await verify(core, original, record, memory, fast, now, opportunity, sleeping=sleeping)
    if basis.get("status") == "waiting":
        return output(dict(status="waiting", reason=basis["reason"], deferred=state.get("deferred", [])))
    if "status" in basis:
        return await save("cancelled", basis["reason"])
    evidence = observations(original, target, basis["scene_place"], datetime.fromisoformat(record["at"]), now)
    candidates = await alternatives(db, record, peer, basis, fast["state"], now)
    if candidates is None and not state:
        return None
    if not evidence or not candidates:
        return await save("cancelled", "incomplete")
    options, sources = candidates
    if state and state["sources"] != sources:
        return await save("cancelled", "context_changed")
    if target not in done:
        options.append(dict(subject=target, kind="retry", gain=retry.discounted(basis["gain"], elapsed, 0)))
    options = [o for o in options if o["subject"] not in done]
    readings = {}
    anchors = {}
    for option in options:
        subject = option["subject"]
        prior = await content.priors(db, room.room_id, subject, basis["since"], record["first"], basis["scene_at"])
        if prior is None:
            return await save("cancelled", "incomplete")
        readings[subject] = prior
        anchors[subject] = option["gain"]
        if prior:
            option["gain"] = content.estimate(option["gain"], prior)
            if option["kind"] == "explore":
                option["kind"] = "return"
    refs = {s: [r["scene"] for r in rows] for s, rows in readings.items() if rows}
    if previous in PLANS and refs != state.get("reading_refs", {}):
        return await save("cancelled", "context_changed")
    subjects = [o["subject"] for o in options]
    quote = await price(core, fast, now, INSPECT_COST)
    if quote is None:
        return output(dict(status="waiting", reason="insufficient_reserve", options=options, deferred=subjects))
    budget, before, after, cost = quote
    for option in options:
        option["cost"] = cost
    selected, reason = select(options)
    details: Row = dict(options=options, selected=selected, sources=sources, reading_refs=refs,
                        deferred=[s for s in subjects if s != selected])
    if not selected:
        details["deferred"] = []
        return await save("abstain", reason, **details)
    if previous not in PLANS:
        return await save("planned", reason, **details)
    if selected != state["selected"]:
        return await save("revised", "changed", **details)
    if now < datetime.fromisoformat(state["at"]) + timedelta(minutes=1):
        return output(dict(state, status="waiting", reason="pending"))

    place = original["hint"] if selected == target else basis["scene_place"]
    forecast = next(o["gain"] for o in options if o["subject"] == selected)
    seen = list(room.inspect(place))
    observed = selected in seen
    debit = round(before - after, 8)
    await core._brain.homeostasis.save_state(db.scope, budget)
    if selected == target:
        visit = dict(place=place, seen=seen, planned_at=state["at"], at=now.isoformat(), before=before, after=after)
        pending.update(status="found" if observed else "released", reason="observed" if observed else "single_check",
                       spent=debit, visits=[visit], at=now.isoformat())
    done = [*done, selected]
    action: Row = dict(subject=selected, at=now.isoformat(), planned_at=state["at"], place=place,
                       observed=observed, debit=debit, forecast=forecast)
    if observed:
        result = await content.evaluate(core, selected, forecast, readings[selected], fast["state"], anchors[selected])
        if result["status"] == "evaluated":
            action["reading"] = result
    history = [*state.get("history", []), action]
    if report := verification.notice(history):
        action["verification"] = report
    return await save("chosen", reason, debit=debit, observed=observed, history=history, **details)
