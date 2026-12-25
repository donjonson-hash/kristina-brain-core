"""One bounded local search per tick, with separate opportunity and outcome evidence."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from ..routing import active_zones
from .impulse import _available, _matches
from .store import Journal

Row = dict[str, Any]
INTERVAL = timedelta(minutes=15)
FRESHNESS = timedelta(minutes=15)
MIN_READINESS = 0.30


def _planned(key: str, d: Row) -> bool:
    return bool(d.get("status") == "intend" and d.get("expectation_id") == key and d.get("plan") == {
        "kind": "check_outcome", "when": "linked_observation",
        "source_id": d["source_id"], "expectation_id": key,
    })


async def _observation(db: Journal, sid: str, now: datetime) -> tuple[Row, Row] | None:
    entry = await db.get_memory_entry(db.scope, sid)
    if not entry or "working" not in active_zones(entry):
        return None
    src = entry["source"]
    if src["kind"] != "observed" or datetime.fromisoformat(src["occurred_at"]) > now:
        return None
    original = await db.resolve_original(src)
    if not original or original.get("type") != "lab_observation":
        return None
    return src, original


async def _finish(db: Journal, old: Row, state: Row, now: datetime) -> Row:
    """Observe an existing resolution exactly once. Never resolve or retrain here."""
    key = old["expectation_id"]
    closed = dict(status="closed", reason="withdrawn", source_id=old["source_id"], expectation_id=key, changed=True)
    matches = [h for h in state.get("history", []) if h["expectation_id"] == key and _matches(old, h)]
    if len(matches) != 1 or matches[0]["outcome"] != "occurred":
        return closed
    event = matches[0]
    origin = event.get("outcome_origin", {})
    if (origin.get("kind") != "observed" or not origin.get("source_id")
            or old["revision"] <= state.get("scene_cleared_at", 0) or not await _available(db, old, now)):
        return dict(closed, reason="unavailable")
    seen = await _observation(db, origin["source_id"], now)
    if seen:
        src, original = seen
        if (src["event_id"] == event["outcome_event_id"] and original.get("resolves") == key
                and src["revision"] == event["outcome_revision"] > old["revision"]
                and datetime.fromisoformat(src["occurred_at"]) >= datetime.fromisoformat(old["decided_at"])):
            return dict(closed, status="confirmed", reason="resolved", outcome_event_id=src["event_id"],
                        outcome_source_id=src["source_id"])
    return dict(closed, reason="unavailable")


async def _inspect(db: Journal, plan: Row, head: str | None, now: datetime) -> tuple[str, datetime | None]:
    if not head:
        return "no_match", None
    seen = await _observation(db, head, now)
    if not seen:
        return "unavailable", None
    src, original = seen
    signal = original.get("availability")
    if (signal != {"event_id": plan["event_id"], "available": True} or src["revision"] <= plan["revision"]):
        return "unavailable", None
    until = datetime.fromisoformat(src["occurred_at"]) + FRESHNESS
    return ("available", until) if now < until else ("expired", None)


async def seek(db: Journal, previous: Row, memory: Row, fast: Row, now: datetime) -> Row:
    """Compare plans before and after this heartbeat, including closures while asleep."""
    active = {k: d for k, d in (await db.private_intentions()).items() if _planned(k, d)}
    old = {k: d for k, d in previous.items() if _planned(k, d)}
    saved = await db.search_state()
    if not (old or active or saved):
        return dict(status="idle", reason="no_plan", changed=False)
    state = await db.get_expectation_state(db.scope) or {}
    pending = {p["expectation_id"]: p for p in state.get("pending", [])}
    plans = {k: d for k, d in active.items() if k in pending and _matches(d, pending[k])}
    finished = [await _finish(db, old[k], state, now) for k in sorted(old.keys() - plans.keys())]
    heads = await db.availability_heads([d["event_id"] for d in plans.values()])
    trace = memory["synaptic"]
    busy = (memory["working"] or state.get("goals", {}).get("active") or trace["status"] in ("partial", "error")
            or (trace["status"] == "defer" and trace.get("reason") != "recent_activity"))
    mood = fast["state"]
    checkpoints: Row = {}
    views: dict[str, Row] = {}
    ready: list[tuple[float, str]] = []
    for key, d in plans.items():
        ref = dict(expectation_id=key, source_id=d["source_id"], decided_at=d["decided_at"])
        prior = saved.get(key, {})
        if prior.get("source_id") != d["source_id"] or prior.get("decided_at") != d["decided_at"]:
            prior = {}
        if prior:
            checkpoints[key] = prior
        head = heads.get(d["event_id"])
        score = round(mood["curiosity"] * mood["energy"] - 0.5 * mood["anxiety"] + d["score"], 6)
        view = dict(ref, status="wait", changed=False, searches=prior.get("searches", 0), score=score)
        views[key] = view
        if prior:
            view.update(searched_at=prior["searched_at"], next_check_at=prior["next_check_at"])
        if old.get(key) != d or now <= datetime.fromisoformat(d["decided_at"]):
            view["reason"] = "fresh_plan"
        elif fast["is_night"]:
            view["reason"] = "night"
        elif busy:
            view["reason"] = "busy"
        elif score < MIN_READINESS:
            view["reason"] = "low_readiness"
        elif prior and head == prior.get("head") and now < datetime.fromisoformat(prior["next_check_at"]):
            view["reason"] = "cooldown"
            if prior.get("found") and head:
                reason, until = await _inspect(db, d, head, now)
                if until:
                    view.update(status="found", reason=reason, candidate_id=head)
                else:
                    view["reason"] = reason
        else:
            view["reason"] = "competing"
            ready.append((score, key))

    chosen = None
    if ready:
        _, key = max(ready)
        d, chosen = plans[key], views[key]
        head = heads.get(d["event_id"])
        reason, until = await _inspect(db, d, head, now)
        chosen.update(status="found" if until else "searched", reason=reason, searched_at=now.isoformat(),
                      next_check_at=(until or now + INTERVAL).isoformat(), searches=chosen["searches"] + 1, changed=True)
        if until:
            chosen["candidate_id"] = head
        checkpoints[key] = dict(chosen, head=head, found=bool(until))
    if saved != checkpoints:
        await db.save_search(checkpoints)
    # Log every closed plan, even if another topic used this tick's search slot.
    if finished:
        lead = max(finished, key=lambda r: r["status"] == "confirmed")
    elif chosen:
        lead = chosen
    elif views:
        lead = max(views.values(), key=lambda r: (r["status"] == "found", r["score"]))
    else:
        lead = dict(status="idle", reason="no_plan", changed=False)
    return dict(lead, topics=[*finished, *views.values()]) if len(finished) + len(views) > 1 else lead
