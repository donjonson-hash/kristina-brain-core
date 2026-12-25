"""Private interest in an unresolved outcome. Never reserve outreach or issue an action."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from ..revisit import FOCUS_LIFETIME
from ..routing import active_zones
from .store import Journal

Row = dict[str, Any]
REVIEW_AFTER = timedelta(minutes=15)
MIN_SHIFT = 0.05


def appraise(mood: Row, prediction: float) -> Row:
    """Experimental, dimensionless priorities. Fatigue alone cannot extinguish curiosity."""
    curiosity, energy, anxiety = (mood[k] for k in ("curiosity", "energy", "anxiety"))
    uncertainty = 1.0 - abs(2 * prediction - 1.0)
    interest = round(curiosity * uncertainty, 6)
    readiness = round((energy + 1 - anxiety) / 2, 6)
    score = round(interest * readiness, 6)
    if interest < 0.20:
        status, reason = "release", "low_interest"
    elif score >= 0.40:
        status, reason = "wish", "interest"
    else:
        status, reason = "hold", "uncertainty"
    return dict(status=status, reason=reason, score=score, interest=interest, readiness=readiness,
                inputs=dict(curiosity=curiosity, energy=energy, anxiety=anxiety, prediction=prediction))


def _matches(ref: Row, pending: Row) -> bool:
    origin = pending.get("source_origin") or {}
    return bool(origin.get("kind") == "observed" and origin.get("source_id") == ref["source_id"]
                and pending["source_event_id"] == ref["event_id"]
                and pending["source_revision"] == ref["revision"])


async def _available(db: Journal, ref: Row, now: datetime) -> bool:
    entry = await db.get_memory_entry(db.scope, ref["source_id"])
    if not entry or "working" not in active_zones(entry):
        return False
    src = entry["source"]
    if (src["kind"] != "observed" or src["revision"] != ref["revision"]
            or src["event_id"] != ref["event_id"] or datetime.fromisoformat(src["occurred_at"]) > now):
        return False
    original = await db.resolve_original(src)
    return bool(original and original.get("type") == "lab_observation"
                and original.get("expectation", ref["expectation_id"]) == ref["expectation_id"])


async def _bind(db: Journal, trace: Row, state: Row, pending: dict[str, Row],
                now: datetime, seq: int | None, at: datetime) -> tuple[Row | None, str]:
    """The lead, its actual origin and a unique pending forecast must all agree."""
    selected = trace.get("selected") or {}
    if trace.get("status") != "selected" or trace.get("index_truncated") is not False:
        return None, "partial"
    if "pending" not in selected.get("reasons", []):
        return None, "no_recall"
    if (trace.get("working_sources") != [selected.get("source_id")]
            or selected not in trace.get("proposals", []) or not selected.get("event_id")):
        return None, "partial"
    dialogue = await db.get_dialogue_state(db.scope) or {}
    if (not dialogue.get("last_user_event_id") or not timedelta(0) <= now - at < FOCUS_LIFETIME
            or trace.get("version") != 1 or trace.get("revision") != state.get("rev", 0)
            or trace.get("dialogue_revision") != dialogue.get("revision")
            or trace.get("last_event") != dialogue.get("last_user_event_id")
            or selected.get("revision", 0) <= state.get("scene_cleared_at", 0)
            or not await db.considered(dialogue["revision"], dialogue["last_user_event_id"])):
        return None, "stale"
    matches = [p for p in pending.values() if _matches(selected, p)]
    if len(matches) != 1:
        return None, "stale"
    ref = dict(source_id=selected["source_id"], event_id=selected["event_id"], revision=selected["revision"],
               expectation_id=matches[0]["expectation_id"], recalled_seq=seq, recalled_at=at.isoformat(),
               subject="learn_outcome", evaluations=0)
    if not await _available(db, ref, now):
        return None, "unavailable"
    return ref, ""


async def advance_interest(db: Journal, memory: Row, fast: Row, now: datetime, seq: int | None) -> Row:
    """Advance once inside the same transaction as the heartbeat and its attention checkpoint."""
    trace = memory["synaptic"]
    state = await db.get_expectation_state(db.scope) or {}
    pending = {p["expectation_id"]: p for p in state.get("pending", [])}
    saved = await db.impulse_state()
    records = dict(saved or {})
    closed: Row | None = None
    for key, old in list(records.items()):
        # Retirement also applies during sleep. A reused ID cannot inherit a previous desire.
        if key not in pending or not _matches(old, pending[key]) or old["revision"] <= state.get("scene_cleared_at", 0):
            reason = "resolved" if any(_matches(old, h) and h["expectation_id"] == key
                                       for h in state.get("history", [])) else "stale"
        elif not await _available(db, old, now):
            reason = "unavailable"
        else:
            continue
        closed = dict(records.pop(key), status="closed", reason=reason, changed=True)

    blocked = trace.get("reason") in {"night", "busy", "recent_activity"} or trace["status"] in {"error", "defer"}
    previous = None
    if saved is None and not blocked and not trace.get("selected") and trace.get("reason") == "already_considered":
        previous = await db.previous_choice()

    fresh: Row | None = None
    reason = "no_recall"
    if not blocked and (previous or trace.get("selected")):
        fresh, reason = await _bind(
            db, previous["trace"] if previous else trace, state, pending, now,
            previous["seq"] if previous else seq, datetime.fromisoformat(previous["at"]) if previous else now,
        )
    if fresh:
        records.setdefault(fresh["expectation_id"], fresh)

    changed: Row | None = None
    if not blocked:
        for key, record in records.items():
            if record["evaluations"]:
                if record["status"] != "hold" or now - datetime.fromisoformat(record["evaluated_at"]) < REVIEW_AFTER:
                    continue
                if all(abs(fast["state"][k] - record["inputs"][k]) < MIN_SHIFT
                       for k in ("curiosity", "energy", "anxiety")):
                    continue
            result = appraise(fast["state"], pending[key]["prediction"])
            updated = dict(record, **result, evaluated_at=now.isoformat(), evaluations=record["evaluations"] + 1)
            records[key] = updated
            changed = dict(updated, changed=True)

    # An empty committed map distinguishes a completed upgrade from a still-deferred first look.
    if (saved is not None and saved != records) or (saved is None and not blocked):
        await db.save_impulses(records)
    if changed is not None:
        return changed
    if closed is not None:
        return closed
    if records:
        latest = max(records.values(), key=lambda r: r["evaluated_at"])
        return dict(latest, changed=False)
    if blocked:
        return dict(status="defer", reason=trace.get("reason") or "busy", changed=False)
    return dict(status="idle", reason=reason, changed=False)
