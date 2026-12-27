"""Relationship-local, cue-free reflection. Only a non-reserving heartbeat may write."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from .memory_criteria import calibrated_choice, prune_outcomes
from .memory_desire import advance
from .memory_pause import follow_silence
from .memory_priority import choose
from .reflection import _latest, plan_review
from .state_store import StateStore

Row = dict[str, Any]
REST = timedelta(hours=1)
FOCUS_LIFETIME = timedelta(hours=24)
MAX_KEYS = 8


def remember_key(state: Row, cues: list[str], now: datetime) -> Row:
    """Retain only equality keys, never a proposed target or a proposed appraisal."""
    key = next(k for k in cues if k.startswith("@claim."))
    keys = [k for k in state.get("revisit_keys", []) if k != key]
    return {**state, "revisit_keys": [key, *keys[:MAX_KEYS - 1]], "revisit_at": now.isoformat()}


def _available(entry: Row) -> bool:
    return all(_latest(entry, z).get("meaning_id") for z in ("working", "associative", "semantic"))


async def _select(store: StateStore, scope: str, state: Row, now: datetime) -> tuple[Row, Row | None]:
    """Use the strongest old response, then the most recent basis, from unambiguous pairs."""
    options: list[tuple[float, int, Row, Row]] = []
    result: Row = {"status": "defer", "reason": "no_pair"}
    for key in state["revisit_keys"]:
        # Limit three distinguishes a unique pair from a longer, ambiguous history.
        found = await store.find_memory_entries(scope, [key], limit=3)
        if len(found) != 2:
            if len(found) > 2:
                result = {"status": "defer", "reason": "ambiguous"}
            continue
        basis, original = found  # Indexed by descending dialogue revision.
        if not _available(original) or not _available(basis):
            result = {"status": "defer", "reason": "inactive"}
            continue
        signs = [_latest(e, "working").get("claim_negative") for e in (original, basis)]
        if None in signs or signs[0] == signs[1]:
            result = {"status": "keep", "reason": "no_contradiction"}
            continue
        revision = basis["source"]["revision"]
        if revision <= state.get("reflection_basis_revision", 0):
            result = {"status": "defer", "reason": "prior_basis"}
            continue
        # Search results contain the last version per zone. Load the complete original
        # for the history checks and append sequence inside the same CAS attempt.
        entry = await store.get_memory_entry(scope, original["source"]["source_id"])
        if not entry:
            continue
        result, note = plan_review(entry, basis, now, route="revisit", strength=1.0)
        if note:
            options.append((abs(result["before"]), revision, result, note))
    if not options:
        return result, None
    _, _, detail, note = max(options, key=lambda x: x[:2])
    return {**detail, "eligible": len(options)}, note


async def revisit(
    store: StateStore, scope: str, now: datetime, *, mood: Row | None = None, priority: bool = False,
    criteria: bool = False, pause: bool = False, timing: bool = False, habit: bool = False, preference: bool = False, values: bool = False,
) -> Row:
    """At most one revision per quiet pass. Recheck the dialogue on every CAS miss."""
    for _ in range(8):
        state = await store.get_expectation_state(scope) or {}
        pending = bool(state.get("revisit_keys"))
        if (not pending and not (mood is not None and state.get("private_desires"))
                and not state.get("private_silence")):
            return {"status": "idle"}
        dialogue = await store.get_dialogue_state(scope) or {}
        times = [state.get("revisit_at"), dialogue.get("last_user_at"), dialogue.get("last_proactive_at")]
        if dialogue.get("last_reply_id"):
            stamp = dialogue.get("_memory_signals", {}).get("reply", {}).get("recorded_at")
            if not stamp:
                return {"status": "defer", "reason": "unknown_reply_time"}
            times.append(stamp)
        if not any(times) or now - max(datetime.fromisoformat(t) for t in times if t) < REST:
            return {"status": "defer", "reason": "recent_activity"}
        if pending:
            detail, note = await _select(store, scope, state, now)
            payload = {k: v for k, v in state.items() if k not in {"revisit_keys", "revisit_at", "revisit_focus"}}
        else:
            detail, note, payload = {"status": "idle"}, None, dict(state)
        if not pause and payload.get("private_silence"):
            payload.pop("private_silence")
        if mood is not None:
            records, summary = await advance(store, scope, state, note, mood, now, priority=priority)
            detail["desire"] = summary
            if records != state.get("private_desires", []):
                payload["private_desires"] = records
                prune_outcomes(payload, records)
            if not priority or summary.get("reason") != "clock_before_record":
                payload.pop("private_priority", None)
            if not criteria or note or summary["status"] == "defer":
                if summary.get("reason") != "clock_before_record":
                    payload.pop("private_comparison", None)
            if (not pause or note or summary["status"] == "defer") and summary.get("reason") != "clock_before_record":
                payload.pop("private_wait", None)
            if priority:
                if note or summary["status"] == "defer":
                    # A new review takes the whole pass. No stale focus is carried forward.
                    reason = "review_in_progress" if note else summary["reason"]
                    detail["priority"] = {"status": "defer", "reason": reason}
                else:
                    if criteria:
                        choice = await calibrated_choice(
                            store, scope, state, payload, records, dialogue["revision"], now,
                            pause=pause, timing=timing, habit=habit, preference=preference, values=values,
                        )
                        if pause:
                            choice["pause"]["silence"] = await follow_silence(store, scope, payload, dialogue, now)
                    else:
                        choice = choose(records)
                    detail["priority"] = choice
                    if choice["selected"] is not None:
                        payload["private_priority"] = choice["selected"]
            if not pending and payload == state:
                if ((await store.get_expectation_state(scope) or {}).get("rev") != state["rev"]
                        or (await store.get_dialogue_state(scope) or {}).get("revision") != dialogue["revision"]):
                    continue
                detail["desire_revision"] = state["rev"]
                return detail
        if note:
            payload["reflection_basis_revision"] = note["reflection"]["basis_revision"]
            payload["revisit_focus"] = {
                "source_id": note["source_id"], "basis_source_id": note["basis_source_id"],
                "recorded_at": note["recorded_at"], "dialogue_revision": dialogue["revision"],
            }
        if await store.commit_expectation_state(
            scope, payload, expected_rev=state["rev"], expected_dialogue_revision=dialogue["revision"],
            memory_notes=[note] if note else [],
        ):
            if mood is not None:
                detail["desire_revision"] = state["rev"] + 1
            return detail
    return {"status": "defer", "reason": "concurrent_change"}


async def focus(store: StateStore, scope: str, packet: Row, dialogue: Row | None, now: datetime) -> Row:
    """A private decision input, never an extra working-memory item for the language model."""
    reading: Row = packet["reappraisal"]
    if reading["status"] not in {"ready", "no_cue"} or not dialogue:
        return reading
    state = await store.get_expectation_state(scope) or {}
    mark = state.get("revisit_focus")
    if (not mark or mark["dialogue_revision"] != dialogue.get("revision")
            or state.get("rev") != packet["revision"]):
        return reading
    since = datetime.fromisoformat(mark["recorded_at"])
    if not since <= now < since + FOCUS_LIFETIME:
        return reading
    sid, bid = mark["source_id"], mark["basis_source_id"]
    entries = await store.find_memory_entries(scope, (), limit=2, source_ids=[sid, bid])
    if len(entries) != 2 or not all(_available(entry) for entry in entries):
        return reading
    by_id = {entry["source"]["source_id"]: entry for entry in entries}
    note = _latest(by_id[sid], "emotional")
    basis = _latest(by_id[bid], "emotional")
    if (note.get("interpretation_id") != "auto.reflect.v1.revisit" or note.get("basis_source_id") != bid
            or note.get("recorded_at") != mark["recorded_at"] or (basis and basis["version"] != 1)):
        return reading
    # No stale private input on an intervening withdrawal or reset.
    if (await store.get_expectation_state(scope) or {}).get("rev") != packet["revision"]:
        return reading
    if reading["status"] == "ready":
        if not any(e["source_id"] == sid and e["version"] == note["version"] for e in reading["events"]):
            return reading
    else:
        source = by_id[sid]["source"]
        event = {
            "source_id": sid, "event_id": source["event_id"], "source_revision": source["revision"],
            "version": note["version"], "basis_source_id": bid, "occurred_at": source["occurred_at"],
            "kind": source["kind"], "known_at": note["recorded_at"], "valence": note["valence"],
        }
        reading = {"status": "ready", "events": [event], "basis_only": [bid], "private_revisit": True}
    return {**reading, "revisited": {"source_id": sid, "previous": note["reflection"]["previous"],
                                    "since": mark["recorded_at"], "expires_at": (since + FOCUS_LIFETIME).isoformat()}}
