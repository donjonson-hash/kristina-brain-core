"""Private records of a declined proposal and of unresolved attention. Never a send rule."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from .dialogue import dialogue_proactive_block_reason
from .memory_desire import _eligible, _key
from .outreach import attempts
from .reflection import _latest
from .state_store import ProactiveContactStore, StateStore

Row = dict[str, Any]
WINDOW = timedelta(hours=24)


async def _entry(store: StateStore, scope: str, sid: str) -> Row | None:
    rows = await store.find_memory_entries(scope, (), source_ids=[sid], limit=1)
    return rows[0] if rows else None


def _anchor(entry: Row, at: datetime, *, allow_neutral: bool = False) -> str | None:
    note = _latest(entry, "emotional")
    if not _eligible(entry, at) or not _key(entry, "@claim."):
        return None
    if (note or not allow_neutral) and (not note.get("meaning_id") or note.get("version") != 1
                                       or note.get("router_version") != 1):
        return None
    return _key(entry, "@subject.")


async def register_decline(
    store: StateStore, scope: str, affect: str, now: datetime, memory: Row, dialogue_rev: int, limit: int,
) -> Row:
    """Recheck the opportunity under the same lock as a reservation. Never claim it."""
    reading = memory["reappraisal"]
    events = reading["events"]
    if (len(events) != 1 or events[0]["version"] != 1
            or reading["without"].get(events[0]["source_id"]) != "proceed"):
        return {"status": "untracked", "reason": "no_unique_origin"}
    if not isinstance(store, ProactiveContactStore):
        return {"status": "untracked", "reason": "no_transaction"}
    sid = events[0]["source_id"]
    async with store.ingest_transaction(scope, affect):
        state = await store.get_expectation_state(scope) or {}
        dialogue = await store.get_dialogue_state(scope) or {}
        if state.get("rev") != memory["revision"] or dialogue.get("revision") != dialogue_rev:
            return {"status": "untracked", "reason": "changed_revision"}
        schedule = await store.get_proactive_schedule(scope)
        if (dialogue_proactive_block_reason(dialogue, now) or attempts(schedule, now) >= limit
                or (schedule.next_opportunity_at and schedule.next_opportunity_at > now)):
            return {"status": "blocked", "reason": "unavailable"}
        entry = await _entry(store, scope, sid)
        if not entry or not _anchor(entry, now):
            return {"status": "untracked", "reason": "unsupported_source"}
        episodes = state.get("private_silence", [])
        pending = episodes[-1] if episodes else None
        if pending and pending["revision"] == dialogue_rev:
            return {"status": "already_recorded", "at": pending["at"]}
        if pending and pending["status"] == "waiting":
            return {"status": "untracked", "reason": "previous_interval_pending"}
        episode = {"status": "waiting", "origin": sid, "revision": dialogue_rev, "at": now.isoformat()}
        if not await store.commit_expectation_state(
            scope, {**state, "private_silence": [*episodes[-7:], episode]}, expected_rev=state["rev"],
            expected_dialogue_revision=dialogue_rev,
        ):
            return {"status": "untracked", "reason": "concurrent_change"}
        memory["revision"] += 1
        return {"status": "declined", "at": episode["at"], "alternative": "unknown"}


async def follow_silence(
    store: StateStore, scope: str, payload: Row, dialogue: Row, now: datetime,
) -> Row:
    """Observe only the next anchored turn. Neither no return nor a return is a reward."""
    episodes = payload.get("private_silence", [])
    if not episodes:
        return {"status": "none"}
    if now < datetime.fromisoformat(episodes[-1]["at"]):
        return {"status": "defer"}
    head = payload.get("source_heads", {}).get("observation", {})
    ids = {e["origin"] for e in episodes} | {e["next"] for e in episodes if "next" in e}
    if episodes[-1]["status"] == "waiting" and head:
        ids.add(head["source_id"])
    entries = await store.find_memory_entries(scope, (), source_ids=sorted(ids), limit=len(ids))
    index = {e["source"]["source_id"]: e for e in entries}
    retained = []
    for episode in episodes:
        origin = index.get(episode["origin"])
        if origin and (topic := _anchor(origin, now)):
            retained.append(await _review(store, scope, dialogue, now, head, episode, origin, topic, index))
    if not retained:
        payload.pop("private_silence")
        return {"status": "invalidated"}
    payload["private_silence"] = retained
    if retained[-1]["at"] != episodes[-1]["at"]:
        return {"status": "invalidated"}
    return {**retained[-1], "alternative": "unknown",
            "observed_returns": sum(e["status"] == "topic_returned" for e in retained)}


async def _review(
    store: StateStore, scope: str, dialogue: Row, now: datetime, head: Row, episode: Row,
    original: Row, topic: str, index: dict[str, Row],
) -> Row:
    since = datetime.fromisoformat(episode["at"])
    if episode["status"] == "waiting":
        if head.get("revision", 0) > episode["revision"]:
            episode = {**episode, "status": "unknown"}
            if head["revision"] == episode["revision"] + 1:
                episode["next"] = head["source_id"]
        elif now - since >= WINDOW or dialogue["revision"] > episode["revision"] + 1 or (
            dialogue["revision"] > episode["revision"] and dialogue.get("last_reply_id")
        ):
            episode = {**episode, "status": "unknown"}
    if "next" in episode:
        nxt = index.get(episode["next"])
        if episode["status"] != "topic_returned":
            # A newer delivery makes the interval ambiguous. A reservation alone is not a delivery.
            if not isinstance(store, ProactiveContactStore):
                return episode
            delivered = await store.get_proactive_contact(scope, delivered_only=True)
            if delivered and (not delivered.delivered_at or delivered.delivered_at >= since):
                nxt = None
        when = datetime.fromisoformat(nxt["source"]["occurred_at"]) if nxt else since
        if (nxt and since < when <= min(now, since + WINDOW) and _anchor(nxt, now, allow_neutral=True) == topic
                and _key(nxt, "@claim.") != _key(original, "@claim.")):
            episode = {**episode, "status": "topic_returned", "observed_at": when.isoformat(),
                       "appraisal": _latest(nxt, "emotional").get("valence")}
        else:
            episode = {k: v for k, v in episode.items() if k not in ("next", "observed_at", "appraisal")}
            episode["status"] = "unknown"
    return episode
