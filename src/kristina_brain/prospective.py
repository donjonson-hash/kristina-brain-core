"""Recall an agent's stated intentions when their time and scene conditions hold.

A reminder is neither a command nor evidence of success. It lives in the
observer's memory revision and never reserves a background execution slot.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from datetime import UTC, datetime

from .clock import ClockProvider, SystemClock
from .episodes import tags
from .expectations import ExpectationConflict, ExpectationMemory, _anchor, _validate_ids
from .goals import _integer
from .provenance import projection
from .scene import Row, evidence_index, requirements

_MAX_PENDING = 32
_HISTORY = 64


def _utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("a timezone-aware datetime is required")
    try:
        return value.astimezone(UTC)
    except OverflowError as exc:
        raise ValueError("datetime is outside the UTC range") from exc


def has_prospect(state: Row, reply_id: str) -> bool:
    """A reply already annotated as an intention cannot be recast as a dream."""
    records = state.get("prospects", {})
    return any(row["reply_id"] == reply_id for key in ("pending", "history") for row in records.get(key, []))


def ready_prospects(state: Row, *, now: datetime, tick: int | None) -> Iterator[Row]:
    """Project only currently eligible reminders from the caller's read-only snapshot."""
    pending = state.get("prospects", {}).get("pending", [])
    if not pending:
        return
    current = _utc(now)
    verified = evidence_index(state)
    for item in pending:
        if item["not_before"] is not None and current < datetime.fromisoformat(item["not_before"]):
            continue
        threshold = item["not_before_tick"]
        if threshold is not None and (tick is None or tick < threshold):
            continue
        if not all(tuple(fact) in verified for fact in item["requires"]):
            continue
        yield {
            "zone": "prospective", "source": "intention", "channel": "reply",
            "intention_id": item["intention_id"], "event_id": item["reply_id"],
            "revision": item["revision"], "topic": item["topic"], "cues": list(item["cues"]),
            **({"source_id": item["source_id"]} if "source_id" in item else {}),
        }


class ProspectiveMemory:
    def __init__(self, memory: ExpectationMemory, clock: ClockProvider | None = None) -> None:
        self.memory = memory
        self.clock = clock or SystemClock()

    async def remember(
        self,
        scope_id: str,
        *,
        intention_id: str,
        reply_id: str,
        topic: str,
        target: Row,
        cues: list[str] | None = None,
        not_before: datetime | None = None,
        not_before_tick: int | None = None,
        requires: list[Row] | None = None,
    ) -> Row:
        _validate_ids(intention_id=intention_id, reply_id=reply_id, topic=topic)
        if not_before is not None and not_before_tick is not None:
            raise ValueError("choose one clock for an intention")
        if not_before_tick is not None:
            _integer(not_before_tick, "not_before_tick")
        conditions = requirements(requires) if requires is not None else ()
        if not_before is None and not_before_tick is None and not conditions:
            raise ValueError("an intention needs a time, tick or current scene requirement")
        # Canonical JSON values keep retries stable across restarts and time zones.
        request: Row = {
            "intention_id": intention_id, "reply_id": reply_id, "topic": topic,
            "target": list(requirements([target])[0]), "cues": sorted({topic, *tags(cues)}),
            "not_before": _utc(not_before).isoformat() if not_before is not None else None,
            "not_before_tick": not_before_tick, "requires": [list(fact) for fact in conditions],
        }

        def apply(state: Row, dialogue: Mapping[str, object]) -> bool:
            records = state.get("prospects", {})
            pending, history = records.get("pending", []), records.get("history", [])
            for previous in pending + history:
                if previous["intention_id"] == intention_id:
                    if all(previous[key] == value for key, value in request.items()):
                        return False
                    raise ExpectationConflict("intention_id already used for a different intention")
            revision = dialogue.get("revision", 0)
            if (dialogue.get("last_reply_id") != reply_id or not isinstance(revision, int)
                    or revision <= state.get("scene_cleared_at", 0)):
                raise ExpectationConflict("intention requires the latest accepted reply after reset")
            journal = state.get("episodes", {})
            for key in ("recent", "archive"):
                if any(row["channel"] == "reply" and row["event_id"] == reply_id for row in journal.get(key, [])):
                    raise ExpectationConflict("a dream cannot establish an intention")
            if len(pending) >= _MAX_PENDING:
                raise ExpectationConflict("intention capacity reached for this scope")
            link = projection(state, "reply", reply_id, revision, "statement")
            state["prospects"] = {"pending": [*pending, {**request, **link, "revision": revision}], "history": history}
            return True

        saved = await self.memory.transact(scope_id, apply, plan_at=self.clock.now_utc())
        return {"applied": saved["applied"]}

    async def resolve(self, scope_id: str, *, intention_id: str, event_id: str, outcome: str) -> Row:
        _validate_ids(intention_id=intention_id, event_id=event_id)
        if outcome not in ("completed", "withdrawn"):
            raise ValueError("outcome must be completed or withdrawn")

        def apply(state: Row, dialogue: Mapping[str, object]) -> bool:
            records = state.get("prospects", {})
            pending, history = records.get("pending", []), records.get("history", [])
            for previous in history:
                if previous["intention_id"] == intention_id:
                    if previous["outcome_event_id"] == event_id and previous["outcome"] == outcome:
                        return False
                    raise ExpectationConflict("intention already resolved")
            item = next((row for row in pending if row["intention_id"] == intention_id), None)
            if item is None:
                raise ExpectationConflict("no pending intention with this id")
            _anchor(dialogue, event_id)
            # Assistant turns advance the dialogue, but cannot certify a later observation.
            inbound = dialogue.get("last_user_revision", 0)
            if not isinstance(inbound, int) or inbound <= item["revision"]:
                raise ExpectationConflict("resolution requires a later incoming observation")
            if outcome == "completed" and not any(
                fact["event_id"] == event_id and fact["revision"] == inbound
                and [fact["subject"], fact["relation"], fact["value"]] == item["target"]
                for fact in state.get("scene", {}).get("facts", [])
            ):
                raise ExpectationConflict("the current observation must confirm the target in the live scene")
            resolved = {**item, "outcome": outcome, "outcome_event_id": event_id, "outcome_revision": inbound}
            evidence = state.get("source_heads", {}).get("observation", {})
            if evidence.get("event_id") == event_id and evidence["revision"] == inbound:
                if evidence["kind"] not in {"observed", "confirmed", "reported"}:
                    raise ExpectationConflict("a speculative source cannot resolve an intention")
                resolved["outcome_source_id"] = evidence["source_id"]
            state["prospects"] = {
                "pending": [row for row in pending if row["intention_id"] != intention_id],
                "history": [*history, resolved][-_HISTORY:],
            }
            return True

        saved = await self.memory.transact(scope_id, apply)
        return {"applied": saved["applied"]}
