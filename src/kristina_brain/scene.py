"""Per-observer scene facts. Names group candidates, never identify an encounter."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from .expectations import ExpectationConflict, ExpectationMemory, _anchor, _validate_ids

Row = dict[str, Any]
Triple = tuple[str, str, str]
_EVIDENCE = ("observed", "confirmed")
_SOURCES = (*_EVIDENCE, "reported", "hypothesis", "dream")
_MAX_FACTS = 128
_MAX_LEADS = 32
_FIELDS = {"subject", "relation", "value"}


def _validate_fact(row: Row, *, correction: bool = False) -> None:
    if not isinstance(row, dict) or not (set(row) == _FIELDS or (correction and set(row) == _FIELDS | {"replaces"})):
        raise ValueError("expected subject, relation and value, with replaces only for a correction")
    _validate_ids(subject=row["subject"], relation=row["relation"])
    if "replaces" in row:
        _validate_ids(replaces=row["replaces"])
        if row["value"] is None:  # Explicit retraction of the cited observation.
            return
    _validate_ids(value=row["value"])


def _slot(row: Row) -> tuple[str, str]:
    return row["subject"], row["relation"]


def requirements(rows: list[Row]) -> tuple[Triple, ...]:
    """Validate conjunctive action prerequisites. A shared name cannot stand in for an ID."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= 8:
        raise ValueError("requires must contain 1 to 8 scene facts")
    for row in rows:
        _validate_fact(row)
        if row["relation"] == "alias":
            raise ValueError("use a confirmed reference or fact instead of an alias requirement")
    if len({_slot(row) for row in rows}) != len(rows):
        raise ValueError("duplicate subject and relation in requires")
    return tuple(sorted((*_slot(row), row["value"]) for row in rows))


def evidence_index(memory: Row) -> dict[Triple, str]:
    """Only the current, verified version of each slot can authorize a method."""
    return {(*_slot(row), row["value"]): row["event_id"] for row in memory.get("scene", {}).get("facts", [])}


def _snapshot(state: Row) -> Row:
    scene = state.get("scene", {})
    facts = scene.get("facts", [])
    aliases: dict[str, list[str]] = {}
    for row in facts:  # Stored in stable subject order.
        if row["relation"] == "alias":
            aliases.setdefault(row["value"], []).append(row["subject"])
    return {"facts": facts, "aliases": aliases, "leads": scene.get("leads", [])}


class SceneMemory:
    """Store one atomic observation per turn in the same revision as the planner."""

    def __init__(self, memory: ExpectationMemory) -> None:
        self.memory = memory

    async def read(self, scope_id: str) -> Row:
        if not isinstance(scope_id, str) or not scope_id.strip():
            raise ValueError("scope_id must be non-empty")
        return _snapshot(await self.memory.store.get_expectation_state(scope_id) or {})

    async def observe(self, scope_id: str, *, event_id: str, source: str, facts: list[dict[str, str | None]]) -> Row:
        _validate_ids(event_id=event_id)
        if source not in _SOURCES:
            raise ValueError(f"source must be one of {_SOURCES}")
        if not isinstance(facts, list) or not 1 <= len(facts) <= 16:
            raise ValueError("facts must contain 1 to 16 records")
        authoritative = source in _EVIDENCE
        for item in facts:
            _validate_fact(item, correction=authoritative)
        batch = sorted((dict(row) for row in facts), key=_slot)
        slots = {_slot(row) for row in batch}
        if len(slots) != len(batch):
            raise ValueError("duplicate subject and relation in one observation")
        signature = hashlib.sha256(json.dumps([source, batch], sort_keys=True).encode()).hexdigest()

        def apply(state: Row, dialogue: Mapping[str, Any]) -> bool:
            revision = _anchor(dialogue, event_id)
            inbound = int(dialogue.get("last_user_revision", revision))
            if inbound <= state.get("scene_cleared_at", 0):
                raise ExpectationConflict("scene memory was cleared, ingest a new observation")
            scene = state.get("scene", {})
            if event_id == scene.get("event_id"):
                if scene["request"] == signature:
                    return False
                raise ExpectationConflict("this event already has a different scene observation")
            history = state.get("goals", {}).get("history", [])
            if history and history[-1]["event_id"] == event_id:
                raise ExpectationConflict("record scene facts before deciding on the same event")

            current = {_slot(row): row for row in scene.get("facts", [])}
            leads = list(scene.get("leads", []))
            for item in batch:
                slot = _slot(item)
                record = {
                    "subject": item["subject"],
                    "relation": item["relation"],
                    "value": item["value"],
                    "source": source,
                    "event_id": event_id,
                    "revision": inbound,
                }
                if not authoritative:
                    leads.append(record)
                    continue
                previous = current.get(slot)
                if "replaces" in item:
                    if not previous or previous["event_id"] != item["replaces"]:
                        raise ExpectationConflict("replaces must cite the current fact for this subject and relation")
                elif previous and previous["value"] != item["value"]:
                    raise ExpectationConflict("changing a confirmed fact requires replaces")
                if item["value"] is None:
                    del current[slot]
                else:
                    current[slot] = record

            if len(current) > _MAX_FACTS:
                raise ExpectationConflict("scene capacity reached, retract obsolete facts first")
            if authoritative:
                leads = [row for row in leads if _slot(row) not in slots]
            state["scene"] = {
                "facts": [current[key] for key in sorted(current)],
                "leads": leads[-_MAX_LEADS:],
                "event_id": event_id,
                "request": signature,
            }
            return True

        saved = await self.memory.transact(scope_id, apply)
        return {**_snapshot(saved), "applied": saved["applied"]}
