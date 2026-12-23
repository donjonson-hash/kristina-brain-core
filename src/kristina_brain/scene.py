"""Per-observer scene facts. Names group candidates, never identify an encounter."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any, get_args
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .episodes import capture, tags
from .expectations import ExpectationConflict, ExpectationMemory, _anchor, _validate_ids
from .provenance import ObservationKind, projection

Row = dict[str, Any]
Triple = tuple[str, str, str]
_EVIDENCE = ("observed", "confirmed")
_SOURCES = get_args(ObservationKind)
_MAX_FACTS = 128
_MAX_LEADS = 32
_MAX_EPISODES = 128
_MAX_EPISODE_FACTS = 16
_FIELDS = {"subject", "relation", "value"}
_PAIR_PLACE = ("pair", "place")


def _validate_timezone(zone: str) -> None:
    # Accept a region, never a host-relative "localtime", abbreviation or free-form offset.
    if not isinstance(zone, str) or len(zone) > 96 or not re.fullmatch(
        r"UTC|[A-Za-z]+(?:/[A-Za-z0-9_+-]+)+", zone
    ) or zone.startswith(("posix/", "right/")):
        raise ValueError("agent_timezone must be an IANA time zone")
    try:
        ZoneInfo(zone)
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise ValueError("unknown agent_timezone") from exc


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


def prepare(facts: list[dict[str, str | None]], *, authoritative: bool) -> list[Row]:
    if not isinstance(facts, list) or not 1 <= len(facts) <= 16:
        raise ValueError("facts must contain 1 to 16 records")
    for item in facts:
        _validate_fact(item, correction=authoritative)
    batch: list[Row] = sorted((dict(row) for row in facts), key=_slot)
    if len({_slot(row) for row in batch}) != len(batch):
        raise ValueError("duplicate subject and relation in one observation")
    return batch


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
    result = {"facts": facts, "aliases": aliases, "leads": scene.get("leads", [])}
    if "agent_timezone" in scene:
        result["agent_timezone"] = scene["agent_timezone"]
    return result


class SceneMemory:
    """Store one atomic observation per turn in the same revision as the planner."""

    def __init__(self, memory: ExpectationMemory) -> None:
        self.memory = memory

    async def read(self, scope_id: str) -> Row:
        if not isinstance(scope_id, str) or not scope_id.strip():
            raise ValueError("scope_id must be non-empty")
        return _snapshot(await self.memory.store.get_expectation_state(scope_id) or {})

    async def observe(
        self, scope_id: str, *, event_id: str, source: str, facts: list[dict[str, str | None]],
        cues: list[str] | None = None, episode_id: str | None = None, agent_timezone: str | None = None,
    ) -> Row:
        _validate_ids(event_id=event_id)
        if source not in _SOURCES:
            raise ValueError(f"source must be one of {_SOURCES}")
        authoritative = source in _EVIDENCE
        if episode_id is not None:
            _validate_ids(episode_id=episode_id)
            if not authoritative:
                raise ValueError("past episode evidence must be observed or confirmed")
        batch = prepare(facts, authoritative=authoritative)
        slots = {_slot(row) for row in batch}
        labels = tags(cues)
        # Retain the 1.16 signature for retries of observations without optional cues.
        request: list[Any] = [source, batch, labels] if labels else [source, batch]
        if episode_id is not None:
            request.append({"episode_id": episode_id})
        place = next((row for row in batch if _slot(row) == _PAIR_PLACE), None)
        if agent_timezone is not None:
            if not authoritative or episode_id is not None or not place or place["value"] is None:
                raise ValueError("agent_timezone requires a verified current pair/place fact")
            _validate_timezone(agent_timezone)
            request.append({"agent_timezone": agent_timezone})
        signature = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()

        def apply(state: Row, dialogue: Mapping[str, Any]) -> bool:
            revision = _anchor(dialogue, event_id)
            inbound = int(dialogue.get("last_user_revision", revision))
            if inbound <= state.get("scene_cleared_at", 0):
                raise ExpectationConflict("scene memory was cleared, ingest a new observation")
            if state.get("untyped_revision") == inbound:
                raise ExpectationConflict("record scene origin before using the turn as evidence")
            link = projection(state, "observation", event_id, inbound, source)
            scene = state.get("scene", {})
            if event_id == scene.get("event_id"):
                if scene["request"] == signature:
                    return False
                raise ExpectationConflict("this event already has a different scene observation")
            history = state.get("goals", {}).get("history", [])
            if history and history[-1]["event_id"] == event_id:
                raise ExpectationConflict("record scene facts before deciding on the same event")

            # An encounter has its own slots. A new observation about the past
            # never moves a visitor or changes an action's present prerequisites.
            past = dict(state.get("past", {}))
            target = scene if episode_id is None else past.get(episode_id, {})
            current = {_slot(row): row for row in target.get("facts", [])}
            old_place = current.get(_PAIR_PLACE)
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
                    **link,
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

            capacity = _MAX_FACTS if episode_id is None else _MAX_EPISODE_FACTS
            if len(current) > capacity:
                raise ExpectationConflict("scene capacity reached, retract obsolete facts first")
            ids = {row["event_id"] for row in current.values()}
            index = {key: value for key, value in target.get("cues", {}).items() if key in ids}
            if labels and event_id in ids:
                index[event_id] = labels
            updated = {"facts": [current[key] for key in sorted(current)], "cues": index}
            if episode_id is not None:
                if current:
                    past[episode_id] = {**updated, "revision": inbound}
                    if len(past) > _MAX_EPISODES:
                        oldest = min(past, key=lambda key: (past[key]["revision"], key))
                        del past[oldest]
                else:
                    past.pop(episode_id, None)
                state["past"] = past
            else:
                scene = {**scene, **updated}
                if authoritative:
                    leads = [row for row in leads if _slot(row) not in slots]
                    if place is not None:
                        if agent_timezone is not None:
                            if scene.get("agent_timezone") not in (None, agent_timezone) and "replaces" not in place:
                                raise ExpectationConflict("changing a confirmed time zone requires replaces")
                            scene["agent_timezone"] = agent_timezone
                        elif not old_place or place["value"] != old_place["value"] or "replaces" in place:
                            # Retraction or a new place without a known zone clears the old override.
                            scene.pop("agent_timezone", None)
                else:
                    capture(state, event_id=event_id, revision=inbound, source=source, cues=labels, facts=batch, **link)
            state["scene"] = {
                **scene, "leads": leads[-_MAX_LEADS:],
                "indexed_from": scene.get("indexed_from", inbound),
                "event_id": event_id, "request": signature, "origin": source,
            }
            return True

        saved = await self.memory.transact(scope_id, apply)
        return {**_snapshot(saved), "applied": saved["applied"]}
