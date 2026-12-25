"""Derive a location hypothesis from prior observations without rewriting the original report."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from ..revisit import REST
from .room import PLACES
from .significance import _verified
from .store import Journal

Row = dict[str, Any]


def _observations(item: Row, subject: str, scene_place: str | None, start: datetime, end: datetime) -> list[Row]:
    """Reject an incomplete or inconsistent episode as a whole. A plan never counts as a visit."""
    places = {scene_place}
    visits: list[Row] = []
    total = 0.0
    for v in item["visits"]:
        place, seen = v["place"], v["seen"]
        planned, observed = datetime.fromisoformat(v["planned_at"]), datetime.fromisoformat(v["at"])
        if (place not in PLACES or place in places or not start <= planned < observed <= end
                or not isinstance(seen, list) or not all(isinstance(obj, str) for obj in seen)
                or not 0 <= v["after"] < v["before"] <= 1 or (visits and visits[-1]["found"])):
            return []
        places.add(place)
        visits.append(dict(place=place, found=subject in seen))
        start = observed
        total += round(v["before"] - v["after"], 8)
    if (not visits or visits[0]["place"] != item["hint"] or round(total, 8) != item["spent"]
            or visits[-1]["found"] != (item["status"] == "found")):
        return []
    return visits


def observations(item: Row, subject: str, scene_place: str | None, start: datetime, end: datetime) -> list[Row]:
    """Each pass is paid and ordered separately. A pending plan has no evidential weight."""
    try:
        first = _observations(item, subject, scene_place, start, end)
        retry = item.get("retry")
        if not first or not retry:
            return first
        exhausted_at = datetime.fromisoformat(item["at"])
        if (item["status"] != "exhausted" or retry["hint"] != item["hint"] or retry["subject"] != subject
                or {v["place"] for v in first} != set(PLACES) - {scene_place}
                or exhausted_at < datetime.fromisoformat(item["visits"][-1]["at"])):
            return []
        if not retry.get("visits"):
            return first if retry["spent"] == 0 and retry["status"] != "found" else []
        second = _observations(retry, subject, scene_place, exhausted_at + REST, end)
        route = [v["place"] for v in first]
        if not second or [v["place"] for v in second] != route[:len(second)]:
            return []
        return first + second
    except (KeyError, TypeError, ValueError):
        return []


async def recall(db: Journal, subject: str, room: str, source: str, original: str, since: int,
                 before: int, excluded: str | None, at: datetime) -> Row:
    history: list[Row] = []
    episodes: list[str] = []
    preferred: str | None = original
    for uid, first, item, signal in await db.previous_inspections(room, subject, since, before):
        revision = item.get("revision")
        if (not signal or item.get("scene") != uid or not isinstance(revision, int)
                or not first < revision < before):
            return {}
        scene = await _verified(db, uid, first, at)
        absent = await _verified(db, signal, revision, at)
        if (not scene or subject not in scene[1].get("objects", []) or not absent
                or absent[1].get("availability") != dict(event_id=uid, available=False)):
            return {}
        start = datetime.fromisoformat(absent[0]["source"]["occurred_at"])
        visits = observations(item, subject, scene[1].get("place"), start, at)
        if not visits:
            return {}
        episodes.append(uid)
        history.extend(visits)
        for visit in visits:
            if visit["found"]:
                preferred = visit["place"]
            elif visit["place"] == preferred:
                preferred = None
    if preferred == excluded:
        preferred = None
    reason = "unconfirmed" if preferred is None else "observed" if history else "memory"
    spatial = dict(original=original, preferred=preferred, reason=reason, history=history)
    result: Row = dict(source=source, room=room, spatial=spatial, episodes=episodes)
    if preferred is not None:
        result["place"] = preferred
    return result
