"""Measure the effect of a selected document, keeping private text out of the journal."""
from __future__ import annotations

import hashlib
import re
from datetime import datetime
from math import fsum
from typing import TYPE_CHECKING, Any

from .return_choice import _readiness
from .significance import _verified

if TYPE_CHECKING:
    from . import AutonomousCore
    from .store import Journal

Row = dict[str, Any]
PUBLIC = ("status", "subject", "expected", "actual", "error", "reaction", "before", "after", "samples", "new", "total")


def view(record: Row, changed: bool) -> Row:
    return dict({k: record[k] for k in PUBLIC if k in record}, changed=changed)


def sentences(text: str) -> list[str]:
    """Case and punctuation do not make a sentence new. No semantic inference."""
    result = []
    for part in re.split(r"[.!?…\n]+", text):
        words = re.findall(r"[^\W_]+", part.casefold())
        if words:
            result.append(hashlib.sha256(" ".join(words).encode()).hexdigest())
    return result


async def priors(db: Journal, room: str, subject: str, since: int, before: int, at: datetime) -> list[Row] | None:
    history = []
    for uid, rev, action in await db.past_readings(room, subject, since, before):
        try:
            item = action["reading"]
            source = await _verified(db, uid, rev, at)
            if source and subject not in source[1].get("objects", []):
                peer = await db.peer_scene(since, rev)
                prior = await _verified(db, peer[0], peer[1], at) if peer else None
                if not prior or subject not in prior[1].get("objects", []):
                    return None
            if (not source or not action["observed"] or action["debit"] <= 0
                    or not datetime.fromisoformat(action["planned_at"]) < datetime.fromisoformat(action["at"]) <= at
                    or item["subject"] != subject or item["status"] != "evaluated"
                    or action["forecast"] != item["expected"] or not -1 <= item["actual"] <= 1
                    or item["error"] != round(item["actual"] - item["expected"], 8)
                    or item["actual"] != round(item["readiness_after"] - item["readiness_before"], 8)
                    or not item["hashes"] or not all(isinstance(x, str) and len(x) == 64 for x in item["hashes"])):
                return None
        except (KeyError, TypeError, ValueError):
            return None
        history.append(dict(item, scene=uid))
    return history


def estimate(base: float, history: list[Row]) -> float:
    """One prior observation from the existing decision model, then one vote per real reading."""
    return round((base + fsum(r["actual"] for r in history)) / (1 + len(history)), 8)


async def evaluate(core: AutonomousCore, subject: str, expected: float, history: list[Row], mood: Row, anchor: float) -> Row:
    """Called only for the winner of a paid, successful observation, within the heartbeat transaction."""
    assert core.room is not None
    parts = sentences(core.room.read(subject) or "")
    if not parts:
        return dict(status="unavailable", subject=subject)
    known = {digest for item in history for digest in item["hashes"]}
    new = len(set(parts) - known)
    contrast = 2 * new / len(parts) - 1
    reaction = "curiosity" if contrast > 0 else "frustration" if contrast < 0 else "neutral"
    initial = _readiness(mood, {})
    final = initial
    if contrast:
        effect = await core._brain.emotions.evolve(core._scope, reaction=reaction, intensity=abs(contrast))
        final = _readiness(effect["state"], {})
    actual = round(final - initial, 8)
    error = round(actual - expected, 8)
    recent = [*history[-7:], dict(actual=actual)]
    return dict(status="evaluated", subject=subject, expected=expected, actual=actual, error=error,
                before=expected, after=estimate(anchor, recent), samples=len(recent),
                readiness_before=initial, readiness_after=final, reaction=reaction,
                new=new, total=len(parts), hashes=sorted(set(parts)))
