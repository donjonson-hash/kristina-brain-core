"""Measure the effect of a selected document, keeping private text out of the journal."""
from __future__ import annotations

from datetime import datetime
from math import fsum
from typing import TYPE_CHECKING, Any

from . import semantic
from .return_choice import _readiness
from .significance import _verified

if TYPE_CHECKING:
    from . import AutonomousCore
    from .store import Journal

Row = dict[str, Any]
PUBLIC = ("status", "subject", "expected", "actual", "error", "reaction", "before", "after", "samples", "new", "total",
          "lexical_new", "facts", "replayed")


def view(record: Row, changed: bool) -> Row:
    return dict({k: record[k] for k in PUBLIC if k in record}, changed=changed)


def sentences(text: str) -> list[str]:
    return semantic.parse(text)[0]


async def verified_reading(db: Journal, uid: str, rev: int, action: Row, subject: str, since: int, at: datetime) -> Row | None:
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
    return dict(item, scene=uid)


async def knowledge(db: Journal, room: str, at: datetime) -> semantic.Memory | None:
    since = (await db.get_expectation_state(db.scope) or {}).get("scene_cleared_at", 0)
    memory = semantic.Memory()
    for uid, rev, action in await db.semantic_readings(room, since):
        document = action.get("subject")
        if not isinstance(document, str):
            return None
        item = await verified_reading(db, uid, rev, action, document, since, at)
        if not item:
            return None
        claims = item.get("claims")
        if (not isinstance(claims, list) or not claims
                or any(not isinstance(key, str) or key not in semantic.BY_HASH or key not in item["hashes"] for key in claims)):
            return None
        identity = None
        if "source_id" in item:
            source, message = item["source_id"], item.get("message_id")
            if not isinstance(source, str) or not isinstance(message, str) or not source or not message:
                return None
            identity = source, message
        try:
            facts, replayed = memory.apply(document, claims, identity)
        except ValueError:
            return None
        if not memory.ledger.record(action, at):
            return None
        if facts != item.get("facts") or replayed is not item.get("replayed"):
            return None
        memory.history.extend(dict(fact, document=document, scene=uid, at=action["at"]) for fact in facts)
    return memory


async def priors(db: Journal, room: str, subject: str, since: int, before: int, at: datetime) -> list[Row] | None:
    history = []
    for uid, rev, action in await db.past_readings(room, subject, since, before):
        item = await verified_reading(db, uid, rev, action, subject, since, at)
        if not item:
            return None
        history.append(item)
    return history


def estimate(base: float, history: list[Row]) -> float:
    """One prior observation from the existing decision model, then one vote per real reading."""
    return round((base + fsum(r["actual"] for r in history)) / (1 + len(history)), 8)


async def evaluate(core: AutonomousCore, subject: str, expected: float, history: list[Row], mood: Row, anchor: float) -> Row:
    """Called only for the winner of a paid, successful observation, within the heartbeat transaction."""
    assert core.room is not None
    parts, claims, other = semantic.parse(core.room.read(subject) or "")
    if not parts:
        return dict(status="unavailable", subject=subject)
    known = {digest for item in history for digest in item["hashes"]}
    new = lexical_new = len(set(parts) - known)
    report: Row = {}
    if claims:
        memory = await knowledge(core._db, core.room.room_id, core._brain.clock.now_utc())
        if memory is None:
            return dict(status="unavailable", subject=subject)
        doc = next(d for d in core.room.documents if d.subject == subject)
        identity = None
        if doc.source_id and doc.message_id:
            identity = doc.source_id, doc.message_id
            report.update(source_id=doc.source_id, message_id=doc.message_id, trust_version=32, prior=memory.ledger.score(doc.source_id))
        try:
            facts, replayed = memory.apply(subject, claims, identity)
        except ValueError:
            return dict(status="unavailable", subject=subject)
        new = len(other - known) + sum(f["status"] in ("new", "changed") for f in facts)
        report.update(facts=facts, claims=claims, replayed=replayed, lexical_new=lexical_new)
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
                new=new, total=len(parts), hashes=sorted(set(parts)), **report)
