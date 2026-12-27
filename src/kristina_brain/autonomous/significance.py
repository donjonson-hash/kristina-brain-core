"""Private attention to neutral objects, learned only from preceding linked episodes."""
from __future__ import annotations

from datetime import datetime
from math import fsum
from typing import Any

from ..memory_coordinator import INDEX_LIMIT
from ..routing import active_zones, enrich
from .store import Journal
from .valuation import checked

Row = dict[str, Any]


async def _verified(db: Journal, uid: str, revision: int, now: datetime) -> tuple[Row, Row] | None:
    entry = await db.get_memory_entry(db.scope, "mock." + uid)
    if not entry or "working" not in active_zones(entry):
        return None
    src = entry["source"]
    if (src["kind"] != "observed" or src["event_id"] != uid or src["revision"] != revision
            or datetime.fromisoformat(src["occurred_at"]) > now):
        return None
    original = await db.resolve_original(src)
    if not original or original.get("type") != "lab_observation":
        return None
    return entry, original


async def subject_of(db: Journal, uid: str, now: datetime) -> str:
    scene = await db.object_scene(uid)
    state = await db.get_expectation_state(db.scope) or {}
    if scene and len(scene["objects"]) == 1 and scene["revision"] > state.get("scene_cleared_at", 0):
        seen = await _verified(db, uid, scene["revision"], now)
        if seen and seen[1].get("objects") == scene["objects"]:
            return str(scene["objects"][0])
    raise ValueError("A consequence requires a verified single-object presentation")


async def latest_valuation(db: Journal, now: datetime) -> Row:
    record = await db.contact_record()
    if not record:
        return dict(status="idle")
    scene = await db.object_scene(record["scene"])
    state = await db.get_expectation_state(db.scope) or {}
    if not scene or scene["revision"] <= state.get("scene_cleared_at", 0):
        return dict(status="idle")
    a = await _verified(db, record["scene"], scene["revision"], now)
    b = await _verified(db, record["outcome"], record["revision"], now)
    if not a or not b or a[1].get("objects") != [record["object_id"]] or "contact_turns" not in b[1]:
        return dict(status="unavailable")
    return checked(record, b[1], record["object_id"], record["revision"]) or dict(status="unavailable")


async def verified_pair(
    db: Journal, subject: str, start: str, end: str, first: int, last: int, now: datetime,
) -> tuple[Row, Row, datetime] | None:
    """Validate both sources and their order before recall or forward projection."""
    a = await _verified(db, start, first, now)
    b = await _verified(db, end, last, now)
    if (not a or not b or first >= last or a[1].get("objects") != [subject]
            or b[1].get("consequence_of") != start
            or datetime.fromisoformat(a[0]["source"]["occurred_at"]) > datetime.fromisoformat(b[0]["source"]["occurred_at"])):
        return None
    return b[0], b[1], datetime.fromisoformat(a[0]["source"]["occurred_at"])


async def _candidate(db: Journal, subject: str, since: int, before: int, now: datetime) -> Row | None:
    # Equal window per object. Never let an unrelated object's activity evict its peers.
    history = await db.consequences(subject, since, before, INDEX_LIMIT)
    evidence: list[Row] = []
    measured_history = False
    for start, end, first, last in history:
        b = await verified_pair(db, subject, start, end, first, last, now)
        if not b:
            return None
        if "contact_turns" in b[1]:
            measured_history = True
            measured = checked(await db.contact_record(end), b[1], subject, last)
            if not measured:
                return None
            if measured["status"] == "measured":
                evidence.append(dict(scene=start, outcome=end, valence=measured["value"], basis=measured["model"]))
            continue
        notes = [n for n in b[0]["interpretations"] if n["zone"] == "emotional"]
        value = 0.0
        if notes:
            note = notes[-1]
            if (not note.get("meaning_id") or note.get("valence") is None
                    or datetime.fromisoformat(note["recorded_at"]) > now):
                return None
            value = note["valence"]
        elif b[1]["reaction"] != "neutral":
            return None
        evidence.append(dict(scene=start, outcome=end, valence=value))
    # An externally supplied label cannot reverse a measured history.
    if measured_history:
        evidence = [e for e in evidence if "basis" in e]
        if not evidence:
            return None
    values = [e["valence"] for e in evidence]
    return dict(object_id=subject, positive=sum(v > 0 for v in values), negative=sum(v < 0 for v in values),
                neutral=values.count(0), score=round(fsum(values) / (1 + len(values)), 6), evidence=evidence)


def choose(options: list[Row], mood: Row) -> tuple[str, str, str | None]:
    """One neutral prior. No lexical tie-break and no mood bonus for familiar objects."""
    ready = mood["energy"] * (1 - mood["anxiety"])
    if ready < 0.15:
        return "abstain", "low_readiness", None
    best = max(c["score"] for c in options)
    if best > 0:
        leaders = [c for c in options if c["score"] == best]
        if len(leaders) != 1:
            return "abstain", "tie", None
        return "attend", "experience", leaders[0]["object_id"]
    unknown = [c for c in options if not c["evidence"]]
    if unknown and mood["curiosity"] * ready >= 0.45:
        if len(unknown) == 1:
            return "explore", "novelty", unknown[0]["object_id"]
        return "abstain", "tie", None
    if any(c["positive"] and c["negative"] for c in options):
        return "abstain", "mixed", None
    if any(c["negative"] for c in options):
        return "abstain", "avoid", None
    return "abstain", "no_experience" if unknown else "neutral", None


async def consider_objects(db: Journal, packet: Row, trace: Row, scene: Row, mood: Row, now: datetime, since: int) -> None:
    uid, rev = trace["last_event"], trace["dialogue_revision"]
    partial = dict(status="partial", reason="incomplete", event_id=uid, selected=None, changed=False)
    packet["significance"] = partial
    trace.update(status="partial", reason="incomplete")
    current = await _verified(db, uid, rev, now)
    if not current or rev != scene["revision"] or rev <= since or current[1].get("objects") != scene["objects"]:
        return
    if scene["decision"]:
        packet["significance"] = dict(scene["decision"], changed=False)
        trace.update(status="idle", reason="already_considered")
        return
    options = []
    for subject in scene["objects"]:
        candidate = await _candidate(db, subject, since, rev, now)
        if candidate is None:
            return
        options.append(candidate)
    status, reason, selected = choose(options, mood)
    comparison = None
    if status == "abstain" and reason != "low_readiness" and len(options) > 1:
        from .return_choice import compare

        comparison = await compare(db, options, mood, rev, now)
        if comparison:
            status, reason, selected = comparison["decision"]
    packet["significance"] = dict(status=status, reason=reason, selected=selected, event_id=uid,
                                  changed=True, candidates=options, at=now.isoformat(),
                                  inputs={k: mood[k] for k in ("curiosity", "energy", "anxiety")})
    if comparison:
        packet["significance"]["return_choice"] = comparison["view"]
    trace.update(status="idle", reason="object_abstention", candidates=len(options))
    if not selected:
        return
    # One private working-memory slot for the current observation, with the chosen
    # object explicitly identified even if several objects share the same source.
    entry, original = current
    sid = entry["source"]["source_id"]
    choice = next(c for c in options if c["object_id"] == selected)
    agent = "experience" if status == "attend" else "short_term"
    score = comparison["gain"] if comparison else choice["score"]
    lead = dict(source_id=sid, event_id=uid, revision=rev, agents=[agent], reasons=[reason],
                score=score, object_id=selected)
    row = dict(zone="association", source="observed", source_id=sid, event_id=uid, revision=rev,
               reason=reason, original=original, object_id=selected, evidence=choice["evidence"], cues=[], facts=[])
    enrich(row, entry)
    packet["working"] = [row]
    trace.update(status="selected", reason="attention", selected=lead, proposals=[lead],
                 working_sources=[sid], index_truncated=False)
    packet["attention"]["mode"] = "remember" if status == "attend" else "explore"
    coord = packet["coordination"]
    coord["agents"][agent].update(candidates=len(options), selected=1)
    coord.update(status="complete", selected_sources=[sid], index_searched=True,
                 reflection=dict(action=packet["attention"]["mode"], grounds=[uid]))
