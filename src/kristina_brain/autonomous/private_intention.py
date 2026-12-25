"""A conditional private commitment, independent of the task runner and the body."""
from __future__ import annotations

from datetime import datetime
from math import fsum
from typing import Any

from ..expectations import needs_evidence_review
from ..routing import active_zones
from .impulse import MIN_SHIFT, REVIEW_AFTER, _matches
from .store import Journal

Row = dict[str, Any]
MARGIN = 0.05
SCALES = ("curiosity", "energy", "anxiety")


def _choice(score: float) -> str:
    if score > MARGIN:
        return "intend"
    if score < -MARGIN:
        return "decline"
    return "wish"


def decide(wish: Row, mood: Row, evidence: list[Row], previous: Row | None) -> Row:
    """Experimental attention budget. A decision never counts as evidence of an outcome."""
    benefit = round(wish["score"] * mood["curiosity"], 6)
    cost = round(0.10 + 0.25 * (1 - mood["energy"] + mood["anxiety"]), 6)
    experience = round(0.4 * fsum(e["valence"] for e in evidence) / (1 + len(evidence)), 6)
    continuity = 0.0
    if previous and all(e in evidence for e in previous["evidence"]):
        continuity = {"intend": 0.04, "decline": -0.04, "wish": 0.0}[previous["status"]]
    score = round(benefit - cost + experience + continuity, 6)
    status = _choice(score)
    reasons = {"intend": "worth_following", "wish": "keep_wish", "decline": "disengage"}
    plan = None
    if status == "intend":
        plan = dict(kind="check_outcome", when="linked_observation",
                    expectation_id=wish["expectation_id"], source_id=wish["source_id"])
    return dict(status=status, reason=reasons[status], score=score, benefit=benefit, cost=cost,
                experience=experience, continuity=continuity, evidence=evidence, plan=plan,
                previous=previous["status"] if previous else None,
                without_experience=_choice(round(score - experience, 6)),
                without_previous_choice=_choice(round(score - continuity, 6)),
                inputs={k: mood[k] for k in SCALES}, wish_score=wish["score"])


async def _evidence(db: Journal, state: Row, wish: Row, now: datetime) -> list[Row]:
    """Only validated, distinct outcomes for lab observations sharing an explicit cue."""
    original = await db.original(wish["source_id"])
    cues = set((original or {}).get("cues", []))
    if not cues or needs_evidence_review(state):
        return []
    history = [h for h in state.get("history", []) if h["outcome"] in {"occurred", "did_not_occur"}
               and h["source_revision"] > state.get("scene_cleared_at", 0)
               and h["expectation_id"] != wish["expectation_id"]]
    ids = sorted({h[k]["source_id"] for h in history for k in ("source_origin", "outcome_origin")
                  if h.get(k, {}).get("kind") == "observed" and h[k].get("source_id")})
    if not ids:
        return []
    rows = await db.find_memory_entries(db.scope, (), source_ids=ids, limit=len(ids))
    entries = {r["source"]["source_id"]: r for r in rows
               if "working" in active_zones(r) and r["source"]["kind"] == "observed"
               and datetime.fromisoformat(r["source"]["occurred_at"]) <= now}
    used: set[str] = set()
    evidence = []
    for h in history:
        start = entries.get(h.get("source_origin", {}).get("source_id", ""))
        end = entries.get(h.get("outcome_origin", {}).get("source_id", ""))
        if not start or not end or not cues.intersection(start["cues"]):
            continue
        src, result = start["source"], end["source"]
        if (not _matches(src, h) or h["outcome_origin"]["kind"] != "observed"
                or result["revision"] != h["outcome_revision"] or result["event_id"] != h["outcome_event_id"]
                or result["source_id"] in used or wish["source_id"] in (src["source_id"], result["source_id"])):
            continue
        before, after = await db.resolve_original(src), await db.resolve_original(result)
        if (not before or not after or before.get("expectation") != h["expectation_id"]
                or after.get("resolves") != h["expectation_id"] or not cues.intersection(before.get("cues", []))):
            continue
        # A successful observation may have been unpleasant. Only use the recorded appraisal.
        for note in end["interpretations"]:
            if (note["zone"] == "emotional" and note.get("meaning_id") and note.get("valence") is not None
                    and datetime.fromisoformat(note["recorded_at"]) <= now):
                used.add(result["source_id"])
                evidence.append(dict(source_id=result["source_id"], basis_source_id=src["source_id"],
                                     version=note["version"], valence=note["valence"]))
    return evidence


async def consider_wishes(db: Journal, memory: Row, fast: Row, now: datetime, seq: int | None) -> Row:
    """Run after stage 04 revalidates every impulse in this same SQLite turn."""
    impulses = await db.impulse_state() or {}
    wishes = {k: v for k, v in impulses.items() if v["status"] == "wish" and v["subject"] == "learn_outcome"}
    prior = await db.private_intentions()
    if not wishes and not prior:
        return dict(status="idle", reason="no_wish", changed=False)
    state = await db.get_expectation_state(db.scope) or {}
    pending = {p["expectation_id"]: p for p in state.get("pending", [])}
    trace = memory["synaptic"]
    block = None
    if fast["is_night"]:
        block = "night"
    elif trace["status"] in ("partial", "error"):
        block = "partial"
    elif trace["status"] == "defer" or memory["working"] or state.get("goals", {}).get("active"):
        block = "recent_activity" if trace.get("reason") == "recent_activity" else "busy"
    records: dict[str, Row] = {}
    changes: list[Row] = []
    waiting: list[Row] = []
    for key, old in prior.items():
        current = wishes.get(key)
        if (current and key in pending and _matches(old, pending[key])
                and current["evaluated_at"] == old["wish_at"]):
            records[key] = old
            continue
        outcome = next((h for h in state.get("history", []) if h["expectation_id"] == key and _matches(old, h)), None)
        changes.append(dict(old, status="closed", reason="resolved" if outcome else "unavailable",
                            prior_status=old["status"], outcome_event_id=outcome["outcome_event_id"] if outcome else None,
                            plan=None, closed_at=now.isoformat(), changed=True))

    mood = fast["state"]
    for key, wish in wishes.items():
        if key not in pending or not _matches(wish, pending[key]):
            continue
        old = records.get(key)
        wish_at = datetime.fromisoformat(wish["evaluated_at"])
        ref = dict(expectation_id=key, source_id=wish["source_id"], event_id=wish["event_id"],
                   revision=wish["revision"], recalled_seq=wish.get("recalled_seq"), wish_at=wish["evaluated_at"])
        # Never jump from a newly formed wish to a commitment in the same heartbeat.
        if now <= wish_at or block:
            if not old:
                waiting.append(dict(ref, status="defer", reason="fresh_wish" if now == wish_at else block or "stale",
                                    changed=False))
            continue
        if old and now <= datetime.fromisoformat(old["decided_at"]):
            continue
        # Host originals can disappear independently of the brain's revision.
        evidence = await _evidence(db, state, wish, now)
        if old and old["evidence"] == evidence:
            # Only an undecided wish can be reconsidered on a mood change alone.
            if old["status"] != "wish" or now - datetime.fromisoformat(old["decided_at"]) < REVIEW_AFTER:
                continue
            if all(abs(mood[k] - old["inputs"][k]) < MIN_SHIFT for k in SCALES):
                continue
        result = decide(wish, mood, evidence, old)
        record = dict(ref, **result, decided_at=now.isoformat(), decided_seq=seq,
                      evaluations=old["evaluations"] + 1 if old else 1)
        records[key] = record
        changes.append(dict(record, changed=True))

    if records != prior:
        await db.save_private_intentions(records)
    if changes:
        return changes[-1]
    if records:
        return dict(max(records.values(), key=lambda r: r["decided_at"]), changed=False)
    return waiting[-1] if waiting else dict(status="idle", reason="no_wish", changed=False)
