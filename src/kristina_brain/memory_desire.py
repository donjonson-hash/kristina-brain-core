"""A private wish to understand two accounts. It cannot become a transport command."""
from __future__ import annotations

from datetime import datetime
from math import fsum
from typing import Any

from .reflection import _latest
from .state_store import StateStore

Row = dict[str, Any]
CAPACITY = 8
EVIDENCE_LIMIT = 16
MIN_STRENGTH = 0.12
MARGIN = 0.05


def _key(entry: Row, prefix: str) -> str | None:
    return next((c for c in entry["cues"] if c.startswith(prefix)), None)


def _choice(value: float) -> str:
    if value > MARGIN:
        return "intend"
    if value < -MARGIN:
        return "release"
    return "wish"


def _decide(wish: Row, evidence: list[Row], mood: Row, now: datetime, *, compare: bool) -> Row:
    # The signs belong to the observer's appraisals, never to the occurrence of a fact.
    experience = 0.5 * fsum(e["valence"] for e in evidence) / (1 + len(evidence))
    continuity = {"intend": 0.06, "wish": 0.0, "release": -0.06}[wish["status"]]
    readiness = wish["strength"] + 0.25 * (mood["energy"] - mood["anxiety"]) - 0.35
    previous = wish["decisions"][-1] if wish["decisions"] else None
    # An invalidated observation cannot keep voting via an older choice.
    if previous and any(item not in evidence for item in previous["evidence"]):
        continuity = 0.0
    score = round(readiness + experience + continuity, 8)
    return {
        "at": now.isoformat(), "previous": wish["status"], "choice": _choice(score),
        "readiness": round(readiness, 8), "experience": round(experience, 8),
        "continuity": continuity, "score": score, "evidence": evidence,
        "compared_new_sources": [e["source_id"] for e in evidence if previous and e not in previous["evidence"]]
        if compare and wish.get("intention") else [],
        "without_experience": _choice(round(readiness + continuity, 8)),
        "without_previous_choice": _choice(round(readiness + experience, 8)),
    }


def _eligible(entry: Row, now: datetime) -> bool:
    source = entry["source"]
    return bool(
        source["channel"] == "observation" and source["kind"] in {"confirmed", "observed"}
        and datetime.fromisoformat(source["occurred_at"]) <= now
        and all(_latest(entry, z).get("meaning_id") for z in ("working", "associative", "semantic"))
    )


def _evidence(rows: list[Row], claim: str, now: datetime) -> list[Row]:
    """One independent appraisal per other proposition, never two votes for a repetition."""
    # Repeating the same proposition cannot add or remove a vote. Contradictory
    # accounts of that other proposition are set aside until their own review.
    distinct: dict[str, Row] = {}
    disputed: set[str] = set()
    for entry in reversed(rows):
        key = _key(entry, "@claim.")
        if key and key != claim and _eligible(entry, now):
            first = distinct.setdefault(key, entry)
            if _latest(first, "working").get("claim_negative") != _latest(entry, "working").get("claim_negative"):
                disputed.add(key)
    evidence = []
    for entry in distinct.values():
        key = _key(entry, "@claim.")
        if key in disputed:
            continue
        note = _latest(entry, "emotional")
        if (note.get("version") != 1 or note.get("router_version") != 1 or not note.get("valence")
                or not note.get("meaning_id") or datetime.fromisoformat(note["recorded_at"]) > now):
            continue
        evidence.append({"source_id": entry["source"]["source_id"], "valence": note["valence"]})
    return evidence


def _summary(record: Row, reason: str) -> Row:
    decisions = record["decisions"]
    return {
        "status": record["status"], "reason": reason, "subject": "understand_discrepancy",
        "source_id": record["source_id"], "basis_source_id": record["basis_source_id"],
        "strength": record["strength"], "formed_at": record["formed_at"],
        "decision_count": record["decision_count"], "without_memory": "none",
        "decision": decisions[-1] if decisions else None, "intention": record.get("intention"),
    }


async def advance(
    store: StateStore, scope: str, state: Row, note: Row | None, mood: Row, now: datetime, *,
    priority: bool = False,
) -> tuple[list[Row], Row]:
    """Plan inside the revisit CAS. Only a new independent experience can reopen a decision."""
    records: list[Row] = state.get("private_desires", [])
    if note:
        change = abs(note["valence"] - note["reflection"]["previous"])
        strength = round(min(1.0, change * (0.5 + mood["curiosity"])), 8)
        if strength < MIN_STRENGTH:
            return records, {"status": "none", "reason": "weak_signal", "strength": strength}
        entries = await store.find_memory_entries(scope, (), source_ids=[note["source_id"]], limit=1)
        topic = _key(entries[0], "@subject.") if entries else None
        if not topic:
            return records, {"status": "none", "reason": "no_topic"}
        born: Row = {
            "source_id": note["source_id"], "basis_source_id": note["basis_source_id"],
            "topic": topic, "formed_at": now.isoformat(), "strength": strength,
            "status": "wish", "decisions": [], "decision_count": 0,
        }
        return [born, *records[:CAPACITY - 1]], _summary(born, "formed")

    if priority and (state.get("revisit_focus") or {}).get("recorded_at") == now.isoformat():
        return records, {"status": "defer", "reason": "review_in_progress"}
    updated = []
    reports: list[Row] = []
    for wish in records:
        previous = wish["decisions"][-1] if wish["decisions"] else None
        last_at = datetime.fromisoformat(previous["at"] if previous else wish["formed_at"])
        if now < last_at:
            if priority:
                return records, {"status": "defer", "reason": "clock_before_record"}
            updated.append(wish)
            reports.append({"status": "defer", "reason": "clock_before_record"})
            continue
        rows = await store.find_memory_entries(scope, [wish["topic"]], limit=EVIDENCE_LIMIT + 1)
        if len(rows) > EVIDENCE_LIMIT:
            updated.append(wish)
            reports.append({"status": "defer", "reason": "evidence_limit"})
            continue
        by_id = {r["source"]["source_id"]: r for r in rows}
        original = by_id.get(wish["source_id"])
        basis = by_id.get(wish["basis_source_id"])
        if not original or not basis or not _eligible(original, now) or not _eligible(basis, now):
            reports.append({"status": "none", "reason": "inactive_support"})
            continue
        active = _latest(original, "emotional")
        claim = _key(original, "@claim.")
        if (not claim or active.get("interpretation_id") != "auto.reflect.v1.revisit"
                or active.get("basis_source_id") != wish["basis_source_id"]
                or active.get("recorded_at") != wish["formed_at"]
                or _latest(basis, "emotional").get("version", 1) != 1
                or sum(_key(item, "@claim.") == claim for item in rows) != 2):
            reports.append({"status": "none", "reason": "changed_support"})
            continue

        evidence = _evidence(rows, claim, now)
        if priority and now == last_at and previous and previous["evidence"] != evidence:
            return records, {"status": "defer", "reason": "simultaneous_change"}
        if now == last_at or (previous and previous["evidence"] == evidence):
            updated.append(wish)
            reports.append(_summary(wish, "unchanged"))
            continue
        # Only the *previously* selected intention may use this comparison.
        # Independent evidence still informs the next choice for every wish.
        compare = not priority or state.get("private_priority") == wish["source_id"]
        decision = _decide(wish, evidence, mood, now, compare=compare)
        if priority and decision["compared_new_sources"] and previous:
            # Compare the old and new signed evidence only on an intact baseline.
            if all(item in evidence for item in previous["evidence"]):
                decision["experience_change"] = round(decision["experience"] - previous["experience"], 8)
        record = {**wish, "status": decision["choice"], "decision_count": wish["decision_count"] + 1,
                  "decisions": [*wish["decisions"], decision][-CAPACITY:]}
        if decision["choice"] == "intend":
            record["intention"] = {"kind": "compare_next_account", "source_id": wish["source_id"],
                                   "basis_source_id": wish["basis_source_id"]}
        else:
            record.pop("intention", None)
        updated.append(record)
        reports.append(_summary(record, "reconsidered" if previous else "considered"))
    if priority:
        for report in reports:
            if report["status"] == "defer":
                # A partial ranking could grant the single slot to the wrong wish.
                return updated, report
    changed = next((r for r in reports if r["reason"] in {"reconsidered", "considered"}), None)
    return updated, changed or (reports[0] if reports else {"status": "none", "reason": "no_memory"})
