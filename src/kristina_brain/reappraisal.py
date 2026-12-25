"""Private, deterministic reconsideration of a proposed spontaneous contact.

Reconstruct two traces from the selected emotional versions. No state writes, no
implicit reward for retrieval, no authority to initiate or disclose anything.
"""
from __future__ import annotations

from datetime import UTC, datetime
from itertools import groupby
from math import fsum, isfinite

from .autonomy import AutonomousDecision, ShadowDecisionReport
from .profile import PersonaProfile
from .scene import Row

GAIN = 0.25
MARGIN = 0.05


def _bounded(mass: float) -> float:
    return mass / (2.0 + mass)


def traces(events: list[Row]) -> tuple[float, float]:
    """Chronological inputs. Simultaneous observations all use the pre-batch state."""
    positive = negative = plus = minus = 0.0
    for _, group in groupby(events, key=lambda event: event["occurred_at"]):
        batch = [event["valence"] for event in group]
        p = fsum(x for x in batch if x > 0)
        n = fsum(-x for x in batch if x < 0)
        positive += p * (1 + _bounded(minus))
        negative += n * (1 + _bounded(plus))
        plus += p
        minus += n
    return _bounded(positive), _bounded(negative)


def evidence(packet: Row, entries: dict[str, Row], cues: set[str], at: datetime) -> Row:
    """Join only the latest active version in the snapshot already checked by recall."""
    coordination = packet["coordination"]
    if packet["attention"]["ambiguous"] or coordination["status"] == "partial":
        return {"status": "incomplete", "events": []}
    if not cues:
        return {"status": "no_cue", "events": []}
    selected = {r.get("source_id") for r in packet["working"] if r["reason"] == "direct"}
    events: list[Row] = []
    owners = set()
    for sid, entry in entries.items():
        source = entry["source"]
        if (source["channel"] != "observation" or source["kind"] not in {"observed", "confirmed", "reported"}
                or not cues.intersection(entry["cues"])):
            continue
        latest = {n["zone"]: n for n in entry["interpretations"]}
        note = latest.get("emotional")
        if (not latest.get("associative", {}).get("meaning_id") or not note or not note["meaning_id"]
                or note.get("valence") is None):
            continue
        if sid not in selected:
            return {"status": "incomplete", "events": []}
        when = datetime.fromisoformat(source["occurred_at"]).astimezone(UTC)
        known = datetime.fromisoformat(note["recorded_at"])
        value = note["valence"]
        if (not when <= known <= at or note["source_revision"] != source["revision"]
                or note["source_id"] != sid or type(value) not in (int, float)
                or not isfinite(value) or not -1 <= value <= 1):
            return {"status": "invalid_evidence", "events": []}
        owners.add((source["observer_id"], source["author_id"]))
        events.append({
            "event_id": source["event_id"], "source_id": sid, "occurred_at": when.isoformat(),
            "source_revision": source["revision"], "version": note["version"], "known_at": note["recorded_at"],
            "basis_source_id": note.get("basis_source_id"), "kind": source["kind"], "valence": value,
        })
    if not events:
        return {"status": "unrated", "events": []}
    if len(owners) != 1 or len({e["event_id"] for e in events}) != len(events):
        return {"status": "ambiguous", "events": []}
    # A later observation used to revise a reading must not also reinforce it as a second event.
    bases = {e["basis_source_id"] for e in events if e["basis_source_id"]}
    events = [e for e in events if e["source_id"] not in bases]
    events.sort(key=lambda e: (datetime.fromisoformat(e["occurred_at"]), e["source_revision"]))
    positive, negative = traces(events)
    return {
        "status": "ready", "events": events, "basis_only": sorted(bases),
        "positive": round(positive, 8), "negative": round(negative, 8),
        "ambivalence": round(min(positive, negative), 8),
    }


def _forecast(events: list[Row], contact: float, space: float, threshold: float) -> Row:
    positive, negative = traces(events)
    benefit = min(1.0, contact * (1 + GAIN * positive))
    cost = contact * GAIN * negative
    approach = round(benefit - cost, 8)
    distance = round(min(1.0, space * (1 + GAIN * negative)), 8)
    gap = round(approach - distance, 8)
    if not events or (positive == 0 and negative == 0):
        choice = "proceed"
    elif gap < -MARGIN:
        choice = "decline"
    elif gap <= MARGIN:
        choice = "reflect"
    elif approach < threshold:
        choice = "defer"
    else:
        choice = "proceed"
    return {
        "positive": round(positive, 8), "negative": round(negative, 8),
        "ambivalence": round(min(positive, negative), 8),
        "benefit": round(benefit, 8), "cost": round(cost, 8),
        "approach": approach, "distance": distance, "choice": choice,
    }


def reconsider(
    base: AutonomousDecision, report: ShadowDecisionReport, profile: PersonaProfile, reading: Row,
    *, at: datetime | None = None,
) -> tuple[AutonomousDecision, Row]:
    """Apply one additional choice before reservation. Never turn a hold into a send."""
    mark = reading.get("revisited")
    if mark and at and not datetime.fromisoformat(mark["since"]) < at < datetime.fromisoformat(mark["expires_at"]):
        if reading.get("private_revisit"):
            reading = {"status": "no_cue", "events": []}
        else:
            reading = {k: v for k, v in reading.items() if k != "revisited"}
        mark = None
    detail: Row = {**reading, "control": base.action, "control_reason": base.reason,
                   "changed": False, "choice": "unchanged"}
    if base.action != "message" or reading["status"] != "ready":
        return base, detail
    desires = report.shadow_desires if profile.enable_slow_modes_in_decisions else report.baseline_desires
    contact, space = base.score, desires["be_alone"]
    threshold = profile.proactive_threshold
    events = reading["events"]
    forecast = _forecast(events, contact, space, threshold)
    detail.update(forecast, contact=contact, space=space, threshold=threshold)
    if mark:
        # Same impulse, solitude drive, gates, time and other memories. Vary only the prior version.
        prior = [{**e, "valence": mark["previous"]} if e["source_id"] == mark["source_id"] else e for e in events]
        previous = _forecast(prior, contact, space, threshold)
        detail["prior_version"] = previous
        detail["choice_changed_by_revision"] = previous["choice"] != forecast["choice"]
    # Fixed packet ablations: never read the store again or run the governor twice.
    detail["without"] = {
        event["source_id"]: _forecast(events[:i] + events[i + 1:], contact, space, threshold)["choice"]
        for i, event in enumerate(events)
    }
    if forecast["choice"] == "proceed":
        return base, detail
    detail["changed"] = True
    return AutonomousDecision("none", None, forecast["approach"], "memory_" + forecast["choice"]), detail
