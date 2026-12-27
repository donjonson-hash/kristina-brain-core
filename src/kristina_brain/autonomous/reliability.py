"""Local evidence for named sources. Only an independent, paid inspection can count."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from .room import PLACES

Row = dict[str, Any]


def estimate(confirmed: int, absent: int, recent: float = 0.5) -> Row:
    probability = round((1 + confirmed) / (2 + confirmed + absent), 8)
    return dict(confirmed=confirmed, absent=absent, probability=probability, recent=recent,
                effective=round((probability + recent) / 2, 8))


def updated(prior: Row, found: bool) -> Row:
    # Half of the recent score survives each *completed check*. Time and rereads have no vote.
    recent = round((prior.get("recent", 0.5) + int(found)) / 2, 8)
    return estimate(prior["confirmed"] + int(found), prior["absent"] + int(not found), recent)


def checked(prior: Row, result: Row) -> Row:
    # An in-flight stage 31 check must still close in its original record format.
    evidence = dict(prior, after=result["probability"])
    if "effective" in prior:
        evidence.update(after_recent=result["recent"], after_effective=result["effective"])
    return evidence


def weigh(gain: float, prior: Row) -> float:
    """Keep a neutral prior neutral. Even well supported reports can still merit a check."""
    return round(gain * (1.5 - float(prior["effective"] if "effective" in prior else prior["probability"])), 8)


class Ledger:
    """Rebuilt in reading order from the room journal, never from document contents alone."""

    def __init__(self) -> None:
        self.scores: dict[str, Row] = {}
        self.messages: dict[tuple[str, str], tuple[str, ...]] = {}

    def score(self, source: str) -> Row:
        return self.scores.get(source, estimate(0, 0))

    def record(self, action: Row, now: datetime) -> bool:
        reading = action["reading"]
        check = action.get("verification", {})
        if not isinstance(check, dict):
            return False
        if "source_id" not in reading:
            return "message_id" not in reading and "trust" not in check
        source = reading["source_id"]
        prior = self.score(source)
        version = reading.get("trust_version", 31)
        if version not in (31, 32):
            return False
        # Replay historic receipts chronologically, preserving their earlier forecasts.
        visible = prior if version == 32 else {k: prior[k] for k in ("confirmed", "absent", "probability")}
        if reading.get("prior") != visible:
            return False
        if not check:
            return True
        trust = check.get("trust", {})
        status = check.get("status")
        if status not in ("confirmed", "absent"):
            return (status in {"aligned", "noticed", "planned", "declined", "cancelled"}
                    and trust == visible and check.get("spent") == 0 and "receipt" not in check)
        try:
            receipt = check["receipt"]
            subject = check["subject"]
            fact = next(f for f in reversed(reading["facts"]) if f["subject"] == subject)
            seen = receipt["seen"]
            when = datetime.fromisoformat(receipt["at"])
            if (reading["replayed"] or fact["status"] == "conflict" or fact["current"] not in PLACES
                    or not fact["current"] == check["reported"] == receipt["place"]
                    or check["previous"] == check["reported"] or check["previous"] not in PLACES
                    or check["document"] != action["subject"] or check["read_at"] != action["at"]
                    or not datetime.fromisoformat(action["at"]) < datetime.fromisoformat(check["planned_at"]) < when <= now
                    or check["at"] != receipt["at"] or not 0 <= receipt["after"] < receipt["before"] <= 1
                    or round(receipt["before"] - receipt["after"], 8) != check["spent"] or check["spent"] <= 0
                    or receipt["source_id"] != source or receipt["message_id"] != reading["message_id"]
                    or not isinstance(seen, list) or not all(isinstance(obj, str) for obj in seen)
                    or (subject in seen) != (status == "confirmed")):
                return False
            result = updated(prior, subject in seen)
            if trust != checked(visible, result):
                return False
            self.scores[source] = result
            return True
        except (KeyError, TypeError, ValueError, StopIteration):
            return False
