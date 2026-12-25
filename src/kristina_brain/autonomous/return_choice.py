"""Attention among matched objects using only measured, explicitly linked changes."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from .experience import _intact
from .store import Journal
from .valuation import MODEL

Row = dict[str, Any]


def _readiness(mood: Row, delta: Row) -> float:
    """Use the same three scales as the existing exploration gate, within their physical bounds."""
    def project(key: str) -> float:
        return min(1.0, max(0.0, float(mood[key]) + float(delta.get(key, 0.0))))

    return project("curiosity") * project("energy") * (1.0 - project("anxiety"))


async def compare(db: Journal, options: list[Row], mood: Row, revision: int, now: datetime) -> Row | None:
    """Break only a matched impasse. Never treat subsequent exposure as a reward."""
    if len(options) < 2:
        return None
    count = len(options[0]["evidence"])
    if count < 2 or any(len(c["evidence"]) != count or c["score"] != options[0]["score"] for c in options):
        return None
    baseline = _readiness(mood, {})
    bounds = []
    reference: tuple[int, float, float] | None = None
    for option in options:
        gains = []
        for item in option["evidence"]:
            if item.get("basis") != MODEL:
                return None
            signal = await db.linked_response(item["outcome"])
            if (not signal or signal.get("status") != "pending" or signal.get("subject") != option["object_id"]
                    or not isinstance(signal.get("revision"), int) or signal["revision"] >= revision
                    or not await _intact(db, signal, now)):
                return None
            value = (await db.affect_event(item["outcome"]))["valuation"]
            key = (value["contact_turns"], value["cost"], value["value"])
            if reference is None:
                reference = key
            if key != reference:
                return None
            # A neutral message has a small built-in registration drift, not an incentive.
            source = await db.original("mock." + signal["signal"])
            if not source:
                return None
            gain = 0.0 if source["reaction"] == "neutral" else _readiness(mood, signal["delta"]) - baseline
            gains.append(round(gain, 8))
        bounds.append(dict(object_id=option["object_id"], low=min(gains), high=max(gains)))

    assert reference is not None
    view = dict(baseline=round(baseline, 8), samples=count, turns=reference[0], cost=reference[1], options=bounds)
    # Require a strictly positive advantage even under the least favourable observed response.
    for candidate in bounds:
        if candidate["low"] > max(0.0, *(other["high"] for other in bounds if other is not candidate)):
            return dict(view=view, decision=("attend", "return_gain", candidate["object_id"]), gain=candidate["low"])
    reason = "return_no_gain" if all(o["high"] <= 0 for o in bounds) else "return_overlap"
    return dict(view=view, decision=("abstain", reason, None), gain=0.0)
