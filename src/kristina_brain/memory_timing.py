"""Use completed waits to adjust the margin of a later private comparison."""
from __future__ import annotations

from datetime import datetime
from math import fsum
from typing import Any

from .memory_priority import _rank
from .reflection import _latest
from .state_store import StateStore

Row = dict[str, Any]
SCALE_SECONDS = 6 * 3600
SPAN = 0.024
MINIMUM = 0.01
MAXIMUM = 0.09


async def timing_report(
    store: StateStore, scope: str, decisions: dict[str, Row], waits: list[Row], base: float,
) -> Row:
    """Use source availability, never the number or spacing of subsequent ticks."""
    scores = {key: d["score"] for key, d in decisions.items() if d["choice"] == "intend"}
    samples: list[Row] = []
    if len(scores) == 2 and waits:
        # The bounded stage 10 window can also contain records created before this mode was enabled.
        active = {e["source_id"] for key in scores for e in decisions[key]["evidence"]}
        ids = active.union(scores, (sid for wait in waits for sid in wait["outcomes"]))
        entries = await store.find_memory_entries(scope, (), source_ids=sorted(ids), limit=len(ids))
        authors = {row["source"]["source_id"]: row["source"]["author_id"] for row in entries}
        candidates = {authors.get(k) for k in scores}
        timestamps = {}
        for entry in entries:
            source = entry["source"]
            note = _latest(entry, "emotional")
            if not note.get("meaning_id") or note.get("version") != 1 or note.get("router_version") != 1:
                continue
            occurred = datetime.fromisoformat(source["occurred_at"])
            known = datetime.fromisoformat(note["recorded_at"])
            if occurred <= known:
                timestamps[source["source_id"]] = (occurred, known, source["revision"])

        for wait in waits:
            if wait["status"] not in {"clarified", "narrowed"}:
                continue
            if wait["status"] == "narrowed" and len(wait["remaining"]) != 1:
                continue
            # A shared conversation can have several authors. Never transfer a wait across them.
            if len(candidates) != 1 or None in candidates or {authors.get(k) for k in wait["outcomes"]} != candidates:
                continue
            pair = [timestamps[k] for k in wait["outcomes"] if k in timestamps]
            if len(pair) != 2:
                continue
            start = datetime.fromisoformat(wait["choice"]["at"])
            reviewed = datetime.fromisoformat(wait["observed_at"])
            available = max(item[1] for item in pair)
            if not start < available <= reviewed:
                continue
            # A wait cannot justify its own outcome. Require a fresh, still-supported
            # observation for a current candidate, after the completed review.
            last_revision = max(item[2] for item in pair)
            if not any(timestamps[k][0] > reviewed and timestamps[k][2] > last_revision
                       for k in active if k in timestamps):
                continue
            seconds = (available - start).total_seconds()
            weight = SCALE_SECONDS / (SCALE_SECONDS + seconds)
            samples.append({"status": wait["status"], "seconds": seconds, "weight": round(weight, 8)})

    clarity = fsum(s["weight"] for s in samples if s["status"] == "clarified")
    narrowing = fsum(s["weight"] for s in samples if s["status"] == "narrowed")
    delta = SPAN * (clarity - narrowing) / (1.0 + clarity + narrowing)
    required = round(max(MINIMUM, min(MAXIMUM, base + delta)), 8)
    return {"base_required_lead": base, "required_lead": required, "samples": samples,
            "adjustment": round(required - base, 8), "without_timing": _rank(scores, base)}
