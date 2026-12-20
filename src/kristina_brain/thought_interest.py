"""Read the observer's past appraisals for a bounded set of private continuations."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

from .routing import active_zones

if TYPE_CHECKING:
    from .engine import BrainEngine

# Exploratory, dimensionless. No rewards from sampling the sandbox itself.
_WINDOW = timedelta(days=14)
_HISTORY_LIMIT = 128
_FLOOR = 0.10
_MARGIN = 0.025
Reason = Literal["selected", "insufficient", "weak", "tie", "ambiguous", "exhausted", "incomplete"]


@dataclass(frozen=True, slots=True)
class Option:
    source_id: str = field(repr=False)
    topic: str | None = field(repr=False)
    days: int
    curious_days: int
    visits: int
    score: float


@dataclass(frozen=True, slots=True)
class Interest:
    """A private comparison of reachable ideas, independent of wishes and work."""
    reason: Reason
    capacity: float
    options: tuple[Option, ...] = field(default=(), repr=False)
    selected: Option | None = field(default=None, repr=False)


def topic(cues: list[str]) -> str | None:
    # A mixed observation cannot identify which of its subjects drew interest.
    labels = {key for key in cues if key.startswith("topic.") and len(key) > 6}
    return next(iter(labels)) if len(labels) == 1 else None


def _support(n: int, c: int) -> float:
    return max(0, 2 * c - n) / (n + 2) if c >= 2 else 0.0


def _history(
    entries: list[dict[str, Any]], observer: str, reset: int, turn: int, now: datetime,
    *, classify: Callable[[list[str]], str | None] = topic, observed_by: datetime | None = None,
) -> dict[str, dict[date, bool]]:
    daily: dict[str, dict[date, bool]] = defaultdict(dict)
    events = set()
    cutoff = observed_by or now
    for entry in entries:
        source = entry["source"]
        if (source["observer_id"] != observer or source["author_id"] == observer
                or source["channel"] != "observation" or source["kind"] not in ("observed", "confirmed")
                or not reset < source["revision"] <= turn
                or not {"semantic", "associative"}.issubset(active_zones(entry))):
            continue
        label = classify(entry["cues"])
        at = datetime.fromisoformat(source["occurred_at"]).astimezone(UTC)
        if label is None or not now - _WINDOW <= at <= cutoff or source["event_id"] in events:
            continue
        events.add(source["event_id"])
        # The store projects the latest interpretation per zone. A revoked or
        # manually substituted reaction cannot stand in for the routed appraisal.
        note = next((row for row in entry["interpretations"] if row["zone"] == "emotional"), None)
        curious = bool(note and note["meaning_id"] == "curiosity" and note.get("router_version") == 1
                       and note["interpretation_id"] == "auto.v1.emotional"
                       and note["source_id"] == source["source_id"] and note["source_revision"] == source["revision"]
                       and datetime.fromisoformat(note["recorded_at"]) <= cutoff)
        day = at.date()
        daily[label][day] = daily[label].get(day, False) or curious
    return daily


async def compare_interest(
    reader: BrainEngine, scope: str, observer: str, *, reset: int, turn: int,
    candidates: dict[str, str | None], visits: tuple[str, ...], capacity: float,
) -> Interest:
    """Called inside the sandbox snapshot. Never rank a truncated history."""
    if not candidates:
        return Interest("exhausted", capacity)
    labels = sorted({label for label in candidates.values() if label})
    rows = await reader.store.find_memory_entries(scope, labels, limit=_HISTORY_LIMIT + 1) if labels else []
    if len(rows) > _HISTORY_LIMIT:
        return Interest("incomplete", capacity)
    history = _history(rows, observer, reset, turn, reader.clock.now_utc())
    options = []
    for key, label in sorted(candidates.items()):
        daily = history.get(label, {}) if label else {}
        n, c = len(daily), sum(daily.values())
        used = visits.count(label) if label else 0
        support = _support(n, c)
        options.append(Option(key, label, n, c, used, capacity * support / (1 + used)))
    ordered = tuple(sorted(options, key=lambda item: -item.score))
    best = ordered[0]
    if not any(o.curious_days >= 2 for o in ordered):
        return Interest("insufficient", capacity, ordered)
    if best.score < _FLOOR:
        return Interest("weak", capacity, ordered)
    if len(ordered) > 1 and best.score - ordered[1].score < _MARGIN:
        return Interest("tie", capacity, ordered)
    return Interest("selected", capacity, ordered, best)
