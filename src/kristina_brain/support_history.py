"""Read-only, context-bound evidence of recurring requests for support."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Literal

from .authoring import _values
from .clarification import _ORIGIN, _read, _value
from .clarification_ru import Reading
from .consequences import _LIMIT, Row, _group
from .expectations import _validate_ids
from .forecast_review import _reviews
from .reading_change import _key

if TYPE_CHECKING:
    from .engine import BrainEngine

Status = Literal["ok", "disabled", "incomplete", "unverified", "stale"]
_WINDOW = timedelta(days=30)


@dataclass(frozen=True, slots=True)
class Observation:
    reading: Reading
    sources: tuple[str, ...]
    at: datetime
    revision: int
    scene: str = field(repr=False)
    condition: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class SupportHistory:
    status: Status
    revision: int
    turn: int
    current: Reading | None = None
    recurring: Reading | None = None
    evidence: tuple[Observation, ...] = ()
    current_sources: tuple[str, ...] = ()
    reset_sources: tuple[str, ...] = ()
    binding: str = field(default="", repr=False)

    async def is_current(
        self, brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str,
        context_id: str, condition_id: str,
    ) -> bool:
        return self.status == "ok" and self == await preview_support_history(
            brain, scope_id, observer_id=observer_id, partner_id=partner_id,
            context_id=context_id, condition_id=condition_id,
        )


def _summarize(
    events: list[Observation], condition: str, now: datetime, revision: int, turn: int, binding: str,
) -> SupportHistory:
    # Multiple turns in a scene and multiple scenes on a UTC day cannot multiply the vote.
    scenes: dict[str, Observation] = {}
    current = reset = None
    for item in sorted(events, key=lambda x: x.revision):
        if not now - _WINDOW < item.at <= now:
            continue
        if item.revision == turn and item.condition == condition and now - item.at < timedelta(hours=1):
            current = item
        if item.reading in ("decline", "correction"):
            scenes.clear()
            reset = item
        elif item.condition == condition and item.reading != "unclear":
            scenes[item.scene] = item
    days: dict[date, Observation] = {}
    for item in sorted(scenes.values(), key=lambda x: x.revision):
        days[item.at.astimezone(UTC).date()] = item
    evidence = tuple(sorted(days.values(), key=lambda x: x.revision)[-4:])
    counts = Counter(item.reading for item in evidence)
    recurring = next((key for key, count in counts.items() if count >= 3), None)
    return SupportHistory(
        "ok", revision, turn, current.reading if current else None, recurring, evidence,
        current.sources if current else (), reset.sources if reset else (), binding,
    )


async def _collect(
    brain: BrainEngine, scope: str, group: str, observer: str, partner: str,
    rows: list[Row], revision: int, dialogue: Row,
) -> list[Observation] | None:
    index = {row["source"]["source_id"]: row for row in rows}
    wanted = {key for key, row in index.items() if _values(row, _ORIGIN)}
    events: list[Observation] = []
    links: dict[str, tuple[str, str]] = {}
    seen: set[str] = set()
    for scene, condition, review in _reviews(rows, scope, group, observer, partner, revision, wanted=wanted):
        pair = review.evidence[-1]
        anchor = index[pair.response_source_id]
        origins = _values(anchor, _ORIGIN)
        if len(origins) != 1:
            return None
        origin = origins.pop()
        if links.setdefault(scene, (origin, condition)) != (origin, condition):
            return None
        receipt = index[pair.reply_source_id]["source"]["delivery_id"]
        value = await _read(brain, scope, observer, partner, origin, receipt, review, dialogue, history=True)
        seen.add(pair.response_source_id)
        if value.status in ("skip", "waiting"):
            # Only a valid open signal can legitimately have no answer.
            if _value(anchor, _key(scope, receipt), origin) != "open":
                return None
            continue
        if value.status not in ("direct", "answered") or value.reading is None:
            return None
        entry = anchor if value.status == "direct" else await brain.store.get_memory_entry(scope, value.sources[-1])
        if not entry:
            return None
        source = entry["source"]
        if source["revision"] == dialogue.get("revision") and (
            source["event_id"] != dialogue.get("last_user_event_id")
            or source["revision"] != dialogue.get("last_user_revision")
        ):
            return None
        events.append(Observation(value.reading, value.sources, datetime.fromisoformat(source["occurred_at"]),
                                  source["revision"], scene, condition))
    if seen != wanted or len({link[0] for link in links.values()}) != len(links):
        return None
    return events


async def preview_support_history(
    brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str, context_id: str, condition_id: str,
) -> SupportHistory:
    """Use only verified, marked observations. A recurring request never authorizes an action."""
    group = _group(scope_id, observer_id, partner_id, context_id)
    _validate_ids(condition_id=condition_id)
    if not (await brain.profile_for(scope_id)).memory_routing:
        return SupportHistory("disabled", 0, 0)
    revision = int((await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0))
    dialogue = await brain.store.get_dialogue_state(scope_id) or {}
    turn = int(dialogue.get("revision", 0))
    rows = await brain.store.find_memory_entries(scope_id, [group], limit=_LIMIT + 1)
    if len(rows) > _LIMIT:
        return SupportHistory("incomplete", revision, turn)
    events = await _collect(brain, scope_id, group, observer_id, partner_id, rows, revision, dialogue)
    if ((await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0) != revision
            or (await brain.store.get_dialogue_state(scope_id) or {}).get("revision", 0) != turn
            or not (await brain.profile_for(scope_id)).memory_routing):
        return SupportHistory("stale", revision, turn)
    if events is None:
        return SupportHistory("unverified", revision, turn)
    condition = _key(scope_id, condition_id)
    return _summarize(events, condition, brain.clock.now_utc(), revision, turn, _key(scope_id, group + condition))
