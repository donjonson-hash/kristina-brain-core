"""Private post-rest attention to unresolved evidence. No choice or execution path."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from math import exp
from typing import Any, Literal

from ._source_read import dialogue_turn
from .clock import FixedClock
from .engine import BrainEngine, _contact_gap
from .expectations import _validate_ids, needs_evidence_review
from .respite import RespiteView, advance
from .routing import active_zones
from .state_store import SnapshotStore

# Experimental parameters, not fitted probabilities. Both waves start at zero.
EMOTION_PEAK_MIN = 8.0
CURIOSITY_PEAK_MIN = 32.0
MEMORY_HALF_LIFE_MIN = 360.0
MIN_STRENGTH = 0.30
MIN_LEAD = 0.05


@dataclass(frozen=True, slots=True)
class Watch:
    scope_id: str = field(repr=False)
    observer_id: str = field(repr=False)
    opened: datetime
    until: datetime
    pause_version: int
    turn: int
    revision: int


@dataclass(frozen=True, slots=True)
class Candidate:
    expectation_id: str = field(repr=False)
    source_id: str = field(repr=False)
    strength: float
    freshness: float
    emotional: bool
    uncertainty: float
    occurred_at: datetime = field(repr=False)


@dataclass(frozen=True, slots=True)
class Impulse:
    status: Literal["resting", "stale", "quiet", "conflict", "focused"]
    at: datetime
    candidates: tuple[Candidate, ...] = field(default=(), repr=False)
    focus: str | None = field(default=None, repr=False)
    energy: float | None = None
    curiosity: float | None = None
    pressure: float | None = None


async def begin_watch(brain: BrainEngine, scope_id: str, *, observer_id: str) -> Watch:
    """Pin one quiet interval, even if there is no job, source or expectation."""
    if not scope_id.strip():
        raise ValueError("expected a scope")
    _validate_ids(observer=observer_id)
    if not isinstance(brain.store, SnapshotStore):
        raise RuntimeError("impulse observation requires snapshots")
    async with brain.store.read_snapshot():
        now = brain.clock.now_utc()
        reader = BrainEngine(brain.store, profile=brain.profile, clock=FixedClock(now))
        profile = await reader.profile_for(scope_id)
        local = await reader.homeostasis.load_state(scope_id)
        memory = await reader.store.get_expectation_state(scope_id) or {}
        if (not profile.daytime_recovery or not profile.memory_routing
                or local.respite_until is None or not local.resting_at(now.timestamp())
                or (local.recovered_at is not None and local.recovered_at > now.timestamp())):
            raise ValueError("expected an active pause with memory routing")
        if memory.get("source_heads", {}).get("observer_id") not in (None, observer_id):
            raise ValueError("wrong observer")
        return Watch(scope_id, observer_id, now, datetime.fromtimestamp(local.respite_until, UTC),
                     local.respite_version, await dialogue_turn(reader, scope_id), int(memory.get("rev", 0)))


def _wave(minutes: float, peak: float) -> float:
    x = minutes / peak
    return x * exp(1 - x)


async def _candidates(
    reader: BrainEngine, watch: Watch, memory: dict[str, Any], *,
    curiosity: float, energy: float, pressure: float,
) -> tuple[Candidate, ...]:
    if (needs_evidence_review(memory)
            or memory.get("source_heads", {}).get("observer_id") != watch.observer_id):
        return ()
    # Join via the exact observation, never via shared words, goals, jobs or due times.
    pending = [row for row in memory.get("pending", [])
               if row.get("source_origin", {}).get("kind") in ("observed", "confirmed")
               and row.get("source_origin", {}).get("source_id")
               and row.get("delivered_reply_id") is None
               and memory.get("scene_cleared_at", 0) < row["source_revision"] <= watch.turn]
    ids = sorted({row["source_origin"]["source_id"] for row in pending})
    if not ids:
        return ()
    entries = await reader.store.find_memory_entries(watch.scope_id, (), source_ids=ids, limit=len(ids))
    index = {entry["source"]["source_id"]: entry for entry in entries}
    now = reader.clock.now_utc()
    minutes = (now - watch.until) / timedelta(minutes=1)
    fast = _wave(minutes, EMOTION_PEAK_MIN)
    slow = _wave(minutes, CURIOSITY_PEAK_MIN)
    capacity = energy * max(0.0, 1 - pressure)
    result = []
    for row in pending:
        origin = row["source_origin"]
        entry = index.get(origin["source_id"])
        if not entry:
            continue
        source = entry["source"]
        zones = active_zones(entry)
        at = datetime.fromisoformat(source["occurred_at"])
        if (source["observer_id"] != watch.observer_id or source["channel"] != "observation"
                or source["kind"] != origin["kind"] or source["event_id"] != row["source_event_id"]
                or source["revision"] != row["source_revision"] or at > watch.opened
                or "semantic" not in zones or "prospective" in zones):
            continue
        freshness = 2 ** (-((now - at) / timedelta(minutes=1)) / MEMORY_HALF_LIFE_MIN)
        p = float(row["prediction"])
        uncertainty = 4 * p * (1 - p)
        emotional = "emotional" in zones
        a = 0.8 * fast if emotional else 0.0
        b = curiosity * uncertainty * slow
        strength = freshness * capacity * (a + (1 - a) * b)
        # Recency needs the same evidence even at t=0 or for a certain prediction.
        result.append(Candidate(row["expectation_id"], source["source_id"], strength,
                                freshness, emotional, uncertainty, at))
    # IDs order the report only. A tie never selects a focus.
    return tuple(sorted(result, key=lambda c: (-c.strength, c.expectation_id)))


async def preview_impulse(brain: BrainEngine, watch: Watch) -> Impulse:
    """Project from elapsed time. Polling cannot reinforce a trace, consume it or authorize work."""
    if not isinstance(brain.store, SnapshotStore):
        raise RuntimeError("impulse observation requires snapshots")
    async with brain.store.read_snapshot():
        now = brain.clock.now_utc()
        if now < watch.opened:
            raise ValueError("clock predates observation")
        scope = watch.scope_id
        reader = BrainEngine(brain.store, profile=brain.profile, clock=FixedClock(now))
        profile = await reader.profile_for(scope)
        local = await reader.homeostasis.load_state(scope)
        memory = await reader.store.get_expectation_state(scope) or {}
        if (not profile.daytime_recovery or not profile.memory_routing
                or local.respite_version != watch.pause_version or local.respite_until != watch.until.timestamp()
                or (local.recovered_at is not None and local.recovered_at > now.timestamp())
                or await dialogue_turn(reader, scope) != watch.turn or memory.get("rev", 0) != watch.revision):
            return Impulse("stale", now)
        if now < watch.until:
            return Impulse("resting", now)
        schedule = await reader.store.get_proactive_schedule(scope)
        fast = reader.emotions.project_state(
            scope, await reader.store.load_fast_state(scope), at=now, profile=profile,
            hours_since_contact=_contact_gap(schedule, now),
        )
        if fast["is_night"]:
            return Impulse("quiet", now)
        advance(local, now, quiet=False)
        curiosity = float(fast["state"]["curiosity"])
        energy, pressure = local.energy.v_cognitive, local.pressure
        candidates = await _candidates(reader, watch, memory, curiosity=curiosity, energy=energy, pressure=pressure)
        if not candidates or candidates[0].strength < MIN_STRENGTH:
            return Impulse("quiet", now, candidates, None, energy, curiosity, pressure)
        if len(candidates) > 1 and candidates[0].strength - candidates[1].strength < MIN_LEAD:
            return Impulse("conflict", now, candidates, None, energy, curiosity, pressure)
        return Impulse("focused", now, candidates, candidates[0].expectation_id, energy, curiosity, pressure)


@dataclass(frozen=True, slots=True)
class TopicForecast:
    """One pre-outcome comparison. Topics are distinct observation sources."""
    at: datetime
    impulse: str | None = field(repr=False)
    recent: str | None = field(repr=False)
    status: str
    sources: int


async def compare_topics(brain: BrainEngine, watch: Watch, pause: RespiteView) -> TopicForecast:
    """Use the accepted pause receipt and a watch opened on that same fixed tick.

    The host decides on a single sample time before looking at any outcome.
    No prediction is made for an interrupted window or an unavailable comparison.
    """
    if (not pause.active or pause.scope_id != watch.scope_id or pause.turn != watch.turn
            or pause.version != watch.pause_version or pause.until != watch.until
            or pause.as_of != watch.opened):
        raise ValueError("watch must start at pause acceptance")
    view = await preview_impulse(brain, watch)
    if view.energy is None:
        raise ValueError("expected an uninterrupted daytime sample after rest")
    times = {item.source_id: item.occurred_at for item in view.candidates}
    if len(times) < 2:
        raise ValueError("expected at least two different sources")
    latest = max(times.values())
    newest = [key for key, at in times.items() if at == latest]
    focus = next((item.source_id for item in view.candidates if item.expectation_id == view.focus), None)
    return TopicForecast(view.at, focus, newest[0] if len(newest) == 1 else None, view.status, len(times))
