"""Voluntary, relationship-local breaks. Only a host-accepted choice writes state."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from ._source_read import dialogue_turn
from .clock import FixedClock
from .homeostasis import NeurotransmitterPool, PersistentHomeostasisManager, ScopeHomeostasisState
from .state_store import AtomicIngestStore, PlannedIntentionStore, SnapshotStore

if TYPE_CHECKING:
    from ._interaction_guard import Stamp
    from .engine import BrainEngine


@dataclass(frozen=True, slots=True)
class RespiteView:
    scope_id: str
    as_of: datetime
    enabled: bool
    turn: int
    version: int
    until: datetime | None
    cognitive: float
    pressure: float
    voluntary_return: bool = False

    @property
    def active(self) -> bool:
        return self.enabled and self.until is not None and self.until > self.as_of


def outreach_block(block: str | None, state: ScopeHomeostasisState, at: datetime) -> str | None:
    if block != "user_requested_space" and state.resting_at(at.timestamp()):
        return "self_respite"
    return block


def advance(state: ScopeHomeostasisState, at: datetime, *, quiet: bool) -> None:
    """Advance a detached state. Only the caller can decide to persist it."""
    nt = state.nt_override or NeurotransmitterPool.from_mapping({})
    PersistentHomeostasisManager.recover_at(state, nt, now=at.timestamp(), is_quiet=quiet)


def _view(scope: str, now: datetime, enabled: bool, turn: int, state: ScopeHomeostasisState, voluntary: bool) -> RespiteView:
    until = datetime.fromtimestamp(state.respite_until, UTC) if state.respite_until is not None else None
    return RespiteView(scope, now, enabled, turn, state.respite_version, until, state.energy.v_cognitive, state.pressure, voluntary)


async def _read(brain: BrainEngine, scope: str) -> tuple[RespiteView, ScopeHomeostasisState]:
    from .engine import BrainEngine, _contact_gap

    now = brain.clock.now_utc()
    reader = BrainEngine(brain.store, profile=brain.profile, clock=FixedClock(now))
    profile = await reader.profile_for(scope)
    turn = await dialogue_turn(reader, scope)
    state = await reader.homeostasis.load_state(scope)
    if profile.daytime_recovery:
        schedule = await reader.store.get_proactive_schedule(scope)
        fast = reader.emotions.project_state(
            scope, await reader.store.load_fast_state(scope), profile=profile, at=now,
            hours_since_contact=_contact_gap(schedule, now),
        )
        advance(state, now, quiet=bool(fast["is_night"]))
    return _view(scope, now, profile.daytime_recovery, turn, state, profile.voluntary_return), state


async def preview_respite(brain: BrainEngine, scope_id: str) -> RespiteView:
    """Preview time already elapsed. No new event, charge, reservation or model call."""
    return (await projected_respite(brain, scope_id))[0]


async def projected_respite(brain: BrainEngine, scope_id: str) -> tuple[RespiteView, ScopeHomeostasisState]:
    if not scope_id.strip():
        raise ValueError("expected a scope")
    if not isinstance(brain.store, SnapshotStore):
        raise RuntimeError("respite requires read_snapshot support")
    async with brain.store.read_snapshot():
        return await _read(brain, scope_id)


async def choose_respite(
    brain: BrainEngine, scope_id: str, view: RespiteView, *, minutes: int,
) -> RespiteView:
    """Start a bounded pause or resume early (zero). Continuing normally needs no call."""
    if type(minutes) is not int or not 0 <= minutes <= 60:
        raise ValueError("expected 0 to 60 whole minutes")
    return await _commit_respite(brain, scope_id, view, minutes=minutes)


async def _commit_respite(
    brain: BrainEngine, scope_id: str, view: RespiteView, *, minutes: int | None,
    max_age: timedelta | None = None, expected: Stamp | None = None,
) -> RespiteView:
    """None consumes an explicit decision to remain active without starting a timer."""
    if not scope_id.strip() or scope_id != view.scope_id or not view.enabled:
        raise ValueError("unavailable respite choice")
    if not isinstance(brain.store, AtomicIngestStore):
        raise RuntimeError("respite requires transactional storage")
    async with brain.homeostasis._lock_for(scope_id), brain.store.ingest_transaction(scope_id, scope_id):
        if expected is not None:
            await expected.require(brain, scope_id)
        current, state = await _read(brain, scope_id)
        if (not current.enabled or current.turn != view.turn or current.version != view.version
                or current.active != view.active or current.as_of < view.as_of
                or (max_age is not None and current.as_of - view.as_of >= max_age)
                or (state.recovered_at is not None and state.recovered_at > current.as_of.timestamp())):
            raise ValueError("stale respite choice")
        if current.active != (minutes == 0):
            raise ValueError("start a new pause only when inactive or resume an active pause with zero")
        if current.voluntary_return != view.voluntary_return:
            raise ValueError("return policy changed")
        if current.voluntary_return and minutes:
            if not isinstance(brain.store, PlannedIntentionStore):
                raise RuntimeError("voluntary return requires planned_intention support")
            task = await brain.store.planned_intention(scope_id)
            state.held_intention = task.intention_id if task and task.due_at > current.as_of else None
        # Ending the timer, or choosing an unrelated activity, never opts back into a job.
        state.return_origin = "unknown"
        state.return_action, state.return_turn, state.return_at = "pending", -1, None
        # The preceding interval has already been accounted for under the old deadline.
        state.respite_until = (current.as_of + timedelta(minutes=minutes)).timestamp() if minutes else None
        state.respite_version += 1
        await brain.homeostasis.save_state(scope_id, state)
        return _view(scope_id, current.as_of, True, current.turn, state, current.voluntary_return)
