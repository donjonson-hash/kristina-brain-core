"""Voluntary return to one exact, still-planned intention after a pause."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from ._source_read import dialogue_turn
from .clock import FixedClock
from .homeostasis import ScopeHomeostasisState
from .intentions import DurableIntention
from .recovery_choice import MAX_AGE, Actor, _unique
from .state_store import AtomicIngestStore, PlannedIntentionStore, SnapshotStore

if TYPE_CHECKING:
    from ._interaction_guard import Stamp
    from .engine import BrainEngine


@dataclass(frozen=True, slots=True)
class ReturnView:
    scope_id: str
    as_of: datetime
    turn: int
    version: int
    status: str
    intention_id: str | None = None
    due_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class ReturnChoice:
    before: ReturnView
    action: str
    # The producer declares how the decision arose before any worker sees the ticket.
    origin: str = "unknown"

    def __post_init__(self) -> None:
        if self.origin not in ("unknown", "independent", "prompted", "reminder", "scripted"):
            raise ValueError("unknown return origin")
        if self.before.status not in _CAN_DECIDE or self.action not in ("return", "later", "switch", "abstain"):
            raise ValueError("invalid return choice")


_CAN_DECIDE = ("pending", "later", "switch", "ready")


async def _read(brain: BrainEngine, scope: str) -> tuple[ReturnView, ScopeHomeostasisState]:
    from .engine import BrainEngine

    now = brain.clock.now_utc()
    reader = BrainEngine(brain.store, profile=brain.profile, clock=FixedClock(now))
    state = await reader.homeostasis.load_state(scope)
    turn = await dialogue_turn(reader, scope)
    view = ReturnView(scope, now, turn, state.respite_version, "disabled")
    if not (await reader.profile_for(scope)).voluntary_return:
        return view, state
    if not isinstance(brain.store, PlannedIntentionStore):
        raise RuntimeError("voluntary return requires planned_intention support")
    job = await brain.store.planned_intention(scope)
    if job is None or job.intention_id != state.held_intention:
        return replace(view, status="unavailable"), state

    status = "pending"
    if now >= job.due_at:
        status = "expired"
    elif state.resting_at(now.timestamp()):
        status = "resting"
    elif state.return_turn == turn and state.return_at is not None:
        age = now.timestamp() - state.return_at
        if state.return_action == "return" and 0 <= age < MAX_AGE.total_seconds():
            status = "ready"
        elif state.return_action in ("later", "switch") and age >= 0:
            status = state.return_action
    return replace(view, status=status, intention_id=job.intention_id, due_at=job.due_at), state


async def preview_return(brain: BrainEngine, scope_id: str) -> ReturnView:
    """Read without expiring overdue jobs, asking an actor or consuming time."""
    if not scope_id.strip():
        raise ValueError("expected a scope")
    if not isinstance(brain.store, SnapshotStore):
        raise RuntimeError("voluntary return requires read_snapshot support")
    async with brain.store.read_snapshot():
        return (await _read(brain, scope_id))[0]


async def request_return(
    brain: BrainEngine, scope_id: str, actor: Actor, *, context: str, rotation: int = 0,
) -> ReturnChoice:
    """Ask once outside storage locks. A provider error or invalid response has no default."""
    if not isinstance(context, str) or len(context) > 4000:
        raise ValueError("invalid return context")
    before = await preview_return(brain, scope_id)
    if before.status not in _CAN_DECIDE:
        raise ValueError("no eligible interrupted task")
    options = [
        "return — заняться прерванным делом сейчас",
        "later — отложить это дело",
        "switch — заняться чем-то другим",
        "abstain — оставить всё как есть без нового решения",
    ]
    i = rotation % len(options)
    prompt = (
        f"{context}\nКак ты поступишь сейчас? Любой вариант допустим.\n"
        + "\n".join(options[i:] + options[:i])
        + "\nОтветь одним объектом JSON с единственным полем action. Укажи в нём код варианта."
    )
    raw = await actor(prompt)
    if not isinstance(raw, str) or len(raw) > 4096:
        raise ValueError("invalid return response")
    try:
        data = json.loads(raw, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        raise ValueError("invalid return response") from None
    if not isinstance(data, dict) or set(data) != {"action"} or not isinstance(data["action"], str):
        raise ValueError("invalid return response")
    return ReturnChoice(before, data["action"], origin="prompted")


async def _recheck(
    brain: BrainEngine, scope: str, before: ReturnView,
) -> tuple[ReturnView, ScopeHomeostasisState]:
    current, state = await _read(brain, scope)
    if (current != replace(before, as_of=current.as_of)
            or not timedelta(0) <= current.as_of - before.as_of < MAX_AGE
            or any(stamp is not None and stamp > current.as_of.timestamp()
                   for stamp in (state.recovered_at, state.return_at))):
        raise ValueError("stale return choice")
    return current, state


async def commit_return(brain: BrainEngine, scope_id: str, plan: ReturnChoice) -> ReturnView:
    """Persist willingness independently of any worker. A later choice can revoke it."""
    return await _commit_return(brain, scope_id, plan)


async def _commit_return(
    brain: BrainEngine, scope_id: str, plan: ReturnChoice, *, expected: Stamp | None = None,
) -> ReturnView:
    if not scope_id.strip() or scope_id != plan.before.scope_id:
        raise ValueError("wrong return scope")
    if plan.action == "abstain":
        return await preview_return(brain, scope_id)
    if not isinstance(brain.store, AtomicIngestStore):
        raise RuntimeError("voluntary return requires transactional storage")
    async with brain.homeostasis._lock_for(scope_id), brain.store.ingest_transaction(scope_id, scope_id):
        if expected is not None:
            await expected.require(brain, scope_id)
        current, state = await _recheck(brain, scope_id, plan.before)
        state.respite_version += 1
        state.return_at = current.as_of.timestamp()
        state.return_turn = current.turn
        state.return_action = plan.action
        state.return_origin = plan.origin
        await brain.homeostasis.save_state(scope_id, state)
        status = "ready" if plan.action == "return" else plan.action
        return replace(current, status=status, version=state.respite_version)


async def begin_return(
    brain: BrainEngine, scope_id: str, ticket: ReturnView, *, run_ttl_minutes: int = 15,
) -> DurableIntention:
    """Claim only the chosen job. The worker must still supply evidence of actual work."""
    if not scope_id.strip() or ticket.scope_id != scope_id or ticket.status != "ready":
        raise ValueError("explicit readiness required")
    if not isinstance(brain.store, AtomicIngestStore):
        raise RuntimeError("voluntary return requires transactional storage")
    async with brain.homeostasis._lock_for(scope_id), brain.store.ingest_transaction(scope_id, scope_id):
        current, state = await _recheck(brain, scope_id, ticket)
        # Already inside the claim transaction. Roll back if another row was selected.
        job = await brain.intentions._claim(scope_id, run_ttl_minutes)
        if job is None or job.intention_id != current.intention_id or job.status != "running":
            raise ValueError("interrupted job is no longer available")
        # Keep the committed origin through this claim. A later choice or break supersedes it.
        state.held_intention = None
        state.return_action, state.return_turn, state.return_at = "pending", -1, None
        state.respite_version += 1
        await brain.homeostasis.save_state(scope_id, state)
        return job
