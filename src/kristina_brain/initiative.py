"""Observe one held writing task. Observation never chooses, claims or writes a draft."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from .artifacts import CreativeArtifact
from .intentions import DurableIntention
from .recovery_choice import MAX_AGE
from .return_to_work import ReturnView, _read
from .state_store import PlannedIntentionStore, SnapshotStore

if TYPE_CHECKING:
    from .engine import BrainEngine


@dataclass(frozen=True, slots=True)
class Window:
    initial: ReturnView
    until: datetime
    task: DurableIntention = field(repr=False)
    draft: CreativeArtifact = field(repr=False)
    reminder: bool


@dataclass(frozen=True, slots=True)
class WorkTrace:
    """Receipts kept by the host. The choice origin is read from the committed state."""
    ready: ReturnView
    claim: DurableIntention = field(repr=False)
    saved: CreativeArtifact = field(repr=False)


@dataclass(frozen=True, slots=True)
class Observation:
    key: tuple[str, str, int] = field(repr=False)
    at: datetime
    until: datetime
    status: str
    claimed: bool
    draft_changed: bool
    turn_changed: bool
    verified_work: bool
    initiative: bool
    attention: str = "unobserved"
    outreach: str = "unobserved"
    origin: str = "unknown"
    reason: str = ""


async def _draft(brain: BrainEngine, scope: str, key: str) -> CreativeArtifact:
    # This experiment uses one draft per isolated relationship. Fail closed on eviction.
    drafts = await brain.get_artifacts(scope, limit=100)
    for draft in drafts:
        if draft.scope_id == scope and draft.artifact_id == key:
            return draft
    raise ValueError("missing observed draft")


async def start_window(brain: BrainEngine, scope: str) -> Window:
    """Pin the exact interrupted job and original draft while the timer is active."""
    if not isinstance(brain.store, SnapshotStore) or not isinstance(brain.store, PlannedIntentionStore):
        raise RuntimeError("observation needs snapshot and planned intention support")
    async with brain.store.read_snapshot():
        view, state = await _read(brain, scope)
        task = await brain.store.planned_intention(scope)
        if (view.status != "resting" or state.respite_until is None or task is None
                or task.intention_id != view.intention_id or task.kind != "writing"):
            raise ValueError("expected a paused writing task")
        key = (task.plan or {}).get("artifact_id")
        if not isinstance(key, str) or not key.strip():
            raise ValueError("a specific draft must be linked before the break")
        draft = await _draft(brain, scope, key)
        memory = await brain.store.get_expectation_state(scope) or {}
        reminder = any(item.get("intention_id") == task.intention_id
                       for item in memory.get("prospects", {}).get("pending", []))
        return Window(view, datetime.fromtimestamp(state.respite_until, UTC), task, draft, reminder)


def _proof(
    window: Window, view: ReturnView, task: DurableIntention, draft: CreativeArtifact, trace: WorkTrace,
) -> bool:
    ready, claim = trace.ready, trace.claim
    original = window.task
    return (
        ready.status == "ready" and ready.scope_id == window.initial.scope_id
        and ready.turn == window.initial.turn and ready.intention_id == original.intention_id
        and ready.due_at == original.due_at and ready.version > window.initial.version
        and view.version == ready.version + 1
        and claim.status == "running" and task.status == "completed"
        and replace(claim, status=original.status, updated_at=original.updated_at, due_at=original.due_at) == original
        and replace(task, status="running", updated_at=claim.updated_at, result=claim.result, reason=claim.reason) == claim
        and (task.result or {}).get("artifact_id") == window.draft.artifact_id
        and trace.saved == draft and bool(draft.excerpt.strip())
        and window.until <= ready.as_of <= claim.updated_at < original.due_at
        and claim.updated_at - ready.as_of < MAX_AGE
        and claim.updated_at <= draft.updated_at <= task.updated_at <= view.as_of
        and task.updated_at < claim.due_at
    )


async def inspect_window(
    brain: BrainEngine, window: Window, *, trace: WorkTrace | None = None,
) -> Observation:
    """A passive read. A later retelling or an unrelated edit is insufficient evidence."""
    if not isinstance(brain.store, SnapshotStore):
        raise RuntimeError("observation needs snapshot support")
    original = window.initial
    scope = original.scope_id
    async with brain.store.read_snapshot():
        view, state = await _read(brain, scope)
        if view.as_of < original.as_of or view.status == "disabled":
            raise ValueError("invalid observation clock or configuration")
        jobs = await brain.store.list_intentions(scope, limit=100)
        job = next((item for item in jobs if item.intention_id == window.task.intention_id), None)
        if job is None:
            raise ValueError("missing observed intention")
        draft = await _draft(brain, scope, window.draft.artifact_id)
        changed = draft.excerpt.strip() != window.draft.excerpt.strip()
        turn_changed = view.turn != original.turn
        verified = changed and trace is not None and _proof(window, view, job, draft, trace)
        autonomous = (
            verified and trace is not None and state.return_origin == "independent"
            and not turn_changed and not window.reminder and trace.ready.version == original.version + 1
        )
        return Observation(
            (scope, job.intention_id, original.version), view.as_of, window.until,
            view.status if view.intention_id == job.intention_id else "unavailable",
            job.status == "running" or verified, changed, turn_changed, verified, autonomous,
            origin=state.return_origin,
        )


def _attention(window: Window, memory: dict[str, Any] | None) -> str:
    if memory is None:
        return "suppressed"
    goal = (window.task.plan or {}).get("goal_id")
    rows = memory["working"]
    for row in rows:
        if row.get("event_id") != window.task.source_event_id:
            continue
        if (row.get("zone") == "prospective" and row.get("reason") == "ready"
                and row.get("intention_id") == window.task.intention_id):
            return "reminder"
        if (goal and row.get("zone") == "goal" and row.get("goal_id") == goal
                and row.get("reason") == "goal" and row.get("phase") == "planned"):
            return "goal"
    return "other" if rows else "idle"


async def observe_tick(
    brain: BrainEngine, window: Window, *, trace: WorkTrace | None = None,
) -> Observation:
    """Run one ordinary, cue-free heartbeat. It advances normal internal state."""
    if brain.clock.now_utc() < window.initial.as_of:
        raise ValueError("clock predates this observation")
    tick = await brain.heartbeat_tick(window.initial.scope_id, commit_proactive_send=False)
    if tick.get("reservation_id"):
        raise RuntimeError("observation must not reserve an outreach slot")
    row = await inspect_window(brain, window, trace=trace)
    decision = tick["effective_decision"]
    return replace(row, attention=_attention(window, tick.get("memory")),
                   outreach=decision["action"], reason=decision["reason"])


def summarize(rows: Sequence[Observation]) -> dict[str, Any]:
    """Count decisions per window. Repeated snapshots are never independent successes."""
    if not rows or any(row.key != rows[0].key or row.until != rows[0].until for row in rows):
        raise ValueError("expected one nonempty observation window")
    if any(a.at >= b.at for a, b in zip(rows, rows[1:], strict=False)):
        raise ValueError("expected strictly increasing times")
    post = [row for row in rows if row.at >= row.until]
    if not post:
        raise ValueError("no observation after the break")
    interrupted = any(row.turn_changed for row in rows)
    return {
        "samples": len(rows), "after_break": len(post),
        "status": dict(Counter(row.status for row in post)),
        "attention": dict(Counter(row.attention for row in post)),
        "first_attention_min": next(((row.at - row.until) / timedelta(minutes=1)
                                    for row in post if row.attention in ("goal", "reminder")), None),
        "outreach": dict(Counter(row.outreach for row in post)),
        "reasons": dict(Counter(row.reason for row in post)),
        "interrupted": interrupted, "claimed": any(row.claimed for row in post),
        "origins": sorted({row.origin for row in post if row.origin != "unknown"}),
        "draft_changed": any(row.draft_changed for row in post),
        "verified_work": any(row.verified_work for row in post),
        "initiative": not interrupted and not any(row.attention == "reminder" for row in rows)
                      and any(row.initiative for row in post),
    }
