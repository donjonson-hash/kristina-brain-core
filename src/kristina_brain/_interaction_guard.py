"""Inputs which must still agree before an isolated cycle can record a choice."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from ._source_read import dialogue_turn
from .artifacts import CreativeArtifact
from .intentions import DurableIntention
from .state_store import PlannedIntentionStore, SnapshotStore

if TYPE_CHECKING:
    from .engine import BrainEngine


@dataclass(frozen=True, slots=True, repr=False)
class Stamp:
    at: datetime
    turn: int
    revision: int
    owner: str | None
    profile: object
    physiology: object
    fast: object
    schedule: object
    job: DurableIntention | None
    draft: CreativeArtifact | None

    async def require(self, brain: BrainEngine, scope: str) -> None:
        """Called inside the same write transaction as the accepted choice."""
        if self != await _read(brain, scope):
            raise ValueError("interaction changed before commit")


async def _read(brain: BrainEngine, scope: str) -> Stamp:
    if not isinstance(brain.store, PlannedIntentionStore):
        raise RuntimeError("interaction requires planned intention support")
    memory = await brain.store.get_expectation_state(scope) or {}
    job = await brain.store.planned_intention(scope)
    key = (job.plan or {}).get("artifact_id") if job and job.kind == "writing" else None
    draft = None
    if isinstance(key, str) and key:
        draft = next((d for d in await brain.get_artifacts(scope, limit=100) if d.artifact_id == key), None)
        if draft is None:
            raise ValueError("missing linked draft")
    return Stamp(brain.clock.now_utc(), await dialogue_turn(brain, scope), memory.get("rev", 0),
                 memory.get("source_heads", {}).get("observer_id"), await brain.profile_for(scope),
                 await brain.store.get_homeostasis_state(scope), await brain.store.load_fast_state(scope),
                 await brain.store.get_proactive_schedule(scope), job, draft)


async def snapshot(brain: BrainEngine, scope: str) -> Stamp:
    if not isinstance(brain.store, SnapshotStore):
        raise RuntimeError("interaction requires snapshot support")
    async with brain.store.read_snapshot():
        return await _read(brain, scope)
