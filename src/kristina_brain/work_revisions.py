"""Relationship-local reads of explicit revisions. The host retains all text."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from ._source_read import current_source_read, dialogue_turn
from .expectations import _validate_ids
from .provenance import MemorySource, RevisionRef, WorkRevision
from .routing import active_zones, work_cue

if TYPE_CHECKING:
    from .engine import BrainEngine


@dataclass(frozen=True, slots=True)
class WorkEntry:
    source: MemorySource
    ref: RevisionRef
    previous: RevisionRef | None

    @property
    def revision(self) -> int:
        return self.ref.revision


@dataclass(frozen=True, slots=True)
class WorkVersions:
    scope_id: str
    observer_id: str
    work_id: str
    revision: int  # Memory snapshot, distinct from an individual dialogue revision.
    status: Literal["ok", "unavailable", "stale"]
    first: WorkEntry | None = None
    latest: WorkEntry | None = None
    turn: int | None = field(default=None, kw_only=True)

    async def is_current(self, brain: BrainEngine, scope_id: str) -> bool:
        """Call again after resolving exact words and delivery in the host journal."""
        if self.status != "ok" or self.scope_id != scope_id:
            return False
        return await current_source_read(brain, scope_id, self.revision, self.turn)


def _entry(row: dict[str, Any], scope: str, observer: str, work: str, *, endpoint: bool = True) -> WorkEntry | None:
    data = row["source"]
    if (
        data.get("observer_id") != observer or data.get("kind") != "statement"
        or data.get("channel") != "reply" or work_cue(work) not in row["cues"]
        or (endpoint and not {"associative", "autobiographical"}.issubset(active_zones(row)))
    ):
        return None
    try:
        link = WorkRevision.model_validate(data.get("work_revision"))
        source = MemorySource.model_validate({k: data.get(k) for k in MemorySource.model_fields})
        ref = RevisionRef.in_scope(scope, source_id=source.source_id, revision=data["revision"])
    except (KeyError, ValueError):
        return None
    if link.work_id != work or (work_cue(work, first=True) in row["cues"]) != (link.previous is None):
        return None
    return WorkEntry(source, ref, link.previous)


async def read_work_versions(
    brain: BrainEngine, scope_id: str, *, observer_id: str, work_id: str,
) -> WorkVersions:
    """Read bounded endpoints even when no recent text or active topic mentions the work."""
    if not isinstance(scope_id, str) or not scope_id.strip():
        raise ValueError("scope_id must be non-empty")
    _validate_ids(observer_id=observer_id, work_id=work_id)
    turn = await dialogue_turn(brain, scope_id)
    state = await brain.store.get_expectation_state(scope_id) or {}
    rev = state.get("rev", 0)
    unavailable = WorkVersions(scope_id, observer_id, work_id, rev, "unavailable")
    if not (await brain.profile_for(scope_id)).memory_routing:
        return unavailable
    if state.get("source_heads", {}).get("observer_id") != observer_id:
        return unavailable
    # Always select the actual head, even if withdrawn. Never silently return an older one.
    roots = await brain.store.find_memory_entries(scope_id, [work_cue(work_id, first=True)], limit=2)
    heads = await brain.store.find_memory_entries(scope_id, [work_cue(work_id)], limit=2)
    if len(roots) != 1 or not heads:
        return unavailable
    first = _entry(roots[0], scope_id, observer_id, work_id)
    latest = _entry(heads[0], scope_id, observer_id, work_id)
    if first is None or latest is None or first.previous is not None:
        return unavailable
    if len(heads) == 1:
        if first != latest:
            return unavailable
    else:
        # An intermediate revision is checked only for structural continuity. Its
        # interpretations affect its own visibility, never the two visible endpoints.
        parent = _entry(heads[1], scope_id, observer_id, work_id, endpoint=False)
        if (
            parent is None or latest.previous != parent.ref
            or not first.revision <= parent.revision < latest.revision
            or not first.source.occurred_at <= parent.source.occurred_at <= latest.source.occurred_at
            or (parent.previous is None) != (parent == first)
        ):
            return unavailable
    result = WorkVersions(scope_id, observer_id, work_id, rev, "ok", first, latest, turn=turn)
    if not await result.is_current(brain, scope_id):
        return WorkVersions(scope_id, observer_id, work_id, rev, "stale")
    return result
