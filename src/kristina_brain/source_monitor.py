"""Read-only attribution of directly recalled sources, without conversation text.

The host authenticates the relationship, resolves the journal entries and marks
which statements refer to the same subject and edit. The monitor establishes
order and provenance only. A quote never certifies the content of a manuscript.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from .episodes import tags
from .expectations import _validate_ids
from .provenance import MemorySource
from .routing import active_zones

if TYPE_CHECKING:
    from .engine import BrainEngine

Row = dict[str, Any]


@dataclass(frozen=True, slots=True)
class SourceRef:
    source: MemorySource
    revision: int  # Dialogue order, independent of attention rank and wall time.


@dataclass(frozen=True, slots=True)
class Attribution:
    status: Literal["quote", "unavailable", "ambiguous"]
    source_id: str | None = None


@dataclass(frozen=True, slots=True)
class SourceSnapshot:
    scope_id: str
    revision: int  # Memory state revision, distinct from the dialogue revision.
    status: Literal["ok", "unavailable", "ambiguous", "stale"]
    sources: tuple[SourceRef, ...] = ()

    async def is_current(self, brain: BrainEngine, scope_id: str) -> bool:
        """Recheck after resolving host rows. This does not lock a future delivery."""
        if scope_id != self.scope_id or self.status == "stale":
            return False
        if not (await brain.profile_for(scope_id)).memory_routing:
            return False
        state = await brain.store.get_expectation_state(scope_id) or {}
        return bool(state.get("rev", 0) == self.revision)

    def before_edit(self, *, statements: set[str], edits: set[str]) -> Attribution:
        """Pick the only witnessed statement before one edit in this bounded set.

        Pass *all* relevant candidates, including later retellings. Never resolve
        a tie by activation, by text order in the prompt or by a source ID.
        """
        if self.status == "ambiguous" or statements & edits or len(edits) > 1:
            return Attribution("ambiguous")
        if self.status != "ok" or not statements or not edits:
            return Attribution("unavailable")
        own = {
            ref.source.source_id: ref for ref in self.sources
            if ref.source.channel == "reply" and ref.source.kind == "statement" and ref.source.delivery_id
        }
        if not (statements | edits) <= own.keys():
            return Attribution("unavailable")
        edit = own[next(iter(edits))]
        earlier = []
        for sid in statements:
            ref = own[sid]
            before = ref.revision < edit.revision
            t, cut = ref.source.occurred_at, edit.source.occurred_at
            if ref.revision == edit.revision or (t != cut and (t < cut) != before):
                return Attribution("ambiguous")
            if before:
                earlier.append(sid)
        if len(earlier) > 1:
            return Attribution("ambiguous")
        return Attribution("quote", earlier[0]) if earlier else Attribution("unavailable")


def _resolve(trace: Row, entry: Row, observer: str, query: set[str]) -> SourceRef | None:
    saved = entry["source"]
    origin = trace.get("origin") or {}
    revision = saved.get("revision")
    if (
        type(revision) is not int or revision < 1
        or type(origin.get("revision")) is not int or type(trace.get("revision")) is not int
        or trace["revision"] != revision
        or saved["observer_id"] != observer
        or "associative" not in active_zones(entry)
        or not query.intersection(entry["cues"], trace.get("matched", ()))
        or any(trace.get(k) != saved[k] for k in ("source_id", "channel", "event_id"))
        or trace.get("source") != saved["kind"]
        or any(origin.get(k) != saved[k] for k in (
            "revision", "observer_id", "author_id", "source_id", "channel", "event_id", "kind", "occurred_at",
        ))
    ):
        return None
    source = MemorySource.model_validate({k: saved.get(k) for k in MemorySource.model_fields})
    return SourceRef(source, revision)


async def monitor_sources(
    brain: BrainEngine, scope_id: str, *, observer_id: str, cues: list[str],
) -> SourceSnapshot:
    """Resolve at most seven direct journal hits from one fresh, scoped read.

    There is no caller-supplied attention snapshot. Rejoin the selected IDs in
    one batch for receipts and current interpretations. A concurrent change
    invalidates the entire batch rather than leaving a misleading single hit.
    """
    _validate_ids(observer_id=observer_id)
    query = tags(cues)
    recall = await brain.recall_memory(scope_id, cues=query, limit=7)
    rev = recall["revision"]
    if recall["attention"]["ambiguous"]:
        return SourceSnapshot(scope_id, rev, "ambiguous")
    direct = [
        item for item in recall["working"]
        if item["zone"] == "association" and item["reason"] == "direct" and "origin" in item
    ]
    if not direct:
        return SourceSnapshot(scope_id, rev, "unavailable")
    ids = sorted({item["source_id"] for item in direct})
    entries = await brain.store.find_memory_entries(scope_id, (), source_ids=ids, limit=len(ids))
    by_id = {entry["source"]["source_id"]: entry for entry in entries}
    stale = SourceSnapshot(scope_id, rev, "stale")
    if len(by_id) != len(entries) or set(by_id) != set(ids):
        return stale
    query_set = set(query)
    refs: dict[str, SourceRef] = {}
    for item in direct:
        sid = item["source_id"]
        ref = _resolve(item, by_id[sid], observer_id, query_set)
        if ref is None or (sid in refs and refs[sid] != ref):
            return stale
        refs[sid] = ref
    ordered = tuple(sorted(refs.values(), key=lambda r: r.revision))
    snapshot = SourceSnapshot(scope_id, rev, "ok", ordered)
    return snapshot if await snapshot.is_current(brain, scope_id) else stale
