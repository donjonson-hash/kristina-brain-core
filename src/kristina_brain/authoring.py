"""Optional interpretations of delivered prose, isolated from witnessed work revisions."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

from .authoring_ru import opening_query
from .expectations import _validate_ids
from .routing import _reading, active_zones
from .state_store import StateStore

if TYPE_CHECKING:
    from .engine import BrainEngine
    from .provenance import MemorySource

Row = dict[str, Any]
_PREFIX = "authorship.v1."


def _markers(keys: Row, index: str, *, query: bool) -> list[str]:
    """An explicit title must match exactly. An untitled mention can match by topic."""
    title = [f"@{index}.title.{key}" for key in keys["titles"]]
    if title and query:
        return title
    if query and keys["about"]:
        return [f"@{index}.topic.{keys['about']}"]
    forms = [f"@{index}.form.{keys['form']}"] if keys["form"] else []
    return title + forms + [f"@{index}.topic.{key}" for key in keys["subjects"]]


def _active(entry: Row, observer: str, kind: str, basis: str | None = None) -> bool:
    source = entry["source"]
    if (
        source["observer_id"] != observer or source["author_id"] != observer
        or source["channel"] != "reply" or source["kind"] != "statement" or not source.get("delivery_id")
        or "work_revision" in source or type(source["revision"]) is not int
        or not {"creative", "autobiographical", "associative"}.issubset(active_zones(entry))
    ):
        return False
    current: Row = next((n for n in reversed(entry["interpretations"]) if n["zone"] == "creative"), {})
    return bool(
        current.get("router_version") == 1 and current.get("interpretation_id") == "auto.v1.creative"
        and current.get("meaning_id") == _PREFIX + kind and current.get("basis_source_id") == basis
        and current.get("source_id") == source["source_id"] and current.get("source_revision") == source["revision"]
    )


async def _roots(store: StateStore, scope: str, keys: Row) -> list[Row]:
    # The second match is a veto. Never select by the most recent mention.
    cues = _markers(keys, "draft", query=True)
    matches = await store.find_memory_entries(scope, cues, limit=2) if cues else []
    if not matches and keys["form"]:
        matches = await store.find_memory_entries(scope, [f"@draft.form.{keys['form']}"], limit=2)
    return matches


async def append_reading(
    store: StateStore, scope: str, source: Row, hints: Row, notes: list[Row], cues: list[str], now: datetime,
) -> None:
    """Prepare one tentative creative reading inside the source registration CAS loop."""
    kind = hints["kind"]
    basis = None
    if kind == "create" and hints["retrospective"]:
        # A later account of the first version cannot replace a prior mention of that work.
        prior = _markers(hints, "mentioned", query=True)
        if prior and await store.find_memory_entries(scope, prior, limit=1):
            kind = "recall"
    if kind == "create":
        cues.append("@authorship.opening")
        cues.extend(_markers(hints, "draft", query=False))
        if hints["about"]:
            cues.append(f"@draft.about.{hints['about']}")
    else:
        roots = await _roots(store, scope, hints)
        if not roots and hints["implicit_edit"] and not hints["titles"] and not hints["about"]:
            # A short, elliptical editing remark can refer to the sole recent project.
            # This fallback is never used to answer a question or to resolve ambiguity.
            only = await store.find_memory_entries(scope, ["@authorship.opening"], limit=2)
            if len(only) == 1 and source["revision"] - only[0]["source"]["revision"] <= 4:
                roots = only
        if kind == "edit" and len(roots) == 1 and not hints["titles"]:
            # Incidental details can recur in unrelated works. Respect a declared topic
            # even when the single recent draft would otherwise permit an elliptical edit.
            declared = {c.removeprefix("@draft.about.") for c in roots[0]["cues"] if c.startswith("@draft.about.")}
            subjects = {hints["about"]} if hints["about"] else set(hints["subjects"])
            if declared and declared.isdisjoint(subjects):
                roots = []
        if len(roots) == 1 and _active(roots[0], source["observer_id"], "create"):
            root = roots[0]["source"]
            if root["revision"] < source["revision"] and (
                datetime.fromisoformat(root["occurred_at"]) <= datetime.fromisoformat(source["occurred_at"])
            ):
                basis = root["source_id"]
                if kind == "edit":
                    cues.append("@edited." + basis)
    if hints["needs_topic"] and basis is None:
        return
    if kind in {"create", "edit"}:
        cues.extend(_markers(hints, "mentioned", query=False))
    if cues and not any(n["zone"] == "associative" for n in notes):
        notes.append(_reading(source, "associative", "linked-cues", len(notes) + 1, now))
    reading = _reading(source, "creative", _PREFIX + kind, len(notes) + 1, now)
    reading["basis_source_id"] = basis
    notes.append(reading)


@dataclass(frozen=True, slots=True)
class Opening:
    """A scoped candidate for host inspection. It never contains the host's prose."""

    status: Literal["pass", "unavailable", "ambiguous", "stale", "candidate"]
    scope_id: str
    revision: int
    first: MemorySource | None = None
    edit: MemorySource | None = None

    async def is_current(self, brain: BrainEngine, scope_id: str) -> bool:
        if self.status != "candidate" or self.scope_id != scope_id or not (await brain.profile_for(scope_id)).memory_routing:
            return False
        state = await brain.store.get_expectation_state(scope_id) or {}
        return bool(state.get("rev", 0) == self.revision)


async def recall_opening(brain: BrainEngine, scope_id: str, *, observer_id: str, question: str) -> Opening:
    """Resolve one author's likely original and an observed later statement about an edit.

    Require the same scope after resolving both sources. The caller still has to verify
    the host's exact words, original roles and delivery receipts before displaying them.
    """
    from .provenance import MemorySource

    if not isinstance(scope_id, str) or not scope_id.strip():
        raise ValueError("scope_id must be non-empty")
    _validate_ids(observer_id=observer_id)
    keys = opening_query(scope_id, question)
    if keys is None or not (await brain.profile_for(scope_id)).memory_routing:
        return Opening("pass", scope_id, 0)
    state = await brain.store.get_expectation_state(scope_id) or {}
    rev = state.get("rev", 0)
    unavailable = Opening("unavailable", scope_id, rev)
    if state.get("source_heads", {}).get("observer_id") != observer_id:
        return unavailable
    if len(keys["titles"]) > 1:
        return Opening("ambiguous", scope_id, rev)
    roots = await _roots(brain.store, scope_id, keys)
    if len(roots) > 1:
        return Opening("ambiguous", scope_id, rev)
    if not roots or not _active(roots[0], observer_id, "create"):
        return unavailable
    root = roots[0]["source"]
    hits = await brain.store.find_memory_entries(scope_id, ["@edited." + root["source_id"]], limit=1)
    if not hits or not _active(hits[0], observer_id, "edit", root["source_id"]):
        return unavailable
    later = hits[0]["source"]
    first, edit = (MemorySource.model_validate({k: r.get(k) for k in MemorySource.model_fields}) for r in (root, later))
    if root["revision"] >= later["revision"] or first.occurred_at > edit.occurred_at:
        return unavailable
    result = Opening("candidate", scope_id, rev, first, edit)
    return result if await result.is_current(brain, scope_id) else Opening("stale", scope_id, rev)
