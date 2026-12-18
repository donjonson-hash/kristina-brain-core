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


def _before(earlier: Row, later: Row) -> bool:
    return bool(
        earlier["revision"] < later["revision"]
        and datetime.fromisoformat(earlier["occurred_at"]) <= datetime.fromisoformat(later["occurred_at"])
    )


def _values(entry: Row, prefix: str) -> set[str]:
    return {cue.removeprefix(prefix) for cue in entry["cues"] if cue.startswith(prefix)}


async def _named(store: StateStore, scope: str, keys: Row, observer: str) -> list[Row]:
    # Titles and renames share a namespace. A second match always vetoes the choice.
    cues = _markers(keys, "draft", query=True)
    cues.append(f"@draft.conflict.{keys['form']}")
    matches = await store.find_memory_entries(scope, cues, limit=2)
    if not matches and keys["form"]:
        matches = await store.find_memory_entries(scope, [f"@draft.form.{keys['form']}"], limit=2)
    if len(matches) != 1 or "@authorship.rename" not in matches[0]["cues"]:
        return matches
    rename = matches[0]
    basis = next((n["basis_source_id"] for n in rename["interpretations"] if n["zone"] == "creative"), None)
    if not basis or not _active(rename, observer, "edit", basis):
        return []
    roots = await store.find_memory_entries(scope, (), source_ids=[basis], limit=1)
    if not roots or not _active(roots[0], observer, "create") or not _before(roots[0]["source"], rename["source"]):
        return []
    return [{**roots[0], "via": rename["source"]}]


async def _by_details(store: StateStore, scope: str, keys: Row) -> list[Row]:
    """Only vote with distinct details of originals. Never learn a topic from a retelling."""
    cues = {f"@draft.detail.{v}" for v in keys.get("details", ())}
    if len(cues) < 2:
        return []
    candidates = await store.find_memory_entries(scope, sorted(cues), limit=9)
    if len(candidates) > 8:
        return candidates  # incomplete shortlist, force abstention
    scored = [(len(cues.intersection(row["cues"])), row) for row in candidates]
    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored or scored[0][0] < 2:
        return []
    if len(scored) > 1 and scored[0][0] - scored[1][0] < 2:
        return candidates
    best = scored[0][1]
    declared = _values(best, "@draft.about.")
    if declared and keys["about"] and keys["about"] not in declared and not keys.get("part"):
        return []
    if keys["about"] and f"@draft.topic.{keys['about']}" not in best["cues"]:
        return []
    return [best]


async def _roots(store: StateStore, scope: str, keys: Row, observer: str) -> list[Row]:
    if keys["titles"]:
        return await _named(store, scope, keys, observer)
    # A previously unseen name needs both an explicit change of name and independent details.
    if keys.get("alias"):
        return await _by_details(store, scope, keys)
    cues = _markers(keys, "draft", query=True)
    matches = await store.find_memory_entries(scope, cues, limit=2) if cues else []
    if len(matches) > 1:
        return await _by_details(store, scope, keys) or matches
    if len(matches) == 1 and keys.get("kind") == "edit":
        declared = _values(matches[0], "@draft.about.")
        subjects = {keys["about"]} if keys["about"] else set(keys["subjects"])
        if declared and declared.isdisjoint(subjects):
            return await _by_details(store, scope, keys)
    if not matches and not keys["about"]:
        return await _by_details(store, scope, keys)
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
        if hints["form"]:
            prior.append(f"@mentioned.form.{hints['form']}")
        if prior and await store.find_memory_entries(scope, prior, limit=1):
            kind = "recall"
    if kind == "create":
        cues.append("@authorship.opening")
        cues.extend(_markers(hints, "draft", query=False))
        cues.extend(f"@draft.detail.{v}" for v in hints.get("details", ()))
        if hints["about"]:
            cues.append(f"@draft.about.{hints['about']}")
    else:
        observer = source["observer_id"]
        roots = await _roots(store, scope, hints, observer)
        alias = hints.get("alias")
        if alias and len(roots) == 1:
            # Do not chain renames or turn a second project's title into an alias.
            occupied = [f"@draft.{field}.{alias[field]}" for field in ("title", "form")]
            occupied.append(f"@draft.conflict.{alias['form']}")
            if await store.find_memory_entries(scope, occupied, limit=1):
                # Keep a veto so the next turn cannot silently edit the other work.
                cues.append(f"@draft.conflict.{alias['form']}")
                roots = []
            elif "via" in roots[0]:
                roots = []
        if not roots and hints["implicit_edit"] and not hints["titles"] and not hints["about"]:
            # A short, elliptical editing remark can refer to the sole recent project.
            # This fallback is never used to answer a question or to resolve ambiguity.
            only = await store.find_memory_entries(scope, ["@authorship.opening"], limit=2)
            if (len(only) == 1 and not _values(only[0], "@draft.about.")
                    and source["revision"] - only[0]["source"]["revision"] <= 4):
                roots = only
        if len(roots) == 1 and _active(roots[0], observer, "create"):
            root = roots[0]["source"]
            via = roots[0].get("via")
            if _before(via or root, source):
                basis = root["source_id"]
                if kind == "edit":
                    cues.append("@edited." + basis)
                    if alias:
                        cues.extend(("@authorship.rename", f"@draft.title.{alias['title']}", f"@draft.form.{alias['form']}"))
                        cues.extend((f"@mentioned.title.{alias['title']}", f"@mentioned.form.{alias['form']}"))
                    if via:
                        cues.append("@via." + via["source_id"])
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
    via: MemorySource | None = None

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
    roots = await _roots(brain.store, scope_id, keys, observer_id)
    if len(roots) > 1:
        return Opening("ambiguous", scope_id, rev)
    if not roots or not _active(roots[0], observer_id, "create"):
        return unavailable
    root = roots[0]["source"]
    hits = await brain.store.find_memory_entries(scope_id, ["@edited." + root["source_id"]], limit=1)
    if not hits or not _active(hits[0], observer_id, "edit", root["source_id"]):
        return unavailable
    later = hits[0]["source"]
    if not _before(root, later):
        return unavailable
    via = roots[0].get("via")
    # A later edit may depend on a rename even when the question uses the old title.
    dependencies = _values(hits[0], "@via.")
    if dependencies:
        if len(dependencies) != 1:
            return unavailable
        rows = await brain.store.find_memory_entries(scope_id, (), source_ids=sorted(dependencies), limit=1)
        if (not rows or "@authorship.rename" not in rows[0]["cues"]
                or not _active(rows[0], observer_id, "edit", root["source_id"])):
            return unavailable
        dependency = rows[0]["source"]
        if not _before(root, dependency) or not _before(dependency, later):
            return unavailable
        if via and via != dependency:
            return unavailable
        via = dependency

    def ref(record: Row) -> MemorySource:
        return MemorySource.model_validate({k: record.get(k) for k in MemorySource.model_fields})

    result = Opening("candidate", scope_id, rev, ref(root), ref(later), ref(via) if via and via != later else None)
    return result if await result.is_current(brain, scope_id) else Opening("stale", scope_id, rev)
