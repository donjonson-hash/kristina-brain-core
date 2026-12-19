"""Optional interpretations of delivered prose, isolated from witnessed work revisions."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

from ._source_read import current_source_read, dialogue_turn
from .authoring_ru import meaning_query, opening_query
from .expectations import _validate_ids
from .routing import _reading, active_zones
from .state_store import StateStore

if TYPE_CHECKING:
    from .engine import BrainEngine
    from .provenance import MemorySource

Row = dict[str, Any]
_PREFIX = "authorship.v1."


def _markers(keys: Row, index: str, *, query: bool) -> list[str]:
    """Check exact titles before inflections. An untitled mention can match by topic."""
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


def _forms(keys: Row) -> list[str]:
    # A pending hint written by the earlier reader has only its single form.
    return list(keys.get("forms", [keys["form"]] if keys["form"] else []))


async def _named(store: StateStore, scope: str, keys: Row, observer: str) -> list[Row]:
    # Titles and renames share a namespace. A second match always vetoes the choice.
    cues = _markers(keys, "draft", query=True)
    forms = _forms(keys)
    cues.extend(f"@draft.conflict.{form}" for form in forms or [keys["form"]])
    matches = await store.find_memory_entries(scope, cues, limit=2)
    if not matches and forms:
        matches = await store.find_memory_entries(scope, [f"@draft.form.{form}" for form in forms], limit=2)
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
    # A reader may name a place or object rather than the protagonist.
    # Require the longer subject stem and independent corroboration. A
    # four-letter prefix on its own cannot overrule a different topic.
    if declared and keys["about"] and keys["about"] not in declared and not keys.get("part"):
        return []
    if keys["about"] and f"@draft.topic.{keys['about']}" not in best["cues"]:
        if keys.get("kind") or scored[0][0] < 3 or keys.get("about_detail") not in _values(best, "@draft.detail."):
            return []
    return [best]


async def _by_subject(store: StateStore, scope: str, keys: Row, observer: str) -> list[Row]:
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


def _role_keys(hints: Row) -> dict[str, str]:
    return {role: f"@draft.role.{role}.{value}" for role, value in hints.get("roles", {}).items()}


def _contrast(keys: Row, matches: list[Row]) -> Row | None:
    """Separate two untitled works by a distinctive detail in a shared context."""
    if len(matches) != 2 or any(_values(row, "@draft.title.") for row in matches):
        return None
    query = set(keys.get("details", ()))
    left, right = (query & _values(row, "@draft.detail.") for row in matches)
    if not left & right:
        return None
    # Neither recency nor a single word is sufficient. A detail exclusive to
    # each side signals conflicting evidence, even if one side has more votes.
    if left > right:
        return matches[0]
    if right > left:
        return matches[1]
    return None


def _detail_match(keys: Row, rows: list[Row]) -> list[Row] | None:
    """Check the whole shortlist before accepting a change of subject.

    A single draft must account for all overlapping details. Two exclusive
    details belonging to different drafts are a veto, even when one wins a
    majority. A topic and its inflected form are one piece of evidence.
    """
    if not rows or any(_values(row, "@draft.title.") for row in rows):
        return None
    wanted = set(keys["details"])
    overlaps = [wanted & _values(row, "@draft.detail.") for row in rows]
    covered = set().union(*overlaps)
    if len(covered) < 2:
        return None
    winners = [i for i, overlap in enumerate(overlaps) if overlap == covered]
    if not winners:
        return rows
    if len(winners) != 1:
        return None
    index = winners[0]
    best = rows[index]
    unique = covered.difference(*(hits for i, hits in enumerate(overlaps) if i != index))
    if not unique:
        return None
    if keys["about"] and set(keys.get("focus", ())).isdisjoint(covered):
        return None
    # An incidental setting is not sufficient to displace a declared topic
    # in a lone work. Require independent support from the same original.
    declared = _values(best, "@draft.about.")
    if keys["about"] and declared and keys["about"] not in declared and not keys.get("part"):
        same_subject = keys.get("about_detail") in _values(best, "@draft.focus.")
        # A four-letter prefix can change with grammatical case. A
        # matching subject stem still needs a second shared detail.
        if not (keys.get("personal") and same_subject):
            if len(rows) == 1 and (len(covered) < 3 or "@draft.single" not in best["cues"]):
                return None
    return [best]


def _by_deed(keys: Row, rows: list[Row]) -> list[Row] | None:
    """Distinguish actions by the same character only on compatible evidence."""
    deed = keys.get("deed")
    if not deed or not keys.get("personal") or any(_values(row, "@draft.title.") for row in rows):
        return None
    actor = [row for row in rows if deed["actor"] in _values(row, "@draft.agent.")]
    same = [row for row in actor if deed["action"] in _values(row, "@draft.deed.")]
    if not same:
        if actor and (len(actor) == len(rows) or any(
            deed["opposite"] in _values(row, "@draft.deed.") for row in actor
        )):
            return []
        return None
    if len(same) != 1:
        return None
    known = _values(same[0], "@draft.detail.")
    # The character may belong to one work but the object to another.
    others = set().union(*(_values(r, "@draft.detail.") for r in rows if r != same[0]))
    if others.difference(known).intersection(keys["details"]):
        return rows
    if keys.get("about") and known.isdisjoint(keys["focus"]):
        return None
    return same


async def _roots(store: StateStore, scope: str, keys: Row, observer: str) -> list[Row]:
    matches = await _by_subject(store, scope, keys, observer)
    roles = _role_keys(keys)
    if keys["titles"] or keys.get("alias") or keys.get("kind") in ("recall", "imagine"):
        return matches
    if not roles and not (keys.get("scene") or keys.get("personal")):
        return matches
    if len(matches) > 8:
        return matches
    # Consider the full union even after a unique short-prefix hit. The
    # other details can belong to a rival that prefix lookup never examined.
    lookup = list(roles.values()) + [f"@draft.detail.{v}" for v in keys["details"]]
    if keys.get("personal") and keys.get("deed"):
        lookup.append("@draft.agent." + keys["deed"]["actor"])
    rows = await store.find_memory_entries(scope, lookup, limit=9) if lookup else []
    if not rows or len(rows) > 8:
        return rows or matches
    if keys.get("implicit_view"):
        # Unnamed references require corroboration even for a single draft.
        return _detail_match(keys, rows) or []
    by_deed = _by_deed(keys, rows)
    if by_deed is not None:
        return by_deed
    actor = roles.get("actor")
    actors = [row for row in rows if actor and actor in row["cues"]]
    shifted = _detail_match(keys, rows)
    # A character in the edited scene may also be present in another
    # work. Prefer the explicitly named genre only with independent support.
    if (keys.get("kind") == "edit" and keys.get("genre") and not keys["about"]
            and len(rows) > 1 and all(_values(row, "@draft.genre.") for row in rows)):
        same = [row for row in rows if keys["genre"] in _values(row, "@draft.genre.")]
        if len(same) == 1:
            details = _values(same[0], "@draft.detail.").intersection(keys["details"])
            exclusive = details.difference(*(_values(r, "@draft.detail.") for r in rows if r != same[0]))
            if len(details) >= 2 and exclusive and (not shifted or same[0] in shifted):
                return same
            return rows
        if not same:
            return []
    if shifted and len(shifted) > 1:
        # An explicit authorial edit can introduce a new object from
        # another draft. Require the full subject plus corroboration.
        if len(matches) == 1 and keys.get("kind") == "edit" and keys.get("replacement"):
            known = _values(matches[0], "@draft.detail.")
            if keys.get("about_detail") in known and len(known.intersection(keys["details"])) >= 2:
                return matches
        if not keys.get("kind") and not keys.get("about") and len(actors) == 1:
            # A named actor outranks a secondary prop in a reader question.
            if _values(actors[0], "@draft.about.").intersection(keys["subjects"]):
                return actors
        return shifted
    if len(matches) == 1:
        if shifted and shifted[0]["source"]["source_id"] != matches[0]["source"]["source_id"]:
            return await _by_details(store, scope, keys) or rows
        return matches
    if shifted and (not actors or shifted[0] in actors):
        return shifted
    contrast = _contrast(keys, rows)
    if contrast and keys.get("kind") == "edit" and keys["about"]:
        if (keys["about"] not in _values(contrast, "@draft.topic.")
                and keys.get("about_detail") not in _values(contrast, "@draft.detail.")):
            contrast = None
    if contrast and (not actors or contrast in actors):
        return [contrast]
    if actor and not actors:
        return matches
    if not actor and len(roles) < 2:
        return matches
    candidates = actors or rows
    ranked = [(sum(v in row["cues"] for v in roles.values()), row) for row in candidates]
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    hits, best = ranked[0]
    if len(ranked) > 1 and hits <= ranked[1][0]:
        return candidates
    if len(matches) > 1:
        # Identical objects or settings can be parsed in different orders. Do
        # not turn that accident into a tie-breaker between neighbouring works.
        distinct = _values(best, "@draft.detail.").intersection(keys["details"])
        for rival in matches:
            if rival["source"]["source_id"] != best["source"]["source_id"]:
                distinct.difference_update(_values(rival, "@draft.detail."))
        directed = len(actors) == 1 and "item" in roles and roles["item"] in best["cues"]
        if not distinct and not directed and not (len(actors) == 1 and _values(best, "@draft.about.")):
            return matches
    if not actor and hits < 2:
        return matches
    if keys.get("kind") == "edit" and keys["about"] and f"@draft.topic.{keys['about']}" not in best["cues"]:
        # An explicit competing setting or work is stronger than a shared actor.
        if not actor or keys["about"] not in _values(best, "@draft.about."):
            return matches
    if actor and hits == 1 and len(actors) == 1:
        # A bare actor is useful for two adjacent works, but cannot overrule
        # a different declared topic, e.g. two settings with the same courier.
        declared = _values(best, "@draft.about.")
        if declared and declared.isdisjoint(keys["subjects"]):
            return matches
    return [best]


async def append_reading(
    store: StateStore, scope: str, source: Row, hints: Row, notes: list[Row], cues: list[str], now: datetime,
) -> None:
    """Prepare one tentative creative reading inside the source registration CAS loop."""
    kind = hints["kind"]
    basis = None
    if hints.get("stance") == "factual":
        cues.append("@authorship.doubt.fact")
    if kind == "create" and hints.get("needs_context"):
        # "I also wrote how ..." is elliptical. Require evidence of ongoing
        # writing in the same relationship, not just an ordinary message.
        recent = await store.find_memory_entries(scope, ["@authorship.opening"], limit=1)
        if (not recent or not _active(recent[0], source["observer_id"], "create")
                or not _before(recent[0]["source"], source)
                or source["revision"] - recent[0]["source"]["revision"] > 4):
            return
    if kind == "create" and hints["retrospective"]:
        # A later account of the first version cannot replace a prior mention of that work.
        prior = _markers(hints, "mentioned", query=True)
        if hints["form"] and not _forms(hints):
            return
        prior.extend(f"@mentioned.form.{form}" for form in _forms(hints))
        if prior and await store.find_memory_entries(scope, prior, limit=1):
            kind = "recall"
    if kind == "create":
        cues.append("@authorship.opening")
        if hints.get("genre") and not hints["titles"]:
            cues.append(f"@draft.genre.{hints['genre']}")
        if hints.get("single_sentence"):
            cues.append("@draft.single")
        cues.extend(_role_keys(hints).values())
        if hints.get("deed"):
            cues.extend(("@draft.agent." + hints["deed"]["actor"], "@draft.deed." + hints["deed"]["action"]))
        cues.extend(_markers(hints, "draft", query=False))
        cues.extend(f"@draft.detail.{v}" for v in hints.get("details", ()))
        if hints.get("about_detail"):
            cues.append(f"@draft.focus.{hints['about_detail']}")
        if hints["about"]:
            cues.append(f"@draft.about.{hints['about']}")
    else:
        observer = source["observer_id"]
        roots = await _roots(store, scope, hints, observer)
        alias = hints.get("alias")
        if alias and len(roots) == 1:
            # Do not chain renames or turn a second project's title into an alias.
            forms = _forms(alias)
            occupied = [f"@draft.title.{alias['title']}"]
            occupied.extend(f"@draft.{field}.{form}" for form in forms for field in ("form", "conflict"))
            if not forms or await store.find_memory_entries(scope, occupied, limit=1):
                # Keep a veto so the next turn cannot silently edit the other work.
                cues.extend(f"@draft.conflict.{form}" for form in forms or [alias["form"]])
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
                if kind == "rethink" and hints.get("personal"):
                    if hints.get("stance") == "unresolved":
                        cues.append("@suspended." + basis)
                    else:
                        cues.append("@meaning." + basis)
                        cues.append("@stance.tentative" if hints.get("stance") == "tentative" else "@stance.stated")
                if via and (kind == "edit" or hints.get("personal")):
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
class _View:
    """A scoped candidate for host inspection. It never contains the host's prose."""

    status: Literal["pass", "unavailable", "ambiguous", "stale", "candidate", "unresolved"]
    scope_id: str
    revision: int
    first: MemorySource | None = None
    turn: int | None = field(default=None, kw_only=True)

    async def is_current(self, brain: BrainEngine, scope_id: str) -> bool:
        if self.status != "candidate" or self.scope_id != scope_id:
            return False
        return await current_source_read(brain, scope_id, self.revision, self.turn)


@dataclass(frozen=True, slots=True)
class Opening(_View):
    edit: MemorySource | None = None
    via: MemorySource | None = None


Confidence = Literal["stated", "tentative", "unmarked"]


def _confidence(hit: Row) -> Confidence:
    if "@stance.tentative" in hit["cues"]:
        return "tentative"
    if "@stance.stated" in hit["cues"]:
        return "stated"
    # Legacy rows carry no evidence about how the writer qualified the reading.
    return "unmarked"


@dataclass(frozen=True, slots=True)
class Meaning(_View):
    """The writer's own delivered interpretations, independent of textual edits."""

    latest: MemorySource | None = None
    previous: MemorySource | None = None
    via: MemorySource | None = None
    latest_confidence: Confidence | None = None
    previous_confidence: Confidence | None = None


async def _dependency(
    store: StateStore, scope: str, observer: str, root: Row, entry: Row,
) -> Row | None:
    """Validate a recorded name change even on a lookup under the old title."""
    ids = _values(entry, "@via.")
    if len(ids) != 1:
        return None
    rows = await store.find_memory_entries(scope, (), source_ids=sorted(ids), limit=1)
    if (not rows or "@authorship.rename" not in rows[0]["cues"]
            or not _active(rows[0], observer, "edit", root["source_id"])):
        return None
    rename: Row = rows[0]["source"]
    if not _before(root, rename) or not _before(rename, entry["source"]):
        return None
    return rename


async def _read(
    brain: BrainEngine, scope_id: str, observer: str, question: str, *, personal: bool,
) -> Opening | Meaning:
    from .provenance import MemorySource

    if not isinstance(scope_id, str) or not scope_id.strip():
        raise ValueError("scope_id must be non-empty")
    _validate_ids(observer_id=observer)
    result_type = Meaning if personal else Opening
    keys = (meaning_query if personal else opening_query)(scope_id, question)
    if keys is None or not (await brain.profile_for(scope_id)).memory_routing:
        return result_type("pass", scope_id, 0)
    turn = await dialogue_turn(brain, scope_id)
    state = await brain.store.get_expectation_state(scope_id) or {}
    rev = state.get("rev", 0)
    unavailable = result_type("unavailable", scope_id, rev)
    if state.get("source_heads", {}).get("observer_id") != observer:
        return unavailable
    if len(keys["titles"]) > 1:
        return result_type("ambiguous", scope_id, rev)
    roots = await _roots(brain.store, scope_id, keys, observer)
    if len(roots) > 1:
        return result_type("ambiguous", scope_id, rev)
    if not roots or not _active(roots[0], observer, "create"):
        return unavailable
    root = roots[0]["source"]
    via = roots[0].get("via")
    kind, index = ("rethink", "@meaning.") if personal else ("edit", "@edited.")
    lookup = [index + root["source_id"]]
    pause = "@suspended." + root["source_id"]
    if personal:
        # The keys are mutually exclusive. Newest delivery wins even
        # when the latest interpretation is explicitly in doubt.
        lookup.append(pause)
    hits = await brain.store.find_memory_entries(scope_id, lookup, limit=2 if personal else 1)
    accepted: list[Row] = []
    for hit in hits:
        later = hit["source"]
        if not _active(hit, observer, kind, root["source_id"]) or not _before(root, later):
            break
        if accepted and not _before(later, accepted[-1]):
            break
        if personal and accepted and pause in hit["cues"]:
            break
        if _values(hit, "@via."):
            rename = await _dependency(brain.store, scope_id, observer, root, hit)
            if not rename or (via and via != rename):
                break
            via = rename
        if personal and pause in hit["cues"]:
            return Meaning("unresolved", scope_id, rev)
        accepted.append(later)
    # A withdrawal is a boundary. Never revive a previous meaning in its place.
    if not accepted:
        return unavailable

    def ref(record: Row) -> MemorySource:
        return MemorySource.model_validate({k: record.get(k) for k in MemorySource.model_fields})

    dependency = ref(via) if via and via != accepted[0] else None
    result: Opening | Meaning
    if personal:
        previous = ref(accepted[1]) if len(accepted) > 1 else None
        result = Meaning(
            "candidate", scope_id, rev, ref(root), ref(accepted[0]), previous, dependency,
            turn=turn, latest_confidence=_confidence(hits[0]),
            previous_confidence=_confidence(hits[1]) if previous else None,
        )
    else:
        result = Opening("candidate", scope_id, rev, ref(root), ref(accepted[0]), dependency, turn=turn)
    return result if await result.is_current(brain, scope_id) else result_type("stale", scope_id, rev)


async def recall_opening(brain: BrainEngine, scope_id: str, *, observer_id: str, question: str) -> Opening:
    """Resolve a likely original and a later edit for host inspection."""
    result = await _read(brain, scope_id, observer_id, question, personal=False)
    assert isinstance(result, Opening)
    return result


async def recall_meaning(brain: BrainEngine, scope_id: str, *, observer_id: str, question: str) -> Meaning:
    """Return references to what the author said a work meant to her. No edit is required.

    Resolve the exact host records, including any intermediate rename, check access
    and delivery, then call is_current before using the result.
    """
    result = await _read(brain, scope_id, observer_id, question, personal=True)
    assert isinstance(result, Meaning)
    return result


async def recall_authorship(
    brain: BrainEngine, scope_id: str, *, observer_id: str, question: str,
) -> Opening | Meaning:
    """Route the reader's question without requiring the host to label its intent."""
    from .reading_change import asks_why, recall_reading_change

    if asks_why(question):
        return await recall_reading_change(brain, scope_id, observer_id=observer_id, question=question)
    personal = meaning_query(scope_id, question) is not None
    return await _read(brain, scope_id, observer_id, question, personal=personal)
