"""Private research replay. Resolve application originals before a shadow initiative probe."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from .affect_circuit import Frame, Probe, _probe
from .affect_contour import Binding
from .memory import _episodes
from .memory_neurons import attend
from .prospective import ready_prospects
from .provenance import MemorySource, OpaqueId
from .scene import Row
from .state_store import StateStore

VERSION = "recall-1"
Status = Literal["complete", "partial", "no_match", "missing_original", "stale", "timeout", "error"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", revalidate_instances="always")


class Thread(_Frozen):
    scope: str = Field(min_length=1, max_length=128)
    observer: OpaqueId
    recipient: OpaqueId


class Reference(_Frozen):
    """Independent binding in the host journal, including the dialogue revision."""

    thread: Thread
    source: MemorySource
    revision: int = Field(gt=0)
    version: int = Field(gt=0)

    @model_validator(mode="after")
    def _owner(self) -> Self:
        if self.source.observer_id != self.thread.observer or self.thread.observer == self.thread.recipient:
            raise ValueError("different observer")
        if self.source.channel == "observation" and self.source.author_id != self.thread.recipient:
            raise ValueError("unrelated speaker")
        return self


class Original(_Frozen):
    ref: Reference
    text: str = Field(min_length=1, repr=False)


class Link(_Frozen):
    """Dated search metadata supplied by the host, never inferred from words."""

    ref: Reference
    registered: AwareDatetime
    episode: OpaqueId
    cues: tuple[OpaqueId, ...] = Field(default=(), max_length=32)
    experience: Literal["instruction", "success", "failure", "prediction"] | None = None
    conflicts: tuple[OpaqueId, ...] = Field(default=(), max_length=16)
    replaces: OpaqueId | None = None
    ask_id: OpaqueId | None = None

    @model_validator(mode="after")
    def _valid(self) -> Self:
        src = self.ref.source
        if self.registered < src.occurred_at or src.source_id in (*self.conflicts, self.replaces):
            raise ValueError("invalid history")
        if self.experience in ("success", "failure") and src.kind not in ("observed", "confirmed"):
            raise ValueError("outcomes require observations")
        if self.ask_id and src.kind != "statement":
            raise ValueError("expected an own delivered statement")
        return self


class Request(_Frozen):
    request_id: OpaqueId
    thread: Thread
    event_id: OpaqueId
    at: AwareDatetime
    revision: int = Field(ge=0)
    cues: tuple[OpaqueId, ...] = Field(default=(), max_length=32)
    episode: OpaqueId | None = None
    goal: OpaqueId | None = None
    permitted_reactions: tuple[OpaqueId, ...] = Field(default=(), max_length=30)
    tick: int | None = Field(default=None, ge=0)
    candidates: int = Field(default=32, ge=1, le=128)
    limit: int = Field(default=7, ge=1, le=16)
    chars: int = Field(default=4096, ge=1, le=65536)
    timeout_ms: int = Field(default=1000, ge=1, le=30000)


class Catalog(_Frozen):
    """One pinned, bounded slice of the host index as known at a particular cutoff."""

    thread: Thread
    revision: int = Field(ge=0)
    at: AwareDatetime
    links: tuple[Link, ...] = Field(max_length=256)
    complete: bool = True

    @model_validator(mode="after")
    def _check(self) -> Self:
        keys = set()
        for link in self.links:
            sid = link.ref.source.source_id
            if link.ref.thread != self.thread or sid in keys:
                raise ValueError("mixed or duplicate sources")
            keys.add(sid)
        return self


Read = Callable[[Reference], Awaitable[Original | None]]


@dataclass(frozen=True, slots=True)
class Candidate:
    link: Link
    agents: tuple[str, ...]
    readings: tuple[tuple[str, int, str | None, str | None], ...]
    ready: tuple[str, ...]
    outcomes: tuple[tuple[str, str, str], ...]
    reason: str
    matched: tuple[str, ...]
    via: tuple[str, ...]
    activation: float

    @property
    def sid(self) -> str:
        return self.link.ref.source.source_id


@dataclass(frozen=True, slots=True)
class Recollection:
    candidate: Candidate
    fragment: str = field(repr=False)
    start: int = 0

    @property
    def end(self) -> int:
        return self.start + len(self.fragment)


@dataclass(frozen=True, slots=True)
class Packet:
    request: Request
    status: Status
    indexed: tuple[str, ...] = ()
    candidates: tuple[Candidate, ...] = ()
    resolved: tuple[str, ...] = ()
    selected: tuple[Recollection, ...] = ()
    excluded: tuple[tuple[str, str], ...] = ()
    version: str = VERSION

    @property
    def considered(self) -> tuple[tuple[str, str, str, str], ...]:
        """Idempotency keys for the private act of consideration. No feedback into affect."""
        q = self.request
        return tuple((q.thread.scope, q.thread.observer, q.event_id, r.candidate.sid) for r in self.selected)


@dataclass(frozen=True, slots=True)
class Comparison:
    memory: Packet
    control: Probe
    informed: Probe
    grounds: tuple[str, ...]


def _short(q: Request, links: dict[str, Link], state: Row) -> set[str]:
    # The current episode can survive scene corrections. Never pool by speaker name.
    active = {s for s, link in links.items() if q.episode and link.episode == q.episode}
    active.update(
        row["source_id"] for row in _episodes(state) if row["zone"] == "scene" and row.get("source_id") in links
    )
    return active


def _long(links: dict[str, Link], entries: dict[str, Row]) -> dict[str, set[str]]:
    signals: dict[str, set[str]] = {}
    for sid, link in links.items():
        entry = entries[sid]
        zones = {n["zone"]: n["meaning_id"] for n in entry["interpretations"]}
        signals[sid] = set(link.cues)
        if zones.get("associative"):
            signals[sid].update(entry["cues"])
    return signals


def _experience(links: dict[str, Link], state: Row) -> dict[str, list[tuple[str, str, str]]]:
    # Preserve every matching outcome, including counterexamples for one key.
    by_event = {
        (link.ref.source.event_id, link.ref.revision): sid
        for sid, link in links.items()
        if link.ref.source.kind in ("observed", "confirmed")
    }
    experiences: dict[str, list[tuple[str, str, str]]] = {}
    for result in state.get("history", ()):
        sid = by_event.get((result["outcome_event_id"], result.get("outcome_revision")))
        if sid and result["outcome"] in ("occurred", "did_not_occur"):
            experiences.setdefault(sid, []).append((result["key"], result["source_event_id"], result["outcome"]))
    return experiences


def _rank(
    q: Request,
    frame: Frame,
    links: dict[str, Link],
    entries: dict[str, Row],
    plans: dict[str, tuple[str, ...]],
    state: Row,
) -> list[Candidate]:
    query = set(q.cues)
    query.update(
        "affect." + name
        for name, receptor in frame.receptors.items()
        if name in q.permitted_reactions and receptor.fired
    )
    if q.goal:
        query.add(q.goal)
    active = _short(q, links, state)
    signals = _long(links, entries)
    experience = _experience(links, state)
    rows: list[Row] = []
    metadata: dict[str, tuple[tuple[str, ...], tuple[tuple[str, int, str | None, str | None], ...]]] = {}
    for sid, link in sorted(links.items()):
        entry = entries[sid]
        src = link.ref.source
        readings = tuple(
            sorted((n["zone"], n["version"], n["meaning_id"], n["basis_source_id"]) for n in entry["interpretations"])
        )
        cues = signals[sid]
        ready = plans.get(sid, ())
        short = sid in active
        long = bool(cues or ready or link.conflicts or link.replaces)
        learned = sid in experience or link.experience is not None
        agents = tuple(name for name, ok in (("short", short), ("long", long), ("experience", learned)) if ok)
        metadata[sid] = agents, readings
        # An active thread and an outcome key can trigger attention without relaying names.
        if short:
            query.add("@here")
        hits = [key for key, _, _ in experience.get(sid, [])]
        rows.append(
            dict(
                zone="prospective" if ready else "scene" if short else "expectation" if learned else "episode",
                source_id=sid,
                event_id=src.event_id,
                revision=link.ref.revision,
                episode_id="@ep:" + link.episode,
                facts=[],
                cues=sorted(cues),
                route_matches=hits + (["@here"] if short else []),
            )
        )
    ranked, _ = attend(
        rows,
        query=query,
        evidence=set(),
        episode_id=None,
        verdict=None,
        now=q.at,
        automatic=True,
        chem=frame.field,
        limit=len(rows),
    )
    # One explicit conflict hop only. A correction need not repeat the words of the old claim.
    direct = {row["source_id"] for row in ranked}
    related: dict[str, set[str]] = {}
    for sid, link in links.items():
        for other in (*link.conflicts, link.replaces):
            if other in links and other is not None:
                if sid in direct:
                    related.setdefault(other, set()).add(sid)
                if other in direct:
                    related.setdefault(sid, set()).add(other)
    for sid in sorted(related.keys() - direct):
        ranked.append(dict(source_id=sid, reason="counterpart", matched=[], via=sorted(related[sid]), activation=0.0))
    results: list[Candidate] = []
    for row in ranked:
        sid = row["source_id"]
        results.append(
            Candidate(
                links[sid],
                *metadata[sid],
                plans.get(sid, ()),
                tuple(experience.get(sid, [])),
                row["reason"],
                tuple(row["matched"]),
                tuple(row["via"]),
                row["activation"],
            )
        )
    return results


async def _collect(store: StateStore, q: Request, catalog: Catalog, read: Read, frame: Frame) -> Packet:
    state = await store.get_expectation_state(q.thread.scope) or {}
    if state.get("rev", 0) != q.revision:
        return Packet(q, "stale")
    # One source may support several plans. A resolved/cancelled one cannot wake up.
    plans: dict[str, tuple[str, ...]] = {}
    ready = tuple(ready_prospects(state, now=q.at, tick=q.tick))
    pending = {p["intention_id"]: p for p in state.get("prospects", {}).get("pending", [])}
    links = {
        link.ref.source.source_id: link
        for link in catalog.links
        if link.registered <= q.at
        and link.ref.source.occurred_at < q.at
        and link.ref.source.event_id != q.event_id
        and link.ref.source.kind != "synthetic"
    }
    entries: dict[str, Row] = {}
    if links:
        found = await store.find_memory_entries(q.thread.scope, (), source_ids=sorted(links), limit=len(links))
        for entry in found:
            raw = entry["source"]
            sid = raw["source_id"]
            ref = links[sid].ref
            if raw["revision"] != ref.revision or any(
                raw[k] != v for k, v in ref.source.model_dump(mode="json").items()
            ):
                return Packet(q, "stale")
            if any(datetime.fromisoformat(n["recorded_at"]) > q.at for n in entry["interpretations"]):
                return Packet(q, "stale")
            entries[sid] = entry
    excluded = [(sid, "not_registered") for sid in sorted(links.keys() - entries.keys())]
    usable = {sid: links[sid] for sid in entries}
    # A later scene cannot retrospectively make an earlier reminder eligible.
    supported = {
        (fact["subject"], fact["relation"], fact["value"])
        for fact in state.get("scene", {}).get("facts", [])
        if (link := usable.get(fact.get("source_id"))) is not None
        and link.ref.source.kind in ("confirmed", "observed")
        and (fact["event_id"], fact["revision"]) == (link.ref.source.event_id, link.ref.revision)
    }
    for plan in ready:
        pid = plan["intention_id"]
        sid = plan.get("source_id")
        if sid not in usable:
            excluded.append((pid, "unbound_plan" if not sid else "plan_without_source"))
            continue
        ref = usable[sid].ref
        if (plan["event_id"], plan["revision"], "statement") != (ref.source.event_id, ref.revision, ref.source.kind):
            return Packet(q, "stale")
        record = pending[pid]
        if not all(tuple(condition) in supported for condition in record["requires"]):
            excluded.append((sid, "unverified_condition"))
            continue
        # A host label must never turn an unrelated plan into a question for this partner.
        if usable[sid].ask_id == pid and tuple(record["target"]) != (
            record["topic"],
            "clarified-with",
            q.thread.recipient,
        ):
            excluded.append((sid, "incompatible_question"))
            continue
        plans[sid] = (*plans.get(sid, ()), pid)
    ranked = _rank(q, frame, usable, entries, plans, state)
    incomplete = bool(excluded) or not catalog.complete or len(ranked) > q.candidates
    excluded += [(c.sid, "candidate_limit") for c in ranked[q.candidates :]]
    candidates = tuple(ranked[: q.candidates])
    seen: list[str] = []
    selected: list[Recollection] = []
    remaining = q.chars
    for item in candidates:
        if len(selected) >= q.limit:
            excluded.append((item.sid, "working_limit"))
            continue
        original = await read(item.link.ref)
        if original is None:
            excluded.append((item.sid, "missing_original"))
            incomplete = True
            continue
        original = Original.model_validate(original)
        if original.ref != item.link.ref:
            return Packet(q, "stale")
        seen.append(item.sid)
        if len(original.text) > remaining:
            excluded.append((item.sid, "character_limit"))
            incomplete = True
            continue
        remaining -= len(original.text)
        selected.append(Recollection(item, original.text))
    chosen = {r.candidate.sid for r in selected}
    for sid, link in usable.items():
        for other in (*link.conflicts, link.replaces):
            if other and (sid in chosen or other in chosen):
                if other not in chosen or sid not in chosen:
                    incomplete = True
                    excluded.append((sid, "missing_counterpart"))
    for sid, rows in _experience(usable, state).items():
        for key, _, outcome in rows:
            if sid not in chosen and any(
                k == key and v != outcome for r in selected for k, _, v in r.candidate.outcomes
            ):
                incomplete = True
                excluded.append((sid, "missing_counterexample"))
    current = await store.get_expectation_state(q.thread.scope) or {}
    if current.get("rev", 0) != q.revision:
        return Packet(q, "stale")
    status: Status = "complete" if selected else "no_match"
    if incomplete:
        status = "partial"
        if candidates and not seen and all(reason == "missing_original" for _, reason in excluded):
            status = "missing_original"
    return Packet(q, status, tuple(sorted(entries)), candidates, tuple(seen), tuple(selected), tuple(excluded))


async def consider(frame: Frame, request: Request, catalog: Catalog, read: Read, store: StateStore) -> Comparison:
    """The existing no-memory probe is the control. Only the new, private probe consumes recall."""
    q = Request.model_validate(request)
    catalog = Catalog.model_validate(catalog)
    stimulus = frame.stimulus
    event = stimulus.step.episode
    thread = Thread(scope=event.scope, observer=stimulus.observer, recipient=stimulus.recipient)
    if stimulus.report is not None and q.goal is not None and stimulus.report.topic.name != q.goal:
        raise ValueError("memory query belongs to another topic")
    if (q.thread, q.at, q.event_id) != (thread, event.at, event.event_id):
        raise ValueError("request belongs to another tick")
    if (catalog.thread, catalog.at, catalog.revision) != (thread, event.at, q.revision):
        packet = Packet(q, "stale")
    else:
        try:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + q.timeout_ms / 1000
            async with asyncio.timeout_at(deadline):
                packet = await _collect(store, q, catalog, read, frame)
            if loop.time() >= deadline:
                packet = Packet(q, "timeout")
        except TimeoutError:
            packet = Packet(q, "timeout")
        except Exception:
            # Never export application errors containing private journal text.
            packet = Packet(q, "error")
    grounds = tuple(
        r.candidate.sid
        for r in packet.selected
        if packet.status == "complete"
        and r.candidate.link.ask_id in r.candidate.ready
        and not r.candidate.link.conflicts
        and not r.candidate.link.replaces
        and not any(
            r.candidate.sid in (*other.candidate.link.conflicts, other.candidate.link.replaces)
            for other in packet.selected
        )
    )
    informed = _probe(
        frame.axes,
        frame.cells,
        Binding(stimulus.observer, stimulus.recipient, frame.threshold),
        stimulus.step,
        stimulated=True,
        remembered_question=bool(grounds),
    )
    return Comparison(packet, frame.with_stimulus, informed, grounds)
