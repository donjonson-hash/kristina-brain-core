"""Read-only attention over one revision of one observer's knowledge.

Cue overlap explains association. A probe checks only the live scene or one named past episode.
No prose, model calls, motor pulses or command dispatch on this path.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from .clock import ClockProvider
from .episodes import capture, consolidate, motifs, tags
from .expectations import ExpectationConflict, ExpectationMemory, _validate_ids
from .memory_coordinator import INDEX_LIMIT, collect, describe, integrate
from .memory_neurons import attend
from .neuro import NeuromodulatorField
from .prospective import has_prospect, ready_prospects
from .provenance import projection
from .reappraisal import evidence as emotional_evidence
from .routing import enrich
from .scene import Row, Triple, prepare, requirements


def _check(scene: Row, claims: tuple[Triple, ...]) -> Row:
    if len({subject for subject, _, _ in claims}) != 1:
        raise ValueError("probe must refer to one encounter or entity")
    index = {(row["subject"], row["relation"]): row for row in scene.get("facts", [])}
    details = []
    for subject, relation, value in claims:
        fact = index.get((subject, relation))
        status = "unknown" if not fact else ("verified" if fact["value"] == value else "contradicted")
        details.append({"relation": relation, "status": status, "evidence": fact})
    states = {row["status"] for row in details}
    overall = "contradicted" if "contradicted" in states else "unknown" if "unknown" in states else "verified"
    return {"status": overall, "slots": details}


def _facts(view: Row, *, zone: str, episode_id: str | None = None) -> Iterator[Row]:
    # Group by original evidence, even after a partial correction to an episode.
    groups: dict[str, Row] = {}
    for fact in view.get("facts", []):
        event = fact["event_id"]
        group = groups.setdefault(event, {
            "zone": zone, "channel": "observation", "source": fact["source"], "event_id": event,
            "revision": fact["revision"], "cues": view.get("cues", {}).get(event, []), "facts": [],
        })
        if episode_id is not None:
            group["episode_id"] = episode_id
        if "source_id" in fact:
            group["source_id"] = fact["source_id"]
        group["facts"].append({k: fact[k] for k in ("subject", "relation", "value")})
    yield from groups.values()


def _archive(state: Row) -> Iterator[Row]:
    scene = state.get("scene", {})
    for episode_id, past in state.get("past", {}).items():
        yield from _facts(past, zone="episode", episode_id=episode_id)
    journal = state.get("episodes", {})
    for entry in motifs(journal):
        yield {"zone": "association", **entry}
    # Read 1.16 leads without recreating repetitions already consolidated or evicted.
    before = scene.get("indexed_from")
    legacy = [r for r in scene.get("leads", []) if before is None or r["revision"] < before]
    yield from _facts({"facts": legacy}, zone="association")


def _episodes(state: Row) -> Iterator[Row]:
    """Scene and archive view also used by offline research replay."""
    yield from _facts(state.get("scene", {}), zone="scene")
    yield from _archive(state)


def validate_tick(tick: int | None) -> None:
    if tick is not None and (type(tick) is not int or not 0 <= tick < 2**53):
        raise ValueError("tick must be a non-negative, safe integer")


class UnifiedMemory:
    def __init__(self, memory: ExpectationMemory, clock: ClockProvider) -> None:
        self.clock = clock
        self.memory = memory

    async def recall(
        self, scope_id: str, *, cues: list[str] | None = None, probe: list[Row] | None = None, limit: int = 7,
        episode_id: str | None = None, tick: int | None = None, automatic: bool = False,
        chem: NeuromodulatorField | None = None, routing: bool = False, inferred: list[str] | None = None,
        coordinated: bool = False, reappraise: bool = False,
    ) -> Row:
        validate_tick(tick)
        if not isinstance(scope_id, str) or not scope_id.strip():
            raise ValueError("scope_id must be non-empty")
        if type(limit) is not int or not 1 <= limit <= 16:
            raise ValueError("limit must be an integer from 1 to 16")
        query = set(tags(cues)).union(inferred or [])
        claims = requirements(probe) if probe is not None else ()
        if episode_id is not None:
            _validate_ids(episode_id=episode_id)
            query.add(episode_id)
        for attempt in range(1, 9):
            state = await self.memory.store.get_expectation_state(scope_id) or {}
            view = state.get("scene", {}) if episode_id is None else state.get("past", {}).get(episode_id, {})
            verdict = _check(view, claims) if claims else None
            evidence: set[str] = set()
            if verdict:
                verdict["episode_id"] = episode_id
                evidence.update(slot["evidence"]["event_id"] for slot in verdict["slots"] if slot["evidence"])
                for subject, _, value in claims:
                    query.update((subject, value))
            now = self.clock.now_utc()
            ready = list(ready_prospects(state, now=now, tick=tick))
            quiet = automatic and not query and not ready and not state.get("goals", {}).get("active")
            rows = collect(
                state, _facts(state.get("scene", {}), zone="scene"), _archive(state), ready,
                automatic=automatic, quiet=quiet, coordinated=coordinated, routing=routing,
            )
            matches: list[Row] = []
            overflow = False
            if routing and query:
                matches = await self.memory.store.find_memory_entries(
                    scope_id, sorted(query), limit=INDEX_LIMIT + 1 if coordinated else limit * 2,
                )
                if coordinated and len(matches) > INDEX_LIMIT:
                    overflow = True
                    matches = matches[:INDEX_LIMIT]
            integrate(rows, matches, query, coordinated=coordinated and routing)
            entries = {entry["source"]["source_id"]: entry for entry in matches}
            working, attention = attend(
                rows, query=query, evidence=evidence, episode_id=episode_id, verdict=verdict,
                limit=limit, now=now, automatic=automatic, chem=chem,
            )
            if routing:
                missing = {item["source_id"] for item in working if "source_id" in item} - entries.keys()
                if missing:
                    extra = await self.memory.store.find_memory_entries(
                        scope_id, (), source_ids=sorted(missing), limit=len(missing),
                    )
                    entries.update({entry["source"]["source_id"]: entry for entry in extra})
                if query or missing or coordinated:
                    current = await self.memory.store.get_expectation_state(scope_id) or {}
                    if state.get("rev") != current.get("rev"):
                        continue  # A concurrent reset or revision invalidates this join.
                for item in working:
                    item.pop("route_matches", None)
                    if "source_id" in item and item["source_id"] in entries:
                        enrich(item, entries[item["source_id"]])
            packet: Row = {"revision": state.get("rev", 0), "probe": verdict, "working": working, "attention": attention}
            if coordinated:
                packet["coordination"] = describe(
                    rows, matches, working, attention, overflow=overflow, attempts=attempt, limit=limit,
                    indexed=routing and bool(query),
                )
                if reappraise:
                    packet["reappraisal"] = emotional_evidence(packet, entries, set(cues or []), now)
            return packet
        raise ExpectationConflict("concurrent changes during routed recall")

    async def dream(
        self, scope_id: str, *, reply_id: str, facts: list[dict[str, str | None]], cues: list[str] | None = None,
    ) -> Row:
        _validate_ids(reply_id=reply_id)
        batch = prepare(facts, authoritative=False)
        labels = tags(cues)

        def apply(state: Row, dialogue: Mapping[str, Any]) -> bool:
            revision = int(dialogue.get("revision", 0))
            if dialogue.get("last_reply_id") != reply_id or revision <= state.get("scene_cleared_at", 0):
                raise ExpectationConflict("dream requires the latest accepted reply after reset")
            if has_prospect(state, reply_id):
                raise ExpectationConflict("a reply with an intention cannot be recast as a dream")
            link = projection(state, "reply", reply_id, revision, "dream")
            return capture(state, event_id=reply_id, revision=revision, channel="reply",
                           source="dream", facts=batch, cues=labels, **link)

        saved = await self.memory.transact(scope_id, apply)
        return {"applied": saved["applied"]}

    async def sleep(self, scope_id: str) -> None:
        # Older dialogue-only stores need not implement the optional expectation API.
        if hasattr(self.memory.store, "get_expectation_state"):
            try:
                await self.memory.transact(scope_id, lambda state, _: consolidate(state))
            except ExpectationConflict:
                # A busy scope keeps the buffer intact. The next write or sleep retries compression.
                return
