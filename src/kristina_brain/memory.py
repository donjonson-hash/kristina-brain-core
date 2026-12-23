"""Read-only attention over one revision of one observer's knowledge.

Cue overlap explains association. A probe checks only the live scene or one named past episode.
No prose, model calls, motor pulses or command dispatch on this path.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from .clock import ClockProvider
from .episodes import capture, consolidate, motifs, tags
from .expectations import ExpectationConflict, ExpectationMemory, _validate_ids, needs_evidence_review
from .memory_neurons import attend
from .neuro import NeuromodulatorField
from .prospective import has_prospect, ready_prospects
from .provenance import projection
from .routing import bind_sources, enrich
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


def _episodes(state: Row) -> Iterator[Row]:
    scene = state.get("scene", {})
    yield from _facts(scene, zone="scene")
    for episode_id, past in state.get("past", {}).items():
        yield from _facts(past, zone="episode", episode_id=episode_id)
    journal = state.get("episodes", {})
    for entry in motifs(journal):
        yield {"zone": "association", **entry}
    # Read 1.16 leads without recreating repetitions already consolidated or evicted.
    before = scene.get("indexed_from")
    legacy = [r for r in scene.get("leads", []) if before is None or r["revision"] < before]
    yield from _facts({"facts": legacy}, zone="association")


def _experience(state: Row, *, automatic: bool) -> Iterator[Row]:
    # Preserve explicit archive access without feeding unaudited counts into
    # automatic attention or presenting an old plan as a current motivation.
    review = needs_evidence_review(state)
    if review and automatic:
        return
    marker = {"review_required": True} if review else {}
    for item in state.get("pending", []):
        yield {
            **marker, "zone": "expectation", "source": "prediction", "event_id": item["source_event_id"],
            "revision": item["source_revision"], "cues": [item["key"]],
            "expectation_id": item["expectation_id"], "prediction": item["prediction"],
            **({"source_origin": item["source_origin"]} if "source_origin" in item else {}),
        }
    # Keep one learned result per key. Withdrawn predictions never teach the policy.
    emitted: set[str] = set()
    for result in reversed(state.get("history", [])):
        key = result["key"]
        if result["outcome"] == "withdrawn" or key in emitted:
            continue
        emitted.add(key)
        yield {
            **marker, "zone": "outcome", "source": "outcome", "event_id": result["outcome_event_id"],
            "revision": result.get("outcome_revision", result["source_revision"]),
            "cues": [key], "outcome": result["outcome"],
            **({"outcome_origin": result["outcome_origin"]} if "outcome_origin" in result else {}),
            "source_event_id": result["source_event_id"], "belief": state["beliefs"][key],
        }
    if review:
        return
    goals = state.get("goals", {})
    active = goals.get("active")
    if active:
        last = goals["history"][-1]
        # Return motivation and evidence, never a previously issued command.
        yield {
            "zone": "goal", "source": "initiative", "event_id": last["event_id"], "revision": last["revision"],
            "cues": [active["metric"], *active["keys"]], "goal_id": active["goal_id"],
            "metric": active["metric"], "phase": active["phase"], "evidence": active["evidence"],
        }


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
        for _ in range(8):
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
            if automatic and not query and not ready and not state.get("goals", {}).get("active"):
                # With no source of a first wave, only live context can surface.
                # Avoid materializing the entire archive on each quiet heartbeat.
                rows = list(_facts(state.get("scene", {}), zone="scene"))
            else:
                rows = [*_episodes(state), *_experience(state, automatic=automatic), *ready]
            if routing:
                # The scene can also project a synthetic lead into episodic associations.
                rows = [row for row in rows if row["source"] != "synthetic"]
            entries: dict[str, Row] = {}
            if routing and query:
                matches = await self.memory.store.find_memory_entries(scope_id, sorted(query), limit=limit * 2)
                bind_sources(rows, matches, query)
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
                if query or missing:
                    current = await self.memory.store.get_expectation_state(scope_id) or {}
                    if state.get("rev") != current.get("rev"):
                        continue  # A concurrent reset or revision invalidates this join.
                for item in working:
                    item.pop("route_matches", None)
                    if "source_id" in item and item["source_id"] in entries:
                        enrich(item, entries[item["source_id"]])
            return {"revision": state.get("rev", 0), "probe": verdict, "working": working, "attention": attention}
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
