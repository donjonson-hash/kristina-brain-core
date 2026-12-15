"""Read-only attention over one revision of one observer's knowledge.

Cue overlap explains association. A probe checks only the live scene or one named past episode.
No prose, model calls, pulse simulation or command dispatch on this path.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from .episodes import capture, consolidate, tags
from .expectations import ExpectationConflict, ExpectationMemory, _validate_ids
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
        group["facts"].append({k: fact[k] for k in ("subject", "relation", "value")})
    yield from groups.values()


def _episodes(state: Row) -> Iterator[Row]:
    scene = state.get("scene", {})
    yield from _facts(scene, zone="scene")
    for episode_id, past in state.get("past", {}).items():
        yield from _facts(past, zone="episode", episode_id=episode_id)
    journal = state.get("episodes", {})
    for entry in [*journal.get("archive", []), *journal.get("recent", [])]:
        yield {"zone": "association", **entry}
    # Read 1.16 leads without recreating repetitions already consolidated or evicted.
    before = scene.get("indexed_from")
    legacy = [r for r in scene.get("leads", []) if before is None or r["revision"] < before]
    yield from _facts({"facts": legacy}, zone="association")


def _experience(state: Row) -> Iterator[Row]:
    for item in state.get("pending", []):
        yield {
            "zone": "expectation", "source": "prediction", "event_id": item["source_event_id"],
            "revision": item["source_revision"], "cues": [item["key"]],
            "expectation_id": item["expectation_id"], "prediction": item["prediction"],
        }
    # Keep one learned result per key. Withdrawn predictions never teach the policy.
    emitted: set[str] = set()
    for result in reversed(state.get("history", [])):
        key = result["key"]
        if result["outcome"] == "withdrawn" or key in emitted:
            continue
        emitted.add(key)
        yield {
            "zone": "outcome", "source": "outcome", "event_id": result["outcome_event_id"],
            "revision": result.get("outcome_revision", result["source_revision"]),
            "cues": [key], "outcome": result["outcome"],
            "source_event_id": result["source_event_id"], "belief": state["beliefs"][key],
        }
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


def _signals(entry: Row) -> set[str]:
    keys = set(entry["cues"])
    if "episode_id" in entry:
        keys.add(entry["episode_id"])
    for fact in entry.get("facts", []):
        keys.update((fact["subject"], fact["value"]))
    return keys


def _working(state: Row, query: set[str], evidence: set[str], limit: int) -> list[Row]:
    # Independent readers share a single immutable snapshot. Spread attention one
    # edge via explicit cues, never via a common relation like 'place' or 'alias'.
    nodes = [*_episodes(state), *_experience(state)]
    direct = [_signals(row) & query for row in nodes]
    links: set[str] = set()
    causes: set[str] = set()
    for node, matched in zip(nodes, direct, strict=True):
        if matched:
            links.update(node["cues"])
            if node["zone"] == "outcome":
                causes.update((node["source_event_id"], node["event_id"]))
            elif node["zone"] == "goal":
                causes.update(node["evidence"])
    links -= query
    ranked = []
    for node, matched in zip(nodes, direct, strict=True):
        pinned = node["zone"] in {"scene", "episode"} and node["event_id"] in evidence
        via = links.intersection(node["cues"]) if not matched else set()
        # Reply and observation IDs are separate namespaces, even if strings coincide.
        causal = node["zone"] in {"scene", "episode", "outcome"} and node["event_id"] in causes
        open_goal = node["zone"] == "goal"
        if query and not (matched or via or pinned or causal or open_goal):
            continue
        if pinned:
            reason = "evidence"
        elif matched:
            reason = "direct"
        elif causal:
            reason = "cause"
        elif via:
            reason = "linked"
        else:
            reason = "goal" if open_goal else "recent"
        rank = (pinned, len(matched), causal, len(via), open_goal, node["revision"], node["event_id"])
        ranked.append((rank, {**node, "reason": reason, "matched": sorted(matched), "via": sorted(via)}))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in ranked[:limit]]


class UnifiedMemory:
    def __init__(self, memory: ExpectationMemory) -> None:
        self.memory = memory

    async def recall(
        self, scope_id: str, *, cues: list[str] | None = None, probe: list[Row] | None = None, limit: int = 7,
        episode_id: str | None = None,
    ) -> Row:
        if not isinstance(scope_id, str) or not scope_id.strip():
            raise ValueError("scope_id must be non-empty")
        if type(limit) is not int or not 1 <= limit <= 16:
            raise ValueError("limit must be an integer from 1 to 16")
        query = set(tags(cues))
        claims = requirements(probe) if probe is not None else ()
        if episode_id is not None:
            _validate_ids(episode_id=episode_id)
            query.add(episode_id)
        state = await self.memory.store.get_expectation_state(scope_id) or {}
        view = state.get("scene", {}) if episode_id is None else state.get("past", {}).get(episode_id, {})
        verdict = _check(view, claims) if claims else None
        evidence: set[str] = set()
        if verdict:
            verdict["episode_id"] = episode_id
            evidence.update(slot["evidence"]["event_id"] for slot in verdict["slots"] if slot["evidence"])
            for subject, _, value in claims:
                query.update((subject, value))
        return {
            "revision": state.get("rev", 0), "probe": verdict,
            "working": _working(state, query, evidence, limit),
        }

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
            return capture(state, event_id=reply_id, revision=revision, channel="reply",
                           source="dream", facts=batch, cues=labels)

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
