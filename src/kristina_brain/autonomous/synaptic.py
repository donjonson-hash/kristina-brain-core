"""One private attention choice per quiet dialogue segment in the isolated SQLite world."""
from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ..experience_recall import experience_candidates
from ..memory_coordinator import INDEX_LIMIT, choose_private
from ..revisit import REST
from ..routing import active_zones, enrich
from .significance import consider_objects
from .store import Journal

Row = dict[str, Any]
MOOD = {"warmth": "happiness", "curiosity": "curiosity", "concern": "anxiety", "frustration": "irritation"}


@dataclass
class Candidate:
    entry: Row
    agents: set[str] = field(default_factory=set)
    reasons: set[str] = field(default_factory=set)
    strength: float = 0
    evidence: list[Row] = field(default_factory=list)

    def propose(self, agent: str, reason: str, strength: float) -> None:
        self.agents.add(agent)
        self.reasons.add(reason)
        self.strength = max(self.strength, strength)

    @property
    def score(self) -> float:
        # Corroborating routes share a single slot. A repeated hit in one route adds nothing.
        return round(min(1.0, self.strength + 0.04 * (len(self.agents) - 1)), 5)

    def summary(self) -> Row:
        src = self.entry["source"]
        return dict(source_id=src["source_id"], event_id=src["event_id"], revision=src["revision"],
                    agents=sorted(self.agents), reasons=sorted(self.reasons), score=self.score)


def _short_term(item: Candidate, mood: Row) -> None:
    if any(r["zone"] == "expectation" for r in item.evidence):
        item.propose("short_term", "pending", 0.55 + 0.45 * mood["curiosity"])


def _long_term(item: Candidate, mood: Row, cues: set[str], revision: int) -> None:
    entry = item.entry
    emotion: Row = next((n for n in entry["interpretations"] if n["zone"] == "emotional"), {})
    scale = MOOD.get(emotion.get("meaning_id") or "")
    if scale:
        # Unsigned curiosity has no stored valence. Never invent a sign or a missing intensity.
        strength = abs(emotion.get("valence") or 0)
        item.propose("long_term", "emotional", 0.75 * strength + 0.25 * mood[scale])
    if entry["source"]["revision"] < revision and cues.intersection(entry["cues"]):
        item.propose("long_term", "association", 0.45 + 0.40 * mood["curiosity"])


def _experience(item: Candidate, mood: Row, comparisons: set[str]) -> None:
    for row in item.evidence:
        if row["zone"] == "outcome":
            base = 0.6 if row["cues"][0] in comparisons else 0.4
            item.propose("experience", "outcome", base + 0.2 * mood["curiosity"])


class SynapticAgents:
    def __init__(self, db: Journal):
        self.db = db

    async def attend(self, packet: Row, fast: Row, now: datetime) -> None:
        trace: Row = dict(status="idle", reason="no_match", candidates=0, selected=None,
                          revision=packet["revision"], version=1)
        packet["synaptic"] = trace
        # Existing scene, intention, review and decision paths take precedence.
        if (fast["is_night"] or packet["working"] or packet.get("priority", {}).get("status") == "selected"
                or packet.get("reappraisal", {}).get("status") == "ready"
                or packet.get("revisit", {}).get("status") == "revise"):
            reason = "night" if fast["is_night"] else "busy"
            trace.update(status="defer", reason=reason)
            dialogue = await self.db.get_dialogue_state(self.db.scope) or {}
            if (uid := dialogue.get("last_user_event_id")) and (scene := await self.db.object_scene(uid)):
                packet["significance"] = (dict(scene["decision"], changed=False) if scene["decision"]
                                          else dict(status="defer", reason=reason, event_id=uid, changed=False))
            return
        try:
            await self._search(packet, trace, fast["state"], now)
        except (sqlite3.OperationalError, ValueError, KeyError, TypeError) as exc:
            # A failed read has no acknowledgement. Never mask a failed checkpoint.
            trace.update(status="error", reason="search_error", error=type(exc).__name__)
            return
        decision = packet.get("significance") or {}
        if decision.get("changed"):
            await self.db.save_object_decision(trace["last_event"], decision)
        if trace["selected"] or decision.get("changed"):
            await self.db.mark_considered(trace["dialogue_revision"], trace["last_event"])

    async def _search(self, packet: Row, trace: Row, mood: Row, now: datetime) -> None:
        db, scope = self.db, self.db.scope
        dialogue = await db.get_dialogue_state(scope) or {}
        if not dialogue.get("last_user_at"):
            trace.update(reason="no_dialogue")
            return
        rev, last = dialogue["revision"], dialogue["last_user_event_id"]
        trace.update(dialogue_revision=rev, last_event=last)
        scene = await db.object_scene(last)
        if scene and scene["decision"]:
            packet["significance"] = dict(scene["decision"], changed=False)
        if await db.considered(rev, last):
            trace.update(reason="already_considered")
            return
        if scene:
            packet["significance"] = dict(status="defer", reason="recent_activity", event_id=last, changed=False)
        times = [dialogue.get(k) for k in ("last_user_at", "last_proactive_at")]
        if now - max(datetime.fromisoformat(t) for t in times if t) < REST:
            trace.update(status="defer", reason="recent_activity")
            return
        state = await db.get_expectation_state(scope) or {}
        if state.get("rev", 0) != packet["revision"]:
            trace.update(status="defer", reason="changed_revision")
            return
        if state.get("goals", {}).get("active"):
            trace.update(status="defer", reason="busy")
            if scene:
                packet["significance"]["reason"] = "busy"
            return

        if scene:
            await consider_objects(db, packet, trace, scene, mood, now, state.get("scene_cleared_at", 0))
            return

        # A pending source gets a direct lookup even when it is older than the index window.
        evidence: dict[str, list[Row]] = defaultdict(list)
        outcomes: dict[str, set[str]] = defaultdict(set)
        for row in experience_candidates(state, automatic=True):
            origin = row.get("source_origin") or row.get("outcome_origin") or {}
            if sid := origin.get("source_id"):
                evidence[sid].append(row)
                if row["zone"] == "outcome":
                    outcomes[row["cues"][0]].add(sid)
        if len(evidence) > INDEX_LIMIT:
            trace.update(status="partial", reason="incomplete", limit=INDEX_LIMIT)
            return
        direct = await db.find_memory_entries(scope, (), limit=INDEX_LIMIT, source_ids=sorted(evidence))
        if len(direct) != len(evidence):
            trace.update(status="partial", reason="incomplete")
            return
        signals = dialogue.get("_memory_signals", {}).get("observation", {})
        cues = set(signals.get("cues", [])) if signals.get("revision") == rev else set()
        # Keep separate windows for contextual and emotional traces. Common feelings
        # cannot push a remote, explicit association or pending event out of the query.
        entries = {e["source"]["source_id"]: e for e in direct}
        truncated = False
        for labels in (sorted(cues), ["@emotional"]):
            if not labels:
                continue
            hits = await db.find_memory_entries(scope, labels, limit=INDEX_LIMIT + 1)
            truncated |= len(hits) > INDEX_LIMIT
            for entry in hits[:INDEX_LIMIT]:
                sid = entry["source"]["source_id"]
                if len(entries) < INDEX_LIMIT or sid in entries:
                    entries[sid] = entry
                else:
                    truncated = True
        trace.update(index_truncated=truncated)
        comparisons = {key for key, ids in outcomes.items() if len(ids) > 1}
        pool: dict[str, Candidate] = {}
        for sid, entry in entries.items():
            src = entry["source"]
            zones = active_zones(entry)
            if (src["observer_id"] != "mock-core" or src["kind"] == "synthetic"
                    or src["revision"] > rev or datetime.fromisoformat(src["occurred_at"]) > now
                    or "working" not in zones or any(
                        r["event_id"] != src["event_id"] or r["revision"] != src["revision"] for r in evidence[sid]
                    )):
                trace.update(status="partial", reason="incomplete")
                return
            item = Candidate(entry, evidence=evidence[sid])
            _short_term(item, mood)
            if "associative" in zones:
                _long_term(item, mood, cues, rev)
            _experience(item, mood, comparisons)
            if item.agents:
                pool[sid] = item
        trace.update(candidates=len(pool), proposals=[item.summary() for item in pool.values()])
        if truncated:
            # Degrade explicitly. Only the complete direct set may win on a partial index.
            pool = {sid: item for sid, item in pool.items() if item.evidence}
        lead = choose_private([item.summary() for item in pool.values()], energy=mood["energy"])
        if lead is None:
            if truncated:
                trace.update(status="partial", reason="incomplete")
            else:
                trace.update(reason="below_threshold" if pool else "no_match")
            return

        # Include the other side of an observed outcome. Never turn a disputed claim into a fact.
        selected = pool[lead]
        group = {lead}
        for row in selected.evidence:
            if row["zone"] == "outcome":
                group.update(outcomes[row["cues"][0]])
        claims = [key for key in selected.entry["cues"] if key.startswith("@claim.")]
        if claims:
            peers = await db.find_memory_entries(scope, claims, limit=8)
            if len(peers) > 7:
                trace.update(status="partial", reason="incomplete")
                return
            for peer in peers:
                sid = peer["source"]["source_id"]
                entries[sid] = peer
                group.add(sid)
        if len(group) > packet["coordination"]["working_limit"]:
            trace.update(status="partial", reason="incomplete")
            return
        working = []
        for sid in [lead, *sorted(group - {lead})]:
            entry = entries[sid]
            src = entry["source"]
            if (src["kind"] == "synthetic" or src["revision"] > rev or "working" not in active_zones(entry)
                    or datetime.fromisoformat(src["occurred_at"]) > now):
                trace.update(status="partial", reason="incomplete")
                return
            original = await db.resolve_original(src)
            if original is None:
                trace.update(status="partial", reason="missing_original")
                return
            # Only this private in-process packet sees the original. The journal gets trace IDs.
            record = dict(zone="association", source=src["kind"], source_id=sid, event_id=src["event_id"],
                          revision=src["revision"], reason="synaptic" if sid == lead else "comparison",
                          original=original, evidence=evidence[sid], cues=entry["cues"], facts=[])
            enrich(record, entry)
            working.append(record)
        if ((await db.get_expectation_state(scope) or {}).get("rev", 0) != packet["revision"]
                or (await db.get_dialogue_state(scope) or {}).get("revision") != rev):
            trace.update(status="defer", reason="changed_revision")
            return
        packet["working"] = working
        for name, stats in packet["coordination"]["agents"].items():
            stats["candidates"] += sum(name in p["agents"] for p in trace["proposals"])
            stats["selected"] += sum(sid in pool and name in pool[sid].agents for sid in group)
        packet["coordination"]["index_searched"] = True
        if truncated:
            packet["coordination"]["reasons"].append("index_limit")
        packet["attention"].update(mode="verify" if len(group) > 1 else "remember")
        packet["coordination"].update(status="partial" if truncated else "complete", selected_sources=[r["source_id"] for r in working],
                                      reflection=dict(action="compare" if len(group) > 1 else "remember",
                                                      grounds=[r["event_id"] for r in working]))
        trace.update(status="partial" if truncated else "selected", reason="incomplete" if truncated else "attention", selected=selected.summary(),
                     working_sources=[r["source_id"] for r in working])
