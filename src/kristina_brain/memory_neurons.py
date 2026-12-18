"""One bounded, read-only pulse across the current observer's memory traces.

Each trace integrates its own inputs. Only the first wave can send current.
The second can win attention but never relay again. There is no motor layer.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from math import sqrt
from typing import Any

from .neuro import NeuromodulatorField, NeuronNode, SpikeEvent, SynapseEdge
from .scene import Row

# These are attention parameters, not probabilities that something happened.
_NEUTRAL = NeuromodulatorField(0, 0, 0, 0, 0)
_THRESHOLDS = {
    "scene": 0.36, "episode": 0.40, "association": 0.48,
    "expectation": 0.42, "outcome": 0.40, "goal": 0.38, "prospective": 0.38,
}
_RECEPTORS = {
    zone: NeuronNode(
        neuron_id=zone, kind="inter", potential=0, base_threshold=threshold,
        leak_half_life_seconds=1, refractory_seconds=0,
        da_sensitivity=0.06, ox_sensitivity=0.04, gaba_sensitivity=0.16, ne_sensitivity=0.04,
    ) for zone, threshold in _THRESHOLDS.items()
}
_CAUSAL_TARGETS = {"scene", "episode", "outcome"}


def _signals(row: Row) -> set[str]:
    keys = set(row["cues"])
    keys.update(row.get("route_matches", []))
    if "episode_id" in row:
        keys.add(row["episode_id"])
    for fact in row.get("facts", []):
        keys.update((fact["subject"], fact["value"]))
    return keys


@dataclass(frozen=True)
class _Response:
    row: Row
    spike: SpikeEvent
    reason: str
    matched: tuple[str, ...] = ()
    via: tuple[str, ...] = ()

    def rank(self) -> tuple[Any, ...]:
        # A cue cannot displace cited evidence. Compete by salience within a band.
        priority = {"evidence": 6, "direct": 5, "ready": 4, "goal": 3, "cause": 2, "linked": 1}
        return (
            priority.get(self.reason, 0), len(self.matched), self.spike.amplitude, self.row["revision"],
            self.row["event_id"], self.row["zone"], self.row.get("intention_id", ""),
            self.row.get("expectation_id", ""), self.row.get("episode_id", ""), self.row["cues"],
        )

    def export(self) -> Row:
        return {
            **self.row, "reason": self.reason, "matched": list(self.matched), "via": list(self.via),
            "activation": self.spike.amplitude, "threshold": self.spike.effective_threshold,
        }


class _Relay:
    """Sparse synapses. Independent encounters strengthen a cue pair.

    Recompute weights from surviving records so a correction or erasure
    removes its contribution. Rehearsal of a dream cannot train an edge.
    """

    def __init__(self, rows: list[Row], query: set[str]) -> None:
        self.query = query
        self.fanout = Counter(cue for row in rows for cue in set(row["cues"]))
        self.pairs: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.currents: dict[str, float] = {}
        self.causes: set[str] = set()

    def emit(self, response: _Response) -> None:
        row, zone = response.row, response.row["zone"]
        if zone == "outcome":
            self.causes.update((row["source_event_id"], row["event_id"]))
        elif zone == "goal":
            self.causes.update(row["evidence"])
        # Explicit labels are the only associative routes. Neither a name
        # nor a common relation like "place" establishes an identity edge.
        outputs = set(row["cues"]) - self.query
        for label in outputs:
            self.currents[label] = max(self.currents.get(label, 0.0), response.spike.amplitude)
            if zone == "episode":
                for cue in set(row["cues"]).intersection(response.matched):
                    self.pairs[cue, label].add(row["episode_id"])

    def transmit(self, label: str, zone: str) -> float:
        # Multiple copies of one signal count once. A ubiquitous label supplies
        # weaker current than a distinctive one. Independent signals can sum.
        support = max((len(self.pairs.get((cue, label), ())) for cue in self.query), default=0)
        gain = min(1.0, sqrt(3 / self.fanout[label]))
        edge = SynapseEdge(
            source_id=label, target_id=zone, weight=0.68 * gain,
            plasticity=0.08 * gain, eligibility_trace=0.0,
        )
        learned = edge.weight + edge.plasticity * min(3, max(0, support - 1))
        return learned * self.currents[label]


@dataclass(frozen=True)
class _Neuron:
    """A trace has local sensory, endogenous and associative inputs."""

    row: Row
    threshold: float

    def sense(self, query: set[str], pinned: bool) -> tuple[str, float, tuple[str, ...]]:
        zone = self.row["zone"]
        matched = tuple(sorted(query.intersection(_signals(self.row)))) if query else ()
        if pinned:
            return "evidence", 1.0, matched
        if matched:
            return "direct", 0.86 if zone == "association" else 0.96, matched
        if zone == "prospective":
            return "ready", 0.95, ()
        if zone == "goal":
            return "goal", 0.85, ()
        return "", 0.0, ()

    def respond(
        self, now: datetime, reason: str, potential: float, matched: tuple[str, ...] = (), via: tuple[str, ...] = (),
    ) -> _Response | None:
        if potential < self.threshold:
            return None
        spike = SpikeEvent(self.row["zone"], "inter", round(min(1.0, potential), 5), self.threshold, now)
        return _Response(self.row, spike, reason, matched, via)

    def receive(self, relay: _Relay, now: datetime) -> _Response | None:
        zone = self.row["zone"]
        if zone in _CAUSAL_TARGETS and self.row["event_id"] in relay.causes:
            return self.respond(now, "cause", 0.80)
        via = tuple(sorted(set(self.row["cues"]).intersection(relay.currents)))
        current = sum(relay.transmit(label, zone) for label in via)
        return self.respond(now, "linked", current, via=via)


def attend(
    rows: list[Row], *, query: set[str], evidence: set[str], episode_id: str | None,
    verdict: Row | None, limit: int, now: datetime, automatic: bool, chem: NeuromodulatorField | None,
) -> tuple[list[Row], Row]:
    """Integrate two synchronous waves without changing any persistent state."""
    thresholds = {zone: node.effective_threshold(chem or _NEUTRAL) for zone, node in _RECEPTORS.items()}
    relay = _Relay(rows, query)
    fired: list[_Response] = []
    listening: list[_Neuron] = []
    aliases: dict[str, set[str]] = defaultdict(set)
    if query:
        for row in rows:
            if row["zone"] in {"scene", "episode"}:
                for fact in row["facts"]:
                    if fact["relation"] == "alias" and fact["value"] in query:
                        aliases[fact["value"]].add(fact["subject"])
    collisions = {name: ids for name, ids in aliases.items() if len(ids) > 1}
    for row in rows:
        zone = row["zone"]
        pinned = zone in {"scene", "episode"} and row.get("episode_id") == episode_id and row["event_id"] in evidence
        neuron = _Neuron(row, thresholds[zone])
        reason, potential, matched = neuron.sense(query, pinned)
        response = neuron.respond(now, reason, potential, matched)
        if response:
            fired.append(response)
            # A shared name alone may surface candidates, never spread either biography.
            if reason != "direct" or any(cue not in collisions for cue in matched):
                relay.emit(response)
        else:
            listening.append(neuron)

    inhibited = 0
    for neuron in listening:
        response = neuron.receive(relay, now)
        if response is None:
            if any(cue in relay.currents for cue in neuron.row["cues"]):
                inhibited += 1
            # Browsing and current-scene context are passive. Neither starts a wave.
            if automatic and neuron.row["zone"] == "scene":
                response = neuron.respond(now, "context", 0.86)
            elif not automatic and not query:
                response = neuron.respond(now, "recent", 0.58)
        if response:
            fired.append(response)

    fired.sort(key=_Response.rank, reverse=True)
    chosen = fired[:limit]
    if automatic and limit > 1 and not any(r.row["zone"] == "scene" for r in chosen):
        # An active thread should not crowd the whole live scene out of a tick.
        anchor = next((r for r in fired[limit:] if r.row["zone"] == "scene"), None)
        if anchor:
            chosen[-1] = anchor
    working = [r.export() for r in chosen]
    ambiguous = [{"alias": name, "candidates": sorted(ids)} for name, ids in sorted(collisions.items())]
    # A private attention state, never an instruction to speak, send or execute.
    lead = working[0] if working else None
    if verdict is not None:
        mode = "remember" if verdict["status"] == "verified" else "verify"
    elif ambiguous:
        mode = "disambiguate"
    elif not lead or lead["reason"] == "context":
        mode = "idle"
    elif lead["zone"] == "prospective":
        mode = "revisit"
    elif lead["zone"] == "association":
        mode = "verify"
    else:
        mode = "remember"
    return working, {
        "mode": mode, "ambiguous": ambiguous, "inhibited": inhibited,
        "fired": dict(sorted(Counter(r.row["zone"] for r in fired).items())),
    }
