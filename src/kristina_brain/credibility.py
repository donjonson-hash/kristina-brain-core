"""Offline credibility of one mitigating explanation. No text, writes or decisions to disclose."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from .affect_shadow import _key, _utc
from .expectations import _validate_ids
from .provenance import MemoryInterpretation, MemorySource
from .reappraisal import Mark, at_time
from .relationship_impact import Reading

if TYPE_CHECKING:
    from .engine import BrainEngine

Stance = Literal["reconsider", "keep", "undecided"]


def check_key(person: str, topic: str) -> str:
    """A dedicated prediction: did a prior claim about this topic check out?"""
    _validate_ids(person=person, topic=topic)
    key = f"verified.{len(person)}.{person}.{topic}"
    _validate_ids(key=key)
    return key


def conduct_key(person: str, topic: str) -> str:
    """Did this person follow through on a comparable prior commitment?"""
    _validate_ids(person=person, topic=topic)
    key = f"kept.{len(person)}.{person}.{topic}"
    _validate_ids(key=key)
    return key


@dataclass(frozen=True, slots=True)
class History:
    scope: str
    observer: str
    person: str
    topic: str
    captured_at: datetime
    positive: int
    negative: int
    kept: int = 0
    broken: int = 0

    def __post_init__(self) -> None:
        _key(self.scope)
        _key(self.observer)
        check_key(self.person, self.topic)
        object.__setattr__(self, "captured_at", _utc(self.captured_at))
        if self.observer == self.person or any(type(n) is not int or n < 0 for n in (self.positive, self.negative, self.kept, self.broken)):
            raise ValueError("invalid identity or history counts")

    @property
    def prior(self) -> float:
        return (self.positive + 1) / (self.positive + self.negative + 2)

    @property
    def allowance(self) -> float:
        """Only observed missed commitments attenuate relief. No evidence leaves the probe unchanged."""
        return 1 - self.broken / (self.kept + self.broken + 2)


async def freeze(engine: BrainEngine, *, scope: str, observer: str, person: str, topic: str) -> History:
    """Take a prospective snapshot. Never reconstruct it from today's rolling history."""
    key = check_key(person, topic)
    state = await engine.store.get_expectation_state(scope) or {}
    if state.get("source_heads", {}).get("observer_id", observer) != observer:
        raise ValueError("another observer owns this relationship")
    counts = state.get("beliefs", {}).get(key, {})
    acts = state.get("beliefs", {}).get(conduct_key(person, topic), {})
    return History(scope, observer, person, topic, engine.clock.now_utc(),
                   counts.get("positive", 0), counts.get("negative", 0),
                   acts.get("positive", 0), acts.get("negative", 0))


@dataclass(frozen=True, slots=True)
class Statement:
    """Host annotation of a single-valued slot for a specific occurrence.

    origin identifies the original information source, including across retellings.
    known_at is the first availability of both the observation and its annotation.
    """

    source_id: str
    origin: str
    subject: str
    relation: str
    value: str
    known_at: datetime
    scope: str

    def __post_init__(self) -> None:
        _key(self.scope)
        _validate_ids(source=self.source_id, origin=self.origin, subject=self.subject,
                      relation=self.relation, value=self.value)
        object.__setattr__(self, "known_at", _utc(self.known_at))


@dataclass(frozen=True, slots=True)
class Proposal:
    scope: str
    source_id: str
    revision: int
    version: int
    topic: str
    basis_id: str
    at: datetime
    prior: float
    allowance: float
    score: float
    reason: str
    stance: Stance
    effect: float
    burden: float
    reading: Reading
    supported: bool
    opposed: bool
    self_contradiction: bool

    def as_mark(self, note: MemoryInterpretation) -> Mark:
        """For an explicit branch of the experiment. No journal write or implicit consent."""
        if self.effect == 0 or self.stance != "reconsider":
            raise ValueError("no change to apply")
        if (note.source_id, note.source_revision, note.expected_version, note.basis_source_id) != (
            self.source_id, self.revision, self.version, self.basis_id
        ):
            raise ValueError("proposal is bound to another source, version or explanation")
        return Mark(self.scope, note, self.at, self.reading, self.topic, effect=self.effect)


async def _source(engine: BrainEngine, history: History, item: Statement) -> tuple[MemorySource, int]:
    if item.scope != history.scope:
        raise ValueError("statement belongs to another relationship")
    entry = await engine.memory_source(history.scope, source_id=item.source_id)
    raw = entry["source"]
    if not raw:
        raise ValueError("missing source in this relationship")
    src = MemorySource.model_validate({k: raw[k] for k in MemorySource.model_fields})
    if (src.observer_id != history.observer or src.channel != "observation"
            or src.occurred_at > item.known_at or src.source_id != item.source_id):
        raise ValueError("invalid observation or time of availability")
    return src, int(raw["revision"])


async def assess(engine: BrainEngine, *, history: History, source_id: str, marks: Iterable[Mark],
                 explanation: Statement, evidence: Iterable[Statement], at: datetime,
                 stance: Stance = "undecided") -> Proposal:
    """Evaluate a possible mitigation against the same pre-explanation view on every cut."""
    at = _utc(at)
    if stance not in ("reconsider", "keep", "undecided") or explanation.known_at >= at:
        raise ValueError("invalid stance or explanation not yet available")
    state = await engine.store.get_expectation_state(history.scope) or {}
    base = await at_time(engine, scope=history.scope, observer=history.observer, recipient=history.person,
                         source_id=source_id, at=explanation.known_at, marks=marks)
    if (base is None or base.record is None or base.burden is None or base.record.topic != history.topic
            or history.captured_at >= base.source.occurred_at):
        raise ValueError("need a pre-incident snapshot and a rated prior view of this topic")
    original = await engine.memory_source(history.scope, source_id=source_id)
    if not original["source"]:
        raise ValueError("source no longer available")
    revision = int(original["source"]["revision"])
    claim, claim_revision = await _source(engine, history, explanation)
    simulated = base.source.kind == "synthetic"
    if (claim.author_id != history.person or claim_revision <= revision
            or claim.occurred_at <= base.source.occurred_at or claim.event_id == base.source.event_id
            or claim.kind not in ("observed", "confirmed", "synthetic")
            or (claim.kind == "synthetic") != simulated):
        raise ValueError("need a later observation of this person's statement")

    # Each direction has at most one vote, regardless of publication count.
    support = oppose = conflict = False
    seen = {explanation.source_id: explanation}
    for item in evidence:
        if item.known_at >= at:
            continue
        previous = seen.get(item.source_id)
        if previous is not None:
            if previous != item:
                raise ValueError("conflicting descriptions of the same source")
            continue
        seen[item.source_id] = item
        if (item.subject, item.relation) != (explanation.subject, explanation.relation):
            continue
        other, _ = await _source(engine, history, item)
        if (other.kind == "synthetic") != simulated:
            raise ValueError("cannot mix synthetic and real observations")
        if (other.source_id == source_id or other.occurred_at <= history.captured_at
                or other.kind not in ("observed", "confirmed", "synthetic")):
            continue
        agrees = item.value == explanation.value
        if other.author_id == history.person:
            conflict |= not agrees
        elif item.origin != explanation.origin and item.origin != history.person:
            support |= agrees
            oppose |= not agrees

    current = await engine.store.get_expectation_state(history.scope) or {}
    if current.get("rev") != state.get("rev"):
        raise ValueError("journal changed while evaluating the explanation")

    prior = history.prior
    score = (prior + int(support)) / (1 + int(support) + int(oppose or conflict))
    if conflict:
        reason = "self_contradiction"
    elif support and oppose:
        reason = "contested"
    elif oppose:
        reason = "contradicted"
    elif support:
        reason = "corroborated"
    elif prior > 0.5:
        reason = "history_only"
    else:
        reason = "insufficient"

    # Skepticism never adds a penalty. Agreement never grants disclosure.
    effect = 0.0
    if stance == "reconsider" and not (conflict or oppose) and score > 0.5:
        effect = (1 - 2 * score) * history.allowance
    return Proposal(history.scope, source_id, revision, base.version, history.topic, explanation.source_id,
                    at, prior, history.allowance, score, reason, stance, effect, base.burden + effect * base.burden,
                    Reading(None, base.record.sample.ratings), support, oppose, conflict)
