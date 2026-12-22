"""Separate observed events, incoming testimony and inference in private forecast revisions."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from .affect_shadow import _key, _utc
from .cognitive_input import Fact, load_fact
from .repair_boundaries import Assistance, Contact, Proposal
from .repair_intention import Timeline
from .self_responsibility import Entry
from .value_learning import Review
from .voluntary_restraint import GOALS, Contrast, Outlook, Report
from .voluntary_restraint import replay as decide

if TYPE_CHECKING:
    from .engine import BrainEngine

Status = Literal["unknown", "confirmed", "refuted", "conflict"]


@dataclass(frozen=True, slots=True)
class Question:
    scope: str
    observer: str
    subject: str
    synthetic: bool
    episode: str
    predicate: str
    proposal: Proposal | None = None

    def __post_init__(self) -> None:
        for key in (self.scope, self.observer, self.subject, self.episode, self.predicate):
            _key(key)
        if type(self.synthetic) is not bool:
            raise ValueError("need an explicit source kind")

    @classmethod
    def about(cls, proposal: Proposal, axis: str) -> Question:
        if axis not in GOALS:
            raise ValueError("unknown dimension of assistance")
        pair = proposal.parties
        return cls(pair.scope, pair.sender, pair.recipient, pair.synthetic, proposal.basis, axis, proposal)


@dataclass(frozen=True, slots=True)
class Record(Entry):
    question: Question
    positive: bool

    def __post_init__(self) -> None:
        Entry.__post_init__(self)
        if type(self.positive) is not bool or type(self.question) is not Question:
            raise ValueError("need a specific proposition and polarity")


@dataclass(frozen=True, slots=True)
class Observation(Record):
    """An independent host attestation about the exact event."""

    def __post_init__(self) -> None:
        Record.__post_init__(self)
        if self.question.proposal is not None:
            raise ValueError("a single outcome cannot establish a counterfactual difference")


@dataclass(frozen=True, slots=True)
class Inference(Record):
    """A conjecture, even when repeated."""


@dataclass(frozen=True, slots=True)
class Testimony(Record):
    """The host annotates what was reported. The journal attests only to the turn."""
    fact: Fact

    def __post_init__(self) -> None:
        Record.__post_init__(self)
        if type(self.fact) is not Fact:
            raise ValueError("need a registered input")
        q, src = self.question, self.fact.source
        if ((q.scope, q.observer, q.synthetic) != (self.fact.scope, src.observer_id, src.kind == "synthetic")
                or self.at != src.occurred_at):
            raise ValueError("different observer, scope, source kind or utterance time")


@dataclass(frozen=True, slots=True)
class Evidence:
    records: tuple[Record, ...]
    reserved: frozenset[str]

    def status(self, question: Question, *, before: datetime | None = None) -> Status:
        cut = _utc(before) if before is not None else None
        observed = {r.positive for r in self.records if type(r) is Observation and r.question == question
                    and (cut is None or r.known_at < cut)}
        if len(observed) == 2:
            return "conflict"
        if not observed:
            return "unknown"
        return "confirmed" if True in observed else "refuted"


async def collect(engine: BrainEngine, records: Iterable[Record], *, at: datetime) -> Evidence:
    """One immutable cut. Each source is annotated once in this restricted experiment."""
    cut = _utc(at)
    if cut > engine.clock.now_utc():
        raise ValueError("cannot reconstruct a future cut")
    used: set[str] = set()
    seen: dict[str, Record] = {}
    for row in records:
        if type(row) not in (Observation, Inference, Testimony):
            raise ValueError("unknown evidence type")
        if row.known_at >= cut or seen.get(row.basis) == row:
            continue
        keys = {row.basis}
        if isinstance(row, Testimony):
            src = row.fact.source
            if await load_fact(engine, scope=row.fact.scope, source_id=src.source_id) != row.fact:
                raise ValueError("testimony does not match the registered observation")
            keys.update((src.source_id, src.event_id))
            if len(keys) != 3:
                raise ValueError("need independent source, event and annotation keys")
        if used.intersection(keys):
            raise ValueError("conflicting or reused evidence")
        used.update(keys)
        seen[row.basis] = row
    return Evidence(tuple(sorted(seen.values(), key=lambda r: (r.known_at, r.basis))), frozenset(used))


@dataclass(frozen=True, slots=True)
class Revision(Entry):
    """The owner's revised estimate of just one effect. No supplied choice."""
    previous: Outlook
    author: str
    testimony: Testimony
    estimate: Contrast | None

    def __post_init__(self) -> None:
        Entry.__post_init__(self)
        p = self.previous.view.proposal
        note = self.testimony
        if type(note) is not Testimony or self.author != self.previous.author:
            raise ValueError("need the owner's revision and a distinct incoming turn")
        if (note.question != Question.about(p, note.question.predicate)
                or note.fact.source.author_id != p.parties.recipient
                or not self.previous.known_at < note.at or not note.known_at < self.at):
            raise ValueError("need later testimony by the recipient on the exact subject")
        if self.estimate is not None and type(self.estimate) is not Contrast:
            raise ValueError("invalid estimate")

    def revised(self) -> Outlook:
        old = self.previous
        return replace(old, version=old.version + 1, basis=self.basis, at=self.at, known_at=self.known_at,
                       wellbeing=self.estimate if self.testimony.question.predicate == "wellbeing" else old.wellbeing,
                       agency=self.estimate if self.testimony.question.predicate == "agency" else old.agency)


@dataclass(frozen=True, slots=True)
class Trace:
    evidence: Evidence
    revisions: tuple[Revision, ...]
    decision: Report


async def replay(engine: BrainEngine, timeline: Timeline, proposal: Proposal, *, initial: Outlook,
                 contacts: Iterable[Contact] = (), assistance: Iterable[Assistance] = (),
                 preferences: Iterable[Review] = (), records: Iterable[Record] = (),
                 revisions: Iterable[Revision] = ()) -> Trace:
    """Reconsider one outlook under unchanged permissions. Reuse the stage 24 decision rule."""
    evidence = await collect(engine, records, at=timeline.as_of)
    if initial.version != 1 or initial.view.proposal != proposal:
        raise ValueError("need the initial outlook on this proposal")
    book: dict[int, Revision] = {}
    for item in revisions:
        if item.known_at >= timeline.as_of:
            continue
        if book.setdefault(item.previous.version, item) != item:
            raise ValueError("conflicting revisions")
    chain = tuple(book[k] for k in sorted(book))
    forecasts = [initial]
    for item in chain:
        if item.previous != forecasts[-1] or item.testimony not in evidence.records:
            raise ValueError("missing forecast, mismatched predecessor or unavailable testimony")
        forecasts.append(item.revised())
    decision = decide(timeline, proposal, contacts=contacts, assistance=assistance,
                      preferences=preferences, outlooks=forecasts)
    if decision.reserved & evidence.reserved:
        raise ValueError("evidence already used as grounds for a different judgment")
    return Trace(evidence, chain, decision)
