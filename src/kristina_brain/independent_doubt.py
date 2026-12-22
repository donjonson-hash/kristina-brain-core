"""Private review of certainty on a quiet interval. No new testimony or memory writes."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from .affect_shadow import _utc
from .forecast_evidence import Evidence, Inference, Observation, Question, Record, Status, Testimony, collect
from .self_inquiry import Tick
from .self_responsibility import Entry
from .value_discovery import Study

if TYPE_CHECKING:
    from .engine import BrainEngine

Confidence = Literal["tentative", "certain"]
Finding = Literal["tentative", "supported", "uncited", "unsupported", "contradicted", "conflict"]


@dataclass(frozen=True, slots=True)
class Belief(Entry):
    """A private stance on an earlier inference, including the grounds actually invoked."""
    author: str
    version: int
    claim: Inference
    confidence: Confidence
    grounds: tuple[Record, ...]

    def __post_init__(self) -> None:
        Entry.__post_init__(self)
        if type(self.claim) is not Inference or self.author != self.claim.question.observer:
            raise ValueError("need the observer's own inference")
        if type(self.version) is not int or self.version < 1 or self.confidence not in ("tentative", "certain"):
            raise ValueError("invalid version or confidence")
        if self.claim.known_at >= self.at or type(self.grounds) is not tuple:
            raise ValueError("need a prior claim and immutable grounds")
        if any(type(r) not in (Observation, Testimony, Inference) or r.known_at >= self.claim.at
               for r in self.grounds):
            raise ValueError("grounds must already be available when forming the inference")
        if len({r.basis for r in self.grounds}) != len(self.grounds):
            raise ValueError("duplicate grounds")
        object.__setattr__(self, "grounds", tuple(sorted(self.grounds, key=lambda r: r.basis)))


@dataclass(frozen=True, slots=True)
class Review:
    belief: Belief
    tick: Tick
    status: Status
    observations: tuple[Observation, ...]
    finding: Finding

    @property
    def inquiry(self) -> Literal["find_observation", "check_counterevidence", "resolve_conflict", "trace_source"] | None:
        if self.finding == "unsupported":
            return "find_observation"
        if self.finding == "contradicted":
            return "check_counterevidence"
        if self.finding == "conflict":
            return "resolve_conflict"
        if self.finding == "uncited":
            return "trace_source"
        return None

    @property
    def doubt(self) -> bool:
        """Certainty lacks unopposed direct support for the exact assertion."""
        return self.finding in ("unsupported", "contradicted", "conflict")


@dataclass(frozen=True, slots=True)
class Trace:
    evidence: Evidence
    history: tuple[Review, ...]
    current: tuple[Review, ...]

    @property
    def doubts(self) -> tuple[Review, ...]:
        return tuple(r for r in self.current if r.doubt)


def _inspect(belief: Belief, tick: Tick, evidence: Evidence) -> Review:
    claim = belief.claim
    status = evidence.status(claim.question, before=tick.at)
    exact = tuple(r for r in evidence.records if type(r) is Observation
                  and r.question == claim.question and r.known_at < tick.at)
    finding: Finding
    if belief.confidence == "tentative":
        finding = "tentative"
    elif status == "unknown":
        finding = "unsupported"
    elif status == "conflict":
        finding = "conflict"
    elif (status == "confirmed") != claim.positive:
        finding = "contradicted"
    else:
        # A fact independently established elsewhere does not validate faulty attribution.
        finding = "supported" if any(r in belief.grounds for r in exact) else "uncited"
    return Review(belief, tick, status, exact, finding)


def _versions(study: Study, evidence: Evidence, beliefs: Iterable[Belief],
              cut: datetime) -> dict[Question, list[Belief]]:
    rows = {r.basis: r for r in evidence.records}
    for r in rows.values():
        q = r.question
        if (q.scope, q.observer, q.synthetic) != (study.scope, study.observer, study.synthetic):
            raise ValueError("different owner, scope or source kind")
    books: dict[Question, dict[int, Belief]] = {}
    for b in beliefs:
        if type(b) is not Belief:
            raise ValueError("need a personal stance")
        if b.known_at >= cut:
            continue
        if any(rows.get(r.basis) != r for r in (b.claim, *b.grounds)):
            raise ValueError("missing or altered claim or grounds")
        book = books.setdefault(b.claim.question, {})
        if book.setdefault(b.version, b) != b:
            raise ValueError("conflicting versions")
    used = set(evidence.reserved)
    result = {}
    for question, book in books.items():
        ordered = [book[v] for v in sorted(book)]
        for i, b in enumerate(ordered):
            if b.version != i + 1 or b.basis in used or (i and b.at <= ordered[i - 1].known_at):
                raise ValueError("need successive versions on independent grounds")
            used.add(b.basis)
        result[question] = ordered
    return result


async def replay(engine: BrainEngine, study: Study, *, records: Iterable[Record], beliefs: Iterable[Belief],
                 ticks: Iterable[Tick], at: datetime) -> Trace:
    """Scan the supplied personal history. The caller supplies no target or doubt flag."""
    cut = _utc(at)
    evidence = await collect(engine, records, at=cut)
    books = _versions(study, evidence, beliefs, cut)
    clock: dict[datetime, Tick] = {}
    for point in ticks:
        if point.at < cut and clock.setdefault(point.at, point) != point:
            raise ValueError("conflicting triggers")
    ordered = sorted(clock.values(), key=lambda t: t.at)
    external = tuple(r for r in evidence.records if type(r) in (Observation, Testimony))
    history = []
    for versions in books.values():
        for i, b in enumerate(versions):
            tick = next((t for t in ordered if b.known_at < t.at), None)
            if tick is None or tick.trigger != "free":
                continue
            if any(b.at <= t.at <= b.known_at and t.trigger != "free" for t in ordered):
                continue
            if i + 1 < len(versions) and versions[i + 1].known_at <= tick.at:
                continue
            # A fresh observation or testimony makes this a different experiment.
            if any(b.at <= r.known_at <= tick.at for r in external):
                continue
            history.append(_inspect(b, tick, evidence))

    history.sort(key=lambda item: (item.tick.at, item.belief.basis))
    current = tuple(item for item in history
                    if item.belief == books[item.belief.claim.question][-1]
                    and not any(r.question == item.belief.claim.question and r.known_at > item.tick.at
                                for r in external))
    return Trace(evidence, tuple(history), current)
