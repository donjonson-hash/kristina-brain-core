"""Compare a present aim, delivered promises and future ways of changing course."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING

from .authoring import Row, _values
from .expectations import _validate_ids
from .ideals import IdealView, expression, preview_ideal
from .promises import MAX_EVENTS, Event, Record, replay_events
from .promises import Term as Term
from .reading_change import _key
from .reflection import Decision

if TYPE_CHECKING:
    from .engine import BrainEngine

_TAG = "fs1.terms."


def _ids(keys: tuple[str, ...]) -> None:
    if not isinstance(keys, tuple) or len(keys) != len(set(keys)):
        raise ValueError("expected distinct identifiers in an immutable tuple")
    for key in keys:
        _validate_ids(key=key)


@dataclass(frozen=True, slots=True)
class Path:
    key: str
    change: bool
    actions: tuple[str, ...]

    def __post_init__(self) -> None:
        _validate_ids(path=self.key)
        if type(self.change) is not bool:
            raise ValueError("mark a change of course explicitly")
        _ids(self.actions)


@dataclass(frozen=True, slots=True)
class Future:
    key: str
    paths: tuple[Path, ...]
    yes: tuple[str, ...] = ()
    no: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_ids(branch=self.key)
        if not isinstance(self.paths, tuple):
            raise ValueError("expected immutable paths")
        _ids(tuple(p.key for p in self.paths))
        _ids(self.yes)
        _ids(self.no)
        if set(self.yes).intersection(self.no):
            raise ValueError("conflicting conditions")


@dataclass(frozen=True, slots=True)
class Comparison:
    future: str
    before: tuple[str, ...]
    possible_before: tuple[str, ...]
    safe: tuple[str, ...]
    possible: tuple[str, ...]
    lost: tuple[str, ...]
    pending: tuple[str, ...]
    change: str


def compare(future: Future, prior: tuple[Term, ...], new: Term | None) -> Comparison:
    """Enumerate paths under all vs. at least one completion of unknown positive conditions."""
    terms = (*prior, new) if new else prior
    pending = tuple(dict.fromkeys(t.when for t in terms if t.when is not None
                                  and t.when not in future.yes + future.no))

    def compatible(duties: tuple[Term, ...], *, strict: bool) -> tuple[str, ...]:
        required = {t.action for t in duties if t.when is None or t.when in future.yes
                    or (strict and t.when in pending)}
        return tuple(p.key for p in future.paths if required.issubset(p.actions))

    before = compatible(prior, strict=True)
    possible_before = compatible(prior, strict=False)
    safe = compatible(terms, strict=True)
    possible = compatible(terms, strict=False)
    changes = {p.key for p in future.paths if p.change}
    change = ("open" if changes.intersection(safe) else
              "uncertain" if changes.intersection(possible) else
              "closed" if changes else "unavailable")
    return Comparison(future.key, before, possible_before, safe, possible, tuple(k for k in before if k not in safe),
                      pending, change)


@dataclass(frozen=True, slots=True)
class Proposal:
    key: str
    text: str
    serves: tuple[str, ...]
    term: Term | None = None

    def __post_init__(self) -> None:
        _validate_ids(proposal=self.key)
        _ids(self.serves)
        kind = expression(self.text)
        if kind not in ("limit", "conditional", "promise") or (kind == "promise") != (self.term is not None):
            raise ValueError("one supported statement and exactly one term per explicit promise")
        if self.term is not None:
            if not isinstance(self.term, Term):
                raise ValueError("expected a typed commitment")
            count = len(re.findall(r"\bесли\b", self.text.lower()))
            if count != int(self.term.when is not None) or (count and not re.fullmatch(
                r".+, если [а-яё -]+[а-яё]\.?", self.text.lower()
            )) or re.search(
                r"\b(когда|пока|покуда|поскольку|при|либо|или|кроме|только)\b", self.text.lower()
            ):
                raise ValueError("expected one simple unconditional or explicit if clause")


@dataclass(frozen=True, slots=True)
class Question:
    partner: str
    topic: str
    want: str | None
    proposals: tuple[Proposal, ...]
    futures: tuple[Future, ...]

    def __post_init__(self) -> None:
        _validate_ids(partner=self.partner, topic=self.topic)
        if self.want is not None:
            _validate_ids(want=self.want)
        if not all(isinstance(t, tuple) and t for t in (self.proposals, self.futures)):
            raise ValueError("supply proposals and scenarios")
        _ids(tuple(p.key for p in self.proposals))
        _ids(tuple(f.key for f in self.futures))


@dataclass(frozen=True, slots=True)
class Pledge:
    partner: str
    topic: str
    term: Term

    def cue(self, scope: str, observer: str, delivery: str, text: str, turn: int) -> str:
        _validate_ids(partner=self.partner, topic=self.topic)
        if observer == self.partner or not isinstance(self.term, Term):
            raise ValueError("invalid pledge")
        payload = [observer, delivery, turn, text, asdict(self)]
        return _TAG + _key(scope, json.dumps(payload, sort_keys=True, ensure_ascii=False))


@dataclass(frozen=True, slots=True)
class Assessment:
    proposal: Proposal
    serves_now: bool | None
    outcomes: tuple[Comparison, ...]


@dataclass(frozen=True, slots=True)
class View:
    status: str
    observer: str
    question: Question
    portrait: IdealView
    prior: tuple[tuple[str, Term], ...] = ()
    options: tuple[Assessment, ...] = ()
    records: tuple[Record, ...] = ()
    event_count: int = 0

    def event_cues(self, scope_id: str, event: Event) -> list[str]:
        """Call before recording the exact, correctly attributed statement or confirmation."""
        if self.status != "ok" or self.portrait.binding != _key(scope_id, self.observer):
            return []
        record = next((r for r in self.records if r.origin == event.origin), None)
        if record is None or self.event_count >= MAX_EVENTS:
            return []
        return record.cues(scope_id, self.observer, self.portrait.turn, event)

    def delivery(self, scope_id: str, *, key: str, delivery_id: str, text: str) -> tuple[list[str], Pledge | None]:
        """Prepare cues only for an exact candidate. Retain the pledge only on actual delivery."""
        option = next((o.proposal for o in self.options if o.proposal.key == key), None)
        if self.status != "ok" or option is None or option.text != text:
            return [], None
        cues = self.portrait.delivery_cues(scope_id, observer_id=self.observer, delivery_id=delivery_id, text=text)
        if not cues or not option.term:
            return cues, None
        pledge = Pledge(self.question.partner, self.question.topic, option.term)
        return [*cues, pledge.cue(scope_id, self.observer, delivery_id, text, self.portrait.turn)], pledge

    async def is_current(
        self, brain: BrainEngine, scope_id: str, *, observer_id: str, question: Question,
        decisions: tuple[Decision, ...], writings: Mapping[str, str], pledges: Mapping[str, Pledge],
        events: tuple[Event, ...] = (),
    ) -> bool:
        return self.status == "ok" and self == await preview_future(
            brain, scope_id, observer_id=observer_id, question=question,
            decisions=decisions, writings=writings, pledges=pledges, events=events,
        )


async def preview_future(
    brain: BrainEngine, scope_id: str, *, observer_id: str, question: Question,
    decisions: tuple[Decision, ...], writings: Mapping[str, str], pledges: Mapping[str, Pledge],
    events: tuple[Event, ...] = (),
) -> View:
    """Replay the observer's complete journal before filtering by partner and topic."""
    if observer_id == question.partner:
        raise ValueError("expected distinct participants")
    words, receipts = dict(writings), dict(pledges)
    portrait = await preview_ideal(brain, scope_id, observer_id=observer_id, decisions=decisions, writings=words)
    blank = View(portrait.status, observer_id, question, portrait)
    if portrait.status != "ok":
        return blank
    promises = tuple(e for e in portrait.history if e.kind == "promise")
    sources = tuple(e.source for e in promises)
    rows = await brain.store.find_memory_entries(
        scope_id, (), source_ids=sources, limit=len(sources),
    ) if sources else []
    by_source = {row["source"]["source_id"]: row for row in rows}
    if set(by_source) != set(sources) or {r["source"]["delivery_id"] for r in rows} != set(receipts):
        return replace(blank, status="incomplete")
    initial: dict[str, tuple[Record, str, Row]] = {}
    selected = []
    for entry in promises:
        row = by_source[entry.source]
        delivery = row["source"]["delivery_id"]
        receipt = receipts[delivery]
        cue = receipt.cue(scope_id, observer_id, delivery, entry.text, row["source"]["revision"] - 1)
        if _values(row, _TAG) != {cue.removeprefix(_TAG)}:
            return replace(blank, status="unverified")
        start = row["source"]
        chain = _key(scope_id, json.dumps([entry.source, cue, start["revision"]]))
        record = Record(entry.source, receipt.term, entry.source, receipt.term, chain)
        initial[entry.source] = (record, receipt.partner, start)
        if (receipt.partner, receipt.topic) == (question.partner, question.topic):
            selected.append(entry.source)
    status, states = await replay_events(brain, scope_id, observer_id, initial, events)
    if status != "ok":
        return replace(blank, status=status)
    records = tuple(states[k] for k in selected)
    prior = tuple((r.origin, r.due) for r in records if r.due is not None)
    if (words != writings or receipts != pledges or not (await brain.profile_for(scope_id)).memory_routing
            or portrait.revision != (await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0)
            or portrait.turn != (await brain.store.get_dialogue_state(scope_id) or {}).get("revision", 0)):
        return replace(blank, status="stale")
    terms = tuple(t for _, t in prior)
    options = tuple(Assessment(
        p, None if question.want is None else question.want in p.serves,
        tuple(compare(f, terms, p.term) for f in question.futures),
    ) for p in question.proposals)
    return replace(blank, prior=prior, options=options, records=records, event_count=len(events))
