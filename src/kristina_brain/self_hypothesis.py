"""Private candidate explanations and separately attested positions. Pure as-of replay."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from .affect_shadow import _key, _utc
from .inquiry_return import Return, revisit
from .self_inquiry import Tick
from .value_discovery import Comparison, Rule, Study, discover

Stance = Literal["doubt", "accept", "reject"]
Schema = tuple[tuple[str, Literal["role", "number"]], ...]


@dataclass(frozen=True, slots=True)
class Conjecture:
    """The focal property may matter even when the other recorded properties are equal."""

    visit: Return
    focus: Rule
    schema: Schema
    snapshot: tuple[Comparison, ...]

    @property
    def formed_at(self) -> datetime:
        return self.visit.tick.at

    @property
    def exceptions(self) -> tuple[str, ...]:
        """Keep counterexamples to the broad rule, including non-isolated comparisons."""
        return tuple(r.key for r in self.snapshot if self.focus.predict(r.case) * r.vote == -1)


@dataclass(frozen=True, slots=True)
class View:
    """A separate private judgment about this exact conjecture, supplied by the host."""

    target: Conjecture
    author: str
    version: int
    basis: str
    at: datetime
    known_at: datetime
    stance: Stance

    def __post_init__(self) -> None:
        _key(self.basis)
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if self.author != self.target.visit.origin.study.observer or self.stance not in ("doubt", "accept", "reject"):
            raise ValueError("need the owner's explicit position")
        if type(self.version) is not int or self.version < 1 or not self.target.formed_at < self.at <= self.known_at:
            raise ValueError("need a later, versioned judgment")


@dataclass(frozen=True, slots=True)
class Reflection:
    conjecture: Conjecture
    stale: bool
    supporting: tuple[Comparison, ...]
    opposing: tuple[Comparison, ...]
    views: tuple[View, ...]

    @property
    def position(self) -> Stance | None:
        return self.views[-1].stance if self.views and not self.stale else None


def _schema(row: Comparison) -> Schema | None:
    left, right = dict(row.case.actual), dict(row.case.other)
    if left.keys() != right.keys() or any(type(left[k]) is not type(right[k]) for k in left):
        return None
    return tuple((k, "number" if isinstance(left[k], int) else "role") for k in sorted(left))


def _isolated(row: Comparison, focus: Rule, schema: Schema) -> int:
    if not row.vote or _schema(row) != schema:
        return 0
    left, right = dict(row.case.actual), dict(row.case.other)
    if any(left[k] != right[k] for k in left if k != focus.field):
        return 0
    return focus.predict(row.case) * row.vote


def _form(visit: Return, snapshot: tuple[Comparison, ...]) -> Conjecture | None:
    question = visit.origin.question
    if question.kind != "tradeoff":
        return None
    focus, = question.focus
    rows = {r.key: r for r in snapshot}
    origins = [rows[ref.event] for ref in question.grounds]
    schema = _schema(origins[0])
    if not schema or any(_schema(r) != schema for r in origins):
        return None
    # A neutral prediction is weaker than equality of the actual observed properties.
    contexts = {r.case.context for r in origins}
    for ref in visit.grounds:
        row = rows[ref.event]
        if row.case.context in contexts or _isolated(row, focus, schema) != 1:
            return None
    if any(_isolated(row, focus, schema) == -1 for row in snapshot):
        return None
    return Conjecture(visit, focus, schema, snapshot)


def _intact(candidate: Conjecture, rows: tuple[Comparison, ...]) -> bool:
    return tuple(r for r in rows if r.case.act.event.at < candidate.formed_at) == candidate.snapshot


def reflect(study: Study, history: Iterable[Comparison], *, ticks: Iterable[Tick],
            at: datetime, views: Iterable[View] = ()) -> tuple[Reflection, ...]:
    """Reconstruct candidates without reading judgments, then attach attributable views.

    Complete comparison, tick and judgment histories are required. All cuts are exclusive.
    """
    cut = _utc(at)
    log = tuple(history)
    clock = tuple(t for t in ticks if t.at < cut)
    current = discover(study, log, at=cut).evidence
    books: dict[Conjecture, dict[int, View]] = {}
    for visit in revisit(study, log, ticks=clock).returns:
        snapshot = discover(study, log, at=visit.tick.at).evidence
        candidate = _form(visit, snapshot)
        if candidate is not None:
            books[candidate] = {}

    used = {ref for r in log if r.known_at < cut for ref in (r.key, r.basis)}
    for view in set(views):
        if view.known_at >= cut:
            continue
        if view.target not in books or view.basis in used:
            raise ValueError("unreproducible target or reused grounds")
        used.add(view.basis)
        if not _intact(view.target, discover(study, log, at=view.at).evidence):
            raise ValueError("judgment on superseded evidence")
        versions = books[view.target]
        if view.version in versions:
            raise ValueError("conflicting judgment")
        versions[view.version] = view

    results = []
    for theory, versions in books.items():
        trail = tuple(versions[v] for v in sorted(versions))
        for index, item in enumerate(trail):
            if item.version != index + 1 or (index and trail[index - 1].known_at >= item.at):
                raise ValueError("missing version or revision before the previous view was available")
        stale = not _intact(theory, current)
        support, opposition = [], []
        if not stale:
            old_contexts = {r.case.context for r in theory.snapshot}
            for row in current:
                if row.case.act.event.at <= theory.formed_at:
                    continue
                sign = _isolated(row, theory.focus, theory.schema)
                if sign == -1:
                    opposition.append(row)
                elif sign == 1 and row.case.context not in old_contexts:
                    support.append(row)
        results.append(Reflection(theory, stale, tuple(support), tuple(opposition), trail))
    return tuple(results)
