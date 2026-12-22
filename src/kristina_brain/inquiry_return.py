"""Offline retrieval of unresolved questions. No speech, endorsement, or durable writes."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from .self_inquiry import Memory, Question, Tick, replay
from .value_discovery import Comparison, Rule, Study, discover


@dataclass(frozen=True, slots=True)
class OpenQuestion:
    study: Study
    asked_at: datetime
    question: Question


@dataclass(frozen=True, slots=True)
class Perspective:
    """Agreement (+1), opposition (-1), or no difference (0) for each original rule."""

    signs: tuple[tuple[Rule, int], ...]
    context: str | None = None


@dataclass(frozen=True, slots=True)
class Return:
    origin: OpenQuestion
    tick: Tick
    perspective: Perspective
    grounds: tuple[Memory, ...]


@dataclass(frozen=True, slots=True)
class Review:
    # Historical selections remain reproducible even when a later correction retires a question.
    returns: tuple[Return, ...]
    open_questions: tuple[OpenQuestion, ...]


def _perspective(question: Question, row: Comparison) -> Perspective | None:
    vote = row.vote
    if not vote:
        return None
    rules = set(question.focus)
    for pair in question.contrasts:
        rules.update(pair)
    # An absent or differently typed observation must never masquerade as a controlled tie.
    for option in (row.case.actual, row.case.other):
        facts = dict(option)
        for rule in rules:
            expected = int if rule.kind == "number" else str
            if type(facts.get(rule.field)) is not expected:
                return None
    signs = {rule: vote * rule.predict(row.case) for rule in sorted(rules)}
    perspective = Perspective(tuple(signs.items()))
    if question.kind == "distinguish":
        return perspective if 1 in signs.values() and -1 in signs.values() else None

    focus, = question.focus
    if not signs[focus]:
        return None
    if question.kind == "tradeoff":
        rivals = [signs[r] for _, r in question.contrasts]
        # A direct conflict, or a comparison holding all competing predictions neutral.
        if -signs[focus] in rivals or not any(rivals):
            return perspective
        return None
    # A repeated prediction alone cannot explain a pattern. For an exception,
    # another contrary preference in a different context is a distinct comparison.
    if signs[focus] != -1:
        return None
    if question.kind == "exception":
        return Perspective(perspective.signs, row.case.context)
    return perspective


def revisit(study: Study, history: Iterable[Comparison], *, ticks: Iterable[Tick]) -> Review:
    """Replay complete histories. The caller supplies neither a target question nor an answer."""
    log, clock = tuple(history), tuple(ticks)
    # Stage 7 verifies trigger conflicts, scope, provenance and the chronology of versions.
    entries = {e.tick.at: e for e in replay(study, log, ticks=clock)}
    origins: dict[OpenQuestion, tuple[Comparison, ...]] = {}
    visits: list[Return] = []
    previous: datetime | None = None
    for tick in sorted(set(clock), key=lambda t: t.at):
        entry = entries.get(tick.at)
        if not origins and (entry is None or entry.question is None):
            continue
        rows = discover(study, log, at=tick.at).evidence
        for origin, snapshot in tuple(origins.items()):
            if entry is not None and entry.revised:
                # Revalidate the evidence at birth, including late insertions before birth.
                if tuple(r for r in rows if r.case.act.event.at < origin.asked_at) != snapshot:
                    del origins[origin]
                    continue
            if tick.trigger != "free" or previous is None:
                continue

            seen: set[Perspective] = set()
            fresh: dict[Perspective, list[Memory]] = {}
            for row in rows:
                angle = _perspective(origin.question, row)
                if angle is None:
                    continue
                if row.case.act.event.at <= previous or row.version != 1:
                    seen.add(angle)
                else:
                    ref = Memory(row.key, row.version, row.basis, row.case.context, row.vote > 0)
                    fresh.setdefault(angle, []).append(ref)
            for angle, refs in fresh.items():
                if angle not in seen:
                    visits.append(Return(origin, tick, angle, tuple(refs)))

        # A new question at this tick cannot return to itself. Older topics can coexist.
        if entry is not None and entry.question is not None:
            origin = OpenQuestion(study, tick.at, entry.question)
            origins[origin] = rows
        previous = tick.at
    return Review(tuple(visits), tuple(origins))
