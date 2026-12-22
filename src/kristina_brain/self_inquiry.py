"""Deterministic private inquiry replay. No text input, generation, endorsement or memory writes."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from typing import Literal

from .affect_shadow import _utc
from .private_revisit import Trigger
from .value_discovery import Comparison, Hypothesis, Rule, Study, discover, validate

State = Literal["ambiguous", "untested", "supported", "challenged", "insufficient"]
QuestionKind = Literal["distinguish", "tradeoff", "pattern", "exception"]


@dataclass(frozen=True, slots=True)
class Tick:
    """An opportunity to reflect. Only a host-attested free tick permits a new private question."""

    at: datetime
    trigger: Trigger | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "at", _utc(self.at))
        if self.trigger not in ("free", "cue", "prompt", None):
            raise ValueError("unknown trigger")


@dataclass(frozen=True, slots=True)
class Memory:
    """An opaque, versioned link to a comparison. A preferred alternative need not have occurred."""

    event: str
    version: int
    basis: str
    context: str
    preferred_actual: bool


@dataclass(frozen=True, slots=True)
class Account:
    rule: Rule
    supporting: tuple[Memory, ...]
    opposing: tuple[Memory, ...]


@dataclass(frozen=True, slots=True)
class Question:
    """Structured question, not a report that the actor asked it aloud."""

    kind: QuestionKind
    focus: tuple[Rule, ...]
    contrasts: tuple[tuple[Rule, Rule], ...]
    grounds: tuple[Memory, ...]


@dataclass(frozen=True, slots=True)
class Entry:
    study: Study
    tick: Tick
    state: State
    revised: bool
    accounts: tuple[Account, ...]
    question: Question | None
    pending: Question | None


def _account(rule: Rule, rows: tuple[Comparison, ...]) -> Account:
    supporting: list[Memory] = []
    opposing: list[Memory] = []
    for row in rows:
        prediction = rule.predict(row.case)
        if not prediction or not row.vote:
            continue
        ref = Memory(row.key, row.version, row.basis, row.case.context, row.vote > 0)
        (supporting if prediction == row.vote else opposing).append(ref)
    return Account(rule, tuple(supporting), tuple(opposing))


def _ask(state: State, rules: tuple[Rule, ...], accounts: tuple[Account, ...], pending: Question | None) -> Question | None:
    """Find a contrast from actual votes. Never invent a missing event or select a motive."""
    if state == "ambiguous":
        grounds = {item for account in accounts if account.rule in rules for item in account.supporting}
        return Question("distinguish", rules, tuple(combinations(rules, 2)),
                        tuple(sorted(grounds, key=lambda r: r.event)))
    if len(rules) != 1:
        return None
    winner, = rules
    primary = next(a for a in accounts if a.rule == winner)
    if state == "challenged" and primary.opposing:
        return Question("exception", rules, (), primary.opposing)
    if state == "supported" and pending is None:
        return Question("pattern", rules, (), primary.supporting)
    if state != "untested":
        return None

    # A previously plausible explanation lost to a competing one in a concrete episode.
    pairs = []
    conflicts = set()
    for rival in accounts:
        if rival.rule == winner:
            continue
        conflict = set(primary.supporting).intersection(rival.opposing)
        if conflict:
            pairs.append((winner, rival.rule))
            conflicts.update(conflict)
    if pairs:
        return Question("tradeoff", rules, tuple(pairs), tuple(sorted(conflicts, key=lambda r: r.event)))
    return None


def replay(study: Study, history: Iterable[Comparison], *, ticks: Iterable[Tick]) -> tuple[Entry, ...]:
    """Reconstruct a private timeline from complete logs. No request for a particular question.

    Ticks contain no topic or answer. Replaying an unchanged state produces no additional
    entry. A later free tick cannot claim an externally cued transition as its own.
    """
    log = tuple(history)
    clock: dict[datetime, Tick] = {}
    for tick in ticks:
        if clock.setdefault(tick.at, tick) != tick:
            raise ValueError("conflicting origins at the same time")

    entries: list[Entry] = []
    pending: Question | None = None
    anchor: Hypothesis | None = None
    previous: Hypothesis | None = None
    previous_state: State = "insufficient"
    previous_rules: tuple[Rule, ...] = ()
    for at in sorted(clock):
        tick = clock[at]
        current = discover(study, log, at=at)
        if previous and previous.evidence == current.evidence:
            # Even a silent tick advances the boundary for detecting late evidence.
            previous = current
            continue
        # Revisions or delayed insertions into an already examined interval invalidate
        # the old explanation. Rebuild from visible memory without counting it twice.
        revised = previous is not None and tuple(
            r for r in current.evidence if r.case.act.event.at < previous.cut
        ) != previous.evidence
        check = validate(anchor, log, at=at) if anchor is not None else None
        if check is not None and check.status == "revised":
            anchor = None
        rules = current.candidates
        state: State
        if anchor is not None and check is not None:
            if check.status not in ("supported", "challenged", "untested"):
                raise ValueError("inconsistent frozen hypothesis")
            state = check.status
            rules = anchor.candidates
        elif current.rule is not None:
            anchor = current
            state = "untested"
        else:
            state = "ambiguous" if rules else "insufficient"

        changed = state != previous_state or rules != previous_rules
        if revised or changed:
            # Keep rejected alternatives only for the transition that distinguishes them.
            alternatives = set(rules)
            if not revised and previous_state == "ambiguous":
                alternatives.update(previous_rules)
            accounts = tuple(_account(rule, current.evidence) for rule in sorted(alternatives))
            question = _ask(state, rules, accounts, pending) if changed and tick.trigger == "free" else None
            # Revisions revoke references to superseded evidence. Predictive support
            # alone does not answer a question about a motive.
            if question is not None or revised or state != "supported" or previous_state != "untested":
                pending = question
            entries.append(Entry(study, tick, state, revised, accounts, question, pending))
        previous, previous_state, previous_rules = current, state, rules
    return tuple(entries)
