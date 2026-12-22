"""Offline relative priorities from independent, revisable comparisons of earlier choices."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from itertools import combinations
from typing import Literal

from .affect_shadow import _key, _unit, _utc
from .personal_value import Perspective, Priority
from .preference_change import Position
from .self_appraisal import Action


@dataclass(frozen=True, slots=True)
class Tradeoff:
    """The act protected one concern. A distinct available alternative protected another."""

    act: Action
    alternative: str
    protected: str
    forgone: str
    free_choice: bool | None

    def __post_init__(self) -> None:
        for key in (self.alternative, self.protected, self.forgone):
            _key(key)
        if self.alternative == self.act.aim or self.protected == self.forgone:
            raise ValueError("need two different actions and concerns")
        if self.free_choice is not None and type(self.free_choice) is not bool:
            raise ValueError("need explicit availability of a free choice")


@dataclass(frozen=True, slots=True)
class Review:
    """Host-attested personal comparison of actions, never an automatic evaluation."""

    tradeoff: Tradeoff
    author: str
    version: int
    basis: str
    at: datetime
    known_at: datetime
    position: Position

    def __post_init__(self) -> None:
        act = self.tradeoff.act
        _key(self.basis)
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if self.author != act.observer or self.basis == act.event.event_id:
            raise ValueError("need the actor's separate, private review")
        if type(self.version) is not int or self.version < 1 or not act.event.at < self.at <= self.known_at:
            raise ValueError("invalid review version or chronology")
        if not isinstance(self.position, Position) or not (self.position.choices or set()) <= {
            act.aim, self.tradeoff.alternative
        }:
            raise ValueError("review must concern these two actions")

    @property
    def supported_goal(self) -> str | None:
        choices = self.position.choices
        if self.tradeoff.free_choice is not True or choices is None or len(choices) != 1:
            return None
        return self.tradeoff.protected if self.tradeoff.act.aim in choices else self.tradeoff.forgone


@dataclass(frozen=True, slots=True)
class Effect:
    """Consequences supplied for the current act. No input weight."""

    goal: str
    past: float | None
    future: float | None
    limit: float | None

    def __post_init__(self) -> None:
        _key(self.goal)
        for impact in (self.past, self.future):
            if impact is not None and (type(impact) not in (int, float) or not -1 <= impact <= 1):
                raise ValueError("invalid goal impact")
        if self.limit is not None:
            _unit(self.limit)


@dataclass(frozen=True, slots=True)
class Learned:
    """Private provenance and one version for personal_value.reflect."""

    perspective: Perspective
    evidence: tuple[Review, ...]
    status: Literal["estimated", "incomplete", "conflict"]

    @property
    def supported_goals(self) -> frozenset[str]:
        """Concerns actually endorsed, even if absent from the current decision."""
        return frozenset(goal for row in self.evidence if (goal := row.supported_goal) is not None)


def _latest(action: Action, history: Iterable[Review], cut: datetime, basis: str) -> tuple[Review, ...]:
    eligible: dict[str, dict[int, Review]] = {}
    for row in history:
        if not isinstance(row, Review):
            raise ValueError("only explicit personal comparisons are evidence")
        if row.known_at >= cut:
            continue
        act = row.tradeoff.act
        if (act.observer, act.event.scope, act.synthetic) != (action.observer, action.event.scope, action.synthetic):
            raise ValueError("wrong owner, scope or source kind")
        key = act.event.event_id
        if key == action.event.event_id or act.event.at >= action.event.at:
            raise ValueError("cannot learn from the current act or later actions")
        versions = eligible.setdefault(key, {})
        if versions.setdefault(row.version, row) != row:
            raise ValueError("conflicting review for one event version")

    latest = []
    used = {basis, action.event.event_id, *eligible}
    for key in sorted(eligible):
        previous = None
        versions = eligible[key]
        for number, version in enumerate(sorted(versions), start=1):
            item = versions[version]
            if number != version or item.basis in used:
                raise ValueError("need consecutive versions and independent grounds")
            if previous and (item.tradeoff != previous.tradeoff or item.at <= previous.at
                             or item.known_at <= previous.known_at):
                raise ValueError("revision cannot rewrite the event or predate the previous review")
            used.add(item.basis)
            previous = item
        latest.append(versions[len(versions)])
    return tuple(latest)


def derive(action: Action, history: Iterable[Review], *, effects: Iterable[Effect],
           expected_cost: float | None, version: int, basis: str, known_at: datetime) -> Learned:
    """Reconstruct one private view from all reviews known strictly before its timestamp."""
    cut = _utc(known_at)
    inputs: dict[str, Effect] = {}
    for item in effects:
        if not isinstance(item, Effect) or item.goal in inputs:
            raise ValueError("need one unweighted effect per concern")
        inputs[item.goal] = item
    if len(inputs) < 2:
        raise ValueError("relative priorities require at least two concerns")
    evidence = _latest(action, history, cut, basis)

    def empty(reason: Literal["incomplete", "conflict"]) -> Learned:
        return Learned(Perspective(action, action.observer, version, basis, cut, (), expected_cost), evidence, reason)

    counts: dict[tuple[str, str], int] = {}
    for review in evidence:
        winner = review.supported_goal
        if winner is None:
            continue
        pair = review.tradeoff
        loser = pair.forgone if winner == pair.protected else pair.protected
        counts[winner, loser] = counts.get((winner, loser), 0) + 1

    # Each pair has the same total mass. More observations refine its ratio only.
    totals = {name: Fraction(0) for name in sorted(inputs)}
    leads = []
    for left, right in combinations(totals, 2):
        a, b = counts.get((left, right), 0), counts.get((right, left), 0)
        if not (a or b):
            return empty("incomplete")
        probability = Fraction(1 + a, 2 + a + b)
        totals[left] += probability
        totals[right] += 1 - probability
        if a != b:
            leads.append((left, right) if a > b else (right, left))
    # A cycle or a reversed strict comparison must not be hidden by a scalar ranking.
    if any(totals[high] <= totals[low] for high, low in leads):
        return empty("conflict")
    mass = sum(totals.values())
    priorities = tuple(Priority(goal, float(score / mass), inputs[goal].past, inputs[goal].future, inputs[goal].limit)
                       for goal, score in totals.items())
    return Learned(Perspective(action, action.observer, version, basis, cut, priorities, expected_cost),
                   evidence, "estimated")
