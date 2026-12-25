"""Offline personal value and willingness to repeat, independent of affect and approval."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from math import fsum
from typing import Literal

from .affect_shadow import _key, _unit, _utc
from .farewell_choice import Experience
from .profile import PersonaProfile
from .self_appraisal import Action, Activity, Fulfilment, Observation, Valence, valence_at

Reason = Literal["unknown", "balanced", "opposed", "too_costly", "within_limit"]


@dataclass(frozen=True, slots=True)
class Priority:
    """One self-endorsed concern. Signed impacts are about the past act and a future alternative."""

    goal: str
    weight: float
    past: float | None
    future: float | None
    limit: float | None

    def __post_init__(self) -> None:
        _key(self.goal)
        _unit(self.weight)
        if not self.weight:
            raise ValueError("need a positive priority weight")
        for impact in (self.past, self.future):
            if impact is not None and (type(impact) not in (int, float) or not -1 <= impact <= 1):
                raise ValueError("goal impact must be signed and bounded")
        if self.limit is not None:
            _unit(self.limit)


@dataclass(frozen=True, slots=True)
class Perspective:
    """One complete private version. The host supplies opaque references to the grounds."""

    action: Action
    author: str
    version: int
    basis: str
    known_at: datetime
    priorities: tuple[Priority, ...]
    expected_cost: float | None

    def __post_init__(self) -> None:
        _key(self.basis)
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if self.author != self.action.observer or self.known_at < self.action.event.at:
            raise ValueError("need the actor's own perspective after the event")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("expected a positive revision")
        if (type(self.priorities) is not tuple or not all(isinstance(p, Priority) for p in self.priorities)
                or len({p.goal for p in self.priorities}) != len(self.priorities)):
            raise ValueError("need one immutable entry per goal")
        if self.expected_cost is not None:
            _unit(self.expected_cost)


@dataclass(frozen=True, slots=True)
class Reflection:
    """A private historical snapshot. Only the derived Experience belongs in farewell history."""

    action: Action
    at: datetime
    valence: Valence
    perspective: Perspective | None
    personal_value: float | None
    future_value: float | None
    cost_limit: float | None
    would_repeat: bool | None
    reason: Reason

    def farewell_experience(self, outcome: Fulfilment | None = None) -> Experience | None:
        action = self.action
        if not isinstance(action, Activity):
            raise ValueError("this action is outside the farewell menu")
        known = action.event.at if self.perspective is None else self.perspective.known_at
        kept = None
        if outcome is not None and outcome.known_at < self.at:
            if outcome.activity != action:
                raise ValueError("outcome belongs to another action")
            kept = outcome.kept
            known = max(known, outcome.known_at)
        if self.would_repeat is None and kept is None:
            return None
        return Experience(action.event, action.observer, action.recipient, action.synthetic,
                          known, action.aim, self.would_repeat, kept)


def _latest(action: Action, history: Iterable[Perspective], at: datetime) -> Perspective | None:
    visible: dict[int, Perspective] = {}
    for item in history:
        if item.known_at >= at:
            continue
        if item.action != action or visible.setdefault(item.version, item) != item:
            raise ValueError("unrelated or conflicting perspective")
    last = None
    used: set[str] = set()
    for number, version in enumerate(sorted(visible), start=1):
        row = visible[version]
        if version != number or row.basis in used or (last and row.known_at <= last.known_at):
            raise ValueError("need consecutive revisions, increasing times and distinct grounds")
        last = row
        used.add(row.basis)
    return last


def _average(view: Perspective | None, axis: Literal["past", "future"]) -> float | None:
    goals = view.priorities if view else ()
    total = fsum(p.weight for p in goals)
    terms = []
    for p in goals:
        effect = p.past if axis == "past" else p.future
        if effect is None:
            return None
        terms.append(p.weight * effect)
    return fsum(terms) / total if total else None


def past_value(action: Action, history: Iterable[Perspective], *, at: datetime) -> tuple[Perspective | None, float | None]:
    """Retrospective value only, with the same as-of revision checks as reflect."""
    view = _latest(action, history, _utc(at))
    return view, _average(view, "past")


def reflect(action: Action, observations: Iterable[Observation], history: Iterable[Perspective], *,
            at: datetime, initial: Mapping[str, float], baseline: Mapping[str, float],
            profile: PersonaProfile) -> Reflection:
    """Use the full history strictly before at. Never substitute pleasure for missing evidence."""
    at = _utc(at)
    affect = valence_at(action, observations, at=at, initial=initial, baseline=baseline, profile=profile)
    view = _latest(action, history, at)
    goals = view.priorities if view else ()
    past, future = _average(view, "past"), _average(view, "future")

    def result(reason: Reason, repeat: bool | None = None, limit: float | None = None) -> Reflection:
        return Reflection(action, at, affect, view, past, future, limit, repeat, reason)

    if future is None or view is None:
        return result("unknown")
    if abs(future) <= 1e-12:
        return result("balanced")
    if future < 0:
        return result("opposed", False)

    # Only goals advanced by repetition can justify its cost. Conflicts lower the net value.
    gains = [(p.weight * p.future, p.limit) for p in goals if p.future is not None and p.future > 0]
    if any(limit is None for _, limit in gains):
        return result("unknown")
    tolerance = fsum(gain * limit for gain, limit in gains if limit is not None) / fsum(g for g, _ in gains)
    ceiling = future * tolerance
    if view.expected_cost is None:
        return result("unknown", limit=ceiling)
    if view.expected_cost > ceiling + 1e-12:
        return result("too_costly", False, ceiling)
    return result("within_limit", True, ceiling)
