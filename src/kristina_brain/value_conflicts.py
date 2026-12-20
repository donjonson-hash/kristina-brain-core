"""Offline comparison of feasible plans against four evidenced values. No dispatch."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import permutations, product
from typing import TYPE_CHECKING, Literal

from .convictions import Convictions, Ground, _claim, discover_convictions
from .deliberation import _grounds
from .expectations import _validate_ids
from .reading_change import _key

if TYPE_CHECKING:
    from .engine import BrainEngine

VALUES = ("autonomy", "honesty", "care", "closeness")
CLAIMS = (
    "самостоятельность требует свободы выбора", "доверие требует честности",
    "забота требует помощи", "близость требует общения",
)
_NOUN = ("самостоятельность", "честность", "забота", "близость")
_INSTRUMENTAL = ("самостоятельностью", "честностью", "заботой", "близостью")
Status = Literal["ok", "disabled", "stale", "incomplete", "no_basis", "inconsistent", "unavailable"]
Plan = tuple[str, ...]
Edge = tuple[str, str]
Fact = tuple[str, str]


def priority_claim(higher: str, lower: str) -> str:
    if higher == lower:
        raise ValueError("a priority requires distinct values")
    return f"{_NOUN[VALUES.index(higher)]} имеет приоритет перед {_INSTRUMENTAL[VALUES.index(lower)]}"


@dataclass(frozen=True, slots=True)
class Part:
    """Top-level option, or an additional act explicitly compatible with named options."""

    key: str
    effects: tuple[int | None, ...]
    units: int = 1
    attach_to: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Situation:
    parts: tuple[Part, ...]
    capacity: int


@dataclass(frozen=True, slots=True)
class Basis:
    higher: str
    lower: str | None
    grounds: tuple[Ground, ...]


@dataclass(frozen=True, slots=True)
class Assessment:
    plan: Plan
    effects: tuple[int | None, ...]
    cost: tuple[str, ...]
    units: int


@dataclass(frozen=True, slots=True)
class Comparison:
    status: Status
    options: tuple[Assessment, ...] = ()
    possible: tuple[Plan, ...] = ()
    relevant_unknowns: tuple[Fact, ...] = ()
    orders: int = 0
    worlds: int = 0
    priority_sensitive: bool = False
    tied: bool = False

    @property
    def recommended(self) -> Plan | None:
        return self.possible[0] if self.status == "ok" and len(self.possible) == 1 else None


@dataclass(frozen=True, slots=True)
class ValuePreview:
    revision: int
    turn: int
    binding: str
    result: Comparison
    basis: tuple[Basis, ...] = ()

    async def is_current(
        self, brain: BrainEngine, scope_id: str, *, observer_id: str, scene_id: str, situation: Situation,
    ) -> bool:
        return self.result.status == "ok" and self == await preview_value_conflict(
            brain, scope_id, observer_id=observer_id, scene_id=scene_id, situation=situation,
        )


def _validate(situation: Situation) -> None:
    parts = situation.parts
    if not isinstance(parts, tuple) or not 2 <= len(parts) <= 8:
        raise ValueError("provide 2 to 8 parts")
    if type(situation.capacity) is not int or situation.capacity < 0:
        raise ValueError("expected a nonnegative capacity")
    for part in parts:
        _validate_ids(part_id=part.key)
        if type(part.units) is not int or part.units < 1:
            raise ValueError("each part uses at least one unit")
        if not isinstance(part.effects, tuple) or len(part.effects) != len(VALUES) or any(
            x is not None and (type(x) is not int or x not in (-1, 0, 1)) for x in part.effects
        ):
            raise ValueError("each value needs -1, 0, 1 or None")
        if not isinstance(part.attach_to, tuple) or not all(isinstance(k, str) for k in part.attach_to):
            raise ValueError("expected a tuple of base keys")
    if len({p.key for p in parts}) != len(parts):
        raise ValueError("duplicate part")
    bases = {p.key for p in parts if not p.attach_to}
    if len(bases) < 2 or any(not set(p.attach_to) <= bases for p in parts):
        raise ValueError("require two base options and valid compatibility links")
    if sum(p.effects.count(None) for p in parts) > 4:
        raise ValueError("pilot supports up to four unknown facts")


def _plans(situation: Situation) -> tuple[Plan, ...]:
    available = [p for p in situation.parts if p.units <= situation.capacity]
    plans: list[Plan] = []
    for base in available:
        if not base.attach_to:
            plans.append((base.key,))
            plans.extend((base.key, extra.key) for extra in available
                         if base.key in extra.attach_to and base.units + extra.units <= situation.capacity)
    return tuple(sorted(plans))


def _effects(plan: Plan, parts: dict[str, Part], facts: dict[Fact, int]) -> tuple[int | None, ...]:
    # An additional act cannot erase a known loss. Neutral effects leave the other part intact.
    result: list[int | None] = []
    for i, value in enumerate(VALUES):
        column = [facts.get((key, value), parts[key].effects[i]) for key in plan]
        result.append(-1 if -1 in column else None if None in column else int(1 in column))
    return tuple(result)


def _compare(situation: Situation, priorities: tuple[Edge, ...]) -> Comparison:
    _validate(situation)
    parts = {p.key: p for p in situation.parts}
    plans = _plans(situation)
    if not plans:
        return Comparison("unavailable")
    edges = [(VALUES.index(a), VALUES.index(b)) for a, b in priorities]
    orders = [order for order in permutations(range(len(VALUES)))
              if all(order.index(a) < order.index(b) for a, b in edges)]
    if not orders:
        return Comparison("inconsistent")
    options = []
    for plan in plans:
        effects = _effects(plan, parts, {})
        cost = tuple(name for name, effect in zip(VALUES, effects, strict=True) if effect == -1)
        options.append(Assessment(plan, effects, cost, sum(parts[k].units for k in plan)))
    used = set().union(*plans)
    unknowns = sorted((key, name) for key in used for name, effect in zip(VALUES, parts[key].effects, strict=True)
                      if effect is None)
    possible: set[Plan] = set()
    changes: set[Fact] = set()
    # Keying a fact by its part keeps the same unknown consistent across all compound plans.
    seen: dict[tuple[int, tuple[int, ...], int], tuple[Plan, ...]] = {}
    sensitive = tied = False
    for values in product((-1, 0, 1), repeat=len(unknowns)):
        facts = dict(zip(unknowns, values, strict=True))
        vectors = {p: _effects(p, parts, facts) for p in plans}
        first: tuple[Plan, ...] = ()
        for j, order in enumerate(orders):
            scores = {p: tuple(v[i] for i in order) for p, v in vectors.items()}
            best = max(scores.values())
            winners = tuple(p for p in plans if scores[p] == best)
            possible.update(winners)
            tied |= len(winners) > 1
            if not first:
                first = winners
            sensitive |= winners != first
            for i, fact in enumerate(unknowns):
                key = (i, values[:i] + values[i+1:], j)
                if seen.setdefault(key, winners) != winners:
                    changes.add(fact)
    return Comparison("ok", tuple(options), tuple(sorted(possible)), tuple(sorted(changes)),
                      len(orders), 3 ** len(unknowns), sensitive, tied)


def _basis(scope: str, report: Convictions) -> tuple[Basis, ...]:
    items = {item.topic: item for item in report.items}
    result = []
    for i, value in enumerate(VALUES):
        for other in (None, *VALUES):
            if value == other:
                continue
            claim = _claim(scope, priority_claim(value, other) if other else CLAIMS[i])
            if claim and claim[0] in items:
                pair = _grounds(items[claim[0]])
                if pair:
                    result.append(Basis(value, other, pair))
    return tuple(result)


def situation_binding(scope_id: str, observer_id: str, scene_id: str, situation: Situation) -> str:
    """Identify the exact options, projected effects and capacity used in the original comparison."""
    return _key(scope_id, json.dumps([observer_id, scene_id, asdict(situation)], sort_keys=True))


async def preview_value_conflict(
    brain: BrainEngine, scope_id: str, *, observer_id: str, scene_id: str, situation: Situation,
) -> ValuePreview:
    """Read priorities from the character's evidence, never from input order or an action ID."""
    _validate_ids(scene_id=scene_id, observer_id=observer_id)
    _validate(situation)
    binding = situation_binding(scope_id, observer_id, scene_id, situation)
    turn = int((await brain.store.get_dialogue_state(scope_id) or {}).get("revision", 0))
    report = await discover_convictions(brain, scope_id, observer_id=observer_id)
    if report.status != "ok":
        return ValuePreview(report.revision, turn, binding, Comparison(report.status))
    basis = _basis(scope_id, report)
    if {g.higher for g in basis if g.lower is None} != set(VALUES):
        comparison = Comparison("no_basis")
    else:
        comparison = _compare(situation, tuple((g.higher, g.lower) for g in basis if g.lower is not None))
    if (not await report.is_current(brain, scope_id)
            or (await brain.store.get_dialogue_state(scope_id) or {}).get("revision", 0) != turn):
        return ValuePreview(report.revision, turn, binding, Comparison("stale"))
    return ValuePreview(report.revision, turn, binding, comparison, basis)
