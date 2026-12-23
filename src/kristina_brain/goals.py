"""Experience-based initiative. Only the host observes the world and applies effects.

A metric is an ordered, bounded quantity. Its nth key measures how often level n
was needed. The host describes legal one-unit actions, never a target or a script.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

from .expectations import (
    ExpectationConflict,
    ExpectationMemory,
    _anchor,
    _bind_observation,
    _inbound,
    _validate_ids,
    needs_evidence_review,
)
from .scene import Triple, evidence_index, requirements

Row = dict[str, Any]
_MAX_LEVELS = 16
_MAX_METRICS = 8
_MAX_METHODS = 8
_MAX_TICK = 2**53 - 1
_HISTORY = 32
_MAX_BREAKS = 8
_MAX_RESOLVED = 64
_CHOSEN = ("proposed", "revised", "planned", "claimed")


def _integer(value: Any, name: str, maximum: int = _MAX_TICK) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [0, {maximum}]")
    return value


def _value(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1_000_000:
        raise ValueError(f"{name} must be a finite number in [0, 1000000]")
    return float(value)


def _digest(*parts: object) -> str:
    data = json.dumps(parts, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def pending_promises(memory: Row) -> set[str]:
    return {row["intention_id"] for row in memory.get("prospects", {}).get("pending", [])}


def close_promises(memory: Row, resolved: list[Row]) -> None:
    """Move intentions to the bounded history. A broken one is the last to be forgotten."""
    records = memory.get("prospects", {})
    closed = {row["intention_id"] for row in resolved}
    history = [*records.get("history", []), *resolved]
    while len(history) > _MAX_RESOLVED:
        history.pop(next((i for i, row in enumerate(history) if row["outcome"] != "broken"), 0))
    memory["prospects"] = {
        "pending": [row for row in records.get("pending", []) if row["intention_id"] not in closed],
        "history": history,
    }


def _breaks(items: Any) -> tuple[tuple[str, float], ...]:
    if not isinstance(items, list) or not 1 <= len(items) <= _MAX_BREAKS:
        raise ValueError("breaks must list 1 to 8 promises")
    costs: dict[str, float] = {}
    for item in items:
        if not isinstance(item, dict) or set(item) != {"intention_id", "cost"}:
            raise ValueError("expected intention_id and cost only for each broken promise")
        _validate_ids(intention_id=item["intention_id"])
        if item["intention_id"] in costs:
            raise ValueError("duplicate promise")
        costs[item["intention_id"]] = _value(item["cost"], "cost")
    return tuple(sorted(costs.items()))


@dataclass(frozen=True)
class _Opportunity:
    metric: str
    level: int
    keys: tuple[str, ...]
    value: float
    deadline: int
    methods: tuple[tuple[float, str, int], ...]
    requires: dict[str, tuple[Triple, ...]]
    breaks: dict[str, tuple[tuple[str, float], ...]]

    def signature(self) -> Row:
        data = asdict(self)
        if not self.requires:
            del data["requires"]  # Retain the 1.15 digest for in-flight retries.
        if not self.breaks:
            del data["breaks"]
        return data

    def eligible(self, verified: dict[Triple, str], promised: set[str]) -> _Opportunity:
        """Drop unavailable methods and add the price of the promises that still stand."""
        if not self.requires and not self.breaks:
            return self
        breaks = {
            name: standing for name, items in self.breaks.items()
            if (standing := tuple(item for item in items if item[0] in promised))
        }
        methods = tuple(sorted(
            (cost + sum(price for _, price in breaks.get(name, ())), name, limit)
            for cost, name, limit in self.methods
            if all(fact in verified for fact in self.requires.get(name, ()))
        ))
        return replace(self, methods=methods, breaks=breaks)


def _world(items: list[Row]) -> dict[str, _Opportunity]:
    if not isinstance(items, list) or len(items) > _MAX_METRICS:
        raise ValueError("opportunities must be a list of at most 8 metrics")
    world: dict[str, _Opportunity] = {}
    for item in items:
        if not isinstance(item, dict) or set(item) != {"metric", "level", "keys", "value", "deadline", "actions"}:
            raise ValueError("expected metric, level, keys, value, deadline and actions only")
        metric, keys, actions = item["metric"], item["keys"], item["actions"]
        _validate_ids(metric=metric)
        if metric in world:
            raise ValueError("duplicate metric")
        if not isinstance(keys, list) or not 1 <= len(keys) <= _MAX_LEVELS:
            raise ValueError("keys must contain 1 to 16 observation keys in level order")
        for key in keys:
            _validate_ids(key=key)
        if len(set(keys)) != len(keys):
            raise ValueError("a key cannot justify multiple levels of the same metric")
        if not isinstance(actions, list) or len(actions) > _MAX_METHODS:
            raise ValueError("actions must be a list of at most 8 methods")
        methods: list[tuple[float, str, int]] = []
        conditions: dict[str, tuple[Triple, ...]] = {}
        broken: dict[str, tuple[tuple[str, float], ...]] = {}
        for action in actions:
            if not isinstance(action, dict) or set(action) - {"requires", "breaks"} != {"name", "cost", "limit"}:
                raise ValueError("expected name, cost, limit and optional requires or breaks for each action")
            name = action["name"]
            _validate_ids(name=name)
            if any(name == other for _, other, _ in methods):
                raise ValueError("duplicate method for this metric")
            if "requires" in action:
                conditions[name] = requirements(action["requires"])
            limit = _integer(action["limit"], "limit")
            if "breaks" in action:
                broken[name] = _breaks(action["breaks"])
                if limit > 1:  # A promise is broken once, so its price cannot repeat per unit.
                    raise ValueError("an action that breaks a promise must have limit 0 or 1")
            methods.append((_value(action["cost"], "cost"), name, limit))
        world[metric] = _Opportunity(
            metric,
            _integer(item["level"], "level", len(keys)),
            tuple(keys),
            _value(item["value"], "value"),
            _integer(item["deadline"], "deadline"),
            tuple(sorted(methods)),
            conditions,
            broken,
        )
    return world


def _candidate(item: _Opportunity, tick: int, memory: Row) -> Row | None:
    # All methods add one unit in one simulation step. Spend the cheapest available
    # unit first. Re-evaluate after every receipt instead of reserving a whole plan.
    available = ((cost, name) for cost, name, limit in item.methods for _ in range(min(limit, _MAX_LEVELS)))
    sources: set[str] = set()
    steps: list[str] = []
    score = 0.0
    for i, (cost, name) in enumerate(available, start=item.level):
        if i >= len(item.keys) or tick + len(steps) >= item.deadline:
            break
        key = item.keys[i]
        belief = memory["beliefs"].get(key)
        if not belief:
            break
        gain = item.value * belief["probability"] - cost
        if gain <= 0:  # On a tie, prefer doing nothing.
            break
        evidence = [e for e in memory["history"] if e["key"] == key and e["outcome"] != "withdrawn"]
        if not any(e["outcome"] == "occurred" for e in evidence):
            break  # An unsupported estimate cannot initiate work.
        sources.update(e["outcome_event_id"] for e in evidence)
        steps.append(name)
        score += gain
    if not steps:
        return None
    goal: Row = {
        "origin": "initiative",
        "metric": item.metric,
        "target": item.level + len(steps),
        "deadline": item.deadline,
        "score": score,
        "first_step": steps[0],
        "evidence": sorted(sources),
        "keys": list(item.keys),
    }
    if required := item.requires.get(steps[0]):
        verified = evidence_index(memory)
        goal["requires"] = [{"subject": s, "relation": r, "value": v} for s, r, v in required]
        goal["scene_evidence"] = sorted({verified[fact] for fact in required})
    if broken := item.breaks.get(steps[0]):
        goal["breaks"] = [name for name, _ in broken]
    return goal


def _choose(world: dict[str, _Opportunity], tick: int, memory: Row, active: Row | None) -> Row | None:
    choices = [option for item in world.values() if (option := _candidate(item, tick, memory))]
    # Retain an equally useful current goal. Input order and JSON key order do not matter.
    current = active["metric"] if active else None
    choices.sort(key=lambda g: (-g["score"], g["metric"] != current, g["metric"]))
    if not choices:
        return None
    chosen, *others = choices
    if others:  # What was given up is part of the decision.
        chosen["alternatives"] = [
            {key: g[key] for key in ("metric", "first_step", "score", "breaks") if key in g} for g in others
        ]
    return chosen


def _decide(
    memory: Row,
    active: Row | None,
    world: dict[str, _Opportunity],
    tick: int,
    event_id: str,
    claim: str | None,
    effect_command_id: str | None,
    token: str,
) -> tuple[Row | None, str, str]:
    if claim is not None and (not active or active["goal_id"] != claim):
        raise ExpectationConflict("goal is no longer active")
    if effect_command_id is not None and (
        not active or active["phase"] != "observing" or active["command"]["command_id"] != effect_command_id
    ):
        raise ExpectationConflict("the observed effect must refer to the last executed command")
    # Resolve conditions inside the transaction, including every retry after a
    # concurrent correction. Neither a lead nor the previous plan is proof.
    verified = evidence_index(memory)
    promised = pending_promises(memory)
    eligible = {key: item.eligible(verified, promised) for key, item in world.items()}
    if active:
        phase = active["phase"]
        if phase == "claimed":
            raise ExpectationConflict("record the outstanding command before considering another step")
        if phase == "observing" and claim is not None:
            raise ExpectationConflict("observe the previous step's outcome before requesting another")
        if phase == "observing" and tick <= active["command"]["tick"]:
            raise ExpectationConflict("a step requires at least one simulation tick")
        item = eligible.get(active["metric"])
        if not item or list(item.keys) != active["keys"] or item.deadline != active["deadline"]:
            return None, "cancelled", "context_changed"
        if tick > item.deadline:
            return None, "expired", "deadline_passed"
        if item.level >= active["target"]:
            own = effect_command_id is not None and active["command"]["before"] + 1 == active["target"]
            return None, "fulfilled" if own else "satisfied", "observed_target"
        if tick == item.deadline:
            return None, "expired", "no_time_left"
        if phase == "observing" and item.level <= active["command"]["before"]:
            if not item.value or (any(limit for _, _, limit in item.methods) and not _candidate(item, tick, memory)):
                return None, "cancelled", "no_supported_gain"
            return active, "waiting", "effect_unconfirmed"

    choice = _choose(eligible, tick, memory, active)
    if not choice:
        if not active:
            return None, "waiting", "no_supported_gain"
        metric = active["metric"]
        if not any(limit for _, _, limit in eligible[metric].methods):
            reason = "scene_unconfirmed" if any(limit for _, _, limit in world[metric].methods) else "no_method"
            return {**active, "phase": "paused", "first_step": None, "command": None}, "paused", reason
        return None, "cancelled", "no_supported_gain"

    # A different recipient, another broken promise, or dropping a prerequisite, needs a new claim even
    # if the numeric objective is unchanged. Changing tools alone is still safe.
    same = active is not None and all(
        active.get(k) == choice.get(k) for k in ("metric", "target", "deadline", "keys", "requires", "breaks")
    )
    if not same or active is None:
        # A change of objective must get a fresh approval from the simulation.
        choice.update(goal_id="g-" + token, source_event_id=event_id, phase="planned", command=None)
        return choice, "revised" if active else "proposed", "positive_expected_gain"
    choice.update(goal_id=active["goal_id"], source_event_id=active["source_event_id"], phase="planned", command=None)
    if claim is None:
        return choice, "planned", "rechecked"
    choice["phase"] = "claimed"
    choice["command"] = {
        "command_id": "c-" + token,
        "action": choice["first_step"],
        "metric": choice["metric"],
        "before": world[choice["metric"]].level,
        "event_id": event_id,
        "tick": tick,
    }
    if "scene_evidence" in choice:
        choice["command"]["scene_evidence"] = choice["scene_evidence"]
    if "breaks" in choice:
        choice["command"]["breaks"] = choice["breaks"]
    return choice, "claimed", "method_available"


def _break_promises(memory: Row, goal: Row, event_id: str, revision: int) -> None:
    """Doing it breaks the promise, whatever comes of it. Choosing or saying it does not."""
    command = goal["command"]
    broken = [
        {
            **row, "outcome": "broken", "outcome_event_id": event_id, "outcome_revision": revision,
            "broken_by": {
                "command_id": command["command_id"], "action": command["action"],
                "goal_id": goal["goal_id"], "metric": goal["metric"],
            },
        }
        for row in memory.get("prospects", {}).get("pending", [])
        if row["intention_id"] in command.get("breaks", ())
    ]
    if broken:
        close_promises(memory, broken)


_Transition = Callable[[Row, Row | None, str, int], tuple[Row | None, str, str]]


class ExperienceGoals:
    """One active objective per relationship. No prompt, scheduler or external action."""

    def __init__(self, memory: ExpectationMemory) -> None:
        self.memory = memory

    async def read(self, scope_id: str) -> Row:
        if not isinstance(scope_id, str) or not scope_id.strip():
            raise ValueError("scope_id must be non-empty")
        state = await self.memory.store.get_expectation_state(scope_id) or {}
        journal = state.get("goals", {})
        result = {"active": journal.get("active"), "history": journal.get("history", [])}
        if needs_evidence_review(state):
            result["review_required"] = True
        return result

    async def _change(
        self,
        scope_id: str,
        event_id: str,
        tick: int | None,
        signature: str,
        transition: _Transition,
        *,
        effect_command_id: str | None = None,
    ) -> Row:
        _validate_ids(event_id=event_id)

        def apply(memory: Row, dialogue: Mapping[str, Any]) -> bool:
            _anchor(dialogue, event_id)
            revision = _inbound(dialogue)
            if needs_evidence_review(memory):
                raise ExpectationConflict("review pre-upgrade evidence before planning from these beliefs")
            journal = memory.get("goals", {})
            history = journal.get("history", [])
            if history:
                last = history[-1]
                if last["event_id"] == event_id and journal["request"] == signature:
                    return False
                if revision <= last["revision"] or any(e["event_id"] == event_id for e in history):
                    raise ExpectationConflict("each transition requires a fresh observation")
                if tick is not None and tick < last["tick"]:
                    raise ExpectationConflict("the simulation clock cannot go backwards")
            previous = journal.get("active")
            token = _digest(scope_id, memory.get("rev", 0), revision, event_id, signature)[:32]
            active, status, reason = transition(memory, previous, token, revision)
            if status == "waiting" and not journal and not memory["beliefs"]:
                # A retry racing clear must not recreate an erased observation in a new journal.
                return False
            origin = _bind_observation(memory, dialogue, event_id)
            goal = active or previous or {}
            command = goal.get("command") or {}
            entry = {
                "event_id": event_id,
                "revision": revision,
                "origin": origin,
                "tick": tick if tick is not None else history[-1]["tick"],
                "status": status,
                "reason": reason,
                "goal_id": goal.get("goal_id"),
                "metric": goal.get("metric"),
                "target": goal.get("target"),
                "deadline": goal.get("deadline"),
                "first_step": goal.get("first_step"),
                "command_id": command.get("command_id"),
                "score": goal.get("score"),
                "evidence": goal.get("evidence", []),
            }
            if "scene_evidence" in goal:
                entry["scene_evidence"] = goal["scene_evidence"]
            if "breaks" in goal and status in (*_CHOSEN, "executed"):
                entry["breaks"] = goal["breaks"]
            if "alternatives" in goal and status in _CHOSEN:
                entry["alternatives"] = goal["alternatives"]
            if previous and status == "revised":
                entry["replaces"] = previous["goal_id"]
            if effect_command_id is not None:
                entry["effect_command_id"] = effect_command_id
            memory["goals"] = {"active": active, "history": [*history, entry][-_HISTORY:], "request": signature}
            return True

        saved = await self.memory.transact(scope_id, apply)
        if "goals" not in saved:
            return {
                "active": None,
                "history": [],
                "applied": False,
                "command": None,
                "status": "waiting",
                "reason": "no_supported_gain",
            }
        journal = saved["goals"]
        last = journal["history"][-1]
        issued = saved["applied"] and last["status"] == "claimed"
        return {
            "active": journal["active"],
            "history": journal["history"],
            "applied": saved["applied"],
            "status": last["status"],
            "reason": last["reason"],
            "command": journal["active"]["command"] if issued else None,
        }

    async def decide(
        self,
        scope_id: str,
        event_id: str,
        tick: int,
        opportunities: list[Row],
        *,
        claim: str | None = None,
        effect_command_id: str | None = None,
    ) -> Row:
        _integer(tick, "tick")
        if effect_command_id is not None:
            _validate_ids(effect_command_id=effect_command_id)
        world = _world(opportunities)
        signature = _digest("decide", claim, effect_command_id, tick, {k: v.signature() for k, v in world.items()})
        return await self._change(
            scope_id,
            event_id,
            tick,
            signature,
            lambda memory, active, token, revision: _decide(
                memory, active, world, tick, event_id, claim, effect_command_id, token
            ),
            effect_command_id=effect_command_id,
        )

    async def claim(
        self,
        scope_id: str,
        goal_id: str,
        event_id: str,
        tick: int,
        opportunities: list[Row],
    ) -> Row:
        _validate_ids(goal_id=goal_id)
        return await self.decide(scope_id, event_id, tick, opportunities, claim=goal_id)

    async def record(self, scope_id: str, command_id: str, event_id: str, executed: bool) -> Row:
        _validate_ids(command_id=command_id)
        if not isinstance(executed, bool):
            raise ValueError("executed must be a boolean")

        def acknowledge(memory: Row, active: Row | None, token: str, revision: int) -> tuple[Row, str, str]:
            if not active or active["phase"] != "claimed" or active["command"]["command_id"] != command_id:
                raise ExpectationConflict("no outstanding command with this id")
            step = {**active["command"], "receipt_event_id": event_id, "executed": executed}
            if executed:
                _break_promises(memory, active, event_id, revision)
                return {**active, "command": step, "phase": "observing"}, "executed", "awaiting_observation"
            return {**active, "command": step, "phase": "paused", "first_step": None}, "failed", "step_declined"

        return await self._change(scope_id, event_id, None, _digest("receipt", command_id, executed), acknowledge)
