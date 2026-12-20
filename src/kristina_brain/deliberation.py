"""Read-only pre-decision comparison. No scheduling, execution or reinforcement."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from .choice_ru import PRINCIPLE, Effect, effect
from .convictions import Conviction, Ground, _claim, discover_convictions
from .expectations import _validate_ids
from .reading_change import _key

if TYPE_CHECKING:
    from .engine import BrainEngine

Outcome = Literal["keep", "switch", "defer", "abstain"]
Status = Literal["ok", "disabled", "stale", "incomplete", "no_basis"]


@dataclass(frozen=True, slots=True)
class ChoicePreview:
    """Index zero is the host's original proposal. Indices are never instructions to act."""

    scope_id: str
    observer_id: str
    scene_id: str
    fingerprint: str
    revision: int
    status: Status
    outcome: Outcome = "abstain"
    recommended: int | None = None
    effects: tuple[Effect, ...] = ()
    grounds: tuple[Ground, ...] = ()

    async def is_current(
        self, brain: BrainEngine, scope_id: str, *, observer_id: str, scene_id: str, actions: tuple[str, ...],
    ) -> bool:
        """Require the same host decision, ordered options and live evidence at consumption."""
        if self.status != "ok" or (self.scope_id, self.observer_id, self.scene_id) != (scope_id, observer_id, scene_id):
            return False
        if self.fingerprint != _fingerprint(scope_id, actions):
            return False
        return self == await preview_choice(
            brain, scope_id, observer_id=observer_id, scene_id=scene_id, actions=actions,
        )


def _fingerprint(scope_id: str, actions: tuple[str, ...]) -> str:
    if not isinstance(actions, tuple) or not 1 <= len(actions) <= 16:
        raise ValueError("provide a ranked tuple of 1 to 16 actions")
    if any(not isinstance(s, str) or not s.strip() or len(s) > 256 for s in actions):
        raise ValueError("actions must be nonempty strings of at most 256 characters")
    return _key(scope_id, json.dumps(actions))


def _grounds(item: Conviction) -> tuple[Ground, ...]:
    if item.state not in ("supported", "revised") or item.current is None:
        return ()
    # An admission of having acted against a value is not a vote to reverse it.
    votes = [g for g in item.history if g.side != "conflict"]
    if len(votes) < 2 or votes[-1].statement != item.current:
        return ()
    pair = votes[-2:]
    # The negated proposition supplies no positive reason to take away a choice.
    if any(g.side != "affirm" or g.experience is None for g in pair):
        return ()
    return tuple(pair)


def _compare(effects: tuple[Effect, ...]) -> tuple[Outcome, int | None]:
    if effects[0] == "aligned":
        return "keep", 0
    if effects[0] == "unknown":
        return "abstain", None
    if "aligned" not in effects:
        return "defer", None
    return "switch", effects.index("aligned")


async def preview_choice(
    brain: BrainEngine, scope_id: str, *, observer_id: str, scene_id: str, actions: tuple[str, ...],
) -> ChoicePreview:
    """Compare alternatives for the same person and decision, in host preference order."""
    _validate_ids(scene_id=scene_id)
    if not isinstance(scope_id, str) or not scope_id.strip():
        raise ValueError("scope_id must be non-empty")
    fingerprint = _fingerprint(scope_id, actions)
    report = await discover_convictions(brain, scope_id, observer_id=observer_id)
    identity = (scope_id, observer_id, scene_id, fingerprint, report.revision)
    if report.status != "ok":
        return ChoicePreview(*identity, report.status)
    key = _claim(scope_id, PRINCIPLE)
    item = next((v for v in report.items if key and v.topic == key[0]), None)
    grounds = _grounds(item) if item else ()
    result = ChoicePreview(*identity, "no_basis")
    if grounds:
        effects = tuple(effect(a) for a in actions)
        outcome, recommended = _compare(effects)
        result = ChoicePreview(*identity, "ok", outcome, recommended, effects, grounds)
    if not await report.is_current(brain, scope_id):
        return ChoicePreview(*identity, "stale")
    return result
