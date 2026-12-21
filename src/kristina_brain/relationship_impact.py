"""Compare explicit readings. An impact is a vector, never an action or a fitted penalty."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .relationship_history import Ratings, Sample


@dataclass(frozen=True, slots=True)
class Reading:
    burden: int | None
    ratings: Ratings

    def __post_init__(self) -> None:
        if self.burden is not None and (type(self.burden) is not int or not 0 <= self.burden <= 10):
            raise ValueError("expected a burden score from 0 to 10")
        if not isinstance(self.ratings, Ratings):
            raise ValueError("expected separate relationship ratings")


def _sub(a: int | None, b: int | None) -> int | None:
    return None if a is None or b is None else a - b


@dataclass(frozen=True, slots=True)
class Impact:
    burden_rise: int | None
    trust_loss: int | None
    bond_loss: int | None
    readiness_loss: int | None

    def relative_to(self, reference: Impact) -> Impact:
        """Signed differences. A positive value means a larger rise or loss."""
        return Impact(_sub(self.burden_rise, reference.burden_rise),
                      _sub(self.trust_loss, reference.trust_loss),
                      _sub(self.bond_loss, reference.bond_loss),
                      _sub(self.readiness_loss, reference.readiness_loss))


def contrast(before: Reading, after: Reading) -> Impact:
    """Scenario contrast. No assertion that the readings form a timeline."""
    a, b = before.ratings, after.ratings
    return Impact(_sub(after.burden, before.burden), _sub(a.trust, b.trust),
                  _sub(a.bond, b.bond), _sub(a.readiness, b.readiness))


def observed_change(before: Sample, after: Sample, *, burden_before: int | None, burden_after: int | None) -> Impact:
    """For dated observations of the same relationship only. Never infer burden from a decision."""
    a, b = before.episode, after.episode
    if (a.scope, before.recipient) != (b.scope, after.recipient) or a.event_id == b.event_id or a.at >= b.at:
        raise ValueError("expected distinct ordered events in the same relationship")
    return contrast(Reading(burden_before, before.ratings), Reading(burden_after, after.ratings))


def direction(forward: int | None, reverse: int | None) -> Literal["larger", "smaller", "equal", "mixed", "unknown"]:
    if forward is None or reverse is None:
        return "unknown"
    if forward == reverse == 0:
        return "equal"
    if min(forward, reverse) > 0:
        return "larger"
    if max(forward, reverse) < 0:
        return "smaller"
    return "mixed"
