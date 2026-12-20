"""An experimental one-step dependency on the preceding image's own affect."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .composition import Key
from .image_affect import State

# Exploratory thresholds, not learned preferences. One original plus at most
# two derived images, even with a stream of maximally positive appraisals.
MAX_IMAGES = 3
Reason = Literal["continue", "weak", "limit", "material", "budget"]


@dataclass(frozen=True, slots=True)
class Feedback:
    parent: Key = field(repr=False)
    change: Literal["activity", "detail"]
    score: float
    cost: float
    reason: Reason


def _feedback(parent: Key, previous: State, current: State, count: int) -> Feedback:
    """Compare two projections at the same time, omitting only the last pulse."""
    joy = current.state["happiness"] - previous.state["happiness"]
    interest = current.state["curiosity"] - previous.state["curiosity"]
    worry = current.state["anxiety"] - previous.state["anxiety"]
    score = max(0.0, max(joy, interest) - max(0.0, worry))
    cost = 0.075 + 0.04 * (count - 1)
    reason: Reason = "limit" if count >= MAX_IMAGES else "weak" if score < cost else "continue"
    return Feedback(parent, "activity" if interest > joy else "detail", round(score, 4), cost, reason)
