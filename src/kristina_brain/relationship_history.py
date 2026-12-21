"""Offline tracks for one relationship. No automatic forgiveness or action threshold."""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from .affect_shadow import Episode
from .disclosure import group_windows
from .relationship_choice import Choice

Decision = Literal["share", "withhold", "defer"]
Axis = Literal["trust", "bond", "readiness"]


@dataclass(frozen=True, slots=True)
class Ratings:
    """Three separately elicited scores from 0 to 10. None means unobserved."""

    trust: int | None = None
    bond: int | None = None
    readiness: int | None = None

    def __post_init__(self) -> None:
        for x in (self.trust, self.bond, self.readiness):
            if x is not None and (type(x) is not int or not 0 <= x <= 10):
                raise ValueError("expected integer scores in [0, 10]")


@dataclass(frozen=True, slots=True)
class Sample:
    episode: Episode
    recipient: str
    ratings: Ratings
    decision: Decision | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.episode, Episode) or not isinstance(self.ratings, Ratings):
            raise ValueError("expected an episode with separate ratings")
        if type(self.recipient) is not str or not self.recipient or self.recipient.strip() != self.recipient:
            raise ValueError("expected a recipient")
        if self.decision not in (None, "share", "withhold", "defer"):
            raise ValueError("unknown decision")

    @classmethod
    def from_choice(cls, episode: Episode, choice: Choice, ratings: Ratings) -> Sample:
        """Join on the event. Silence, delivery and absent evidence never imply deferral."""
        if (choice.scope, choice.event_id) != (episode.scope, episode.event_id):
            raise ValueError("unrelated episode")
        window, = group_windows((choice.private,))
        valid = not window.errors and window.status in ("shared", "withheld")
        if choice.contact is False and window.status == "shared":
            valid = False
        return cls(episode, choice.recipient, ratings, choice.private.choice if valid else None)


@dataclass(frozen=True, slots=True)
class Estimate:
    value: float | None
    weight: float
    observations: int


@dataclass(frozen=True, slots=True)
class History:
    trust: Estimate
    bond: Estimate
    readiness: Estimate
    events: int


def project(
    samples: Iterable[Sample], *, at: datetime, trust_days: float, bond_days: float, readiness_days: float
) -> History:
    """Separate half-lives discount evidence, not scores. No default fitted parameters."""
    if not isinstance(at, datetime) or at.utcoffset() is None:
        raise ValueError("need an aware evaluation time")
    at = at.astimezone(UTC)
    seen: dict[str, Sample] = {}
    relation = None
    for sample in samples:
        if not isinstance(sample, Sample):
            raise ValueError("expected samples")
        event = sample.episode
        if relation is None:
            relation = event.scope, sample.recipient
        if relation != (event.scope, sample.recipient) or event.at > at:
            raise ValueError("mixed relationships or future observation")
        if seen.setdefault(event.event_id, sample) != sample:
            raise ValueError("two versions of one event")

    def estimate(axis: Axis, half: float) -> Estimate:
        if type(half) not in (float, int) or not math.isfinite(half) or half <= 0:
            raise ValueError("need positive finite half-lives in days")
        values: list[tuple[datetime, int]] = []
        for sample in seen.values():
            score = getattr(sample.ratings, axis)
            if score is not None:
                values.append((sample.episode.at, score))
        if not values:
            return Estimate(None, 0.0, 0)
        # A long wait can round the absolute weight to zero. Preserve the relative
        # weights around the latest available measurement of this particular axis.
        latest = max(t for t, _ in values)
        relative = [(2.0 ** (-((latest - t).total_seconds() / 86400) / half), v) for t, v in values]
        total = math.fsum(w for w, _ in relative)
        mean = math.fsum(w * v for w, v in relative) / total
        weight = total * 2.0 ** (-((at - latest).total_seconds() / 86400) / half)
        return Estimate(mean, weight, len(values))

    return History(estimate("trust", trust_days), estimate("bond", bond_days),
                   estimate("readiness", readiness_days), len(seen))
