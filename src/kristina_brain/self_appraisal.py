"""Private, as-of appraisal of a past activity. No text, approval scores, or transport."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from math import fsum
from typing import get_args

from .affect_contour import Frame, Step, replay
from .affect_shadow import Episode, _key, _utc
from .emotions import FAST_STATE_KEYS
from .farewell_choice import Aim, Experience
from .profile import PersonaProfile

# Experimental convention. A change inside the band is neither assent nor rejection.
DEADBAND = 0.01
COSTS = frozenset({"anxiety", "loneliness", "irritation"})


@dataclass(frozen=True, slots=True)
class Action:
    """An earlier action identified by the host, not a candidate or a delivery."""

    event: Episode
    observer: str
    recipient: str
    synthetic: bool
    aim: str

    def __post_init__(self) -> None:
        _key(self.observer)
        _key(self.recipient)
        _key(self.aim)
        if self.observer == self.recipient or type(self.synthetic) is not bool:
            raise ValueError("invalid activity binding")


@dataclass(frozen=True, slots=True)
class Activity(Action):
    """The restricted set of actions accepted by the farewell choice adapter."""

    aim: Aim

    def __post_init__(self) -> None:
        Action.__post_init__(self)
        if self.aim not in get_args(Aim):
            raise ValueError("unknown farewell aim")


@dataclass(frozen=True, slots=True)
class Observation:
    """A raw episode and the first time it was available to the observer."""

    activity: Action
    event: Episode
    known_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if self.known_at < self.event.at:
            raise ValueError("reaction known before it occurred")


@dataclass(frozen=True, slots=True)
class Fulfilment:
    """A verified real-world outcome, independent of how the activity felt."""

    activity: Activity
    known_at: datetime
    kept: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if (self.activity.aim not in ("plan_route", "write_first") or type(self.kept) is not bool
                or self.known_at < self.activity.event.at):
            raise ValueError("invalid promise outcome")


@dataclass(frozen=True, slots=True)
class Appraisal:
    """One immutable historical cut, with at most one vote for the whole activity."""

    contributions: tuple[tuple[str, float], ...]
    value: float | None
    would_repeat: bool | None
    experience: Experience | None


def _linked(activity: Action, event: Episode) -> bool:
    origin = activity.event
    if event.scope != origin.scope or event.at < origin.at:
        raise ValueError("unrelated or premature affect event")
    if event.event_id == origin.event_id and event != origin:
        raise ValueError("inconsistent version of the original event")
    # Filter mixed causes before replay so they cannot shift a later starting state.
    own = [part for part in event.parts if part.experiencer == activity.observer
           and part.confidence > 0 and part.intensity is not None and part.intensity > 0]
    return bool(own) and all(
        (p.cause == origin.event_id or (event == origin and p.cause is None))
        and p.focus in (None, activity.recipient, activity.observer)
        for p in own
    )


def _effect(frame: Frame) -> float | None:
    if not any(trace.weight > 0 for trace in frame.traces):
        return None
    return fsum((frame.after[k] - frame.before[k]) * (-1 if k in COSTS else 1)
                for k in FAST_STATE_KEYS) / len(FAST_STATE_KEYS)


@dataclass(frozen=True, slots=True)
class Valence:
    contributions: tuple[tuple[str, float], ...]
    score: float | None
    available: datetime


def valence_at(activity: Action, observations: Iterable[Observation], *, at: datetime,
               initial: Mapping[str, float], baseline: Mapping[str, float], profile: PersonaProfile) -> Valence:
    """Signed affect only. The same replay is available beyond the farewell vocabulary."""
    at = _utc(at)
    if activity.event.at >= at:
        raise ValueError("need a past activity")
    seen: dict[str, Observation] = {}
    effects: dict[str, float] = {}
    available = activity.event.at
    for row in observations:
        if row.known_at >= at:
            continue
        if row.activity != activity:
            raise ValueError("observation belongs to another activity")
        key = row.event.event_id
        if key in seen:
            if seen[key] != row:
                raise ValueError("conflicting observations for one event")
            continue
        seen[key] = row
    # Exclude unavailable episodes before replay: even an earlier hidden event
    # could change saturation and thus the measured delta of a visible event.
    steps = (Step(row.event, 0) for row in seen.values() if _linked(activity, row.event))
    frames = replay(steps, scope=activity.event.scope,
                    observer=activity.observer, recipient=activity.recipient, start=activity.event.at,
                    initial=initial, baseline=baseline, profile=profile)
    for frame in frames:
        key = frame.step.episode.event_id
        effect = _effect(frame)
        if effect is not None:
            effects[key] = effect
            available = max(available, seen[key].known_at)

    contributions = tuple(sorted(effects.items()))
    value = fsum(v for _, v in contributions) / len(effects) if effects else None
    return Valence(contributions, value, available)


def appraise(activity: Activity, observations: Iterable[Observation], *, at: datetime,
             initial: Mapping[str, float], baseline: Mapping[str, float], profile: PersonaProfile,
             outcome: Fulfilment | None = None) -> Appraisal:
    """Stage 3 control only. Stage 4 uses personal_value.reflect for a separate repeat decision."""
    at = _utc(at)
    cut = valence_at(activity, observations, at=at, initial=initial, baseline=baseline, profile=profile)
    value, available = cut.score, cut.available
    repeat = None if value is None or abs(value) <= DEADBAND + 1e-12 else value > 0
    kept = None
    if outcome is not None and outcome.known_at < at:
        if outcome.activity != activity:
            raise ValueError("outcome belongs to another activity")
        kept = outcome.kept
        available = max(available, outcome.known_at)
    result = None
    if repeat is not None or kept is not None:
        result = Experience(activity.event, activity.observer, activity.recipient, activity.synthetic,
                            available, activity.aim, repeat, kept)
    return Appraisal(cut.contributions, value, repeat, result)
