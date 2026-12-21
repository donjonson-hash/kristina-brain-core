"""Offline, recipient-specific sensitivity analysis on an existing affect frame.

Only earlier independent ratings are inputs. No choice, delivery, heartbeat or
private text is inferred or emitted. All policy coefficients are explicit.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Literal

from .affect_contour import Frame
from .affect_shadow import _key, _unit, _utc
from .autonomy import DecisionEngine
from .relationship_history import Estimate, History, Sample, project


@dataclass(frozen=True, slots=True)
class Record:
    """One rating event. Trust and bond are relational, readiness is topic-specific."""

    observer: str
    sample: Sample
    recorded_at: datetime
    topic: str | None = None

    def __post_init__(self) -> None:
        _key(self.observer)
        if not isinstance(self.sample, Sample) or self.observer == self.sample.recipient:
            raise ValueError("need a separate observer and recipient")
        if self.topic is not None:
            _key(self.topic)
        if self.sample.ratings.readiness is not None and self.topic is None:
            raise ValueError("readiness needs a topic")
        object.__setattr__(self, "recorded_at", _utc(self.recorded_at))
        if self.recorded_at < self.sample.episode.at:
            raise ValueError("a rating cannot arrive before its event")


@dataclass(frozen=True, slots=True)
class Model:
    """Half-lives in days. Reserve is the weight of hypothetical missing evidence."""

    trust_days: float
    bond_days: float
    readiness_days: float
    bond_gain: float
    reserve: float

    def __post_init__(self) -> None:
        _unit(self.bond_gain)
        for value in (self.trust_days, self.bond_days, self.readiness_days, self.reserve):
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError("expected positive finite half-lives and reserve")


@dataclass(frozen=True, slots=True)
class Band:
    """Sensitivity to missing evidence, not a statistical confidence interval."""

    low: float
    value: float
    high: float


@dataclass(frozen=True, slots=True)
class Response:
    history: History
    contact: Literal["global_pause", "weak_impulse", "recipient_pause", "uncertain", "initiate"]
    outreach: Band | None = None
    private: Band | None = None


def _band(estimate: Estimate, reserve: float) -> Band | None:
    if estimate.value is None or estimate.weight <= 0:
        return None
    mean = min(1.0, max(0.0, estimate.value / 10))
    known = estimate.weight / (estimate.weight + reserve)
    return Band(known * mean, mean, 1 - known * (1 - mean))


def _past(frame: Frame, records: Iterable[Record], model: Model, topic: str | None) -> History:
    event, binding = frame.step.episode, frame.binding
    if binding is None:
        raise ValueError("need a frame bound by replay")
    seen: dict[str, Record] = {}
    samples: list[Sample] = []
    for row in records:
        sample = row.sample
        source = sample.episode
        if (source.scope, row.observer, sample.recipient) != (event.scope, binding.observer, binding.recipient):
            raise ValueError("mixed relationships")
        # Exclude late annotations as well as same-time events before checking conflicts.
        if row.recorded_at >= event.at:
            continue
        if source.event_id == event.event_id:
            raise ValueError("current event ID reused in prior history")
        if source.event_id in seen:
            if seen[source.event_id] != row:
                raise ValueError("conflicting rating event")
            continue
        seen[source.event_id] = row
        ratings = sample.ratings if row.topic == topic else replace(sample.ratings, readiness=None)
        samples.append(replace(sample, ratings=ratings, decision=None))
    return project(samples, at=event.at, trust_days=model.trust_days, bond_days=model.bond_days,
                   readiness_days=model.readiness_days)


def evaluate(frame: Frame, records: Iterable[Record], *, model: Model,
             topic: str | None = None, available: bool | None = None) -> Response:
    """Compare unsolicited contact with the baseline. No effect on replies or expression.

    Availability is a pre-decision opportunity supplied by the host. It must not
    be reverse-engineered from the subsequent choice stored on the frame.
    """
    if topic is not None:
        _key(topic)
    if available is not None and (type(available) is not bool or topic is None):
        raise ValueError("expected an explicit topic and boolean availability")
    binding = frame.binding
    if binding is None:
        raise ValueError("missing relationship binding")
    history = _past(frame, records, model, topic)
    probe = frame.with_stimulus
    if probe.initiative.reason == "wants_space":
        return Response(history, "global_pause")
    if probe.initiative.action != "message":
        return Response(history, "weak_impulse")

    bond = _band(history.bond, model.reserve)
    if model.bond_gain == 0:
        bond = Band(1, 1, 1)
    if bond is None:
        return Response(history, "uncertain")

    # Apply a common bounded factor, preserving the ordering of outreach options.
    names = ("talk", "ask", "share")
    scores = probe.desires
    strength = max(scores[k] for k in names)
    policy = DecisionEngine(threshold=binding.threshold)

    def check(b: float) -> tuple[float, bool]:
        factor = 1 - model.bond_gain * (1 - b)
        adjusted = {k: scores[k] * factor for k in names}
        adjusted["be_alone"] = scores["be_alone"]
        decision = policy.decide(adjusted, now=frame.step.episode.at)
        return strength * factor, decision.action == "message"

    low, passes_low = check(bond.low)
    value, _ = check(bond.value)
    high, passes_high = check(bond.high)
    outreach = Band(low, value, high)
    if not passes_high:
        return Response(history, "recipient_pause", outreach)
    if not passes_low:
        return Response(history, "uncertain", outreach)

    trust = _band(history.trust, model.reserve)
    readiness = _band(history.readiness, model.reserve)
    private = None
    if available is True and trust is not None and readiness is not None:
        share = scores["share"]
        private = Band(share * trust.low * readiness.low, share * trust.value * readiness.value,
                       share * trust.high * readiness.high)
    return Response(history, "initiate", outreach, private)
