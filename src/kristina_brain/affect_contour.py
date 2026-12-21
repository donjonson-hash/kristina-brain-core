"""Offline event-to-decision contour. No store, provider, scheduler or transport."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Any

from .affect_shadow import Episode, Trace, _key, _unit, _utc, project
from .autonomy import AutonomousDecision, DecisionEngine, DesireEngine
from .disclosure import Gate, Window, diagnose, group_windows
from .emotions import FAST_STATE_KEYS
from .modes import OrganismProjection
from .profile import PersonaProfile
from .relationship_choice import Choice


@dataclass(frozen=True, slots=True)
class Step:
    """One stimulus or an empty clock observation. A choice is evidence, never a policy input."""

    episode: Episode
    hours_since_contact: float
    modes: OrganismProjection | None = None
    choice: Choice | None = None

    def __post_init__(self) -> None:
        h = self.hours_since_contact
        if type(h) not in (float, int) or not math.isfinite(h) or h < 0:
            raise ValueError("invalid contact interval")
        if self.modes is not None:
            for bias in (self.modes.talk_bias, self.modes.ask_bias, self.modes.share_bias, self.modes.be_alone_bias):
                if type(bias) not in (float, int) or not math.isfinite(bias):
                    raise ValueError("invalid mode bias")
        if self.choice is not None and (self.choice.scope, self.choice.event_id) != (
            self.episode.scope, self.episode.event_id
        ):
            raise ValueError("choice and stimulus disagree")


@dataclass(frozen=True, slots=True)
class Impulse:
    desires: Mapping[str, float]
    initiative: AutonomousDecision
    gate: Gate


@dataclass(frozen=True, slots=True)
class Observed:
    """Measured on the original tick. A prior gate may have skipped desire comparison."""

    state: Mapping[str, float]
    desires: Mapping[str, float] | None
    gate: Gate
    silence_reason: str
    path: str


@dataclass(frozen=True, slots=True)
class Binding:
    """Keep the original relationship even on ticks without an observed Choice."""

    observer: str
    recipient: str
    threshold: float


@dataclass(frozen=True, slots=True)
class Frame:
    step: Step
    before: Mapping[str, float]
    after: Mapping[str, float]
    traces: tuple[Trace, ...]
    directed: tuple[Trace, ...]
    without_stimulus: Impulse
    with_stimulus: Impulse
    topics: tuple[Window, ...]
    binding: Binding | None = None

    def expression_inputs(self, *, allow_expression: bool = False, speaking: bool) -> dict[str, Any] | None:
        """Only for the local, trusted expression mapper. Never serialize a Frame to a body."""
        if allow_expression is not True or speaking is not False or not self.traces or self.before == self.after:
            return None
        return dict(before=dict(self.before), after=dict(self.after), applied=True, disclose=True, speaking=False)

    def observe(self, heartbeat: Mapping[str, Any]) -> Observed:
        """Attach a real, already computed same-tick trace without another heartbeat."""
        trace = heartbeat.get("silence_trace")
        event = self.step.episode
        if (heartbeat.get("scope_id") != event.scope or not isinstance(trace, Mapping)
                or trace.get("event_id") != event.event_id or not isinstance(trace.get("at"), str)
                or _utc(datetime.fromisoformat(trace["at"])) != event.at):
            raise ValueError("unrelated or missing heartbeat")
        path = trace.get("path")
        reason = heartbeat.get("silence_reason")
        if path not in ("effective", "clean", "prior_gate") or not isinstance(reason, str):
            raise ValueError("missing gate evidence")
        state = _vector(trace.get("state"), FAST_STATE_KEYS)
        values = trace.get("desires")
        if path == "prior_gate":
            if values is not None:
                raise ValueError("prior gate must not supply desires")
            desires = None
        else:
            desires = _vector(values, ("talk", "ask", "share", "be_alone"))
        return Observed(state, desires, diagnose(desires, reason), reason, path)


def _vector(values: object, keys: tuple[str, ...]) -> Mapping[str, float]:
    if not isinstance(values, Mapping) or set(values) != set(keys):
        raise ValueError("missing or unexpected axis")
    for key in keys:
        _unit(values[key])
    return MappingProxyType(dict(values))


def replay(steps: Iterable[Step], *, scope: str, observer: str, recipient: str,
           start: datetime, initial: Mapping[str, float], baseline: Mapping[str, float],
           profile: PersonaProfile) -> tuple[Frame, ...]:
    """Replay a single relationship. Compare the same elapsed interval with and without each impulse."""
    for key in (scope, observer, recipient):
        _key(key)
    if observer == recipient:
        raise ValueError("observer and recipient must differ")
    last = _utc(start)
    unique: dict[str, Step] = {}
    for step in steps:
        event = step.episode
        if event.scope != scope or event.at < last or (step.choice and step.choice.recipient != recipient):
            raise ValueError("unrelated relationship or event")
        if unique.setdefault(event.event_id, step) != step:
            raise ValueError("conflicting versions of an event")

    desire = DesireEngine()
    decision = DecisionEngine(threshold=profile.proactive_threshold)

    def impulse(state: Mapping[str, float], step: Step) -> Impulse:
        ctx: dict[str, Any] = {"hours_since_contact": step.hours_since_contact}
        if profile.enable_slow_modes_in_decisions and step.modes is not None:
            ctx["organism_projection"] = step.modes
        scores = desire.calculate(state, ctx)
        # Clean policy probe. It never consumes an outreach slot or authorizes speech.
        result = decision.decide(scores, now=step.episode.at)
        reason = "wants_space" if result.reason == "wants_space" else ""
        return Impulse(MappingProxyType(scores), result, diagnose(scores, reason))

    binding = Binding(observer, recipient, profile.proactive_threshold)
    frames = []
    state = _vector(initial, FAST_STATE_KEYS)
    base = _vector(baseline, FAST_STATE_KEYS)
    for step in sorted(unique.values(), key=lambda s: (s.episode.at, s.episode.event_id)):
        event = step.episode
        before = project((), scope=scope, observer=observer, start=last, end=event.at,
                         initial=state, baseline=base).state
        result = project((event,), scope=scope, observer=observer, start=event.at, end=event.at,
                         initial=before, baseline=base)
        state = MappingProxyType(result.state)
        directed = tuple(t for t in result.traces if t.part.focus == recipient)
        choice = step.choice
        topics = group_windows((choice.private, choice.public)) if choice else ()
        frames.append(Frame(step, MappingProxyType(before), state, result.traces, directed,
                            impulse(before, step), impulse(state, step), topics, binding))
        last = event.at
    return tuple(frames)
