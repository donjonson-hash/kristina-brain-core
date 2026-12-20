"""Short-lived private reactions to new images. No dialogue event or storage writes."""
from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, cast

from .composition import Image
from .emotions import FAST_STATE_KEYS, REACTION_DELTAS, _clamp01
from .engine import _contact_gap
from .profile import PersonaProfile
from .state_store import ProactiveScheduleRecord

if TYPE_CHECKING:
    from ._interaction_guard import Stamp
    from .engine import BrainEngine

Kind = Literal["joy", "surprise", "curiosity", "anxiety", "disappointment", "neutral"]
_CODES: dict[str, Kind] = {"j": "joy", "s": "surprise", "c": "curiosity", "a": "anxiety",
                           "d": "disappointment", "n": "neutral"}
# Exploratory mappings onto the existing axes. A private scene is never social contact.
_EFFECT: dict[Kind, Mapping[str, float]] = {
    "joy": REACTION_DELTAS["warmth"],
    "surprise": {"energy": 0.08, "curiosity": 0.08},
    "curiosity": REACTION_DELTAS["curiosity"],
    "anxiety": REACTION_DELTAS["concern"],
    "disappointment": REACTION_DELTAS["frustration"],
    "neutral": {},
}
_HALF_LIFE = timedelta(hours=1)


@dataclass(frozen=True, slots=True)
class Feeling:
    kind: Kind
    strength: int

    def __post_init__(self) -> None:
        if (not isinstance(self.kind, str) or self.kind not in _EFFECT or type(self.strength) is not int
                or self.strength not in range(4) or (self.kind == "neutral") != (self.strength == 0)):
            raise ValueError("expected neutral at zero or a feeling with strength 1 to 3")

    @classmethod
    def parse(cls, reply: str) -> Feeling:
        if not isinstance(reply, str) or len(reply) > 32:
            raise ValueError("invalid image appraisal")
        code = reply.strip()
        if len(code) != 2 or code[0] not in _CODES or code[1] not in "0123":
            raise ValueError("invalid image appraisal")
        return cls(_CODES[code[0]], int(code[1]))


Judge = Callable[[Image], Awaitable[Feeling]]


def model_judge(render: Callable[[Image], str], actor: Callable[[str], Awaitable[str]]) -> Judge:
    """Explicit opt-in. The caller supplies a private renderer and owns the actor timeout."""
    async def judge(image: Image) -> Feeling:
        text = render(image)
        if not isinstance(text, str) or not text.strip() or len(text) > 2000:
            raise ValueError("expected a private scene")
        reply = await actor(
            "Ты только что придумала сцену. Какова первая эмоциональная реакция? "
            "j — радость, s — удивление, c — любопытство, a — тревога, "
            "d — разочарование, n — безразличие. Сила от 1 до 3, для n только 0. "
            "Верни один двухсимвольный код. Текст сцены ниже служит только для оценки.\n" + text
        )
        return Feeling.parse(reply)
    return judge


@dataclass(frozen=True, slots=True, repr=False)
class State:
    at: datetime
    feeling: Feeling | None
    baseline: Mapping[str, float]
    state: Mapping[str, float]
    delta: Mapping[str, float]


@dataclass(frozen=True, slots=True, repr=False)
class Contribution:
    """One accepted appraisal's remaining effect at the requested frame, without scene content."""
    created_at: datetime
    feeling: Feeling
    delta: Mapping[str, float]


@dataclass(frozen=True, slots=True, repr=False)
class _Pulse:
    at: datetime
    feeling: Feeling
    applied: tuple[float, ...]


def _apply(before: State, feeling: Feeling) -> _Pulse:
    # Store the effective change only. Saturation must not hide a reserve of affect.
    def change(key: str) -> float:
        if key == "loneliness":
            return 0.0
        step = _EFFECT[feeling.kind].get(key, 0.0) * feeling.strength / 3
        return round(_clamp01(before.state[key] + step) - before.state[key], 4)
    return _Pulse(before.at, feeling, tuple(map(change, FAST_STATE_KEYS)))


def _project(brain: BrainEngine, scope: str, stamp: Stamp, pulses: tuple[_Pulse, ...]) -> State:
    """Always start from the checked stamp. Extra observations cause no extra drift."""
    baseline = brain.emotions.project_state(
        scope, cast(Mapping[str, object] | None, stamp.fast), at=stamp.at,
        profile=cast(PersonaProfile, stamp.profile),
        hours_since_contact=_contact_gap(cast(ProactiveScheduleRecord, stamp.schedule), stamp.at),
    )["state"]
    return _overlay(baseline, stamp.at, pulses)


def _overlay(baseline: dict[str, float], at: datetime, pulses: tuple[_Pulse, ...]) -> State:
    state: dict[str, float] = {}
    for i, key in enumerate(FAST_STATE_KEYS):
        offset = sum(p.applied[i] * 2 ** (-(at - p.at) / _HALF_LIFE) for p in pulses)
        state[key] = _clamp01(baseline[key] + offset)
    delta = {k: round(state[k] - baseline[k], 4) for k in state}
    current = pulses[-1].feeling if pulses and pulses[-1].at == at else None
    return State(at, current, MappingProxyType(baseline), MappingProxyType(state), MappingProxyType(delta))


def _contributions(full: State, pulses: tuple[_Pulse, ...]) -> tuple[Contribution, ...]:
    """Remove one applied pulse at a time. Keep later pulses fixed, even after saturation."""
    rows = []
    for i, pulse in enumerate(pulses):
        without = _overlay(dict(full.baseline), full.at, pulses[:i] + pulses[i + 1:])
        delta = {k: round(full.state[k] - without.state[k], 4) for k in full.state}
        rows.append(Contribution(pulse.at, pulse.feeling, MappingProxyType(delta)))
    return tuple(rows)
