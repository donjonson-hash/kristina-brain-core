"""Private, offline affect circuit v2. No calls, durable writes, permissions or disclosure."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from dataclasses import field as data_field
from datetime import datetime
from types import MappingProxyType

from .affect_contour import Binding, Step
from .affect_palette import PALETTE, resolve
from .affect_shadow import RETENTION, _key, _unit, _utc
from .ambivalence import Report, Snapshot, _snapshots
from .autonomy import AutonomousDecision, DecisionEngine, DesireEngine
from .emotions import FAST_STATE_KEYS
from .memory_neurons import attend
from .modes import DEFAULT_MODE_DEFINITIONS, ModeState, OrganismProjection
from .neuro import NeuromodulatorField
from .scene import Row

VERSION = "affect-v2.1"
Vector = Mapping[str, float]
SLOW = DEFAULT_MODE_DEFINITIONS
AXES = (*FAST_STATE_KEYS, *SLOW)
# Leave >=20% of the distance to the boundary after six 0.8 impulses from rest.
RATE_LIMIT = -math.log(0.20) / (6 * 0.8)
# Time constants in hours. Separate evidence of danger from concern for someone.
HALF_LIFE = MappingProxyType(dict(defense=0.5, care=1.0, uncertainty=0.5, affiliation=1.0, exploration=0.5, risk=0.5))


@dataclass(frozen=True, slots=True)
class Risk:
    """An independent observation. Missing evidence is not a zero rating."""

    basis: str
    level: float

    def __post_init__(self) -> None:
        _key(self.basis)
        _unit(self.level)


@dataclass(frozen=True, slots=True)
class Stimulus:
    step: Step
    observer: str
    recipient: str
    risk: Risk | None = None
    report: Report | None = data_field(default=None, repr=False)

    def __post_init__(self) -> None:
        _key(self.observer)
        _key(self.recipient)
        if self.observer == self.recipient or (self.risk is not None and type(self.risk) is not Risk):
            raise ValueError("invalid relationship or risk evidence")
        if self.report is not None and (
            type(self.report) is not Report or self.report.episode != self.step.episode
            or (self.report.topic.observer, self.report.topic.recipient) != (self.observer, self.recipient)
        ):
            raise ValueError("private report belongs to another event or relationship")
        if self.step.choice and self.step.choice.recipient != self.recipient:
            raise ValueError("choice belongs to another recipient")
        if self.step.modes is not None:
            raise ValueError("v2 computes its own slow state, do not double-count a projection")


@dataclass(frozen=True, slots=True)
class Packet:
    part: int
    source: str
    target: str
    mass: float
    gain: float

    @property
    def current(self) -> float:
        return self.mass * self.gain


@dataclass(frozen=True, slots=True)
class Axis:
    """Positive and negative are magnitudes. Traces are decayed input, never debt."""

    before: float
    positive: float
    negative: float
    after: float
    trace_up: float
    trace_down: float

    @property
    def applied(self) -> float:
        return self.after - self.before

    @property
    def residual(self) -> float:
        return self.positive - self.negative - self.applied


@dataclass(frozen=True, slots=True)
class Receptor:
    """One leaky integrate-and-fire cell per exact label, independent of the display."""

    charge: float = 0.0
    current: float = 0.0
    fired: bool = False

    def step(self, hours: float, mass: float) -> Receptor:
        # The shared event budget is one. Subtract one threshold, keep overshoot.
        total = self.charge * 2 ** (-hours / 0.5) + mass
        fired = mass > 0 and total >= 1.0
        return Receptor(total - float(fired), mass, fired)


@dataclass(frozen=True, slots=True)
class Cell:
    before: float
    incoming: float

    @property
    def potential(self) -> float:
        return self.before + self.incoming

    @property
    def output(self) -> float:
        return self.potential / (1.0 + self.potential)


@dataclass(frozen=True, slots=True)
class Probe:
    scores: Vector
    initiative: AutonomousDecision


@dataclass(frozen=True, slots=True)
class Frame:
    stimulus: Stimulus
    packets: tuple[Packet, ...]
    axes: Mapping[str, Axis]
    receptors: Mapping[str, Receptor]
    cells: Mapping[str, Cell]
    field: NeuromodulatorField
    recalled: tuple[str, ...]
    without_stimulus: Probe
    with_stimulus: Probe
    threshold: float = 0.62
    ambivalence: Snapshot | None = data_field(default=None, repr=False)


def _gains(name: str) -> dict[str, float]:
    profile = PALETTE[name]
    gains = {**profile.fast, **profile.slow}
    # Concern alone supplies no evidence of a crisis or of fault.
    if name == "concern":
        gains.pop("crisis_957")
        gains.pop("self_critique")
    return gains


_GAINS = {name: _gains(name) for name in PALETTE}
_PEAK = {
    (key, sign): max([0.0, *(sign * gains.get(key, 0.0) for gains in _GAINS.values())])
    for key in AXES
    for sign in (-1, 1)
}


def _route(name: str, directed: bool | None, focused: bool) -> str | None:
    """No inferred threat or new safety evidence from a family label."""
    if name == "neutral":
        return None
    if name in ("concern", "compassion"):
        return "care" if focused else "uncertainty"
    if PALETTE[name].family == "frustration":
        return "defense" if directed is True else "uncertainty"
    if PALETTE[name].family == "warmth":
        return "affiliation" if focused else None
    return "exploration" if PALETTE[name].family == "curiosity" else "uncertainty"


def _packets(item: Stimulus) -> tuple[tuple[Packet, ...], dict[str, float]]:
    parts = item.step.episode.parts
    selected = [
        (i, code, p.intensity * p.confidence)
        for i, p in enumerate(parts)
        if p.experiencer == item.observer
        and p.focus in (None, item.observer, item.recipient)
        and p.intensity
        and p.confidence
        and (code := resolve(p)) is not None
    ]
    scale = max(1.0, math.fsum(m for _, _, m in selected))
    packets = []
    currents: dict[str, list[float]] = {name: [] for name in PALETTE}
    for i, name, mass in selected:
        p = parts[i]
        weight = mass / scale
        currents[name].append(weight)
        for target, gain in _GAINS[name].items():
            packets.append(Packet(i, name, target, weight, gain))
        path = _route(name, p.aimed_at_self, p.focus == item.recipient)
        if path:
            packets.append(Packet(i, name, path, weight, 1.0))
    if item.risk is not None:
        packets.append(Packet(-1, "risk_evidence", "risk", item.risk.level, 1.0))
    return tuple(packets), {k: math.fsum(v) for k, v in currents.items()}


@dataclass(frozen=True, slots=True)
class Traces:
    """Two non-negative pathway strengths. Neither is consent or a risk signal."""

    positive: float = 0.0
    negative: float = 0.0

    def __post_init__(self) -> None:
        _unit(self.positive)
        _unit(self.negative)


def _modulate(item: Stimulus, packet: Packet, sensitivity: float | Traces) -> Packet:
    """A scalar reproduces the signed v1 control only. The two traces never subtract."""
    edge = packet.source, packet.target
    if edge == ("warmth", "anxiety"):
        drive = sensitivity.positive if isinstance(sensitivity, Traces) else sensitivity
    elif edge in (("wariness", "anxiety"), ("wariness", "withdrawal_147")):
        drive = sensitivity.negative if isinstance(sensitivity, Traces) else -sensitivity
    else:
        return packet
    if not drive or item.step.episode.parts[packet.part].focus != item.recipient:
        return packet
    gain = packet.gain * (1 + 0.25 * drive)
    peak = _PEAK[packet.target, 1 if gain > 0 else -1]
    return Packet(packet.part, packet.source, packet.target, packet.mass, math.copysign(min(abs(gain), peak), gain))


def _advance(key: str, baseline: float, old: Axis, hours: float, currents: list[float]) -> Axis:
    keep = 2 ** (-hours / SLOW[key].half_life_hours) if key in SLOW else RETENTION**hours
    # A zero-time tick must leave even a sub-ULP distance from the edge intact.
    x = old.after if not hours else baseline + (old.after - baseline) * keep
    up = math.fsum(i for i in currents if i > 0)
    down = math.fsum(-i for i in currents if i < 0)
    net = up - down
    y = x
    if net:
        sign = 1 if net > 0 else -1
        reference = 1 - baseline if net > 0 else baseline
        room = 1 - x if net > 0 else x
        scale = min(1 / reference, RATE_LIMIT / _PEAK[key, sign])
        change = min(reference, room) * -math.expm1(-abs(net) * scale)
        y = x + sign * change
    return Axis(x, up, down, y, old.trace_up * keep + up, old.trace_down * keep + down)


def _field(axes: Mapping[str, Axis], at: datetime) -> NeuromodulatorField:
    modes = {k: ModeState(k, spec.baseline, axes[k].after, 0, spec.half_life_hours, at) for k, spec in SLOW.items()}
    return NeuromodulatorField.from_brain_state({k: axes[k].after for k in FAST_STATE_KEYS}, modes)


class _Recall:
    """Private lookup of prior assessments only. No text, facts or recursive feedback."""

    def __init__(self) -> None:
        self.history: dict[str, deque[tuple[datetime, int, str]]] = {name: deque(maxlen=7) for name in PALETTE}

    def read(self, receptors: Mapping[str, Receptor], field: NeuromodulatorField, at: datetime) -> tuple[str, ...]:
        query = {name for name, cell in receptors.items() if cell.fired}
        if not query:
            return ()
        rows: dict[str, Row] = {}
        for name in sorted(query):
            for when, rank, ref in self.history[name]:
                if when < at:
                    row = rows.setdefault(
                        ref, dict(zone="episode", revision=rank, event_id=ref, episode_id=ref, cues=[], facts=[])
                    )
                    row["cues"].append(name)
        working, _ = attend(
            list(rows.values()),
            query=query,
            evidence=set(),
            episode_id=None,
            verdict=None,
            limit=7,
            now=at,
            automatic=True,
            chem=field,
        )
        return tuple(row["event_id"] for row in working)


def _probe(
    axes: Mapping[str, Axis], cells: Mapping[str, Cell], binding: Binding, step: Step,
    *, stimulated: bool, remembered_question: bool = False,
) -> Probe:
    # Same elapsed time and inherited charge on both paths.
    vec = {k: v.after if stimulated else v.before for k, v in axes.items()}
    response = {k: v.output if stimulated else v.before / (1 + v.before) for k, v in cells.items()}
    deviations = {k: vec[k] - spec.baseline for k, spec in SLOW.items()}
    # Bounded research biases. Care can promote a question without cancelling protection.
    brake = (
        0.18 * response["defense"]
        + 0.08 * response["uncertainty"]
        + 0.10 * max(0.0, deviations["withdrawal_147"])
        + 0.10 * max(0.0, deviations["social_overload"])
    )
    projection = OrganismProjection(
        talk_bias=0.10 * response["affiliation"] - brake,
        share_bias=0.08 * response["exploration"] - brake,
        ask_bias=0.10 * response["care"] + 0.06 * response["exploration"] - brake + (0.04 if remembered_question else 0.0),
        be_alone_bias=brake,
        mode_deviations=deviations,
        shifted_modes=(),
    )
    scores = DesireEngine().calculate(
        vec, {"hours_since_contact": step.hours_since_contact, "organism_projection": projection}
    )
    # A probe cannot authorize a message. Only independent risk evidence drives this hold.
    risk = cells["risk"]
    hold = (risk.potential if stimulated else risk.before) >= 0.62
    decision = DecisionEngine(threshold=binding.threshold).decide(
        scores, context={"urgent_gate_active": hold}, now=step.episode.at
    )
    return Probe(MappingProxyType(scores), decision)


def replay(
    items: Iterable[Stimulus],
    *,
    scope: str,
    observer: str,
    recipient: str,
    start: datetime,
    initial: Vector,
    baseline: Vector,
    threshold: float = 0.62,
    initial_modes: Vector | None = None,
) -> tuple[Frame, ...]:
    """Replay one private ledger from its origin. Repeated keys must be identical."""
    return _replay(
        items, scope=scope, observer=observer, recipient=recipient, start=start, initial=initial,
        baseline=baseline, threshold=threshold, initial_modes=initial_modes,
    )


def _replay(
    items: Iterable[Stimulus],
    *,
    scope: str,
    observer: str,
    recipient: str,
    start: datetime,
    initial: Vector,
    baseline: Vector,
    threshold: float,
    initial_modes: Vector | None,
    target_event: str | None = None,
    sensitivity: float | Traces = 0.0,
) -> tuple[Frame, ...]:
    """Only the paired experiment supplies a target and a bounded sensitivity."""
    if not isinstance(sensitivity, Traces) and not -1 <= sensitivity <= 1:
        raise ValueError("invalid sensitivity")
    for ref in (scope, observer, recipient):
        _key(ref)
    _unit(threshold)
    if observer == recipient:
        raise ValueError("observer and recipient must differ")
    binding = Binding(observer, recipient, threshold)
    last = _utc(start)
    if set(initial) != set(FAST_STATE_KEYS) or set(baseline) != set(initial):
        raise ValueError("expected seven fast axes")
    slow = {k: spec.baseline for k, spec in SLOW.items()}
    if initial_modes is not None and set(initial_modes) != set(slow):
        raise ValueError("expected twelve slow modes")
    base = {**baseline, **slow}
    state = {**initial, **(slow if initial_modes is None else initial_modes)}
    for key in AXES:
        _unit(state[key])
        _unit(base[key])
        if base[key] in (0, 1):
            raise ValueError("baseline must be interior")
    axes = {k: Axis(x, 0, 0, x, 0, 0) for k, x in state.items()}
    cells = {k: Cell(0, 0) for k in HALF_LIFE}
    receptors = {name: Receptor() for name in PALETTE}
    sources: dict[str, str] = {}
    seen: dict[str, Stimulus] = {}
    for item in items:
        event = item.step.episode
        if (event.scope, item.observer, item.recipient) != (scope, observer, recipient) or event.at < last:
            raise ValueError("unrelated relationship or invalid time")
        if item.risk is not None and sources.setdefault(item.risk.basis, event.event_id) != event.event_id:
            raise ValueError("risk evidence already counted for another event")
        if seen.setdefault(event.event_id, item) != item:
            raise ValueError("conflicting event, replay a new ledger revision")

    private = _snapshots(s.report for s in seen.values() if s.report is not None)
    result: list[Frame] = []
    recall = _Recall()
    for item in sorted(seen.values(), key=lambda v: (v.step.episode.at, v.step.episode.event_id)):
        at = item.step.episode.at
        hours = (at - last).total_seconds() / 3600
        packets, masses = _packets(item)
        if item.step.episode.event_id == target_event and sensitivity:
            packets = tuple(_modulate(item, p, sensitivity) for p in packets)
        receptors = {k: cell.step(hours, masses[k]) for k, cell in receptors.items()}
        incoming: dict[str, list[float]] = {k: [] for k in (*AXES, *HALF_LIFE)}
        for packet in packets:
            incoming[packet.target].append(packet.current)
        axes = {k: _advance(k, base[k], v, hours, incoming[k]) for k, v in axes.items()}
        cells = {
            k: Cell(cells[k].potential * 2 ** (-hours / half), math.fsum(incoming[k])) for k, half in HALF_LIFE.items()
        }
        field = _field(axes, at)
        recalled = recall.read(receptors, field, at)
        for name, mass in masses.items():
            if mass:
                recall.history[name].append((at, len(result) + 1, item.step.episode.event_id))
        result.append(
            Frame(
                item,
                packets,
                MappingProxyType(axes),
                MappingProxyType(receptors),
                MappingProxyType(cells),
                field,
                recalled,
                _probe(axes, cells, binding, item.step, stimulated=False),
                _probe(axes, cells, binding, item.step, stimulated=True),
                threshold,
                private.get(item.step.episode.event_id),
            )
        )
        last = at
    return tuple(result)
