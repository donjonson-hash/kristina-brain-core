"""Deterministic behavioral self-regulation for autonomous agents and NPCs (ADR-0008).

A pure, dependency-light core realizing the concept in mathematics and code:

- trait inheritance across instances/generations: ``child = alpha*parent + (1-alpha)*prior``;
- viability-based reset of maladaptive traits (decay to a residual fraction);
- a bipolar drift model over a client-defined axis schema, accumulated from explicit
  ``observe`` events (never from user text);
- an escalation ladder ``NONE -> HINT -> THROTTLE -> PAUSE`` with online-calibrated
  thresholds (the same bounded-error mechanism as ``forecast.CounterPolicy``).

Scope guard: this module governs only agents and NPCs. It is never applied to live
human users, and it does not read user text. Receipts are RFC 8785 (JCS) digests via
:func:`kristina_brain.jcs.jcs_sha256`.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, Protocol, TypeVar

from .jcs import jcs_sha256

_T = TypeVar("_T")

# Retention window for cross-instance trait inheritance (ADR-0008).
ALPHA_MIN: Final[float] = 0.30
ALPHA_MAX: Final[float] = 0.50

# Residual fraction that survives a maladaptation reset (~12.5%).
DEFAULT_RESIDUAL: Final[float] = 0.125

# Decimal places kept for state values (matches the engine's rounding convention).
_ROUND: Final[int] = 4

# Snapshot format for persisting Governor state across restarts.
GOVERNOR_STATE_FORMAT: Final[str] = "behavioral-governor/1"


class Intervention(StrEnum):
    """Level of the escalation ladder applied to an agent's operating constraints."""

    NONE = "none"  # no intervention
    HINT = "hint"  # soft signal injected into the agent's context
    THROTTLE = "throttle"  # reduced token budget, restricted tools
    PAUSE = "pause"  # agent suspended until drift decays


@dataclass(frozen=True)
class DriftSchema:
    """A fixed ordered set of bipolar behavioral axes; values live in ``[-1, +1]``.

    The schema is client-defined (like forecast context schemas) and versioned per
    ADR-0007. ``+1`` is maximal drift, ``-1`` maximal counterweight, ``0`` neutral.
    """

    name: str
    axes: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("DriftSchema.name must be non-empty")
        if not self.axes:
            raise ValueError("DriftSchema.axes must be non-empty")
        if len(set(self.axes)) != len(self.axes):
            raise ValueError("DriftSchema.axes must be unique")


@dataclass(frozen=True)
class GovernorDecision:
    """Immutable result of one ladder step, plus its RFC 8785 receipt."""

    intervention: Intervention
    axis: str | None
    drift: float
    max_tokens: int
    allowed_tools: tuple[str, ...]
    hint: str | None
    receipt_sha256: str


@dataclass
class AdaptiveThreshold:
    """Online-calibrated threshold bounding a long-run error share.

    Mirrors ``forecast.CounterPolicy``: ``value += learning_rate * (err - alpha)``
    clipped from below at ``floor``. ``alpha`` bounds the long-run share of steps on
    which ``error`` is true; raising ``value`` means intervening less often.
    """

    value: float
    alpha: float
    learning_rate: float = 0.02
    floor: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if not (0.0 < self.learning_rate <= 1.0):
            raise ValueError(f"learning_rate must be in (0, 1], got {self.learning_rate}")
        if self.value < self.floor:
            raise ValueError(f"value must be >= floor, got {self.value} < {self.floor}")

    def update(self, error: bool) -> None:
        err = 1.0 if error else 0.0
        self.value = max(self.floor, self.value + self.learning_rate * (err - self.alpha))


def _validate_alpha(alpha: float) -> None:
    if not (ALPHA_MIN <= alpha <= ALPHA_MAX):
        raise ValueError(f"alpha must be in [{ALPHA_MIN}, {ALPHA_MAX}], got {alpha}")


def _clamp(value: float) -> float:
    return round(max(-1.0, min(1.0, value)), _ROUND)


def pick_discrete(parent_a: _T, parent_b: _T, *, seed: str) -> _T:
    """Inherit a discrete profile (temperament) from exactly one parent -- never a blend.

    The choice is deterministic in ``seed``: the same seed always yields the same
    parent, and across many seeds both parents appear.
    """
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return parent_a if digest[0] % 2 == 0 else parent_b


def inherit_traits(
    parent: Mapping[str, float],
    prior: Mapping[str, float],
    *,
    alpha: float,
) -> dict[str, float]:
    """Blend an ancestor's traits with a fresh environment prior.

    ``child_i = alpha * parent_i + (1 - alpha) * prior_i`` for every axis in the union
    of the two mappings (missing axes count as 0.0). ``alpha`` is the retention and
    must lie in ``[ALPHA_MIN, ALPHA_MAX]``.
    """
    _validate_alpha(alpha)
    keys = set(parent) | set(prior)
    return {
        ax: round(alpha * parent.get(ax, 0.0) + (1.0 - alpha) * prior.get(ax, 0.0), _ROUND) for ax in sorted(keys)
    }


def maladaptation_reset(
    traits: Mapping[str, float],
    pressure: float,
    *,
    threshold: float,
    residual: float = DEFAULT_RESIDUAL,
) -> tuple[dict[str, float], bool]:
    """Decay traits that are maladaptive under environment ``pressure``.

    ``m = max_i |trait_i| * pressure``. If ``m > threshold`` every trait is multiplied
    by ``residual`` (default 0.125) so a maladaptive transfer survives only as a faint
    bias. ``threshold`` must be set relative to the inheritance ``alpha`` because the
    post-inheritance magnitude range is bounded by ``alpha``.
    """
    if not (0.0 <= pressure <= 1.0):
        raise ValueError(f"pressure must be in [0, 1], got {pressure}")
    if not (0.0 <= residual <= 1.0):
        raise ValueError(f"residual must be in [0, 1], got {residual}")
    if threshold < 0.0:
        raise ValueError(f"threshold must be >= 0, got {threshold}")
    if not traits:
        return dict(traits), False
    maladaptation = max(abs(v) * pressure for v in traits.values())
    if maladaptation <= threshold:
        return dict(traits), False
    return {ax: round(residual * v, _ROUND) for ax, v in traits.items()}, True


def active_state(traits: Mapping[str, float], drift_delta: Mapping[str, float]) -> dict[str, float]:
    """``A = clamp(traits + drift_delta, -1, +1)`` over the union of both axes."""
    keys = set(traits) | set(drift_delta)
    return {ax: _clamp(traits.get(ax, 0.0) + drift_delta.get(ax, 0.0)) for ax in sorted(keys)}


@dataclass(frozen=True)
class BrakeSignal:
    """One observed brake/gate in a decision path.

    ``value`` must be RFC 8785-serializable (float, bool, or None).
    """

    source: str
    fired: bool
    reason: str | None = None
    value: Any = None


def governance_trace(
    *,
    surface: str,
    decision_reason: str | None,
    brakes: Sequence[BrakeSignal],
    brake_summary: BrakeSummary | None = None,
) -> dict[str, Any]:
    """Aggregate scattered brake/gate signals into one explainable block + receipt.

    Purely observational: it reports what fired and why and stamps a deterministic
    RFC 8785 receipt over the whole trace. It never changes behavior. ``brake_summary``
    is the unified module-brake verdict (``collect_brakes``); it carries its own
    receipt and is not part of the trace receipt, so step-0 receipts are unchanged.
    """
    entries = [
        {"source": b.source, "fired": b.fired, "reason": b.reason, "value": b.value} for b in brakes
    ]
    fired = [e for e in entries if e["fired"]]
    payload = {
        "surface": surface,
        "decision_reason": decision_reason,
        "brakes": entries,
    }
    return {
        "surface": surface,
        "decision_reason": decision_reason,
        "fired": fired,
        "brakes": entries,
        "receipt_sha256": jcs_sha256(payload),
        "brake_summary": brake_summary.as_dict() if brake_summary is not None else None,
    }


@dataclass
class _AgentState:
    drift: dict[str, float] = field(default_factory=dict)
    responsiveness: float = 0.5
    invoked: bool = False
    last_intervention: Intervention = Intervention.NONE


class Governor:
    """Escalation ladder for autonomous agents and NPCs. Never applied to live users.

    Drift accumulates from explicit ``observe`` events. ``decide`` maps the peak drift
    to an intervention level; lower observed ``responsiveness`` tightens the hard
    thresholds so an agent that ignores hints escalates sooner, and the thresholds
    self-calibrate to bound the share of over-eager escalations at ``alpha_over``.
    """

    def __init__(
        self,
        schema: DriftSchema,
        *,
        t_hint: float = 0.45,
        t_throttle: float = 0.70,
        t_pause: float = 0.88,
        r_min: float = 0.5,
        alpha_over: float = 0.05,
        learning_rate: float = 0.02,
        responsive_scale_min: float = 0.5,
        responsiveness_decay: float = 0.1,
        full_tokens: int = 1024,
        throttled_tokens: int = 320,
        paused_tokens: int = 128,
    ) -> None:
        if not (0.0 <= t_hint < t_throttle < t_pause <= 1.0):
            raise ValueError("thresholds must satisfy 0 <= t_hint < t_throttle < t_pause <= 1")
        if not (0.0 <= r_min <= 1.0):
            raise ValueError("r_min must be in [0, 1]")
        if not (0.0 < responsive_scale_min <= 1.0):
            raise ValueError("responsive_scale_min must be in (0, 1]")
        if not (0.0 < responsiveness_decay <= 1.0):
            raise ValueError("responsiveness_decay must be in (0, 1]")
        self.schema = schema
        self.t_hint = t_hint
        self.r_min = r_min
        self.responsive_scale_min = responsive_scale_min
        self.responsiveness_decay = responsiveness_decay
        self.full_tokens = full_tokens
        self.throttled_tokens = throttled_tokens
        self.paused_tokens = paused_tokens
        self.all_tools: tuple[str, ...] = ("search", "memory", "action")
        self.restricted_tools: tuple[str, ...] = ("memory",)
        self._thr_throttle = AdaptiveThreshold(t_throttle, alpha=alpha_over, learning_rate=learning_rate)
        self._thr_pause = AdaptiveThreshold(t_pause, alpha=alpha_over, learning_rate=learning_rate)
        self._agents: dict[str, _AgentState] = {}

    def observe(self, agent_id: str, drift_delta: Mapping[str, float]) -> None:
        """Accumulate a drift event into the agent's bipolar state (clamped to [-1, 1])."""
        st = self._agents.setdefault(agent_id, _AgentState())
        st.drift = active_state(st.drift, drift_delta)

    def request_guidance(self, agent_id: str) -> None:
        """Explicit opt-in: opens the hint channel for the next decision regardless of ``r``."""
        self._agents.setdefault(agent_id, _AgentState()).invoked = True

    def feedback(self, agent_id: str, *, improved: bool) -> None:
        """Report whether the agent's drift improved after the last intervention.

        Updates the responsiveness estimate (EMA) and self-calibrates the hard
        thresholds: escalating to THROTTLE/PAUSE when the agent actually improved is
        an over-eager error that the calibration bounds at ``alpha_over``.
        """
        st = self._agents.setdefault(agent_id, _AgentState())
        target = 1.0 if improved else 0.0
        st.responsiveness = round(
            (1.0 - self.responsiveness_decay) * st.responsiveness + self.responsiveness_decay * target, _ROUND
        )
        over_eager = st.last_intervention in (Intervention.THROTTLE, Intervention.PAUSE) and improved
        self._thr_throttle.update(over_eager)
        self._thr_pause.update(over_eager)

    def decide(self, agent_id: str, *, dominant_level: BrakeLevel | None = None) -> GovernorDecision:
        """Map the agent's current peak drift to an intervention level and receipt.

        ``dominant_level`` (unified brake seam, ADR-0008 step 1) floors the ladder
        through ``compose_intervention``; without it the ladder is unchanged.
        """
        st = self._agents.setdefault(agent_id, _AgentState())
        peak, axis = max((st.drift.get(ax, 0.0), ax) for ax in self.schema.axes)
        receptive = (st.responsiveness >= self.r_min) or st.invoked
        t_throttle = self._scaled(self._thr_throttle.value, st.responsiveness)
        t_pause = self._scaled(self._thr_pause.value, st.responsiveness)
        if peak < self.t_hint:
            intervention = Intervention.NONE
        elif peak < t_throttle and receptive:
            intervention = Intervention.HINT
        elif peak < t_pause:
            intervention = Intervention.THROTTLE
        else:
            intervention = Intervention.PAUSE
        if dominant_level is not None:
            intervention = compose_intervention(intervention, dominant_level)
        max_tokens, allowed_tools, hint = self._constraints(intervention, axis)
        receipt = self._receipt(agent_id, intervention, axis, peak, max_tokens, allowed_tools)
        st.invoked = False
        st.last_intervention = intervention
        return GovernorDecision(
            intervention=intervention,
            axis=axis,
            drift=round(peak, _ROUND),
            max_tokens=max_tokens,
            allowed_tools=allowed_tools,
            hint=hint,
            receipt_sha256=receipt,
        )

    def _scaled(self, base: float, responsiveness: float) -> float:
        """Tighten a hard threshold as responsiveness drops (escalate sooner)."""
        return round(base * (self.responsive_scale_min + (1.0 - self.responsive_scale_min) * responsiveness), _ROUND)

    def _constraints(self, intervention: Intervention, axis: str | None) -> tuple[int, tuple[str, ...], str | None]:
        if intervention is Intervention.NONE:
            return self.full_tokens, self.all_tools, None
        if intervention is Intervention.HINT:
            return self.full_tokens, self.all_tools, f"reflect_on:{axis}"
        if intervention is Intervention.THROTTLE:
            return self.throttled_tokens, self.restricted_tools, None
        return self.paused_tokens, (), None

    def _receipt(
        self,
        agent_id: str,
        intervention: Intervention,
        axis: str | None,
        peak: float,
        max_tokens: int,
        allowed_tools: tuple[str, ...],
    ) -> str:
        payload = {
            "schema": self.schema.name,
            "agent": agent_id,
            "axis": axis,
            "drift": round(peak, _ROUND),
            "intervention": intervention.value,
            "max_tokens": max_tokens,
            "allowed_tools": list(allowed_tools),
        }
        return jcs_sha256(payload)

    def export_state(self) -> dict[str, Any]:
        """Serializable snapshot for persistence (format ``behavioral-governor/1``).

        Carries the per-agent drift/responsiveness state and the adaptive
        thresholds, so a restarted runtime resumes exactly where it stopped.
        """
        return {
            "format": GOVERNOR_STATE_FORMAT,
            "tau_throttle": self._thr_throttle.value,
            "tau_pause": self._thr_pause.value,
            "agents": {
                agent_id: {
                    "drift": dict(st.drift),
                    "responsiveness": st.responsiveness,
                    "invoked": st.invoked,
                    "last_intervention": st.last_intervention.value,
                }
                for agent_id, st in self._agents.items()
            },
        }

    def import_state(self, data: Mapping[str, Any]) -> None:
        """Restore a snapshot written by ``export_state``; other formats are rejected."""
        if data.get("format") != GOVERNOR_STATE_FORMAT:
            raise ValueError(f"unsupported governor state format: {data.get('format')!r}")
        tau_throttle = float(data["tau_throttle"])
        tau_pause = float(data["tau_pause"])
        if not (math.isfinite(tau_throttle) and math.isfinite(tau_pause)) or tau_throttle < 0.0 or tau_pause < 0.0:
            raise ValueError("thresholds must be finite and non-negative")
        self._thr_throttle.value = tau_throttle
        self._thr_pause.value = tau_pause
        for agent_id, raw in (data.get("agents") or {}).items():
            drift = {str(k): _clamp(float(v)) for k, v in (raw.get("drift") or {}).items()}
            self._agents[str(agent_id)] = _AgentState(
                drift=drift,
                responsiveness=round(max(0.0, min(1.0, float(raw.get("responsiveness", 0.5)))), _ROUND),
                invoked=bool(raw.get("invoked", False)),
                last_intervention=Intervention(str(raw.get("last_intervention", "none"))),
            )


# ---------------------------------------------------------------------------
# Unified brake interface (step 1, ADR-0008): shared vocabulary + seam
# ---------------------------------------------------------------------------

_LEVEL_SEVERITY: Final[dict[str, int]] = {"green": 0, "amber": 1, "red": 2}


class BrakeLevel(StrEnum):
    """Normalized brake severity -- the zone vocabulary (MATHSPEC 18.2)."""

    GREEN = "green"  # no constraint
    AMBER = "amber"  # constrained / deferred
    RED = "red"  # halted

    @property
    def severity(self) -> int:
        return _LEVEL_SEVERITY[self.value]


class BrakeCode(StrEnum):
    """Shared reason vocabulary; the module-specific nuance stays in ``detail``."""

    HOMEOSTATIC = "homeostatic"
    DIALOGUE = "dialogue"
    GATE = "gate"
    DECISION = "decision"
    SAFETY = "safety"
    FORECAST = "forecast"


@dataclass(frozen=True)
class BrakeVerdict:
    """One module's brake decision, normalized (behavior-preserving re-presentation)."""

    source: str
    fired: bool
    code: BrakeCode
    level: BrakeLevel
    detail: str | None = None
    value: Any = None


class BrakeSource(Protocol):
    """A brake behind the unified seam: built with its input, yields one verdict."""

    source_id: str

    def evaluate(self) -> BrakeVerdict: ...


@dataclass(frozen=True)
class BrakeSummary:
    """Aggregated brake state across sources."""

    verdicts: tuple[BrakeVerdict, ...]
    active: tuple[BrakeVerdict, ...]
    dominant_level: BrakeLevel
    receipt_sha256: str

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready form for engine decision surfaces (audit + composition input)."""
        return {
            "verdicts": [
                {
                    "source": v.source,
                    "fired": v.fired,
                    "code": v.code.value,
                    "level": v.level.value,
                    "detail": v.detail,
                    "value": v.value,
                }
                for v in self.verdicts
            ],
            "active": [
                {
                    "source": v.source,
                    "fired": v.fired,
                    "code": v.code.value,
                    "level": v.level.value,
                    "detail": v.detail,
                    "value": v.value,
                }
                for v in self.active
            ],
            "dominant_level": self.dominant_level.value,
            "receipt_sha256": self.receipt_sha256,
        }


def collect_brakes(verdicts: Sequence[BrakeVerdict]) -> BrakeSummary:
    """Aggregate brake verdicts: fired subset, most-constraining level, RFC 8785 receipt."""
    ordered = tuple(verdicts)
    active = tuple(v for v in ordered if v.fired)
    dominant = max(active, key=lambda v: v.level.severity).level if active else BrakeLevel.GREEN
    payload = [
        {
            "source": v.source,
            "fired": v.fired,
            "code": v.code.value,
            "level": v.level.value,
            "detail": v.detail,
            "value": v.value,
        }
        for v in ordered
    ]
    return BrakeSummary(
        verdicts=ordered,
        active=active,
        dominant_level=dominant,
        receipt_sha256=jcs_sha256(payload),
    )


_HOMEOSTATIC_RED: Final[frozenset[str]] = frozenset({"homeostatic_torpor", "homeostatic_biorobot"})


class HomeostasisBrake:
    """First brake behind the seam: the homeostasis hold, normalized.

    Behavior-preserving: ``hold_reason`` is the engine's existing decision string
    (``homeostatic_torpor`` / ``homeostatic_biorobot`` / ``gaba_brake`` / None) and is
    preserved verbatim in ``detail``, so wiring this later cannot change a decision.
    """

    source_id: str = "homeostasis"

    def __init__(self, hold_reason: str | None, *, gaba: float | None = None) -> None:
        self._hold_reason = hold_reason
        self._gaba = gaba

    def evaluate(self) -> BrakeVerdict:
        if self._hold_reason is None:
            return BrakeVerdict(self.source_id, False, BrakeCode.HOMEOSTATIC, BrakeLevel.GREEN, value=self._gaba)
        level = BrakeLevel.RED if self._hold_reason in _HOMEOSTATIC_RED else BrakeLevel.AMBER
        return BrakeVerdict(
            self.source_id, True, BrakeCode.HOMEOSTATIC, level, detail=self._hold_reason, value=self._gaba
        )


_DIALOGUE_RED: Final[frozenset[str]] = frozenset({"user_requested_space", "self_respite"})


class DialogueBrake:
    """Second brake behind the seam: the proactive dialogue block, normalized.

    Behavior-preserving: ``block_reason`` is the engine's existing reason string
    (``user_requested_space`` / ``self_respite`` / ``awaiting_user_turn`` / ``awaiting_answer`` / None),
    preserved verbatim in ``detail``. Either party can request a hard hold (RED);
    the awaiting cases defer (AMBER).
    """

    source_id: str = "dialogue"

    def __init__(self, block_reason: str | None) -> None:
        self._block_reason = block_reason

    def evaluate(self) -> BrakeVerdict:
        if self._block_reason is None:
            return BrakeVerdict(self.source_id, False, BrakeCode.DIALOGUE, BrakeLevel.GREEN)
        level = BrakeLevel.RED if self._block_reason in _DIALOGUE_RED else BrakeLevel.AMBER
        return BrakeVerdict(self.source_id, True, BrakeCode.DIALOGUE, level, detail=self._block_reason)


_GATE_HOLD_REASON: Final[str] = "urgent_escalation_hold"


class GateBrake:
    """Third brake behind the seam: the LIF urgent-gate hold, normalized.

    Behavior-preserving: ``urgent_hold`` is the engine's gate-active signal and the
    verdict carries the engine's decision reason ``urgent_escalation_hold`` verbatim
    in ``detail``, so wiring it later cannot change a decision. Only the urgent gate
    holds action -- the creative gate boosts (not a brake).
    """

    source_id: str = "neuro"

    def __init__(self, urgent_hold: bool) -> None:
        self._urgent_hold = bool(urgent_hold)

    def evaluate(self) -> BrakeVerdict:
        if not self._urgent_hold:
            return BrakeVerdict(self.source_id, False, BrakeCode.GATE, BrakeLevel.GREEN)
        return BrakeVerdict(self.source_id, True, BrakeCode.GATE, BrakeLevel.AMBER, detail=_GATE_HOLD_REASON)


# Reasons the autonomy module reports when there is no actionable impulse to
# constrain (the module holds nothing back -- there is simply nothing to hold).
_AUTONOMY_NO_CONSTRAINTS: Final[frozenset[str]] = frozenset({"no_desire", "impulse_too_weak"})
_AUTONOMY_RED: Final[frozenset[str]] = frozenset({"daily_cap_reached"})


class AutonomyBrake:
    """Fourth brake behind the seam: the proactive autonomy decision, normalized.

    Behavior-preserving: ``reason`` is the engine's existing ``AutonomousDecision``
    reason (``daily_cap_reached`` / ``cooldown`` / ``urgent_escalation_hold`` /
    ``quiet_hours`` / ``counterparty_quiet_hours`` / ``wants_space`` / ...),
    preserved verbatim in ``detail``, so wiring this later cannot change a
    decision. The gates that hold outreach fire: the hard daily cap is RED
    (halted); cooldown, crisis hold, quiet hours and self-chosen distance are
    AMBER (constrained / deferred). A weak or absent impulse (``no_desire`` /
    ``impulse_too_weak``) is not a constraint -- there is no action to constrain --
    and an approved send (``action == "message"``) does not fire. An unknown
    hold reason fires AMBER (fail-safe), mirroring the other brakes.
    """

    source_id: str = "autonomy"

    def __init__(self, action: str, reason: str | None) -> None:
        self._action = action
        self._reason = reason

    def evaluate(self) -> BrakeVerdict:
        if self._action != "none" or self._reason is None or self._reason in _AUTONOMY_NO_CONSTRAINTS:
            return BrakeVerdict(self.source_id, False, BrakeCode.DECISION, BrakeLevel.GREEN, detail=self._reason)
        level = BrakeLevel.RED if self._reason in _AUTONOMY_RED else BrakeLevel.AMBER
        return BrakeVerdict(self.source_id, True, BrakeCode.DECISION, level, detail=self._reason)


_BUS_ZONE_LEVEL: Final[dict[str, BrakeLevel]] = {
    "red": BrakeLevel.RED,
    "amber": BrakeLevel.AMBER,
    "green": BrakeLevel.GREEN,
}


class BusBrake:
    """Fifth brake behind the seam: the subagent bus verdict (Drydock arbiter), normalized.

    Behavior-preserving: ``selected_path`` is the bus's own decision path
    (``person_energy_throttle`` / ``epistemic_prior_veto`` / ``low_voltage_defer`` /
    ``drydock_red_veto`` / ``pfc_amber_review`` / ...) preserved verbatim in
    ``detail``, and the bus's decision code is preserved verbatim in ``value``.
    The level is the bus's own conformal zone (MATHSPEC 18.2): green = autonomous
    execution permitted = no constraint (noise gate / approved output), amber =
    constrained/deferred, red = hardware veto. An unknown zone fires AMBER
    (fail-safe), mirroring the other brakes.
    """

    source_id: str = "subagent_bus"

    def __init__(self, risk_zone: str, *, path: str, decision: str) -> None:
        self._risk_zone = risk_zone
        self._path = path
        self._decision = decision

    def evaluate(self) -> BrakeVerdict:
        level = _BUS_ZONE_LEVEL.get(self._risk_zone, BrakeLevel.AMBER)
        return BrakeVerdict(
            self.source_id,
            level is not BrakeLevel.GREEN,
            BrakeCode.SAFETY,
            level,
            detail=self._path,
            value=self._decision,
        )


class ForecastBrake:
    """Sixth brake behind the seam: the forecast counter policy, normalized.

    Behavior-preserving: ``zone`` is the module's own decision zone (``counter`` /
    ``mixed`` / ``default``) preserved verbatim in ``detail``, and the forecast's
    top probability is preserved in ``value``. The module's only constraint is its
    anti-predictability share cap (``capped``): the forecast justified a counter
    but the cap forces a hedge -- that fires AMBER (constrained / deferred). A zone
    chosen on the forecast's own strength (``counter`` commitment, ``mixed`` hedge,
    ``default`` -- no actionable forecast) is the module's plan, not a constraint,
    and does not fire -- the same rule as the autonomy brake's weak impulse.
    """

    source_id: str = "forecast"

    def __init__(self, zone: str, *, capped: bool, top_probability: float | None = None) -> None:
        self._zone = zone
        self._capped = bool(capped)
        self._top_probability = top_probability

    def evaluate(self) -> BrakeVerdict:
        return BrakeVerdict(
            self.source_id,
            self._capped,
            BrakeCode.FORECAST,
            BrakeLevel.AMBER if self._capped else BrakeLevel.GREEN,
            detail=self._zone,
            value=self._top_probability,
        )


# ---------------------------------------------------------------------------
# Composition: the brake-zone floor over the §11 ladder (MATHSPEC 11 / 18.2)
# ---------------------------------------------------------------------------

_INTERVENTION_SEVERITY: Final[dict[str, int]] = {"none": 0, "hint": 1, "throttle": 2, "pause": 3}
_ZONE_FLOOR: Final[dict[BrakeLevel, Intervention]] = {
    BrakeLevel.GREEN: Intervention.NONE,
    BrakeLevel.AMBER: Intervention.THROTTLE,
    BrakeLevel.RED: Intervention.PAUSE,
}


def compose_intervention(ladder: Intervention, dominant_level: BrakeLevel) -> Intervention:
    """Compose the §11 ladder output with the brake-zone floor.

    The brake summary's ``dominant_level`` maps to an intervention floor through
    the reverse §18.2 zone dictionary (GREEN -> NONE, AMBER -> THROTTLE,
    RED -> PAUSE); the final intervention is the more constraining of the ladder
    output and that floor (NONE < HINT < THROTTLE < PAUSE). The composition can
    only escalate -- a green brake never downgrades the ladder.
    """
    floor = _ZONE_FLOOR[dominant_level]
    if _INTERVENTION_SEVERITY[floor.value] > _INTERVENTION_SEVERITY[ladder.value]:
        return floor
    return ladder
