"""Unit tests for the behavioral Governor core (ADR-0008).

Covers the invariants declared in the ADR: alpha bounds, values in [-1, 1] with no
NaN, viability reset with an alpha-relative threshold, discrete deterministic
inheritance, the intervention ladder, responsiveness-driven escalation, and
deterministic RFC 8785 receipts.
"""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import pytest

from kristina_brain.governor import (
    ALPHA_MAX,
    ALPHA_MIN,
    DEFAULT_RESIDUAL,
    AdaptiveThreshold,
    BrakeLevel,
    DriftSchema,
    Governor,
    GovernorDecision,
    Intervention,
    active_state,
    compose_intervention,
    inherit_traits,
    maladaptation_reset,
    pick_discrete,
)

# ---------------------------------------------------------------------------
# 1. Discrete deterministic inheritance (temperament from exactly one parent)
# ---------------------------------------------------------------------------


def test_pick_discrete_is_deterministic_per_seed() -> None:
    first = pick_discrete("stoic", "fiery", seed="lineage-0042")
    repeat = pick_discrete("stoic", "fiery", seed="lineage-0042")
    assert first == repeat


def test_pick_discrete_returns_exactly_one_parent() -> None:
    for i in range(32):
        chosen = pick_discrete("stoic", "fiery", seed=f"child-{i}")
        assert chosen in {"stoic", "fiery"}


def test_pick_discrete_covers_both_parents_across_seeds() -> None:
    observed = {pick_discrete("stoic", "fiery", seed=f"child-{i}") for i in range(32)}
    assert observed == {"stoic", "fiery"}


# ---------------------------------------------------------------------------
# 2. Trait inheritance: alpha window and the blend formula
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [ALPHA_MIN, 0.40, 0.45, ALPHA_MAX])
def test_inherit_traits_within_valid_alpha_window(alpha: float) -> None:
    parent = {"a": 0.80, "b": -0.20}
    prior = {"a": -0.20, "b": 0.80}
    child = inherit_traits(parent, prior, alpha=alpha)
    assert child["a"] == pytest.approx(alpha * 0.80 + (1 - alpha) * -0.20, abs=1e-4)
    assert child["b"] == pytest.approx(alpha * -0.20 + (1 - alpha) * 0.80, abs=1e-4)


@pytest.mark.parametrize("bad_alpha", [-0.1, 0.0, 0.29, 0.51, 0.85, 1.0])
def test_inherit_traits_rejects_out_of_window_alpha(bad_alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        inherit_traits({"a": 0.5}, {"a": 0.5}, alpha=bad_alpha)


def test_inherit_traits_missing_axes_default_to_zero() -> None:
    child = inherit_traits({"a": 0.5}, {"b": 0.5}, alpha=0.5)
    assert child == {"a": 0.25, "b": 0.25}


# ---------------------------------------------------------------------------
# 3. Maladaptation reset (viability regularization)
# ---------------------------------------------------------------------------


def test_maladaptation_reset_decays_maladaptive_trait() -> None:
    traits = {"pride": 0.4595}
    reset, did_reset = maladaptation_reset(traits, 0.95, threshold=0.40)
    assert did_reset is True
    assert reset["pride"] == pytest.approx(DEFAULT_RESIDUAL * 0.4595, abs=1e-4)


def test_maladaptation_reset_skips_viable_trait() -> None:
    traits = {"pride": 0.4595}
    reset, did_reset = maladaptation_reset(traits, 0.50, threshold=0.40)
    assert did_reset is False
    assert reset == traits


def test_maladaptation_reset_threshold_must_be_alpha_relative() -> None:
    """The Gemini default 0.75 is unreachable post-inheritance; 0.40 works.

    After inheritance at alpha=0.45 a maxed trait sits near 0.46, so 0.46*0.95~=0.44.
    That trips a 0.40 threshold but not a 0.75 one -- this is the calibration bug.
    """
    inherited = inherit_traits({"pride": 0.96}, {"pride": 0.05}, alpha=0.45)
    assert inherited["pride"] == pytest.approx(0.4595, abs=1e-3)

    _, works = maladaptation_reset(inherited, 0.95, threshold=0.40)
    _, inert = maladaptation_reset(inherited, 0.95, threshold=0.75)
    assert works is True
    assert inert is False


def test_maladaptation_reset_handles_empty_traits() -> None:
    reset, did_reset = maladaptation_reset({}, 1.0, threshold=0.0)
    assert did_reset is False
    assert reset == {}


@pytest.mark.parametrize("pressure", [-0.1, 1.1])
def test_maladaptation_reset_rejects_bad_pressure(pressure: float) -> None:
    with pytest.raises(ValueError, match="pressure"):
        maladaptation_reset({"a": 1.0}, pressure, threshold=0.4)


@pytest.mark.parametrize("residual", [-0.1, 1.1])
def test_maladaptation_reset_rejects_bad_residual(residual: float) -> None:
    with pytest.raises(ValueError, match="residual"):
        maladaptation_reset({"a": 1.0}, 1.0, threshold=0.4, residual=residual)


def test_maladaptation_reset_rejects_negative_threshold() -> None:
    with pytest.raises(ValueError, match="threshold"):
        maladaptation_reset({"a": 1.0}, 1.0, threshold=-0.1)


# ---------------------------------------------------------------------------
# 4. Active drift state: clamp to [-1, 1]
# ---------------------------------------------------------------------------


def test_active_state_clamps_and_sums() -> None:
    state = active_state({"a": 0.9, "b": -0.9}, {"a": 0.5, "b": -0.5, "c": 1.5})
    assert state["a"] == 1.0
    assert state["b"] == -1.0
    assert state["c"] == 1.0


def test_active_state_never_leaves_unit_interval() -> None:
    state = active_state({"a": 1.0}, {"a": 5.0, "b": -5.0})
    for value in state.values():
        assert -1.0 <= value <= 1.0
        assert not math.isnan(value)


# ---------------------------------------------------------------------------
# 5. Adaptive threshold (CounterPolicy mechanism)
# ---------------------------------------------------------------------------


def test_adaptive_threshold_error_raises_value() -> None:
    thr = AdaptiveThreshold(0.7, alpha=0.05, learning_rate=0.1)
    before = thr.value
    thr.update(error=True)
    assert thr.value > before


def test_adaptive_threshold_no_error_lowers_value() -> None:
    thr = AdaptiveThreshold(0.7, alpha=0.05, learning_rate=0.1)
    before = thr.value
    thr.update(error=False)
    assert thr.value < before


def test_adaptive_threshold_respects_floor() -> None:
    thr = AdaptiveThreshold(0.02, alpha=0.5, learning_rate=1.0, floor=0.0)
    for _ in range(50):
        thr.update(error=False)
    assert thr.value >= 0.0


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_adaptive_threshold_rejects_bad_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        AdaptiveThreshold(0.5, alpha=alpha)


# ---------------------------------------------------------------------------
# 6. DriftSchema validation
# ---------------------------------------------------------------------------


def test_drift_schema_rejects_empty_axes() -> None:
    with pytest.raises(ValueError, match="axes"):
        DriftSchema("s", ())


def test_drift_schema_rejects_duplicate_axes() -> None:
    with pytest.raises(ValueError, match="unique"):
        DriftSchema("s", ("a", "a"))


# ---------------------------------------------------------------------------
# 7. Governor ladder
# ---------------------------------------------------------------------------


def _schema() -> DriftSchema:
    return DriftSchema("game_agents", ("aggression", "fixation"))


def _governor(**kwargs: object) -> Governor:
    # responsive_scale_min=1.0 isolates the ladder from responsiveness scaling.
    return Governor(_schema(), responsive_scale_min=1.0, **kwargs)  # type: ignore[arg-type]


def test_governor_none_when_drift_low() -> None:
    gov = _governor()
    gov.observe("npc", {"aggression": 0.10})
    decision = gov.decide("npc")
    assert decision.intervention is Intervention.NONE
    assert decision.max_tokens == gov.full_tokens
    assert decision.allowed_tools == gov.all_tools
    assert decision.hint is None


def test_governor_hint_when_drift_moderate_and_receptive() -> None:
    gov = _governor()
    gov.observe("npc", {"aggression": 0.50})
    decision = gov.decide("npc")
    assert decision.intervention is Intervention.HINT
    assert decision.axis == "aggression"
    assert decision.hint == "reflect_on:aggression"
    assert decision.max_tokens == gov.full_tokens


def test_governor_escalates_when_agent_ignores_hints() -> None:
    gov = _governor(responsiveness_decay=1.0)
    gov.feedback("npc", improved=False)  # responsiveness -> 0.0 (< r_min), non-receptive
    gov.observe("npc", {"aggression": 0.50})
    decision = gov.decide("npc")
    assert decision.intervention is Intervention.THROTTLE
    assert decision.max_tokens == gov.throttled_tokens
    assert decision.allowed_tools == gov.restricted_tools


def test_governor_pause_on_critical_drift() -> None:
    gov = _governor()
    gov.observe("npc", {"fixation": 0.95})
    decision = gov.decide("npc")
    assert decision.intervention is Intervention.PAUSE
    assert decision.axis == "fixation"
    assert decision.max_tokens == gov.paused_tokens
    assert decision.allowed_tools == ()


def test_request_guidance_reopens_hint_channel() -> None:
    gov = _governor(responsiveness_decay=1.0)
    gov.feedback("npc", improved=False)  # non-receptive
    gov.observe("npc", {"aggression": 0.50})
    gov.request_guidance("npc")
    decision = gov.decide("npc")
    assert decision.intervention is Intervention.HINT


def test_feedback_updates_responsiveness() -> None:
    gov = _governor(responsiveness_decay=1.0)
    gov.feedback("npc", improved=True)
    responsive = gov.decide("npc")  # ensure state exists
    assert responsive is not None
    gov.feedback("npc", improved=True)
    # responsiveness EMA moved toward 1.0; a subsequent moderate drift stays HINT
    gov.observe("npc", {"aggression": 0.50})
    assert gov.decide("npc").intervention is Intervention.HINT


def test_low_responsiveness_escalates_sooner_with_scaling() -> None:
    # responsive_scale_min=0.5 tightens thresholds as responsiveness drops.
    gov = Governor(_schema(), responsive_scale_min=0.5, responsiveness_decay=1.0)
    gov.feedback("npc", improved=False)  # responsiveness -> 0.0
    gov.observe("npc", {"aggression": 0.60})
    assert gov.decide("npc").intervention in {Intervention.THROTTLE, Intervention.PAUSE}


def test_receipt_is_deterministic() -> None:
    gov = _governor()
    gov.observe("npc", {"aggression": 0.50})
    first = gov.decide("npc")

    gov2 = _governor()
    gov2.observe("npc", {"aggression": 0.50})
    second = gov2.decide("npc")
    assert first.receipt_sha256 == second.receipt_sha256
    assert len(first.receipt_sha256) == 64


def test_decision_is_frozen() -> None:
    gov = _governor()
    gov.observe("npc", {"aggression": 0.50})
    decision = gov.decide("npc")
    assert isinstance(decision, GovernorDecision)
    with pytest.raises(FrozenInstanceError):
        decision.drift = 0.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 8. Stress: long run stays in [-1, 1], receipts well-formed
# ---------------------------------------------------------------------------


def test_governor_stress_invariants() -> None:
    gov = Governor(_schema(), responsive_scale_min=0.8, responsiveness_decay=0.2)
    for step in range(500):
        gov.observe("npc", {"aggression": 0.05 if step % 2 else -0.05, "fixation": 0.02})
        if step % 7 == 0:
            gov.request_guidance("npc")
        if step % 5 == 0:
            gov.feedback("npc", improved=step % 10 == 0)
        decision = gov.decide("npc")
        assert -1.0 <= decision.drift <= 1.0
        assert not math.isnan(decision.drift)
        assert len(decision.receipt_sha256) == 64
        assert decision.intervention in Intervention


# ---------------------------------------------------------------------------
# 9. Composition: brake-zone floor over the ladder (MATHSPEC 11 / 18.2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ladder", "level", "final"),
    [
        (Intervention.NONE, BrakeLevel.GREEN, Intervention.NONE),
        (Intervention.HINT, BrakeLevel.GREEN, Intervention.HINT),
        (Intervention.THROTTLE, BrakeLevel.GREEN, Intervention.THROTTLE),
        (Intervention.PAUSE, BrakeLevel.GREEN, Intervention.PAUSE),
        (Intervention.NONE, BrakeLevel.AMBER, Intervention.THROTTLE),
        (Intervention.HINT, BrakeLevel.AMBER, Intervention.THROTTLE),
        (Intervention.THROTTLE, BrakeLevel.AMBER, Intervention.THROTTLE),
        (Intervention.PAUSE, BrakeLevel.AMBER, Intervention.PAUSE),
        (Intervention.NONE, BrakeLevel.RED, Intervention.PAUSE),
        (Intervention.HINT, BrakeLevel.RED, Intervention.PAUSE),
        (Intervention.THROTTLE, BrakeLevel.RED, Intervention.PAUSE),
        (Intervention.PAUSE, BrakeLevel.RED, Intervention.PAUSE),
    ],
)
def test_compose_intervention_floor(
    ladder: Intervention, level: BrakeLevel, final: Intervention
) -> None:
    """The zone floor maps GREEN->NONE, AMBER->THROTTLE, RED->PAUSE; max severity wins."""
    assert compose_intervention(ladder, level) is final


def test_decide_without_brakes_is_the_pure_ladder() -> None:
    """Backward compatibility: no brake input leaves the §11 ladder untouched."""
    def run() -> tuple[object, ...]:
        gov = _governor()
        gov.observe("npc", {"aggression": 0.50})
        d = gov.decide("npc")
        return (d.intervention, d.axis, d.drift, d.max_tokens, d.allowed_tools, d.hint, d.receipt_sha256)

    plain = _governor()
    plain.observe("npc", {"aggression": 0.50})
    assert plain.decide("npc").intervention is Intervention.HINT
    assert run() == run()  # deterministic across identical governors


def test_decide_applies_amber_brake_floor_to_throttle() -> None:
    gov = _governor()
    gov.observe("npc", {"aggression": 0.10})  # ladder alone: NONE
    decision = gov.decide("npc", dominant_level=BrakeLevel.AMBER)
    assert decision.intervention is Intervention.THROTTLE
    assert decision.max_tokens == gov.throttled_tokens
    assert decision.allowed_tools == gov.restricted_tools


def test_decide_applies_red_brake_floor_to_pause() -> None:
    gov = _governor()
    gov.observe("npc", {"aggression": 0.10})  # ladder alone: NONE
    decision = gov.decide("npc", dominant_level=BrakeLevel.RED)
    assert decision.intervention is Intervention.PAUSE
    assert decision.max_tokens == gov.paused_tokens
    assert decision.allowed_tools == ()
    assert decision.axis == "aggression"  # the drift axis is still reported


def test_decide_brake_floor_never_downgrades_the_ladder() -> None:
    gov = _governor()
    gov.observe("npc", {"fixation": 0.95})  # ladder alone: PAUSE
    decision = gov.decide("npc", dominant_level=BrakeLevel.GREEN)
    assert decision.intervention is Intervention.PAUSE


# ---------------------------------------------------------------------------
# 10. State export/import (persistence across restarts)
# ---------------------------------------------------------------------------


def test_export_import_state_round_trip() -> None:
    gov = _governor(responsiveness_decay=1.0)
    gov.observe("npc", {"aggression": 0.70})
    gov.feedback("npc", improved=False)  # ρ -> 0.0
    snapshot = gov.export_state()
    assert snapshot["format"] == "behavioral-governor/1"

    restored = _governor(responsiveness_decay=1.0)
    restored.import_state(snapshot)
    a = gov.decide("npc")
    b = restored.decide("npc")
    assert (b.intervention, b.axis, b.drift, b.receipt_sha256) == (
        a.intervention,
        a.axis,
        a.drift,
        a.receipt_sha256,
    )


def test_import_state_rejects_unknown_format() -> None:
    gov = _governor()
    with pytest.raises(ValueError, match="unsupported governor state format"):
        gov.import_state({"format": "other/9"})


def test_import_state_rejects_bad_thresholds() -> None:
    gov = _governor()
    with pytest.raises(ValueError, match="thresholds"):
        gov.import_state(
            {"format": "behavioral-governor/1", "tau_throttle": float("nan"), "tau_pause": 0.88, "agents": {}}
        )


# ---------------------------------------------------------------------------
# 11. Phase-0 golden contract (MATHSPEC §11 / calibration inventory rows 14-16)
# ---------------------------------------------------------------------------


def test_phase0_constants_are_frozen_contract() -> None:
    """Фаза 0 протокола калибровки: дефолты зафиксированы контрактом.

    Изменение любого числа ниже без прохождения фаз 1–4 = реверс
    (``docs/specs/brain-parameters-calibration.md`` в brainengine-internal).
    """
    # Инвентарь, строка 14: наследование и сброс.
    assert (ALPHA_MIN, ALPHA_MAX) == (0.30, 0.50)
    assert DEFAULT_RESIDUAL == 0.125
    # Инвентарь, строка 15: лестница и бюджеты (MATHSPEC §11).
    gov = Governor(DriftSchema("golden", ("axis",)))
    assert gov.t_hint == 0.45
    assert (gov.full_tokens, gov.throttled_tokens, gov.paused_tokens) == (1024, 320, 128)
    assert gov._thr_throttle.value == 0.70 and gov._thr_pause.value == 0.88
    assert gov._thr_throttle.alpha == 0.05 and gov._thr_throttle.learning_rate == 0.02
    # Инвентарь, строка 16: отзывчивость и масштаб порогов T(x) = x·(0.5 + 0.5·ρ).
    assert gov.r_min == 0.5
    assert gov.responsive_scale_min == 0.5
    assert gov.responsiveness_decay == 0.1
    # ρ⁰ = 0.5: T(τ_thr) = 0.525, T(τ_pause) = 0.66.
    assert gov._scaled(gov._thr_throttle.value, 0.5) == 0.525
    assert gov._scaled(gov._thr_pause.value, 0.5) == 0.66
