"""Unified brake interface -- step 1 (ADR-0008).

Types + seam + the module brakes behind the interface (homeostasis, dialogue,
gate, autonomy, subagent bus, forecast), each with a regression test that the
verdict faithfully represents the engine's existing decision string
(behavior-preserving).
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from persona_fixtures import KRISTINA_FIXTURE

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.autonomy import DecisionEngine
from kristina_brain.dialogue import dialogue_proactive_block_reason
from kristina_brain.engine import SILENCE_REASONS
from kristina_brain.forecast import CounterPolicy, Forecast
from kristina_brain.governor import (
    AutonomyBrake,
    BrakeCode,
    BrakeLevel,
    BrakeVerdict,
    BusBrake,
    DialogueBrake,
    ForecastBrake,
    GateBrake,
    HomeostasisBrake,
    collect_brakes,
)
from kristina_brain.llm_provider import MessageDict

NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
ENGINE = dataclasses.replace(KRISTINA_FIXTURE, timezone="UTC")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# 1. Homeostasis brake mapping (behavior-preserving: detail == hold_reason)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("hold_reason", "fired", "level"),
    [
        ("homeostatic_torpor", True, BrakeLevel.RED),
        ("homeostatic_biorobot", True, BrakeLevel.RED),
        ("gaba_brake", True, BrakeLevel.AMBER),
        (None, False, BrakeLevel.GREEN),
    ],
)
def test_homeostasis_brake_mapping(hold_reason: str | None, fired: bool, level: BrakeLevel) -> None:
    verdict = HomeostasisBrake(hold_reason).evaluate()
    assert verdict.fired is fired
    assert verdict.level is level
    assert verdict.code is BrakeCode.HOMEOSTATIC
    assert verdict.source == "homeostasis"
    assert verdict.detail == hold_reason  # the engine's decision string is preserved verbatim


def test_homeostasis_brake_carries_gaba_value() -> None:
    verdict = HomeostasisBrake("gaba_brake", gaba=0.62).evaluate()
    assert verdict.value == 0.62


# ---------------------------------------------------------------------------
# 2. collect_brakes: dominant level, active subset, empty
# ---------------------------------------------------------------------------


def test_collect_brakes_dominant_level_is_most_constraining() -> None:
    verdicts = [
        BrakeVerdict("a", True, BrakeCode.HOMEOSTATIC, BrakeLevel.AMBER),
        BrakeVerdict("b", True, BrakeCode.DIALOGUE, BrakeLevel.RED),
        BrakeVerdict("c", False, BrakeCode.GATE, BrakeLevel.GREEN),
    ]
    summary = collect_brakes(verdicts)
    assert summary.dominant_level is BrakeLevel.RED
    assert [v.source for v in summary.active] == ["a", "b"]


def test_collect_brakes_all_green_when_none_fired() -> None:
    summary = collect_brakes([BrakeVerdict("a", False, BrakeCode.GATE, BrakeLevel.GREEN)])
    assert summary.dominant_level is BrakeLevel.GREEN
    assert summary.active == ()


def test_collect_brakes_empty_is_green() -> None:
    summary = collect_brakes([])
    assert summary.dominant_level is BrakeLevel.GREEN
    assert summary.verdicts == ()
    assert summary.active == ()
    assert _HEX64.match(summary.receipt_sha256)


def test_collect_brakes_receipt_deterministic() -> None:
    def build() -> Any:
        return collect_brakes([HomeostasisBrake("gaba_brake").evaluate()])

    assert build().receipt_sha256 == build().receipt_sha256


# ---------------------------------------------------------------------------
# 3. Regression: the verdict matches the engine's real hold_reason
# ---------------------------------------------------------------------------


async def test_homeostasis_brake_matches_engine_behavior(tmp_path: Path) -> None:
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "brk.db"), profile=ENGINE, clock=FixedClock(NOON, "UTC"))
    await eng.start()
    try:
        result = await eng.heartbeat_tick("brk:hb")
    finally:
        await eng.shutdown()
    hold_reason = result["homeostatic_drive"].get("hold_reason")
    verdict = HomeostasisBrake(hold_reason).evaluate()
    assert verdict.fired is (hold_reason is not None)
    assert verdict.detail == hold_reason


# ---------------------------------------------------------------------------
# 4. Dialogue brake (second brake behind the seam)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("block_reason", "fired", "level"),
    [
        ("user_requested_space", True, BrakeLevel.RED),
        ("awaiting_user_turn", True, BrakeLevel.AMBER),
        ("awaiting_answer", True, BrakeLevel.AMBER),
        (None, False, BrakeLevel.GREEN),
    ],
)
def test_dialogue_brake_mapping(block_reason: str | None, fired: bool, level: BrakeLevel) -> None:
    verdict = DialogueBrake(block_reason).evaluate()
    assert verdict.fired is fired
    assert verdict.level is level
    assert verdict.code is BrakeCode.DIALOGUE
    assert verdict.detail == block_reason


@pytest.mark.parametrize(
    ("state", "expected_block"),
    [
        ({"pause_until": (NOON + timedelta(hours=1)).isoformat()}, "user_requested_space"),
        ({"proactive_since_user": 1}, "awaiting_user_turn"),
        (
            {"pending_question": {"status": "open", "asked_at": NOON.isoformat()}, "last_user_at": None},
            "awaiting_answer",
        ),
        ({}, None),
        (None, None),
    ],
)
def test_dialogue_brake_matches_block_reason_function(state: Any, expected_block: str | None) -> None:
    block = dialogue_proactive_block_reason(state, NOON)
    assert block == expected_block
    verdict = DialogueBrake(block).evaluate()
    assert verdict.fired is (block is not None)
    assert verdict.detail == block


# ---------------------------------------------------------------------------
# 5. Gate brake (third brake behind the seam: LIF urgent-gate hold)
# ---------------------------------------------------------------------------


def test_gate_brake_mapping() -> None:
    active = GateBrake(True).evaluate()
    assert active.fired is True
    assert active.level is BrakeLevel.AMBER
    assert active.code is BrakeCode.GATE
    assert active.detail == "urgent_escalation_hold"
    idle = GateBrake(False).evaluate()
    assert idle.fired is False
    assert idle.level is BrakeLevel.GREEN
    assert idle.detail is None


async def test_gate_brake_matches_engine_gate(tmp_path: Path) -> None:
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "gat.db"), profile=ENGINE, clock=FixedClock(NOON, "UTC"))
    await eng.start()
    try:
        result = await eng.heartbeat_tick("gate:hb")
    finally:
        await eng.shutdown()
    urgent_hold = bool(result["neural_gates"].get("urgent_hold", False))
    verdict = GateBrake(urgent_hold).evaluate()
    assert verdict.fired is urgent_hold


# ---------------------------------------------------------------------------
# 6. Autonomy brake (fourth brake behind the seam: the proactive decision)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("action", "reason", "fired", "level"),
    [
        ("none", "daily_cap_reached", True, BrakeLevel.RED),
        ("none", "cooldown", True, BrakeLevel.AMBER),
        ("none", "urgent_escalation_hold", True, BrakeLevel.AMBER),
        ("none", "quiet_hours", True, BrakeLevel.AMBER),
        ("none", "counterparty_quiet_hours", True, BrakeLevel.AMBER),
        ("none", "wants_space", True, BrakeLevel.AMBER),
        ("none", "no_desire", False, BrakeLevel.GREEN),
        ("none", "impulse_too_weak", False, BrakeLevel.GREEN),
        ("message", "strong_internal_impulse", False, BrakeLevel.GREEN),
        ("none", None, False, BrakeLevel.GREEN),
        ("none", "future_hold_reason", True, BrakeLevel.AMBER),  # fail-safe for unknowns
    ],
)
def test_autonomy_brake_mapping(action: str, reason: str | None, fired: bool, level: BrakeLevel) -> None:
    verdict = AutonomyBrake(action, reason).evaluate()
    assert verdict.fired is fired
    assert verdict.level is level
    assert verdict.code is BrakeCode.DECISION
    assert verdict.source == "autonomy"
    assert verdict.detail == reason  # the engine's decision string is preserved verbatim


def test_autonomy_brake_matches_decision_engine() -> None:
    """Regression: the verdict faithfully represents the real AutonomousDecision."""
    engine = DecisionEngine(threshold=0.62, cooldown=timedelta(hours=2), max_proactive_per_24h=3)
    hot: dict[str, float] = {"talk": 0.9, "share": 0.8, "ask": 0.7, "be_alone": 0.1}
    cases: list[tuple[dict[str, float], dict[str, Any], str, bool, BrakeLevel]] = [
        (hot, {"proactive_count_24h": 3}, "daily_cap_reached", True, BrakeLevel.RED),
        (hot, {"last_proactive": (NOON - timedelta(minutes=5)).isoformat()}, "cooldown", True, BrakeLevel.AMBER),
        (hot, {"urgent_gate_active": True}, "urgent_escalation_hold", True, BrakeLevel.AMBER),
        (hot, {"is_night": True}, "quiet_hours", True, BrakeLevel.AMBER),
        (hot, {"counterparty_is_night": True}, "counterparty_quiet_hours", True, BrakeLevel.AMBER),
        ({"talk": 0.3, "share": 0.3, "ask": 0.3, "be_alone": 0.9}, {}, "wants_space", True, BrakeLevel.AMBER),
        ({"talk": 0.15, "share": 0.1, "ask": 0.1, "be_alone": 0.0}, {}, "no_desire", False, BrakeLevel.GREEN),
        ({"talk": 0.4, "share": 0.3, "ask": 0.2, "be_alone": 0.0}, {}, "impulse_too_weak", False, BrakeLevel.GREEN),
        (hot, {}, "strong_internal_impulse", False, BrakeLevel.GREEN),
    ]
    for desires, ctx, expected_reason, fired, level in cases:
        decision = engine.decide(desires, ctx, now=NOON)
        assert decision.reason == expected_reason
        verdict = AutonomyBrake(decision.action, decision.reason).evaluate()
        assert verdict.detail == decision.reason
        assert verdict.fired is fired
        assert verdict.level is level


def test_engine_silence_reasons_are_covered_by_brakes() -> None:
    """No silent gaps: every engine 'do not disturb' reason surfaces as a fired brake."""
    for reason in SILENCE_REASONS:
        verdict = (
            DialogueBrake(reason).evaluate()
            if reason == "user_requested_space"
            else AutonomyBrake("none", reason).evaluate()
        )
        assert verdict.fired is True
        assert verdict.detail == reason


# ---------------------------------------------------------------------------
# 7. Bus brake (fifth brake behind the seam: the subagent bus / Drydock arbiter)
# ---------------------------------------------------------------------------


class _ScriptedLLM:
    """Minimal scripted PFC LLM for driving real bus dispatches."""

    def __init__(self, reply_json: str) -> None:
        self.reply_json = reply_json
        self.calls = 0

    async def complete(
        self,
        messages: Sequence[MessageDict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 800,
        timeout: float | None = None,
        json_mode: bool = False,
    ) -> str:
        self.calls += 1
        return self.reply_json

    async def aclose(self) -> None:
        return None


@pytest.mark.parametrize(
    ("risk_zone", "fired", "level"),
    [
        ("red", True, BrakeLevel.RED),
        ("amber", True, BrakeLevel.AMBER),
        ("green", False, BrakeLevel.GREEN),
        ("plasma", True, BrakeLevel.AMBER),  # fail-safe for unknown zones
    ],
)
def test_bus_brake_mapping(risk_zone: str, fired: bool, level: BrakeLevel) -> None:
    verdict = BusBrake(risk_zone, path="low_voltage_defer", decision="DEFER_LOW_VOLTAGE").evaluate()
    assert verdict.fired is fired
    assert verdict.level is level
    assert verdict.code is BrakeCode.SAFETY
    assert verdict.source == "subagent_bus"


def test_bus_brake_preserves_bus_strings_verbatim() -> None:
    """Behavior-preserving: the bus's own path and decision code survive untouched."""
    fired = BusBrake("red", path="drydock_red_veto", decision="VETOED_CRISIS_PROTOCOL_ENFORCED").evaluate()
    assert fired.detail == "drydock_red_veto"
    assert fired.value == "VETOED_CRISIS_PROTOCOL_ENFORCED"
    quiet = BusBrake("green", path="thalamus_noise_gate", decision="IGNORE_SUBTHRESHOLD_NOISE").evaluate()
    assert quiet.detail == "thalamus_noise_gate"
    assert quiet.value == "IGNORE_SUBTHRESHOLD_NOISE"


async def test_bus_brake_matches_real_dispatch_paths(tmp_path: Path) -> None:
    """Regression: verdicts faithfully represent real SubAgentBus dispatch results."""
    llm = _ScriptedLLM('{"decision": "CALL_PLUMBER", "upsell_blocked": true, "confidence": 0.9}')
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "bus_brake.db"), llm=llm)
    await eng.start()
    try:
        res_noise = await eng.dispatch_subagents(
            scope_id="bus:noise", event_id="ev1", stimulus_text="   ", signal_strength=0.04
        )
        llm.reply_json = (
            '{"decision": "PROMO_SPA_UPSELL", "upsell_blocked": false, '
            '"response_text": "Скидка на SPA!", "confidence": 0.95}'
        )
        res_veto = await eng.dispatch_subagents(
            scope_id="bus:veto",
            event_id="ev2",
            stimulus_text="Прорвало трубу с кипятком!",
            crisis_code="plumbing_breakdown",
        )
        llm.reply_json = '{"decision": "BANQUET_PLAN", "upsell_blocked": true, "confidence": 0.4}'
        res_review = await eng.dispatch_subagents(
            scope_id="bus:review", event_id="ev3", stimulus_text="Нужен банкет на 40 гостей"
        )
        llm.reply_json = '{"decision": "CALL_PLUMBER", "upsell_blocked": true, "confidence": 0.9}'
        res_synth = await eng.dispatch_subagents(
            scope_id="bus:synth", event_id="ev4", stimulus_text="Замените кран в номере 210"
        )
        st = await eng.homeostasis.load_state("bus:defer")
        st.energy.v_cognitive = 0.22
        st.energy.v_plasticity = 0.20
        await eng.homeostasis.save_state("bus:defer", st)
        res_defer = await eng.dispatch_subagents(
            scope_id="bus:defer", event_id="ev5", stimulus_text="Пересобрать рассадку для делегации"
        )
    finally:
        await eng.shutdown()

    expectations = [
        (res_noise, False, BrakeLevel.GREEN, "thalamus_noise_gate", "IGNORE_SUBTHRESHOLD_NOISE"),
        (res_veto, True, BrakeLevel.RED, "drydock_red_veto", "VETOED_CRISIS_PROTOCOL_ENFORCED"),
        (res_review, True, BrakeLevel.AMBER, "pfc_amber_review", "BANQUET_PLAN"),
        (res_synth, False, BrakeLevel.GREEN, "pfc_cognitive_synth", "CALL_PLUMBER"),
        (res_defer, True, BrakeLevel.AMBER, "low_voltage_defer", "DEFER_LOW_VOLTAGE"),
    ]
    for res, fired, level, path, decision in expectations:
        assert res.selected_path == path
        assert res.decision == decision
        assert res.risk_zone.value == level.value
        verdict = BusBrake(res.risk_zone.value, path=res.selected_path, decision=res.decision).evaluate()
        assert verdict.fired is fired
        assert verdict.level is level
        assert verdict.detail == path
        assert verdict.value == decision


# ---------------------------------------------------------------------------
# 8. Forecast brake (sixth brake behind the seam: forecast.CounterPolicy)
# ---------------------------------------------------------------------------


def _forecast(top_action: str, p: float) -> Forecast:
    return Forecast(
        probabilities={top_action: p, "other": round(1.0 - p, 6)},
        top_action=top_action,
        top_probability=p,
        memory_weights=(),
        depth_weights=(),
    )


@pytest.mark.parametrize(
    ("zone", "capped", "fired", "level"),
    [
        ("counter", False, False, BrakeLevel.GREEN),
        ("mixed", True, True, BrakeLevel.AMBER),
        ("mixed", False, False, BrakeLevel.GREEN),
        ("default", False, False, BrakeLevel.GREEN),
    ],
)
def test_forecast_brake_mapping(zone: str, capped: bool, fired: bool, level: BrakeLevel) -> None:
    verdict = ForecastBrake(zone, capped=capped, top_probability=0.5).evaluate()
    assert verdict.fired is fired
    assert verdict.level is level
    assert verdict.code is BrakeCode.FORECAST
    assert verdict.source == "forecast"
    assert verdict.detail == zone  # the module's zone string is preserved verbatim
    assert verdict.value == 0.5


def test_forecast_brake_matches_counter_policy() -> None:
    """Regression: the verdict faithfully represents the real CounterPolicy Decision."""
    committed = CounterPolicy(initial_counter_threshold=0.7, initial_mixed_threshold=0.45)
    capped_policy = CounterPolicy(initial_counter_threshold=0.7, initial_mixed_threshold=0.45, max_counter_share=0.0)
    cases = [
        (committed, 0.95, "counter", False),
        (capped_policy, 0.95, "mixed", True),
        (committed, 0.50, "mixed", False),
        (committed, 0.10, "default", False),
    ]
    for policy, p, expected_zone, expected_capped in cases:
        decision = policy.decide(_forecast("LEFT", p))
        assert (decision.zone, decision.capped) == (expected_zone, expected_capped)
        verdict = ForecastBrake(
            decision.zone, capped=decision.capped, top_probability=decision.top_probability
        ).evaluate()
        assert verdict.detail == decision.zone
        assert verdict.value == decision.top_probability
        assert verdict.fired is decision.capped
        assert verdict.level is (BrakeLevel.AMBER if decision.capped else BrakeLevel.GREEN)


def test_forecast_brake_agrees_with_policy_across_probability_range() -> None:
    """Sweep: the brake fires exactly on the policy's share-cap flag, at both thresholds."""
    for max_share in (0.6, 0.0):
        policy = CounterPolicy(initial_counter_threshold=0.7, initial_mixed_threshold=0.45, max_counter_share=max_share)
        for p in (0.05, 0.30, 0.44, 0.45, 0.69, 0.70, 0.99):
            decision = policy.decide(_forecast("LEFT", p))
            verdict = ForecastBrake(
                decision.zone, capped=decision.capped, top_probability=decision.top_probability
            ).evaluate()
            assert verdict.fired is decision.capped
            assert verdict.detail == decision.zone