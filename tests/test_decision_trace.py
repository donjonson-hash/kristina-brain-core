"""Step 0 decision trace (ADR-0008) + the collect_brakes wiring into engine decisions.

Regression-oriented: the governance block is purely additive, so these tests assert
it is well-formed and deterministic AND that the pre-existing result keys are still
present (behavior unchanged). The decision pins in the "before/after" section were
captured from the engine BEFORE the collect_brakes wiring and must stay identical
after it. The two heartbeat scores reflect the later removal of the contact-gap bonus.
"""

from __future__ import annotations

import dataclasses
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from persona_fixtures import KRISTINA_FIXTURE

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.appraisal import Appraisal
from kristina_brain.governor import BrakeSignal, governance_trace

NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
ENGINE = dataclasses.replace(KRISTINA_FIXTURE, timezone="UTC")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


async def _engine(tmp_path: Path) -> BrainEngine:
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "gov.db"), profile=ENGINE, clock=FixedClock(NOON, "UTC"))
    await eng.start()
    return eng


def _neutral() -> Appraisal:
    return Appraisal(reaction="neutral", intensity=0.0, source_quote="", interest_action="keep", topic="", reflection="")


# ---------------------------------------------------------------------------
# Pure governance_trace
# ---------------------------------------------------------------------------


def test_governance_trace_shape_and_fired_subset() -> None:
    brakes = [
        BrakeSignal("homeostasis", True, reason="gaba_brake"),
        BrakeSignal("dialogue_block", False, reason=None),
        BrakeSignal("neural_gate_urgent", True, value=True),
    ]
    trace = governance_trace(surface="heartbeat", decision_reason="quiet_hours", brakes=brakes)
    assert trace["surface"] == "heartbeat"
    assert trace["decision_reason"] == "quiet_hours"
    assert len(trace["brakes"]) == 3
    fired = trace["fired"]
    assert [b["source"] for b in fired] == ["homeostasis", "neural_gate_urgent"]
    assert _HEX64.match(trace["receipt_sha256"])


def test_governance_trace_receipt_deterministic() -> None:
    def build() -> dict[str, Any]:
        return governance_trace(
            surface="ingest",
            decision_reason=None,
            brakes=[BrakeSignal("idempotency", True, reason="duplicate")],
        )

    assert build()["receipt_sha256"] == build()["receipt_sha256"]


# ---------------------------------------------------------------------------
# Engine: heartbeat_tick / ingest_message return a governance block
# ---------------------------------------------------------------------------

_HEARTBEAT_KEYS = {
    "scope_id",
    "effective_decision",
    "world_clock",
    "silence_reason",
    "shadow_comparison",
    "fast_state_for_llm",
    "mood",
    "homeostasis",
    "fatigue",
    "learning",
    "neural_gates",
    "homeostatic_drive",
}

_INGEST_KEYS = {
    "scope_id",
    "event_id",
    "event_applied",
    "mode_event_applied",
    "appraisal",
    "fast_state",
    "neural_pulse",
    "response_pacing",
    "world_anchor",
    "dialogue_state",
    "scheduled_intention_id",
    "dominant_modes",
    "homeostasis",
    "fatigue",
}


async def test_heartbeat_governance_additive(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        result = await eng.heartbeat_tick("gov:hb")
    finally:
        await eng.shutdown()
    # Regression: every pre-existing key survives.
    assert _HEARTBEAT_KEYS <= set(result)
    gov = result["governance"]
    assert gov["surface"] == "heartbeat"
    assert _HEX64.match(gov["receipt_sha256"])
    assert isinstance(gov["brakes"], list) and gov["brakes"]
    for entry in gov["brakes"]:
        assert set(entry) == {"source", "fired", "reason", "value"}


async def test_ingest_governance_additive(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        result = await eng.ingest_message(
            scope_id="gov:ingest", event_id="e1", user_input="hi", explicit_appraisal=_neutral()
        )
    finally:
        await eng.shutdown()
    assert _INGEST_KEYS <= set(result)
    gov = result["governance"]
    assert gov["surface"] == "ingest"
    assert _HEX64.match(gov["receipt_sha256"])


async def test_ingest_duplicate_governance(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        first = await eng.ingest_message(
            scope_id="gov:dup", event_id="e1", user_input="hi", explicit_appraisal=_neutral()
        )
        second = await eng.ingest_message(
            scope_id="gov:dup", event_id="e1", user_input="hi", explicit_appraisal=_neutral()
        )
    finally:
        await eng.shutdown()
    assert second["duplicate"] is True
    assert second["governance"]["decision_reason"] == "duplicate"
    assert first["governance"]["surface"] == "ingest"


async def test_heartbeat_receipt_deterministic_across_engines(tmp_path: Path) -> None:
    async def one(db: Path) -> str:
        eng = BrainEngine(AsyncSQLiteStateStore(db), profile=ENGINE, clock=FixedClock(NOON, "UTC"))
        await eng.start()
        try:
            return (await eng.heartbeat_tick("gov:det"))["governance"]["receipt_sha256"]
        finally:
            await eng.shutdown()

    a = await one(tmp_path / "a.db")
    b = await one(tmp_path / "b.db")
    assert a == b


# ---------------------------------------------------------------------------
# Decisions pinned before/after the collect_brakes wiring (behavior-preserving)
# ---------------------------------------------------------------------------

_LOW_TH = dataclasses.replace(ENGINE, proactive_threshold=0.25)
_HOMEOSTATIC = dataclasses.replace(ENGINE, homeostasis_in_decisions=True)
NIGHT = datetime(2026, 12, 1, 3, 0, tzinfo=UTC)


async def _heartbeat_snapshot(
    tmp_path: Path,
    *,
    profile: Any = ENGINE,
    at: datetime = NOON,
    scope: str = "pin:hb",
    seed_pause_hours: float | None = None,
    starve_cognitive: bool = False,
) -> dict[str, Any]:
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "pin.db"), profile=profile, clock=FixedClock(at, "UTC"))
    await eng.start()
    try:
        if seed_pause_hours is not None:
            await eng.record_assistant_reply(
                scope_id=scope, reply_id="r1", reply_text="Пока!", pause_hours=seed_pause_hours
            )
        if starve_cognitive:
            st = await eng.homeostasis.load_state(scope)
            st.energy.v_cognitive = 0.22
            st.energy.v_plasticity = 0.20
            await eng.homeostasis.save_state(scope, st)
        return await eng.heartbeat_tick(scope)
    finally:
        await eng.shutdown()


def _decision_of(result: dict[str, Any]) -> dict[str, Any]:
    return {"effective_decision": result["effective_decision"], "silence_reason": result["silence_reason"]}


async def test_heartbeat_decision_pinned_baseline(tmp_path: Path) -> None:
    result = await _heartbeat_snapshot(tmp_path)
    assert _decision_of(result) == {
        "effective_decision": {
            "action": "none",
            "intention": "ask",
            "score": 0.4198,
            "reason": "impulse_too_weak",
            "policy_mode": "baseline_fast_only",
        },
        "silence_reason": "",
    }


async def test_heartbeat_decision_pinned_low_threshold_message(tmp_path: Path) -> None:
    result = await _heartbeat_snapshot(tmp_path, profile=_LOW_TH)
    assert _decision_of(result) == {
        "effective_decision": {
            "action": "message",
            "intention": "ask",
            "score": 0.4198,
            "reason": "strong_internal_impulse",
            "policy_mode": "baseline_fast_only",
        },
        "silence_reason": "",
    }


async def test_heartbeat_decision_pinned_dialogue_block_overrides_message(tmp_path: Path) -> None:
    result = await _heartbeat_snapshot(tmp_path, profile=_LOW_TH, seed_pause_hours=2.0)
    assert _decision_of(result) == {
        "effective_decision": {
            "action": "none",
            "intention": None,
            "score": 0.0,
            "reason": "user_requested_space",
            "policy_mode": "baseline_fast_only",
        },
        "silence_reason": "user_requested_space",
    }


async def test_heartbeat_decision_pinned_quiet_hours(tmp_path: Path) -> None:
    result = await _heartbeat_snapshot(tmp_path, at=NIGHT)
    assert _decision_of(result) == {
        "effective_decision": {
            "action": "none",
            "intention": None,
            "score": 0.0,
            "reason": "quiet_hours",
            "policy_mode": "baseline_fast_only",
        },
        "silence_reason": "quiet_hours",
    }


async def test_heartbeat_decision_pinned_homeostatic_biorobot(tmp_path: Path) -> None:
    result = await _heartbeat_snapshot(tmp_path, profile=_HOMEOSTATIC, starve_cognitive=True)
    assert result["homeostatic_drive"]["hold_reason"] == "homeostatic_biorobot"
    assert _decision_of(result) == {
        "effective_decision": {
            "action": "none",
            "intention": None,
            "score": 0.0,
            "reason": "homeostatic_biorobot",
            "policy_mode": "baseline_fast_only",
        },
        "silence_reason": "",
    }


async def test_ingest_decisions_pinned(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        first = await eng.ingest_message(
            scope_id="pin:ing", event_id="e1", user_input="hi", explicit_appraisal=_neutral()
        )
        second = await eng.ingest_message(
            scope_id="pin:ing", event_id="e1", user_input="hi", explicit_appraisal=_neutral()
        )
    finally:
        await eng.shutdown()
    assert first["event_applied"] is True
    assert "duplicate" not in first
    assert second["event_applied"] is False
    assert second["duplicate"] is True


# ---------------------------------------------------------------------------
# Unified brake summary in the governance block (the wiring itself)
# ---------------------------------------------------------------------------


def _summary_of(result: dict[str, Any]) -> dict[str, Any]:
    return result["governance"]["brake_summary"]


@pytest.mark.parametrize(
    ("kwargs", "dominant"),
    [
        ({}, "green"),
        ({"profile": _LOW_TH}, "green"),
        ({"profile": _LOW_TH, "seed_pause_hours": 2.0}, "red"),
        ({"at": NIGHT}, "amber"),
        ({"profile": _HOMEOSTATIC, "starve_cognitive": True}, "red"),
    ],
)
async def test_heartbeat_brake_summary_dominant_level(
    tmp_path: Path, kwargs: dict[str, Any], dominant: str
) -> None:
    result = await _heartbeat_snapshot(tmp_path, **kwargs)
    summary = _summary_of(result)
    assert summary["dominant_level"] == dominant
    assert {v["source"] for v in summary["verdicts"]} == {"homeostasis", "dialogue", "neuro", "autonomy"}
    assert _HEX64.match(summary["receipt_sha256"])


async def test_heartbeat_brake_summary_carries_module_reasons_verbatim(tmp_path: Path) -> None:
    """The summary carries each module's own decision string, unmodified."""
    blocked = _summary_of(
        await _heartbeat_snapshot(tmp_path, profile=_LOW_TH, seed_pause_hours=2.0, scope="pin:blocked")
    )
    by_source = {v["source"]: v for v in blocked["verdicts"]}
    assert by_source["dialogue"]["detail"] == "user_requested_space"
    assert by_source["dialogue"]["level"] == "red"
    assert by_source["autonomy"]["detail"] == "user_requested_space"

    night = _summary_of(await _heartbeat_snapshot(tmp_path, at=NIGHT, scope="pin:night"))
    assert {v["source"]: v["detail"] for v in night["verdicts"] if v["fired"]} == {"autonomy": "quiet_hours"}

    starved = _summary_of(
        await _heartbeat_snapshot(tmp_path, profile=_HOMEOSTATIC, starve_cognitive=True, scope="pin:starved")
    )
    homeo = {v["source"]: v for v in starved["verdicts"]}["homeostasis"]
    assert homeo["detail"] == "homeostatic_biorobot"
    assert homeo["level"] == "red"
    assert homeo["value"] == 0.15


async def test_ingest_brake_summary_is_empty_green(tmp_path: Path) -> None:
    """No module brake constrains event application (ADR-0006) -- honestly empty."""
    eng = await _engine(tmp_path)
    try:
        first = await eng.ingest_message(
            scope_id="pin:sum", event_id="e1", user_input="hi", explicit_appraisal=_neutral()
        )
        second = await eng.ingest_message(
            scope_id="pin:sum", event_id="e1", user_input="hi", explicit_appraisal=_neutral()
        )
    finally:
        await eng.shutdown()
    for result in (first, second):
        summary = _summary_of(result)
        assert summary["verdicts"] == []
        assert summary["active"] == []
        assert summary["dominant_level"] == "green"
        assert _HEX64.match(summary["receipt_sha256"])
