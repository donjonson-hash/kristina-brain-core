"""Governor runtime behind the tenant flag (ADR-0008 step 2).

The §11 ladder runs in the engine behind ``profile.governor_in_decisions``
(default OFF -- zero change to existing decisions): explicit drift events in,
the composed ladder x brake-floor decision out (``heartbeat_tick`` ->
``governor_decision``), with the responsiveness/ACI loop and the guidance
channel. Only agents/NPC -- the flag lives on the persona profile.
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
from kristina_brain.profile import PersonaProfile

NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
NIGHT = datetime(2026, 12, 1, 3, 0, tzinfo=UTC)
BASE = dataclasses.replace(KRISTINA_FIXTURE, timezone="UTC")
GOV = dataclasses.replace(BASE, governor_in_decisions=True, governor_axes=("attachment", "impulsivity"))
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


async def _engine(tmp_path: Path, profile: Any = BASE, at: datetime = NOON) -> BrainEngine:
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "gov_rt.db"), profile=profile, clock=FixedClock(at, "UTC"))
    await eng.start()
    return eng


# ---------------------------------------------------------------------------
# 1. Profile: the tenant flag and its fixed axis schema
# ---------------------------------------------------------------------------


def test_profile_rejects_flag_without_axes() -> None:
    with pytest.raises(ValueError, match="governor_axes"):
        PersonaProfile(persona_id="p", display_name="P", governor_in_decisions=True)


def test_profile_rejects_bad_axes() -> None:
    with pytest.raises(ValueError, match="unique"):
        PersonaProfile(persona_id="p", display_name="P", governor_axes=("a", "a"))
    with pytest.raises(ValueError, match="non-empty"):
        PersonaProfile(persona_id="p", display_name="P", governor_axes=("", "b"))


# ---------------------------------------------------------------------------
# 2. Flag off by default: no governor decision, APIs reject loudly
# ---------------------------------------------------------------------------


async def test_flag_off_by_default(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        result = await eng.heartbeat_tick("rt:off")
    finally:
        await eng.shutdown()
    assert result["governor_decision"] is None


async def test_flag_off_rejects_governor_apis(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="disabled"):
            await eng.apply_drift_event("rt:off", {"attachment": 0.5})
        with pytest.raises(RuntimeError, match="disabled"):
            await eng.record_governor_feedback("rt:off", improved=True)
        with pytest.raises(RuntimeError, match="disabled"):
            await eng.request_governor_guidance("rt:off")
    finally:
        await eng.shutdown()


# ---------------------------------------------------------------------------
# 3. Flag on: the ladder decision surfaces in heartbeat
# ---------------------------------------------------------------------------


async def test_flag_on_surfaces_ladder_decision(tmp_path: Path) -> None:
    eng = await _engine(tmp_path, GOV)
    try:
        result = await eng.heartbeat_tick("rt:on")
    finally:
        await eng.shutdown()
    gd = result["governor_decision"]
    assert gd["intervention"] == "none"
    assert gd["drift"] == 0.0
    assert gd["axis"] in ("attachment", "impulsivity")
    assert gd["max_tokens"] == 1024  # §11: NONE and HINT get the full budget
    assert gd["hint"] is None
    assert _HEX64.match(gd["receipt_sha256"])


async def test_flag_on_does_not_change_effective_decision(tmp_path: Path) -> None:
    """The ladder adds operating constraints -- it can only HOLD a send (PAUSE), never create one."""
    eng = await _engine(tmp_path, GOV)
    try:
        result = await eng.heartbeat_tick("rt:pin")
    finally:
        await eng.shutdown()
    assert result["effective_decision"] == {
        "action": "none",
        "intention": "ask",
        "score": 0.4246,
        "reason": "impulse_too_weak",
        "policy_mode": "baseline_fast_only",
    }


async def test_pause_intervention_holds_proactive_send(tmp_path: Path) -> None:
    """§11 PAUSE = the agent is suspended: it does not reach out first."""
    eng = await _engine(tmp_path, dataclasses.replace(GOV, proactive_threshold=0.25))
    try:
        await eng.apply_drift_event("rt:pause", {"attachment": 0.70})  # ladder: PAUSE
        result = await eng.heartbeat_tick("rt:pause", commit_proactive_send=True)
    finally:
        await eng.shutdown()
    assert result["governor_decision"]["intervention"] == "pause"
    assert result["effective_decision"] == {
        "action": "none",
        "intention": None,
        "score": 0.0,
        "reason": "governor_pause",
        "policy_mode": "baseline_fast_only",
    }


async def test_pause_policy_leaves_already_held_decisions_untouched(tmp_path: Path) -> None:
    """The policy only holds a pending send -- a held decision keeps its own reason."""
    eng = await _engine(tmp_path, dataclasses.replace(GOV, proactive_threshold=0.62))
    try:
        await eng.apply_drift_event("rt:held", {"attachment": 0.70})  # ladder: PAUSE
        result = await eng.heartbeat_tick("rt:held", commit_proactive_send=True)
    finally:
        await eng.shutdown()
    assert result["governor_decision"]["intervention"] == "pause"
    assert result["effective_decision"]["action"] == "none"
    assert result["effective_decision"]["reason"] == "impulse_too_weak"  # not governor_pause


# ---------------------------------------------------------------------------
# 4. Explicit drift events escalate the ladder (§11 thresholds at ρ=0.5)
# ---------------------------------------------------------------------------


async def test_drift_events_escalate_the_ladder(tmp_path: Path) -> None:
    eng = await _engine(tmp_path, GOV)
    try:
        # T(x) = x·(0.5+0.5ρ), ρ=0.5 → t_throttle=0.525, t_pause=0.66.
        await eng.apply_drift_event("rt:esc", {"attachment": 0.50})
        assert (await eng.heartbeat_tick("rt:esc"))["governor_decision"]["intervention"] == "hint"
        await eng.apply_drift_event("rt:esc", {"attachment": 0.05})  # peak 0.55
        assert (await eng.heartbeat_tick("rt:esc"))["governor_decision"]["intervention"] == "throttle"
        await eng.apply_drift_event("rt:esc", {"attachment": 0.15})  # peak 0.70
        decision = (await eng.heartbeat_tick("rt:esc"))["governor_decision"]
        assert decision["intervention"] == "pause"
        assert decision["axis"] == "attachment"
        assert decision["drift"] == 0.7
        assert decision["max_tokens"] == 128  # §11 PAUSE budget
        assert decision["allowed_tools"] == []
    finally:
        await eng.shutdown()


async def test_apply_drift_event_validation(tmp_path: Path) -> None:
    eng = await _engine(tmp_path, GOV)
    try:
        with pytest.raises(ValueError, match="must not be empty"):
            await eng.apply_drift_event("rt:val", {})
        with pytest.raises(ValueError, match="unknown drift axis"):
            await eng.apply_drift_event("rt:val", {"greed": 0.5})
        with pytest.raises(ValueError, match="finite"):
            await eng.apply_drift_event("rt:val", {"attachment": float("nan")})
    finally:
        await eng.shutdown()


# ---------------------------------------------------------------------------
# 5. Composition: the brake-zone floor reaches the governor decision
# ---------------------------------------------------------------------------


async def test_brake_floor_composes_into_governor_decision(tmp_path: Path) -> None:
    """At night the autonomy brake is AMBER → THROTTLE floor even at zero drift."""
    eng = await _engine(tmp_path, GOV, at=NIGHT)
    try:
        gd = (await eng.heartbeat_tick("rt:night"))["governor_decision"]
    finally:
        await eng.shutdown()
    assert gd["drift"] == 0.0  # ladder alone would say none
    assert gd["intervention"] == "throttle"  # AMBER brake floor
    assert gd["max_tokens"] == 320
    assert gd["allowed_tools"] != []  # §11: throttled (restricted) tools, not empty


# ---------------------------------------------------------------------------
# 6. Responsiveness loop: feedback tightens, guidance reopens the hint channel
# ---------------------------------------------------------------------------


async def test_feedback_non_receptive_escalates_and_guidance_reopens(tmp_path: Path) -> None:
    eng = await _engine(tmp_path, GOV)
    try:
        await eng.apply_drift_event("rt:fb", {"impulsivity": 0.50})  # receptive → hint
        assert (await eng.heartbeat_tick("rt:fb"))["governor_decision"]["intervention"] == "hint"
        await eng.record_governor_feedback("rt:fb", improved=False)  # ρ 0.5 → 0.45 < r_min
        assert (await eng.heartbeat_tick("rt:fb"))["governor_decision"]["intervention"] == "throttle"
        await eng.request_governor_guidance("rt:fb")  # explicit opt-in reopens the channel
        assert (await eng.heartbeat_tick("rt:fb"))["governor_decision"]["intervention"] == "hint"
    finally:
        await eng.shutdown()


# ---------------------------------------------------------------------------
# 7. Persistence: drift and responsiveness survive an engine restart
# ---------------------------------------------------------------------------


async def test_governor_state_survives_engine_restart(tmp_path: Path) -> None:
    db = tmp_path / "restart.db"
    eng = BrainEngine(AsyncSQLiteStateStore(db), profile=GOV, clock=FixedClock(NOON, "UTC"))
    await eng.start()
    await eng.apply_drift_event("rt:persist", {"attachment": 0.50})
    await eng.record_governor_feedback("rt:persist", improved=False)  # ρ 0.5 → 0.45 (non-receptive)
    assert (await eng.heartbeat_tick("rt:persist"))["governor_decision"]["intervention"] == "throttle"
    await eng.shutdown()

    # A fresh engine on the same store resumes exactly where the old one stopped.
    eng2 = BrainEngine(AsyncSQLiteStateStore(db), profile=GOV, clock=FixedClock(NOON, "UTC"))
    await eng2.start()
    try:
        gd = (await eng2.heartbeat_tick("rt:persist"))["governor_decision"]
    finally:
        await eng2.shutdown()
    assert gd["drift"] == 0.5  # the drift survived the restart
    assert gd["intervention"] == "throttle"  # and so did non-receptivity (hint needs ρ ≥ r_min)
