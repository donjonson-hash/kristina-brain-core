"""PR A of ADR-0003: the profile flows into every call instead of living in the engine.

Contract checked here: if ``profile_for`` gives one scope a different character,
everything profile-driven changes for that scope only — emotional baseline, timezone,
mode baselines, decision threshold, pacing, appraisal prompt — and nothing leaks to a
neighbouring scope. By default ``profile_for`` returns the engine's profile, so
existing behaviour is unchanged (the rest of the suite proves that).
"""

from __future__ import annotations

import dataclasses
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from persona_fixtures import KRISTINA_FIXTURE

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.appraisal import Appraisal, CognitiveAppraiser
from kristina_brain.profile import BigFiveTraits, ModeSpec, PersonaProfile

NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)

BASE = dataclasses.replace(KRISTINA_FIXTURE, timezone="UTC", proactive_threshold=0.05)
OTHER = dataclasses.replace(
    KRISTINA_FIXTURE,
    persona_id="grumpy_guard",
    display_name="Tor",
    timezone="Asia/Tokyo",
    locale_city_label="Tokyo",
    traits=BigFiveTraits(extraversion=0.1, neuroticism=0.9, openness=0.2, agreeableness=0.2, conscientiousness=0.9),
    proactive_threshold=1.0,  # never writes first
    pacing_min_delay_seconds=1.0,
    pacing_max_delay_seconds=2.0,
    custom_modes={"crisis_957": ModeSpec(baseline=0.5, half_life_hours=24.0)},
    appraisal_system_prompt="GUARD APPRAISAL PROMPT",
)


def _baseline_energy(p: PersonaProfile) -> float:
    return round(min(1.0, max(0.0, 0.55 + 0.15 * p.traits.extraversion)), 4)


async def _engine(tmp_path: Path) -> BrainEngine:
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "ppc.db"), profile=BASE, clock=FixedClock(NOON, "UTC"))
    await eng.start()
    calls: list[tuple[str, str | None]] = []

    async def profile_for(scope_id: str, *, affect_scope: str | None = None) -> PersonaProfile:
        calls.append((scope_id, affect_scope))
        return OTHER if scope_id.startswith("npc:other") else BASE

    eng.profile_for = profile_for  # type: ignore[method-assign]
    eng._calls = calls  # type: ignore[attr-defined]
    return eng


def _appraisal(reaction: str = "neutral", intensity: float = 0.0) -> Appraisal:
    return Appraisal(reaction=reaction, intensity=intensity, source_quote="", interest_action="keep", topic="", reflection="")


@pytest.mark.asyncio
async def test_default_profile_for_is_the_engine_profile(tmp_path: Path) -> None:
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "d.db"), profile=BASE, clock=FixedClock(NOON, "UTC"))
    await eng.start()
    try:
        assert await eng.profile_for("any:scope") is BASE
        assert await eng.profile_for("any:scope", affect_scope="soul") is BASE
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_emotional_baseline_and_timezone_follow_the_scope_profile(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        await eng.heartbeat_tick("npc:other")
        base = await eng.heartbeat_tick("npc:base")
        other_state = await eng.emotions.get_emotional_state("npc:other", profile=OTHER)
        assert other_state["timezone"] == "Asia/Tokyo"
        assert other_state["traits"]["extraversion"] == 0.1
        base_state = await eng.emotions.get_emotional_state("npc:base", profile=BASE)
        assert base_state["timezone"] == "UTC"
        assert other_state["state"]["anxiety"] > base_state["state"]["anxiety"]  # neuroticism 0.9 vs 0.4
        assert base["effective_decision"] is not None
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_decision_threshold_follows_the_scope_profile(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        base = await eng.heartbeat_tick("npc:base")
        other = await eng.heartbeat_tick("npc:other")
        assert base["effective_decision"]["action"] == "message"
        assert other["effective_decision"]["action"] == "none"
        assert other["effective_decision"]["reason"] in ("impulse_too_weak", "wants_space", "no_desire")
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_mode_baselines_follow_the_scope_profile(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        await eng.heartbeat_tick("npc:other")
        await eng.heartbeat_tick("npc:base")
        assert (await eng.store.load_modes("npc:other"))["crisis_957"]["baseline"] == pytest.approx(0.5)
        assert (await eng.store.load_modes("npc:base"))["crisis_957"]["baseline"] == pytest.approx(0.08)
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_pacing_follows_the_scope_profile(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        res = await eng.ingest_message(
            scope_id="npc:other", event_id=f"e-{uuid.uuid4().hex[:6]}", user_input="hi", explicit_appraisal=_appraisal()
        )
        assert 1.0 <= res["response_pacing"]["delay_seconds"] <= 2.0
        base = await eng.ingest_message(
            scope_id="npc:base", event_id=f"e-{uuid.uuid4().hex[:6]}", user_input="hi", explicit_appraisal=_appraisal()
        )
        assert base["response_pacing"]["delay_seconds"] >= BASE.pacing_min_delay_seconds
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_affect_scope_is_passed_to_profile_for(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        await eng.ingest_message(
            scope_id="npc:other:p:1", event_id="e1", user_input="hi", explicit_appraisal=_appraisal(),
            affect_scope="npc:other",
        )
        await eng.heartbeat_tick("npc:other:p:1", affect_scope="npc:other")
        calls: list[tuple[str, str | None]] = eng._calls  # type: ignore[attr-defined]
        assert ("npc:other:p:1", "npc:other") in calls
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_appraisal_prompt_follows_the_given_profile() -> None:
    sent: list[Any] = []

    class FakeLLM:
        async def complete(self, messages: Any, **_: Any) -> str:
            sent.append(messages)
            return (
                '{"reaction": "neutral", "intensity": 0.0, "source_quote": "", "interest_action": "keep",'
                ' "topic": "", "reflection": ""}'
            )

        async def aclose(self) -> None:
            return None

    appraiser = CognitiveAppraiser(FakeLLM(), profile=BASE, clock=FixedClock(NOON, "UTC"))  # type: ignore[arg-type]
    await appraiser.assess_event("hello", profile=OTHER)
    assert sent[-1][0]["content"] == "GUARD APPRAISAL PROMPT"
    assert "Asia/Tokyo" in sent[-1][1]["content"]
    await appraiser.assess_event("hello")
    assert sent[-1][0]["content"] == BASE.appraisal_system_prompt


@pytest.mark.asyncio
async def test_custom_appraisers_without_a_profile_argument_keep_working(tmp_path: Path) -> None:
    """Products plug in their own appraiser (e.g. the companion bot); its old signature must still work."""
    seen: list[str] = []

    class LegacyAppraiser:
        async def assess_event(self, user_input: str, *, history: Any = ()) -> Appraisal:
            seen.append(user_input)
            return Appraisal(
                reaction="warmth", intensity=0.5, source_quote="hi", interest_action="keep", topic="", reflection=""
            )

    eng = await _engine(tmp_path)
    eng.appraiser = LegacyAppraiser()  # type: ignore[assignment]
    try:
        base = await eng.ingest_message(scope_id="npc:base", event_id="b1", user_input="hi")
        other = await eng.ingest_message(scope_id="npc:other", event_id="o1", user_input="hi")
        assert base["appraisal"]["reaction"] == "warmth"
        assert other["appraisal"]["reaction"] == "warmth"
        assert seen == ["hi", "hi"]
    finally:
        await eng.shutdown()
