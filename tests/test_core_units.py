"""B.5.2 (п.3): юнит-тесты модулей emotions / modes / appraisal / dialogue /
world / intentions — точечные контракты на уровне модулей, дополнение к
интеграционным тестам engine и audit."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from kristina_brain import AsyncSQLiteStateStore, FixedClock
from kristina_brain.appraisal import Appraisal, CognitiveAppraiser
from kristina_brain.dialogue import (
    apply_assistant_turn,
    apply_user_turn,
    dialogue_proactive_block_reason,
    empty_dialogue_state,
    is_repeated_question,
)
from kristina_brain.emotions import AsyncEmotionalCore, EmotionalEvent
from kristina_brain.intentions import DurableIntentionEngine
from kristina_brain.llm_provider import LLMProviderError, MessageDict
from kristina_brain.modes import AsyncOrganismModes
from kristina_brain.world import (
    WorldStateAnchor,
    is_hour_in_window,
    resolve_iana_timezone,
)


class _StubLLM:
    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply

    async def complete(
        self,
        messages: list[MessageDict] | Any,
        *,
        temperature: float = 0.7,
        max_tokens: int = 800,
        timeout: float | None = None,
        json_mode: bool = False,
    ) -> str:
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    async def aclose(self) -> None:
        return None


# ---------------------------------------------------------------- emotions --

def test_emotional_event_from_message_deterministic_and_validated() -> None:
    a = EmotionalEvent.from_message("tg:1", "ev-1", "привет")
    b = EmotionalEvent.from_message("tg:1", "ev-1", "привет")
    assert a == b
    assert a.input_sha256 == b.input_sha256
    with pytest.raises(ValueError):
        EmotionalEvent.from_message("", "ev-1", "привет")
    with pytest.raises(ValueError):
        EmotionalEvent.from_message("tg:1", "", "привет")


@pytest.mark.asyncio
async def test_emotions_evolve_and_night_detection(tmp_path: Path) -> None:
    store = AsyncSQLiteStateStore(tmp_path / "emotions.db")
    clock = FixedClock(datetime(2026, 11, 22, 23, 30, tzinfo=UTC), "UTC")
    core = AsyncEmotionalCore(store, clock=clock)
    await store.initialize()
    try:
        state = await core.evolve("unit:emo", reaction="warmth", intensity=0.8)
        assert state["event_applied"] is True
        assert state["is_night"] is True
        snapshot = await core.get_emotional_state("unit:emo")
        assert set(snapshot["state"]) == {
            "energy",
            "happiness",
            "curiosity",
            "anxiety",
            "loneliness",
            "creativity",
            "irritation",
        }
        assert "for_llm" in snapshot
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_emotions_event_ledger_is_idempotent(tmp_path: Path) -> None:
    store = AsyncSQLiteStateStore(tmp_path / "emo_idem.db")
    clock = FixedClock(datetime(2026, 11, 22, 12, 0, tzinfo=UTC), "UTC")
    core = AsyncEmotionalCore(store, clock=clock)
    await store.initialize()
    try:
        ev = EmotionalEvent.from_message("unit:emo2", "ev-7", "событие")
        first = await core.evolve("unit:emo2", reaction="curiosity", event=ev)
        second = await core.evolve("unit:emo2", reaction="curiosity", event=ev)
        assert first["event_applied"] is True
        assert second["event_applied"] is False
    finally:
        await store.close()


# ------------------------------------------------------------------- modes --

@pytest.mark.asyncio
async def test_modes_defaults_apply_event_and_dominant(tmp_path: Path) -> None:
    store = AsyncSQLiteStateStore(tmp_path / "modes.db")
    clock = FixedClock(datetime(2026, 11, 22, 12, 0, tzinfo=UTC), "UTC")
    modes = AsyncOrganismModes(store, clock=clock)
    await store.initialize()
    try:
        await modes.ensure_defaults("unit:modes")
        snap = await modes.snapshot("unit:modes")
        assert len(snap) == 12
        applied = await modes.apply_message_event(
            scope_id="unit:modes",
            session_sha256="a" * 64,
            event_id="m-ev-1",
            input_sha256="b" * 64,
            kinds=["curiosity"],
            at=datetime(2026, 11, 22, 12, 0, tzinfo=UTC),
        )
        assert applied is True
        dup = await modes.apply_message_event(
            scope_id="unit:modes",
            session_sha256="a" * 64,
            event_id="m-ev-1",
            input_sha256="b" * 64,
            kinds=["curiosity"],
            at=datetime(2026, 11, 22, 12, 0, tzinfo=UTC),
        )
        assert dup is False  # журнал событий идемпотентен
        dom = await modes.dominant("unit:modes", limit=3)
        assert 1 <= len(dom) <= 3
        deviations = [abs(m.deviation) for m in dom]
        assert deviations == sorted(deviations, reverse=True)
    finally:
        await store.close()


# ---------------------------------------------------------------- appraisal --

def test_appraisal_parse_contract() -> None:
    raw = (
        '{"reaction": "warmth", "intensity": 0.7, "source_quote": "спасибо",'
        ' "interest_action": "keep", "topic": "благодарность", "reflection": "тепло"}'
    )
    ap = Appraisal.parse(raw, "Большое спасибо!")
    assert ap.reaction == "warmth"
    assert ap.intensity == 0.7
    assert ap.topic == "благодарность"


@pytest.mark.asyncio
async def test_appraiser_success_error_and_garbage(tmp_path: Path) -> None:
    good = CognitiveAppraiser(
        _StubLLM(
            '{"reaction": "curiosity", "intensity": 0.6, "source_quote": "q",'
            ' "interest_action": "open", "topic": "t", "reflection": "r"}'
        )
    )
    ap = await good.assess_event("Как это работает?")
    assert ap is not None
    assert ap.reaction == "curiosity"

    failing = CognitiveAppraiser(_StubLLM(LLMProviderError("down")))
    assert await failing.assess_event("привет") is None

    garbage = CognitiveAppraiser(_StubLLM("это не JSON"))
    assert await garbage.assess_event("привет") is None


# ----------------------------------------------------------------- dialogue --

def test_dialogue_turns_questions_and_block_reason() -> None:
    state = empty_dialogue_state()
    at = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)
    state = apply_assistant_turn(
        state,
        reply_id="r-1",
        reply_text="Ты уже посмотрел черновик про Свеавеген?",
        at=at,
    )
    assert (
        is_repeated_question("Ты уже посмотрел черновик про Свеавеген?", state) is True
    )
    assert is_repeated_question("Совсем другой вопрос?", state) is False

    state = apply_user_turn(
        state, event_id="d-2", user_input="ок", at=at, pause_hours=2.0
    )
    reason = dialogue_proactive_block_reason(state, at)
    assert reason is not None  # пауза активна
    later = datetime(2026, 11, 22, 15, 0, tzinfo=UTC)
    assert dialogue_proactive_block_reason(state, later) is None


def test_dialogue_proactive_block_reason_empty_state() -> None:
    assert dialogue_proactive_block_reason(None, datetime(2026, 11, 22, 12, 0, tzinfo=UTC)) is None


# -------------------------------------------------------------------- world --

def test_world_helpers() -> None:
    assert resolve_iana_timezone("Asia/Colombo") == "Asia/Colombo"
    assert resolve_iana_timezone(None, "Унаватуна") in (None, "Asia/Colombo")
    assert is_hour_in_window(23, (23, 7)) is True
    assert is_hour_in_window(12, (23, 7)) is False


def test_world_anchor_merge_and_dual_clock() -> None:
    anchor = WorldStateAnchor(scope_id="unit:world").merge_signal(
        location="Унаватуна",
        timezone_name="Asia/Colombo",
        environment_cue="океан в 50 м",
        at=datetime(2026, 11, 22, 21, 0, tzinfo=UTC),
    )
    assert anchor.counterparty_timezone == "Asia/Colombo"
    assert "океан" in anchor.environment_cues[0]

    dual = anchor.format_dual_clock_context(
        utc_now=datetime(2026, 11, 22, 21, 0, tzinfo=UTC),
        agent_tz="UTC",
        agent_city_label="UTC",
        counterparty_quiet_hours=(23, 8),
    )
    # 21:00 UTC = 01:30 в Коломбо -> ночь собеседника
    assert dual["counterparty_is_night"] is True
    assert "prompt_line" in dual


# --------------------------------------------------------------- intentions --

@pytest.mark.asyncio
async def test_intentions_schedule_list_and_prompt(tmp_path: Path) -> None:
    store = AsyncSQLiteStateStore(tmp_path / "intent.db")
    clock = FixedClock(datetime(2026, 11, 22, 12, 0, tzinfo=UTC), "UTC")
    engine = DurableIntentionEngine(store, clock=clock)
    await store.initialize()
    try:
        created = await engine.schedule(
            scope_id="unit:intent",
            source_event_id="i-ev-1",
            kind="topic_followup",
            topic="черновик про Свеавеген",
            plan={"source_quote": "перечитай второй абзац"},
        )
        assert created is not None
        items = await engine.list_for_scope("unit:intent", limit=5)
        assert [i.intention_id for i in items] == [created.intention_id]
        line = engine.format_prompt_context(items)
        assert "черновик" in line or "Свеавеген" in line
    finally:
        await store.close()
