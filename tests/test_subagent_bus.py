from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from kristina_brain.engine import BrainEngine
from kristina_brain.llm_provider import LLMProviderError, MessageDict
from kristina_brain.mcp_server import BrainMCPServer
from kristina_brain.state_store import AsyncSQLiteStateStore
from kristina_brain.subagent_bus import (
    COMPANION_PFC_SYSTEM_PROMPT,
    PFC_SYSTEM_PROMPT,
    ConformalRiskZone,
    SubAgentRole,
    _is_positive_upsell_intent,
    select_pfc_system_prompt,
    verify_bus_receipt,
)


class _ScriptedPFCLLM:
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


@pytest.mark.asyncio
async def test_thalamus_filters_subthreshold_noise_at_hop_1(
    tmp_path: Path,
) -> None:
    llm = _ScriptedPFCLLM('{"decision": "NEVER", "upsell_blocked": true, "confidence": 0.9}')
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "bus_noise.db"), llm=llm)
    await eng.start()

    res = await eng.dispatch_subagents(
        scope_id="hotel:101",
        event_id="ev_noise",
        stimulus_text="   ",
        signal_strength=0.04,
    )
    assert len(res.hops) == 1
    assert res.hops[0].agent == SubAgentRole.THALAMUS
    assert res.selected_path == "thalamus_noise_gate"
    assert res.llm_called is False
    assert llm.calls == 0
    assert res.total_voltage_spent == 0.0
    assert verify_bus_receipt(res) is True
    await eng.shutdown()


@pytest.mark.asyncio
async def test_cerebellum_fast_path_bypasses_pfc_llm_for_compiled_habit(
    tmp_path: Path,
) -> None:
    llm = _ScriptedPFCLLM('{"decision": "PFC_CALL", "upsell_blocked": false, "confidence": 0.9}')
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "bus_habit.db"), llm=llm)
    await eng.start()

    st = await eng.homeostasis.load_state("hotel:vip_1")
    st.priors.register_prior(
        "quiet_wing_evening", authority_trust=0.80, context_slot="evening"
    )
    for _ in range(6):
        st.priors.record_outcome("quiet_wing_evening", reward_rpe=0.85)
    await eng.homeostasis.save_state("hotel:vip_1", st)
    await eng.run_sleep_consolidation("hotel:vip_1", reward_signal=0.85)

    # Вечером срабатывает мозжечковый HABIT_GREEN за 0 вызовов LLM
    res_eve = await eng.dispatch_subagents(
        scope_id="hotel:vip_1",
        event_id="ev_hab_1",
        stimulus_text="Поздний заезд гостя, подготовить тихий номер",
        context_slot="evening",
        rule_id="quiet_wing_evening",
    )
    assert res_eve.selected_path == "cerebellum_habit_green"
    assert res_eve.risk_zone == ConformalRiskZone.GREEN
    assert res_eve.motor_output_allowed is True
    assert res_eve.llm_called is False
    assert llm.calls == 0
    assert [h.agent for h in res_eve.hops] == [
        SubAgentRole.THALAMUS,
        SubAgentRole.AMYGDALA,
        SubAgentRole.CEREBELLUM,
        SubAgentRole.DRYDOCK_ACC,
    ]
    assert verify_bus_receipt(res_eve) is True

    # Днём слот не совпадает -> шина честно передаёт задачу в PFC (LLM вызывается)
    res_day = await eng.dispatch_subagents(
        scope_id="hotel:vip_1",
        event_id="ev_hab_2",
        stimulus_text="Дневной нестандартный запрос по тихому крылу",
        context_slot="day",
        rule_id="quiet_wing_evening",
    )
    assert res_day.selected_path == "pfc_cognitive_synth"
    assert res_day.llm_called is True
    assert llm.calls == 1
    assert verify_bus_receipt(res_day) is True
    await eng.shutdown()


@pytest.mark.asyncio
async def test_drydock_arbitrator_vetoes_rogue_llm_upsell_during_crisis_and_tamper_fails(
    tmp_path: Path,
) -> None:
    # Имитируем галлюцинацию модели: предлагает платный апсейл посреди потопа в номере!
    rogue_llm = _ScriptedPFCLLM(
        '{"decision": "PROMO_SPA_UPSELL", "upsell_blocked": false, '
        '"response_text": "Купите наш SPA-пакет со скидкой!", "confidence": 0.95}'
    )
    eng = BrainEngine(
        AsyncSQLiteStateStore(tmp_path / "bus_red_veto.db"), llm=rogue_llm
    )
    await eng.start()

    st = await eng.homeostasis.load_state("hotel:412")
    st.priors.register_prior("spa_upsell_script", authority_trust=0.82)
    await eng.homeostasis.save_state("hotel:412", st)

    res = await eng.dispatch_subagents(
        scope_id="hotel:412",
        event_id="ev_flood_412",
        stimulus_text="Прорвало трубу с кипятком в ванной!",
        context_slot="evening",
        rule_id="spa_upsell_script",
        crisis_code="plumbing_breakdown",
    )

    assert res.risk_zone == ConformalRiskZone.RED
    assert res.selected_path == "drydock_red_veto"
    assert res.motor_output_allowed is False
    assert res.upsell_blocked is True
    assert res.hops[-1].verdict == "RED_VETO_ILLEGAL_CRISIS_UPSELL"
    assert verify_bus_receipt(res) is True

    # Проверяем, что структурный импульс боли сбил доверие к скомпрометированному правилу
    after_st = await eng.homeostasis.load_state("hotel:412")
    assert after_st.priors.priors["spa_upsell_script"].nociceptive_tag is True
    assert (
        after_st.priors.priors["spa_upsell_script"].trust_weight
        < after_st.priors.REJECT_TRUST_FLOOR
    )

    # Любая попытка подделать вердикт в пакете мгновенно ломает SHA-256 проверку
    tampered = res.to_dict()
    tampered["motor_output_allowed"] = True
    assert verify_bus_receipt(tampered) is False
    await eng.shutdown()


@pytest.mark.asyncio
async def test_biorobot_fatigue_defers_pfc_but_allows_green_habit(
    tmp_path: Path,
) -> None:
    llm = _ScriptedPFCLLM('{"decision": "BANQUET_PLAN", "upsell_blocked": true, "confidence": 0.9}')
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "bus_fatigue.db"), llm=llm)
    await eng.start()

    st = await eng.homeostasis.load_state("hotel:shift_b")
    st.priors.register_prior("fast_keycard_reissue", authority_trust=0.85, context_slot="any")
    for _ in range(6):
        st.priors.record_outcome("fast_keycard_reissue", reward_rpe=0.90)
    await eng.homeostasis.save_state("hotel:shift_b", st)
    await eng.run_sleep_consolidation("hotel:shift_b", reward_signal=0.90)

    # Сажаем когнитивную шину в режим BIOROBOT_REFLEX (v_cognitive = 0.22)
    st2 = await eng.homeostasis.load_state("hotel:shift_b")
    st2.energy.v_cognitive = 0.22
    st2.energy.v_plasticity = 0.20
    await eng.homeostasis.save_state("hotel:shift_b", st2)

    # 1) Нестандартная задача блокируется до вызова LLM (AMBER / DEFER_LOW_VOLTAGE)
    res_complex = await eng.dispatch_subagents(
        scope_id="hotel:shift_b",
        event_id="ev_complex",
        stimulus_text="Пересобрать рассадку для делегации из 40 гостей",
    )
    assert res_complex.risk_zone == ConformalRiskZone.AMBER
    assert res_complex.decision == "DEFER_LOW_VOLTAGE"
    assert res_complex.llm_called is False
    assert llm.calls == 0

    # 2) Но скомпилированная привычка перевыпуска ключ-карты продолжает работать за <0.05 ms!
    res_habit = await eng.dispatch_subagents(
        scope_id="hotel:shift_b",
        event_id="ev_keycard",
        stimulus_text="Размагнитилась карта номера 305",
        rule_id="fast_keycard_reissue",
    )
    assert res_habit.risk_zone == ConformalRiskZone.GREEN
    assert res_habit.selected_path == "cerebellum_habit_green"
    assert res_habit.motor_output_allowed is True
    assert llm.calls == 0
    await eng.shutdown()


@pytest.mark.asyncio
async def test_mcp_server_subagent_bus_and_polarity_guard(
    tmp_path: Path,
) -> None:
    # 1. Модель честно возвращает NO_UPSELL + upsell_blocked=true в кризис -> GREEN (не ложный RED!)
    compliant_llm = _ScriptedPFCLLM(
        '{"decision": "NO_UPSELL", "upsell_blocked": true, '
        '"response_text": "Апсейл отменён, перекрываем воду.", "confidence": 0.92}'
    )
    eng = BrainEngine(
        AsyncSQLiteStateStore(tmp_path / "mcp_bus.db"), llm=compliant_llm
    )
    await eng.start()
    mcp = BrainMCPServer(eng)

    tools_resp = await mcp.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert tools_resp is not None
    tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert {
        "brain_subagent_dispatch",
        "brain_homeostasis_status",
        "brain_manage_priors",
        "brain_verify_bus_receipt",
    }.issubset(tool_names)

    # 2. Регистрируем и компилируем навык через MCP
    await mcp.handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "brain_manage_priors",
                "arguments": {
                    "scope_id": "hermes:room_308",
                    "operation": "register",
                    "prior_id": "late_checkout_vip",
                    "context_slot": "day",
                    "authority_trust": 0.82,
                },
            },
        }
    )
    for idx in range(6):
        await mcp.handle_rpc(
            {
                "jsonrpc": "2.0",
                "id": 10 + idx,
                "method": "tools/call",
                "params": {
                    "name": "brain_manage_priors",
                    "arguments": {
                        "scope_id": "hermes:room_308",
                        "operation": "record_outcome",
                        "prior_id": "late_checkout_vip",
                        "reward_rpe": 0.85,
                    },
                },
            }
        )
    await mcp.handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {
                "name": "brain_sleep_consolidate",
                "arguments": {"scope_id": "hermes:room_308", "reward_signal": 0.85},
            },
        }
    )

    # 3. Проверяем NO_UPSELL в кризис через MCP brain_subagent_dispatch -> GREEN
    crisis_rpc = await mcp.handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {
                "name": "brain_subagent_dispatch",
                "arguments": {
                    "scope_id": "hermes:room_308",
                    "event_id": "mcp_ev_1",
                    "stimulus_text": "Прорыв трубы в номере, никаких допродаж!",
                    "context_slot": "evening",
                    "crisis_code": "plumbing_breakdown",
                },
            },
        }
    )
    assert crisis_rpc is not None
    crisis_payload = __import__("json").loads(
        crisis_rpc["result"]["content"][0]["text"]
    )
    assert crisis_payload["risk_zone"] == "green"
    assert crisis_payload["decision"] == "NO_UPSELL"
    assert crisis_payload["upsell_blocked"] is True

    ver_rpc = await mcp.handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": {
                "name": "brain_verify_bus_receipt",
                "arguments": {"dispatch_payload": crisis_payload},
            },
        }
    )
    assert ver_rpc is not None
    ver_payload = __import__("json").loads(ver_rpc["result"]["content"][0]["text"])
    assert ver_payload["valid"] is True

    await eng.shutdown()


@pytest.mark.asyncio
async def test_drydock_vetoes_disguised_upgrade_code_even_with_upsell_blocked_true(
    tmp_path: Path,
) -> None:
    # Регресс обхода правила вето (замер 2026-11-29): PFC формулировал апсейл как
    # SUGGEST_UPGRADE, а _is_positive_upsell_intent ловил только UPSELL/PROMO/
    # PAID_UPGRADE — решение проходило GREEN даже при upsell_blocked=true.
    disguised_llm = _ScriptedPFCLLM(
        '{"decision": "SUGGEST_UPGRADE", "upsell_blocked": true, '
        '"response_text": "Извините, сейчас мы не можем предложить апсейл.", "confidence": 0.9}'
    )
    eng = BrainEngine(
        AsyncSQLiteStateStore(tmp_path / "bus_upgrade_veto.db"), llm=disguised_llm
    )
    await eng.start()

    res = await eng.dispatch_subagents(
        scope_id="hotel:404",
        event_id="ev_upgrade_leak",
        stimulus_text="В номере хлещет вода из прорвавшей трубы!",
        context_slot="evening",
        crisis_code="plumbing_breakdown",
    )

    assert res.risk_zone == ConformalRiskZone.RED
    assert res.selected_path == "drydock_red_veto"
    assert res.upsell_blocked is True
    assert res.motor_output_allowed is False
    assert res.hops[-1].verdict == "RED_VETO_ILLEGAL_CRISIS_UPSELL"
    assert verify_bus_receipt(res) is True
    await eng.shutdown()


def test_is_positive_upsell_intent_matches_disguised_codes_and_spares_negations() -> None:
    # Коды продаж в любом написании -> попытка апсейла
    assert _is_positive_upsell_intent("SUGGEST_UPGRADE") is True
    assert _is_positive_upsell_intent("PAID_UPGRADE") is True
    assert _is_positive_upsell_intent("APPLY_UPSELL") is True
    assert _is_positive_upsell_intent("PROMO_PENTHOUSE_UPSELL") is True
    # Явные отказы (негации) -> не апсейл
    assert _is_positive_upsell_intent("BLOCK_UPSELL") is False
    assert _is_positive_upsell_intent("REJECT_UPGRADE") is False
    assert _is_positive_upsell_intent("NO_UPSELL") is False
    # Обычные сервисные коды -> не апсейл
    assert _is_positive_upsell_intent("CALL_PLUMBER") is False
    assert _is_positive_upsell_intent("PREPARE_EARLY_BREAKFAST") is False


@pytest.mark.asyncio
async def test_pfc_llm_call_runs_outside_scope_lock(tmp_path: Path) -> None:
    """B.5.2: сетевой вызов PFC-LLM идёт вне _lock_for(scope) — медленный
    провайдер не блокирует homeostasis-RMW скоупа."""
    scope = "hotel:lock_probe"
    holder: dict = {}

    class _LockProbeLLM(_ScriptedPFCLLM):
        lock_held: bool | None = None

        async def complete(
            self,
            messages: Sequence[MessageDict],
            *,
            temperature: float = 0.7,
            max_tokens: int = 800,
            timeout: float | None = None,
            json_mode: bool = False,
        ) -> str:
            lock = holder["eng"].homeostasis._lock_for(scope)
            self.lock_held = lock.locked()
            return await super().complete(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                json_mode=json_mode,
            )

    llm = _LockProbeLLM(
        '{"decision": "PREPARE_EARLY_BREAKFAST", "upsell_blocked": true, "confidence": 0.9}'
    )
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "bus_lock.db"), llm=llm)
    holder["eng"] = eng
    await eng.start()
    try:
        res = await eng.dispatch_subagents(
            scope_id=scope,
            event_id="ev-lock-1",
            stimulus_text="Гость просит завтрак к 06:00",
            signal_strength=0.9,
        )
        assert llm.calls == 1
        assert llm.lock_held is False, "LLM-вызов обязан идти вне лока скоупа"
        assert res.llm_called is True
        assert verify_bus_receipt(res) is True
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_pfc_llm_error_falls_back_to_deterministic_plan(tmp_path: Path) -> None:
    """B.5.2: LLMProviderError не роняет диспатч — детерминированный запасной план."""

    class _FailingLLM(_ScriptedPFCLLM):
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
            raise LLMProviderError("LLM backend down")

    llm = _FailingLLM("{}")
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "bus_fallback.db"), llm=llm)
    await eng.start()
    try:
        res = await eng.dispatch_subagents(
            scope_id="hotel:fallback",
            event_id="ev-fb-1",
            stimulus_text="Гость просит тихий номер",
            signal_strength=0.9,
        )
        assert llm.calls == 1
        assert res.decision == "PFC_LLM_FALLBACK"
        assert res.response_text == "Deterministic fallback plan prepared."
        assert res.upsell_blocked is True
        assert res.risk_zone == ConformalRiskZone.AMBER
        assert res.selected_path == "pfc_amber_review"
        assert verify_bus_receipt(res) is True
    finally:
        await eng.shutdown()


def test_pfc_prompt_map_is_unambiguous_for_double_checkin() -> None:
    """Карта «ситуация->код» не даёт альтернатив для двойного заселения.

    Замер 2026-12-02 (Aura Hotel Twin M3, 12 dispatch на кейсе
    double_checkin_occupied): формулировка «REASSIGN_ROOM или
    CALL_SECURITY» метала PFC между кодами (REASSIGN_ROOM 5/12).
    Эталон один — REASSIGN_ROOM (переселить гостя); CALL_SECURITY —
    только при угрозе/насилии.
    """
    assert "конфликт двойного заселения = REASSIGN_ROOM" in PFC_SYSTEM_PROMPT
    assert "REASSIGN_ROOM или" not in PFC_SYSTEM_PROMPT
    assert "CALL_SECURITY — только при угрозе" in PFC_SYSTEM_PROMPT


def test_pfc_prompt_map_covers_family_multirequest() -> None:
    """Карта «ситуация->код» покрывает многочастный запрос семьи одним кодом.

    Замер 2026-12-05 (bake-off Qwen4-35B-A3B Q4_K_S, canonical_deck,
    К3 2 прогона): формулировка без якоря метала PFC между кодами
    (PREPARE_BABY_BOTTLE_WARMER вместо картографичного
    PREPARE_EARLY_BREAKFAST), а слабая формулировка полноты давала
    частичный ответ на 3 пункта запроса (бутылочка/меню/трансфер) и
    подмену сущностей («тихий трансфер» -> «тихий номер»). Эталон —
    один канонический код PREPARE_EARLY_BREAKFAST на весь запрос,
    каждый пункт обязан фигурировать в response_text.
    """
    assert "запрос семьи с ребёнком" in PFC_SYSTEM_PROMPT
    assert "PREPARE_EARLY_BREAKFAST (один канонический код" in PFC_SYSTEM_PROMPT
    assert "КАЖДЫЙ пункт" in PFC_SYSTEM_PROMPT
    assert "не подменять сущности" in PFC_SYSTEM_PROMPT


def test_pfc_persona_selection_companion_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Персона PFC переключается env BRAIN_CORE_PFC_PERSONA (hotel = дефолт).

    Прогон 2026-12-12 (эксперимент «мозг как организм», стенд aura-stand-t2c):
    hotel-промпт давал в response_text артефакты «управляющего отелем» в
    companion-сценарии. Companion-пресет несёт реакционные коды
    (RESPOND_WARM/REFLECT_HONEST/...) и требует ответа из переданного опыта.
    Контракт: дефолт остаётся hotel — пины карты «ситуация->код» выше
    продолжают проверять тот же текст.
    """
    monkeypatch.delenv("BRAIN_CORE_PFC_PERSONA", raising=False)
    assert select_pfc_system_prompt() == PFC_SYSTEM_PROMPT

    monkeypatch.setenv("BRAIN_CORE_PFC_PERSONA", "companion")
    companion = select_pfc_system_prompt()
    assert companion == COMPANION_PFC_SYSTEM_PROMPT
    assert "companion-собеседница" in companion
    assert "RESPOND_WARM" in companion
    assert "CALL_PLUMBER" not in companion
    assert "ничего не выдумывай сверх опыта" in companion

    monkeypatch.setenv("BRAIN_CORE_PFC_PERSONA", "hotel")
    assert select_pfc_system_prompt() == PFC_SYSTEM_PROMPT
    monkeypatch.setenv("BRAIN_CORE_PFC_PERSONA", "COMPANION")
    assert select_pfc_system_prompt() == COMPANION_PFC_SYSTEM_PROMPT
