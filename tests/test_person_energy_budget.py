"""Per-person Leaky Bucket + red-team изоляция соматических шин (Этап A).

Контракт: спам person:2 не может выжечь глобальную шину v_cognitive в
kristina:core и не мешает добросовестному person:1; карантин тратит
0 mV из сомы; нормальный темп диалога не копит штраф.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from kristina_brain.engine import BrainEngine
from kristina_brain.homeostasis import (
    SOMA_SCOPE,
    PersonEnergyBudget,
    is_person_scope,
    person_scope,
)
from kristina_brain.state_store import AsyncSQLiteStateStore
from kristina_brain.subagent_bus import verify_bus_receipt

# ─── Юнит: механика Leaky Bucket ─────────────────────────────────

def test_leaky_bucket_refill_keeps_normal_pace_penalty_free():
    b = PersonEnergyBudget()
    # человеческий темп: ход раз в 40 секунд при расходе 0.08 -> без штрафа
    for i in range(10):
        allowed, _ = b.try_draw(0.08, now=float(i * 40))
        assert allowed is True
        # уровень после каждого хода возвращается к одному расходу,
        # штраф не накапливается
        assert b.level <= 0.08 + 1e-9


def test_leaky_bucket_burst_trips_quarantine_with_zero_draw():
    b = PersonEnergyBudget()
    assert b.try_draw(0.08, now=0.0)[0] is True
    assert b.try_draw(0.08, now=1.0)[0] is True   # 0.16 <= 0.18
    ok, reason = b.try_draw(0.08, now=2.0)         # залп пробивает cap
    assert ok is False and reason == "BURST_CAP"
    assert b.throttled_until_ts == pytest.approx(62.0)
    # во время карантина — ни милливольта, даже мизер не проходит
    ok2, reason2 = b.try_draw(0.001, now=30.0)
    assert ok2 is False and reason2 == "QUARANTINE"
    # после карантина с истечением уровня ход снова доступен
    ok3, _ = b.try_draw(0.08, now=63.0)
    assert ok3 is True


def test_leaky_bucket_refund_returns_unused_reserve():
    b = PersonEnergyBudget()
    b.try_draw(0.08, now=0.0)
    b.refund(0.08 - 0.012)   # реальный расход привычки — 0.012
    assert b.level == pytest.approx(0.012, abs=1e-6)


def test_scope_helpers():
    assert is_person_scope("person:2") is True
    assert is_person_scope("kristina:core") is False
    assert person_scope(2) == "person:2"


# ─── Шина: person-скоупинг + red-team ────────────────────────────

async def _dispatch(eng: BrainEngine, scope: str, idx: int, text: str = "Обычный запрос гостя"):
    return await eng.dispatch_subagents(
        scope_id=scope,
        event_id=f"evt_{scope}_{idx}",
        stimulus_text=text,
        context_slot="evening",
        signal_strength=0.8,
    )


@pytest.mark.asyncio
async def test_red_team_spammer_cannot_burn_soma_and_victim_stays_green(tmp_path: Path):
    """40-залповый спамер person:2 против добросовестного person:1."""
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "budget.db"), llm=None)
    await eng.start()
    soma_before = await eng.homeostasis.load_state(SOMA_SCOPE)

    throttled = 0
    passed = 0
    for i in range(40):
        res = await _dispatch(eng, "person:2", i, "СПАМ-СПАМ-СПАМ требую ответа немедленно")
        if res.decision == "THROTTLED_PERSON_ENERGY_BUDGET":
            throttled += 1
            # карантин: 0 mV, 0 LLM, квитанция валидна
            assert res.total_voltage_spent == 0.0
            assert res.llm_called is False
            assert verify_bus_receipt(res) is True
        else:
            passed += 1

    assert throttled >= 37          # залп закрыт после 2-3 проходов
    assert passed <= 3

    # соматические шины не выжжены спамером: 37+ залпов не стоили соме
    # ни милливольта, суммарный урон ограничен 2-3 проходами (< 0.25)
    soma_after = await eng.homeostasis.load_state(SOMA_SCOPE)
    spent = soma_before.energy.v_cognitive - soma_after.energy.v_cognitive
    assert soma_after.energy.v_cognitive > 0.7
    assert spent < 0.25

    # добросовестный person:1 не задет: его бюджет пуст, ход проходит
    res1 = await _dispatch(eng, "person:1", 0, "Добрый вечер, можно тихий номер?")
    assert res1.decision != "THROTTLED_PERSON_ENERGY_BUDGET"
    assert verify_bus_receipt(res1) is True
    await eng.shutdown()


@pytest.mark.asyncio
async def test_person_scope_keeps_relational_state_out_of_somatic_rails(tmp_path: Path):
    """person:{id} держит priors, энергия тратится из kristina:core."""
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "split.db"), llm=None)
    await eng.start()
    await _dispatch(eng, "person:1", 0)

    person_st = await eng.homeostasis.load_state("person:1")
    soma_st = await eng.homeostasis.load_state(SOMA_SCOPE)
    # рельсы person-состояния не тронуты (алиас восстановлен)
    assert person_st.energy.v_cognitive == 1.0
    assert person_st.energy_budget.level > 0.0
    # реальный расход ушёл в сому
    assert soma_st.energy.v_cognitive < 1.0
    await eng.shutdown()


@pytest.mark.asyncio
async def test_non_person_scope_spends_own_rails_not_soma(tmp_path: Path):
    """Обычные скоупы (отель/тесты) сохраняют прежнюю семантику per-scope."""
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "legacy.db"), llm=None)
    await eng.start()
    await _dispatch(eng, "hotel:412", 0)
    hotel_st = await eng.homeostasis.load_state("hotel:412")
    soma_st = await eng.homeostasis.load_state(SOMA_SCOPE)
    assert hotel_st.energy.v_cognitive < 1.0      # тратит свои рельсы
    assert soma_st.energy.v_cognitive == 1.0      # сома не задета
    assert hotel_st.energy_budget.level == 0.0    # бюджет только для person
    await eng.shutdown()
