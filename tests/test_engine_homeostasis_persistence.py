from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from kristina_brain.engine import BrainEngine
from kristina_brain.homeostasis import NeurotransmitterPool, NociceptivePulse
from kristina_brain.llm_provider import MessageDict
from kristina_brain.postgres_store import AsyncPostgresStateStore
from kristina_brain.state_store import AsyncSQLiteStateStore


class _CountingSpyLLM:
    def __init__(self) -> None:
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
        return (
            '{"reaction": "curiosity", "intensity": 0.65, '
            '"topic": "hotel_service", "interest_action": "none", '
            '"reflection": "valid"}'
        )

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_sqlite_cold_restart_preserves_rails_habits_and_dedup(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "homeostasis_persist.db"

    store1 = AsyncSQLiteStateStore(db_file)
    eng1 = BrainEngine(store1)
    await eng1.start()

    st = await eng1.homeostasis.load_state("hotel:vip_204")
    st.priors.register_prior(
        "evening_pillow_menu", authority_trust=0.78, context_slot="evening"
    )
    for idx in range(8):
        st.priors.register_prior(f"unused_trivia_{idx}", authority_trust=0.52)
    for _ in range(6):
        st.priors.record_outcome("evening_pillow_menu", reward_rpe=0.85)
    st.energy.v_cognitive = 0.24
    st.energy.inject_nociception(
        NociceptivePulse("room_204", "pipe_burst_v1", 0.90),
        NeurotransmitterPool(),
    )
    await eng1.homeostasis.save_state("hotel:vip_204", st)

    sleep_res = await eng1.run_sleep_consolidation(
        "hotel:vip_204", reward_signal=0.85
    )
    assert sleep_res["homeostasis"]["sleep_epoch"] == 1
    await eng1.shutdown()

    # Полный холодный рестарт нового процесса поверх того же файла SQLite
    store2 = AsyncSQLiteStateStore(db_file)
    eng2 = BrainEngine(store2)
    await eng2.start()

    reloaded = await eng2.homeostasis.load_state("hotel:vip_204")
    assert reloaded.sleep_epoch == 1
    assert reloaded.priors.priors["evening_pillow_menu"].promoted_to_habit is True
    assert reloaded.energy.v_vital == 1.0

    dup_accepted = reloaded.energy.inject_nociception(
        NociceptivePulse("room_204", "pipe_burst_v1", 0.90),
        NeurotransmitterPool(),
    )
    assert dup_accepted is False

    await eng2.shutdown()


@pytest.mark.asyncio
async def test_burnout_makes_her_tired_but_she_still_hears_and_recovers_on_sleep(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "engine_llm_gate.db"
    spy_llm = _CountingSpyLLM()
    store = AsyncSQLiteStateStore(db_file)
    eng = BrainEngine(store, llm=spy_llm)
    await eng.start()

    res_fresh = await eng.ingest_message(
        scope_id="tenant:alpha",
        event_id="evt_1",
        user_input="Гость просит подготовить индивидуальное меню",
    )
    assert res_fresh["homeostasis"]["regime"] in {"full_agency", "economy_focus"}
    calls_after_fresh = spy_llm.calls
    assert calls_after_fresh >= 1

    # Вводим scope в выгорание (BIOROBOT_REFLEX: v_cognitive = 0.22)
    st = await eng.homeostasis.load_state("tenant:alpha")
    st.energy.v_cognitive = 0.22
    st.energy.v_plasticity = 0.25
    await eng.homeostasis.save_state("tenant:alpha", st)

    # ADR-0006: выгорание не глушит восприятие — реплика всё равно оценивается (и тратит
    # ресурс), а усталость приходит клиенту как уровень и строка для промпта.
    res_burned = await eng.ingest_message(
        scope_id="tenant:alpha",
        event_id="evt_2",
        user_input="Сложный нестандартный запрос на банкет",
    )
    assert spy_llm.calls == calls_after_fresh + 1
    assert res_burned["appraisal"] is not None
    assert res_burned["homeostasis"]["regime"] == "biorobot_reflex"
    assert res_burned["homeostasis"]["rails"]["v_cognitive"] < 0.22  # оценка потратила ресурс
    assert res_burned["homeostasis"]["rails"]["v_vital"] == 1.0
    assert res_burned["fatigue"]["level"] == "tired"

    hb = await eng.heartbeat_tick(scope_id="tenant:alpha")
    assert hb["homeostasis"]["llm_deferred_low_voltage"] is True
    assert hb["fatigue"]["level"] == "tired"
    assert hb["fast_state_for_llm"].endswith(hb["fatigue"]["for_llm"])

    # Сон NREM->REM восстанавливает напряжение и возвращает доступ к LLM
    await eng.run_sleep_consolidation("tenant:alpha", reward_signal=0.80)
    res_recovered = await eng.ingest_message(
        scope_id="tenant:alpha",
        event_id="evt_3",
        user_input="Утренний запрос после сна",
    )
    assert res_recovered["homeostasis"]["rails"]["v_cognitive"] >= 0.70
    assert res_recovered["homeostasis"]["llm_deferred_low_voltage"] is False
    assert res_recovered["fatigue"]["level"] in {"rested", "steady"}
    assert spy_llm.calls > calls_after_fresh

    await eng.shutdown()


@pytest.mark.asyncio
async def test_postgres_store_homeostasis_roundtrip_mock_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage: dict[str, str] = {}

    class _FakeConn:
        async def execute(self, sql: str, *args: Any) -> str:
            if "INSERT INTO brain_homeostasis_states" in sql:
                storage[str(args[0])] = str(args[1])
            return "OK"

        async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
            if "FROM brain_homeostasis_states" in sql:
                val = storage.get(str(args[0]))
                return {"state_json": val} if val is not None else None
            return None

    class _AcquireCtx:
        async def __aenter__(self) -> _FakeConn:
            return _FakeConn()

        async def __aexit__(self, *exc: Any) -> None:
            return None

    class _FakePool:
        def acquire(self) -> _AcquireCtx:
            return _AcquireCtx()

        async def close(self) -> None:
            return None

    async def _fake_ensure_pool() -> _FakePool:
        return _FakePool()

    pg = AsyncPostgresStateStore("postgresql://localhost/test")
    monkeypatch.setattr(pg, "_ensure_pool", _fake_ensure_pool)
    await pg.save_homeostasis_state(
        "pg:tenant_1", {"sleep_epoch": 4, "energy": {"v_cognitive": 0.84}}
    )
    loaded = await pg.get_homeostasis_state("pg:tenant_1")
    assert loaded is not None
    assert loaded["sleep_epoch"] == 4
    assert loaded["energy"]["v_cognitive"] == 0.84
    await pg.close()
