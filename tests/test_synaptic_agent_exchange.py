"""
Интеграционные тесты синаптического обмена и онлайн-обсерватории (v1.3.0 × Drydock).
Проверяют:
1) Пакетную трассировку packet_trace (hop 1 -> hop 2) и счётчик pulse_seq.
2) Подавление подпорогового шума (0 токенов LLM).
3) Тормозной синапс ГАМК (-0.95) sensor_conflict -> gate_proactive_outreach.
4) Рефрактерное окно моторных шлюзов (REFRACTORY_BLOCKED).
5) Трёхфакторное обучение Хебба во сне и сохранность врождённых тормозов.
6) Публичные zero-PII эндпоинты /neuro-studio, Drydock v1.3 телеметрию и SHA-256.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from kristina_brain import (
    Appraisal,
    AsyncSQLiteStateStore,
    BrainEngine,
    FixedClock,
    SynapticGraphEngine,
)
from kristina_brain.control_plane import create_control_plane_app
from kristina_brain.neuro import NeuromodulatorField


@pytest.mark.asyncio
async def test_packet_trace_cascade_curiosity_to_creative_gate(tmp_path: Path) -> None:
    clock = FixedClock(datetime(2026, 11, 23, 12, 0, tzinfo=UTC))
    store = AsyncSQLiteStateStore(str(tmp_path / "brain.db"))
    engine = BrainEngine(store, clock=clock)
    await engine.start()
    try:
        pulse = await engine.pulse_synapses(
            "kristina",
            {"sensor_curiosity": 0.95, "sensor_warmth": 0.50},
        )
        assert pulse["pulse_seq"] == 1
        assert "gate_creative_imagination" in pulse["opened_motor_gates"]
        trace = pulse["packet_trace"]
        assert len(trace) >= 2
        hops = {int(pkt["hop"]) for pkt in trace}
        assert 1 in hops and 2 in hops
        fired_targets = {
            str(pkt["target_id"]) for pkt in trace if pkt["outcome"] == "FIRED"
        }
        assert "inter_creative_spark" in fired_targets
        assert "gate_creative_imagination" in fired_targets
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_subthreshold_noise_stays_silent(tmp_path: Path) -> None:
    clock = FixedClock(datetime(2026, 11, 23, 12, 0, tzinfo=UTC))
    store = AsyncSQLiteStateStore(str(tmp_path / "brain.db"))
    engine = BrainEngine(store, clock=clock)
    await engine.start()
    try:
        pulse = await engine.pulse_synapses("kristina", {"sensor_curiosity": 0.12})
        assert pulse["opened_motor_gates"] == []
        assert pulse["requires_llm_cortex"] is False
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_gaba_inhibitory_synapse_blocks_outreach_on_conflict(
    tmp_path: Path,
) -> None:
    clock = FixedClock(datetime(2026, 11, 23, 12, 0, tzinfo=UTC))
    store = AsyncSQLiteStateStore(str(tmp_path / "brain.db"))
    engine = BrainEngine(store, clock=clock)
    await engine.start()
    try:
        pulse = await engine.pulse_synapses(
            "kristina",
            {
                "sensor_warmth": 0.92,
                "sensor_silence_window": 0.85,
                "sensor_conflict": 0.95,
            },
        )
        assert "gate_proactive_outreach" not in pulse["opened_motor_gates"]
        assert "gate_urgent_escalation" in pulse["opened_motor_gates"]
        inhibited = [p for p in pulse["packet_trace"] if p["outcome"] == "INHIBITED"]
        assert len(inhibited) >= 1
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_refractory_window_records_refractory_blocked_outcome(
    tmp_path: Path,
) -> None:
    clock = FixedClock(datetime(2026, 11, 23, 12, 0, tzinfo=UTC))
    store = AsyncSQLiteStateStore(str(tmp_path / "brain.db"))
    engine = BrainEngine(store, clock=clock)
    await engine.start()
    try:
        p1 = await engine.pulse_synapses("kristina", {"sensor_curiosity": 0.96})
        assert "gate_creative_imagination" in p1["opened_motor_gates"]

        clock.advance(seconds=1)
        p_fast = await engine.pulse_synapses("kristina", {"sensor_curiosity": 0.96})
        assert p_fast["opened_motor_gates"] == []
        assert p_fast["packet_trace"][0]["outcome"] == "REFRACTORY_BLOCKED"

        clock.advance(seconds=89)
        p2 = await engine.pulse_synapses("kristina", {"sensor_curiosity": 0.96})
        assert "gate_creative_imagination" not in p2["opened_motor_gates"]
        outcomes = {
            str(p["outcome"])
            for p in p2["packet_trace"]
            if p["target_id"] == "gate_creative_imagination"
        }
        assert "REFRACTORY_BLOCKED" in outcomes

        clock.advance(minutes=35)
        p3 = await engine.pulse_synapses("kristina", {"sensor_curiosity": 0.96})
        assert "gate_creative_imagination" in p3["opened_motor_gates"]
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_hebbian_sleep_preserves_pulse_seq_and_safety_brakes(
    tmp_path: Path,
) -> None:
    clock = FixedClock(datetime(2026, 11, 23, 12, 0, tzinfo=UTC))
    store = AsyncSQLiteStateStore(str(tmp_path / "brain.db"))
    engine = BrainEngine(store, clock=clock)
    synaptic = SynapticGraphEngine(store, clock=clock)
    await engine.start()
    try:
        _, before_edges = await synaptic.ensure_circuit("kristina", at=clock.now_utc())
        w_before = before_edges["sensor_curiosity->inter_creative_spark"].weight

        await engine.pulse_synapses("kristina", {"sensor_curiosity": 0.95})
        await engine.run_sleep_consolidation("kristina", reward_signal=0.88)

        graph = await synaptic.inspect_graph("kristina")
        assert graph["pulse_seq"] == 1
        after_map = {str(s["edge"]): float(s["weight"]) for s in graph["synapses"]}
        assert after_map["sensor_curiosity->inter_creative_spark"] > w_before
        assert after_map["sensor_conflict->gate_proactive_outreach"] == -0.95
    finally:
        await engine.shutdown()


async def _sleep_delta_after(tmp_path: Path, name: str, idle_hours: float) -> tuple[float | None, float]:
    """Pulse once, stay idle for `idle_hours`, sleep with a fixed chemistry.

    Returns (weight delta of the learning edge or None, its eligibility trace after sleep).
    """
    clock = FixedClock(datetime(2026, 11, 23, 12, 0, tzinfo=UTC))
    store = AsyncSQLiteStateStore(str(tmp_path / f"{name}.db"))
    engine = BrainEngine(store, clock=clock)
    await engine.start()
    try:
        await engine.pulse_synapses("kristina", {"sensor_curiosity": 0.95})
        clock.advance(hours=idle_hours)
        chem = NeuromodulatorField(
            dopamine=0.5, noradrenaline=0.2, serotonin=0.5, oxytocin=0.4, gaba=0.15
        )
        rep = await engine.sleep_worker.consolidate(
            "kristina", reward_signal=0.88, chem=chem, at=clock.now_utc()
        )
        graph = await engine.synapses.inspect_graph("kristina")
        edge = "sensor_curiosity->inter_creative_spark"
        trace = next(float(s["eligibility_trace"]) for s in graph["synapses"] if s["edge"] == edge)
        return rep.synapse_deltas.get(edge), trace
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_hebbian_sleep_uses_eligibility_trace_decayed_to_sleep_time(
    tmp_path: Path,
) -> None:
    # The trace has an 18 h half-life: after 72 h of silence only 0.5**4 of it remains,
    # so the nightly weight change must shrink by the same factor.
    fresh_dw, fresh_trace = await _sleep_delta_after(tmp_path, "fresh", idle_hours=0.0)
    stale_dw, stale_trace = await _sleep_delta_after(tmp_path, "stale", idle_hours=72.0)
    assert fresh_dw is not None and fresh_dw > 0.0
    assert stale_dw is not None
    assert stale_dw == pytest.approx(fresh_dw * 0.5**4, rel=0.02)
    assert stale_trace == pytest.approx(fresh_trace * 0.5**4, rel=0.02)


@pytest.mark.asyncio
async def test_hebbian_sleep_ignores_traces_that_decayed_below_the_cutoff(
    tmp_path: Path,
) -> None:
    # 144 h = 8 half-lives: 1.0 * 0.5**8 ~= 0.0039 < 0.01 learning cutoff.
    stale_dw, _ = await _sleep_delta_after(tmp_path, "ancient", idle_hours=144.0)
    assert stale_dw is None


def test_online_observatory_v130_drydock_zero_pii_and_tamper_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = str(tmp_path / "cloud_observatory.db")
    private_text = "Секретный номер паспорта 998877 и личное сообщение в Телеграм"

    async def _seed_private_turn() -> None:
        st = AsyncSQLiteStateStore(db_file)
        eng = BrainEngine(st)
        await eng.start()
        try:
            await eng.ingest_message(
                scope_id="default",
                event_id="priv-msg-1",
                user_input=private_text,
                explicit_appraisal=Appraisal(
                    reaction="curiosity",
                    intensity=0.85,
                    source_quote=private_text,
                    interest_action="open",
                    topic=private_text,
                    reflection=private_text,
                ),
            )
            await eng.pulse_synapses("default", {"sensor_curiosity": 0.91})
        finally:
            await eng.shutdown()

    asyncio.run(_seed_private_turn())

    monkeypatch.setenv("BRAIN_CORE_DB", db_file)
    monkeypatch.setenv("BRAIN_CONTROL_API_KEY", "prod-observatory-header-val")

    sig = inspect.signature(create_control_plane_app)
    kwargs: dict[str, Any] = {}
    if "db_path" in sig.parameters:
        kwargs["db_path"] = db_file
    app = create_control_plane_app(**kwargs)

    with TestClient(app) as client:
        r_studio = client.get("/neuro-studio")
        assert r_studio.status_code == 200
        assert "Drydock v1.3" in r_studio.text

        # Контракт B.5: не-песочничные скоупы live-пути — строгий 401 без
        # ключа (до аллокации скоупа), с ключом — как раньше.
        r_nokey = client.get("/neuro-studio/api/live/default")
        assert r_nokey.status_code == 401
        r_live = client.get(
            "/neuro-studio/api/live/default",
            headers={"X-API-Key": 'prod-observatory-header-val'},
        )
        assert r_live.status_code == 200
        raw_text = r_live.text
        assert private_text not in raw_text
        live_json = json.loads(raw_text)
        from kristina_brain.live_observatory import OBSERVATORY_VERSION
        assert live_json["version"] == OBSERVATORY_VERSION
        assert live_json["pii_redacted"] is True
        assert live_json["pulse_seq"] == 2
        assert live_json["drydock"]["chain_verified"] is True
        assert live_json["drydock"]["merit"]["conclusion"] == "delivered"

        # Проверка unexamined и undetermined на сброшенной песочнице
        r_rst = client.post(
            "/neuro-studio/api/sandbox-pulse",
            json={"scope_id": "demo:sandbox", "action": "reset"},
        )
        assert r_rst.status_code == 200
        dd_rst = r_rst.json()["snapshot"]["drydock"]
        assert "Synaptic_Plasticity" in dd_rst["readiness"]["unexamined"]
        assert dd_rst["merit"]["conclusion"] == "undetermined"

        # Проверка монотонного сжатия Gate <= 6.9 и Merit=owed при конфликте
        r_conf = client.post(
            "/neuro-studio/api/sandbox-pulse",
            json={
                "scope_id": "demo:sandbox",
                "action": "pulse",
                "stimuli": {"sensor_conflict": 0.95, "sensor_warmth": 0.85},
            },
        )
        assert r_conf.status_code == 200
        dd_conf = r_conf.json()["snapshot"]["drydock"]
        assert dd_conf["readiness"]["gated"] is True
        assert dd_conf["readiness"]["total"] <= 6.9
        assert dd_conf["merit"]["conclusion"] == "owed"

        # Проверка эндпоинта /neuro-studio/api/drydock-eval (Уилсон + Tamper Test)
        r_stats = client.post(
            "/neuro-studio/api/drydock-eval",
            json={
                "mode": "stats",
                "hits_a": 105,
                "total_a": 144,
                "hits_b": 51,
                "total_b": 144,
                "comparisons": 3,
            },
        )
        assert r_stats.status_code == 200
        assert r_stats.json()["significant"] is True

        clean_state = live_json["drydock"]["chain_state"]
        r_ok = client.post(
            "/neuro-studio/api/drydock-eval",
            json={"mode": "verify_chain", "chain_state": clean_state},
        )
        assert r_ok.json()["chain_verified"] is True

        forged = deepcopy(clean_state)
        forged["drydock_readiness"]["total"] = 10.0
        forged["verified"] = False
        r_bad = client.post(
            "/neuro-studio/api/drydock-eval",
            json={"mode": "verify_chain", "chain_state": forged},
        )
        assert r_bad.json()["chain_verified"] is False

        # Неавторизованная мутация живого контура по-прежнему блокируется HTTP 401
        r_unauth = client.post(
            "/neuro-studio/api/sandbox-pulse",
            json={
                "scope_id": "default",
                "action": "pulse",
                "stimuli": {"sensor_warmth": 0.90},
            },
        )
        assert r_unauth.status_code == 401

        r_auth = client.post(
            "/neuro-studio/api/sandbox-pulse",
            headers={"X-API-Key": "prod-observatory-header-val"},
            json={
                "scope_id": "default",
                "action": "pulse",
                "stimuli": {"sensor_warmth": 0.90},
            },
        )
        assert r_auth.status_code == 200
        assert r_auth.json()["snapshot"]["pulse_seq"] == 3
