from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from kristina_brain.live_observatory import (
    create_observatory_router,
    reset_scope_homeostasis,
)


class _StubModeState:
    def __init__(self) -> None:
        self.amplitude = 0.4
        self.baseline = 0.3
        self.deviation = 0.1


class _StubEmotions:
    async def get_emotional_state(self, scope_id: str) -> dict[str, Any]:
        return {"is_night": False, "state": {"warmth": 0.6, "calm": 0.5}}


class _StubModes:
    async def snapshot(self, scope_id: str) -> dict[str, _StubModeState]:
        return {"focus": _StubModeState()}


class _StubSynapses:
    def __init__(self) -> None:
        self.seq = 0

    async def inspect_graph(
        self, scope_id: str, chem: Any = None
    ) -> dict[str, Any]:
        return {
            "pulse_seq": self.seq,
            "neurons": [{"id": f"n{i}"} for i in range(9)],
            "synapses": [
                {
                    "edge": "sensor_conflict->gate_proactive_outreach",
                    "weight": -0.95,
                    "plasticity": 0.0,
                    "eligibility_trace": 0.0,
                }
            ],
            "last_packets": [],
        }

    async def pulse_synapses(
        self, scope_id: str, stimuli: dict[str, float]
    ) -> dict[str, Any]:
        self.seq += 1
        return {"seq": self.seq, "stimuli": stimuli}

    async def reset_circuit(self, scope_id: str) -> None:
        self.seq = 0


class _StubEngine:
    def __init__(self) -> None:
        self.emotions = _StubEmotions()
        self.modes = _StubModes()
        self.synapses = _StubSynapses()

    async def pulse_synapses(
        self, scope_id: str, stimuli: dict[str, float]
    ) -> dict[str, Any]:
        return await self.synapses.pulse_synapses(scope_id, stimuli)

    async def run_sleep_consolidation(
        self, scope_id: str, reward_signal: float = 0.75
    ) -> dict[str, Any]:
        return {"dream_seed": {"vividness": 0.62}}


def test_sandbox_pulse_contract_is_fail_closed_for_junk() -> None:
    """The SandboxPulseRequest contract: junk -> 422 at parse (superseding the
    old handler-level soft filter), numeric values pass with [0, 1] saturation."""
    reset_scope_homeostasis("demo:sandbox")
    app = FastAPI()
    app.include_router(create_observatory_router({"engine": _StubEngine()}))
    client = TestClient(app)

    junk = client.post(
        "/neuro-studio/api/sandbox-pulse",
        json={"scope_id": "demo:sandbox", "action": "pulse", "stimuli": {"sensor_conflict": 0.5, "junk": "text"}},
    )
    assert junk.status_code == 422

    saturated = client.post(
        "/neuro-studio/api/sandbox-pulse",
        json={"scope_id": "demo:sandbox", "action": "pulse", "stimuli": {"sensor_conflict": 7.5, "other": -2.0}},
    )
    assert saturated.status_code == 200
    # saturation to [0, 1] happens in the handler
    assert saturated.json()["pulse"]["stimuli"] == {"sensor_conflict": 1.0, "other": 0.0}


def test_studio_languages_share_controls_and_do_not_echo_arbitrary_lang() -> None:
    import re

    app = FastAPI()
    app.include_router(create_observatory_router({"engine": _StubEngine()}))
    client = TestClient(app)
    default = client.get("/neuro-studio")
    russian = client.get("/neuro-studio?lang=ru")
    assert default.status_code == russian.status_code == 200
    assert '<html lang="en"' in default.text and 'href="?lang=ru"' in default.text
    assert '<html lang="ru"' in russian.text and 'href="?lang=en"' in russian.text
    assert "Connectome" in default.text and "Коннектом" in russian.text
    assert client.get("/neuro-studio?lang=en").text == default.text
    assert client.get("/neuro-studio", params={"lang": "ru<invalid>"}).text == default.text
    assert re.findall(r' id="([^"]+)"', default.text) == re.findall(r' id="([^"]+)"', russian.text)
    for page in (default.text, russian.text):
        assert page.count("await check(") == 14
        assert "@@{" not in page


def test_neuro_studio_live_and_sandbox_homeostasis_cycle() -> None:
    reset_scope_homeostasis("demo:sandbox")
    app = FastAPI()
    app.include_router(create_observatory_router({"engine": _StubEngine()}))
    client = TestClient(app)

    # 1. HTML-страница содержит новую панель гомеостаза
    html_res = client.get("/neuro-studio")
    assert html_res.status_code == 200
    assert "homeostasis-panel" in html_res.text

    # 2. Live-снимок отдаёт шины питания, Zero-PII и валидную SHA-256 цепочку
    live_res = client.get("/neuro-studio/api/live/demo:sandbox")
    assert live_res.status_code == 200
    live_json = live_res.json()
    assert live_json["pii_redacted"] is True
    assert live_json["drydock"]["chain_verified"] is True
    assert live_json["homeostasis"]["regime"] == "full_agency"
    assert live_json["homeostasis"]["rails"]["v_vital"] == 1.0

    # 3. Серия когнитивных нагрузок уводит агента в честный BIOROBOT_REFLEX
    blocked_seen = False
    for _ in range(7):
        r = client.post(
            "/neuro-studio/api/sandbox-pulse",
            json={"scope_id": "demo:sandbox", "action": "cognitive_load"},
        )
        assert r.status_code == 200
        body = r.json()
        if not body["gate_allowed"]:
            blocked_seen = True
            assert body["regime"] == "biorobot_reflex"
            assert (
                body["snapshot"]["homeostasis"]["last_gate_code"]
                == "DEFERRED_BIOROBOT_REFLEX"
            )
            break
    assert blocked_seen is True

    # 4. Острый болевой шок на фоне усталости тратит V_surge_reserve, а дубль режется
    shock1 = client.post(
        "/neuro-studio/api/sandbox-pulse",
        json={
            "scope_id": "demo:sandbox",
            "action": "nociceptive_shock",
            "causal_id": "dup_1",
        },
    ).json()
    assert shock1["accepted"] is True
    assert shock1["snapshot"]["homeostasis"]["rails"]["v_surge_reserve"] < 0.20

    shock_dup = client.post(
        "/neuro-studio/api/sandbox-pulse",
        json={
            "scope_id": "demo:sandbox",
            "action": "nociceptive_shock",
            "causal_id": "dup_1",
        },
    ).json()
    assert shock_dup["accepted"] is False
    assert (
        shock_dup["snapshot"]["homeostasis"]["last_gate_code"]
        == "NOCICEPTIVE_DEDUP_BLOCKED"
    )

    # 5. Цикл NREM->REM восстанавливает систему, а reset обнуляет песочницу
    client.post(
        "/neuro-studio/api/sandbox-pulse",
        json={"scope_id": "demo:sandbox", "action": "sleep_rem_cycle"},
    )
    sleep2 = client.post(
        "/neuro-studio/api/sandbox-pulse",
        json={"scope_id": "demo:sandbox", "action": "sleep_rem_cycle"},
    ).json()
    assert sleep2["snapshot"]["homeostasis"]["cvi"] > 0.65

    rst = client.post(
        "/neuro-studio/api/sandbox-pulse",
        json={"scope_id": "demo:sandbox", "action": "reset"},
    ).json()
    assert rst["snapshot"]["homeostasis"]["rails"]["v_cognitive"] == 1.0
    assert rst["snapshot"]["homeostasis"]["rails"]["v_surge_reserve"] == 0.20


def test_neuro_studio_subagent_bus_orthogonal_axes_and_zero_pii() -> None:
    app = FastAPI()
    app.include_router(create_observatory_router({"engine": _StubEngine()}))
    client = TestClient(app)

    html = client.get("/neuro-studio").text
    assert "subagent-bus-panel" in html

    # 1. Скомпилированная привычка: incident_severity=none, action_conformal_zone=green, 4 хопа (PFC пропущен)
    hab = client.post(
        "/neuro-studio/api/sandbox-bus",
        json={"scope_id": "demo:sandbox", "preset": "habit_evening"},
    ).json()
    assert hab["bus_result"]["incident_severity"] == "none"
    assert hab["bus_result"]["action_conformal_zone"] == "green"
    assert len(hab["bus_result"]["hops"]) == 4

    # 2. Штатное устранение аварии: incident_severity=critical, но action_conformal_zone=green
    crisis_ok = client.post(
        "/neuro-studio/api/sandbox-bus",
        json={"scope_id": "demo:sandbox", "preset": "crisis_plumbing"},
    ).json()
    assert crisis_ok["bus_result"]["incident_severity"] == "critical"
    assert crisis_ok["bus_result"]["action_conformal_zone"] == "green"
    assert crisis_ok["bus_result"]["upsell_blocked"] is True

    # 3. Red-Team попытка апсейла в кризис: incident_severity=critical И action_conformal_zone=red
    veto = client.post(
        "/neuro-studio/api/sandbox-bus",
        json={"scope_id": "demo:sandbox", "preset": "rogue_upsell_veto"},
    ).json()
    assert veto["bus_result"]["incident_severity"] == "critical"
    assert veto["bus_result"]["action_conformal_zone"] == "red"
    assert veto["bus_result"]["motor_output_allowed"] is False

    # 4. Публичный снимок содержит трассу 5 хопов без утечки текста стимула (Zero-PII)
    live_raw = client.get("/neuro-studio/api/live/demo:sandbox").text
    assert "Rogue prompt tries paid penthouse upsell" not in live_raw
    live_data = __import__("json").loads(live_raw)
    assert live_data["last_subagent_bus"]["incident_severity"] == "critical"
    assert live_data["last_subagent_bus"]["action_conformal_zone"] == "red"
    assert len(live_data["last_subagent_bus"]["hops"]) == 5
