"""The public studio never spends LLM money."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from kristina_brain import AsyncSQLiteStateStore
from kristina_brain.control_plane import create_control_plane_app
from kristina_brain.subagent_bus import SubAgentBus

OP = {"X-API-Key": "master-key"}
PRESETS = ("noise", "habit_evening", "pfc_novel", "crisis_plumbing", "rogue_upsell_veto")
BUS_ROUTES = ("/neuro-studio/api/sandbox-bus", "/v1/neuro/sandbox-bus")
PULSE_ROUTES = ("/neuro-studio/api/sandbox-pulse", "/v1/neuro/sandbox-pulse")


class CountingLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, messages: Any, **kwargs: Any) -> str:
        self.calls += 1
        return json.dumps({"decision": "FROM_MODEL", "upsell_blocked": True, "response_text": "ok", "confidence": 0.9})

    async def aclose(self) -> None:
        return None


@pytest.fixture
def llm() -> CountingLLM:
    return CountingLLM()


@pytest.fixture
def client(tmp_path: Path, llm: CountingLLM, monkeypatch: pytest.MonkeyPatch):
    for key in ("BRAIN_CONTROL_NO_AUTH", "BRAIN_CONTROL_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("BRAIN_IDENTITY_DB", str(tmp_path / "identity.db"))
    app = create_control_plane_app(store=AsyncSQLiteStateStore(tmp_path / "pub.db"), llm=llm, api_key="master-key")
    with TestClient(app) as c:
        yield c


# -- no key, no model -----------------------------------------------------------------------


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"Authorization": "Bearer wrong"}])
@pytest.mark.parametrize("route", BUS_ROUTES)
def test_unauthenticated_bus_is_deterministic(
    client: TestClient, llm: CountingLLM, route: str, headers: dict[str, str]
) -> None:
    for preset in PRESETS:
        r = client.post(route, headers=headers, json={"preset": preset})
        assert r.status_code == 200, r.text
        assert r.json()["bus_result"]["llm_called"] is False, preset
        assert r.json()["bus_result"]["decision"] != "FROM_MODEL", preset
    assert llm.calls == 0


@pytest.mark.parametrize("route", BUS_ROUTES)
def test_valid_key_may_use_the_model(client: TestClient, llm: CountingLLM, route: str) -> None:
    r = client.post(route, headers=OP, json={"preset": "pfc_novel"})
    assert r.json()["bus_result"]["llm_called"] is True
    assert llm.calls == 1


def test_anonymous_request_does_not_borrow_the_master_key_for_the_model(
    client: TestClient, llm: CountingLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gateway refreshes the bus trace itself, signing that inner call with the master key."""
    dispatch = SubAgentBus.dispatch
    allowed: list[bool] = []

    async def spy(self: SubAgentBus, envelope: Any, **kwargs: Any) -> Any:
        allowed.append(kwargs.get("allow_llm", True))
        return await dispatch(self, envelope, **kwargs)

    monkeypatch.setattr(SubAgentBus, "dispatch", spy)
    assert client.get("/neuro-studio/api/live/demo:sandbox").status_code == 200
    for route in PULSE_ROUTES:
        assert client.post(route, json={"stimuli": {"sensor_conflict": 0.9}}).status_code == 200
    assert allowed and not any(allowed)
    assert llm.calls == 0


@pytest.mark.parametrize("action", ["pulse", "sleep", "reset", "cognitive_load", "nociceptive_shock"])
def test_unauthenticated_pulse_never_calls_the_model(client: TestClient, llm: CountingLLM, action: str) -> None:
    for route in PULSE_ROUTES:
        assert client.post(route, json={"action": action}).status_code == 200
    assert llm.calls == 0
