"""The public studio never spends LLM money and never confuses one scope with another."""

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
LONG = "npc:" + "x" * 90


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


def _tenant(client: TestClient, tenant_id: str) -> dict[str, str]:
    r = client.post("/v1/admin/tenants", headers=OP, json={"tenant_id": tenant_id})
    assert r.status_code == 200, r.text
    return {"X-API-Key": r.json()["api_key"]}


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


# -- a scope is never shortened -------------------------------------------------------------


@pytest.mark.parametrize("prefix", ["/neuro-studio/api/live/", "/v1/neuro/live/"])
def test_live_snapshot_keeps_the_whole_scope(client: TestClient, prefix: str) -> None:
    for scope in (LONG + "a", LONG + "b", "s" * 160):
        r = client.get(prefix + scope, headers=OP)
        assert r.status_code == 200, r.text
        assert r.json()["scope_id"] == scope
    assert client.get(prefix + "s" * 161, headers=OP).status_code == 422


@pytest.mark.parametrize("route", PULSE_ROUTES + BUS_ROUTES)
def test_sandbox_mutations_keep_the_whole_scope(client: TestClient, route: str) -> None:
    for scope in (LONG + "a", "s" * 160):
        r = client.post(route, headers=OP, json={"scope_id": scope})
        assert r.status_code == 200, r.text
        assert r.json()["snapshot"]["scope_id"] == scope
    assert client.post(route, headers=OP, json={"scope_id": "s" * 161}).status_code == 422


def test_changing_one_long_scope_does_not_change_its_neighbour(client: TestClient) -> None:
    body = {"action": "nociceptive_shock", "causal_id": "c1"}
    before = client.get(f"/v1/neuro/live/{LONG}b", headers=OP).json()["pulse_seq"]
    assert client.post(PULSE_ROUTES[1], headers=OP, json={**body, "scope_id": LONG + "a"}).status_code == 200
    assert client.get(f"/v1/neuro/live/{LONG}b", headers=OP).json()["pulse_seq"] == before
    assert client.get(f"/v1/neuro/live/{LONG}a", headers=OP).json()["pulse_seq"] > before


def test_tenants_with_long_names_and_scopes_stay_apart(client: TestClient) -> None:
    """The tenant prefix must not eat into the 160 characters the client is promised."""
    slug = "studio-" + "z" * 32
    one, two = _tenant(client, slug + "1"), _tenant(client, slug + "2")
    scope = "s" * 160
    r = client.post(PULSE_ROUTES[1], headers=one, json={"scope_id": scope, "stimuli": {"sensor_conflict": 0.9}})
    assert r.status_code == 200, r.text
    mine = client.get(f"/v1/neuro/live/{scope}", headers=one).json()
    other = client.get(f"/v1/neuro/live/{scope}", headers=two).json()
    assert mine["scope_id"] == other["scope_id"] == scope
    assert mine["pulse_seq"] > other["pulse_seq"]
    assert client.get(f"/v1/neuro/live/{scope}s", headers=one).status_code == 422


@pytest.mark.parametrize("scope", ["npc:tor", "t$acme$npc:tor", " t$acme$npc:tor", LONG, "demo:sandbox" + "x" * 60])
def test_anonymous_callers_reach_only_the_demo_scope(client: TestClient, scope: str) -> None:
    assert client.get("/neuro-studio/api/live/" + scope).status_code in (401, 403)
    assert client.get("/v1/neuro/live/" + scope).status_code in (401, 403)
    for route in PULSE_ROUTES + BUS_ROUTES:
        assert client.post(route, json={"scope_id": scope}).status_code in (401, 403)


def test_long_causal_ids_are_not_merged(client: TestClient) -> None:
    body = {"scope_id": "npc:pain", "action": "nociceptive_shock"}
    for tail in ("a", "b"):
        r = client.post(PULSE_ROUTES[1], headers=OP, json={**body, "causal_id": "c" * 60 + tail})
        assert r.json()["accepted"] is True
    r = client.post(PULSE_ROUTES[1], headers=OP, json={**body, "causal_id": "c" * 60 + "a"})
    assert r.json()["accepted"] is False
