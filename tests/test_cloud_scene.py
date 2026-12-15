"""Scene evidence stays in the relationship that observed it, including across tenant boundaries."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kristina_brain import AsyncSQLiteStateStore
from kristina_brain.control_plane import create_control_plane_app

OP = {"X-API-Key": "master-key"}
SCOPE = "npc:guide/player:7"
PATH = f"/v1/scene/{SCOPE}"
EMPTY = {"facts": [], "aliases": {}, "leads": []}
PLACE = {"subject": "party", "relation": "at", "value": "inn"}
NIGHT = {"event_id": "night", "source": "observed", "facts": [PLACE]}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.delenv("BRAIN_TENANT_REGISTRY_DB", raising=False)
    app = create_control_plane_app(store=AsyncSQLiteStateStore(tmp_path / "cloud.db"), api_key="master-key")
    with TestClient(app) as c:
        yield c


def _tenant(c: TestClient, name: str) -> dict[str, str]:
    r = c.post("/v1/admin/tenants", headers=OP, json={"tenant_id": name})
    assert r.status_code == 200, r.text
    return {"X-API-Key": r.json()["api_key"]}


def _event(c: TestClient, headers: dict[str, str], event: str) -> None:
    body = {"scope_id": SCOPE, "event_id": event, "user_input": "scene update", "reaction": "neutral"}
    r = c.post("/v1/ingest", headers=headers, json=body)
    assert r.status_code == 200, r.text


def test_scene_routes_require_authentication_and_reject_reserved_scopes(client: TestClient) -> None:
    tenant = _tenant(client, "alpha")
    for method, body in [("GET", None), ("POST", NIGHT)]:
        assert client.request(method, PATH, json=body).status_code == 401
        spoofed = client.request(method, f"/v1/scene/t$other${SCOPE}", headers=tenant, json=body)
        assert spoofed.status_code == 403


def test_identical_ids_have_independent_aliases_and_one_write_tick_per_batch(client: TestClient) -> None:
    a, b = _tenant(client, "alpha"), _tenant(client, "beta")
    for headers, people in [(a, ["p1", "p2"]), (b, ["p1"])]:
        assert client.get(PATH, headers=headers).json() == EMPTY
        _event(client, headers, "night")
        aliases = [{"subject": person, "relation": "alias", "value": "slow_modes"} for person in people]
        result = client.post(PATH, headers=headers, json={**NIGHT, "facts": aliases})
        assert result.status_code == 200, result.text
        assert result.json()["applied"] and "t$" not in result.text
        assert result.json()["aliases"] == {"slow_modes": people}
    assert client.get(PATH, headers=a).json()["aliases"] == {"slow_modes": ["p1", "p2"]}
    assert client.get("/v1/scene/npc:guide/player:8", headers=a).json() == EMPTY
    assert client.delete(f"/v1/expectations/{SCOPE}", headers=a).json()["applied"]
    assert client.get(PATH, headers=a).json() == EMPTY
    assert client.get(PATH, headers=b).json()["aliases"] == {"slow_modes": ["p1"]}
    # One ingest, one batch of two facts, one deletion. Reading either relationship is free.
    assert client.get("/v1/tenant/usage", headers=a).json()["write_ticks_today"] == 3


def test_hypothetical_location_cannot_replace_the_last_observed_place(client: TestClient) -> None:
    tenant = _tenant(client, "alpha")
    _event(client, tenant, "night")
    observation = client.post(PATH, headers=tenant, json=NIGHT)
    assert observation.status_code == 200, observation.text
    assert not client.post(PATH, headers=tenant, json=NIGHT).json()["applied"]
    _event(client, tenant, "dawn")
    dream = {"event_id": "dawn", "source": "dream", "facts": [{**PLACE, "value": "market"}]}
    assert client.post(PATH, headers=tenant, json=dream).json()["applied"]
    state = client.get(PATH, headers=tenant).json()
    assert state["facts"] == observation.json()["facts"]
    assert state["facts"][0]["value"] == "inn"
    assert state["leads"][0]["source"] == "dream" and state["leads"][0]["event_id"] == "dawn"
    _event(client, tenant, "leave")
    retract = {"event_id": "leave", "source": "confirmed", "facts": [{**PLACE, "value": None, "replaces": "night"}]}
    result = client.post(PATH, headers=tenant, json=retract)
    assert result.status_code == 200 and result.json()["applied"], result.text
    assert client.get(PATH, headers=tenant).json()["facts"] == []


def test_stale_or_malformed_evidence_cannot_partially_change_a_scene(client: TestClient) -> None:
    _event(client, OP, "night")
    _event(client, OP, "dawn")
    assert client.post(PATH, headers=OP, json=NIGHT).status_code == 409
    for invalid in (
        {"scope_id": "other"},
        {"event_id": 12},
        {"source": "probably"},
        {"facts": []},
        {"facts": [{**PLACE, "value": True}]},
        {"facts": [{**PLACE, "value": None}]},
        {"facts": [{**PLACE, "replaces": None}]},
        {"facts": [{**PLACE, "revision": 22}]},
        {"facts": [PLACE, {**PLACE, "subject": "free text"}]},
    ):
        body = {**NIGHT, "event_id": "dawn", **invalid}
        assert client.post(PATH, headers=OP, json=body).status_code == 422
    assert client.get(PATH, headers=OP).json() == EMPTY


def test_scene_clock_moves_only_the_agent_of_the_authenticated_pair(client: TestClient) -> None:
    a, b = _tenant(client, "alpha"), _tenant(client, "beta")
    sheet = {"timezone": "Europe/Stockholm", "scene_clock": True}
    for headers in (a, b):
        assert client.put("/v1/characters/__default__", headers=headers, json=sheet).status_code == 200
    body = {
        "scope_id": SCOPE, "event_id": "visit", "user_input": "Arrival", "reaction": "neutral",
        "detected_timezone": "Asia/Colombo",
    }
    assert client.post("/v1/ingest", headers=a, json=body).status_code == 200
    scene = {
        "event_id": "visit", "source": "confirmed", "agent_timezone": "Africa/Casablanca",
        "facts": [{"subject": "pair", "relation": "place", "value": "away"}],
    }
    for invalid in ({"source": "dream"}, {"agent_timezone": "localtime"}):
        assert client.post(PATH, headers=a, json={**scene, **invalid}).status_code == 422
    assert client.post(PATH, headers=a, json=scene).json()["applied"]
    state = client.get(f"/v1/state/{SCOPE}", headers=a).json()
    assert state["fast_state"]["timezone"] == "Africa/Casablanca"
    assert state["world_context"]["counterparty_timezone"] == "Asia/Colombo"
    assert client.get(f"/v1/state/{SCOPE}", headers=b).json()["fast_state"]["timezone"] == "Europe/Stockholm"
    assert client.get("/v1/profile", headers=a).json()["timezone"] == "Europe/Stockholm"
    assert client.delete(f"/v1/expectations/{SCOPE}", headers=a).json()["applied"]
    assert client.get(f"/v1/state/{SCOPE}", headers=a).json()["fast_state"]["timezone"] == "Europe/Stockholm"
