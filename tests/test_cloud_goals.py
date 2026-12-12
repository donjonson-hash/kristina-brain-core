"""The authenticated API uses scoped observations for both plans and execution receipts."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kristina_brain import AsyncSQLiteStateStore
from kristina_brain.control_plane import create_control_plane_app

OP = {"X-API-Key": "master-key"}
SCOPE = "npc:shop/guest:7"
ROOT = "/v1/goals"
WORLD = {
    "event_id": "evening",
    "tick": 8,
    "opportunities": [
        {
            "metric": "stock",
            "level": 1,
            "keys": ["asks-1", "asks-2"],
            "value": 2.0,
            "deadline": 18,
            "actions": [{"name": "brew", "cost": 1.0, "limit": 1}],
        }
    ],
}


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


def _ingest(c: TestClient, headers: dict[str, str], event: str) -> None:
    body = {"scope_id": SCOPE, "event_id": event, "user_input": "shop update", "reaction": "neutral"}
    r = c.post("/v1/ingest", headers=headers, json=body)
    assert r.status_code == 200, r.text


def _propose(c: TestClient, headers: dict[str, str]) -> str:
    _ingest(c, headers, "visit")
    opened = {"expectation_id": "request", "key": "asks-2", "source_event_id": "visit"}
    assert c.post(f"/v1/expectations/open/{SCOPE}", headers=headers, json=opened).json()["applied"]
    _ingest(c, headers, "closed")
    observed = {"expectation_id": "request", "outcome_event_id": "closed", "outcome": "occurred"}
    assert c.post(f"/v1/expectations/resolve/{SCOPE}", headers=headers, json=observed).json()["applied"]
    _ingest(c, headers, "evening")
    r = c.post(f"{ROOT}/consider/{SCOPE}", headers=headers, json=WORLD)
    assert r.status_code == 200, r.text
    decision = r.json()
    assert decision["applied"] and decision["command"] is None
    assert decision["active"]["target"] == 2
    assert "t$" not in r.text
    return decision["active"]["goal_id"]


def test_every_goal_route_requires_a_key_and_rejects_reserved_paths(client: TestClient) -> None:
    tenant = _tenant(client, "acme")
    for method, prefix, body in [
        ("GET", ROOT, None),
        ("POST", f"{ROOT}/consider", WORLD),
        ("POST", f"{ROOT}/claim", {**WORLD, "goal_id": "g"}),
        ("POST", f"{ROOT}/step", {"event_id": "done", "command_id": "c", "executed": True}),
    ]:
        assert client.request(method, f"{prefix}/{SCOPE}", json=body).status_code == 401
        spoofed = client.request(method, f"{prefix}/t$other${SCOPE}", headers=tenant, json=body)
        assert spoofed.status_code == 403


@pytest.mark.parametrize(("attribute_effect", "status"), [(True, "fulfilled"), (False, "satisfied")])
def test_independent_scoped_goals_and_step_receipts_use_one_write_quota(
    client: TestClient, attribute_effect: bool, status: str
) -> None:
    a, b = _tenant(client, "alpha"), _tenant(client, "beta")
    path = f"{ROOT}/{SCOPE}"
    goal_id = _propose(client, a)
    assert client.get(path, headers=b).json()["active"] is None
    other_id = _propose(client, b)
    _ingest(client, a, "ready")
    claim = {**WORLD, "event_id": "ready", "goal_id": goal_id, "tick": 9}
    issued = client.post(f"{ROOT}/claim/{SCOPE}", headers=a, json=claim)
    assert issued.status_code == 200, issued.text
    command = issued.json()["command"]
    assert command["action"] == "brew"
    receipt = {"command_id": command["command_id"], "event_id": "done", "executed": True}
    _ingest(client, a, "done")
    _ingest(client, b, "done")
    assert client.post(f"{ROOT}/step/{SCOPE}", headers=b, json=receipt).status_code == 409
    assert client.post(f"{ROOT}/step/{SCOPE}", headers=a, json=receipt).json()["applied"]
    # A receipt proves only that a step ran. The shelf may have been stocked by another character.
    assert client.get(path, headers=a).json()["active"]["goal_id"] == goal_id
    _ingest(client, a, "inventory")
    observed = {"event_id": "inventory", "tick": 10, "opportunities": [{**WORLD["opportunities"][0], "level": 2}]}
    if attribute_effect:
        observed["effect_command_id"] = command["command_id"]
    result = client.post(f"{ROOT}/consider/{SCOPE}", headers=a, json=observed)
    assert result.status_code == 200, result.text
    assert result.json()["status"] == status and result.json()["active"] is None
    assert client.get(path, headers=a).json()["history"][-1]["status"] == status
    assert client.delete(f"/v1/expectations/{SCOPE}", headers=a).json()["applied"]
    erased = client.get(path, headers=a).json()
    assert erased["active"] is None and erased["history"] == []
    assert client.get(path, headers=b).json()["active"]["goal_id"] == other_id
    usage = client.get("/v1/tenant/usage", headers=a).json()
    # Six writes through the decision, four for execution, two to check the effect, one for deletion.
    assert usage["write_ticks_today"] == 13 and usage["active_scopes"] == 1


def test_rejects_supplied_targets_or_stale_observations(client: TestClient) -> None:
    _ingest(client, OP, "recent")
    path = f"{ROOT}/consider/{SCOPE}"
    current = {**WORLD, "event_id": "recent"}
    for invalid in (
        {"tick": True},
        {"scope_id": "other"},
        {"target": 2},
        {"opportunities": ["brew"]},
        {"effect_command_id": 1},
    ):
        assert client.post(path, headers=OP, json={**current, **invalid}).status_code == 422
    claim = {**current, "goal_id": "g", "effect_command_id": "c"}
    assert client.post(f"{ROOT}/claim/{SCOPE}", headers=OP, json=claim).status_code == 422
    assert client.post(path, headers=OP, json=WORLD).status_code == 409
    receipt = {"event_id": "recent", "command_id": "c", "executed": "yes"}
    assert client.post(f"{ROOT}/step/{SCOPE}", headers=OP, json=receipt).status_code == 422
    assert client.get(f"{ROOT}/{SCOPE}", headers=OP).json()["active"] is None
