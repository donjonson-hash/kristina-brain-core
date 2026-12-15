"""Tenant-local retrieval, dreamed associations and observed evidence over HTTP."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kristina_brain import AsyncSQLiteStateStore
from kristina_brain.control_plane import create_control_plane_app

OP = {"X-API-Key": "master-key"}
SCOPE = "npc:guest/world:one/player:7"
RECALL = f"/v1/memory/recall/{SCOPE}"
DREAM = f"/v1/memory/dream/{SCOPE}"
OBSERVED = {"subject": "visit-1", "relation": "place", "value": "cafe"}
IMAGINED = {"subject": "visit-2", "relation": "place", "value": "lounge"}
SLEEP = {"reply_id": "wake", "facts": [IMAGINED], "cues": ["cup"]}
REPLY = {"reply_id": "wake", "reply_text": "Private dream text.", "is_proactive": True}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.delenv("BRAIN_TENANT_REGISTRY_DB", raising=False)
    app = create_control_plane_app(store=AsyncSQLiteStateStore(tmp_path / "memory.db"), api_key="master-key")
    with TestClient(app) as c:
        yield c


def _tenant(c: TestClient, name: str) -> dict[str, str]:
    r = c.post("/v1/admin/tenants", headers=OP, json={"tenant_id": name})
    assert r.status_code == 200, r.text
    return {"X-API-Key": r.json()["api_key"]}


def test_memory_access_requires_auth_and_does_not_let_tenants_supply_another_namespace(client: TestClient) -> None:
    tenant = _tenant(client, "alpha")
    for path, body in [(RECALL, {}), (DREAM, SLEEP)]:
        assert client.post(path, json=body).status_code == 401
        spoofed = path.replace(SCOPE, f"t$beta${SCOPE}")
        assert client.post(spoofed, headers=tenant, json=body).status_code == 403


def test_recall_checks_evidence_separately_from_dreams_without_charging_writes(client: TestClient) -> None:
    a, b = _tenant(client, "alpha"), _tenant(client, "beta")
    event = {"scope_id": SCOPE, "event_id": "visit", "user_input": "Private event text.", "reaction": "neutral"}
    scene = {"event_id": "visit", "source": "observed", "facts": [OBSERVED], "cues": ["cup"]}
    assert client.post("/v1/ingest", headers=a, json=event).status_code == 200
    assert client.post(f"/v1/scene/{SCOPE}", headers=a, json=scene).json()["applied"]
    assert client.post(f"/v1/reply/{SCOPE}", headers=a, json=REPLY).json()["accepted"]
    assert client.post(DREAM, headers=a, json=SLEEP).json()["applied"]
    query = {"cues": ["cup"], "probe": [IMAGINED]}
    result = client.post(RECALL, headers=a, json=query)
    assert result.status_code == 200, result.text
    assert result.json()["probe"]["status"] == "unknown"
    assert any(row.get("source") == "dream" and row.get("event_id") == "wake" for row in result.json()["working"])
    assert "Private" not in result.text and "t$" not in result.text
    exact = client.post(RECALL, headers=a, json={**query, "limit": 1, "probe": [OBSERVED]}).json()
    assert exact["probe"]["status"] == "verified" and len(exact["working"]) == 1
    assert exact["revision"] == result.json()["revision"]
    assert client.get("/v1/tenant/usage", headers=a).json()["write_ticks_today"] == 4
    for path, headers in [(RECALL, b), (RECALL + "-other", a)]:
        other = client.post(path, headers=headers, json={**query, "probe": [OBSERVED]}).json()
        assert other["probe"]["status"] == "unknown" and other["working"] == []
    assert client.delete(f"/v1/expectations/{SCOPE}", headers=a).json()["applied"]
    assert client.post(RECALL, headers=a, json=query).json()["working"] == []
    assert client.post(DREAM, headers=a, json=SLEEP).status_code == 409


def test_past_episode_does_not_move_the_party_or_cross_tenant_boundaries(client: TestClient) -> None:
    a, b = _tenant(client, "alpha"), _tenant(client, "beta")
    now = {"subject": "party", "relation": "place", "value": "cafe"}
    then = {**now, "value": "lounge"}
    for observation in (
        {"event_id": "arrival", "source": "observed", "facts": [now]},
        {"event_id": "account", "source": "confirmed", "facts": [then], "episode_id": "evening"},
    ):
        event = {"scope_id": SCOPE, "event_id": observation["event_id"], "user_input": "update", "reaction": "neutral"}
        assert client.post("/v1/ingest", headers=a, json=event).status_code == 200
        saved = client.post(f"/v1/scene/{SCOPE}", headers=a, json=observation)
        assert saved.status_code == 200 and saved.json()["applied"], saved.text

    live = client.get(f"/v1/scene/{SCOPE}", headers=a).json()
    assert [fact["value"] for fact in live["facts"]] == ["cafe"]
    for headers, extra, expected in (
        (a, {}, "contradicted"),
        (a, {"episode_id": "evening"}, "verified"),
        (a, {"episode_id": "another-evening"}, "unknown"),
        (b, {"episode_id": "evening"}, "unknown"),
    ):
        result = client.post(RECALL, headers=headers, json={"probe": [then], **extra})
        assert result.status_code == 200 and result.json()["probe"]["status"] == expected, result.text


def test_rejected_or_malformed_dream_cannot_supply_evidence(client: TestClient) -> None:
    assert client.post(f"/v1/reply/{SCOPE}", headers=OP, json=REPLY).json()["accepted"]
    assert client.post(DREAM, headers=OP, json={**SLEEP, "reply_id": "other"}).status_code == 409
    for invalid in (
        {"source": "confirmed"}, {"scope_id": "other"}, {"episode_id": "evening"},
        {"facts": []}, {"facts": [IMAGINED] * 17},
        {"facts": [{**IMAGINED, "value": None, "replaces": "visit"}]},
        {"facts": [{**IMAGINED, "value": "free form text"}]}, {"cues": ["private message"]},
    ):
        assert client.post(DREAM, headers=OP, json={**SLEEP, **invalid}).status_code == 422
    for invalid in (
        {"limit": True}, {"limit": 0}, {"limit": 17}, {"limit": "1"}, {"cues": [1]},
        {"cues": ["a"] * 17}, {"probe": []}, {"probe": [OBSERVED] * 9},
        {"probe": [{**OBSERVED, "replaces": "visit"}]}, {"probe": [{**OBSERVED, "value": None}]},
    ):
        assert client.post(RECALL, headers=OP, json=invalid).status_code == 422
    assert client.post(RECALL, headers=OP, json={}).json()["working"] == []
