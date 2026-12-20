"""Relationship expectations over the authenticated, tenant-scoped API."""

from collections.abc import Iterator
from pathlib import Path
from urllib.parse import quote

import httpx
import pytest
from fastapi.testclient import TestClient

from kristina_brain import AsyncSQLiteStateStore
from kristina_brain.control_plane import create_control_plane_app

OP = {"X-API-Key": "master-key"}
SCOPE = "npc:guide/player:1"
ROOT = "/v1/expectations"
OPEN = {"expectation_id": "e1", "key": "meet_at_camp", "source_event_id": "invite"}
RESOLVE = {"expectation_id": "e1", "outcome_event_id": "check", "outcome": "occurred"}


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
    body = {"scope_id": SCOPE, "event_id": event, "user_input": "camp update", "reaction": "neutral"}
    r = c.post("/v1/ingest", headers=headers, json=body)
    assert r.status_code == 200, r.text


def test_authentication_and_namespace_guard_cover_every_route(client: TestClient) -> None:
    tenant = _tenant(client, "beta")
    for method, path, body in [
        ("POST", f"{ROOT}/open", OPEN),
        ("POST", f"{ROOT}/resolve", RESOLVE),
        ("GET", ROOT, None),
        ("DELETE", ROOT, None),
    ]:
        assert client.request(method, f"{path}/{SCOPE}", json=body).status_code == 401
        assert client.request(method, f"{path}/t$other${SCOPE}", headers=tenant, json=body).status_code == 403


def test_same_ids_across_tenants_have_independent_evidence_and_erasure(client: TestClient) -> None:
    a, b = _tenant(client, "acme"), _tenant(client, "beta")
    path = f"{ROOT}/{SCOPE}"
    for headers, outcome in [(a, "occurred"), (b, "did_not_occur")]:
        assert client.get(path, headers=headers).json()["pending"] == []
        _event(client, headers, "invite")
        # The tenant telemetry middleware must never invent extra belief keys.
        body = {**OPEN, "key": "slow_modes", "prediction": 0.25}
        opened = client.post(f"{ROOT}/open/{SCOPE}", headers=headers, json=body)
        assert opened.status_code == 200, opened.text
        assert opened.json()["pending"][0]["prediction"] == 0.25
        _event(client, headers, "check")
        resolved = client.post(f"{ROOT}/resolve/{SCOPE}", headers=headers, json={**RESOLVE, "outcome": outcome})
        assert resolved.status_code == 200 and resolved.json()["applied"], resolved.text
        assert "t$" not in resolved.text and "scope_id" not in resolved.json()
        assert set(resolved.json()["beliefs"]) == {"slow_modes"}
    assert client.get(path, headers=a).json()["beliefs"]["slow_modes"]["positive"] == 1
    assert client.delete(path, headers=a).json()["applied"]
    cleared = client.get(path, headers=a).json()
    assert not cleared["pending"] and not cleared["history"] and not cleared["beliefs"]
    assert client.get(path, headers=b).json()["beliefs"]["slow_modes"]["negative"] == 1
    usage = client.get("/v1/tenant/usage", headers=a).json()
    assert usage["write_ticks_today"] == 5 and usage["active_scopes"] == 1


def test_malformed_or_stale_observations_cannot_teach_a_belief(client: TestClient) -> None:
    _event(client, OP, "invite")
    for bad in ({"scope_id": "other"}, {"prediction": True}, {"prediction": "0.5"}, {"prediction": 1.1}):
        assert client.post(f"{ROOT}/open/{SCOPE}", headers=OP, json={**OPEN, **bad}).status_code == 422
    assert client.post(f"{ROOT}/open/{SCOPE}", headers=OP, json=OPEN).json()["applied"]
    _event(client, OP, "check")
    for bad in ({"outcome": "probably"}, {"reward": 1}, {"outcome_event_id": 2}):
        assert client.post(f"{ROOT}/resolve/{SCOPE}", headers=OP, json={**RESOLVE, **bad}).status_code == 422
    _event(client, OP, "other")
    assert client.post(f"{ROOT}/resolve/{SCOPE}", headers=OP, json=RESOLVE).status_code == 409
    state = client.get(f"{ROOT}/{SCOPE}", headers=OP).json()
    assert len(state["pending"]) == 1 and not state["history"] and not state["beliefs"]


async def test_slash_and_literal_percent_escape_cannot_clear_each_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BRAIN_TENANT_REGISTRY_DB", raising=False)
    app = create_control_plane_app(store=AsyncSQLiteStateStore(tmp_path / "path.db"), api_key="master-key")
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        created = await c.post("/v1/admin/tenants", headers=OP, json={"tenant_id": "escapes"})
        tenant = {"X-API-Key": created.json()["api_key"]}
        for n, scope in enumerate(("a/b", "a%2Fb")):
            body = {"scope_id": scope, "event_id": f"e{n}", "user_input": "tick", "reaction": "neutral"}
            assert (await c.post("/v1/ingest", headers=tenant, json=body)).status_code == 200
            opened = await c.post(
                f"{ROOT}/open/{quote(scope, safe='')}", headers=tenant, json={**OPEN, "source_event_id": f"e{n}"}
            )
            assert opened.status_code == 200, opened.text
        erased = await c.delete(f"{ROOT}/a%252Fb", headers=tenant)
        assert erased.json()["applied"]
        assert not (await c.get(f"{ROOT}/a%252Fb", headers=tenant)).json()["pending"]
        assert (await c.get(f"{ROOT}/a%2Fb", headers=tenant)).json()["pending"][0]["source_event_id"] == "e0"


def test_synthetic_result_is_rejected_without_consuming_the_tenant_question(client: TestClient) -> None:
    headers = _tenant(client, "gamma")
    source = {
        "author_id": "guest", "observer_id": "guide", "channel": "observation",
        "occurred_at": "2026-12-19T00:00:00Z",
    }
    for event, kind in (("invite", "reported"), ("check", "synthetic"), ("roster", "confirmed")):
        _event(client, headers, event)
        record = dict(source, event_id=event, source_id=f"s.{event}", kind=kind)
        assert client.post(f"/v1/memory/source/{SCOPE}", headers=headers, json=record).status_code == 200
        if event == "invite":
            assert client.post(f"{ROOT}/open/{SCOPE}", headers=headers, json=OPEN).json()["applied"]
            continue
        answer = client.post(
            f"{ROOT}/resolve/{SCOPE}", headers=headers, json=dict(RESOLVE, outcome_event_id=event),
        )
        if kind == "synthetic":
            assert answer.status_code == 409
            pending = client.get(f"{ROOT}/{SCOPE}", headers=headers).json()
            assert len(pending["pending"]) == 1 and not pending["beliefs"] and not pending["history"]
        else:
            assert answer.status_code == 200
            assert answer.json()["history"][0]["outcome_origin"]["source_id"] == "s.roster"
    assert client.delete(f"{ROOT}/{SCOPE}", headers=headers).json()["applied"]
    stale = dict(OPEN, source_event_id="roster")
    assert client.post(f"{ROOT}/open/{SCOPE}", headers=headers, json=stale).status_code == 409
