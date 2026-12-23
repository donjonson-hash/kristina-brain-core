"""DELETE /v1/scope: a person's erasure request over HTTP, inside one tenant."""

import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from kristina_brain import AsyncSQLiteStateStore, FixedClock
from kristina_brain.control_plane import create_control_plane_app
from kristina_brain.erasure import SCOPE_TABLES
from kristina_brain.live_observatory import _HOMEOSTASIS_SCOPES, get_scope_homeostasis

OP = {"X-API-Key": "master-key"}
SCOPE = "npc:guest/world:one/player:7"
ERASE = f"/v1/scope/{SCOPE}"


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "cloud.db"


@pytest.fixture
def client(db: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.delenv("BRAIN_TENANT_REGISTRY_DB", raising=False)
    app = create_control_plane_app(
        store=AsyncSQLiteStateStore(db), api_key="master-key", webhook_url="",
        clock=FixedClock(datetime(2026, 1, 1, 12, tzinfo=UTC)),
    )
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _tenant(c: TestClient, name: str, **limits: int) -> dict[str, str]:
    r = c.post("/v1/admin/tenants", headers=OP, json={"tenant_id": name, **limits})
    assert r.status_code == 200, r.text
    return {"X-API-Key": r.json()["api_key"]}


def _talk(c: TestClient, key: dict[str, str], scope: str = SCOPE, event: str = "e1") -> None:
    body = {"scope_id": scope, "event_id": event, "user_input": "My secret.",
            "appraisal": {"reaction": "warmth", "intensity": 0.9, "reflection": "I remember.",
                          "interest_action": "open", "topic": "secret", "source_quote": "secret"}}
    assert c.post("/v1/ingest", headers=key, json=body).status_code == 200
    assert c.post(f"/v1/reply/{scope}", headers=key, json={"reply_id": f"r{event}", "reply_text": "Hm."}).status_code == 200
    assert c.post(f"/v1/heartbeat/{scope}", headers=key, json={}).status_code == 200


def _rows(db: Path, internal: str) -> int:
    with sqlite3.connect(db) as conn:
        core = sum(conn.execute(
            f"SELECT COUNT(*) FROM {t.name} WHERE {t.column} = ?", (t.key(internal),)).fetchone()[0]
            for t in SCOPE_TABLES)
        registry = conn.execute(
            "SELECT COUNT(*) FROM brain_tenant_scopes WHERE internal_scope_id = ?", (internal,)).fetchone()[0]
    return int(core + registry)


def test_erasure_leaves_nothing_of_this_person_and_everything_of_others(client: TestClient, db: Path) -> None:
    a, b = _tenant(client, "alpha"), _tenant(client, "beta")
    _talk(client, a)
    _talk(client, a, SCOPE + "0")
    _talk(client, b)
    get_scope_homeostasis(f"t$alpha${SCOPE}")
    others = _rows(db, f"t$alpha${SCOPE}0"), _rows(db, f"t$beta${SCOPE}")
    assert _rows(db, f"t$alpha${SCOPE}") > 1

    r = client.delete(ERASE, headers=a)
    assert r.status_code == 200, r.text
    done = r.json()
    assert done["scope_id"] == SCOPE and done["erased"] is True
    assert done["registry_entries"] == 1 and done["retained_shared"] == []
    assert "t$" not in r.text and "secret" not in r.text
    assert _rows(db, f"t$alpha${SCOPE}") == 0
    assert f"t$alpha${SCOPE}" not in _HOMEOSTASIS_SCOPES
    assert (_rows(db, f"t$alpha${SCOPE}0"), _rows(db, f"t$beta${SCOPE}")) == others

    again = client.delete(ERASE, headers=a).json()
    assert again["erased"] is False and again["registry_entries"] == 0
    assert _rows(db, f"t$alpha${SCOPE}") == 0  # the request itself leaves no trace either
    _talk(client, a)  # the same event id is new again
    assert client.get("/v1/tenant/usage", headers=a).json()["active_scopes"] == 2


def test_spent_quota_does_not_block_erasure(client: TestClient, db: Path) -> None:
    key = _tenant(client, "alpha", daily_tick_limit=3, max_scopes=1)
    _talk(client, key)
    assert client.post(f"/v1/heartbeat/{SCOPE}", headers=key, json={}).status_code == 429
    assert client.delete(ERASE, headers=key).status_code == 200
    assert _rows(db, f"t$alpha${SCOPE}") == 0


def test_erasure_needs_a_key_and_stays_in_its_tenant(client: TestClient, db: Path) -> None:
    a, b = _tenant(client, "alpha"), _tenant(client, "beta")
    _talk(client, a)
    before = _rows(db, f"t$alpha${SCOPE}")
    assert client.delete(ERASE).status_code == 401
    for key in ({}, b):
        assert client.delete(f"/v1/scope/t$alpha${SCOPE}", headers=key).status_code == 403
    assert client.delete(ERASE, headers=b).json()["erased"] is False
    assert _rows(db, f"t$alpha${SCOPE}") == before


@pytest.mark.parametrize("tail,headers", [("", {"X-Brain-Tenant": "alpha"}), ("t$alpha$", {})])
def test_operator_can_erase_for_a_tenant(client: TestClient, db: Path, tail: str, headers: dict[str, str]) -> None:
    _talk(client, _tenant(client, "alpha"))
    r = client.delete(f"/v1/scope/{tail}{SCOPE}", headers={**OP, **headers})
    assert r.status_code == 200 and r.json()["registry_entries"] == 1
    assert _rows(db, f"t$alpha${SCOPE}") == 0


def test_a_failure_is_never_reported_as_done_and_can_be_retried(client: TestClient, db: Path) -> None:
    key = _tenant(client, "alpha")
    _talk(client, key)
    registry = client.app.state.tenant_registry  # type: ignore[attr-defined]
    with patch.object(registry, "forget_scope", side_effect=sqlite3.OperationalError("database is locked")):
        assert client.delete(ERASE, headers=key).status_code == 500
    r = client.delete(ERASE, headers=key)
    assert r.status_code == 200 and r.json()["erased"] is True
    assert _rows(db, f"t$alpha${SCOPE}") == 0


def test_blank_scope_is_refused(client: TestClient) -> None:
    assert client.delete("/v1/scope/", headers=OP).status_code == 422
    assert client.delete("/v1/scope/", headers=_tenant(client, "alpha")).status_code == 422
