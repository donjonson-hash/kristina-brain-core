"""ADR-0003, PR C: characters over HTTP, isolated per tenant by the gateway."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from kristina_brain import AsyncSQLiteStateStore, FixedClock
from kristina_brain.control_plane import create_control_plane_app

OP = {"X-API-Key": "master-key"}
NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
SHY = {"display_name": "Tor", "traits": {"extraversion": 0.1, "neuroticism": 0.9}, "proactive_threshold": 1.0}
EAGER = {"display_name": "Lia", "traits": {"extraversion": 0.95, "neuroticism": 0.1}, "proactive_threshold": 0.05}


@pytest.fixture
def client(tmp_path: Path):
    for key in ("BRAIN_CONTROL_NO_AUTH", "BRAIN_CONTROL_API_KEY"):
        os.environ.pop(key, None)
    # Pinned to midday: with the wall clock both NPCs answer "quiet_hours" at night and
    # the test comparing their decisions failed whenever CI ran between 23:00 and 07:00.
    app = create_control_plane_app(store=AsyncSQLiteStateStore(tmp_path / "api.db"), api_key="master-key",
                                   clock=FixedClock(NOON, "UTC"))
    with TestClient(app) as c:
        yield c


def _tenant(client: TestClient, tenant_id: str, **limits: Any) -> dict[str, str]:
    r = client.post("/v1/admin/tenants", headers=OP, json={"tenant_id": tenant_id, **limits})
    assert r.status_code == 200, r.text
    return {"X-API-Key": r.json()["api_key"]}


def test_operator_crud(client: TestClient) -> None:
    r = client.put("/v1/characters/guard", headers=OP, json=SHY)
    assert r.status_code == 200, r.text
    assert r.json()["character_id"] == "guard" and r.json()["effective"]["proactive_threshold"] == 1.0
    got = client.get("/v1/characters/guard", headers=OP).json()
    assert got["sheet"] == SHY and got["rev"] == 1
    assert client.delete("/v1/characters/guard", headers=OP).json() == {"deleted": True}
    assert client.get("/v1/characters/guard", headers=OP).status_code == 404


def test_invalid_sheet_is_422_and_auth_is_required(client: TestClient) -> None:
    assert client.put("/v1/characters/bad", headers=OP, json={"proactive_threshold": 9}).status_code == 422
    assert client.put("/v1/characters/bad", headers=OP, json={"no_such": 1}).status_code == 422
    assert client.get("/v1/characters/guard").status_code in (401, 403)


def test_tenants_have_separate_characters_with_the_same_name(client: TestClient) -> None:
    acme, beta = _tenant(client, "acme"), _tenant(client, "beta")
    assert client.put("/v1/characters/guard", headers=acme, json=SHY).status_code == 200
    assert client.get("/v1/characters/guard", headers=beta).status_code == 404  # not acme's
    assert client.put("/v1/characters/guard", headers=beta, json=EAGER).status_code == 200
    a = client.get("/v1/characters/guard", headers=acme).json()
    b = client.get("/v1/characters/guard", headers=beta).json()
    assert a["character_id"] == "guard" == b["character_id"]  # the internal namespace never leaks
    assert a["effective"]["proactive_threshold"] == 1.0 and b["effective"]["proactive_threshold"] == 0.05
    assert client.get("/v1/characters/t$acme$guard", headers=beta).status_code == 403


def test_npcs_follow_their_characters_through_ingest_and_heartbeat(client: TestClient) -> None:
    acme = _tenant(client, "acme")
    client.put("/v1/characters/shy", headers=acme, json=SHY)
    client.put("/v1/characters/eager", headers=acme, json=EAGER)
    for npc, character in (("npc:tor", "shy"), ("npc:lia", "eager")):
        r = client.post("/v1/ingest", headers=acme, json={
            "scope_id": npc, "event_id": f"e-{npc}", "user_input": "hello there", "character_id": character,
        })
        assert r.status_code == 200, r.text
    tor = client.post("/v1/heartbeat/npc:tor", headers=acme, json={}).json()
    lia = client.post("/v1/heartbeat/npc:lia", headers=acme, json={}).json()
    assert tor["effective_decision"]["action"] == "none"
    assert lia["effective_decision"]["reason"] != tor["effective_decision"]["reason"]
    state = client.get("/v1/state/npc:tor", headers=acme).json()
    assert state["fast_state"]["traits"]["neuroticism"] == 0.9  # the state shows the NPC's own character


def test_heartbeat_can_bind_a_character_too(client: TestClient) -> None:
    acme = _tenant(client, "acme")
    client.put("/v1/characters/shy", headers=acme, json=SHY)
    r = client.post("/v1/heartbeat/npc:tor", headers=acme, json={"character_id": "shy"})
    assert r.status_code == 200, r.text
    assert r.json()["effective_decision"]["action"] == "none"


def test_a_tenant_cannot_use_another_tenants_character(client: TestClient) -> None:
    acme, beta = _tenant(client, "acme"), _tenant(client, "beta")
    client.put("/v1/characters/guard", headers=acme, json=SHY)
    unknown = client.post("/v1/ingest", headers=beta, json={
        "scope_id": "npc:x", "event_id": "e1", "user_input": "hi", "character_id": "guard"})
    assert unknown.status_code == 422  # beta has no 'guard'
    spoof = client.post("/v1/ingest", headers=beta, json={
        "scope_id": "npc:x", "event_id": "e2", "user_input": "hi", "character_id": "t$acme$guard"})
    assert spoof.status_code == 403
    spoof_hb = client.post("/v1/heartbeat/npc:x", headers=beta, json={"character_id": "t$acme$guard"})
    assert spoof_hb.status_code == 403


def test_tenant_profile_is_its_default_character(client: TestClient) -> None:
    acme = _tenant(client, "acme")
    before = client.get("/v1/profile", headers=acme).json()
    assert before["tenant"]["tenant_id"] == "acme"
    r = client.put("/v1/characters/__default__", headers=acme, json={"timezone": "Asia/Tokyo", "display_name": "Acme NPC"})
    assert r.status_code == 200, r.text
    after = client.get("/v1/profile", headers=acme).json()
    assert after["timezone"] == "Asia/Tokyo" and after["display_name"] == "Acme NPC"
    assert client.get("/v1/profile", headers=OP).json()["timezone"] != "Asia/Tokyo"  # the global profile is untouched
    assert client.put("/v1/profile", headers=acme, json={"proactive_threshold": 0.5}).status_code == 403


def test_characters_count_against_the_plan_quota(client: TestClient) -> None:
    small = _tenant(client, "small", max_scopes=2)
    assert client.put("/v1/characters/a", headers=small, json=SHY).status_code == 200
    assert client.put("/v1/characters/b", headers=small, json=SHY).status_code == 200
    assert client.put("/v1/characters/c", headers=small, json=SHY).status_code == 429


def test_character_line_routes_are_wired_and_validated(client: TestClient) -> None:
    """Линии персонажей (ADR-0008 шаг 3): маршруты на месте, ошибки — 422, auth обязателен."""
    r = client.post(
        "/v1/characters/guard/spawn-instance",
        headers=OP,
        json={"source_scope_id": "nope", "target_scope_id": "child", "alpha": 0.4, "threshold": 1.0},
    )
    assert r.status_code == 422, r.text
    assert "no learned state" in r.json()["detail"]
    r2 = client.post("/v1/characters/guard/reset-traits", headers=OP, json={"threshold": 1.0})
    assert r2.status_code == 422, r2.text
    assert client.post("/v1/characters/guard/spawn-instance", json={}).status_code in (401, 403)


def test_character_line_math_through_http(client: TestClient) -> None:
    """Математика линий персонажа проверяется целиком через HTTP (событие → наследование → сброс)."""
    acme = _tenant(client, "acme")
    # Профиль тенанта — его лист __default__ (ADR-0003): включаем лестницу и оси дрейфа.
    r = client.put(
        "/v1/characters/__default__",
        headers=acme,
        json={"governor_in_decisions": True, "governor_axes": ["attachment", "impulsivity"]},
    )
    assert r.status_code == 200, r.text
    assert client.put("/v1/characters/hero", headers=acme, json=SHY).status_code == 200

    # Клиент шлёт явное событие дрейфа (MATHSPEC §11: события, не текст).
    r = client.post("/v1/governor/drift/parent", headers=acme, json={"drift_delta": {"attachment": 0.6}})
    assert r.status_code == 200, r.text

    # Наследование: child = α·parent + (1−α)·prior (id тенанта шлюз неймспейсит сам).
    r = client.post(
        "/v1/characters/hero/spawn-instance",
        headers=acme,
        json={
            "source_scope_id": "parent",
            "target_scope_id": "child",
            "alpha": 0.4,
            "threshold": 1.0,
            "prior": {"impulsivity": 0.4},
        },
    )
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["drift"] == {"attachment": 0.24, "impulsivity": 0.24}
    assert out["maladaptation_reset"] is False
    assert out["synapse_weights"]  # выученные веса синапсов унаследованы контуром ребёнка

    # Сброс плохо приспособленных: 0.24 → 0.03 (остаток 0.125) под давлением среды.
    r = client.post(
        "/v1/characters/hero/reset-traits",
        headers=acme,
        json={"scope_id": "child", "pressure": 1.0, "threshold": 0.1},
    )
    assert r.status_code == 200, r.text
    assert r.json()["maladaptation_reset"] is True
    assert r.json()["drift"] == {"attachment": 0.03, "impulsivity": 0.03}

    # Обратная связь и подсказка — та же клиентская поверхность (шаг 2).
    assert client.post("/v1/governor/feedback/parent", headers=acme, json={"improved": False}).status_code == 200
    assert client.post("/v1/governor/guidance/parent", headers=acme, json={}).status_code == 200
