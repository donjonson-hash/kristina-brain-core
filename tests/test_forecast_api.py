"""Player forecast over HTTP (ADR-0007): schemas, the combined call, tenants, deletion."""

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
ACTIONS = ["attack", "block", "dodge", "heal", "idle"]
SCHEMA = {"version": 1, "actions": ACTIONS, "features": {"distance": ["near", "far"]}}
NEAR = {"distance": "near"}


def _app(db: Path) -> Any:
    for key in ("BRAIN_CONTROL_NO_AUTH", "BRAIN_CONTROL_API_KEY", "BRAIN_TENANT_REGISTRY_DB"):
        os.environ.pop(key, None)
    return create_control_plane_app(store=AsyncSQLiteStateStore(db), api_key="master-key",
                                    clock=FixedClock(NOON, "UTC"))


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "cloud.db"


@pytest.fixture
def client(db: Path):
    with TestClient(_app(db)) as c:
        yield c


def _tenant(client: TestClient, tenant_id: str, **limits: Any) -> dict[str, str]:
    r = client.post("/v1/admin/tenants", headers=OP, json={"tenant_id": tenant_id, **limits})
    assert r.status_code == 200, r.text
    return {"X-API-Key": r.json()["api_key"]}


def _step(client: TestClient, headers: dict[str, str], observations: list[dict[str, Any]],
          predict: list[dict[str, Any]] | None = None, schema: str = "duel") -> dict[str, Any]:
    r = client.post(f"/v1/forecast/step/{schema}", headers=headers,
                    json={"observations": observations, "predict": predict or []})
    assert r.status_code == 200, r.text
    body: dict[str, Any] = r.json()
    return body


def _combo(player: str, rounds: int) -> list[dict[str, Any]]:
    """attack, attack, dodge, repeated: a pattern the history chain must learn."""
    seq = ["attack", "attack", "dodge"] * rounds
    return [{"player_id": player, "action": a, "features": NEAR} for a in seq]


def test_schema_registration_is_versioned_and_immutable(client: TestClient) -> None:
    r = client.put("/v1/forecast/schemas/duel", headers=OP, json=SCHEMA)
    assert r.status_code == 200 and r.json()["status"] == "created"
    assert client.put("/v1/forecast/schemas/duel", headers=OP, json=SCHEMA).json()["status"] == "unchanged"
    changed = {**SCHEMA, "actions": [*ACTIONS, "parry"]}
    assert client.put("/v1/forecast/schemas/duel", headers=OP, json=changed).status_code == 409
    assert client.put("/v1/forecast/schemas/duel", headers=OP, json={**changed, "version": 3}).status_code == 422
    got = client.get("/v1/forecast/schemas/duel", headers=OP).json()
    assert got["version"] == 1 and got["versions"] == [1] and got["name"] == "duel"
    assert client.put("/v1/forecast/schemas/duel", headers=OP, json={**SCHEMA, "actions": ["one"]}).status_code == 422
    assert client.get("/v1/forecast/schemas/nope", headers=OP).status_code == 404


def test_step_learns_a_pattern_and_reports_metrics(client: TestClient) -> None:
    client.put("/v1/forecast/schemas/duel", headers=OP, json=SCHEMA)
    for _ in range(4):
        _step(client, OP, _combo("hero", 10))
    out = _step(client, OP, [{"player_id": "hero", "action": "attack", "features": NEAR},
                             {"player_id": "hero", "action": "attack", "features": NEAR}],
                predict=[{"player_id": "hero", "features": NEAR}])
    pred = out["predictions"][0]
    assert pred["top_action"] == "dodge" and pred["top_probability"] > 0.6
    assert sum(pred["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert pred["zone"] in ("counter", "mixed", "default")
    _step(client, OP, [{"player_id": "hero", "action": "dodge", "features": NEAR}])
    metrics = client.get("/v1/forecast/metrics/duel", headers=OP).json()
    v1 = metrics["by_version"]["1"]
    assert v1["decisions"] == 123 and v1["accuracy"] > 0.5
    assert metrics["counter_policy"]["decisions"] == 1  # the prediction got its outcome
    assert metrics["players"] == 1


def test_state_survives_a_restart(db: Path) -> None:
    with TestClient(_app(db)) as c:
        c.put("/v1/forecast/schemas/duel", headers=OP, json=SCHEMA)
        _step(c, OP, _combo("hero", 30))
    with TestClient(_app(db)) as c:
        out = _step(c, OP, [], predict=[{"player_id": "hero", "features": NEAR}])
        assert out["predictions"][0]["probabilities"]["attack"] > 0.4


def test_raw_player_ids_never_reach_the_database(client: TestClient, db: Path) -> None:
    client.put("/v1/forecast/schemas/duel", headers=OP, json=SCHEMA)
    _step(client, OP, _combo("steam:7656119-secret-id", 3))
    assert b"steam:7656119-secret-id" not in db.read_bytes()
    wal = db.with_name(db.name + "-wal")
    if wal.exists():
        assert b"steam:7656119-secret-id" not in wal.read_bytes()


def test_invalid_requests(client: TestClient) -> None:
    assert client.post("/v1/forecast/step/duel", headers=OP, json={}).status_code == 404
    client.put("/v1/forecast/schemas/duel", headers=OP, json=SCHEMA)
    bad_bodies = [
        {"observations": [{"player_id": "p", "action": "fly", "features": NEAR}]},
        {"observations": [{"player_id": "p", "action": "attack", "features": {"distance": "mid"}}]},
        {"observations": [{"player_id": "p", "action": "attack", "features": {"other": "x"}}]},
        {"observations": [{"player_id": "", "action": "attack"}]},
        {"observations": "nope"},
        {"observations": [{"player_id": "p", "action": "attack"}] * 501},
        {"predict": [{"player_id": "p"}] * 101},
    ]
    for body in bad_bodies:
        assert client.post("/v1/forecast/step/duel", headers=OP, json=body).status_code == 422, body
    # features are optional: a decision without them trains the history chain only
    assert client.post("/v1/forecast/step/duel", headers=OP,
                       json={"observations": [{"player_id": "p", "action": "attack"}]}).status_code == 200


def test_tenants_are_isolated_and_pay_ticks(client: TestClient) -> None:
    acme, beta = _tenant(client, "acme"), _tenant(client, "beta")
    assert client.put("/v1/forecast/schemas/duel", headers=acme, json=SCHEMA).status_code == 200
    assert client.post("/v1/forecast/step/duel", headers=beta, json={}).status_code == 404  # not acme's
    assert client.get("/v1/forecast/metrics/duel", headers=beta).status_code == 404
    assert client.post("/v1/forecast/step/t$acme$duel", headers=beta, json={}).status_code == 403
    assert client.put("/v1/forecast/schemas/duel", headers=beta, json=SCHEMA).json()["status"] == "created"
    _step(client, acme, _combo("hero", 10))
    usage = client.get("/v1/tenant/usage", headers=acme).json()
    assert usage["write_ticks_today"] == 2 and usage["active_scopes"] == 1  # schema write + one step; the schema is a scope
    out = _step(client, beta, [], predict=[{"player_id": "hero", "features": NEAR}])
    # beta's "hero" is a different player: nothing learned from acme's
    assert out["predictions"][0]["top_probability"] < 0.4


def test_daily_tick_limit_applies(client: TestClient) -> None:
    small = _tenant(client, "small", daily_tick_limit=2)
    assert client.put("/v1/forecast/schemas/duel", headers=small, json=SCHEMA).status_code == 200
    assert client.post("/v1/forecast/step/duel", headers=small, json={}).status_code == 200
    assert client.post("/v1/forecast/step/duel", headers=small, json={}).status_code == 429


def test_new_version_migrates_population_now_and_players_lazily(client: TestClient) -> None:
    client.put("/v1/forecast/schemas/duel", headers=OP, json=SCHEMA)
    _step(client, OP, _combo("hero", 20))
    v2 = {"version": 2, "actions": ["strike", "block", "dodge", "heal", "idle", "parry"],
          "features": {"distance": ["near", "far"]},
          "migration": {"action_renames": {"attack": "strike"}}}
    r = client.put("/v1/forecast/schemas/duel", headers=OP, json=v2)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "migrated" and body["migration"]["renamed_actions"] == {"attack": "strike"}
    assert body["migration"]["added_actions"] == ["parry"]
    out = _step(client, OP, [{"player_id": "hero", "action": "strike", "features": NEAR},
                             {"player_id": "hero", "action": "strike", "features": NEAR}],
                predict=[{"player_id": "hero", "features": NEAR}])
    assert out["version"] == 2 and out["migrated_players"] == 1
    assert out["predictions"][0]["top_action"] == "dodge"  # the habit survived the rename
    assert client.put("/v1/forecast/schemas/duel", headers=OP, json=SCHEMA).status_code == 409  # older
    bad = {**v2, "version": 3, "migration": {"action_renames": {"nope": "strike"}}}
    assert client.put("/v1/forecast/schemas/duel", headers=OP, json=bad).status_code == 422
    assert client.get("/v1/forecast/schemas/duel", headers=OP).json()["versions"] == [1, 2]


def test_forget_deletes_a_player(client: TestClient) -> None:
    client.put("/v1/forecast/schemas/duel", headers=OP, json=SCHEMA)
    _step(client, OP, _combo("hero", 20) + _combo("other", 1))
    r = client.post("/v1/forecast/forget/duel", headers=OP, json={"player_ids": ["hero", "ghost"]})
    assert r.status_code == 200 and r.json() == {"deleted": 1}
    assert client.get("/v1/forecast/metrics/duel", headers=OP).json()["players"] == 1
    assert client.post("/v1/forecast/forget/duel", headers=OP, json={"player_ids": []}).status_code == 422
