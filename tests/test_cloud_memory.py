"""Tenant-local retrieval, dreamed associations and observed evidence over HTTP."""

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, PersonaProfile
from kristina_brain.control_plane import create_control_plane_app, sign_webhook_payload

OP = {"X-API-Key": "master-key"}
SCOPE = "npc:guest/world:one/player:7"
RECALL = f"/v1/memory/recall/{SCOPE}"
DREAM = f"/v1/memory/dream/{SCOPE}"
INTENTION = f"/v1/memory/intention/{SCOPE}"
RESOLVE = f"/v1/memory/resolve/{SCOPE}"
HEARTBEAT = f"/v1/heartbeat/{SCOPE}"
TARGET = {"subject": "draft", "relation": "status", "value": "written"}
PLAN = {"intention_id": "essay", "reply_id": "plan", "topic": "voice", "target": TARGET}
COMPLETED = {"intention_id": "essay", "event_id": "news", "outcome": "completed"}
OBSERVED = {"subject": "visit-1", "relation": "place", "value": "cafe"}
IMAGINED = {"subject": "visit-2", "relation": "place", "value": "lounge"}
SLEEP = {"reply_id": "wake", "facts": [IMAGINED], "cues": ["cup"]}
REPLY = {"reply_id": "wake", "reply_text": "Private dream text.", "is_proactive": True}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.delenv("BRAIN_TENANT_REGISTRY_DB", raising=False)
    app = create_control_plane_app(
        store=AsyncSQLiteStateStore(tmp_path / "memory.db"), api_key="master-key", webhook_url="",
        clock=FixedClock(datetime(2026, 1, 1, 12, tzinfo=UTC)),
    )
    with TestClient(app) as c:
        yield c


def _tenant(c: TestClient, name: str) -> dict[str, str]:
    r = c.post("/v1/admin/tenants", headers=OP, json={"tenant_id": name})
    assert r.status_code == 200, r.text
    return {"X-API-Key": r.json()["api_key"]}


def test_memory_access_requires_auth_and_does_not_let_tenants_supply_another_namespace(client: TestClient) -> None:
    tenant = _tenant(client, "alpha")
    for path, body in [(RECALL, {}), (DREAM, SLEEP), (INTENTION, {**PLAN, "not_before_tick": 5}), (RESOLVE, COMPLETED)]:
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


def test_pending_plans_are_scoped_and_only_later_observations_can_close_them(client: TestClient) -> None:
    a, b = _tenant(client, "alpha"), _tenant(client, "beta")
    assert client.put("/v1/characters/__default__", headers=a, json={"memory_neurons": True}).status_code == 200
    assert client.get("/v1/profile", headers=a).json()["memory_neurons"]
    assert not client.get("/v1/profile", headers=b).json()["memory_neurons"]

    for tenant, topic in [(a, "voice"), (b, "other")]:
        baseline = client.get("/v1/tenant/usage", headers=tenant).json()["write_ticks_today"]
        reply = {"reply_id": "plan", "reply_text": "Private plan."}
        assert client.post(f"/v1/reply/{SCOPE}", headers=tenant, json=reply).json()["accepted"]
        plan = {**PLAN, "topic": topic, "not_before_tick": 5}
        assert client.post(INTENTION, headers=tenant, json=plan).json()["applied"]
        assert client.post(RECALL, headers=tenant, json={"cues": [topic], "tick": 4}).json()["working"] == []
        due = client.post(RECALL, headers=tenant, json={"tick": 5, "probe": [TARGET]})
        assert due.json()["probe"]["status"] == "unknown"
        assert [row["topic"] for row in due.json()["working"]] == [topic]
        assert "Private" not in due.text and "t$" not in due.text
        assert client.get("/v1/tenant/usage", headers=tenant).json()["write_ticks_today"] == baseline + 2

    tick = client.post(HEARTBEAT, headers=a, json={"memory_tick": 5}).json()
    assert tick["memory"]["working"][0]["topic"] == "voice"
    event = {"scope_id": SCOPE, "event_id": "news", "user_input": "Update", "memory_cues": ["voice"], "memory_tick": 5}
    update = client.post("/v1/ingest", headers=a, json=event).json()
    assert update["memory"]["working"][0]["intention_id"] == "essay"
    assert client.post(RESOLVE, headers=a, json=COMPLETED).status_code == 409
    facts = {"event_id": "news", "source": "confirmed", "facts": [TARGET]}
    assert client.post(f"/v1/scene/{SCOPE}", headers=a, json=facts).json()["applied"]
    before = client.get("/v1/tenant/usage", headers=a).json()["write_ticks_today"]
    assert client.post(RESOLVE, headers=a, json=COMPLETED).json()["applied"]
    assert client.get("/v1/tenant/usage", headers=a).json()["write_ticks_today"] == before + 1
    assert not any(r["zone"] == "prospective" for r in client.post(RECALL, headers=a, json={"tick": 6}).json()["working"])
    assert client.post(RECALL, headers=b, json={"tick": 6}).json()["working"][0]["topic"] == "other"


def test_absolute_trigger_requires_timezone_and_a_verified_scene(client: TestClient) -> None:
    reply = {"reply_id": "plan", "reply_text": "Private plan."}
    assert client.post(f"/v1/reply/{SCOPE}", headers=OP, json=reply).json()["accepted"]
    for extra in (
        {"not_before": "2026-01-01T12:00:00"}, {"not_before": 1_900_000_000}, {"not_before_tick": True},
        {"not_before_tick": "1"}, {"not_before_tick": 2**53}, {"requires": []},
        {"not_before_tick": 1, "scope_id": "other"}, {"not_before_tick": 1, "not_before": "2026-01-01T12:00Z"},
    ):
        assert client.post(INTENTION, headers=OP, json={**PLAN, **extra}).status_code == 422
    assert client.post(RESOLVE, headers=OP, json={**COMPLETED, "source": "confirmed"}).status_code == 422
    assert client.post(RECALL, headers=OP, json={"tick": True}).status_code == 422
    assert client.post(HEARTBEAT, headers=OP, json={"memory_tick": "5"}).status_code == 422

    plan = {**PLAN, "not_before": "2026-01-01T17:30:00+05:30", "requires": [OBSERVED]}
    assert client.post(INTENTION, headers=OP, json=plan).json()["applied"]
    assert client.post(RECALL, headers=OP, json={}).json()["working"] == []
    event = {"scope_id": SCOPE, "event_id": "morning", "user_input": "Update"}
    assert client.post("/v1/ingest", headers=OP, json=event).status_code == 200
    scene = {"event_id": "morning", "source": "observed", "facts": [OBSERVED]}
    assert client.post(f"/v1/scene/{SCOPE}", headers=OP, json=scene).json()["applied"]
    ready = client.post(RECALL, headers=OP, json={}).json()["working"]
    assert any(r.get("topic") == "voice" for r in ready)


def test_enabling_memory_preserves_game_time_and_keeps_working_memory_out_of_webhooks(tmp_path: Path) -> None:
    app = create_control_plane_app(
        store=AsyncSQLiteStateStore(tmp_path / "game.db"), api_key="master-key",
        profile=PersonaProfile(persona_id="guard", display_name="Guard", clock="game", game_day_minutes=30),
        webhook_url="https://example.com/hook", webhook_secret="test-secret",
    )
    with TestClient(app) as client:
        profile = client.put("/v1/profile", headers=OP, json={"memory_neurons": True}).json()
        assert profile["memory_neurons"] and profile["clock"] == "game" and profile["game_day_minutes"] == 30
        result = {"effective_decision": {"action": "message"}, "memory": {"working": [{"topic": "private"}]}}
        with (
            patch.object(BrainEngine, "heartbeat_tick", AsyncMock(return_value=result)),
            patch("kristina_brain.control_plane.webhook_target_is_public", return_value=True),
            patch("kristina_brain.control_plane.httpx.AsyncClient") as connection,
        ):
            post = AsyncMock(return_value=httpx.Response(200))
            connection.return_value.__aenter__.return_value.post = post
            response = client.post(HEARTBEAT, headers=OP, json={}).json()
        assert response["webhook_dispatched"] and response["memory"]["working"][0]["topic"] == "private"
        body = post.await_args.kwargs["content"]
        assert "memory" not in json.loads(body) and b"private" not in body
        assert post.await_args.kwargs["headers"]["X-Brain-Signature"] == sign_webhook_payload("test-secret", body)
