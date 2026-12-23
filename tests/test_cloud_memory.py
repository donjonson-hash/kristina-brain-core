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
SOURCE = f"/v1/memory/source/{SCOPE}"
INTERPRET = f"/v1/memory/interpret/{SCOPE}"
LOOKUP = f"/v1/memory/lookup/{SCOPE}"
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
SOURCE_ID = {"source_id": "src1"}
REPORT = {
    **SOURCE_ID, "event_id": "e1", "channel": "observation", "observer_id": "guide",
    "author_id": "guest", "kind": "reported", "occurred_at": "2026-01-01T00:00:00Z",
}
INTEREST = {
    **SOURCE_ID, "source_revision": 1, "interpretation_id": "i1",
    "zone": "emotional", "meaning_id": "interest", "expected_version": 0,
}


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
    for path, body in [
        (RECALL, {}), (DREAM, SLEEP), (INTENTION, {**PLAN, "not_before_tick": 5}), (RESOLVE, COMPLETED),
        (SOURCE, REPORT), (INTERPRET, INTEREST), (LOOKUP, SOURCE_ID),
    ]:
        assert client.post(path, json=body).status_code == 401
        spoofed = path.replace(SCOPE, f"t$beta${SCOPE}")
        assert client.post(spoofed, headers=tenant, json=body).status_code == 403


def test_source_lookup_is_read_only_and_keeps_identical_ids_tenant_local(client: TestClient) -> None:
    a, b = _tenant(client, "alpha"), _tenant(client, "beta")
    for tenant, author in ((a, "guest"), (b, "other")):
        event = {"scope_id": SCOPE, "event_id": "e1", "user_input": "Private dialogue text."}
        assert client.post("/v1/ingest", headers=tenant, json=event).status_code == 200
        before = client.get("/v1/tenant/usage", headers=tenant).json()
        saved = client.post(SOURCE, headers=tenant, json={**REPORT, "author_id": author})
        assert saved.status_code == 200 and saved.json()["applied"], saved.text
        source = saved.json()["source"]
        assert source["author_id"] == author and source["kind"] == "reported"
        note = client.post(INTERPRET, headers=tenant, json={**INTEREST, "source_revision": source["revision"]})
        assert note.status_code == 200 and note.json()["applied"], note.text
        assert note.json()["interpretation"]["version"] == 1
        found = client.post(LOOKUP, headers=tenant, json=SOURCE_ID)
        assert found.status_code == 200 and found.json()["source"] == source, found.text
        assert found.json()["interpretations"] == [note.json()["interpretation"]]
        assert found.json()["intentions"] == []
        for response in (saved, note, found):
            assert "Private" not in response.text and "t$" not in response.text
        after = client.get("/v1/tenant/usage", headers=tenant).json()
        assert after["write_ticks_today"] == before["write_ticks_today"] + 2
        assert after["read_requests_today"] == before["read_requests_today"] + 1

    assert client.post(LOOKUP, headers=a, json=SOURCE_ID).json()["source"]["author_id"] == "guest"
    other_scope = client.post(LOOKUP + "-other", headers=a, json=SOURCE_ID).json()
    assert other_scope["source"] is None and other_scope["interpretations"] == other_scope["intentions"] == []
    assert client.delete(f"/v1/expectations/{SCOPE}", headers=a).json()["applied"]
    empty = client.post(LOOKUP, headers=a, json=SOURCE_ID).json()
    assert empty["source"] is None and empty["interpretations"] == empty["intentions"] == []
    assert client.post(SOURCE, headers=a, json=REPORT).status_code == 409
    assert client.post(LOOKUP, headers=b, json=SOURCE_ID).json()["source"]["author_id"] == "other"


def test_routing_reuses_ingest_signals_only_for_the_enabled_tenant(client: TestClient) -> None:
    a, b = _tenant(client, "alpha"), _tenant(client, "beta")
    enabled = client.put("/v1/characters/__default__", headers=a, json={"memory_routing": True})
    assert enabled.status_code == 200, enabled.text
    event = {
        "scope_id": SCOPE, "event_id": "e1", "user_input": "Private letter.",
        "memory_cues": ["paper"], "reaction": "warmth", "intensity": 0.9,
    }
    for tenant, author in ((a, "guest"), (b, "other")):
        ingested = client.post("/v1/ingest", headers=tenant, json=event)
        assert ingested.status_code == 200 and ingested.json()["event_applied"], ingested.text
        assert "_memory_signals" not in ingested.text
        saved = client.post(SOURCE, headers=tenant, json={**REPORT, "author_id": author})
        assert saved.status_code == 200 and saved.json()["applied"], saved.text

    lookup = client.post(LOOKUP, headers=a, json=SOURCE_ID).json()
    zones = {note["zone"] for note in lookup["interpretations"]}
    assert {"emotional", "associative"} <= zones
    query = {"cues": ["paper"]}
    recalled = client.post(RECALL, headers=a, json=query)
    assert recalled.status_code == 200, recalled.text
    assert "Private" not in recalled.text and "t$" not in recalled.text
    (row,) = recalled.json()["working"]
    assert row["source_id"] == "src1" and set(row["zones"]) == zones
    assert row["origin"]["author_id"] == "guest" and row["origin"]["kind"] == "reported"

    # The profile enables attention without a second switch or manual interpretations.
    again = client.post("/v1/ingest", headers=a, json={**event, "event_id": "e2", "user_input": "Paper?"})
    assert "_memory_signals" not in again.text
    assert [item["source_id"] for item in again.json()["memory"]["working"]] == ["src1"]
    assert client.post(RECALL, headers=b, json=query).json()["working"] == []
    assert client.delete(f"/v1/expectations/{SCOPE}", headers=a).json()["applied"]
    assert client.post(RECALL, headers=a, json=query).json()["working"] == []
    other = client.post(LOOKUP, headers=b, json=SOURCE_ID).json()
    assert other["source"]["author_id"] == "other" and other["interpretations"] == []


def test_source_contract_rejects_stale_or_malformed_annotations(client: TestClient) -> None:
    assert client.post(SOURCE, headers=OP, json=REPORT).status_code == 409
    for path, malformed in [
        (SOURCE, {**REPORT, "text": "unstructured text"}),
        (SOURCE, {**REPORT, "occurred_at": "2026-01-01T00:00:00"}),
        (INTERPRET, {**INTEREST, "expected_version": False}),
        (INTERPRET, {**INTEREST, "source_revision": "1"}),
        (LOOKUP, {**SOURCE_ID, "scope_id": "other"}),
        (LOOKUP, {"source_id": 1}),
    ]:
        assert client.post(path, headers=OP, json=malformed).status_code == 422

    assert client.post(f"/v1/reply/{SCOPE}", headers=OP, json=REPLY).json()["accepted"]
    statement = {**REPORT, "event_id": "wake", "channel": "reply", "author_id": "guide", "kind": "statement"}
    assert client.post(SOURCE, headers=OP, json=statement).status_code == 422
    saved = client.post(SOURCE, headers=OP, json={**statement, "delivery_id": "receipt1"})
    assert saved.status_code == 200 and saved.json()["applied"], saved.text
    stale = {**INTEREST, "source_revision": saved.json()["source"]["revision"] + 1}
    assert client.post(INTERPRET, headers=OP, json=stale).status_code == 409
    found = client.post(LOOKUP, headers=OP, json=SOURCE_ID)
    assert found.json()["source"]["delivery_id"] == "receipt1" and not found.json()["interpretations"]
    assert "Private" not in found.text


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
        assert client.get("/v1/profile", headers=OP).json()["memory_routing"] is False
        assert client.put("/v1/profile", headers=OP, json={"memory_routing": "false"}).status_code == 422
        enabled = client.put("/v1/profile", headers=OP, json={"memory_routing": True}).json()
        assert enabled["memory_routing"] and not enabled["memory_neurons"]
        profile = client.put("/v1/profile", headers=OP, json={"memory_neurons": True}).json()
        assert profile["memory_neurons"] and profile["clock"] == "game" and profile["game_day_minutes"] == 30
        assert client.get("/v1/profile", headers=OP).json()["memory_routing"] is True
        result = {
            "effective_decision": {"action": "message"}, "reservation_id": "reserved",
            "memory": {"working": [{"topic": "private"}]},
        }
        with (
            patch.object(BrainEngine, "heartbeat_tick", AsyncMock(return_value=result)),
            patch("kristina_brain.control_plane.webhook_target_is_public", return_value=True),
            patch("kristina_brain.control_plane.httpx.AsyncClient") as connection,
        ):
            post = AsyncMock(return_value=httpx.Response(200))
            connection.return_value.__aenter__.return_value.post = post
            response = client.post(HEARTBEAT, headers=OP, json={"commit_proactive_send": True}).json()
        assert response["webhook_dispatched"] and response["memory"]["working"][0]["topic"] == "private"
        body = post.await_args.kwargs["content"]
        assert "memory" not in json.loads(body) and b"private" not in body
        assert post.await_args.kwargs["headers"]["X-Brain-Signature"] == sign_webhook_payload("test-secret", body)
