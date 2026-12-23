"""Isolated decision previews at the transport boundary."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient
from persona_fixtures import KRISTINA_FIXTURE

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.control_plane import create_control_plane_app
from kristina_brain.mcp_server import BrainMCPServer

OP = {"X-API-Key": "operator"}
NOON = datetime(2026, 12, 19, 12, tzinfo=UTC)
PROFILE = replace(KRISTINA_FIXTURE, timezone="UTC", proactive_threshold=0.05, adaptive_learning=True)
PREVIEW = "/v1/preview/chat/a"
DRAFT = {"name": "draft", "hours_ahead": 1, "enable_slow_modes_in_decisions": False, "proactive_threshold": 0.7}
INVALID = [
    {"commit_proactive_send": True}, {"character_id": "x"}, {"affect_scope": "shared"},
    {"variants": [{**DRAFT, "commit_proactive_send": True}]},
    {"variants": [{**DRAFT, "enable_slow_modes_in_decisions": "false"}]},
    {"variants": [{**DRAFT, "proactive_threshold": True}]},
    {"variants": [DRAFT, DRAFT]}, {"variants": []}, {"game_hour": "1"},
]


def test_preview_and_noncommitting_heartbeat_never_reach_transport(tmp_path: Path) -> None:
    app = create_control_plane_app(
        store=AsyncSQLiteStateStore(tmp_path / "preview.db"), api_key="operator",
        clock=FixedClock(NOON), profile=PROFILE, webhook_url="https://example.invalid/hook",
    )
    with (
        TestClient(app) as client,
        patch("kristina_brain.control_plane.webhook_target_is_public", return_value=True) as resolver,
        patch("kristina_brain.control_plane.httpx.AsyncClient") as connection,
    ):
        post = AsyncMock(return_value=httpx.Response(200))
        connection.return_value.__aenter__.return_value.post = post
        assert client.post(PREVIEW, json={}).status_code == 401
        for bad in INVALID:
            assert client.post(PREVIEW, headers=OP, json=bad).status_code == 422
        result = client.post(PREVIEW, headers=OP, json={"variants": [{"name": "now"}, DRAFT]})
        assert result.status_code == 200, result.text
        preview = result.json()
        assert preview["preview"] and [v["name"] for v in preview["variants"]] == ["now", "draft"]
        assert preview["variants"][0]["effective_decision"]["action"] == "message"
        assert "reservation_id" not in result.text
        assert not preview.get("webhook_dispatched")

        tick = "/v1/heartbeat/chat/a"
        assert client.post(tick, headers=OP, json={"commit_proactive_send": "true"}).status_code == 422
        for body in ({}, {"commit_proactive_send": False}):
            decided = client.post(tick, headers=OP, json=body).json()
            assert decided["effective_decision"]["action"] == "message" and not decided["webhook_dispatched"]
        resolver.assert_not_called()
        connection.assert_not_called()

        live = client.post(tick, headers=OP, json={"commit_proactive_send": True}).json()
        assert live["webhook_dispatched"]
        resolver.assert_called_once()
        post.assert_awaited_once()
        assert json.loads(post.await_args.kwargs["content"])["reservation_id"] == live["reservation_id"]


def test_webhook_requires_both_consent_and_a_reserved_message(tmp_path: Path) -> None:
    app = create_control_plane_app(
        store=AsyncSQLiteStateStore(tmp_path / "gate.db"), api_key="operator", webhook_url="https://example.invalid/hook",
    )
    with (
        TestClient(app) as client,
        patch.object(BrainEngine, "heartbeat_tick", new_callable=AsyncMock) as tick,
        patch("kristina_brain.control_plane.webhook_target_is_public") as resolver,
        patch("kristina_brain.control_plane.httpx.AsyncClient") as connection,
    ):
        for commit, key, action in ((False, "key", "message"), (True, None, "message"),
                                    (True, " ", "message"), (True, "key", "none")):
            tick.return_value = {"effective_decision": {"action": action}, "reservation_id": key}
            result = client.post("/v1/heartbeat/a", headers=OP, json={"commit_proactive_send": commit})
            assert not result.json()["webhook_dispatched"]
        resolver.assert_not_called()
        connection.assert_not_called()


def test_tenant_preview_reads_only_its_own_relationship_and_spends_no_write_tick(tmp_path: Path) -> None:
    app = create_control_plane_app(
        store=AsyncSQLiteStateStore(tmp_path / "tenant.db"), api_key="operator", clock=FixedClock(NOON), profile=PROFILE,
    )
    with TestClient(app) as client:
        a, b = [
            {"X-API-Key": client.post("/v1/admin/tenants", headers=OP, json={"tenant_id": name}).json()["api_key"]}
            for name in ("alpha", "beta")
        ]
        assert client.post("/v1/proactive/claim/chat/a", headers=a, json={}).json()["claimed"]
        assert client.post("/v1/preview/t$alpha$chat/a", headers=b, json={}).status_code == 403
        assert client.post(PREVIEW, headers=b, json={"scope_id": "other"}).status_code == 422
        names = [{"name": "draft"}, {"name": "t$alpha$draft"}]
        compared = client.post(PREVIEW, headers=a, json={"variants": names}).json()
        assert [v["name"] for v in compared["variants"]] == [v["name"] for v in names]
        for headers, action in ((a, "none"), (b, "message")):
            before = client.get("/v1/tenant/usage", headers=headers).json()
            response = client.post(PREVIEW, headers=headers, json={})
            assert response.status_code == 200 and "t$" not in response.text
            assert response.json()["scope_id"] == "chat/a"
            variant, = response.json()["variants"]
            assert variant["effective_decision"]["action"] == action
            after = client.get("/v1/tenant/usage", headers=headers).json()
            assert after["read_requests_today"] == before["read_requests_today"] + 1
            for field in ("active_scopes", "write_ticks_today"):
                assert after[field] == before[field]


async def test_mcp_preview_rejects_live_overrides_and_agrees_with_python(tmp_path: Path) -> None:
    engine = BrainEngine(AsyncSQLiteStateStore(tmp_path / "mcp.db"), profile=PROFILE, clock=FixedClock(NOON))
    server = BrainMCPServer(engine)

    async def call(**args: Any) -> dict[str, Any]:
        reply = await server.handle_rpc({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "brain_preview_proactive", "arguments": {"scope_id": "a", **args}},
        })
        assert reply is not None
        result = reply["result"]
        return result if result["isError"] else json.loads(result["content"][0]["text"])

    await engine.start()
    try:
        for bad in [*INVALID, {"scope_id": " "}, {"scope_id": 42}]:
            assert (await call(**bad))["isError"]
        args = {"variants": [{"name": "now"}, DRAFT]}
        assert await call(**args) == await engine.preview_proactive("a", **args)
        assert (await call())["variants"][0]["name"] == "current"
        assert (await engine.claim_proactive_slot("a"))["claimed"]
    finally:
        await engine.shutdown()
