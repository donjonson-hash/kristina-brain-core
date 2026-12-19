"""Transport receipts must be scoped, explicit and retryable."""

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


def test_tenant_cannot_confirm_or_cancel_another_reservation(tmp_path: Path) -> None:
    app = create_control_plane_app(
        store=AsyncSQLiteStateStore(tmp_path / "tenants.db"), api_key="operator", clock=FixedClock(NOON),
    )
    with TestClient(app) as client:
        a, b = [
            {"X-API-Key": client.post("/v1/admin/tenants", headers=OP, json={"tenant_id": name}).json()["api_key"]}
            for name in ("alpha", "beta")
        ]
        claim = client.post("/v1/proactive/claim/chat/a", headers=a, json={}).json()
        reservation = {"reservation_id": claim["reservation_id"]}
        receipt = {**reservation, "delivery_id": "t$alpha$transport:42"}
        confirm = "/v1/proactive/confirm/chat/a"
        cancel = "/v1/proactive/cancel/chat/a"
        assert client.post(confirm, json=receipt).status_code == 401
        assert client.post(confirm, headers=b, json=receipt).status_code == 422
        assert client.post(cancel, headers=b, json=reservation).status_code == 422
        assert client.post(confirm, headers=a, json={**receipt, "affect_scope": "other"}).status_code == 422
        assert client.post(confirm, headers=a, json={**receipt, "delivery_id": None}).status_code == 422
        confirmed = client.post(confirm, headers=a, json=receipt).json()
        assert confirmed["applied"] and confirmed["delivery_id"] == receipt["delivery_id"]
        assert client.post(confirm, headers=a, json=receipt).json()["duplicate"]
        assert client.post(cancel, headers=a, json=reservation).status_code == 422


def test_webhook_dispatch_is_not_delivery_and_502_keeps_reservation(tmp_path: Path) -> None:
    clock = FixedClock(NOON)
    app = create_control_plane_app(
        store=AsyncSQLiteStateStore(tmp_path / "hook.db"), api_key="operator",
        clock=clock, profile=PROFILE, webhook_url="https://example.com/hook",
    )
    with (
        TestClient(app) as client,
        patch("kristina_brain.control_plane.webhook_target_is_public", return_value=True),
        patch("kristina_brain.control_plane.httpx.AsyncClient") as connection,
    ):
        post = AsyncMock(side_effect=[httpx.Response(200), httpx.ReadTimeout("unknown")])
        connection.return_value.__aenter__.return_value.post = post
        commit = {"commit_proactive_send": True}
        tick = client.post("/v1/heartbeat/dispatched", headers=OP, json=commit).json()
        assert tick["webhook_dispatched"]
        assert json.loads(post.await_args.kwargs["content"])["reservation_id"] == tick["reservation_id"]
        clock.advance(minutes=1)
        message = {"scope_id": "dispatched", "event_id": "e1", "user_input": "Hi", "reaction": "warmth"}
        assert client.post("/v1/ingest", headers=OP, json=message).json()["learning_outcome"] is None

        failed = client.post("/v1/heartbeat/unknown", headers=OP, json=commit)
        assert failed.status_code == 502
        reservation = {"reservation_id": failed.headers["X-Brain-Reservation-Id"]}
        assert client.post("/v1/proactive/cancel/unknown", headers=OP, json=reservation).json()["applied"]


async def test_mcp_delivery_requires_explicit_receipt(tmp_path: Path) -> None:
    engine = BrainEngine(AsyncSQLiteStateStore(tmp_path / "mcp.db"), profile=PROFILE, clock=FixedClock(NOON))
    server = BrainMCPServer(engine)

    async def call(name: str, **args: Any) -> dict[str, Any]:
        reply = await server.handle_rpc({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args},
        })
        assert reply is not None
        result = reply["result"]
        return result if result["isError"] else json.loads(result["content"][0]["text"])

    await engine.start()
    try:
        decide = "brain_decide_proactive"
        confirm = "brain_confirm_proactive_delivery"
        assert (await call(decide, scope_id="a", commit_proactive_send="false"))["isError"]
        tick = await call(decide, scope_id="a", commit_proactive_send=True)
        reservation = {"scope_id": "a", "reservation_id": tick["reservation_id"]}
        assert (await call(confirm, **reservation, delivery_id=None))["isError"]
        assert (await call(confirm, **reservation, delivery_id="msg"))["applied"]
        assert (await call(confirm, **reservation, delivery_id="msg"))["duplicate"]
        tick = await call(decide, scope_id="b", commit_proactive_send=True)
        cancelled = await call("brain_cancel_proactive_slot", scope_id="b", reservation_id=tick["reservation_id"])
        assert cancelled["applied"]
    finally:
        await engine.shutdown()
