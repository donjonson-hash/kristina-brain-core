"""The same observation must have the same effects across all ingest surfaces."""

import json
import os
from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from kristina_brain import BrainEngine, FixedClock, create_state_store
from kristina_brain.appraisal import Appraisal
from kristina_brain.control_plane import create_control_plane_app
from kristina_brain.mcp_server import BrainMCPServer

NOW = datetime(2026, 12, 19, 12, tzinfo=UTC)
EVENT = {"scope_id": "chat", "event_id": "hello", "user_input": "Доброе утро!"}


def model():
    return AsyncMock(complete=AsyncMock(return_value=json.dumps({
        "reaction": "curiosity", "intensity": 0.8, "topic": "morning", "reflection": "Как прошла ночь?",
    })))


def http_ingest(path, llm, fields):
    app = create_control_plane_app(store=create_state_store(path), clock=FixedClock(NOW), api_key="test", llm=llm)
    with TestClient(app) as client:
        response = client.post("/v1/ingest", headers={"X-API-Key": "test"}, json={**EVENT, **fields})
        assert response.status_code == 200, response.text
        return response.json()


async def mcp_call(brain, fields):
    reply = await BrainMCPServer(brain).handle_rpc({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "brain_ingest_event", "arguments": {**EVENT, **fields}},
    })
    assert reply is not None
    return reply["result"]


async def mcp_ingest(brain, fields):
    result = await mcp_call(brain, fields)
    assert not result["isError"], result
    return json.loads(result["content"][0]["text"])


@pytest.mark.parametrize(("with_model", "reaction"), [
    (False, None), (True, None), (True, "warmth"), (True, "neutral"),
])
async def test_identical_appraisal_and_effects_across_surfaces(tmp_path, with_model, reaction):
    fields = {}
    explicit = None
    if reaction is not None:
        fields = {"reaction": reaction, "intensity": 1.0, "topic": "greeting", "reflection": "Утро."}
        explicit = Appraisal(**fields, source_quote=EVENT["user_input"], interest_action="keep")

    results = []
    for surface in ("python", "http", "mcp"):
        path = tmp_path / f"{surface}.db"
        llm = model() if with_model else None
        if surface == "http":
            result = http_ingest(path, llm, fields)
        else:
            brain = BrainEngine(create_state_store(path), clock=FixedClock(NOW), llm=llm)
            await brain.start()
            try:
                if surface == "python":
                    result = await brain.ingest_message(**EVENT, explicit_appraisal=explicit)
                else:
                    result = await mcp_ingest(brain, fields)
            finally:
                await brain.shutdown()
        assert result["event_applied"]
        if llm is not None:
            assert llm.complete.await_count == (1 if reaction is None else 0)
        results.append(result)

    first = results[0]["appraisal"]
    if not with_model:
        assert first is None
    else:
        assert first["reaction"] == (reaction or "curiosity")
        assert first["intensity"] == (1.0 if reaction else 0.8)
    for key in ("appraisal", "fast_state", "dominant_modes", "homeostasis", "governance"):
        assert results[0][key] == results[1][key] == results[2][key], key


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "shared.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


async def test_http_event_retried_by_mcp_after_restart_keeps_original_appraisal_effects(database):
    path = database
    scope = uuid4().hex
    first = http_ingest(path, model(), {"scope_id": scope, "reaction": None})
    assert first["appraisal"]["reaction"] == "curiosity"
    llm = model()
    brain = BrainEngine(create_state_store(path), clock=FixedClock(NOW), llm=llm)
    await brain.start()
    try:
        before = await brain.store.load_fast_state(scope)
        energy = await brain.store.get_homeostasis_state(scope)
        assert before["state"] == first["fast_state"]["state"]
        assert before["recent_experiences"][-1]["reflection"] == "Как прошла ночь?"
        retry = await mcp_ingest(brain, {"scope_id": scope})
        assert retry["duplicate"] and not retry["event_applied"]
        llm.complete.assert_not_awaited()
        assert await brain.store.load_fast_state(scope) == before
        assert await brain.store.get_homeostasis_state(scope) == energy
    finally:
        await brain.shutdown()


@pytest.mark.parametrize("malformed_model", [False, True])
async def test_null_and_legacy_client_defaults_preserve_the_engine_fallback(tmp_path, malformed_model):
    expected = http_ingest(tmp_path / "reference.db", None, {})
    fields = {"reaction": None, "intensity": 0.5, "reflection": ""}
    for surface in ("mcp", "http"):
        llm = model() if malformed_model else None
        if llm is not None:
            llm.complete.return_value = "invalid JSON"
        path = tmp_path / f"{surface}.db"
        if surface == "http":
            result = http_ingest(path, llm, fields)
        else:
            brain = BrainEngine(create_state_store(path), clock=FixedClock(NOW), llm=llm)
            await brain.start()
            try:
                result = await mcp_ingest(brain, fields)
            finally:
                await brain.shutdown()
        if llm is not None:
            llm.complete.assert_awaited_once()
        assert result["appraisal"] is None
        assert "llm_appraisal" not in result["governance"]["fired"]
        assert result["fast_state"] == expected["fast_state"]
        assert result["homeostasis"] == expected["homeostasis"]


async def test_bad_reaction_cannot_consume_an_event_or_trigger_assessment(database):
    scope = uuid4().hex
    llm = model()
    brain = BrainEngine(create_state_store(database), clock=FixedClock(NOW), llm=llm)
    await brain.start()
    try:
        for bad in (
            {"reaction": "None"}, {"reaction": "joy"}, {"reaction": ""},
            {"reaction": "neutral", "intensity": True}, {"reaction": "warmth", "intensity": 1.1},
            {"interest_action": "open"}, {"reflection": "invented"},
        ):
            assert (await mcp_call(brain, {"scope_id": scope, **bad}))["isError"]
        assert await brain.store.load_fast_state(scope) is None
        assert await brain.store.get_dialogue_state(scope) is None
        fixed = await mcp_ingest(brain, {"scope_id": scope, "reaction": "neutral"})
        assert fixed["event_applied"] and fixed["dialogue_state"]["revision"] == 1
        assert fixed["appraisal"]["reaction"] == "neutral"
        assert fixed["appraisal"]["intensity"] == 0.5
        llm.complete.assert_not_awaited()
    finally:
        await brain.shutdown()
