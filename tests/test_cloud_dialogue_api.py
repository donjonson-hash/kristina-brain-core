"""ADR-0005: the cloud API a dialogue client needs — full appraisal, own turns, own life, intentions."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from kristina_brain import AsyncSQLiteStateStore
from kristina_brain.control_plane import create_control_plane_app

MASTER = {"X-API-Key": "k"}


@pytest.fixture()
def cloud(tmp_path: Path) -> Any:
    for key in ("BRAIN_CONTROL_NO_AUTH", "BRAIN_CONTROL_API_KEY"):
        os.environ.pop(key, None)
    app = create_control_plane_app(store=AsyncSQLiteStateStore(tmp_path / "api.db"), api_key="k")
    with TestClient(app) as c:
        def tenant(name: str) -> dict[str, str]:
            key = c.post("/v1/admin/tenants", headers=MASTER, json={"tenant_id": name}).json()["api_key"]
            return {"X-API-Key": key}

        yield c, tenant


def _ingest(c: TestClient, h: dict[str, str], scope: str, event: str, **extra: Any) -> Any:
    return c.post("/v1/ingest", headers=h, json={"scope_id": scope, "event_id": event, "user_input": "Хочу в Лиссабон", **extra})


def test_full_appraisal_plans_an_intention_and_the_client_works_it_off(cloud: Any) -> None:
    c, tenant = cloud
    a = tenant("acme")
    r = _ingest(c, a, "u:1", "e1", reaction="curiosity", intensity=0.8, interest_action="open",
                topic="переезд в Лиссабон", reflection="Интересно, что его держит", source_quote="Хочу в Лиссабон")
    assert r.status_code == 200, r.text
    assert r.json()["scheduled_intention_id"]

    listed = c.get("/v1/intentions/u:1", headers=a).json()["intentions"]
    assert [(i["topic"], i["status"]) for i in listed] == [("переезд в Лиссабон", "planned")]
    assert listed[0]["plan"]["source_quote"] == "Хочу в Лиссабон"

    claimed = c.post("/v1/intentions/claim/u:1", headers=a).json()["intention"]
    assert claimed["status"] == "running"
    assert c.post("/v1/intentions/claim/u:1", headers=a).json()["intention"] is None

    # Another tenant cannot finish it, even knowing the id; the same id twice is refused too.
    b = tenant("other")
    body = {"intention_id": claimed["intention_id"], "result": {"summary": "Спрошу про работу"}}
    assert c.post("/v1/intentions/complete/u:1", headers=b, json=body).status_code == 404
    assert c.post("/v1/intentions/complete/u:1", headers=a, json=body).status_code == 200
    assert c.post("/v1/intentions/complete/u:1", headers=a, json=body).status_code == 404
    done = c.get("/v1/intentions/u:1", headers=a).json()["intentions"][0]
    assert done["status"] == "completed" and done["result"] == {"summary": "Спрошу про работу"}
    assert c.get("/v1/intentions/u:1", headers=b).json()["intentions"] == []


@pytest.mark.parametrize("bad", [
    {"topic": "x"},  # appraisal fields need a reaction
    {"reaction": "warmth", "interest_action": "dive"},
    {"reaction": "warmth", "reflection": "я" * 301},
])
def test_bad_appraisal_fields_are_rejected(cloud: Any, bad: dict[str, Any]) -> None:
    c, tenant = cloud
    assert _ingest(c, tenant("acme"), "u:1", "e1", **bad).status_code == 422


def test_complete_rejects_unknown_status_and_huge_results(cloud: Any) -> None:
    c, tenant = cloud
    a = tenant("acme")
    for body in ({"intention_id": "x", "status": "done"}, {"intention_id": "x", "result": {"s": "я" * 5000}}):
        assert c.post("/v1/intentions/complete/u:1", headers=a, json=body).status_code == 422


def test_reply_records_the_turn_and_refuses_a_repeated_question(cloud: Any) -> None:
    c, tenant = cloud
    a = tenant("acme")
    assert _ingest(c, a, "u:1", "e1").status_code == 200
    first = c.post("/v1/reply/u:1", headers=a, json={"reply_id": "r1", "reply_text": "Куда бы ты поехал первым делом?"})
    assert first.status_code == 200 and first.json()["accepted"] is True
    again = c.post("/v1/reply/u:1", headers=a, json={"reply_id": "r2", "reply_text": "Куда бы ты поехал первым делом?",
                                                     "is_proactive": True})
    assert again.json() == {**again.json(), "accepted": False, "reason": "repeated_question"}
    assert c.post("/v1/reply/u:1", headers=a, json={"reply_id": "", "reply_text": "x"}).status_code == 422


def test_experience_moves_mood_and_modes_without_a_dialogue_turn(cloud: Any) -> None:
    c, tenant = cloud
    a = tenant("acme")
    before = c.get("/v1/state/life:k", headers=a).json()
    mode = before["modes"][0]["name"]
    amp = {m["name"]: m["amplitude"] for m in before["modes"]}[mode]

    r = c.post("/v1/experience/life:k", headers=a, json={
        "reaction": "warmth", "intensity": 0.8, "reflection": "Редактор принял эссе", "mode_deltas": {mode: 0.2}})
    assert r.status_code == 200, r.text
    assert r.json()["modes_changed"] == [mode]
    after = c.get("/v1/state/life:k", headers=a).json()
    assert after["fast_state"]["state"]["happiness"] > before["fast_state"]["state"]["happiness"]
    assert {m["name"]: m["amplitude"] for m in after["modes"]}[mode] > amp

    for bad in ({"reaction": "joy"}, {"reaction": "warmth", "mode_deltas": {"no_such_mode": 0.1}},
                {"reaction": "warmth", "mode_deltas": {mode: 1.5}}, {"reaction": "warmth", "intensity": 2}):
        assert c.post("/v1/experience/life:k", headers=a, json=bad).status_code == 422, bad


def _stores(tmp_path: Path) -> list[Any]:
    from kristina_brain.postgres_store import create_state_store

    stores: list[Any] = [AsyncSQLiteStateStore(tmp_path / "eng.db")]
    if os.getenv("TEST_DATABASE_URL"):  # PG runs in CI
        stores.append(create_state_store(os.environ["TEST_DATABASE_URL"]))
    return stores


@pytest.mark.asyncio
async def test_complete_intention_is_scoped_and_only_for_active_ones(tmp_path: Path) -> None:
    import uuid

    from kristina_brain import BrainEngine

    for store in _stores(tmp_path):
        eng = BrainEngine(store)
        await eng.start()
        try:
            mine, other = f"u:{uuid.uuid4().hex[:8]}", f"u:{uuid.uuid4().hex[:8]}"
            planned = await eng.intentions.schedule(scope_id=mine, source_event_id="e1", kind="topic_followup",
                                                    topic="Лиссабон")
            assert planned is not None
            iid = planned.intention_id
            assert await eng.complete_intention(scope_id=other, intention_id=iid) is False
            assert await eng.complete_intention(scope_id=mine, intention_id=iid, result={"summary": "ok"}) is True
            assert await eng.complete_intention(scope_id=mine, intention_id=iid) is False  # already closed
            # The bot-side call without a scope keeps working as before.
            again = await eng.intentions.schedule(scope_id=mine, source_event_id="e2", kind="k", topic="t")
            assert again is not None
            assert await eng.intentions.complete(again.intention_id, result={}) is True
        finally:
            await eng.shutdown()
