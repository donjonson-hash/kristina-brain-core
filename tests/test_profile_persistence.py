"""PUT /v1/profile survives a restart."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from kristina_brain import AsyncSQLiteStateStore
from kristina_brain.control_plane import ENGINE_PROFILE_ID, create_control_plane_app
from kristina_brain.profile import DEFAULT_PROFILE, PersonaProfile

OP = {"X-API-Key": "master-key"}


@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("BRAIN_CONTROL_NO_AUTH", "BRAIN_CONTROL_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("BRAIN_IDENTITY_DB", str(tmp_path / "identity.db"))


def _process(tmp_path: Path, profile: PersonaProfile = DEFAULT_PROFILE) -> TestClient:
    """A fresh control plane over the same database: what a restart leaves."""
    store = AsyncSQLiteStateStore(tmp_path / "profile.db")
    return TestClient(create_control_plane_app(store=store, api_key="master-key", profile=profile))


def _put(client: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    r = client.put("/v1/profile", headers=OP, json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _get(client: TestClient) -> dict[str, Any]:
    return client.get("/v1/profile", headers=OP).json()


def test_profile_changes_accumulate_and_survive_a_restart(tmp_path: Path) -> None:
    with _process(tmp_path) as client:
        _put(client, {"proactive_threshold": 0.77, "timezone": "Asia/Tokyo"})
        saved = _put(client, {"memory_routing": True})
    with _process(tmp_path) as client:
        assert _get(client) == saved
        assert saved["proactive_threshold"] == 0.77 and saved["timezone"] == "Asia/Tokyo"
        assert client.get("/v1/state/npc:tor", headers=OP).status_code == 200


def test_fields_nobody_changed_still_follow_the_configuration(tmp_path: Path) -> None:
    with _process(tmp_path) as client:
        _put(client, {"proactive_threshold": 0.77})
    configured = dataclasses.replace(DEFAULT_PROFILE, display_name="Renamed", proactive_cooldown_seconds=1234)
    with _process(tmp_path, configured) as client:
        got = _get(client)
        assert got["proactive_threshold"] == 0.77
        assert got["display_name"] == "Renamed" and got["proactive_cooldown_seconds"] == 1234


def test_rejected_change_is_not_stored(tmp_path: Path) -> None:
    with _process(tmp_path) as client:
        before = _get(client)
        assert client.put("/v1/profile", headers=OP, json={"timezone": "Not/AZone"}).status_code == 422
        assert client.get(f"/v1/characters/{ENGINE_PROFILE_ID}", headers=OP).status_code == 404
    with _process(tmp_path) as client:
        assert _get(client) == before


def test_operator_can_return_to_the_configured_profile(tmp_path: Path) -> None:
    with _process(tmp_path) as client:
        before = _get(client)
        _put(client, {"proactive_threshold": 0.77})
        assert client.delete(f"/v1/characters/{ENGINE_PROFILE_ID}", headers=OP).json() == {"deleted": True}
    with _process(tmp_path) as client:
        assert _get(client) == before


def test_tenants_cannot_reach_the_stored_engine_profile(tmp_path: Path) -> None:
    with _process(tmp_path) as client:
        r = client.post("/v1/admin/tenants", headers=OP, json={"tenant_id": "acme"})
        assert r.status_code == 200, r.text
        key = {"X-API-Key": r.json()["api_key"]}
        url = f"/v1/characters/{ENGINE_PROFILE_ID}"
        assert client.put("/v1/profile", headers=key, json={"proactive_threshold": 0.9}).status_code == 403
        assert client.put(url, headers=key, json={"proactive_threshold": 0.9}).status_code == 403
        assert client.get(url, headers=key).status_code == 403
        assert client.delete(url, headers=key).status_code == 403


@pytest.mark.asyncio
async def test_unusable_stored_profile_is_reported_and_does_not_stop_the_service(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = AsyncSQLiteStateStore(tmp_path / "profile.db")
    await store.initialize()
    await store.put_character(ENGINE_PROFILE_ID, {"proactive_threshold": 9})
    with caplog.at_level(logging.ERROR), _process(tmp_path) as client:
        assert _get(client)["proactive_threshold"] == DEFAULT_PROFILE.proactive_threshold
    assert "engine profile" in caplog.text
