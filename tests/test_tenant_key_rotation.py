"""Tenant key rotation: no plan downgrades, unambiguous revocation, usage tracking."""

from __future__ import annotations

import contextlib
import io
import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from kristina_brain import multitenant_store as mts
from kristina_brain.multitenant_store import (
    KEY_PREFIX_RANDOM_CHARS,
    TENANT_KEY_PREFIX,
    TenantAccessError,
    TenantRegistryStore,
    generate_tenant_api_key,
    install_multitenant_control_plane,
)

ENTERPRISE = {
    "display_name": "Game Studio",
    "plan": "enterprise_crc",
    "max_scopes": 50_000,
    "daily_tick_limit": 900_000,
    "drydock_guard_enabled": True,
}


def _tenant(reg: TenantRegistryStore, tenant_id: str) -> dict[str, Any]:
    return next(t for t in reg.list_tenants() if t["tenant_id"] == tenant_id)


def _settings(t: dict[str, Any]) -> dict[str, Any]:
    return {k: t[k] for k in ENTERPRISE}


@pytest.fixture()
def reg(tmp_path: Path) -> TenantRegistryStore:
    store = TenantRegistryStore(tmp_path / "tenants.db")
    store.provision_tenant("game_studio", key_label="unity-build", **ENTERPRISE)
    return store


# -- provision --------------------------------------------------------------------------


def test_reprovisioning_keeps_plan_limits_and_name(reg: TenantRegistryStore) -> None:
    out = reg.provision_tenant("game_studio", key_label="second")
    assert out["created"] is False
    assert _settings(_tenant(reg, "game_studio")) == ENTERPRISE  # previously: pro / 1000 / 10000 / off / "game_studio"


def test_reprovisioning_applies_only_explicit_changes(reg: TenantRegistryStore) -> None:
    reg.provision_tenant("game_studio", max_scopes=60_000, drydock_guard_enabled=False)
    assert _settings(_tenant(reg, "game_studio")) == {**ENTERPRISE, "max_scopes": 60_000, "drydock_guard_enabled": False}


def test_new_tenant_gets_defaults(reg: TenantRegistryStore) -> None:
    out = reg.provision_tenant("hotel_aurora")
    assert out["created"] is True
    t = _tenant(reg, "hotel_aurora")
    assert (t["display_name"], t["plan"], t["max_scopes"], t["daily_tick_limit"], t["drydock_guard_enabled"]) == (
        "hotel_aurora",
        "starter",
        1_000,
        10_000,
        False,
    )


# -- key prefix -------------------------------------------------------------------------


@pytest.mark.parametrize("tenant_id", ["a", "game_studio", "an_extremely_long_tenant_identifier"])
def test_key_prefix_carries_random_characters(tenant_id: str) -> None:
    keys = [generate_tenant_api_key(tenant_id) for _ in range(200)]
    assert len({prefix for _, prefix, _ in keys}) == 200
    for plaintext, prefix, _ in keys:
        assert plaintext.startswith(prefix)
        head = plaintext[: plaintext.index("_", len(TENANT_KEY_PREFIX)) + 1]  # be_live_<slug>_
        assert len(prefix) == len(head) + KEY_PREFIX_RANDOM_CHARS


# -- rotation ---------------------------------------------------------------------------


def test_rotation_without_downtime(reg: TenantRegistryStore) -> None:
    old_prefix = _tenant(reg, "game_studio")["keys"][0]["key_prefix"]
    new = reg.issue_tenant_key("game_studio", key_label="game-backend-2026-12")
    assert [k["key_prefix"] for k in new["other_active_keys"]] == [old_prefix]
    assert _settings(_tenant(reg, "game_studio")) == ENTERPRISE

    ctx = reg.authenticate_api_key(new["api_key"])
    assert ctx.tenant_id == "game_studio" and ctx.plan == "enterprise_crc"

    out = reg.revoke_tenant_keys("game_studio", except_key_prefix=new["key_prefix"])
    assert out["revoked_keys"] == 1
    assert [k["key_prefix"] for k in out["active_keys"]] == [new["key_prefix"]]
    assert reg.authenticate_api_key(new["api_key"]).tenant_id == "game_studio"


def test_old_key_stops_working_after_revocation(tmp_path: Path) -> None:
    store = TenantRegistryStore(tmp_path / "t.db")
    old = store.provision_tenant("game_studio", key_label="unity-build", **ENTERPRISE)
    new = store.issue_tenant_key("game_studio", key_label="server")
    store.revoke_tenant_keys("game_studio", except_key_prefix=new["key_prefix"])
    with pytest.raises(TenantAccessError):
        store.authenticate_api_key(old["api_key"])
    assert store.authenticate_api_key(new["api_key"]).tenant_id == "game_studio"


def test_issue_key_requires_existing_active_tenant(reg: TenantRegistryStore) -> None:
    with pytest.raises(ValueError, match="Unknown tenant"):
        reg.issue_tenant_key("nobody")
    reg.revoke_tenant_keys("game_studio", deactivate_tenant=True)
    with pytest.raises(ValueError, match="deactivated"):
        reg.issue_tenant_key("game_studio")


def test_except_prefix_typo_revokes_nothing(reg: TenantRegistryStore) -> None:
    reg.issue_tenant_key("game_studio", key_label="server")
    with pytest.raises(ValueError, match="exactly one"):
        reg.revoke_tenant_keys("game_studio", except_key_prefix="be_live_gamestudio_typo")
    assert _tenant(reg, "game_studio")["active_keys"] == 2


def test_ambiguous_legacy_prefix_is_refused(reg: TenantRegistryStore) -> None:
    # Keys issued before this change had 20-character prefixes that could collide.
    legacy = "be_live_gamestudio_x"
    conn = reg._connect()
    try:
        now = int(time.time())
        for i in range(2):
            reg._insert_key(conn, f"{i:064x}", legacy, "game_studio", f"legacy-{i}", now)
        conn.commit()
    finally:
        reg._close_if_ephemeral(conn)

    with pytest.raises(ValueError, match="matches 2 active keys"):
        reg.revoke_tenant_keys("game_studio", key_prefix=legacy)
    assert _tenant(reg, "game_studio")["active_keys"] == 3
    out = reg.revoke_tenant_keys("game_studio", key_prefix=legacy, allow_multiple=True)
    assert out["revoked_keys"] == 2


def test_revoke_by_label(reg: TenantRegistryStore) -> None:
    keep = reg.issue_tenant_key("game_studio", key_label="server")
    out = reg.revoke_tenant_keys("game_studio", label="unity-build")
    assert out["revoked_keys"] == 1
    assert [k["key_prefix"] for k in out["active_keys"]] == [keep["key_prefix"]]


def test_except_prefix_cannot_be_combined(reg: TenantRegistryStore) -> None:
    with pytest.raises(ValueError):
        reg.revoke_tenant_keys("game_studio", except_key_prefix="x", label="y")


# -- usage tracking ---------------------------------------------------------------------


def test_last_used_is_recorded_and_throttled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = TenantRegistryStore(tmp_path / "t.db")
    key = store.provision_tenant("game_studio", key_label="server")["api_key"]
    assert _tenant(store, "game_studio")["keys"][0]["last_used_ts"] == 0

    clock = [1_800_000_000.0]
    monkeypatch.setattr(mts.time, "time", lambda: clock[0])
    store.authenticate_api_key(key)
    assert _tenant(store, "game_studio")["keys"][0]["last_used_ts"] == 1_800_000_000
    clock[0] += 30
    store.authenticate_api_key(key)
    assert _tenant(store, "game_studio")["keys"][0]["last_used_ts"] == 1_800_000_000  # within resolution
    clock[0] += 61
    store.authenticate_api_key(key)
    assert _tenant(store, "game_studio")["keys"][0]["last_used_ts"] == 1_800_000_091


# -- CLI --------------------------------------------------------------------------------


def _cli(*argv: str) -> dict[str, Any]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        assert mts.main(list(argv)) == 0
    parsed: dict[str, Any] = json.loads(out.getvalue())
    return parsed


def test_cli_rotation_flow(tmp_path: Path) -> None:
    db = str(tmp_path / "cli.db")
    _cli("migrate", "--db", db)
    _cli(
        "provision", "--db", db, "--tenant", "game_studio", "--name", "Game Studio",
        "--plan", "enterprise_crc", "--max-scopes", "50000", "--daily-ticks", "900000",
        "--drydock", "--label", "unity-build",
    )  # fmt: skip
    _cli("provision", "--db", db, "--tenant", "game_studio", "--label", "again")  # must not downgrade
    new = _cli("rotate", "--db", db, "--tenant", "game_studio", "--label", "game-backend")
    assert len(new["other_active_keys"]) == 2
    out = _cli("revoke", "--db", db, "--tenant", "game_studio", "--except-prefix", new["key_prefix"])
    assert out["revoked_keys"] == 2
    store = TenantRegistryStore(db)
    assert _settings(_tenant(store, "game_studio")) == ENTERPRISE
    assert [k["label"] for k in _tenant(store, "game_studio")["keys"]] == ["game-backend"]


def test_cli_new_tenant_defaults_to_pro(tmp_path: Path) -> None:
    db = str(tmp_path / "cli.db")
    _cli("provision", "--db", db, "--tenant", "fresh_one")
    assert _tenant(TenantRegistryStore(db), "fresh_one")["plan"] == "pro"


# -- admin HTTP -------------------------------------------------------------------------


def test_admin_http_rotation(tmp_path: Path) -> None:
    app = FastAPI()
    install_multitenant_control_plane(app, {}, expected_api_key="master-key", registry_db_path=tmp_path / "a.db")
    op = {"X-API-Key": "master-key"}
    with TestClient(app) as client:
        r = client.post("/v1/admin/tenants", headers=op, json={"tenant_id": "game_studio", **ENTERPRISE})
        assert r.status_code == 200, r.text
        r = client.post("/v1/admin/tenants", headers=op, json={"tenant_id": "game_studio", "key_label": "again"})
        assert r.status_code == 200 and r.json()["plan"] == "enterprise_crc"

        new = client.post("/v1/admin/tenants/game_studio/keys", headers=op, json={"key_label": "server"})
        assert new.status_code == 200, new.text
        bad = client.post("/v1/admin/tenants/game_studio/revoke", headers=op, json={"except_key_prefix": "nope"})
        assert bad.status_code == 409
        ok = client.post(
            "/v1/admin/tenants/game_studio/revoke", headers=op, json={"except_key_prefix": new.json()["key_prefix"]}
        )
        assert ok.status_code == 200 and ok.json()["revoked_keys"] == 2

        assert client.post("/v1/admin/tenants/nobody/keys", headers=op, json={}).status_code == 422
        tenant_key = new.json()["api_key"]
        denied = client.post("/v1/admin/tenants/game_studio/keys", headers={"X-API-Key": tenant_key}, json={})
        assert denied.status_code == 403


def test_admin_revoke_rejects_blank_or_malformed_filters(tmp_path: Path) -> None:
    app = FastAPI()
    install_multitenant_control_plane(app, {}, expected_api_key="master-key", registry_db_path=tmp_path / "b.db")
    op = {"X-API-Key": "master-key"}
    with TestClient(app) as client:
        client.post("/v1/admin/tenants", headers=op, json={"tenant_id": "game_studio", "key_label": "old"})
        client.post("/v1/admin/tenants/game_studio/keys", headers=op, json={"key_label": "new"})
        for body in (
            {"except_key_prefix": ""},  # unset shell variable in a rotation script
            {"except_key_prefix": None},
            {"except_key_prefix": "   "},
            {"key_prefix": ""},
            {"label": 5},
            {"allow_multiple": "false"},
            {"deactivate_tenant": "yes"},
        ):
            r = client.post("/v1/admin/tenants/game_studio/revoke", headers=op, json=body)
            assert r.status_code == 422, (body, r.status_code, r.text)
        keys = client.get("/v1/admin/tenants", headers=op).json()["tenants"]
        assert next(t for t in keys if t["tenant_id"] == "game_studio")["active_keys"] == 2
