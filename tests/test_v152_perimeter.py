"""B.5 PR 1 (v1.5.2): периметр live_observatory, LRU, SSRF-гейт, Pydantic-валидация.

Контракт (ревью B.5, пункты 3-4):
- /v1/neuro/live/{scope_id} закрыт строгим 401 без ключа для всех скоупов;
  /neuro-studio/api/live/{scope_id} — demo:sandbox открыт без ключа,
  не-песочничные скоупы — 401 ДО аллокации (снапшот/движок не вызываются);
- Authorization: Bearer и X-API-Key равнозначны на всех защищённых маршрутах
  и на /neuro-studio/api/identity (трёхсостоятельная семантика сохранена:
  без заголовка -> public, валидный ключ -> operator, иначе строго 401);
- _HOMEOSTASIS_SCOPES — OrderedDict-LRU maxsize=256;
- webhook_url из тела /v1/heartbeat игнорируется; цель вебхука — только
  серверный конфиг/env; SSRF-гейт блокирует private/loopback/link-local/
  metadata и не-https; httpx.HTTPError -> 502;
- /v1/profile и /v1/ingest: битые типы/значения -> 422 (не 500);
  PUT /v1/profile не пересоздаёт живой BrainEngine.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import httpx
from fastapi.testclient import TestClient

from kristina_brain import BrainEngine, create_state_store
from kristina_brain.control_plane import (
    create_control_plane_app,
    webhook_target_is_public,
)
from kristina_brain.live_observatory import (
    _HOMEOSTASIS_SCOPES,
    _HOMEOSTASIS_SCOPES_MAX,
    get_scope_homeostasis,
)

API_KEY = "perimeter-test-key-42"


def _hermetic_env(tmp: str) -> mock._patch_dict:
    """Герметичное окружение: dev-опт-аутов и внешних DSN нет, identity — файл."""
    return mock.patch.dict(
        os.environ,
        {
            "BRAIN_CONTROL_NO_AUTH": "",
            "BRAIN_CONTROL_API_KEY": "",
            "BRAIN_WEBHOOK_URL": "",
            "BRAIN_IDENTITY_DATABASE_URL": "",
            "DATABASE_URL": "",
            "BRAIN_IDENTITY_DB": str(Path(tmp) / "identity.db"),
        },
    )


def _make_app(tmp: str, **kwargs: Any) -> Any:
    store = create_state_store(Path(tmp) / "perimeter.db")
    return create_control_plane_app(store=store, api_key=API_KEY, **kwargs)


class TestLivePerimeter(unittest.TestCase):
    def test_v1_live_alias_closed_without_key(self) -> None:
        """/v1/neuro/live — весь алиас под ключом, включая песочницу."""
        with tempfile.TemporaryDirectory() as tmp, _hermetic_env(tmp):
            app = _make_app(tmp)
            with TestClient(app) as client:
                r = client.get("/v1/neuro/live/demo:sandbox")
                self.assertEqual(r.status_code, 401)
                r = client.get(
                    "/v1/neuro/live/demo:sandbox",
                    headers={"X-API-Key": API_KEY},
                )
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["scope_id"], "demo:sandbox")
                self.assertTrue(r.json()["pii_redacted"])

    def test_ui_live_401_before_scope_allocation(self) -> None:
        """Песочница открыта; не-песочничный скоуп — 401 ДО аллокации."""
        with tempfile.TemporaryDirectory() as tmp, _hermetic_env(tmp):
            app = _make_app(tmp)
            with TestClient(app) as client:
                r = client.get("/neuro-studio/api/live/demo:sandbox")
                self.assertEqual(r.status_code, 200)

                snap_mock = mock.AsyncMock(return_value={"status": "stub"})
                with mock.patch(
                    "kristina_brain.live_observatory._build_zero_pii_snapshot",
                    snap_mock,
                ):
                    r = client.get("/neuro-studio/api/live/intruder:1")
                    self.assertEqual(r.status_code, 401)
                    snap_mock.assert_not_called()  # скоуп не аллоцирован

                    r = client.get(
                        "/neuro-studio/api/live/intruder:1",
                        headers={"Authorization": f"Bearer {API_KEY}"},
                    )
                    self.assertEqual(r.status_code, 200)
                    snap_mock.assert_called_once()

    def test_identity_unified_bearer_and_x_api_key(self) -> None:
        """/neuro-studio/api/identity: Bearer == X-API-Key, строгий 401."""
        with tempfile.TemporaryDirectory() as tmp, _hermetic_env(tmp):
            app = _make_app(tmp)
            with TestClient(app) as client:
                r = client.get("/neuro-studio/api/identity")
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["mode"], "public")

                r = client.get(
                    "/neuro-studio/api/identity",
                    headers={"X-API-Key": API_KEY},
                )
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["mode"], "operator")

                r = client.get(
                    "/neuro-studio/api/identity",
                    headers={"Authorization": f"Bearer {API_KEY}"},
                )
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["mode"], "operator")

                r = client.get(
                    "/neuro-studio/api/identity",
                    headers={"X-API-Key": "wrong-key"},
                )
                self.assertEqual(r.status_code, 401)

                r = client.get(
                    "/neuro-studio/api/identity",
                    headers={"X-API-Key": ""},
                )
                self.assertEqual(r.status_code, 401)


class TestHomeostasisLru(unittest.TestCase):
    def test_lru_eviction_and_touch(self) -> None:
        _HOMEOSTASIS_SCOPES.clear()
        try:
            for i in range(_HOMEOSTASIS_SCOPES_MAX + 44):
                get_scope_homeostasis(f"lru:{i}")
            self.assertEqual(len(_HOMEOSTASIS_SCOPES), _HOMEOSTASIS_SCOPES_MAX)
            self.assertNotIn("lru:0", _HOMEOSTASIS_SCOPES)
            self.assertIn(f"lru:{_HOMEOSTASIS_SCOPES_MAX + 43}", _HOMEOSTASIS_SCOPES)
            # touch освежает позицию: ранний скоуп не вытесняется первым
            get_scope_homeostasis("lru:44")
            get_scope_homeostasis("fresh:1")
            self.assertIn("lru:44", _HOMEOSTASIS_SCOPES)
        finally:
            _HOMEOSTASIS_SCOPES.clear()


class _FailingAsyncClient:
    """Стаб httpx.AsyncClient: post всегда падает ConnectError."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def __aenter__(self) -> _FailingAsyncClient:
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        return False

    async def post(self, *args: Any, **kwargs: Any) -> Any:
        raise httpx.ConnectError("refused")


MESSAGE_TICK: dict[str, Any] = {"effective_decision": {"action": "message"}, "reservation_id": "reserved"}


class TestWebhookSsrf(unittest.TestCase):
    def test_ssrf_gate_blocks_non_public_targets(self) -> None:
        self.assertFalse(webhook_target_is_public("https://127.0.0.1/hook"))
        self.assertFalse(webhook_target_is_public("https://[::1]/hook"))
        self.assertFalse(webhook_target_is_public("https://10.0.0.5/hook"))
        self.assertFalse(webhook_target_is_public("https://192.168.1.10/hook"))
        self.assertFalse(
            webhook_target_is_public("https://169.254.169.254/latest/meta-data")
        )
        self.assertFalse(webhook_target_is_public("https://[fd00:ec2::254]/hook"))
        self.assertFalse(webhook_target_is_public("http://1.1.1.1/hook"))
        self.assertFalse(webhook_target_is_public("ftp://1.1.1.1/hook"))
        self.assertFalse(webhook_target_is_public("https:///no-host"))
        self.assertTrue(webhook_target_is_public("https://1.1.1.1/hook"))
        self.assertTrue(webhook_target_is_public("https://[2606:4700:4700::1111]/hook"))

    def test_heartbeat_ignores_body_webhook_url(self) -> None:
        """webhook_url из тела мёртв: клиент httpx не должен создаваться."""
        with tempfile.TemporaryDirectory() as tmp, _hermetic_env(tmp):
            app = _make_app(tmp)
            with TestClient(app) as client:
                with (
                    mock.patch.object(
                        BrainEngine,
                        "heartbeat_tick",
                        mock.AsyncMock(return_value=dict(MESSAGE_TICK)),
                    ),
                    mock.patch(
                        "kristina_brain.control_plane.httpx.AsyncClient",
                        side_effect=AssertionError("body webhook_url must be inert"),
                    ),
                ):
                    r = client.post(
                        "/v1/heartbeat/probe:scope",
                        headers={"X-API-Key": API_KEY},
                        json={
                            "commit_proactive_send": True,
                            "webhook_url": "https://1.1.1.1/hook",
                        },
                    )
                self.assertEqual(r.status_code, 200)
                self.assertFalse(r.json()["webhook_dispatched"])

    def test_heartbeat_blocks_internal_configured_webhook_502(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _hermetic_env(tmp):
            app = _make_app(tmp, webhook_url="https://127.0.0.1/hook")
            with TestClient(app) as client:
                with mock.patch.object(
                    BrainEngine,
                    "heartbeat_tick",
                    mock.AsyncMock(return_value=dict(MESSAGE_TICK)),
                ):
                    r = client.post(
                        "/v1/heartbeat/probe:scope",
                        headers={"X-API-Key": API_KEY},
                        json={"commit_proactive_send": True},
                    )
                self.assertEqual(r.status_code, 502)
                self.assertIn("SSRF", r.json()["detail"])

    def test_heartbeat_httpx_error_maps_to_502(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _hermetic_env(tmp):
            app = _make_app(tmp, webhook_url="https://1.1.1.1/hook")
            with TestClient(app) as client:
                with (
                    mock.patch.object(
                        BrainEngine,
                        "heartbeat_tick",
                        mock.AsyncMock(return_value=dict(MESSAGE_TICK)),
                    ),
                    mock.patch(
                        "kristina_brain.control_plane.httpx.AsyncClient",
                        _FailingAsyncClient,
                    ),
                ):
                    r = client.post(
                        "/v1/heartbeat/probe:scope",
                        headers={"X-API-Key": API_KEY},
                        json={"commit_proactive_send": True},
                    )
                self.assertEqual(r.status_code, 502)
                self.assertIn("ConnectError", r.json()["detail"])


class TestRequestValidation(unittest.TestCase):
    def test_profile_patch_rejects_bad_types_and_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _hermetic_env(tmp):
            app = _make_app(tmp)
            with TestClient(app) as client:
                h = {"X-API-Key": API_KEY}
                self.assertEqual(
                    client.put(
                        "/v1/profile", headers=h, json={"proactive_threshold": "abc"}
                    ).status_code,
                    422,
                )
                self.assertEqual(
                    client.put(
                        "/v1/profile",
                        headers=h,
                        json={"proactive_cooldown_seconds": "soon"},
                    ).status_code,
                    422,
                )
                self.assertEqual(
                    client.put(
                        "/v1/profile",
                        headers=h,
                        json={"enable_slow_modes_in_decisions": "maybe"},
                    ).status_code,
                    422,
                )
                self.assertEqual(
                    client.put(
                        "/v1/profile", headers=h, json={"proactive_threshold": 5.0}
                    ).status_code,
                    422,
                )
                self.assertEqual(
                    client.put(
                        "/v1/profile", headers=h, json={"timezone": "Not/AZone"}
                    ).status_code,
                    422,
                )
                ok = client.put(
                    "/v1/profile",
                    headers=h,
                    json={
                        "proactive_threshold": 0.55,
                        "enable_slow_modes_in_decisions": True,
                    },
                )
                self.assertEqual(ok.status_code, 200)
                self.assertEqual(ok.json()["proactive_threshold"], 0.55)

    def test_ingest_rejects_bad_types_and_empty_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _hermetic_env(tmp):
            app = _make_app(tmp)
            with TestClient(app) as client:
                h = {"X-API-Key": API_KEY}
                base = {"scope_id": "s:1", "event_id": "e-1", "user_input": "hi"}
                self.assertEqual(
                    client.post(
                        "/v1/ingest", headers=h, json={**base, "intensity": "abc"}
                    ).status_code,
                    422,
                )
                self.assertEqual(
                    client.post(
                        "/v1/ingest", headers=h, json={"scope_id": "s:1"}
                    ).status_code,
                    422,
                )
                self.assertEqual(
                    client.post(
                        "/v1/ingest", headers=h, json={**base, "scope_id": "   "}
                    ).status_code,
                    422,
                )
                self.assertEqual(
                    client.post(
                        "/v1/ingest", headers=h, json={**base, "scope_id": 42}
                    ).status_code,
                    422,
                )

    def test_sleep_rejects_bad_reward_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _hermetic_env(tmp):
            app = _make_app(tmp)
            with TestClient(app) as client:
                h = {"X-API-Key": API_KEY}
                self.assertEqual(
                    client.post(
                        "/v1/sleep/s:1", headers=h, json={"reward_signal": "abc"}
                    ).status_code,
                    422,
                )
                ok = client.post("/v1/sleep/s:1", headers=h, json={"reward_signal": 0.5})
                self.assertEqual(ok.status_code, 200)

    def test_profile_update_does_not_recreate_engine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _hermetic_env(tmp):
            engine_spy = mock.Mock(wraps=BrainEngine)
            with mock.patch("kristina_brain.control_plane.BrainEngine", engine_spy):
                app = _make_app(tmp)
                with TestClient(app) as client:
                    self.assertEqual(engine_spy.call_count, 1)
                    r = client.put(
                        "/v1/profile",
                        headers={"X-API-Key": API_KEY},
                        json={"proactive_threshold": 0.55},
                    )
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(engine_spy.call_count, 1)  # движок не пересоздан
                    got = client.get("/v1/profile", headers={"X-API-Key": API_KEY})
                    self.assertEqual(got.json()["proactive_threshold"], 0.55)


if __name__ == "__main__":
    unittest.main()
