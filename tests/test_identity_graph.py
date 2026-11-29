"""Identity Graph (Этап A): reader + трёхсостоятельный identity-эндпоинт.

Контракт: read-only URI (без создания файла по опечатке), нулевые агрегаты
на пустом хранилище, Zero-PII публичного режима, 401 на битый ключ без
деградации в public, протокол IdentityGraphReader под Этап B (PostgreSQL).
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from kristina_brain.identity_graph import SQLiteIdentityGraphReader
from kristina_brain.live_observatory import create_observatory_router


class _StubPriors:
    def __init__(self) -> None:
        self.priors: dict[str, Any] = {}


class _StubState:
    def __init__(self) -> None:
        self.priors = _StubPriors()


class _StubHomeostasis:
    async def load_state(self, scope_id: str) -> _StubState:
        return _StubState()


class _StubEngine:
    def __init__(self) -> None:
        self.homeostasis = _StubHomeostasis()


def _seed_identity_db(path: str) -> None:
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE persons (
            person_id INTEGER PRIMARY KEY AUTOINCREMENT,
            display_name TEXT, created_at TEXT NOT NULL);
        CREATE TABLE person_accounts (
            provider TEXT NOT NULL, external_id TEXT NOT NULL,
            person_id INTEGER NOT NULL, created_at TEXT NOT NULL,
            PRIMARY KEY (provider, external_id));
        CREATE TABLE session_persons (
            session_id TEXT PRIMARY KEY, person_id INTEGER NOT NULL);
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
            role TEXT NOT NULL, content TEXT NOT NULL, speaker TEXT,
            channel TEXT DEFAULT 'unknown', timestamp TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE person_op_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, person_id INTEGER NOT NULL,
            op TEXT NOT NULL, created_at TEXT NOT NULL);
        """
    )
    now = datetime.now(UTC).isoformat()
    con.executemany(
        "INSERT INTO persons (person_id, display_name, created_at) VALUES (?, ?, ?)",
        [(1, "Крис", now), (2, None, now)],
    )
    con.executemany(
        "INSERT INTO person_accounts VALUES (?, ?, ?, ?)",
        [
            ("telegram", "1121760557", 1, now),
            ("web", "1121760557", 1, now),
            ("telegram", "1326334555", 2, now),
        ],
    )
    con.executemany(
        "INSERT INTO session_persons VALUES (?, ?)",
        [
            ('["telegram","1121760557","1121760557"]', 1),
            ('["telegram","1326334555","1326334555"]', 2),
        ],
    )
    con.executemany(
        "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
        [
            ('["telegram","1121760557","1121760557"]', "user", "СЕКРЕТ-ПЕРЕПИСКА-КРИСА", now),
            ('["telegram","1326334555","1326334555"]', "user", "Иван из Томска на связи", now),
        ],
    )
    con.execute(
        "INSERT INTO person_op_log (person_id, op, created_at) VALUES (1, 'link', ?)",
        (now,),
    )
    con.commit()
    con.close()


# ─── Reader: read-only URI, нули на пустом, агрегаты на сидированном ───

def test_reader_missing_file_returns_zeros_and_creates_nothing(tmp_path):
    missing = str(tmp_path / "no_such_identity.db")
    reader = SQLiteIdentityGraphReader(missing)
    assert reader.public_counters() == {
        "total_persons": 0,
        "linked_accounts_count": 0,
        "active_persons_24h": 0,
        "ttl_compactions_count": 0,
    }
    assert reader.operator_snapshot() == {"persons": [], "op_log": []}
    # опечатка в пути не создаёт файл (read-only URI)
    assert not os.path.exists(missing)


def test_reader_missing_tables_return_zeros(tmp_path):
    path = str(tmp_path / "empty.db")
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE unrelated (x)")
    con.commit()
    con.close()
    reader = SQLiteIdentityGraphReader(path)
    assert reader.public_counters()["total_persons"] == 0
    assert reader.operator_snapshot() == {"persons": [], "op_log": []}


def test_reader_counters_and_zero_pii_snapshot(tmp_path):
    path = str(tmp_path / "identity.db")
    _seed_identity_db(path)
    reader = SQLiteIdentityGraphReader(path)
    counters = reader.public_counters()
    assert counters["total_persons"] == 2
    assert counters["linked_accounts_count"] == 2  # два аккаунта person 1
    assert counters["active_persons_24h"] == 2
    assert counters["ttl_compactions_count"] == 0

    snap = reader.operator_snapshot()
    assert sorted(p["person_id"] for p in snap["persons"]) == [1, 2]
    p1 = next(p for p in snap["persons"] if p["person_id"] == 1)
    assert p1["display_name"] == "Крис"
    assert set(p1["channels"]) == {"telegram", "web"}
    assert snap["op_log"] == [
        {"person_id": 1, "op": "link", "created_at": snap["op_log"][0]["created_at"]}
    ]
    # Zero-PII: ни сырых внешних id, ни текста переписок
    blob = json.dumps(snap, ensure_ascii=False)
    assert "1121760557" not in blob
    assert "1326334555" not in blob
    assert "СЕКРЕТ-ПЕРЕПИСКА" not in blob
    assert "Иван из Томска" not in blob


# ─── Эндпоинт: трёхсостоятельная семантика ───

def _client(tmp_path, monkeypatch, api_key_env: str | None = "secret-key"):
    path = str(tmp_path / "identity.db")
    _seed_identity_db(path)
    monkeypatch.setenv("BRAIN_IDENTITY_DB", path)
    if api_key_env is None:
        monkeypatch.delenv("BRAIN_CONTROL_API_KEY", raising=False)
    else:
        monkeypatch.setenv("BRAIN_CONTROL_API_KEY", api_key_env)
    monkeypatch.delenv("BRAIN_CONTROL_NO_AUTH", raising=False)
    app = FastAPI()
    app.include_router(create_observatory_router({"engine": _StubEngine()}))
    return TestClient(app)


def test_identity_public_mode_counters_only(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    r = client.get("/neuro-studio/api/identity")
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "public"
    assert body["total_persons"] == 2
    # публичный режим не отдаёт ничего кроме счётчиков
    assert "persons" not in body
    assert "op_log" not in body
    assert "1121760557" not in r.text


def test_identity_operator_mode_with_valid_key(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    r = client.get("/neuro-studio/api/identity", headers={"X-API-Key": "secret-key"})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "operator"
    assert len(body["persons"]) == 2
    assert body["persons"][0]["authority_trust"] == 0.0
    assert body["op_log"][0]["op"] == "link"
    assert "СЕКРЕТ-ПЕРЕПИСКА" not in r.text


def test_identity_invalid_key_is_401_without_public_fallback(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    r = client.get("/neuro-studio/api/identity", headers={"X-API-Key": "WRONG"})
    assert r.status_code == 401
    # не деградирует в public: никаких счётчиков в ответе ошибки
    assert "total_persons" not in r.json()


def test_identity_unconfigured_secret_is_401_for_operator_attempt(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, api_key_env=None)
    # без заголовка — публичный режим работает и без секрета
    assert client.get("/neuro-studio/api/identity").status_code == 200
    # с заголовком при несконфигурированном секрете — строго 401
    r = client.get("/neuro-studio/api/identity", headers={"X-API-Key": "anything"})
    assert r.status_code == 401


def test_identity_endpoint_survives_missing_db(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_IDENTITY_DB", str(tmp_path / "absent.db"))
    monkeypatch.setenv("BRAIN_CONTROL_API_KEY", "secret-key")
    monkeypatch.delenv("BRAIN_CONTROL_NO_AUTH", raising=False)
    app = FastAPI()
    app.include_router(create_observatory_router({"engine": _StubEngine()}))
    client = TestClient(app)
    r = client.get("/neuro-studio/api/identity")
    assert r.status_code == 200
    assert r.json()["total_persons"] == 0
    r2 = client.get("/neuro-studio/api/identity", headers={"X-API-Key": "secret-key"})
    assert r2.status_code == 200
    assert r2.json()["persons"] == []
