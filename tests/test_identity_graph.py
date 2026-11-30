"""Identity Graph (Этап A): reader + трёхсостоятельный identity-эндпоинт.

Контракт: read-only URI (без создания файла по опечатке), нулевые агрегаты
на пустом хранилище, Zero-PII публичного режима, 401 на битый ключ без
деградации в public, протокол IdentityGraphReader под Этап B (PostgreSQL).
"""
from __future__ import annotations

import importlib
import json
import os
import sqlite3
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from kristina_brain.identity_graph import (
    PostgresIdentityGraphReader,
    SQLiteIdentityGraphReader,
    build_identity_reader,
)
from kristina_brain.live_observatory import create_observatory_router

TEST_DSN = os.getenv("TEST_DATABASE_URL") or ""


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


# ─── Фабрика ридера (Этап B) ─────────────────────────────────────

def test_build_identity_reader_prefers_identity_database_url(monkeypatch):
    monkeypatch.setenv("BRAIN_IDENTITY_DATABASE_URL", "postgresql://x/y")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert isinstance(build_identity_reader(), PostgresIdentityGraphReader)


def test_build_identity_reader_falls_back_to_shared_database_url(monkeypatch):
    monkeypatch.delenv("BRAIN_IDENTITY_DATABASE_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://shared/db")
    assert isinstance(build_identity_reader(), PostgresIdentityGraphReader)


def test_build_identity_reader_defaults_to_sqlite(monkeypatch):
    monkeypatch.delenv("BRAIN_IDENTITY_DATABASE_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("BRAIN_IDENTITY_DB", "/tmp/identity.db")
    reader = build_identity_reader()
    assert isinstance(reader, SQLiteIdentityGraphReader)
    assert reader.db_path == "/tmp/identity.db"


# ─── PostgreSQL-ридер (интеграционные, под TEST_DATABASE_URL) ───

_PG_DDL = """
DROP TABLE IF EXISTS person_op_log, messages, session_persons,
    person_accounts, persons CASCADE;
CREATE TABLE persons (
    person_id BIGSERIAL PRIMARY KEY, display_name TEXT,
    created_at TEXT NOT NULL);
CREATE TABLE person_accounts (
    provider TEXT NOT NULL, external_id TEXT NOT NULL,
    person_id BIGINT NOT NULL, created_at TEXT NOT NULL,
    PRIMARY KEY (provider, external_id));
CREATE TABLE session_persons (
    session_id TEXT PRIMARY KEY, person_id BIGINT NOT NULL);
CREATE TABLE messages (
    id BIGSERIAL PRIMARY KEY, session_id TEXT NOT NULL,
    role TEXT NOT NULL, content TEXT NOT NULL, speaker TEXT,
    channel TEXT DEFAULT 'unknown', timestamp TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now());
CREATE TABLE person_op_log (
    id BIGSERIAL PRIMARY KEY, person_id BIGINT NOT NULL,
    op TEXT NOT NULL, created_at TEXT NOT NULL);
"""


def _pg_seed() -> None:
    import importlib

    psycopg = importlib.import_module("psycopg")
    conn = psycopg.connect(TEST_DSN, autocommit=True)
    conn.execute(_PG_DDL)
    now = datetime.now(UTC).isoformat()
    conn.execute(
        "INSERT INTO persons (person_id, display_name, created_at) VALUES"
        " (1, %s, %s), (2, NULL, %s)",
        ("Крис", now, now),
    )
    conn.execute(
        "INSERT INTO person_accounts VALUES (%s,%s,%s,%s),(%s,%s,%s,%s),(%s,%s,%s,%s)",
        ("telegram", "1121760557", 1, now, "web", "1121760557", 1, now,
         "telegram", "1326334555", 2, now),
    )
    conn.execute(
        "INSERT INTO session_persons VALUES (%s,%s),(%s,%s)",
        ('["telegram","1121760557","1121760557"]', 1,
         '["telegram","1326334555","1326334555"]', 2),
    )
    conn.execute(
        "INSERT INTO messages (session_id, role, content, timestamp) VALUES"
        " (%s,%s,%s,%s),(%s,%s,%s,%s)",
        ('["telegram","1121760557","1121760557"]', "user",
         "СЕКРЕТ-ПЕРЕПИСКА-КРИСА", now,
         '["telegram","1326334555","1326334555"]', "user",
         "Иван из Томска на связи", now),
    )
    conn.execute(
        "INSERT INTO person_op_log (person_id, op, created_at) VALUES (1, %s, %s)",
        ("link", now),
    )
    conn.close()


@pytest.mark.skipif(not TEST_DSN, reason="TEST_DATABASE_URL not set")
def test_pg_reader_counters_and_zero_pii():
    _pg_seed()
    reader = PostgresIdentityGraphReader(TEST_DSN)
    counters = reader.public_counters()
    assert counters["total_persons"] == 2
    assert counters["linked_accounts_count"] == 2
    assert counters["active_persons_24h"] == 2
    assert counters["ttl_compactions_count"] == 0

    snap = reader.operator_snapshot()
    assert sorted(p["person_id"] for p in snap["persons"]) == [1, 2]
    p1 = next(p for p in snap["persons"] if p["person_id"] == 1)
    assert p1["display_name"] == "Крис"
    assert set(p1["channels"]) == {"telegram", "web"}
    assert snap["op_log"][0]["op"] == "link"
    blob = json.dumps(snap, ensure_ascii=False)
    assert "1121760557" not in blob
    assert "СЕКРЕТ-ПЕРЕПИСКА" not in blob


@pytest.mark.skipif(not TEST_DSN, reason="TEST_DATABASE_URL not set")
def test_pg_reader_is_engine_level_read_only():
    _pg_seed()
    reader = PostgresIdentityGraphReader(TEST_DSN)
    pool = reader._ensure_pool()
    assert pool is not None
    errors = importlib.import_module("psycopg.errors")
    with pytest.raises(errors.ReadOnlySqlTransaction):
        with pool.connection() as conn:
            conn.execute(
                "INSERT INTO persons (created_at) VALUES ('хакерская запись')"
            )
    reader.close()


@pytest.mark.skipif(not TEST_DSN, reason="TEST_DATABASE_URL not set")
def test_pg_reader_missing_tables_return_zeros():
    # дроп — админ-коннектом: коннект ридера read-only (как mode=ro в SQLite)
    import importlib

    psycopg = importlib.import_module("psycopg")
    admin = psycopg.connect(TEST_DSN, autocommit=True)
    admin.execute(_PG_DDL)
    admin.close()
    reader = PostgresIdentityGraphReader(TEST_DSN)
    assert reader.public_counters()["total_persons"] == 0
    assert reader.operator_snapshot() == {"persons": [], "op_log": []}


@pytest.mark.skipif(not TEST_DSN, reason="TEST_DATABASE_URL not set")
def test_pg_reader_pool_reuses_connections_under_repeated_reads():
    """B.5.2 (ревью PR #11): 10 чтений подряд на max_size=2 не утекают слоты.

    Раньше сырой conn.close() без putconn() закрывал сокет, не возвращая слот:
    операторский /neuro-studio/api/identity (2 чтения) утекал 2 слота из 4,
    3-й HTTP-запрос зависал до PoolTimeout. Теперь чтения идут через
    pool.connection() и переиспользуют одни и те же backend-процессы.
    """
    _pg_seed()
    reader = PostgresIdentityGraphReader(TEST_DSN, max_size=2)
    try:
        pool = reader._ensure_pool()
        assert pool is not None
        seen_pids: set = set()
        orig_getconn = pool.getconn

        def spy_getconn(*args, **kwargs):
            conn = orig_getconn(*args, **kwargs)
            pid = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
            seen_pids.add(int(pid))
            return conn

        pool.getconn = spy_getconn
        for _ in range(10):
            counters = reader.public_counters()
            snap = reader.operator_snapshot()
            assert counters["total_persons"] == 2, counters
            assert snap["persons"], snap
        assert 1 <= len(seen_pids) <= 2, seen_pids
    finally:
        reader.close()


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
