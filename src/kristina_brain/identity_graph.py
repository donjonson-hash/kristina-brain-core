"""Identity Graph: read-only доступ к данным идентичности для Neuro Studio.

Контракт Этапа A (docs/memory-identity.md в kristina-revolutionary):
- чтение SQLite строго по read-only URI (``file:...?mode=ro``): обсерватория
  никогда не создаёт файл по опечатке в пути и не берёт write-lock поверх
  живого бота;
- отсутствующий файл/таблицы -> нулевые агрегаты, никогда не исключение;
- все чтения идут через ``IdentityGraphReader`` — на Этапе B переключение
  revolutionary на PostgreSQL потребует только новой реализации протокола,
  live_observatory.py не меняется;
- Zero-PII: публичный снимок содержит только обезличенные счётчики,
  операторский (под X-API-Key) — person_id, имена/алиасы, каналы провайдеров
  без сырых внешних id и 0 символов переписок.
"""
from __future__ import annotations

import importlib
import logging
import os
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class IdentityGraphReader(Protocol):
    """Протокол чтения Identity Graph (Этап B добавит PostgreSQL-реализацию)."""

    def public_counters(self) -> dict[str, int]: ...

    def operator_snapshot(self, limit: int = 50) -> dict[str, Any]: ...


class SQLiteIdentityGraphReader:
    """Read-only ридер identity-хранилища (kristina_memory.db)."""

    def __init__(self, db_path: str) -> None:
        self.db_path = str(db_path or "")

    def _connect(self) -> sqlite3.Connection | None:
        if not self.db_path or not os.path.isfile(self.db_path):
            return None
        try:
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            return conn
        except sqlite3.Error:
            return None

    @staticmethod
    def _count(
        conn: sqlite3.Connection, sql: str, params: tuple[Any, ...] = ()
    ) -> int:
        try:
            row = conn.execute(sql, params).fetchone()
            return int(row[0]) if row else 0
        except sqlite3.Error:
            return 0

    def public_counters(self) -> dict[str, int]:
        """4 обезличенных счётчика публичного режима (0 при пустом хранилище)."""
        zeros = {
            "total_persons": 0,
            "linked_accounts_count": 0,
            "active_persons_24h": 0,
            "ttl_compactions_count": 0,
        }
        conn = self._connect()
        if conn is None:
            return zeros
        try:
            zeros["total_persons"] = self._count(conn, "SELECT COUNT(*) FROM persons")
            # linked = аккаунты персон с числом аккаунтов > 1 (ручная линковка)
            zeros["linked_accounts_count"] = self._count(
                conn,
                "SELECT COUNT(*) FROM person_accounts WHERE person_id IN ("
                "SELECT person_id FROM person_accounts GROUP BY person_id"
                " HAVING COUNT(*) > 1)",
            )
            day_ago = (
                datetime.now(UTC) - timedelta(hours=24)
            ).isoformat()
            zeros["active_persons_24h"] = self._count(
                conn,
                "SELECT COUNT(DISTINCT sp.person_id) FROM session_persons sp"
                " JOIN messages m ON m.session_id = sp.session_id"
                " WHERE m.timestamp >= ?",
                (day_ago,),
            )
            # контракт с Этапом C: TTL-компакт пишет op='ttl_compact' в person_op_log
            zeros["ttl_compactions_count"] = self._count(
                conn, "SELECT COUNT(*) FROM person_op_log WHERE op = 'ttl_compact'"
            )
            return zeros
        except sqlite3.Error:
            return zeros
        finally:
            conn.close()

    def operator_snapshot(self, limit: int = 50) -> dict[str, Any]:
        """Операторская таблица + журнал /link и /forgetme (метаданные, без текста).

        Сырые внешние id намеренно НЕ возвращаются — только каналы провайдеров.
        """
        out: dict[str, Any] = {"persons": [], "op_log": []}
        conn = self._connect()
        if conn is None:
            return out
        bounded = max(1, min(int(limit), 200))
        try:
            rows = conn.execute(
                "SELECT pa.person_id,"
                " MIN(pa.created_at) AS first_seen,"
                " GROUP_CONCAT(DISTINCT pa.provider) AS channels,"
                " MAX(m.timestamp) AS last_active_at"
                " FROM person_accounts pa"
                " LEFT JOIN session_persons sp ON sp.person_id = pa.person_id"
                " LEFT JOIN messages m ON m.session_id = sp.session_id"
                " GROUP BY pa.person_id"
                " ORDER BY last_active_at DESC LIMIT ?",
                (bounded,),
            ).fetchall()
            names = {
                r["person_id"]: (r["display_name"] or "")
                for r in conn.execute(
                    "SELECT person_id, display_name FROM persons"
                ).fetchall()
            }
            out["persons"] = [
                {
                    "person_id": int(r["person_id"]),
                    "display_name": names.get(r["person_id"]) or "",
                    "channels": [
                        c for c in str(r["channels"] or "").split(",") if c
                    ],
                    "first_seen": r["first_seen"] or "",
                    "last_active_at": r["last_active_at"] or "",
                }
                for r in rows
            ]
            log_rows = conn.execute(
                "SELECT person_id, op, created_at FROM person_op_log"
                " ORDER BY id DESC LIMIT 50"
            ).fetchall()
            out["op_log"] = [
                {
                    "person_id": int(r["person_id"]),
                    "op": str(r["op"]),
                    "created_at": r["created_at"] or "",
                }
                for r in log_rows
            ]
            return out
        except sqlite3.Error:
            return out
        finally:
            conn.close()


class PostgresIdentityGraphReader:
    """Read-only ридер identity-хранилища на PostgreSQL (Этап B).

    psycopg импортируется ЛЕНИВО (importlib): ядро без optional extra
    ``postgres`` продолжает работать на SQLite без ModuleNotFoundError.
    Подключение строго read-only на уровне движка
    (``default_transaction_read_only=on``) — аналог ``mode=ro``;
    ``statement_timeout=3000`` защищает панель от тяжёлых запросов.
    Отсутствие таблиц -> нулевые агрегаты, никогда не исключение.

    B.5.2: вместо поштучного psycopg.connect() — переиспользуемый
    ``psycopg_pool.ConnectionPool`` (max_size=4, connect_timeout=3):
    панель Identity Graph опрашивается регулярно, коннекты не пересоздаются.
    Методы синхронные (пул sync) — из async-маршрутов вызываются через
    ``asyncio.to_thread``; ошибки логируются через ``logger.warning``.
    """

    def __init__(self, dsn: str, max_size: int = 4) -> None:
        self.dsn = str(dsn or "")
        self.max_size = int(max_size)
        self._pool: Any = None
        self._pool_lock = threading.Lock()

    def _ensure_pool(self) -> Any:
        """Ленивый пул коннектов (None — драйвер/DSN недоступны).

        Потокобезопасно: чтения идут через asyncio.to_thread в разных
        потоках. Пул создаётся закрытым (open=False) и открывается явно —
        инициализация не разъезжается по потокам.
        """
        if not self.dsn:
            return None
        if self._pool is not None:
            return self._pool
        with self._pool_lock:
            if self._pool is not None:
                return self._pool
            try:
                psycopg_pool = importlib.import_module("psycopg_pool")
                rows = importlib.import_module("psycopg.rows")
            except ImportError:
                return None
            try:
                pool = psycopg_pool.ConnectionPool(
                    conninfo=self.dsn,
                    min_size=0,
                    max_size=self.max_size,
                    open=False,
                    timeout=3.0,
                    kwargs={
                        "autocommit": True,
                        "row_factory": rows.dict_row,
                        "connect_timeout": 3,
                        "options": (
                            "-c default_transaction_read_only=on"
                            " -c statement_timeout=3000"
                        ),
                    },
                )
                pool.open()
                self._pool = pool
            except Exception as exc:
                logger.warning("IdentityGraph PG pool init failed: %s", exc)
                return None
        return self._pool

    def close(self) -> None:
        """Закрыть пул (освобождает рабочие потоки и сокеты)."""
        with self._pool_lock:
            if self._pool is not None:
                try:
                    self._pool.close()
                finally:
                    self._pool = None

    @staticmethod
    def _count(conn: Any, sql: str, params: tuple[Any, ...] = ()) -> int:
        try:
            row = conn.execute(sql, params).fetchone()
            return int(row["n"]) if row else 0
        except Exception as exc:
            logger.warning("IdentityGraph PG count failed: %s", exc)
            return 0

    def public_counters(self) -> dict[str, int]:
        zeros = {
            "total_persons": 0,
            "linked_accounts_count": 0,
            "active_persons_24h": 0,
            "ttl_compactions_count": 0,
        }
        pool = self._ensure_pool()
        if pool is None:
            return zeros
        try:
            # pool.connection() сам делает getconn/putconn: сырой conn.close()
            # закрывает сокет, НЕ возвращая слот в пул (утечка max_size).
            with pool.connection() as conn:
                zeros["total_persons"] = self._count(
                    conn, "SELECT COUNT(*) AS n FROM persons"
                )
                zeros["linked_accounts_count"] = self._count(
                    conn,
                    "SELECT COUNT(*) AS n FROM person_accounts WHERE person_id IN ("
                    "SELECT person_id FROM person_accounts GROUP BY person_id"
                    " HAVING COUNT(*) > 1)",
                )
                day_ago = (datetime.now(UTC) - timedelta(hours=24)).isoformat()
                zeros["active_persons_24h"] = self._count(
                    conn,
                    "SELECT COUNT(DISTINCT sp.person_id) AS n FROM session_persons sp"
                    " JOIN messages m ON m.session_id = sp.session_id"
                    " WHERE m.timestamp >= %s",
                    (day_ago,),
                )
                zeros["ttl_compactions_count"] = self._count(
                    conn,
                    "SELECT COUNT(*) AS n FROM person_op_log WHERE op = %s",
                    ("ttl_compact",),
                )
            return zeros
        except Exception as exc:
            logger.warning("IdentityGraph PG public_counters failed: %s", exc)
            return zeros

    def operator_snapshot(self, limit: int = 50) -> dict[str, Any]:
        out: dict[str, Any] = {"persons": [], "op_log": []}
        pool = self._ensure_pool()
        if pool is None:
            return out
        bounded = max(1, min(int(limit), 200))
        try:
            with pool.connection() as conn:
                rows = conn.execute(
                    "SELECT pa.person_id,"
                    " MIN(pa.created_at) AS first_seen,"
                    " string_agg(DISTINCT pa.provider, ',') AS channels,"
                    " MAX(m.timestamp) AS last_active_at"
                    " FROM person_accounts pa"
                    " LEFT JOIN session_persons sp ON sp.person_id = pa.person_id"
                    " LEFT JOIN messages m ON m.session_id = sp.session_id"
                    " GROUP BY pa.person_id"
                    " ORDER BY last_active_at DESC NULLS LAST"
                    " LIMIT %s",
                    (bounded,),
                ).fetchall()
                names = {
                    int(r["person_id"]): (r["display_name"] or "")
                    for r in conn.execute(
                        "SELECT person_id, display_name FROM persons"
                    ).fetchall()
                }
                out["persons"] = [
                    {
                        "person_id": int(r["person_id"]),
                        "display_name": names.get(int(r["person_id"]), ""),
                        "channels": [
                            c for c in str(r["channels"] or "").split(",") if c
                        ],
                        "first_seen": r["first_seen"] or "",
                        "last_active_at": r["last_active_at"] or "",
                    }
                    for r in rows
                ]
                log_rows = conn.execute(
                    "SELECT person_id, op, created_at FROM person_op_log"
                    " ORDER BY id DESC LIMIT 50"
                ).fetchall()
                out["op_log"] = [
                    {
                        "person_id": int(r["person_id"]),
                        "op": str(r["op"]),
                        "created_at": r["created_at"] or "",
                    }
                    for r in log_rows
                ]
            return out
        except Exception as exc:
            logger.warning("IdentityGraph PG operator_snapshot failed: %s", exc)
            return out


def build_identity_reader() -> IdentityGraphReader:
    """Фабрика ридера Identity Graph по env (контракт Этапа B).

    ``BRAIN_IDENTITY_DATABASE_URL`` (фолбэк ``DATABASE_URL`` — схема может
    быть общей с рантаймом) переключает панель на живой PostgreSQL;
    иначе работает файловый read-only режим ``BRAIN_IDENTITY_DB``.
    """
    dsn = (
        os.getenv("BRAIN_IDENTITY_DATABASE_URL")
        or os.getenv("DATABASE_URL")
        or ""
    )
    if dsn:
        return PostgresIdentityGraphReader(dsn)
    return SQLiteIdentityGraphReader(os.getenv("BRAIN_IDENTITY_DB", ""))
