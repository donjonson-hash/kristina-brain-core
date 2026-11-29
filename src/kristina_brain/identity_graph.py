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

import os
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol, runtime_checkable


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
