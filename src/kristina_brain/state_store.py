"""
Единый неблокирующий слой хранения состояния агента StateStore (закрытие AUD-01 и AUD-05).
- Переносит все дисковые транзакции SQLite из главного потока asyncio в выделенный
  сериализованный исполнитель (или использует aiosqlite/asyncpg без блокировки event loop).
- Включает режим WAL, busy_timeout=5000 и мультитенантный ключ scope_id (поддержка тысяч агентов/юзеров в одной БД,
  а также обратную совместимость с таблицами id=1 из kristina_state.db).
- Хранит таймеры и антиспам-кулдауны проактивности (last_user_activity, last_proactive, next_opportunity_at)
  в таблице proactive_runtime_state вместо RAM-словарей bot.py (AUD-05).
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractAsyncContextManager, asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import (
    Any,
    Protocol,
    TypeVar,
    runtime_checkable,
)

from .artifacts import CreativeArtifact
from .intentions import DurableIntention
from .world import WorldStateAnchor

T = TypeVar("T")


@dataclass(frozen=True)
class ProactiveScheduleRecord:
    """Персистентное состояние проактивности чата/сессии (замена RAM-словарей bot.py — AUD-05)."""

    scope_id: str
    last_user_activity: datetime | None
    last_proactive_at: datetime | None
    next_opportunity_at: datetime | None
    proactive_count_24h: int = 0
    recent_intentions: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProactiveContact:
    """One reservation and its transport receipt, independent of the cooldown clock."""

    scope_id: str
    reservation_id: str
    affect_scope: str
    status: str
    reserved_at: datetime
    delivery_id: str | None = None
    delivered_at: datetime | None = None
    outcome: str | None = None


@runtime_checkable
class SnapshotStore(Protocol):
    """Optional capability for a task-local, consistent and read-only view."""

    def read_snapshot(self) -> AbstractAsyncContextManager[None]: ...


@runtime_checkable
class PlannedIntentionStore(Protocol):
    """Peek at the next planned intention without expiring or claiming it."""

    async def planned_intention(self, scope_id: str) -> DurableIntention | None: ...


@runtime_checkable
class AtomicIngestStore(Protocol):
    """Optional capability for a single durable commit across all ingest writes."""

    def ingest_transaction(self, scope_id: str, affect: str) -> AbstractAsyncContextManager[None]: ...
    async def try_claim_appraisal(
        self, session_sha256: str, event_id: str, input_sha256: str, owner: str
    ) -> str: ...
    async def release_appraisal(self, session_sha256: str, event_id: str, owner: str) -> None: ...


@runtime_checkable
class ProactiveContactStore(AtomicIngestStore, Protocol):
    """Read and transition contacts inside the scope's ingest transaction."""

    async def get_proactive_contact(
        self, scope_id: str, *, reservation_id: str | None = None,
        delivery_id: str | None = None, delivered_only: bool = False,
    ) -> ProactiveContact | None: ...
    async def save_proactive_contact(self, record: ProactiveContact) -> None: ...


@runtime_checkable
class StateStore(Protocol):
    """Асинхронный протокол хранилища состояния мозга (SQLite WAL / PostgreSQL)."""

    async def initialize(self) -> None: ...
    async def close(self) -> None: ...

    # --- Быстрое эмоциональное состояние + идемпотентность ---
    async def load_fast_state(self, scope_id: str) -> dict[str, Any] | None: ...
    async def save_fast_state_atomic(
        self,
        scope_id: str,
        payload: Mapping[str, Any],
        *,
        event_tuple: tuple[str, str, str, str] | None = None,
    ) -> bool:
        """
        Атомарно сохраняет состояние. Если передан event_tuple=(session_sha256, event_id, input_sha256, applied_at),
        проверяет идемпотентность в одной транзакции: возвращает False, если событие уже применялось.
        """
        ...

    async def try_reserve_event(self, event_tuple: tuple[str, str, str, str]) -> bool:
        """Ранний атомарный резерв события (B.5): True — первая доставка.

        False — дубль (вызывавший обязан вернуть no-op без LLM, энергии и
        импульсов); несовпадение input_sha256 при том же event_id — ValueError.
        """
        ...

    async def release_event(self, session_sha256: str, event_id: str) -> bool:
        """Откат брони события (B.5.2): применение сорвалось после
        try_reserve_event — снять резерв, чтобы легитимный ретрай (например,
        повтор вебхука) не получал duplicate=True и не терял сообщение.
        True — бронь снята, False — записи не было."""
        ...

    async def record_experiment_once(
        self, scope_id: str, experiment_id: str, outcome: str, applied_at: str
    ) -> bool: ...

    # --- 12 медленных мод организма ---
    async def load_modes(self, scope_id: str) -> dict[str, dict[str, Any]]: ...
    async def upsert_modes_atomic(
        self,
        scope_id: str,
        modes: Sequence[Mapping[str, Any]],
        *,
        mode_event: tuple[str, str, str, str, str] | None = None,
    ) -> bool: ...

    # --- Персистентные кулдауны проактивности (AUD-05) ---
    async def get_proactive_schedule(self, scope_id: str) -> ProactiveScheduleRecord: ...
    async def upsert_proactive_schedule(self, record: ProactiveScheduleRecord) -> None: ...
    async def try_claim_proactive_slot(
        self,
        scope_id: str,
        *,
        claimed_at: datetime,
        next_opportunity_at: datetime,
        cutoff_24h: datetime,
        recent_intentions: Sequence[str],
    ) -> bool:
        """Атомарный захват слота проактивной отправки (B.5).

        Одна транзакция: условие (next_opportunity_at IS NULL OR <= claimed_at),
        инкремент proactive_count_24h с 24-часовым сбросом. Ровно один
        победитель среди параллельных heartbeat_tick(commit_proactive_send).
        """
        ...

    # --- Якоря физического контекста и часового пояса собеседника (v0.5.0) ---
    async def get_world_anchor(self, scope_id: str) -> WorldStateAnchor: ...
    async def upsert_world_anchor(self, anchor: WorldStateAnchor) -> None: ...

    # --- Эпизодическое состояние диалога и Durable Intentions (v0.6.0) ---
    async def get_dialogue_state(self, scope_id: str) -> dict[str, Any] | None: ...
    async def save_dialogue_state(self, scope_id: str, state: Mapping[str, Any]) -> None: ...
    async def commit_dialogue_state(
        self, scope_id: str, state: Mapping[str, Any], *, expected_revision: int
    ) -> bool:
        """Записывает следующий ход только на основе актуальной ревизии диалога."""
        ...

    async def get_governor_state(self, agent_id: str) -> dict[str, Any] | None: ...
    async def save_governor_state(self, agent_id: str, state: Mapping[str, Any]) -> None: ...
    async def create_intention_if_free(self, intention: DurableIntention) -> bool: ...
    async def expire_overdue_intentions(self, scope_id: str, now_iso: str) -> int: ...
    async def claim_planned_intention(
        self, scope_id: str, now_iso: str, run_due_iso: str
    ) -> DurableIntention | None: ...
    async def finish_intention(
        self,
        intention_id: str,
        *,
        status: str,
        result: Mapping[str, Any] | None,
        reason: str | None,
        updated_at_iso: str,
        scope_id: str | None = None,
        only_active: bool = False,
    ) -> bool: ...
    async def list_intentions(self, scope_id: str, *, limit: int = 10) -> list[DurableIntention]: ...

    # --- Слот устойчивых творческих черновиков / проектов агента (v0.9.0) ---
    async def upsert_artifact(self, artifact: CreativeArtifact) -> None: ...
    async def list_artifacts(self, scope_id: str, *, limit: int = 5) -> list[CreativeArtifact]: ...

    # --- Субсимвольный нейронно-синаптический граф (v1.1.0) ---
    async def get_homeostasis_state(self, scope_id: str) -> dict[str, Any] | None: ...
    async def save_homeostasis_state(
        self, scope_id: str, state: Mapping[str, Any]
    ) -> None: ...
    async def load_neural_graph(self, scope_id: str) -> dict[str, Any] | None: ...
    async def save_neural_graph(self, scope_id: str, graph: Mapping[str, Any]) -> None: ...
    async def commit_neural_graph(
        self, scope_id: str, graph: Mapping[str, Any], *, expected_rev: int
    ) -> bool: ...

    # --- Персонажи (ADR-0003): листы характера и привязка scope -> персонаж ---
    async def get_character(self, character_id: str) -> dict[str, Any] | None: ...
    async def put_character(self, character_id: str, sheet: Mapping[str, Any]) -> int: ...
    async def delete_character(self, character_id: str) -> bool: ...
    async def get_scope_character(self, scope_id: str) -> str | None: ...
    async def bind_scope_character(self, scope_id: str, character_id: str) -> None: ...

    # --- Самообучение (learning.py): состояние петли наград с CAS-ревизией ---
    async def get_learning_state(self, scope_id: str) -> dict[str, Any] | None: ...
    async def commit_learning_state(
        self, scope_id: str, state: Mapping[str, Any], *, expected_rev: int
    ) -> bool: ...

    # Ожидания привязаны к конкретным отношениям и имеют независимую ревизию.
    async def get_expectation_state(self, scope_id: str) -> dict[str, Any] | None: ...
    async def get_memory_entry(self, scope_id: str, source_id: str) -> dict[str, Any] | None: ...
    async def find_memory_entries(
        self, scope_id: str, cues: Sequence[str], *, limit: int, source_ids: Sequence[str] = (),
    ) -> list[dict[str, Any]]: ...
    async def find_observer_page(
        self, scope_id: str, cue: str, observer_id: str, *, after: tuple[int, str] | None = None, limit: int = 64,
    ) -> list[dict[str, Any]]:
        """Read one observer's exact cue, newest first, after a (revision, source ID) cursor."""
        ...
    async def commit_expectation_state(
        self,
        scope_id: str,
        state: Mapping[str, Any],
        *,
        expected_rev: int,
        expected_dialogue_revision: int | None = None,
        memory_write: Mapping[str, Any] | None = None,
        memory_notes: Sequence[Mapping[str, Any]] = (),
        memory_cues: Sequence[str] = (),
        clear_sources: bool = False,
    ) -> bool:
        """Атомарно сверяет ревизии и при необходимости дописывает запись памяти или очищает архив пары."""
        ...

    # --- Приватная Shadow-телеметрия решений без PII ---
    async def insert_shadow_telemetry_once(self, row: Mapping[str, Any]) -> bool: ...
    async def list_shadow_telemetry(
        self,
        *,
        limit: int = 100,
        kind: str | None = None,
        since_iso: str | None = None,
    ) -> list[dict[str, Any]]: ...


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _contact_ddl(*, postgres: bool = False) -> tuple[str, ...]:
    sequence = "BIGSERIAL PRIMARY KEY" if postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"
    timestamp = "TIMESTAMPTZ" if postgres else "TEXT"
    return (
        f"""
        CREATE TABLE IF NOT EXISTS brain_proactive_contacts (
            seq {sequence},
            scope_id TEXT NOT NULL,
            reservation_id TEXT NOT NULL,
            affect_scope TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('pending', 'cancelled', 'superseded', 'delivered')),
            reserved_at {timestamp} NOT NULL,
            delivery_id TEXT,
            delivered_at {timestamp},
            outcome TEXT CHECK (outcome IN ('replied', 'ignored', 'disabled')),
            UNIQUE (scope_id, reservation_id),
            UNIQUE (scope_id, delivery_id),
            CHECK (status <> 'delivered' OR (delivery_id IS NOT NULL AND delivered_at IS NOT NULL))
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_contact_latest ON brain_proactive_contacts(scope_id, seq DESC)",
        "CREATE INDEX IF NOT EXISTS idx_contact_delivered ON brain_proactive_contacts(scope_id, seq DESC) "
        "WHERE status = 'delivered'",
    )


def _contact_lookup(
    scope_id: str, reservation_id: str | None, delivery_id: str | None, delivered_only: bool, *, postgres: bool = False,
) -> tuple[str, list[str]]:
    # A fixed clock or several reservations within one tick can give equal timestamps.
    args = [scope_id]
    sql = "SELECT * FROM brain_proactive_contacts WHERE scope_id = " + ("$1" if postgres else "?")
    for column, value in (("reservation_id", reservation_id), ("delivery_id", delivery_id)):
        if value is not None:
            args.append(value)
            sql += f" AND {column} = " + (f"${len(args)}" if postgres else "?")
    if delivered_only:
        sql += " AND status = 'delivered'"
    return sql + " ORDER BY seq DESC LIMIT 1", args


def _decode_contact(row: Any, parse_time: Callable[[Any], datetime | None]) -> ProactiveContact | None:
    if row is None:
        return None
    reserved_at = parse_time(row["reserved_at"])
    if reserved_at is None:
        raise ValueError("Missing reservation timestamp")
    return ProactiveContact(
        scope_id=row["scope_id"], reservation_id=row["reservation_id"], affect_scope=row["affect_scope"],
        status=row["status"], reserved_at=reserved_at, delivery_id=row["delivery_id"],
        delivered_at=parse_time(row["delivered_at"]), outcome=row["outcome"],
    )


_PLANNED_INTENTION_SQL = """
    SELECT * FROM brain_durable_intentions
    WHERE scope_id = {} AND status = 'planned'
    ORDER BY created_at ASC, intention_id ASC
    LIMIT 1
"""


_CONTACT_UPSERT = """
    INSERT INTO brain_proactive_contacts (
        scope_id, reservation_id, affect_scope, status, reserved_at, delivery_id, delivered_at, outcome
    ) VALUES ({})
    ON CONFLICT (scope_id, reservation_id) DO UPDATE SET
        status = excluded.status, delivery_id = excluded.delivery_id,
        delivered_at = excluded.delivered_at, outcome = excluded.outcome
"""


# Both stores keep the archive outside the frequently rewritten expectation snapshot.
# The composite foreign key prevents links to another observer and cascades a scope reset.
_MEMORY_DDL = (
    """
    CREATE TABLE IF NOT EXISTS brain_memory_sources (
        scope_id TEXT NOT NULL,
        source_id TEXT NOT NULL,
        channel TEXT NOT NULL,
        event_id TEXT NOT NULL,
        delivery_id TEXT,
        record_json TEXT NOT NULL,
        PRIMARY KEY (scope_id, source_id),
        UNIQUE (scope_id, channel, event_id),
        UNIQUE (scope_id, delivery_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_memory_interpretations (
        scope_id TEXT NOT NULL,
        source_id TEXT NOT NULL,
        interpretation_id TEXT NOT NULL,
        zone TEXT NOT NULL,
        version BIGINT NOT NULL CHECK (version > 0),
        sequence_no BIGINT NOT NULL CHECK (sequence_no > 0),
        record_json TEXT NOT NULL,
        PRIMARY KEY (scope_id, source_id, interpretation_id),
        UNIQUE (scope_id, source_id, zone, version),
        UNIQUE (scope_id, source_id, sequence_no),
        FOREIGN KEY (scope_id, source_id)
            REFERENCES brain_memory_sources (scope_id, source_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_memory_cues (
        scope_id TEXT NOT NULL,
        source_id TEXT NOT NULL,
        cue TEXT NOT NULL,
        revision BIGINT NOT NULL,
        PRIMARY KEY (scope_id, source_id, cue),
        FOREIGN KEY (scope_id, source_id)
            REFERENCES brain_memory_sources (scope_id, source_id) ON DELETE CASCADE
    )
    """,
    """CREATE INDEX IF NOT EXISTS idx_brain_memory_cues_lookup
       ON brain_memory_cues(scope_id, cue, revision DESC, source_id)""",
)

_MEMORY_ENTRY_SQL = """
    SELECT s.record_json AS source_json, i.record_json AS interpretation_json
    FROM brain_memory_sources s
    LEFT JOIN brain_memory_interpretations i
      ON i.scope_id = s.scope_id AND i.source_id = s.source_id
    WHERE s.scope_id = {} AND s.source_id = {}
    ORDER BY i.sequence_no
"""


def _decode_memory_entry(rows: Sequence[Any]) -> dict[str, Any] | None:
    if not rows:
        return None
    return {
        "source": json.loads(rows[0]["source_json"]),
        "interpretations": [
            json.loads(row["interpretation_json"]) for row in rows if row["interpretation_json"] is not None
        ],
    }


def _memory_search(
    scope_id: str, cues: Sequence[str], limit: int, source_ids: Sequence[str], *, postgres: bool = False,
) -> tuple[str, tuple[Any, ...]]:
    # Select sources before expanding either child collection. UNION ALL
    # returns one row per cue or interpretation, avoiding their cross product.
    keys = sorted(set(source_ids or cues))
    markers = [f"${i}" if postgres else "?" for i in range(1, len(keys) + 3)]
    placeholders = ", ".join(markers[1:-1])
    if source_ids:
        # Enrich already selected projections, including sources without indexed cues.
        candidates = f"""
            SELECT scope_id, source_id, 0 AS revision, 0 AS hits
            FROM brain_memory_sources
            WHERE scope_id = {markers[0]} AND source_id IN ({placeholders})
        """
    else:
        candidates = f"""
            SELECT scope_id, source_id, revision, COUNT(*) AS hits
            FROM brain_memory_cues
            WHERE scope_id = {markers[0]} AND cue IN ({placeholders})
            GROUP BY scope_id, source_id, revision
        """
    chosen = f"""
        {candidates}
        ORDER BY hits DESC, revision DESC, source_id
        LIMIT {markers[-1]}
    """
    return _memory_projection(chosen), (scope_id, *keys, limit)


def _observer_page(
    scope_id: str, cue: str, observer_id: str, after: tuple[int, str] | None, limit: int, *, postgres: bool = False,
    native_json: bool = True,
) -> tuple[str, tuple[Any, ...]]:
    # Match the owner before LIMIT, including for archives without owner cues.
    # Use both sort keys so a tied revision at a boundary cannot hide evidence.
    args: list[Any] = [scope_id, cue, observer_id]
    scope, label, observer = ("$1", "$2", "$3") if postgres else ("?", "?", "?")
    owner = "s.record_json::json ->> 'observer_id'" if postgres else "json_extract(s.record_json, '$.observer_id')"
    if not native_json:
        owner = "brain_observer(s.record_json)"
    cursor = ""
    if after is not None:
        args.extend(after)
        rev, key = ("$4", "$5") if postgres else ("?4", "?5")
        cursor = f"AND c.revision <= {rev} AND (c.revision < {rev} OR c.source_id > {key})"
    args.append(limit)
    bound = f"${len(args)}" if postgres else "?"
    chosen = f"""
        SELECT c.scope_id, c.source_id, c.revision, 1 AS hits
        FROM brain_memory_cues c JOIN brain_memory_sources s USING (scope_id, source_id)
        WHERE c.scope_id = {scope} AND c.cue = {label} AND {owner} = {observer}
          {cursor}
        ORDER BY c.revision DESC, c.source_id
        LIMIT {bound}
    """
    return _memory_projection(chosen), tuple(args)


def _memory_projection(chosen: str) -> str:
    latest = """
        WHERE NOT EXISTS (
            SELECT 1 FROM brain_memory_interpretations n
            WHERE n.scope_id = i.scope_id AND n.source_id = i.source_id
              AND n.zone = i.zone AND n.version > i.version
        )
    """
    return f"""
        WITH chosen AS ({chosen})
        SELECT m.*, 0 AS part, 0 AS ordinal, s.record_json AS data
        FROM chosen m JOIN brain_memory_sources s USING (scope_id, source_id)
        UNION ALL
        SELECT m.*, 1, i.sequence_no, i.record_json
        FROM chosen m JOIN brain_memory_interpretations i USING (scope_id, source_id)
        {latest}
        UNION ALL
        SELECT m.*, 2, 0, c.cue
        FROM chosen m JOIN brain_memory_cues c USING (scope_id, source_id)
        ORDER BY hits DESC, revision DESC, source_id, part, ordinal, data
    """


def _decode_memory_search(rows: Sequence[Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for row in rows:
        if row["part"] == 0:
            results.append({"source": json.loads(row["data"]), "interpretations": [], "cues": []})
        elif row["part"] == 1:
            results[-1]["interpretations"].append(json.loads(row["data"]))
        else:
            results[-1]["cues"].append(row["data"])
    return results


def _memory_insert(
    scope_id: str, record: Mapping[str, Any], *, postgres: bool = False,
) -> tuple[str, tuple[Any, ...]]:
    payload = dict(record)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
    args: tuple[Any, ...]
    if "interpretation_id" in payload:
        sql = """INSERT INTO brain_memory_interpretations
                 (scope_id, source_id, interpretation_id, zone, version, sequence_no, record_json)"""
        args = (scope_id, payload["source_id"], payload["interpretation_id"], payload["zone"],
                payload["version"], payload["sequence"], encoded)
    else:
        sql = """INSERT INTO brain_memory_sources
                 (scope_id, source_id, channel, event_id, delivery_id, record_json)"""
        args = (scope_id, payload["source_id"], payload["channel"], payload["event_id"],
                payload.get("delivery_id"), encoded)
    markers = ", ".join(f"${i}" if postgres else "?" for i in range(1, len(args) + 1))
    return f"{sql} VALUES ({markers})", args


def _memory_batches(
    scope_id: str, record: Mapping[str, Any] | None, notes: Sequence[Mapping[str, Any]],
    cues: Sequence[str], *, postgres: bool = False,
) -> dict[str, list[tuple[Any, ...]]]:
    """Insert in dependency order, batching identical statements for asyncpg."""
    batches: dict[str, list[tuple[Any, ...]]] = {}
    if record is not None:
        sql, args = _memory_insert(scope_id, record, postgres=postgres)
        batches[sql] = [args]
    for note in notes:
        if "interpretation_id" not in note:
            raise ValueError("memory_notes must be interpretations")
        sql, args = _memory_insert(scope_id, note, postgres=postgres)
        batches.setdefault(sql, []).append(args)
    if cues:
        if record is not None and "interpretation_id" not in record:
            source_id, revision = record["source_id"], record["revision"]
        elif record is None and notes:
            source_id, revision = notes[0]["source_id"], notes[0]["source_revision"]
        else:
            raise ValueError("memory cues require a source or linked readings")
        if any(n["source_id"] != source_id or n["source_revision"] != revision for n in notes):
            raise ValueError("indexed readings must identify the same source revision")
        markers = "$1, $2, $3, $4" if postgres else "?, ?, ?, ?"
        sql = f"INSERT INTO brain_memory_cues(scope_id, source_id, cue, revision) VALUES ({markers})"
        batches[sql] = [(scope_id, source_id, cue, revision) for cue in sorted(set(cues))]
    return batches


def _inherits_signals(state: Mapping[str, Any]) -> bool:
    # Clearing a scope removes pending signals without advancing the dialogue.
    # An in-flight reply must not restore the old observation from its snapshot.
    return "last_reply_id" in state and bool(state.get("_memory_signals", {}).get("observation"))


@contextmanager
def _write(conn: sqlite3.Connection) -> Iterator[None]:
    """Join the current ingest or own one standalone write on an autocommit connection."""
    if conn.in_transaction:
        yield
    else:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            yield


class AsyncSQLiteStateStore:
    """
    Высоконадежная асинхронная реализация StateStore поверх SQLite в режиме WAL:
    - Все операции выполняются в выделенном однопоточном пуле (Single-Writer Serialized Executor),
      поэтому главный asyncio event loop НЕ блокируется ни на микросекунду (AUD-01 fix),
      и при этом исключены гонки `sqlite3.OperationalError: database is locked`.
    - Не требует внешних C-расширений сверх стандартной библиотеки Python (совместимо и с aiosqlite-окружением).
    - Автоматически мигрирует legacy-строку `emotional_state(id=1)` из kristina_state.db при первом запуске.
    """

    def __init__(self, db_path: str | Path = "kristina_state.db") -> None:
        self.db_path = str(db_path)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="brain-sqlite-wal")
        self._conn: sqlite3.Connection | None = None
        self._closed = False
        self._access = asyncio.Lock()
        self._transaction_owner: asyncio.Task[Any] | None = None

    async def _run(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        if self._transaction_owner is asyncio.current_task():
            return await self._submit(fn)
        async with self._access:
            return await self._submit(fn)

    def _submit(self, fn: Callable[[sqlite3.Connection], T]) -> asyncio.Future[T]:
        if self._closed:
            raise RuntimeError("AsyncSQLiteStateStore is closed")
        loop = asyncio.get_running_loop()

        def _task() -> T:
            if self._conn is None:
                conn = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
                conn.row_factory = sqlite3.Row
                # busy_timeout ДО любых обращений к БД: он покрывает ожидание
                # записи для конкурентных подключений.
                conn.execute("PRAGMA busy_timeout=5000;")
                # journal_mode=WAL на свежей БД не ретраится busy-handler'ом:
                # конкурентные новые коннекты получают "database is locked".
                # Ретраим вручную (замер: 20 одновременных engine падали без этого).
                for _attempt in range(50):
                    try:
                        conn.execute("PRAGMA journal_mode=WAL;")
                        break
                    except sqlite3.OperationalError:
                        if _attempt == 49:
                            raise
                        time.sleep(0.02)
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA foreign_keys=ON;")
                self._conn = conn
            return fn(self._conn)

        return loop.run_in_executor(self._executor, _task)

    @asynccontextmanager
    async def read_snapshot(self) -> AsyncIterator[None]:
        """Pin a WAL reader without blocking commits on other connections."""
        if self._transaction_owner is asyncio.current_task():
            raise RuntimeError("Nested snapshots are not supported")
        was_readonly = False

        def begin(conn: sqlite3.Connection) -> None:
            nonlocal was_readonly
            was_readonly = bool(conn.execute("PRAGMA query_only").fetchone()[0])
            conn.execute("PRAGMA query_only=ON")
            conn.execute("BEGIN DEFERRED")
            # BEGIN alone delays snapshot acquisition until the first read.
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()

        def finish(conn: sqlite3.Connection) -> None:
            try:
                conn.rollback()
            finally:
                if not was_readonly:
                    conn.execute("PRAGMA query_only=OFF")

        async with self._access:
            self._transaction_owner = asyncio.current_task()
            try:
                await self._submit(begin)
                yield
            finally:
                # The serialized executor runs cleanup after any cancelled read.
                self._transaction_owner = None
                await asyncio.shield(self._submit(finish))

    @asynccontextmanager
    async def ingest_transaction(self, scope_id: str, affect: str) -> AsyncIterator[None]:
        """Serialize the complete unit, not just individual executor submissions."""
        if self._transaction_owner is asyncio.current_task():
            raise RuntimeError("Nested ingest is not supported")
        async with self._access:
            self._transaction_owner = asyncio.current_task()
            try:
                await self._submit(lambda conn: conn.execute("BEGIN IMMEDIATE"))
                yield
                await self._submit(lambda conn: conn.commit())
            except BaseException:
                # Enqueue before releasing _access even if BEGIN/COMMIT is still in
                # the worker. Rollback after a completed commit is a harmless no-op.
                await asyncio.shield(self._submit(lambda conn: conn.rollback()))
                raise
            finally:
                self._transaction_owner = None

    async def try_claim_appraisal(
        self, session_sha256: str, event_id: str, input_sha256: str, owner: str
    ) -> str:
        """A short-lived deduplication lease for model calls, never a receipt."""
        def _op(conn: sqlite3.Connection) -> str:
            with _write(conn):
                row = conn.execute(
                    "SELECT input_sha256 FROM emotional_message_events WHERE session_sha256=? AND event_id=?",
                    (session_sha256, event_id),
                ).fetchone()
                if row is not None:
                    if row["input_sha256"] != input_sha256:
                        raise ValueError(f"Idempotency conflict for event_id={event_id}: different input_sha256")
                    return "duplicate"
                now = time.time()
                conn.execute("DELETE FROM brain_appraisal_claims WHERE expires_at <= ?", (now,))
                cur = conn.execute(
                    "INSERT INTO brain_appraisal_claims(session_sha256, event_id, owner, expires_at) "
                    "VALUES (?, ?, ?, ?) ON CONFLICT(session_sha256, event_id) DO NOTHING",
                    (session_sha256, event_id, owner, now + 300),
                )
                return "claimed" if cur.rowcount else "busy"

        return await self._run(_op)

    async def release_appraisal(self, session_sha256: str, event_id: str, owner: str) -> None:
        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(
                "DELETE FROM brain_appraisal_claims WHERE session_sha256=? AND event_id=? AND owner=?",
                (session_sha256, event_id, owner),
            )

        await self._run(_op)

    async def initialize(self) -> None:
        def _init_schema(conn: sqlite3.Connection) -> None:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                # 1. Мультитенантная таблица быстрого состояния
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS brain_emotional_state (
                        scope_id TEXT PRIMARY KEY,
                        payload TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                # Бесшовная миграция legacy таблицы emotional_state(id=1) из kristina-revolutionary
                legacy_exists = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='emotional_state'"
                ).fetchone()
                if legacy_exists:
                    legacy_row = conn.execute("SELECT payload FROM emotional_state WHERE id = 1").fetchone()
                    if legacy_row:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO brain_emotional_state(scope_id, payload, updated_at)
                            VALUES ('default', ?, ?)
                            """,
                            (legacy_row["payload"], datetime.now(UTC).isoformat()),
                        )

                # 2. Идемпотентный журнал событий (совместим со схемой emotional_message_events)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS emotional_message_events (
                        session_sha256 TEXT NOT NULL,
                        event_id TEXT NOT NULL,
                        input_sha256 TEXT NOT NULL,
                        applied_at TEXT NOT NULL,
                        PRIMARY KEY (session_sha256, event_id)
                    )
                    """
                )

                conn.execute(
                    """CREATE TABLE IF NOT EXISTS brain_appraisal_claims (
                        session_sha256 TEXT NOT NULL, event_id TEXT NOT NULL,
                        owner TEXT NOT NULL, expires_at REAL NOT NULL,
                        PRIMARY KEY (session_sha256, event_id)
                    )"""
                )

                # 3. Эффекты экспериментов
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS experiment_effects (
                        scope_id TEXT NOT NULL DEFAULT 'default',
                        experiment_id TEXT NOT NULL,
                        outcome TEXT NOT NULL,
                        applied_at TEXT NOT NULL,
                        PRIMARY KEY (scope_id, experiment_id)
                    )
                    """
                )

                # 4. Мультитенантные 12 медленных мод организма
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS brain_organism_modes (
                        scope_id TEXT NOT NULL,
                        name TEXT NOT NULL,
                        baseline REAL NOT NULL CHECK (baseline >= 0.0 AND baseline <= 1.0),
                        amplitude REAL NOT NULL CHECK (amplitude >= 0.0 AND amplitude <= 1.0),
                        phase REAL NOT NULL,
                        half_life_hours REAL NOT NULL CHECK (half_life_hours > 0.0),
                        updated_at TEXT NOT NULL,
                        version INTEGER NOT NULL DEFAULT 1,
                        PRIMARY KEY (scope_id, name)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS organism_mode_events (
                        session_sha256 TEXT NOT NULL,
                        event_id TEXT NOT NULL,
                        payload_sha256 TEXT NOT NULL,
                        deltas_json TEXT NOT NULL,
                        applied_at TEXT NOT NULL,
                        PRIMARY KEY (session_sha256, event_id)
                    )
                    """
                )

                # 5. Персистентное состояние проактивности и антиспам-кулдаунов (AUD-05 fix)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS proactive_runtime_state (
                        scope_id TEXT PRIMARY KEY,
                        last_user_activity TEXT,
                        last_proactive_at TEXT,
                        next_opportunity_at TEXT,
                        proactive_count_24h INTEGER NOT NULL DEFAULT 0,
                        recent_intentions_json TEXT NOT NULL DEFAULT '[]',
                        updated_at TEXT NOT NULL
                    )
                    """
                )

                for ddl in _contact_ddl():
                    conn.execute(ddl)

                # 5b. Якоря физического мира и таймзоны собеседника (v0.5.0)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS brain_world_anchors (
                        scope_id TEXT PRIMARY KEY,
                        counterparty_location TEXT,
                        counterparty_timezone TEXT,
                        environment_cues_json TEXT NOT NULL DEFAULT '[]',
                        updated_at TEXT NOT NULL
                    )
                    """
                )

                # 5c. Эпизодическое состояние диалога и открытых вопросов (v0.6.0)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS brain_dialogue_states (
                        scope_id TEXT PRIMARY KEY,
                        state_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )

                # Состояние регулятора поведения (Governor — ADR-0008 шаг 2, MATHSPEC §11)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS brain_governor_states (
                        agent_id TEXT PRIMARY KEY,
                        state_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )

                # 5d. Устойчивые автономные намерения (Durable Intentions — v0.6.0)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS brain_durable_intentions (
                        intention_id TEXT PRIMARY KEY,
                        scope_id TEXT NOT NULL,
                        source_event_id TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        topic TEXT NOT NULL,
                        status TEXT NOT NULL CHECK (
                            status IN ('planning','planned','running','completed','declined','failed','cancelled')
                        ),
                        created_at TEXT NOT NULL,
                        due_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        plan_json TEXT,
                        result_json TEXT,
                        reason TEXT,
                        UNIQUE (scope_id, source_event_id)
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_brain_intentions_scope_updated ON brain_durable_intentions(scope_id, updated_at DESC)"
                )

                # 5e. Творческие черновики и заметки агента (v0.9.0)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS brain_creative_artifacts (
                        scope_id TEXT NOT NULL,
                        artifact_id TEXT NOT NULL,
                        title TEXT NOT NULL,
                        excerpt TEXT NOT NULL,
                        status_note TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (scope_id, artifact_id)
                    )
                    """
                )

                # 5f. Нейронно-синаптический граф и следы пригодности (v1.1.0)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS brain_neural_graphs (
                        scope_id TEXT PRIMARY KEY,
                        graph_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS brain_homeostasis_states (
                        scope_id TEXT PRIMARY KEY,
                        state_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS brain_characters (
                        character_id TEXT PRIMARY KEY,
                        sheet_json TEXT NOT NULL,
                        rev INTEGER NOT NULL DEFAULT 1,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS brain_scope_characters (
                        scope_id TEXT PRIMARY KEY,
                        character_id TEXT NOT NULL,
                        bound_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS brain_learning_states (
                        scope_id TEXT PRIMARY KEY,
                        state_json TEXT NOT NULL,
                        rev INTEGER NOT NULL DEFAULT 0,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS brain_expectation_states (
                        scope_id TEXT PRIMARY KEY,
                        state_json TEXT NOT NULL,
                        rev INTEGER NOT NULL CHECK (rev > 0),
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                for ddl in _MEMORY_DDL:
                    conn.execute(ddl)

                # 6. Shadow Decision Telemetry (совместима со схемой shadow_telemetry.py)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS shadow_decision_telemetry (
                        observation_id TEXT PRIMARY KEY,
                        payload_sha256 TEXT NOT NULL,
                        kind TEXT NOT NULL CHECK (kind IN ('proactive','creative')),
                        scope_sha256 TEXT NOT NULL,
                        opportunity_at TEXT NOT NULL,
                        observed_at TEXT NOT NULL,
                        baseline_action TEXT NOT NULL,
                        baseline_intention TEXT,
                        baseline_score REAL NOT NULL,
                        baseline_reason TEXT NOT NULL,
                        shadow_action TEXT NOT NULL,
                        shadow_intention TEXT,
                        shadow_score REAL NOT NULL,
                        shadow_reason TEXT NOT NULL,
                        decision_changed INTEGER NOT NULL CHECK (decision_changed IN (0,1)),
                        action_changed INTEGER NOT NULL CHECK (action_changed IN (0,1)),
                        intention_changed INTEGER NOT NULL CHECK (intention_changed IN (0,1)),
                        max_abs_score_delta REAL NOT NULL,
                        score_deltas_json TEXT NOT NULL,
                        mode_deviations_json TEXT NOT NULL,
                        shifted_modes_json TEXT NOT NULL,
                        version INTEGER NOT NULL DEFAULT 1
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_shadow_decision_observed ON shadow_decision_telemetry(observed_at)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_shadow_decision_kind_observed ON shadow_decision_telemetry(kind, observed_at)"
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

        await self._run(_init_schema)

    async def close(self) -> None:
        if self._closed:
            return

        def _close_conn(conn: sqlite3.Connection) -> None:
            conn.close()

        if self._conn is not None:
            await self._run(_close_conn)
            self._conn = None
        self._closed = True
        self._executor.shutdown(wait=True)

    async def load_fast_state(self, scope_id: str = "default") -> dict[str, Any] | None:
        def _op(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT payload FROM brain_emotional_state WHERE scope_id = ?",
                (scope_id,),
            ).fetchone()
            return json.loads(row["payload"]) if row else None

        return await self._run(_op)

    async def save_fast_state_atomic(
        self,
        scope_id: str,
        payload: Mapping[str, Any],
        *,
        event_tuple: tuple[str, str, str, str] | None = None,
    ) -> bool:
        serialized = json.dumps(dict(payload), ensure_ascii=False, sort_keys=True)
        now_iso = str(payload.get("updated_at") or datetime.now(UTC).isoformat())

        def _op(conn: sqlite3.Connection) -> bool:
            with _write(conn):
                if event_tuple is not None:
                    session_sha, event_id, input_sha, applied_at = event_tuple
                    existing = conn.execute(
                        """
                        SELECT input_sha256 FROM emotional_message_events
                        WHERE session_sha256 = ? AND event_id = ?
                        """,
                        (session_sha, event_id),
                    ).fetchone()
                    if existing is not None:
                        if existing["input_sha256"] != input_sha:
                            raise ValueError(f"Idempotency conflict for event_id={event_id}: different input_sha256")
                        return False

                    conn.execute(
                        """
                        INSERT INTO emotional_message_events(session_sha256, event_id, input_sha256, applied_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (session_sha, event_id, input_sha, applied_at),
                    )

                conn.execute(
                    """
                    INSERT INTO brain_emotional_state(scope_id, payload, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(scope_id) DO UPDATE SET
                        payload = excluded.payload,
                        updated_at = excluded.updated_at
                    """,
                    (scope_id, serialized, now_iso),
                )
                return True

        return await self._run(_op)

    async def try_reserve_event(self, event_tuple: tuple[str, str, str, str]) -> bool:
        session_sha, event_id, input_sha, applied_at = event_tuple

        def _op(conn: sqlite3.Connection) -> bool:
            with _write(conn):
                existing = conn.execute(
                    """
                    SELECT input_sha256 FROM emotional_message_events
                    WHERE session_sha256 = ? AND event_id = ?
                    """,
                    (session_sha, event_id),
                ).fetchone()
                if existing is not None:
                    if existing["input_sha256"] != input_sha:
                        raise ValueError(
                            f"Idempotency conflict for event_id={event_id}: different input_sha256"
                        )
                    return False
                conn.execute(
                    """
                    INSERT INTO emotional_message_events(session_sha256, event_id, input_sha256, applied_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (session_sha, event_id, input_sha, applied_at),
                )
                return True

        return await self._run(_op)

    async def release_event(self, session_sha256: str, event_id: str) -> bool:
        def _op(conn: sqlite3.Connection) -> bool:
            with _write(conn):
                cur = conn.execute(
                    """
                    DELETE FROM emotional_message_events
                    WHERE session_sha256 = ? AND event_id = ?
                    """,
                    (session_sha256, event_id),
                )
                deleted = cur.rowcount > 0
                return deleted

        return await self._run(_op)

    async def record_experiment_once(
        self,
        scope_id: str,
        experiment_id: str,
        outcome: str,
        applied_at: str,
    ) -> bool:
        def _op(conn: sqlite3.Connection) -> bool:
            with _write(conn):
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO experiment_effects(scope_id, experiment_id, outcome, applied_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (scope_id, experiment_id, outcome, applied_at),
                )
                return cur.rowcount == 1

        return await self._run(_op)

    async def load_modes(self, scope_id: str = "default") -> dict[str, dict[str, Any]]:
        def _op(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
            rows = conn.execute(
                """
                SELECT name, baseline, amplitude, phase, half_life_hours, updated_at, version
                FROM brain_organism_modes
                WHERE scope_id = ?
                """,
                (scope_id,),
            ).fetchall()
            return {row["name"]: dict(row) for row in rows}

        return await self._run(_op)

    async def upsert_modes_atomic(
        self,
        scope_id: str,
        modes: Sequence[Mapping[str, Any]],
        *,
        mode_event: tuple[str, str, str, str, str] | None = None,
    ) -> bool:
        def _op(conn: sqlite3.Connection) -> bool:
            with _write(conn):
                if mode_event is not None:
                    s_sha, ev_id, p_sha, deltas_json, app_at = mode_event
                    existing = conn.execute(
                        """
                        SELECT payload_sha256 FROM organism_mode_events
                        WHERE session_sha256 = ? AND event_id = ?
                        """,
                        (s_sha, ev_id),
                    ).fetchone()
                    if existing is not None:
                        if existing["payload_sha256"] != p_sha:
                            raise ValueError(f"Mode event hash mismatch for event_id={ev_id}")
                        return False
                    conn.execute(
                        """
                        INSERT INTO organism_mode_events(session_sha256, event_id, payload_sha256, deltas_json, applied_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (s_sha, ev_id, p_sha, deltas_json, app_at),
                    )

                for m in modes:
                    conn.execute(
                        """
                        INSERT INTO brain_organism_modes(
                            scope_id, name, baseline, amplitude, phase, half_life_hours, updated_at, version
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                        ON CONFLICT(scope_id, name) DO UPDATE SET
                            baseline = excluded.baseline,
                            amplitude = excluded.amplitude,
                            phase = excluded.phase,
                            half_life_hours = excluded.half_life_hours,
                            updated_at = excluded.updated_at,
                            version = brain_organism_modes.version + 1
                        """,
                        (
                            scope_id,
                            m["name"],
                            float(m["baseline"]),
                            float(m["amplitude"]),
                            float(m["phase"]),
                            float(m["half_life_hours"]),
                            str(m["updated_at"]),
                        ),
                    )
                return True

        return await self._run(_op)

    async def get_proactive_contact(
        self, scope_id: str, *, reservation_id: str | None = None,
        delivery_id: str | None = None, delivered_only: bool = False,
    ) -> ProactiveContact | None:
        sql, args = _contact_lookup(scope_id, reservation_id, delivery_id, delivered_only)

        def _op(conn: sqlite3.Connection) -> ProactiveContact | None:
            return _decode_contact(conn.execute(sql, args).fetchone(), _parse_iso_utc)

        return await self._run(_op)

    async def save_proactive_contact(self, record: ProactiveContact) -> None:
        def _op(conn: sqlite3.Connection) -> None:
            with _write(conn):
                conn.execute(
                    _CONTACT_UPSERT.format("?, ?, ?, ?, ?, ?, ?, ?"),
                    (
                        record.scope_id, record.reservation_id, record.affect_scope, record.status,
                        record.reserved_at.isoformat(), record.delivery_id,
                        record.delivered_at.isoformat() if record.delivered_at else None, record.outcome,
                    ),
                )

        await self._run(_op)

    async def get_proactive_schedule(self, scope_id: str) -> ProactiveScheduleRecord:
        def _op(conn: sqlite3.Connection) -> ProactiveScheduleRecord:
            row = conn.execute(
                """
                SELECT last_user_activity, last_proactive_at, next_opportunity_at,
                       proactive_count_24h, recent_intentions_json
                FROM proactive_runtime_state
                WHERE scope_id = ?
                """,
                (scope_id,),
            ).fetchone()
            if row is None:
                return ProactiveScheduleRecord(
                    scope_id=scope_id,
                    last_user_activity=None,
                    last_proactive_at=None,
                    next_opportunity_at=None,
                    proactive_count_24h=0,
                    recent_intentions=(),
                )
            intentions = tuple(json.loads(row["recent_intentions_json"] or "[]"))
            return ProactiveScheduleRecord(
                scope_id=scope_id,
                last_user_activity=_parse_iso_utc(row["last_user_activity"]),
                last_proactive_at=_parse_iso_utc(row["last_proactive_at"]),
                next_opportunity_at=_parse_iso_utc(row["next_opportunity_at"]),
                proactive_count_24h=int(row["proactive_count_24h"]),
                recent_intentions=intentions,
            )

        return await self._run(_op)

    async def upsert_proactive_schedule(self, record: ProactiveScheduleRecord) -> None:
        now_iso = datetime.now(UTC).isoformat()
        recent_json = json.dumps(list(record.recent_intentions[-10:]), ensure_ascii=False)

        def _op(conn: sqlite3.Connection) -> None:
            with _write(conn):
                conn.execute(
                    """
                    INSERT INTO proactive_runtime_state(
                        scope_id, last_user_activity, last_proactive_at, next_opportunity_at,
                        proactive_count_24h, recent_intentions_json, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(scope_id) DO UPDATE SET
                        last_user_activity = excluded.last_user_activity,
                        last_proactive_at = excluded.last_proactive_at,
                        next_opportunity_at = excluded.next_opportunity_at,
                        proactive_count_24h = excluded.proactive_count_24h,
                        recent_intentions_json = excluded.recent_intentions_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        record.scope_id,
                        record.last_user_activity.isoformat() if record.last_user_activity else None,
                        record.last_proactive_at.isoformat() if record.last_proactive_at else None,
                        record.next_opportunity_at.isoformat() if record.next_opportunity_at else None,
                        int(record.proactive_count_24h),
                        recent_json,
                        now_iso,
                    ),
                )

        await self._run(_op)

    async def try_claim_proactive_slot(
        self,
        scope_id: str,
        *,
        claimed_at: datetime,
        next_opportunity_at: datetime,
        cutoff_24h: datetime,
        recent_intentions: Sequence[str],
    ) -> bool:
        recent_json = json.dumps(
            [str(item) for item in list(recent_intentions)[-10:]], ensure_ascii=False
        )
        claimed_iso = claimed_at.isoformat()
        next_iso = next_opportunity_at.isoformat()
        cutoff_iso = cutoff_24h.isoformat()
        now_iso = datetime.now(UTC).isoformat()

        def _op(conn: sqlite3.Connection) -> bool:
            with _write(conn):
                row = conn.execute(
                    """
                    SELECT last_proactive_at, next_opportunity_at, proactive_count_24h
                    FROM proactive_runtime_state WHERE scope_id = ?
                    """,
                    (scope_id,),
                ).fetchone()
                if (
                    row is not None
                    and row["next_opportunity_at"]
                    and row["next_opportunity_at"] > claimed_iso
                ):
                    return False
                new_count = 1
                if (
                    row is not None
                    and row["last_proactive_at"]
                    and row["last_proactive_at"] > cutoff_iso
                ):
                    new_count = int(row["proactive_count_24h"]) + 1
                conn.execute(
                    """
                    INSERT INTO proactive_runtime_state(
                        scope_id, last_proactive_at, next_opportunity_at,
                        proactive_count_24h, recent_intentions_json, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(scope_id) DO UPDATE SET
                        last_proactive_at = excluded.last_proactive_at,
                        next_opportunity_at = excluded.next_opportunity_at,
                        proactive_count_24h = excluded.proactive_count_24h,
                        recent_intentions_json = excluded.recent_intentions_json,
                        updated_at = excluded.updated_at
                    """,
                    (scope_id, claimed_iso, next_iso, new_count, recent_json, now_iso),
                )
                return True

        return await self._run(_op)

    async def insert_shadow_telemetry_once(self, row: Mapping[str, Any]) -> bool:
        def _op(conn: sqlite3.Connection) -> bool:
            with _write(conn):
                existing = conn.execute(
                    "SELECT payload_sha256 FROM shadow_decision_telemetry WHERE observation_id = ?",
                    (row["observation_id"],),
                ).fetchone()
                if existing is not None:
                    return False

                conn.execute(
                    """
                    INSERT INTO shadow_decision_telemetry(
                        observation_id, payload_sha256, kind, scope_sha256,
                        opportunity_at, observed_at,
                        baseline_action, baseline_intention, baseline_score, baseline_reason,
                        shadow_action, shadow_intention, shadow_score, shadow_reason,
                        decision_changed, action_changed, intention_changed,
                        max_abs_score_delta, score_deltas_json,
                        mode_deviations_json, shifted_modes_json, version
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        row["observation_id"],
                        row["payload_sha256"],
                        row["kind"],
                        row["scope_sha256"],
                        row["opportunity_at"],
                        row["observed_at"],
                        row["baseline_action"],
                        row.get("baseline_intention"),
                        float(row["baseline_score"]),
                        row["baseline_reason"],
                        row["shadow_action"],
                        row.get("shadow_intention"),
                        float(row["shadow_score"]),
                        row["shadow_reason"],
                        1 if row["decision_changed"] else 0,
                        1 if row["action_changed"] else 0,
                        1 if row["intention_changed"] else 0,
                        float(row["max_abs_score_delta"]),
                        row["score_deltas_json"],
                        row["mode_deviations_json"],
                        row["shifted_modes_json"],
                    ),
                )
                return True

        return await self._run(_op)

    async def list_shadow_telemetry(
        self,
        *,
        limit: int = 100,
        kind: str | None = None,
        since_iso: str | None = None,
    ) -> list[dict[str, Any]]:
        def _op(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            clauses: list[str] = []
            params: list[Any] = []
            if kind:
                clauses.append("kind = ?")
                params.append(kind)
            if since_iso:
                clauses.append("observed_at >= ?")
                params.append(since_iso)
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(int(limit))
            rows = conn.execute(
                f"""
                SELECT * FROM shadow_decision_telemetry
                {where_sql}
                ORDER BY observed_at DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
            return [dict(r) for r in rows]

        return await self._run(_op)

    async def get_world_anchor(self, scope_id: str) -> WorldStateAnchor:
        def _op(conn: sqlite3.Connection) -> WorldStateAnchor:
            row = conn.execute(
                """
                SELECT counterparty_location, counterparty_timezone, environment_cues_json, updated_at
                FROM brain_world_anchors
                WHERE scope_id = ?
                """,
                (scope_id,),
            ).fetchone()
            if row is None:
                return WorldStateAnchor(scope_id=scope_id)
            cues = tuple(json.loads(row["environment_cues_json"] or "[]"))
            return WorldStateAnchor(
                scope_id=scope_id,
                counterparty_location=row["counterparty_location"],
                counterparty_timezone=row["counterparty_timezone"],
                environment_cues=cues,
                updated_at=_parse_iso_utc(row["updated_at"]),
            )

        return await self._run(_op)

    async def upsert_world_anchor(self, anchor: WorldStateAnchor) -> None:
        now_iso = (anchor.updated_at or datetime.now(UTC)).isoformat()
        cues_json = json.dumps(list(anchor.environment_cues[-5:]), ensure_ascii=False)

        def _op(conn: sqlite3.Connection) -> None:
            with _write(conn):
                conn.execute(
                    """
                    INSERT INTO brain_world_anchors(
                        scope_id, counterparty_location, counterparty_timezone, environment_cues_json, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(scope_id) DO UPDATE SET
                        counterparty_location = excluded.counterparty_location,
                        counterparty_timezone = excluded.counterparty_timezone,
                        environment_cues_json = excluded.environment_cues_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        anchor.scope_id,
                        anchor.counterparty_location,
                        anchor.counterparty_timezone,
                        cues_json,
                        now_iso,
                    ),
                )

        await self._run(_op)

    @staticmethod
    def _decode_intention_row(row: sqlite3.Row) -> DurableIntention:
        created = _parse_iso_utc(row["created_at"]) or datetime.now(UTC)
        due = _parse_iso_utc(row["due_at"]) or created
        updated = _parse_iso_utc(row["updated_at"]) or created
        return DurableIntention(
            intention_id=str(row["intention_id"]),
            scope_id=str(row["scope_id"]),
            source_event_id=str(row["source_event_id"]),
            kind=str(row["kind"]),
            topic=str(row["topic"]),
            status=str(row["status"]),
            created_at=created,
            due_at=due,
            updated_at=updated,
            plan=json.loads(row["plan_json"]) if row["plan_json"] else None,
            result=json.loads(row["result_json"]) if row["result_json"] else None,
            reason=row["reason"],
        )

    async def get_dialogue_state(self, scope_id: str) -> dict[str, Any] | None:
        def _op(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT state_json FROM brain_dialogue_states WHERE scope_id = ?",
                (scope_id,),
            ).fetchone()
            return json.loads(row["state_json"]) if row else None

        return await self._run(_op)

    @staticmethod
    def _dialogue_data(conn: sqlite3.Connection, scope_id: str) -> dict[str, Any]:
        row = conn.execute(
            "SELECT state_json FROM brain_dialogue_states WHERE scope_id = ?", (scope_id,)
        ).fetchone()
        return dict(json.loads(row["state_json"])) if row else {}

    async def save_dialogue_state(self, scope_id: str, state: Mapping[str, Any]) -> None:
        await self._write_dialogue_state(scope_id, state, expected_revision=None)

    async def commit_dialogue_state(
        self, scope_id: str, state: Mapping[str, Any], *, expected_revision: int
    ) -> bool:
        return await self._write_dialogue_state(
            scope_id, {**state, "revision": expected_revision + 1}, expected_revision=expected_revision
        )

    async def _write_dialogue_state(
        self, scope_id: str, state: Mapping[str, Any], *, expected_revision: int | None
    ) -> bool:
        payload = json.dumps(dict(state), ensure_ascii=False, allow_nan=False)
        now_iso = datetime.now(UTC).isoformat()

        def _op(conn: sqlite3.Connection) -> bool:
            with _write(conn):
                if expected_revision is not None:
                    current = self._dialogue_data(conn, scope_id)
                    if int(current.get("revision", 0)) != expected_revision:
                        return False
                    if _inherits_signals(state) and "_memory_signals" not in current:
                        return False
                conn.execute(
                    """
                    INSERT INTO brain_dialogue_states(scope_id, state_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(scope_id) DO UPDATE SET
                        state_json = excluded.state_json,
                        updated_at = excluded.updated_at
                    """,
                    (scope_id, payload, now_iso),
                )
                return True

        return await self._run(_op)

    async def get_governor_state(self, agent_id: str) -> dict[str, Any] | None:
        def _op(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT state_json FROM brain_governor_states WHERE agent_id = ?",
                (agent_id,),
            ).fetchone()
            return json.loads(row["state_json"]) if row else None

        return await self._run(_op)

    async def save_governor_state(self, agent_id: str, state: Mapping[str, Any]) -> None:
        payload = json.dumps(dict(state), ensure_ascii=False, allow_nan=False)
        now_iso = datetime.now(UTC).isoformat()

        def _op(conn: sqlite3.Connection) -> None:
            with _write(conn):
                conn.execute(
                    """
                    INSERT INTO brain_governor_states(agent_id, state_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(agent_id) DO UPDATE SET
                        state_json = excluded.state_json,
                        updated_at = excluded.updated_at
                    """,
                    (agent_id, payload, now_iso),
                )

        await self._run(_op)

    async def expire_overdue_intentions(self, scope_id: str, now_iso: str) -> int:
        def _op(conn: sqlite3.Connection) -> int:
            with _write(conn):
                cur = conn.execute(
                    """
                    UPDATE brain_durable_intentions
                    SET status = 'failed', reason = status || '_timeout', updated_at = ?
                    WHERE scope_id = ? AND status IN ('planning', 'planned', 'running') AND due_at <= ?
                    """,
                    (now_iso, scope_id, now_iso),
                )
                return cur.rowcount

        return await self._run(_op)

    async def create_intention_if_free(self, intention: DurableIntention) -> bool:
        plan_str = json.dumps(intention.plan, ensure_ascii=False) if intention.plan is not None else None

        def _op(conn: sqlite3.Connection) -> bool:
            with _write(conn):
                active = conn.execute(
                    """
                    SELECT 1 FROM brain_durable_intentions
                    WHERE scope_id = ? AND status IN ('planning', 'planned', 'running')
                    LIMIT 1
                    """,
                    (intention.scope_id,),
                ).fetchone()
                if active is not None:
                    return False

                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO brain_durable_intentions(
                        intention_id, scope_id, source_event_id, kind, topic, status,
                        created_at, due_at, updated_at, plan_json, result_json, reason
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
                    """,
                    (
                        intention.intention_id,
                        intention.scope_id,
                        intention.source_event_id,
                        intention.kind,
                        intention.topic,
                        intention.status,
                        intention.created_at.isoformat(),
                        intention.due_at.isoformat(),
                        intention.updated_at.isoformat(),
                        plan_str,
                    ),
                )
                return cur.rowcount == 1

        return await self._run(_op)

    async def planned_intention(self, scope_id: str) -> DurableIntention | None:
        def _op(conn: sqlite3.Connection) -> DurableIntention | None:
            row = conn.execute(_PLANNED_INTENTION_SQL.format("?"), (scope_id,)).fetchone()
            return self._decode_intention_row(row) if row else None

        return await self._run(_op)

    async def claim_planned_intention(self, scope_id: str, now_iso: str, run_due_iso: str) -> DurableIntention | None:
        def _op(conn: sqlite3.Connection) -> DurableIntention | None:
            with _write(conn):
                running = conn.execute(
                    "SELECT 1 FROM brain_durable_intentions WHERE scope_id = ? AND status = 'running' LIMIT 1",
                    (scope_id,),
                ).fetchone()
                if running is not None:
                    return None

                cand = conn.execute(_PLANNED_INTENTION_SQL.format("?"), (scope_id,)).fetchone()
                if cand is None:
                    return None

                conn.execute(
                    """
                    UPDATE brain_durable_intentions
                    SET status = 'running', due_at = ?, updated_at = ?
                    WHERE intention_id = ?
                    """,
                    (run_due_iso, now_iso, cand["intention_id"]),
                )
                updated_row = conn.execute(
                    "SELECT * FROM brain_durable_intentions WHERE intention_id = ?",
                    (cand["intention_id"],),
                ).fetchone()
                return self._decode_intention_row(updated_row) if updated_row else None

        return await self._run(_op)

    async def finish_intention(
        self,
        intention_id: str,
        *,
        status: str,
        result: Mapping[str, Any] | None,
        reason: str | None,
        updated_at_iso: str,
        scope_id: str | None = None,
        only_active: bool = False,
    ) -> bool:
        res_str = json.dumps(dict(result), ensure_ascii=False) if result is not None else None

        def _op(conn: sqlite3.Connection) -> bool:
            with _write(conn):
                sql = (
                    "UPDATE brain_durable_intentions "
                    "SET status = ?, result_json = ?, reason = ?, updated_at = ? "
                    "WHERE intention_id = ?"
                )
                params: list[Any] = [status, res_str, reason, updated_at_iso, intention_id]
                # API callers may only finish an active intention of their own scope.
                if scope_id is not None:
                    sql += " AND scope_id = ?"
                    params.append(scope_id)
                if only_active:
                    sql += " AND status IN ('planning', 'planned', 'running')"
                cur = conn.execute(sql, params)
                return cur.rowcount == 1

        return await self._run(_op)

    async def list_intentions(self, scope_id: str, *, limit: int = 10) -> list[DurableIntention]:
        def _op(conn: sqlite3.Connection) -> list[DurableIntention]:
            rows = conn.execute(
                """
                SELECT * FROM brain_durable_intentions
                WHERE scope_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (scope_id, int(limit)),
            ).fetchall()
            return [self._decode_intention_row(r) for r in rows]

        return await self._run(_op)

    async def upsert_artifact(self, artifact: CreativeArtifact) -> None:
        ts = artifact.updated_at.astimezone(UTC).isoformat()

        def _op(conn: sqlite3.Connection) -> None:
            with _write(conn):
                conn.execute(
                    """
                    INSERT INTO brain_creative_artifacts(
                        scope_id, artifact_id, title, excerpt, status_note, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(scope_id, artifact_id) DO UPDATE SET
                        title = excluded.title,
                        excerpt = excluded.excerpt,
                        status_note = excluded.status_note,
                        updated_at = excluded.updated_at
                    """,
                    (
                        artifact.scope_id,
                        artifact.artifact_id,
                        artifact.title[:160],
                        artifact.excerpt[:2000],
                        artifact.status_note[:160],
                        ts,
                    ),
                )

        await self._run(_op)

    async def list_artifacts(self, scope_id: str, *, limit: int = 5) -> list[CreativeArtifact]:
        def _op(conn: sqlite3.Connection) -> list[CreativeArtifact]:
            rows = conn.execute(
                """
                SELECT scope_id, artifact_id, title, excerpt, status_note, updated_at
                FROM brain_creative_artifacts
                WHERE scope_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (scope_id, int(limit)),
            ).fetchall()
            return [
                CreativeArtifact(
                    artifact_id=str(r["artifact_id"]),
                    scope_id=str(r["scope_id"]),
                    title=str(r["title"]),
                    excerpt=str(r["excerpt"]),
                    status_note=str(r["status_note"]),
                    updated_at=_parse_iso_utc(r["updated_at"]) or datetime.now(UTC),
                )
                for r in rows
            ]

        return await self._run(_op)

    async def load_neural_graph(self, scope_id: str) -> dict[str, Any] | None:
        def _op(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT graph_json FROM brain_neural_graphs WHERE scope_id = ?",
                (scope_id,),
            ).fetchone()
            return json.loads(row["graph_json"]) if row else None

        return await self._run(_op)

    async def commit_neural_graph(
        self, scope_id: str, graph: Mapping[str, Any], *, expected_rev: int
    ) -> bool:
        """Атомарный CAS-коммит графа: пишет, только если текущий rev == expected_rev.

        Rev хранится внутри graph_json и инкремируется при каждой записи. Поля
        pulse_seq / last_packets, отсутствующие в graph, берутся из предыдущей
        версии ВНУТРИ той же транзакции — окна read-modify-write больше нет,
        включая межпроцессный доступ (BEGIN IMMEDIATE сериализует писателей).
        expected_rev < 0 — безусловная запись (rev просто инкрементируется).
        Возвращает True, если запись прошла.
        """

        def _op(conn: sqlite3.Connection) -> bool:
            with _write(conn):
                row = conn.execute(
                    "SELECT graph_json FROM brain_neural_graphs WHERE scope_id = ?",
                    (scope_id,),
                ).fetchone()
                prev = json.loads(row["graph_json"]) if row else {}
                cur_rev = int(prev.get("rev", 0))
                if expected_rev >= 0 and cur_rev != expected_rev:
                    return False
                payload = dict(graph)
                if "pulse_seq" not in payload:
                    payload["pulse_seq"] = int(prev.get("pulse_seq", 0))
                if "last_packets" not in payload:
                    payload["last_packets"] = list(prev.get("last_packets") or [])
                payload["rev"] = cur_rev + 1
                now_iso = str(payload.get("updated_at") or datetime.now(UTC).isoformat())
                conn.execute(
                    """
                    INSERT INTO brain_neural_graphs(scope_id, graph_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(scope_id) DO UPDATE SET
                        graph_json = excluded.graph_json,
                        updated_at = excluded.updated_at
                    """,
                    (scope_id, json.dumps(payload, ensure_ascii=False), now_iso),
                )
                return True

        return await self._run(_op)

    async def save_neural_graph(self, scope_id: str, graph: Mapping[str, Any]) -> None:
        # Безусловная запись (rev инкрементируется атомарно; pulse_seq/last_packets
        # сохраняются из предыдущей версии, если не переданы явно).
        await self.commit_neural_graph(scope_id, graph, expected_rev=-1)

    async def get_character(self, character_id: str) -> dict[str, Any] | None:
        """Лист характера + "rev" (None, если персонажа нет)."""

        def _op(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT sheet_json, rev FROM brain_characters WHERE character_id = ?", (character_id,)
            ).fetchone()
            if row is None:
                return None
            data = json.loads(row["sheet_json"])
            return {"sheet": dict(data) if isinstance(data, Mapping) else {}, "rev": int(row["rev"])}

        return await self._run(_op)

    async def put_character(self, character_id: str, sheet: Mapping[str, Any]) -> int:
        """Создаёт или заменяет лист; возвращает новую ревизию."""
        serialized = json.dumps(dict(sheet), ensure_ascii=False, sort_keys=True)
        now_iso = datetime.now(UTC).isoformat()

        def _op(conn: sqlite3.Connection) -> int:
            conn.execute(
                """
                INSERT INTO brain_characters (character_id, sheet_json, rev, updated_at) VALUES (?, ?, 1, ?)
                ON CONFLICT(character_id) DO UPDATE SET
                    sheet_json = excluded.sheet_json, rev = brain_characters.rev + 1, updated_at = excluded.updated_at
                """,
                (character_id, serialized, now_iso),
            )
            row = conn.execute("SELECT rev FROM brain_characters WHERE character_id = ?", (character_id,)).fetchone()
            return int(row["rev"])

        return await self._run(_op)

    async def delete_character(self, character_id: str) -> bool:
        def _op(conn: sqlite3.Connection) -> bool:
            cur = conn.execute("DELETE FROM brain_characters WHERE character_id = ?", (character_id,))
            return cur.rowcount > 0

        return await self._run(_op)

    async def get_scope_character(self, scope_id: str) -> str | None:
        def _op(conn: sqlite3.Connection) -> str | None:
            row = conn.execute(
                "SELECT character_id FROM brain_scope_characters WHERE scope_id = ?", (scope_id,)
            ).fetchone()
            return str(row["character_id"]) if row else None

        return await self._run(_op)

    async def bind_scope_character(self, scope_id: str, character_id: str) -> None:
        now_iso = datetime.now(UTC).isoformat()

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO brain_scope_characters (scope_id, character_id, bound_at) VALUES (?, ?, ?)
                ON CONFLICT(scope_id) DO UPDATE SET character_id = excluded.character_id, bound_at = excluded.bound_at
                """,
                (scope_id, character_id, now_iso),
            )

        await self._run(_op)

    async def get_learning_state(self, scope_id: str) -> dict[str, Any] | None:
        """Состояние петли самообучения + "rev" для CAS (None, если записей нет)."""

        def _op(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT state_json, rev FROM brain_learning_states WHERE scope_id = ?",
                (scope_id,),
            ).fetchone()
            if row is None:
                return None
            data = json.loads(row["state_json"])
            out = dict(data) if isinstance(data, Mapping) else {}
            out["rev"] = int(row["rev"])
            return out

        return await self._run(_op)

    async def commit_learning_state(
        self, scope_id: str, state: Mapping[str, Any], *, expected_rev: int
    ) -> bool:
        """CAS-запись: проходит, только если текущий rev == expected_rev (0 — записи нет)."""
        payload = {k: v for k, v in dict(state).items() if k != "rev"}
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        now_iso = datetime.now(UTC).isoformat()

        def _op(conn: sqlite3.Connection) -> bool:
            with _write(conn):
                row = conn.execute(
                    "SELECT rev FROM brain_learning_states WHERE scope_id = ?", (scope_id,)
                ).fetchone()
                cur_rev = int(row["rev"]) if row is not None else 0
                if cur_rev != int(expected_rev):
                    return False
                conn.execute(
                    """
                    INSERT INTO brain_learning_states (scope_id, state_json, rev, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(scope_id) DO UPDATE SET
                        state_json = excluded.state_json,
                        rev = excluded.rev,
                        updated_at = excluded.updated_at
                    """,
                    (scope_id, serialized, cur_rev + 1, now_iso),
                )
                return True

        return await self._run(_op)

    async def get_scene_timezone(self, scope_id: str) -> str | None:
        """Read the current scene's clock without decoding the episode archive in Python."""
        def _op(conn: sqlite3.Connection) -> str | None:
            row = conn.execute(
                """
                SELECT json_extract(state_json, '$.scene.agent_timezone')
                FROM brain_expectation_states
                WHERE scope_id = ? AND json_type(state_json, '$.scene.agent_timezone') = 'text'
                """,
                (scope_id,),
            ).fetchone()
            return str(row[0]) if row else None

        try:
            return await self._run(_op)
        except sqlite3.OperationalError as exc:
            # SQLite may be built without JSON support. Don't mask storage or data errors.
            if str(exc) not in ("no such function: json_extract", "no such function: json_type"):
                raise
            scene = (await self.get_expectation_state(scope_id) or {}).get("scene")
            value = scene.get("agent_timezone") if isinstance(scene, dict) else None
            return value if isinstance(value, str) else None

    async def get_expectation_state(self, scope_id: str) -> dict[str, Any] | None:
        def _op(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT state_json, rev FROM brain_expectation_states WHERE scope_id = ?", (scope_id,)
            ).fetchone()
            if row is None:
                return None
            return {**json.loads(row["state_json"]), "rev": int(row["rev"])}

        return await self._run(_op)

    async def get_memory_entry(self, scope_id: str, source_id: str) -> dict[str, Any] | None:
        def _op(conn: sqlite3.Connection) -> dict[str, Any] | None:
            rows = conn.execute(_MEMORY_ENTRY_SQL.format("?", "?"), (scope_id, source_id)).fetchall()
            return _decode_memory_entry(rows)

        return await self._run(_op)

    async def find_memory_entries(
        self, scope_id: str, cues: Sequence[str], *, limit: int, source_ids: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        if not (source_ids or cues) or limit < 1:
            return []
        query = _memory_search(scope_id, cues, limit, source_ids)

        def _op(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            return _decode_memory_search(conn.execute(*query).fetchall())

        return await self._run(_op)

    async def find_observer_page(
        self, scope_id: str, cue: str, observer_id: str, *, after: tuple[int, str] | None = None, limit: int = 64,
    ) -> list[dict[str, Any]]:
        if limit < 1:
            return []
        args = (scope_id, cue, observer_id, after, limit)

        def _op(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            try:
                rows = conn.execute(*_observer_page(*args)).fetchall()
            except sqlite3.OperationalError as exc:
                if str(exc) != "no such function: json_extract":
                    raise
                # SQLite builds without JSON support still filter before paging.
                conn.create_function("brain_observer", 1, lambda raw: json.loads(raw).get("observer_id"))
                rows = conn.execute(*_observer_page(*args, native_json=False)).fetchall()
            return _decode_memory_search(rows)

        return await self._run(_op)

    async def commit_expectation_state(
        self,
        scope_id: str,
        state: Mapping[str, Any],
        *,
        expected_rev: int,
        expected_dialogue_revision: int | None = None,
        memory_write: Mapping[str, Any] | None = None,
        memory_notes: Sequence[Mapping[str, Any]] = (),
        memory_cues: Sequence[str] = (),
        clear_sources: bool = False,
    ) -> bool:
        if clear_sources and (memory_write is not None or memory_notes or memory_cues):
            raise ValueError("cannot append memory during a reset")
        payload = {k: v for k, v in state.items() if k != "rev"}
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
        batches = _memory_batches(scope_id, memory_write, memory_notes, memory_cues)

        def _op(conn: sqlite3.Connection) -> bool:
            with _write(conn):
                dialogue = self._dialogue_data(conn, scope_id) if expected_dialogue_revision is not None or clear_sources else {}
                if expected_dialogue_revision is not None and int(dialogue.get("revision", 0)) != expected_dialogue_revision:
                    return False
                if not _commit(conn):
                    return False
                if clear_sources:
                    conn.execute("DELETE FROM brain_memory_sources WHERE scope_id = ?", (scope_id,))
                    if "_memory_signals" in dialogue:
                        del dialogue["_memory_signals"]
                        conn.execute(
                            "UPDATE brain_dialogue_states SET state_json = ? WHERE scope_id = ?",
                            (json.dumps(dialogue, ensure_ascii=False, allow_nan=False), scope_id),
                        )
                elif batches:
                    try:
                        for sql, batch in batches.items():
                            conn.executemany(sql, batch)
                    except sqlite3.IntegrityError:
                        from .expectations import ExpectationConflict

                        raise ExpectationConflict("memory record conflicts with the source history") from None
                return True

        def _commit(conn: sqlite3.Connection) -> bool:
            now_iso = datetime.now(UTC).isoformat()
            if expected_rev == 0:
                cursor = conn.execute(
                    """
                    INSERT INTO brain_expectation_states (scope_id, state_json, rev, updated_at)
                    VALUES (?, ?, 1, ?) ON CONFLICT(scope_id) DO NOTHING
                    """,
                    (scope_id, serialized, now_iso),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE brain_expectation_states
                    SET state_json = ?, rev = rev + 1, updated_at = ?
                    WHERE scope_id = ? AND rev = ?
                    """,
                    (serialized, now_iso, scope_id, expected_rev),
                )
            return cursor.rowcount == 1

        return await self._run(_op)

    async def get_homeostasis_state(self, scope_id: str) -> dict[str, Any] | None:
        def _op(conn: sqlite3.Connection) -> dict[str, Any] | None:
            cur = conn.execute(
                "SELECT state_json FROM brain_homeostasis_states WHERE scope_id = ?",
                (scope_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            raw = row[0]
            data = json.loads(raw) if isinstance(raw, str) else raw
            return dict(data) if isinstance(data, Mapping) else None

        return await self._run(_op)

    async def save_homeostasis_state(
        self, scope_id: str, state: Mapping[str, Any]
    ) -> None:
        payload = json.dumps(dict(state), ensure_ascii=False, sort_keys=True)
        now_iso = datetime.now(UTC).isoformat()

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO brain_homeostasis_states (scope_id, state_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(scope_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (scope_id, payload, now_iso),
            )

        await self._run(_op)
