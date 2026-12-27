"""
Облачная мультитенантная реализация StateStore поверх пула PostgreSQL (asyncpg — v0.7.0).
- Использует нативный JSONB, транзакционную идемпотентность и FOR UPDATE SKIP LOCKED
  при захвате фоновых намерений несколькими воркерами Control Plane.
- Не требует установленного asyncpg при работе в локальном SQLite-режиме (ленивый импорт).
"""

from __future__ import annotations

import asyncio
import importlib
import json
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .artifacts import CreativeArtifact
from .erasure import SCOPE_TABLES, ScopeErasure
from .intentions import DurableIntention
from .state_store import (
    _CONTACT_UPSERT,
    _MEMORY_DDL,
    _MEMORY_ENTRY_SQL,
    AsyncSQLiteStateStore,
    ProactiveContact,
    ProactiveScheduleRecord,
    StateStore,
    _contact_ddl,
    _contact_lookup,
    _decode_contact,
    _decode_memory_entry,
    _decode_memory_search,
    _inherits_signals,
    _memory_batches,
    _memory_search,
)
from .world import WorldStateAnchor


def _dt_utc(val: Any) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.replace(tzinfo=UTC) if val.tzinfo is None else val.astimezone(UTC)
    dt = datetime.fromisoformat(str(val))
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _loads_if_str(val: Any, default: Any) -> Any:
    if val is None:
        return default
    if isinstance(val, (dict, list)):
        return val
    return json.loads(str(val))


POSTGRES_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS brain_emotional_state (
        scope_id TEXT PRIMARY KEY,
        payload JSONB NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS emotional_message_events (
        session_sha256 TEXT NOT NULL,
        event_id TEXT NOT NULL,
        input_sha256 TEXT NOT NULL,
        applied_at TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (session_sha256, event_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_appraisal_claims (
        session_sha256 TEXT NOT NULL,
        event_id TEXT NOT NULL,
        owner TEXT NOT NULL,
        expires_at TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (session_sha256, event_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_pg_appraisal_expiry ON brain_appraisal_claims(expires_at)",
    """
    CREATE TABLE IF NOT EXISTS experiment_effects (
        scope_id TEXT NOT NULL DEFAULT 'default',
        experiment_id TEXT NOT NULL,
        outcome TEXT NOT NULL,
        applied_at TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (scope_id, experiment_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_organism_modes (
        scope_id TEXT NOT NULL,
        name TEXT NOT NULL,
        baseline DOUBLE PRECISION NOT NULL CHECK (baseline >= 0.0 AND baseline <= 1.0),
        amplitude DOUBLE PRECISION NOT NULL CHECK (amplitude >= 0.0 AND amplitude <= 1.0),
        phase DOUBLE PRECISION NOT NULL,
        half_life_hours DOUBLE PRECISION NOT NULL CHECK (half_life_hours > 0.0),
        updated_at TIMESTAMPTZ NOT NULL,
        version INTEGER NOT NULL DEFAULT 1,
        PRIMARY KEY (scope_id, name)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS organism_mode_events (
        session_sha256 TEXT NOT NULL,
        event_id TEXT NOT NULL,
        payload_sha256 TEXT NOT NULL,
        deltas_json JSONB NOT NULL,
        applied_at TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (session_sha256, event_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS proactive_runtime_state (
        scope_id TEXT PRIMARY KEY,
        last_user_activity TIMESTAMPTZ,
        last_proactive_at TIMESTAMPTZ,
        next_opportunity_at TIMESTAMPTZ,
        proactive_count_24h INTEGER NOT NULL DEFAULT 0,
        recent_intentions_json JSONB NOT NULL DEFAULT '[]'::jsonb,
        updated_at TIMESTAMPTZ NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_world_anchors (
        scope_id TEXT PRIMARY KEY,
        counterparty_location TEXT,
        counterparty_timezone TEXT,
        environment_cues_json JSONB NOT NULL DEFAULT '[]'::jsonb,
        updated_at TIMESTAMPTZ NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_dialogue_states (
        scope_id TEXT PRIMARY KEY,
        state_json JSONB NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_governor_states (
        agent_id TEXT PRIMARY KEY,
        state_json JSONB NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL
    )
    """,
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
        created_at TIMESTAMPTZ NOT NULL,
        due_at TIMESTAMPTZ NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL,
        plan_json JSONB,
        result_json JSONB,
        reason TEXT,
        UNIQUE (scope_id, source_event_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_pg_brain_intentions_scope_updated ON brain_durable_intentions(scope_id, updated_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS shadow_decision_telemetry (
        observation_id TEXT PRIMARY KEY,
        payload_sha256 TEXT NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ('proactive','creative')),
        scope_sha256 TEXT NOT NULL,
        opportunity_at TIMESTAMPTZ NOT NULL,
        observed_at TIMESTAMPTZ NOT NULL,
        baseline_action TEXT NOT NULL,
        baseline_intention TEXT,
        baseline_score DOUBLE PRECISION NOT NULL,
        baseline_reason TEXT NOT NULL,
        shadow_action TEXT NOT NULL,
        shadow_intention TEXT,
        shadow_score DOUBLE PRECISION NOT NULL,
        shadow_reason TEXT NOT NULL,
        decision_changed INTEGER NOT NULL CHECK (decision_changed IN (0,1)),
        action_changed INTEGER NOT NULL CHECK (action_changed IN (0,1)),
        intention_changed INTEGER NOT NULL CHECK (intention_changed IN (0,1)),
        max_abs_score_delta DOUBLE PRECISION NOT NULL,
        score_deltas_json JSONB NOT NULL,
        mode_deviations_json JSONB NOT NULL,
        shifted_modes_json JSONB NOT NULL,
        version INTEGER NOT NULL DEFAULT 1
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_creative_artifacts (
        scope_id TEXT NOT NULL,
        artifact_id TEXT NOT NULL,
        title TEXT NOT NULL,
        excerpt TEXT NOT NULL,
        status_note TEXT NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (scope_id, artifact_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_homeostasis_states (
        scope_id TEXT PRIMARY KEY,
        state_json JSONB NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    CREATE TABLE IF NOT EXISTS brain_neural_graphs (
        scope_id TEXT PRIMARY KEY,
        graph_json JSONB NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_characters (
        character_id TEXT PRIMARY KEY,
        sheet_json JSONB NOT NULL,
        rev BIGINT NOT NULL DEFAULT 1,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_scope_characters (
        scope_id TEXT PRIMARY KEY,
        character_id TEXT NOT NULL,
        bound_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_learning_states (
        scope_id TEXT PRIMARY KEY,
        state_json JSONB NOT NULL,
        rev BIGINT NOT NULL DEFAULT 0,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS brain_expectation_states (
        scope_id TEXT PRIMARY KEY,
        state_json JSONB NOT NULL,
        rev BIGINT NOT NULL CHECK (rev > 0),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    *_contact_ddl(postgres=True),
    *_MEMORY_DDL,
    "CREATE INDEX IF NOT EXISTS idx_pg_shadow_observed ON shadow_decision_telemetry(observed_at DESC)",
)


class AsyncPostgresStateStore:
    """Асинхронное облачное хранилище состояния поверх пула соединений asyncpg."""

    def __init__(
        self,
        dsn: str,
        *,
        min_pool_size: int = 2,
        max_pool_size: int = 20,
        pool: Any | None = None,
    ) -> None:
        self.dsn = dsn
        self.min_pool_size = int(min_pool_size)
        self.max_pool_size = int(max_pool_size)
        self._pool: Any | None = pool
        self._owns_pool = pool is None
        self._transactions: dict[asyncio.Task[Any], tuple[Any, bool]] = {}  # connection, read-only

    def __repr__(self) -> str:
        return f"AsyncPostgresStateStore(dsn='***REDACTED***', max_pool_size={self.max_pool_size})"

    async def _ensure_pool(self) -> Any:
        if self._pool is None:
            try:
                # лениво через importlib: без статического импорта mypy-strict
                # не требует ни ignore, ни стабов asyncpg (extra `postgres`)
                asyncpg = importlib.import_module("asyncpg")
            except ImportError as exc:
                raise RuntimeError(
                    "asyncpg is required for PostgreSQL mode: pip install 'kristina-brain-core[postgres]'"
                ) from exc
            self._pool = await asyncpg.create_pool(
                dsn=self.dsn,
                min_size=self.min_pool_size,
                max_size=self.max_pool_size,
            )
        return self._pool

    @asynccontextmanager
    async def _connection(self) -> AsyncIterator[Any]:
        # Only the task owning the transaction can use its asyncpg connection.
        # Child tasks, even with a copied context, must acquire their own.
        owner = asyncio.current_task()
        if owner is not None and owner in self._transactions:
            yield self._transactions[owner][0]
            return
        pool = await self._ensure_pool()
        async with pool.acquire() as conn:
            yield conn

    @asynccontextmanager
    async def read_snapshot(self) -> AsyncIterator[None]:
        """Use one MVCC snapshot for all reads, without taking writer locks."""
        owner = asyncio.current_task()
        if owner is None or owner in self._transactions:
            raise RuntimeError("A snapshot requires an independent asyncio task")
        async with self._connection() as conn, conn.transaction(isolation="repeatable_read", readonly=True):
            await conn.fetchval("SELECT 1")  # Acquire the snapshot at entry.
            self._transactions[owner] = (conn, True)
            try:
                yield
            finally:
                del self._transactions[owner]

    @asynccontextmanager
    async def ingest_transaction(self, scope_id: str, affect: str) -> AsyncIterator[None]:
        """Commit an event and its effects together, across relationship and shared affect."""
        owner = asyncio.current_task()
        if owner is None:
            raise RuntimeError("Ingest requires an asyncio task")
        if owner in self._transactions and self._transactions[owner][1]:
            raise RuntimeError("Cannot ingest inside a read snapshot")
        async with self._connection() as conn, conn.transaction():
            # First writes may have no rows to lock. Order both keys consistently
            # across workers, including the case of two chats with one shared soul.
            for scope in sorted({scope_id, affect}):
                await conn.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended('brain_ingest:' || $1::text, 0))", scope
                )
            # asyncpg turns nested transaction() calls into savepoints. Keep the
            # parent binding live until its outermost transaction exits.
            if owner in self._transactions:
                yield
                return
            self._transactions[owner] = (conn, False)
            try:
                yield
            finally:
                del self._transactions[owner]

    async def initialize(self) -> None:
        async with self._connection() as conn, conn.transaction():
            for ddl in POSTGRES_DDL_STATEMENTS:
                await conn.execute(ddl)

    async def close(self) -> None:
        if self._pool is not None and self._owns_pool:
            await self._pool.close()
            self._pool = None

    async def load_fast_state(self, scope_id: str = "default") -> dict[str, Any] | None:
        async with self._connection() as conn:
            row = await conn.fetchrow(
                "SELECT payload FROM brain_emotional_state WHERE scope_id = $1",
                scope_id,
            )
            if row is None:
                return None
            res: dict[str, Any] = _loads_if_str(row["payload"], {})
            return res

    async def save_fast_state_atomic(
        self,
        scope_id: str,
        payload: Mapping[str, Any],
        *,
        event_tuple: tuple[str, str, str, str] | None = None,
    ) -> bool:
        serialized = json.dumps(dict(payload), ensure_ascii=False, sort_keys=True)
        updated_dt = _dt_utc(payload.get("updated_at")) or datetime.now(UTC)

        async with self._connection() as conn, conn.transaction():
            if event_tuple is not None:
                session_sha, event_id, input_sha, applied_iso = event_tuple
                existing = await conn.fetchrow(
                    """
                    SELECT input_sha256 FROM emotional_message_events
                    WHERE session_sha256 = $1 AND event_id = $2
                    """,
                    session_sha,
                    event_id,
                )
                if existing is not None:
                    if existing["input_sha256"] != input_sha:
                        raise ValueError(f"Idempotency conflict for event_id={event_id}")
                    return False
                await conn.execute(
                    """
                    INSERT INTO emotional_message_events(session_sha256, event_id, input_sha256, applied_at)
                    VALUES ($1, $2, $3, $4)
                    """,
                    session_sha,
                    event_id,
                    input_sha,
                    _dt_utc(applied_iso) or updated_dt,
                )

            await conn.execute(
                """
                INSERT INTO brain_emotional_state(scope_id, payload, updated_at)
                VALUES ($1, $2::jsonb, $3)
                ON CONFLICT (scope_id) DO UPDATE SET
                    payload = EXCLUDED.payload,
                    updated_at = EXCLUDED.updated_at
                """,
                scope_id,
                serialized,
                updated_dt,
            )
            return True

    async def try_claim_appraisal(self, session_sha256: str, event_id: str, input_sha256: str, owner: str) -> str:
        """Short-lived lease for the external call. Only the event journal proves completion."""
        async with self._connection() as conn, conn.transaction():
            await conn.execute("DELETE FROM brain_appraisal_claims WHERE expires_at <= statement_timestamp()")
            claimed = await conn.fetchval(
                """
                INSERT INTO brain_appraisal_claims(session_sha256, event_id, owner, expires_at)
                SELECT $1::text, $2::text, $3::text, statement_timestamp() + INTERVAL '300 seconds'
                WHERE NOT EXISTS (
                    SELECT 1 FROM emotional_message_events WHERE session_sha256 = $1 AND event_id = $2
                )
                ON CONFLICT (session_sha256, event_id) DO NOTHING
                RETURNING TRUE
                """,
                session_sha256, event_id, owner,
            )
            # A previous worker may have committed and released its lease while
            # the INSERT waited. Read a fresh READ COMMITTED snapshot before calling the model.
            committed = await conn.fetchval(
                "SELECT input_sha256 FROM emotional_message_events WHERE session_sha256 = $1 AND event_id = $2",
                session_sha256, event_id,
            )
            if committed is None:
                return "claimed" if claimed else "busy"
            if committed != input_sha256:
                raise ValueError(f"Idempotency conflict for event_id={event_id}")
            if claimed:
                await conn.execute(
                    "DELETE FROM brain_appraisal_claims WHERE session_sha256 = $1 AND event_id = $2 AND owner = $3",
                    session_sha256, event_id, owner,
                )
            return "duplicate"

    async def release_appraisal(self, session_sha256: str, event_id: str, owner: str) -> None:
        async with self._connection() as conn:
            await conn.execute(
                "DELETE FROM brain_appraisal_claims WHERE session_sha256 = $1 AND event_id = $2 AND owner = $3",
                session_sha256, event_id, owner,
            )

    async def try_reserve_event(self, event_tuple: tuple[str, str, str, str]) -> bool:
        session_sha, event_id, input_sha, applied_iso = event_tuple
        async with self._connection() as conn, conn.transaction():
            row = await conn.fetchrow(
                """
                INSERT INTO emotional_message_events(session_sha256, event_id, input_sha256, applied_at)
                VALUES ($1, $2, $3, $4)
                ON CONFLICT (session_sha256, event_id) DO NOTHING
                RETURNING event_id
                """,
                session_sha,
                event_id,
                input_sha,
                _dt_utc(applied_iso) or datetime.now(UTC),
            )
            if row is not None:
                return True
            # отдельный statement: READ COMMITTED даёт свежий снапшот, иначе
            # конкурирующий INSERT, разблокированный нашим ON CONFLICT, остаётся
            # невидимым (ложный ValueError «different input_sha256» — замер B.5)
            existing = await conn.fetchrow(
                "SELECT input_sha256 FROM emotional_message_events"
                " WHERE session_sha256 = $1 AND event_id = $2",
                session_sha,
                event_id,
            )
            if existing is not None and existing["input_sha256"] != input_sha:
                raise ValueError(f"Idempotency conflict for event_id={event_id}")
            return False

    async def release_event(self, session_sha256: str, event_id: str) -> bool:
        async with self._connection() as conn, conn.transaction():
            tag: str = await conn.execute(
                "DELETE FROM emotional_message_events"
                " WHERE session_sha256 = $1 AND event_id = $2",
                session_sha256,
                event_id,
            )
            return tag.endswith(" 1")

    async def record_experiment_once(self, scope_id: str, experiment_id: str, outcome: str, applied_at: str) -> bool:
        async with self._connection() as conn, conn.transaction():
            status_tag: str = await conn.execute(
                """
                INSERT INTO experiment_effects(scope_id, experiment_id, outcome, applied_at)
                VALUES ($1, $2, $3, $4)
                ON CONFLICT (scope_id, experiment_id) DO NOTHING
                """,
                scope_id,
                experiment_id,
                outcome,
                _dt_utc(applied_at) or datetime.now(UTC),
            )
            return status_tag.endswith(" 1")

    async def load_modes(self, scope_id: str = "default") -> dict[str, dict[str, Any]]:
        async with self._connection() as conn:
            rows = await conn.fetch(
                """
                SELECT name, baseline, amplitude, phase, half_life_hours, updated_at, version
                FROM brain_organism_modes
                WHERE scope_id = $1
                """,
                scope_id,
            )
            out: dict[str, dict[str, Any]] = {}
            for r in rows:
                d = dict(r)
                dt = _dt_utc(d["updated_at"])
                d["updated_at"] = dt.isoformat() if dt else datetime.now(UTC).isoformat()
                out[str(d["name"])] = d
            return out

    async def upsert_modes_atomic(
        self,
        scope_id: str,
        modes: Sequence[Mapping[str, Any]],
        *,
        mode_event: tuple[str, str, str, str, str] | None = None,
    ) -> bool:
        async with self._connection() as conn, conn.transaction():
            if mode_event is not None:
                s_sha, ev_id, p_sha, deltas_json, app_at = mode_event
                existing = await conn.fetchrow(
                    """
                    SELECT payload_sha256 FROM organism_mode_events
                    WHERE session_sha256 = $1 AND event_id = $2
                    """,
                    s_sha,
                    ev_id,
                )
                if existing is not None:
                    if existing["payload_sha256"] != p_sha:
                        raise ValueError(f"Mode event hash mismatch for event_id={ev_id}")
                    return False
                await conn.execute(
                    """
                    INSERT INTO organism_mode_events(session_sha256, event_id, payload_sha256, deltas_json, applied_at)
                    VALUES ($1, $2, $3, $4::jsonb, $5)
                    """,
                    s_sha,
                    ev_id,
                    p_sha,
                    deltas_json,
                    _dt_utc(app_at) or datetime.now(UTC),
                )

            for m in modes:
                await conn.execute(
                    """
                    INSERT INTO brain_organism_modes(
                        scope_id, name, baseline, amplitude, phase, half_life_hours, updated_at, version
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7, 1)
                    ON CONFLICT (scope_id, name) DO UPDATE SET
                        baseline = EXCLUDED.baseline,
                        amplitude = EXCLUDED.amplitude,
                        phase = EXCLUDED.phase,
                        half_life_hours = EXCLUDED.half_life_hours,
                        updated_at = EXCLUDED.updated_at,
                        version = brain_organism_modes.version + 1
                    """,
                    scope_id,
                    str(m["name"]),
                    float(m["baseline"]),
                    float(m["amplitude"]),
                    float(m["phase"]),
                    float(m["half_life_hours"]),
                    _dt_utc(m["updated_at"]) or datetime.now(UTC),
                )
            return True

    async def get_proactive_contact(
        self, scope_id: str, *, reservation_id: str | None = None,
        delivery_id: str | None = None, delivered_only: bool = False,
    ) -> ProactiveContact | None:
        sql, args = _contact_lookup(scope_id, reservation_id, delivery_id, delivered_only, postgres=True)
        async with self._connection() as conn:
            return _decode_contact(await conn.fetchrow(sql, *args), _dt_utc)

    async def save_proactive_contact(self, record: ProactiveContact) -> None:
        async with self._connection() as conn:
            await conn.execute(
                _CONTACT_UPSERT.format("$1, $2, $3, $4, $5, $6, $7, $8"),
                record.scope_id, record.reservation_id, record.affect_scope, record.status,
                record.reserved_at, record.delivery_id, record.delivered_at, record.outcome,
            )

    async def get_proactive_schedule(self, scope_id: str) -> ProactiveScheduleRecord:
        async with self._connection() as conn:
            row = await conn.fetchrow(
                """
                SELECT last_user_activity, last_proactive_at, next_opportunity_at,
                       proactive_count_24h, recent_intentions_json
                FROM proactive_runtime_state
                WHERE scope_id = $1
                """,
                scope_id,
            )
            if row is None:
                return ProactiveScheduleRecord(
                    scope_id=scope_id,
                    last_user_activity=None,
                    last_proactive_at=None,
                    next_opportunity_at=None,
                )
            intents = tuple(_loads_if_str(row["recent_intentions_json"], []))
            return ProactiveScheduleRecord(
                scope_id=scope_id,
                last_user_activity=_dt_utc(row["last_user_activity"]),
                last_proactive_at=_dt_utc(row["last_proactive_at"]),
                next_opportunity_at=_dt_utc(row["next_opportunity_at"]),
                proactive_count_24h=int(row["proactive_count_24h"]),
                recent_intentions=intents,
            )

    async def upsert_proactive_schedule(self, record: ProactiveScheduleRecord) -> None:
        recent_json = json.dumps(list(record.recent_intentions[-10:]), ensure_ascii=False)
        async with self._connection() as conn, conn.transaction():
            await conn.execute(
                """
                INSERT INTO proactive_runtime_state(
                    scope_id, last_user_activity, last_proactive_at, next_opportunity_at,
                    proactive_count_24h, recent_intentions_json, updated_at
                )
                VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7)
                ON CONFLICT (scope_id) DO UPDATE SET
                    last_user_activity = EXCLUDED.last_user_activity,
                    last_proactive_at = EXCLUDED.last_proactive_at,
                    next_opportunity_at = EXCLUDED.next_opportunity_at,
                    proactive_count_24h = EXCLUDED.proactive_count_24h,
                    recent_intentions_json = EXCLUDED.recent_intentions_json,
                    updated_at = EXCLUDED.updated_at
                """,
                record.scope_id,
                record.last_user_activity,
                record.last_proactive_at,
                record.next_opportunity_at,
                int(record.proactive_count_24h),
                recent_json,
                datetime.now(UTC),
            )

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
        async with self._connection() as conn, conn.transaction():
            # условный upsert: WHERE-гейт даёт ровно одного победителя,
            # CASE атомарно инкрементирует счётчик с 24-часовым сбросом
            row = await conn.fetchrow(
                """
                INSERT INTO proactive_runtime_state(
                    scope_id, last_proactive_at, next_opportunity_at,
                    proactive_count_24h, recent_intentions_json, updated_at
                )
                VALUES ($1, $2, $3, 1, $4::jsonb, $5)
                ON CONFLICT (scope_id) DO UPDATE SET
                    last_proactive_at = EXCLUDED.last_proactive_at,
                    next_opportunity_at = EXCLUDED.next_opportunity_at,
                    proactive_count_24h = CASE
                        WHEN proactive_runtime_state.last_proactive_at IS NULL
                             OR proactive_runtime_state.last_proactive_at <= $6
                        THEN 1
                        ELSE proactive_runtime_state.proactive_count_24h + 1
                    END,
                    recent_intentions_json = EXCLUDED.recent_intentions_json,
                    updated_at = EXCLUDED.updated_at
                WHERE proactive_runtime_state.next_opportunity_at IS NULL
                      OR proactive_runtime_state.next_opportunity_at <= $2
                RETURNING scope_id
                """,
                scope_id,
                claimed_at,
                next_opportunity_at,
                recent_json,
                datetime.now(UTC),
                cutoff_24h,
            )
            return row is not None

    async def get_world_anchor(self, scope_id: str) -> WorldStateAnchor:
        async with self._connection() as conn:
            row = await conn.fetchrow(
                """
                SELECT counterparty_location, counterparty_timezone, environment_cues_json, updated_at
                FROM brain_world_anchors
                WHERE scope_id = $1
                """,
                scope_id,
            )
            if row is None:
                return WorldStateAnchor(scope_id=scope_id)
            cues = tuple(_loads_if_str(row["environment_cues_json"], []))
            return WorldStateAnchor(
                scope_id=scope_id,
                counterparty_location=row["counterparty_location"],
                counterparty_timezone=row["counterparty_timezone"],
                environment_cues=cues,
                updated_at=_dt_utc(row["updated_at"]),
            )

    async def upsert_world_anchor(self, anchor: WorldStateAnchor) -> None:
        cues_json = json.dumps(list(anchor.environment_cues[-5:]), ensure_ascii=False)
        async with self._connection() as conn, conn.transaction():
            await conn.execute(
                """
                INSERT INTO brain_world_anchors(
                    scope_id, counterparty_location, counterparty_timezone, environment_cues_json, updated_at
                )
                VALUES ($1, $2, $3, $4::jsonb, $5)
                ON CONFLICT (scope_id) DO UPDATE SET
                    counterparty_location = EXCLUDED.counterparty_location,
                    counterparty_timezone = EXCLUDED.counterparty_timezone,
                    environment_cues_json = EXCLUDED.environment_cues_json,
                    updated_at = EXCLUDED.updated_at
                """,
                anchor.scope_id,
                anchor.counterparty_location,
                anchor.counterparty_timezone,
                cues_json,
                anchor.updated_at or datetime.now(UTC),
            )

    async def get_dialogue_state(self, scope_id: str) -> dict[str, Any] | None:
        async with self._connection() as conn:
            row = await conn.fetchrow(
                "SELECT state_json FROM brain_dialogue_states WHERE scope_id = $1",
                scope_id,
            )
            if row is None:
                return None
            res: dict[str, Any] = _loads_if_str(row["state_json"], {})
            return res

    @staticmethod
    async def _check_dialogue_revision(
        conn: Any, scope_id: str, expected_revision: int | None, *, require_signals: bool = False,
    ) -> bool:
        # FOR UPDATE не блокирует отсутствующую строку. Сериализуем возможное
        # создание диалога и проверку нулевой ревизии для этой пары.
        if expected_revision is None or expected_revision == 0:
            await conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended('brain_dialogue:' || $1::text, 0))", scope_id
            )
        revision = await conn.fetchval(
            """
            SELECT (state_json->>'revision')::bigint FROM brain_dialogue_states
            WHERE scope_id = $1 AND (NOT $2::boolean OR state_json ? '_memory_signals') FOR UPDATE
            """,
            scope_id, require_signals,
        )
        if require_signals and revision is None:
            return False
        return expected_revision is None or int(revision or 0) == expected_revision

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
        async with self._connection() as conn, conn.transaction():
            if not await self._check_dialogue_revision(
                conn, scope_id, expected_revision, require_signals=expected_revision is not None and _inherits_signals(state),
            ):
                return False
            await conn.execute(
                """
                INSERT INTO brain_dialogue_states(scope_id, state_json, updated_at)
                VALUES ($1, $2::jsonb, $3)
                ON CONFLICT (scope_id) DO UPDATE SET
                    state_json = EXCLUDED.state_json,
                    updated_at = EXCLUDED.updated_at
                """,
                scope_id,
                payload,
                datetime.now(UTC),
            )
            return True

    async def get_governor_state(self, agent_id: str) -> dict[str, Any] | None:
        async with self._connection() as conn:
            row = await conn.fetchrow(
                "SELECT state_json FROM brain_governor_states WHERE agent_id = $1",
                agent_id,
            )
            if row is None:
                return None
            res: dict[str, Any] = _loads_if_str(row["state_json"], {})
            return res

    async def save_governor_state(self, agent_id: str, state: Mapping[str, Any]) -> None:
        payload = json.dumps(dict(state), ensure_ascii=False, allow_nan=False)
        async with self._connection() as conn, conn.transaction():
            await conn.execute(
                """
                INSERT INTO brain_governor_states(agent_id, state_json, updated_at)
                VALUES ($1, $2::jsonb, $3)
                ON CONFLICT (agent_id) DO UPDATE SET
                    state_json = EXCLUDED.state_json,
                    updated_at = EXCLUDED.updated_at
                """,
                agent_id,
                payload,
                datetime.now(UTC),
            )

    @staticmethod
    def _decode_pg_intention(row: Any) -> DurableIntention:
        created = _dt_utc(row["created_at"]) or datetime.now(UTC)
        return DurableIntention(
            intention_id=str(row["intention_id"]),
            scope_id=str(row["scope_id"]),
            source_event_id=str(row["source_event_id"]),
            kind=str(row["kind"]),
            topic=str(row["topic"]),
            status=str(row["status"]),
            created_at=created,
            due_at=_dt_utc(row["due_at"]) or created,
            updated_at=_dt_utc(row["updated_at"]) or created,
            plan=_loads_if_str(row["plan_json"], None),
            result=_loads_if_str(row["result_json"], None),
            reason=row["reason"],
        )

    async def expire_overdue_intentions(self, scope_id: str, now_iso: str) -> int:
        now_dt = _dt_utc(now_iso) or datetime.now(UTC)
        async with self._connection() as conn, conn.transaction():
            tag: str = await conn.execute(
                """
                UPDATE brain_durable_intentions
                SET status = 'failed', reason = status || '_timeout', updated_at = $1
                WHERE scope_id = $2 AND status IN ('planning', 'planned', 'running') AND due_at <= $1
                """,
                now_dt,
                scope_id,
            )
            parts = tag.split()
            return int(parts[-1]) if parts and parts[-1].isdigit() else 0

    async def create_intention_if_free(self, intention: DurableIntention) -> bool:
        plan_str = json.dumps(intention.plan, ensure_ascii=False) if intention.plan is not None else None
        async with self._connection() as conn, conn.transaction():
            active = await conn.fetchrow(
                """
                SELECT 1 FROM brain_durable_intentions
                WHERE scope_id = $1 AND status IN ('planning', 'planned', 'running')
                LIMIT 1
                """,
                intention.scope_id,
            )
            if active is not None:
                return False
            tag: str = await conn.execute(
                """
                INSERT INTO brain_durable_intentions(
                    intention_id, scope_id, source_event_id, kind, topic, status,
                    created_at, due_at, updated_at, plan_json, result_json, reason
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::jsonb, NULL, NULL)
                ON CONFLICT (scope_id, source_event_id) DO NOTHING
                """,
                intention.intention_id,
                intention.scope_id,
                intention.source_event_id,
                intention.kind,
                intention.topic,
                intention.status,
                intention.created_at,
                intention.due_at,
                intention.updated_at,
                plan_str,
            )
            return tag.endswith(" 1")

    async def claim_planned_intention(self, scope_id: str, now_iso: str, run_due_iso: str) -> DurableIntention | None:
        now_dt = _dt_utc(now_iso) or datetime.now(UTC)
        due_dt = _dt_utc(run_due_iso) or now_dt
        async with self._connection() as conn, conn.transaction():
            running = await conn.fetchrow(
                "SELECT 1 FROM brain_durable_intentions WHERE scope_id = $1 AND status = 'running' LIMIT 1",
                scope_id,
            )
            if running is not None:
                return None

            cand = await conn.fetchrow(
                """
                SELECT intention_id FROM brain_durable_intentions
                WHERE scope_id = $1 AND status = 'planned'
                ORDER BY created_at ASC
                LIMIT 1
                FOR UPDATE SKIP LOCKED
                """,
                scope_id,
            )
            if cand is None:
                return None

            row = await conn.fetchrow(
                """
                UPDATE brain_durable_intentions
                SET status = 'running', due_at = $1, updated_at = $2
                WHERE intention_id = $3
                RETURNING *
                """,
                due_dt,
                now_dt,
                cand["intention_id"],
            )
            return self._decode_pg_intention(row) if row else None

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
        async with self._connection() as conn, conn.transaction():
            # API callers may only finish an active intention of their own scope.
            tag: str = await conn.execute(
                """
                UPDATE brain_durable_intentions
                SET status = $1, result_json = $2::jsonb, reason = $3, updated_at = $4
                WHERE intention_id = $5
                  AND ($6::text IS NULL OR scope_id = $6)
                  AND (NOT $7 OR status IN ('planning', 'planned', 'running'))
                """,
                status,
                res_str,
                reason,
                _dt_utc(updated_at_iso) or datetime.now(UTC),
                intention_id,
                scope_id,
                only_active,
            )
            return tag.endswith(" 1")

    async def list_intentions(self, scope_id: str, *, limit: int = 10) -> list[DurableIntention]:
        async with self._connection() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM brain_durable_intentions
                WHERE scope_id = $1
                ORDER BY updated_at DESC
                LIMIT $2
                """,
                scope_id,
                int(limit),
            )
            return [self._decode_pg_intention(r) for r in rows]

    async def insert_shadow_telemetry_once(self, row: Mapping[str, Any]) -> bool:
        async with self._connection() as conn, conn.transaction():
            tag: str = await conn.execute(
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
                VALUES (
                    $1, $2, $3, $4, $5, $6,
                    $7, $8, $9, $10,
                    $11, $12, $13, $14,
                    $15, $16, $17, $18,
                    $19::jsonb, $20::jsonb, $21::jsonb, 1
                )
                ON CONFLICT (observation_id) DO NOTHING
                """,
                row["observation_id"],
                row["payload_sha256"],
                row["kind"],
                row["scope_sha256"],
                _dt_utc(row["opportunity_at"]) or datetime.now(UTC),
                _dt_utc(row["observed_at"]) or datetime.now(UTC),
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
                str(row["score_deltas_json"]),
                str(row["mode_deviations_json"]),
                str(row["shifted_modes_json"]),
            )
            return tag.endswith(" 1")

    async def list_shadow_telemetry(
        self,
        *,
        limit: int = 100,
        kind: str | None = None,
        since_iso: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if kind:
            params.append(kind)
            clauses.append(f"kind = ${len(params)}")
        if since_iso:
            params.append(_dt_utc(since_iso) or datetime.now(UTC))
            clauses.append(f"observed_at >= ${len(params)}")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        async with self._connection() as conn:
            rows = await conn.fetch(
                f"""
                SELECT * FROM shadow_decision_telemetry
                {where_sql}
                ORDER BY observed_at DESC
                LIMIT ${len(params)}
                """,
                *params,
            )
            return [dict(r) for r in rows]

    async def upsert_artifact(self, artifact: CreativeArtifact) -> None:
        async with self._connection() as conn, conn.transaction():
            await conn.execute(
                """
                INSERT INTO brain_creative_artifacts(
                    scope_id, artifact_id, title, excerpt, status_note, updated_at
                )
                VALUES ($1, $2, $3, $4, $5, $6)
                ON CONFLICT (scope_id, artifact_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    excerpt = EXCLUDED.excerpt,
                    status_note = EXCLUDED.status_note,
                    updated_at = EXCLUDED.updated_at
                """,
                artifact.scope_id,
                artifact.artifact_id,
                artifact.title[:160],
                artifact.excerpt[:2000],
                artifact.status_note[:160],
                artifact.updated_at,
            )

    async def list_artifacts(self, scope_id: str, *, limit: int = 5) -> list[CreativeArtifact]:
        async with self._connection() as conn:
            rows = await conn.fetch(
                """
                SELECT scope_id, artifact_id, title, excerpt, status_note, updated_at
                FROM brain_creative_artifacts
                WHERE scope_id = $1
                ORDER BY updated_at DESC
                LIMIT $2
                """,
                scope_id,
                int(limit),
            )
            return [
                CreativeArtifact(
                    artifact_id=str(r["artifact_id"]),
                    scope_id=str(r["scope_id"]),
                    title=str(r["title"]),
                    excerpt=str(r["excerpt"]),
                    status_note=str(r["status_note"]),
                    updated_at=_dt_utc(r["updated_at"]) or datetime.now(UTC),
                )
                for r in rows
            ]

    async def load_neural_graph(self, scope_id: str) -> dict[str, Any] | None:
        async with self._connection() as conn:
            row = await conn.fetchrow(
                "SELECT graph_json FROM brain_neural_graphs WHERE scope_id = $1",
                scope_id,
            )
            if row is None:
                return None
            res: dict[str, Any] = _loads_if_str(row["graph_json"], {})
            return res

    async def commit_neural_graph(
        self, scope_id: str, graph: Mapping[str, Any], *, expected_rev: int
    ) -> bool:
        """Атомарный CAS-коммит графа (см. AsyncSQLiteStateStore.commit_neural_graph)."""
        async with self._connection() as conn, conn.transaction():
            row = await conn.fetchrow(
                "SELECT graph_json FROM brain_neural_graphs WHERE scope_id = $1",
                scope_id,
            )
            prev: dict[str, Any] = _loads_if_str(row["graph_json"], {}) if row else {}
            cur_rev = int(prev.get("rev", 0))
            if expected_rev >= 0 and cur_rev != expected_rev:
                return False
            payload = dict(graph)
            if "pulse_seq" not in payload:
                payload["pulse_seq"] = int(prev.get("pulse_seq", 0))
            if "last_packets" not in payload:
                payload["last_packets"] = list(prev.get("last_packets") or [])
            payload["rev"] = cur_rev + 1
            serialized = json.dumps(payload, ensure_ascii=False)
            await conn.execute(
                """
                INSERT INTO brain_neural_graphs(scope_id, graph_json, updated_at)
                VALUES ($1, $2::jsonb, $3)
                ON CONFLICT (scope_id) DO UPDATE SET
                    graph_json = EXCLUDED.graph_json,
                    updated_at = EXCLUDED.updated_at
                """,
                scope_id,
                serialized,
                _dt_utc(payload.get("updated_at")) or datetime.now(UTC),
            )
            return True

    async def save_neural_graph(self, scope_id: str, graph: Mapping[str, Any]) -> None:
        await self.commit_neural_graph(scope_id, graph, expected_rev=-1)


    async def get_character(self, character_id: str) -> dict[str, Any] | None:
        async with self._connection() as conn:
            row = await conn.fetchrow(
                "SELECT sheet_json, rev FROM brain_characters WHERE character_id = $1", character_id
            )
            if row is None:
                return None
            data = _loads_if_str(row["sheet_json"], {})
            return {"sheet": dict(data) if isinstance(data, Mapping) else {}, "rev": int(row["rev"])}

    async def put_character(self, character_id: str, sheet: Mapping[str, Any]) -> int:
        serialized = json.dumps(dict(sheet), ensure_ascii=False, sort_keys=True)
        async with self._connection() as conn:
            rev = await conn.fetchval(
                """
                INSERT INTO brain_characters (character_id, sheet_json, rev, updated_at)
                VALUES ($1, $2::jsonb, 1, NOW())
                ON CONFLICT (character_id) DO UPDATE SET
                    sheet_json = EXCLUDED.sheet_json, rev = brain_characters.rev + 1, updated_at = NOW()
                RETURNING rev
                """,
                character_id,
                serialized,
            )
            return int(rev)

    async def delete_character(self, character_id: str) -> bool:
        async with self._connection() as conn:
            status = await conn.execute("DELETE FROM brain_characters WHERE character_id = $1", character_id)
            return str(status).endswith(" 1")

    async def get_scope_character(self, scope_id: str) -> str | None:
        async with self._connection() as conn:
            value = await conn.fetchval(
                "SELECT character_id FROM brain_scope_characters WHERE scope_id = $1", scope_id
            )
            return str(value) if value is not None else None

    async def bind_scope_character(self, scope_id: str, character_id: str) -> None:
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO brain_scope_characters (scope_id, character_id, bound_at) VALUES ($1, $2, NOW())
                ON CONFLICT (scope_id) DO UPDATE SET character_id = EXCLUDED.character_id, bound_at = NOW()
                """,
                scope_id,
                character_id,
            )

    async def get_learning_state(self, scope_id: str) -> dict[str, Any] | None:
        async with self._connection() as conn:
            row = await conn.fetchrow(
                "SELECT state_json, rev FROM brain_learning_states WHERE scope_id = $1",
                scope_id,
            )
            if row is None:
                return None
            data = _loads_if_str(row["state_json"], {})
            out = dict(data) if isinstance(data, Mapping) else {}
            out["rev"] = int(row["rev"])
            return out

    async def commit_learning_state(
        self, scope_id: str, state: Mapping[str, Any], *, expected_rev: int
    ) -> bool:
        """CAS-запись под блокировкой строки (SELECT ... FOR UPDATE)."""
        payload = {k: v for k, v in dict(state).items() if k != "rev"}
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        async with self._connection() as conn, conn.transaction():
            await conn.execute(
                """
                INSERT INTO brain_learning_states (scope_id, state_json, rev, updated_at)
                VALUES ($1, '{}'::jsonb, 0, NOW())
                ON CONFLICT (scope_id) DO NOTHING
                """,
                scope_id,
            )
            cur_rev = await conn.fetchval(
                "SELECT rev FROM brain_learning_states WHERE scope_id = $1 FOR UPDATE",
                scope_id,
            )
            if int(cur_rev or 0) != int(expected_rev):
                return False
            await conn.execute(
                """
                UPDATE brain_learning_states
                SET state_json = $2::jsonb, rev = rev + 1, updated_at = NOW()
                WHERE scope_id = $1
                """,
                scope_id,
                serialized,
            )
            return True

    async def get_scene_timezone(self, scope_id: str) -> str | None:
        """Fetch only a string zone from the current scene, leaving archived episodes on the server."""
        async with self._connection() as conn:
            value = await conn.fetchval(
                """
                SELECT state_json #>> '{scene,agent_timezone}'
                FROM brain_expectation_states
                WHERE scope_id = $1 AND jsonb_typeof(state_json #> '{scene,agent_timezone}') = 'string'
                """,
                scope_id,
            )
            return str(value) if value is not None else None

    async def get_expectation_state(self, scope_id: str) -> dict[str, Any] | None:
        async with self._connection() as conn:
            row = await conn.fetchrow(
                "SELECT state_json, rev FROM brain_expectation_states WHERE scope_id = $1", scope_id
            )
            if row is None:
                return None
            return {**_loads_if_str(row["state_json"], {}), "rev": int(row["rev"])}

    async def get_memory_entry(self, scope_id: str, source_id: str) -> dict[str, Any] | None:
        async with self._connection() as conn:
            rows = await conn.fetch(_MEMORY_ENTRY_SQL.format("$1", "$2"), scope_id, source_id)
        return _decode_memory_entry(rows)

    async def find_memory_entries(
        self, scope_id: str, cues: Sequence[str], *, limit: int, source_ids: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        if not (source_ids or cues) or limit < 1:
            return []
        sql, args = _memory_search(scope_id, cues, limit, source_ids, postgres=True)
        async with self._connection() as conn:
            rows = await conn.fetch(sql, *args)
        return _decode_memory_search(rows)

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
        memory_review: Mapping[str, Any] | None = None,
        clear_sources: bool = False,
    ) -> bool:
        if clear_sources and (memory_write is not None or memory_notes or memory_cues or memory_review is not None):
            raise ValueError("cannot append memory during a reset")
        payload = {k: v for k, v in state.items() if k != "rev"}
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
        batches = _memory_batches(scope_id, memory_write, memory_notes, memory_cues, review=memory_review, postgres=True)
        async with self._connection() as conn, conn.transaction():
            if (expected_dialogue_revision is not None or clear_sources) and not await self._check_dialogue_revision(
                conn, scope_id, expected_dialogue_revision
            ):
                return False
            if expected_rev == 0:
                revision = await conn.fetchval(
                    """
                    INSERT INTO brain_expectation_states (scope_id, state_json, rev)
                    VALUES ($1, $2::jsonb, 1) ON CONFLICT (scope_id) DO NOTHING
                    RETURNING rev
                    """,
                    scope_id,
                    serialized,
                )
            else:
                revision = await conn.fetchval(
                    """
                    UPDATE brain_expectation_states SET state_json = $2::jsonb, rev = rev + 1, updated_at = NOW()
                    WHERE scope_id = $1 AND rev = $3
                    RETURNING rev
                    """,
                    scope_id,
                    serialized,
                    expected_rev,
                )
            if revision is None:
                return False
            if clear_sources:
                await conn.execute("DELETE FROM brain_memory_sources WHERE scope_id = $1", scope_id)
                await conn.execute(
                    """
                    UPDATE brain_dialogue_states SET state_json = state_json - '_memory_signals'
                    WHERE scope_id = $1 AND state_json ? '_memory_signals'
                    """,
                    scope_id,
                )
            elif batches:
                try:
                    for sql, batch in batches.items():
                        await conn.executemany(sql, batch)
                except Exception as exc:
                    # Keep asyncpg optional and avoid echoing duplicate keys in an API error.
                    if getattr(exc, "sqlstate", None) not in ("23505", "23503", "23514", "23502"):
                        raise
                    from .expectations import ExpectationConflict

                    raise ExpectationConflict("memory record conflicts with the source history") from None
            return True

    async def erase_scope(
        self, scope_id: str, *, affect_scopes: Iterable[str] = (), shared: bool = False,
    ) -> ScopeErasure:
        """Delete every row of exactly this scope, except state that serves other people."""
        # The ingest lock orders us against messages handled by other workers.
        async with self.ingest_transaction(scope_id, scope_id), self._connection() as conn:
            rows = await conn.fetch(
                "SELECT DISTINCT affect_scope FROM brain_proactive_contacts WHERE scope_id = $1", scope_id
            )
            affects = set(affect_scopes) | {str(row["affect_scope"]) for row in rows}
            keep = shared or await conn.fetchval(
                "SELECT 1 FROM brain_proactive_contacts WHERE affect_scope = $1 AND scope_id <> $1 LIMIT 1", scope_id
            ) is not None
            deleted = {}
            for t in SCOPE_TABLES:
                if not (keep and t.shared):
                    tag: str = await conn.execute(f"DELETE FROM {t.name} WHERE {t.column} = $1", t.key(scope_id))
                    deleted[t.name] = int(tag.rsplit(" ", 1)[-1])
            retained: dict[str, dict[str, int]] = {}
            for affect in sorted((affects - {scope_id}) | ({scope_id} if keep else set())):
                retained[affect] = {}
                for t in SCOPE_TABLES:
                    if t.shared:
                        count = await conn.fetchval(
                            f"SELECT COUNT(*) FROM {t.name} WHERE {t.column} = $1", t.key(affect)
                        )
                        if count:
                            retained[affect][t.name] = int(count)
            return ScopeErasure(deleted, retained)

    async def get_homeostasis_state(self, scope_id: str) -> dict[str, Any] | None:
        async with self._connection() as conn:
            row = await conn.fetchrow(
                "SELECT state_json FROM brain_homeostasis_states WHERE scope_id = $1",
                scope_id,
            )
            if row is None:
                return None
            raw_val = row["state_json"] if isinstance(row, Mapping) else row[0]
            data = _loads_if_str(raw_val, {})
            return dict(data) if isinstance(data, Mapping) else None

    async def save_homeostasis_state(
        self, scope_id: str, state: Mapping[str, Any]
    ) -> None:
        payload = json.dumps(dict(state), ensure_ascii=False, sort_keys=True)
        now_utc = datetime.now(UTC)
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO brain_homeostasis_states (scope_id, state_json, updated_at)
                VALUES ($1, $2::jsonb, $3)
                ON CONFLICT (scope_id) DO UPDATE SET
                    state_json = EXCLUDED.state_json,
                    updated_at = EXCLUDED.updated_at
                """,
                scope_id,
                payload,
                now_utc,
            )

def create_state_store(dsn_or_path: str | Path = "kristina_state.db") -> StateStore:
    """Универсальная фабрика: postgresql:// -> AsyncPostgresStateStore, иначе AsyncSQLiteStateStore."""
    raw = str(dsn_or_path).strip()
    if raw.startswith(("postgresql://", "postgres://")):
        return AsyncPostgresStateStore(raw)
    return AsyncSQLiteStateStore(raw)
