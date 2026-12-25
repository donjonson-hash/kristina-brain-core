"""A dedicated SQLite world. One atomic transaction per external event, including mock telemetry."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..state_store import AsyncSQLiteStateStore


def _preflight(path: Path) -> None:
    # Check identity before AsyncSQLiteStateStore has an opportunity to switch a file to WAL.
    if not path.exists():
        return
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute("SELECT version,scope FROM autonomous_world").fetchall()
            if len(rows) == 1 and rows[0][0] == 1 and str(rows[0][1]).startswith("lab:mock:"):
                return
    except sqlite3.DatabaseError as exc:
        raise ValueError("Use a dedicated Autonomous database") from exc
    raise ValueError("Unrecognized mock world")


class Journal(AsyncSQLiteStateStore):
    _turn_owner: asyncio.Task[Any] | None = None
    scope: str

    async def initialize(self) -> None:
        await asyncio.to_thread(_preflight, Path(self.db_path))

        def identify(db: sqlite3.Connection) -> str:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if tables and "autonomous_world" not in tables:
                raise ValueError("Use a dedicated Autonomous database")
            db.execute("CREATE TABLE IF NOT EXISTS autonomous_world(version INTEGER PRIMARY KEY, scope TEXT NOT NULL)")
            if not tables:
                db.execute("INSERT INTO autonomous_world VALUES(1,?)", ("lab:mock:" + uuid4().hex,))
            world = db.execute("SELECT version,scope FROM autonomous_world").fetchall()
            if len(world) != 1 or world[0][0] != 1 or not world[0][1].startswith("lab:mock:"):
                raise ValueError("Unrecognized mock world")
            db.execute("""CREATE TABLE IF NOT EXISTS autonomous_events(
                id TEXT PRIMARY KEY, request TEXT NOT NULL, result TEXT NOT NULL, occurred_at TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS autonomous_sources(
                id TEXT PRIMARY KEY, event_id TEXT NOT NULL, body TEXT NOT NULL,
                FOREIGN KEY(event_id) REFERENCES autonomous_events(id) DEFERRABLE INITIALLY DEFERRED)""")
            return str(world[0][1])

        async with super().ingest_transaction("lab:setup", "lab:setup"):
            self.scope = await self._run(identify)
        await super().initialize()

    @asynccontextmanager
    async def turn(self) -> AsyncIterator[None]:
        async with super().ingest_transaction(self.scope, self.scope):
            self._turn_owner = asyncio.current_task()
            try:
                yield
            finally:
                self._turn_owner = None

    @asynccontextmanager
    async def ingest_transaction(self, scope_id: str, affect: str) -> AsyncIterator[None]:
        # Only the current turn may join the outer transaction. No external I/O inside it.
        if self._turn_owner is asyncio.current_task():
            if scope_id != self.scope or affect != self.scope:
                raise RuntimeError("Unexpected scope")
            yield
        else:
            async with super().ingest_transaction(scope_id, affect):
                yield

    async def existing(self, uid: str, request: str) -> dict[str, Any] | None:
        row = await self._run(
            lambda db: db.execute("SELECT request,result FROM autonomous_events WHERE id=?", (uid,)).fetchone()
        )
        if row is None:
            return None
        if row[0] != request:
            raise ValueError("Event id reused with different content")
        return dict(json.loads(row[1]))

    async def save(self, uid: str, request: str, result: dict[str, Any], at: str) -> None:
        values = (uid, request, json.dumps(result, allow_nan=False), at)
        await self._run(lambda db: db.execute("INSERT INTO autonomous_events VALUES(?,?,?,?)", values))

    async def source(self, source_id: str, uid: str, body: str) -> None:
        await self._run(lambda db: db.execute("INSERT INTO autonomous_sources VALUES(?,?,?)", (source_id, uid, body)))

    async def original(self, source_id: str) -> dict[str, Any] | None:
        row = await self._run(
            lambda db: db.execute("SELECT body FROM autonomous_sources WHERE id=?", (source_id,)).fetchone()
        )
        return dict(json.loads(row[0])) if row else None

    async def totals(self) -> dict[str, int]:
        return await self._run(
            lambda db: {
                "events": db.execute("SELECT count(*) FROM autonomous_events").fetchone()[0],
                "sources": db.execute("SELECT count(*) FROM autonomous_sources").fetchone()[0],
            }
        )
