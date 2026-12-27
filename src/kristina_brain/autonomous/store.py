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
        # Request a WAL sync at every commit in this persistent, low-frequency worker.
        await self._run(lambda db: db.execute("PRAGMA synchronous=FULL"))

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
            db.execute("""CREATE TABLE IF NOT EXISTS autonomous_runtime(
                id INTEGER PRIMARY KEY CHECK(id=1), data TEXT NOT NULL, stop INTEGER NOT NULL DEFAULT 0)""")
            db.execute("""CREATE TABLE IF NOT EXISTS autonomous_outlook(
                scope TEXT PRIMARY KEY, data TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS autonomous_ticks(
                seq INTEGER PRIMARY KEY, data TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS autonomous_attention(
                scope TEXT PRIMARY KEY, revision INTEGER NOT NULL, last_event TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS autonomous_impulses(
                scope TEXT PRIMARY KEY, data TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS autonomous_private_intentions(
                scope TEXT PRIMARY KEY, data TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS autonomous_availability(
                scope TEXT NOT NULL, subject TEXT NOT NULL, source_id TEXT NOT NULL,
                PRIMARY KEY(scope,subject))""")
            db.execute("""CREATE TABLE IF NOT EXISTS autonomous_inspections(
                scene TEXT PRIMARY KEY REFERENCES autonomous_object_scenes(event_id), data TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS autonomous_object_search(
                scope TEXT PRIMARY KEY, data TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS autonomous_search(
                scope TEXT PRIMARY KEY, data TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS autonomous_object_scenes(
                event_id TEXT PRIMARY KEY, revision INTEGER NOT NULL, objects TEXT NOT NULL, decision TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS autonomous_consequences(
                scene TEXT PRIMARY KEY REFERENCES autonomous_object_scenes(event_id),
                object_id TEXT NOT NULL, outcome TEXT NOT NULL UNIQUE, revision INTEGER NOT NULL)""")
            db.execute("""CREATE INDEX IF NOT EXISTS autonomous_consequence_history
                ON autonomous_consequences(object_id, revision DESC)""")
            db.execute("""CREATE INDEX IF NOT EXISTS autonomous_experience_history ON autonomous_events(
                json_extract(result,'$.experience.subject'), json_extract(result,'$.experience.turns'))
                WHERE json_extract(request,'$.type')='lab_observation' AND json_type(result,'$.experience')='object'""")
            db.execute("""CREATE INDEX IF NOT EXISTS autonomous_response_link
                ON autonomous_events(json_extract(request,'$.experience_of'))
                WHERE json_extract(request,'$.experience_of') IS NOT NULL""")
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

    async def event_cursor(self) -> int:
        row = await self._run(lambda db: db.execute(
            "SELECT coalesce(max(rowid),0) FROM autonomous_events"
        ).fetchone())
        return int(row[0])

    async def observation_count(self, cursor: int, start: str, end: str) -> int | None:
        """Count committed lab observations once. A missing original makes the interval unusable."""
        row = await self._run(lambda db: db.execute(
            """SELECT count(*), count(s.id) FROM autonomous_events e
               LEFT JOIN autonomous_sources s ON s.event_id=e.id AND s.id='mock.'||e.id AND s.body=e.request
               WHERE e.rowid>? AND e.occurred_at BETWEEN ? AND ?
               AND json_extract(e.request,'$.type')='lab_observation'""", (cursor, start, end)
        ).fetchone())
        return int(row[0]) if row[0] == row[1] else None

    async def observation_timing(self, cursor: int, sleep_cursor: int, start: str, end: str) -> tuple[int, int, str] | None:
        """Use journal order to distinguish observations at the same instant as consolidation."""
        row = await self._run(lambda db: db.execute(
            """SELECT count(*), sum(rowid>?), max(occurred_at) FROM autonomous_events
               WHERE rowid>? AND occurred_at BETWEEN ? AND ?
               AND json_extract(request,'$.type')='lab_observation'""", (sleep_cursor, cursor, start, end)
        ).fetchone())
        return (int(row[0]), int(row[1]), str(row[2])) if row[0] else None

    async def outlook(self) -> dict[str, Any]:
        row = await self._run(lambda db: db.execute(
            "SELECT data FROM autonomous_outlook WHERE scope=?", (self.scope,)
        ).fetchone())
        return dict(json.loads(row[0])) if row else {}

    async def save_outlook(self, record: dict[str, Any]) -> None:
        if self._turn_owner is not asyncio.current_task():
            raise RuntimeError("Outlook requires an atomic autonomous turn")
        data = json.dumps(record, allow_nan=False)
        await self._run(lambda db: db.execute(
            "INSERT OR REPLACE INTO autonomous_outlook VALUES(?,?)", (self.scope, data)
        ))

    async def latest_scene_is(self, uid: str, revision: int) -> bool:
        row = await self._run(lambda db: db.execute(
            "SELECT event_id,revision FROM autonomous_object_scenes ORDER BY rowid DESC LIMIT 1"
        ).fetchone())
        return bool(row and row[0] == uid and row[1] == revision)

    async def runtime(self) -> dict[str, Any]:
        row = await self._run(lambda db: db.execute("SELECT data FROM autonomous_runtime WHERE id=1").fetchone())
        return dict(json.loads(row[0])) if row else {}

    async def save_runtime(self, state: dict[str, Any], *, new_session: bool = False) -> None:
        data = json.dumps(state, allow_nan=False)

        def save(db: sqlite3.Connection) -> None:
            db.execute(
                """INSERT INTO autonomous_runtime(id,data) VALUES(1,?)
                ON CONFLICT(id) DO UPDATE SET data=excluded.data, stop=CASE WHEN ? THEN 0 ELSE stop END""",
                (data, new_session),
            )

        await self._run(save)

    async def stop_requested(self) -> bool:
        row = await self._run(lambda db: db.execute("SELECT stop FROM autonomous_runtime WHERE id=1").fetchone())
        return bool(row and row[0])

    async def request_stop(self) -> None:
        await self._run(lambda db: db.execute("UPDATE autonomous_runtime SET stop=1 WHERE id=1"))

    async def log_tick(self, seq: int, snapshot: dict[str, Any]) -> None:
        data = json.dumps(snapshot, allow_nan=False)

        def write(db: sqlite3.Connection) -> None:
            db.execute("INSERT INTO autonomous_ticks VALUES(?,?)", (seq, data))
            db.execute("DELETE FROM autonomous_ticks WHERE seq<=?", (seq - 2880,))

        await self._run(write)

    async def recent(self, limit: int = 60) -> list[dict[str, Any]]:
        rows = await self._run(
            lambda db: db.execute("SELECT data FROM autonomous_ticks ORDER BY seq DESC LIMIT ?", (limit,)).fetchall()
        )
        return [json.loads(row[0]) for row in reversed(rows)]

    async def considered(self, revision: int, event: str) -> bool:
        row = await self._run(lambda db: db.execute(
            "SELECT 1 FROM autonomous_attention WHERE scope=? AND revision=? AND last_event=?",
            (self.scope, revision, event),
        ).fetchone())
        return row is not None

    async def mark_considered(self, revision: int, event: str) -> None:
        if self._turn_owner is not asyncio.current_task():
            raise RuntimeError("Attention requires an atomic autonomous turn")
        await self._run(lambda db: db.execute(
            "INSERT OR REPLACE INTO autonomous_attention VALUES(?,?,?)", (self.scope, revision, event),
        ))

    async def resolve_original(self, source: dict[str, Any]) -> dict[str, Any] | None:
        """Bind a routed source to this world's application event, including pre-stage-03 stimuli."""
        if source["observer_id"] != "mock-core" or source["channel"] != "observation":
            return None
        sid, eid = source["source_id"], source["event_id"]
        if sid != "mock." + eid:
            return None
        row = await self._run(lambda db: db.execute(
            """SELECT s.event_id, s.body, e.request FROM autonomous_sources s
               JOIN autonomous_events e ON e.id=s.event_id
               JOIN brain_memory_sources m ON m.source_id=s.id AND m.scope_id=?
               WHERE s.id=? AND m.event_id=?""", (self.scope, sid, eid),
        ).fetchone())
        if not row:
            return None
        uid, body, request = row
        original, event = json.loads(body), json.loads(request)
        if not isinstance(original, dict) or event.get("id") != uid:
            return None
        if event["type"] == "lab_observation":
            if uid != eid or original != event or source["author_id"] != "mock-experiment":
                return None
        elif event["type"] == "example":
            if (eid != uid + ".result" or original != {"effect": event["effect"]}
                    or source["author_id"] != "mock-history"):
                return None
        elif event["type"] == "feedback":
            if (eid != uid + ".effect" or source["author_id"] != "mock-observer"
                    or original != {"command_id": event["command_id"], "effect": event["effect"]}):
                return None
        else:
            return None
        return original

    async def impulse_state(self) -> dict[str, Any] | None:
        row = await self._run(lambda db: db.execute(
            "SELECT data FROM autonomous_impulses WHERE scope=?", (self.scope,),
        ).fetchone())
        return dict(json.loads(row[0])) if row else None

    async def save_impulses(self, records: dict[str, Any]) -> None:
        if self._turn_owner is not asyncio.current_task():
            raise RuntimeError("Impulse transition requires an atomic autonomous turn")
        data = json.dumps(records, allow_nan=False)
        await self._run(lambda db: db.execute(
            "INSERT OR REPLACE INTO autonomous_impulses VALUES(?,?)", (self.scope, data),
        ))

    async def previous_choice(self) -> dict[str, Any] | None:
        """One-time upgrade from stage 03. Read the bounded journal, including off-panel ticks."""
        def read(db: sqlite3.Connection) -> dict[str, Any] | None:
            for seq, data in db.execute("SELECT seq,data FROM autonomous_ticks ORDER BY seq DESC LIMIT 2880"):
                tick = json.loads(data)
                trace = tick.get("synaptic") or {}
                if trace.get("selected"):
                    if tick.get("seq") != seq or "impulse" in tick or tick.get("working") != 1:
                        return None
                    return dict(trace=trace, at=tick["at"], seq=seq)
            return None

        return await self._run(read)

    async def private_intentions(self) -> dict[str, Any]:
        row = await self._run(lambda db: db.execute(
            "SELECT data FROM autonomous_private_intentions WHERE scope=?", (self.scope,),
        ).fetchone())
        return dict(json.loads(row[0])) if row else {}

    async def save_private_intentions(self, records: dict[str, Any]) -> None:
        if self._turn_owner is not asyncio.current_task():
            raise RuntimeError("A private decision requires an atomic autonomous turn")
        data = json.dumps(records, allow_nan=False)
        await self._run(lambda db: db.execute(
            "INSERT OR REPLACE INTO autonomous_private_intentions VALUES(?,?)", (self.scope, data),
        ))

    async def index_availability(self, subject: str, source_id: str) -> None:
        if self._turn_owner is not asyncio.current_task():
            raise RuntimeError("Indexing requires an autonomous turn")
        await self._run(lambda db: db.execute(
            "INSERT OR REPLACE INTO autonomous_availability VALUES(?,?,?)", (self.scope, subject, source_id),
        ))

    async def availability_heads(self, subjects: list[str]) -> dict[str, str]:
        if not subjects:
            return {}
        marks = ",".join("?" for _ in subjects)
        rows = await self._run(lambda db: db.execute(
            f"SELECT subject,source_id FROM autonomous_availability WHERE scope=? AND subject IN ({marks})",
            (self.scope, *subjects),
        ).fetchall())
        return {r[0]: r[1] for r in rows}

    async def search_state(self) -> dict[str, Any]:
        row = await self._run(lambda db: db.execute(
            "SELECT data FROM autonomous_search WHERE scope=?", (self.scope,),
        ).fetchone())
        return dict(json.loads(row[0])) if row else {}

    async def save_search(self, records: dict[str, Any]) -> None:
        if self._turn_owner is not asyncio.current_task():
            raise RuntimeError("Search requires an autonomous turn")
        data = json.dumps(records, allow_nan=False)
        await self._run(lambda db: db.execute(
            "INSERT OR REPLACE INTO autonomous_search VALUES(?,?)", (self.scope, data),
        ))

    async def inspection(self, scene: str) -> dict[str, Any]:
        row = await self._run(lambda db: db.execute(
            "SELECT data FROM autonomous_inspections WHERE scene=?", (scene,)
        ).fetchone())
        return dict(json.loads(row[0])) if row else {}

    async def save_inspection(self, scene: str, record: dict[str, Any]) -> None:
        if self._turn_owner is not asyncio.current_task():
            raise RuntimeError("Inspections require an atomic turn")
        await self._run(lambda db: db.execute(
            "INSERT OR REPLACE INTO autonomous_inspections VALUES(?,?)",
            (scene, json.dumps(record, allow_nan=False)),
        ))

    async def object_search(self) -> dict[str, Any]:
        row = await self._run(lambda db: db.execute(
            "SELECT data FROM autonomous_object_search WHERE scope=?", (self.scope,)
        ).fetchone())
        return dict(json.loads(row[0])) if row else {}

    async def save_object_search(self, record: dict[str, Any]) -> None:
        if self._turn_owner is not asyncio.current_task():
            raise RuntimeError("Search checkpoints require an atomic turn")
        await self._run(lambda db: db.execute(
            "INSERT OR REPLACE INTO autonomous_object_search VALUES(?,?)",
            (self.scope, json.dumps(record, allow_nan=False)),
        ))

    async def semantic_readings(self, room: str, since: int) -> list[tuple[str, int, dict[str, Any]]]:
        """Committed reports across documents, including an earlier selection in this scene."""
        rows = await self._run(lambda db: db.execute(
            """SELECT i.scene, s.revision, a.value
               FROM autonomous_inspections i JOIN autonomous_object_scenes s ON s.event_id=i.scene,
                    json_each(i.data,'$.competition.history') a
               WHERE s.revision>? AND json_extract(i.data,'$.room')=?
               AND (json_type(a.value,'$.reading.claims') IS NOT NULL
                    OR json_type(a.value,'$.reading.facts') IS NOT NULL)
               ORDER BY s.revision, CAST(a.key AS INTEGER)""", (since, room)
        ).fetchall())
        return [(uid, rev, json.loads(data)) for uid, rev, data in rows]

    async def past_readings(self, room: str, subject: str, since: int, before: int) -> list[tuple[str, int, dict[str, Any]]]:
        """Retrieve only committed readings from earlier scenes of this world."""
        rows = await self._run(lambda db: db.execute(
            """SELECT i.scene, s.revision, a.value
               FROM autonomous_inspections i JOIN autonomous_object_scenes s ON s.event_id=i.scene,
                    json_each(i.data,'$.competition.history') a
               WHERE s.revision>? AND s.revision<? AND json_extract(i.data,'$.room')=?
               AND json_extract(a.value,'$.subject')=? AND json_type(a.value,'$.reading')='object'
               ORDER BY s.revision DESC LIMIT 8""", (since, before, room, subject)
        ).fetchall())
        return [(uid, rev, json.loads(data)) for uid, rev, data in reversed(rows)]

    async def peer_scene(self, since: int, before: int) -> tuple[str, int, list[str]] | None:
        """Only the immediately preceding group can offer alternatives to the current search."""
        row = await self._run(lambda db: db.execute(
            """SELECT event_id, revision, objects FROM autonomous_object_scenes
               WHERE revision>? AND revision<? ORDER BY revision DESC LIMIT 1""", (since, before)
        ).fetchone())
        if not row or len(objects := json.loads(row[2])) < 2:
            return None
        return row[0], row[1], objects

    async def previous_inspections(self, room: str, subject: str, since: int, before: int) -> list[tuple[str, int, dict[str, Any], str | None]]:
        """Read up to eight earlier episodes, including stage 24 records without an explicit signal ID."""
        rows = await self._run(lambda db: db.execute(
            """SELECT i.scene, s.revision, i.data, COALESCE(json_extract(i.data,'$.signal'), (
                   SELECT m.event_id FROM brain_memory_sources m
                   JOIN autonomous_events e ON e.id=m.event_id
                   WHERE m.scope_id=? AND json_extract(m.record_json,'$.revision')=json_extract(i.data,'$.revision')
                   AND json_extract(e.request,'$.availability.event_id')=i.scene LIMIT 1))
               FROM autonomous_inspections i JOIN autonomous_object_scenes s ON s.event_id=i.scene
               WHERE s.revision>? AND s.revision<? AND json_extract(i.data,'$.room')=?
               AND json_extract(i.data,'$.subject')=? AND json_array_length(i.data,'$.visits')>0
               ORDER BY s.revision DESC LIMIT 8""", (self.scope, since, before, room, subject)
        ).fetchall())
        return [(uid, revision, json.loads(data), signal) for uid, revision, data, signal in reversed(rows)]

    async def prior_place(self, subject: str, since: int, before: int, exclude: str | None) -> tuple[str, int] | None:
        """Latest earlier place report, never a future observation or the removed scene."""
        row = await self._run(lambda db: db.execute(
            """SELECT s.event_id, s.revision FROM autonomous_object_scenes s
               JOIN autonomous_events e ON e.id=s.event_id
               WHERE s.revision>? AND s.revision<? AND json_type(e.request,'$.place')='text'
               AND json_extract(e.request,'$.place') IS NOT ?
               AND EXISTS (SELECT 1 FROM json_each(s.objects) WHERE value=?)
               ORDER BY s.revision DESC LIMIT 1""", (since, before, exclude, subject)
        ).fetchone())
        return (str(row[0]), int(row[1])) if row else None

    async def object_scene(self, uid: str) -> dict[str, Any] | None:
        row = await self._run(lambda db: db.execute(
            "SELECT revision, objects, decision FROM autonomous_object_scenes WHERE event_id=?", (uid,)
        ).fetchone())
        if not row:
            return None
        return dict(revision=row[0], objects=json.loads(row[1]), decision=json.loads(row[2]) if row[2] else None)

    async def record_objects(self, uid: str, revision: int, objects: tuple[str, ...]) -> None:
        if self._turn_owner is not asyncio.current_task():
            raise RuntimeError("Object index requires an atomic autonomous turn")
        await self._run(lambda db: db.execute(
            "INSERT INTO autonomous_object_scenes VALUES(?,?,?,NULL)", (uid, revision, json.dumps(objects))
        ))

    async def link_consequence(self, scene: str, subject: str, outcome: str, revision: int) -> None:
        if self._turn_owner is not asyncio.current_task():
            raise RuntimeError("Outcome requires an atomic autonomous turn")
        try:
            await self._run(lambda db: db.execute(
                "INSERT INTO autonomous_consequences VALUES(?,?,?,?)", (scene, subject, outcome, revision)
            ))
        except sqlite3.IntegrityError as exc:
            raise ValueError("Each presentation has at most one consequence") from exc

    async def consequences(self, subject: str, since: int, before: int, limit: int) -> list[tuple[str, str, int, int]]:
        return await self._run(lambda db: db.execute(
            """SELECT c.scene, c.outcome, s.revision, c.revision FROM autonomous_consequences c
               JOIN autonomous_object_scenes s ON s.event_id=c.scene
               WHERE c.object_id=? AND s.revision>? AND c.revision<? ORDER BY c.revision DESC LIMIT ?""",
            (subject, since, before, limit),
        ).fetchall())

    async def save_object_decision(self, uid: str, decision: dict[str, Any]) -> None:
        if self._turn_owner is not asyncio.current_task():
            raise RuntimeError("Decision requires an atomic autonomous turn")
        count = await self._run(lambda db: db.execute(
            "UPDATE autonomous_object_scenes SET decision=? WHERE event_id=? AND decision IS NULL",
            (json.dumps(decision, allow_nan=False), uid),
        ).rowcount)
        if count != 1:
            raise RuntimeError("Object scene already considered")

    async def affect_event(self, uid: str) -> dict[str, Any]:
        row = await self._run(lambda db: db.execute(
            "SELECT result FROM autonomous_events WHERE id=?", (uid,)
        ).fetchone())
        return dict(json.loads(row[0])) if row else {}

    async def linked_response(self, outcome: str) -> dict[str, Any] | None:
        """Fetch the original response once, never the later copy made at review."""
        rows = await self._run(lambda db: db.execute(
            "SELECT id,result FROM autonomous_events WHERE json_extract(request,'$.experience_of')=? LIMIT 2",
            (outcome,),
        ).fetchall())
        if len(rows) != 1:
            return None
        uid, result = rows[0]
        view = json.loads(result).get("experience")
        if not isinstance(view, dict) or view.get("signal") != uid or view.get("outcome") != outcome:
            return None
        return view

    async def experience_records(self, group: tuple[str, int] | None = None) -> list[dict[str, Any]]:
        """Latest transition or bounded settled history. A heartbeat is never a new transition."""
        clause = """ AND json_extract(result,'$.experience.subject')=? AND json_extract(result,'$.experience.turns')=?
                     AND json_extract(result,'$.experience.status')='checked'""" if group else ""
        rows = await self._run(lambda db: db.execute(
            """SELECT result FROM autonomous_events WHERE json_extract(request,'$.type')='lab_observation'
               AND json_type(result,'$.experience')='object'""" + clause + " ORDER BY rowid DESC LIMIT ?",
            (*(group or ()), 32 if group else 1),
        ).fetchall())
        return [json.loads(row[0]) for row in rows]

    async def contact_record(self, outcome: str | None = None) -> dict[str, Any] | None:
        """Use the existing atomic event result. No second cache of learned values."""
        key = ("WHERE c.outcome=?" if outcome else
               "WHERE json_type(e.request,'$.contact_turns')='integer' ORDER BY c.rowid DESC LIMIT 1")
        row = await self._run(lambda db: db.execute(
            """SELECT c.scene,c.object_id,c.outcome,c.revision,e.result
               FROM autonomous_consequences c JOIN autonomous_events e ON e.id=c.outcome """ + key,
            (outcome,) if outcome else (),
        ).fetchone())
        if not row:
            return None
        result = json.loads(row[4])
        if result.get("id") != row[2] or "valuation" not in result:
            return None
        return dict(scene=row[0], object_id=row[1], outcome=row[2], revision=row[3],
                    at=result["at"], valuation=result["valuation"])

    async def anticipation_record(self, scene: str | None = None) -> dict[str, Any] | None:
        """The presentation owns the immutable forecast. Only its linked outcome owns a review."""
        clause = "WHERE s.event_id=?" if scene else "WHERE json_array_length(s.objects)=1 ORDER BY s.rowid DESC LIMIT 1"
        row = await self._run(lambda db: db.execute(
            """SELECT s.event_id,s.revision,p.result,c.outcome,c.revision,r.result
               FROM autonomous_object_scenes s JOIN autonomous_events p ON p.id=s.event_id
               LEFT JOIN autonomous_consequences c ON c.scene=s.event_id
               LEFT JOIN autonomous_events r ON r.id=c.outcome """ + clause, (scene,) if scene else (),
        ).fetchone())
        if not row:
            return None
        forecast = json.loads(row[2]).get("anticipation")
        if not forecast:
            return None
        return dict(scene=row[0], revision=row[1], forecast=forecast, outcome=row[3], last=row[4],
                    review=json.loads(row[5]).get("review") if row[5] else None)
