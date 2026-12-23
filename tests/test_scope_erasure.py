"""A person's request to delete their data erases every row and cache kept for their scope."""

import asyncio
import hashlib
import json
import logging
import os
import re
import sqlite3
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import patch
from uuid import uuid4

import pytest

from kristina_brain import DEFAULT_PROFILE, BrainEngine, FixedClock, MemorySource, create_state_store
from kristina_brain._locks import ScopeGate, TaskLock
from kristina_brain.appraisal import Appraisal
from kristina_brain.artifacts import CreativeArtifact
from kristina_brain.erasure import KEPT_TABLES, SCOPE_TABLES
from kristina_brain.homeostasis import SOMA_SCOPE
from kristina_brain.intentions import DurableIntention
from kristina_brain.postgres_store import POSTGRES_DDL_STATEMENTS, AsyncPostgresStateStore
from kristina_brain.state_store import AsyncSQLiteStateStore, ProactiveContact, ProactiveScheduleRecord
from kristina_brain.world import WorldStateAnchor

NOW = datetime(2026, 12, 19, 12, tzinfo=UTC)
ISO = NOW.isoformat()
SHARED = {t.name for t in SCOPE_TABLES if t.shared}
PROFILE = replace(DEFAULT_PROFILE, governor_in_decisions=True, governor_axes=("tone",), adaptive_learning=True)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "erasure.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


@asynccontextmanager
async def session(database, profile=PROFILE):
    brain = BrainEngine(create_state_store(database), clock=FixedClock(NOW), profile=profile)
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


def appraisal(reflection="", reaction="warmth"):
    return Appraisal(
        reaction=reaction, intensity=0.9, source_quote="quote", interest_action="open", topic="topic",
        reflection=reflection, detected_location="Lisbon",
    )


async def say(brain, scope, event="hello", **kwargs):
    return await brain.ingest_message(
        scope_id=scope, event_id=event, user_input=f"text of {event}",
        explicit_appraisal=kwargs.pop("explicit_appraisal", appraisal()), **kwargs,
    )


async def rows(store, scope):
    """Rows held for the scope in each registered table, on either backend."""
    found = {}
    for table in SCOPE_TABLES:
        sql = f"SELECT * FROM {table.name} WHERE {table.column} = "
        key = table.key(scope)
        if isinstance(store, AsyncPostgresStateStore):
            async with store._connection() as conn:
                data = [tuple(r) for r in await conn.fetch(sql + "$1", key)]
        else:
            data = await store._run(lambda conn, q=sql, k=key: [tuple(r) for r in conn.execute(q + "?", (k,))])
        found[table.name] = sorted(data, key=repr)
    return found


async def fill(store, scope, *, affect=None):
    """Put at least one row for the scope into every table, through the store's own writers."""
    key = sha(scope)
    await store.save_fast_state_atomic(scope, {"state": {}, "updated_at": ISO}, event_tuple=(key, "e1", sha("x"), ISO))
    assert await store.try_claim_appraisal(key, "e2", sha("y"), "owner") == "claimed"
    await store.record_experiment_once(scope, "exp", "done", ISO)
    mode = {"name": "calm", "baseline": 0.5, "amplitude": 0.5, "phase": 0.0, "half_life_hours": 1.0, "updated_at": ISO}
    await store.upsert_modes_atomic(scope, [mode], mode_event=(key, "e1", sha("x"), "{}", ISO))
    await store.upsert_proactive_schedule(ProactiveScheduleRecord(scope, NOW, NOW, NOW, 1, ("talk",)))
    await store.save_proactive_contact(ProactiveContact(scope, "r1", affect or scope, "pending", NOW))
    await store.upsert_world_anchor(WorldStateAnchor(scope, "Lisbon", None, ("rain",), NOW))
    await store.save_dialogue_state(scope, {"revision": 1})
    await store.save_governor_state(scope, {"agents": {}})
    assert await store.create_intention_if_free(
        DurableIntention(f"i.{key}", scope, "e1", "topic_followup", "topic", "planned", NOW, NOW, NOW)
    )
    await store.upsert_artifact(CreativeArtifact("a1", scope, "title", "excerpt", "note", NOW))
    await store.save_neural_graph(scope, {"neurons": {}, "synapses": {}})
    await store.save_homeostasis_state(scope, {"sleep_epoch": 1})
    await store.bind_scope_character(scope, "hero")
    assert await store.commit_learning_state(scope, {"reward_sum": 1.0}, expected_rev=0)
    source = {"source_id": "s1", "channel": "observation", "event_id": "e1", "revision": 1}
    note = {
        "source_id": "s1", "source_revision": 1, "interpretation_id": "n1", "zone": "scene", "version": 1, "sequence": 1,
    }
    assert await store.commit_expectation_state(
        scope, {"history": []}, expected_rev=0, memory_write=source, memory_notes=[note], memory_cues=["rain"],
    )
    assert await store.insert_shadow_telemetry_once({
        "observation_id": key[:32], "payload_sha256": key, "kind": "proactive", "scope_sha256": key,
        "opportunity_at": ISO, "observed_at": ISO, "baseline_action": "none", "baseline_score": 0.0,
        "baseline_reason": "r", "shadow_action": "none", "shadow_score": 0.0, "shadow_reason": "r",
        "decision_changed": False, "action_changed": False, "intention_changed": False, "max_abs_score_delta": 0.0,
        "score_deltas_json": "{}", "mode_deviations_json": "{}", "shifted_modes_json": "[]",
    })


# --- Coverage of the schema -------------------------------------------------------


async def test_every_sqlite_table_is_either_erased_or_explicitly_kept(tmp_path):
    path = tmp_path / "schema.db"
    async with session(path):
        pass
    with sqlite3.connect(path) as conn:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        names = {n for n in names if not n.startswith("sqlite_")}
        erased = {t.name for t in SCOPE_TABLES}
        assert names == erased | set(KEPT_TABLES), "classify the new table in kristina_brain/erasure.py"
        assert not erased & set(KEPT_TABLES)
        for table in SCOPE_TABLES:
            columns = {r[1] for r in conn.execute(f"PRAGMA table_info({table.name})")}
            assert table.column in columns
        for name in KEPT_TABLES:
            columns = {r[1] for r in conn.execute(f"PRAGMA table_info({name})")}
            assert not [c for c in columns if re.search("scope|session|agent_id", c)], name


def test_postgres_schema_declares_the_same_tables_and_keys():
    ddl = "\n".join(POSTGRES_DDL_STATEMENTS)
    tables = dict(re.findall(r"CREATE TABLE IF NOT EXISTS (\w+) \((.*?)\n\s*\)\s*(?:;|$)", ddl, re.S | re.M))
    assert len(tables) == ddl.count("CREATE TABLE")
    assert set(tables) == {t.name for t in SCOPE_TABLES} | set(KEPT_TABLES)
    for table in SCOPE_TABLES:
        assert re.search(rf"^\s*{table.column} TEXT", tables[table.name], re.M), table.name


async def test_erasure_empties_every_table_for_one_person_only(database):
    first, second = uuid4().hex, uuid4().hex
    async with session(database) as brain:
        for scope in (first, second):
            await fill(brain.store, scope)
        before, other = await rows(brain.store, first), await rows(brain.store, second)
        assert all(before.values()) and all(other.values())

        result = await brain.erase_scope(first)
        assert result["scope_id"] == first and result["erased"] is True and result["retained_shared"] == []
        assert result["deleted"] == {name: len(data) for name, data in before.items()}
        assert not any((await rows(brain.store, first)).values())
        assert await rows(brain.store, second) == other

        again = await brain.erase_scope(first)
        assert again["erased"] is False and set(again["deleted"]) == set(before) and not any(again["deleted"].values())
    async with session(database) as brain:
        assert not any((await rows(brain.store, first)).values())


async def test_only_the_exact_scope_is_erased(database):
    base = uuid4().hex
    others = [f"{base}:b", f"{base}%", f"t$acme${base}", base.upper(), f" {base}"]
    async with session(database) as brain:
        for scope in (base, *others):
            await fill(brain.store, scope)
        kept = [await rows(brain.store, scope) for scope in others]
        await brain.erase_scope(base)
        assert [await rows(brain.store, scope) for scope in others] == kept
        # A pattern is an ordinary name.
        await brain.erase_scope(f"{base}%")
        assert await rows(brain.store, others[0]) == kept[0]


async def test_failure_rolls_back_the_whole_erasure(tmp_path):
    async with session(tmp_path / "rollback.db") as brain:
        await fill(brain.store, "alice")
        before = await rows(brain.store, "alice")
        await brain.store._run(lambda conn: conn.execute(
            f"CREATE TRIGGER stop BEFORE DELETE ON {SCOPE_TABLES[-1].name} BEGIN SELECT RAISE(ABORT, 'stop'); END"
        ))
        with pytest.raises(sqlite3.IntegrityError):
            await brain.erase_scope("alice")
        assert await rows(brain.store, "alice") == before
        await brain.store._run(lambda conn: conn.execute("DROP TRIGGER stop"))
        assert (await brain.erase_scope("alice"))["erased"]


async def test_legacy_single_user_row_does_not_return_on_restart(tmp_path):
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE emotional_state (id INTEGER PRIMARY KEY CHECK (id = 1), payload TEXT NOT NULL)")
        conn.execute("INSERT INTO emotional_state VALUES (1, ?)", (json.dumps({"state": {}, "updated_at": ISO}),))
    async with session(path) as brain:
        assert await brain.store.load_fast_state("default") is not None
        assert "emotional_state" not in (await brain.erase_scope("alice"))["deleted"]
        assert (await brain.erase_scope("default"))["deleted"]["emotional_state"] == 1
    async with session(path) as brain:
        assert await brain.store.load_fast_state("default") is None


# --- A real conversation -----------------------------------------------------------


async def test_real_activity_leaves_no_trace_and_the_person_can_start_again(tmp_path, caplog):
    path = tmp_path / "trace.db"
    async with session(path) as brain:
        for scope in ("alice-7f", "bob-3c"):
            await say(brain, scope, explicit_appraisal=appraisal(f"secret of {scope}"))
            source = MemorySource(
                source_id="s.hello", event_id="hello", observer_id="agent", author_id="visitor",
                channel="observation", kind="observed", occurred_at=NOW,
            )
            await brain.record_memory_source(scope, source=source)
            await brain.record_assistant_reply(scope_id=scope, reply_id="r1", reply_text=f"Hello, {scope}?")
            await brain.save_artifact(scope_id=scope, artifact_id="a", title="Poem", excerpt=f"for {scope}")
            await brain.heartbeat_tick(scope)
            await brain.record_external_proactive(scope, delivery_id="d1")
            await brain.apply_drift_event(scope, {brain.profile.governor_axes[0]: 0.4})
            await brain.run_sleep_consolidation(scope)
        caplog.clear()
        with caplog.at_level(logging.DEBUG):
            result = await brain.erase_scope("alice-7f")
        assert result["erased"] and "alice" not in caplog.text and sha("alice-7f") not in caplog.text
        assert "alice-7f" not in brain._governors
        assert not any(key[0] == "alice-7f" for key in brain._profile_cache)
        for locks in (brain.emotions._scope_locks, brain.modes._scope_locks,
                      brain.synapses._scope_locks, brain.homeostasis._locks):
            assert "alice-7f" not in locks and "bob-3c" in locks
    with sqlite3.connect(path) as conn:
        dump = "\n".join(conn.iterdump())
    assert "alice-7f" not in dump and sha("alice-7f") not in dump
    assert "secret of bob-3c" in dump

    async with session(path) as brain:
        # The receipt is gone too: the same event ID is a first message again.
        again = await say(brain, "alice-7f")
        assert again["event_applied"] and again["dialogue_state"]["revision"] == 1


async def test_cached_governor_cannot_write_the_old_character_drift_back(database):
    scope, control = uuid4().hex, uuid4().hex
    async with session(database) as brain:
        axis = brain.profile.governor_axes[0]
        await brain.apply_drift_event(scope, {axis: 0.8})
        await brain.erase_scope(scope)
        for name in (scope, control):
            await brain.apply_drift_event(name, {axis: 0.1})
        saved = [(await brain.store.get_governor_state(n))["agents"][n]["drift"] for n in (scope, control)]
        assert saved[0] == saved[1]


async def test_invalid_scope_and_unsupported_store_are_refused(tmp_path):
    async with session(tmp_path / "invalid.db") as brain:
        for bad in ("", "  ", None):
            with pytest.raises(ValueError):
                await brain.erase_scope(bad)
        brain.store = object()
        with pytest.raises(RuntimeError, match="erase_scope"):
            await brain.erase_scope("alice")
        brain.store = brain.emotions.store


# --- Operations in flight ----------------------------------------------------------


async def test_erasure_waits_for_a_message_whose_model_call_is_running(database):
    scope = uuid4().hex
    entered, release = asyncio.Event(), asyncio.Event()

    class Appraiser:
        async def assess_event(self, user_input, history=()):
            if user_input == "text of before":
                entered.set()
                await release.wait()
            return appraisal(f"about {user_input}")

    async with session(database) as brain:
        brain.appraiser = Appraiser()
        before = asyncio.create_task(say(brain, scope, "before", explicit_appraisal=None))
        await entered.wait()
        erase = asyncio.create_task(brain.erase_scope(scope))
        await asyncio.sleep(0.02)
        after = asyncio.create_task(say(brain, scope, "after", explicit_appraisal=None))
        # Other people are not held up.
        assert (await say(brain, uuid4().hex, "elsewhere", explicit_appraisal=None))["event_applied"]
        assert not erase.done() and not after.done()
        release.set()
        assert (await before)["event_applied"]
        assert (await erase)["deleted"]["emotional_message_events"] == 1
        # A message accepted after the request starts a new history.
        assert (await after)["dialogue_state"]["revision"] == 1
        fast = await brain.store.load_fast_state(scope)
        assert [x["reflection"] for x in fast["recent_experiences"]] == ["about text of after"]


async def test_heartbeat_in_flight_cannot_restore_rows(database):
    scope = uuid4().hex
    entered, release = asyncio.Event(), asyncio.Event()
    async with session(database) as brain:
        await say(brain, scope)
        insert = brain.store.insert_shadow_telemetry_once

        async def paused(row):
            entered.set()
            await release.wait()
            return await insert(row)

        with patch.object(brain.store, "insert_shadow_telemetry_once", paused):
            tick = asyncio.create_task(brain.heartbeat_tick(scope, commit_proactive_send=True))
            await entered.wait()
            erase = asyncio.create_task(brain.erase_scope(scope))
            await asyncio.sleep(0.02)
            assert not erase.done()
            release.set()
            await tick
            assert (await erase)["deleted"]["shadow_decision_telemetry"] == 1
        assert not any((await rows(brain.store, scope)).values())


async def test_another_worker_commits_before_or_after_the_erasure(database):
    scope = uuid4().hex
    entered, release = asyncio.Event(), asyncio.Event()
    async with session(database) as writer, session(database) as eraser:
        commit = writer.store.commit_dialogue_state

        async def paused(*args, **kwargs):
            entered.set()
            await release.wait()
            return await commit(*args, **kwargs)

        with patch.object(writer.store, "commit_dialogue_state", paused):
            message = asyncio.create_task(say(writer, scope))
            await entered.wait()
            erase = asyncio.create_task(eraser.erase_scope(scope))
            await asyncio.sleep(0.05)
            assert not erase.done()
            release.set()
            assert (await message)["event_applied"]
        assert (await erase)["deleted"]["brain_dialogue_states"] == 1
        assert not any((await rows(eraser.store, scope)).values())


async def test_erasing_from_inside_an_operation_fails_instead_of_deadlocking(tmp_path):
    async with session(tmp_path / "inside.db") as brain:

        class Appraiser:
            async def assess_event(self, user_input, history=()):
                await brain.erase_scope("alice")

        brain.appraiser = Appraiser()
        with pytest.raises(RuntimeError, match="inside"):
            await asyncio.wait_for(say(brain, "alice", explicit_appraisal=None), 5)
        assert (await say(brain, "alice"))["event_applied"]


async def test_cancelled_erasure_reopens_the_scope(tmp_path):
    async with session(tmp_path / "cancel.db") as brain:
        async with brain._scope_gate.use("alice"):
            erase = asyncio.create_task(brain.erase_scope("alice"))
            await asyncio.sleep(0)
            erase.cancel()
            with pytest.raises(asyncio.CancelledError):
                await erase
        assert (await asyncio.wait_for(say(brain, "alice"), 5))["event_applied"]


async def test_gate_admits_nested_use_while_an_erasure_is_waiting():
    gate, order = ScopeGate(), []
    started = asyncio.Event()

    async def close():
        started.set()
        async with gate.close("a"):
            order.append("closed")

    async with gate.use("a"):
        task = asyncio.create_task(close())
        await started.wait()
        await asyncio.sleep(0)
        async with gate.use("a", "b"):
            order.append("nested")
    await task
    assert order == ["nested", "closed"]
    assert not gate._users and not gate._closed


async def test_lock_with_a_queued_task_is_not_idle():
    lock = TaskLock()
    assert lock.idle
    await lock.acquire()

    async def queued():
        async with lock:
            pass

    task = asyncio.create_task(queued())
    await asyncio.sleep(0)
    lock.release()
    assert not lock.idle
    await task
    assert lock.idle


# --- Shared affect -----------------------------------------------------------------


async def test_shared_affect_survives_and_is_reported(database):
    soul, first, second = uuid4().hex, uuid4().hex, uuid4().hex
    async with session(database) as brain:
        for person in (first, second):
            await say(brain, person, affect_scope=soul, explicit_appraisal=appraisal(f"about {person}"))
        shared = await rows(brain.store, soul)
        result = await brain.erase_scope(first)
        assert await rows(brain.store, soul) == shared
        assert not any((await rows(brain.store, first)).values())
        [kept] = result["retained_shared"]
        assert kept["affect_scope"] == soul
        assert kept["tables"] == {name: len(data) for name, data in shared.items() if data and name in SHARED}
        assert {"brain_emotional_state", "brain_organism_modes"} <= set(kept["tables"])

        # Erasing the soul's own scope cannot take the emotions away from the second person.
        result = await brain.erase_scope(soul)
        assert [x["affect_scope"] for x in result["retained_shared"]] == [soul]
        assert not SHARED & set(result["deleted"])
        assert await rows(brain.store, soul) == shared

        # Once nobody else uses it, it is an ordinary scope.
        await brain.erase_scope(second)
        result = await brain.erase_scope(soul)
        assert result["erased"] and result["retained_shared"] == []
        assert not any((await rows(brain.store, soul)).values())


async def test_shared_affect_is_recognised_after_restart(database):
    soul, first, second = uuid4().hex, uuid4().hex, uuid4().hex
    async with session(database) as brain:
        await fill(brain.store, soul)
        for person in (first, second):
            await fill(brain.store, person, affect=soul)
    async with session(database) as brain:
        shared = await rows(brain.store, soul)
        result = await brain.erase_scope(soul)
        left = await rows(brain.store, soul)
        assert {name for name, data in left.items() if data} == SHARED
        assert all(left[name] == shared[name] for name in SHARED)
        assert not SHARED & set(result["deleted"])
        assert [x["affect_scope"] for x in (await brain.erase_scope(first))["retained_shared"]] == [soul]
        # The caller can name a shared affect the store has no record of.
        named = await brain.erase_scope(uuid4().hex, affect_scope=soul)
        assert named["erased"] is False and named["retained_shared"][0]["affect_scope"] == soul


async def test_common_energy_budget_is_never_erased_with_a_scope(tmp_path):
    async with session(tmp_path / "soma.db") as brain:
        await fill(brain.store, SOMA_SCOPE)
        result = await brain.erase_scope(SOMA_SCOPE)
        assert result["retained_shared"][0]["tables"]["brain_homeostasis_states"] == 1
        assert await brain.store.get_homeostasis_state(SOMA_SCOPE) is not None


# --- PostgreSQL statements without a server ----------------------------------------


class _Connection:
    """Runs the store's PostgreSQL statements against SQLite. Checks text and arguments, not locking."""

    def __init__(self, conn):
        self.conn = conn
        self.log = []

    def _query(self, sql, args):
        self.log.append(sql)
        return self.conn.execute(re.sub(r"\$(\d+)", r"?\1", sql), args)

    async def execute(self, sql, *args):
        if "pg_advisory" in sql:
            self.log.append(sql)
            return "SELECT 1"
        return f"DELETE {self._query(sql, args).rowcount}"

    async def fetch(self, sql, *args):
        return self._query(sql, args).fetchall()

    async def fetchval(self, sql, *args):
        row = self._query(sql, args).fetchone()
        return row[0] if row else None

    @asynccontextmanager
    async def transaction(self):
        self.log.append("BEGIN")
        yield
        self.log.append("COMMIT")


class _Pool:
    def __init__(self, conn):
        self.conn = conn

    @asynccontextmanager
    async def acquire(self):
        yield self.conn


async def test_postgres_erasure_statements(tmp_path):
    path = tmp_path / "statements.db"
    store = AsyncSQLiteStateStore(path)
    await store.initialize()
    await fill(store, "soul")
    for scope in ("alice", "bob"):
        await fill(store, scope, affect="soul")
    before, other = await rows(store, "alice"), await rows(store, "bob")
    raw = sqlite3.connect(path, isolation_level=None)
    raw.row_factory = sqlite3.Row
    try:
        conn = _Connection(raw)
        erased = await AsyncPostgresStateStore("unused", pool=_Pool(conn)).erase_scope("alice")
        assert conn.log[0] == "BEGIN" and conn.log[-1] == "COMMIT"
        assert "pg_advisory_xact_lock" in conn.log[1]
        assert dict(erased.deleted) == {name: len(data) for name, data in before.items()}
        assert set(erased.retained) == {"soul"} and set(erased.retained["soul"]) == SHARED
        assert not any((await rows(store, "alice")).values()) and await rows(store, "bob") == other
        kept = await AsyncPostgresStateStore("unused", pool=_Pool(conn)).erase_scope("soul")
        assert not SHARED & set(kept.deleted) and set(kept.retained["soul"]) == SHARED
    finally:
        raw.close()
        await store.close()
