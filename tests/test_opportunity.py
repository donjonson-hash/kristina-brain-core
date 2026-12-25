"""Private opportunity search against the real scheduler, scoped memory and host journal."""
import json
import sqlite3
from datetime import UTC, datetime

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.panel import render
from kristina_brain.clock import FixedClock


def start():
    return FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))


def observation(uid, **extra):
    return dict(type="lab_observation", id=uid, text="Пример для " + uid, reaction="neutral",
                intensity=0.0, **extra)


def signal(uid, target="cloud", available=True):
    return observation(uid, availability=dict(event_id=target, available=available))


async def step(core, uid):
    row = await core.process(dict(type="tick", id=uid))
    assert not row["sent"]
    return row


async def prepare(core, clock, target="cloud"):
    await core.process({**observation(target, expectation="lab." + target), "reaction": "curiosity", "intensity": 0.7})
    clock.advance(hours=1)
    assert (await step(core, "recall-" + target))["impulse"]["status"] == "wish"
    clock.advance(minutes=1)
    decision = await step(core, "decide-" + target)
    assert decision["private_intention"]["status"] == "intend"
    assert decision["opportunity"]["reason"] == "fresh_plan" or "topics" in decision["opportunity"]
    clock.advance(minutes=1)


async def test_search_wait_restart_match_expire_and_resolve_only_once(tmp_path):
    path, clock = tmp_path / "world.db", start()
    async with AutonomousCore(path, clock=clock) as core:
        await core.process(observation("wind"))
        await prepare(core, clock)
        first = (await step(core, "first"))["opportunity"]
        assert first["status"] == "searched" and first["reason"] == "no_match"
        assert (await core.process(dict(type="tick", id="first")))["duplicate"]
    async with AutonomousCore(path, clock=clock) as core:
        await core.process(signal("noise", "wind"))
        clock.advance(minutes=1)
        wait = (await step(core, "later"))["opportunity"]
        assert wait["reason"] == "cooldown" and wait["searches"] == 1
        assert (await core.process(signal("noise", "wind")))["duplicate"]
        before = await core.status()
        await core.process(signal("visible"))
        clock.advance(minutes=1)
        found = (await step(core, "find"))["opportunity"]
        assert found["status"] == "found" and found["candidate_id"] == "mock.visible"
        assert found["searches"] == 2 and found["changed"]
        clock.advance(minutes=1)
        again = (await step(core, "validate"))["opportunity"]
        assert again["status"] == "found" and not again["changed"] and again["searches"] == 2
        clock.advance(minutes=13)
        expired = (await step(core, "stale"))["opportunity"]
        assert expired["reason"] == "expired" and "candidate_id" not in expired
        assert (await core.status())["beliefs"] == before["beliefs"]
        assert (await core._db.get_expectation_state(core._scope))["pending"]
        await core.process(observation("rain", resolves="lab.cloud"))
        observed = (await core.status())["beliefs"]
        clock.advance(minutes=1)
        final = (await step(core, "resolve"))["opportunity"]
        assert final["status"] == "confirmed" and final["outcome_event_id"] == "rain"
        assert (await step(core, "after"))["opportunity"]["status"] == "idle"
        assert not await core._db.search_state()
        assert (await core.status())["beliefs"] == observed
        assert observed["lab.cloud"]["positive"] == 1
        assert "Пример" not in json.dumps([first, found, final], ensure_ascii=False)


async def test_wait_for_readiness_then_withdraw_availability(tmp_path):
    clock = start()
    async with AutonomousCore(tmp_path / "energy.db", clock=clock) as core:
        await prepare(core, clock)
        await core.process(signal("open"))
        saved = await core._db.load_fast_state(core._scope)
        saved["state"]["energy"] = 0.2
        await core._db.save_fast_state_atomic(core._scope, saved)
        wait = (await step(core, "rest"))["opportunity"]
        assert wait["reason"] == "low_readiness" and not wait["searches"]
        saved["state"]["energy"] = 0.8
        await core._db.save_fast_state_atomic(core._scope, saved)
        clock.advance(minutes=1)
        assert (await step(core, "ready"))["opportunity"]["status"] == "found"
        await core.process(signal("lost", available=False))
        clock.advance(minutes=1)
        lost = (await step(core, "lost-tick"))["opportunity"]
        assert lost["reason"] == "unavailable" and "candidate_id" not in lost
        assert (await core._db.private_intentions())["lab.cloud"]["plan"]


@pytest.mark.parametrize("missing", ["cloud", "rain", None])
async def test_night_stops_search_but_retires_only_with_verified_outcome(tmp_path, missing):
    clock = start()
    async with AutonomousCore(tmp_path / "night.db", clock=clock) as core:
        await prepare(core, clock)
        clock.advance(hours=13)
        assert (await step(core, "night"))["opportunity"]["reason"] == "night"
        await core.process(observation("rain", resolves="lab.cloud"))
        if missing:
            async with core._db.turn():
                await core._db._run(lambda db: db.execute(
                    "DELETE FROM autonomous_sources WHERE id=?", ("mock." + missing,)))
        closed = (await step(core, "late"))["opportunity"]
        assert closed["status"] == ("closed" if missing else "confirmed")
        assert ("outcome_event_id" in closed) == (missing is None)


async def test_unavailable_candidate_and_world_isolation(tmp_path):
    clock = start()
    async with AutonomousCore(tmp_path / "left.db", clock=clock) as core:
        await prepare(core, clock)
        await core.process(signal("open"))
        clock.advance(minutes=1)
        assert (await step(core, "found"))["opportunity"]["status"] == "found"
        async with core._db.turn():
            await core._db._run(lambda db: db.execute("DELETE FROM autonomous_sources WHERE id='mock.open'"))
        clock.advance(minutes=1)
        lost = (await step(core, "gone"))["opportunity"]
        assert lost["reason"] == "unavailable" and not lost.get("candidate_id")
    async with AutonomousCore(tmp_path / "right.db", clock=clock) as other:
        with pytest.raises(ValueError):
            await other.process(signal("open"))
        assert (await other.status())["events"] == 0
        await prepare(other, clock)
        assert (await step(other, "first"))["opportunity"]["reason"] == "no_match"


async def test_rollback_and_legacy_wire_format(tmp_path, monkeypatch):
    clock = start()
    async with AutonomousCore(tmp_path / "checkpoint.db", clock=clock) as core:
        await prepare(core, clock)
        original = await core.memory("mock.cloud")
        assert "availability" not in original["original"]
        with pytest.raises(ValueError):
            await core.process({**signal("invalid"), "resolves": "lab.cloud"})
        assert (await core._db.get_expectation_state(core._scope))["pending"]
        loop = Scheduler(core)
        await loop.begin(60, "UTC")

        async def fail(*args):
            raise sqlite3.OperationalError("cannot commit tick")

        with monkeypatch.context() as patch:
            patch.setattr(core._db, "log_tick", fail)
            with pytest.raises(sqlite3.OperationalError):
                await loop.step()
        assert not await core._db.search_state()
        assert (await loop.step())["opportunity"]["searches"] == 1
        html = render(await loop.view())
        assert "Поиск возможности" in html and "Пример для" not in html
        await loop.finish()


async def test_multiple_intentions_share_one_search_slot(tmp_path):
    clock = start()
    async with AutonomousCore(tmp_path / "parallel.db", clock=clock) as core:
        await prepare(core, clock)
        await prepare(core, clock, "wind")
        await core.process(signal("visible"))
        await core.process(signal("flag", "wind"))
        for uid in ("one", "two"):
            clock.advance(minutes=1)
            topics = (await step(core, uid))["opportunity"]["topics"]
            assert len(topics) == 2 and sum(r["changed"] for r in topics) == 1
        assert {r["candidate_id"] for r in topics} == {"mock.visible", "mock.flag"}
        await core.process(observation("rain", resolves="lab.cloud"))
        clock.advance(minutes=1)
        topics = (await step(core, "end"))["opportunity"]["topics"]
        assert {r["expectation_id"]: r["status"] for r in topics} == {"lab.cloud": "confirmed", "lab.wind": "found"}
