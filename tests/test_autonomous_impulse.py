"""Control the observed event, the quiet retrieval and the internal state independently."""
import json
import sqlite3
from datetime import UTC, datetime

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.panel import render
from kristina_brain.clock import FixedClock


def start():
    return FixedClock(datetime(2026, 12, 25, 10, tzinfo=UTC))


async def observe(core, key="lab.rain"):
    return await core.process(dict(type="lab_observation", id="sky", text="Собираются тучи.",
                                   reaction="curiosity", intensity=0.7, expectation=key))


async def mood(core, **changes):
    saved = await core._db.load_fast_state(core._scope)
    saved["state"].update(changes)
    await core._db.save_fast_state_atomic(core._scope, saved)


async def tick(core, uid):
    return await core.process(dict(id=uid, type="tick"))


@pytest.mark.parametrize(("changes", "expected"), [
    ({}, "wish"), ({"energy": 0.25, "anxiety": 0.8}, "hold"), ({"curiosity": 0.10}, "release"),
])
async def test_same_open_observation_can_lead_to_three_choices(tmp_path, changes, expected):
    clock = start()
    async with AutonomousCore(tmp_path / "world.db", clock=clock) as core:
        await observe(core)
        original = await core.memory("mock.sky")
        assert (await tick(core, "early"))["impulse"]["status"] == "defer"
        clock.advance(hours=1)
        await mood(core, **changes)
        row = await tick(core, "first")
        assert row["synaptic"]["selected"]["source_id"] == "mock.sky"
        impulse = row["impulse"]
        assert impulse["status"] == expected and impulse["changed"]
        assert impulse["recalled_seq"] is None and impulse["expectation_id"] == "lab.rain"
        assert impulse["evaluations"] == 1 and not row["sent"]
        assert (await tick(core, "first"))["duplicate"]
        second = await tick(core, "second")
        assert second["impulse"] == {**impulse, "changed": False}
        assert second["working"] == 0
        assert (await core.memory("mock.sky")) == original
        state = await core._db.get_expectation_state(core._scope)
        assert len(state["pending"]) == 1 and not state["beliefs"] and not state.get("private_desires")
        assert not (await core.status())["awaiting"]
        assert "Собираются тучи" not in json.dumps(row, ensure_ascii=False)
        assert not await core._db._run(lambda db: db.execute("SELECT 1 FROM brain_durable_intentions").fetchone())


async def test_hold_can_change_only_after_rest_and_a_material_shift(tmp_path):
    clock = start()
    async with AutonomousCore(tmp_path / "defer.db", clock=clock) as core:
        await observe(core)
        clock.advance(hours=1)
        await mood(core, energy=0.25, anxiety=0.8)
        assert (await tick(core, "a"))["impulse"]["status"] == "hold"
        clock.advance(minutes=16)
        assert not (await tick(core, "b"))["impulse"]["changed"]
        await mood(core, curiosity=0.9, energy=0.9, anxiety=0.1)
        row = await tick(core, "c")
        assert not row["working"]
        assert row["impulse"]["status"] == "wish" and row["impulse"]["evaluations"] == 2
        await core.process(dict(type="lab_observation", id="rain", text="Пошёл дождь.",
                                reaction="neutral", intensity=0.0, resolves="lab.rain"))
        clock.advance(hours=13)
        night = await tick(core, "night")
        assert night["night"] and night["impulse"]["status"] == "closed"
        assert night["impulse"]["reason"] == "resolved" and await core._db.impulse_state() == {}


async def legacy_world(path, clock):
    async with AutonomousCore(path, clock=clock) as core:
        await observe(core)
        clock.advance(hours=1)
        loop = Scheduler(core)
        await loop.begin(60, "UTC")
        first = await loop.step()
        assert first["synaptic"]["selected"]["source_id"] == "mock.sky"
        await loop.finish()
    # Reconstruct the stage 03 wire format only. The selected source and checkpoint are real.
    first.pop("impulse")
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE autonomous_impulses")
        db.execute("UPDATE autonomous_ticks SET data=? WHERE seq=1", (json.dumps(first),))
    clock.advance(minutes=1)


async def test_upgrade_consumes_provenance_once_and_rolls_back_on_failure(tmp_path, monkeypatch):
    path, clock = tmp_path / "old.db", start()
    await legacy_world(path, clock)
    async with AutonomousCore(path, clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "UTC")

        async def fail(*args):
            raise sqlite3.OperationalError("write failed")

        with monkeypatch.context() as patch:
            patch.setattr(core._db, "log_tick", fail)
            with pytest.raises(sqlite3.OperationalError):
                await loop.step()
        assert await core._db.impulse_state() is None
        row = await loop.step()
        assert row["seq"] == 2 and row["working"] == 0
        impulse = row["impulse"]
        assert impulse["status"] == "wish" and impulse["recalled_seq"] == 1
        assert impulse["evaluated_at"] > impulse["recalled_at"]
        html = render(await loop.view())
        assert "Извлечение на такте 1" in html and "Собираются тучи" not in html
        await loop.finish()
    clock.advance(minutes=1)
    async with AutonomousCore(path, clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "UTC")
        assert (await loop.step())["impulse"] == {**impulse, "changed": False}
        await loop.finish()


@pytest.mark.parametrize("case", ["no_tick", "partial", "replaced", "missing_original", "unlinked", "expired"])
async def test_no_desire_from_an_unverified_legacy_choice(tmp_path, case):
    path, clock = tmp_path / "invalid.db", start()
    await legacy_world(path, clock)
    with sqlite3.connect(path) as db:
        if case == "no_tick":
            db.execute("DELETE FROM autonomous_ticks")
        elif case == "partial":
            db.execute("UPDATE autonomous_ticks SET data=json_set(data,'$.synaptic.status','partial')")
        elif case == "replaced":
            db.execute("UPDATE brain_expectation_states SET state_json=json_set(state_json,"
                       "'$.pending[0].expectation_id','lab.other'),rev=rev+1")
        elif case == "missing_original":
            db.execute("DELETE FROM autonomous_sources")
        elif case == "unlinked":
            db.execute("DELETE FROM autonomous_attention")
        elif case == "expired":
            clock.advance(hours=24)
    async with AutonomousCore(path, clock=clock) as core:
        if case == "unlinked":
            # Missing attention checkpoint permits a real new recall. Prevent one in this control.
            await mood(core, energy=0.01)
        row = await tick(core, "after")
        assert row["impulse"]["status"] in ("idle", "defer")
        assert not await core._db.impulse_state()
