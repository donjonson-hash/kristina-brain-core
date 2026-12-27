"""Exercise real SQLite, Core and wake/sleep, without waiting for wall-time nights."""

from datetime import UTC, datetime

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler, owner, serve
from kristina_brain.clock import FixedClock

ZONE = "Asia/Colombo"


async def test_local_day_sleep_wake_and_memory_survive_restart(tmp_path):
    # 22:45 in Colombo. Advance in 15-minute increments across a full local day.
    clock = FixedClock(datetime(2026, 12, 25, 17, 15, tzinfo=UTC))
    path = tmp_path / "day.db"
    samples = []
    for session in range(2):
        async with AutonomousCore(path, clock=clock) as core:
            scheduler = Scheduler(core)
            if not session:
                await core.process(dict(type="example", id="prior", action="nod", effect="seen"))
                trial = await core.process(dict(type="encounter", id="first", samples=["center"] * 4))
                before = await core.memory(trial["source_id"])
            await scheduler.begin(900, ZONE)
            for _ in range(48):
                row = await scheduler.step()
                assert row and not row["sent"]
                samples.append(row)
                clock.advance(minutes=15)
            state = await scheduler.view()
            assert state["awaiting"]["command_id"] == trial["receipt"]["command_id"]
            assert (await core.memory(trial["source_id"]))["original"] == before["original"]
            await scheduler.finish()
    assert state["ticks"] == 96 and state["missed"] == 0 and state["sessions"] == 2
    assert len(state["history"]) == 60 and state["history"][0]["seq"] == 37
    assert sum(x["night"] for x in samples) == 32
    assert not samples[0]["night"] and samples[1]["night"] and not samples[33]["night"]
    assert samples[1]["sleep"] and state["sleeps"] == 1 and samples[-1]["sleep_epoch"] == 1
    assert samples[32]["emotions"]["energy"] < samples[0]["emotions"]["energy"]
    assert samples[-1]["emotions"]["energy"] > samples[32]["emotions"]["energy"]
    assert len(samples[-1]["modes"]) == 12 and len(samples[-1]["emotions"]) == 7
    assert state["events"] == 2 and state["sources"] == 6


async def test_no_duplicate_on_reopen_no_fictional_sleep_after_gap(tmp_path):
    path = tmp_path / "gap.db"
    clock = FixedClock(datetime(2026, 12, 25, 17, 29, tzinfo=UTC))
    async with AutonomousCore(path, clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, ZONE)
        assert (await loop.step())["seq"] == 1
        # Deliberately omit finish, as after an unclean termination.
    async with AutonomousCore(path, clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, ZONE)
        assert await loop.step() is None
        clock.advance(hours=9)
        row = await loop.step()
        assert row["seq"] == 2 and row["missed"] == 539
        assert not row["night"] and not row["sleep"]
        state = await loop.view()
        assert state["interruptions"] == 1 and state["sleeps"] == 0 and state["events"] == 0
        clock.advance(minutes=-2)
        assert await loop.step() is None
        await loop.finish()


async def test_failed_checkpoint_does_not_consume_sleep(tmp_path, monkeypatch):
    clock = FixedClock(datetime(2026, 12, 25, 17, 30, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "night.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, ZONE)

        async def fail(*args, **kwargs):
            raise OSError("disk full")

        with monkeypatch.context() as patch:
            patch.setattr(loop.db, "save_runtime", fail)
            with pytest.raises(OSError, match="disk full"):
                await loop.step()
        assert (await loop.view())["history"] == []
        retried = await loop.step()
        assert retried["seq"] == 1 and retried["sleep_epoch"] == 1 and retried["sleep"]
        await loop.finish()


async def test_concurrent_input_keeps_one_clock_and_reopens_with_local_time(tmp_path):
    clock = FixedClock(datetime(2026, 12, 25, 17, 31, tzinfo=UTC))
    path = tmp_path / "concurrent.db"
    async with AutonomousCore(path, clock=clock) as service, AutonomousCore(path, clock=clock) as other:
        loop = Scheduler(service)
        await loop.begin(60, ZONE)
        with pytest.raises(ValueError, match="owns the clock"):
            await other.process({"type": "tick", "id": "tick"})
        await other.process({"type": "encounter", "id": "lost", "samples": ["absent"] * 4})
        assert (await loop.step())["night"]
        assert (await loop.view())["events"] == 1
        await other._db.request_stop()
        clock.advance(minutes=1)
        assert await loop.step() is None
        await loop.finish()
    async with AutonomousCore(path, clock=clock) as core:
        assert (await core.process({"type": "tick", "id": "tick"}))["night"]


async def test_one_writer_panel_and_graceful_stop(tmp_path):
    path = tmp_path / "run.db"
    panel = tmp_path / "panel.html"
    with owner(path), pytest.raises(ValueError, match="already owns"):
        await serve(path, panel, 60, ZONE, limit=1)
    await serve(path, panel, 60, ZONE, limit=1)
    async with AutonomousCore(path) as core:
        state = await Scheduler(core).view()
        assert state["ticks"] == 1 and not state["running"]
        html = panel.read_text()
        assert 'data-live="0"' in html and "Остановлено" in html and "Asia/Colombo" in html
        assert "http://" not in html and "https://" not in html
