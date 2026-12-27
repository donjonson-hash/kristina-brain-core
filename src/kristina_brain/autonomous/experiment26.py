"""One unresolved search, one silent interval, and independent continuations without prompts."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment24 import _copy, baseline, environment
from .live import Scheduler

Row = dict[str, Any]
CASES = ("shelf", "drawer", "empty", "recovering", "low_reserve", "delayed", "faded", "expired", "other_room")


async def prepare(path: Path, start: datetime) -> tuple[datetime, int]:
    clock = FixedClock(await baseline(path, start))
    async with AutonomousCore(path, clock=clock, room=environment("empty")) as core:
        scheduler = Scheduler(core)
        count = (await core._db.totals())["events"]
        for _ in range(8):
            clock.advance(minutes=1)
            tick = await scheduler.step()
            if not tick or tick["sent"]:
                raise RuntimeError("Expected a private heartbeat")
            if tick["retry"]["status"] == "pending":
                break
        else:
            raise RuntimeError("Expected a saved intention after two misses")
        at = clock.now_utc()
        for _ in range(59):
            clock.advance(minutes=1)
            tick = await scheduler.step()
            if not tick or tick["sent"] or tick["retry"]["status"] != "pending" or tick["retry"]["debited"]:
                raise RuntimeError("Unexpected action before the end of the quiet interval")
        if (await core._db.totals())["events"] != count:
            raise RuntimeError("Input during the quiet interval")
        return at, count


async def trial(path: Path, at: datetime, count: int, case: str) -> Row:
    room = environment({"empty": "empty", "drawer": "remembered", "recovering": "remembered"}.get(case, "moved"))
    if case == "other_room":
        room = room.model_copy(update={"room_id": "other26"})
    minutes = [60, 61, 62, 63, 64, 65, 180]
    if case == "delayed":
        minutes = list(range(300, 308))
    if case == "faded":
        minutes = list(range(360, 366))
    if case == "recovering":
        minutes = list(range(60, 71))
    if case == "expired":
        minutes = [1440, 1441]
    if case == "low_reserve":
        minutes = [60, 61, 62, 1440]
    trace = []
    for minute in minutes:
        clock = FixedClock(at + timedelta(minutes=minute))
        async with AutonomousCore(path, clock=clock, room=room) as core:
            if case in ("low_reserve", "recovering") and minute == 60:
                # A controlled shock to the disposable copy, never to the live world.
                async with core._db.turn():
                    budget = await core._brain.homeostasis.load_state(core._scope)
                    budget.energy.v_cognitive = 0.2 if case == "low_reserve" else 0.345
                    await core._brain.homeostasis.save_state(core._scope, budget)
            tick = await Scheduler(core).step()
            if not tick or tick["sent"] or tick["object_search"]["debited"] or tick["inspection"]["debited"]:
                raise RuntimeError("Unexpected action or repeated original debit")
            trace.append(dict(minute=minute, reserve=tick["rails"]["v_cognitive"], **tick["retry"]))
            events = (await core._db.totals())["events"] - count
            if events:
                raise RuntimeError("External reminder entered the experiment")
    return dict(case=case, new_events=events, trace=trace)


async def compare(base: Path, start: datetime) -> list[Row]:
    rows = []
    with TemporaryDirectory() as tmp:
        shared = Path(tmp) / "shared.db"
        _copy(base, shared)
        at, count = await prepare(shared, start)
        for case in CASES:
            path = Path(tmp) / f"{case}.db"
            _copy(shared, path)
            rows.append(await trial(path, at, count, case))
        if not rows[0]["trace"][0] == rows[1]["trace"][0] == rows[2]["trace"][0]:
            raise RuntimeError("The unseen layout influenced the plan")
    return rows


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.db"
        start = datetime(2026, 1, 1, 14, tzinfo=UTC)
        async with AutonomousCore(base, clock=FixedClock(start)) as core:
            await Scheduler(core).begin(60, "UTC")
        return await compare(base, start)
