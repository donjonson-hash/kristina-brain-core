"""Branch only after the scheduler has committed its evening prediction."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment09 import contact
from .experiment12 import present
from .live import Scheduler

Row = dict[str, Any]
HOUR = timedelta(hours=1)
CASES = ("quiet", "load", "closed", "replaced", "unavailable", "missed")


async def _beat(loop: Scheduler, clock: FixedClock, at: datetime) -> Row:
    clock.set_utc(at)
    tick = await loop.step()
    if not tick or tick["sent"]:
        raise RuntimeError("Expected one private heartbeat")
    return tick


async def prepare(path: Path, start: datetime, zone: str) -> Row:
    """Train from three complete nights. Use real measured contacts, no state injection."""
    clock = FixedClock(start - HOUR)
    nights = []
    async with AutonomousCore(path, clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(3600, zone)
        for day in range(4):
            evening = start + timedelta(days=day)
            await _beat(loop, clock, evening - HOUR)
            for index in range(6):
                uid = f"exp15-{day}-{index}"
                clock.set_utc(evening - timedelta(minutes=2 * (6 - index)))
                await present(core, uid)
                clock.advance(minutes=1)
                await core.process(contact(uid, 1))
            clock.set_utc(evening)
            await present(core, f"exp15-probe-{day}")
            issue = (await _beat(loop, clock, evening))["outlook"]
            if day == 3:
                break
            for h in range(1, 23):
                tick = await _beat(loop, clock, evening + h * HOUR)
                if h == 9:
                    nights.append(dict(before=issue["before"], wake=tick["outlook"]))
        await loop.finish()
    return dict(training=nights, forecast=issue)


async def trial(path: Path, evening: datetime, zone: str, case: str) -> Row:
    clock = FixedClock(evening + HOUR)
    async with AutonomousCore(path, clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(3600, zone)
        frozen = (await core._db.runtime())["outlook"]
        if case != "missed":
            for h in range(1, 9):
                await _beat(loop, clock, evening + h * HOUR)
        clock.set_utc(evening + 9 * HOUR - timedelta(minutes=1))
        if case == "load":
            for i in range(18):
                await core.process(dict(id=f"exp15-load-{i}", type="lab_observation", text="Фоновое событие.", reaction="neutral", intensity=0.0))
        elif case == "closed":
            await core.process(contact("exp15-probe-3", 1))
        elif case == "unavailable":
            await core.process(dict(id="exp15-gone", type="lab_observation", text="Письмо убрали.",
                                    reaction="neutral", intensity=0.0,
                                    availability=dict(event_id="exp15-probe-3", available=False)))
        elif case == "replaced":
            await core.process(dict(id="exp15-other", type="lab_observation", text="Новая сцена.",
                                    objects=["letter", "book"]))
        tick = await _beat(loop, clock, evening + 9 * HOUR)
        result = tick["outlook"]
        if result["status"] == "reviewed" and any(result[k] != frozen[k] for k in ("at", "before", "predicted")):
            raise RuntimeError("Evening prediction changed during replay")
        samples = len((await core._db.outlook())["history"])
        await loop.finish()
        return dict(case=case, result=result, samples_after=samples)


async def compare(path: Path, start: datetime, zone: str) -> Row:
    study = await prepare(path, start, zone)
    branches = []
    with TemporaryDirectory() as tmp:
        for case in CASES:
            branch = Path(tmp) / f"{case}.db"
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(branch)) as dst:
                src.backup(dst)
            branches.append(await trial(branch, start + timedelta(days=3), zone, case))
    return dict(**study, branches=branches)


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        return [await compare(Path(tmp) / "study.db", datetime(2026, 1, 1, 22, tzinfo=UTC), "UTC")]
