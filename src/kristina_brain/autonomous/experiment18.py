"""Matched schedules for timing relative to consolidation and time since the last event."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment15 import HOUR, _beat
from .experiment17 import _evening, _events
from .live import Scheduler

Row = dict[str, Any]
MINUTE = timedelta(minutes=1)
Schedule = tuple[int, int, int]  # minutes from 22:00 to input, consolidation and review
CASES = ("phase", "age")
# Branch only after training and prospective checks. Vary the clock and the interval separately.
PROBES: dict[str, tuple[Schedule, ...]] = {
    "phase": ((80, 60, 540), (80, 100, 540), (80, 60, 590), (80, 100, 590),
              (59, 60, 540), (61, 60, 540), (539, 60, 540)),
    "age": ((260, 60, 540), (260, 60, 590), (280, 60, 560), (230, 60, 560),
            (260, 60, 560), (260, 60, 570), (260, 60, 580)),
}


def _schedule(case: str, day: int) -> Schedule:
    alternate = day >= 4 and day % 3 == 1
    if case == "phase":
        return 80, 60 if alternate else 100, 590 if day % 2 else 540
    return 260, 60, 540 if alternate else 590


async def _night(loop: Scheduler, clock: FixedClock, evening: datetime, day: int, count: int, times: Schedule) -> Row:
    when, consolidation, review = (evening + n * MINUTE for n in times)
    if when < consolidation:
        await _events(loop, clock, when, f"timing18-{day}", count)
    sleep = await _beat(loop, clock, consolidation)
    if not sleep["sleep"]:
        raise RuntimeError("No confirmed consolidation at the assigned tick")
    if when >= consolidation:
        await _events(loop, clock, when, f"timing18-{day}", count)
    wake = (await _beat(loop, clock, review))["outlook"]
    if day > 3:
        features = wake["timing"]
        if (features["observations"] != count or features["after_sleep"] != (count if when >= consolidation else 0)
                or features["age_minutes"] != times[2] - times[0]):
            raise RuntimeError("Recorded timing differs from the actual schedule")
    return dict(night=day, event=when.strftime("%H:%M"), sleep=consolidation.strftime("%H:%M"),
                wake=review.strftime("%H:%M"), result=wake)


async def compare(path: Path, start: datetime, zone: str, case: str) -> Row:
    count = 8 if case == "phase" else 3
    clock = FixedClock(start - 14 * HOUR)
    trace = []
    async with AutonomousCore(path, clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(3600, zone)
        for day in range(1, 17):
            evening = start + timedelta(days=day - 1)
            await _evening(loop, clock, evening, day)
            row = await _night(loop, clock, evening, day, count, _schedule(case, day))
            if day > 3:
                trace.append(row)
        evening = start + timedelta(days=16)
        frozen = await _evening(loop, clock, evening, 17)
        await loop.finish()
    trials = []
    with TemporaryDirectory() as tmp:
        for index, times in enumerate(PROBES[case]):
            branch = Path(tmp) / f"{index}.db"
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(branch)) as dst:
                src.backup(dst)
            clock = FixedClock(evening)
            async with AutonomousCore(branch, clock=clock) as core:
                loop = Scheduler(core)
                await loop.begin(3600, zone)
                if (await core._db.runtime())["outlook"] != frozen:
                    raise RuntimeError("All branches must start with the same saved forecast")
                trials.append(await _night(loop, clock, evening, 17, count, times))
                await loop.finish()
    return dict(case=case, count=count, trace=trace, forecast=frozen, trials=trials)


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        return [await compare(Path(tmp) / f"{case}.db", datetime(2026, 1, 1, 22, tzinfo=UTC), "UTC", case)
                for case in CASES]
