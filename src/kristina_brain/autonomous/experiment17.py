"""Discover a condition, test it on later nights, then branch from a single evening."""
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
from .experiment15 import HOUR, _beat
from .live import Scheduler

Row = dict[str, Any]
# Three warm-up pairs, eight observations for fitting, then five prospective checks.
NIGHTS = (0, 0, 0, 18, 0, 0, 18, 0, 0, 18, 0, 0, 18, 0, 0, 18)


async def _events(loop: Scheduler, clock: FixedClock, at: datetime, prefix: str, count: int) -> None:
    clock.set_utc(at)
    for i in range(count):
        await loop.core.process(dict(id=f"{prefix}-{i}", type="lab_observation", text="Фон.",
                                     reaction="neutral", intensity=0.0))


async def _evening(loop: Scheduler, clock: FixedClock, at: datetime, day: int) -> Row:
    # Same daytime activity regardless of the previous night. Never set internal state.
    await _events(loop, clock, at - 14 * HOUR, f"day17-{day}", 11)
    await _beat(loop, clock, at - 2 * HOUR)
    for i in range(2):
        clock.set_utc(at - timedelta(minutes=12 - 2 * i))
        uid = f"contact17-{day}-{i}"
        await present(loop.core, uid)
        clock.advance(minutes=1)
        await loop.core.process(contact(uid, 6))
    clock.set_utc(at)
    await present(loop.core, f"probe17-{day}")
    issue: Row = (await _beat(loop, clock, at))["outlook"]
    return issue


async def _wake(loop: Scheduler, clock: FixedClock, at: datetime, day: int, count: int, *, early: bool = False) -> Row:
    when = at + (1 if early else 9) * HOUR - timedelta(minutes=1)
    if early:
        await _events(loop, clock, when, f"night17-{day}", count)
    await _beat(loop, clock, at + HOUR)
    if not early:
        await _events(loop, clock, when, f"night17-{day}", count)
    result: Row = (await _beat(loop, clock, at + 9 * HOUR))["outlook"]
    return result


async def compare(path: Path, start: datetime, zone: str) -> Row:
    clock = FixedClock(start - 14 * HOUR)
    trace = []
    async with AutonomousCore(path, clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(3600, zone)
        for day, count in enumerate(NIGHTS, 1):
            at = start + timedelta(days=day - 1)
            issue = await _evening(loop, clock, at, day)
            result = await _wake(loop, clock, at, day, count)
            if "conditions" in issue:
                if result["conditions"] != issue["conditions"] or result["context_check"]["observations"] != count:
                    raise RuntimeError("The recorded conditions changed or the event count diverged")
                trace.append(dict(night=day, result=result))
        evening = start + timedelta(days=len(NIGHTS))
        frozen = await _evening(loop, clock, evening, len(NIGHTS) + 1)
        await loop.finish()
    trials = []
    with TemporaryDirectory() as tmp:
        # Withheld sweep, never pooled into the training set. Replay eight events
        # before consolidation as a matched timing control.
        for count, early in [(i, False) for i in range(19)] + [(8, True)]:
            branch = Path(tmp) / f"{count}-{early}.db"
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(branch)) as dst:
                src.backup(dst)
            clock = FixedClock(evening + HOUR)
            async with AutonomousCore(branch, clock=clock) as core:
                loop = Scheduler(core)
                await loop.begin(3600, zone)
                if (await core._db.runtime())["outlook"] != frozen:
                    raise RuntimeError("All branches must start with the same saved forecast")
                wake = await _wake(loop, clock, evening, len(NIGHTS) + 1, count, early=early)
                if wake["context_check"]["observations"] != count:
                    raise RuntimeError("Unexpected observation count")
                trials.append(dict(count=count, time="22:59" if early else "06:59", result=wake))
                await loop.finish()
    return dict(trace=trace, forecast=frozen, trials=trials)


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        return [await compare(Path(tmp) / "conditions.db", datetime(2026, 1, 1, 22, tzinfo=UTC), "UTC")]
