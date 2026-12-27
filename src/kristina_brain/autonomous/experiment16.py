"""Change only the availability of the subject during two challenging mornings."""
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
from .experiment15 import HOUR, _beat, prepare
from .live import Scheduler

Row = dict[str, Any]


async def _evening(loop: Scheduler, clock: FixedClock, at: datetime, day: int) -> str:
    for i in range(6):
        uid = f"exp16-{day}-{i}"
        clock.set_utc(at - timedelta(minutes=2 * (6 - i)))
        await present(loop.core, uid)
        clock.advance(minutes=1)
        await loop.core.process(contact(uid, 1))
    clock.set_utc(at)
    probe = f"exp16-probe-{day}"
    await present(loop.core, probe)
    await _beat(loop, clock, at)
    return probe


async def _series(path: Path, start: datetime, zone: str, days: range, visible: bool) -> list[Row]:
    first = start + days.start * 24 * HOUR
    # Day three already has a saved evening from prepare().
    clock = FixedClock(first + HOUR if days.start == 3 else first - timedelta(minutes=12))
    trace = []
    async with AutonomousCore(path, clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(3600, zone)
        for day in days:
            evening = start + day * 24 * HOUR
            probe = "exp15-probe-3" if day == 3 else await _evening(loop, clock, evening, day)
            frozen = (await core._db.runtime())["outlook"]
            for h in range(1, 9):
                await _beat(loop, clock, evening + h * HOUR)
            loaded = day in (5, 6)
            if loaded:
                clock.set_utc(evening + 9 * HOUR - timedelta(minutes=1))
                for i in range(18):
                    event: Row = dict(id=f"exp16-load-{day}-{i}", type="lab_observation",
                                      text="Фоновое событие.", reaction="neutral", intensity=0.0)
                    if i == 17:
                        event["availability"] = dict(event_id=probe, available=visible)
                    await core.process(event)
            wake = (await _beat(loop, clock, evening + 9 * HOUR))["outlook"]
            if wake["status"] != "reviewed" or any(
                wake.get(k) != frozen.get(k) for k in ("trust", "at", "before", "predicted", "revisit")
            ):
                raise RuntimeError("An evening assessment was lost or changed")
            trace.append(dict(night=day + 1, load=18 if loaded else 0, result=wake))
            if day < 9:
                for h in range(10, 24):
                    await _beat(loop, clock, evening + h * HOUR)
        await loop.finish()
    return trace


async def compare(path: Path, start: datetime, zone: str) -> Row:
    await prepare(path, start, zone)
    common = await _series(path, start, zone, range(3, 5), True)
    branches = {}
    with TemporaryDirectory() as tmp:
        for case, visible in (("observed", True), ("unavailable", False)):
            branch = Path(tmp) / f"{case}.db"
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(branch)) as dst:
                src.backup(dst)
            branches[case] = await _series(branch, start, zone, range(5, 10), visible)
    for left, right in zip(branches["observed"], branches["unavailable"], strict=True):
        a, b = left["result"], right["result"]
        if (any(a[k] != b[k] for k in ("at", "before", "predicted", "actual"))
                or any(a["choice"][k] != b["choice"][k] for k in ("evening", "predicted"))):
            raise RuntimeError("Unmatched state trajectories")
    return dict(common=common, **branches)


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        return [await compare(Path(tmp) / "trust.db", datetime(2026, 1, 1, 22, tzinfo=UTC), "UTC")]
