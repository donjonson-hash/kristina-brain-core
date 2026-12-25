"""Match the first 29 encounters, then vary delay and include a zero-turn control."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment09 import contact
from .live import Scheduler

Row = dict[str, Any]
DELAYS = (1, 60, 720)


async def present(core: AutonomousCore, uid: str) -> Row:
    scene = dict(id=uid, type="lab_observation", text="На столе письмо.", objects=["letter"])
    forecast: Row = (await core.process(scene))["anticipation"]
    return forecast


async def prepare(path: Path, start: datetime) -> tuple[datetime, Row, list[Row]]:
    """Use a disposable world. Save both estimates before splitting it into branches."""
    clock = FixedClock(start)
    trace = []
    async with AutonomousCore(path, clock=clock) as core:
        for number, delay in enumerate([1] * 8 + [720, 1, 1] * 7, 1):
            uid = f"exp12-{number}"
            f = await present(core, uid)
            clock.advance(minutes=delay)
            result = await core.process(contact(uid, 1))
            trace.append(dict(encounter=number, minutes=delay, status=f.get("calibration", {}).get("status"),
                              offsets={k: b.get("calibration", {}).get("offset") for k, b in f.get("periods", {}).items()},
                              score=result.get("review", {}).get("period_score")))
            clock.advance(minutes=269)
        forecast = await present(core, "exp12-probe")
    return clock.now_utc(), forecast, trace


async def trial(path: Path, at: datetime, minutes: int, turns: int) -> Row:
    clock = FixedClock(at)
    ticks = []
    async with AutonomousCore(path, clock=clock) as core:
        loop = Scheduler(core)
        if not (await core.status())["runtime"].get("running"):
            await loop.begin(60, "UTC")
        prior = 0
        for delay in DELAYS:
            if delay > minutes:
                break
            clock.advance(minutes=delay - prior)
            prior = delay
            tick = await loop.step()
            if not tick or tick["sent"] or tick["anticipation"].get("review"):
                raise RuntimeError("Expected a private choice before the reply")
            ticks.append(tick["anticipation"]["selection"])
        outcome = await core.process(contact("exp12-probe", turns))
        clock.advance(minutes=269)
        again = await present(core, "exp12-return")
        clock.advance(minutes=1)
        back = await loop.step()
        if not back or back["sent"]:
            raise RuntimeError("Expected a private return to the short interval")
        return dict(minutes=minutes, turns=turns, ticks=ticks, review=outcome["review"],
                    next_offsets={k: b.get("calibration", {}).get("offset") for k, b in again["periods"].items()},
                    returned=back["anticipation"]["selection"])


async def compare(path: Path, start: datetime) -> list[Row]:
    at, forecast, trace = await prepare(path, start)
    rows = []
    for delay, turns in ((1, 1), (60, 1), (720, 1), (720, 0)):
        with TemporaryDirectory() as tmp:
            copy = Path(tmp) / "branch.db"
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(copy)) as dst:
                src.backup(dst)
            rows.append(await trial(copy, at, delay, turns))
    return [dict(forecast=forecast, history=trace), *rows]


async def experiment() -> list[Row]:
    with TemporaryDirectory() as folder:
        return await compare(Path(folder) / "shared.db", datetime(2026, 12, 26, 9, tzinfo=UTC))
