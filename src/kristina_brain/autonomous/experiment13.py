"""Paired worlds. The laboratory changes the response pattern only after committing the hypothesis."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .anticipation import latest_anticipation
from .experiment09 import contact
from .experiment12 import present
from .live import Scheduler

Row = dict[str, Any]
PATTERN = "AB" + "ABBA" * 5


def _rest(case: str, kind: str) -> int:
    if case == "rest":
        return 180 if kind == "A" else 720
    return 269


def _delay(case: str, kind: str) -> int:
    if case == "pause":
        return 35 if kind == "A" else 60
    return 1


async def prepare(path: Path, start: datetime, case: str) -> tuple[datetime, Row]:
    clock = FixedClock(start)
    async with AutonomousCore(path, clock=clock) as core:
        for index, kind in enumerate(PATTERN[:11], 1):
            if index > 1:
                clock.advance(minutes=_rest(case, kind))
            uid = f"exp13-{index}"
            forecast = await present(core, uid)
            if index == 11:
                return clock.now_utc(), forecast
            clock.advance(minutes=_delay(case, kind))
            await core.process(contact(uid, 1 if kind == "A" else 3))
    raise RuntimeError("Missing trial")


async def trial(path: Path, at: datetime, case: str, reverse: bool, scheduled: bool) -> Row:
    clock = FixedClock(at)
    steps = []
    async with AutonomousCore(path, clock=clock) as core:
        loop = Scheduler(core)
        if scheduled and not (await core.status())["runtime"].get("running"):
            await loop.begin(60, "UTC")
        for i, kind in enumerate(PATTERN[10:19], 11):
            uid = f"exp13-{i}"
            if i > 11:
                clock.advance(minutes=_rest(case, kind))
                await present(core, uid)
            delay = _delay(case, kind)
            clock.advance(minutes=delay)
            slept = None
            if scheduled:
                tick = await loop.step()
                if not tick or tick["sent"]:
                    raise RuntimeError("Missing private heartbeat")
                slept = tick["sleep"]
                view = tick["anticipation"]
            else:
                night = (await core._brain.emotions.get_emotional_state(core._scope))["is_night"]
                async with core._db.read_snapshot():
                    view = await latest_anticipation(core._db, clock.now_utc(), night=night)
            if view.get("review"):
                raise RuntimeError("A result cannot precede its forecast")
            turns = 3 if (kind == "B") != reverse else 1
            result = await core.process(contact(uid, turns))
            review = result["review"]
            steps.append(dict(encounter=i, minutes=delay, turns=turns, selection=view["selection"],
                              sleep=slept, decision=view["current_decision"],
                              discovery=view["discovery"], actual=review["actual"],
                              comparison=review.get("discovery_score")))
    return dict(case=case, reverse=reverse, scheduled=scheduled, steps=steps)


async def compare(path: Path, start: datetime, case: str) -> list[Row]:
    at, forecast = await prepare(path, start, case)
    rows = []
    for reverse, scheduled in ((False, False), (True, False), (False, True)):
        with TemporaryDirectory() as tmp:
            copy = Path(tmp) / "branch.db"
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(copy)) as dst:
                src.backup(dst)
            row = await trial(copy, at, case, reverse, scheduled)
            row["initial"] = next(iter(forecast["periods"].values()))["discovery"]
            rows.append(row)
    return rows


async def experiment() -> list[Row]:
    rows = []
    with TemporaryDirectory() as folder:
        for case in ("pause", "rest"):
            rows.extend(await compare(Path(folder) / f"{case}.db", datetime(2026, 12, 26, 9, tzinfo=UTC), case))
    return rows
