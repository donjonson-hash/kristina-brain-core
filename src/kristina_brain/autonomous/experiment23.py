"""Remove a neutral pair before its first choice. No search instruction or target is supplied."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment21 import OBJECTS, prepare
from .live import Scheduler

Row = dict[str, Any]
CASES = ("original", "swapped", "balanced", "weak", "no_trace", "visible", "reappeared", "depleted", "continuous")


def absence(uid: str = "empty23", available: bool = False) -> Row:
    return dict(id=uid, type="lab_observation", text="Состояние сцены.", reaction="neutral", intensity=0.0,
                availability=dict(event_id="table23", available=available))


async def arrange(core: AutonomousCore, clock: FixedClock, case: str) -> None:
    for subject, place in zip(OBJECTS, ("drawer", "shelf"), strict=True):
        event: Row = dict(id=f"early23-{subject}", type="lab_observation", text="Предмет.", objects=[subject])
        if case != "no_trace":
            event["place"] = place
        await core.process(event)
    await prepare(core, clock, case if case in ("swapped", "balanced") else "original",
                  curiosity_intensity=0.2 if case == "weak" else 1.0)
    await core.process(dict(id="table23", type="lab_observation", text="Предметы на столе.",
                            objects=list(OBJECTS), place="table"))
    if case != "visible":
        await core.process(absence())


async def trial(path: Path, start: datetime, case: str) -> Row:
    clock = FixedClock(start)
    async with AutonomousCore(path, clock=clock) as core:
        await arrange(core, clock, case)
        removed = clock.now_utc()
        initial = await core._db.totals()
    trace: list[Row] = []
    current: Row | None = None
    minutes = range(76) if case == "continuous" else (0, 59, 60, 61, 62, 63, 75)
    for minute in minutes:
        clock.set_utc(removed + timedelta(minutes=minute))
        async with AutonomousCore(path, clock=clock) as core:
            if trace and trace[-1]["status"] == "planned":
                if case == "reappeared":
                    await core.process(absence("returned23", True))
                if case == "depleted":
                    # Controlled reserve shock only in this disposable branch, before execution.
                    async with core._db.turn():
                        state = await core._brain.homeostasis.load_state(core._scope)
                        state.energy.v_cognitive = 0.2
                        await core._brain.homeostasis.save_state(core._scope, state)
            tick = await Scheduler(core).step()
            if not tick or tick["sent"]:
                raise RuntimeError("Expected a private heartbeat")
            trace.append(dict(minute=minute, reserve=tick["rails"]["v_cognitive"], sent=tick["sent"],
                              **tick["object_search"]))
            if tick["object_search"]["status"] == "planned":
                current = {k: tick[k] for k in ("emotions", "modes", "rails", "night")}
    async with AutonomousCore(path, clock=clock) as reopened:
        totals = await reopened._db.totals()
        scene = await reopened._db.object_scene("table23")
        if not scene or (case != "visible" and scene["decision"]):
            raise RuntimeError("A visible-object choice leaked into an absence trial")
    return dict(case=case, trace=trace, current=current, new_events=totals["events"] - initial["events"])


async def compare(base: Path, start: datetime) -> list[Row]:
    rows = []
    with TemporaryDirectory() as tmp:
        for case in CASES:
            path = Path(tmp) / f"{case}.db"
            with closing(sqlite3.connect(base.resolve().as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(path)) as dst:
                src.backup(dst)
            rows.append(await trial(path, start, case))
    if rows[0]["current"] != rows[1]["current"]:
        raise RuntimeError("State mismatch in matched worlds")
    return rows


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.db"
        start = datetime(2026, 1, 1, 14, tzinfo=UTC)
        async with AutonomousCore(base, clock=FixedClock(start)) as core:
            await Scheduler(core).begin(60, "UTC")
        return await compare(base, start)
