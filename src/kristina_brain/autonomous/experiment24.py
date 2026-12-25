"""Fork a single memory lookup before the room has revealed any of its contents."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment19 import _stimulus
from .experiment21 import OBJECTS, prepare
from .experiment23 import absence
from .live import Scheduler
from .room import VirtualRoom

Row = dict[str, Any]
LAYOUTS = {
    "remembered": (("letter",), ()),
    "empty": ((), ()),
    "moved": ((), ("letter",)),
    "unexpected": (("map",), ("letter",)),
    "familiar": (("book",), ("letter",)),
    "curious_map": (("map",), ("letter",)),
    "curious_book": (("book",), ("letter",)),
    "depleted": ((), ("letter",)),
}


def environment(case: str) -> VirtualRoom:
    drawer, shelf = LAYOUTS[case]
    return VirtualRoom(room_id="lab24", table=(), drawer=drawer, shelf=shelf)


async def baseline(path: Path, start: datetime, intensity: float = 0.65) -> datetime:
    clock = FixedClock(start)
    async with AutonomousCore(path, clock=clock) as core:
        for subject, place in zip(OBJECTS, ("drawer", "shelf"), strict=True):
            await core.process(dict(id=f"early24-{subject}", type="lab_observation",
                                    text="Предмет.", objects=[subject], place=place))
        await prepare(core, clock, "original")
        for i in range(2):
            await _stimulus(core, f"background24-{i}", "c", intensity)
        await core.process(dict(id="table23", type="lab_observation", text="Два предмета.",
                                objects=list(OBJECTS), place="table"))
        await core.process(absence())
        clock.advance(hours=1)
        loop = Scheduler(core)
        for _ in range(6):
            tick = await loop.step()
            if not tick or tick["sent"]:
                raise RuntimeError("Expected a private heartbeat")
            if tick["object_search"].get("reason") == "remembered_place":
                return clock.now_utc()
            clock.advance(minutes=1)
    raise RuntimeError("No verified memory to test")


async def trial(path: Path, at: datetime, case: str) -> Row:
    room = environment(case)
    trace = []
    for minute in range(1, 7):
        clock = FixedClock(at + timedelta(minutes=minute))
        async with AutonomousCore(path, clock=clock, room=room) as core:
            if case == "depleted" and minute == 3:
                async with core._db.turn():
                    budget = await core._brain.homeostasis.load_state(core._scope)
                    budget.energy.v_cognitive = 0.2
                    await core._brain.homeostasis.save_state(core._scope, budget)
            tick = await Scheduler(core).step()
            if not tick or tick["sent"] or tick["object_search"]["debited"]:
                raise RuntimeError("Unexpected external action or repeated lookup")
            trace.append(dict(minute=minute, reserve=tick["rails"]["v_cognitive"], **tick["inspection"]))
    return dict(case=case, trace=trace)


def _copy(base: Path, path: Path) -> None:
    with closing(sqlite3.connect(base.resolve().as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(path)) as dst:
        src.backup(dst)


async def compare(base: Path, start: datetime) -> list[Row]:
    rows: list[Row] = []
    with TemporaryDirectory() as tmp:
        for intensity in (0.65, 1.0):
            shared = Path(tmp) / f"history-{intensity}.db"
            _copy(base, shared)
            at = await baseline(shared, start, intensity)
            group: list[Row] = []
            for case in LAYOUTS:
                if case.startswith("curious_") != (intensity == 1.0):
                    continue
                path = Path(tmp) / f"{case}.db"
                _copy(shared, path)
                group.append(dict(await trial(path, at, case), intensity=intensity))
            if any(row["trace"][0] != group[0]["trace"][0] for row in group):
                raise RuntimeError("Layout affected the decision before an observation")
            rows.extend(group)
    return rows


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.db"
        start = datetime(2026, 1, 1, 14, tzinfo=UTC)
        async with AutonomousCore(base, clock=FixedClock(start)) as core:
            await Scheduler(core).begin(60, "UTC")
        return await compare(base, start)
