"""Repeat the same disappearance after different first encounters in an isolated SQLite world."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment21 import OBJECTS
from .experiment24 import _copy, baseline, environment
from .live import Scheduler
from .room import VirtualRoom

Row = dict[str, Any]


async def encounter(path: Path, at: datetime, number: int, room: VirtualRoom | None) -> Row:
    """Close the world between ticks. The first encounter starts after stage 23's lookup."""
    scene = "table23" if number == 1 else f"table25-{number}"
    if number != 1:
        async with AutonomousCore(path, clock=FixedClock(at), room=room) as core:
            await core.process(dict(id=scene, type="lab_observation", text="Два предмета.",
                                    objects=list(OBJECTS), place="table"))
            await core.process(dict(id=f"absence25-{number}", type="lab_observation", text="Состояние сцены.",
                                    reaction="neutral", intensity=0.0, availability=dict(event_id=scene, available=False)))
        at += timedelta(hours=1)
    trace = []
    for minute in range(1, 9):
        clock = FixedClock(at + timedelta(minutes=minute))
        async with AutonomousCore(path, clock=clock, room=room) as core:
            tick = await Scheduler(core).step()
            if not tick or tick["sent"]:
                raise RuntimeError("Expected a private heartbeat")
            trace.append(dict(minute=minute, lookup=tick["object_search"], inspection=tick["inspection"]))
    return dict(number=number, trace=trace)


async def compare(base: Path, start: datetime) -> list[Row]:
    rows = []
    with TemporaryDirectory() as tmp:
        shared = Path(tmp) / "shared.db"
        _copy(base, shared)
        at = await baseline(shared, start)
        plans = {
            "unchanged": ("remembered", "moved", "moved"),
            "moved": ("moved", "moved", "moved"),
            "returned": ("moved", "remembered", "remembered"),
            "returned_rest": ("moved", "remembered", "remembered"),
            "empty": ("empty", "moved", "moved"),
            "unseen": (None, "moved", "moved"),
            "other_room": ("moved", "other", "moved"),
        }
        for case, layouts in plans.items():
            path = Path(tmp) / f"{case}.db"
            _copy(shared, path)
            rounds = []
            rest = 45 if case == "returned_rest" else 0
            for n, layout in enumerate(layouts, 1):
                room = environment(layout) if layout and layout != "other" else None
                if layout == "other":
                    room = environment("moved").model_copy(update={"room_id": "other25"})
                offset = 70 * (n - 1)
                if n == 3 and rest:
                    clock = FixedClock(at + timedelta(minutes=offset - 1))
                    async with AutonomousCore(path, clock=clock, room=room) as core:
                        loop = Scheduler(core)
                        for _ in range(rest):
                            tick = await loop.step()
                            if not tick or tick["sent"] or tick["inspection"]["debited"] or tick["object_search"]["debited"]:
                                raise RuntimeError("Unexpected action during rest")
                            clock.advance(minutes=1)
                    offset += rest
                rounds.append(await encounter(path, at + timedelta(minutes=offset), n, room))
            rows.append(dict(case=case, rounds=rounds, rest=rest))
    return rows


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.db"
        start = datetime(2026, 1, 1, 14, tzinfo=UTC)
        async with AutonomousCore(base, clock=FixedClock(start)) as core:
            await Scheduler(core).begin(60, "UTC")
        return await compare(base, start)
