"""Six letters, matched conditions and independent observations in disposable rooms."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment24 import _copy
from .experiment27 import condition, prepare
from .experiment28 import next_scene
from .live import Scheduler
from .room import Document, VirtualRoom

Row = dict[str, Any]
SENDER = "correspondent-a"
OTHER = "correspondent-b"


def room(day: int, source: str, *, moved: bool = False, message: int | None = None) -> VirtualRoom:
    destination = "полку" if day % 2 else "стол"
    letter = Document(subject="letter", text=f"Письмо перенесли на {destination}.",
                      source_id=source, message_id=f"note-{message or day}")
    return VirtualRoom(room_id="lab27", table=("book", "map") + (("letter",) if moved and day % 2 == 0 else ()),
                       drawer=() if moved else ("letter",), shelf=("letter",) if moved and day % 2 else (),
                       documents=(letter,))


async def encounter(path: Path, at: datetime, day: int, found: bool, *, source: str = SENDER,
                    curiosity: float | None = 0.97, message: int | None = None) -> Row:
    clock = FixedClock(at + timedelta(minutes=59))
    before = room(day, source, message=message)
    async with AutonomousCore(path, clock=clock, room=before) as core:
        count = (await core._db.totals())["events"]
        tick = await Scheduler(core).step()
        if not tick or tick["retry"]["status"] != "pending":
            raise RuntimeError("Missing pending search")
        await condition(core, reserve=0.41)
        prior = await core.source_trust(source)
    trace = []
    planned = False
    for minute in range(60, 65):
        clock.set_utc(at + timedelta(minutes=minute))
        current = room(day, source, moved=planned and found, message=message)
        async with AutonomousCore(path, clock=clock, room=current) as core:
            tick = await Scheduler(core).step()
            if not tick or tick["sent"] or (await core._db.totals())["events"] != count:
                raise RuntimeError("Unexpected input or external action")
            if tick["content"]["changed"]:
                if tick["content"]["subject"] != "letter" or tick["content"]["status"] != "evaluated":
                    raise RuntimeError("Expected the paid letter")
                # Experimental control applied only after the autonomous choice and reading.
                if curiosity is not None:
                    async with core._db.turn():
                        fast = await core._db.load_fast_state(core._scope)
                        if not fast:
                            raise RuntimeError("Missing affect")
                        fast["state"].update(curiosity=curiosity, energy=0.8, anxiety=0.2)
                        await core._db.save_fast_state_atomic(core._scope, fast)
            state = tick["verification"]
            planned = planned or state["status"] == "planned"
            trace.append(dict(minute=minute, reading=tick["content"]["changed"], reserve=tick["rails"]["v_cognitive"],
                              readiness={k: tick["emotions"][k] for k in ("curiosity", "energy", "anxiety")}, **state))
    async with AutonomousCore(path, clock=clock, room=before) as core:
        posterior = await core.source_trust(source)
        original = await core.source_trust(SENDER)
    return dict(day=day, before=prior, trace=trace, after=posterior, original=original)


async def compare(base: Path, start: datetime) -> list[Row]:
    rows = []
    with TemporaryDirectory() as tmp:
        shared = Path(tmp) / "shared.db"
        _copy(base, shared)
        initial = await prepare(shared, start)
        for label, outcomes in (("supported", "++++-"), ("uncertain", "----+"), ("recovery", "-++++")):
            path = Path(tmp) / f"{label}.db"
            _copy(shared, path)
            at = initial
            history = []
            for day, outcome in enumerate(outcomes, 1):
                history.append(await encounter(path, at, day, outcome == "+"))
                at = await next_scene(path, at, suffix=f"31-{day}")
            cases: list[tuple[str, str, float | None, int | None]] = [(label, SENDER, 0.78, None)]
            if label in ("supported", "uncertain"):
                cases.append((f"free_{label}", SENDER, None, None))
            if label == "supported":
                cases.extend([("new_source", OTHER, 0.78, None), ("reread", SENDER, 0.78, 4),
                              ("high_interest", SENDER, 0.97, None)])
            for name, source, curiosity, message in cases:
                branch = Path(tmp) / f"probe-{name}.db"
                _copy(path, branch)
                sixth = await encounter(branch, at, 6, True, source=source, curiosity=curiosity, message=message)
                rows.append(dict(case=name, history=history, sixth=sixth))
    return rows


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.db"
        start = datetime(2026, 1, 1, 14, tzinfo=UTC)
        async with AutonomousCore(base, clock=FixedClock(start)) as core:
            await Scheduler(core).begin(60, "UTC")
        return await compare(base, start)
