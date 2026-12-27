"""Matched reading, voluntary inspection and a hidden change made only after planning."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment23 import absence
from .experiment24 import _copy
from .experiment27 import condition, prepare
from .live import Scheduler
from .room import Document, VirtualRoom

Row = dict[str, Any]
CASES = ("aligned", "absent", "confirmed", "decline", "reconsider", "depleted", "recover", "withdrawn", "question", "letter")


def library(case: str, minute: int) -> VirtualRoom:
    # Same visible scene until after the plan. Even a miss reveals a nonempty drawer.
    if case == "letter":
        return VirtualRoom(room_id="lab27", table=("book", "map"), drawer=("letter",), shelf=(),
                           documents=(Document(subject="book", text="Книга находится на столе. На столе лежит книга."),
                                      Document(subject="letter", text="Книгу переложили на полку.")))
    moved = case == "confirmed" and minute >= 63
    text = {"aligned": "Книга находится на столе.", "question": "Книга находится в ящике?"}.get(
        case, "Книга находится в ящике.")
    return VirtualRoom(room_id="lab27", table=("map",) if moved else ("book", "map"), shelf=(),
                       drawer=("letter", "book") if moved else ("letter",), documents=(Document(subject="book", text=text),))


async def trial(path: Path, at: datetime, case: str) -> Row:
    clock = FixedClock(at + timedelta(minutes=59))
    async with AutonomousCore(path, clock=clock, room=library(case, 59)) as core:
        count = (await core._db.totals())["events"]
        tick = await Scheduler(core).step()
        if not tick or tick["retry"]["status"] != "pending":
            raise RuntimeError("Unexpected start")
        await condition(core, reserve=0.36 if case == "recover" else 0.41)
    trace = []
    minutes = list(range(60, 91 if case == "recover" else 66))
    if case == "letter":
        minutes.extend(range(121, 128))
    for minute in minutes:
        clock.set_utc(at + timedelta(minutes=minute))
        async with AutonomousCore(path, clock=clock, room=library(case, minute)) as core:
            if (case, minute) in (("decline", 62), ("reconsider", 63)):
                await condition(core, curiosity=0.25)
            if minute == 62 and case == "depleted":
                await condition(core, reserve=0.15)
            if minute == 63 and case == "withdrawn":
                event = absence("withdraw30")
                event["availability"]["event_id"] = "nearby27"
                await core.process(event)
                count += 1
            tick = await Scheduler(core).step()
            if not tick or tick["sent"] or (await core._db.totals())["events"] != count:
                raise RuntimeError("Unexpected input or external action")
            if sum(bool(tick[k].get("debited")) for k in ("object_search", "inspection", "retry", "competition", "verification")) > 1:
                raise RuntimeError("Multiple payments on a single tick")
            choice = tick["competition"]
            trace.append(dict(minute=minute, reserve=tick["rails"]["v_cognitive"], selected=choice.get("selected"),
                              reading=tick["content"]["changed"], verification=tick["verification"]))
            if case == "letter" and minute > 61 and tick["content"]["changed"]:
                outcome = tick["content"]
            if minute == 61:
                if not tick["content"]["changed"] or choice.get("selected") != "book":
                    raise RuntimeError("Expected the same paid reading")
                outcome = tick["content"]
    async with AutonomousCore(path, clock=clock, room=library(case, minutes[-1])) as core:
        report = await core.semantic_memory()
    return dict(case=case, trace=trace, content=outcome, memory=report)


async def compare(base: Path, start: datetime) -> list[Row]:
    rows = []
    with TemporaryDirectory() as tmp:
        shared = Path(tmp) / "shared.db"
        _copy(base, shared)
        at = await prepare(shared, start, positive=True)
        for case in CASES:
            path = Path(tmp) / f"{case}.db"
            _copy(shared, path)
            rows.append(await trial(path, at, case))
    return rows


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.db"
        start = datetime(2026, 1, 1, 14, tzinfo=UTC)
        async with AutonomousCore(base, clock=FixedClock(start)) as core:
            await Scheduler(core).begin(60, "UTC")
        return await compare(base, start)
