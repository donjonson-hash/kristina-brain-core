"""Read only a paid selection, then present the same alternatives in a genuinely new scene."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment23 import absence
from .experiment24 import _copy
from .experiment27 import condition, environment, prepare
from .live import Scheduler
from .room import Document, VirtualRoom

Row = dict[str, Any]
LINES = ("У реки стоит маяк.", "На юг ведёт тропа.", "Вечером зажигаются фонари.", "За мостом начинается лес.")
FRESH = " ".join(LINES)
REPEAT = " ".join([LINES[0]] * 4)
MIXED = " ".join(LINES[:2] * 2)
LETTER = "Завтра откроется выставка. Вход со двора. Я оставил тебе билет. Встретимся у окна."
EDITION = "За лесом начинался залив. Рыбаки спускали лодки. Ветер повернул на юг. Маяк погас на рассвете."
CASES = {
    "disappointment": (REPEAT, LETTER),
    "discovery": (FRESH, LETTER),
    "mixed": (MIXED, LETTER),
    "no_text": (None, None),
    "letter_only": (None, LETTER),
    "opposite": (FRESH, REPEAT),
}


def library(case: str) -> VirtualRoom:
    docs = tuple(Document(subject=subject, text=text)
                 for subject, text in zip(("book", "letter"), CASES[case], strict=True) if text)
    return VirtualRoom(room_id="lab27", table=("book", "map"), drawer=("letter",), shelf=(), documents=docs)


async def round_of_choices(path: Path, at: datetime, room: VirtualRoom) -> list[Row]:
    clock = FixedClock(at + timedelta(minutes=59))
    async with AutonomousCore(path, clock=clock, room=room) as core:
        count = (await core._db.totals())["events"]
        tick = await Scheduler(core).step()
        if not tick or tick["retry"]["status"] != "pending":
            raise RuntimeError("Expected a pending search")
        await condition(core, reserve=0.36)
    trace: list[Row] = []
    for minute in (*range(60, 66), *range(121, 128)):
        clock.set_utc(at + timedelta(minutes=minute))
        async with AutonomousCore(path, clock=clock, room=room) as core:
            tick = await Scheduler(core).step()
            if not tick or tick["sent"] or (await core._db.totals())["events"] != count:
                raise RuntimeError("Unexpected input or external action")
            choice = tick["competition"]
            if choice.get("debited") or choice["status"] in ("planned", "revised", "abstain", "cancelled"):
                trace.append(dict(minute=minute, choice=choice, content=tick["content"], mood=tick["emotions"],
                                  reserve=tick["rails"]["v_cognitive"]))
                if choice["status"] in ("abstain", "cancelled"):
                    break
    return trace


async def next_scene(path: Path, at: datetime, *, suffix: str = "28") -> datetime:
    clock = FixedClock(at + timedelta(days=1) - timedelta(hours=1))
    async with AutonomousCore(path, clock=clock, room=environment()) as core:
        await core.process(dict(id=f"drawer{suffix}", type="lab_observation", text="Предмет.", objects=["letter"], place="drawer"))
        for uid, pair in ((f"nearby{suffix}", ["book", "map"]), (f"table{suffix}", ["letter", "token"])):
            await core.process(dict(id=uid, type="lab_observation", text="Два предмета.", objects=pair, place="table"))
        event = absence(f"empty{suffix}")
        event["availability"]["event_id"] = f"table{suffix}"
        await core.process(event)
        clock.advance(hours=1)
        for _ in range(15):
            tick = await Scheduler(core).step()
            if not tick or tick["sent"]:
                raise RuntimeError("Expected private search")
            if tick["retry"]["status"] == "pending":
                return clock.now_utc()
            clock.advance(minutes=1)
        raise RuntimeError("Second encounter did not reach a pending search")


async def compare(base: Path, start: datetime) -> list[Row]:
    rows = []
    with TemporaryDirectory() as tmp:
        shared = Path(tmp) / "shared.db"
        _copy(base, shared)
        at = await prepare(shared, start, positive=True)
        for case in CASES:
            path = Path(tmp) / f"{case}.db"
            _copy(shared, path)
            room = library(case)
            first = await round_of_choices(path, at, room)
            again = await next_scene(path, at)
            shared_second = Path(tmp) / f"{case}-second.db"
            if case in ("disappointment", "discovery"):
                _copy(path, shared_second)
            second = await round_of_choices(path, again, room)
            rows.append(dict(case=case, first=first, second=second))
            if case == "disappointment":
                # Preserve the real first round and the entire mood in an isolated matched control.
                control = Path(tmp) / "without-readings.db"
                _copy(shared_second, control)
                async with AutonomousCore(control, clock=FixedClock(again)) as core:
                    async with core._db.turn():
                        item = await core._db.inspection("table23")
                        for action in item["competition"]["history"]:
                            action.pop("reading", None)
                        await core._db.save_inspection("table23", item)
                probe = await round_of_choices(control, again, room)
                if probe[0]["mood"] != second[0]["mood"] or probe[0]["reserve"] != second[0]["reserve"]:
                    raise RuntimeError("Unmatched control")
                rows.append(dict(case="without_readings", first=first, second=probe))
            if case == "discovery":
                updated = VirtualRoom(room_id=room.room_id, table=room.table, drawer=room.drawer, shelf=(),
                                      documents=(Document(subject="book", text=EDITION), Document(subject="letter", text=LETTER)))
                probe = await round_of_choices(shared_second, again, updated)
                rows.append(dict(case="new_edition", first=first, second=probe))
    return rows


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.db"
        start = datetime(2026, 1, 1, 14, tzinfo=UTC)
        async with AutonomousCore(base, clock=FixedClock(start)) as core:
            await Scheduler(core).begin(60, "UTC")
        return await compare(base, start)
